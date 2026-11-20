use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime},
};

use flume::{Receiver, Sender};

use crate::{
    browser::read_browser_entries_with_sort_cancellable,
    metadata,
    scanner::{
        ScanOptions, ScanOutput, ScanSink, WalkOrder, scan_directory_cancellable,
        scan_files_cancellable, stream_files, walk_directory,
    },
    sorter::{self, NameOrder},
    state::{BrowserEntry, MediaEntry, SortMode},
};

/// How often a running scan hands what it found to the UI. Short enough that
/// results appear to stream; long enough that a fast scan does not wake the UI
/// thousands of times.
const STREAM_FLUSH_INTERVAL: Duration = Duration::from_millis(25);
/// How often a scan paused by an unfocused window checks whether to resume.
const STREAM_PAUSE_POLL: Duration = Duration::from_millis(25);
/// Threads that read EXIF capture times for a time sort. Reads are small and
/// mostly wait on storage, so a few in flight help; this is a dedicated pool,
/// never Rayon's global one, for the reason given on [`walk_directory`].
const EXIF_REFINE_THREADS: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaRefreshScope {
    Directory(ScanOptions),
    SelectedFiles {
        files: Vec<PathBuf>,
        extensions: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserRefreshScope {
    pub directory: PathBuf,
    pub include_hidden: bool,
    pub extensions: Vec<String>,
    pub sort_mode: SortMode,
}

#[derive(Debug, Clone)]
pub(crate) enum ReadJob {
    #[cfg(test)]
    Blocked {
        started: Sender<()>,
        release: Receiver<()>,
        job: Box<ReadJob>,
    },
    /// A media read that, once it has published `after_entries` entries,
    /// signals `reached` and waits for `release`, so tests can look at a view
    /// mid-scan.
    #[cfg(test)]
    Gated {
        after_entries: usize,
        reached: Sender<()>,
        release: Receiver<()>,
        job: Box<ReadJob>,
    },
    /// Scan a view, streaming what is found as [`RefreshResult::Stream`].
    Media {
        scope: MediaRefreshScope,
        sort_mode: SortMode,
        locale: Option<String>,
        /// A file the view must contain, checked before the walk and shown
        /// while it runs.
        required_file: Option<PathBuf>,
    },
    Browser(BrowserRefreshScope),
    SortMedia {
        entries: Vec<MediaEntry>,
        sort_mode: SortMode,
        locale: Option<String>,
    },
    SortBrowser {
        entries: Vec<BrowserEntry>,
        sort_mode: SortMode,
    },
}

#[derive(Debug)]
pub enum ReadOutput {
    Media(Vec<MediaEntry>),
    Browser(Vec<BrowserEntry>),
}

/// Cumulative counts for a running scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScanProgress {
    pub files: usize,
    pub directories: usize,
}

/// What a streaming scan found since the UI last looked. Updates for one read
/// generation arrive in order and merge: entries and folders append, the
/// latest progress wins, and `completion` comes last.
#[derive(Debug, Default)]
pub struct MediaStreamUpdate {
    pub generation: u64,
    /// The view's root could be listed (or a selected-file scan began), so
    /// the scan will not fail as a whole and its view can be shown.
    pub started: bool,
    /// The required file, found before the walk reached it.
    pub provisional: Option<MediaEntry>,
    /// New entries in scan order, with `discovered_order` set to their index
    /// in the whole scan.
    pub entries: Vec<MediaEntry>,
    pub directories: Vec<PathBuf>,
    pub progress: ScanProgress,
    pub completion: Option<Result<StreamCompletion, StreamFailure>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamCompletion {
    /// For a sort a scan cannot stream in final order: the scan indices
    /// (`discovered_order`) in sorted order. `None` when scan order is final.
    pub reorder: Option<Vec<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamFailure {
    /// The required file is missing or no longer passes the filters.
    RequiredFileMissing,
    Failed(String),
}

/// EXIF capture times read after a time sort was shown, and the order they
/// produce.
#[derive(Debug)]
pub struct TimeSortRefinement {
    pub generation: u64,
    pub sort_mode: SortMode,
    pub updates: Vec<ExifUpdate>,
    /// The refined order, only if it differs from the order that was shown.
    pub order: Option<Vec<PathBuf>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExifUpdate {
    pub path: PathBuf,
    pub file_len: u64,
    pub modified: Option<SystemTime>,
    pub exif_date: Option<SystemTime>,
    pub exif_orientation: Option<u16>,
}

#[derive(Debug)]
struct ReadRequest {
    generation: u64,
    epoch: u64,
    job: ReadJob,
}

fn execute_read(job: ReadJob, cancelled: &impl Fn() -> bool) -> anyhow::Result<Option<ReadOutput>> {
    if cancelled() {
        return Ok(None);
    }
    let output = match job {
        #[cfg(test)]
        ReadJob::Blocked { .. } | ReadJob::Gated { .. } => {
            unreachable!("test jobs are unwrapped before execution")
        }
        ReadJob::Media { .. } => unreachable!("media reads stream through run_media_stream"),
        ReadJob::Browser(scope) => {
            let Some(entries) = read_browser_entries_with_sort_cancellable(
                &scope.directory,
                scope.include_hidden,
                &scope.extensions,
                scope.sort_mode,
                cancelled,
            )?
            else {
                return Ok(None);
            };
            ReadOutput::Browser(entries)
        }
        ReadJob::SortMedia {
            mut entries,
            sort_mode,
            locale,
        } => {
            if sorter::is_time_sort(sort_mode) {
                // Known times first; EXIF refinement follows in the background.
                sorter::sort_entries_by_known_time(&mut entries, sort_mode);
            } else if !sorter::sort_entries_cancellable(
                &mut entries,
                sort_mode,
                locale.as_deref(),
                cancelled,
            ) {
                return Ok(None);
            }
            ReadOutput::Media(entries)
        }
        ReadJob::SortBrowser {
            mut entries,
            sort_mode,
        } => {
            crate::browser::sort_browser_entries(&mut entries, sort_mode);
            ReadOutput::Browser(entries)
        }
    };
    Ok((!cancelled()).then_some(output))
}

/// Read dimensions and EXIF for one entry, refusing results for a file that
/// changed on disk since it was scanned.
fn read_entry_metadata(
    mut entry: MediaEntry,
    cancelled: &impl Fn() -> bool,
) -> anyhow::Result<Option<MediaEntry>> {
    let matches_identity = |entry: &MediaEntry| -> anyhow::Result<bool> {
        let current = std::fs::metadata(&entry.path)?;
        Ok(current.len() == entry.file_len && current.modified().ok() == entry.modified)
    };
    anyhow::ensure!(
        matches_identity(&entry)?,
        "file changed before metadata read"
    );
    metadata::enrich_entry_cancellable(&mut entry, cancelled);
    if cancelled() {
        return Ok(None);
    }
    anyhow::ensure!(
        matches_identity(&entry)?,
        "file changed during metadata read"
    );
    Ok(Some(entry))
}

#[derive(Debug)]
pub(crate) struct MetadataResult {
    /// The entry as it was requested, identifying which file the result is for.
    pub(crate) requested: MediaEntry,
    pub(crate) result: Result<MediaEntry, String>,
}

struct MetadataJob {
    epoch: u64,
    entry: MediaEntry,
}

/// Loads info-overlay metadata on its own thread, so it neither waits behind
/// nor cancels directory reads, sorts, and live refreshes. Only the newest
/// request matters; older ones are skipped or cancelled.
pub(crate) struct MetadataService {
    job_tx: Sender<MetadataJob>,
    result_rx: Receiver<MetadataResult>,
    epoch: Arc<AtomicU64>,
}

impl MetadataService {
    pub(crate) fn new(
        suspended: Arc<AtomicBool>,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let (job_tx, job_rx) = flume::unbounded::<MetadataJob>();
        let (result_tx, result_rx) = flume::unbounded();
        let epoch = Arc::new(AtomicU64::new(0));
        let worker_epoch = Arc::clone(&epoch);
        thread::Builder::new()
            .name("cullr-metadata".to_owned())
            .spawn(move || {
                while let Ok(mut job) = job_rx.recv() {
                    while let Ok(newer) = job_rx.try_recv() {
                        job = newer;
                    }
                    let cancelled = || {
                        suspended.load(Ordering::Acquire)
                            || worker_epoch.load(Ordering::Acquire) != job.epoch
                    };
                    let result = match read_entry_metadata(job.entry.clone(), &cancelled) {
                        Ok(Some(entry)) => Ok(entry),
                        Ok(None) => continue,
                        Err(error) => Err(format!("{error:#}")),
                    };
                    if cancelled() {
                        continue;
                    }
                    let result = MetadataResult {
                        requested: job.entry,
                        result,
                    };
                    if result_tx.send(result).is_err() {
                        break;
                    }
                    repaint();
                }
            })
            .expect("failed to start metadata worker");
        Self {
            job_tx,
            result_rx,
            epoch,
        }
    }

    pub(crate) fn request(&self, entry: MediaEntry) {
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.job_tx.send(MetadataJob { epoch, entry });
    }

    pub(crate) fn drain(&self) -> Vec<MetadataResult> {
        self.result_rx.try_iter().collect()
    }
}

#[derive(Debug)]
pub enum RefreshResult {
    #[doc(hidden)]
    Read {
        generation: u64,
        result: Result<ReadOutput, String>,
    },
    Stream(MediaStreamUpdate),
    Refined(TimeSortRefinement),
    Media {
        generation: u64,
        scope: MediaRefreshScope,
        sort_mode: SortMode,
        result: Result<MediaRefreshOutput, String>,
    },
    Browser {
        generation: u64,
        scope: BrowserRefreshScope,
        result: Result<Vec<BrowserEntry>, String>,
    },
}

#[derive(Debug)]
pub struct MediaRefreshOutput {
    pub entries: Vec<MediaEntry>,
    /// Folders the refresh listed, so live watching can follow new and
    /// removed folders.
    pub directories: Vec<PathBuf>,
    pub unchanged_paths: HashSet<PathBuf>,
    pub invalidated_paths: HashSet<PathBuf>,
    pub added: usize,
    pub removed: usize,
    pub updated: usize,
}

impl MediaRefreshOutput {
    pub fn changed(&self) -> bool {
        self.added > 0 || self.removed > 0 || self.updated > 0
    }
}

#[derive(Debug)]
struct MediaRequest {
    generation: u64,
    epoch: u64,
    scope: MediaRefreshScope,
    previous_entries: Vec<MediaEntry>,
    sort_mode: SortMode,
    locale: Option<String>,
}

#[derive(Debug)]
struct BrowserRequest {
    generation: u64,
    epoch: u64,
    scope: BrowserRefreshScope,
}

#[derive(Debug, Default)]
struct PendingRefreshes {
    read: Option<ReadRequest>,
    media: Option<MediaRequest>,
    browser: Option<BrowserRequest>,
}

#[derive(Debug, Default)]
struct PendingResults {
    /// Streamed scan output, merged until the UI drains it. Kept apart from
    /// `read` so a completion can never overtake the entries before it.
    stream: Option<MediaStreamUpdate>,
    read: Option<RefreshResult>,
    media: Option<RefreshResult>,
    browser: Option<RefreshResult>,
    refined: Option<RefreshResult>,
}

pub struct RefreshService {
    wake_tx: Sender<()>,
    pending: Arc<Mutex<PendingRefreshes>>,
    result_wake_rx: Receiver<()>,
    results: Arc<Mutex<PendingResults>>,
    media_epoch: Arc<AtomicU64>,
    browser_epoch: Arc<AtomicU64>,
    read_epoch: Arc<AtomicU64>,
    refine: RefineHandle,
}

struct RefineRequest {
    generation: u64,
    epoch: u64,
    sort_mode: SortMode,
    /// Entries in the order that was shown.
    entries: Vec<MediaEntry>,
}

/// Submits time-sort refinements to their own thread, newest wins.
#[derive(Clone)]
struct RefineHandle {
    pending: Arc<Mutex<Option<RefineRequest>>>,
    wake: Sender<()>,
    epoch: Arc<AtomicU64>,
}

impl RefineHandle {
    fn request(&self, generation: u64, sort_mode: SortMode, entries: Vec<MediaEntry>) {
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        *self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(RefineRequest {
            generation,
            epoch,
            sort_mode,
            entries,
        });
        let _ = self.wake.try_send(());
    }

    fn cancel(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }
}

impl RefreshService {
    pub fn new(suspended: Arc<AtomicBool>, repaint: impl Fn() + Send + Sync + 'static) -> Self {
        let (wake_tx, wake_rx) = flume::bounded(1);
        let (result_wake_tx, result_wake_rx) = flume::bounded(1);
        let pending = Arc::new(Mutex::new(PendingRefreshes::default()));
        let results = Arc::new(Mutex::new(PendingResults::default()));
        let worker_pending = pending.clone();
        let worker_results = results.clone();
        let media_epoch = Arc::new(AtomicU64::new(0));
        let browser_epoch = Arc::new(AtomicU64::new(0));
        let read_epoch = Arc::new(AtomicU64::new(0));
        let worker_read_epoch = Arc::clone(&read_epoch);
        let worker_suspended = Arc::clone(&suspended);
        let worker_media_epoch = Arc::clone(&media_epoch);
        let worker_browser_epoch = Arc::clone(&browser_epoch);
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(repaint);
        let (refine_wake, refine_wake_rx) = flume::bounded(1);
        let refine = RefineHandle {
            pending: Arc::new(Mutex::new(None)),
            wake: refine_wake,
            epoch: Arc::new(AtomicU64::new(0)),
        };
        let refiner = Refiner {
            handle: refine.clone(),
            wake_rx: refine_wake_rx,
            result_wake_tx: result_wake_tx.clone(),
            results: results.clone(),
            suspended: Arc::clone(&suspended),
            repaint: Arc::clone(&repaint),
        };
        thread::Builder::new()
            .name("cullr-time-sort".to_owned())
            .spawn(move || refiner.run())
            .expect("failed to start time sort refinement worker");
        let worker_refine = refine.clone();
        thread::Builder::new()
            .name("cullr-live-refresh".to_owned())
            .spawn(move || {
                RefreshWorker {
                    wake_rx,
                    pending: worker_pending,
                    result_wake_tx,
                    results: worker_results,
                    suspended: worker_suspended,
                    media_epoch: worker_media_epoch,
                    browser_epoch: worker_browser_epoch,
                    read_epoch: worker_read_epoch,
                    refine: worker_refine,
                    repaint,
                }
                .run();
            })
            .expect("failed to start live refresh worker");

        Self {
            wake_tx,
            pending,
            result_wake_rx,
            results,
            media_epoch,
            browser_epoch,
            read_epoch,
            refine,
        }
    }

    pub(crate) fn request_read(&self, generation: u64, job: ReadJob) {
        let epoch = self.read_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let old = {
            let mut pending = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pending.read.replace(ReadRequest {
                generation,
                epoch,
                job,
            })
        };
        drop(old);
        let _ = self.wake_tx.try_send(());
    }

    pub fn request_media(
        &self,
        generation: u64,
        scope: MediaRefreshScope,
        previous_entries: Vec<MediaEntry>,
        sort_mode: SortMode,
        locale: Option<String>,
    ) {
        let epoch = self.media_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.media = Some(MediaRequest {
            generation,
            epoch,
            scope,
            previous_entries,
            sort_mode,
            locale,
        });
        drop(pending);
        let _ = self.wake_tx.try_send(());
    }

    pub fn request_browser(&self, generation: u64, scope: BrowserRefreshScope) {
        let epoch = self.browser_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.browser = Some(BrowserRequest {
            generation,
            epoch,
            scope,
        });
        drop(pending);
        let _ = self.wake_tx.try_send(());
    }

    pub fn drain(&self) -> Vec<RefreshResult> {
        if self.result_wake_rx.try_recv().is_err() {
            return Vec::new();
        }
        let mut results = self
            .results
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut drained = Vec::with_capacity(5);
        if let Some(update) = results.stream.take() {
            drained.push(RefreshResult::Stream(update));
        }
        if let Some(result) = results.read.take() {
            drained.push(result);
        }
        if let Some(result) = results.media.take() {
            drained.push(result);
        }
        if let Some(result) = results.browser.take() {
            drained.push(result);
        }
        if let Some(result) = results.refined.take() {
            drained.push(result);
        }
        drained
    }

    /// Cancel everything, for a new read that supersedes the view.
    pub fn cancel_all(&self) {
        self.read_epoch.fetch_add(1, Ordering::AcqRel);
        self.refine.cancel();
        self.cancel_live();
    }

    /// Cancel live refreshes only. A streaming scan and a time-sort
    /// refinement instead pause while the window is inactive and resume
    /// where they were.
    pub fn cancel_live(&self) {
        self.media_epoch.fetch_add(1, Ordering::AcqRel);
        self.browser_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Drop a pending time-sort refinement; the order it would refine changed.
    pub fn cancel_refinement(&self) {
        self.refine.cancel();
    }
}

struct RefreshWorker {
    wake_rx: Receiver<()>,
    pending: Arc<Mutex<PendingRefreshes>>,
    result_wake_tx: Sender<()>,
    results: Arc<Mutex<PendingResults>>,
    suspended: Arc<AtomicBool>,
    media_epoch: Arc<AtomicU64>,
    browser_epoch: Arc<AtomicU64>,
    read_epoch: Arc<AtomicU64>,
    refine: RefineHandle,
    repaint: Arc<dyn Fn() + Send + Sync>,
}

impl RefreshWorker {
    fn run(self) {
        while self.wake_rx.recv().is_ok() {
            let pending = {
                let mut guard = self
                    .pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                std::mem::take(&mut *guard)
            };
            if let Some(request) = pending.read {
                self.run_read(request);
            }
            if let Some(request) = pending.media {
                let MediaRequest {
                    generation,
                    epoch,
                    scope,
                    previous_entries,
                    sort_mode,
                    locale,
                } = request;
                let cancelled = || {
                    self.suspended.load(Ordering::Acquire)
                        || self.media_epoch.load(Ordering::Acquire) != epoch
                };
                let result = scan_media(&scope, locale.as_deref(), &cancelled).map(|fresh| {
                    fresh.and_then(|fresh| {
                        prepare_media_refresh_cancellable(
                            previous_entries,
                            fresh.entries,
                            sort_mode,
                            locale.as_deref(),
                            &cancelled,
                        )
                        .map(|mut output| {
                            output.directories = fresh.directories;
                            output
                        })
                    })
                });
                if !cancelled()
                    && let Some(result) = match result {
                        Ok(Some(output)) => Some(Ok(output)),
                        Ok(None) => None,
                        Err(error) => Some(Err(format!("{error:#}"))),
                    }
                {
                    publish_result(
                        RefreshResult::Media {
                            generation,
                            scope,
                            sort_mode,
                            result,
                        },
                        &self.result_wake_tx,
                        &self.results,
                    );
                    (self.repaint)();
                }
            }
            if let Some(request) = pending.browser {
                let BrowserRequest {
                    generation,
                    epoch,
                    scope,
                } = request;
                let cancelled = || {
                    self.suspended.load(Ordering::Acquire)
                        || self.browser_epoch.load(Ordering::Acquire) != epoch
                };
                let result = read_browser_entries_with_sort_cancellable(
                    &scope.directory,
                    scope.include_hidden,
                    &scope.extensions,
                    scope.sort_mode,
                    &cancelled,
                );
                if !cancelled()
                    && let Some(result) = match result {
                        Ok(Some(entries)) => Some(Ok(entries)),
                        Ok(None) => None,
                        Err(error) => Some(Err(format!("{error:#}"))),
                    }
                {
                    publish_result(
                        RefreshResult::Browser {
                            generation,
                            scope,
                            result,
                        },
                        &self.result_wake_tx,
                        &self.results,
                    );
                    (self.repaint)();
                }
            }
        }
    }
}

impl RefreshWorker {
    fn run_read(&self, request: ReadRequest) {
        let ReadRequest {
            generation,
            epoch,
            job,
        } = request;
        #[cfg(test)]
        let job = match job {
            ReadJob::Blocked {
                started,
                release,
                job,
            } => {
                let _ = started.send(());
                if let Err(error) = release.recv_timeout(Duration::from_secs(5)) {
                    self.publish_read(generation, epoch, Err(format!("{error:#}")));
                    return;
                }
                *job
            }
            job => job,
        };
        #[cfg(test)]
        let (job, gate) = match job {
            ReadJob::Gated {
                after_entries,
                reached,
                release,
                job,
            } => (
                *job,
                Some(StreamGate {
                    after_entries,
                    reached,
                    release,
                }),
            ),
            job => (job, None),
        };
        if let ReadJob::Media {
            scope,
            sort_mode,
            locale,
            required_file,
        } = job
        {
            self.run_media_stream(MediaStreamJob {
                generation,
                epoch,
                scope,
                sort_mode,
                locale,
                required_file,
                #[cfg(test)]
                gate,
            });
            return;
        }
        let cancelled = || {
            self.suspended.load(Ordering::Acquire)
                || self.read_epoch.load(Ordering::Acquire) != epoch
        };
        let sorted_by_time = match &job {
            ReadJob::SortMedia { sort_mode, .. } => {
                sorter::is_time_sort(*sort_mode).then_some(*sort_mode)
            }
            _ => None,
        };
        let output = match execute_read(job, &cancelled) {
            Ok(Some(output)) => Ok(output),
            Ok(None) => return,
            Err(error) => Err(format!("{error:#}")),
        };
        if cancelled() {
            return;
        }
        if let (Some(sort_mode), Ok(ReadOutput::Media(entries))) = (sorted_by_time, &output) {
            self.refine.request(generation, sort_mode, entries.clone());
        }
        self.publish_read(generation, epoch, output);
    }

    fn publish_read(&self, generation: u64, epoch: u64, result: Result<ReadOutput, String>) {
        if self.read_epoch.load(Ordering::Acquire) != epoch {
            return;
        }
        publish_result(
            RefreshResult::Read { generation, result },
            &self.result_wake_tx,
            &self.results,
        );
        (self.repaint)();
    }

    /// Scan a view, publishing what is found as it is found. While the window
    /// is inactive the scan pauses instead of being cancelled, so a view that
    /// is already partly shown never restarts.
    fn run_media_stream(&self, job: MediaStreamJob) {
        let MediaStreamJob {
            generation,
            epoch,
            scope,
            sort_mode,
            locale,
            required_file,
            #[cfg(test)]
            gate,
        } = job;
        let cancelled = || {
            loop {
                if self.read_epoch.load(Ordering::Acquire) != epoch {
                    return true;
                }
                if !self.suspended.load(Ordering::Acquire) {
                    return false;
                }
                thread::sleep(STREAM_PAUSE_POLL);
            }
        };
        let final_sort = needs_final_sort(&scope, sort_mode);
        let mut publisher = StreamPublisher {
            generation,
            epoch,
            read_epoch: &self.read_epoch,
            results: &self.results,
            wake: &self.result_wake_tx,
            repaint: &*self.repaint,
            update: MediaStreamUpdate::default(),
            progress: ScanProgress::default(),
            last_flush: None,
            first_entry_sent: false,
            collected: final_sort.then(Vec::new),
            #[cfg(test)]
            gate,
        };

        if let Some(required_file) = &required_file {
            let extensions = match &scope {
                MediaRefreshScope::Directory(options) => &options.extensions,
                MediaRefreshScope::SelectedFiles { extensions, .. } => extensions,
            };
            match scan_files_cancellable(
                std::slice::from_ref(required_file),
                extensions,
                &cancelled,
            ) {
                Ok(Some(mut found)) if !found.is_empty() => {
                    publisher.update.provisional = Some(found.remove(0));
                }
                Ok(None) => return,
                Ok(Some(_)) => {
                    publisher.complete(Err(StreamFailure::RequiredFileMissing));
                    return;
                }
                Err(error) => {
                    publisher.complete(Err(StreamFailure::Failed(format!("{error:#}"))));
                    return;
                }
            }
        }

        let completed = match &scope {
            MediaRefreshScope::Directory(options) => {
                let order = NameOrder::new(locale.as_deref());
                let walk_order = if sort_mode == SortMode::NameDesc {
                    WalkOrder::Descending
                } else {
                    WalkOrder::Ascending
                };
                match walk_directory(options, walk_order, &order, &cancelled, &mut publisher) {
                    Ok(completed) => completed,
                    Err(error) => {
                        publisher.complete(Err(StreamFailure::Failed(format!("{error:#}"))));
                        return;
                    }
                }
            }
            MediaRefreshScope::SelectedFiles { files, extensions } => {
                publisher.update.started = true;
                publisher.flush();
                stream_files(files, extensions, &cancelled, &mut |entry| {
                    publisher.entry(entry);
                })
            }
        };
        if !completed || cancelled() {
            return;
        }
        let reorder = match publisher.collected.take() {
            None => None,
            Some(mut entries) => {
                if sorter::is_time_sort(sort_mode) {
                    sorter::sort_entries_by_known_time(&mut entries, sort_mode);
                } else if !sorter::sort_entries_cancellable(
                    &mut entries,
                    sort_mode,
                    locale.as_deref(),
                    &cancelled,
                ) {
                    return;
                }
                let reorder = entries.iter().map(|entry| entry.discovered_order).collect();
                if sorter::is_time_sort(sort_mode) {
                    self.refine.request(generation, sort_mode, entries);
                }
                Some(reorder)
            }
        };
        publisher.complete(Ok(StreamCompletion { reorder }));
    }
}

struct MediaStreamJob {
    generation: u64,
    epoch: u64,
    scope: MediaRefreshScope,
    sort_mode: SortMode,
    locale: Option<String>,
    required_file: Option<PathBuf>,
    #[cfg(test)]
    gate: Option<StreamGate>,
}

#[cfg(test)]
struct StreamGate {
    after_entries: usize,
    reached: Sender<()>,
    release: Receiver<()>,
}

/// Whether a scan of `scope` cannot be streamed in final `sort_mode` order,
/// so it is sorted once when it completes. A folder walk emits name order
/// (and discovery order is scan order); explicitly selected files arrive in
/// argument order.
fn needs_final_sort(scope: &MediaRefreshScope, sort_mode: SortMode) -> bool {
    match scope {
        MediaRefreshScope::Directory(_) => !sorter::scan_order_is_final(sort_mode),
        MediaRefreshScope::SelectedFiles { .. } => sort_mode != SortMode::Discovered,
    }
}

/// Batches a scan's output and hands it to the UI at most every
/// [`STREAM_FLUSH_INTERVAL`], except that the start and the first entry go
/// out at once.
struct StreamPublisher<'a> {
    generation: u64,
    epoch: u64,
    read_epoch: &'a AtomicU64,
    results: &'a Mutex<PendingResults>,
    wake: &'a Sender<()>,
    repaint: &'a (dyn Fn() + Send + Sync),
    update: MediaStreamUpdate,
    progress: ScanProgress,
    last_flush: Option<Instant>,
    first_entry_sent: bool,
    /// A copy of every entry, kept only when the scan needs a final sort.
    collected: Option<Vec<MediaEntry>>,
    #[cfg(test)]
    gate: Option<StreamGate>,
}

impl ScanSink for StreamPublisher<'_> {
    fn directory(&mut self, path: &Path) {
        let first = !self.update.started && self.last_flush.is_none();
        self.update.started = true;
        self.progress.directories += 1;
        self.update.directories.push(path.to_path_buf());
        if first {
            self.flush();
        } else {
            self.flush_if_due();
        }
    }

    fn entry(&mut self, entry: MediaEntry) {
        self.progress.files += 1;
        if let Some(collected) = &mut self.collected {
            collected.push(entry.clone());
        }
        self.update.entries.push(entry);
        if !self.first_entry_sent {
            self.first_entry_sent = true;
            self.flush();
        } else {
            self.flush_if_due();
        }
        #[cfg(test)]
        if self
            .gate
            .as_ref()
            .is_some_and(|gate| gate.after_entries == self.progress.files)
        {
            let gate = self.gate.take().expect("checked above");
            self.flush();
            let _ = gate.reached.send(());
            let _ = gate.release.recv_timeout(Duration::from_secs(10));
        }
    }
}

impl StreamPublisher<'_> {
    fn flush_if_due(&mut self) {
        if self
            .last_flush
            .is_none_or(|last| last.elapsed() >= STREAM_FLUSH_INTERVAL)
        {
            self.flush();
        }
    }

    fn flush(&mut self) {
        self.last_flush = Some(Instant::now());
        if self.read_epoch.load(Ordering::Acquire) != self.epoch {
            return;
        }
        let update = std::mem::take(&mut self.update);
        let mut results = self
            .results
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = match &mut results.stream {
            Some(slot) if slot.generation == self.generation => slot,
            stale => stale.insert(MediaStreamUpdate {
                generation: self.generation,
                ..MediaStreamUpdate::default()
            }),
        };
        slot.started |= update.started;
        if update.provisional.is_some() {
            slot.provisional = update.provisional;
        }
        slot.entries.extend(update.entries);
        slot.directories.extend(update.directories);
        slot.progress = self.progress;
        if update.completion.is_some() {
            slot.completion = update.completion;
        }
        drop(results);
        let _ = self.wake.try_send(());
        (self.repaint)();
    }

    fn complete(&mut self, completion: Result<StreamCompletion, StreamFailure>) {
        self.update.completion = Some(completion);
        self.flush();
    }
}

/// Reads EXIF capture times for a time sort that is already shown, then
/// reports the refined order if it differs. Runs on its own thread so it
/// delays neither scans nor live refreshes, and pauses while the window is
/// inactive.
struct Refiner {
    handle: RefineHandle,
    wake_rx: Receiver<()>,
    result_wake_tx: Sender<()>,
    results: Arc<Mutex<PendingResults>>,
    suspended: Arc<AtomicBool>,
    repaint: Arc<dyn Fn() + Send + Sync>,
}

impl Refiner {
    fn run(self) {
        while self.wake_rx.recv().is_ok() {
            let Some(request) = self
                .handle
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            else {
                continue;
            };
            let epoch = &self.handle.epoch;
            let request_epoch = request.epoch;
            let cancelled = || {
                loop {
                    if epoch.load(Ordering::Acquire) != request_epoch {
                        return true;
                    }
                    if !self.suspended.load(Ordering::Acquire) {
                        return false;
                    }
                    thread::sleep(STREAM_PAUSE_POLL);
                }
            };
            let Some(refinement) = refine_time_sort(request, &cancelled) else {
                continue;
            };
            let mut results = self
                .results
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            results.refined = Some(RefreshResult::Refined(refinement));
            drop(results);
            let _ = self.result_wake_tx.try_send(());
            (self.repaint)();
        }
    }
}

fn refine_time_sort(
    request: RefineRequest,
    cancelled: &(impl Fn() -> bool + Sync),
) -> Option<TimeSortRefinement> {
    let RefineRequest {
        generation,
        sort_mode,
        entries,
        ..
    } = request;
    let mut entries = entries;
    if !read_sort_exif_parallel(&mut entries, cancelled) {
        return None;
    }
    let updates = entries
        .iter()
        .filter(|entry| entry.media_kind.is_image())
        .map(|entry| ExifUpdate {
            path: entry.path.clone(),
            file_len: entry.file_len,
            modified: entry.modified,
            exif_date: entry.exif_date,
            exif_orientation: entry.exif_orientation,
        })
        .collect();
    let shown = entries
        .iter()
        .map(|entry| entry.path.clone())
        .collect::<Vec<_>>();
    // Every image is attempted now, so this reads nothing more.
    if !sorter::sort_entries_cancellable(&mut entries, sort_mode, None, cancelled) {
        return None;
    }
    let refined = entries
        .into_iter()
        .map(|entry| entry.path)
        .collect::<Vec<_>>();
    Some(TimeSortRefinement {
        generation,
        sort_mode,
        updates,
        order: (refined != shown).then_some(refined),
    })
}

/// Read EXIF capture times for every not-yet-attempted image on a few
/// dedicated threads. Returns `false` if cancelled.
fn read_sort_exif_parallel(
    entries: &mut [MediaEntry],
    cancelled: &(impl Fn() -> bool + Sync),
) -> bool {
    let next = AtomicUsize::new(0);
    let slots = entries.iter_mut().map(Mutex::new).collect::<Vec<_>>();
    let threads = EXIF_REFINE_THREADS.min(slots.len()).max(1);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(index) else {
                        break;
                    };
                    if cancelled() {
                        break;
                    }
                    let mut entry = slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    metadata::enrich_entries_for_time_sort_cancellable(
                        std::slice::from_mut(&mut **entry),
                        &|| false,
                    );
                }
            });
        }
    });
    !cancelled()
}

fn publish_result(result: RefreshResult, wake_tx: &Sender<()>, pending: &Mutex<PendingResults>) {
    let mut pending = pending
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match &result {
        RefreshResult::Read { .. } => pending.read = Some(result),
        RefreshResult::Media { .. } => pending.media = Some(result),
        RefreshResult::Browser { .. } => pending.browser = Some(result),
        RefreshResult::Refined(_) => pending.refined = Some(result),
        RefreshResult::Stream(_) => unreachable!("streamed updates merge in StreamPublisher"),
    }
    drop(pending);
    let _ = wake_tx.try_send(());
}

fn scan_media(
    scope: &MediaRefreshScope,
    locale: Option<&str>,
    cancelled: &impl Fn() -> bool,
) -> anyhow::Result<Option<ScanOutput>> {
    match scope {
        MediaRefreshScope::Directory(options) => {
            scan_directory_cancellable(options, locale, cancelled)
        }
        MediaRefreshScope::SelectedFiles { files, extensions } => Ok(scan_files_cancellable(
            files, extensions, cancelled,
        )?
        .map(|entries| ScanOutput {
            entries,
            directories: Vec::new(),
        })),
    }
}

#[cfg(test)]
pub(crate) fn prepare_media_refresh(
    old: Vec<MediaEntry>,
    fresh: Vec<MediaEntry>,
    sort_mode: SortMode,
    locale: Option<&str>,
) -> MediaRefreshOutput {
    prepare_media_refresh_cancellable(old, fresh, sort_mode, locale, &|| false)
        .expect("refresh preparation with cancellation disabled cannot be cancelled")
}

fn prepare_media_refresh_cancellable(
    old: Vec<MediaEntry>,
    fresh: Vec<MediaEntry>,
    sort_mode: SortMode,
    locale: Option<&str>,
    cancelled: &impl Fn() -> bool,
) -> Option<MediaRefreshOutput> {
    if cancelled() {
        return None;
    }
    let mut old_by_path = HashMap::with_capacity(old.len());
    for entry in &old {
        if cancelled() {
            return None;
        }
        old_by_path.insert(entry.path.as_path(), entry);
    }
    let mut fresh_paths = HashSet::with_capacity(fresh.len());
    for entry in &fresh {
        if cancelled() {
            return None;
        }
        fresh_paths.insert(entry.path.clone());
    }
    let mut unchanged_paths = HashSet::new();
    let mut invalidated_paths = HashSet::new();
    for entry in &old {
        if cancelled() {
            return None;
        }
        if !fresh_paths.contains(&entry.path) {
            invalidated_paths.insert(entry.path.clone());
        }
    }
    let removed = invalidated_paths.len();
    let mut added = 0;
    let mut updated = 0;
    let mut next_order = old
        .iter()
        .map(|entry| entry.discovered_order)
        .max()
        .map_or(0, |order| order.saturating_add(1));
    let mut entries = Vec::with_capacity(fresh.len());

    for mut entry in fresh {
        if cancelled() {
            return None;
        }
        match old_by_path.get(entry.path.as_path()) {
            Some(previous) if same_scanned_file(previous, &entry) => {
                unchanged_paths.insert(entry.path.clone());
                entries.push((*previous).clone());
            }
            Some(previous) => {
                entry.discovered_order = previous.discovered_order;
                invalidated_paths.insert(entry.path.clone());
                updated += 1;
                entries.push(entry);
            }
            None => {
                entry.discovered_order = next_order;
                next_order = next_order.saturating_add(1);
                added += 1;
                entries.push(entry);
            }
        }
    }

    let mut output = MediaRefreshOutput {
        entries,
        directories: Vec::new(),
        unchanged_paths,
        invalidated_paths,
        added,
        removed,
        updated,
    };
    if output.changed()
        && !sorter::sort_entries_cancellable(&mut output.entries, sort_mode, locale, cancelled)
    {
        return None;
    }
    (!cancelled()).then_some(output)
}

pub(crate) fn same_scanned_file(left: &MediaEntry, right: &MediaEntry) -> bool {
    left.file_len == right.file_len
        && left.modified == right.modified
        && left.media_kind == right.media_kind
}

#[cfg(test)]
mod tests {
    #[test]
    fn metadata_read_rejects_changed_identity_and_enriches_current_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("synthetic.jpg");
        image::RgbImage::new(8, 8).save(&path).unwrap();
        let mut entries =
            crate::scanner::scan_files(std::slice::from_ref(&path), &["jpg".to_owned()]).unwrap();
        let entry = entries.remove(0);
        let enriched = read_entry_metadata(entry.clone(), &|| false)
            .unwrap()
            .expect("expected enriched metadata");
        assert_eq!(enriched.dimensions, Some((8, 8)));
        std::fs::write(path, b"changed").unwrap();
        assert!(read_entry_metadata(entry, &|| false).is_err());
    }

    use super::*;
    use crate::state::{ImageKind, MediaKind};
    use std::{cell::Cell, ffi::OsString, fs};
    use tempfile::tempdir;

    #[test]
    fn worker_scans_media_without_blocking_the_caller() {
        let temp = tempdir().unwrap();
        fs::write(temp.path().join("image.jpg"), b"image").unwrap();
        let service = RefreshService::new(Arc::new(AtomicBool::new(false)), || {});
        let scope = MediaRefreshScope::Directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        });

        service.request_media(7, scope.clone(), Vec::new(), SortMode::Discovered, None);
        let deadline = Instant::now() + Duration::from_secs(5);
        let result = loop {
            if let Some(result) = service.drain().pop() {
                break result;
            }
            assert!(Instant::now() < deadline, "timed out waiting for refresh");
            thread::sleep(Duration::from_millis(10));
        };

        match result {
            RefreshResult::Media {
                generation,
                scope: returned_scope,
                result,
                ..
            } => {
                assert_eq!(generation, 7);
                assert_eq!(returned_scope, scope);
                assert_eq!(result.unwrap().entries.len(), 1);
            }
            _ => panic!("expected media refresh"),
        }
    }

    #[test]
    fn suspended_worker_drops_refresh_without_publishing_a_result() {
        let temp = tempdir().unwrap();
        fs::write(temp.path().join("image.jpg"), b"image").unwrap();
        let suspended = Arc::new(AtomicBool::new(true));
        let service = RefreshService::new(Arc::clone(&suspended), || {});
        let scope = MediaRefreshScope::Directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: true,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        });

        service.request_media(1, scope, Vec::new(), SortMode::Discovered, None);
        thread::sleep(Duration::from_millis(50));

        assert!(service.drain().is_empty());
    }

    #[test]
    fn refresh_reconciliation_stops_cooperatively_when_cancelled() {
        let old = vec![media_entry("old.jpg", 0)];
        let fresh = vec![media_entry("new.jpg", 0)];
        let checks = Cell::new(0);
        let cancelled = || {
            let next = checks.get() + 1;
            checks.set(next);
            next >= 3
        };

        let result =
            prepare_media_refresh_cancellable(old, fresh, SortMode::Discovered, None, &cancelled);

        assert!(result.is_none());
        assert!(checks.get() >= 3);
    }

    #[test]
    fn latest_media_result_replaces_older_undrained_result() {
        let (wake_tx, wake_rx) = flume::bounded(1);
        let pending = Mutex::new(PendingResults::default());
        let scope = MediaRefreshScope::SelectedFiles {
            files: Vec::new(),
            extensions: Vec::new(),
        };
        for generation in [1, 2] {
            publish_result(
                RefreshResult::Media {
                    generation,
                    scope: scope.clone(),
                    sort_mode: SortMode::Discovered,
                    result: Ok(MediaRefreshOutput {
                        entries: Vec::new(),
                        directories: Vec::new(),
                        unchanged_paths: HashSet::new(),
                        invalidated_paths: HashSet::new(),
                        added: 0,
                        removed: 0,
                        updated: 0,
                    }),
                },
                &wake_tx,
                &pending,
            );
        }

        assert!(wake_rx.try_recv().is_ok());
        assert!(wake_rx.try_recv().is_err());
        let result = pending.lock().unwrap().media.take().unwrap();
        assert!(matches!(result, RefreshResult::Media { generation: 2, .. }));
    }

    #[test]
    fn reconciliation_preserves_enrichment_and_order_for_unchanged_entries() {
        let mut old = media_entry("existing.jpg", 7);
        old.file_len = 12;
        old.dimensions = Some((1920, 1080));
        old.dimensions_attempted = true;
        let mut fresh = old.clone();
        fresh.discovered_order = 0;
        fresh.dimensions = None;
        fresh.dimensions_attempted = false;
        let added = media_entry("new.jpg", 0);

        let result =
            prepare_media_refresh(vec![old], vec![fresh, added], SortMode::Discovered, None);

        assert_eq!(result.added, 1);
        assert_eq!(result.updated, 0);
        assert_eq!(result.entries[0].discovered_order, 7);
        assert_eq!(result.entries[0].dimensions, Some((1920, 1080)));
        assert_eq!(result.entries[1].discovered_order, 8);
    }

    #[test]
    fn time_sort_refinement_reports_an_order_only_when_exif_changes_it() {
        let at = |secs| Some(SystemTime::UNIX_EPOCH + Duration::from_secs(secs));
        let entries = |exif: [Option<SystemTime>; 3]| {
            ["a.jpg", "b.jpg", "c.jpg"]
                .into_iter()
                .zip(exif)
                .enumerate()
                .map(|(order, (name, exif_date))| {
                    let mut entry = media_entry(name, order);
                    entry.modified = at(100 - order as u64);
                    // A known capture time needs no read.
                    entry.exif_date = exif_date;
                    entry
                })
                .collect::<Vec<_>>()
        };
        let refine = |entries| {
            refine_time_sort(
                RefineRequest {
                    generation: 3,
                    epoch: 0,
                    sort_mode: SortMode::Newest,
                    entries,
                },
                &|| false,
            )
            .unwrap()
        };

        // Filesystem times already agree with capture times.
        let unchanged = refine(entries([at(30), at(20), at(10)]));
        assert_eq!(unchanged.generation, 3);
        assert_eq!(unchanged.order, None);
        assert_eq!(unchanged.updates.len(), 3);

        let refined = refine(entries([at(10), at(30), at(20)]));
        assert_eq!(
            refined.order,
            Some(vec![
                PathBuf::from("b.jpg"),
                PathBuf::from("c.jpg"),
                PathBuf::from("a.jpg"),
            ])
        );
    }

    #[test]
    fn time_sort_refinement_stops_when_cancelled() {
        let entries = (0..50)
            .map(|order| media_entry(&format!("{order}.jpg"), order))
            .collect();
        let request = RefineRequest {
            generation: 1,
            epoch: 0,
            sort_mode: SortMode::Oldest,
            entries,
        };
        assert!(refine_time_sort(request, &|| true).is_none());
    }

    fn media_entry(name: &str, discovered_order: usize) -> MediaEntry {
        MediaEntry {
            path: PathBuf::from(name),
            file_name: OsString::from(name),
            display_name: name.to_owned(),
            extension: Some("jpg".to_owned()),
            file_len: 0,
            created: None,
            modified: None,
            discovered_order,
            dimensions: None,
            media_kind: MediaKind::Image(ImageKind::Jpeg),
            exif_date: None,
            exif_orientation: None,
            dimensions_attempted: false,
            exif_attempted: false,
        }
    }
}
