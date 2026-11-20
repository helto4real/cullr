use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, SystemTime},
};

use anyhow::{Context, Result};
use flume::{Receiver, Sender};
use notify::{
    Config as NotifyConfig, Event, EventKind, PollWatcher, RecommendedWatcher, RecursiveMode,
    Watcher,
    event::{AccessKind, AccessMode, CreateKind, ModifyKind, RemoveKind},
};

const WATCH_DEBOUNCE: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WatchPath {
    pub path: PathBuf,
    pub recursive: bool,
}

impl WatchPath {
    pub fn new(path: PathBuf, recursive: bool) -> Self {
        Self { path, recursive }
    }

    fn recursive_mode(&self) -> RecursiveMode {
        if self.recursive {
            RecursiveMode::Recursive
        } else {
            RecursiveMode::NonRecursive
        }
    }
}

#[derive(Debug)]
pub enum WatchMessage {
    Changed(Vec<ChangedPath>),
    Rescan,
    Error(String),
}

/// A settled change. `is_dir` is set when the event said the path is a
/// folder or the path is a folder now, so a listener can tell folder changes
/// (which always matter to a recursive view) from non-media files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangedPath {
    pub path: PathBuf,
    pub is_dir: bool,
}

/// Outcome of the most recent watch registration, read by the UI.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WatchStatus {
    /// The native watcher failed and polling took over.
    pub polling: bool,
    /// The first failure of the latest registration, if any.
    pub error: Option<String>,
    /// How many paths are currently watched.
    pub watched: usize,
    /// A replacement asked for a rescan of newly watched folders, and some
    /// were added. Changes made before their watch existed may have been
    /// missed, so the listener should refresh once.
    pub rescan_needed: bool,
    /// Every request up to this revision has been applied.
    pub applied_revision: u64,
}

/// Watches media folders. Registering a watch can walk a whole tree (inotify
/// recursion, polling's initial scan), so registration runs on its own thread:
/// [`MediaWatcher::replace_paths`] and [`MediaWatcher::add_paths`] only queue
/// work, the newest replacement wins, and the result is published as a
/// [`WatchStatus`].
pub struct MediaWatcher {
    receiver: Receiver<()>,
    pending: Arc<Mutex<PendingMessages>>,
    registrar: Arc<RegistrarShared>,
    registrar_wake: Sender<()>,
    status_seen: AtomicU64,
}

#[derive(Default)]
struct PendingMessages {
    paths: HashMap<PathBuf, bool>,
    force_rescan: bool,
    errors: Vec<String>,
}

#[derive(Default)]
struct RawMessages {
    dirty: HashMap<PathBuf, SettleRequirement>,
    ready: HashSet<PathBuf>,
    /// Paths an event reported as folders.
    directories: HashSet<PathBuf>,
    force_rescan: bool,
    errors: Vec<String>,
}

struct RegistrarShared {
    queue: Mutex<RegistrationQueue>,
    /// Bumped by every request, under the queue lock.
    revision: AtomicU64,
    status: Mutex<WatchStatus>,
    status_version: AtomicU64,
    /// What the registrar has registered, mirrored for tests.
    #[cfg(test)]
    watched: Mutex<HashSet<WatchPath>>,
}

#[derive(Default)]
struct RegistrationQueue {
    replace: Option<Replacement>,
    add: Vec<WatchPath>,
    #[cfg(test)]
    block: Option<(Sender<()>, Receiver<()>)>,
}

struct Replacement {
    paths: HashSet<WatchPath>,
    rescan_new: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettleRequirement {
    StableMetadata,
    CloseWrite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventDisposition {
    Ignore,
    Dirty(SettleRequirement),
    Ready,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

struct SettlingPath {
    requirement: SettleRequirement,
    stamp: Option<FileStamp>,
}

enum WatchBackend {
    Native(RecommendedWatcher),
    Polling(PollWatcher),
}

impl WatchBackend {
    fn watcher(&mut self) -> &mut dyn Watcher {
        match self {
            Self::Native(watcher) => watcher,
            Self::Polling(watcher) => watcher,
        }
    }

    fn is_polling(&self) -> bool {
        matches!(self, Self::Polling(_))
    }
}

impl MediaWatcher {
    pub fn new(repaint: impl Fn() + Send + Sync + 'static) -> Result<Self> {
        let (sender, receiver) = flume::bounded(1);
        let pending = Arc::new(Mutex::new(PendingMessages::default()));
        let raw_pending = Arc::new(Mutex::new(RawMessages::default()));
        let (debounce_sender, debounce_receiver) = flume::bounded(1);
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(repaint);
        spawn_debouncer(
            debounce_receiver,
            raw_pending.clone(),
            sender.clone(),
            pending.clone(),
            repaint.clone(),
        );
        let native_handler = event_handler(
            debounce_sender.clone(),
            raw_pending.clone(),
            native_close_write_reliable(),
        );
        let backend = match RecommendedWatcher::new(native_handler, NotifyConfig::default()) {
            Ok(watcher) => WatchBackend::Native(watcher),
            Err(native_error) => {
                tracing::warn!(%native_error, "native filesystem watcher unavailable; using polling");
                polling_backend(&debounce_sender, &raw_pending)
                    .context("failed to initialize native or polling filesystem watcher")?
            }
        };
        let registrar = Arc::new(RegistrarShared {
            queue: Mutex::new(RegistrationQueue::default()),
            revision: AtomicU64::new(0),
            status: Mutex::new(WatchStatus {
                polling: backend.is_polling(),
                ..WatchStatus::default()
            }),
            status_version: AtomicU64::new(0),
            #[cfg(test)]
            watched: Mutex::new(HashSet::new()),
        });
        let (registrar_wake, registrar_wake_rx) = flume::bounded(1);
        let worker = Registrar {
            backend,
            current: HashSet::new(),
            shared: Arc::clone(&registrar),
            debounce_sender,
            raw_pending,
            repaint,
        };
        thread::Builder::new()
            .name("cullr-watch-register".to_owned())
            .spawn(move || worker.run(registrar_wake_rx))
            .context("failed to start filesystem watch registration")?;

        Ok(Self {
            receiver,
            pending,
            registrar,
            registrar_wake,
            status_seen: AtomicU64::new(0),
        })
    }

    /// Watch exactly `paths`, replacing any earlier set, without blocking.
    /// With `rescan_new`, the status asks for one rescan if folders that were
    /// not watched before had to be added.
    pub fn replace_paths(&self, paths: impl IntoIterator<Item = WatchPath>, rescan_new: bool) {
        let paths = normalized_paths(paths);
        let mut queue = self.registrar.queue();
        // Bumped under the queue lock, so a revision the registrar reads is
        // always already in the queue it takes.
        self.registrar.revision.fetch_add(1, Ordering::AcqRel);
        queue.add.clear();
        queue.replace = Some(Replacement { paths, rescan_new });
        drop(queue);
        let _ = self.registrar_wake.try_send(());
    }

    /// Additionally watch `paths`, without blocking. Used while a scan is
    /// still discovering folders; a later replacement supersedes it.
    pub fn add_paths(&self, paths: impl IntoIterator<Item = WatchPath>) {
        let mut queue = self.registrar.queue();
        let before = queue.add.len();
        queue.add.extend(paths);
        if queue.add.len() == before {
            return;
        }
        self.registrar.revision.fetch_add(1, Ordering::AcqRel);
        drop(queue);
        let _ = self.registrar_wake.try_send(());
    }

    /// The registration status, if it changed since the last call.
    pub fn take_status(&self) -> Option<WatchStatus> {
        let version = self.registrar.status_version.load(Ordering::Acquire);
        if self.status_seen.swap(version, Ordering::AcqRel) == version {
            return None;
        }
        let mut status = self.registrar.status();
        let snapshot = status.clone();
        status.rescan_needed = false;
        Some(snapshot)
    }

    pub fn drain(&self) -> Vec<WatchMessage> {
        if self.receiver.try_recv().is_err() {
            return Vec::new();
        }
        self.take_pending()
    }

    fn take_pending(&self) -> Vec<WatchMessage> {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut messages = Vec::new();
        if !pending.paths.is_empty() {
            messages.push(WatchMessage::Changed(
                pending
                    .paths
                    .drain()
                    .map(|(path, is_dir)| ChangedPath { path, is_dir })
                    .collect(),
            ));
        }
        if std::mem::take(&mut pending.force_rescan) {
            messages.push(WatchMessage::Rescan);
        }
        messages.extend(pending.errors.drain(..).map(WatchMessage::Error));
        messages
    }

    pub fn is_polling(&self) -> bool {
        self.registrar.status().polling
    }

    /// Stall the next registration until the returned sender fires, so tests
    /// can prove registration never blocks the caller.
    #[cfg(test)]
    pub(crate) fn block_next_registration(&self) -> (Receiver<()>, Sender<()>) {
        let (started_tx, started_rx) = flume::bounded(1);
        let (release_tx, release_rx) = flume::bounded(1);
        self.registrar.queue().block = Some((started_tx, release_rx));
        (started_rx, release_tx)
    }

    /// Publish `status` as if the registrar had produced it.
    #[cfg(test)]
    pub(crate) fn inject_status(&self, status: WatchStatus) {
        *self.registrar.status() = status;
        self.registrar.status_version.fetch_add(1, Ordering::AcqRel);
    }

    /// How many registration requests have been queued.
    #[cfg(test)]
    pub(crate) fn request_count(&self) -> u64 {
        self.registrar.revision.load(Ordering::Acquire)
    }

    /// The paths currently registered with the backend.
    #[cfg(test)]
    pub(crate) fn watched_paths(&self) -> HashSet<WatchPath> {
        self.registrar.watched.lock().unwrap().clone()
    }

    /// Wait until every request made so far has been applied.
    #[cfg(test)]
    pub(crate) fn wait_until_registered(&self) -> WatchStatus {
        let target = self.registrar.revision.load(Ordering::Acquire);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let status = self.registrar.status().clone();
            if status.applied_revision >= target {
                return status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "watch registration did not finish"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }
}

impl RegistrarShared {
    fn queue(&self) -> std::sync::MutexGuard<'_, RegistrationQueue> {
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn status(&self) -> std::sync::MutexGuard<'_, WatchStatus> {
        self.status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Owns the notify backend; every `watch` and `unwatch` happens here.
struct Registrar {
    backend: WatchBackend,
    current: HashSet<WatchPath>,
    shared: Arc<RegistrarShared>,
    debounce_sender: Sender<()>,
    raw_pending: Arc<Mutex<RawMessages>>,
    repaint: Arc<dyn Fn() + Send + Sync>,
}

enum WatchOutcome {
    Watched,
    /// The folder disappeared before it could be watched. Its parent's watch
    /// reports the removal, so this is not a failure.
    Gone,
    Failed(String),
}

impl Registrar {
    fn run(mut self, wake: Receiver<()>) {
        while wake.recv().is_ok() {
            loop {
                let (revision, replace, add) = {
                    let mut queue = self.shared.queue();
                    #[cfg(test)]
                    if let Some((started, release)) = queue.block.take() {
                        drop(queue);
                        let _ = started.send(());
                        let _ = release.recv_timeout(Duration::from_secs(10));
                        queue = self.shared.queue();
                    }
                    (
                        self.shared.revision.load(Ordering::Acquire),
                        queue.replace.take(),
                        std::mem::take(&mut queue.add),
                    )
                };
                if replace.is_none() && add.is_empty() {
                    break;
                }
                let mut error = None;
                let mut rescan_needed = false;
                if let Some(replace) = replace {
                    let (complete, added) = self.apply_replacement(&replace.paths, &mut error);
                    rescan_needed = complete && replace.rescan_new && added;
                }
                for watch in add {
                    if self.superseded() {
                        break;
                    }
                    if !self.current.contains(&watch) {
                        self.watch(watch, &mut error);
                    }
                }
                #[cfg(test)]
                {
                    *self.shared.watched.lock().unwrap() = self.current.clone();
                }
                let mut status = self.shared.status();
                status.polling = self.backend.is_polling();
                status.watched = self.current.len();
                status.error = error;
                status.rescan_needed |= rescan_needed;
                status.applied_revision = revision;
                drop(status);
                self.shared.status_version.fetch_add(1, Ordering::AcqRel);
                (self.repaint)();
            }
        }
    }

    /// A newer replacement was queued after this one started.
    fn superseded(&self) -> bool {
        self.shared.queue().replace.is_some()
    }

    /// Returns whether the replacement finished and whether it added paths.
    fn apply_replacement(
        &mut self,
        next: &HashSet<WatchPath>,
        error: &mut Option<String>,
    ) -> (bool, bool) {
        let stale = self.current.difference(next).cloned().collect::<Vec<_>>();
        for watch in stale {
            if let Err(unwatch_error) = self.backend.watcher().unwatch(&watch.path) {
                // A deleted folder's watch is already gone.
                tracing::debug!(path = %watch.path.display(), %unwatch_error, "unwatch failed");
            }
            self.current.remove(&watch);
        }
        let mut added = false;
        let missing = next.difference(&self.current).cloned().collect::<Vec<_>>();
        for watch in missing {
            if self.superseded() {
                return (false, added);
            }
            added |= self.watch(watch, error);
        }
        (true, added)
    }

    /// Watch one path, switching to polling if the native watcher fails.
    /// Returns whether the path is now watched.
    fn watch(&mut self, watch: WatchPath, error: &mut Option<String>) -> bool {
        match watch_outcome(&mut self.backend, &watch) {
            WatchOutcome::Watched => {
                self.current.insert(watch);
                return true;
            }
            WatchOutcome::Gone => return false,
            WatchOutcome::Failed(native_error) if !self.backend.is_polling() => {
                tracing::warn!(%native_error, "native path watch failed; switching to polling");
                match polling_backend(&self.debounce_sender, &self.raw_pending) {
                    Ok(polling) => {
                        // The old backend's watches die with it; polling
                        // starts from nothing and re-adds what was watched.
                        self.backend = polling;
                        let previous = std::mem::take(&mut self.current);
                        for watch in previous {
                            if self.superseded() {
                                break;
                            }
                            self.watch(watch, error);
                        }
                        return self.watch(watch, error);
                    }
                    Err(polling_error) => {
                        error.get_or_insert(format!(
                            "{native_error}; polling fallback unavailable: {polling_error:#}"
                        ));
                    }
                }
            }
            WatchOutcome::Failed(polling_error) => {
                error.get_or_insert(polling_error);
            }
        }
        false
    }
}

fn watch_outcome(backend: &mut WatchBackend, watch: &WatchPath) -> WatchOutcome {
    match backend.watcher().watch(&watch.path, watch.recursive_mode()) {
        Ok(()) => WatchOutcome::Watched,
        Err(error) => {
            let not_found = matches!(&error.kind, notify::ErrorKind::PathNotFound)
                || matches!(&error.kind, notify::ErrorKind::Io(io) if io.kind() == std::io::ErrorKind::NotFound);
            if not_found || !watch.path.is_dir() {
                WatchOutcome::Gone
            } else {
                WatchOutcome::Failed(format!("failed to watch {}: {error}", watch.path.display()))
            }
        }
    }
}

fn polling_backend(
    debounce_sender: &Sender<()>,
    raw_pending: &Arc<Mutex<RawMessages>>,
) -> Result<WatchBackend> {
    let notify_config = NotifyConfig::default().with_poll_interval(Duration::from_secs(2));
    let handler = event_handler(debounce_sender.clone(), raw_pending.clone(), false);
    let watcher = PollWatcher::new(handler, notify_config)
        .context("failed to initialize polling filesystem watcher")?;
    Ok(WatchBackend::Polling(watcher))
}

/// One watch per path, recursive if any request for that path was. Linear in
/// the number of paths: a recursive view on Linux passes one per scanned
/// folder, and this runs on the caller's (UI) thread.
fn normalized_paths(paths: impl IntoIterator<Item = WatchPath>) -> HashSet<WatchPath> {
    let mut recursive_by_path = HashMap::<PathBuf, bool>::new();
    for watch in paths {
        *recursive_by_path.entry(watch.path).or_default() |= watch.recursive;
    }
    recursive_by_path
        .into_iter()
        .map(|(path, recursive)| WatchPath::new(path, recursive))
        .collect()
}

fn send_raw_result(
    sender: &Sender<()>,
    pending: &Mutex<RawMessages>,
    result: notify::Result<Event>,
    close_write_reliable: bool,
) {
    let mut pending = pending
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut changed = false;
    match result {
        Ok(event) if event.need_rescan() => {
            pending.force_rescan = true;
            changed = true;
        }
        Ok(event) => match event_disposition(&event.kind, close_write_reliable) {
            EventDisposition::Ignore => {}
            EventDisposition::Dirty(requirement) => {
                changed = !event.paths.is_empty();
                if is_folder_event(&event.kind) {
                    pending.directories.extend(event.paths.iter().cloned());
                }
                for path in event.paths {
                    pending.ready.remove(&path);
                    pending
                        .dirty
                        .entry(path)
                        .and_modify(|current| {
                            if requirement == SettleRequirement::CloseWrite {
                                *current = requirement;
                            }
                        })
                        .or_insert(requirement);
                }
            }
            EventDisposition::Ready => {
                changed = !event.paths.is_empty();
                if is_folder_event(&event.kind) {
                    pending.directories.extend(event.paths.iter().cloned());
                }
                for path in event.paths {
                    pending.dirty.remove(&path);
                    pending.ready.insert(path);
                }
            }
        },
        Err(error) => {
            pending.errors.push(error.to_string());
            changed = true;
        }
    }
    drop(pending);
    if changed {
        let _ = sender.try_send(());
    }
}

fn is_folder_event(kind: &EventKind) -> bool {
    matches!(
        kind,
        EventKind::Create(CreateKind::Folder) | EventKind::Remove(RemoveKind::Folder)
    )
}

fn event_handler(
    sender: Sender<()>,
    pending: Arc<Mutex<RawMessages>>,
    close_write_reliable: bool,
) -> impl FnMut(notify::Result<Event>) + Send + 'static {
    move |result| {
        send_raw_result(&sender, &pending, result, close_write_reliable);
    }
}

fn event_disposition(kind: &EventKind, close_write_reliable: bool) -> EventDisposition {
    match kind {
        EventKind::Access(AccessKind::Close(AccessMode::Write)) => EventDisposition::Ready,
        EventKind::Access(_) => EventDisposition::Ignore,
        EventKind::Remove(_) | EventKind::Modify(ModifyKind::Name(_)) => EventDisposition::Ready,
        EventKind::Create(CreateKind::Folder) => EventDisposition::Ready,
        EventKind::Create(_) | EventKind::Modify(ModifyKind::Data(_)) => {
            EventDisposition::Dirty(if close_write_reliable {
                SettleRequirement::CloseWrite
            } else {
                SettleRequirement::StableMetadata
            })
        }
        EventKind::Modify(ModifyKind::Metadata(_))
        | EventKind::Modify(ModifyKind::Any | ModifyKind::Other)
        | EventKind::Any
        | EventKind::Other => EventDisposition::Dirty(SettleRequirement::StableMetadata),
    }
}

fn native_close_write_reliable() -> bool {
    cfg!(any(target_os = "linux", target_os = "android"))
}

fn spawn_debouncer(
    receiver: Receiver<()>,
    raw_pending: Arc<Mutex<RawMessages>>,
    sender: Sender<()>,
    pending: Arc<Mutex<PendingMessages>>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    thread::Builder::new()
        .name("cullr-watch-debounce".to_owned())
        .spawn(move || {
            let mut settling = HashMap::<PathBuf, SettlingPath>::new();
            loop {
                let received_event = if settling.is_empty() {
                    receiver.recv().map(|()| true).map_err(|_| ())
                } else {
                    match receiver.recv_timeout(WATCH_DEBOUNCE) {
                        Ok(()) => Ok(true),
                        Err(flume::RecvTimeoutError::Timeout) => Ok(false),
                        Err(flume::RecvTimeoutError::Disconnected) => Err(()),
                    }
                };
                let Ok(received_event) = received_event else {
                    break;
                };
                if received_event {
                    while receiver.recv_timeout(WATCH_DEBOUNCE).is_ok() {}
                }

                let raw = {
                    let mut raw = raw_pending
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    std::mem::take(&mut *raw)
                };
                for path in &raw.ready {
                    settling.remove(path);
                }
                for (path, requirement) in raw.dirty {
                    if raw.ready.contains(&path) {
                        continue;
                    }
                    settling.insert(
                        path,
                        SettlingPath {
                            requirement,
                            stamp: None,
                        },
                    );
                }

                let mut ready_paths = raw.ready;
                settling.retain(|path, state| {
                    if state.requirement == SettleRequirement::CloseWrite {
                        return true;
                    }
                    match file_stamp(path) {
                        None => {
                            ready_paths.insert(path.clone());
                            false
                        }
                        Some(stamp) if state.stamp == Some(stamp) => {
                            ready_paths.insert(path.clone());
                            false
                        }
                        Some(stamp) => {
                            state.stamp = Some(stamp);
                            true
                        }
                    }
                });

                let ready_paths = ready_paths
                    .into_iter()
                    .map(|path| {
                        // Off the UI thread, so a stat is affordable here.
                        let is_dir = raw.directories.contains(&path)
                            || fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_dir());
                        (path, is_dir)
                    })
                    .collect::<Vec<_>>();
                let mut output = pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (path, is_dir) in ready_paths {
                    *output.paths.entry(path).or_default() |= is_dir;
                }
                output.force_rescan |= raw.force_rescan;
                output.errors.extend(raw.errors);
                let changed =
                    !output.paths.is_empty() || output.force_rescan || !output.errors.is_empty();
                drop(output);

                if changed {
                    let _ = sender.try_send(());
                    repaint();
                }
            }
        })
        .expect("failed to start filesystem watch debouncer");
}

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if metadata.is_dir() {
        return None;
    }
    Some(FileStamp {
        len: metadata.len(),
        modified: metadata.modified().ok(),
    })
}

pub fn path_is_within(path: &Path, root: &Path) -> bool {
    path == root || path.starts_with(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::Instant};
    use tempfile::tempdir;

    #[test]
    fn duplicate_paths_prefer_recursive_watch() {
        let root = PathBuf::from("/tmp/media");
        let paths = normalized_paths([
            WatchPath::new(root.clone(), false),
            WatchPath::new(root.clone(), true),
        ]);

        assert_eq!(paths, HashSet::from([WatchPath::new(root, true)]));
    }

    #[test]
    fn normalizing_many_folders_is_not_quadratic() {
        // One watch per scanned folder is normalized on the UI thread. A
        // quadratic pass took about 11 s for this many folders.
        let paths = (0..20_000)
            .map(|index| WatchPath::new(PathBuf::from(format!("/media/dir-{index:05}")), false));
        let started = Instant::now();

        let normalized = normalized_paths(paths);

        assert_eq!(normalized.len(), 20_000);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "normalizing took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn path_membership_accepts_root_and_descendants() {
        let root = Path::new("/tmp/media");
        assert!(path_is_within(root, root));
        assert!(path_is_within(
            Path::new("/tmp/media/nested/file.jpg"),
            root
        ));
        assert!(!path_is_within(Path::new("/tmp/elsewhere/file.jpg"), root));
    }

    #[test]
    fn event_disposition_waits_for_close_write_when_available() {
        use notify::event::{AccessKind, AccessMode, CreateKind, RemoveKind};

        assert_eq!(
            event_disposition(&EventKind::Access(AccessKind::Open(AccessMode::Read)), true,),
            EventDisposition::Ignore
        );
        assert_eq!(
            event_disposition(&EventKind::Create(CreateKind::File), true),
            EventDisposition::Dirty(SettleRequirement::CloseWrite)
        );
        assert_eq!(
            event_disposition(&EventKind::Create(CreateKind::File), false),
            EventDisposition::Dirty(SettleRequirement::StableMetadata)
        );
        assert_eq!(
            event_disposition(
                &EventKind::Access(AccessKind::Close(AccessMode::Write)),
                true,
            ),
            EventDisposition::Ready
        );
        assert_eq!(
            event_disposition(&EventKind::Remove(RemoveKind::File), true),
            EventDisposition::Ready
        );
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn native_watcher_does_not_publish_a_file_while_its_writer_is_open() {
        use std::{fs::OpenOptions, io::Write};

        let temp = tempdir().unwrap();
        let file = temp.path().join("slow.jpg");
        let watcher = MediaWatcher::new(|| {}).unwrap();
        if watcher.is_polling() {
            return;
        }
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), false)], false);
        watcher.wait_until_registered();

        let mut writer = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&file)
            .unwrap();
        writer.write_all(b"still being written").unwrap();
        writer.flush().unwrap();

        assert!(
            watcher.receiver.recv_timeout(WATCH_DEBOUNCE * 3).is_err(),
            "a live refresh was published before close-write"
        );

        drop(writer);
        wait_for_path(&watcher, &file);
    }

    #[test]
    fn watcher_reports_created_modified_and_removed_files() {
        let temp = tempdir().unwrap();
        let file = temp.path().join("live.jpg");
        let watcher = MediaWatcher::new(|| {}).unwrap();
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), false)], false);
        watcher.wait_until_registered();

        fs::write(&file, b"first").unwrap();
        wait_for_path(&watcher, &file);
        fs::write(&file, b"changed content").unwrap();
        wait_for_path(&watcher, &file);
        fs::remove_file(&file).unwrap();
        wait_for_path(&watcher, &file);
    }

    #[test]
    fn registration_runs_off_the_calling_thread() {
        let temp = tempdir().unwrap();
        let watcher = MediaWatcher::new(|| {}).unwrap();
        let (started, release) = watcher.block_next_registration();

        let start = Instant::now();
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), false)], false);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        // The registrar is stalled mid-request, yet queueing more returns at once.
        watcher.add_paths([WatchPath::new(temp.path().join("later"), false)]);
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), false)], false);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(watcher.registrar.status().applied_revision, 0);

        release.send(()).unwrap();
        let status = watcher.wait_until_registered();
        assert_eq!(status.watched, 1);
        assert_eq!(status.error, None);
    }

    #[test]
    fn a_folder_that_vanished_before_registration_is_not_an_error() {
        let temp = tempdir().unwrap();
        let watcher = MediaWatcher::new(|| {}).unwrap();
        watcher.replace_paths(
            [
                WatchPath::new(temp.path().to_path_buf(), false),
                WatchPath::new(temp.path().join("gone"), false),
            ],
            true,
        );

        let status = watcher.wait_until_registered();

        assert_eq!(status.error, None);
        assert_eq!(status.watched, 1);
        assert!(
            status.rescan_needed,
            "a newly watched folder asks for one rescan"
        );
        assert!(watcher.take_status().unwrap().rescan_needed);
        assert!(
            watcher.take_status().is_none(),
            "a status is reported once per change"
        );
    }

    #[test]
    fn rescan_is_requested_only_when_a_replacement_adds_folders() {
        let temp = tempdir().unwrap();
        let watcher = MediaWatcher::new(|| {}).unwrap();
        let root = WatchPath::new(temp.path().to_path_buf(), false);
        watcher.replace_paths([root.clone()], false);
        assert!(!watcher.wait_until_registered().rescan_needed);
        let _ = watcher.take_status();

        watcher.replace_paths([root], true);
        let status = watcher.wait_until_registered();

        assert!(!status.rescan_needed, "nothing new was watched");
    }

    #[test]
    fn created_folders_are_reported_as_folders() {
        let temp = tempdir().unwrap();
        let watcher = MediaWatcher::new(|| {}).unwrap();
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), false)], false);
        watcher.wait_until_registered();
        let folder = temp.path().join("new-folder");
        fs::create_dir(&folder).unwrap();

        let changed = wait_for_change(&watcher, &folder);

        assert!(changed.is_dir);
    }

    fn wait_for_change(watcher: &MediaWatcher, expected: &Path) -> ChangedPath {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let timeout = deadline.saturating_duration_since(Instant::now());
            if watcher.receiver.recv_timeout(timeout).is_err() {
                break;
            }
            for message in watcher.take_pending() {
                if let WatchMessage::Changed(paths) = message
                    && let Some(changed) =
                        paths.into_iter().find(|changed| changed.path == expected)
                {
                    return changed;
                }
            }
        }
        panic!("timed out waiting for {}", expected.display());
    }

    fn wait_for_path(watcher: &MediaWatcher, expected: &Path) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let timeout = deadline.saturating_duration_since(Instant::now());
            match watcher.receiver.recv_timeout(timeout) {
                Ok(()) => {
                    if watcher.take_pending().into_iter().any(|message| {
                        matches!(message, WatchMessage::Changed(paths) if paths.iter().any(|changed| changed.path == expected))
                    }) {
                        return;
                    }
                }
                Err(error) => panic!("timed out waiting for {}: {error}", expected.display()),
            }
        }
        panic!("timed out waiting for {}", expected.display());
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "benchmark: cargo test --release watcher::bench -- --ignored --nocapture"]
    fn bench_recursive_watch_registration() {
        let temp = tempfile::tempdir().unwrap();
        crate::scanner::bench::build_bench_tree(temp.path());
        let watcher = MediaWatcher::new(|| {}).unwrap();
        let start = Instant::now();
        watcher.replace_paths([WatchPath::new(temp.path().to_path_buf(), true)], false);
        let queued = start.elapsed();
        watcher.wait_until_registered();
        eprintln!("queueing the request took {queued:?} on the caller");
        eprintln!(
            "recursive watch registration (polling: {}): {:?}",
            watcher.is_polling(),
            start.elapsed()
        );

        // What a recursive view on Linux registers instead: one watch per
        // folder the scan listed.
        let folders = crate::scanner::scan_directory_cancellable(
            &crate::scanner::ScanOptions {
                root: temp.path().to_path_buf(),
                recursive: true,
                include_hidden: false,
                extensions: Vec::new(),
            },
            None,
            &|| false,
        )
        .unwrap()
        .unwrap()
        .directories;
        let watcher = MediaWatcher::new(|| {}).unwrap();
        let start = Instant::now();
        watcher.replace_paths(
            folders
                .iter()
                .map(|folder| WatchPath::new(folder.clone(), false)),
            false,
        );
        let status = watcher.wait_until_registered();
        eprintln!(
            "per-folder registration of {} folders (on the registrar thread): {:?}",
            status.watched,
            start.elapsed()
        );
    }
}
