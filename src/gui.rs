//! GPU-windowed frontend (`cullr-gui`).
//!
//! Replaces the terminal UI with a native window. Reuses the whole non-terminal
//! core — directory scanning, sorting, the delete queue, navigation/zoom state,
//! and the JPEG-accelerated decode pipeline. Images decode on worker threads,
//! for the size they are shown at, and upload as GPU textures. The GPU rescales
//! them while the window changes size; they are decoded again only once it has
//! settled at one that needs more pixels.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow};
use eframe::{DrawDevice, DrawDeviceChange, egui};
use indexmap::IndexSet;
use lru::LruCache;
#[cfg(target_os = "linux")]
use raw_window_handle::{HasDisplayHandle as _, RawDisplayHandle};

use crate::{
    browser::{
        BROWSER_DEFAULT_WIDTH, BROWSER_ROW_HEIGHT, browser_move_index, draw_browser_icon,
        draw_unsupported_file_message, left_elided_text, listed_directory_for_target,
        preferred_browser_index,
    },
    cli::{Cli, CliViewMode, RenderMode},
    clipboard::{FilePaster, ImageClipboard, ImageCopyResult, PasteResult, system_image_writer},
    decode::{DecodedImage, decode_memory_limit},
    decode_budget::{DecodeMemoryBudget, DecodeMemoryPermit},
    decode_media::decode_media,
    decode_queue::{Claim, DecodeQueue, Work},
    decode_size::{DecodeSize, Pane, capped_dimensions},
    delete,
    draw_controller::DrawController,
    draw_policy::{CpuReason, Decision, Event as DrawEvent},
    embedded_thumb::{self, EmbeddedThumb},
    gpu_monitor,
    refresh::{
        BrowserRefreshScope, MediaRefreshOutput, MediaRefreshScope, MediaStreamUpdate,
        MetadataResult, MetadataService, ReadJob, ReadOutput, RefreshResult, RefreshService,
        ScanProgress, StreamCompletion, StreamFailure, TimeSortRefinement, same_scanned_file,
    },
    scanner::{ScanOptions, scan_files},
    software_gl, sorter,
    state::{
        AppState, BrowserEntry, BrowserEntryKind, BrowserPaneFocus, BrowserState, ImageKind,
        MediaEntry, MediaKind, MediaMode, SortMode, ViewMode, ZoomMode,
    },
    thumb_fill,
    thumb_store::{self, Filled, Thumb, ThumbStore},
    video,
    vram::{self, PressureChange, VramMonitor, VramReading, VramShortfall},
    watcher::{ChangedPath, MediaWatcher, WatchMessage, WatchPath, WatchStatus, path_is_within},
};

#[cfg(test)]
use crate::refresh::prepare_media_refresh;

/// Long-edge cap for fit-to-window decodes, however large the window is.
const FIT_CAP: u32 = 3840;
const APP_IDENTITY: &str = concat!(env!("CARGO_PKG_NAME"), " ", env!("CARGO_PKG_VERSION"));
/// Long-edge cap for grid thumbnails.
const THUMB_CAP: u32 = 320;
/// How many media files around the current one to decode ahead in preview. The
/// preview cache is sized for this many worst-case textures plus the shown one.
const PREVIEW_PREFETCH: usize = 8;
/// Resident texture budgets. Entry caps guard bookkeeping while byte caps bound
/// the actual CPU/GPU footprint for unusually large media.
const PREVIEW_CACHE_ENTRIES: usize = 64;
const THUMB_CACHE_ENTRIES: usize = 1024;
const PREVIEW_CACHE_BYTES: usize = 512 * 1024 * 1024;
const THUMB_CACHE_BYTES: usize = 192 * 1024 * 1024;
/// Thumbnail budget while free VRAM is low. As with the normal budget, a grid
/// that needs more to fill the screen gets it; see `wanted_decodes`.
const THUMB_CACHE_PRESSURE_BYTES: usize = 64 * 1024 * 1024;
/// The largest a thumbnail texture can be: a square one.
const THUMB_MAX_BYTES: usize = (THUMB_CAP * THUMB_CAP * 4) as usize;
/// Decoded textures handed to egui per frame. egui uploads every texture a
/// frame creates before presenting it, so uploads are paced by bytes (a
/// screenful of thumbnails fits in one frame; a large preview gets a frame
/// to itself) and by the CPU time spent here. At least one result is taken
/// per frame, however large, so a big preview is never starved.
const UPLOAD_BYTES_PER_FRAME: usize = 32 * 1024 * 1024;
const UPLOAD_TIME_PER_FRAME: Duration = Duration::from_millis(4);
/// Workers pause while this many bytes of decoded pictures wait for the UI. What
/// two frames can upload never leaves a frame short of thumbnails: those that are
/// only unpacked come faster than the UI paints.
const DECODE_RESULT_BYTES: usize = 2 * UPLOAD_BYTES_PER_FRAME;
/// Grid cell edge in points.
const CELL: f32 = 168.0;
/// Extra grid rows to decode above/below the viewport for smooth scrolling.
const GRID_PREFETCH_ROWS: usize = 3;
const EMPTY_MEDIA_PROMPT: &str = "press `r` for recursive search or `q` to quit";
/// How long the browser selection must rest before the right pane loads it,
/// so holding j/k doesn't scan every directory the selection passes through.
const BROWSER_APPLY_DEBOUNCE_SECONDS: f64 = 0.12;
const VIDEO_PROGRESS_OVERLAY_SECONDS: f64 = 2.0;
const VIDEO_PROGRESS_OVERLAY_FADE_SECONDS: f32 = 0.18;
const PREVIEW_PAN_STEP: f32 = 80.0;
/// UI frames longer than this are logged at `warn` with the time each phase
/// took, so a stall reported from the field shows where the UI thread was.
const SLOW_FRAME: Duration = Duration::from_millis(100);

/// Times the phases of one UI frame.
struct FrameProfiler {
    start: Instant,
    last: Instant,
    phases: Vec<(&'static str, Duration)>,
}

impl FrameProfiler {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: now,
            phases: Vec::with_capacity(24),
        }
    }

    /// Close the phase that ran since the previous mark.
    fn mark(&mut self, phase: &'static str) {
        let now = Instant::now();
        self.phases.push((phase, now - self.last));
        self.last = now;
    }

    fn finish(self, entries: usize) -> Option<String> {
        slow_frame_report(self.start.elapsed(), &self.phases, entries)
    }
}

/// A one-line breakdown of a frame that took at least [`SLOW_FRAME`], listing
/// the phases that took a millisecond or more, slowest first.
fn slow_frame_report(
    total: Duration,
    phases: &[(&'static str, Duration)],
    entries: usize,
) -> Option<String> {
    if total < SLOW_FRAME {
        return None;
    }
    let mut slow = phases
        .iter()
        .filter(|(_, elapsed)| *elapsed >= Duration::from_millis(1))
        .collect::<Vec<_>>();
    slow.sort_by_key(|(_, elapsed)| std::cmp::Reverse(*elapsed));
    let breakdown = slow
        .iter()
        .map(|(phase, elapsed)| format!("{phase}={:.1}ms", elapsed.as_secs_f64() * 1000.0))
        .collect::<Vec<_>>()
        .join(" ");
    Some(format!(
        "slow UI frame: {:.1}ms with {entries} media entries; {breakdown}",
        total.as_secs_f64() * 1000.0
    ))
}

fn request_background_repaint(enabled: &AtomicBool, request_repaint: impl FnOnce()) {
    if enabled.load(Ordering::Relaxed) {
        request_repaint();
    }
}

/// Repaint once, when `delay` has passed.
///
/// egui wakes up a frame's length before the time asked for. Code that waits for
/// a point in time would find it not reached yet and ask again, over and over
/// until it is.
fn repaint_when_passed(ctx: &egui::Context, delay: Duration) {
    let early = ctx.input(|input| input.predicted_dt);
    let early = Duration::try_from_secs_f32(early).unwrap_or_default();
    ctx.request_repaint_after(delay.saturating_add(early));
}

fn preview_scale(zoom_mode: ZoomMode, container_size: egui::Vec2, picture_size: egui::Vec2) -> f32 {
    let fit_scale = (container_size.x / picture_size.x).min(container_size.y / picture_size.y);
    match zoom_mode {
        ZoomMode::Fit => fit_scale,
        ZoomMode::OriginalPixels => 1.0,
        ZoomMode::OriginalPixelsMaxWindow => fit_scale.min(1.0),
    }
}

#[derive(Default)]
struct PreviewPan {
    key: Option<TexKey>,
    offset: egui::Vec2,
    limit: egui::Vec2,
}

impl PreviewPan {
    fn move_by(&mut self, delta: egui::Vec2) {
        self.offset = (self.offset + delta).clamp(-self.limit, self.limit);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Variant {
    Fit,
    Original,
    Thumb,
    /// The small picture a camera stored in the photo, for a grid cell that has
    /// no thumbnail yet.
    Embedded,
}

impl Variant {
    fn cap(self) -> u32 {
        match self {
            Variant::Fit => FIT_CAP,
            Variant::Original => u32::MAX,
            Variant::Thumb | Variant::Embedded => THUMB_CAP,
        }
    }

    fn is_preview(self) -> bool {
        matches!(self, Variant::Fit | Variant::Original)
    }

    /// The longest edge a texture may have: the cap, bounded by the GPU's
    /// largest texture so actual-size images can always be uploaded.
    fn decode_cap(self, max_texture_side: u32) -> u32 {
        self.cap().min(max_texture_side.max(1))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TexKey {
    path: PathBuf,
    variant: Variant,
    media_kind: MediaKind,
    file_len: u64,
    modified: Option<std::time::SystemTime>,
    generation: u64,
}

impl TexKey {
    fn for_entry(entry: &MediaEntry, variant: Variant, generation: u64) -> Self {
        Self {
            path: entry.path.clone(),
            variant,
            media_kind: entry.media_kind.clone(),
            file_len: entry.file_len,
            modified: entry.modified,
            generation,
        }
    }

    /// The same file as another variant.
    fn with_variant(&self, variant: Variant) -> Self {
        Self {
            variant,
            ..self.clone()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeJob {
    /// Where the entry was in the view when requested; checked first when
    /// the result arrives, so matching it to the view is usually O(1).
    index: usize,
    size: DecodeSize,
    /// It is for a grid cell on screen, which is empty until then.
    is_urgent: bool,
}

struct DecodeResult {
    job: DecodeJob,
    picture: std::result::Result<DecodedPicture, String>,
    _memory_permit: Option<DecodeMemoryPermit>,
}

impl DecodeResult {
    fn bytes(&self) -> usize {
        self.picture
            .as_ref()
            .map_or(0, |picture| picture.pixels.pixels.len().saturating_mul(4))
    }
}

#[derive(Debug)]
struct DecodedPicture {
    pixels: egui::ColorImage,
    /// See `CachedTexture::source_size`.
    source_size: (u32, u32),
}

/// A small worker pool that turns paths into oriented RGBA buffers.
struct DecodeService {
    queue: Arc<DecodeQueue<TexKey, DecodeJob, DecodeResult>>,
    /// The list last submitted, so a frame that wants the same work leaves
    /// the queue alone. `None` once a result was collected or work cancelled:
    /// the same list may then mean something new.
    submitted: Option<Vec<(TexKey, DecodeJob)>>,
    /// Thumbnails decoded before, for when their textures are gone.
    thumbs: Arc<ThumbStore<TexKey>>,
    memory_budget: Arc<DecodeMemoryBudget>,
    repaint: Arc<Mutex<video::RepaintSignal>>,
}

impl DecodeService {
    fn new(suspended: Arc<AtomicBool>) -> Self {
        let service = Self::without_workers();
        let threads = thread::available_parallelism().ok();
        let any = std::iter::repeat_n(Work::Any, decode_worker_count(threads));
        let urgent = std::iter::repeat_n(Work::Urgent, urgent_worker_count(threads));
        for work in any.chain(urgent) {
            let queue = Arc::clone(&service.queue);
            let thumbs = Arc::clone(&service.thumbs);
            let memory_budget = Arc::clone(&service.memory_budget);
            let suspended = Arc::clone(&suspended);
            let repaint = Arc::clone(&service.repaint);
            thread::spawn(move || {
                while let Some(claim) = queue.take(work) {
                    work_on(claim, &thumbs, &memory_budget, &suspended, || {
                        let signal = repaint
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone();
                        signal();
                    });
                }
            });
        }
        thumb_fill::start(
            thumb_fill::thread_count(threads),
            &service.thumbs,
            &service.memory_budget,
            fill_thumbnail,
        );
        service
    }

    fn without_workers() -> Self {
        Self {
            queue: Arc::new(DecodeQueue::new(
                DECODE_RESULT_BYTES,
                DecodeResult::bytes,
                |job| job.is_urgent,
            )),
            submitted: None,
            thumbs: Arc::new(ThumbStore::new(thumb_store::memory_limit())),
            memory_budget: DecodeMemoryBudget::new(decode_memory_limit()),
            repaint: Arc::new(Mutex::new(Arc::new(|| {}))),
        }
    }

    /// Make `wanted`, most important first, the only pending work.
    fn request(&mut self, wanted: Vec<(TexKey, DecodeJob)>) {
        if self.submitted.as_ref() != Some(&wanted) {
            self.queue.submit(&wanted);
            self.submitted = Some(wanted);
        }
    }

    /// Collect a finished decode, `first` before any other.
    fn next_result(&mut self, first: Option<&TexKey>) -> Option<(TexKey, DecodeResult)> {
        let result = self.queue.next_result(|key| Some(key) == first)?;
        self.submitted = None;
        Some(result)
    }

    fn cancel_pending(&mut self) {
        self.queue.cancel();
        self.thumbs.interrupt_fill();
        self.submitted = None;
        self.memory_budget.wake_waiting();
    }
}

impl Drop for DecodeService {
    fn drop(&mut self) {
        self.queue.close();
        self.thumbs.close();
        self.memory_budget.wake_waiting();
    }
}

/// Report a decoder that panics on a broken file as a failed decode, so the
/// pool keeps its worker.
fn catch_decode_panic(
    job: DecodeJob,
    decode: impl FnOnce() -> Option<DecodeResult>,
) -> Option<DecodeResult> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)).unwrap_or_else(|_| {
        Some(DecodeResult {
            job,
            picture: Err("the decoder crashed".to_owned()),
            _memory_permit: None,
        })
    })
}

/// The workers that take any job. Decode is CPU-bound, so use every core but
/// one, which stays free for the UI thread, the scan and video playback. Memory
/// is bounded by the shared decode budget, not by the worker count. The upper
/// bound leaves the rest of a wide machine to other programs, since these
/// workers also decode what may never be looked at.
fn decode_worker_count(available: Option<NonZeroUsize>) -> usize {
    available
        .map(|count| count.get().saturating_sub(1).clamp(2, 12))
        .unwrap_or(2)
}

/// The workers added for the grid cells on screen, which use the cores that
/// [`decode_worker_count`] leaves alone. The user is waiting for those cells,
/// and 22 threads decode thumbnails half as fast again as 12.
fn urgent_worker_count(available: Option<NonZeroUsize>) -> usize {
    available.map_or(0, |count| {
        count
            .get()
            .saturating_sub(1)
            .saturating_sub(decode_worker_count(available))
    })
}

/// Whether two entries describe the same scanned file on disk.
fn same_file(left: &MediaEntry, right: &MediaEntry) -> bool {
    left.path == right.path && same_scanned_file(left, right)
}

/// Do one job for the UI, and call `signal` when its result is there.
fn work_on(
    claim: Claim<TexKey, DecodeJob, DecodeResult>,
    thumbs: &ThumbStore<TexKey>,
    budget: &Arc<DecodeMemoryBudget>,
    suspended: &AtomicBool,
    signal: impl FnOnce(),
) {
    let cancelled = || suspended.load(Ordering::Acquire) || claim.is_cancelled();
    if cancelled() {
        return;
    }
    let mut decoded = None;
    let Some(result) = catch_decode_panic(claim.job, || {
        if claim.key.variant == Variant::Embedded {
            return Some(embedded_thumbnail(&claim.key, &claim.job));
        }
        if let Some(result) = stored_thumbnail(&claim.key, &claim.job, thumbs) {
            return Some(result);
        }
        let (result, image) = run_decode(&claim.key, &claim.job, budget, &cancelled)?;
        decoded = image;
        Some(result)
    }) else {
        return;
    };
    tracing::debug!(
        path = %claim.key.path.display(),
        size = ?claim.job.size,
        texture = ?result.picture.as_ref().ok().map(|picture| picture.pixels.size),
        stored = decoded.is_none(),
        "decoded"
    );
    let key = claim.key.clone();
    let has_failed = result.picture.is_err();
    if claim.finish(result) && !suspended.load(Ordering::Acquire) {
        signal();
    }
    if key.variant != Variant::Thumb {
        return;
    }
    // Only now, so that the user does not wait for it.
    if has_failed {
        thumbs.give_up(&key);
    } else if let Some(DecodedImage { image, source_size }) = decoded {
        match Thumb::pack(&image, source_size) {
            Ok(thumb) => thumbs.insert(&key, thumb),
            Err(error) => tracing::warn!(%error, "cannot keep a thumbnail"),
        }
    }
}

/// Decode a thumbnail that nobody asked for yet, unless that takes more memory
/// than `limit`.
fn fill_thumbnail(key: &TexKey, limit: usize, cancelled: &dyn Fn() -> bool) -> Filled {
    let size = DecodeSize::Capped(THUMB_CAP);
    let reserve = |bytes| Ok((bytes <= limit).then_some(()));
    let packed =
        decode_media(&key.path, &key.media_kind, size, &cancelled, reserve).and_then(|decoded| {
            decoded
                .map(|(DecodedImage { image, source_size }, ())| Thumb::pack(&image, source_size))
                .transpose()
        });
    match packed {
        Ok(Some(thumb)) => Filled::Thumb(thumb),
        _ if cancelled() => Filled::Cancelled,
        _ => Filled::GaveUp,
    }
}

/// The result of a job for the picture a camera stored in a photo. That is small
/// enough to do without a memory permit.
fn embedded_thumbnail(key: &TexKey, job: &DecodeJob) -> DecodeResult {
    let picture = embedded_thumb::read(&key.path)
        .map(|EmbeddedThumb { image, source_size }| {
            let (width, height) = capped_dimensions(image.dimensions(), THUMB_CAP);
            let image = if (width, height) == image.dimensions() {
                image
            } else {
                image::imageops::thumbnail(&image, width, height)
            };
            DecodedPicture {
                pixels: color_image_from_rgba(&image),
                source_size,
            }
        })
        .ok_or_else(|| "no embedded thumbnail".to_owned());
    DecodeResult {
        job: *job,
        picture,
        _memory_permit: None,
    }
}

/// The result of a job for a thumbnail that is kept in memory.
fn stored_thumbnail(
    key: &TexKey,
    job: &DecodeJob,
    thumbs: &ThumbStore<TexKey>,
) -> Option<DecodeResult> {
    if key.variant != Variant::Thumb {
        return None;
    }
    let thumb = thumbs.get(key)?;
    let image = thumb.unpack().ok()?;
    Some(DecodeResult {
        job: *job,
        picture: Ok(DecodedPicture {
            pixels: color_image_from_rgba(&image),
            source_size: thumb.source_size(),
        }),
        _memory_permit: None,
    })
}

/// Decode one request under the shared memory budget, returning the image
/// (or error) with the permit that stays reserved until it is uploaded, and
/// what was decoded, unless that failed. `None` means the work was cancelled.
fn run_decode(
    key: &TexKey,
    job: &DecodeJob,
    budget: &Arc<DecodeMemoryBudget>,
    cancelled: &impl Fn() -> bool,
) -> Option<(DecodeResult, Option<DecodedImage>)> {
    let reserve = |bytes: usize| {
        // A video larger than the whole budget decodes alone rather than failing.
        let bytes = if key.media_kind.is_video() {
            bytes.clamp(1, budget.capacity())
        } else {
            bytes
        };
        Ok(budget.acquire_cancellable(bytes, cancelled)?)
    };
    let decoded = decode_media(&key.path, &key.media_kind, job.size, cancelled, reserve);
    if cancelled() {
        return None;
    }
    match decoded {
        Ok(Some((decoded, permit))) => Some((
            DecodeResult {
                job: *job,
                picture: Ok(DecodedPicture {
                    pixels: color_image_from_rgba(&decoded.image),
                    source_size: decoded.source_size,
                }),
                _memory_permit: Some(permit),
            },
            Some(decoded),
        )),
        Ok(None) => None,
        Err(error) => Some((
            DecodeResult {
                job: *job,
                picture: Err(format!("{error:#}")),
                _memory_permit: None,
            },
            None,
        )),
    }
}

fn color_image_from_rgba(image: &image::RgbaImage) -> egui::ColorImage {
    let size = [image.width() as usize, image.height() as usize];
    egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw())
}

/// The neighbours of entry `current` to decode ahead, most useful first: two
/// the way the user is moving for every one the other way. At either end of
/// the list, where navigation stops too, the remaining side gets them all.
fn preview_neighbours(current: usize, len: usize, forward: bool) -> impl Iterator<Item = usize> {
    let after = len.saturating_sub(current + 1);
    let (ahead, behind) = if forward {
        (after, current)
    } else {
        (current, after)
    };
    let entry_at = move |distance: usize, ahead: bool| {
        if ahead == forward {
            current + distance
        } else {
            current - distance
        }
    };
    let mut ahead = (1..=ahead).map(move |distance| entry_at(distance, true));
    let mut behind = (1..=behind).map(move |distance| entry_at(distance, false));
    (0..PREVIEW_PREFETCH).map_while(move |position| {
        if position % 3 == 2 {
            behind.next().or_else(|| ahead.next())
        } else {
            ahead.next().or_else(|| behind.next())
        }
    })
}

/// The grid cells to decode, most useful first: the visible rows, then the
/// rows about to scroll into view, nearest first, then those on the other
/// side. Staying near the screen keeps the working set small, however large
/// the folder is.
fn grid_decode_order(
    visible: std::ops::Range<usize>,
    prefetch_rows: usize,
    cols: usize,
    len: usize,
    scrolling_down: bool,
) -> impl Iterator<Item = usize> {
    let total_rows = len.div_ceil(cols);
    let end = visible.end.min(total_rows);
    let start = visible.start.min(end);
    let below = end..(end + prefetch_rows).min(total_rows);
    let above = (start.saturating_sub(prefetch_rows)..start).rev();
    let mut rows: Vec<usize> = (start..end).collect();
    if scrolling_down {
        rows.extend(below.chain(above));
    } else {
        rows.extend(above.chain(below));
    }
    rows.into_iter()
        .flat_map(move |row| row * cols..((row + 1) * cols).min(len))
}

fn preview_decode_allowed(
    index: usize,
    current: usize,
    path: &Path,
    deferred_preview_prefetch: &HashSet<PathBuf>,
) -> bool {
    index == current || !deferred_preview_prefetch.contains(path)
}

#[derive(Clone)]
struct CachedTexture {
    handle: egui::TextureHandle,
    /// Size of the whole picture as displayed, before it was scaled down to
    /// this texture. Decides how large it is drawn.
    source_size: (u32, u32),
    /// The size it was last decoded for, even if that gave no larger texture.
    decoded_for: DecodeSize,
}

impl CachedTexture {
    /// Whether decoding it for `size` would be of no use. That it was decoded
    /// for this very size settles it, whatever came of it: a texture that keeps
    /// falling short must not be decoded over and over.
    fn is_enough(&self, size: DecodeSize) -> bool {
        let [width, height] = self.handle.size();
        self.decoded_for == size || size.is_met_by((width as u32, height as u32), self.source_size)
    }
}

struct TextureCache {
    entries: LruCache<TexKey, CachedTexture>,
    resident_bytes: usize,
    max_bytes: usize,
    default_max_bytes: usize,
}

impl TextureCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: LruCache::new(NonZeroUsize::new(max_entries).expect("cache size is nonzero")),
            resident_bytes: 0,
            max_bytes,
            default_max_bytes: max_bytes,
        }
    }

    /// Change the byte budget, evicting least recently used textures down to
    /// it. The most recently used texture always stays, as with `put`.
    fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        self.evict_to_budget();
    }

    fn restore_default_budget(&mut self) {
        self.set_max_bytes(self.default_max_bytes);
    }

    fn remove(&mut self, key: &TexKey) {
        if let Some(removed) = self.entries.pop(key) {
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(texture_byte_len(&removed.handle));
        }
    }

    /// Keep the cached texture of `key` instead of a new one with this many
    /// pixels, decoded for `size`, unless the new one is larger. An older
    /// decode for a smaller pane may finish last.
    fn keeps(&mut self, key: &TexKey, pixels: usize, size: DecodeSize) -> bool {
        self.entries.peek_mut(key).is_some_and(|cached| {
            let [width, height] = cached.handle.size();
            let keeps = width * height >= pixels;
            if keeps {
                cached.decoded_for = size;
            }
            keeps
        })
    }

    fn contains(&self, key: &TexKey) -> bool {
        self.entries.contains(key)
    }

    /// Remove the textures with these ids, which no longer show anything.
    fn remove_lost(&mut self, lost: &[egui::TextureId]) {
        let keys: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, cached)| lost.contains(&cached.handle.id()))
            .map(|(key, _)| key.clone())
            .collect();
        for key in &keys {
            self.remove(key);
        }
    }

    /// The texture of `key`, which becomes the most recently used.
    fn get(&mut self, key: &TexKey) -> Option<&CachedTexture> {
        self.entries.get(key)
    }

    /// Add a texture, in place of any other with the same key.
    fn put(&mut self, key: TexKey, cached: CachedTexture) {
        self.resident_bytes = self
            .resident_bytes
            .saturating_add(texture_byte_len(&cached.handle));
        if let Some((_key, replaced)) = self.entries.push(key, cached) {
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(texture_byte_len(&replaced.handle));
        }
        self.evict_to_budget();
    }

    fn evict_to_budget(&mut self) {
        while self.resident_bytes > self.max_bytes && self.entries.len() > 1 {
            let Some((_key, evicted)) = self.entries.pop_lru() else {
                break;
            };
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(texture_byte_len(&evicted.handle));
        }
    }
}

fn texture_byte_len(handle: &egui::TextureHandle) -> usize {
    let [width, height] = handle.size();
    width.saturating_mul(height).saturating_mul(4)
}

struct GuiApp {
    state: AppState,
    decoder: DecodeService,
    video_events: video::PlaybackEvents,
    video_repaint: video::RepaintSignal,
    previews: TextureCache,
    thumbs: TextureCache,
    vram: VramMonitor,
    /// Free VRAM is low: only the shown preview stays cached and nothing is
    /// prefetched, so the driver can still allocate the window's buffers.
    vram_pressure: bool,
    /// Free VRAM at the last reading, when the driver reports it.
    vram_free_bytes: Option<u64>,
    /// Textures not shown for lack of VRAM, retried once enough is free.
    vram_failed: HashMap<TexKey, VramShortfall>,
    /// Textures created by the last frame, with their sizes, so an upload the
    /// driver rejected while painting it can be attributed next frame.
    uploaded_last_frame: Vec<(TexKey, u64)>,
    failed: HashMap<TexKey, String>,
    decode_generation: u64,
    /// The entries were added to, removed or put in another order since the
    /// thumbnail store last heard of them.
    thumb_view_is_stale: bool,
    locale: Option<String>,
    dry_run: bool,
    status: String,
    right_pane_error: Option<String>,
    preview_pan: PreviewPan,
    preview_pane: Pane,
    /// Largest texture edge the renderer accepts, read from egui every frame.
    max_texture_side: u32,
    grid_cols: usize,
    grid_rows: usize,
    browser_rows: usize,
    last_browser_visible_rows: std::ops::Range<usize>,
    pending_browser_apply: bool,
    browser_apply_deadline: Option<f64>,
    last_visible_rows: std::ops::Range<usize>,
    /// Which way the grid scrolled and the selection moved last, so decoding
    /// ahead favours what the user is likely to see next.
    grid_scrolling_down: bool,
    selection_moving_forward: bool,
    scroll_to_current: bool,
    /// The selection was not chosen by the user: the view put it there (the
    /// first entry a scan found, say). A reorder of the view then selects
    /// the new first entry instead of keeping this one. Moving the
    /// selection, opening, queueing or playing clears it; a new view that
    /// does not carry a chosen entry over sets it again. Scrolling does not:
    /// a reorder replaces what is on screen anyway, and keeping an entry the
    /// user never picked would leave the view somewhere arbitrary.
    selection_automatic: bool,
    fullscreen: bool,
    window_focused: bool,
    active_video: Option<ActiveVideo>,
    pending_initial_video_autoplay: Option<PathBuf>,
    video_muted: bool,
    selection_autoplay_armed: bool,
    repeat_video: bool,
    auto_next: bool,
    /// Decides whether the GPU or the CPU draws the window. `None` if that is
    /// fixed for as long as cullr runs.
    draw_control: Option<DrawController>,
    /// When the window was asked to change between the two.
    draw_change_started: Option<Instant>,
    /// Why the CPU draws the window, shown in the status bar. `None` while the
    /// GPU does.
    cpu_reason: Option<CpuReason>,
    media_type_badges_visible: bool,
    video_progress_overlay_visible_until: f64,
    empty_media_target: PathBuf,
    // Deferred from inside the input closure (which borrows ctx immutably).
    pending_sort: Option<crate::state::SortMode>,
    pending_rescan: bool,
    deferred_preview_prefetch: HashSet<PathBuf>,
    deferred_live_refresh_pending: bool,
    pending_live_navigation: Option<isize>,
    // Paused previews stop expensive decode/upload work, but must not stop the
    // live library refresh that can make a pending boundary move possible.
    preview_work_suspended: Arc<AtomicBool>,
    live_refresh_suspended: Arc<AtomicBool>,
    live_refresh_repaint_enabled: Arc<AtomicBool>,
    watcher: Option<MediaWatcher>,
    watcher_error: Option<String>,
    /// Folders the latest scan of the view listed; live watching registers
    /// exactly these and event filtering uses them to recognise folders.
    scanned_tree: ScannedTree,
    /// The watch set last handed to the watcher, so a set is sent once per
    /// change and a failing registration is not retried every frame.
    watch_signature: Option<WatchSignature>,
    /// The next watch replacement follows a live refresh that found new
    /// folders, so ask for one more refresh once they are watched.
    watch_rescan_new: bool,
    last_watch_status: WatchStatus,
    refresh: Option<RefreshService>,
    metadata: Option<MetadataService>,
    /// Entry whose info-overlay metadata is being read, or whose read failed;
    /// either way it is not requested again until the selection changes.
    metadata_inflight: Option<MediaEntry>,
    metadata_failed: Option<MediaEntry>,
    pending_read: Option<PendingRead>,
    /// The entries are a completed scan of the view. A view whose scan was
    /// interrupted is partial, so it is rescanned rather than reused.
    view_complete: bool,
    /// A time sort produced the current order; its EXIF refinement, tagged
    /// with this read generation, may still reorder it once.
    time_sort_refinement: Option<u64>,
    /// The sort mode was chosen explicitly (`--sort` or the sort keys), so
    /// toggling recursion keeps it.
    sort_explicit: bool,
    launch_plan: Option<LaunchPlan>,
    read_generation: u64,
    read_inflight: bool,
    media_refresh_generation: u64,
    browser_refresh_generation: u64,
    media_refresh_inflight: bool,
    browser_refresh_inflight: bool,
    /// The file `y` or `Y` yanked last; `p` pastes a copy of it.
    yank: Option<Yank>,
    /// Started on the first `Y` and `p`, so the clipboard is only opened
    /// once something is copied to it.
    image_clipboard: Option<ImageClipboard>,
    paster: Option<FilePaster>,
}

/// A yanked file, shown in the status bar until the next yank.
struct Yank {
    path: PathBuf,
    name: String,
    content: YankContent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YankContent {
    /// `y`: the path is on the clipboard.
    Path,
    /// `Y`: the image is being decoded for the clipboard.
    ImageCopying { generation: u64 },
    /// `Y`: the image is on the clipboard.
    Image,
    /// `Y`: the image could not be copied; the file can still be pasted.
    ImageFailed,
}

impl Yank {
    fn status_label(&self) -> String {
        let detail = match self.content {
            YankContent::Path => "path",
            YankContent::ImageCopying { .. } => "copying image…",
            YankContent::Image => "image",
            YankContent::ImageFailed => "image failed",
        };
        format!("yank: {} ({detail})", self.name)
    }
}

/// What a yank acts on.
struct YankTarget {
    path: PathBuf,
    name: String,
    kind: YankTargetKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum YankTargetKind {
    Image,
    Video,
    Folder,
    OtherFile,
}

/// What a yank or paste key asked for, applied once the input closure has
/// released the context: copying text writes to the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClipboardKey {
    YankPath,
    YankContent,
    Paste,
}

struct PendingRead {
    job: ReadJob,
    effect: ReadEffect,
}

/// The entries a grid shows, by cell.
enum GridSlots {
    /// Every entry, cell `i` showing entry `i`.
    All(usize),
    /// Only these entries.
    Queued(Vec<usize>),
}

impl GridSlots {
    fn len(&self) -> usize {
        match self {
            Self::All(len) => *len,
            Self::Queued(indices) => indices.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, slot: usize) -> Option<usize> {
        match self {
            Self::All(len) => (slot < *len).then_some(slot),
            Self::Queued(indices) => indices.get(slot).copied(),
        }
    }

    fn slot_of(&self, index: usize) -> Option<usize> {
        match self {
            Self::All(len) => (index < *len).then_some(index),
            Self::Queued(indices) => indices.iter().position(|&queued| queued == index),
        }
    }
}

/// The folders a scan of `root` listed.
#[derive(Default)]
struct ScannedTree {
    root: Option<ScanOptions>,
    directories: HashSet<PathBuf>,
    /// Bumped whenever `directories` changes, so the watch set is rebuilt
    /// only then.
    version: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct WatchSignature {
    base: Vec<WatchPath>,
    tree_version: Option<u64>,
}

/// Linux's inotify registers one watch per folder, and notify's recursive
/// mode walks the whole tree, hidden folders and symlinked trees included,
/// to do it. Watching each folder the scan lists keeps the set exact. Other
/// platforms watch a tree natively and cheaply.
const PER_FOLDER_WATCHES: bool = cfg!(any(target_os = "linux", target_os = "android"));

enum ReadEffect {
    Browse {
        browser: BrowserState,
        preferred: Option<PathBuf>,
        /// `preferred` is a file the user chose (the launch file); see
        /// [`ViewLoad::preferred_chosen`].
        preferred_chosen: bool,
        force_reload: bool,
        /// Shown instead if the listing fails, so an unreadable browser folder
        /// at launch still opens the requested media.
        fallback: Option<ViewLoad>,
    },
    /// A view scan queued or running whose results are not shown yet. The
    /// old view stays (with media actions disabled) until the scan starts.
    Load(ViewLoad),
    /// A view scan whose results are being shown as they stream in.
    Streaming(ScanView),
    SortMedia(SortMode),
    SortBrowser(SortMode),
}

/// The state of a view whose scan is still streaming in.
struct ScanView {
    /// The sort the scan was started with. Entries arrive in this sort's
    /// final order, or in scan order if it cannot be streamed.
    sort_mode: SortMode,
    /// An entry shown before the scan reached it (the requested file, or the
    /// selected entry of a rescan), so it stays visible and selected while
    /// its folder loads. Entries the scan finds before it go in front of it,
    /// so until the scan reaches it, it is the last entry. Its position is
    /// read from that rather than stored: entries can be deleted mid-scan.
    provisional: Option<PathBuf>,
    progress: ScanProgress,
    /// Queued deletions cleared when this view replaced the previous one.
    cleared_queue: usize,
    /// Folders this scan listed, for the final watch set.
    directories: HashSet<PathBuf>,
    /// Files deleted while the scan runs. It may have listed them already.
    deleted: HashSet<PathBuf>,
}

#[derive(Clone)]
struct ViewLoad {
    directory: PathBuf,
    selected_files: Option<IndexSet<PathBuf>>,
    preferred: Option<PathBuf>,
    /// `preferred` is an entry the user chose (the file launched on or
    /// picked in the browser), so it stays selected through reorders.
    /// Otherwise a kept entry stays chosen only if it was the old view's
    /// chosen selection.
    preferred_chosen: bool,
    required_file: Option<PathBuf>,
    mode: ViewMode,
    target: PathBuf,
    browser: Option<BrowserState>,
}

struct ActiveVideo {
    handle: video::PlaybackHandle,
    texture: Option<egui::TextureHandle>,
    position: Duration,
    duration: Option<Duration>,
    ended: bool,
}

impl GuiApp {
    fn new(
        state: AppState,
        locale: Option<String>,
        dry_run: bool,
        auto_next: bool,
        empty_media_target: PathBuf,
    ) -> Self {
        let preview_work_suspended = Arc::new(AtomicBool::new(false));
        let live_refresh_suspended = Arc::new(AtomicBool::new(false));
        let status = if state.entries.is_empty() {
            empty_media_status(&empty_media_target)
        } else {
            String::new()
        };
        Self {
            state,
            decoder: DecodeService::new(Arc::clone(&preview_work_suspended)),
            video_events: video::PlaybackEvents::default(),
            video_repaint: Arc::new(|| {}),
            previews: TextureCache::new(PREVIEW_CACHE_ENTRIES, PREVIEW_CACHE_BYTES),
            thumbs: TextureCache::new(THUMB_CACHE_ENTRIES, THUMB_CACHE_BYTES),
            vram: VramMonitor::default(),
            vram_pressure: false,
            vram_free_bytes: None,
            vram_failed: HashMap::new(),
            uploaded_last_frame: Vec::new(),
            failed: HashMap::new(),
            decode_generation: 0,
            thumb_view_is_stale: true,
            locale,
            dry_run,
            status,
            right_pane_error: None,
            preview_pan: PreviewPan::default(),
            preview_pane: Pane::default(),
            max_texture_side: u32::MAX,
            grid_cols: 1,
            grid_rows: 1,
            browser_rows: 1,
            last_browser_visible_rows: 0..0,
            pending_browser_apply: false,
            browser_apply_deadline: None,
            last_visible_rows: 0..0,
            grid_scrolling_down: true,
            selection_moving_forward: true,
            scroll_to_current: false,
            selection_automatic: true,
            fullscreen: false,
            window_focused: true,
            active_video: None,
            pending_initial_video_autoplay: None,
            video_muted: true,
            selection_autoplay_armed: false,
            repeat_video: false,
            auto_next,
            draw_control: None,
            draw_change_started: None,
            cpu_reason: None,
            media_type_badges_visible: true,
            video_progress_overlay_visible_until: 0.0,
            empty_media_target,
            pending_sort: None,
            pending_rescan: false,
            deferred_preview_prefetch: HashSet::new(),
            deferred_live_refresh_pending: false,
            pending_live_navigation: None,
            preview_work_suspended,
            live_refresh_suspended,
            live_refresh_repaint_enabled: Arc::new(AtomicBool::new(true)),
            watcher: None,
            watcher_error: None,
            scanned_tree: ScannedTree::default(),
            watch_signature: None,
            watch_rescan_new: false,
            last_watch_status: WatchStatus::default(),
            refresh: None,
            metadata: None,
            metadata_inflight: None,
            metadata_failed: None,
            pending_read: None,
            view_complete: true,
            time_sort_refinement: None,
            sort_explicit: false,
            launch_plan: None,
            read_generation: 0,
            read_inflight: false,
            media_refresh_generation: 0,
            browser_refresh_generation: 0,
            media_refresh_inflight: false,
            browser_refresh_inflight: false,
            yank: None,
            image_clipboard: None,
            paster: None,
        }
    }

    fn media_actions_blocked(&self) -> bool {
        self.pending_browser_apply
            || self.browser_apply_deadline.is_some()
            || self.pending_read.as_ref().is_some_and(|read| {
                matches!(read.effect, ReadEffect::Browse { .. } | ReadEffect::Load(_))
            })
    }

    fn cancel_read(&mut self) {
        if self.media_refresh_inflight || self.browser_refresh_inflight {
            self.deferred_live_refresh_pending = true;
        }
        self.media_refresh_generation = self.media_refresh_generation.wrapping_add(1);
        self.browser_refresh_generation = self.browser_refresh_generation.wrapping_add(1);
        self.media_refresh_inflight = false;
        self.browser_refresh_inflight = false;
        self.read_generation = self.read_generation.wrapping_add(1);
        self.pending_read = None;
        self.read_inflight = false;
        if let Some(refresh) = &self.refresh {
            refresh.cancel_all();
        }
        self.sync_work_suspension_state();
    }

    fn begin_read(&mut self, job: ReadJob, effect: ReadEffect) {
        self.cancel_read();
        self.pending_read = Some(PendingRead { job, effect });
        if self.media_actions_blocked() {
            self.state.confirm_delete = false;
            self.stop_active_video();
        }
        self.status = "loading…".to_owned();
        self.sync_work_suspension_state();
        self.resume_read();
    }

    fn resume_read(&mut self) {
        if self.read_inflight || !self.window_focused {
            return;
        }
        let Some(read) = &self.pending_read else {
            return;
        };
        let signal = Arc::clone(&self.decoder.repaint);
        let refresh = self.refresh.get_or_insert_with(|| {
            RefreshService::new(Arc::clone(&self.live_refresh_suspended), move || {
                let callback = signal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                callback();
            })
        });
        refresh.request_read(self.read_generation, read.job.clone());
        self.read_inflight = true;
    }

    fn handle_read_result(&mut self, generation: u64, result: Result<ReadOutput, String>) {
        if generation != self.read_generation {
            return;
        }
        self.read_inflight = false;
        if !self.window_focused {
            return;
        }
        let Some(read) = self.pending_read.take() else {
            return;
        };
        self.sync_work_suspension_state();
        let output = match result {
            Ok(output) => output,
            Err(error) => {
                match read.effect {
                    ReadEffect::Load(_) => {
                        self.right_pane_error = Some(format!("Failed to scan media\n{error}"));
                        self.status = format!("load failed: {error}");
                    }
                    ReadEffect::Browse {
                        fallback: Some(load),
                        ..
                    } => {
                        tracing::warn!(%error, "browser view unavailable at launch");
                        self.queue_view(load);
                        self.status = format!("browser failed: {error}");
                    }
                    _ => self.status = format!("load failed: {error}"),
                }
                return;
            }
        };
        match (read.effect, output) {
            (
                ReadEffect::Browse {
                    mut browser,
                    preferred,
                    preferred_chosen,
                    force_reload,
                    ..
                },
                ReadOutput::Browser(entries),
            ) => {
                let remembered = browser.remembered_selection.get(&browser.listed_directory);
                browser.selected_index =
                    preferred_browser_index(&entries, preferred.as_ref().or(remembered), 0);
                browser.entries = entries;
                browser.remember_current_selection();
                let chosen = preferred_chosen && browser.selected_path() == preferred;
                self.load_browser_preview(browser, force_reload, chosen);
            }
            (ReadEffect::SortMedia(mode), ReadOutput::Media(entries)) => {
                let current = self.state.current_path();
                self.state.sort_mode = mode;
                self.state
                    .set_entries_preserving_current(entries, current.clone());
                self.thumb_view_is_stale = true;
                if sorter::is_time_sort(mode) {
                    self.time_sort_refinement = Some(generation);
                }
                self.reselect(current);
                self.status = format!("sort: {mode:?}");
            }
            (ReadEffect::SortBrowser(mode), ReadOutput::Browser(entries)) => {
                self.apply_browser_listing_preserving_selection(entries);
                if let Some(browser) = self.state.browser.as_mut() {
                    browser.sort_mode = mode;
                }
                self.status = format!("browser sort: {mode:?}");
            }
            _ => unreachable!("read result must match its request"),
        }
        self.sync_work_suspension_state();
    }

    fn queue_browser(
        &mut self,
        directory: PathBuf,
        preferred: Option<PathBuf>,
        force_reload: bool,
    ) {
        self.queue_browser_with_fallback(directory, preferred, false, force_reload, None);
    }

    fn queue_browser_with_fallback(
        &mut self,
        directory: PathBuf,
        preferred: Option<PathBuf>,
        preferred_chosen: bool,
        force_reload: bool,
        fallback: Option<ViewLoad>,
    ) {
        let (remembered_selection, sort_mode) = self
            .state
            .browser
            .as_ref()
            .map(|b| (b.remembered_selection.clone(), b.sort_mode))
            .unwrap_or((HashMap::new(), SortMode::NameAsc));
        let scope = BrowserRefreshScope {
            directory: directory.clone(),
            include_hidden: self.state.include_hidden,
            extensions: self.state.extensions.clone(),
            sort_mode,
        };
        let browser = BrowserState {
            listed_directory: directory,
            entries: Vec::new(),
            selected_index: 0,
            focus: BrowserPaneFocus::Browser,
            sort_mode,
            remembered_selection,
            scroll_to_selection: true,
        };
        self.begin_read(
            ReadJob::Browser(scope),
            ReadEffect::Browse {
                browser,
                preferred,
                preferred_chosen,
                force_reload,
                fallback,
            },
        );
    }

    /// Begin the launch's first load, once the window exists.
    fn start_launch_load(&mut self) {
        let Some(plan) = self.launch_plan.take() else {
            return;
        };
        let load = ViewLoad {
            directory: self.state.directory.clone(),
            selected_files: self.state.selected_files.clone(),
            preferred: plan.initial_file.clone(),
            preferred_chosen: plan.initial_file.is_some(),
            required_file: None,
            mode: self.state.mode,
            target: self.empty_media_target.clone(),
            browser: None,
        };
        match plan.browser_target {
            Some(target) => self.queue_browser_with_fallback(
                listed_directory_for_target(&target),
                Some(target),
                plan.initial_file.is_some(),
                false,
                Some(load),
            ),
            None if !self.state.entries.is_empty() => {
                // The requested file is already shown; there is no previous
                // view to keep, so its folder streams in around it at once.
                // The user named it, so it stays selected through the sort.
                self.cancel_read();
                self.selection_automatic = false;
                let provisional = self.state.current_path();
                self.begin_streaming(
                    ReadJob::Media {
                        scope: self.media_refresh_scope(),
                        sort_mode: self.state.sort_mode,
                        locale: self.locale.clone(),
                        required_file: None,
                    },
                    self.state.sort_mode,
                    provisional,
                    0,
                );
                self.resume_read();
            }
            None => self.queue_view(load),
        }
    }

    /// Show the browser's selected entry in the right pane. `chosen` says
    /// the user chose that entry, rather than the browser defaulting to it.
    fn load_browser_preview(&mut self, browser: BrowserState, force_reload: bool, chosen: bool) {
        let selected = browser.entries.get(browser.selected_index).cloned();
        match selected {
            Some(entry) if entry.kind == BrowserEntryKind::UnsupportedFile => {
                self.state.browser = Some(browser);
                self.stop_active_video();
                self.state.mode = ViewMode::Preview;
                self.right_pane_error = None;
                self.empty_media_target = entry.path;
                self.status = "unsupported file".to_owned();
            }
            Some(entry) if matches!(entry.kind, BrowserEntryKind::Media(_)) => {
                self.queue_file(entry.path, force_reload, Some(browser), chosen);
            }
            entry => {
                let directory = entry
                    .map(|e| e.path)
                    .unwrap_or_else(|| browser.listed_directory.clone());
                self.queue_directory(directory, Some(browser));
            }
        }
    }

    fn queue_directory(&mut self, directory: PathBuf, browser: Option<BrowserState>) {
        let preferred = (self.state.directory == directory)
            .then(|| self.state.current_path())
            .flatten();
        self.queue_view(ViewLoad {
            directory: directory.clone(),
            selected_files: None,
            preferred,
            preferred_chosen: false,
            required_file: None,
            mode: ViewMode::Grid,
            target: directory,
            browser,
        });
    }

    fn queue_view(&mut self, load: ViewLoad) {
        let scope = if let Some(files) = &load.selected_files {
            MediaRefreshScope::SelectedFiles {
                files: files.iter().cloned().collect(),
                extensions: self.state.extensions.clone(),
            }
        } else {
            MediaRefreshScope::Directory(ScanOptions {
                root: load.directory.clone(),
                recursive: self.state.recursive,
                include_hidden: self.state.include_hidden,
                extensions: self.state.extensions.clone(),
            })
        };
        let required_file = load.required_file.clone();
        self.begin_read(
            ReadJob::Media {
                scope,
                sort_mode: self.state.sort_mode,
                locale: self.locale.clone(),
                required_file,
            },
            ReadEffect::Load(load),
        );
    }

    /// Whether a view scan is queued or streaming.
    fn media_stream_pending(&self) -> bool {
        self.pending_read.as_ref().is_some_and(|read| {
            matches!(read.effect, ReadEffect::Load(_) | ReadEffect::Streaming(_))
        })
    }

    /// Whether a view scan is streaming into the shown view.
    fn stream_active(&self) -> bool {
        self.pending_read
            .as_ref()
            .is_some_and(|read| matches!(read.effect, ReadEffect::Streaming(_)))
    }

    fn scan_view_mut(&mut self) -> Option<&mut ScanView> {
        match self.pending_read.as_mut().map(|read| &mut read.effect) {
            Some(ReadEffect::Streaming(scan)) => Some(scan),
            _ => None,
        }
    }

    fn handle_stream_update(&mut self, mut update: MediaStreamUpdate) {
        if update.generation != self.read_generation {
            return;
        }
        let Some(read) = self.pending_read.as_ref() else {
            return;
        };
        if matches!(read.effect, ReadEffect::Load(_)) {
            if !update.started
                && let Some(Err(failure)) = update.completion.take()
            {
                // The scan never started, so the previous view stays.
                self.pending_read = None;
                self.read_inflight = false;
                match failure {
                    StreamFailure::RequiredFileMissing => {
                        self.right_pane_error = Some(
                            "Selected file is no longer available after rescanning".to_owned(),
                        );
                        self.status = "selected file disappeared".to_owned();
                    }
                    StreamFailure::Failed(error) => {
                        self.right_pane_error = Some(format!("Failed to scan media\n{error}"));
                        self.status = format!("load failed: {error}");
                    }
                }
                self.sync_work_suspension_state();
                return;
            }
            let Some(PendingRead {
                job,
                effect: ReadEffect::Load(load),
            }) = self.pending_read.take()
            else {
                unreachable!("checked above");
            };
            self.commit_stream(job, load, update.provisional.take());
        }
        if !self.stream_active() {
            return;
        }
        if let Some(provisional) = update.provisional.take() {
            self.refresh_provisional(provisional);
        }
        self.append_stream_entries(std::mem::take(&mut update.entries));
        self.add_stream_directories(std::mem::take(&mut update.directories));
        if let Some(scan) = self.scan_view_mut() {
            scan.progress = update.progress;
        }
        if let Some(completion) = update.completion.take() {
            self.finish_stream(update.generation, completion);
        } else if let Some(delta) = self.pending_live_navigation.take() {
            self.move_by(delta);
        }
    }

    /// Show the view a scan is producing, replacing the previous one. Like
    /// any rescan this clears the delete queue: what was queued must be
    /// reviewed in the new view and queued again.
    fn commit_stream(&mut self, job: ReadJob, load: ViewLoad, provisional: Option<MediaEntry>) {
        // Tests hold a load back by wrapping its job; the worker has already
        // released it by the time the scan reports anything.
        #[cfg(test)]
        let job = match job {
            ReadJob::Blocked { job, .. } | ReadJob::Gated { job, .. } => *job,
            job => job,
        };
        let ReadJob::Media { sort_mode, .. } = &job else {
            unreachable!("a view load reads media");
        };
        let sort_mode = *sort_mode;
        let kept = provisional.or_else(|| {
            let preferred = load.preferred.as_ref()?;
            self.state
                .entries
                .iter()
                .find(|entry| &entry.path == preferred)
                .cloned()
        });
        // The new view's selection is the user's choice only if it is the
        // entry they chose: named outright, or the old view's chosen entry
        // carried over. Anything else is just where the new view starts.
        let carried_chosen = !self.selection_automatic
            && kept.as_ref().map(|entry| &entry.path) == self.state.current_path().as_ref();
        self.selection_automatic = kept.is_none() || !(load.preferred_chosen || carried_chosen);
        let queued = self.state.queue_count();
        self.state.delete_queue.clear();
        if self.active_video.as_ref().is_some_and(|active| {
            Some(active.handle.path()) != kept.as_ref().map(|entry| entry.path.as_path())
        }) {
            self.stop_active_video();
        }
        self.decoder.cancel_pending();
        self.deferred_preview_prefetch.clear();
        self.pending_live_navigation = None;
        self.time_sort_refinement = None;
        self.state.directory = load.directory;
        self.state.selected_files = load.selected_files;
        self.state.mode = load.mode;
        self.empty_media_target = load.target;
        let provisional = kept.as_ref().map(|entry| entry.path.clone());
        self.state.entries = kept.into_iter().collect();
        self.state.current_index = 0;
        if let Some(browser) = load.browser {
            self.state.browser = Some(browser);
        }
        self.right_pane_error = None;
        self.begin_streaming(job, sort_mode, provisional, queued);
    }

    /// Track a scan streaming into the (already replaced) view.
    fn begin_streaming(
        &mut self,
        job: ReadJob,
        sort_mode: SortMode,
        provisional: Option<PathBuf>,
        cleared_queue: usize,
    ) {
        self.view_complete = false;
        self.decoder.thumbs.leave_view();
        let root = match self.media_refresh_scope() {
            MediaRefreshScope::Directory(options) => Some(options),
            MediaRefreshScope::SelectedFiles { .. } => None,
        };
        if self.scanned_tree.root != root {
            self.scanned_tree.root = root;
            self.scanned_tree.directories.clear();
            self.scanned_tree.version = self.scanned_tree.version.wrapping_add(1);
        }
        self.pending_read = Some(PendingRead {
            job,
            effect: ReadEffect::Streaming(ScanView {
                sort_mode,
                provisional,
                progress: ScanProgress::default(),
                cleared_queue,
                directories: HashSet::new(),
                deleted: HashSet::new(),
            }),
        });
        self.sync_browser_to_current_path();
        self.scroll_to_current = true;
        self.sync_work_suspension_state();
    }

    /// The scan checked the provisional entry; keep what is shown if the file
    /// is unchanged.
    fn refresh_provisional(&mut self, found: MediaEntry) {
        let Some(scan) = self.scan_view_mut() else {
            return;
        };
        if scan.provisional.as_ref() != Some(&found.path) {
            return;
        }
        if let Some(entry) = self.state.entries.last_mut()
            && entry.path == found.path
            && !same_file(entry, &found)
        {
            *entry = found;
        }
    }

    /// Add streamed entries without moving what is shown: entries go at the
    /// end, except those found before the provisional entry, which go just
    /// in front of it.
    fn append_stream_entries(&mut self, mut batch: Vec<MediaEntry>) {
        if batch.is_empty() {
            return;
        }
        let entries = &mut self.state.entries;
        let current_index = &mut self.state.current_index;
        let Some(ReadEffect::Streaming(scan)) =
            self.pending_read.as_mut().map(|read| &mut read.effect)
        else {
            return;
        };
        if !scan.deleted.is_empty() {
            batch.retain(|entry| !scan.deleted.contains(&entry.path));
        }
        let mut batch = batch.into_iter();
        if let Some(provisional) = scan.provisional.take() {
            // A provisional entry that is no longer last was deleted while
            // the scan ran; from then on the scan simply appends.
            if let Some(mut shown) = entries.pop_if(|entry| entry.path == provisional) {
                let position = entries.len();
                let mut reached = false;
                for entry in batch.by_ref() {
                    if entry.path == provisional {
                        if same_file(&shown, &entry) {
                            // Keep what was read for it, but take its scan position.
                            shown.discovered_order = entry.discovered_order;
                        } else {
                            shown = entry;
                        }
                        reached = true;
                        break;
                    }
                    entries.push(entry);
                }
                let inserted = entries.len() - position;
                entries.push(shown);
                if *current_index >= position {
                    *current_index += inserted;
                }
                if !reached {
                    scan.provisional = Some(provisional);
                }
            }
        }
        entries.extend(batch);
    }

    fn add_stream_directories(&mut self, directories: Vec<PathBuf>) {
        if directories.is_empty() {
            return;
        }
        let tree = self.watches_scanned_tree();
        let mut added = Vec::new();
        for directory in directories {
            if self.scanned_tree.directories.insert(directory.clone()) && tree {
                added.push(WatchPath::new(directory.clone(), false));
            }
            if let Some(scan) = self.scan_view_mut() {
                scan.directories.insert(directory);
            }
        }
        if let Some(watcher) = &self.watcher
            && !added.is_empty()
        {
            watcher.add_paths(added);
        }
    }

    fn finish_stream(
        &mut self,
        generation: u64,
        completion: Result<StreamCompletion, StreamFailure>,
    ) {
        let Some(PendingRead {
            effect: ReadEffect::Streaming(scan),
            ..
        }) = self.pending_read.take()
        else {
            return;
        };
        self.read_inflight = false;
        let completion = match completion {
            Ok(completion) => completion,
            Err(failure) => {
                let error = match failure {
                    StreamFailure::RequiredFileMissing => {
                        "selected file is no longer available".to_owned()
                    }
                    StreamFailure::Failed(error) => error,
                };
                self.status = format!("scan failed: {error}");
                self.sync_work_suspension_state();
                return;
            }
        };
        if let Some(provisional) = &scan.provisional
            && self
                .state
                .entries
                .last()
                .is_some_and(|entry| &entry.path == provisional)
        {
            // The scan never found it, so it is not part of this view.
            self.state.entries.pop();
            self.state.clamp_current_index();
            if self.active_video_for(provisional).is_some() {
                self.stop_active_video();
            }
        }
        self.view_complete = true;
        self.thumb_view_is_stale = true;
        if let Some(root) = self.scanned_tree.root.clone() {
            self.set_scanned_tree(root, scan.directories.into_iter().collect(), false);
        }
        let present = self
            .state
            .entries
            .iter()
            .map(|entry| entry.path.as_path())
            .collect::<HashSet<_>>();
        self.failed
            .retain(|key, _| present.contains(key.path.as_path()));
        self.vram_failed
            .retain(|key, _| present.contains(key.path.as_path()));
        self.status = if self.state.entries.is_empty() {
            empty_media_status(&self.empty_media_target)
        } else {
            format!("scanned {} media files", self.state.entries.len())
        };
        if scan.cleared_queue > 0 {
            self.status.push_str(&format!(
                "; cleared {} queued deletion(s)",
                scan.cleared_queue
            ));
        }
        if self.state.sort_mode != scan.sort_mode {
            // The sort changed while the scan ran: apply it now.
            self.resort(self.state.sort_mode);
        } else if let Some(order) = completion.reorder {
            self.apply_scan_order(&order);
            if sorter::is_time_sort(scan.sort_mode) {
                self.time_sort_refinement = Some(generation);
            }
        }
        if let Some(delta) = self.pending_live_navigation.take() {
            self.move_by(delta);
        }
        self.sync_work_suspension_state();
    }

    /// Put streamed entries into a final order given as scan indices,
    /// keeping the selected entry selected and in view.
    fn apply_scan_order(&mut self, order: &[usize]) {
        let current = self.state.current_path();
        let entries = std::mem::take(&mut self.state.entries);
        let slots_len = entries
            .iter()
            .map(|entry| entry.discovered_order)
            .max()
            .map_or(0, |max| max + 1);
        let mut slots = (0..slots_len)
            .map(|_| None)
            .collect::<Vec<Option<MediaEntry>>>();
        let mut unordered = Vec::new();
        for entry in entries {
            let slot = &mut slots[entry.discovered_order];
            if slot.is_none() {
                *slot = Some(entry);
            } else {
                unordered.push(entry);
            }
        }
        let mut sorted = Vec::with_capacity(slots_len + unordered.len());
        for &index in order {
            if let Some(entry) = slots.get_mut(index).and_then(Option::take) {
                sorted.push(entry);
            }
        }
        sorted.extend(slots.into_iter().flatten());
        sorted.extend(unordered);
        self.state.entries = sorted;
        self.reselect(current);
    }

    /// Select again after the entries were reordered, `path` being the
    /// entry selected before. The entry the user chose stays selected; an
    /// automatic selection moves to the new first entry, so a time sort
    /// shows the newest (or oldest) rather than whatever a scan found
    /// first. Either way the selection is brought into view.
    fn reselect(&mut self, path: Option<PathBuf>) {
        // The first entry is never one the delete queue grid would hide:
        // nothing is queued while the selection is automatic, since
        // queueing chooses it and a new view empties the queue.
        let index = if self.selection_automatic {
            Some(0)
        } else {
            path.as_ref().and_then(|path| {
                self.state
                    .entries
                    .iter()
                    .position(|entry| &entry.path == path)
            })
        };
        if let Some(index) = index {
            self.state.current_index = index;
        }
        self.state.clamp_current_index();
        if self.state.current_path() != path {
            // Another entry is selected: handle it like any selection change.
            self.stop_active_video();
            self.autoplay_current_video_if_armed();
        }
        self.sync_browser_to_current_path();
        self.scroll_to_current = true;
    }

    /// Apply EXIF capture times read after a time sort was shown, and its
    /// refined order if that differs. The order changes at most this once.
    fn handle_time_sort_refinement(&mut self, refinement: TimeSortRefinement) {
        if self.time_sort_refinement != Some(refinement.generation)
            || self.state.sort_mode != refinement.sort_mode
        {
            return;
        }
        self.time_sort_refinement = None;
        let updates = refinement
            .updates
            .iter()
            .map(|update| (update.path.as_path(), update))
            .collect::<HashMap<_, _>>();
        for entry in &mut self.state.entries {
            if let Some(update) = updates.get(entry.path.as_path())
                && update.file_len == entry.file_len
                && update.modified == entry.modified
            {
                entry.exif_date = update.exif_date;
                entry.exif_orientation = entry.exif_orientation.or(update.exif_orientation);
                entry.exif_attempted = true;
            }
        }
        let Some(order) = refinement.order else {
            return;
        };
        let current = self.state.current_path();
        let rank = order
            .iter()
            .enumerate()
            .map(|(rank, path)| (path.as_path(), rank))
            .collect::<HashMap<_, _>>();
        self.state.entries.sort_by_cached_key(|entry| {
            rank.get(entry.path.as_path())
                .copied()
                .unwrap_or(usize::MAX)
        });
        self.thumb_view_is_stale = true;
        self.reselect(current);
        self.status = "sorted by EXIF capture time".to_owned();
    }

    /// Preview `path`, loading its folder unless it is already shown.
    /// `chosen` says the user picked it, so it stays selected through
    /// reorders of the view.
    fn queue_file(
        &mut self,
        path: PathBuf,
        force_reload: bool,
        browser: Option<BrowserState>,
        chosen: bool,
    ) {
        let Some(directory) = path.parent().map(Path::to_path_buf) else {
            return;
        };
        if !force_reload
            && self.view_complete
            && self.state.selected_files.is_none()
            && self.state.directory == directory
            && let Some(index) = self
                .state
                .entries
                .iter()
                .position(|entry| entry.path == path)
        {
            self.cancel_read();
            self.stop_active_video();
            if let Some(browser) = browser {
                self.state.browser = Some(browser);
            }
            self.state.mode = ViewMode::Preview;
            self.state.current_index = index;
            if chosen {
                self.selection_automatic = false;
            }
            self.empty_media_target = path;
            self.right_pane_error = None;
            self.scroll_to_current = true;
            self.status = "preview".to_owned();
            return;
        }
        self.queue_view(ViewLoad {
            directory,
            selected_files: None,
            preferred: Some(path.clone()),
            preferred_chosen: chosen,
            required_file: Some(path.clone()),
            mode: ViewMode::Preview,
            target: path,
            browser,
        });
    }

    fn preview_variant(&self) -> Variant {
        match self.state.zoom_mode {
            ZoomMode::Fit | ZoomMode::OriginalPixelsMaxWindow => Variant::Fit,
            ZoomMode::OriginalPixels => Variant::Original,
        }
    }

    fn textures(&mut self, variant: Variant) -> &mut TextureCache {
        match variant {
            Variant::Thumb | Variant::Embedded => &mut self.thumbs,
            Variant::Fit | Variant::Original => &mut self.previews,
        }
    }

    /// The user chose the current selection, so reorders keep it.
    fn choose_selection(&mut self) {
        self.selection_automatic = false;
    }

    /// Move the selection by `delta` entries, clamped to the list bounds, at
    /// the user's request.
    fn move_by(&mut self, delta: isize) {
        self.choose_selection();
        let len = self.state.entries.len();
        if len == 0 {
            return;
        }
        if self.state.mode == ViewMode::DeleteQueueGrid {
            let previous = self.state.current_index;
            self.state.move_in_queue_by(delta);
            self.finish_selection_change(previous);
            return;
        }
        let current = self.state.current_index as isize;
        let target = (current + delta).clamp(0, len as isize - 1);
        if self.state.mode == ViewMode::Preview
            && target == current
            && delta != 0
            && (self.media_refresh_inflight
                || self.deferred_live_refresh_pending
                || self.stream_active())
        {
            self.pending_live_navigation = Some(delta);
            return;
        }
        self.set_current_index(target as usize);
    }

    fn toggle_queue_current_and_select_next_media(&mut self) {
        self.choose_selection();
        let previous = self.state.current_index;
        let in_delete_queue = self.state.mode == ViewMode::DeleteQueueGrid;
        self.state.toggle_queue_current();

        if in_delete_queue {
            // Removing an entry from the queue already selects the entry that
            // takes its place in the queue grid.
            self.finish_selection_change(previous);
        } else {
            self.move_by(1);
        }

        self.status = format!("queued: {}", self.state.queue_count());
    }

    fn browser_is_focused(&self) -> bool {
        self.state
            .browser
            .as_ref()
            .is_some_and(|browser| browser.focus == BrowserPaneFocus::Browser)
    }

    fn browser_selected_entry(&self) -> Option<&BrowserEntry> {
        self.state
            .browser
            .as_ref()
            .and_then(|browser| browser.entries.get(browser.selected_index))
    }

    fn browser_selected_entry_cloned(&self) -> Option<BrowserEntry> {
        self.browser_selected_entry().cloned()
    }

    fn browser_selected_is_unsupported(&self) -> bool {
        self.browser_selected_entry()
            .is_some_and(|entry| entry.kind == BrowserEntryKind::UnsupportedFile)
    }

    fn browser_selected_is_previewed_media(&self) -> bool {
        self.browser_selected_entry()
            .is_some_and(|entry| matches!(entry.kind, BrowserEntryKind::Media(_)))
    }

    fn set_browser_focus(&mut self, focus: BrowserPaneFocus) {
        if let Some(browser) = self.state.browser.as_mut() {
            browser.focus = focus;
            self.status = match focus {
                BrowserPaneFocus::Browser => "browser focus".to_owned(),
                BrowserPaneFocus::Preview => "preview focus".to_owned(),
            };
        }
    }

    fn toggle_browser_view(&mut self) {
        let opening = self
            .pending_read
            .as_ref()
            .is_some_and(|read| match &read.effect {
                ReadEffect::Browse { .. } => true,
                ReadEffect::Load(load) => load.browser.is_some(),
                _ => false,
            });
        let closing = self.state.browser.is_some() || opening;
        // Closing the browser keeps the right pane's view, scan included.
        if !(closing && self.stream_active()) {
            self.cancel_read();
        }
        self.pending_browser_apply = false;
        self.browser_apply_deadline = None;
        if self.state.browser.take().is_some() || opening {
            self.right_pane_error = None;
            self.status = "browser closed".to_owned();
            return;
        }
        if self.state.is_selected_file_scope() {
            self.status = "browser unavailable for explicit selected-file launches".to_owned();
            return;
        }
        let target = if self.state.mode == ViewMode::Preview {
            self.state
                .current_path()
                .unwrap_or_else(|| self.state.directory.clone())
        } else {
            self.state.directory.clone()
        };
        self.queue_browser(listed_directory_for_target(&target), Some(target), false);
    }

    fn refresh_browser_listing_preserving_selection(&mut self) {
        if let Some(browser) = &self.state.browser {
            self.queue_browser(
                browser.listed_directory.clone(),
                browser.selected_path(),
                true,
            );
        }
    }

    fn apply_browser_listing_preserving_selection(&mut self, entries: Vec<BrowserEntry>) {
        let Some(browser) = self.state.browser.as_mut() else {
            return;
        };
        let previous = browser.selected_path();
        let fallback = browser
            .remembered_selection
            .get(&browser.listed_directory)
            .cloned();
        browser.entries = entries;
        browser.selected_index = preferred_browser_index(
            &browser.entries,
            previous.as_ref().or(fallback.as_ref()),
            browser.selected_index,
        );
        browser.scroll_to_selection = true;
        browser.remember_current_selection();
    }

    fn toggle_hidden_files(&mut self) {
        self.state.include_hidden = !self.state.include_hidden;
        self.pending_rescan = true;
    }

    fn select_browser_index(&mut self, index: usize) {
        let Some(browser) = self.state.browser.as_mut() else {
            return;
        };
        if browser.entries.is_empty() {
            return;
        }
        let target = index.min(browser.entries.len() - 1);
        let changed = browser.selected_index != target;
        browser.selected_index = target;
        browser.scroll_to_selection = true;
        browser.remember_current_selection();
        if changed {
            self.cancel_read();
            self.right_pane_error = None;
            // Defer the right-pane load; update() applies it once the
            // selection has rested for BROWSER_APPLY_DEBOUNCE_SECONDS.
            self.pending_browser_apply = true;
        }
    }

    fn move_browser_selection(&mut self, delta: isize) {
        let Some(browser) = self.state.browser.as_ref() else {
            return;
        };
        let target = browser_move_index(browser.selected_index, delta, browser.entries.len());
        self.select_browser_index(target);
    }

    fn pending_browser_sort_mode(&self) -> Option<SortMode> {
        match self.pending_read.as_ref().map(|read| &read.effect) {
            Some(ReadEffect::SortBrowser(mode)) => Some(*mode),
            _ => None,
        }
    }

    fn pending_media_sort_mode(&self) -> SortMode {
        match self.pending_read.as_ref().map(|read| &read.effect) {
            Some(ReadEffect::SortMedia(mode)) => *mode,
            _ => self.state.sort_mode,
        }
    }

    fn resort_browser(&mut self, sort_mode: SortMode) {
        if let Some(browser) = &self.state.browser {
            self.begin_read(
                ReadJob::SortBrowser {
                    entries: browser.entries.clone(),
                    sort_mode,
                },
                ReadEffect::SortBrowser(sort_mode),
            );
        }
    }

    fn enter_selected_browser_directory(&mut self) {
        let Some(entry) = self.browser_selected_entry_cloned() else {
            return;
        };
        if entry.kind != BrowserEntryKind::Directory {
            return;
        }
        self.open_browser_directory(entry.path, None);
    }

    /// Enter on a browser entry: descend into folders, hand media over to the
    /// preview pane.
    fn activate_selected_browser_entry(&mut self) {
        let Some(entry) = self.browser_selected_entry_cloned() else {
            return;
        };
        match entry.kind {
            BrowserEntryKind::Directory => self.open_browser_directory(entry.path, None),
            BrowserEntryKind::Media(_) => self.set_browser_focus(BrowserPaneFocus::Preview),
            BrowserEntryKind::UnsupportedFile => {
                self.status = format!("unsupported file: {}", entry.display_name);
            }
        }
    }

    fn open_browser_parent(&mut self) {
        let Some(browser) = self.state.browser.as_ref() else {
            return;
        };
        let current_directory = browser.listed_directory.clone();
        let Some(parent) = current_directory.parent().map(Path::to_path_buf) else {
            self.status = "already at filesystem root".to_owned();
            return;
        };
        self.open_browser_directory(parent, Some(current_directory));
    }

    fn open_browser_directory(&mut self, directory: PathBuf, preferred_selection: Option<PathBuf>) {
        self.pending_browser_apply = false;
        self.browser_apply_deadline = None;
        self.queue_browser(directory, preferred_selection, false);
    }

    fn apply_browser_selection(&mut self) {
        self.apply_browser_selection_with_force(false);
    }

    fn apply_browser_selection_with_force(&mut self, force_reload: bool) {
        self.pending_browser_apply = false;
        self.browser_apply_deadline = None;
        self.cancel_read();
        let Some(entry) = self.browser_selected_entry_cloned() else {
            if let Some(directory) = self
                .state
                .browser
                .as_ref()
                .map(|browser| browser.listed_directory.clone())
            {
                self.load_right_pane_directory(directory);
            }
            return;
        };

        match entry.kind {
            BrowserEntryKind::Directory => {
                self.load_right_pane_directory(entry.path);
            }
            BrowserEntryKind::Media(_) => {
                self.load_right_pane_file(entry.path, force_reload);
            }
            BrowserEntryKind::UnsupportedFile => {
                self.stop_active_video();
                self.right_pane_error = None;
                self.state.mode = ViewMode::Preview;
                self.empty_media_target = entry.path.clone();
                self.status = format!("unsupported file: {}", entry.display_name);
            }
        }
    }

    fn load_right_pane_directory(&mut self, directory: PathBuf) {
        self.queue_directory(directory, None);
    }

    /// The user picked this file in the browser.
    fn load_right_pane_file(&mut self, path: PathBuf, force_reload: bool) {
        self.queue_file(path, force_reload, None, true);
    }

    fn sync_browser_to_current_path(&mut self) {
        let Some(current_path) = self.state.current_path() else {
            return;
        };
        let Some(browser) = self.state.browser.as_mut() else {
            return;
        };
        if let Some(index) = browser
            .entries
            .iter()
            .position(|entry| entry.path == current_path)
        {
            browser.selected_index = index;
            browser.scroll_to_selection = true;
            browser.remember_current_selection();
        }
    }

    /// Ask for what the view as just laid out needs decoded.
    fn ensure_requested(&mut self, ctx: &egui::Context) {
        let settles_in = self
            .preview_pane
            .settles_in(ctx.input(|input| input.time))
            .filter(|_| self.state.mode == ViewMode::Preview);
        let wanted = self.wanted_decodes(settles_in.is_none());
        let is_waiting = !wanted.is_empty();
        self.decoder.request(wanted);
        self.guide_thumb_store(is_waiting);
        // Nothing else wakes the window when the user lets go of its edge.
        if let Some(settles_in) = settles_in
            && self.window_focused
        {
            repaint_when_passed(ctx, settles_in);
        }
    }

    /// Tell the thumbnail store what the user looks at. Its background work has
    /// to wait while the user does.
    fn guide_thumb_store(&mut self, is_waiting: bool) {
        // While a scan runs, files come in all the time and their order is not
        // final. What is on screen is decoded and stored all the same.
        if self.view_complete && std::mem::take(&mut self.thumb_view_is_stale) {
            let entries = self.state.entries.iter();
            let keys = entries
                .map(|entry| TexKey::for_entry(entry, Variant::Thumb, self.decode_generation));
            self.decoder.thumbs.set_view(keys.collect());
        }
        let shown = match self.state.mode {
            ViewMode::Grid => {
                let rows = &self.last_visible_rows;
                rows.start * self.grid_cols..rows.end * self.grid_cols
            }
            // Where the grid will open.
            ViewMode::Preview | ViewMode::DeleteQueueGrid => {
                self.state.current_index..self.state.current_index + 1
            }
        };
        let may_fill = self.view_complete
            && !is_waiting
            && !self.preview_work_is_suspended()
            && !self.active_video_is_playing();
        self.decoder.thumbs.look_at(shown, may_fill);
    }

    /// How large to decode a variant for the current view.
    fn decode_size(&self, variant: Variant) -> DecodeSize {
        let cap = variant.decode_cap(self.max_texture_side);
        match (variant, self.preview_pane.size()) {
            (Variant::Fit, Some(pane)) => DecodeSize::Shown { pane, cap },
            _ => DecodeSize::Capped(cap),
        }
    }

    /// Everything the current view still needs decoded, most important first.
    /// Textures that are only too small wait until the pane `is_settled`.
    fn wanted_decodes(&mut self, is_settled: bool) -> Vec<(TexKey, DecodeJob)> {
        if self.preview_work_is_suspended()
            || self.browser_selected_is_unsupported()
            || self.right_pane_error.is_some()
            || self.paused_video_preview_active()
        {
            return Vec::new();
        }
        let (variant, indices, visible) = match self.state.mode {
            ViewMode::Preview => (self.preview_variant(), self.wanted_previews(), 0),
            ViewMode::Grid | ViewMode::DeleteQueueGrid => {
                let (cells, visible) = self.wanted_cells();
                (Variant::Thumb, cells, visible)
            }
        };
        // The thumbnails on screen must all fit in the cache, or they would
        // evict each other and be decoded again in every frame.
        let cells = if variant == Variant::Thumb {
            indices.len()
        } else {
            0
        };
        self.thumbs
            .set_max_bytes(self.thumb_budget().max(cells * THUMB_MAX_BYTES));
        let size = self.decode_size(variant);
        let mut wanted = Vec::with_capacity(indices.len());
        let mut embedded = Vec::new();
        // Least important first, so cached textures end up most recently used
        // in order of importance: the cache then evicts what is no longer
        // wanted first and the shown preview last.
        for (position, index) in indices.into_iter().enumerate().rev() {
            let Some(entry) = self.state.entries.get(index) else {
                continue;
            };
            let key = TexKey::for_entry(entry, variant, self.decode_generation);
            let will_do = self
                .textures(variant)
                .get(&key)
                .is_some_and(|cached| !is_settled || cached.is_enough(size));
            if !will_do && !self.failed.contains_key(&key) && !self.vram_failed.contains_key(&key) {
                let job = DecodeJob {
                    index,
                    size,
                    is_urgent: position < visible,
                };
                if job.is_urgent
                    && let Some(key) = self.wanted_embedded(&key)
                {
                    embedded.push((key, job));
                }
                wanted.push((key, job));
            }
        }
        // Reading an embedded picture takes next to no time, so all of them go
        // before the first thumbnail.
        wanted.append(&mut embedded);
        wanted.reverse();
        wanted
    }

    /// The shown entry, then its neighbours unless they cost too much memory.
    fn wanted_previews(&mut self) -> Vec<usize> {
        let current = self.state.current_index;
        let Some(entry) = self.state.entries.get(current) else {
            return Vec::new();
        };
        self.deferred_preview_prefetch.remove(&entry.path);
        let mut wanted = vec![current];
        if self.preview_variant() != Variant::Original && !self.vram_pressure {
            let entries = &self.state.entries;
            wanted.extend(
                preview_neighbours(current, entries.len(), self.selection_moving_forward).filter(
                    |&index| {
                        preview_decode_allowed(
                            index,
                            current,
                            &entries[index].path,
                            &self.deferred_preview_prefetch,
                        )
                    },
                ),
            );
        }
        wanted
    }

    /// The key of the picture that may be embedded in a photo, if that would help
    /// while its thumbnail `thumb` is decoded.
    fn wanted_embedded(&mut self, thumb: &TexKey) -> Option<TexKey> {
        if thumb.media_kind != MediaKind::Image(ImageKind::Jpeg)
            || self.decoder.thumbs.contains(thumb)
        {
            return None;
        }
        let key = thumb.with_variant(Variant::Embedded);
        let is_done = self.thumbs.get(&key).is_some() || self.failed.contains_key(&key);
        (!is_done).then_some(key)
    }

    /// The visible cells, then the rows around them unless VRAM is short. Also
    /// returns how many of them are visible.
    fn wanted_cells(&self) -> (Vec<usize>, usize) {
        let slots = self.grid_slots();
        let cols = self.grid_cols.max(1);
        let rows = &self.last_visible_rows;
        let end = (rows.end * cols).min(slots.len());
        let visible = end.saturating_sub(rows.start * cols);
        let cells = grid_decode_order(
            self.last_visible_rows.clone(),
            if self.vram_pressure {
                0
            } else {
                GRID_PREFETCH_ROWS
            },
            cols,
            slots.len(),
            self.grid_scrolling_down,
        )
        .filter_map(|slot| slots.get(slot))
        .collect();
        (cells, visible)
    }

    /// Which entry each grid cell shows. The library grid shows every entry
    /// in order, so it needs no per-frame list of indices.
    fn grid_slots(&self) -> GridSlots {
        match self.state.mode {
            ViewMode::DeleteQueueGrid => GridSlots::Queued(self.state.queued_indices()),
            _ => GridSlots::All(self.state.entries.len()),
        }
    }

    fn drain_results(&mut self, ctx: &egui::Context) {
        let start = Instant::now();
        let mut uploaded_bytes = 0usize;
        self.uploaded_last_frame.clear();
        let shown = (self.state.mode == ViewMode::Preview)
            .then(|| self.state.current_entry())
            .flatten()
            .map(|entry| TexKey::for_entry(entry, self.preview_variant(), self.decode_generation));
        for _ in 0..self.decoder.queue.result_count() {
            if uploaded_bytes > 0
                && (uploaded_bytes >= UPLOAD_BYTES_PER_FRAME
                    || start.elapsed() >= UPLOAD_TIME_PER_FRAME)
            {
                break;
            }
            let Some((key, result)) = self.decoder.next_result(shown.as_ref()) else {
                break;
            };
            if key.generation != self.decode_generation {
                continue;
            }
            let shows = |entry: &MediaEntry| {
                entry.path == key.path
                    && entry.file_len == key.file_len
                    && entry.modified == key.modified
                    && entry.media_kind == key.media_kind
            };
            if self.preview_work_is_suspended()
                || !(self.state.entries.get(result.job.index).is_some_and(shows)
                    || self.state.entries.iter().any(shows))
            {
                continue;
            }
            // A prefetch that finished after VRAM ran low would evict the
            // shown preview from the single-entry cache; drop it instead.
            if self.vram_pressure
                && key.variant.is_preview()
                && result.job.index != self.state.current_index
            {
                continue;
            }
            match key.variant {
                // The thumbnail was faster.
                Variant::Embedded if self.thumbs.contains(&key.with_variant(Variant::Thumb)) => {
                    continue;
                }
                // Nothing needs what was embedded any more.
                Variant::Thumb => {
                    let embedded = key.with_variant(Variant::Embedded);
                    self.thumbs.remove(&embedded);
                    self.failed.remove(&embedded);
                }
                _ => {}
            }
            match result.picture {
                Ok(DecodedPicture {
                    pixels: color,
                    source_size,
                }) => {
                    // The CPU takes smaller textures than most GPUs, and the
                    // window may have moved there since this was requested.
                    if color.size[0].max(color.size[1]) > self.max_texture_side as usize {
                        continue;
                    }
                    let size = result.job.size;
                    if self
                        .textures(key.variant)
                        .keeps(&key, color.pixels.len(), size)
                    {
                        continue;
                    }
                    let texture_bytes = u64::try_from(color.pixels.len())
                        .unwrap_or(u64::MAX)
                        .saturating_mul(4);
                    if let Some(free_bytes) = self.vram_free_bytes
                        && vram::upload_would_exhaust(texture_bytes, free_bytes)
                    {
                        tracing::warn!(
                            path = %key.path.display(),
                            texture_mib = texture_bytes / (1024 * 1024),
                            free_mib = free_bytes / (1024 * 1024),
                            "not enough free VRAM to upload texture"
                        );
                        if self.leaves_full_gpu() {
                            continue;
                        }
                        self.vram_failed.insert(
                            key,
                            VramShortfall {
                                needed_bytes: texture_bytes,
                                free_bytes: Some(free_bytes),
                                upload_failed: false,
                                system_memory: self.vram.uses_system_memory(),
                                at: Instant::now(),
                            },
                        );
                        continue;
                    }
                    uploaded_bytes = uploaded_bytes
                        .saturating_add(color.pixels.len().saturating_mul(4))
                        .max(1);
                    self.uploaded_last_frame.push((key.clone(), texture_bytes));
                    let handle = ctx.load_texture(
                        key.path.to_string_lossy(),
                        color,
                        egui::TextureOptions::LINEAR,
                    );
                    self.textures(key.variant).put(
                        key,
                        CachedTexture {
                            handle,
                            source_size,
                            decoded_for: size,
                        },
                    );
                }
                Err(error) => {
                    self.failed.insert(key, error);
                }
            }
        }
        if !self.preview_work_is_suspended() && self.decoder.queue.result_count() > 0 {
            ctx.request_repaint();
        }
    }

    fn drain_video_events(&mut self, ctx: &egui::Context) {
        let texture_uploads_enabled = !self.preview_work_is_suspended();
        for event in self.video_events.drain() {
            let Some(active) = self.active_video.as_mut() else {
                continue;
            };
            if active.handle.id() != event.playback_id || active.handle.path() != event.path {
                continue;
            }
            if let Some(position) = event.position {
                active.position = position;
            }
            if let Some(duration) = event.duration {
                active.duration = Some(duration);
            }
            let terminal_status = playback_terminal_status(event.ended, event.error.as_deref());
            let failed = event.error.is_some();
            if event.error.is_some() {
                active.ended = true;
            }
            if let Some(color) = event.frame
                && texture_uploads_enabled
                && should_apply_video_frame(active.handle.is_paused(), active.texture.is_some())
            {
                if let Some(texture) = active.texture.as_mut() {
                    texture.set(color, egui::TextureOptions::LINEAR);
                } else {
                    active.texture = Some(ctx.load_texture(
                        format!("video-playback:{}", event.path.display()),
                        color,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
            if event.ended {
                active.ended = true;
                active.handle.set_paused(true);
            }
            if let Some(status) = terminal_status {
                self.status = status;
                // What follows the video may take egui a second pass to lay out.
                ctx.request_repaint();
            }
            if !self.window_focused {
                continue;
            }
            match playback_end_action(event.ended, failed, self.repeat_video, self.auto_next) {
                PlaybackEndAction::None => {}
                PlaybackEndAction::RepeatCurrent => {
                    self.start_video_playback(event.path);
                    self.status = if self.video_muted {
                        "video repeating muted".to_owned()
                    } else {
                        "video repeating with audio".to_owned()
                    };
                }
                PlaybackEndAction::Advance => self.play_next_video_after_current(),
            }
        }
        self.sync_work_suspension_state();
    }

    fn current_is_video(&self) -> bool {
        if self.browser_selected_is_unsupported() || self.right_pane_error.is_some() {
            return false;
        }
        if self.browser_is_focused() && !self.browser_selected_is_previewed_media() {
            return false;
        }
        self.state
            .current_entry()
            .map(|entry| entry.media_kind.is_video())
            .unwrap_or(false)
    }

    fn active_video_for(&self, path: &Path) -> Option<&ActiveVideo> {
        self.active_video
            .as_ref()
            .filter(|active| active.handle.path() == path)
    }

    fn active_video_is_playing_for(&self, path: &Path) -> bool {
        self.active_video_for(path)
            .is_some_and(|active| !active.handle.is_paused() && !active.ended)
    }

    fn active_video_is_playing(&self) -> bool {
        self.active_video
            .as_ref()
            .is_some_and(|active| !active.handle.is_paused() && !active.ended)
    }

    fn paused_video_preview_active(&self) -> bool {
        if self.state.mode != ViewMode::Preview {
            return false;
        }
        let Some(current_path) = self.state.current_entry().map(|entry| &entry.path) else {
            return false;
        };
        self.active_video_for(current_path)
            .is_some_and(|active| active.handle.is_paused() && !active.ended)
    }

    fn preview_work_is_suspended(&self) -> bool {
        self.preview_work_suspended.load(Ordering::Acquire)
    }

    fn live_refresh_is_suspended(&self) -> bool {
        self.live_refresh_suspended.load(Ordering::Acquire)
    }

    fn sync_work_suspension_state(&mut self) {
        let preview_work_suspended = !self.window_focused
            || self.paused_video_preview_active()
            || self.media_actions_blocked();
        let was_preview_work_suspended = self
            .preview_work_suspended
            .swap(preview_work_suspended, Ordering::AcqRel);
        if preview_work_suspended && !was_preview_work_suspended {
            self.decoder.cancel_pending();
        }

        let live_refresh_suspended = !self.window_focused;
        let was_live_refresh_suspended = self
            .live_refresh_suspended
            .swap(live_refresh_suspended, Ordering::AcqRel);
        self.live_refresh_repaint_enabled
            .store(!live_refresh_suspended, Ordering::Release);
        if live_refresh_suspended && !was_live_refresh_suspended {
            // A view scan pauses on its worker and resumes on focus; other
            // reads are dropped and issued again then.
            if !self.media_stream_pending() {
                self.read_inflight = false;
                self.read_generation = self.read_generation.wrapping_add(1);
            }
            if self.media_refresh_inflight || self.browser_refresh_inflight {
                self.deferred_live_refresh_pending = true;
            }
            self.media_refresh_inflight = false;
            self.browser_refresh_inflight = false;
            // The metadata worker drops reads while suspended; request again later.
            self.metadata_inflight = None;
            if let Some(refresh) = &self.refresh {
                refresh.cancel_live();
            }
        }
    }

    /// The entry the info overlay describes, if the overlay is shown.
    fn info_overlay_entry(&self) -> Option<&MediaEntry> {
        if !self.state.show_info_overlay
            || self.browser_selected_is_unsupported()
            || self.right_pane_error.is_some()
        {
            return None;
        }
        self.state.current_entry()
    }

    /// Load dimensions and EXIF for whichever file the info overlay shows, so
    /// they follow the selection instead of only the file shown when it opened.
    fn ensure_info_metadata(&mut self) {
        if self.live_refresh_is_suspended() {
            return;
        }
        let Some(entry) = self.info_overlay_entry() else {
            return;
        };
        let is_entry = |other: &Option<MediaEntry>| {
            other.as_ref().is_some_and(|other| same_file(other, entry))
        };
        if (entry.dimensions_attempted && entry.exif_attempted)
            || is_entry(&self.metadata_inflight)
            || is_entry(&self.metadata_failed)
        {
            return;
        }
        let entry = entry.clone();
        let signal = Arc::clone(&self.decoder.repaint);
        let metadata = self.metadata.get_or_insert_with(|| {
            MetadataService::new(Arc::clone(&self.live_refresh_suspended), move || {
                let callback = signal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                callback();
            })
        });
        metadata.request(entry.clone());
        self.metadata_inflight = Some(entry);
    }

    fn drain_metadata_results(&mut self) {
        let results = self
            .metadata
            .as_ref()
            .map(MetadataService::drain)
            .unwrap_or_default();
        for result in results {
            self.handle_metadata_result(result);
        }
    }

    /// Store metadata on the entry it was read for, wherever it now sits in
    /// the list. A file that changed identity since the request is left alone.
    fn handle_metadata_result(&mut self, MetadataResult { requested, result }: MetadataResult) {
        if self
            .metadata_inflight
            .as_ref()
            .is_some_and(|inflight| same_file(inflight, &requested))
        {
            self.metadata_inflight = None;
        }
        let enriched = match result {
            Ok(enriched) => enriched,
            Err(error) => {
                self.status = format!("metadata failed: {error}");
                self.metadata_failed = Some(requested);
                return;
            }
        };
        if let Some(entry) = self
            .state
            .entries
            .iter_mut()
            .find(|entry| same_file(entry, &requested))
        {
            entry.dimensions = enriched.dimensions;
            entry.dimensions_attempted = enriched.dimensions_attempted;
            entry.exif_date = enriched.exif_date;
            entry.exif_orientation = enriched.exif_orientation;
            entry.exif_attempted = enriched.exif_attempted;
        }
    }

    fn active_video_progress_for(&self, path: &Path) -> Option<VideoProgress> {
        self.active_video_for(path)
            .and_then(|active| video_progress(active.position, active.duration))
    }

    fn active_current_video_can_seek(&self) -> bool {
        if self.browser_selected_is_unsupported() || self.right_pane_error.is_some() {
            return false;
        }
        if self.browser_is_focused() && !self.browser_selected_is_previewed_media() {
            return false;
        }
        self.state
            .current_entry()
            .filter(|entry| entry.media_kind.is_video())
            .and_then(|entry| self.active_video_for(&entry.path))
            .is_some_and(|active| !active.ended)
    }

    fn active_current_video_progress(&self) -> Option<VideoProgress> {
        self.state
            .current_entry()
            .filter(|entry| entry.media_kind.is_video())
            .and_then(|entry| self.active_video_progress_for(&entry.path))
    }

    fn show_video_progress_overlay(&mut self, now: f64) {
        if let Some(deadline) = video_progress_overlay_deadline_for_trigger(
            now,
            matches!(self.state.mode, ViewMode::Preview)
                && self.active_current_video_progress().is_some(),
        ) {
            self.video_progress_overlay_visible_until = deadline;
        }
    }

    fn hide_video_progress_overlay(&mut self) {
        self.video_progress_overlay_visible_until = 0.0;
    }

    fn handle_focus_change(&mut self, focused: bool) {
        let effect = focus_playback_effect(
            self.window_focused,
            focused,
            self.active_video_is_playing(),
            self.selection_autoplay_armed,
        );
        if effect.pause_video {
            if let Some(active) = &self.active_video {
                active.handle.set_paused(true);
            }
            self.status = "video paused: window lost focus".to_owned();
        }
        self.selection_autoplay_armed = effect.selection_autoplay_armed;
        self.window_focused = focused;
        self.sync_work_suspension_state();
    }

    fn start_pending_initial_video_autoplay(&mut self, focused: bool) {
        if self.media_actions_blocked() {
            return;
        }
        if let Some(path) = take_pending_initial_video_autoplay(
            focused,
            &mut self.pending_initial_video_autoplay,
            &self.state,
        ) {
            self.start_video_playback(path);
        }
    }

    fn stop_active_video(&mut self) {
        self.video_events.activate(0);
        if let Some(active) = self.active_video.take() {
            active.handle.stop();
        }
        self.sync_work_suspension_state();
        self.hide_video_progress_overlay();
    }

    fn start_video_playback(&mut self, path: PathBuf) {
        self.start_video_playback_from(
            path,
            Duration::ZERO,
            false,
            selection_autoplay_after_playback_start(),
        );
    }

    fn start_video_playback_from(
        &mut self,
        path: PathBuf,
        start_at: Duration,
        paused: bool,
        selection_autoplay_armed: bool,
    ) {
        if !self.window_focused || self.media_actions_blocked() {
            return;
        }
        self.stop_active_video();
        self.selection_autoplay_armed = selection_autoplay_armed;
        let handle = video::spawn_playback_with_repaint(
            path.clone(),
            // Unlike previews, whatever the size of the pane. swscale converts
            // a 4K frame at its own size in 2-4 ms, but needs 9-12 ms to shrink
            // it as sharply as a preview, which saves 1-2 ms of uploading.
            FIT_CAP,
            self.video_muted,
            start_at,
            paused,
            self.video_events.clone(),
            Arc::clone(&self.video_repaint),
        );
        self.active_video = Some(ActiveVideo {
            handle,
            texture: None,
            position: start_at,
            duration: None,
            ended: false,
        });
        self.sync_work_suspension_state();
        self.status = if paused {
            "video paused".to_owned()
        } else if self.video_muted {
            "video playing muted".to_owned()
        } else {
            "video playing with audio".to_owned()
        };
    }

    fn toggle_current_video_playback(&mut self) {
        if !self.window_focused || self.media_actions_blocked() {
            return;
        }
        let Some(entry) = self.state.current_entry() else {
            return;
        };
        if !entry.media_kind.is_video() {
            return;
        }
        let path = entry.path.clone();
        // Playing it is a choice of it: a reorder must not stop it.
        self.choose_selection();

        if let Some(active) = self.active_video.as_mut()
            && active.handle.path() == path
            && !active.ended
        {
            let paused = !active.handle.is_paused();
            active.handle.set_paused(paused);
            self.selection_autoplay_armed = selection_autoplay_after_pause_state(paused);
            self.sync_work_suspension_state();
            self.status = if paused {
                "video paused".to_owned()
            } else {
                "video playing".to_owned()
            };
            return;
        }

        self.start_video_playback(path);
    }

    fn seek_current_video(&mut self, direction: VideoSeekDirection, now: f64) -> bool {
        if self.media_actions_blocked() {
            return false;
        }
        let Some(entry) = self.state.current_entry() else {
            return false;
        };
        if !entry.media_kind.is_video() {
            return false;
        }
        let path = entry.path.clone();
        let Some((position, duration, was_paused)) = self
            .active_video_for(&path)
            .filter(|active| !active.ended)
            .map(|active| (active.position, active.duration, active.handle.is_paused()))
        else {
            return false;
        };
        let Some(target) = video_seek_target(position, duration, direction) else {
            self.status = "video duration unavailable".to_owned();
            return true;
        };
        let duration_for_overlay = duration;

        let selection_autoplay_armed = selection_autoplay_after_seek(was_paused);
        self.start_video_playback_from(path, target, was_paused, selection_autoplay_armed);
        if let Some(active) = self.active_video.as_mut() {
            active.duration = duration_for_overlay;
        }
        self.show_video_progress_overlay(now);
        let verb = match direction {
            VideoSeekDirection::Backward => "rewound",
            VideoSeekDirection::Forward => "fast-forwarded",
        };
        let state = if was_paused { "paused" } else { "playing" };
        self.status = format!("video {verb} 10% ({state})");
        true
    }

    fn autoplay_current_video_if_armed(&mut self) {
        let Some(entry) = self.state.current_entry() else {
            return;
        };
        if !should_autoplay_selected_video(self.selection_autoplay_armed, Some(entry)) {
            return;
        }
        let path = entry.path.clone();
        if self
            .active_video_for(&path)
            .is_some_and(|active| !active.handle.is_paused() && !active.ended)
        {
            return;
        }
        self.start_video_playback(path);
    }

    fn play_next_video_after_current(&mut self) {
        if let Some(index) = next_video_index_after(&self.state.entries, self.state.current_index) {
            self.set_current_index(index);
        } else {
            self.status = "video ended; no next video".to_owned();
        }
    }

    fn toggle_video_mute(&mut self) {
        self.video_muted = !self.video_muted;
        if let Some(active) = &self.active_video {
            active.handle.set_muted(self.video_muted);
        }
        self.status = if self.video_muted {
            "video muted".to_owned()
        } else {
            "video unmuted".to_owned()
        };
    }

    fn toggle_media_type_badges(&mut self) {
        self.media_type_badges_visible = !self.media_type_badges_visible;
        self.status = if self.media_type_badges_visible {
            "media badges shown".to_owned()
        } else {
            "media badges hidden".to_owned()
        };
    }

    fn toggle_auto_next(&mut self) {
        self.auto_next = !self.auto_next;
        self.status = if self.auto_next {
            "auto-next enabled".to_owned()
        } else {
            "auto-next disabled".to_owned()
        };
    }

    fn toggle_repeat_video(&mut self) {
        self.repeat_video = !self.repeat_video;
        self.status = if self.repeat_video {
            "video repeat enabled".to_owned()
        } else {
            "video repeat disabled".to_owned()
        };
    }

    /// The file or folder a yank acts on: the browser selection while the
    /// browser has focus, otherwise the selected media entry.
    fn yank_target(&self) -> Option<YankTarget> {
        let (path, kind) = if self.browser_is_focused() {
            let entry = self.browser_selected_entry()?;
            let kind = match &entry.kind {
                BrowserEntryKind::Directory => YankTargetKind::Folder,
                BrowserEntryKind::Media(MediaKind::Image(_)) => YankTargetKind::Image,
                BrowserEntryKind::Media(MediaKind::Video(_)) => YankTargetKind::Video,
                BrowserEntryKind::UnsupportedFile => YankTargetKind::OtherFile,
            };
            (entry.path.clone(), kind)
        } else {
            if self.browser_selected_is_unsupported() {
                return None;
            }
            let entry = self.state.current_entry()?;
            let kind = match entry.media_kind {
                MediaKind::Image(_) => YankTargetKind::Image,
                MediaKind::Video(_) => YankTargetKind::Video,
            };
            (entry.path.clone(), kind)
        };
        let path = std::path::absolute(&path).unwrap_or(path);
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Some(YankTarget { path, name, kind })
    }

    /// `y`: copy the selected file's path to the clipboard and yank it.
    fn yank_path(&mut self, ctx: &egui::Context) {
        let Some(target) = self.yank_target() else {
            self.status = "nothing to yank".to_owned();
            return;
        };
        let text = target.path.display().to_string();
        ctx.copy_text(text.clone());
        self.status = format!("yanked path: {text}");
        self.yank = Some(Yank {
            path: target.path,
            name: target.name,
            content: YankContent::Path,
        });
    }

    /// `Y`: copy the selected image to the clipboard at full resolution and
    /// yank it. The decode runs on the clipboard worker.
    fn yank_content(&mut self) {
        let Some(target) = self.yank_target() else {
            self.status = "nothing to yank".to_owned();
            return;
        };
        let what = match target.kind {
            YankTargetKind::Image => None,
            YankTargetKind::Video => Some("a video"),
            YankTargetKind::Folder => Some("a folder"),
            YankTargetKind::OtherFile => Some("this file"),
        };
        if let Some(what) = what {
            self.status = format!("can't copy the content of {what}; y yanks its path");
            return;
        }
        let signal = Arc::clone(&self.decoder.repaint);
        let clipboard = self.image_clipboard.get_or_insert_with(|| {
            ImageClipboard::new(system_image_writer(), move || {
                let callback = signal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                callback();
            })
        });
        let generation = clipboard.copy(target.path.clone());
        self.status = format!("copying image: {}…", target.name);
        self.yank = Some(Yank {
            path: target.path,
            name: target.name,
            content: YankContent::ImageCopying { generation },
        });
    }

    /// The folder `p` pastes into: the listed folder while the browser has
    /// focus, otherwise the selected entry's folder, so a recursive view
    /// pastes next to the file you are on.
    fn paste_directory(&self) -> PathBuf {
        if let Some(browser) = self.state.browser.as_ref()
            && browser.focus == BrowserPaneFocus::Browser
        {
            return browser.listed_directory.clone();
        }
        self.state
            .current_entry()
            .and_then(|entry| entry.path.parent())
            .map_or_else(|| self.state.directory.clone(), Path::to_path_buf)
    }

    /// `p`: copy the yanked file into the current folder, as
    /// `name-copy.ext`, `name-copy2.ext`, … when its name is taken.
    fn paste(&mut self) {
        let Some(yank) = &self.yank else {
            self.status = "nothing yanked: y or Y yanks the selected file".to_owned();
            return;
        };
        let source = yank.path.clone();
        self.status = format!("pasting {}…", yank.name);
        let directory = self.paste_directory();
        let signal = Arc::clone(&self.decoder.repaint);
        self.paster
            .get_or_insert_with(|| {
                FilePaster::new(move || {
                    let callback = signal
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    callback();
                })
            })
            .paste(source, directory);
    }

    fn drain_clipboard_results(&mut self) {
        let copies = self
            .image_clipboard
            .as_ref()
            .map(ImageClipboard::drain)
            .unwrap_or_default();
        for copy in copies {
            self.handle_image_copy_result(copy);
        }
        let pastes = self
            .paster
            .as_ref()
            .map(FilePaster::drain)
            .unwrap_or_default();
        for paste in pastes {
            self.handle_paste_result(paste);
        }
    }

    fn handle_image_copy_result(&mut self, copy: ImageCopyResult) {
        // A later yank replaced this one; its result no longer matters.
        let Some(yank) = self.yank.as_mut().filter(|yank| {
            yank.content
                == YankContent::ImageCopying {
                    generation: copy.generation,
                }
        }) else {
            return;
        };
        match copy.result {
            Ok((width, height)) => {
                yank.content = YankContent::Image;
                self.status = format!("yanked image: {} ({width}×{height})", yank.name);
            }
            Err(error) => {
                yank.content = YankContent::ImageFailed;
                self.status = format!("copy image failed: {error}");
            }
        }
    }

    fn handle_paste_result(&mut self, paste: PasteResult) {
        let copy = match paste.result {
            Ok(copy) => copy,
            Err(error) => {
                self.status = format!("paste failed: {error}");
                return;
            }
        };
        let name = copy
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        self.status = if paste.source.parent() == Some(paste.directory.as_path()) {
            format!("pasted {name}")
        } else {
            format!("pasted {name} into {}", paste.directory.display())
        };
        // Live watching shows the copy; without it, refresh the views now.
        if self.watcher.is_none() || self.watcher_error.is_some() {
            self.request_live_media_refresh();
            self.request_live_browser_refresh();
        }
    }

    fn set_current_index(&mut self, index: usize) {
        self.pending_live_navigation = None;
        let previous = self.state.current_index;
        self.state.current_index = index.min(self.state.entries.len().saturating_sub(1));
        self.finish_selection_change(previous);
    }

    fn finish_selection_change(&mut self, previous_index: usize) {
        if self.state.current_index != previous_index {
            self.selection_moving_forward = self.state.current_index > previous_index;
            self.stop_active_video();
            self.autoplay_current_video_if_armed();
        }
        self.sync_browser_to_current_path();
        self.scroll_to_current = true;
    }

    /// Switch recursion. Without an explicit sort choice the sort follows:
    /// name (path order) when recursive, discovery order when flat.
    fn set_recursive(&mut self, recursive: bool) {
        self.state.recursive = recursive;
        self.state.sort_mode =
            default_sort_mode(self.state.sort_mode, self.sort_explicit, recursive);
    }

    fn resort(&mut self, new_mode: SortMode) {
        self.sort_explicit = true;
        if self.stream_active() {
            // Sorting now would interrupt the scan; it sorts when it completes.
            self.state.sort_mode = new_mode;
            self.status = format!("sort: {new_mode:?} when the scan completes");
            return;
        }
        self.stop_active_video();
        self.begin_read(
            ReadJob::SortMedia {
                entries: self.state.entries.clone(),
                sort_mode: new_mode,
                locale: self.locale.clone(),
            },
            ReadEffect::SortMedia(new_mode),
        );
    }

    fn rescan(&mut self) {
        // Settings changes during navigation apply to the pending destination.
        if let Some(read) = &self.pending_read {
            match &read.effect {
                ReadEffect::Browse {
                    browser,
                    preferred,
                    preferred_chosen,
                    ..
                } => {
                    self.queue_browser_with_fallback(
                        browser.listed_directory.clone(),
                        preferred.clone(),
                        *preferred_chosen,
                        true,
                        None,
                    );
                    return;
                }
                ReadEffect::Load(load) => {
                    let load = load.clone();
                    if let Some(browser) = load.browser {
                        self.queue_browser(
                            browser.listed_directory.clone(),
                            browser.selected_path(),
                            true,
                        );
                    } else {
                        self.queue_view(load);
                    }
                    return;
                }
                _ => {}
            }
        }
        if self.state.browser.is_some() {
            self.refresh_browser_listing_preserving_selection();
            return;
        }
        self.queue_view(ViewLoad {
            directory: self.state.directory.clone(),
            selected_files: self.state.selected_files.clone(),
            preferred: self.state.current_path(),
            // The selection is carried over, chosen only if it was.
            preferred_chosen: false,
            required_file: None,
            mode: self.state.mode,
            target: self.empty_media_target.clone(),
            browser: None,
        });
    }

    fn attach_repaint(&mut self, ctx: &egui::Context) {
        let video_repaint_ctx = ctx.clone();
        let video_repaint_enabled = Arc::clone(&self.live_refresh_repaint_enabled);
        self.video_repaint = Arc::new(move || {
            request_background_repaint(&video_repaint_enabled, || {
                // egui paints twice for a request without a delay. That would
                // double the cost of playback, which the CPU notices.
                video_repaint_ctx.request_repaint_after(Duration::from_nanos(1));
            });
        });
        let decode_repaint_ctx = ctx.clone();
        let decode_repaint_enabled = Arc::clone(&self.live_refresh_repaint_enabled);
        *self
            .decoder
            .repaint
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::new(move || {
            request_background_repaint(&decode_repaint_enabled, || {
                decode_repaint_ctx.request_repaint();
            });
        });
        let signal = Arc::clone(&self.decoder.repaint);
        self.refresh.get_or_insert_with(|| {
            RefreshService::new(Arc::clone(&self.live_refresh_suspended), move || {
                let callback = signal
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                callback();
            })
        });
    }

    fn attach_watcher(&mut self, ctx: &egui::Context) {
        self.attach_repaint(ctx);
        let repaint_ctx = ctx.clone();
        let watcher_repaint_enabled = Arc::clone(&self.live_refresh_repaint_enabled);
        match MediaWatcher::new(move || {
            request_background_repaint(&watcher_repaint_enabled, || {
                repaint_ctx.request_repaint();
            });
        }) {
            Ok(watcher) => {
                let polling = watcher.is_polling();
                self.last_watch_status.polling = polling;
                self.watcher = Some(watcher);
                self.sync_watcher_paths();
                if polling && self.status.is_empty() {
                    self.status = "live watching via polling fallback".to_owned();
                }
            }
            Err(error) => {
                let message = format!("live watching unavailable: {error:#}");
                tracing::warn!(%message);
                self.watcher_error = Some(message.clone());
                self.status = message;
            }
        }
    }

    /// The small part of the watch set: the view's root (or the selected
    /// files' folders) and the browser's folder.
    fn desired_watch_base(&self) -> Vec<WatchPath> {
        let mut paths = Vec::new();
        if let Some(selected_files) = &self.state.selected_files {
            for file in selected_files {
                if let Some(parent) = file.parent() {
                    paths.push(WatchPath::new(parent.to_path_buf(), false));
                }
            }
        } else {
            paths.push(WatchPath::new(
                self.state.directory.clone(),
                self.state.recursive && !PER_FOLDER_WATCHES,
            ));
        }
        if let Some(browser) = &self.state.browser {
            paths.push(WatchPath::new(browser.listed_directory.clone(), false));
        }
        paths.sort_by(|a, b| a.path.cmp(&b.path).then(a.recursive.cmp(&b.recursive)));
        paths.dedup();
        paths
    }

    /// Whether the scanned folders are the current view's recursive tree, so
    /// each of them is watched individually.
    fn watches_scanned_tree(&self) -> bool {
        PER_FOLDER_WATCHES
            && self.state.selected_files.is_none()
            && self.state.recursive
            && self
                .scanned_tree
                .root
                .as_ref()
                .is_some_and(|root| root.root == self.state.directory && root.recursive)
    }

    /// Hand the watcher a new watch set when the wanted one changed. Cheap
    /// when nothing changed, so it runs every frame; registration itself
    /// happens on the watcher's own thread.
    fn sync_watcher_paths(&mut self) {
        if self.watcher.is_none() {
            return;
        }
        let tree = self.watches_scanned_tree();
        let signature = WatchSignature {
            base: self.desired_watch_base(),
            tree_version: tree.then_some(self.scanned_tree.version),
        };
        if self.watch_signature.as_ref() != Some(&signature) {
            let mut paths = signature.base.clone();
            if tree {
                paths.extend(
                    self.scanned_tree
                        .directories
                        .iter()
                        .map(|directory| WatchPath::new(directory.clone(), false)),
                );
            }
            let rescan_new = std::mem::take(&mut self.watch_rescan_new);
            if let Some(watcher) = &self.watcher {
                watcher.replace_paths(paths, rescan_new);
            }
            self.watch_signature = Some(signature);
        }
        self.apply_watch_status();
    }

    /// Report registration outcomes in the status bar once per change.
    fn apply_watch_status(&mut self) {
        let Some(status) = self.watcher.as_ref().and_then(MediaWatcher::take_status) else {
            return;
        };
        if status.polling && !self.last_watch_status.polling {
            self.status = "live watching via polling fallback".to_owned();
        }
        match &status.error {
            Some(error) => {
                let message = format!("live watch update failed: {error}");
                if self.watcher_error.as_deref() != Some(&message) {
                    tracing::warn!(%message);
                    self.status = message.clone();
                    self.watcher_error = Some(message);
                }
            }
            None => self.watcher_error = None,
        }
        if status.rescan_needed {
            self.request_live_media_refresh();
        }
        self.last_watch_status = status;
    }

    /// Record the folders a scan of the current view listed. A live refresh
    /// sets `rescan_new_folders`: folders it found that were not watched yet
    /// may have gained files before their watch existed.
    fn set_scanned_tree(
        &mut self,
        root: ScanOptions,
        directories: Vec<PathBuf>,
        rescan_new_folders: bool,
    ) {
        let directories = directories.into_iter().collect::<HashSet<_>>();
        let same_root = self.scanned_tree.root.as_ref() == Some(&root);
        if same_root && self.scanned_tree.directories == directories {
            return;
        }
        if rescan_new_folders && same_root && !directories.is_subset(&self.scanned_tree.directories)
        {
            // New folders may have gained files before their watch existed.
            self.watch_rescan_new = true;
        }
        self.scanned_tree.root = Some(root);
        self.scanned_tree.directories = directories;
        self.scanned_tree.version = self.scanned_tree.version.wrapping_add(1);
    }

    fn drain_watcher(&mut self) {
        let messages = self
            .watcher
            .as_ref()
            .map(MediaWatcher::drain)
            .unwrap_or_default();
        if messages.is_empty() {
            return;
        }

        let mut paths = Vec::new();
        let mut watcher_failed = false;
        for message in messages {
            match message {
                WatchMessage::Changed(changed) => paths.extend(changed),
                WatchMessage::Rescan => watcher_failed = true,
                WatchMessage::Error(error) => {
                    watcher_failed = true;
                    tracing::warn!(%error, "filesystem watcher event failed");
                    self.status = format!("live watch error: {error}; reconciling active views");
                }
            }
        }

        // A pending view may target a different directory from the one still displayed.
        // Preserve the notification and reconcile the committed view after the read.
        // A streaming view is already the new view, so only relevant changes
        // need a refresh once it completes.
        if (self.pending_read.is_some() && !self.stream_active()) || self.media_actions_blocked() {
            self.deferred_live_refresh_pending |= watcher_failed || !paths.is_empty();
            self.sync_watcher_paths();
            return;
        }

        let refresh_library = watcher_failed
            || paths.iter().any(|changed| {
                path_affects_media_state(changed, &self.state, &self.scanned_tree.directories)
            });
        let refresh_browser = watcher_failed
            || self.state.browser.as_ref().is_some_and(|browser| {
                paths.iter().any(|changed| {
                    path_affects_flat_directory(&changed.path, &browser.listed_directory)
                })
            });

        if (refresh_library || refresh_browser) && self.live_refresh_is_suspended() {
            self.deferred_live_refresh_pending = true;
            self.status = "live update deferred while window is unfocused".to_owned();
            self.sync_watcher_paths();
            return;
        }

        if refresh_library {
            self.request_live_media_refresh();
        }
        if refresh_browser {
            self.request_live_browser_refresh();
        }
        self.sync_watcher_paths();
    }

    fn media_refresh_scope(&self) -> MediaRefreshScope {
        if let Some(selected_files) = &self.state.selected_files {
            MediaRefreshScope::SelectedFiles {
                files: selected_files.iter().cloned().collect(),
                extensions: self.state.extensions.clone(),
            }
        } else {
            MediaRefreshScope::Directory(ScanOptions {
                root: self.state.directory.clone(),
                recursive: self.state.recursive,
                include_hidden: self.state.include_hidden,
                extensions: self.state.extensions.clone(),
            })
        }
    }

    fn browser_refresh_scope(&self) -> Option<BrowserRefreshScope> {
        let browser = self.state.browser.as_ref()?;
        Some(BrowserRefreshScope {
            directory: browser.listed_directory.clone(),
            include_hidden: self.state.include_hidden,
            extensions: self.state.extensions.clone(),
            sort_mode: browser.sort_mode,
        })
    }

    fn request_live_media_refresh(&mut self) {
        if self.live_refresh_is_suspended()
            || self.pending_read.is_some()
            || self.media_actions_blocked()
        {
            self.deferred_live_refresh_pending = true;
            return;
        }
        let scope = self.media_refresh_scope();
        self.media_refresh_generation = self.media_refresh_generation.wrapping_add(1);
        if let Some(refresh) = &self.refresh {
            self.media_refresh_inflight = true;
            refresh.request_media(
                self.media_refresh_generation,
                scope,
                self.state.entries.clone(),
                self.state.sort_mode,
                self.locale.clone(),
            );
        }
    }

    fn request_live_browser_refresh(&mut self) {
        if self.live_refresh_is_suspended()
            || self.pending_read.is_some()
            || self.media_actions_blocked()
        {
            self.deferred_live_refresh_pending = true;
            return;
        }
        let Some(scope) = self.browser_refresh_scope() else {
            return;
        };
        self.browser_refresh_generation = self.browser_refresh_generation.wrapping_add(1);
        if let Some(refresh) = &self.refresh {
            self.browser_refresh_inflight = true;
            refresh.request_browser(self.browser_refresh_generation, scope);
        }
    }

    fn flush_deferred_live_refresh(&mut self) {
        if !self.deferred_live_refresh_pending
            || self.live_refresh_is_suspended()
            || self.pending_read.is_some()
            || self.media_actions_blocked()
        {
            return;
        }
        self.deferred_live_refresh_pending = false;
        self.request_live_media_refresh();
        self.request_live_browser_refresh();
        self.status = "refreshing changes deferred while window was unfocused".to_owned();
    }

    fn drain_refresh_results(&mut self) {
        let results = self
            .refresh
            .as_ref()
            .map(RefreshService::drain)
            .unwrap_or_default();
        for result in results {
            self.handle_refresh_result(result);
        }
    }

    fn handle_refresh_result(&mut self, refresh: RefreshResult) {
        match refresh {
            RefreshResult::Read { generation, result } => {
                self.handle_read_result(generation, result)
            }
            RefreshResult::Stream(update) => self.handle_stream_update(update),
            RefreshResult::Refined(refinement) => self.handle_time_sort_refinement(refinement),
            RefreshResult::Media {
                generation,
                scope,
                sort_mode,
                result,
            } => {
                if generation != self.media_refresh_generation
                    || scope != self.media_refresh_scope()
                {
                    return;
                }
                if sort_mode != self.state.sort_mode {
                    self.media_refresh_inflight = false;
                    self.request_live_media_refresh();
                    return;
                }
                self.media_refresh_inflight = false;
                if self.live_refresh_is_suspended() {
                    self.deferred_live_refresh_pending = true;
                    return;
                }
                match result {
                    Ok(mut output) => {
                        if let MediaRefreshScope::Directory(options) = scope {
                            self.set_scanned_tree(
                                options,
                                std::mem::take(&mut output.directories),
                                true,
                            );
                        }
                        self.apply_live_media_entries(output)
                    }
                    Err(error) => {
                        self.pending_live_navigation = None;
                        self.status = format!("live refresh failed: {error}");
                    }
                }
            }
            RefreshResult::Browser {
                generation,
                scope,
                result,
            } => {
                if generation != self.browser_refresh_generation
                    || self.browser_refresh_scope().as_ref() != Some(&scope)
                {
                    return;
                }
                self.browser_refresh_inflight = false;
                if self.live_refresh_is_suspended() {
                    self.deferred_live_refresh_pending = true;
                    return;
                }
                match result {
                    Ok(entries) => {
                        self.apply_browser_listing_preserving_selection(entries);
                        self.sync_browser_to_current_path();
                    }
                    Err(error) => self.status = format!("browser live refresh failed: {error}"),
                }
            }
        }
    }

    fn apply_live_media_entries(&mut self, reconciliation: MediaRefreshOutput) {
        let previous_path = self.state.current_path();
        let old_queue = self.state.delete_queue.clone();
        if !reconciliation.changed() {
            self.pending_live_navigation = None;
            return;
        }
        // The refresh sorted with EXIF itself; an older refinement is stale.
        self.time_sort_refinement = None;
        if let Some(refresh) = &self.refresh {
            refresh.cancel_refinement();
        }

        let present_paths = reconciliation
            .entries
            .iter()
            .map(|entry| entry.path.as_path())
            .collect::<HashSet<_>>();
        self.deferred_preview_prefetch
            .retain(|path| present_paths.contains(path.as_path()));
        drop(present_paths);
        self.deferred_preview_prefetch.extend(
            reconciliation
                .entries
                .iter()
                .filter(|entry| !reconciliation.unchanged_paths.contains(&entry.path))
                .map(|entry| entry.path.clone()),
        );

        if previous_path
            .as_ref()
            .is_some_and(|path| reconciliation.invalidated_paths.contains(path))
        {
            self.stop_active_video();
        }
        self.state.delete_queue.retain(|path| {
            reconciliation.unchanged_paths.contains(path) && old_queue.contains(path)
        });
        let unqueued = old_queue
            .len()
            .saturating_sub(self.state.delete_queue.len());
        let added = reconciliation.added;
        let removed = reconciliation.removed;
        let updated = reconciliation.updated;
        self.state
            .set_entries_preserving_current(reconciliation.entries, previous_path);
        self.thumb_view_is_stale = true;
        if let Some(current_path) = self.state.current_path() {
            self.deferred_preview_prefetch.remove(&current_path);
        }
        self.sync_browser_to_current_path();
        self.scroll_to_current = true;
        self.status = format!("live update: +{} -{} ~{}", added, removed, updated);
        if unqueued > 0 {
            self.status
                .push_str(&format!("; unqueued {unqueued} changed deletion(s)"));
        }
        if let Some(delta) = self.pending_live_navigation.take() {
            self.move_by(delta);
        }
    }

    #[cfg(test)]
    fn reconcile_live_media(&mut self) {
        match scan_state_entries(&self.state) {
            Ok(entries) => {
                let reconciliation = prepare_media_refresh(
                    self.state.entries.clone(),
                    entries,
                    self.state.sort_mode,
                    self.locale.as_deref(),
                );
                self.apply_live_media_entries(reconciliation);
            }
            Err(error) => self.status = format!("live refresh failed: {error}"),
        }
    }

    fn confirm_delete(&mut self) {
        if self.media_actions_blocked() {
            return;
        }
        // A streaming scan may continue, because it is told below what was
        // deleted; any other read could restore deleted entries.
        if !self.stream_active() {
            self.cancel_read();
        }
        self.stop_active_video();
        self.state.confirm_delete = false;
        let report = delete::delete_queued(&mut self.state, self.dry_run);
        self.thumb_view_is_stale = true;
        if !report.dry_run
            && let Some(scan) = self.scan_view_mut()
        {
            scan.deleted.extend(report.deleted.iter().cloned());
        }
        let verb = if report.dry_run {
            "would delete"
        } else {
            "deleted"
        };
        if report.failed.is_empty() {
            self.status = format!("{verb} {} files", report.deleted.len());
        } else {
            self.status = format!(
                "{verb} {}; failed {}",
                report.deleted.len(),
                report.failed.len()
            );
        }
        if self.state.entries.is_empty() {
            self.state.mode = ViewMode::Preview;
        }
        if self.state.browser.is_some() {
            self.refresh_browser_listing_preserving_selection();
        }
        self.scroll_to_current = true;
    }

    fn sync_preview_pan(&mut self) {
        let key = (self.state.mode == ViewMode::Preview
            && self.state.zoom_mode == ZoomMode::OriginalPixels
            && self.right_pane_error.is_none()
            && !self.browser_selected_is_unsupported())
        .then(|| {
            self.state
                .current_entry()
                .map(|entry| TexKey::for_entry(entry, Variant::Original, self.decode_generation))
        })
        .flatten();
        if self.preview_pan.key != key {
            self.preview_pan = PreviewPan {
                key,
                ..Default::default()
            };
        }
    }

    fn handle_input(&mut self, ctx: &egui::Context) {
        use egui::Key;
        self.sync_preview_pan();
        // Confirmation modal swallows everything except y/n/esc.
        if self.state.confirm_delete && !self.media_actions_blocked() {
            ctx.input(|i| {
                if i.key_pressed(Key::Y) {
                    self.confirm_delete();
                } else if i.key_pressed(Key::N) || i.key_pressed(Key::Escape) {
                    self.state.confirm_delete = false;
                    self.status = "delete cancelled".to_owned();
                }
            });
            return;
        }

        let cols = self.grid_cols.max(1);
        let rows = self.grid_rows.max(1);
        let in_grid = matches!(self.state.mode, ViewMode::Grid | ViewMode::DeleteQueueGrid);
        let browser_half_page = (self.browser_rows / 2).max(1) as isize;

        // Viewport commands must be issued OUTSIDE the input closure — calling
        // them while ctx.input() holds the context lock silently drops them.
        let mut close = false;
        let mut toggle_fullscreen = false;
        let mut clipboard_key = None;

        ctx.input(|i| {
            if i.modifiers.ctrl && i.modifiers.alt {
                let left = i.key_pressed(Key::H) || i.key_pressed(Key::ArrowLeft);
                let right = i.key_pressed(Key::L) || i.key_pressed(Key::ArrowRight);
                let up = i.key_pressed(Key::K) || i.key_pressed(Key::ArrowUp);
                let down = i.key_pressed(Key::J) || i.key_pressed(Key::ArrowDown);
                if left || right || up || down {
                    if !self.browser_is_focused() && !self.media_actions_blocked() {
                        // Moving the viewport left/up moves the image right/down.
                        self.preview_pan.move_by(
                            egui::vec2(
                                i32::from(left) as f32 - i32::from(right) as f32,
                                i32::from(up) as f32 - i32::from(down) as f32,
                            ) * PREVIEW_PAN_STEP,
                        );
                    }
                    return;
                }
            }
            if i.key_pressed(Key::Q) {
                close = true;
            }
            if i.key_pressed(Key::Escape) {
                // Escape peels back one layer: overlay → grid → quit.
                if self.state.show_help_overlay || self.state.show_info_overlay {
                    self.state.show_help_overlay = false;
                    self.state.show_info_overlay = false;
                } else if in_grid && !self.browser_is_focused() {
                    self.choose_selection();
                    self.state.mode = ViewMode::Preview;
                } else {
                    close = true;
                }
            }

            if i.key_pressed(Key::E) && !i.modifiers.ctrl {
                self.toggle_browser_view();
            }
            if i.modifiers.ctrl && i.key_pressed(Key::L) {
                self.set_browser_focus(BrowserPaneFocus::Preview);
            }
            if i.modifiers.ctrl && i.key_pressed(Key::H) {
                self.set_browser_focus(BrowserPaneFocus::Browser);
            }
            if i.key_pressed(Key::Period) && !i.modifiers.ctrl {
                self.toggle_hidden_files();
            }

            // Input routes to exactly one pane. An unsupported browser
            // selection blanks the right pane, so its shortcuts are parked
            // until the selection changes.
            let browser_focused = self.browser_is_focused();
            let unsupported_selected = self.browser_selected_is_unsupported();
            let right_pane_active = !browser_focused
                && !unsupported_selected
                && self.right_pane_error.is_none()
                && !self.media_actions_blocked();

            // Keys that follow the active video rather than a pane.
            if i.key_pressed(Key::Space) && self.current_is_video() {
                self.toggle_current_video_playback();
            }
            if !unsupported_selected && i.key_pressed(Key::M) {
                self.toggle_video_mute();
            }
            if i.key_pressed(Key::U) && !i.modifiers.ctrl {
                match contextual_u_key_action(self.active_current_video_can_seek()) {
                    UKeyAction::SeekBackward => {
                        self.seek_current_video(VideoSeekDirection::Backward, i.time);
                    }
                    UKeyAction::Unqueue => {
                        if right_pane_active {
                            self.choose_selection();
                            self.state.unqueue_current();
                            self.status = format!("queued: {}", self.state.queue_count());
                        }
                    }
                }
            }
            if i.key_pressed(Key::O) && !i.modifiers.ctrl {
                self.seek_current_video(VideoSeekDirection::Forward, i.time);
            }
            if i.key_pressed(Key::S) && !i.modifiers.ctrl {
                self.show_video_progress_overlay(i.time);
            }
            if i.key_pressed(Key::Y) && !i.modifiers.ctrl {
                clipboard_key = Some(if i.modifiers.shift {
                    ClipboardKey::YankContent
                } else {
                    ClipboardKey::YankPath
                });
            }
            if i.key_pressed(Key::P) && !i.modifiers.ctrl && !i.modifiers.shift {
                clipboard_key = Some(ClipboardKey::Paste);
            }

            // Global toggles.
            if i.key_pressed(Key::F) {
                toggle_fullscreen = true;
            }
            if i.key_pressed(Key::A) && !i.modifiers.ctrl {
                if i.modifiers.shift {
                    self.toggle_repeat_video();
                } else {
                    self.toggle_auto_next();
                }
            }
            if i.key_pressed(Key::Questionmark) {
                self.state.show_help_overlay = !self.state.show_help_overlay;
            }
            if i.key_pressed(Key::R) {
                if i.modifiers.ctrl {
                    // Ctrl+R: delete the queued files (with confirmation).
                    if right_pane_active {
                        if self.state.queue_count() == 0 {
                            self.status = "delete queue is empty".to_owned();
                        } else {
                            self.state.confirm_delete = true;
                        }
                    }
                } else if i.modifiers.shift {
                    // Shift+R: rescan the directory.
                    self.pending_rescan = true;
                } else if self.state.is_selected_file_scope() {
                    // In selected-file mode, keep rescans scoped to the explicit file set.
                    self.pending_rescan = true;
                } else {
                    // r: toggle recursive scanning, then rescan.
                    self.set_recursive(!self.state.recursive);
                    self.pending_rescan = true;
                }
            }

            if browser_focused {
                // Browser pane: j/k move, ctrl+d/u half-page, l/h (or ←/→)
                // descend into or leave a folder, enter activates the entry.
                if i.key_pressed(Key::J) || i.key_pressed(Key::ArrowDown) {
                    self.move_browser_selection(1);
                }
                if i.key_pressed(Key::K) || i.key_pressed(Key::ArrowUp) {
                    self.move_browser_selection(-1);
                }
                if i.modifiers.ctrl && i.key_pressed(Key::D) {
                    self.move_browser_selection(browser_half_page);
                }
                if i.modifiers.ctrl && i.key_pressed(Key::U) {
                    self.move_browser_selection(-browser_half_page);
                }
                if !i.modifiers.ctrl && (i.key_pressed(Key::L) || i.key_pressed(Key::ArrowRight)) {
                    self.enter_selected_browser_directory();
                }
                if !i.modifiers.ctrl && (i.key_pressed(Key::H) || i.key_pressed(Key::ArrowLeft)) {
                    self.open_browser_parent();
                }
                if i.key_pressed(Key::Enter) {
                    self.activate_selected_browser_entry();
                }
                if i.key_pressed(Key::Home) {
                    self.select_browser_index(0);
                }
                if i.key_pressed(Key::End)
                    && let Some(browser) = self.state.browser.as_ref()
                {
                    self.select_browser_index(browser.entries.len().saturating_sub(1));
                }
                if i.key_pressed(Key::T)
                    && let Some(browser) = self.state.browser.as_ref()
                {
                    self.resort_browser(sorter::next_time_sort(
                        self.pending_browser_sort_mode()
                            .unwrap_or(browser.sort_mode),
                    ));
                }
                if i.key_pressed(Key::N)
                    && let Some(browser) = self.state.browser.as_ref()
                {
                    self.resort_browser(sorter::next_name_sort(
                        self.pending_browser_sort_mode()
                            .unwrap_or(browser.sort_mode),
                    ));
                }
            } else if right_pane_active {
                if in_grid {
                    // Vim-style spatial navigation in the library grid:
                    // h/l move within a row, j/k move between rows, ctrl+d/u
                    // half-page. Plain moves ignore ctrl so the ctrl+h/ctrl+l
                    // pane-focus chords don't also step the selection.
                    if !i.modifiers.ctrl {
                        if i.key_pressed(Key::H) || i.key_pressed(Key::ArrowLeft) {
                            self.move_by(-1);
                        }
                        if i.key_pressed(Key::L) || i.key_pressed(Key::ArrowRight) {
                            self.move_by(1);
                        }
                        if i.key_pressed(Key::K) || i.key_pressed(Key::ArrowUp) {
                            self.move_by(-(cols as isize));
                        }
                        if i.key_pressed(Key::J) || i.key_pressed(Key::ArrowDown) {
                            self.move_by(cols as isize);
                        }
                    }
                    let half_page = (rows / 2).max(1) as isize * cols as isize;
                    if i.modifiers.ctrl && i.key_pressed(Key::D) {
                        self.move_by(half_page);
                    }
                    if i.modifiers.ctrl && i.key_pressed(Key::U) {
                        self.move_by(-half_page);
                    }
                } else if !i.modifiers.ctrl {
                    // Preview is a one-wide list: h/k/←/↑ previous, l/j/→/↓
                    // next. Ctrl-modified presses belong to the pane-focus
                    // chords, not navigation.
                    if i.key_pressed(Key::L)
                        || i.key_pressed(Key::J)
                        || i.key_pressed(Key::ArrowRight)
                        || i.key_pressed(Key::ArrowDown)
                    {
                        self.move_by(1);
                    }
                    if i.key_pressed(Key::H)
                        || i.key_pressed(Key::K)
                        || i.key_pressed(Key::ArrowLeft)
                        || i.key_pressed(Key::ArrowUp)
                    {
                        self.move_by(-1);
                    }
                }
                if i.key_pressed(Key::Home) {
                    self.choose_selection();
                    let previous = self.state.current_index;
                    self.state.first();
                    self.finish_selection_change(previous);
                }
                if i.key_pressed(Key::End) {
                    self.choose_selection();
                    let previous = self.state.current_index;
                    self.state.last();
                    self.finish_selection_change(previous);
                }

                // Delete queue.
                if i.modifiers.shift && i.key_pressed(Key::D) {
                    let before = self.state.current_index;
                    self.state.enter_delete_queue_grid();
                    self.finish_selection_change(before);
                } else if i.key_pressed(Key::D) && !i.modifiers.ctrl {
                    self.toggle_queue_current_and_select_next_media();
                }

                // Views / overlays / zoom / sort.
                if i.key_pressed(Key::G) {
                    self.state.mode = match self.state.mode {
                        ViewMode::Preview => ViewMode::Grid,
                        ViewMode::Grid | ViewMode::DeleteQueueGrid => {
                            self.choose_selection();
                            ViewMode::Preview
                        }
                    };
                    self.scroll_to_current = true;
                }
                if in_grid && i.key_pressed(Key::Enter) {
                    self.choose_selection();
                    self.state.mode = ViewMode::Preview;
                }
                if i.key_pressed(Key::Z) {
                    self.state.zoom_mode = self.state.zoom_mode.next();
                }
                if i.key_pressed(Key::B) {
                    self.toggle_media_type_badges();
                }
                if i.key_pressed(Key::T) {
                    self.pending_sort =
                        Some(sorter::next_time_sort(self.pending_media_sort_mode()));
                }
                if i.key_pressed(Key::N) {
                    self.pending_sort =
                        Some(sorter::next_name_sort(self.pending_media_sort_mode()));
                }
                if i.key_pressed(Key::I) {
                    self.state.show_info_overlay = !self.state.show_info_overlay;
                }
            }
        });

        match clipboard_key {
            Some(ClipboardKey::YankPath) => self.yank_path(ctx),
            Some(ClipboardKey::YankContent) => self.yank_content(),
            Some(ClipboardKey::Paste) => self.paste(),
            None => {}
        }
        if let Some(mode) = self.pending_sort.take() {
            self.resort(mode);
        }
        if std::mem::take(&mut self.pending_rescan) {
            self.rescan();
        }
        if toggle_fullscreen {
            self.fullscreen = !self.fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
        }
        if close {
            self.stop_active_video();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn draw_browser_pane(&mut self, ui: &mut egui::Ui) {
        let Some(browser) = self.state.browser.as_ref() else {
            return;
        };
        let listed_directory = browser.listed_directory.clone();
        let entry_count = browser.entries.len();
        let selected_index = browser.selected_index;
        let scroll_requested = browser.scroll_to_selection;
        let focused = browser.focus == BrowserPaneFocus::Browser;
        let header = if self.state.include_hidden {
            format!("{}  [hidden]", listed_directory.display())
        } else {
            listed_directory.display().to_string()
        };

        let accent = ui.visuals().selection.bg_fill;
        let title = egui::RichText::new("Files").strong();
        ui.label(if focused { title.color(accent) } else { title });
        ui.add_space(2.0);
        let header_font = egui::FontId::monospace(10.0);
        let header_text = left_elided_text(ui, &header, &header_font, ui.available_width());
        ui.label(egui::RichText::new(header_text).font(header_font));
        // Accent underline marks the pane that owns keyboard input.
        draw_pane_focus_line(ui, focused);

        if entry_count == 0 {
            ui.centered_and_justified(|ui| {
                ui.label("No visible files.");
            });
            return;
        }

        let available_height = ui.available_height();
        self.browser_rows = ((available_height / BROWSER_ROW_HEIGHT).floor() as usize).max(1);
        let mut scroll = egui::ScrollArea::vertical();
        // On navigation, scroll only when the selected row is off-screen, so
        // in-view moves don't jump the viewport around.
        if scroll_requested && !self.last_browser_visible_rows.contains(&selected_index) {
            let target = (selected_index as f32 * BROWSER_ROW_HEIGHT
                - (available_height - BROWSER_ROW_HEIGHT) * 0.5)
                .max(0.0);
            scroll = scroll.vertical_scroll_offset(target);
        }
        let mut shown = 0..0;
        scroll.show_rows(ui, BROWSER_ROW_HEIGHT, entry_count, |ui, row_range| {
            shown = row_range.clone();
            for index in row_range {
                self.draw_browser_row(ui, index);
            }
        });
        self.last_browser_visible_rows = shown;
        if let Some(browser) = self.state.browser.as_mut() {
            browser.scroll_to_selection = false;
        }
    }

    fn draw_browser_row(&mut self, ui: &mut egui::Ui, index: usize) {
        let Some(browser) = self.state.browser.as_ref() else {
            return;
        };
        let Some(entry) = browser.entries.get(index).cloned() else {
            return;
        };
        let selected = index == browser.selected_index;
        let focused = browser.focus == BrowserPaneFocus::Browser;
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), BROWSER_ROW_HEIGHT),
            egui::Sense::click(),
        );

        // The focused pane carries the full selection accent; unfocused keeps
        // a dimmed version so the eye tracks which pane owns input.
        let mut text_color = ui.visuals().text_color();
        if selected {
            let fill = if focused {
                ui.visuals().selection.bg_fill
            } else {
                ui.visuals().selection.bg_fill.gamma_multiply(0.35)
            };
            ui.painter()
                .rect_filled(rect.shrink2(egui::vec2(0.0, 1.0)), 3.0, fill);
            text_color = if focused {
                ui.visuals().selection.stroke.color
            } else {
                ui.visuals().strong_text_color()
            };
        } else if response.hovered() {
            ui.painter().rect_filled(
                rect.shrink2(egui::vec2(0.0, 1.0)),
                3.0,
                ui.visuals().faint_bg_color,
            );
        }

        let icon_rect = egui::Rect::from_min_size(
            rect.left_center() + egui::vec2(8.0, -8.0),
            egui::vec2(16.0, 16.0),
        );
        draw_browser_icon(ui, icon_rect, &entry.kind);
        let text_pos = egui::pos2(icon_rect.right() + 8.0, rect.center().y);
        ui.painter().text(
            text_pos,
            egui::Align2::LEFT_CENTER,
            entry.display_name.clone(),
            egui::FontId::proportional(13.0),
            text_color,
        );

        if response.clicked() {
            self.select_browser_index(index);
        }
        if response.double_clicked() && entry.kind == BrowserEntryKind::Directory {
            self.select_browser_index(index);
            self.enter_selected_browser_directory();
        }
    }

    fn draw_browser_right_pane(&mut self, ui: &mut egui::Ui) {
        let focused = self
            .state
            .browser
            .as_ref()
            .is_some_and(|browser| browser.focus == BrowserPaneFocus::Preview);
        draw_pane_focus_line(ui, focused);
        if let Some(error) = &self.right_pane_error {
            ui.centered_and_justified(|ui| {
                ui.label(error);
            });
            return;
        }
        if let Some(entry) = self.browser_selected_entry()
            && entry.kind == BrowserEntryKind::UnsupportedFile
        {
            draw_unsupported_file_message(ui, &entry.path);
            return;
        }
        self.draw_media(ui);
    }

    /// Fill the rest of the media pane with the preview or a grid.
    fn draw_media(&mut self, ui: &mut egui::Ui) {
        // Measured in the grid too: a double click there opens the preview.
        let size = ui.available_size() * ui.ctx().pixels_per_point();
        let now = ui.input(|input| input.time);
        self.preview_pane
            .lay_out((size.x.ceil() as u32, size.y.ceil() as u32), now);
        match self.state.mode {
            ViewMode::Preview => self.draw_preview(ui),
            ViewMode::Grid | ViewMode::DeleteQueueGrid => self.draw_grid(ui),
        }
    }

    fn draw_preview(&mut self, ui: &mut egui::Ui) {
        self.sync_preview_pan();
        let variant = self.preview_variant();
        let Some(entry) = self.state.current_entry() else {
            self.draw_empty_media(ui);
            return;
        };
        let key = TexKey::for_entry(entry, variant, self.decode_generation);
        let name = entry.display_name.clone();
        let progress = self.active_video_progress_for(&entry.path);

        let picture = self
            .active_video_for(&entry.path)
            .and_then(|active| active.texture.clone())
            .map(|handle| {
                let size = handle.size_vec2();
                (handle, size)
            })
            .or_else(|| self.cached_picture(&key));

        if let Some((handle, size)) = picture {
            let (container_rect, _response) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::hover());
            let draw = size * preview_scale(self.state.zoom_mode, container_rect.size(), size);
            self.preview_pan.limit = if self.state.zoom_mode == ZoomMode::OriginalPixels {
                ((draw - container_rect.size()) * 0.5).max(egui::Vec2::ZERO)
            } else {
                egui::Vec2::ZERO
            };
            self.preview_pan.move_by(egui::Vec2::ZERO);
            let image_rect = egui::Rect::from_center_size(
                container_rect.center() + self.preview_pan.offset,
                draw,
            );
            if self.preview_pan.limit != egui::Vec2::ZERO && !self.state.confirm_delete {
                let response = ui.interact(
                    image_rect.intersect(container_rect),
                    ui.id().with("preview-pan"),
                    egui::Sense::drag(),
                );
                if response.dragged_by(egui::PointerButton::Primary) {
                    self.preview_pan.move_by(response.drag_delta());
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
            }
            let image_rect = egui::Rect::from_center_size(
                container_rect.center() + self.preview_pan.offset,
                draw,
            );
            ui.painter()
                .with_clip_rect(container_rect.intersect(ui.clip_rect()))
                .image(
                    handle.id(),
                    image_rect,
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            self.draw_video_progress_overlay(ui, image_rect.intersect(container_rect), progress);
        } else if let Some(shortfall) = self.vram_failed.get(&key) {
            ui.centered_and_justified(|ui| {
                ui.label(shortfall.describe(&name));
            });
        } else if let Some(error) = self.failed.get(&key) {
            ui.centered_and_justified(|ui| {
                ui.label(format!("Failed to decode {name}\n{error}"));
            });
        } else {
            ui.centered_and_justified(|ui| {
                ui.label(format!("Loading {name}…"));
            });
        }
    }

    /// The best cached texture for the preview `key`, and the size to draw it
    /// at. The size follows from the picture alone, so nothing moves when the
    /// texture is replaced. An error takes the place of textures that are only
    /// meant to be shown until the preview is there.
    fn cached_picture(&mut self, key: &TexKey) -> Option<(egui::TextureHandle, egui::Vec2)> {
        let explained = self.vram_failed.contains_key(key) || self.failed.contains_key(key);
        let cached = [key.variant]
            .into_iter()
            .chain([
                Variant::Original,
                Variant::Fit,
                Variant::Thumb,
                Variant::Embedded,
            ])
            .filter(|variant| *variant == key.variant || !explained)
            .find_map(|variant| {
                self.textures(variant)
                    .get(&key.with_variant(variant))
                    .cloned()
            })?;
        let cap = key.variant.decode_cap(self.max_texture_side);
        let (width, height) = capped_dimensions(cached.source_size, cap);
        Some((cached.handle, egui::vec2(width as f32, height as f32)))
    }

    /// An empty view says so, unless media is still being looked for.
    fn draw_empty_media(&self, ui: &mut egui::Ui) {
        if self.media_stream_pending() {
            ui.centered_and_justified(|ui| {
                ui.label(format!("Scanning {}…", self.empty_media_target.display()));
            });
        } else {
            draw_empty_media_message(ui, &self.empty_media_target);
        }
    }

    /// The status bar text for a pending read, with a scan's progress.
    fn read_status(&self) -> Option<String> {
        let read = self.pending_read.as_ref()?;
        let ReadEffect::Streaming(scan) = &read.effect else {
            return Some("loading…".to_owned());
        };
        let sorting = if self.state.sort_mode != scan.sort_mode
            || !sorter::scan_order_is_final(scan.sort_mode)
            || self.state.is_selected_file_scope()
        {
            "; sorting when the scan completes"
        } else {
            ""
        };
        Some(format!(
            "scanning… {} media files in {} folders{sorting}",
            scan.progress.files, scan.progress.directories
        ))
    }

    fn draw_video_progress_overlay(
        &self,
        ui: &mut egui::Ui,
        video_rect: egui::Rect,
        progress: Option<VideoProgress>,
    ) {
        if !self.window_focused {
            return;
        }
        let now = ui.ctx().input(|input| input.time);
        let target_visible = progress.is_some()
            && video_progress_overlay_target_visible(
                now,
                self.video_progress_overlay_visible_until,
            );
        let alpha = ui.ctx().animate_bool_with_time(
            egui::Id::new("video-progress-overlay"),
            target_visible,
            VIDEO_PROGRESS_OVERLAY_FADE_SECONDS,
        );
        let Some(progress) = progress else {
            return;
        };
        if alpha <= 0.01 || video_rect.width() < 96.0 || video_rect.height() < 54.0 {
            return;
        }

        let margin = (video_rect.width() * 0.035).clamp(8.0, 18.0);
        let overlay_height = 38.0_f32.min((video_rect.height() - margin * 2.0).max(0.0));
        if overlay_height < 24.0 {
            return;
        }
        let overlay_rect = egui::Rect::from_min_max(
            egui::pos2(
                video_rect.left() + margin,
                video_rect.bottom() - margin - overlay_height,
            ),
            egui::pos2(video_rect.right() - margin, video_rect.bottom() - margin),
        );
        if overlay_rect.width() < 80.0 {
            return;
        }

        let painter = ui.painter();
        painter.rect_filled(
            overlay_rect,
            6.0,
            egui::Color32::from_black_alpha(scaled_alpha(alpha, 150)),
        );

        let inner = overlay_rect.shrink2(egui::vec2(10.0, 8.0));
        let label_y = inner.top() + 6.0;
        let text_color = egui::Color32::from_white_alpha(scaled_alpha(alpha, 230));
        painter.text(
            egui::pos2(inner.left(), label_y),
            egui::Align2::LEFT_CENTER,
            format_video_timestamp(progress.position),
            egui::FontId::proportional(12.0),
            text_color,
        );
        painter.text(
            egui::pos2(inner.right(), label_y),
            egui::Align2::RIGHT_CENTER,
            format_video_timestamp(progress.duration),
            egui::FontId::proportional(12.0),
            text_color,
        );

        let bar_rect = egui::Rect::from_min_max(
            egui::pos2(inner.left(), inner.bottom() - 7.0),
            egui::pos2(inner.right(), inner.bottom() - 2.0),
        );
        painter.rect_filled(
            bar_rect,
            3.0,
            egui::Color32::from_white_alpha(scaled_alpha(alpha, 70)),
        );
        let fill_width = bar_rect.width() * progress.fraction;
        if fill_width > 0.5 {
            let fill_rect = egui::Rect::from_min_max(
                bar_rect.left_top(),
                egui::pos2(bar_rect.left() + fill_width, bar_rect.bottom()),
            );
            painter.rect_filled(
                fill_rect,
                3.0,
                egui::Color32::from_rgba_unmultiplied(94, 204, 255, scaled_alpha(alpha, 240)),
            );
        }
    }

    fn draw_grid(&mut self, ui: &mut egui::Ui) {
        let indices = self.grid_slots();
        if indices.is_empty() {
            if self.state.mode == ViewMode::DeleteQueueGrid {
                ui.centered_and_justified(|ui| {
                    ui.label("Delete queue is empty.");
                });
            } else {
                self.draw_empty_media(ui);
            }
            return;
        }

        let spacing = 8.0;
        ui.spacing_mut().item_spacing = egui::vec2(spacing, spacing);
        let pitch = CELL + spacing;
        let avail_height = ui.available_height();
        let cols = (((ui.available_width() + spacing) / pitch).floor() as usize).max(1);
        let visible_rows = (((avail_height + spacing) / pitch).floor() as usize).max(1);
        let total_rows = indices.len().div_ceil(cols);
        self.grid_cols = cols;
        self.grid_rows = visible_rows;

        let mut scroll = egui::ScrollArea::vertical();
        // On navigation, scroll only when the current cell is off-screen, so
        // in-view moves don't jump the viewport around.
        if self.scroll_to_current
            && let Some(slot) = indices.slot_of(self.state.current_index)
        {
            let current_row = slot / cols;
            if !self.last_visible_rows.contains(&current_row) {
                let target = (current_row as f32 * pitch - (avail_height - pitch) * 0.5).max(0.0);
                scroll = scroll.vertical_scroll_offset(target);
            }
        }

        // Virtualized: egui only invokes the closure for visible rows, so we
        // lay out and access only a screenful of cells regardless of folder size.
        let mut shown = 0..0;
        scroll.show_rows(ui, CELL, total_rows, |ui, row_range| {
            shown = row_range.clone();
            for row in row_range {
                ui.horizontal(|ui| {
                    for col in 0..cols {
                        let slot = row * cols + col;
                        if let Some(index) = indices.get(slot) {
                            self.draw_cell(ui, index);
                        }
                    }
                });
            }
        });
        if shown.start != self.last_visible_rows.start {
            self.grid_scrolling_down = shown.start > self.last_visible_rows.start;
        }
        self.last_visible_rows = shown;
    }

    /// The thumbnail `key`, or the picture embedded in the photo until it is there.
    fn cell_picture(&mut self, key: &TexKey) -> Option<egui::TextureHandle> {
        if let Some(cached) = self.thumbs.get(key) {
            return Some(cached.handle.clone());
        }
        let cached = self.thumbs.get(&key.with_variant(Variant::Embedded))?;
        Some(cached.handle.clone())
    }

    fn draw_cell(&mut self, ui: &mut egui::Ui, index: usize) {
        let Some(entry) = self.state.entries.get(index) else {
            return;
        };
        let path = entry.path.clone();
        let media_kind = entry.media_kind.clone();
        let is_current = index == self.state.current_index;
        let is_queued = self.state.delete_queue.contains(&path);
        let key = TexKey::for_entry(entry, Variant::Thumb, self.decode_generation);

        let (rect, response) = ui.allocate_exact_size(egui::vec2(CELL, CELL), egui::Sense::click());

        if let Some(handle) = self
            .active_video_for(&path)
            .and_then(|active| active.texture.as_ref())
            .cloned()
            .or_else(|| self.cell_picture(&key))
        {
            let tex = handle.size_vec2();
            let scale = ((CELL - 8.0) / tex.x).min((CELL - 8.0) / tex.y);
            let draw = tex * scale;
            let image_rect = egui::Rect::from_center_size(rect.center(), draw);
            egui::Image::new(&handle).paint_at(ui, image_rect);
        } else {
            ui.painter()
                .rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
        }

        let stroke = if is_current {
            egui::Stroke::new(3.0_f32, egui::Color32::from_rgb(240, 200, 0))
        } else if is_queued {
            egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(220, 60, 60))
        } else {
            egui::Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color)
        };
        ui.painter()
            .rect_stroke(rect, 4.0, stroke, egui::StrokeKind::Inside);

        if is_queued {
            ui.painter().text(
                rect.left_top() + egui::vec2(6.0, 6.0),
                egui::Align2::LEFT_TOP,
                "DEL",
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(220, 60, 60),
            );
        }

        if should_show_media_type_badge(
            self.media_type_badges_visible,
            self.state.media_mode,
            &media_kind,
            self.active_video_is_playing_for(&path),
        ) {
            draw_media_type_badge(ui, rect, &media_kind);
        }

        if response.clicked() {
            self.choose_selection();
            self.set_current_index(index);
        }
        if response.double_clicked() {
            self.choose_selection();
            self.set_current_index(index);
            self.state.mode = ViewMode::Preview;
        }
    }

    fn draw_overlays(&mut self, ctx: &egui::Context) {
        if self.state.show_help_overlay {
            egui::Window::new("Help")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(HELP_TEXT);
                });
        }
        if let Some(entry) = self.info_overlay_entry() {
            let dims = entry
                .dimensions
                .map(|(w, h)| format!("{w}×{h}"))
                .unwrap_or_else(|| "—".to_owned());
            let kind = entry.media_kind.as_str().to_owned();
            let info = format!(
                "{}\npath: {}\nsize: {} bytes\ndimensions: {}\ntype: {}",
                entry.display_name,
                entry.path.display(),
                entry.file_len,
                dims,
                kind,
            );
            egui::Window::new("Info")
                .collapsible(false)
                .anchor(egui::Align2::LEFT_TOP, egui::vec2(12.0, 12.0))
                .show(ctx, |ui| {
                    ui.label(info);
                });
        }
        if self.state.confirm_delete {
            egui::Window::new("Confirm delete")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(format!(
                        "Delete {} queued file(s)?  [y] yes   [n] no",
                        self.state.queue_count()
                    ));
                });
        }
    }
}

const HELP_TEXT: &str = "\
grid (library) mode:
  h / l           left / right one file
  j / k           down / up one row
  ctrl+d / ctrl+u half page down / up
  enter           open highlighted
preview mode:
  h / k / ← / ↑   previous
  l / j / → / ↓   next
  ctrl+alt+h/j/k/l or arrows pan actual-size image
  mouse drag      pan actual-size image
browser mode:
  e               toggle browser
  ctrl+h / ctrl+l focus browser / preview pane
  j / k           browser down / up
  ctrl+d / ctrl+u browser half page down / up
  l / h           enter folder / parent folder
  enter           open folder / focus preview
  .               show / hide hidden files
  t / n           browser time / name sort
home / end      first / last
g               toggle grid
space           play / pause videos
u / o           rewind / fast-forward active video 10%
s               show video progress
d               toggle delete queue, then select next media file
u               unqueue current when no video is active
shift+D         show delete queue
ctrl+R          delete queued (confirm)
z               cycle actual / actual max window / fit
f               toggle fullscreen window
m               mute / unmute video audio
a               toggle auto-next video advance
shift+A         toggle sticky video repeat
y               yank: copy path of selected file / folder
shift+Y         yank: copy image content
p               paste yanked file into this folder (name-copy)
b               show / hide media badges
t / n           cycle right-pane time / name sort
r               toggle recursive scan
shift+R         rescan directory
i               info overlay
?               this help
q / esc         quit / close";

impl eframe::App for GuiApp {
    fn draw_device_changed(&mut self, change: &DrawDeviceChange, _: &mut eframe::Frame) {
        self.finish_draw_device_change(change);
    }

    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.choose_draw_device(ctx, frame);
        if let Some(gl) = frame.gl() {
            let now = Instant::now();
            let reading = self.vram.sample(gl, now);
            // egui uploads textures while painting, after this method returns,
            // so a rejected upload shows up as an error flag one frame later.
            let upload_failed =
                !self.uploaded_last_frame.is_empty() && vram::take_out_of_memory(gl);
            if let Some(reading) = reading {
                self.observe_vram(reading);
            }
            if upload_failed {
                self.texture_uploads_failed(now);
            }
            self.retry_vram_failures(now);
        }
        self.update_impl(ctx);
        if !self.vram_failed.is_empty() {
            // Keep reading free VRAM while something waits for it.
            ctx.request_repaint_after(Duration::from_secs(1));
        }
    }
}

impl GuiApp {
    /// Ask for the window to be drawn by what [`DrawController`] wants, once
    /// this frame is done.
    fn choose_draw_device(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let Some(control) = &self.draw_control else {
            return;
        };
        // A report may ask for a repaint, which takes the lock `input` holds.
        let focused = ctx.input(|input| input.focused);
        control.report(DrawEvent::FocusChanged(focused));
        let drawn_by = frame.draw_device();
        if drawn_by == DrawDevice::Gpu && frame.present_failed() {
            control.report(DrawEvent::PresentFailed);
        }
        let decision = control.decision();
        self.cpu_reason = match (drawn_by, decision) {
            (DrawDevice::Gpu, _) => None,
            (DrawDevice::Cpu, Decision::Cpu(reason)) => Some(reason),
            // On its way back to the GPU.
            (DrawDevice::Cpu, Decision::Gpu) => self.cpu_reason,
        };
        if decision.device() != drawn_by {
            tracing::debug!(?drawn_by, ?decision, "changing what draws the window");
            self.draw_change_started = Some(Instant::now());
            // Every texture is copied over, so keep only what is on screen.
            // The rest is decoded again, without making the window wait.
            let visible_cells = self.last_visible_rows.len() * self.grid_cols;
            self.previews.set_max_bytes(0);
            self.thumbs
                .set_max_bytes(THUMB_CACHE_PRESSURE_BYTES.max(visible_cells * THUMB_MAX_BYTES));
            frame.request_draw_device(decision.device());
        }
    }

    fn finish_draw_device_change(&mut self, change: &DrawDeviceChange) {
        let elapsed = self.draw_change_started.take().map(|start| start.elapsed());
        let drawn_by = change.device;
        let event = if let Some(error) = &change.error {
            tracing::warn!(?drawn_by, error, "cannot change what draws the window");
            DrawEvent::SwitchFailed(match drawn_by {
                DrawDevice::Gpu => DrawDevice::Cpu,
                DrawDevice::Cpu => DrawDevice::Gpu,
            })
        } else {
            let lost_textures = change.lost_textures.len();
            tracing::info!(
                ?drawn_by,
                ?elapsed,
                lost_textures,
                "changed what draws the window"
            );
            self.forget_lost_textures(&change.lost_textures);
            // What was known about VRAM concerns the old OpenGL context.
            self.vram = VramMonitor::default();
            self.vram_pressure = false;
            self.vram_free_bytes = None;
            self.vram_failed.clear();
            self.uploaded_last_frame.clear();
            DrawEvent::Switched(drawn_by)
        };
        self.apply_cache_budgets();
        if let Some(control) = &self.draw_control {
            control.report(event);
        }
    }

    /// Drop textures that no longer exist, so that they are made again.
    fn forget_lost_textures(&mut self, lost: &[egui::TextureId]) {
        self.previews.remove_lost(lost);
        self.thumbs.remove_lost(lost);
        if let Some(active) = &mut self.active_video
            && let Some(texture) = &active.texture
            && lost.contains(&texture.id())
        {
            active.texture = None;
        }
    }

    /// Report that a texture does not fit in VRAM. Returns whether the window
    /// moves to the CPU because of that, where the texture will fit.
    fn leaves_full_gpu(&self) -> bool {
        self.draw_control.as_ref().is_some_and(|control| {
            control.report(DrawEvent::UploadOutOfMemory);
            control.decision().device() == DrawDevice::Cpu
        })
    }

    fn observe_vram(&mut self, reading: VramReading) {
        self.vram_free_bytes = Some(reading.free_bytes);
        if let Some(change) = reading.change {
            self.set_vram_pressure(change);
        }
    }

    /// Forget shortfalls whose retry is due, so the next frame requests them
    /// again. Without a VRAM query, only the retry delay paces this.
    fn retry_vram_failures(&mut self, now: Instant) {
        let free_bytes = self.vram_free_bytes;
        self.vram_failed
            .retain(|_, shortfall| !shortfall.retry_due(free_bytes, now));
    }

    /// The driver ran out of memory uploading last frame's textures, which
    /// then show as black. Which one failed is unknown, so all of them are
    /// decoded again if the CPU takes over, and otherwise replaced by an
    /// explanation and retried once VRAM is free.
    fn texture_uploads_failed(&mut self, now: Instant) {
        tracing::warn!(
            textures = self.uploaded_last_frame.len(),
            free_mib = self.vram_free_bytes.map(|bytes| bytes / (1024 * 1024)),
            "the GPU ran out of memory uploading textures"
        );
        let leaves_gpu = self.leaves_full_gpu();
        for (key, bytes) in std::mem::take(&mut self.uploaded_last_frame) {
            self.textures(key.variant).remove(&key);
            if leaves_gpu {
                continue;
            }
            self.vram_failed.insert(
                key,
                VramShortfall {
                    needed_bytes: bytes,
                    free_bytes: self.vram_free_bytes,
                    upload_failed: true,
                    system_memory: self.vram.uses_system_memory(),
                    at: now,
                },
            );
        }
    }

    /// Give back cached textures while free VRAM is low, and restore normal
    /// caching once it recovers. Dropped handles are freed by the next paint.
    fn set_vram_pressure(&mut self, change: PressureChange) {
        let free_mib = change.free_bytes / (1024 * 1024);
        self.vram_pressure = change.pressured;
        if change.pressured {
            tracing::warn!(free_mib, "free VRAM is low; releasing cached textures");
        } else {
            tracing::info!(free_mib, "free VRAM recovered; resuming texture caching");
        }
        self.apply_cache_budgets();
    }

    fn apply_cache_budgets(&mut self) {
        if self.vram_pressure {
            self.previews.set_max_bytes(0);
        } else {
            self.previews.restore_default_budget();
        }
        self.thumbs.set_max_bytes(self.thumb_budget());
    }

    /// The thumbnail budget before a grid that needs more is considered.
    fn thumb_budget(&self) -> usize {
        if self.vram_pressure {
            THUMB_CACHE_PRESSURE_BYTES
        } else {
            THUMB_CACHE_BYTES
        }
    }

    /// The whole per-frame flow, separated from `eframe::App` so tests can
    /// drive full frames through `egui::Context::run`.
    fn update_impl(&mut self, ctx: &egui::Context) {
        let mut profile = FrameProfiler::new();
        self.update_frame(ctx, &mut profile);
        if let Some(report) = profile.finish(self.state.entries.len()) {
            tracing::warn!("{report}");
        }
    }

    fn update_frame(&mut self, ctx: &egui::Context, profile: &mut FrameProfiler) {
        let (focused, max_texture_side) =
            ctx.input(|input| (input.focused, input.max_texture_side));
        self.max_texture_side = u32::try_from(max_texture_side).unwrap_or(u32::MAX);
        self.handle_focus_change(focused);
        self.start_pending_initial_video_autoplay(focused);
        profile.mark("focus");
        self.resume_read();
        self.flush_deferred_live_refresh();
        profile.mark("resume-work");
        self.sync_watcher_paths();
        profile.mark("watch-sync");
        self.drain_watcher();
        profile.mark("watch-events");
        self.drain_refresh_results();
        profile.mark("scan-results");
        self.handle_input(ctx);
        profile.mark("input");
        self.sync_work_suspension_state();
        self.flush_deferred_live_refresh();
        self.sync_watcher_paths();
        profile.mark("post-input");

        // Apply a browser selection only once it has rested briefly, so
        // holding j/k doesn't scan every directory the selection crosses.
        let now = ctx.input(|input| input.time);
        if std::mem::take(&mut self.pending_browser_apply) {
            self.browser_apply_deadline = Some(now + BROWSER_APPLY_DEBOUNCE_SECONDS);
        }
        if let Some(deadline) = self.browser_apply_deadline
            && focused
        {
            if now >= deadline {
                self.browser_apply_deadline = None;
                self.apply_browser_selection();
            } else {
                repaint_when_passed(ctx, Duration::from_secs_f64(deadline - now));
            }
        }

        profile.mark("browser-apply");
        self.drain_metadata_results();
        self.ensure_info_metadata();
        profile.mark("metadata");
        self.drain_clipboard_results();
        profile.mark("clipboard");
        self.drain_results(ctx);
        profile.mark("texture-uploads");
        self.drain_video_events(ctx);
        profile.mark("video-events");

        let right_mode = match self.state.mode {
            ViewMode::Preview => "preview",
            ViewMode::Grid => "grid",
            ViewMode::DeleteQueueGrid => "delete-queue",
        };
        let mode = if let Some(browser) = &self.state.browser {
            let focus = match browser.focus {
                BrowserPaneFocus::Browser => "browser",
                BrowserPaneFocus::Preview => "preview",
            };
            format!("browser/{right_mode}/{focus}")
        } else {
            right_mode.to_owned()
        };
        let zoom = match self.state.zoom_mode {
            ZoomMode::Fit => "fit",
            ZoomMode::OriginalPixels => "original",
            ZoomMode::OriginalPixelsMaxWindow => "original/max-window",
        };
        let position = if self.right_pane_error.is_some() {
            "error".to_owned()
        } else if self.browser_selected_is_unsupported() {
            "unsupported".to_owned()
        } else if self.state.entries.is_empty() {
            "0 / 0".to_owned()
        } else {
            format!(
                "{} / {}",
                self.state.current_index + 1,
                self.state.entries.len()
            )
        };
        let status = format!(
            "{mode}  |  {position}  |  {zoom}  |  queued: {}  |  sort: {:?}  |  audio: {}  |  repeat: {}  |  auto-next: {}  |  {}",
            self.state.queue_count(),
            self.state.sort_mode,
            if self.video_muted { "muted" } else { "on" },
            if self.repeat_video { "on" } else { "off" },
            if self.auto_next { "on" } else { "off" },
            self.read_status().as_deref().unwrap_or(&self.status),
        );
        let yank = self.yank.as_ref().map(Yank::status_label);

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.monospace(APP_IDENTITY);
                ui.separator();
                if let Some(reason) = self.cpu_reason {
                    let (label, explanation) = describe_cpu_reason(reason);
                    ui.label(label).on_hover_text(explanation);
                    ui.separator();
                }
                if let Some(yank) = yank {
                    ui.label(egui::RichText::new(yank).strong());
                    ui.separator();
                }
                ui.label(status);
            });
        });
        profile.mark("status-bar");
        let mut browser_panel_rect = None;
        if self.state.browser.is_some() {
            let response = egui::SidePanel::left("file-browser")
                .resizable(true)
                .default_width(BROWSER_DEFAULT_WIDTH)
                .width_range(220.0..=520.0)
                .show(ctx, |ui| self.draw_browser_pane(ui));
            browser_panel_rect = Some(response.response.rect);
            profile.mark("browser-pane");
        }
        let central_rect = egui::CentralPanel::default()
            .show(ctx, |ui| {
                ui.add_enabled_ui(!self.media_actions_blocked(), |ui| {
                    if self.state.browser.is_some() {
                        self.draw_browser_right_pane(ui);
                    } else {
                        self.draw_media(ui);
                    }
                });
            })
            .response
            .rect;
        profile.mark("media-pane");
        // Now that the pane has a size, also in the very first frame.
        self.ensure_requested(ctx);
        profile.mark("decode-requests");
        // Clicking a pane also claims keyboard focus for it.
        if self.state.browser.is_some() {
            let press_origin = ctx.input(|input| {
                input
                    .pointer
                    .any_pressed()
                    .then(|| input.pointer.press_origin())
                    .flatten()
            });
            if let Some(pos) = press_origin
                && let Some(browser) = self.state.browser.as_mut()
            {
                if browser_panel_rect.is_some_and(|rect| rect.contains(pos)) {
                    browser.focus = BrowserPaneFocus::Browser;
                } else if central_rect.contains(pos) {
                    browser.focus = BrowserPaneFocus::Preview;
                }
            }
        }
        self.draw_overlays(ctx);
        profile.mark("overlays");

        self.scroll_to_current = false;
        let now = ctx.input(|input| input.time);
        let progress_overlay_visible =
            video_progress_overlay_target_visible(now, self.video_progress_overlay_visible_until);
        if progress_overlay_visible && focused {
            let remaining = (self.video_progress_overlay_visible_until - now).max(0.0);
            repaint_when_passed(ctx, Duration::from_secs_f64(remaining));
        }
    }
}

fn should_show_media_type_badge(
    badges_visible: bool,
    media_mode: MediaMode,
    media_kind: &MediaKind,
    active_video_playing: bool,
) -> bool {
    badges_visible
        && media_mode == MediaMode::Both
        && !(media_kind.is_video() && active_video_playing)
}

fn should_apply_video_frame(paused: bool, has_texture: bool) -> bool {
    !paused || !has_texture
}

fn draw_media_type_badge(ui: &egui::Ui, cell_rect: egui::Rect, media_kind: &MediaKind) {
    let badge_size = 18.0;
    let margin = 6.0;
    let badge_rect = egui::Rect::from_min_size(
        egui::pos2(
            cell_rect.right() - margin - badge_size,
            cell_rect.top() + margin,
        ),
        egui::vec2(badge_size, badge_size),
    );
    let painter = ui.painter();
    painter.rect_filled(badge_rect, 4.0, egui::Color32::from_black_alpha(150));
    painter.rect_stroke(
        badge_rect,
        4.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_white_alpha(170)),
        egui::StrokeKind::Inside,
    );

    match media_kind {
        MediaKind::Image(_) => {
            let icon = badge_rect.shrink(4.5);
            let stroke = egui::Stroke::new(1.25_f32, egui::Color32::WHITE);
            painter.rect_stroke(icon, 1.0, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    egui::pos2(icon.left() + 2.0, icon.bottom() - 2.5),
                    egui::pos2(icon.center().x - 1.0, icon.center().y + 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(icon.center().x - 1.0, icon.center().y + 1.0),
                    egui::pos2(icon.right() - 2.0, icon.bottom() - 2.5),
                ],
                stroke,
            );
        }
        MediaKind::Video(_) => {
            let center = badge_rect.center();
            let points = vec![
                egui::pos2(center.x - 3.5, center.y - 5.0),
                egui::pos2(center.x - 3.5, center.y + 5.0),
                egui::pos2(center.x + 5.0, center.y),
            ];
            painter.add(egui::Shape::convex_polygon(
                points,
                egui::Color32::WHITE,
                egui::Stroke::NONE,
            ));
        }
    }
}

/// A 2px strip that reads as an accent underline when `focused`, and blends
/// with the widget outlines otherwise, so the layout never shifts.
fn draw_pane_focus_line(ui: &mut egui::Ui, focused: bool) {
    let color = if focused {
        ui.visuals().selection.bg_fill
    } else {
        ui.visuals().widgets.noninteractive.bg_stroke.color
    };
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 2.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 1.0, color);
    ui.add_space(2.0);
}

fn draw_empty_media_message(ui: &mut egui::Ui, target: &Path) {
    let rect = ui.available_rect_before_wrap();
    ui.allocate_rect(rect, egui::Sense::hover());

    let painter = ui.painter();
    let center_x = rect.center().x;
    let max_width = (rect.width() * 0.82).clamp(260.0, 900.0);
    let strong = ui.visuals().strong_text_color();
    let weak = ui.visuals().weak_text_color();
    let normal = ui.visuals().text_color();

    let title = centered_text_galley(
        painter,
        "No media found".to_owned(),
        egui::FontId::proportional(24.0),
        strong,
        max_width,
    );
    let path = centered_text_galley(
        painter,
        target.display().to_string(),
        egui::FontId::monospace(13.0),
        weak,
        max_width,
    );
    let prompt = EmptyPromptRow::new(painter, normal, strong);

    let title_gap = 8.0;
    let prompt_gap = 12.0;
    let total_height = title.size().y + title_gap + path.size().y + prompt_gap + prompt.height;
    let mut y = rect.center().y - total_height * 0.5;

    paint_centered_galley(painter, center_x, &mut y, title, title_gap, strong);
    paint_centered_galley(painter, center_x, &mut y, path, prompt_gap, weak);
    prompt.paint(ui, center_x, y);
}

fn empty_media_status(target: &Path) -> String {
    format!(
        "No media found at {}; {}",
        target.display(),
        EMPTY_MEDIA_PROMPT
    )
}

fn initial_view_mode(initial_file: Option<&Path>) -> ViewMode {
    if initial_file.is_some() {
        ViewMode::Preview
    } else {
        ViewMode::Grid
    }
}

fn centered_text_galley(
    painter: &egui::Painter,
    text: String,
    font_id: egui::FontId,
    color: egui::Color32,
    max_width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple(text, font_id, color, max_width);
    job.halign = egui::Align::Center;
    painter.layout_job(job)
}

fn paint_centered_galley(
    painter: &egui::Painter,
    center_x: f32,
    y: &mut f32,
    galley: std::sync::Arc<egui::Galley>,
    gap_after: f32,
    fallback_color: egui::Color32,
) {
    let height = galley.size().y;
    painter.galley(egui::pos2(center_x, *y), galley, fallback_color);
    *y += height + gap_after;
}

struct EmptyPromptRow {
    press: std::sync::Arc<egui::Galley>,
    recursive: std::sync::Arc<egui::Galley>,
    quit: std::sync::Arc<egui::Galley>,
    r: std::sync::Arc<egui::Galley>,
    q: std::sync::Arc<egui::Galley>,
    key_size: egui::Vec2,
    height: f32,
    width: f32,
}

impl EmptyPromptRow {
    fn new(painter: &egui::Painter, text_color: egui::Color32, key_color: egui::Color32) -> Self {
        let text_font = egui::FontId::proportional(15.0);
        let key_font = egui::FontId::monospace(15.0);
        let press = painter.layout_no_wrap("Press".to_owned(), text_font.clone(), text_color);
        let recursive =
            painter.layout_no_wrap("for recursive search or".to_owned(), text_font, text_color);
        let quit = painter.layout_no_wrap(
            "to quit.".to_owned(),
            egui::FontId::proportional(15.0),
            text_color,
        );
        let r = painter.layout_no_wrap("r".to_owned(), key_font.clone(), key_color);
        let q = painter.layout_no_wrap("q".to_owned(), key_font, key_color);
        let key_padding = egui::vec2(7.0, 3.0);
        let key_size = egui::vec2(
            r.size().x.max(q.size().x) + key_padding.x * 2.0,
            r.size().y.max(q.size().y) + key_padding.y * 2.0,
        );
        let gap = 6.0;
        let width = press.size().x
            + gap
            + key_size.x
            + gap
            + recursive.size().x
            + gap
            + key_size.x
            + gap
            + quit.size().x;
        let height = press
            .size()
            .y
            .max(recursive.size().y)
            .max(quit.size().y)
            .max(key_size.y);

        Self {
            press,
            recursive,
            quit,
            r,
            q,
            key_size,
            height,
            width,
        }
    }

    fn paint(&self, ui: &egui::Ui, center_x: f32, y: f32) {
        let painter = ui.painter();
        let mut x = center_x - self.width * 0.5;
        let gap = 6.0;
        let text_color = ui.visuals().text_color();

        paint_row_galley(
            painter,
            &mut x,
            y,
            self.height,
            self.press.clone(),
            gap,
            text_color,
        );
        self.paint_key(ui, &mut x, y, self.r.clone(), gap);
        paint_row_galley(
            painter,
            &mut x,
            y,
            self.height,
            self.recursive.clone(),
            gap,
            text_color,
        );
        self.paint_key(ui, &mut x, y, self.q.clone(), gap);
        paint_row_galley(
            painter,
            &mut x,
            y,
            self.height,
            self.quit.clone(),
            0.0,
            text_color,
        );
    }

    fn paint_key(
        &self,
        ui: &egui::Ui,
        x: &mut f32,
        y: f32,
        key: std::sync::Arc<egui::Galley>,
        gap_after: f32,
    ) {
        let painter = ui.painter();
        let key_top = y + (self.height - self.key_size.y) * 0.5;
        let rect = egui::Rect::from_min_size(egui::pos2(*x, key_top), self.key_size);
        painter.rect_filled(rect, 4.0, ui.visuals().widgets.inactive.bg_fill);
        painter.rect_stroke(
            rect,
            4.0,
            ui.visuals().widgets.inactive.bg_stroke,
            egui::StrokeKind::Inside,
        );
        let key_pos = rect.center() - key.size() * 0.5;
        painter.galley(key_pos, key, ui.visuals().strong_text_color());
        *x += self.key_size.x + gap_after;
    }
}

fn paint_row_galley(
    painter: &egui::Painter,
    x: &mut f32,
    y: f32,
    row_height: f32,
    galley: std::sync::Arc<egui::Galley>,
    gap_after: f32,
    fallback_color: egui::Color32,
) {
    let pos = egui::pos2(*x, y + (row_height - galley.size().y) * 0.5);
    let width = galley.size().x;
    painter.galley(pos, galley, fallback_color);
    *x += width + gap_after;
}

fn should_autoplay_initial_video(state: &AppState, initial_file: Option<&Path>) -> bool {
    let Some(initial_file) = initial_file else {
        return false;
    };

    state
        .current_entry()
        .is_some_and(|entry| entry.path.as_path() == initial_file && entry.media_kind.is_video())
}

fn take_pending_initial_video_autoplay(
    focused: bool,
    pending: &mut Option<PathBuf>,
    state: &AppState,
) -> Option<PathBuf> {
    if !focused {
        return None;
    }
    let path = pending.take()?;
    should_autoplay_initial_video(state, Some(&path)).then_some(path)
}

fn selection_autoplay_after_playback_start() -> bool {
    true
}

fn selection_autoplay_after_pause_state(paused: bool) -> bool {
    !paused
}

fn should_autoplay_selected_video(armed: bool, entry: Option<&MediaEntry>) -> bool {
    armed && entry.is_some_and(|entry| entry.media_kind.is_video())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoSeekDirection {
    Backward,
    Forward,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UKeyAction {
    SeekBackward,
    Unqueue,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct VideoProgress {
    position: Duration,
    duration: Duration,
    fraction: f32,
}

fn contextual_u_key_action(active_current_video_can_seek: bool) -> UKeyAction {
    if active_current_video_can_seek {
        UKeyAction::SeekBackward
    } else {
        UKeyAction::Unqueue
    }
}

fn video_seek_step(duration: Duration) -> Option<Duration> {
    (!duration.is_zero()).then(|| Duration::from_secs_f64(duration.as_secs_f64() * 0.10))
}

fn video_seek_target(
    position: Duration,
    duration: Option<Duration>,
    direction: VideoSeekDirection,
) -> Option<Duration> {
    let duration = duration?;
    let step = video_seek_step(duration)?;
    let target = match direction {
        VideoSeekDirection::Backward => position.saturating_sub(step),
        VideoSeekDirection::Forward => position.checked_add(step).unwrap_or(duration),
    };
    Some(target.min(duration))
}

fn selection_autoplay_after_seek(was_paused: bool) -> bool {
    !was_paused
}

fn video_progress(position: Duration, duration: Option<Duration>) -> Option<VideoProgress> {
    let duration = duration.filter(|duration| !duration.is_zero())?;
    let fraction = (position.as_secs_f64() / duration.as_secs_f64()).clamp(0.0, 1.0) as f32;
    Some(VideoProgress {
        position: position.min(duration),
        duration,
        fraction,
    })
}

fn video_progress_overlay_deadline(now: f64) -> f64 {
    now + VIDEO_PROGRESS_OVERLAY_SECONDS
}

fn video_progress_overlay_deadline_for_trigger(now: f64, can_show: bool) -> Option<f64> {
    can_show.then(|| video_progress_overlay_deadline(now))
}

fn video_progress_overlay_target_visible(now: f64, visible_until: f64) -> bool {
    now < visible_until
}

fn scaled_alpha(alpha: f32, max_alpha: u8) -> u8 {
    (alpha.clamp(0.0, 1.0) * f32::from(max_alpha)).round() as u8
}

fn format_video_timestamp(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let seconds = seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

fn next_video_index_after(entries: &[MediaEntry], current_index: usize) -> Option<usize> {
    let start = current_index.checked_add(1)?;
    entries
        .iter()
        .enumerate()
        .skip(start)
        .find_map(|(index, entry)| entry.media_kind.is_video().then_some(index))
}

fn playback_terminal_status(ended: bool, error: Option<&str>) -> Option<String> {
    if let Some(error) = error {
        Some(format!("video failed: {error}"))
    } else if ended {
        Some("video ended".to_owned())
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaybackEndAction {
    None,
    RepeatCurrent,
    Advance,
}

fn playback_end_action(
    ended: bool,
    failed: bool,
    repeat_video: bool,
    auto_next: bool,
) -> PlaybackEndAction {
    if !ended || failed {
        PlaybackEndAction::None
    } else if repeat_video {
        PlaybackEndAction::RepeatCurrent
    } else if auto_next {
        PlaybackEndAction::Advance
    } else {
        PlaybackEndAction::None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FocusPlaybackEffect {
    pause_video: bool,
    selection_autoplay_armed: bool,
}

fn focus_playback_effect(
    _was_focused: bool,
    is_focused: bool,
    active_video_playing: bool,
    selection_autoplay_armed: bool,
) -> FocusPlaybackEffect {
    let pause_video = !is_focused && active_video_playing;
    FocusPlaybackEffect {
        pause_video,
        selection_autoplay_armed: if pause_video {
            false
        } else {
            selection_autoplay_armed
        },
    }
}

/// What the status bar says while the CPU draws the window, and its tooltip.
fn describe_cpu_reason(reason: CpuReason) -> (&'static str, &'static str) {
    match reason {
        CpuReason::VideoMemoryShort => (
            "CPU: VRAM is full",
            "Drawn on the CPU because other programs use nearly all the video memory.\n\
             Returns to the GPU once enough is free.",
        ),
        CpuReason::GpuBusy => (
            "CPU: GPU is busy",
            "Drawn on the CPU because another program keeps the GPU busy.\n\
             Returns to the GPU once it has been free for a while.",
        ),
        CpuReason::GpuUnusable => (
            "CPU: GPU failed",
            "Drawn on the CPU because the GPU could not show the window.\n\
             Tries the GPU again after a while.",
        ),
        CpuReason::InBackground => (
            "CPU: in background",
            "Drawn on the CPU to give the video memory back while the window is not used.\n\
             Returns to the GPU once it is used again.",
        ),
        CpuReason::ChosenByUser => (
            "CPU",
            "Drawn on the CPU, without video memory, as chosen on the command line.",
        ),
    }
}

pub fn run(cli: Cli) -> Result<()> {
    let render_mode = cli.render_mode()?;
    let mut app = prepare_launch(&cli)?;
    tracing::debug!(
        directory = %app.state.directory.display(),
        selected_files = app.state.selected_files.as_ref().map(IndexSet::len).unwrap_or(0),
        "opening"
    );

    let options = eframe::NativeOptions {
        // Avoid the NVIDIA/Wayland swap_buffers wait observed during workspace switches.
        vsync: false,
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_IDENTITY)
            .with_inner_size([1280.0, 800.0]),
        cpu_fallback: render_mode == RenderMode::Auto,
        ..Default::default()
    };
    // Set once the app runs: from then on it holds state a restart would lose.
    let started = Rc::new(Cell::new(false));
    let app_started = Rc::clone(&started);
    let result = eframe::run_native(
        APP_IDENTITY,
        options,
        Box::new(move |cc| {
            match render_mode {
                RenderMode::Auto => app.draw_control = control_draw_device(cc)?,
                RenderMode::Gpu => {}
                RenderMode::Cpu => {
                    software_gl::verify(cc.gl.as_deref())?;
                    app.cpu_reason = Some(CpuReason::ChosenByUser);
                }
            }
            app_started.set(true);
            app.attach_watcher(&cc.egui_ctx);
            app.start_launch_load();
            Ok(Box::new(app))
        }),
    );
    let Err(error) = result else {
        return Ok(());
    };
    if render_mode == RenderMode::Auto
        && !started.get()
        && is_gpu_failure(&error)
        && software_gl::is_available()
    {
        tracing::warn!(%error, "cannot use the GPU; restarting with --no-gpu");
        return Err(software_gl::relaunch());
    }
    Err(anyhow!("eframe failed: {error}"))
}

/// Start to watch the GPU, if the open window can be moved to the CPU and back.
/// Where it cannot, a full GPU is an error, upon which cullr restarts.
fn control_draw_device(cc: &eframe::CreationContext) -> Result<Option<DrawController>> {
    let shortage = match cc.draw_device {
        DrawDevice::Gpu => cc
            .gl
            .as_deref()
            .and_then(vram::shortage_at_launch)
            .filter(|_| software_gl::is_available()),
        DrawDevice::Cpu => None,
    };
    if !can_change_draw_device(cc) {
        return match shortage {
            Some(free_bytes) => Err(anyhow!(
                "only {} MiB of video memory is free",
                free_bytes / (1024 * 1024)
            )),
            None => Ok(None),
        };
    }
    let decision = match (cc.draw_device, shortage) {
        (DrawDevice::Cpu, _) => Decision::Cpu(CpuReason::GpuUnusable),
        (DrawDevice::Gpu, Some(_)) => Decision::Cpu(CpuReason::VideoMemoryShort),
        (DrawDevice::Gpu, None) => Decision::Gpu,
    };
    let card = cc.get_proc_address.and_then(gpu_monitor::current_card);
    let ctx = cc.egui_ctx.clone();
    Ok(Some(DrawController::start(
        RenderMode::Auto,
        decision,
        card,
        move || ctx.request_repaint(),
    )))
}

#[cfg(target_os = "linux")]
fn can_change_draw_device(cc: &eframe::CreationContext) -> bool {
    let is_wayland = cc
        .display_handle()
        .is_ok_and(|display| matches!(display.as_raw(), RawDisplayHandle::Wayland(_)));
    is_wayland && software_gl::is_available()
}

#[cfg(not(target_os = "linux"))]
fn can_change_draw_device(_cc: &eframe::CreationContext) -> bool {
    false
}

/// Whether a launch failed for want of a usable GPU, rather than a window.
fn is_gpu_failure(error: &eframe::Error) -> bool {
    !matches!(
        error,
        eframe::Error::Winit(_) | eframe::Error::WinitEventLoop(_)
    )
}

/// Everything about a launch that can be decided without listing a folder.
/// The window opens with this state and the folder loads in the background
/// (see [`GuiApp::start_launch_load`]), so nothing scans before it exists.
fn prepare_launch(cli: &Cli) -> Result<GuiApp> {
    let launch = resolve_launch(&cli.paths, cli.directory.as_deref())?;
    let extensions = cli.resolved_extensions();
    // One file is cheap to check, and a filtered-out file is still a launch error.
    let initial_entry = launch_file_entry(&launch, &extensions)?;
    let browser_launch =
        cli.view == CliViewMode::Browser && matches!(launch, LaunchTarget::Directory { .. });
    let mut state = AppState::new(
        launch.directory().to_path_buf(),
        cli.recursive,
        cli.hidden,
        MediaMode::from(cli.media),
        extensions,
        default_sort_mode(cli.initial_sort_mode(), cli.sort.is_some(), cli.recursive),
        Vec::new(),
    );
    if let LaunchTarget::SelectedFiles { files, .. } = &launch {
        state.selected_files = Some(files.iter().cloned().collect());
    }
    state.mode = initial_view_mode_for_launch(&launch);
    // The requested file is shown at once while its folder loads. A browser
    // launch lists the browser's folder first, which then loads the file.
    if !browser_launch && let Some(entry) = &initial_entry {
        state.entries = vec![entry.clone()];
    }
    let mut app = GuiApp::new(
        state,
        cli.locale.clone(),
        cli.dry_run_delete,
        cli.auto_next,
        launch.empty_media_target(),
    );
    app.sort_explicit = cli.sort.is_some();
    app.pending_initial_video_autoplay = initial_entry
        .as_ref()
        .filter(|entry| entry.media_kind.is_video())
        .map(|entry| entry.path.clone());
    app.launch_plan = Some(LaunchPlan {
        initial_file: launch.initial_file().cloned(),
        browser_target: browser_launch.then(|| {
            launch
                .initial_file()
                .cloned()
                .unwrap_or_else(|| launch.directory().to_path_buf())
        }),
    });
    Ok(app)
}

/// How the first load of a launch proceeds once the window exists.
struct LaunchPlan {
    initial_file: Option<PathBuf>,
    /// Open the browser on this path's folder, selecting it.
    browser_target: Option<PathBuf>,
}

/// Without an explicit `--sort`, a recursive view sorts by name (path
/// order), which a scan streams in final order; a flat view keeps the order
/// files were discovered in.
fn default_sort_mode(requested: SortMode, explicit: bool, recursive: bool) -> SortMode {
    if explicit {
        requested
    } else if recursive {
        SortMode::NameAsc
    } else {
        SortMode::Discovered
    }
}

/// The entry for a launch's requested file, or an error if the active filters
/// exclude it. One `stat` (and, for `.ts`, a short probe) of one named file.
fn launch_file_entry(launch: &LaunchTarget, extensions: &[String]) -> Result<Option<MediaEntry>> {
    let Some(initial_file) = launch.initial_file() else {
        return Ok(None);
    };
    scan_files(std::slice::from_ref(initial_file), extensions)?
        .pop()
        .map(Some)
        .ok_or_else(|| {
            anyhow!(
                "requested file is unsupported or excluded by the active filters: {}",
                initial_file.display()
            )
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LaunchTarget {
    Directory {
        directory: PathBuf,
        initial_file: Option<PathBuf>,
    },
    SelectedFiles {
        directory: PathBuf,
        files: Vec<PathBuf>,
    },
}

impl LaunchTarget {
    fn directory(&self) -> &Path {
        match self {
            Self::Directory { directory, .. } | Self::SelectedFiles { directory, .. } => directory,
        }
    }

    fn initial_file(&self) -> Option<&PathBuf> {
        match self {
            Self::Directory { initial_file, .. } => initial_file.as_ref(),
            Self::SelectedFiles { .. } => None,
        }
    }

    fn empty_media_target(&self) -> PathBuf {
        match self {
            Self::Directory {
                directory,
                initial_file,
            } => initial_file.clone().unwrap_or_else(|| directory.clone()),
            Self::SelectedFiles { directory, files } => {
                files.first().cloned().unwrap_or_else(|| directory.clone())
            }
        }
    }
}

fn resolve_launch(paths: &[PathBuf], directory: Option<&Path>) -> Result<LaunchTarget> {
    if paths.len() > 1 {
        return resolve_selected_files(paths);
    }

    let input = paths.first().map(PathBuf::as_path).or(directory);
    let (directory, initial_file) = resolve_input(input)?;
    Ok(LaunchTarget::Directory {
        directory,
        initial_file,
    })
}

fn resolve_selected_files(paths: &[PathBuf]) -> Result<LaunchTarget> {
    let mut seen = IndexSet::new();
    let mut files = Vec::new();

    for path in paths {
        let input_metadata = fs::symlink_metadata(path)
            .with_context(|| format!("failed to inspect {}", path.display()))?;
        if input_metadata.file_type().is_symlink() {
            return Err(anyhow!(
                "refusing to open symlink as a selected file: {}",
                path.display()
            ));
        }
        let canonical = path
            .canonicalize()
            .with_context(|| format!("failed to resolve {}", path.display()))?;
        if canonical.is_dir() {
            return Err(anyhow!(
                "{} is a directory; multiple path launch accepts files only",
                canonical.display()
            ));
        }
        if !canonical.is_file() {
            return Err(anyhow!("{} is not a file", canonical.display()));
        }
        if seen.insert(canonical.clone()) {
            files.push(canonical);
        }
    }

    let first = files
        .first()
        .context("selected file launch requires at least one file")?;
    let directory = first
        .parent()
        .context("selected file has no parent directory")?
        .to_path_buf();

    Ok(LaunchTarget::SelectedFiles { directory, files })
}

#[cfg(test)]
fn scan_state_entries(state: &AppState) -> Result<Vec<MediaEntry>> {
    use crate::scanner::scan_directory;

    if let Some(selected_files) = &state.selected_files {
        let files = selected_files.iter().cloned().collect::<Vec<_>>();
        scan_files(&files, &state.extensions)
    } else {
        scan_directory(ScanOptions {
            root: state.directory.clone(),
            recursive: state.recursive,
            include_hidden: state.include_hidden,
            extensions: state.extensions.clone(),
        })
    }
}

/// Whether a settled change can alter the media list. Changes under hidden
/// folders (unless hidden files are shown) and files outside the active
/// extensions are ignored; folder changes count in a recursive view, where a
/// new, removed or renamed folder adds or drops its media.
fn path_affects_media_state(
    changed: &ChangedPath,
    state: &AppState,
    known_directories: &HashSet<PathBuf>,
) -> bool {
    let path = changed.path.as_path();
    if let Some(selected_files) = &state.selected_files {
        return selected_files
            .iter()
            .any(|file| path == file || file.parent().is_some_and(|parent| path == parent));
    }
    let in_scope = if state.recursive {
        path_is_within(path, &state.directory)
    } else {
        path_affects_flat_directory(path, &state.directory)
    };
    if !in_scope {
        return false;
    }
    let Ok(relative) = path.strip_prefix(&state.directory) else {
        return false;
    };
    if relative.as_os_str().is_empty() {
        // The root itself changed (removed, renamed, or replaced).
        return true;
    }
    if !state.include_hidden
        && relative
            .components()
            .any(|component| crate::scanner::is_hidden_name(component.as_os_str()))
    {
        return false;
    }
    if changed.is_dir || known_directories.contains(path) {
        return state.recursive;
    }
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            state
                .extensions
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(extension))
        })
}

fn path_affects_flat_directory(path: &Path, directory: &Path) -> bool {
    path == directory || path.parent().is_some_and(|parent| parent == directory)
}

fn initial_view_mode_for_launch(launch: &LaunchTarget) -> ViewMode {
    match launch {
        LaunchTarget::Directory { initial_file, .. } => initial_view_mode(initial_file.as_deref()),
        LaunchTarget::SelectedFiles { .. } => ViewMode::Grid,
    }
}

/// Resolve the input path into a directory to scan plus, if a file was given,
/// the specific file to open. A file implies its parent directory.
fn resolve_input(input: Option<&Path>) -> Result<(PathBuf, Option<PathBuf>)> {
    let path = match input {
        Some(path) => path.to_path_buf(),
        None => std::env::current_dir().context("failed to read current directory")?,
    };
    let input_metadata = fs::symlink_metadata(&path)
        .with_context(|| format!("failed to inspect {}", path.display()))?;
    let canonical = path
        .canonicalize()
        .with_context(|| format!("failed to resolve {}", path.display()))?;

    if canonical.is_dir() {
        Ok((canonical, None))
    } else if canonical.is_file() {
        if input_metadata.file_type().is_symlink() {
            return Err(anyhow!(
                "refusing to open symlink as a media file: {}",
                path.display()
            ));
        }
        let directory = canonical
            .parent()
            .context("file has no parent directory")?
            .to_path_buf();
        Ok((directory, Some(canonical)))
    } else {
        Err(anyhow!(
            "{} is not a file or directory",
            canonical.display()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scanner::scan_directory;
    use crate::state::{MediaEntry, SortMode, VideoKind};
    use clap::Parser;
    use flume::{Receiver, Sender};
    use std::{ffi::OsString, fs, sync::atomic::AtomicUsize};
    use tempfile::tempdir;

    #[test]
    fn original_pixels_max_window_never_upscales_or_overflows() {
        let container = egui::vec2(1_000.0, 800.0);

        assert_eq!(
            preview_scale(
                ZoomMode::OriginalPixelsMaxWindow,
                container,
                egui::vec2(500.0, 400.0),
            ),
            1.0
        );
        assert_eq!(
            preview_scale(
                ZoomMode::OriginalPixelsMaxWindow,
                container,
                egui::vec2(2_000.0, 1_600.0),
            ),
            0.5
        );
    }

    #[test]
    fn fit_can_upscale_while_original_pixels_stays_at_one_to_one() {
        let container = egui::vec2(1_000.0, 800.0);
        let texture = egui::vec2(500.0, 400.0);

        assert_eq!(preview_scale(ZoomMode::Fit, container, texture), 2.0);
        assert_eq!(
            preview_scale(ZoomMode::OriginalPixels, container, texture),
            1.0
        );
    }

    fn pan_test_app(ctx: &egui::Context, size: [usize; 2]) -> GuiApp {
        let entries = ["first.jpg", "second.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(
                    PathBuf::from(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect();
        let mut state = app_state(entries, 0);
        state.mode = ViewMode::Preview;
        state.zoom_mode = ZoomMode::OriginalPixels;
        let mut app = GuiApp::new(state, None, true, false, PathBuf::new());
        let texture = ctx.load_texture(
            "pan-test",
            egui::ColorImage::new(size, egui::Color32::WHITE),
            egui::TextureOptions::default(),
        );
        for entry in &app.state.entries {
            for variant in [Variant::Original, Variant::Fit] {
                app.previews.put(
                    TexKey::for_entry(entry, variant, 0),
                    cached(texture.clone(), (size[0] as u32, size[1] as u32)),
                );
            }
        }
        app
    }

    fn pan_frame(
        app: &mut GuiApp,
        ctx: &egui::Context,
        events: Vec<egui::Event>,
        modifiers: egui::Modifiers,
        size: egui::Vec2,
    ) {
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                modifiers,
                events,
                ..Default::default()
            },
            |ctx| {
                app.handle_input(ctx);
                egui::CentralPanel::default().show(ctx, |ui| {
                    if app.state.mode == ViewMode::Preview {
                        app.draw_preview(ui);
                    }
                });
            },
        );
    }

    #[test]
    fn preview_pan_chords_preserve_selection_and_panel_focus() {
        let ctx = egui::Context::default();
        let mut app = pan_test_app(&ctx, [1000, 800]);
        app.state.browser = Some(BrowserState {
            listed_directory: PathBuf::new(),
            entries: Vec::new(),
            selected_index: 0,
            focus: BrowserPaneFocus::Preview,
            sort_mode: SortMode::Discovered,
            remembered_selection: HashMap::new(),
            scroll_to_selection: false,
        });
        let size = egui::vec2(600.0, 400.0);
        let modifiers = egui::Modifiers::CTRL | egui::Modifiers::ALT;
        pan_frame(&mut app, &ctx, vec![], modifiers, size);
        for (key, expected) in [
            (egui::Key::K, egui::vec2(0.0, 80.0)),
            (egui::Key::H, egui::vec2(80.0, 80.0)),
            (egui::Key::J, egui::vec2(80.0, 0.0)),
            (egui::Key::L, egui::Vec2::ZERO),
            (egui::Key::ArrowUp, egui::vec2(0.0, 80.0)),
            (egui::Key::ArrowLeft, egui::vec2(80.0, 80.0)),
            (egui::Key::ArrowDown, egui::vec2(80.0, 0.0)),
            (egui::Key::ArrowRight, egui::Vec2::ZERO),
        ] {
            pan_frame(&mut app, &ctx, vec![key_press(key)], modifiers, size);
            assert_eq!(app.preview_pan.offset, expected);
            assert_eq!(app.state.current_index, 0);
            assert!(!app.browser_is_focused());
        }
        pan_frame(
            &mut app,
            &ctx,
            vec![key_press(egui::Key::H)],
            egui::Modifiers::CTRL,
            size,
        );
        assert!(app.browser_is_focused());
        pan_frame(
            &mut app,
            &ctx,
            vec![key_press(egui::Key::K)],
            modifiers,
            size,
        );
        assert_eq!(app.preview_pan.offset, egui::Vec2::ZERO);
        pan_frame(
            &mut app,
            &ctx,
            vec![key_press(egui::Key::L)],
            egui::Modifiers::CTRL,
            size,
        );
        assert!(!app.browser_is_focused());
    }

    #[test]
    fn preview_pan_drag_tracks_motion_stops_on_release_and_clamps_to_edges() {
        let ctx = egui::Context::default();
        let mut app = pan_test_app(&ctx, [1000, 800]);
        let size = egui::vec2(600.0, 400.0);
        let modifiers = egui::Modifiers::NONE;
        let origin = egui::pos2(300.0, 200.0);
        pan_frame(&mut app, &ctx, vec![], modifiers, size);
        pan_frame(
            &mut app,
            &ctx,
            vec![
                egui::Event::PointerMoved(origin),
                egui::Event::PointerButton {
                    pos: origin,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers,
                },
            ],
            modifiers,
            size,
        );
        for delta in [egui::vec2(30.0, 20.0), egui::vec2(50.0, 40.0)] {
            pan_frame(
                &mut app,
                &ctx,
                vec![egui::Event::PointerMoved(origin + delta)],
                modifiers,
                size,
            );
            assert_eq!(app.preview_pan.offset, delta);
        }
        let edge = egui::pos2(900.0, 900.0);
        pan_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(edge)],
            modifiers,
            size,
        );
        assert_eq!(app.preview_pan.offset, app.preview_pan.limit);
        pan_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerButton {
                pos: edge,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers,
            }],
            modifiers,
            size,
        );
        pan_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(origin)],
            modifiers,
            size,
        );
        assert_eq!(app.preview_pan.offset, app.preview_pan.limit);
        // A taller viewport locks the vertical axis, leaving horizontal pan available.
        pan_frame(&mut app, &ctx, vec![], modifiers, egui::vec2(600.0, 1000.0));
        assert_eq!(app.preview_pan.offset.y, 0.0);
        assert!(app.preview_pan.offset.x > 0.0);
        pan_frame(
            &mut app,
            &ctx,
            vec![],
            modifiers,
            egui::vec2(1200.0, 1000.0),
        );
        assert_eq!(app.preview_pan.offset, egui::Vec2::ZERO);
        assert_eq!(app.preview_pan.limit, egui::Vec2::ZERO);
    }

    #[test]
    fn preview_pan_resets_for_zoom_selection_and_grid_changes() {
        let ctx = egui::Context::default();
        let mut app = pan_test_app(&ctx, [1000, 800]);
        let size = egui::vec2(600.0, 400.0);
        let modifiers = egui::Modifiers::CTRL | egui::Modifiers::ALT;
        pan_frame(&mut app, &ctx, vec![], modifiers, size);
        for key in [egui::Key::Z, egui::Key::L, egui::Key::G] {
            pan_frame(
                &mut app,
                &ctx,
                vec![key_press(egui::Key::K)],
                modifiers,
                size,
            );
            assert!(app.preview_pan.offset.y > 0.0);
            pan_frame(
                &mut app,
                &ctx,
                vec![key_press(key)],
                egui::Modifiers::NONE,
                size,
            );
            pan_frame(&mut app, &ctx, vec![], egui::Modifiers::NONE, size);
            assert_eq!(app.preview_pan.offset, egui::Vec2::ZERO);
            app.state.mode = ViewMode::Preview;
            app.state.zoom_mode = ZoomMode::OriginalPixels;
            pan_frame(&mut app, &ctx, vec![], modifiers, size);
        }
        for zoom in [ZoomMode::Fit, ZoomMode::OriginalPixelsMaxWindow] {
            app.state.zoom_mode = zoom;
            pan_frame(
                &mut app,
                &ctx,
                vec![key_press(egui::Key::K)],
                modifiers,
                size,
            );
            assert_eq!(app.preview_pan.offset, egui::Vec2::ZERO);
        }
    }

    /// Where the media pane drew a picture, and the texture it used.
    fn drawn_picture(output: &egui::FullOutput) -> Option<(egui::TextureId, egui::Rect)> {
        output
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                egui::Shape::Mesh(mesh) if mesh.texture_id != egui::TextureId::default() => {
                    Some((mesh.texture_id, mesh.calc_bounds()))
                }
                _ => None,
            })
    }

    fn draws_text(output: &egui::FullOutput, text: &str) -> bool {
        output.shapes.iter().any(|clipped| match &clipped.shape {
            egui::Shape::Text(shape) => shape.galley.text().contains(text),
            _ => false,
        })
    }

    #[test]
    fn a_placeholder_is_drawn_exactly_where_the_final_preview_will_be() {
        let temp = tempdir().unwrap();
        // Larger than the largest texture, larger than the window, between
        // the thumbnail and the window, rounded, and smaller than a thumbnail.
        let sizes = [(2600, 300), (1500, 900), (601, 400), (333, 1021), (120, 90)];
        for (number, (width, height)) in sizes.into_iter().enumerate() {
            for extension in ["png", "jpg"] {
                let path = temp.path().join(format!("{number}.{extension}"));
                image::RgbImage::new(width, height).save(&path).unwrap();
                let entry = media_entry(path, MediaKind::Image(ImageKind::Png), 0);
                let budget = DecodeMemoryBudget::new(decode_memory_limit());
                let decode = |variant: Variant, size: DecodeSize| {
                    let key = TexKey::for_entry(&entry, variant, 0);
                    let job = DecodeJob { size, ..WHOLE };
                    let result = run_decode(&key, &job, &budget, &|| false).unwrap().0;
                    (key, result.picture.unwrap(), size)
                };
                let shown = |pane| DecodeSize::Shown { pane, cap: 2048 };
                let thumb = decode(Variant::Thumb, DecodeSize::Capped(THUMB_CAP));
                let original = decode(Variant::Original, DecodeSize::Capped(2048));
                // As left behind by a small window, and for this one.
                let small = decode(Variant::Fit, shown((300, 200)));
                let fit = decode(Variant::Fit, shown((1264, 766)));
                for (zoom, placeholders, preview) in [
                    (ZoomMode::Fit, [&thumb, &original, &small], &fit),
                    (
                        ZoomMode::OriginalPixelsMaxWindow,
                        [&thumb, &original, &small],
                        &fit,
                    ),
                    (ZoomMode::OriginalPixels, [&thumb, &fit, &small], &original),
                ] {
                    for placeholder in placeholders {
                        let mut app = GuiApp::new(
                            app_state(vec![entry.clone()], 0),
                            None,
                            true,
                            false,
                            PathBuf::new(),
                        );
                        app.state.mode = ViewMode::Preview;
                        app.state.zoom_mode = zoom;
                        controlled_decode_queue(&mut app);
                        let ctx = egui::Context::default();
                        let mut time = 0.0;
                        let mut show = |(key, picture, size): &(TexKey, DecodedPicture, _)| {
                            let mut result = decoded(0, picture.pixels.size);
                            result.job.size = *size;
                            result.picture.as_mut().unwrap().source_size = picture.source_size;
                            app.decoder.queue.complete(key.clone(), result);
                            time += 1.0;
                            let output = frame_output(&mut app, &ctx, true, time);
                            assert_eq!(app.max_texture_side, 2048);
                            drawn_picture(&output).unwrap()
                        };

                        let (placeholder_id, before) = show(placeholder);
                        let (final_id, after) = show(preview);

                        // A small picture has all its pixels in either.
                        if placeholder.1.pixels.size != preview.1.pixels.size
                            || placeholder.0 != preview.0
                        {
                            assert_ne!(placeholder_id, final_id);
                        }
                        assert_eq!(
                            before, after,
                            "{width}x{height} {extension}, {zoom:?} from {:?}",
                            placeholder.0.variant
                        );
                    }
                }
            }
        }
    }

    /// A frame of a window with this many points, `pixels_per_point` and the
    /// texture limit of an ordinary graphics card.
    fn window_frame(
        app: &mut GuiApp,
        ctx: &egui::Context,
        size: egui::Vec2,
        pixels_per_point: f32,
        time: f64,
    ) -> egui::FullOutput {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            max_texture_side: Some(16_384),
            predicted_dt: 0.0,
            time: Some(time),
            ..Default::default()
        };
        let viewport = input.viewports.get_mut(&egui::ViewportId::ROOT).unwrap();
        viewport.native_pixels_per_point = Some(pixels_per_point);
        ctx.run(input, |ctx| app.update_impl(ctx))
    }

    #[test]
    fn a_picture_is_drawn_by_its_own_size_whatever_the_texture_has() {
        let window = egui::vec2(1280.0, 800.0);
        for pixels_per_point in [0.75, 1.0, 1.5, 2.0] {
            // Smaller than the pane, about as large, larger, exactly at the cap
            // and beyond it, lying down and standing up.
            for source_size in [
                (120, 90),
                (1264, 700),
                (1265, 1900),
                (3840, 2160),
                (6000, 4000),
                (3000, 9001),
            ] {
                for zoom in [
                    ZoomMode::Fit,
                    ZoomMode::OriginalPixelsMaxWindow,
                    ZoomMode::OriginalPixels,
                ] {
                    for texture in [[16, 16], [1200, 800]] {
                        let (mut app, queue, ctx) = many_images_app(1, 0, ViewMode::Preview);
                        app.state.zoom_mode = zoom;
                        let variant = app.preview_variant();
                        let key = TexKey::for_entry(&app.state.entries[0], variant, 0);
                        let mut result = decoded(0, texture);
                        result.picture.as_mut().unwrap().source_size = source_size;
                        queue.complete(key, result);

                        let output = window_frame(&mut app, &ctx, window, pixels_per_point, 0.0);

                        let (_, drawn) = drawn_picture(&output).unwrap();
                        let pane = output
                            .shapes
                            .iter()
                            .find_map(|clipped| match &clipped.shape {
                                egui::Shape::Mesh(_) => Some(clipped.clip_rect),
                                _ => None,
                            })
                            .unwrap();
                        // A picture has a point for each pixel, of which there
                        // are at most 3840 when it is fitted into the pane.
                        let cap = if variant == Variant::Fit {
                            3840
                        } else {
                            16_384
                        };
                        let (width, height) = capped_dimensions(source_size, cap);
                        let size = egui::vec2(width as f32, height as f32);
                        let fit = (pane.width() / size.x).min(pane.height() / size.y);
                        let scale = match zoom {
                            ZoomMode::Fit => fit,
                            ZoomMode::OriginalPixelsMaxWindow => fit.min(1.0),
                            ZoomMode::OriginalPixels => 1.0,
                        };
                        assert_eq!(
                            drawn,
                            egui::Rect::from_center_size(pane.center(), size * scale),
                            "{source_size:?} in {zoom:?} at {pixels_per_point}"
                        );
                    }
                }
            }
        }
    }

    const PHOTO: (u32, u32) = (6000, 4000);
    const SMALL_WINDOW: egui::Vec2 = egui::vec2(800.0, 600.0);
    const LARGE_WINDOW: egui::Vec2 = egui::vec2(1900.0, 1060.0);
    /// Longer than the pane has to rest before previews are decoded again.
    const SETTLED: f64 = 0.2;

    /// The texture a decode of `source_size` gives.
    fn decoded_for(job: DecodeJob, source_size: (u32, u32)) -> DecodeResult {
        let (width, height) = capped_dimensions(source_size, job.size.best_edge(source_size));
        let mut result = decoded(job.index, [width as usize, height as usize]);
        result.job = job;
        result.picture.as_mut().unwrap().source_size = source_size;
        result
    }

    /// Finish all pending decodes, and return the indices in their order.
    fn decode_pending(
        queue: &DecodeQueue<TexKey, DecodeJob, DecodeResult>,
        source_size: (u32, u32),
    ) -> Vec<usize> {
        std::iter::from_fn(|| {
            let claim = queue.try_take()?;
            let job = claim.job;
            assert!(claim.finish(decoded_for(job, source_size)));
            Some(job.index)
        })
        .collect()
    }

    /// An app with every wanted preview decoded for `window` at the time 0.
    fn app_with_previews(
        count: usize,
        window: egui::Vec2,
    ) -> (
        GuiApp,
        Arc<DecodeQueue<TexKey, DecodeJob, DecodeResult>>,
        egui::Context,
    ) {
        let (mut app, queue, ctx) = many_images_app(count, 0, ViewMode::Preview);
        window_frame(&mut app, &ctx, window, 1.0, 0.0);
        assert_eq!(decode_pending(&queue, PHOTO).len(), count);
        while queue.result_count() > 0 {
            window_frame(&mut app, &ctx, window, 1.0, 0.0);
        }
        assert!(queue.pending().is_empty());
        (app, queue, ctx)
    }

    fn cached_bytes(cache: &TextureCache) -> usize {
        let sizes = cache.entries.iter();
        sizes
            .map(|(_, cached)| texture_byte_len(&cached.handle))
            .sum()
    }

    #[test]
    fn previews_are_decoded_for_the_pane_from_the_first_frame_on() {
        let first_job = |window: egui::Vec2, pixels_per_point: f32, setup: fn(&mut GuiApp)| {
            let (mut app, queue, ctx) = many_images_app(3, 1, ViewMode::Preview);
            setup(&mut app);
            window_frame(&mut app, &ctx, window, pixels_per_point, 0.0);
            let first = queue.pending();
            assert_eq!(first.len(), 3);
            for time in [0.01, 0.5, 1.0] {
                window_frame(&mut app, &ctx, window, pixels_per_point, time);
                assert!(queue.pending() == first, "the size was right at once");
            }
            assert!(first.iter().all(|(_, job)| job.size == first[0].1.size));
            match first[0].1.size {
                DecodeSize::Shown { pane, cap } => (pane, cap),
                size => panic!("not for a pane: {size:?}"),
            }
        };
        let window = egui::vec2(1200.0, 800.0);

        let ((width, height), cap) = first_job(window, 1.0, |_| {});
        assert_eq!(cap, FIT_CAP);
        // Without the margins and the status bar.
        assert_eq!(width, 1200 - 16);
        assert!((740..784).contains(&height), "{height}");

        let (large, _) = first_job(window, 2.0, |_| {});
        assert_eq!(large.0, 2 * width);
        assert!(large.1.abs_diff(2 * height) <= 2);

        let (beside_browser, _) = first_job(window, 1.0, |app| {
            app.state.browser = Some(BrowserState {
                listed_directory: PathBuf::new(),
                entries: Vec::new(),
                selected_index: 0,
                focus: BrowserPaneFocus::Preview,
                sort_mode: SortMode::Discovered,
                remembered_selection: HashMap::new(),
                scroll_to_selection: false,
            });
        });
        assert!(beside_browser.0 < width - 220 && beside_browser.1 < height);
    }

    #[test]
    fn the_first_preview_is_decoded_once() {
        let temp = tempdir().unwrap();
        // Shrunk, halved, rounded, exactly enough and smaller than the pane.
        for (index, (width, height)) in [
            (2600, 1900),
            (1601, 1101),
            (1777, 333),
            (1185, 760),
            (90, 41),
        ]
        .into_iter()
        .enumerate()
        {
            for extension in ["jpg", "png"] {
                let path = temp.path().join(format!("{index}.{extension}"));
                image::RgbImage::new(width, height).save(&path).unwrap();
                let entry = media_entry(path, MediaKind::Image(ImageKind::Jpeg), 0);
                let mut app =
                    GuiApp::new(app_state(vec![entry], 0), None, true, false, PathBuf::new());
                app.state.mode = ViewMode::Preview;
                let queue = controlled_decode_queue(&mut app);
                let ctx = egui::Context::default();
                // A new size each second, and twice the same one.
                for (step, height) in [600.0, 600.0, 900.0, 910.0, 1100.0, 400.0, 1100.0]
                    .into_iter()
                    .enumerate()
                {
                    let window = egui::vec2(height * 1.5, height);
                    let mut decodes = 0;
                    for frame in 0..5 {
                        let time = step as f64 + f64::from(frame) * SETTLED;
                        window_frame(&mut app, &ctx, window, 1.0, time);
                        if let Some(claim) = queue.try_take() {
                            let budget = &app.decoder.memory_budget;
                            let result = run_decode(&claim.key, &claim.job, budget, &|| false)
                                .unwrap()
                                .0;
                            assert!(claim.finish(result));
                            decodes += 1;
                        }
                    }
                    assert!(queue.result_count() == 0 && queue.pending().is_empty());
                    let allowed = match step {
                        0 => 1..=1,
                        2 | 4 => 0..=1,
                        _ => 0..=0,
                    };
                    assert!(
                        allowed.contains(&decodes),
                        "{decodes} decodes of {width}x{height} {extension} in step {step}"
                    );
                    if width < 200 && step > 0 {
                        assert_eq!(decodes, 0, "it has no more pixels");
                    }
                }
            }
        }
    }

    #[test]
    fn a_grown_pane_shows_the_old_preview_in_place_until_the_sharp_one_is_ready() {
        for zoom in [ZoomMode::Fit, ZoomMode::OriginalPixelsMaxWindow] {
            let (mut app, queue, ctx) = app_with_previews(4, SMALL_WINDOW);
            app.state.zoom_mode = zoom;
            app.set_current_index(1);
            let output = window_frame(&mut app, &ctx, SMALL_WINDOW, 1.0, 1.0);
            let (small, _) = drawn_picture(&output).unwrap();

            let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 2.0);
            let (interim, before) = drawn_picture(&output).unwrap();
            assert_eq!(interim, small, "no frame is left blank");
            assert!(before.width() > SMALL_WINDOW.x);
            assert!(queue.pending().is_empty(), "the pane may still change");
            assert!(repaint_delay(&output) <= Duration::from_secs_f64(SETTLED));

            // The frame that wakes up without any input.
            let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 2.0 + SETTLED);
            assert_eq!(drawn_picture(&output).unwrap(), (interim, before));
            assert!(repaint_delay(&output) > Duration::from_secs(60));
            assert_eq!(decode_pending(&queue, PHOTO), [1, 2, 3, 0]);

            let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 3.0);
            let (sharp, after) = drawn_picture(&output).unwrap();
            assert_ne!(sharp, interim);
            assert_eq!(after, before);
            while queue.result_count() > 0 {
                window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 3.0);
            }
            assert!(queue.pending().is_empty());
            assert_eq!(app.previews.entries.len(), 4);
            assert_eq!(app.previews.resident_bytes, cached_bytes(&app.previews));
        }
    }

    #[test]
    fn a_shrunken_pane_keeps_the_larger_previews() {
        let (mut app, queue, ctx) = app_with_previews(4, LARGE_WINDOW);
        let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0);
        let (large, _) = drawn_picture(&output).unwrap();

        // And back again.
        for (window, time) in [(SMALL_WINDOW, 2.0), (LARGE_WINDOW, 4.0)] {
            for time in [time, time + SETTLED, time + 1.0] {
                let output = window_frame(&mut app, &ctx, window, 1.0, time);
                assert_eq!(drawn_picture(&output).unwrap().0, large);
                assert!(queue.pending().is_empty());
            }
        }
    }

    #[test]
    fn dragging_an_edge_decodes_only_what_has_no_preview_yet() {
        let (mut app, queue, ctx) = app_with_previews(1, SMALL_WINDOW);
        let (longer, _, _) = many_images_app(3, 0, ViewMode::Preview);
        let window = |step: u32| SMALL_WINDOW + egui::Vec2::splat(20.0) * step as f32;
        let time = |step: u32| 1.0 + f64::from(step) / 60.0;
        for step in 1..=30 {
            window_frame(&mut app, &ctx, window(step), 1.0, time(step));
            assert!(queue.pending().is_empty(), "step {step}");
        }

        // A picture without a preview does not wait for the drag to end.
        app.state.entries = longer.state.entries;
        app.move_by(1);
        window_frame(&mut app, &ctx, window(31), 1.0, time(31));
        assert_eq!(decode_pending(&queue, PHOTO), [1, 2]);
        for step in 32..=60 {
            window_frame(&mut app, &ctx, window(step), 1.0, time(step));
            assert!(queue.pending().is_empty(), "step {step}");
        }

        window_frame(&mut app, &ctx, window(60), 1.0, time(60) + SETTLED);
        assert_eq!(decode_pending(&queue, PHOTO), [1, 2, 0]);
    }

    #[test]
    fn a_decode_for_a_smaller_pane_is_shown_but_does_not_satisfy_a_larger_one() {
        let (mut app, queue, ctx) = many_images_app(1, 0, ViewMode::Preview);
        window_frame(&mut app, &ctx, SMALL_WINDOW, 1.0, 0.0);
        let small = queue.try_take().unwrap();
        let small_job = small.job;
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0);
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0 + SETTLED);
        assert!(queue.pending().is_empty(), "never decoded twice at once");

        assert!(small.finish(decoded_for(small_job, PHOTO)));
        let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 2.0);
        let (interim, _) = drawn_picture(&output).unwrap();
        assert_eq!(decode_pending(&queue, PHOTO), [0], "asked for at once");
        let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 3.0);
        let (sharp, _) = drawn_picture(&output).unwrap();
        assert_ne!(sharp, interim);

        // A late result for the small pane changes nothing.
        queue.complete(fit_key(&app, 0), decoded_for(small_job, PHOTO));
        let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 4.0);
        assert_eq!(drawn_picture(&output).unwrap().0, sharp);
        assert!(output.textures_delta.set.is_empty(), "nothing is uploaded");
        assert!(queue.pending().is_empty());
        assert_eq!(app.previews.resident_bytes, cached_bytes(&app.previews));
    }

    #[test]
    fn a_decode_that_always_falls_short_is_not_repeated() {
        let (mut app, queue, ctx) = many_images_app(1, 0, ViewMode::Preview);
        let mut time = 0.0;
        for (window, expected) in [(SMALL_WINDOW, 1), (LARGE_WINDOW, 1), (SMALL_WINDOW, 1)] {
            let mut decodes = 0;
            for _ in 0..20 {
                window_frame(&mut app, &ctx, window, 1.0, time);
                time += SETTLED;
                if let Some(claim) = queue.try_take() {
                    let mut result = decoded(0, [30, 20]);
                    result.job = claim.job;
                    result.picture.as_mut().unwrap().source_size = PHOTO;
                    assert!(claim.finish(result));
                    decodes += 1;
                }
            }
            assert_eq!(decodes, expected);
        }
    }

    #[test]
    fn a_grown_pane_sharpens_only_the_shown_preview_while_vram_is_low() {
        let (mut app, queue, ctx) = app_with_previews(4, SMALL_WINDOW);
        app.set_vram_pressure(PressureChange {
            pressured: true,
            free_bytes: 0,
        });
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0);
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0 + SETTLED);
        assert_eq!(decode_pending(&queue, PHOTO), [0]);

        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 2.0);

        assert_eq!(app.previews.entries.len(), 1);
        assert_eq!(app.previews.resident_bytes, cached_bytes(&app.previews));
        assert!(queue.pending().is_empty());
    }

    #[test]
    fn a_failure_to_sharpen_a_preview_leaves_it_shown_and_is_not_repeated() {
        let (mut app, queue, ctx) = app_with_previews(1, SMALL_WINDOW);
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0);
        window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, 1.0 + SETTLED);
        let claim = queue.try_take().unwrap();
        let job = claim.job;
        assert!(claim.finish(DecodeResult {
            job,
            picture: Err("synthetic error".to_owned()),
            _memory_permit: None,
        }));

        for time in [2.0, 3.0] {
            let output = window_frame(&mut app, &ctx, LARGE_WINDOW, 1.0, time);
            assert!(drawn_picture(&output).is_some());
            assert!(!draws_text(&output, "synthetic error"));
            assert!(queue.pending().is_empty());
        }
    }

    #[test]
    fn panning_a_placeholder_has_the_final_limits_and_survives_the_swap() {
        let ctx = egui::Context::default();
        let mut app = pan_test_app(&ctx, [1000, 800]);
        let key = TexKey::for_entry(&app.state.entries[0], Variant::Original, 0);
        let original = app.previews.get(&key).unwrap().handle.clone();
        let thumb = ctx.load_texture(
            "thumb",
            egui::ColorImage::new([320, 256], egui::Color32::WHITE),
            egui::TextureOptions::default(),
        );
        app.previews.entries.clear();
        app.thumbs.put(
            TexKey {
                variant: Variant::Thumb,
                ..key.clone()
            },
            cached(thumb, (1000, 800)),
        );
        let size = egui::vec2(600.0, 400.0);
        let modifiers = egui::Modifiers::CTRL | egui::Modifiers::ALT;
        let origin = egui::pos2(300.0, 200.0);
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };

        pan_frame(&mut app, &ctx, vec![], modifiers, size);
        let limit = app.preview_pan.limit;
        assert!(limit.x > 200.0 && limit.y > 200.0);
        pan_frame(
            &mut app,
            &ctx,
            vec![key_press(egui::Key::H)],
            modifiers,
            size,
        );
        // A drag that starts on the placeholder ends on the final preview.
        let none = egui::Modifiers::NONE;
        pan_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(origin), button(origin, true)],
            none,
            size,
        );
        let half = origin + egui::vec2(20.0, 30.0);
        let moved = vec![egui::Event::PointerMoved(half)];
        pan_frame(&mut app, &ctx, moved, none, size);
        assert_eq!(app.preview_pan.offset, egui::vec2(100.0, 30.0));

        app.previews.put(key, cached(original, (1000, 800)));
        pan_frame(&mut app, &ctx, vec![], none, size);
        assert_eq!(app.preview_pan.offset, egui::vec2(100.0, 30.0));
        assert_eq!(app.preview_pan.limit, limit);
        let end = half + egui::vec2(-40.0, 5.0);
        let moved = vec![egui::Event::PointerMoved(end)];
        pan_frame(&mut app, &ctx, moved, none, size);
        assert_eq!(app.preview_pan.offset, egui::vec2(60.0, 35.0));
    }

    #[test]
    fn a_video_placeholder_has_the_size_of_the_final_preview() {
        let temp = tempdir().unwrap();
        // Wide pixels, so the picture is shown at 1000x360.
        let path = temp.path().join("clip.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi"])
            .args(["-i", "color=c=blue:s=500x360:d=0.2,setsar=2"])
            .args(["-frames:v", "2", "-pix_fmt", "yuv420p", "-y"])
            .arg(&path)
            .status()
            .expect("FFmpeg is required for the video tests");
        assert!(status.success(), "FFmpeg failed to generate the test video");
        let entry = media_entry(path, MediaKind::Video(VideoKind::Mp4), 0);
        let budget = DecodeMemoryBudget::new(64 * 1024 * 1024);

        for (variant, size) in [
            (Variant::Thumb, [320, 115]),
            (Variant::Fit, [1000, 360]),
            (Variant::Original, [1000, 360]),
        ] {
            let key = TexKey::for_entry(&entry, variant, 0);
            let cap = variant.decode_cap(2048);
            let job = DecodeJob {
                size: DecodeSize::Capped(cap),
                ..WHOLE
            };

            let picture = run_decode(&key, &job, &budget, &|| false)
                .unwrap()
                .0
                .picture
                .unwrap();

            assert_eq!(picture.pixels.size, size);
            assert_eq!(picture.source_size, (1000, 360));
            let predicted = capped_dimensions(picture.source_size, cap);
            assert_eq!([predicted.0 as usize, predicted.1 as usize], size);
        }
    }

    #[test]
    fn a_placeholder_gives_way_to_errors_and_needs_a_cached_texture() {
        let (mut app, queue, ctx) = many_images_app(1, 0, ViewMode::Preview);
        let output = frame_output(&mut app, &ctx, true, 0.0);
        assert!(drawn_picture(&output).is_none());
        assert!(draws_text(&output, "Loading 000.jpg…"));

        let thumb = TexKey::for_entry(&app.state.entries[0], Variant::Thumb, 0);
        queue.complete(thumb, decoded(0, [320, 180]));
        let output = frame_output(&mut app, &ctx, true, 1.0);
        assert!(drawn_picture(&output).is_some());
        assert!(!draws_text(&output, "Loading"));

        let key = fit_key(&app, 0);
        app.failed.insert(key.clone(), "synthetic error".to_owned());
        let output = frame_output(&mut app, &ctx, true, 2.0);
        assert!(drawn_picture(&output).is_none());
        assert!(draws_text(&output, "synthetic error"));

        app.failed.clear();
        app.vram_failed.insert(
            key,
            VramShortfall {
                needed_bytes: 1,
                free_bytes: Some(0),
                upload_failed: false,
                system_memory: false,
                at: Instant::now(),
            },
        );
        let output = frame_output(&mut app, &ctx, true, 3.0);
        assert!(drawn_picture(&output).is_none());
        assert!(draws_text(&output, "Not enough free video memory"));
    }

    #[test]
    fn slow_frames_are_reported_with_their_slowest_phases_first() {
        let phases = [
            ("input", Duration::from_micros(300)),
            ("watch-sync", Duration::from_millis(88)),
            ("media-pane", Duration::from_millis(14)),
        ];
        assert_eq!(
            slow_frame_report(Duration::from_millis(99), &phases, 10),
            None
        );
        let report = slow_frame_report(Duration::from_millis(103), &phases, 50_000).unwrap();
        assert_eq!(
            report,
            "slow UI frame: 103.0ms with 50000 media entries; watch-sync=88.0ms media-pane=14.0ms"
        );
    }

    #[test]
    fn background_repaint_requests_respect_the_pause_gate() {
        let enabled = AtomicBool::new(false);
        let calls = std::cell::Cell::new(0);

        request_background_repaint(&enabled, || calls.set(calls.get() + 1));
        assert_eq!(calls.get(), 0);

        enabled.store(true, Ordering::Relaxed);
        request_background_repaint(&enabled, || calls.set(calls.get() + 1));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn media_type_badge_visibility_matches_mode_and_playback() {
        let image = MediaKind::Image(ImageKind::Jpeg);
        let video = MediaKind::Video(VideoKind::Mp4);

        assert!(should_show_media_type_badge(
            true,
            MediaMode::Both,
            &image,
            false
        ));
        assert!(should_show_media_type_badge(
            true,
            MediaMode::Both,
            &video,
            false
        ));
        assert!(!should_show_media_type_badge(
            true,
            MediaMode::Both,
            &video,
            true
        ));
        assert!(!should_show_media_type_badge(
            false,
            MediaMode::Both,
            &image,
            false
        ));
        assert!(!should_show_media_type_badge(
            true,
            MediaMode::Image,
            &image,
            false
        ));
        assert!(!should_show_media_type_badge(
            true,
            MediaMode::Video,
            &video,
            false
        ));
    }

    #[test]
    fn d_queues_current_file_and_selects_the_next_media_file() {
        let first_image_path = PathBuf::from("/tmp/media/first.jpg");
        let video_path = PathBuf::from("/tmp/media/between.mp4");
        let next_image_path = PathBuf::from("/tmp/media/next.jpg");
        let entries = vec![
            media_entry(
                first_image_path.clone(),
                MediaKind::Image(ImageKind::Jpeg),
                0,
            ),
            media_entry(video_path.clone(), MediaKind::Video(VideoKind::Mp4), 1),
            media_entry(
                next_image_path.clone(),
                MediaKind::Image(ImageKind::Jpeg),
                2,
            ),
        ];
        let state = app_state(entries, 0);
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));

        app.toggle_queue_current_and_select_next_media();

        assert!(app.state.delete_queue.contains(&first_image_path));
        assert_eq!(app.state.current_path().as_ref(), Some(&video_path));

        app.toggle_queue_current_and_select_next_media();

        assert!(app.state.delete_queue.contains(&video_path));
        assert_eq!(app.state.current_path().as_ref(), Some(&next_image_path));

        app.toggle_queue_current_and_select_next_media();

        assert!(app.state.delete_queue.contains(&next_image_path));
        assert_eq!(app.state.current_path().as_ref(), Some(&next_image_path));
    }

    #[test]
    fn paused_video_drops_queued_frames_after_its_preview_exists() {
        assert!(!should_apply_video_frame(true, true));
        assert!(should_apply_video_frame(true, false));
        assert!(should_apply_video_frame(false, true));
    }

    #[test]
    fn live_arrivals_are_only_decoded_when_they_become_current() {
        let path = PathBuf::from("newly-arrived.png");
        let deferred = HashSet::from([path.clone()]);

        assert!(!preview_decode_allowed(1, 0, &path, &deferred));
        assert!(preview_decode_allowed(1, 1, &path, &deferred));
        assert!(preview_decode_allowed(
            1,
            0,
            Path::new("already-known.png"),
            &deferred,
        ));
    }

    #[test]
    fn texture_cache_evicts_by_resident_bytes() {
        let ctx = egui::Context::default();
        let mut cache = TextureCache::new(8, 16);
        let key = |name: &str| TexKey {
            path: PathBuf::from(name),
            variant: Variant::Thumb,
            media_kind: MediaKind::Image(ImageKind::Png),
            file_len: 0,
            modified: None,
            generation: 0,
        };
        let texture = |name: &str| {
            ctx.load_texture(
                name,
                egui::ColorImage::new([2, 2], egui::Color32::WHITE),
                egui::TextureOptions::LINEAR,
            )
        };

        cache.put(key("first.png"), cached(texture("first"), (1, 1)));
        cache.put(key("second.png"), cached(texture("second"), (1, 1)));

        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.resident_bytes, 16);
        assert!(!cache.contains(&key("first.png")));
        assert!(cache.contains(&key("second.png")));
    }

    #[test]
    fn texture_cache_accounts_for_entry_capacity_evictions() {
        let ctx = egui::Context::default();
        let mut cache = TextureCache::new(1, 1024);
        let key = |name: &str| TexKey {
            path: PathBuf::from(name),
            variant: Variant::Thumb,
            media_kind: MediaKind::Image(ImageKind::Png),
            file_len: 0,
            modified: None,
            generation: 0,
        };
        let texture = |name: &str| {
            ctx.load_texture(
                name,
                egui::ColorImage::new([2, 2], egui::Color32::WHITE),
                egui::TextureOptions::LINEAR,
            )
        };

        cache.put(key("first.png"), cached(texture("capacity-first"), (1, 1)));
        cache.put(
            key("second.png"),
            cached(texture("capacity-second"), (1, 1)),
        );

        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.resident_bytes, 16);
        assert!(!cache.contains(&key("first.png")));
        assert!(cache.contains(&key("second.png")));
    }

    #[test]
    fn actual_size_decode_fits_the_largest_gpu_texture() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wide.png");
        image::RgbImage::new(300, 200).save(&path).unwrap();
        let entry = media_entry(path, MediaKind::Image(ImageKind::Png), 0);
        let mut app = GuiApp::new(app_state(vec![entry], 0), None, true, false, PathBuf::new());
        app.state.mode = ViewMode::Preview;
        app.state.zoom_mode = ZoomMode::OriginalPixels;
        app.max_texture_side = 100;
        let queue = controlled_decode_queue(&mut app);

        app.ensure_requested(&egui::Context::default());
        let claim = queue.try_take().unwrap();
        assert_eq!(claim.key.variant, Variant::Original);
        let budget = &app.decoder.memory_budget;
        let (result, _) = run_decode(&claim.key, &claim.job, budget, &|| false).unwrap();

        assert_eq!(result.picture.unwrap().pixels.size, [100, 67]);
    }

    #[test]
    fn decode_workers_use_all_cores_but_one_within_bounds() {
        let count = |cores| decode_worker_count(NonZeroUsize::new(cores));
        assert_eq!(count(1), 2);
        assert_eq!(count(4), 3);
        assert_eq!(count(8), 7);
        assert_eq!(count(64), 12);
        assert_eq!(decode_worker_count(None), 2);
    }

    #[test]
    fn cells_on_screen_get_the_cores_the_other_workers_leave_alone() {
        for cores in 1..100 {
            let cores = NonZeroUsize::new(cores);
            let all = decode_worker_count(cores) + urgent_worker_count(cores);
            assert_eq!(all, (cores.unwrap().get() - 1).max(2));
        }
        assert_eq!(urgent_worker_count(None), 0);
    }

    #[test]
    fn only_the_cells_on_screen_are_urgent() {
        let (mut app, queue, ctx) = many_images_app(400, 0, ViewMode::Grid);
        let urgent = |app: &mut GuiApp| {
            frame_output(app, &ctx, true, 0.0);
            let mut pending = queue.pending();
            let count = pending.len();
            pending.retain(|(key, _)| key.variant != Variant::Embedded);
            let urgent = pending.iter().filter(|(_, job)| job.is_urgent);
            let urgent: Vec<_> = urgent.map(|(_, job)| job.index).collect();
            assert!(urgent.len() < pending.len(), "others are asked for too");
            assert_eq!(count - pending.len(), urgent.len(), "embedded pictures");
            urgent
        };

        let visible = |app: &GuiApp| {
            let rows = &app.last_visible_rows;
            (rows.start * app.grid_cols..rows.end * app.grid_cols).collect::<Vec<_>>()
        };
        assert_eq!(urgent(&mut app), visible(&app));
        // The last row is not full, and only what is missing is asked for.
        app.state.entries.truncate(399);
        app.set_current_index(398);
        app.scroll_to_current = true;
        let mut expected = {
            urgent(&mut app);
            visible(&app)
        };
        expected.retain(|index| *index < 399);
        assert_eq!(urgent(&mut app), expected);

        app.state.mode = ViewMode::Preview;
        assert!(urgent(&mut app).is_empty());
    }

    #[test]
    fn video_thumbnails_reserve_their_frames_not_the_whole_budget() {
        // 1080p 8-bit 4:2:0 source scaled to a 320-pixel thumbnail.
        let native = 1920 * 1080 * 3 / 2;
        let bytes = video::first_frame_decode_bytes(native, 320, 180);
        assert_eq!(bytes, native * 8 + 320 * 180 * 4 * 4);
        assert!(bytes < 32 * 1024 * 1024);
        assert!(bytes < crate::decode::decode_memory_limit() / 8);
    }

    #[test]
    fn cancelling_decode_work_rejects_results_from_the_previous_epoch() {
        let mut decoder = DecodeService::without_workers();
        let key = |name: &str| TexKey {
            path: PathBuf::from(name),
            variant: Variant::Fit,
            media_kind: MediaKind::Image(ImageKind::Png),
            file_len: 0,
            modified: None,
            generation: 0,
        };
        let wanted = vec![(key("a.png"), WHOLE)];
        decoder.request(wanted.clone());
        let queue = Arc::clone(&decoder.queue);
        let old = queue.try_take().unwrap();

        decoder.cancel_pending();
        assert!(!old.finish(decoded(0, [1, 1])));
        assert!(decoder.next_result(None).is_none());

        // The same list counts as a new request after the cancel.
        decoder.request(wanted);
        assert!(queue.try_take().unwrap().finish(decoded(0, [1, 1])));
        assert!(decoder.next_result(None).is_some());
    }

    #[test]
    fn dropping_the_service_ends_its_workers() {
        let service = DecodeService::new(Arc::new(AtomicBool::new(false)));
        let queue = Arc::downgrade(&service.queue);

        drop(service);

        // Each worker holds the queue for as long as it runs.
        let deadline = Instant::now() + Duration::from_secs(5);
        while queue.strong_count() > 0 {
            assert!(Instant::now() < deadline, "a worker is still running");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_decoder_panic_is_reported_as_a_failed_decode() {
        let result = catch_decode_panic(WHOLE, || panic!("broken file")).unwrap();

        assert_eq!(result.job, WHOLE);
        assert_eq!(result.picture.unwrap_err(), "the decoder crashed");
        assert!(catch_decode_panic(WHOLE, || None).is_none());
    }

    #[test]
    fn preview_neighbours_favour_the_direction_and_stop_at_the_ends() {
        let neighbours = |current, len, forward| {
            preview_neighbours(current, len, forward).collect::<Vec<usize>>()
        };

        assert_eq!(
            neighbours(50, 100_000, true),
            [51, 52, 49, 53, 54, 48, 55, 56]
        );
        assert_eq!(
            neighbours(50, 100_000, false),
            [49, 48, 51, 47, 46, 52, 45, 44]
        );
        // No wrapping: the side that remains gets them all.
        assert_eq!(neighbours(0, 100, true), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(neighbours(0, 100, false), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(neighbours(99, 100, true), [98, 97, 96, 95, 94, 93, 92, 91]);
        assert_eq!(neighbours(98, 100, true), [99, 97, 96, 95, 94, 93, 92, 91]);
        assert_eq!(neighbours(1, 4, true), [2, 3, 0]);
        assert!(neighbours(0, 1, true).is_empty());
    }

    #[test]
    fn grid_cells_are_decoded_visible_first_then_in_the_scroll_direction() {
        let order = |visible, cols, len, down| {
            grid_decode_order(visible, 3, cols, len, down).collect::<Vec<usize>>()
        };

        assert_eq!(
            order(4..6, 2, 100, true),
            [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 6, 7, 4, 5, 2, 3]
        );
        assert_eq!(
            order(4..6, 2, 100, false),
            [8, 9, 10, 11, 6, 7, 4, 5, 2, 3, 12, 13, 14, 15, 16, 17]
        );
        // The last row is not full, and nothing lies beyond either end.
        assert_eq!(order(0..1, 3, 5, true), [0, 1, 2, 3, 4]);
        // The view shrank since the visible rows were measured.
        assert_eq!(order(7..9, 2, 4, true), [2, 3, 0, 1]);
        assert!(order(0..0, 3, 0, true).is_empty());
    }

    #[test]
    fn empty_media_status_mentions_target_recursive_search_and_quit() {
        let status = empty_media_status(Path::new("/tmp/empty-media"));

        assert!(status.contains("No media found"));
        assert!(status.contains("/tmp/empty-media"));
        assert!(status.contains("`r`"));
        assert!(status.contains("recursive search"));
        assert!(status.contains("`q`"));
    }

    #[test]
    fn initial_view_mode_uses_grid_for_folder_targets() {
        assert_eq!(initial_view_mode(None), ViewMode::Grid);
        assert_eq!(
            initial_view_mode(Some(Path::new("/tmp/media/image.jpg"))),
            ViewMode::Preview
        );
    }

    #[test]
    fn resolve_launch_without_paths_uses_current_directory() {
        let launch = resolve_launch(&[], None).unwrap();
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();

        assert_eq!(
            launch,
            LaunchTarget::Directory {
                directory: cwd,
                initial_file: None,
            }
        );
    }

    #[test]
    fn resolve_launch_keeps_single_directory_as_directory_mode() {
        let temp = tempdir().unwrap();
        let launch = resolve_launch(&[temp.path().to_path_buf()], None).unwrap();

        assert_eq!(
            launch,
            LaunchTarget::Directory {
                directory: temp.path().canonicalize().unwrap(),
                initial_file: None,
            }
        );
    }

    #[test]
    fn resolve_launch_keeps_single_file_as_parent_directory_mode() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        touch(&image);
        let launch = resolve_launch(std::slice::from_ref(&image), None).unwrap();
        let canonical_image = image.canonicalize().unwrap();

        assert_eq!(
            launch,
            LaunchTarget::Directory {
                directory: temp.path().canonicalize().unwrap(),
                initial_file: Some(canonical_image),
            }
        );
        assert_eq!(initial_view_mode_for_launch(&launch), ViewMode::Preview);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_launch_rejects_a_direct_file_symlink() {
        use std::os::unix::fs::symlink;

        let temp = tempdir().unwrap();
        let target = temp.path().join("target.jpg");
        let link = temp.path().join("link.jpg");
        touch(&target);
        symlink(&target, &link).unwrap();

        let error = resolve_launch(&[link], None).unwrap_err();

        assert!(error.to_string().contains("refusing to open symlink"));
        assert!(target.exists());
    }

    #[test]
    fn resolve_launch_multiple_files_become_selected_file_scope_and_dedupe() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        let video = temp.path().join("clip.mp4");
        touch(&image);
        touch(&video);

        let launch = resolve_launch(&[video.clone(), image.clone(), video.clone()], None).unwrap();
        let canonical_video = video.canonicalize().unwrap();
        let canonical_image = image.canonicalize().unwrap();

        assert_eq!(
            launch,
            LaunchTarget::SelectedFiles {
                directory: temp.path().canonicalize().unwrap(),
                files: vec![canonical_video, canonical_image],
            }
        );
        assert_eq!(initial_view_mode_for_launch(&launch), ViewMode::Grid);
    }

    fn launch(args: &[&std::ffi::OsStr]) -> Result<GuiApp> {
        let mut argv = vec![std::ffi::OsStr::new("cullr")];
        argv.extend_from_slice(args);
        prepare_launch(&Cli::parse_from(argv))
    }

    fn entry_names(app: &GuiApp) -> Vec<String> {
        app.state
            .entries
            .iter()
            .map(|entry| entry.display_name.clone())
            .collect()
    }

    #[test]
    fn folder_launch_opens_before_scanning_and_loads_in_the_background() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("b.jpg"));

        let mut app = launch(&[temp.path().as_os_str()]).unwrap();
        assert!(
            app.state.entries.is_empty(),
            "nothing is scanned before the window"
        );
        assert!(app.pending_read.is_none());
        assert_eq!(app.state.mode, ViewMode::Grid);

        app.start_launch_load();
        assert!(app.pending_read.is_some());
        finish_reads(&mut app);

        assert_eq!(entry_names(&app), ["a.jpg", "b.jpg"]);
        assert_eq!(app.state.mode, ViewMode::Grid);
    }

    #[test]
    fn file_launch_shows_the_file_at_once_and_stays_on_it_after_loading() {
        let temp = tempdir().unwrap();
        for name in ["a.jpg", "b.jpg", "c.jpg"] {
            touch(&temp.path().join(name));
        }
        let target = temp.path().join("b.jpg");

        let mut app = launch(&[target.as_os_str()]).unwrap();
        assert_eq!(entry_names(&app), ["b.jpg"]);
        assert_eq!(app.state.mode, ViewMode::Preview);

        app.start_launch_load();
        finish_reads(&mut app);

        assert_eq!(entry_names(&app), ["a.jpg", "b.jpg", "c.jpg"]);
        assert_eq!(
            app.state.current_path(),
            Some(target.canonicalize().unwrap())
        );
        assert_eq!(app.state.mode, ViewMode::Preview);
    }

    #[test]
    fn direct_video_launch_arms_autoplay_for_that_video() {
        let temp = tempdir().unwrap();
        let video = temp.path().join("clip.mp4");
        touch(&video);
        let image = temp.path().join("image.jpg");
        touch(&image);

        let app = launch(&[video.as_os_str()]).unwrap();
        assert_eq!(
            app.pending_initial_video_autoplay,
            Some(video.canonicalize().unwrap())
        );
        let app = launch(&[image.as_os_str()]).unwrap();
        assert_eq!(app.pending_initial_video_autoplay, None);
    }

    #[test]
    fn recursive_launch_sorts_by_name_unless_a_sort_is_given() {
        let temp = tempdir().unwrap();
        let recursive = std::ffi::OsStr::new("--recursive");
        let path = temp.path().as_os_str();

        assert_eq!(
            launch(&[path]).unwrap().state.sort_mode,
            SortMode::Discovered
        );
        let app = launch(&[recursive, path]).unwrap();
        assert_eq!(app.state.sort_mode, SortMode::NameAsc);
        assert!(!app.sort_explicit);
        let sort = [
            std::ffi::OsStr::new("--sort"),
            std::ffi::OsStr::new("newest"),
        ];
        let app = launch(&[recursive, sort[0], sort[1], path]).unwrap();
        assert_eq!(app.state.sort_mode, SortMode::Newest);
        assert!(app.sort_explicit);
    }

    #[test]
    fn browser_launch_for_folder_lists_parent_selects_folder_and_shows_its_media() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();
        touch(&folder.join("image.jpg"));
        let view = [
            std::ffi::OsStr::new("--view"),
            std::ffi::OsStr::new("browser"),
        ];

        let mut app = launch(&[view[0], view[1], folder.as_os_str()]).unwrap();
        assert!(app.state.browser.is_none());
        app.start_launch_load();
        finish_reads(&mut app);

        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(
            browser.listed_directory,
            temp.path().canonicalize().unwrap()
        );
        assert_eq!(
            browser.selected_path(),
            Some(folder.canonicalize().unwrap())
        );
        assert_eq!(app.state.directory, folder.canonicalize().unwrap());
        assert_eq!(app.state.mode, ViewMode::Grid);
        assert_eq!(entry_names(&app), ["image.jpg"]);
    }

    #[test]
    fn browser_launch_for_file_lists_parent_selects_file_and_previews_it() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        touch(&image);
        touch(&temp.path().join("other.jpg"));
        let view = [
            std::ffi::OsStr::new("--view"),
            std::ffi::OsStr::new("browser"),
        ];

        let mut app = launch(&[view[0], view[1], image.as_os_str()]).unwrap();
        app.start_launch_load();
        finish_reads(&mut app);

        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(
            browser.listed_directory,
            temp.path().canonicalize().unwrap()
        );
        assert_eq!(browser.selected_path(), Some(image.canonicalize().unwrap()));
        assert_eq!(app.state.mode, ViewMode::Preview);
        assert_eq!(
            app.state.current_path(),
            Some(image.canonicalize().unwrap())
        );
    }

    #[test]
    fn browser_launch_ignores_selected_file_scope() {
        let temp = tempdir().unwrap();
        let first = temp.path().join("first.jpg");
        let second = temp.path().join("second.jpg");
        touch(&first);
        touch(&second);
        let view = [
            std::ffi::OsStr::new("--view"),
            std::ffi::OsStr::new("browser"),
        ];

        let mut app = launch(&[view[0], view[1], first.as_os_str(), second.as_os_str()]).unwrap();
        app.start_launch_load();
        finish_reads(&mut app);

        assert!(app.state.browser.is_none());
        assert_eq!(app.state.mode, ViewMode::Grid);
        assert_eq!(entry_names(&app), ["first.jpg", "second.jpg"]);
    }

    /// Replace the decode workers: the test takes jobs from the returned
    /// queue and delivers their results.
    fn controlled_decode_queue(
        app: &mut GuiApp,
    ) -> Arc<DecodeQueue<TexKey, DecodeJob, DecodeResult>> {
        app.decoder = DecodeService::without_workers();
        Arc::clone(&app.decoder.queue)
    }

    const WHOLE: DecodeJob = DecodeJob {
        index: 0,
        size: DecodeSize::Capped(u32::MAX),
        is_urgent: false,
    };

    fn cached(handle: egui::TextureHandle, source_size: (u32, u32)) -> CachedTexture {
        CachedTexture {
            handle,
            source_size,
            decoded_for: WHOLE.size,
        }
    }

    fn decoded(index: usize, size: [usize; 2]) -> DecodeResult {
        DecodeResult {
            job: DecodeJob { index, ..WHOLE },
            picture: Ok(DecodedPicture {
                pixels: egui::ColorImage::new(size, egui::Color32::WHITE),
                source_size: (size[0] as u32, size[1] as u32),
            }),
            _memory_permit: None,
        }
    }

    /// The files to be decoded, in their order. Embedded pictures are only read.
    fn pending_indices(queue: &DecodeQueue<TexKey, DecodeJob, DecodeResult>) -> Vec<usize> {
        let pending = queue.pending().into_iter();
        pending
            .filter(|(key, _)| key.variant != Variant::Embedded)
            .map(|(_, job)| job.index)
            .collect()
    }

    fn fit_key(app: &GuiApp, index: usize) -> TexKey {
        TexKey::for_entry(
            &app.state.entries[index],
            Variant::Fit,
            app.decode_generation,
        )
    }

    /// An app with `count` images and no decode workers.
    fn many_images_app(
        count: usize,
        current: usize,
        mode: ViewMode,
    ) -> (
        GuiApp,
        Arc<DecodeQueue<TexKey, DecodeJob, DecodeResult>>,
        egui::Context,
    ) {
        let entries = (0..count)
            .map(|index| {
                media_entry(
                    PathBuf::from(format!("/media/{index:03}.jpg")),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, current),
            None,
            true,
            false,
            PathBuf::new(),
        );
        app.state.mode = mode;
        let queue = controlled_decode_queue(&mut app);
        (app, queue, egui::Context::default())
    }

    #[test]
    fn preview_work_follows_the_selection_and_drops_what_it_left() {
        let (mut app, queue, ctx) = many_images_app(100, 20, ViewMode::Preview);
        frame_output(&mut app, &ctx, true, 0.0);
        assert_eq!(
            pending_indices(&queue),
            [20, 21, 22, 19, 23, 24, 18, 25, 26]
        );
        let started = queue.try_take().unwrap();
        assert_eq!(started.job.index, 20, "the shown entry comes first");

        app.move_by(-5);
        frame_output(&mut app, &ctx, true, 1.0);
        assert_eq!(
            pending_indices(&queue),
            [15, 14, 13, 16, 12, 11, 17, 10, 9],
            "favours the new direction; nothing near the old selection is left"
        );

        // A decode already running is left to finish and its result cached.
        assert!(started.finish(decoded(20, [1, 1])));
        frame_output(&mut app, &ctx, true, 2.0);
        assert!(app.previews.contains(&fit_key(&app, 20)));

        // Work dropped before it started is requested again on return.
        app.move_by(6);
        frame_output(&mut app, &ctx, true, 3.0);
        assert_eq!(
            pending_indices(&queue),
            [21, 22, 23, 24, 25, 19, 26, 27],
            "everything around the selection but the cached entry"
        );
    }

    #[test]
    fn preview_does_not_wrap_while_a_scan_adds_entries() {
        let (mut app, queue, ctx) = many_images_app(6, 0, ViewMode::Preview);
        frame_output(&mut app, &ctx, true, 0.0);
        assert_eq!(pending_indices(&queue), [0, 1, 2, 3, 4, 5]);

        let (longer, _, _) = many_images_app(60, 0, ViewMode::Preview);
        app.state.entries = longer.state.entries.clone();
        frame_output(&mut app, &ctx, true, 1.0);
        assert_eq!(pending_indices(&queue), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn prefetching_never_evicts_a_preview_that_is_still_wanted() {
        let (mut app, queue, ctx) = many_images_app(100, 40, ViewMode::Preview);
        // Room for exactly the shown texture and its neighbours.
        app.previews = TextureCache::new(PREVIEW_CACHE_ENTRIES, (PREVIEW_PREFETCH + 1) * 4);
        let mut time = 0.0;
        for delta in [1; 12].into_iter().chain([-1; 12]) {
            app.move_by(delta);
            time += 1.0;
            frame_output(&mut app, &ctx, true, time);
            while let Some(claim) = queue.try_take() {
                let index = claim.job.index;
                assert!(claim.finish(decoded(index, [1, 1])));
            }
            time += 1.0;
            frame_output(&mut app, &ctx, true, time);

            assert!(
                pending_indices(&queue).is_empty(),
                "nothing is decoded again"
            );
            assert!(
                app.previews
                    .contains(&fit_key(&app, app.state.current_index))
            );
        }
    }

    #[test]
    fn grid_requests_visible_cells_before_prefetching_in_the_scroll_direction() {
        let (mut app, queue, ctx) = many_images_app(400, 0, ViewMode::Grid);
        let over_grid = egui::pos2(600.0, 400.0);
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(over_grid)]);
        let mut scroll = |delta: f32| {
            run_frame(
                &mut app,
                &ctx,
                vec![egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, delta),
                    modifiers: egui::Modifiers::NONE,
                }],
            );
            for _ in 0..20 {
                run_frame(&mut app, &ctx, Vec::new());
            }
            let cols = app.grid_cols;
            let rows = app.last_visible_rows.clone();
            // The order in which rows appear among the pending cells.
            let mut pending = pending_indices(&queue)
                .into_iter()
                .map(|index| index / cols)
                .collect::<Vec<_>>();
            assert_eq!(pending.len(), (rows.len() + 2 * GRID_PREFETCH_ROWS) * cols);
            pending.dedup();
            (rows, pending)
        };

        let (rows, pending) = scroll(-2400.0);
        assert!(rows.start > GRID_PREFETCH_ROWS);
        let below = rows.end..rows.end + GRID_PREFETCH_ROWS;
        let above = (rows.start - GRID_PREFETCH_ROWS..rows.start).rev();
        let expected: Vec<_> = rows.chain(below).chain(above).collect();
        assert_eq!(pending, expected, "scrolling down");

        let (rows, pending) = scroll(600.0);
        let below = rows.end..rows.end + GRID_PREFETCH_ROWS;
        let above = (rows.start - GRID_PREFETCH_ROWS..rows.start).rev();
        let expected: Vec<_> = rows.chain(above).chain(below).collect();
        assert_eq!(pending, expected, "scrolling up");
    }

    /// Do the most important job as a worker would.
    fn work(app: &GuiApp) -> Option<TexKey> {
        let claim = app.decoder.queue.try_take()?;
        let key = claim.key.clone();
        let decoder = &app.decoder;
        let running = AtomicBool::new(false);
        work_on(
            claim,
            &decoder.thumbs,
            &decoder.memory_budget,
            &running,
            || {},
        );
        Some(key)
    }

    #[test]
    fn thumbnails_without_a_texture_return_from_memory() {
        let temp = tempdir().unwrap();
        let photo = temp.path().join("photo.jpg");
        image::RgbImage::new(800, 600).save(&photo).unwrap();
        let logo = temp.path().join("logo.png");
        let transparent = image::Rgba([200, 100, 50, 128]);
        image::RgbaImage::from_pixel(640, 480, transparent)
            .save(&logo)
            .unwrap();
        let entries = [photo.clone(), logo.clone()]
            .map(|path| media_entry(path, MediaKind::Image(ImageKind::Jpeg), 0));
        let mut app = GuiApp::new(
            app_state(entries.into(), 0),
            None,
            true,
            false,
            PathBuf::new(),
        );
        app.state.mode = ViewMode::Grid;
        controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        let show_all = |app: &mut GuiApp| {
            let mut pictures = Vec::new();
            app.thumbs = TextureCache::new(THUMB_CACHE_ENTRIES, THUMB_CACHE_BYTES);
            frame_output(app, &ctx, true, 0.0);
            while let Some(key) = work(app) {
                let output = frame_output(app, &ctx, true, 0.0);
                if key.variant == Variant::Embedded {
                    continue;
                }
                let cached = app.thumbs.get(&key).unwrap();
                let (_, delta) = output
                    .textures_delta
                    .set
                    .iter()
                    .find(|(id, _)| *id == cached.handle.id())
                    .unwrap();
                let egui::ImageData::Color(pixels) = &delta.image else {
                    panic!("not a picture");
                };
                pictures.push((key, cached.source_size, pixels.size, pixels.pixels[0]));
            }
            pictures
        };

        let decoded = show_all(&mut app);
        assert_eq!(decoded.len(), 2);
        assert_eq!((decoded[0].1, decoded[0].2), ((800, 600), [320, 240]));
        assert!(!decoded[1].3.is_opaque());

        // Nothing is read again.
        fs::remove_file(photo).unwrap();
        fs::remove_file(logo).unwrap();
        assert!(show_all(&mut app) == decoded);
        assert!(app.failed.is_empty());
    }

    #[test]
    fn a_picture_embedded_in_a_photo_fills_its_cell_until_the_thumbnail_is_there() {
        let temp = tempdir().unwrap();
        let photo = image::RgbaImage::from_pixel(800, 600, image::Rgba([200, 180, 160, 255]));
        let small = image::imageops::thumbnail(&photo, 160, 120);
        let entry = |name: &str, bytes: &[u8], kind| {
            let path = temp.path().join(name);
            fs::write(&path, bytes).unwrap();
            media_entry(path, MediaKind::Image(kind), 0)
        };
        let plain = embedded_thumb::tests::jpeg(&photo);
        let with_small = embedded_thumb::tests::photo_with(&photo, &small);
        let entries = vec![
            entry("plain.jpg", &plain, ImageKind::Jpeg),
            entry("camera.jpg", &with_small, ImageKind::Jpeg),
            // Other files are not even opened for this.
            entry("other.webp", &with_small, ImageKind::WebP),
        ];
        let mut app = GuiApp::new(app_state(entries, 0), None, true, false, PathBuf::new());
        app.state.mode = ViewMode::Grid;
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        let key = |app: &GuiApp, index: usize, variant| {
            TexKey::for_entry(&app.state.entries[index], variant, app.decode_generation)
        };
        let pending = || {
            let pending = queue.pending().into_iter();
            pending
                .map(|(key, job)| (key.variant, job.index))
                .collect::<Vec<_>>()
        };
        let camera = [Variant::Thumb, Variant::Embedded].map(|variant| key(&app, 1, variant));
        let shown = |app: &mut GuiApp| app.cell_picture(&camera[0]).map(|handle| handle.size());

        frame_output(&mut app, &ctx, true, 0.0);
        let thumbs = [0, 1, 2].map(|index| (Variant::Thumb, index));
        let embedded = [0, 1].map(|index| (Variant::Embedded, index));
        assert_eq!(pending(), [&embedded[..], &thumbs].concat());
        for _ in embedded {
            work(&app).unwrap();
        }
        frame_output(&mut app, &ctx, true, 0.0);
        assert_eq!(shown(&mut app), Some([160, 120]));
        assert_eq!(app.thumbs.entries.len(), 1);
        assert_eq!(pending(), thumbs, "looked for once");
        let (_, size) = app
            .cached_picture(&key(&app, 1, Variant::Fit))
            .expect("shown in place of a preview too");
        assert_eq!(size, egui::vec2(800.0, 600.0));

        while work(&app).is_some() {}
        // One that is read after all must not take the place of the thumbnail.
        let job = DecodeJob { index: 1, ..WHOLE };
        let late = embedded_thumbnail(&camera[1], &job);
        queue.complete(camera[1].clone(), late);
        frame_output(&mut app, &ctx, true, 0.0);
        assert_eq!(shown(&mut app), Some([320, 240]));
        assert!(!app.thumbs.contains(&camera[1]));
        assert!(app.failed.keys().all(|key| key.variant == Variant::Thumb));

        // The thumbnails in memory are as fast, and better.
        app.thumbs = TextureCache::new(THUMB_CACHE_ENTRIES, THUMB_CACHE_BYTES);
        app.failed.clear();
        frame_output(&mut app, &ctx, true, 0.0);
        assert!(!pending().contains(&(Variant::Embedded, 1)));
    }

    #[test]
    fn thumbnails_are_filled_in_only_while_the_user_waits_for_nothing() {
        let (mut app, queue, ctx) = many_images_app(400, 0, ViewMode::Grid);
        let may_fill = |app: &mut GuiApp, focused| {
            frame_output(app, &ctx, focused, 0.0);
            app.decoder.thumbs.may_fill()
        };
        let finish_all = |app: &mut GuiApp| {
            // The first frame finds out which cells there are.
            for _ in 0..2 {
                frame_output(app, &ctx, true, 0.0);
            }
            while !decode_pending(&queue, PHOTO).is_empty() || queue.result_count() > 0 {
                frame_output(app, &ctx, true, 0.0);
            }
        };

        assert!(!may_fill(&mut app, true), "cells are still empty");
        finish_all(&mut app);
        assert!(may_fill(&mut app, true));
        let nearest = app.decoder.thumbs.try_next_missing().unwrap();
        assert!(nearest.key == TexKey::for_entry(&app.state.entries[0], Variant::Thumb, 0));

        assert!(!may_fill(&mut app, false), "another window is in use");
        assert!(app.decoder.thumbs.is_cancelled(&nearest));
        assert!(may_fill(&mut app, true));

        // Neither a preview nor a jump in the grid has to wait.
        app.state.mode = ViewMode::Preview;
        app.set_current_index(200);
        assert!(!may_fill(&mut app, true));
        finish_all(&mut app);
        assert!(may_fill(&mut app, true));
        let nearest = app.decoder.thumbs.try_next_missing().unwrap();
        assert!(nearest.key == TexKey::for_entry(&app.state.entries[200], Variant::Thumb, 0));

        let path = app.state.entries[200].path.clone();
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(path, false),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        assert!(!may_fill(&mut app, true), "a video plays");
        app.active_video = None;
        assert!(may_fill(&mut app, true));

        app.view_complete = false;
        assert!(!may_fill(&mut app, true), "a scan runs");
    }

    #[test]
    fn the_background_fills_in_what_it_can_and_wakes_nobody() {
        let temp = tempdir().unwrap();
        let kind = MediaKind::Image(ImageKind::Jpeg);
        let entries: Vec<_> = ["a.jpg", "b.png", "broken.jpg", "c.jpg"]
            .map(|name| {
                let path = temp.path().join(name);
                if name == "broken.jpg" {
                    touch(&path);
                } else {
                    image::RgbImage::new(400, 200).save(&path).unwrap();
                }
                media_entry(path, kind.clone(), 0)
            })
            .into();
        let mut app = GuiApp::new(app_state(entries, 0), None, true, false, PathBuf::new());
        let wakes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&wakes);
        *app.decoder.repaint.lock().unwrap() = Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        // As if the previews were there already, so that nobody waits.
        app.guide_thumb_store(false);

        let deadline = Instant::now() + Duration::from_secs(60);
        while app.decoder.thumbs.progress() != (4, 3) {
            assert!(Instant::now() < deadline, "not everything was filled in");
            thread::sleep(Duration::from_millis(1));
        }

        assert_eq!(wakes.load(Ordering::Relaxed), 0);
        for index in [0, 1, 3] {
            let key = TexKey::for_entry(&app.state.entries[index], Variant::Thumb, 0);
            let thumb = app.decoder.thumbs.get(&key).unwrap();
            assert_eq!(thumb.source_size(), (400, 200));
            assert_eq!(thumb.unpack().unwrap().dimensions(), (320, 160));
        }
    }

    #[test]
    fn a_file_too_large_for_the_background_is_left_to_the_user() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("large.png");
        image::RgbImage::new(400, 200).save(&path).unwrap();
        let entry = media_entry(path, MediaKind::Image(ImageKind::Png), 0);
        let key = TexKey::for_entry(&entry, Variant::Thumb, 0);
        let bytes = 400 * 200 * 7;

        let fill = |limit, cancelled| fill_thumbnail(&key, limit, &|| cancelled);

        assert!(matches!(fill(bytes / 2, false), Filled::GaveUp));
        assert!(matches!(fill(bytes * 2, false), Filled::Thumb(_)));
        assert!(matches!(fill(bytes * 2, true), Filled::Cancelled));
    }

    #[test]
    fn stored_thumbnails_leave_with_their_files() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"] {
            touch(&root.join(name));
        }
        let mut app = app_for_browser_tests(&root);
        app.dry_run = false;
        app.rescan();
        finish_reads(&mut app);
        controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        let progress = |app: &mut GuiApp| {
            frame_output(app, &ctx, true, 0.0);
            app.decoder.thumbs.progress()
        };
        app.thumb_view_is_stale = true;
        assert_eq!(progress(&mut app), (4, 0));
        for entry in &app.state.entries {
            let key = TexKey::for_entry(entry, Variant::Thumb, 0);
            let thumb = Thumb::pack(&image::RgbaImage::new(1, 1), (1, 1)).unwrap();
            app.decoder.thumbs.insert(&key, thumb);
        }

        app.state.delete_queue.insert(root.join("a.jpg"));
        app.confirm_delete();
        assert_eq!(progress(&mut app), (3, 3));

        fs::write(root.join("b.jpg"), b"replaced by something else").unwrap();
        app.reconcile_live_media();
        assert_eq!(progress(&mut app), (3, 2));

        fs::write(root.join("c.jpg"), b"replaced as well").unwrap();
        app.rescan();
        finish_reads(&mut app);
        assert_eq!(
            progress(&mut app),
            (3, 1),
            "an unchanged file keeps its own"
        );
    }

    #[test]
    fn a_large_grid_settles_even_when_vram_is_low() {
        for pressured in [false, true] {
            let (mut app, queue, ctx) = many_images_app(2000, 0, ViewMode::Grid);
            app.set_vram_pressure(PressureChange {
                pressured,
                free_bytes: 0,
            });
            // Square thumbnails are the largest ones, and this window shows
            // more of them than either budget holds.
            let side = THUMB_CAP as usize;
            let frame = |app: &mut GuiApp| {
                let raw = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(5120.0, 2880.0),
                    )),
                    ..Default::default()
                };
                let _ = ctx.run(raw, |ctx| app.update_impl(ctx));
            };
            // The first frame finds out how many cells there are.
            frame(&mut app);
            frame(&mut app);
            let visible = app.last_visible_rows.len() * app.grid_cols;
            assert!(visible * THUMB_MAX_BYTES > app.thumb_budget());
            let mut decodes = 0;
            while let Some(index) = pending_indices(&queue).first().copied() {
                let key = TexKey::for_entry(
                    &app.state.entries[index],
                    Variant::Thumb,
                    app.decode_generation,
                );
                queue.complete(key, decoded(index, [side, side]));
                decodes += 1;
                assert!(decodes < 1000, "thumbnails are decoded over and over");
                frame(&mut app);
            }

            let prefetched = if pressured {
                0
            } else {
                GRID_PREFETCH_ROWS * app.grid_cols
            };
            assert_eq!(decodes, visible + prefetched);
            assert_eq!(app.thumbs.entries.len(), decodes);

            // Leaving the grid gives the extra room back.
            app.state.mode = ViewMode::Preview;
            frame(&mut app);
            assert_eq!(app.thumbs.max_bytes, app.thumb_budget());
        }
    }

    #[test]
    fn the_shown_preview_is_uploaded_before_results_that_finished_earlier() {
        let (mut app, queue, ctx) = many_images_app(10, 0, ViewMode::Preview);
        // The first frame uploads egui's own font texture.
        frame_output(&mut app, &ctx, true, 0.0);
        // Each 2048x2048 texture is half of a frame's upload budget.
        for index in [1, 2, 3, 0] {
            queue.complete(fit_key(&app, index), decoded(index, [2048, 2048]));
        }

        let output = frame_output(&mut app, &ctx, true, 1.0);

        assert_eq!(output.textures_delta.set.len(), 2, "within the budget");
        let cached = |app: &GuiApp| {
            (0..4)
                .filter(|index| app.previews.contains(&fit_key(app, *index)))
                .collect::<Vec<_>>()
        };
        assert_eq!(cached(&app), [0, 1]);
        assert!(
            !pending_indices(&queue).contains(&2),
            "a waiting result is not requested again"
        );
        frame_output(&mut app, &ctx, true, 2.0);
        assert_eq!(cached(&app), [0, 1, 2, 3]);
    }

    #[test]
    fn texture_cache_budget_shrinks_to_the_most_recent_texture_and_restores() {
        let ctx = egui::Context::default();
        let mut cache = TextureCache::new(8, 1024);
        let key = |name: &str| TexKey {
            path: PathBuf::from(name),
            variant: Variant::Fit,
            media_kind: MediaKind::Image(ImageKind::Png),
            file_len: 0,
            modified: None,
            generation: 0,
        };
        let texture = |name: &str| {
            ctx.load_texture(
                name,
                egui::ColorImage::new([2, 2], egui::Color32::WHITE),
                egui::TextureOptions::LINEAR,
            )
        };
        for name in ["a.png", "b.png", "c.png"] {
            cache.put(key(name), cached(texture(name), (1, 1)));
        }
        cache.get(&key("a.png"));

        cache.set_max_bytes(0);

        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.resident_bytes, 16);
        assert!(cache.contains(&key("a.png")), "the shown texture stays");

        cache.restore_default_budget();
        for name in ["b.png", "c.png"] {
            cache.put(key(name), cached(texture(name), (1, 1)));
        }
        assert_eq!(cache.entries.len(), 3);
        assert_eq!(cache.max_bytes, 1024);
    }

    #[test]
    fn low_vram_keeps_only_the_shown_preview_and_stops_prefetch() {
        let temp = tempdir().unwrap();
        let entries = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(
                    temp.path().join(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, 2),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        app.state.zoom_mode = ZoomMode::Fit;
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();

        // A neighbour finished before VRAM ran low and is still cached.
        queue.complete(fit_key(&app, 1), decoded(1, [1, 1]));
        frame_output(&mut app, &ctx, true, 0.0);
        assert!(app.previews.contains(&fit_key(&app, 1)));

        app.set_vram_pressure(PressureChange {
            pressured: true,
            free_bytes: 100 * 1024 * 1024,
        });
        frame_output(&mut app, &ctx, true, 1.0);

        assert_eq!(
            pending_indices(&queue),
            [2],
            "only the shown preview is decoded"
        );

        // A late prefetch is dropped rather than evicting the shown preview.
        queue.complete(fit_key(&app, 2), decoded(2, [1, 1]));
        queue.complete(fit_key(&app, 3), decoded(3, [1, 1]));
        frame_output(&mut app, &ctx, true, 2.0);
        assert_eq!(app.previews.entries.len(), 1);
        assert!(app.previews.contains(&fit_key(&app, 2)));

        app.set_vram_pressure(PressureChange {
            pressured: false,
            free_bytes: 4 * 1024 * 1024 * 1024,
        });
        frame_output(&mut app, &ctx, true, 3.0);
        assert!(
            pending_indices(&queue).iter().any(|index| *index != 2),
            "prefetch resumes once VRAM recovers"
        );
    }

    fn vram_test_app(temp: &Path) -> (GuiApp, Arc<DecodeQueue<TexKey, DecodeJob, DecodeResult>>) {
        let entries = ["a.jpg", "b.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(temp.join(name), MediaKind::Image(ImageKind::Jpeg), index)
            })
            .collect();
        let mut app = GuiApp::new(app_state(entries, 0), None, true, false, temp.to_path_buf());
        app.state.zoom_mode = ZoomMode::Fit;
        let queue = controlled_decode_queue(&mut app);
        (app, queue)
    }

    #[test]
    fn a_texture_without_room_in_vram_is_explained_and_retried() {
        const MIB: u64 = 1024 * 1024;
        let temp = tempdir().unwrap();
        let (mut app, queue) = vram_test_app(temp.path());
        let ctx = egui::Context::default();
        // The first frame uploads egui's font atlas.
        frame_output(&mut app, &ctx, true, 0.0);
        app.observe_vram(VramReading {
            free_bytes: 64 * MIB,
            change: None,
        });

        // 2048² RGBA is 16 MiB, more than fits beside the window's buffers.
        let key = fit_key(&app, 0);
        queue.complete(key.clone(), decoded(0, [2048, 2048]));
        let output = frame_output(&mut app, &ctx, true, 0.5);

        assert!(output.textures_delta.set.is_empty(), "nothing is uploaded");
        assert!(!app.previews.contains(&key));
        let shortfall = app.vram_failed[&key];
        assert_eq!(shortfall.needed_bytes, 16 * MIB);
        assert!(shortfall.describe("a.jpg").starts_with(
            "Not enough free video memory to show a.jpg\nIt needs 16 MiB; 64 MiB is free."
        ));

        // The shortfall stops the image from being decoded again ...
        frame_output(&mut app, &ctx, true, 1.0);
        assert!(!queue.is_outstanding(&key));

        // ... until memory is free and the retry delay has passed.
        app.observe_vram(VramReading {
            free_bytes: 4 * 1024 * MIB,
            change: None,
        });
        app.retry_vram_failures(shortfall.at);
        assert!(app.vram_failed.contains_key(&key));
        app.retry_vram_failures(shortfall.at + vram::RETRY_DELAY);
        assert!(app.vram_failed.is_empty());
        frame_output(&mut app, &ctx, true, 2.0);
        assert!(queue.is_outstanding(&key));
    }

    #[test]
    fn textures_the_driver_rejected_are_replaced_by_an_explanation() {
        let temp = tempdir().unwrap();
        let (mut app, queue) = vram_test_app(temp.path());
        let ctx = egui::Context::default();
        let key = fit_key(&app, 0);
        queue.complete(key.clone(), decoded(0, [8, 8]));
        frame_output(&mut app, &ctx, true, 0.0);
        assert!(app.previews.contains(&key));
        assert_eq!(app.uploaded_last_frame, vec![(key.clone(), 8 * 8 * 4)]);

        app.texture_uploads_failed(Instant::now());

        assert!(!app.previews.contains(&key), "the black texture is dropped");
        assert!(app.uploaded_last_frame.is_empty());
        let shortfall = app.vram_failed[&key];
        assert!(shortfall.upload_failed);
        assert!(
            shortfall
                .describe("a.jpg")
                .contains("The GPU ran out of memory while uploading it")
        );
    }

    fn draw_device_change(device: DrawDevice, error: Option<&str>) -> DrawDeviceChange {
        DrawDeviceChange {
            device,
            error: error.map(str::to_owned),
            lost_textures: Vec::new(),
        }
    }

    #[test]
    fn a_full_gpu_moves_the_window_to_the_cpu() {
        let temp = tempdir().unwrap();
        let (mut app, queue) = vram_test_app(temp.path());
        app.draw_control = Some(DrawController::blind(Decision::Gpu));
        let ctx = egui::Context::default();
        let mut gpu_frame = eframe::Frame::_new_kittest();
        app.choose_draw_device(&ctx, &mut gpu_frame);
        assert!(app.draw_change_started.is_none(), "the GPU will do");
        let (shown, neighbour) = (fit_key(&app, 0), fit_key(&app, 1));
        queue.complete(neighbour.clone(), decoded(1, [8, 8]));
        frame_output(&mut app, &ctx, true, 0.0);
        queue.complete(shown.clone(), decoded(0, [8, 8]));
        frame_output(&mut app, &ctx, true, 1.0);
        assert_eq!(app.previews.entries.len(), 2);

        // Nothing has to be explained: the CPU has room for the texture.
        app.uploaded_last_frame = vec![(neighbour.clone(), 8 * 8 * 4)];
        app.texture_uploads_failed(Instant::now());
        assert!(app.vram_failed.is_empty());
        assert!(!app.previews.contains(&neighbour));

        queue.complete(neighbour.clone(), decoded(1, [8, 8]));
        frame_output(&mut app, &ctx, true, 2.0);
        assert_eq!(app.previews.entries.len(), 2);
        app.choose_draw_device(&ctx, &mut gpu_frame);
        assert!(app.draw_change_started.is_some(), "the change is requested");
        assert_eq!(app.previews.entries.len(), 1, "only what is shown moves");
        assert!(app.previews.contains(&shown));

        app.vram_pressure = true;
        app.vram_free_bytes = Some(0);
        let id = app.previews.get(&shown).unwrap().handle.id();
        app.finish_draw_device_change(&DrawDeviceChange {
            lost_textures: vec![id],
            ..draw_device_change(DrawDevice::Cpu, None)
        });

        assert!(!app.previews.contains(&shown), "it is decoded again");
        assert_eq!(app.previews.resident_bytes, 0);
        assert!(!app.vram_pressure);
        assert_eq!(app.vram_free_bytes, None);
        assert_eq!(app.previews.max_bytes, PREVIEW_CACHE_BYTES);
        frame_output(&mut app, &ctx, true, 3.0);
        assert!(queue.is_outstanding(&shown));
    }

    #[test]
    fn a_window_that_must_stay_on_a_full_gpu_explains_what_is_missing() {
        let temp = tempdir().unwrap();
        let (mut app, queue) = vram_test_app(temp.path());
        app.draw_control = Some(DrawController::blind(Decision::Gpu));
        let ctx = egui::Context::default();
        let key = fit_key(&app, 0);
        queue.complete(key.clone(), decoded(0, [8, 8]));
        frame_output(&mut app, &ctx, true, 0.0);
        app.texture_uploads_failed(Instant::now());
        app.choose_draw_device(&ctx, &mut eframe::Frame::_new_kittest());

        app.finish_draw_device_change(&draw_device_change(DrawDevice::Gpu, Some("no Mesa")));

        assert_eq!(app.previews.max_bytes, PREVIEW_CACHE_BYTES);
        queue.complete(key.clone(), decoded(0, [8, 8]));
        frame_output(&mut app, &ctx, true, 1.0);
        app.texture_uploads_failed(Instant::now());
        assert!(app.vram_failed.contains_key(&key));
    }

    #[test]
    fn a_paused_video_survives_a_stay_in_the_background() {
        let mut app = refinable_app(&["a.mp4"], 0);
        app.draw_control = Some(DrawController::blind(Decision::Cpu(
            CpuReason::InBackground,
        )));
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(PathBuf::from("a.mp4"), false),
            texture: None,
            position: Duration::from_secs(5),
            duration: None,
            ended: false,
        });
        let is_paused = |app: &GuiApp| app.active_video.as_ref().unwrap().handle.is_paused();
        let ctx = egui::Context::default();
        let picture = egui::ColorImage::new([8, 8], egui::Color32::WHITE);
        let texture = ctx.load_texture("frame", picture, Default::default());
        let texture_id = texture.id();
        app.active_video.as_mut().unwrap().texture = Some(texture);
        frame_output(&mut app, &ctx, true, 0.0);
        assert!(!is_paused(&app));

        frame_output(&mut app, &ctx, false, 1.0);
        assert!(is_paused(&app));
        app.choose_draw_device(&ctx, &mut eframe::Frame::_new_kittest());
        assert!(app.draw_change_started.is_some(), "the change is requested");
        app.finish_draw_device_change(&draw_device_change(DrawDevice::Cpu, None));
        app.cpu_reason = Some(CpuReason::InBackground);
        let output = frame_output(&mut app, &ctx, false, 40.0);
        assert!(draws_text(&output, "CPU: in background"));

        app.finish_draw_device_change(&draw_device_change(DrawDevice::Gpu, None));
        frame_output(&mut app, &ctx, true, 41.0);
        assert!(is_paused(&app), "as after any loss of the focus");
        let active = app.active_video.as_ref().unwrap();
        assert_eq!(active.position, Duration::from_secs(5));
        assert_eq!(active.texture.as_ref().unwrap().id(), texture_id);
        app.toggle_current_video_playback();
        assert!(!is_paused(&app));
    }

    #[test]
    fn a_picture_too_large_for_the_new_renderer_is_decoded_again() {
        let temp = tempdir().unwrap();
        let (mut app, queue) = vram_test_app(temp.path());
        let ctx = egui::Context::default();
        let key = fit_key(&app, 0);
        queue.complete(key.clone(), decoded(0, [TEST_MAX_TEXTURE_SIDE + 1, 1]));

        let output = frame_output(&mut app, &ctx, true, 0.0);

        assert!(
            output
                .textures_delta
                .set
                .iter()
                .all(|(id, _)| *id == egui::TextureId::default())
        );
        assert!(!app.previews.contains(&key));
        assert!(queue.is_outstanding(&key));
    }

    fn repaint_delay(output: &egui::FullOutput) -> Duration {
        output.viewport_output[&egui::ViewportId::ROOT].repaint_delay
    }

    #[test]
    fn a_wait_is_over_once_the_repaint_for_it_comes() {
        let ctx = egui::Context::default();
        for wait in [1, 10, 17, 150].map(Duration::from_millis) {
            let run = |waits: bool| {
                let input = egui::RawInput {
                    predicted_dt: 1.0 / 60.0,
                    ..Default::default()
                };
                ctx.run(input, |ctx| {
                    if waits {
                        repaint_when_passed(ctx, wait);
                    }
                })
            };
            while repaint_delay(&run(false)).is_zero() {}
            assert_eq!(repaint_delay(&run(true)), wait);
        }
    }

    #[test]
    fn gui_repaints_only_for_available_results() {
        let temp = tempdir().unwrap();
        let entries = ["a.jpg", "b.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(
                    temp.path().join(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, 0),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        app.state.zoom_mode = ZoomMode::Fit;
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        for time in 0..4 {
            frame_output(&mut app, &ctx, true, f64::from(time));
        }
        let output = frame_output(&mut app, &ctx, true, 4.0);
        assert_eq!(pending_indices(&queue), [0, 1]);
        assert!(
            repaint_delay(&output) > Duration::from_secs(60),
            "pending work must not poll"
        );
        let first = queue.try_take().unwrap();
        let second = queue.try_take().unwrap();
        let output = frame_output(&mut app, &ctx, true, 6.0);
        assert!(
            repaint_delay(&output) > Duration::from_secs(60),
            "running work must not poll"
        );
        let mut stale_key = first.key.clone();
        stale_key.generation = stale_key.generation.wrapping_add(1);
        queue.complete(stale_key, decoded(0, [1, 1]));
        for claim in [first, second] {
            assert!(claim.finish(decoded(0, [1, 1])));
        }
        // Small textures fit one frame's upload budget together.
        let output = frame_output(&mut app, &ctx, true, 7.0);
        assert_eq!(app.previews.entries.len(), 2);
        assert_eq!(output.textures_delta.set.len(), 2);
        for index in [0, 1] {
            assert!(!queue.is_outstanding(&fit_key(&app, index)));
        }
        let output = frame_output(&mut app, &ctx, true, 8.0);
        assert!(output.textures_delta.set.is_empty());
        assert!(
            repaint_delay(&output) > Duration::from_secs(60),
            "nothing left to upload"
        );
    }

    #[test]
    fn large_textures_are_spread_over_frames_by_the_upload_budget() {
        let temp = tempdir().unwrap();
        let entries = ["a.jpg", "b.jpg", "c.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(
                    temp.path().join(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect::<Vec<_>>();
        let mut app = GuiApp::new(
            app_state(entries.clone(), 0),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        app.state.mode = ViewMode::Grid;
        // The first frame uploads egui's own font texture.
        frame_output(&mut app, &ctx, true, 0.0);
        // Each 2048x2048 texture is half of a frame's upload budget.
        let side = 2048;
        assert_eq!(side * side * 4 * 2, UPLOAD_BYTES_PER_FRAME);
        for (index, entry) in entries.iter().enumerate() {
            queue.complete(
                TexKey::for_entry(entry, Variant::Thumb, 0),
                decoded(index, [side, side]),
            );
        }

        let output = frame_output(&mut app, &ctx, true, 1.0);
        assert_eq!(output.textures_delta.set.len(), 2);
        assert_eq!(repaint_delay(&output), Duration::ZERO, "more is waiting");
        let output = frame_output(&mut app, &ctx, true, 2.0);
        assert_eq!(output.textures_delta.set.len(), 1);
        assert_eq!(app.thumbs.entries.len(), 3);
    }

    #[test]
    fn pending_decodes_are_dropped_while_unfocused_and_requested_again_on_return() {
        let temp = tempdir().unwrap();
        let entries = ["a.jpg", "b.jpg"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| {
                media_entry(
                    temp.path().join(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    index,
                )
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, 0),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        app.state.zoom_mode = ZoomMode::Fit;
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        frame_output(&mut app, &ctx, true, 0.0);
        assert_eq!(pending_indices(&queue), [0, 1]);
        for time in 1..4 {
            frame_output(&mut app, &ctx, false, f64::from(time));
        }
        assert!(pending_indices(&queue).is_empty());
        let output = frame_output(&mut app, &ctx, false, 4.0);
        assert!(repaint_delay(&output) > Duration::from_secs(60));
        frame_output(&mut app, &ctx, true, 5.0);
        assert_eq!(pending_indices(&queue), [0, 1]);
    }

    #[test]
    fn decode_workers_wake_idle_gui_for_success_and_error_without_mouse_input() {
        for valid in [true, false] {
            let temp = tempdir().unwrap();
            let path = temp.path().join("synthetic.jpg");
            if valid {
                image::RgbImage::new(8, 8).save(&path).unwrap();
            } else {
                touch(&path);
            }
            let mut app = app_for_browser_tests(temp.path());
            app.rescan();
            finish_reads(&mut app);
            app.state.mode = ViewMode::Preview;
            let deferred_entries = if valid {
                Vec::new()
            } else {
                std::mem::take(&mut app.state.entries)
            };
            let ctx = egui::Context::default();
            app.attach_repaint(&ctx);
            // Hold the real worker's memory permit, so a valid decode cannot complete yet.
            let permit = valid.then(|| {
                app.decoder
                    .memory_budget
                    .acquire(app.decoder.memory_budget.capacity())
                    .unwrap()
            });
            for time in 0..4 {
                frame_output(&mut app, &ctx, true, f64::from(time));
            }
            let (wake_tx, wake_rx) = flume::unbounded();
            ctx.set_request_repaint_callback(move |_| {
                let _ = wake_tx.send(());
            });
            if valid {
                let output = frame_output(&mut app, &ctx, true, 4.0);
                assert!(repaint_delay(&output) > Duration::from_secs(60));
                assert!(app.decoder.queue.is_outstanding(&fit_key(&app, 0)));
                drop(permit);
            } else {
                // No error job is submitted before the callback is installed.
                app.state.entries = deferred_entries;
                app.ensure_requested(&ctx);
            }
            wake_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            frame_output(&mut app, &ctx, true, 5.0);
            if valid {
                assert_eq!(app.previews.entries.len(), 1);
            } else {
                assert_eq!(app.failed.len(), 1);
            }
            frame_output(&mut app, &ctx, false, 6.0);
            while wake_rx.try_recv().is_ok() {}
            (app.video_repaint)();
            assert!(
                wake_rx.try_recv().is_err(),
                "background notification must respect focus gate"
            );
        }
    }

    #[test]
    fn gui_uploads_latest_video_frame_once_and_then_handles_terminal_status() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("synthetic.mp4");
        let entry = media_entry(path.clone(), MediaKind::Video(VideoKind::Mp4), 0);
        let mut app = GuiApp::new(
            app_state(vec![entry], 0),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        controlled_decode_queue(&mut app);
        let handle = video::PlaybackHandle::test_handle(path.clone(), false);
        let id = handle.id();
        app.video_events.activate(id);
        app.active_video = Some(ActiveVideo {
            handle,
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        let ctx = egui::Context::default();
        for time in 0..4 {
            frame_output(&mut app, &ctx, true, f64::from(time));
        }
        assert!(repaint_delay(&frame_output(&mut app, &ctx, true, 4.0)) > Duration::from_secs(60));
        for width in 1..=8 {
            app.video_events.publish(video::PlaybackEvent {
                playback_id: id,
                path: path.clone(),
                frame: Some(egui::ColorImage::new([width, 1], egui::Color32::WHITE)),
                position: Some(Duration::from_millis(width as u64)),
                duration: None,
                ended: false,
                error: None,
            });
        }
        app.video_events.publish(video::PlaybackEvent {
            playback_id: id,
            path,
            frame: None,
            position: None,
            duration: None,
            ended: true,
            error: Some("synthetic error".to_owned()),
        });
        let output = frame_output(&mut app, &ctx, true, 5.0);
        assert_eq!(output.textures_delta.set.len(), 1);
        let active = app.active_video.as_ref().unwrap();
        assert_eq!(active.texture.as_ref().unwrap().size(), [8, 1]);
        assert_eq!(active.position, Duration::from_millis(8));
        assert!(active.ended);
        assert!(app.status.contains("synthetic error"));
    }

    /// What egui assumes when nobody tells it, as in `frame_output`.
    const TEST_MAX_TEXTURE_SIDE: usize = 2048;

    fn frame_output(
        app: &mut GuiApp,
        ctx: &egui::Context,
        focused: bool,
        time: f64,
    ) -> egui::FullOutput {
        ctx.run(
            egui::RawInput {
                focused,
                predicted_dt: 0.0,
                time: Some(time),
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                ..Default::default()
            },
            |ctx| app.update_impl(ctx),
        )
    }

    fn blocked_directory_read(app: &mut GuiApp, directory: &Path) -> (Receiver<()>, Sender<()>) {
        let (started_tx, started_rx) = flume::bounded(1);
        let (release_tx, release_rx) = flume::bounded(1);
        let job = ReadJob::Media {
            scope: MediaRefreshScope::Directory(ScanOptions {
                root: directory.to_path_buf(),
                recursive: false,
                include_hidden: false,
                extensions: vec!["jpg".to_owned()],
            }),
            sort_mode: SortMode::NameAsc,
            locale: None,
            required_file: None,
        };
        app.begin_read(
            ReadJob::Blocked {
                started: started_tx,
                release: release_rx,
                job: Box::new(job),
            },
            ReadEffect::Load(ViewLoad {
                directory: directory.to_path_buf(),
                selected_files: None,
                preferred: None,
                preferred_chosen: false,
                required_file: None,
                mode: ViewMode::Grid,
                target: directory.to_path_buf(),
                browser: None,
            }),
        );
        (started_rx, release_tx)
    }

    /// Start loading `directory`, pausing the scan once it has published
    /// `after_entries` entries.
    fn gated_view_load(
        app: &mut GuiApp,
        directory: &Path,
        after_entries: usize,
        preferred: Option<PathBuf>,
    ) -> (Receiver<()>, Sender<()>) {
        let (reached_tx, reached_rx) = flume::bounded(1);
        let (release_tx, release_rx) = flume::bounded(1);
        let job = ReadJob::Media {
            scope: MediaRefreshScope::Directory(ScanOptions {
                root: directory.to_path_buf(),
                recursive: app.state.recursive,
                include_hidden: false,
                extensions: app.state.extensions.clone(),
            }),
            sort_mode: app.state.sort_mode,
            locale: None,
            required_file: None,
        };
        app.begin_read(
            ReadJob::Gated {
                after_entries,
                reached: reached_tx,
                release: release_rx,
                job: Box::new(job),
            },
            ReadEffect::Load(ViewLoad {
                directory: directory.to_path_buf(),
                selected_files: None,
                preferred,
                preferred_chosen: false,
                required_file: None,
                mode: ViewMode::Grid,
                target: directory.to_path_buf(),
                browser: None,
            }),
        );
        (reached_rx, release_tx)
    }

    /// Drain scan results until `done`, recording the entry names after each
    /// drain that changed them.
    fn pump_until(app: &mut GuiApp, done: impl Fn(&GuiApp) -> bool) -> Vec<Vec<String>> {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut snapshots = vec![entry_names(app)];
        while !done(app) {
            assert!(
                std::time::Instant::now() < deadline,
                "scan did not progress: {}",
                app.status
            );
            app.drain_refresh_results();
            let names = entry_names(app);
            if snapshots.last() != Some(&names) {
                snapshots.push(names);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        snapshots
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    /// Create files in this order, so their creation and modification times
    /// increase in it.
    fn touch_in_time_order(root: &Path, files: &[&str]) {
        let base = std::time::SystemTime::now() - Duration::from_secs(1000);
        for (index, name) in files.iter().enumerate() {
            let path = root.join(name);
            touch(&path);
            fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(base + Duration::from_secs(index as u64 * 10))
                .unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn partial_scan_results_are_shown_and_usable_before_the_scan_completes() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "d", "e", "f", "g", "h"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        let ctx = egui::Context::default();
        let (reached, release) = gated_view_load(&mut app, &root, 3, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();

        pump_until(&mut app, |app| app.state.entries.len() == 3);
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "c.jpg"]));
        assert!(app.stream_active(), "the scan is still running");
        assert!(!app.media_actions_blocked());
        assert!(
            app.read_status()
                .unwrap()
                .starts_with("scanning… 3 media files in 1 folders")
        );
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::L)]);
        assert_eq!(app.state.current_index, 1, "navigation works mid-scan");
        assert!(
            app.decoder.queue.is_outstanding(&TexKey::for_entry(
                &app.state.entries[0],
                Variant::Thumb,
                app.decode_generation
            )),
            "thumbnails of what was found are requested mid-scan"
        );
        app.toggle_queue_current_and_select_next_media();
        assert_eq!(app.state.queue_count(), 1);

        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(app.state.entries.len(), 8);
        assert_eq!(app.state.queue_count(), 1, "queued mid-scan stays queued");
        assert!(app.view_complete);
        assert_eq!(app.status, "scanned 8 media files");
    }

    #[test]
    fn a_name_sorted_recursive_scan_only_ever_appends() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for folder in ["Zulu/inner", "alpha", "Ärm", "beta"] {
            fs::create_dir_all(root.join(folder)).unwrap();
        }
        for file in [
            "Zulu/a.jpg",
            "Zulu/inner/b.jpg",
            "alpha/Z.jpg",
            "alpha/y.jpg",
            "Ärm/é.jpg",
            "beta/1.jpg",
            "top.jpg",
            "Ä.jpg",
        ] {
            touch(&root.join(file));
        }
        let mut app = app_for_browser_tests(&root);
        app.set_recursive(true);
        let (reached, release) = gated_view_load(&mut app, &root, 2, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut snapshots = pump_until(&mut app, |app| app.state.entries.len() == 2);
        release.send(()).unwrap();
        snapshots.extend(pump_until(&mut app, |app| app.pending_read.is_none()));

        for pair in snapshots.windows(2) {
            assert!(
                pair[1].starts_with(&pair[0]),
                "entries moved while streaming: {:?} -> {:?}",
                pair[0],
                pair[1]
            );
        }
        let mut sorted = app.state.entries.clone();
        sorted.reverse();
        sorter::sort_entries(&mut sorted, SortMode::NameAsc, None);
        assert_eq!(
            app.state
                .entries
                .iter()
                .map(|e| &e.path)
                .collect::<Vec<_>>(),
            sorted.iter().map(|e| &e.path).collect::<Vec<_>>()
        );
        assert_eq!(app.state.entries.len(), 8);
    }

    #[test]
    fn a_rescan_mid_stream_cancels_the_old_scan_cleanly() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "d", "e", "f"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        let ctx = egui::Context::default();
        let (reached, release) = gated_view_load(&mut app, &root, 2, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 2);
        let stale = app.read_generation;
        touch(&root.join("added.jpg"));

        // Shift+R rescans while the first scan is still paused mid-stream.
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::Key {
                key: egui::Key::R,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::SHIFT,
            }],
        );
        assert_ne!(app.read_generation, stale);
        release.send(()).unwrap();
        finish_reads(&mut app);

        assert_eq!(
            entry_names(&app),
            names(&[
                "a.jpg",
                "added.jpg",
                "b.jpg",
                "c.jpg",
                "d.jpg",
                "e.jpg",
                "f.jpg"
            ])
        );
        let unique = app
            .state
            .entries
            .iter()
            .map(|entry| &entry.path)
            .collect::<HashSet<_>>();
        assert_eq!(unique.len(), app.state.entries.len(), "no duplicates");
        assert!(app.view_complete);
        // Nothing from the cancelled scan arrives later.
        std::thread::sleep(Duration::from_millis(50));
        app.drain_refresh_results();
        assert_eq!(app.state.entries.len(), 7);
    }

    /// Start a scan of a folder whose name order a, b, c, d differs from its
    /// time order (c, a, d, b oldest first), sorted by `sort_mode`, and pause
    /// it once it has shown a, b, c. Nothing has been chosen: the selection
    /// is on a, the first entry found.
    fn paused_time_sorted_scan(
        sort_mode: SortMode,
    ) -> (tempfile::TempDir, PathBuf, GuiApp, Sender<()>) {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch_in_time_order(&root, &["c.jpg", "a.jpg", "d.jpg", "b.jpg"]);
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = sort_mode;
        let (reached, release) = gated_view_load(&mut app, &root, 3, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 3);
        // While scanning, entries arrive in scan (name) order.
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "c.jpg"]));
        assert!(
            app.read_status()
                .unwrap()
                .ends_with("sorting when the scan completes")
        );
        assert_eq!(app.state.current_path(), Some(root.join("a.jpg")));
        assert!(app.selection_automatic);
        (temp, root, app, release)
    }

    fn pointer_button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        }
    }

    /// Click at `pos`: hover, press, release, one frame each.
    fn click_at(app: &mut GuiApp, ctx: &egui::Context, pos: egui::Pos2) {
        run_frame(app, ctx, vec![egui::Event::PointerMoved(pos)]);
        run_frame(app, ctx, vec![pointer_button(pos, true)]);
        run_frame(app, ctx, vec![pointer_button(pos, false)]);
    }

    /// The centre of grid cell `slot` in the default test window.
    fn grid_cell_center(app: &GuiApp, slot: usize) -> egui::Pos2 {
        let pitch = CELL + 8.0;
        let (row, col) = (slot / app.grid_cols, slot % app.grid_cols);
        // The central panel's margin is 8 points.
        egui::pos2(
            8.0 + col as f32 * pitch + CELL / 2.0,
            8.0 + row as f32 * pitch + CELL / 2.0,
        )
    }

    #[test]
    fn an_untouched_selection_moves_to_the_first_entry_after_the_final_time_sort() {
        for (sort_mode, order) in [
            (SortMode::Newest, ["b.jpg", "d.jpg", "a.jpg", "c.jpg"]),
            (SortMode::Oldest, ["c.jpg", "a.jpg", "d.jpg", "b.jpg"]),
        ] {
            let (_temp, root, mut app, release) = paused_time_sorted_scan(sort_mode);
            let ctx = egui::Context::default();
            run_frame(&mut app, &ctx, Vec::new());

            release.send(()).unwrap();
            finish_reads(&mut app);

            assert_eq!(entry_names(&app), names(&order), "{sort_mode:?}");
            assert_eq!(app.state.current_index, 0, "{sort_mode:?}");
            assert_eq!(app.state.current_path(), Some(root.join(order[0])));
            assert!(app.scroll_to_current);
            assert!(
                app.selection_automatic,
                "still nothing chosen, so a later reorder moves it too"
            );
        }
    }

    #[test]
    fn a_selection_the_user_chose_survives_the_final_time_sort() {
        type Action = fn(&mut GuiApp, &egui::Context);
        // Each action leaves `selected` selected; in the final order it is
        // not the first entry, so keeping it is not a jump to the top.
        let cases: [(&str, SortMode, Action, &str, Option<&str>); 7] = [
            (
                "keyboard move",
                SortMode::Newest,
                |app, ctx| {
                    run_frame(app, ctx, vec![key_press(egui::Key::L)]);
                    run_frame(app, ctx, vec![key_press(egui::Key::L)]);
                },
                "c.jpg",
                None,
            ),
            (
                "click",
                SortMode::Newest,
                |app, ctx| {
                    let pos = grid_cell_center(app, 2);
                    click_at(app, ctx, pos);
                },
                "c.jpg",
                None,
            ),
            (
                "queue toggle",
                SortMode::Oldest,
                |app, ctx| run_frame(app, ctx, vec![key_press(egui::Key::D)]),
                "b.jpg",
                Some("a.jpg"),
            ),
            (
                "unqueue",
                SortMode::Newest,
                |app, ctx| run_frame(app, ctx, vec![key_press(egui::Key::U)]),
                "a.jpg",
                None,
            ),
            (
                "open with enter",
                SortMode::Newest,
                |app, ctx| run_frame(app, ctx, vec![key_press(egui::Key::Enter)]),
                "a.jpg",
                None,
            ),
            (
                "open with g",
                SortMode::Newest,
                |app, ctx| run_frame(app, ctx, vec![key_press(egui::Key::G)]),
                "a.jpg",
                None,
            ),
            (
                "home",
                SortMode::Newest,
                |app, ctx| run_frame(app, ctx, vec![key_press(egui::Key::Home)]),
                "a.jpg",
                None,
            ),
        ];
        for (action_name, sort_mode, action, selected, queued) in cases {
            let (_temp, root, mut app, release) = paused_time_sorted_scan(sort_mode);
            let ctx = egui::Context::default();
            run_frame(&mut app, &ctx, Vec::new());
            action(&mut app, &ctx);
            assert_eq!(
                app.state.current_path(),
                Some(root.join(selected)),
                "{action_name}"
            );
            assert!(!app.selection_automatic, "{action_name}");
            let queue = app.state.delete_queue.clone();
            assert_eq!(
                queue.iter().cloned().collect::<Vec<_>>(),
                queued
                    .map(|name| root.join(name))
                    .into_iter()
                    .collect::<Vec<_>>(),
                "{action_name}"
            );

            release.send(()).unwrap();
            finish_reads(&mut app);

            assert_eq!(entry_names(&app).len(), 4, "{action_name}");
            assert_eq!(
                app.state.current_path(),
                Some(root.join(selected)),
                "{action_name}"
            );
            assert_ne!(app.state.current_index, 0, "{action_name}");
            assert!(app.scroll_to_current, "{action_name}");
            assert_eq!(
                app.state.delete_queue, queue,
                "a reorder never changes what is queued ({action_name})"
            );
        }
    }

    /// A folder of 60 files whose name order is the reverse of their time
    /// order, scanned oldest first and paused after 59 entries: enough rows
    /// that the grid scrolls. The selection is on f00, the first found; the
    /// sort puts it last.
    fn paused_scrollable_time_sorted_scan() -> (tempfile::TempDir, PathBuf, GuiApp, Sender<()>) {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let files = (0..60)
            .rev()
            .map(|n| format!("f{n:02}.jpg"))
            .collect::<Vec<_>>();
        touch_in_time_order(&root, &files.iter().map(String::as_str).collect::<Vec<_>>());
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::Oldest;
        let (reached, release) = gated_view_load(&mut app, &root, 59, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 59);
        assert_eq!(app.state.current_path(), Some(root.join("f00.jpg")));
        (temp, root, app, release)
    }

    #[test]
    fn scrolling_the_grid_leaves_the_selection_automatic() {
        let (_temp, root, mut app, release) = paused_scrollable_time_sorted_scan();
        let ctx = egui::Context::default();
        let over_grid = egui::pos2(600.0, 400.0);
        run_frame(&mut app, &ctx, vec![egui::Event::PointerMoved(over_grid)]);
        assert_eq!(app.last_visible_rows.start, 0);

        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, -600.0),
                modifiers: egui::Modifiers::NONE,
            }],
        );
        for _ in 0..10 {
            run_frame(&mut app, &ctx, Vec::new());
        }
        assert!(
            app.last_visible_rows.start > 0,
            "the wheel scrolled the grid"
        );
        assert!(app.selection_automatic);

        // The sort replaces what is on screen; an entry the user never
        // picked is not kept, so the view shows the new first entry.
        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(app.state.current_index, 0);
        assert_eq!(app.state.current_path(), Some(root.join("f59.jpg")));
        for _ in 0..3 {
            run_frame(&mut app, &ctx, Vec::new());
        }
        assert_eq!(app.last_visible_rows.start, 0);
    }

    #[test]
    fn a_launch_on_a_file_keeps_that_file_through_the_time_sort() {
        for view in [None, Some("browser")] {
            let temp = tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            touch_in_time_order(&root, &["c.jpg", "a.jpg", "d.jpg", "b.jpg"]);
            let file = root.join("a.jpg");
            let mut args = vec![
                std::ffi::OsStr::new("--sort"),
                std::ffi::OsStr::new("newest"),
            ];
            if let Some(view) = view {
                args.extend([std::ffi::OsStr::new("--view"), std::ffi::OsStr::new(view)]);
            }
            args.push(file.as_os_str());
            let mut app = launch(&args).unwrap();
            app.start_launch_load();
            finish_reads(&mut app);

            assert_eq!(
                entry_names(&app),
                names(&["b.jpg", "d.jpg", "a.jpg", "c.jpg"]),
                "{view:?}"
            );
            assert_eq!(app.state.current_path(), Some(file.clone()), "{view:?}");
            assert_eq!(app.state.current_index, 2, "{view:?}");
            assert!(!app.selection_automatic, "{view:?}");
            if view.is_some() {
                let browser = app.state.browser.as_ref().unwrap();
                assert_eq!(browser.selected_path(), Some(file));
            }
        }
    }

    #[test]
    fn a_name_sorted_rescan_leaves_an_automatic_selection_where_it_is() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "d"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        app.rescan();
        finish_reads(&mut app);
        // Placed by the app (as a live update does), not chosen.
        app.state.current_index = 2;
        assert!(app.selection_automatic);

        let current = app.state.current_path();
        let (reached, release) = gated_view_load(&mut app, &root, 1, current.clone());
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 2);
        release.send(()).unwrap();
        finish_reads(&mut app);

        assert_eq!(
            entry_names(&app),
            names(&["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
        );
        assert_eq!(app.state.current_path(), current, "nothing reordered it");
        assert_eq!(app.state.current_index, 2);
        assert!(
            app.selection_automatic,
            "a rescan carries it over as it was"
        );
    }

    #[test]
    fn a_rescan_keeps_a_chosen_selection_chosen_and_a_new_folder_resets_it() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let other = root.join("other");
        fs::create_dir(&other).unwrap();
        touch_in_time_order(&root, &["c.jpg", "a.jpg", "d.jpg", "b.jpg"]);
        touch_in_time_order(&other, &["y.jpg", "x.jpg"]);
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::Newest;
        app.rescan();
        finish_reads(&mut app);
        assert_eq!(
            entry_names(&app),
            names(&["b.jpg", "d.jpg", "a.jpg", "c.jpg"])
        );
        app.move_by(2);
        assert_eq!(app.state.current_path(), Some(root.join("a.jpg")));

        // The rescan streams a in name order first, then sorts: a stays.
        app.rescan();
        finish_reads(&mut app);
        assert_eq!(app.state.current_path(), Some(root.join("a.jpg")));
        assert!(!app.selection_automatic);

        // Opening another folder starts again from its newest entry.
        app.queue_directory(other.clone(), None);
        finish_reads(&mut app);
        assert!(app.selection_automatic);
        assert_eq!(app.state.current_path(), Some(other.join("x.jpg")));
    }

    #[test]
    fn browser_views_start_on_their_first_entry_unless_a_file_was_picked() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let folder = root.join("folder");
        let files = root.join("files");
        fs::create_dir(&folder).unwrap();
        fs::create_dir(&files).unwrap();
        touch_in_time_order(&folder, &["c.jpg", "a.jpg", "b.jpg"]);
        touch_in_time_order(&files, &["q.jpg", "p.jpg", "r.jpg"]);
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::Newest;
        app.state.browser = Some(
            BrowserState::for_directory(
                root.clone(),
                Some(folder.clone()),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );

        // A folder picked in the browser is a new view with nothing chosen.
        app.apply_browser_selection();
        finish_reads(&mut app);
        assert_eq!(app.state.directory, folder);
        assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg", "c.jpg"]));
        assert_eq!(app.state.current_index, 0);
        assert!(app.selection_automatic);
        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(browser.selected_path(), Some(folder.clone()));

        // Entering a folder of files selects its first file by name; that
        // is the browser's default, not a choice, so the preview moves to
        // the newest file and the browser selection follows it.
        app.open_browser_directory(files.clone(), None);
        finish_reads(&mut app);
        assert_eq!(app.state.mode, ViewMode::Preview);
        assert_eq!(entry_names(&app), names(&["r.jpg", "p.jpg", "q.jpg"]));
        assert_eq!(app.state.current_path(), Some(files.join("r.jpg")));
        assert!(app.selection_automatic);
        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(browser.selected_path(), Some(files.join("r.jpg")));

        // A file picked in the browser is chosen, and a rescan keeps it.
        app.move_browser_selection(-1);
        app.apply_browser_selection();
        finish_reads(&mut app);
        assert_eq!(app.state.current_path(), Some(files.join("q.jpg")));
        assert!(!app.selection_automatic);
        app.rescan();
        finish_reads(&mut app);
        assert_eq!(entry_names(&app), names(&["r.jpg", "p.jpg", "q.jpg"]));
        assert_eq!(app.state.current_path(), Some(files.join("q.jpg")));
        assert_eq!(app.state.current_index, 2);
        assert!(!app.selection_automatic);
        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(browser.selected_path(), Some(files.join("q.jpg")));
    }

    #[test]
    fn exif_capture_times_refine_a_time_sort_once_following_the_selection_rule() {
        use crate::metadata::tests::write_jpeg_with_capture_time;
        // (chosen, selected at the end, its index)
        for (chosen, selected, index) in [(false, "b.jpg", 0), (true, "a.jpg", 2)] {
            let temp = tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            // File times say a < b < c; capture times say a < c < b.
            for (name, captured) in [
                ("a.jpg", "2021:01:01 00:00:00"),
                ("b.jpg", "2023:01:01 00:00:00"),
                ("c.jpg", "2022:01:01 00:00:00"),
            ] {
                write_jpeg_with_capture_time(&root.join(name), captured);
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut app = app_for_browser_tests(&root);
            app.state.sort_mode = SortMode::Newest;
            let (reached, release) = gated_view_load(&mut app, &root, 1, None);
            reached.recv_timeout(Duration::from_secs(5)).unwrap();
            pump_until(&mut app, |app| app.state.entries.len() == 1);
            assert_eq!(app.state.current_path(), Some(root.join("a.jpg")));
            if chosen {
                app.choose_selection();
            }
            release.send(()).unwrap();

            pump_until(&mut app, |app| {
                app.pending_read.is_none() && app.time_sort_refinement.is_none()
            });

            // File times alone sort c, b, a: the refinement reordered it.
            assert_eq!(entry_names(&app), names(&["b.jpg", "c.jpg", "a.jpg"]));
            assert_eq!(app.state.current_path(), Some(root.join(selected)));
            assert_eq!(app.state.current_index, index);
            assert_eq!(app.selection_automatic, !chosen);
            assert!(app.state.entries.iter().all(|entry| entry.exif_attempted));
            assert!(
                app.state
                    .entries
                    .iter()
                    .all(|entry| entry.exif_date.is_some())
            );
        }
    }

    /// An app showing `names` (all images unless named `.mp4`) in that
    /// order with `current` selected, whose current order came from a
    /// Newest time sort with refinement generation 1.
    fn refinable_app(names: &[&str], current: usize) -> GuiApp {
        let entries = names
            .iter()
            .enumerate()
            .map(|(order, name)| {
                let kind = if name.ends_with(".mp4") {
                    MediaKind::Video(VideoKind::Mp4)
                } else {
                    MediaKind::Image(ImageKind::Jpeg)
                };
                media_entry(PathBuf::from(name), kind, order)
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, current),
            None,
            true,
            false,
            PathBuf::from("/tmp/media"),
        );
        app.state.sort_mode = SortMode::Newest;
        app.time_sort_refinement = Some(1);
        app
    }

    fn refined_order(order: &[&str]) -> TimeSortRefinement {
        TimeSortRefinement {
            generation: 1,
            sort_mode: SortMode::Newest,
            updates: Vec::new(),
            order: Some(order.iter().map(PathBuf::from).collect()),
        }
    }

    #[test]
    fn a_refinement_moves_an_automatic_selection_to_the_new_first_entry() {
        let mut app = refinable_app(&["a.jpg", "b.jpg", "c.jpg"], 0);
        assert!(app.selection_automatic);
        app.handle_time_sort_refinement(refined_order(&["c.jpg", "a.jpg", "b.jpg"]));
        assert_eq!(app.state.current_index, 0);
        assert_eq!(app.state.current_path(), Some(PathBuf::from("c.jpg")));
        assert!(app.scroll_to_current);

        let mut app = refinable_app(&["a.jpg", "b.jpg", "c.jpg"], 0);
        app.choose_selection();
        app.handle_time_sort_refinement(refined_order(&["c.jpg", "a.jpg", "b.jpg"]));
        assert_eq!(app.state.current_path(), Some(PathBuf::from("a.jpg")));
        assert_eq!(app.state.current_index, 1);
    }

    #[test]
    fn an_automatic_jump_stops_the_video_of_the_entry_it_leaves() {
        let mut app = refinable_app(&["a.mp4", "b.jpg"], 0);
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(PathBuf::from("a.mp4"), false),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        app.handle_time_sort_refinement(refined_order(&["b.jpg", "a.mp4"]));
        assert_eq!(app.state.current_path(), Some(PathBuf::from("b.jpg")));
        assert!(app.active_video.is_none());

        // With the same first entry nothing changes, so nothing stops.
        let mut app = refinable_app(&["a.mp4", "b.jpg"], 0);
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(PathBuf::from("a.mp4"), false),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        app.handle_time_sort_refinement(refined_order(&["a.mp4", "b.jpg"]));
        assert!(app.active_video.is_some());
    }

    #[test]
    fn an_automatic_jump_to_a_video_autoplays_it_only_when_armed() {
        let temp = tempdir().unwrap();
        let video = temp.path().join("v.mp4");
        for armed in [false, true] {
            let mut app = refinable_app(&["a.jpg", video.to_str().unwrap()], 0);
            app.selection_autoplay_armed = armed;
            app.handle_time_sort_refinement(refined_order(&[video.to_str().unwrap(), "a.jpg"]));
            assert_eq!(app.state.current_path(), Some(video.clone()));
            assert_eq!(
                app.active_video
                    .as_ref()
                    .map(|active| active.handle.path().to_path_buf()),
                armed.then(|| video.clone()),
                "armed: {armed}"
            );
            app.stop_active_video();
        }
    }

    #[test]
    fn a_stale_time_sort_refinement_is_ignored() {
        let entries = ["a.jpg", "b.jpg"]
            .into_iter()
            .enumerate()
            .map(|(order, name)| {
                media_entry(
                    PathBuf::from(name),
                    MediaKind::Image(ImageKind::Jpeg),
                    order,
                )
            })
            .collect();
        let mut app = GuiApp::new(
            app_state(entries, 0),
            None,
            true,
            false,
            PathBuf::from("/tmp/media"),
        );
        app.state.sort_mode = SortMode::Newest;
        app.choose_selection();
        let refinement = |generation, sort_mode| TimeSortRefinement {
            generation,
            sort_mode,
            updates: Vec::new(),
            order: Some(vec![PathBuf::from("b.jpg"), PathBuf::from("a.jpg")]),
        };

        app.time_sort_refinement = Some(2);
        app.handle_time_sort_refinement(refinement(1, SortMode::Newest));
        app.handle_time_sort_refinement(refinement(2, SortMode::Oldest));
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg"]));

        app.handle_time_sort_refinement(refinement(2, SortMode::Newest));
        assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg"]));
        assert_eq!(app.state.current_path(), Some(PathBuf::from("a.jpg")));
        // It applies once.
        app.handle_time_sort_refinement(TimeSortRefinement {
            order: Some(vec![PathBuf::from("a.jpg"), PathBuf::from("b.jpg")]),
            ..refinement(2, SortMode::Newest)
        });
        assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg"]));
    }

    #[test]
    fn an_inactive_window_pauses_a_scan_which_resumes_without_restarting() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "d"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        let (reached, release) = gated_view_load(&mut app, &root, 2, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 2);
        let generation = app.read_generation;

        app.handle_focus_change(false);
        release.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        app.drain_refresh_results();
        assert_eq!(app.state.entries.len(), 2, "the scan pauses while inactive");
        assert!(app.stream_active());

        app.handle_focus_change(true);
        finish_reads(&mut app);
        assert_eq!(app.read_generation, generation, "the same scan finished");
        assert_eq!(
            entry_names(&app),
            names(&["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
        );
    }

    #[test]
    fn irrelevant_changes_during_a_scan_do_not_force_a_rescan_after_it() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch(&root.join("a.jpg"));
        touch(&root.join("b.jpg"));
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, &root);
        app.state.sort_mode = SortMode::NameAsc;
        let (reached, release) = gated_view_load(&mut app, &root, 1, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 1);

        fs::write(root.join("notes.txt"), b"not media").unwrap();
        fs::create_dir(root.join(".cache")).unwrap();
        fs::write(root.join(".cache").join("c.jpg"), b"hidden").unwrap();
        // Three debounce periods: long enough for these events to arrive.
        let deadline = std::time::Instant::now() + Duration::from_millis(1500);
        while std::time::Instant::now() < deadline {
            run_frame(&mut app, &ctx, Vec::new());
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!app.deferred_live_refresh_pending);

        // A media change does count, and is refreshed once the scan is done.
        touch(&root.join("c.jpg"));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !app.deferred_live_refresh_pending {
            assert!(
                std::time::Instant::now() < deadline,
                "no live event arrived"
            );
            run_frame(&mut app, &ctx, Vec::new());
            std::thread::sleep(Duration::from_millis(20));
        }
        release.send(()).unwrap();
        finish_reads(&mut app);
        app.flush_deferred_live_refresh();
        assert!(app.media_refresh_inflight);
    }

    #[test]
    fn a_sort_change_mid_scan_is_applied_when_the_scan_completes() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch_in_time_order(&root, &["c.jpg", "a.jpg", "b.jpg"]);
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        let ctx = egui::Context::default();
        let (reached, release) = gated_view_load(&mut app, &root, 1, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 1);
        let generation = app.read_generation;

        run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
        assert_eq!(app.state.sort_mode, SortMode::Newest);
        assert_eq!(
            app.read_generation, generation,
            "the scan was not interrupted"
        );
        release.send(()).unwrap();
        finish_reads(&mut app);

        assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg", "c.jpg"]));
        assert_eq!(app.state.sort_mode, SortMode::Newest);
        // Nothing was chosen: the newest is selected, not the first found.
        assert_eq!(app.state.current_index, 0);
        assert!(app.selection_automatic);
    }

    #[test]
    fn a_sort_change_mid_scan_keeps_a_chosen_selection() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch_in_time_order(&root, &["c.jpg", "a.jpg", "b.jpg"]);
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        let ctx = egui::Context::default();
        let (reached, release) = gated_view_load(&mut app, &root, 2, None);
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 2);
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::L)]);
        assert_eq!(app.state.current_path(), Some(root.join("b.jpg")));
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
        assert_eq!(app.state.sort_mode, SortMode::Newest);
        release.send(()).unwrap();
        finish_reads(&mut app);

        assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg", "c.jpg"]));
        // b happens to be newest; sort oldest first to see it kept.
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
        finish_reads(&mut app);
        assert_eq!(entry_names(&app), names(&["c.jpg", "a.jpg", "b.jpg"]));
        assert_eq!(app.state.current_path(), Some(root.join("b.jpg")));
        assert_eq!(app.state.current_index, 2);
    }

    #[test]
    fn an_idle_sort_change_moves_only_an_automatic_selection_to_the_first_entry() {
        for chosen in [false, true] {
            let temp = tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            touch_in_time_order(&root, &["c.jpg", "a.jpg", "b.jpg"]);
            let mut app = app_for_browser_tests(&root);
            app.state.sort_mode = SortMode::NameAsc;
            let ctx = egui::Context::default();
            app.rescan();
            finish_reads(&mut app);
            assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "c.jpg"]));
            assert!(app.selection_automatic);
            if chosen {
                run_frame(&mut app, &ctx, vec![key_press(egui::Key::L)]);
            }
            let before = app.state.current_path();

            run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
            finish_reads(&mut app);

            assert_eq!(entry_names(&app), names(&["b.jpg", "a.jpg", "c.jpg"]));
            if chosen {
                assert_eq!(app.state.current_path(), before);
                assert_eq!(app.state.current_index, 0, "b is newest");
                // Oldest first moves b to the end, and it stays selected.
                run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
                finish_reads(&mut app);
                assert_eq!(app.state.current_path(), before);
                assert_eq!(app.state.current_index, 2);
            } else {
                assert_eq!(app.state.current_path(), Some(root.join("b.jpg")));
                assert_eq!(app.state.current_index, 0);
                run_frame(&mut app, &ctx, vec![key_press(egui::Key::T)]);
                finish_reads(&mut app);
                assert_eq!(entry_names(&app), names(&["c.jpg", "a.jpg", "b.jpg"]));
                assert_eq!(app.state.current_path(), Some(root.join("c.jpg")));
                assert_eq!(app.state.current_index, 0);
            }
            assert!(app.scroll_to_current);
        }
    }

    #[test]
    fn a_selected_entry_the_rescan_does_not_find_is_dropped_when_it_completes() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::create_dir(root.join("sub")).unwrap();
        touch(&root.join("a.jpg"));
        touch(&root.join("b.jpg"));
        touch(&root.join("sub").join("c.jpg"));
        let mut app = app_for_browser_tests(&root);
        app.set_recursive(true);
        app.rescan();
        finish_reads(&mut app);
        assert_eq!(app.state.entries.len(), 3);
        app.set_current_index(2);
        assert_eq!(
            app.state.current_path(),
            Some(root.join("sub").join("c.jpg"))
        );

        // r: recursion off. The flat scan never finds the selected entry.
        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::R)]);
        finish_reads(&mut app);

        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg"]));
        assert_eq!(app.state.current_index, 1);
        assert_eq!(app.state.sort_mode, SortMode::Discovered);
        assert!(app.view_complete);
    }

    #[test]
    fn a_rescan_keeps_the_selected_entry_in_place_while_its_folder_streams() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "m", "x", "y"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.state.sort_mode = SortMode::NameAsc;
        app.rescan();
        finish_reads(&mut app);
        app.state.mode = ViewMode::Preview;
        let selected = root.join("m.jpg");
        app.set_current_index(3);
        assert_eq!(app.state.current_path(), Some(selected.clone()));

        let (reached, release) = gated_view_load(&mut app, &root, 2, Some(selected.clone()));
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 3);
        // What the scan found so far goes in front of the selected entry.
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "m.jpg"]));
        assert_eq!(app.state.current_path(), Some(selected.clone()));

        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(
            entry_names(&app),
            names(&["a.jpg", "b.jpg", "c.jpg", "m.jpg", "x.jpg", "y.jpg"])
        );
        assert_eq!(app.state.current_path(), Some(selected));
    }

    #[test]
    fn deleting_during_a_scan_keeps_the_streamed_list_intact() {
        for delete in [
            &["a.jpg"][..],
            &["a.jpg", "b.jpg"],
            &["m.jpg"],
            &["b.jpg", "m.jpg"],
        ] {
            let temp = tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            for name in ["a", "b", "c", "m", "x", "y"] {
                touch(&root.join(format!("{name}.jpg")));
            }
            let mut app = app_for_browser_tests(&root);
            app.dry_run = false;
            app.state.sort_mode = SortMode::NameAsc;
            app.rescan();
            finish_reads(&mut app);
            app.state.mode = ViewMode::Preview;
            let selected = root.join("m.jpg");
            app.set_current_index(3);

            // The scan has found a and b and is held before c; m is shown
            // ahead of the scan reaching it.
            let (reached, release) = gated_view_load(&mut app, &root, 2, Some(selected));
            reached.recv_timeout(Duration::from_secs(5)).unwrap();
            pump_until(&mut app, |app| app.state.entries.len() == 3);
            assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "m.jpg"]));

            for name in delete {
                app.state.delete_queue.insert(root.join(name));
            }
            app.confirm_delete();
            assert_eq!(app.state.queue_count(), 0, "deleting {delete:?}");

            release.send(()).unwrap();
            finish_reads(&mut app);
            let expected = ["a.jpg", "b.jpg", "c.jpg", "m.jpg", "x.jpg", "y.jpg"]
                .into_iter()
                .filter(|name| !delete.contains(name))
                .collect::<Vec<_>>();
            assert_eq!(entry_names(&app), names(&expected), "deleting {delete:?}");
        }
    }

    #[test]
    fn a_file_deleted_during_a_scan_stays_gone_when_the_scan_lists_it_later() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        for name in ["a", "b", "c", "m"] {
            touch(&root.join(format!("{name}.jpg")));
        }
        let mut app = app_for_browser_tests(&root);
        app.dry_run = false;
        app.state.sort_mode = SortMode::NameAsc;
        app.rescan();
        finish_reads(&mut app);
        let selected = root.join("m.jpg");
        app.set_current_index(3);
        let (reached, release) = gated_view_load(&mut app, &root, 2, Some(selected.clone()));
        reached.recv_timeout(Duration::from_secs(5)).unwrap();
        pump_until(&mut app, |app| app.state.entries.len() == 3);
        let listed = app.state.current_entry().unwrap().clone();
        assert_eq!(listed.path, selected);

        app.state.delete_queue.insert(selected);
        app.confirm_delete();
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg"]));

        // The scan read the file's folder before the delete.
        app.handle_stream_update(MediaStreamUpdate {
            generation: app.read_generation,
            entries: vec![listed],
            ..MediaStreamUpdate::default()
        });
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg"]));

        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(entry_names(&app), names(&["a.jpg", "b.jpg", "c.jpg"]));
    }

    #[test]
    fn blocked_read_keeps_ui_responsive_and_old_media_actions_disabled() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let old = root.join("old.jpg");
        touch(&old);
        let folder = root.join("new");
        fs::create_dir(&folder).unwrap();
        touch(&folder.join("new.jpg"));
        let mut app = app_for_browser_tests(&root);
        app.rescan();
        finish_reads(&mut app);
        app.state.delete_queue.insert(old.clone());
        let ctx = egui::Context::default();
        app.attach_repaint(&ctx);
        let (started, release) = blocked_directory_read(&mut app, &folder);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        run_frame(
            &mut app,
            &ctx,
            vec![
                key_press(egui::Key::D),
                key_press(egui::Key::Space),
                key_press(egui::Key::O),
            ],
        );
        assert_eq!(app.state.directory, root);
        assert!(app.media_actions_blocked());
        assert_eq!(app.state.current_path(), Some(old.clone()));
        app.confirm_delete();
        assert_eq!(app.state.queue_count(), 1);
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::Questionmark)]);
        assert!(
            app.state.show_help_overlay,
            "UI handles input while worker is blocked"
        );
        app.request_live_media_refresh();
        assert!(app.deferred_live_refresh_pending);
        assert!(!app.media_refresh_inflight);
        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(app.state.directory, folder);
        assert_eq!(app.state.queue_count(), 0);
        assert!(!app.media_actions_blocked());
        app.flush_deferred_live_refresh();
        assert!(app.media_refresh_inflight);
    }

    #[test]
    fn latest_directory_intent_wins_and_focus_pauses_rather_than_restarts_the_scan() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let first = root.join("first");
        let second = root.join("second");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        touch(&second.join("new.jpg"));
        let mut app = app_for_browser_tests(&root);
        let (started, release) = blocked_directory_read(&mut app, &first);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let stale = app.read_generation;
        app.queue_directory(second.clone(), None);
        let latest = app.read_generation;
        app.handle_focus_change(false);
        // A stale update cannot start a view.
        app.handle_stream_update(MediaStreamUpdate {
            generation: stale,
            started: true,
            ..MediaStreamUpdate::default()
        });
        assert_eq!(app.state.directory, root);
        // Focus loss pauses the latest scan on its worker instead of
        // dropping it, so it is neither reissued nor restarted on return.
        assert_eq!(app.read_generation, latest);
        assert!(app.read_inflight);
        assert!(app.pending_read.is_some());
        release.send(()).unwrap();
        app.handle_focus_change(true);
        finish_reads(&mut app);
        assert_eq!(app.read_generation, latest);
        assert_eq!(app.state.directory, second);
        assert_eq!(app.state.entries.len(), 1);
        app.handle_read_result(stale, Err("old failure".to_owned()));
        assert!(app.right_pane_error.is_none());
    }

    #[test]
    fn filter_change_during_navigation_keeps_pending_destination() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir(&target).unwrap();
        touch(&target.join(".hidden.jpg"));
        let mut app = app_for_browser_tests(temp.path());
        let (started, release) = blocked_directory_read(&mut app, &target);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        app.toggle_hidden_files();
        app.rescan();
        app.pending_rescan = false;
        release.send(()).unwrap();
        finish_reads(&mut app);
        assert_eq!(app.state.directory, target);
        assert_eq!(app.state.entries.len(), 1);
        assert_eq!(app.state.entries[0].display_name, ".hidden.jpg");
    }

    #[test]
    fn delayed_browser_selection_waits_for_focus_and_cached_file_selection_stays_fast() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch(&root.join("a.jpg"));
        touch(&root.join("b.jpg"));
        let mut app = app_for_browser_tests(&root);
        app.rescan();
        finish_reads(&mut app);
        app.state.browser = Some(
            BrowserState::for_directory(
                root.clone(),
                Some(root.join("a.jpg")),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );
        app.state.mode = ViewMode::Preview;
        app.state.current_index = app
            .state
            .entries
            .iter()
            .position(|e| e.display_name == "a.jpg")
            .unwrap();
        app.select_browser_index(1);
        let ctx = egui::Context::default();
        frame_output(&mut app, &ctx, false, 1.0);
        frame_output(&mut app, &ctx, false, 2.0);
        assert_eq!(app.state.current_path(), Some(root.join("a.jpg")));
        assert!(app.pending_read.is_none());
        assert!(app.browser_apply_deadline.is_some());
        frame_output(&mut app, &ctx, true, 3.0);
        assert_eq!(app.state.current_path(), Some(root.join("b.jpg")));
        assert!(
            app.pending_read.is_none(),
            "already loaded files need no read job"
        );
        assert!(!app.media_actions_blocked());
    }

    #[test]
    fn decode_from_before_focus_loss_cannot_remove_a_new_inflight_request() {
        let temp = tempdir().unwrap();
        let entry = media_entry(
            temp.path().join("a.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let mut app = GuiApp::new(
            app_state(vec![entry], 0),
            None,
            true,
            false,
            temp.path().to_path_buf(),
        );
        let queue = controlled_decode_queue(&mut app);
        let ctx = egui::Context::default();
        frame_output(&mut app, &ctx, true, 0.0);
        let old = queue.try_take().unwrap();
        let key = old.key.clone();
        frame_output(&mut app, &ctx, false, 1.0);
        frame_output(&mut app, &ctx, true, 2.0);
        assert!(!old.finish(decoded(0, [1, 1])));
        frame_output(&mut app, &ctx, true, 3.0);
        assert!(queue.is_outstanding(&key));
        assert!(app.previews.entries.is_empty());
        // A result whose file identity is no longer in the view is stale as well.
        let current = queue.try_take().unwrap();
        assert!(current.key == key);
        app.state.entries[0].file_len += 1;
        assert!(current.finish(decoded(0, [1, 1])));
        frame_output(&mut app, &ctx, true, 4.0);
        assert!(app.previews.entries.is_empty());
    }

    #[test]
    fn failed_manual_read_preserves_queue_cache_and_old_view() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let path = root.join("image.jpg");
        touch(&path);
        let mut app = app_for_browser_tests(&root);
        app.rescan();
        finish_reads(&mut app);
        app.state.delete_queue.insert(path.clone());
        let generation = app.decode_generation;
        app.queue_directory(root.join("missing"), None);
        finish_reads(&mut app);
        assert_eq!(app.state.directory, root);
        assert_eq!(app.state.current_path(), Some(path));
        assert_eq!(app.state.queue_count(), 1);
        assert_eq!(app.decode_generation, generation);
        assert!(app.right_pane_error.is_some());
        assert!(!app.media_actions_blocked());
    }

    #[test]
    fn async_sort_preserves_latest_selection_and_queue_even_when_membership_is_unchanged() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        touch(&root.join("a.jpg"));
        touch(&root.join("b.jpg"));
        let mut app = app_for_browser_tests(&root);
        app.rescan();
        finish_reads(&mut app);
        app.state.delete_queue.insert(root.join("a.jpg"));
        app.resort(SortMode::NameDesc);
        let current = app.state.entries[1].path.clone();
        app.set_current_index(1);
        finish_reads(&mut app);
        assert_eq!(app.state.entries[0].display_name, "b.jpg");
        assert_eq!(app.state.current_path(), Some(current));
        assert_eq!(app.state.queue_count(), 1);
    }

    #[test]
    fn metadata_result_only_updates_the_file_it_was_read_for() {
        let temp = tempdir().unwrap();
        let mut app = app_for_browser_tests(temp.path());
        let original = media_entry(
            temp.path().join("a.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let mut enriched = original.clone();
        enriched.dimensions = Some((100, 100));
        enriched.dimensions_attempted = true;
        let result = || MetadataResult {
            requested: original.clone(),
            result: Ok(enriched.clone()),
        };

        app.state.entries = vec![original.clone()];
        app.state.entries[0].file_len += 1;
        app.handle_metadata_result(result());
        assert_eq!(app.state.entries[0].dimensions, None);

        app.state.entries = vec![original.clone()];
        app.state.entries[0].path = temp.path().join("b.jpg");
        app.handle_metadata_result(result());
        assert_eq!(app.state.entries[0].path, temp.path().join("b.jpg"));
        assert_eq!(app.state.entries[0].dimensions, None);

        // The selection may have moved on; the result still lands on its file.
        let other = media_entry(
            temp.path().join("c.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            1,
        );
        app.state.entries = vec![original.clone(), other];
        app.state.current_index = 1;
        app.handle_metadata_result(result());
        assert_eq!(app.state.entries[0].dimensions, Some((100, 100)));
        assert_eq!(app.state.entries[1].dimensions, None);
    }

    fn metadata_test_app(temp: &Path) -> GuiApp {
        let paths: Vec<PathBuf> = [("a.png", 24, 12), ("b.png", 30, 20)]
            .into_iter()
            .map(|(name, width, height)| {
                let path = temp.join(name);
                image::RgbImage::new(width, height).save(&path).unwrap();
                path
            })
            .collect();
        let entries = scan_files(&paths, &["png".to_owned()]).unwrap();
        let mut state = app_state(entries, 0);
        state.show_info_overlay = true;
        GuiApp::new(state, None, true, false, temp.to_path_buf())
    }

    fn run_until(app: &mut GuiApp, ctx: &egui::Context, done: impl Fn(&GuiApp) -> bool) -> bool {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut time = 0.0;
        while std::time::Instant::now() < deadline {
            frame_output(app, ctx, true, time);
            if done(app) {
                return true;
            }
            time += 0.01;
            thread::sleep(Duration::from_millis(5));
        }
        false
    }

    fn dimensions_of(app: &GuiApp, name: &str) -> Option<(u32, u32)> {
        app.state
            .entries
            .iter()
            .find(|entry| entry.display_name == name)
            .and_then(|entry| entry.dimensions)
    }

    #[test]
    fn info_overlay_loads_dimensions_for_each_selected_file() {
        let temp = tempdir().unwrap();
        let mut app = metadata_test_app(temp.path());
        let ctx = egui::Context::default();
        let first = app.state.current_entry().unwrap().display_name.clone();
        let second = if first == "a.png" { "b.png" } else { "a.png" };

        assert!(run_until(&mut app, &ctx, |app| dimensions_of(app, &first).is_some()));
        assert_eq!(dimensions_of(&app, second), None);

        app.state.current_index = 1;
        assert!(run_until(&mut app, &ctx, |app| dimensions_of(app, second).is_some()));
        assert_eq!(dimensions_of(&app, "a.png"), Some((24, 12)));
        assert_eq!(dimensions_of(&app, "b.png"), Some((30, 20)));
    }

    #[test]
    fn info_overlay_metadata_does_not_cancel_a_pending_read() {
        let temp = tempdir().unwrap();
        let mut app = metadata_test_app(temp.path());
        let ctx = egui::Context::default();
        let first = app.state.current_entry().unwrap().display_name.clone();
        let (started, release) = blocked_directory_read(&mut app, temp.path());
        started.recv_timeout(Duration::from_secs(5)).unwrap();

        assert!(run_until(&mut app, &ctx, |app| dimensions_of(app, &first).is_some()));
        assert!(app.pending_read.is_some());
        release.send(()).unwrap();
    }

    #[test]
    fn terminal_events_around_focus_loss_do_not_repeat_advance_or_resume() {
        for repeat in [true, false] {
            for publish_before_loss in [true, false] {
                let temp = tempdir().unwrap();
                let path = temp.path().join("synthetic.mp4");
                let mut state = app_state(
                    vec![
                        media_entry(path.clone(), MediaKind::Video(VideoKind::Mp4), 0),
                        media_entry(
                            temp.path().join("next.mp4"),
                            MediaKind::Video(VideoKind::Mp4),
                            1,
                        ),
                    ],
                    0,
                );
                state.mode = ViewMode::Preview;
                let mut app = GuiApp::new(state, None, true, !repeat, temp.path().to_path_buf());
                app.repeat_video = repeat;
                let handle = video::PlaybackHandle::test_handle(path.clone(), false);
                let id = handle.id();
                app.video_events.activate(id);
                app.active_video = Some(ActiveVideo {
                    handle,
                    texture: None,
                    position: Duration::ZERO,
                    duration: None,
                    ended: false,
                });
                let event = video::PlaybackEvent {
                    playback_id: id,
                    path: path.clone(),
                    frame: None,
                    position: Some(Duration::from_secs(1)),
                    duration: None,
                    ended: true,
                    error: None,
                };
                if !publish_before_loss {
                    app.handle_focus_change(false);
                }
                app.video_events.publish(event);
                let ctx = egui::Context::default();
                frame_output(&mut app, &ctx, false, 0.0);
                assert!(app.active_video.as_ref().unwrap().ended);
                assert!(app.active_video.as_ref().unwrap().handle.is_paused());
                frame_output(&mut app, &ctx, true, 1.0);
                assert_eq!(app.active_video.as_ref().unwrap().handle.id(), id);
                assert!(!app.active_video_is_playing());
                assert_eq!(app.state.current_path(), Some(path));
                assert_eq!(app.repeat_video, repeat);
                // Even an already-unfocused UI update enforces the invariant.
                app.window_focused = false;
                app.active_video.as_mut().unwrap().ended = false;
                app.active_video.as_ref().unwrap().handle.set_paused(false);
                frame_output(&mut app, &ctx, false, 2.0);
                assert!(app.active_video.as_ref().unwrap().handle.is_paused());
            }
        }
    }

    fn finish_reads(app: &mut GuiApp) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while app.pending_read.is_some() {
            assert!(
                std::time::Instant::now() < deadline,
                "read did not finish: {}",
                app.status
            );
            app.resume_read();
            app.drain_refresh_results();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn run_frame(app: &mut GuiApp, ctx: &egui::Context, events: Vec<egui::Event>) {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            events,
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| app.update_impl(ctx));
    }

    fn key_press(key: egui::Key) -> egui::Event {
        key_press_with(key, egui::Modifiers::NONE)
    }

    fn key_press_with(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    /// Press `key` with shift held. egui reads held modifiers from the
    /// frame's input, not from the key event.
    fn run_frame_shifted(app: &mut GuiApp, ctx: &egui::Context, key: egui::Key) {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            modifiers: egui::Modifiers::SHIFT,
            events: vec![key_press_with(key, egui::Modifiers::SHIFT)],
            ..Default::default()
        };
        let _ = ctx.run(raw, |ctx| app.update_impl(ctx));
    }

    #[test]
    fn e_key_opens_browser_after_folder_launch() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();
        touch(&folder.join("image.jpg"));
        let mut app = launch(&[folder.as_os_str()]).unwrap();
        app.start_launch_load();
        finish_reads(&mut app);

        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, Vec::new());
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::E)]);
        finish_reads(&mut app);

        assert!(
            app.state.browser.is_some(),
            "e should open the browser after a folder launch; status: {}",
            app.status
        );
    }

    #[test]
    fn browser_folder_selection_loads_right_pane_gallery() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();
        let image = folder.join("image.jpg");
        touch(&image);
        let mut app = app_for_browser_tests(temp.path());
        app.state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                Some(folder.canonicalize().unwrap()),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );

        app.apply_browser_selection();
        finish_reads(&mut app);

        assert_eq!(app.state.directory, folder.canonicalize().unwrap());
        assert_eq!(app.state.mode, ViewMode::Grid);
        assert_eq!(app.state.entries.len(), 1);
        assert_eq!(app.state.entries[0].path, image.canonicalize().unwrap());
    }

    #[test]
    fn browser_empty_folder_selection_shows_empty_folder_gallery() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();
        let mut app = app_for_browser_tests(temp.path());
        app.open_browser_directory(folder.canonicalize().unwrap(), None);
        finish_reads(&mut app);

        assert_eq!(app.state.directory, folder.canonicalize().unwrap());
        assert_eq!(app.state.mode, ViewMode::Grid);
        assert!(app.state.entries.is_empty());
    }

    #[test]
    fn failed_browser_scan_does_not_commit_partial_right_pane_state() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();
        let original_directory = temp.path().canonicalize().unwrap();
        let mut app = app_for_browser_tests(temp.path());
        app.state.browser = Some(
            BrowserState::for_directory(
                original_directory.clone(),
                Some(folder.canonicalize().unwrap()),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );
        fs::remove_dir(&folder).unwrap();

        app.apply_browser_selection();
        finish_reads(&mut app);

        assert_eq!(app.state.directory, original_directory);
        assert!(
            app.right_pane_error.as_deref().is_some_and(|error| {
                error.contains("Failed to scan") && error.contains("folder")
            })
        );
    }

    #[test]
    fn disappeared_browser_file_does_not_replace_the_right_pane() {
        let temp = tempdir().unwrap();
        let old_folder = temp.path().join("old");
        let new_folder = temp.path().join("new");
        fs::create_dir(&old_folder).unwrap();
        fs::create_dir(&new_folder).unwrap();
        let old_image = old_folder.join("old.jpg");
        let selected_image = new_folder.join("selected.jpg");
        touch(&old_image);
        touch(&selected_image);

        let old_folder = old_folder.canonicalize().unwrap();
        let new_folder = new_folder.canonicalize().unwrap();
        let selected_image = selected_image.canonicalize().unwrap();
        let mut app = app_for_browser_tests(&old_folder);
        app.load_right_pane_directory(old_folder.clone());
        finish_reads(&mut app);
        app.state.browser = Some(
            BrowserState::for_directory(
                new_folder,
                Some(selected_image.clone()),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );
        fs::remove_file(&selected_image).unwrap();

        app.apply_browser_selection_with_force(true);
        finish_reads(&mut app);

        assert_eq!(app.state.directory, old_folder);
        assert_eq!(
            app.state.current_path(),
            Some(old_image.canonicalize().unwrap())
        );
        assert!(
            app.right_pane_error
                .as_deref()
                .is_some_and(|error| error.contains("no longer available"))
        );
    }

    #[test]
    fn browser_file_selection_loads_right_pane_preview() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        touch(&image);
        let mut app = app_for_browser_tests(temp.path());
        app.state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                Some(image.canonicalize().unwrap()),
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );

        app.apply_browser_selection();
        finish_reads(&mut app);

        assert_eq!(app.state.mode, ViewMode::Preview);
        assert_eq!(
            app.state.current_path(),
            Some(image.canonicalize().unwrap())
        );
    }

    #[test]
    fn browser_unsupported_selection_disables_current_video_context() {
        let temp = tempdir().unwrap();
        let unsupported = temp.path().join("note.txt");
        touch(&unsupported);
        let video_entry = media_entry(
            temp.path().join("clip.mp4"),
            MediaKind::Video(VideoKind::Mp4),
            0,
        );
        let mut state = app_state(vec![video_entry], 0);
        state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                Some(unsupported.canonicalize().unwrap()),
                HashMap::new(),
                false,
                &["jpg".to_owned(), "mp4".to_owned()],
            )
            .unwrap(),
        );
        let app = GuiApp::new(state, None, true, false, temp.path().to_path_buf());

        assert!(app.browser_selected_is_unsupported());
        assert!(!app.current_is_video());
    }

    #[test]
    fn browser_focus_allows_selected_video_context() {
        let temp = tempdir().unwrap();
        let video = temp.path().join("clip.mp4");
        touch(&video);
        let video_entry = media_entry(video.clone(), MediaKind::Video(VideoKind::Mp4), 0);
        let mut state = app_state(vec![video_entry], 0);
        state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                Some(video.canonicalize().unwrap()),
                HashMap::new(),
                false,
                &["mp4".to_owned()],
            )
            .unwrap(),
        );
        let app = GuiApp::new(state, None, true, false, temp.path().to_path_buf());

        assert!(app.browser_is_focused());
        assert!(app.current_is_video());
    }

    #[test]
    fn browser_focused_name_sort_changes_browser_not_right_pane() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("b.jpg"));
        let mut app = app_for_browser_tests(temp.path());
        app.state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                None,
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );

        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::N)]);
        finish_reads(&mut app);

        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(browser.sort_mode, SortMode::NameDesc);
        assert_eq!(app.state.sort_mode, SortMode::Discovered);
        assert_eq!(
            browser
                .entries
                .iter()
                .map(|entry| entry.display_name.as_str())
                .collect::<Vec<_>>(),
            vec!["b.jpg", "a.jpg"]
        );
    }

    #[test]
    fn right_pane_focused_name_sort_changes_media_not_browser() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("b.jpg"));
        let mut app = app_for_browser_tests(temp.path());
        app.state.browser = Some(
            BrowserState::for_directory(
                temp.path().canonicalize().unwrap(),
                None,
                HashMap::new(),
                false,
                &["jpg".to_owned()],
            )
            .unwrap(),
        );
        app.state.browser.as_mut().unwrap().focus = BrowserPaneFocus::Preview;

        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::N)]);
        finish_reads(&mut app);

        let browser = app.state.browser.as_ref().unwrap();
        assert_eq!(browser.sort_mode, SortMode::NameAsc);
        assert_eq!(app.state.sort_mode, SortMode::NameAsc);
    }

    #[test]
    fn resolve_launch_rejects_directories_in_selected_file_scope() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        touch(&image);

        let error = resolve_launch(&[image, temp.path().to_path_buf()], None).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("multiple path launch accepts files only")
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolve_launch_rejects_symlinks_in_selected_file_scope() {
        use std::os::unix::fs::symlink;

        let temp = tempdir().unwrap();
        let first = temp.path().join("first.jpg");
        let target = temp.path().join("target.jpg");
        let link = temp.path().join("link.jpg");
        touch(&first);
        touch(&target);
        symlink(&target, &link).unwrap();

        let error = resolve_launch(&[first, link], None).unwrap_err();

        assert!(error.to_string().contains("refusing to open symlink"));
        assert!(target.exists());
    }

    #[test]
    fn direct_file_launch_errors_when_the_file_is_filtered_out() {
        let temp = tempdir().unwrap();
        let video = temp.path().join("clip.mp4");
        let image = temp.path().join("image.jpg");
        touch(&video);
        touch(&image);
        let filter = [
            std::ffi::OsStr::new("--file_ext"),
            std::ffi::OsStr::new("jpg"),
        ];

        let error = launch(&[filter[0], filter[1], video.as_os_str()])
            .err()
            .expect("a filtered-out file is a launch error");

        assert!(error.to_string().contains("excluded by the active filters"));
        assert!(error.to_string().contains("clip.mp4"));
    }

    #[test]
    fn selected_launch_entries_filter_and_follow_argument_order() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        let video = temp.path().join("clip.mp4");
        let ignored = temp.path().join("ignored.txt");
        touch(&image);
        touch(&video);
        touch(&ignored);
        let filter = [
            std::ffi::OsStr::new("--file_ext"),
            std::ffi::OsStr::new("jpg,mp4"),
        ];
        let mut app = launch(&[
            filter[0],
            filter[1],
            video.as_os_str(),
            ignored.as_os_str(),
            image.as_os_str(),
        ])
        .unwrap();
        app.start_launch_load();
        finish_reads(&mut app);
        let entries = app.state.entries.clone();

        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.path.clone())
                .collect::<Vec<_>>(),
            vec![video.canonicalize().unwrap(), image.canonicalize().unwrap()]
        );
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.discovered_order)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn selected_file_scope_rescans_only_original_selected_files() {
        let temp = tempdir().unwrap();
        let first = temp.path().join("first.jpg");
        let second = temp.path().join("second.jpg");
        let unselected = temp.path().join("unselected.jpg");
        touch(&first);
        touch(&second);
        touch(&unselected);
        let launch = resolve_launch(&[second.clone(), first.clone()], None).unwrap();
        let LaunchTarget::SelectedFiles { files, .. } = launch else {
            panic!("expected selected files launch");
        };
        let mut state = AppState::new(
            temp.path().canonicalize().unwrap(),
            false,
            false,
            MediaMode::Image,
            vec!["jpg".to_owned()],
            SortMode::Discovered,
            Vec::new(),
        );
        state.selected_files = Some(files.iter().cloned().collect());

        let entries = scan_state_entries(&state).unwrap();

        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.path.clone())
                .collect::<Vec<_>>(),
            vec![
                second.canonicalize().unwrap(),
                first.canonicalize().unwrap()
            ]
        );
    }

    #[test]
    fn rescan_keeps_decodes_of_unchanged_files_and_clears_pending_deletions() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let unchanged = root.join("unchanged.jpg");
        let changed = root.join("changed.jpg");
        touch(&unchanged);
        touch(&changed);
        let entries = scan_directory(ScanOptions {
            root: root.clone(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        })
        .unwrap();
        let mut state = AppState::new(
            root.clone(),
            false,
            false,
            MediaMode::Image,
            vec!["jpg".to_owned()],
            SortMode::Discovered,
            entries,
        );
        state.delete_queue.insert(unchanged.clone());
        state.delete_queue.insert(changed.clone());
        let mut app = GuiApp::new(state, None, true, false, root.clone());
        let ctx = egui::Context::default();
        let texture = ctx.load_texture(
            "thumb",
            egui::ColorImage::new([1, 1], egui::Color32::WHITE),
            egui::TextureOptions::default(),
        );
        for entry in &app.state.entries {
            app.thumbs.put(
                TexKey::for_entry(entry, Variant::Thumb, 0),
                cached(texture.clone(), (1, 1)),
            );
        }
        fs::write(&changed, b"replacement content").unwrap();

        app.rescan();
        finish_reads(&mut app);

        assert!(app.state.delete_queue.is_empty());
        assert!(app.status.contains("cleared 2 queued deletion"));
        let entry = |path: &Path| {
            app.state
                .entries
                .iter()
                .find(|entry| entry.path == path)
                .unwrap()
                .clone()
        };
        let changed_entry = entry(&changed);
        assert_eq!(changed_entry.file_len, b"replacement content".len() as u64);
        assert!(
            app.thumbs.contains(&TexKey::for_entry(
                &entry(&unchanged),
                Variant::Thumb,
                app.decode_generation
            )),
            "an unchanged file keeps its thumbnail across a rescan"
        );
        assert!(
            !app.thumbs.contains(&TexKey::for_entry(
                &changed_entry,
                Variant::Thumb,
                app.decode_generation
            )),
            "a changed file needs a new thumbnail"
        );
    }

    #[test]
    fn live_reconciliation_preserves_unchanged_queue_and_unqueues_invalidated_files() {
        let temp = tempdir().unwrap();
        let unchanged = temp.path().join("unchanged.jpg");
        let modified = temp.path().join("modified.jpg");
        let removed = temp.path().join("removed.jpg");
        let added = temp.path().join("added.jpg");
        touch(&unchanged);
        touch(&modified);
        touch(&removed);
        let entries = scan_directory(ScanOptions {
            root: temp.path().canonicalize().unwrap(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        })
        .unwrap();
        let mut state = AppState::new(
            temp.path().canonicalize().unwrap(),
            false,
            false,
            MediaMode::Image,
            vec!["jpg".to_owned()],
            SortMode::Discovered,
            entries,
        );
        for entry in &state.entries {
            state.delete_queue.insert(entry.path.clone());
        }
        let unchanged = unchanged.canonicalize().unwrap();
        let modified = modified.canonicalize().unwrap();
        let removed = removed.canonicalize().unwrap();
        let mut app = GuiApp::new(state, None, true, false, temp.path().to_path_buf());

        fs::write(&modified, b"replacement content with a different length").unwrap();
        fs::remove_file(&removed).unwrap();
        touch(&added);
        let added = added.canonicalize().unwrap();
        app.reconcile_live_media();

        assert_eq!(app.state.delete_queue.len(), 1);
        assert!(app.state.delete_queue.contains(&unchanged));
        assert!(!app.state.delete_queue.contains(&modified));
        assert!(!app.state.delete_queue.contains(&removed));
        assert!(app.state.entries.iter().any(|entry| entry.path == added));
        assert!(app.deferred_preview_prefetch.contains(&added));
        assert!(app.status.contains("live update: +1 -1 ~1"));
        assert!(app.status.contains("unqueued 2 changed deletion"));
    }

    #[test]
    fn decode_key_changes_when_scanned_file_identity_changes() {
        let mut entry = media_entry(
            PathBuf::from("/tmp/media/image.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let before = TexKey::for_entry(&entry, Variant::Fit, 0);
        entry.file_len = 42;
        let after = TexKey::for_entry(&entry, Variant::Fit, 0);

        assert_ne!(before, after);
    }

    fn file_change(path: &str) -> ChangedPath {
        ChangedPath {
            path: PathBuf::from(path),
            is_dir: false,
        }
    }

    fn folder_change(path: &str) -> ChangedPath {
        ChangedPath {
            path: PathBuf::from(path),
            is_dir: true,
        }
    }

    #[test]
    fn live_event_scope_respects_recursive_and_selected_file_modes() {
        let directory = PathBuf::from("/tmp/media");
        let mut state = AppState::new(
            directory.clone(),
            false,
            false,
            MediaMode::Both,
            vec!["jpg".to_owned()],
            SortMode::Discovered,
            Vec::new(),
        );
        let known = HashSet::new();
        let affects =
            |path: &ChangedPath, state: &AppState| path_affects_media_state(path, state, &known);
        assert!(affects(&file_change("/tmp/media/image.jpg"), &state));
        assert!(affects(&file_change("/tmp/media/IMAGE.JPG"), &state));
        assert!(!affects(
            &file_change("/tmp/media/nested/image.jpg"),
            &state
        ));
        assert!(
            !affects(&folder_change("/tmp/media/nested"), &state),
            "a flat view ignores subfolders"
        );
        assert!(affects(&folder_change("/tmp/media"), &state));

        state.recursive = true;
        assert!(affects(&file_change("/tmp/media/nested/image.jpg"), &state));

        state.selected_files = Some(IndexSet::from([directory.join("chosen.jpg")]));
        assert!(affects(&file_change("/tmp/media/chosen.jpg"), &state));
        assert!(!affects(&file_change("/tmp/media/unrelated.jpg"), &state));
    }

    #[test]
    fn live_events_that_cannot_change_the_media_list_are_ignored() {
        let mut state = AppState::new(
            PathBuf::from("/tmp/media"),
            true,
            false,
            MediaMode::Both,
            vec!["jpg".to_owned()],
            SortMode::NameAsc,
            Vec::new(),
        );
        let known = HashSet::from([PathBuf::from("/tmp/media/removed-folder")]);
        let affects =
            |path: &ChangedPath, state: &AppState| path_affects_media_state(path, state, &known);

        assert!(!affects(&file_change("/tmp/media/notes.txt"), &state));
        assert!(!affects(
            &file_change("/tmp/media/nested/build.log"),
            &state
        ));
        assert!(!affects(
            &file_change("/tmp/media/.cache/thumb.jpg"),
            &state
        ));
        assert!(!affects(
            &file_change("/tmp/media/nested/.git/index"),
            &state
        ));
        assert!(!affects(&folder_change("/tmp/media/.hidden"), &state));
        assert!(!affects(&file_change("/tmp/elsewhere/a.jpg"), &state));
        // Folder changes always count: a folder brings or takes its media.
        assert!(affects(&folder_change("/tmp/media/new-folder"), &state));
        assert!(
            affects(&file_change("/tmp/media/removed-folder"), &state),
            "a removed folder is recognised from the scan, since it can no longer be stat'ed"
        );
        assert!(affects(&file_change("/tmp/media/nested/a.jpg"), &state));

        state.include_hidden = true;
        assert!(affects(&file_change("/tmp/media/.cache/thumb.jpg"), &state));
        // A hidden root is still the view itself.
        state.directory = PathBuf::from("/tmp/.media");
        assert!(affects(&file_change("/tmp/.media/a.jpg"), &state));
        state.include_hidden = false;
        assert!(affects(&file_change("/tmp/.media/a.jpg"), &state));
    }

    fn watcher_test_app(ctx: &egui::Context, root: &Path) -> GuiApp {
        let mut app = app_for_browser_tests(root);
        app.attach_watcher(ctx);
        app.rescan();
        finish_reads(&mut app);
        run_frame(&mut app, ctx, Vec::new());
        app.watcher.as_ref().unwrap().wait_until_registered();
        app
    }

    #[test]
    fn watch_registration_never_blocks_a_frame() {
        let temp = tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        fs::create_dir_all(root.join("nested").join("deeper")).unwrap();
        touch(&root.join("nested").join("a.jpg"));
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, &root);
        let (started, release) = app.watcher.as_ref().unwrap().block_next_registration();

        // r: recursive, which loads the tree and then watches its folders.
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::R)]);
        finish_reads(&mut app);
        run_frame(&mut app, &ctx, Vec::new());
        started
            .recv_timeout(Duration::from_secs(5))
            .expect("registration of the recursive tree started");
        // The registrar is now stalled inside that registration.
        for _ in 0..5 {
            let start = Instant::now();
            run_frame(&mut app, &ctx, vec![key_press(egui::Key::Questionmark)]);
            assert!(
                start.elapsed() < Duration::from_millis(500),
                "a frame waited for watch registration"
            );
        }
        assert_eq!(app.state.entries.len(), 1);

        release.send(()).unwrap();
        let status = app.watcher.as_ref().unwrap().wait_until_registered();
        assert_eq!(status.error, None);
    }

    #[test]
    fn recursive_view_watches_exactly_the_folders_it_scanned() {
        let temp = tempdir().unwrap();
        let root = temp.path().join("root");
        for folder in ["a/b", ".hidden/inner", "c"] {
            fs::create_dir_all(root.join(folder)).unwrap();
        }
        #[cfg(unix)]
        {
            let outside = temp.path().join("outside");
            fs::create_dir_all(outside.join("deep")).unwrap();
            std::os::unix::fs::symlink(&outside, root.join("linked")).unwrap();
        }
        let root = root.canonicalize().unwrap();
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, &root);

        app.set_recursive(true);
        app.rescan();
        finish_reads(&mut app);
        run_frame(&mut app, &ctx, Vec::new());
        let watcher = app.watcher.as_ref().unwrap();
        watcher.wait_until_registered();

        let watched = watcher.watched_paths();
        let expected = if PER_FOLDER_WATCHES {
            ["", "a", "a/b", "c"]
                .into_iter()
                .map(|folder| WatchPath::new(root.join(folder), false))
                .map(|watch| WatchPath::new(watch.path.components().collect(), false))
                .collect::<HashSet<_>>()
        } else {
            HashSet::from([WatchPath::new(root.clone(), true)])
        };
        assert_eq!(watched, expected);
    }

    #[test]
    fn an_unchanged_watch_set_is_not_sent_again() {
        let temp = tempdir().unwrap();
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, temp.path());
        let requests = app.watcher.as_ref().unwrap().request_count();

        for _ in 0..10 {
            run_frame(&mut app, &ctx, Vec::new());
        }

        assert_eq!(app.watcher.as_ref().unwrap().request_count(), requests);
    }

    #[test]
    fn registration_failures_and_polling_reach_the_status_bar_once() {
        let temp = tempdir().unwrap();
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, temp.path());
        let requests = app.watcher.as_ref().unwrap().request_count();

        app.watcher.as_ref().unwrap().inject_status(WatchStatus {
            polling: true,
            error: Some("failed to watch /x: limit reached".to_owned()),
            ..WatchStatus::default()
        });
        run_frame(&mut app, &ctx, Vec::new());
        assert_eq!(
            app.status,
            "live watch update failed: failed to watch /x: limit reached"
        );
        app.status = "something else".to_owned();
        for _ in 0..5 {
            run_frame(&mut app, &ctx, Vec::new());
        }
        assert_eq!(app.status, "something else", "reported once per change");
        assert_eq!(
            app.watcher.as_ref().unwrap().request_count(),
            requests,
            "a failed set is not retried every frame"
        );

        app.watcher.as_ref().unwrap().inject_status(WatchStatus {
            polling: true,
            ..WatchStatus::default()
        });
        run_frame(&mut app, &ctx, Vec::new());
        assert_eq!(app.watcher_error, None);
        assert!(app.last_watch_status.polling);
    }

    #[test]
    fn switching_to_polling_is_reported() {
        let temp = tempdir().unwrap();
        let ctx = egui::Context::default();
        let mut app = watcher_test_app(&ctx, temp.path());
        app.last_watch_status.polling = false;

        app.watcher.as_ref().unwrap().inject_status(WatchStatus {
            polling: true,
            ..WatchStatus::default()
        });
        run_frame(&mut app, &ctx, Vec::new());

        assert_eq!(app.status, "live watching via polling fallback");
    }

    #[test]
    fn toggling_recursion_switches_the_default_sort_but_keeps_an_explicit_one() {
        let temp = tempdir().unwrap();
        let mut app = app_for_browser_tests(temp.path());
        app.set_recursive(true);
        assert_eq!(app.state.sort_mode, SortMode::NameAsc);
        app.set_recursive(false);
        assert_eq!(app.state.sort_mode, SortMode::Discovered);

        app.resort(SortMode::Newest);
        finish_reads(&mut app);
        app.set_recursive(true);
        assert_eq!(app.state.sort_mode, SortMode::Newest);
    }

    #[test]
    fn stale_background_refresh_result_is_ignored() {
        let original = media_entry(
            PathBuf::from("/tmp/media/original.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let replacement = media_entry(
            PathBuf::from("/tmp/media/replacement.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let state = app_state(vec![original.clone()], 0);
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        app.media_refresh_generation = 2;
        let scope = app.media_refresh_scope();

        app.handle_refresh_result(RefreshResult::Media {
            generation: 1,
            scope: scope.clone(),
            sort_mode: SortMode::Discovered,
            result: Ok(prepare_media_refresh(
                vec![original.clone()],
                vec![replacement.clone()],
                SortMode::Discovered,
                None,
            )),
        });
        assert_eq!(app.state.entries[0].path, original.path);

        app.handle_refresh_result(RefreshResult::Media {
            generation: 2,
            scope,
            sort_mode: SortMode::Discovered,
            result: Ok(prepare_media_refresh(
                vec![original.clone()],
                vec![replacement.clone()],
                SortMode::Discovered,
                None,
            )),
        });
        assert_eq!(app.state.entries[0].path, replacement.path);
    }

    #[test]
    fn background_refresh_with_stale_sort_is_ignored_and_rescheduled() {
        let original = media_entry(
            PathBuf::from("/tmp/media/original.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let replacement = media_entry(
            PathBuf::from("/tmp/media/replacement.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let mut state = app_state(vec![original.clone()], 0);
        state.sort_mode = SortMode::NameAsc;
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        app.media_refresh_generation = 2;
        let scope = app.media_refresh_scope();

        app.handle_refresh_result(RefreshResult::Media {
            generation: 2,
            scope,
            sort_mode: SortMode::Discovered,
            result: Ok(prepare_media_refresh(
                vec![original.clone()],
                vec![replacement],
                SortMode::Discovered,
                None,
            )),
        });

        assert_eq!(app.state.entries[0].path, original.path);
        assert_eq!(app.media_refresh_generation, 3);
    }

    #[test]
    fn paused_video_suspends_preview_work_but_applies_live_refresh() {
        let video_path = PathBuf::from("/tmp/media/current.mp4");
        let current = media_entry(video_path.clone(), MediaKind::Video(VideoKind::Mp4), 0);
        let added = media_entry(
            PathBuf::from("/tmp/media/added.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            1,
        );
        let state = app_state(vec![current.clone()], 0);
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        app.state.mode = ViewMode::Preview;
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(video_path, true),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        app.sync_work_suspension_state();
        assert!(app.preview_work_suspended.load(Ordering::Relaxed));
        assert!(app.live_refresh_repaint_enabled.load(Ordering::Relaxed));
        app.media_refresh_generation = 1;
        let scope = app.media_refresh_scope();

        app.handle_refresh_result(RefreshResult::Media {
            generation: 1,
            scope,
            sort_mode: SortMode::Discovered,
            result: Ok(prepare_media_refresh(
                vec![current.clone()],
                vec![current, added],
                SortMode::Discovered,
                None,
            )),
        });

        assert_eq!(app.state.entries.len(), 2);
        assert!(!app.deferred_live_refresh_pending);
        assert!(app.preview_work_suspended.load(Ordering::Relaxed));
    }

    #[test]
    fn boundary_navigation_waits_for_a_newer_live_entry() {
        let current_path = PathBuf::from("/tmp/media/current.mp4");
        let older_path = PathBuf::from("/tmp/media/older.mp4");
        let newer_path = PathBuf::from("/tmp/media/newer.mp4");
        let mut current = media_entry(current_path.clone(), MediaKind::Video(VideoKind::Mp4), 1);
        let older = media_entry(older_path, MediaKind::Video(VideoKind::Mp4), 0);
        current.modified = Some(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(2));
        let mut state = app_state(vec![current.clone(), older.clone()], 0);
        state.sort_mode = SortMode::Newest;
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(current_path, true),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        app.sync_work_suspension_state();
        app.media_refresh_generation = 1;
        app.media_refresh_inflight = true;

        app.move_by(-1);
        assert_eq!(app.state.current_path().as_ref(), Some(&current.path));

        let mut newer = media_entry(newer_path.clone(), MediaKind::Video(VideoKind::Mp4), 0);
        newer.modified = Some(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(3));
        let scope = app.media_refresh_scope();
        app.handle_refresh_result(RefreshResult::Media {
            generation: 1,
            scope,
            sort_mode: SortMode::Newest,
            result: Ok(prepare_media_refresh(
                vec![current.clone(), older.clone()],
                vec![current, older, newer],
                SortMode::Newest,
                None,
            )),
        });

        assert_eq!(app.state.current_path().as_ref(), Some(&newer_path));
        assert!(app.active_video.is_none());
    }

    #[test]
    fn focus_gain_allows_live_refresh_while_focus_paused_video_stays_paused() {
        let video_path = PathBuf::from("/tmp/media/current.mp4");
        let current = media_entry(video_path.clone(), MediaKind::Video(VideoKind::Mp4), 0);
        let state = app_state(vec![current], 0);
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        app.active_video = Some(ActiveVideo {
            handle: video::PlaybackHandle::test_handle(video_path, false),
            texture: None,
            position: Duration::ZERO,
            duration: None,
            ended: false,
        });
        app.media_refresh_inflight = true;

        app.handle_focus_change(false);

        assert!(app.preview_work_suspended.load(Ordering::Relaxed));
        assert!(!app.live_refresh_repaint_enabled.load(Ordering::Relaxed));
        assert!(!app.media_refresh_inflight);
        assert!(app.deferred_live_refresh_pending);

        app.handle_focus_change(true);
        app.flush_deferred_live_refresh();

        assert!(app.preview_work_suspended.load(Ordering::Relaxed));
        assert!(!app.live_refresh_suspended.load(Ordering::Relaxed));
        assert!(app.live_refresh_repaint_enabled.load(Ordering::Relaxed));
        assert!(!app.deferred_live_refresh_pending);
        assert_eq!(app.media_refresh_generation, 1);
        assert!(app.active_video.as_ref().unwrap().handle.is_paused());
    }

    #[test]
    fn initial_video_autoplay_only_for_matching_direct_video_file() {
        let image_path = PathBuf::from("/tmp/media/image.jpg");
        let video_path = PathBuf::from("/tmp/media/video.mp4");
        let image = media_entry(image_path.clone(), MediaKind::Image(ImageKind::Jpeg), 0);
        let video = media_entry(video_path.clone(), MediaKind::Video(VideoKind::Mp4), 1);

        let mut state = app_state(vec![image.clone(), video.clone()], 1);
        assert!(should_autoplay_initial_video(&state, Some(&video_path)));

        assert!(!should_autoplay_initial_video(&state, None));

        state = app_state(vec![image.clone()], 0);
        assert!(!should_autoplay_initial_video(&state, Some(&image_path)));

        state = app_state(vec![image, video], 0);
        assert!(!should_autoplay_initial_video(&state, Some(&video_path)));

        state = app_state(Vec::new(), 0);
        assert!(!should_autoplay_initial_video(&state, Some(&video_path)));
    }

    #[test]
    fn direct_video_autoplay_waits_for_a_focused_frame() {
        let video_path = PathBuf::from("/tmp/media/video.mp4");
        let state = app_state(
            vec![media_entry(
                video_path.clone(),
                MediaKind::Video(VideoKind::Mp4),
                0,
            )],
            0,
        );
        let mut pending = Some(video_path.clone());

        assert_eq!(
            take_pending_initial_video_autoplay(false, &mut pending, &state),
            None
        );
        assert_eq!(pending.as_ref(), Some(&video_path));
        assert_eq!(
            take_pending_initial_video_autoplay(true, &mut pending, &state),
            Some(video_path)
        );
        assert!(pending.is_none());
    }

    #[test]
    fn selection_autoplay_stays_armed_across_images_until_pause() {
        let image = media_entry(
            PathBuf::from("/tmp/media/image.jpg"),
            MediaKind::Image(ImageKind::Jpeg),
            0,
        );
        let video = media_entry(
            PathBuf::from("/tmp/media/video.mp4"),
            MediaKind::Video(VideoKind::Mp4),
            1,
        );

        assert!(selection_autoplay_after_playback_start());
        assert!(!should_autoplay_selected_video(true, Some(&image)));
        assert!(should_autoplay_selected_video(true, Some(&video)));
        assert!(!selection_autoplay_after_pause_state(true));
        assert!(selection_autoplay_after_pause_state(false));
    }

    #[test]
    fn video_seek_target_moves_by_ten_percent_and_clamps() {
        let duration = Duration::from_secs(100);

        assert_eq!(
            video_seek_target(
                Duration::from_secs(50),
                Some(duration),
                VideoSeekDirection::Backward
            ),
            Some(Duration::from_secs(40))
        );
        assert_eq!(
            video_seek_target(
                Duration::from_secs(50),
                Some(duration),
                VideoSeekDirection::Forward
            ),
            Some(Duration::from_secs(60))
        );
        assert_eq!(
            video_seek_target(
                Duration::from_secs(5),
                Some(duration),
                VideoSeekDirection::Backward
            ),
            Some(Duration::ZERO)
        );
        assert_eq!(
            video_seek_target(
                Duration::from_secs(95),
                Some(duration),
                VideoSeekDirection::Forward
            ),
            Some(duration)
        );
    }

    #[test]
    fn video_seek_target_requires_known_nonzero_duration() {
        assert_eq!(
            video_seek_target(Duration::from_secs(5), None, VideoSeekDirection::Forward),
            None
        );
        assert_eq!(
            video_seek_target(
                Duration::from_secs(5),
                Some(Duration::ZERO),
                VideoSeekDirection::Backward
            ),
            None
        );
    }

    #[test]
    fn video_seek_preserves_playing_session_but_not_paused_session() {
        assert!(selection_autoplay_after_seek(false));
        assert!(!selection_autoplay_after_seek(true));
    }

    #[test]
    fn contextual_u_rewinds_active_video_otherwise_unqueues() {
        assert_eq!(contextual_u_key_action(true), UKeyAction::SeekBackward);
        assert_eq!(contextual_u_key_action(false), UKeyAction::Unqueue);
    }

    #[test]
    fn video_progress_fraction_clamps_and_requires_duration() {
        let duration = Duration::from_secs(100);

        assert_eq!(
            video_progress(Duration::from_secs(25), Some(duration)),
            Some(VideoProgress {
                position: Duration::from_secs(25),
                duration,
                fraction: 0.25,
            })
        );
        assert_eq!(
            video_progress(Duration::from_secs(125), Some(duration)),
            Some(VideoProgress {
                position: duration,
                duration,
                fraction: 1.0,
            })
        );
        assert_eq!(video_progress(Duration::from_secs(1), None), None);
        assert_eq!(
            video_progress(Duration::from_secs(1), Some(Duration::ZERO)),
            None
        );
    }

    #[test]
    fn progress_overlay_trigger_extends_deadline_for_manual_or_seek_reveal() {
        let first = video_progress_overlay_deadline_for_trigger(10.0, true);
        let second = video_progress_overlay_deadline_for_trigger(11.5, true);

        assert_eq!(first, Some(12.0));
        assert_eq!(second, Some(13.5));
        assert!(second > first);
        assert_eq!(
            video_progress_overlay_deadline_for_trigger(10.0, false),
            None
        );
    }

    #[test]
    fn progress_overlay_visibility_uses_deadline() {
        assert!(video_progress_overlay_target_visible(11.99, 12.0));
        assert!(!video_progress_overlay_target_visible(12.0, 12.0));
        assert!(!video_progress_overlay_target_visible(12.01, 12.0));
    }

    #[test]
    fn video_timestamp_formats_minutes_and_hours() {
        assert_eq!(format_video_timestamp(Duration::from_secs(65)), "1:05");
        assert_eq!(format_video_timestamp(Duration::from_secs(3661)), "1:01:01");
    }

    #[test]
    fn auto_next_finds_next_video_without_wrapping() {
        let entries = vec![
            media_entry(
                PathBuf::from("/tmp/media/first.mp4"),
                MediaKind::Video(VideoKind::Mp4),
                0,
            ),
            media_entry(
                PathBuf::from("/tmp/media/image.jpg"),
                MediaKind::Image(ImageKind::Jpeg),
                1,
            ),
            media_entry(
                PathBuf::from("/tmp/media/second.mov"),
                MediaKind::Video(VideoKind::Mov),
                2,
            ),
        ];

        assert_eq!(next_video_index_after(&entries, 0), Some(2));
        assert_eq!(next_video_index_after(&entries, 1), Some(2));
        assert_eq!(next_video_index_after(&entries, 2), None);
        assert_eq!(next_video_index_after(&entries, usize::MAX), None);
    }

    #[test]
    fn repeat_takes_precedence_over_auto_next_and_never_retries_failures() {
        assert_eq!(
            playback_end_action(true, false, true, true),
            PlaybackEndAction::RepeatCurrent
        );
        assert_eq!(
            playback_end_action(true, false, false, true),
            PlaybackEndAction::Advance
        );
        assert_eq!(
            playback_end_action(true, true, true, true),
            PlaybackEndAction::None
        );
        assert_eq!(
            playback_end_action(false, false, true, true),
            PlaybackEndAction::None
        );
    }

    #[test]
    fn shift_a_toggles_video_repeat_and_selection_keeps_it_sticky() {
        let entries = vec![
            media_entry(
                PathBuf::from("/tmp/media/first.mp4"),
                MediaKind::Video(VideoKind::Mp4),
                0,
            ),
            media_entry(
                PathBuf::from("/tmp/media/second.mp4"),
                MediaKind::Video(VideoKind::Mp4),
                1,
            ),
        ];
        let state = app_state(entries, 0);
        let mut app = GuiApp::new(state, None, true, false, PathBuf::from("/tmp/media"));
        let ctx = egui::Context::default();

        run_frame_shifted(&mut app, &ctx, egui::Key::A);
        assert!(app.repeat_video);
        assert!(!app.auto_next, "shift+A must not also toggle auto-next");

        app.set_current_index(1);
        assert!(app.repeat_video);

        run_frame_shifted(&mut app, &ctx, egui::Key::A);
        assert!(!app.repeat_video);

        run_frame(&mut app, &ctx, vec![key_press(egui::Key::A)]);
        assert!(app.auto_next);
        assert!(!app.repeat_video, "a must not also toggle repeat");
    }

    fn folder_app(folder: &Path) -> (GuiApp, egui::Context) {
        let mut app = launch(&[folder.as_os_str()]).unwrap();
        app.start_launch_load();
        finish_reads(&mut app);
        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, Vec::new());
        (app, ctx)
    }

    /// Run frames until `done` holds, failing after a few seconds.
    fn run_frames_until(
        app: &mut GuiApp,
        ctx: &egui::Context,
        what: &str,
        mut done: impl FnMut(&GuiApp) -> bool,
    ) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !done(app) {
            assert!(
                std::time::Instant::now() < deadline,
                "{what}; status: {}",
                app.status
            );
            run_frame(app, ctx, Vec::new());
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn y_copies_the_selected_path_and_shows_the_yank() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        touch(&folder.join("a.jpg"));
        let (mut app, ctx) = folder_app(&folder);

        let output = ctx.run(
            egui::RawInput {
                events: vec![key_press(egui::Key::Y)],
                ..Default::default()
            },
            |ctx| app.update_impl(ctx),
        );

        let path = folder.join("a.jpg");
        assert!(
            output
                .platform_output
                .commands
                .contains(&egui::OutputCommand::CopyText(path.display().to_string())),
            "y should copy the path: {:?}",
            output.platform_output.commands
        );
        let yank = app.yank.as_ref().expect("y yanks the file");
        assert_eq!(yank.path, path);
        assert_eq!(yank.content, YankContent::Path);
        assert_eq!(yank.status_label(), "yank: a.jpg (path)");
        assert!(!app.state.show_help_overlay);
    }

    #[test]
    fn y_in_the_browser_yanks_the_selected_folder() {
        let temp = tempdir().unwrap();
        // The browser lists the folder's parent and selects the folder there, so
        // both are the test's own: the temporary directory's name is hidden.
        let folder = temp.path().canonicalize().unwrap().join("media");
        fs::create_dir_all(folder.join("sub")).unwrap();
        touch(&folder.join("a.jpg"));
        let (mut app, ctx) = folder_app(&folder);
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::E)]);
        finish_reads(&mut app);
        run_frame(&mut app, &ctx, Vec::new());
        assert!(app.browser_is_focused());
        let selected = app.browser_selected_entry_cloned().unwrap();
        assert_eq!(selected.path, folder);

        run_frame(&mut app, &ctx, vec![key_press(egui::Key::Y)]);

        assert_eq!(
            app.yank.as_ref().map(|yank| &yank.path),
            Some(&selected.path)
        );
    }

    #[test]
    fn shift_y_copies_the_image_and_p_pastes_a_numbered_copy() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        image::RgbaImage::from_pixel(40, 30, image::Rgba([9, 8, 7, 255]))
            .save(folder.join("shot.png"))
            .unwrap();
        let (mut app, ctx) = folder_app(&folder);
        let (written_tx, written) = flume::unbounded();
        let (finish, may_finish) = flume::bounded(1);
        app.image_clipboard = Some(ImageClipboard::new(
            Box::new(move |image| {
                // The copy could otherwise be done before the frame that starts it.
                may_finish.recv().unwrap();
                written_tx.send(image.dimensions()).unwrap();
                Ok(())
            }),
            || {},
        ));

        run_frame_shifted(&mut app, &ctx, egui::Key::Y);
        assert!(matches!(
            app.yank.as_ref().map(|yank| yank.content),
            Some(YankContent::ImageCopying { .. })
        ));
        finish.send(()).unwrap();
        run_frames_until(&mut app, &ctx, "image was not copied", |app| {
            app.yank
                .as_ref()
                .is_some_and(|yank| yank.content == YankContent::Image)
        });
        assert_eq!(written.try_recv(), Ok((40, 30)));
        assert_eq!(app.status, "yanked image: shot.png (40×30)");
        assert_eq!(
            app.yank.as_ref().unwrap().status_label(),
            "yank: shot.png (image)"
        );

        for expected in ["shot-copy.png", "shot-copy2.png"] {
            run_frame(&mut app, &ctx, vec![key_press(egui::Key::P)]);
            run_frames_until(&mut app, &ctx, "paste did not finish", |app| {
                app.status == format!("pasted {expected}")
            });
            assert_eq!(
                fs::read(folder.join(expected)).unwrap(),
                fs::read(folder.join("shot.png")).unwrap()
            );
        }
        assert!(
            app.yank.is_some(),
            "pasting keeps the yank for another paste"
        );
        assert!(!app.repeat_video, "p no longer toggles video repeat");
    }

    #[test]
    fn a_failed_image_copy_keeps_the_file_pasteable() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        touch(&folder.join("broken.png"));
        let (mut app, ctx) = folder_app(&folder);
        app.image_clipboard = Some(ImageClipboard::new(
            Box::new(|_| panic!("an undecodable image is never written")),
            || {},
        ));

        run_frame_shifted(&mut app, &ctx, egui::Key::Y);
        run_frames_until(&mut app, &ctx, "copy did not fail", |app| {
            app.yank
                .as_ref()
                .is_some_and(|yank| yank.content == YankContent::ImageFailed)
        });
        assert!(
            app.status.starts_with("copy image failed:"),
            "{}",
            app.status
        );

        run_frame(&mut app, &ctx, vec![key_press(egui::Key::P)]);
        run_frames_until(&mut app, &ctx, "paste did not finish", |app| {
            app.status == "pasted broken-copy.png"
        });
    }

    #[test]
    fn shift_y_on_a_video_leaves_the_yank_alone() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        touch(&folder.join("clip.mp4"));
        let (mut app, ctx) = folder_app(&folder);

        run_frame_shifted(&mut app, &ctx, egui::Key::Y);

        assert!(app.yank.is_none());
        assert_eq!(
            app.status,
            "can't copy the content of a video; y yanks its path"
        );
        assert!(app.image_clipboard.is_none(), "no clipboard is opened");
    }

    #[test]
    fn p_without_a_yank_says_so() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        touch(&folder.join("a.jpg"));
        let (mut app, ctx) = folder_app(&folder);

        run_frame(&mut app, &ctx, vec![key_press(egui::Key::P)]);

        assert_eq!(app.status, "nothing yanked: y or Y yanks the selected file");
        assert!(app.paster.is_none());
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
    }

    #[test]
    fn p_pastes_next_to_the_selected_file_in_a_recursive_view() {
        let temp = tempdir().unwrap();
        let folder = temp.path().canonicalize().unwrap();
        let sub = folder.join("sub");
        fs::create_dir(&sub).unwrap();
        touch(&folder.join("a.jpg"));
        touch(&sub.join("b.jpg"));
        let mut app = launch(&[std::ffi::OsStr::new("--recursive"), folder.as_os_str()]).unwrap();
        app.start_launch_load();
        finish_reads(&mut app);
        let ctx = egui::Context::default();
        run_frame(&mut app, &ctx, Vec::new());
        let a = app
            .state
            .entries
            .iter()
            .position(|entry| entry.path == folder.join("a.jpg"))
            .unwrap();
        let b = app
            .state
            .entries
            .iter()
            .position(|entry| entry.path == sub.join("b.jpg"))
            .unwrap();

        app.set_current_index(a);
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::Y)]);
        app.set_current_index(b);
        run_frame(&mut app, &ctx, vec![key_press(egui::Key::P)]);
        run_frames_until(&mut app, &ctx, "paste did not finish", |app| {
            app.status.starts_with("pasted a.jpg into ")
        });

        assert!(sub.join("a.jpg").is_file());
        assert!(!folder.join("a-copy.jpg").exists());
    }

    #[test]
    fn playback_errors_are_not_overwritten_by_the_ended_status() {
        assert_eq!(
            playback_terminal_status(true, Some("corrupt stream")),
            Some("video failed: corrupt stream".to_owned())
        );
        assert_eq!(
            playback_terminal_status(true, None),
            Some("video ended".to_owned())
        );
    }

    #[test]
    fn focus_loss_pauses_video_and_clears_selection_autoplay() {
        assert_eq!(
            focus_playback_effect(true, false, true, true),
            FocusPlaybackEffect {
                pause_video: true,
                selection_autoplay_armed: false,
            }
        );
    }

    #[test]
    fn focus_gain_does_not_auto_resume() {
        assert_eq!(
            focus_playback_effect(false, true, false, false),
            FocusPlaybackEffect {
                pause_video: false,
                selection_autoplay_armed: false,
            }
        );
    }

    #[test]
    fn unchanged_focus_state_preserves_playback_state() {
        assert_eq!(
            focus_playback_effect(true, true, true, true),
            FocusPlaybackEffect {
                pause_video: false,
                selection_autoplay_armed: true,
            }
        );
        assert_eq!(
            focus_playback_effect(false, false, false, false),
            FocusPlaybackEffect {
                pause_video: false,
                selection_autoplay_armed: false,
            }
        );
    }

    fn touch(path: &Path) {
        fs::write(path, b"not actually decoded").unwrap();
    }

    fn app_state(entries: Vec<MediaEntry>, current_index: usize) -> AppState {
        let mut state = AppState::new(
            PathBuf::from("/tmp/media"),
            false,
            false,
            MediaMode::Both,
            vec!["jpg".to_owned(), "mp4".to_owned()],
            SortMode::Discovered,
            entries,
        );
        state.current_index = current_index;
        state
    }

    fn app_for_browser_tests(directory: &Path) -> GuiApp {
        let state = AppState::new(
            directory.canonicalize().unwrap(),
            false,
            false,
            MediaMode::Image,
            vec!["jpg".to_owned()],
            SortMode::Discovered,
            Vec::new(),
        );
        GuiApp::new(state, None, true, false, directory.to_path_buf())
    }

    fn media_entry(path: PathBuf, media_kind: MediaKind, discovered_order: usize) -> MediaEntry {
        let file_name = path
            .file_name()
            .map(|value| value.to_os_string())
            .unwrap_or_else(|| OsString::from("media"));
        let display_name = file_name.to_string_lossy().into_owned();
        let extension = path
            .extension()
            .map(|value| value.to_string_lossy().into_owned());

        MediaEntry {
            path,
            file_name,
            display_name,
            extension,
            file_len: 0,
            created: None,
            modified: None,
            discovered_order,
            dimensions: None,
            media_kind,
            exif_date: None,
            exif_orientation: None,
            dimensions_attempted: false,
            exif_attempted: false,
        }
    }
}
