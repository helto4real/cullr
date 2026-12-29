# Cullr architecture and maintenance plan

This document describes the current application. The original terminal-based
prototype plan was superseded when Cullr moved to a native `eframe`/`egui`
frontend.

## Product contract

Cullr is a native desktop media viewer and culling tool. It opens a directory,
one media file within its parent directory, or an explicit set of files. Users
can review images and videos, queue rejects, inspect the queue, and delete only
after confirmation.

The core safety and privacy invariants are:

- Decoded previews and thumbnails stay in memory, also those kept compressed;
  they are never written to disk, in input directories or elsewhere.
- Directory scans and the browser skip symlinks.
- Direct file and multi-file launches reject symlinks before canonicalization.
- A rescan clears the delete queue once its new view starts to show, so a
  replacement file must be reviewed and queued again. Decoded media is keyed
  by path, size and modification time, so only files whose identity is
  unchanged keep their decoded textures.
- Deletion is limited to the active canonical directory or explicit selected
  file set.
- Deletion refuses symlinks, non-files, and files whose size or modification
  time changed after the scan.

## Runtime architecture

`src/main.rs`
: Parses CLI arguments, initializes tracing, and starts the GUI.

`src/cli.rs`
: Defines the `clap` contract, media filters, extensions, and initial sorting.

`src/gui.rs`
: Owns the `eframe` application, keyboard routing, browser/right-pane
  coordination, texture caches, decode workers, video event handling, and
  overlays.

`src/state.rs`
: Holds media entries, browser state, view/sort/zoom modes, selection, and the
  delete queue. Queue-view navigation operates on queued indices rather than
  the complete library.

`src/scanner.rs`
: Walks folders depth-first in name (path) order with `read_dir`, filtering by
  extension and directory-entry type before any `stat`, rejecting symlinks,
  probing ambiguous `.ts` files, and streaming entries and listed folders to a
  sink.

`src/browser.rs`
: Reads and classifies one directory for the file-browser pane, preserves
  selection, and sorts folders before files.

`src/sorter.rs` and `src/metadata.rs`
: Provide locale-aware path-order name sorting (the same order the scanner
  walks in) and EXIF/filesystem time sorting.

`src/refresh.rs`
: Runs view scans (streamed to the UI in batches), sorts, browser listings and
  live refreshes on a background worker, refines time sorts with EXIF on its
  own thread, and reads info-overlay metadata on another.

`src/watcher.rs`
: Registers filesystem watches on a dedicated thread and debounces events,
  marking folder changes so the UI can ignore irrelevant ones.

`src/decode_size.rs`
: Decides how many pixels a picture is decoded to, whether a texture has enough
  of them, and when a pane that is being resized has settled. Pure logic: sizes
  and time are passed in.

`src/decode.rs`
: Decodes images. JPEGs use libjpeg-turbo scaled decoding (1/2, 1/4 or 1/8)
  that still covers the aspect-preserving target; other formats use the `image`
  crate. `fast_image_resize` does the rest of the scaling, weighting colours by
  alpha, and EXIF orientation is applied last. Also estimates the peak memory of
  all this, which the workers reserve before they start.

`src/progressive_jpeg.rs`
: Takes the scans out of a progressive JPEG that a decode at 1/8 does not show,
  before libjpeg-turbo reads it. The pixels stay the same. At the other scales
  every scan matters. Only complete, ordinary files are shortened: Huffman
  coding, 8 bits, grey or three components. If the shortened file fails, the
  whole one is decoded.

`src/embedded_thumb.rs`
: Reads the small picture that cameras store in the EXIF data of a JPEG, from the
  header alone. Turns it upright and cuts away the black bars it may have, and
  gives nothing when its shape says that it does not show the photo as it is now.

`src/decode_media.rs`
: Decodes the picture of any file, image or video, for the screen and in the
  background.

`src/decode_budget.rs`
: Reserves memory for decodes. The foreground never waits for what the background
  holds.

`src/decode_queue.rs`
: Holds the prioritised decode jobs and their finished results between the UI
  and the decode workers. Free of egui types.

`src/thumb_store.rs`
: Keeps compressed thumbnails of the whole collection in memory, and decides which
  one to decode next in the background and which ones make room. Free of egui
  types.

`src/thumb_fill.rs` and `src/thread_priority.rs`
: Decode in the background what the store lacks, on threads that yield to every
  other program.

`src/video.rs`
: Uses linked FFmpeg libraries for thumbnails and playback, applies sample
  aspect ratio and display-matrix rotation, resamples audio for Rodio, and
  exposes bounded playback events to the GUI.
  The first frame of an H.264 or VP9 video is decoded without FFmpeg's analysis
  of the file, which decodes that frame too. That takes a header that lists its
  streams, with one video among them, and a first packet that holds the first
  frame on display. Every other file is analysed, as playback always does.

`src/rotate.rs`
: Turns decoded pictures upright, a square of pixels at a time.

`src/draw_policy.rs`
: Decides whether the GPU or the CPU should draw the window, from readings of
  the graphics card and events such as a frame that could not be shown or a
  change of focus. Pure logic: time is passed in.

`src/draw_controller.rs`
: Feeds the policy from a background thread and wakes the UI when the decision
  changes. An idle window in the background paints no frames, so nothing else
  would notice that it is time to give its VRAM back.

`src/gpu_monitor.rs`
: Finds the card that draws the window, and reads its free VRAM and load through
  NVML or sysfs. It needs no OpenGL context, so it works while the CPU draws.

`src/vram.rs` and `src/software_gl.rs`
: Limit the texture caches and uploads to the free VRAM, and run the whole
  process on Mesa's software renderer for `--render cpu`.

`src/delete.rs`
: Performs the final scope, type, size, and modification-time checks immediately
  before removal.

## Decode and cache model

Image/video thumbnail work runs on a worker pool. At most 12 workers take any
job. On a machine with more cores, the rest but one have a worker that takes
only the visible grid cells, for which the user is waiting. Every frame the UI
states all it wants decoded, most important first, and that list replaces what
is still pending. Rapid navigation therefore leaves no obsolete work behind, and
a free worker always takes the most important job: the shown preview, then its
neighbours; or the visible grid cells, then the rows around them. Both favour
the direction of movement. Decodes already running finish and are cached. A file
is never decoded twice at once, nor again while its result waits to be uploaded.
Workers stop taking jobs while as many bytes of results wait as two frames can
upload, which bounds decoded RGBA buffers, and the shown preview's result is
uploaded before others.

Losing focus or loading another view cancels the work: it starts a new epoch, and
results from an older epoch are discarded.

Preview and thumbnail texture caches are bounded by both entry count and
estimated RGBA bytes. The thumbnail budget grows when the grid on screen needs
more, so visible cells never evict each other, and rows beyond the screen are
not decoded while free VRAM is low.

A visible cell whose photo has to be decoded first shows the small picture a
camera embedded in the photo, if there is one. Reading it takes about 0.1 ms, so
these reads go before all decodes, and only for JPEGs without a thumbnail in the
store below. The picture shares the thumbnails' cache under a key of its own and
is dropped when the thumbnail arrives.

Behind the thumbnail textures is a store of compressed thumbnails in ordinary
memory: JPEGs of quality 90 with colour in full resolution, about 25 KB each, or
lossless QOI for pictures with transparency. A worker compresses each thumbnail
after it has handed the result to the UI, and looks in the store before it
decodes a file. Unpacking takes about 0.25 ms. The store has the same keys as
the textures and is limited to 1/64 of the computer's memory, between 64 and 512
MiB.

Once a scan is complete the store knows the files of the view in order. While
the UI wants nothing decoded, up to four threads decode the thumbnails it lacks,
nearest to the screen first in both directions. When it is full, thumbnails of
other views make room first, then the farthest ones, but never for one that is
farther away; so the work ends however many files there are. A file that fails,
or needs more memory than the background may use, is not tried again there.
Thumbnails of files that were deleted or changed in the view are dropped, and
those of a view the user left stay while there is room. The threads make no
textures and do not wake the UI. They take no new work while the user waits for
something, a video plays, or a scan runs. Losing focus, pausing a video and
loading another view also stop what is under way.

These threads have the lowest priority there is (`SCHED_IDLE` on Linux,
background mode on Windows), so on a busy machine one may stand still for long
at any point. Nothing in the foreground may wait for that. Such a thread
therefore takes no lock that others need: an ordinary thread beside it fetches
its work, reserves its memory and stores its result. The background's memory, at
most an eighth of the decode budget, does not count against the foreground, and
a file that is needed on screen is decoded there even if the background is busy
with it. Elsewhere, where no such priority is set, a single ordinary thread does
this work.

Fit-mode previews prefetch up to eight nearby entries, as many as the preview
cache holds beside the shown one, without wrapping around the ends of the list.
Original-pixel mode decodes only the current entry because a single source image
can already be hundreds of megabytes.

While the wanted preview variant is decoded, the best other texture of the same
file is drawn in its place. Every cached texture carries the picture's full
display size, which alone decides where it is drawn, so the picture does not
move or resize when its texture is replaced and panning carries on.

Fit-mode previews are decoded for the preview pane: to 1.5 texture pixels for
each screen pixel, measured from the picture fitted into the pane, and to at most
3840 along the longest edge. A texture has enough pixels from 1.35 per screen
pixel, or when it has all the pixels of the source. The margin lets a JPEG stay at
the size libjpeg-turbo scaled it to and hides small changes of the pane. Work is
requested after the pane has been laid out, so the first frame already asks for
the right size.

The cache holds one texture per file and variant, whatever its size. If the pane
grows, textures with too few pixels are still drawn, and are decoded again once
the pane has kept its size for 150 ms; files without a preview do not wait. A
finished decode replaces a texture only if it is larger, and a texture remembers
which size it was last decoded for, so the same decode is never repeated. If the
pane shrinks, larger textures stay.

The vendored `eframe` can hand the open window over between the GPU and the CPU
(see `vendor/README.md`). Every texture moves along, so the caches are first cut
down to what is on screen; the rest is unpacked from the store or decoded again.
The GPU's OpenGL context is closed, since NVIDIA's driver returns the VRAM only
then.

cullr leaves the GPU for two kinds of reasons. When another program or a failure
drives it out, it returns only after a calm period, which doubles if it is driven
out again soon. When its window is left in the background it leaves by choice, to
make room for programs that look at the free VRAM only once, such as LLM runtimes.
It then returns as soon as the window is used again, without a calm period and
without any effect on the next one.

Video playback uses a small bounded event channel. If rendering falls behind,
superseded frames are dropped while terminal metadata, error, and ended events
remain reliable. This keeps playback near the current timeline instead of
building a backlog. If decoding falls behind, overdue frames are dropped before
conversion, except for one about every 100 ms so the picture keeps moving, and
the decoder skips non-reference frames until playback has been on time for a
while.

Playback frames are not sized for the pane; the GPU shrinks them. Per 4K frame,
swscale converts 8-bit H.264 at full size in 2-4 ms and 10-bit HEVC in 11-12 ms.
Shrinking to 1.5 times the size shown in a window 1900 pixels wide, sharply enough
not to look worse, takes 10-12 and 11-14 ms, and saves about 1.3 ms of the 2.6 ms
upload. Shrinking to just the size shown takes 6 ms but looks soft.

## Browser state transitions

Browser listings and right-pane media scans are separate operations. A right
pane scan is built in local values and committed only after success. Failures
leave the previous state intact and show an explicit pane error. Moving between
files in an already-scanned directory uses a no-rescan fast path; an explicit
rescan bypasses it.

## Launch modes

- No path: scan the current working directory and open the grid.
- Directory: scan that directory and open the grid.
- One media file: scan its parent and open that file in preview.
- Multiple files: retain argument order, deduplicate canonical paths, and open
  only accepted media as a focused grid.
- `--view browser`: open the browser for directory or single-file launches.

A requested single file that is unsupported or excluded by `--media` or
`--file_ext` is an error; Cullr never silently substitutes another file from the
same directory.

## Validation contract

The local and CI quality gate is:

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets
cargo build --release --locked
```

Tests cover CLI resolution, scanning/filtering, MPEG-TS detection, browser
state, sorting, decode sizing/orientation, the order and limits of stored
thumbnails, queue navigation, rescan invalidation, deletion safety, FFmpeg
first-frame decoding, sample-aspect correction, and dry-run deletion.

## Release maintenance

GitHub Actions builds Linux tarball, deb, RPM, AppImage, Windows zip, and MSI
artifacts. Executable packaging tools downloaded during a release must be pinned
to immutable release tags and verified against repository-owned or
GitHub-published SHA-256 digests before execution.

When changing media or deletion behavior, add a regression test at the narrowest
module seam first, then run the complete validation contract before release.
