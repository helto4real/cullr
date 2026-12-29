# cullr

`cullr` is a fast desktop media viewer and culling tool for reviewing a folder
of images and videos, marking rejects, and deleting the queued files only after
an explicit confirmation step.

![cullr workflow infographic](docs/cullr-infographic.png)

## What It Does

- Opens a media directory in grid view, opens a specific file in preview view
  positioned inside its parent directory, or opens multiple explicit files as a
  focused review set.
- Shows a large preview view and a thumbnail grid view for fast review.
- Adds a file browser view with a folder/file list beside the preview or
  gallery pane.
- Decodes images on worker threads, for the size they are shown at, and uploads
  them as GPU textures, so the window can resize without re-decoding every
  frame.
- Uses libjpeg-turbo scaled decode for large JPEG previews, with other formats
  decoded through the Rust `image` crate, and scales both to size with SIMD.
- Uses linked FFmpeg libraries for video thumbnails and playback.
- Decodes the thumbnails of the whole view in the background while the computer
  has nothing else to do, so that scrolling through thousands of files shows
  pictures, not empty cells. Until then, a photo shows the small picture its
  camera stored in it, if there is one.
- Keeps preview and thumbnail data in memory; it never writes image cache files,
  in the input directory or anywhere else.
- Lets you queue media for deletion, inspect the queue, and confirm before
  files are removed.

## Quick Start

Run from source with Cargo:

```sh
cargo run -- /path/to/media
```

Scan subfolders too:

```sh
cargo run -- --recursive /path/to/media
```

Try the delete flow without removing files:

```sh
cargo run -- --dry-run-delete /path/to/media
```

Build a release binary:

```sh
cargo build --release
./target/release/cullr /path/to/media
```

## CLI Options

```text
Usage: cullr [OPTIONS] [PATH]...
```

| Option | Description |
| --- | --- |
| `PATH` | Media file(s) or directory to open. One file opens its folder positioned on that file; multiple files open only that explicit set. |
| `-d, --directory <DIR>` | Directory to open. |
| `--recursive` | Include media in subdirectories. Sorts by name (folder, then file name) unless `--sort` is given. |
| `--file_ext <EXTS>` | Comma-separated extensions to include, for example `jpg,png,webp`. |
| `--media <MEDIA>` | Media type to include: `both`, `image`, or `video`. Defaults to `both`. |
| `--sort <SORT>` | Initial sort: `newest`, `oldest`, `name`, or `name-desc`. Without it, a recursive view sorts by name and a flat view keeps discovery order. |
| `--view <VIEW>` | Initial view: `auto` or `browser`. Defaults to `auto`. |
| `--locale <LOCALE>` | Locale to use for name sorting, for example `sv` or `en`. |
| `--dry-run-delete` | Exercise the delete flow without deleting files. |
| `--hidden` | Include hidden files and directories. |
| `--auto-next` | Automatically advance to the next video when playback ends. |
| `--render <RENDER>` | What draws the window: `auto`, `gpu`, or `cpu`. Defaults to `auto`, which uses the GPU unless it is full, busy or unusable, or the window is left in the background. `gpu` never leaves the GPU, and `cpu` uses no VRAM (Linux only); see [Running Without the GPU](#running-without-the-gpu). |
| `--no-gpu` | Short for `--render cpu`. Cannot be combined with `--render gpu`. |

If no path or directory is supplied, `cullr` opens the current working
directory. If multiple paths are supplied, they must all be files.
Direct file symlinks are rejected before path canonicalization. A requested
single file that is unsupported or excluded by the active media/extension
filters returns an error instead of opening a different file from its folder.
With `--view browser`, a folder launch opens the browser on the parent folder
with the launched folder highlighted; a file launch highlights that file.

The window opens before anything is scanned. A requested file is shown at
once while its folder loads around it, and a folder's media appears as the
scan finds it; the status bar counts files and folders until the scan is
done.

### Running Without the GPU

Images and video are always decoded on the CPU; the GPU only draws the window
and holds its textures. When another program, such as a local LLM or image
generation, needs the graphics card, Mesa's software renderer (llvmpipe) can do
that too. `cullr` then uses next to no VRAM.

By default (`--render auto`), `cullr` watches the graphics card it draws with and
moves the open window between the two by itself, also while it is in the
background:

- It moves to the CPU when less than 384 MiB of VRAM is free, when the GPU has
  been at least 90 % busy for about 1.5 seconds, or when the GPU cannot show the
  window. It also starts there if that is how it finds the GPU.
- It returns once the window has focus and the GPU has had 1.5 GiB of VRAM free
  (or half of it, on a smaller card) and been at most 50 % busy for 10 seconds.
  If it is driven out again within a minute, it waits longer each time, up to 2
  minutes.
- It also moves to the CPU after 30 seconds without focus, so that a program
  started meanwhile, such as an LLM, finds that VRAM free. It is back on the GPU
  about half a second after the window gets focus again, unless the GPU is short
  of memory or busy by then.

The status bar shows `CPU` and the reason while the CPU draws the window. To
choose for yourself, use `--render cpu` (or `--no-gpu`) or `--render gpu`:

```sh
cullr --render cpu /path/to/media
```

- All this is Linux only so far, and Mesa's OpenGL drivers must be installed,
  also on systems that use the NVIDIA driver.
- An open window can only move on Wayland. On X11, `cullr` restarts itself with
  `--no-gpu` at launch if the GPU is full or cannot be used, and then stays on
  the CPU until it is closed.
- NVIDIA cards are read through the driver's NVML library, and AMD cards through
  sysfs. With other cards, and with less than 2 GiB of VRAM as on most integrated
  GPUs, low VRAM is not noticed until something fails, and the window keeps its
  VRAM in the background. After a failure, `cullr` tries the GPU again after a
  minute.
- Moving takes about a tenth of a second, or half a second when the GPU is fully
  loaded. The window stands still meanwhile.
- Textures use ordinary RAM instead of VRAM, and drawing uses more CPU, most
  noticeably for 4K video in fullscreen.
- The desktop's compositor still keeps its own copy of the window in VRAM.

## Scanning and Sorting

Scans stream: entries are shown, navigable and queueable while the scan
continues, and their thumbnails start decoding right away. A scan lists each
folder's names first and reads file metadata only for names with an active
media extension, so non-media files cost almost nothing. Hidden files and
folders (unless shown with `--hidden` or `.`) and symlinks are skipped.

Name sorting is path order: a folder's files come first, then each subfolder
in turn, with every folder and file name compared using the locale's
collation (`--locale`). Folders are walked in that same order, so a
name-sorted view, and a discovery-ordered one, streams in its final order
and entries are only ever added at the end. `name-desc` walks in exactly the
reverse order. Toggling recursion with `r` switches between name order
(recursive) and discovery order (flat) unless a sort was chosen with
`--sort`, `t`, or `n`.

Time sorts cannot be streamed in final order. While scanning, entries appear
in name order and the status bar says the view sorts when the scan
completes; then it is sorted once by file time. EXIF capture times are read
afterwards in the background, and the view is reordered one more time only
if they change the order. Changing the sort while a scan runs takes effect
when it completes. Rescanning a view keeps the selected entry shown while
the folder streams in around it.

Whenever the view is reordered (by those sorts, or by changing the sort
later), what happens to the selection depends on who put it there. Until
you choose an entry, the selection is only where the view started, such as
the first file a scan found, so a reorder selects the new first entry: the
newest or oldest file, scrolled into view or shown in preview. Once you have
chosen, the reorder keeps your entry selected and in view. You choose by
moving the selection with the keyboard, clicking an entry, opening it in
preview, queueing or unqueueing it, or playing a video; the file you launch
cullr on, or pick in the browser, counts as chosen too. Scrolling the grid is
not a choice, so after scrolling around during a scan the completed sort
still takes you to the first entry. Opening another folder starts unchosen
again, while a rescan or recursion toggle carries the selection over as it
was.
Live updates never move the selection to new files.
Multiple explicit files still open as the focused grid review set.

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `h` / `k` / left / up | Previous file in preview mode. |
| `l` / `j` / right / down | Next file in preview mode. |
| `ctrl+alt+h/j/k/l` / `ctrl+alt+arrows` | Pan left/down/up/right in actual-size preview. |
| Left mouse drag | Pan an actual-size image that exceeds the preview area. |
| `g` | Toggle between preview and grid. |
| `e` | Toggle the file browser view. |
| `enter` | Open the highlighted grid file in preview mode. |
| `h` / `l` | Move left or right in grid mode. |
| `j` / `k` | Move down or up one row in grid mode. |
| `ctrl+d` / `ctrl+u` | Move half a page down or up in grid mode. |
| `ctrl+h` / `ctrl+l` | Move focus between browser and preview/gallery panes. |
| `j` / `k` | Move down or up in the browser pane. |
| `ctrl+d` / `ctrl+u` | Move half a page down or up in the browser pane. |
| `l` / `h` | Enter the selected browser folder or go to its parent. |
| `enter` | Open the selected browser folder, or focus the preview for a file. |
| `t` / `n` | Cycle time or name sorting in the browser pane. |
| `.` | Show or hide hidden files and folders. |
| `home` / `end` | Jump to the first or last file. |
| `space` | Play or pause the current video. |
| `u` / `o` | Rewind or fast-forward the active video by 10%. |
| `s` | Briefly show the active video progress overlay. |
| `d` | Toggle the current file in the delete queue, then select the next media file. |
| `u` | Remove the current file from the delete queue when no video is active. |
| `shift+D` | Show the delete queue grid. |
| `ctrl+R` | Confirm deletion for queued files. |
| `y` / `n` | Accept or cancel the delete confirmation. |
| `z` | Cycle actual-size / 1:1, actual-size capped to the window, and fit-to-window zoom. |
| `f` | Toggle fullscreen window mode. |
| `m` | Mute or unmute video audio. Videos start muted. |
| `a` | Toggle automatically advancing to the next video when playback ends. |
| `shift+A` | Toggle sticky repeat mode for the current and subsequently selected videos. |
| `y` | Yank the selected file, or the selected browser folder, and copy its path to the clipboard. |
| `shift+Y` | Yank the selected image and copy the image itself to the clipboard. |
| `p` | Paste a copy of the yanked file into the current folder. |
| `b` | Show or hide gallery media-type badges. |
| `t` | Cycle time sorting in the focused pane. |
| `n` | Cycle name sorting in the focused pane. |
| `r` | Toggle recursive scanning and rescan. |
| `shift+R` | Rescan the current directory. |
| `i` | Toggle the info overlay. |
| `?` | Toggle help. |
| `q` / `esc` | Quit, close overlays, or leave grid mode depending on context. |

## Copy and Paste

`y` yanks the selected file and puts its full path on the clipboard. With
the browser focused it yanks the browser selection, so a folder path can be
copied too. `shift+Y` yanks an image and puts the image itself on the
clipboard at full resolution, ready to paste into an image editor or a chat.
The decode runs in the background, so a large image takes a moment; videos
have no content to copy. The status bar shows what is yanked and whether
the path or the image is on the clipboard.

`p` pastes a copy of the yanked file into the current folder: the folder of
the selected file, or the listed folder while the browser has focus. The
copy keeps the original name when it is free and is otherwise named
`name-copy.ext`, then `name-copy2.ext`, and so on. An existing file is never
overwritten. The copy appears through live updates.

## Supported Formats

By default, `cullr` scans for images and common video formats.

Images:

```text
jpg, jpeg, png, webp, gif, bmp, tiff, tif, avif, qoi, ico
```

Videos:

```text
mp4, m4v, mov, mkv, webm, avi, mpg, mpeg, m2v, ts, m2ts, mts, wmv, flv, 3gp, 3g2, ogv
```

Use `--media image` or `--media video` to restrict the scan by media type. Use
`--file_ext` to choose a different comma-separated extension set; the selected
`--media` mode still filters that explicit list. Plain `.ts` files are accepted
only when their first packets look like MPEG transport stream data, so TypeScript
source files are ignored.

Video support requires FFmpeg shared libraries available to the system linker.

## Live Media Updates

While the app is open, Cullr watches the active media directory and file-browser
directory for filesystem changes. Supported files that are added, removed, or
replaced in place appear automatically after they have finished writing. Native
Linux watches use the writer-close event; polling and other backends require the
file size and modification time to remain stable before refreshing.
Recursive mode watches exactly the folders the scan listed: on Linux one
watch per folder, kept in step as folders appear and disappear, so hidden
folders and symlinked trees the scan skips are never watched; other platforms
watch the tree natively. Watches are registered on their own thread, so even a
very large tree never blocks the window, and registration errors and the
polling fallback are reported in the status bar. Changes that cannot alter
the view are ignored: files without an active media extension, and anything
under a hidden folder unless hidden files are shown. Folder changes always
count in a recursive view. Explicit multi-file launches
continue to track only the files named on the command line, so unrelated files
created beside them are not added. Live directory scans, reconciliation, EXIF
time metadata, and sorting run on a background worker so large refreshes do not
block window input or rendering. Recursive traversal is serial on that dedicated
worker instead of consuming Rayon's global thread pool. Only the newest pending
media and browser results are retained during bursts of filesystem activity.
Newly arrived files are not full-size preview-prefetched until selected; visible
grid thumbnails remain available.

Manual folder opening, rescanning, sorting, and information metadata reads use
that same background worker. The existing view stays visible with a loading
status until the new folder can be read; from then on the new view streams in.
Until then, media actions on the old view are disabled; browser navigation can
replace the pending request. Failed reads preserve the old data. Watcher
notifications are coalesced while a read is pending and reconciled against the
resulting view.

When the window is unfocused, a running scan and EXIF time sorting pause and
resume where they were when focus returns, other reads and all image decodes are
cooperatively cancelled, texture uploads stop, and background repaint requests
are suppressed. Other pending manual requests are retried when focus returns.
Focus loss also
pauses video and discards repeat/auto-next actions from completion messages
processed without focus. Returning focus does not automatically resume video.
Pausing a video while focused suspends preview decoding, but live library updates
remain available. Existing textures and the paused video's frame remain visible.

What is on screen is decoded first: the shown preview before its neighbours, and
visible grid cells before the rows around them, favouring the direction you move
or scroll in. Moving on drops queued decodes that are no longer needed. Until a
preview is ready, its thumbnail or another cached version is shown in its place,
at the size the preview will have.

Previews fitted into the window are decoded to one and a half times the pixels
they cover along each edge, at most 3840. That stays sharp, and in a window that
covers half of a 4K screen a photo takes about a third of the video memory it
would at 3840. When the window grows, as with `f`, the preview at hand is shown
until a sharper one replaces it, which is decoded once the size has been steady
for 150 ms. Dragging an edge therefore starts no decodes. When the window
shrinks, the larger previews are kept.

Decode results and new video frames request repaint when ready. Waiting for work
does not continuously redraw the window. Video retains only the latest pending
frame, with metadata and terminal status kept separately. Playback decodes with
up to eight threads. Overdue frames are skipped before scaling and RGBA
conversion, after required codec decoding, but the picture never stands still
for more than about 100 ms while frames are being decoded. If playback still
falls behind, the decoder leaves out frames that no other frame depends on until
playback has been on time for a while: a quarter of a second at first, longer
each time it falls behind again.

VSync is disabled to avoid a presentation wait observed in NVIDIA EGL/Wayland
when switching workspaces, including with paused video. Extended manual testing
on Arch Linux with Hyprland showed no further hangs or playback issues.

Cullr prefers native filesystem notifications and falls back to low-frequency
polling when the platform watcher is unavailable. Automatic updates preserve
unchanged previews and queued deletions; a queued file is unqueued if it changes
or disappears. Time sorting skips EXIF reads for source files larger than 64 MiB
and falls back to filesystem timestamps. `shift+R` remains a full manual rescan
and intentionally clears the entire delete queue. Decoded thumbnails and
previews of files whose size and modification time are unchanged are kept
across rescans.

Decoded textures are handed to the GPU in byte-budgeted batches, so a screenful
of thumbnails arrives in a frame or two while a large preview gets a frame of
its own. Grid cells on screen are decoded on every core but one, and previews
and the rows around the screen on at most 12. A video thumbnail reserves decode
memory for its stream's native frames once the file is open, instead of the
whole budget, so videos no longer hold up image decodes.

Every decoded thumbnail is also kept in ordinary memory as a small JPEG of
about 25 KB, or losslessly if it is transparent, so scrolling back does not
read the file again. Once a folder has been scanned and everything on screen is
there, `cullr` decodes the remaining thumbnails too, nearest first, until all
are there or the memory set aside for them is used up: 1/64 of the computer's
memory, but at least 64 MiB and at most 512 MiB, which is enough for about
20,000 files. This work runs at the lowest priority, so that other programs come
first, and pauses while the window is unfocused, a video plays or something on
screen is still missing. Thumbnails of files that are deleted or changed while
they are shown are dropped, and nothing is written to disk.

A UI frame that takes longer than 100 ms is logged to stderr at `warn` level,
which is shown by default, with the time each phase of the frame took.

## Delete Safety

Deletion is intentionally staged:

- Mark files with `d`.
- Review the queue with `shift+D`.
- Press `ctrl+R`, then confirm with `y`.

Before deleting, `cullr` checks that each queued path still belongs to the
selected directory or explicit selected-file set, is a real file rather than a
symlink, and has not changed size or modification time since it was scanned.
`--dry-run-delete` keeps the same flow but leaves all files on disk.
Every rescan clears the delete queue as soon as the new view starts to show,
so files must be reviewed and queued again after their on-disk state is
refreshed. Decoded media is kept only for files whose size and modification
time are unchanged.

## Development

Run the test suite:

```sh
cargo test
```

Run the complete local quality gate:

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets
cargo test --locked -p eframe
cargo build --release --locked
```

The tests cover scanning, sorting, decode sizing, stored thumbnails, video
first-frame decode, delete safety, and the dry-run delete path.

Measure image decoding, thumbnail throughput, video playback and scanning, and
compare the results before and after a change:

```sh
cargo bench --bench media -- --save before
cargo bench --bench media -- --compare before
```

The first run generates about 270 MB of test media with the `ffmpeg` command
line, in a cache folder under `target`. Set `CULLR_BENCH_DIR` to an absolute path
to share that folder between checkouts, and add a name such as `image/jpeg` to run
only the matching cases. Single-threaded timings depend on the CPU core they run
on; the header of `benches/media.rs` shows how to pin them.

## License

MIT
