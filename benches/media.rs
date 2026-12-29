//! Performance benchmark for decoding, playback and scanning.
//!
//! ```sh
//! cargo bench --bench media                      # everything
//! cargo bench --bench media -- image/jpeg scan/  # cases whose name contains either text
//! cargo bench --bench media -- --save before     # store the results ...
//! cargo bench --bench media -- --compare before  # ... and show them next to new ones
//! ```
//!
//! The test media is synthetic. The `ffmpeg` command line makes it on first use,
//! which takes a few minutes, and it is reused after that. It lives in a cache
//! folder under the cargo target directory, together with the saved results. Set
//! `CULLR_BENCH_DIR` to an absolute path to compare two checkouts on the same
//! media.
//!
//! On a CPU with performance and efficiency cores, a single-threaded timing
//! varies up to 2x with the core it lands on. Pin the image cases to one
//! performance core, and run the rest, which use several threads, unpinned:
//!
//! ```sh
//! taskset -c 2 cargo bench --bench media -- image/ --save before
//! cargo bench --bench media -- thumbs/ frame/ play/ scan/ --save before
//! ```
//!
//! `--save` replaces only the cases that ran, so both runs end up in `before`.
//!
//! In revisions that resize with the `image` crate, the cases that resize a large
//! image (`jpeg-*@3840`, `png-2048x2048@1920` and `webp-2048x2048@1920`) have two
//! speeds up to 1.8x apart even on a pinned core. A run may show only one of
//! them, probably depending on the memory pages it gets. Run them several times
//! on each side before believing a difference. Without that resize, only
//! `jpeg-*@3840` still varies, by up to 1.3x.
//!
//! Results go to stdout and everything else to stderr, where the audio library
//! writes a line per played clip; `2>/dev/null` hides it.
//!
//! The cases named `@pane` decode as for a preview in a window 1900 pixels wide.
//! Revisions without `decode_size` decode those at 3840 instead, so compare them
//! with `@3840`.
//!
//! Only cullr's public API is used, so this file also compiles against older
//! revisions: copy it there along with the `[[bench]]` entry in `Cargo.toml`, and
//! leave out what uses `DecodeSize::Shown`, `embedded_thumb` or `Thumb` where that
//! does not exist.

use std::{
    collections::BTreeMap,
    env, fs,
    hint::black_box,
    io::Cursor,
    path::{Path, PathBuf},
    process::{self, Command, ExitCode, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use cullr::{
    decode::{decode_rgba, decode_rgba_capped},
    decode_size::DecodeSize,
    embedded_thumb,
    scanner::{ScanOptions, scan_directory},
    thumb_store::Thumb,
    video::{PlaybackEvents, decode_first_frame, decode_first_frame_rgba, spawn_playback},
};
use eframe::egui::ColorImage;
use exif::{Field, In, Tag, Value, experimental::Writer};
use image::RgbaImage;
use turbojpeg::Transform;

const USAGE: &str = "usage: cargo bench --bench media -- [--save NAME] [--compare NAME] [FILTER]...

Runs the cases whose name contains any FILTER, or all of them.
  --save NAME     store the results as NAME, keeping its cases that did not run
  --compare NAME  show the results stored as NAME next to the new ones";

/// Part of the cache path. Raise it when a recipe below changes, so that no
/// checkout measures media made by another recipe.
const MEDIA_VERSION: &str = "media-v1";

/// The longest edges the app decodes to: preview and thumbnail, and a common
/// size in between.
const PREVIEW_CAP: u32 = 3840;
const THUMB_CAP: u32 = 320;
/// A preview in a window that covers half of a 4K screen, status bar excluded.
const PANE: DecodeSize = DecodeSize::Shown {
    pane: (1900, 1037),
    cap: PREVIEW_CAP,
};
const IMAGE_CAPS: [u32; 3] = [PREVIEW_CAP, 1920, THUMB_CAP];
const FRAME_CAPS: [u32; 2] = [PREVIEW_CAP, THUMB_CAP];

/// A timed case repeats until it has both this many runs and this much time.
const MIN_RUNS: usize = 10;
const MIN_TIME: Duration = Duration::from_secs(2);

const THUMB_FILES: usize = 16;
/// Enough passes over the files that starting and ending the threads is noise.
const THUMB_PASSES: usize = 6;

const CLIP_SECONDS: u32 = 3;
const PLAYBACK_RUNS: usize = 5;
/// Decoding slower than real time ends late; give up on a clip after this.
const PLAYBACK_TIMEOUT: Duration = Duration::from_secs(30);

const SCAN_FOLDERS: usize = 200;
const SCAN_FILES_PER_FOLDER: usize = 100;

const JPEG: &[&str] = &["-q:v", "2"];
/// About as many bytes per pixel as pictures on the web have.
const WEB_JPEG: &[&str] = &["-q:v", "5"];
const PNG: &[&str] = &[];
const WEBP: &[&str] = &["-c:v", "libwebp", "-quality", "85"];
const H264: &[&str] = &["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"];
const HEVC: &[&str] = &[
    "-c:v",
    "libx265",
    "-preset",
    "ultrafast",
    "-crf",
    "24",
    "-x265-params",
    "log-level=error",
];
const VP9: &[&str] = &[
    "-c:v",
    "libvpx-vp9",
    "-deadline",
    "realtime",
    "-cpu-used",
    "8",
    "-row-mt",
    "1",
    "-b:v",
    "12M",
];

/// How `ffmpeg` makes one kind of file.
struct Recipe {
    name: &'static str,
    extension: &'static str,
    size: &'static str,
    pixel_format: &'static str,
    encoder: &'static [&'static str],
    /// Rewrite the JPEG as a progressive one, which `ffmpeg` cannot make.
    progressive: bool,
}

impl Recipe {
    fn is_clip(&self) -> bool {
        matches!(self.extension, "mp4" | "webm")
    }
}

const JPEG_12MP: Recipe = Recipe {
    name: "jpeg-12mp",
    extension: "jpg",
    size: "4000x3000",
    pixel_format: "yuvj420p",
    encoder: JPEG,
    progressive: false,
};
/// The same picture, for the cost of storing it in many scans.
const PROGRESSIVE_12MP: Recipe = Recipe {
    name: "progressive-12mp",
    progressive: true,
    ..JPEG_12MP
};
const PNG_2048: Recipe = Recipe {
    name: "png-2048x2048",
    extension: "png",
    size: "2048x2048",
    pixel_format: "rgb24",
    encoder: PNG,
    progressive: false,
};
/// What cameras embed in the EXIF data of a photo.
const EMBEDDED_THUMB: Recipe = Recipe {
    name: "jpeg-160x120",
    size: "160x120",
    ..JPEG_12MP
};
const WEB_JPEG_1200: Recipe = Recipe {
    name: "jpeg-1200x800",
    size: "1200x800",
    encoder: WEB_JPEG,
    ..JPEG_12MP
};
const WEB_JPEG_2048: Recipe = Recipe {
    name: "jpeg-2048x1365",
    size: "2048x1365",
    ..WEB_JPEG_1200
};
const IMAGES: [Recipe; 10] = [
    JPEG_12MP,
    PROGRESSIVE_12MP,
    WEB_JPEG_1200,
    Recipe {
        name: "progressive-1200x800",
        progressive: true,
        ..WEB_JPEG_1200
    },
    WEB_JPEG_2048,
    Recipe {
        name: "progressive-2048x1365",
        progressive: true,
        ..WEB_JPEG_2048
    },
    Recipe {
        name: "jpeg-24mp",
        size: "6000x4000",
        ..JPEG_12MP
    },
    PNG_2048,
    Recipe {
        name: "png-3840x2160",
        size: "3840x2160",
        ..PNG_2048
    },
    Recipe {
        name: "webp-2048x2048",
        extension: "webp",
        size: "2048x2048",
        pixel_format: "yuv420p",
        encoder: WEBP,
        progressive: false,
    },
];
const THUMBNAILS: [Recipe; 3] = [JPEG_12MP, PROGRESSIVE_12MP, PNG_2048];
const CLIPS: [Recipe; 4] = [
    Recipe {
        name: "h264-1080p60",
        extension: "mp4",
        size: "1920x1080",
        pixel_format: "yuv420p",
        encoder: H264,
        progressive: false,
    },
    Recipe {
        name: "h264-4k60",
        extension: "mp4",
        size: "3840x2160",
        pixel_format: "yuv420p",
        encoder: H264,
        progressive: false,
    },
    Recipe {
        name: "hevc10-4k60",
        extension: "mp4",
        size: "3840x2160",
        pixel_format: "yuv420p10le",
        encoder: HEVC,
        progressive: false,
    },
    Recipe {
        name: "vp9-1080p60",
        extension: "webm",
        size: "1920x1080",
        pixel_format: "yuv420p",
        encoder: VP9,
        progressive: false,
    },
];

fn main() -> ExitCode {
    // `cargo bench` passes --bench. `cargo test --all-targets` runs this binary
    // without it, and must not spend minutes here.
    let mut args: Vec<String> = env::args().skip(1).collect();
    let count = args.len();
    args.retain(|arg| arg != "--bench");
    if args.len() == count {
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Returns whether every case that ran succeeded.
fn run(args: Vec<String>) -> Result<bool> {
    let mut save = None;
    let mut compare = None;
    let mut filters = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--save" => save = Some(result_name(args.next())?),
            "--compare" => compare = Some(result_name(args.next())?),
            _ if arg.starts_with('-') => bail!("unknown option {arg}\n\n{USAGE}"),
            _ => filters.push(arg),
        }
    }

    let cache = env::var_os("CULLR_BENCH_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_TARGET_TMPDIR")).join("media-bench"));
    // Cargo runs benches in the package folder, not where the user typed.
    ensure!(
        cache.is_absolute(),
        "CULLR_BENCH_DIR must be an absolute path"
    );
    let media = cache.join(MEDIA_VERSION);
    fs::create_dir_all(&media).with_context(|| format!("failed to create {}", media.display()))?;
    let result_path = |name: String| cache.join(format!("{name}.txt"));

    let mut bench = Bench {
        media,
        filters,
        // Read before measuring, so a mistyped name fails at once.
        old: compare.map(result_path).as_deref().map(load).transpose()?,
        results: Results::new(),
        failed: false,
    };
    eprintln!("cache folder: {}", cache.display());
    bench.print_header();
    bench.images();
    bench.thumbnails();
    bench.embedded_thumbs();
    bench.stored_thumbnails();
    bench.first_frames();
    bench.playback();
    bench.scan();

    if bench.results.is_empty() && !bench.failed {
        println!("nothing was measured");
    }
    if let Some(path) = save.map(result_path) {
        let mut results = if path.exists() {
            load(&path)?
        } else {
            Results::new()
        };
        results.append(&mut bench.results);
        store(&path, &results)?;
        println!("saved to {}", path.display());
    }
    Ok(!bench.failed)
}

/// The names end up as file names next to the media.
fn result_name(arg: Option<String>) -> Result<String> {
    arg.filter(|name| {
        !name.is_empty()
            && !name.starts_with('-')
            && name
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.'))
    })
    .context("--save and --compare need a NAME of letters, digits, '-', '_' and '.'")
}

#[derive(Clone, Copy, PartialEq)]
enum Unit {
    Milliseconds,
    Microseconds,
    FilesPerSecond,
    FramesPerSecond,
}

impl Unit {
    fn label(self) -> &'static str {
        match self {
            Self::Milliseconds => "ms, lower is better",
            Self::Microseconds => "µs, lower is better",
            Self::FilesPerSecond => "files/s, higher is better",
            Self::FramesPerSecond => "frames/s, higher is better",
        }
    }
}

struct Measurement {
    median: f64,
    /// The least disturbed run: the minimum of a time, the maximum of a rate.
    best: f64,
}

type Results = BTreeMap<String, Measurement>;

fn load(path: &Path) -> Result<Results> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    text.lines()
        .map(|line| {
            let mut fields = line.split('\t');
            let mut next = || fields.next().context("missing field");
            let name = next()?.to_owned();
            let median = next()?.parse()?;
            let best = next()?.parse()?;
            Ok((name, Measurement { median, best }))
        })
        .collect::<Result<_>>()
        .with_context(|| format!("{} is not a result file", path.display()))
}

fn store(path: &Path, results: &Results) -> Result<()> {
    let text: String = results
        .iter()
        .map(|(name, m)| format!("{name}\t{:.4}\t{:.4}\n", m.median, m.best))
        .collect();
    fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))
}

struct Bench {
    media: PathBuf,
    filters: Vec<String>,
    old: Option<Results>,
    results: Results,
    failed: bool,
}

impl Bench {
    fn images(&mut self) {
        for recipe in &IMAGES {
            self.image(recipe.name, |bench| bench.file(recipe));
        }
        self.image("jpeg-12mp-portrait", Self::portrait_photo);
    }

    fn image(&mut self, name: &str, file: impl Fn(&Self) -> Result<PathBuf>) {
        for cap in IMAGE_CAPS {
            let name = format!("image/{name}@{cap}");
            self.case(&name, |bench| {
                let path = file(bench)?;
                let samples = time_ms(|| Ok(color_image(decode_rgba_capped(&path, cap)?)))?;
                bench.record(&name, Unit::Milliseconds, samples);
                Ok(())
            });
        }
        let name = format!("image/{name}@pane");
        self.case(&name, |bench| {
            let path = file(bench)?;
            let samples = time_ms(|| Ok(color_image(decode_rgba(&path, PANE)?)))?;
            bench.record(&name, Unit::Milliseconds, samples);
            Ok(())
        });
    }

    fn thumbnails(&mut self) {
        // The sizes of the app's worker pool: for the rows around the screen, and
        // with the workers that only help with the cells on screen. They are part
        // of the name because results from different pools must not be compared.
        let available = thread::available_parallelism().map_or(1, |count| count.get());
        let ahead = available.saturating_sub(1).clamp(2, 12);
        let on_screen = available.saturating_sub(1).max(2);
        let mut pools = vec![ahead, on_screen];
        pools.dedup();
        for (recipe, workers) in THUMBNAILS
            .iter()
            .chain(&CLIPS)
            .flat_map(|recipe| pools.iter().map(move |workers| (recipe, *workers)))
        {
            let name = format!("thumbs/{}@{THUMB_CAP}/{workers}-threads", recipe.name);
            self.case(&name, |bench| {
                let decode = if recipe.is_clip() {
                    decode_first_frame_rgba
                } else {
                    decode_rgba_capped
                };
                // One clip will do: every decode opens it anew.
                let files = if recipe.is_clip() {
                    vec![bench.file(recipe)?]
                } else {
                    bench.file_set(recipe)?
                };
                let jobs = THUMB_FILES * THUMB_PASSES;
                let samples = time_ms(|| {
                    let next = AtomicUsize::new(0);
                    let work = || -> Result<()> {
                        loop {
                            let job = next.fetch_add(1, Ordering::Relaxed);
                            if job >= jobs {
                                return Ok(());
                            }
                            let path = &files[job % files.len()];
                            black_box(color_image(decode(path, THUMB_CAP)?));
                        }
                    };
                    thread::scope(|scope| {
                        let threads: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
                        threads
                            .into_iter()
                            .try_for_each(|thread| thread.join().expect("a decode panicked"))
                    })
                })?;
                let rates = samples.iter().map(|ms| jobs as f64 * 1000.0 / ms).collect();
                bench.record(&name, Unit::FilesPerSecond, rates);
                Ok(())
            });
        }
    }

    /// Reading the thumbnail in a photo's EXIF data, or finding that there is
    /// none.
    fn embedded_thumbs(&mut self) {
        let mut case = |name: &str, file: fn(&Self) -> Result<PathBuf>, exists: bool| {
            self.case(name, |bench| {
                let path = file(bench)?;
                let samples = time_ms(|| {
                    let thumb = embedded_thumb::read(&path);
                    ensure!(thumb.is_some() == exists, "expected a thumbnail: {exists}");
                    Ok(thumb.map(|thumb| color_image(thumb.image)))
                })?;
                let samples = samples.iter().map(|ms| ms * 1000.0).collect();
                bench.record(name, Unit::Microseconds, samples);
                Ok(())
            });
        };
        case("embedded/jpeg-12mp", Self::photo_with_thumb, true);
        case("embedded/jpeg-12mp-none", |b| b.file(&JPEG_12MP), false);
    }

    /// Compressing a thumbnail for the store in memory, and getting it back as a
    /// texture instead of decoding the file.
    fn stored_thumbnails(&mut self) {
        for recipe in &THUMBNAILS {
            let name = format!("stored/{}@{THUMB_CAP}", recipe.name);
            self.case(&name, |bench| {
                let image = decode_rgba_capped(&bench.file(recipe)?, THUMB_CAP)?;
                let source_size = (image.width(), image.height());
                let thumb = Thumb::pack(&image, source_size)?;
                eprintln!("{name}: {} bytes", thumb.packed_len());

                let samples = time_ms(|| Thumb::pack(&image, source_size))?;
                bench.record(&format!("{name}/pack"), Unit::Milliseconds, samples);
                let samples = time_ms(|| Ok(color_image(thumb.unpack()?)))?;
                bench.record(&format!("{name}/unpack"), Unit::Milliseconds, samples);
                Ok(())
            });
        }
    }

    fn first_frames(&mut self) {
        for recipe in &CLIPS {
            for cap in FRAME_CAPS {
                let name = format!("frame/{}@{cap}", recipe.name);
                self.case(&name, |bench| {
                    let path = bench.file(recipe)?;
                    let samples =
                        time_ms(|| Ok(color_image(decode_first_frame_rgba(&path, cap)?)))?;
                    bench.record(&name, Unit::Milliseconds, samples);
                    Ok(())
                });
            }
            let name = format!("frame/{}@pane", recipe.name);
            self.case(&name, |bench| {
                let path = bench.file(recipe)?;
                let samples = time_ms(|| Ok(color_image(decode_first_frame(&path, PANE)?)))?;
                bench.record(&name, Unit::Milliseconds, samples);
                Ok(())
            });
        }
    }

    fn playback(&mut self) {
        for recipe in &CLIPS {
            let name = format!("play/{}", recipe.name);
            self.case(&name, |bench| {
                let path = bench.file(recipe)?;
                play(&path)?; // Warm-up.
                let runs = (0..PLAYBACK_RUNS)
                    .map(|_| play(&path))
                    .collect::<Result<Vec<_>>>()?;

                let rates = runs
                    .iter()
                    .map(|run| f64::from(run.frames) / f64::from(CLIP_SECONDS))
                    .collect();
                bench.record(&format!("{name}/delivered"), Unit::FramesPerSecond, rates);
                let timeouts = runs.iter().filter(|run| run.timed_out).count();
                if timeouts > 0 {
                    println!(
                        "{name}: {timeouts} of {PLAYBACK_RUNS} runs did not end within {} s",
                        PLAYBACK_TIMEOUT.as_secs()
                    );
                }

                let first: Vec<f64> = runs.iter().filter_map(|run| run.first_frame_ms).collect();
                if first.len() < runs.len() {
                    println!(
                        "{name}: {} of {PLAYBACK_RUNS} runs delivered no frame",
                        runs.len() - first.len()
                    );
                }
                if !first.is_empty() {
                    bench.record(&format!("{name}/first-frame"), Unit::Milliseconds, first);
                }
                Ok(())
            });
        }
    }

    fn scan(&mut self) {
        let files = SCAN_FOLDERS * SCAN_FILES_PER_FOLDER;
        let name = format!("scan/{files}-files");
        self.case(&name, |bench| {
            let root = bench.scan_tree()?;
            let samples = time_ms(|| {
                let entries = scan_directory(ScanOptions {
                    root: root.clone(),
                    recursive: true,
                    include_hidden: false,
                    extensions: vec!["jpg".to_owned()],
                })?;
                ensure!(entries.len() == files, "found {} files", entries.len());
                Ok(entries)
            })?;
            bench.record(&name, Unit::Milliseconds, samples);
            Ok(())
        });
    }

    /// Run one case if the filters select it. A failure is reported and does
    /// not stop the others.
    fn case(&mut self, name: &str, run: impl FnOnce(&mut Self) -> Result<()>) {
        if !self.filters.is_empty() && !self.filters.iter().any(|filter| name.contains(filter)) {
            return;
        }
        match run(self) {
            Ok(()) => {}
            Err(error) if error.is::<MissingMedia>() => println!("{name}: skipped, {error}"),
            Err(error) => {
                println!("{name}: FAILED, {error:#}");
                self.failed = true;
            }
        }
    }

    fn print_header(&self) {
        print!(
            "{:<40} {:>9} {:>9}  {:<26}",
            "case", "median", "best", "unit"
        );
        if self.old.is_some() {
            print!(
                " | {:>10} {:>7} {:>9} {:>7}",
                "old median", "new/old", "old best", "new/old"
            );
        }
        println!();
    }

    fn record(&mut self, name: &str, unit: Unit, mut samples: Vec<f64>) {
        samples.sort_by(f64::total_cmp);
        let middle = samples.len() / 2;
        let new = Measurement {
            median: if samples.len().is_multiple_of(2) {
                (samples[middle - 1] + samples[middle]) / 2.0
            } else {
                samples[middle]
            },
            best: if matches!(unit, Unit::Milliseconds | Unit::Microseconds) {
                samples[0]
            } else {
                samples[samples.len() - 1]
            },
        };
        print!(
            "{name:<40} {:>9.2} {:>9.2}  {:<26}",
            new.median,
            new.best,
            unit.label()
        );
        if let Some(old) = &self.old {
            match old.get(name) {
                Some(old) => print!(
                    " | {:>10.2} {:>7} {:>9.2} {:>7}",
                    old.median,
                    ratio(new.median, old.median),
                    old.best,
                    ratio(new.best, old.best)
                ),
                None => print!(" | no old value"),
            }
        }
        println!();
        self.results.insert(name.to_owned(), new);
    }

    fn file(&self, recipe: &Recipe) -> Result<PathBuf> {
        let name = format!("{}.{}", recipe.name, recipe.extension);
        self.cached(&name, |temporary| {
            if recipe.is_clip() {
                ffmpeg(recipe, 60, &["-t", &CLIP_SECONDS.to_string()], temporary)
            } else {
                ffmpeg(recipe, 1, &["-frames:v", "1", "-update", "1"], temporary)?;
                if recipe.progressive {
                    make_progressive(temporary)?;
                }
                Ok(())
            }
        })
    }

    fn file_set(&self, recipe: &Recipe) -> Result<Vec<PathBuf>> {
        let folder = self.cached(&format!("{}-set", recipe.name), |temporary| {
            fs::create_dir(temporary)?;
            let output = temporary.join(format!("%03d.{}", recipe.extension));
            ffmpeg(recipe, 1, &["-frames:v", &THUMB_FILES.to_string()], &output)?;
            if recipe.progressive {
                for file in fs::read_dir(temporary)? {
                    make_progressive(&file?.path())?;
                }
            }
            Ok(())
        })?;
        let files = (1..=THUMB_FILES)
            .map(|index| folder.join(format!("{index:03}.{}", recipe.extension)))
            .collect();
        Ok(files)
    }

    fn scan_tree(&self) -> Result<PathBuf> {
        self.cached("scan-tree", |temporary| {
            for folder in 0..SCAN_FOLDERS {
                let folder = temporary.join(format!("folder {folder}"));
                fs::create_dir_all(&folder)?;
                for file in 0..SCAN_FILES_PER_FOLDER {
                    fs::File::create(folder.join(format!("IMG_{file}.jpg")))?;
                }
            }
            Ok(())
        })
    }

    /// A photo taken with the camera held upright: stored lying down, with EXIF
    /// data that says how to turn it.
    fn portrait_photo(&self) -> Result<PathBuf> {
        // Big-endian, with orientation 6 as the only field.
        const EXIF: &[u8] = b"\xff\xe1\x00\x22Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\
            \x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        let landscape = self.file(&JPEG_12MP)?;
        self.cached("jpeg-12mp-portrait.jpg", |output| {
            let mut jpeg = fs::read(landscape)?;
            jpeg.splice(2..2, EXIF.iter().copied());
            Ok(fs::write(output, jpeg)?)
        })
    }

    /// A photo with a thumbnail in its EXIF data.
    fn photo_with_thumb(&self) -> Result<PathBuf> {
        let (photo, thumb) = (self.file(&JPEG_12MP)?, self.file(&EMBEDDED_THUMB)?);
        self.cached("jpeg-12mp-thumb.jpg", |output| {
            let thumb = fs::read(thumb)?;
            // The writer wants at least one field about the photo itself.
            let upright = Field {
                tag: Tag::Orientation,
                ifd_num: In::PRIMARY,
                value: Value::Short(vec![1]),
            };
            let mut writer = Writer::new();
            writer.push_field(&upright);
            writer.set_jpeg(&thumb, In::THUMBNAIL);
            let mut tiff = Cursor::new(Vec::new());
            writer.write(&mut tiff, false)?;
            let exif = [b"Exif\0\0", tiff.get_ref().as_slice()].concat();

            let mut segment = vec![0xFF, 0xE1];
            segment.extend_from_slice(&u16::try_from(exif.len() + 2)?.to_be_bytes());
            segment.extend_from_slice(&exif);
            let mut jpeg = fs::read(photo)?;
            jpeg.splice(2..2, segment);
            Ok(fs::write(output, jpeg)?)
        })
    }

    /// The path of `name` in the media folder, made first if it is missing. It
    /// is made under another name and renamed, so an interrupted run leaves no
    /// broken file behind.
    fn cached(&self, name: &str, make: impl FnOnce(&Path) -> Result<()>) -> Result<PathBuf> {
        let path = self.media.join(name);
        if path.exists() {
            return Ok(path);
        }
        eprintln!("generating {name} ...");
        let temporary = self.media.join(format!("tmp-{}-{name}", process::id()));
        let made = make(&temporary).and_then(|()| Ok(fs::rename(&temporary, &path)?));
        if made.is_err() {
            // One of these fits whatever was left; there may be nothing.
            let _ = fs::remove_file(&temporary);
            let _ = fs::remove_dir_all(&temporary);
        }
        made.map(|()| path)
    }
}

/// `ffmpeg` could not make the media, for instance because its build lacks the
/// encoder. That says nothing about cullr, so the case is skipped.
#[derive(Debug, thiserror::Error)]
#[error("ffmpeg could not make the media: {0}")]
struct MissingMedia(String);

/// Encode a slow zoom into a fractal with noise on top: smooth areas, sharp
/// edges and grain, so that decoders get about as much work as from a photo.
fn ffmpeg(recipe: &Recipe, rate: u32, length: &[&str], output: &Path) -> Result<()> {
    let result = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-f", "lavfi", "-i"])
        .arg(format!(
            "mandelbrot=s={}:rate={rate}:start_scale=0.4:maxiter=600",
            recipe.size
        ))
        .arg("-vf")
        .arg(format!(
            "noise=alls=8:allf=t,format={}",
            recipe.pixel_format
        ))
        .args(length)
        .args(recipe.encoder)
        .arg(output)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| MissingMedia(error.to_string()))?;
    if !result.status.success() {
        let message = String::from_utf8_lossy(&result.stderr);
        let reason = message.lines().next().unwrap_or("no error message");
        return Err(MissingMedia(reason.to_owned()).into());
    }
    Ok(())
}

/// Store the coefficients of a JPEG in the scans that libjpeg uses by default.
/// The picture stays exactly the same.
fn make_progressive(path: &Path) -> Result<()> {
    let mut transform = Transform::default();
    transform.progressive = true;
    let jpeg = turbojpeg::transform(&transform, &fs::read(path)?)?;
    Ok(fs::write(path, &jpeg)?)
}

/// What the app's decode workers do with every decoded image.
fn color_image(image: RgbaImage) -> ColorImage {
    let size = [image.width() as usize, image.height() as usize];
    ColorImage::from_rgba_unmultiplied(size, image.as_raw())
}

/// Time `run` repeatedly after one warm-up run. Freeing its result is not
/// included.
fn time_ms<T>(mut run: impl FnMut() -> Result<T>) -> Result<Vec<f64>> {
    black_box(run()?);
    let mut samples = Vec::new();
    let started = Instant::now();
    while samples.len() < MIN_RUNS || started.elapsed() < MIN_TIME {
        let run_started = Instant::now();
        let result = black_box(run()?);
        samples.push(milliseconds(run_started.elapsed()));
        drop(result);
    }
    Ok(samples)
}

struct Playback {
    frames: u32,
    first_frame_ms: Option<f64>,
    timed_out: bool,
}

/// Play a clip to its end, muted, and count the frames that arrive. Playback
/// drops the frames it is too late for, so there may be few or none.
fn play(path: &Path) -> Result<Playback> {
    let mut result = Playback {
        frames: 0,
        first_frame_ms: None,
        timed_out: false,
    };
    let events = PlaybackEvents::default();
    let started = Instant::now();
    // Dropping the handle stops playback, however this function returns.
    let _handle = spawn_playback(
        path.to_path_buf(),
        PREVIEW_CAP,
        true,
        Duration::ZERO,
        false,
        events.clone(),
    );
    loop {
        for event in events.drain() {
            if let Some(error) = event.error {
                bail!("{error}");
            }
            if let Some(frame) = event.frame {
                result.frames += 1;
                result
                    .first_frame_ms
                    .get_or_insert_with(|| milliseconds(started.elapsed()));
                black_box(frame);
            }
            if event.ended {
                return Ok(result);
            }
        }
        if started.elapsed() > PLAYBACK_TIMEOUT {
            result.timed_out = true;
            return Ok(result);
        }
        // Well below the 16.7 ms between frames: an undrained frame is replaced
        // by the next one.
        thread::sleep(Duration::from_micros(500));
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn ratio(new: f64, old: f64) -> String {
    if old == 0.0 {
        "-".to_owned()
    } else {
        format!("{:.2}x", new / old)
    }
}
