//! Yank and paste: put the selected image on the system clipboard, and
//! duplicate a yanked file into a folder without overwriting anything.
//!
//! Both run on worker threads. A full-resolution decode and the clipboard's
//! own encoding can take seconds for a large image, and a pasted video can be
//! gigabytes, so neither may run on the UI thread.

use std::{
    borrow::Cow,
    ffi::{OsStr, OsString},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use anyhow::{Context, Result};

use crate::{decode, decode_size::DecodeSize};

/// Copies tried before a paste gives up looking for a free name.
const MAX_COPY_NAMES: u32 = 10_000;

/// The name of the `n`-th copy of `file_name`, counting from 1:
/// `photo.jpg` gives `photo-copy.jpg`, then `photo-copy2.jpg`, and so on.
pub(crate) fn copy_name(file_name: &OsStr, n: u32) -> OsString {
    let path = Path::new(file_name);
    let mut name = path
        .file_stem()
        .map_or_else(|| file_name.to_os_string(), OsStr::to_os_string);
    name.push("-copy");
    if n > 1 {
        name.push(n.to_string());
    }
    if let Some(extension) = path.extension() {
        name.push(".");
        name.push(extension);
    }
    name
}

/// Copy `source` into `directory`, keeping its name when that is free and
/// otherwise taking the first free `-copy`, `-copy2`, … name. A name is
/// claimed by creating the file, so an existing file is never overwritten,
/// even one that appears while the paste runs. A copy that fails part way
/// is removed.
pub(crate) fn paste_file(source: &Path, directory: &Path) -> io::Result<PathBuf> {
    let file_name = source.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} has no file name", source.display()),
        )
    })?;
    let mut reader = fs::File::open(source)?;
    let metadata = reader.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a file", source.display()),
        ));
    }
    for n in 0..=MAX_COPY_NAMES {
        let candidate = if n == 0 {
            directory.join(file_name)
        } else {
            directory.join(copy_name(file_name, n))
        };
        let mut writer = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(writer) => writer,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        };
        let copied = io::copy(&mut reader, &mut writer)
            .and_then(|_| writer.set_permissions(metadata.permissions()));
        drop(writer);
        return match copied {
            Ok(()) => Ok(candidate),
            Err(error) => {
                let _ = fs::remove_file(&candidate);
                Err(error)
            }
        };
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "no free copy name for {} in {}",
            file_name.to_string_lossy(),
            directory.display()
        ),
    ))
}

/// Puts a decoded image on the clipboard.
pub(crate) type ImageWriter = Box<dyn FnMut(&image::RgbaImage) -> Result<()> + Send>;

/// Writes images to the system clipboard. The clipboard is opened on first
/// use and then kept for the life of the app: on X11 and Wayland a copy is
/// served by the process that made it, so dropping the clipboard would drop
/// the copied image.
pub(crate) fn system_image_writer() -> ImageWriter {
    let mut clipboard: Option<arboard::Clipboard> = None;
    Box::new(move |image| {
        let clipboard = match &mut clipboard {
            Some(clipboard) => clipboard,
            empty => {
                empty.insert(arboard::Clipboard::new().context("failed to open the clipboard")?)
            }
        };
        clipboard
            .set_image(arboard::ImageData {
                width: usize::try_from(image.width())?,
                height: usize::try_from(image.height())?,
                bytes: Cow::Borrowed(image.as_raw()),
            })
            .context("failed to copy the image to the clipboard")
    })
}

struct ImageCopyRequest {
    generation: u64,
    path: PathBuf,
}

#[derive(Debug)]
pub(crate) struct ImageCopyResult {
    pub generation: u64,
    /// The copied image's width and height.
    pub result: Result<(u32, u32), String>,
}

/// Decodes images at full resolution and puts them on the clipboard on a
/// dedicated thread. The latest request wins: an image still being decoded
/// when another is copied is dropped without a result.
pub(crate) struct ImageClipboard {
    requests: flume::Sender<ImageCopyRequest>,
    results: flume::Receiver<ImageCopyResult>,
    latest: Arc<AtomicU64>,
}

impl ImageClipboard {
    pub(crate) fn new(mut writer: ImageWriter, repaint: impl Fn() + Send + 'static) -> Self {
        let (requests, request_rx) = flume::unbounded::<ImageCopyRequest>();
        let (result_tx, results) = flume::unbounded();
        let latest = Arc::new(AtomicU64::new(0));
        let worker_latest = Arc::clone(&latest);
        thread::Builder::new()
            .name("cullr-clipboard".to_owned())
            .spawn(move || {
                while let Ok(mut request) = request_rx.recv() {
                    while let Ok(newer) = request_rx.try_recv() {
                        request = newer;
                    }
                    let superseded = || worker_latest.load(Ordering::Acquire) != request.generation;
                    let result = match decode::decode_rgba_cancellable(
                        &request.path,
                        DecodeSize::Capped(u32::MAX),
                        &superseded,
                    ) {
                        Ok(Some(_)) | Ok(None) if superseded() => continue,
                        Ok(Some(decode::DecodedImage { image, .. })) => writer(&image)
                            .map(|()| image.dimensions())
                            .map_err(|error| format!("{error:#}")),
                        Ok(None) => continue,
                        Err(error) => Err(format!("{error:#}")),
                    };
                    let sent = result_tx.send(ImageCopyResult {
                        generation: request.generation,
                        result,
                    });
                    if sent.is_err() {
                        break;
                    }
                    repaint();
                }
            })
            .expect("failed to spawn clipboard worker");
        Self {
            requests,
            results,
            latest,
        }
    }

    /// Copy the image at `path`, superseding any copy still in progress.
    /// Returns the generation its result will carry.
    pub(crate) fn copy(&self, path: PathBuf) -> u64 {
        let generation = self.latest.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.requests.send(ImageCopyRequest { generation, path });
        generation
    }

    pub(crate) fn drain(&self) -> Vec<ImageCopyResult> {
        self.results.try_iter().collect()
    }
}

struct PasteRequest {
    source: PathBuf,
    directory: PathBuf,
}

#[derive(Debug)]
pub(crate) struct PasteResult {
    pub source: PathBuf,
    pub directory: PathBuf,
    /// The path of the new copy.
    pub result: Result<PathBuf, String>,
}

/// Runs pastes one after another on a dedicated thread. Every paste runs;
/// a later one never cancels an earlier one.
pub(crate) struct FilePaster {
    requests: flume::Sender<PasteRequest>,
    results: flume::Receiver<PasteResult>,
}

impl FilePaster {
    pub(crate) fn new(repaint: impl Fn() + Send + 'static) -> Self {
        let (requests, request_rx) = flume::unbounded::<PasteRequest>();
        let (result_tx, results) = flume::unbounded();
        thread::Builder::new()
            .name("cullr-paste".to_owned())
            .spawn(move || {
                for request in request_rx.iter() {
                    let result = paste_file(&request.source, &request.directory)
                        .map_err(|error| error.to_string());
                    let sent = result_tx.send(PasteResult {
                        source: request.source,
                        directory: request.directory,
                        result,
                    });
                    if sent.is_err() {
                        break;
                    }
                    repaint();
                }
            })
            .expect("failed to spawn paste worker");
        Self { requests, results }
    }

    pub(crate) fn paste(&self, source: PathBuf, directory: PathBuf) {
        let _ = self.requests.send(PasteRequest { source, directory });
    }

    pub(crate) fn drain(&self) -> Vec<PasteResult> {
        self.results.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use tempfile::tempdir;

    fn wait_for<T>(mut poll: impl FnMut() -> Vec<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(item) = poll().into_iter().next() {
                return item;
            }
            assert!(Instant::now() < deadline, "worker produced no result");
            thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn copy_names_count_up_before_the_extension() {
        let name = OsStr::new("photo.jpg");
        assert_eq!(copy_name(name, 1), "photo-copy.jpg");
        assert_eq!(copy_name(name, 2), "photo-copy2.jpg");
        assert_eq!(copy_name(name, 10), "photo-copy10.jpg");
        assert_eq!(
            copy_name(OsStr::new("archive.tar.gz"), 1),
            "archive.tar-copy.gz"
        );
        assert_eq!(copy_name(OsStr::new("README"), 1), "README-copy");
        assert_eq!(copy_name(OsStr::new(".hidden"), 1), ".hidden-copy");
    }

    #[test]
    fn pasting_into_the_same_folder_counts_copies_up() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("clip.mp4");
        fs::write(&source, b"original").unwrap();

        let first = paste_file(&source, temp.path()).unwrap();
        let second = paste_file(&source, temp.path()).unwrap();
        let third = paste_file(&source, temp.path()).unwrap();

        assert_eq!(first, temp.path().join("clip-copy.mp4"));
        assert_eq!(second, temp.path().join("clip-copy2.mp4"));
        assert_eq!(third, temp.path().join("clip-copy3.mp4"));
        for copy in [&first, &second, &third] {
            assert_eq!(fs::read(copy).unwrap(), b"original");
        }
        assert_eq!(fs::read(&source).unwrap(), b"original");
    }

    #[test]
    fn pasting_fills_the_first_free_copy_name() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("a.png");
        fs::write(&source, b"new").unwrap();
        fs::write(temp.path().join("a-copy2.png"), b"taken").unwrap();

        assert_eq!(
            paste_file(&source, temp.path()).unwrap(),
            temp.path().join("a-copy.png")
        );
        assert_eq!(
            paste_file(&source, temp.path()).unwrap(),
            temp.path().join("a-copy3.png")
        );
        assert_eq!(fs::read(temp.path().join("a-copy2.png")).unwrap(), b"taken");
    }

    #[test]
    fn pasting_into_another_folder_keeps_a_free_name() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("a.png");
        fs::write(&source, b"data").unwrap();
        let other = temp.path().join("other");
        fs::create_dir(&other).unwrap();

        assert_eq!(paste_file(&source, &other).unwrap(), other.join("a.png"));
        assert_eq!(
            paste_file(&source, &other).unwrap(),
            other.join("a-copy.png")
        );
    }

    #[cfg(unix)]
    #[test]
    fn pasting_never_overwrites_a_dangling_symlink() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("a.png");
        fs::write(&source, b"data").unwrap();
        let other = temp.path().join("other");
        fs::create_dir(&other).unwrap();
        std::os::unix::fs::symlink(temp.path().join("missing"), other.join("a.png")).unwrap();

        assert_eq!(
            paste_file(&source, &other).unwrap(),
            other.join("a-copy.png")
        );
        assert!(!temp.path().join("missing").exists());
    }

    #[test]
    fn pasting_a_missing_file_or_a_folder_fails_without_leaving_a_copy() {
        let temp = tempdir().unwrap();
        let folder = temp.path().join("folder");
        fs::create_dir(&folder).unwrap();

        assert!(paste_file(&temp.path().join("gone.jpg"), temp.path()).is_err());
        assert!(paste_file(&folder, temp.path()).is_err());
        let names: Vec<_> = fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![OsString::from("folder")]);
    }

    #[test]
    fn paster_reports_each_copy() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("a.jpg");
        fs::write(&source, b"data").unwrap();
        let paster = FilePaster::new(|| {});

        paster.paste(source.clone(), temp.path().to_path_buf());
        let result = wait_for(|| paster.drain());

        assert_eq!(result.source, source);
        assert_eq!(result.result, Ok(temp.path().join("a-copy.jpg")));
    }

    #[test]
    fn image_clipboard_writes_the_full_resolution_image() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("wide.png");
        image::RgbaImage::from_pixel(300, 20, image::Rgba([1, 2, 3, 255]))
            .save(&path)
            .unwrap();
        let (written_tx, written) = flume::unbounded();
        let clipboard = ImageClipboard::new(
            Box::new(move |image| {
                written_tx.send(image.clone()).unwrap();
                Ok(())
            }),
            || {},
        );

        let generation = clipboard.copy(path);
        let result = wait_for(|| clipboard.drain());

        assert_eq!(result.generation, generation);
        assert_eq!(result.result, Ok((300, 20)));
        let image = written.try_recv().unwrap();
        assert_eq!(image.dimensions(), (300, 20));
        assert_eq!(image.get_pixel(0, 0), &image::Rgba([1, 2, 3, 255]));
    }

    #[test]
    fn image_clipboard_reports_undecodable_files() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("broken.png");
        fs::write(&path, b"not a png").unwrap();
        let clipboard = ImageClipboard::new(Box::new(|_| panic!("nothing to write")), || {});

        clipboard.copy(path);
        let result = wait_for(|| clipboard.drain());

        assert!(result.result.is_err());
    }
}
