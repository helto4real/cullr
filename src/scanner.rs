use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};

use crate::{
    sorter::NameOrder,
    state::{MediaEntry, MediaKind},
};

const MPEG_TS_PACKET_SIZE: usize = 188;
const MPEG_TS_PROBE_PACKETS: usize = 3;
const MPEG_TS_PROBE_BYTES: usize = MPEG_TS_PACKET_SIZE * MPEG_TS_PROBE_PACKETS;
const MPEG_TS_SYNC_BYTE: u8 = 0x47;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanOptions {
    pub root: PathBuf,
    pub recursive: bool,
    pub include_hidden: bool,
    pub extensions: Vec<String>,
}

/// The order a folder walk visits names in. [`WalkOrder::Ascending`] emits
/// entries in [`NameOrder`] path order and [`WalkOrder::Descending`] in exactly
/// the reverse, so either name sort can be streamed without reordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkOrder {
    Ascending,
    Descending,
}

/// Receives what a scan finds, in walk order.
pub(crate) trait ScanSink {
    /// A folder was opened for listing. The root is reported first, as soon as
    /// it is known to be readable, before any of its entries.
    fn directory(&mut self, path: &Path);
    /// A media file, with `discovered_order` set to its position in the walk.
    fn entry(&mut self, entry: MediaEntry);
}

/// Everything a completed directory scan found.
#[derive(Debug, Default)]
pub struct ScanOutput {
    pub entries: Vec<MediaEntry>,
    /// Every folder the walk listed, root included. Live watching registers
    /// exactly these, so hidden folders and symlinked trees the scan skips
    /// are never watched.
    pub directories: Vec<PathBuf>,
}

impl ScanSink for ScanOutput {
    fn directory(&mut self, path: &Path) {
        self.directories.push(path.to_path_buf());
    }

    fn entry(&mut self, entry: MediaEntry) {
        self.entries.push(entry);
    }
}

pub fn scan_directory(opts: ScanOptions) -> Result<Vec<MediaEntry>> {
    scan_directory_cancellable(&opts, None, &|| false)
        .map(|output| output.expect("a scan with cancellation disabled cannot be cancelled"))
        .map(|output| output.entries)
}

pub(crate) fn scan_directory_cancellable(
    opts: &ScanOptions,
    locale: Option<&str>,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<ScanOutput>> {
    let mut output = ScanOutput::default();
    let order = NameOrder::new(locale);
    let completed = walk_directory(opts, WalkOrder::Ascending, &order, cancelled, &mut output)?;
    Ok(completed.then_some(output))
}

pub fn scan_files(paths: &[PathBuf], extensions: &[String]) -> Result<Vec<MediaEntry>> {
    scan_files_cancellable(paths, extensions, &|| false)
        .map(|entries| entries.expect("a scan with cancellation disabled cannot be cancelled"))
}

pub(crate) fn scan_files_cancellable(
    paths: &[PathBuf],
    extensions: &[String],
    cancelled: &impl Fn() -> bool,
) -> Result<Option<Vec<MediaEntry>>> {
    let mut entries = Vec::new();
    let completed = stream_files(paths, extensions, cancelled, &mut |entry| {
        entries.push(entry)
    });
    Ok(completed.then_some(entries))
}

/// Scan explicitly named files in argument order. Unlike a folder walk this
/// inspects each path with `symlink_metadata`, because the caller names it.
pub(crate) fn stream_files(
    paths: &[PathBuf],
    extensions: &[String],
    cancelled: &impl Fn() -> bool,
    sink: &mut impl FnMut(MediaEntry),
) -> bool {
    let extensions = extension_set(extensions);
    let mut discovered_order = 0;
    for path in paths {
        if cancelled() {
            return false;
        }
        if let Some(mut entry) = build_entry(path.clone(), &extensions) {
            entry.discovered_order = discovered_order;
            discovered_order += 1;
            sink(entry);
        }
    }
    !cancelled()
}

/// Walk `opts.root` depth-first, listing each folder's media files and then
/// its subfolders, both in `order`. Names are filtered by extension and by the
/// directory entry's own file type before any `stat`, and only media
/// candidates are stat'ed, in walk order while they are emitted, so even one
/// huge folder streams. Hidden names (unless included) and symlinks are
/// skipped. Only the root's own listing failing is an error.
///
/// The walk is serial on the calling thread on purpose: scans already run on
/// their own worker, and fanning out across Rayon's global pool would let a
/// recursive scan of a slow or encrypted volume starve the UI and other
/// applications. A small dedicated pool that stat'ed folders' media while the
/// walk listed the next ones was measured and dropped: on a warm cache it was
/// slower (median 63-72 ms against 53 ms for 100,000 files in 2,000 folders)
/// and delayed the first streamed entry about fivefold. Its possible gain on
/// a cold cache could not be measured.
///
/// Returns `Ok(false)` if `cancelled` interrupted the walk.
pub(crate) fn walk_directory(
    opts: &ScanOptions,
    order: WalkOrder,
    names: &NameOrder,
    cancelled: &impl Fn() -> bool,
    sink: &mut impl ScanSink,
) -> Result<bool> {
    if cancelled() {
        return Ok(false);
    }
    let extensions = extension_set(&opts.extensions);
    let root = fs::read_dir(&opts.root)
        .with_context(|| format!("failed to read {}", opts.root.display()))?;
    sink.directory(&opts.root);

    enum Task {
        Visit(PathBuf),
        Emit(Vec<Candidate>),
    }
    let mut discovered_order = 0usize;
    let mut stack = Vec::new();
    let mut opened = Some(root);
    loop {
        let (directory, read_dir) = match opened.take() {
            Some(read_dir) => (opts.root.clone(), read_dir),
            None => match stack.pop() {
                None => break,
                Some(Task::Emit(files)) => {
                    if !emit(files, &mut discovered_order, cancelled, sink) {
                        return Ok(false);
                    }
                    continue;
                }
                Some(Task::Visit(directory)) => match fs::read_dir(&directory) {
                    Ok(read_dir) => {
                        sink.directory(&directory);
                        (directory, read_dir)
                    }
                    Err(error) => {
                        tracing::warn!(
                            path = %directory.display(),
                            %error,
                            "skipping unreadable folder"
                        );
                        continue;
                    }
                },
            },
        };
        let Some(Listing { files, directories }) = list_directory(
            &directory,
            read_dir,
            opts,
            &extensions,
            names,
            order,
            cancelled,
        ) else {
            return Ok(false);
        };
        // Subfolders go on the stack so that the next one in walk order is
        // popped first. Ascending emits this folder's files now, before its
        // subfolders; descending emits them after all of its subfolders.
        match order {
            WalkOrder::Ascending => {
                if !emit(files, &mut discovered_order, cancelled, sink) {
                    return Ok(false);
                }
            }
            WalkOrder::Descending => stack.push(Task::Emit(files)),
        }
        stack.extend(directories.into_iter().rev().map(Task::Visit));
    }
    Ok(!cancelled())
}

/// A name that passed the extension and file-type filters. Its metadata is
/// read only when it is emitted.
struct Candidate {
    dir_entry: fs::DirEntry,
    name: OsString,
    extension: String,
}

struct Listing {
    /// Media candidates in walk order.
    files: Vec<Candidate>,
    /// Subfolders to visit, in walk order. Empty for a flat scan.
    directories: Vec<PathBuf>,
}

fn emit(
    files: Vec<Candidate>,
    discovered_order: &mut usize,
    cancelled: &impl Fn() -> bool,
    sink: &mut impl ScanSink,
) -> bool {
    for candidate in files {
        if cancelled() {
            return false;
        }
        let path = candidate.dir_entry.path();
        // Relative to the still-open directory, so no path walk.
        let metadata = match candidate.dir_entry.metadata() {
            Ok(value) => value,
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "skipping unreadable file metadata");
                continue;
            }
        };
        if let Some(mut entry) =
            entry_from_metadata(path, candidate.name, candidate.extension, &metadata)
        {
            entry.discovered_order = *discovered_order;
            *discovered_order += 1;
            sink.entry(entry);
        }
    }
    true
}

fn list_directory(
    directory: &Path,
    read_dir: fs::ReadDir,
    opts: &ScanOptions,
    extensions: &HashSet<String>,
    names: &NameOrder,
    order: WalkOrder,
    cancelled: &impl Fn() -> bool,
) -> Option<Listing> {
    let mut files = Vec::new();
    let mut directories = Vec::new();
    for dir_entry in read_dir {
        if cancelled() {
            return None;
        }
        let dir_entry = match dir_entry {
            Ok(value) => value,
            Err(error) => {
                tracing::warn!(path = %directory.display(), %error, "skipping unreadable directory entry");
                continue;
            }
        };
        let name = dir_entry.file_name();
        if !opts.include_hidden && is_hidden_name(&name) {
            continue;
        }
        // Cheapest test first: most names in a large tree are not media, and
        // a name's extension costs no system call at all.
        let extension = media_extension(&name, extensions);
        if extension.is_none() && !opts.recursive {
            continue;
        }
        // The directory entry usually carries its type (d_type), so this
        // normally costs no system call either.
        let file_type = match dir_entry.file_type() {
            Ok(value) => value,
            Err(error) => {
                tracing::warn!(path = %dir_entry.path().display(), %error, "skipping entry of unknown type");
                continue;
            }
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if opts.recursive {
                directories.push(dir_entry.path());
            }
            continue;
        }
        if let Some(extension) = extension
            && file_type.is_file()
        {
            files.push(Candidate {
                dir_entry,
                name,
                extension,
            });
        }
    }
    if cancelled() {
        return None;
    }
    let direction = |ordering: std::cmp::Ordering| match order {
        WalkOrder::Ascending => ordering,
        WalkOrder::Descending => ordering.reverse(),
    };
    files.sort_by(|a, b| direction(names.compare_names(&a.name, &b.name)));
    directories.sort_by(|a, b| {
        direction(names.compare_names(
            a.file_name().unwrap_or_default(),
            b.file_name().unwrap_or_default(),
        ))
    });
    Some(Listing { files, directories })
}

/// The lowercase extension of `name` if it is one of `extensions`.
fn media_extension(name: &OsStr, extensions: &HashSet<String>) -> Option<String> {
    let extension = Path::new(name).extension()?.to_str()?;
    let extension = extension.to_ascii_lowercase();
    extensions.contains(&extension).then_some(extension)
}

fn build_entry(path: PathBuf, extensions: &HashSet<String>) -> Option<MediaEntry> {
    let name = path.file_name()?.to_owned();
    let extension = media_extension(&name, extensions)?;
    let metadata = match fs::symlink_metadata(&path) {
        Ok(value) => value,
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "skipping unreadable file metadata");
            return None;
        }
    };
    let file_type = metadata.file_type();
    if file_type.is_symlink() || !file_type.is_file() {
        return None;
    }
    entry_from_metadata(path, name, extension, &metadata)
}

fn entry_from_metadata(
    path: PathBuf,
    file_name: OsString,
    extension: String,
    metadata: &fs::Metadata,
) -> Option<MediaEntry> {
    let media_kind = MediaKind::from_extension(Some(&extension))?;
    if extension == "ts" && !looks_like_plain_mpeg_ts(&path, metadata.len()) {
        return None;
    }
    let display_name = file_name.to_string_lossy().into_owned();
    Some(MediaEntry {
        path,
        file_name,
        display_name,
        extension: Some(extension),
        file_len: metadata.len(),
        created: metadata.created().ok(),
        modified: metadata.modified().ok(),
        discovered_order: 0,
        dimensions: None,
        media_kind,
        exif_date: None,
        exif_orientation: None,
        dimensions_attempted: false,
        exif_attempted: false,
    })
}

fn extension_set(extensions: &[String]) -> HashSet<String> {
    extensions
        .iter()
        .map(|ext| ext.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|ext| !ext.is_empty())
        .collect()
}

/// Whether an ambiguous `.ts` file is an MPEG transport stream rather than,
/// say, TypeScript source. Files too short to hold the probed packets are
/// rejected without being opened.
pub(crate) fn looks_like_plain_mpeg_ts(path: &Path, file_len: u64) -> bool {
    if file_len < MPEG_TS_PROBE_BYTES as u64 {
        return false;
    }
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "skipping unreadable transport stream probe");
            return false;
        }
    };

    let mut bytes = Vec::with_capacity(MPEG_TS_PROBE_BYTES);
    if let Err(error) = file
        .by_ref()
        .take(MPEG_TS_PROBE_BYTES as u64)
        .read_to_end(&mut bytes)
    {
        tracing::warn!(path = %path.display(), %error, "skipping failed transport stream probe");
        return false;
    }

    has_mpeg_ts_sync_pattern(&bytes)
}

fn has_mpeg_ts_sync_pattern(bytes: &[u8]) -> bool {
    bytes.len() >= MPEG_TS_PROBE_BYTES
        && (0..MPEG_TS_PROBE_PACKETS)
            .all(|packet| bytes[packet * MPEG_TS_PACKET_SIZE] == MPEG_TS_SYNC_BYTE)
}

pub(crate) fn is_hidden_name(name: &OsStr) -> bool {
    name.as_encoded_bytes().first() == Some(&b'.')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tempfile::tempdir;

    fn touch(path: &Path) {
        fs::write(path, b"not actually decoded").unwrap();
    }

    fn write_typescript(path: &Path) {
        fs::write(path, "export const value = 42;\n".repeat(40)).unwrap();
    }

    fn write_mpeg_ts(path: &Path) {
        let mut bytes = vec![0; MPEG_TS_PROBE_BYTES];
        for offset in (0..bytes.len()).step_by(MPEG_TS_PACKET_SIZE) {
            bytes[offset] = MPEG_TS_SYNC_BYTE;
        }
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn non_recursive_excludes_subfolders() {
        let temp = tempdir().unwrap();
        fs::create_dir(temp.path().join("nested")).unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("nested").join("b.jpg"));

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        })
        .unwrap();

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].display_name, "a.jpg");
    }

    #[test]
    fn recursive_includes_subfolders() {
        let temp = tempdir().unwrap();
        fs::create_dir(temp.path().join("nested")).unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("nested").join("b.jpg"));

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: true,
            include_hidden: false,
            extensions: vec!["jpg".to_owned()],
        })
        .unwrap();

        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn recursive_scan_stops_cooperatively_when_cancelled() {
        let temp = tempdir().unwrap();
        fs::create_dir(temp.path().join("nested")).unwrap();
        touch(&temp.path().join("a.jpg"));
        touch(&temp.path().join("nested").join("b.jpg"));
        let checks = Cell::new(0);
        let cancelled = || {
            let next = checks.get() + 1;
            checks.set(next);
            next >= 3
        };

        let entries = scan_directory_cancellable(
            &ScanOptions {
                root: temp.path().to_path_buf(),
                recursive: true,
                include_hidden: false,
                extensions: vec!["jpg".to_owned()],
            },
            None,
            &cancelled,
        )
        .unwrap();

        assert!(entries.is_none());
        assert!(checks.get() >= 3);
    }

    /// A nested tree whose names mix case, accents and non-Latin scripts.
    /// No two names differ only by case, so it also builds on
    /// case-insensitive filesystems.
    fn mixed_name_tree(root: &Path) {
        for folder in [
            "",
            "b",
            "Banana",
            "Äpple",
            "apple",
            "zeta/inner",
            "Zulu",
            "ö",
            "日本",
            "a b",
        ] {
            fs::create_dir_all(root.join(folder)).unwrap();
        }
        for (folder, files) in [
            (
                "",
                &["z.jpg", "A.jpg", "b.jpg", "é.jpg", "e.jpg", "Ö.png"][..],
            ),
            ("b", &["2.jpg", "10.jpg", "1.jpg"][..]),
            ("Banana", &["x.jpg"][..]),
            ("Äpple", &["Ä.jpg", "a.jpg"][..]),
            ("apple", &["b.jpg"][..]),
            ("zeta", &["top.jpg"][..]),
            ("zeta/inner", &["deep.jpg", "Echo.jpg"][..]),
            ("Zulu", &["z.jpg"][..]),
            ("ö", &["ü.jpg"][..]),
            ("日本", &["写真.jpg"][..]),
            ("a b", &["c d.jpg"][..]),
        ] {
            for file in files {
                touch(&root.join(folder).join(file));
            }
        }
        touch(&root.join("zeta").join("notes.txt"));
    }

    fn walk(root: &Path, order: WalkOrder, locale: Option<&str>) -> ScanOutput {
        let mut output = ScanOutput::default();
        let completed = walk_directory(
            &ScanOptions {
                root: root.to_path_buf(),
                recursive: true,
                include_hidden: false,
                extensions: vec!["jpg".to_owned(), "png".to_owned()],
            },
            order,
            &NameOrder::new(locale),
            &|| false,
            &mut output,
        )
        .unwrap();
        assert!(completed);
        output
    }

    #[test]
    fn streamed_walk_order_equals_the_name_sort() {
        let temp = tempdir().unwrap();
        mixed_name_tree(temp.path());

        for locale in [None, Some("en"), Some("sv"), Some("ja")] {
            for (order, mode) in [
                (WalkOrder::Ascending, crate::state::SortMode::NameAsc),
                (WalkOrder::Descending, crate::state::SortMode::NameDesc),
            ] {
                let streamed = walk(temp.path(), order, locale).entries;
                assert_eq!(streamed.len(), 20);
                let orders = streamed
                    .iter()
                    .map(|entry| entry.discovered_order)
                    .collect::<Vec<_>>();
                assert_eq!(orders, (0..streamed.len()).collect::<Vec<_>>());
                let mut sorted = streamed.clone();
                sorted.reverse();
                crate::sorter::sort_entries(&mut sorted, mode, locale);
                let paths = |entries: &[MediaEntry]| {
                    entries
                        .iter()
                        .map(|entry| entry.path.clone())
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    paths(&streamed),
                    paths(&sorted),
                    "{order:?} walk with locale {locale:?}"
                );
            }
        }
    }

    #[test]
    fn walk_lists_a_folders_files_before_its_subfolders() {
        let temp = tempdir().unwrap();
        mixed_name_tree(temp.path());

        let streamed = walk(temp.path(), WalkOrder::Ascending, Some("en"));
        let relative = streamed
            .entries
            .iter()
            .map(|entry| {
                entry
                    .path
                    .strip_prefix(temp.path())
                    .unwrap()
                    .to_string_lossy()
                    .replace(std::path::MAIN_SEPARATOR, "/")
            })
            .collect::<Vec<_>>();

        assert_eq!(
            &relative[..6],
            ["A.jpg", "b.jpg", "e.jpg", "é.jpg", "Ö.png", "z.jpg"]
        );
        assert_eq!(&relative[6..8], ["a b/c d.jpg", "apple/b.jpg"]);
        assert!(
            relative.iter().position(|p| p == "zeta/top.jpg").unwrap()
                < relative
                    .iter()
                    .position(|p| p == "zeta/inner/deep.jpg")
                    .unwrap()
        );
        assert_eq!(streamed.directories[0], temp.path());
        assert_eq!(streamed.directories.len(), 11);
    }

    #[test]
    fn walk_skips_hidden_folders_and_symlinks_and_reports_listed_folders() {
        let temp = tempdir().unwrap();
        let root = temp.path().join("root");
        fs::create_dir_all(root.join(".hidden")).unwrap();
        fs::create_dir_all(root.join("shown")).unwrap();
        touch(&root.join(".hidden").join("a.jpg"));
        touch(&root.join("shown").join("b.jpg"));
        #[cfg(unix)]
        {
            let outside = temp.path().join("outside");
            fs::create_dir_all(&outside).unwrap();
            touch(&outside.join("c.jpg"));
            std::os::unix::fs::symlink(&outside, root.join("linked")).unwrap();
            std::os::unix::fs::symlink(outside.join("c.jpg"), root.join("link.jpg")).unwrap();
        }

        let output = walk(&root, WalkOrder::Ascending, None);

        assert_eq!(
            output
                .entries
                .iter()
                .map(|entry| entry.display_name.as_str())
                .collect::<Vec<_>>(),
            ["b.jpg"]
        );
        assert_eq!(output.directories, [root.clone(), root.join("shown")]);
    }

    #[test]
    fn an_unreadable_root_is_an_error_but_nothing_is_emitted() {
        let temp = tempdir().unwrap();
        let mut output = ScanOutput::default();
        let error = walk_directory(
            &ScanOptions {
                root: temp.path().join("missing"),
                recursive: true,
                include_hidden: false,
                extensions: vec!["jpg".to_owned()],
            },
            WalkOrder::Ascending,
            &NameOrder::new(None),
            &|| false,
            &mut output,
        )
        .unwrap_err();

        assert!(error.to_string().contains("failed to read"));
        assert!(output.directories.is_empty());
    }

    #[test]
    fn short_ts_files_are_rejected_without_being_opened() {
        let temp = tempdir().unwrap();
        let short = temp.path().join("short.ts");
        fs::write(&short, [MPEG_TS_SYNC_BYTE; MPEG_TS_PROBE_BYTES - 1]).unwrap();

        assert!(!looks_like_plain_mpeg_ts(
            &short,
            MPEG_TS_PROBE_BYTES as u64 - 1
        ));
        // The length is trusted: a short length never opens the file.
        assert!(!looks_like_plain_mpeg_ts(
            &temp.path().join("missing.ts"),
            10
        ));
    }

    #[test]
    fn hidden_handling_and_extension_filter_work() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join(".hidden.jpg"));
        touch(&temp.path().join("visible.png"));
        touch(&temp.path().join("ignored.txt"));

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["png".to_owned(), "jpg".to_owned()],
        })
        .unwrap();

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].display_name, "visible.png");
    }

    #[test]
    fn scans_mixed_image_and_video_extensions() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join("image.jpg"));
        touch(&temp.path().join("clip.mp4"));
        touch(&temp.path().join("ignored.txt"));

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["jpg".to_owned(), "mp4".to_owned(), "txt".to_owned()],
        })
        .unwrap();

        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|entry| entry.media_kind.is_image()));
        assert!(entries.iter().any(|entry| entry.media_kind.is_video()));
    }

    #[test]
    fn scan_directory_skips_typescript_files_but_accepts_mpeg_ts() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("code.ts");
        let video = temp.path().join("clip.ts");
        write_typescript(&source);
        write_mpeg_ts(&video);

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["ts".to_owned()],
        })
        .unwrap();

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path, video);
        assert!(entries[0].media_kind.is_video());
    }

    #[test]
    fn explicit_extensions_still_require_known_media_kind() {
        let temp = tempdir().unwrap();
        touch(&temp.path().join("unknown.custom"));

        let entries = scan_directory(ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: false,
            include_hidden: false,
            extensions: vec!["custom".to_owned()],
        })
        .unwrap();

        assert!(entries.is_empty());
    }

    #[test]
    fn scan_files_uses_only_explicit_paths_and_preserves_order() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        let video = temp.path().join("clip.mp4");
        let ignored = temp.path().join("ignored.jpg");
        touch(&image);
        touch(&video);
        touch(&ignored);

        let entries = scan_files(
            &[video.clone(), image.clone()],
            &["jpg".to_owned(), "mp4".to_owned()],
        )
        .unwrap();

        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.path.clone())
                .collect::<Vec<_>>(),
            vec![video, image]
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
    fn scan_files_applies_extension_filter() {
        let temp = tempdir().unwrap();
        let image = temp.path().join("image.jpg");
        let video = temp.path().join("clip.mp4");
        touch(&image);
        touch(&video);

        let entries = scan_files(&[video, image.clone()], &["jpg".to_owned()]).unwrap();

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path, image);
    }

    #[test]
    fn scan_files_skips_typescript_files_but_accepts_mpeg_ts() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("code.ts");
        let video = temp.path().join("clip.ts");
        write_typescript(&source);
        write_mpeg_ts(&video);

        let entries = scan_files(&[source, video.clone()], &["ts".to_owned()]).unwrap();

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path, video);
        assert!(entries[0].media_kind.is_video());
    }
}

#[cfg(test)]
pub(crate) mod bench {
    use super::*;
    use std::time::Instant;

    /// 2,000 directories (40 x 50), 50 files each: 100,000 files, half media.
    pub(crate) fn build_bench_tree(root: &Path) {
        for top in 0..40 {
            for sub in 0..50 {
                let dir = root.join(format!("d{top:02}")).join(format!("s{sub:02}"));
                fs::create_dir_all(&dir).unwrap();
                for file in 0..25 {
                    fs::write(dir.join(format!("IMG_{file:04}.jpg")), b"x").unwrap();
                    fs::write(dir.join(format!("note_{file:04}.txt")), b"x").unwrap();
                }
            }
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release scanner::bench -- --ignored --nocapture"]
    fn bench_recursive_scan() {
        let temp = tempfile::tempdir().unwrap();
        build_bench_tree(temp.path());
        let opts = ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: true,
            include_hidden: false,
            extensions: crate::cli::default_extensions_for(crate::state::MediaMode::Both),
        };
        let mut times = Vec::new();
        for _ in 0..7 {
            let start = Instant::now();
            let entries = scan_directory(opts.clone()).unwrap();
            times.push(start.elapsed());
            assert_eq!(entries.len(), 50_000);
        }
        times.sort();
        eprintln!(
            "recursive scan of 100k files / 2k dirs: min {:?} median {:?}",
            times[0], times[3]
        );

        // The same walk matching nothing: listing only, no stat at all.
        let mut listing_only = Vec::new();
        for _ in 0..7 {
            let start = Instant::now();
            let entries = scan_directory(ScanOptions {
                extensions: vec!["nomatch".to_owned()],
                ..opts.clone()
            })
            .unwrap();
            listing_only.push(start.elapsed());
            assert!(entries.is_empty());
        }
        listing_only.sort();
        eprintln!("  of which listing (no stat): median {:?}", listing_only[3]);

        struct FirstEntry {
            start: Instant,
            first: Option<std::time::Duration>,
        }
        impl ScanSink for FirstEntry {
            fn directory(&mut self, _: &Path) {}
            fn entry(&mut self, _: MediaEntry) {
                self.first.get_or_insert_with(|| self.start.elapsed());
            }
        }
        let mut sink = FirstEntry {
            start: Instant::now(),
            first: None,
        };
        walk_directory(
            &opts,
            WalkOrder::Ascending,
            &NameOrder::new(None),
            &|| false,
            &mut sink,
        )
        .unwrap();
        eprintln!("  first streamed entry after {:?}", sink.first.unwrap());
    }
}
