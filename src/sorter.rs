use std::{cmp::Ordering, collections::HashMap, ffi::OsStr, path::Path};

use icu::{
    collator::{Collator, CollatorBorrowed, CollatorPreferences, options::CollatorOptions},
    locale::Locale,
};

use crate::{
    metadata::{effective_date, enrich_entries_for_time_sort_cancellable},
    state::{MediaEntry, SortMode},
};

pub fn sort_entries(entries: &mut [MediaEntry], mode: SortMode, locale: Option<&str>) {
    let completed = sort_entries_cancellable(entries, mode, locale, &|| false);
    debug_assert!(completed, "cancellation is disabled");
}

pub(crate) fn sort_entries_cancellable(
    entries: &mut [MediaEntry],
    mode: SortMode,
    locale: Option<&str>,
    cancelled: &impl Fn() -> bool,
) -> bool {
    if cancelled() {
        return false;
    }
    match mode {
        SortMode::Discovered => {
            entries.sort_by_key(|entry| entry.discovered_order);
        }
        SortMode::Newest | SortMode::Oldest => {
            if !enrich_entries_for_time_sort_cancellable(entries, cancelled) {
                return false;
            }
            entries.sort_by(|a, b| compare_time(a, b, mode));
        }
        SortMode::NameAsc | SortMode::NameDesc => {
            NameOrder::new(locale).sort(entries, mode);
        }
    }
    !cancelled()
}

/// Sort by time using only the timestamps already on the entries, reading no
/// EXIF. A fresh scan carries filesystem times only, so this is the fast
/// first pass that background EXIF refinement may later improve.
pub(crate) fn sort_entries_by_known_time(entries: &mut [MediaEntry], mode: SortMode) {
    debug_assert!(is_time_sort(mode));
    entries.sort_by(|a, b| compare_time(a, b, mode));
}

/// Whether `mode` orders by capture or filesystem time.
pub fn is_time_sort(mode: SortMode) -> bool {
    matches!(mode, SortMode::Newest | SortMode::Oldest)
}

/// Whether a scan that walks folders in [`NameOrder`] produces entries already
/// in the final order for `mode`, so a streamed list only ever grows at the end.
pub fn scan_order_is_final(mode: SortMode) -> bool {
    !is_time_sort(mode)
}

pub fn next_time_sort(mode: SortMode) -> SortMode {
    match mode {
        SortMode::Newest => SortMode::Oldest,
        _ => SortMode::Newest,
    }
}

pub fn next_name_sort(mode: SortMode) -> SortMode {
    match mode {
        SortMode::NameAsc => SortMode::NameDesc,
        _ => SortMode::NameAsc,
    }
}

fn compare_time(a: &MediaEntry, b: &MediaEntry, mode: SortMode) -> Ordering {
    let ordering = match (effective_date(a), effective_date(b)) {
        (Some(left), Some(right)) => left.cmp(&right),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => a.discovered_order.cmp(&b.discovered_order),
    };

    match mode {
        SortMode::Newest => ordering
            .reverse()
            .then(a.discovered_order.cmp(&b.discovered_order)),
        SortMode::Oldest => ordering.then(a.discovered_order.cmp(&b.discovered_order)),
        _ => Ordering::Equal,
    }
}

/// The one name ordering shared by the folder walk and by [`sort_entries`]:
/// path order, i.e. folder first and then file name, comparing each path
/// component with the locale's collation. Files of a folder come before the
/// files of its subfolders, so a depth-first walk that lists each folder's
/// files and then descends into its subfolders, both in this order, emits
/// entries already sorted.
pub(crate) struct NameOrder {
    collator: Option<CollatorBorrowed<'static>>,
}

impl NameOrder {
    pub(crate) fn new(locale: Option<&str>) -> Self {
        Self {
            collator: build_collator(locale),
        }
    }

    /// Sort `entries` in path order, reversed for [`SortMode::NameDesc`], with
    /// the scan order breaking exact ties. Each distinct folder
    /// is ranked once, so comparing two entries costs at most one collation
    /// of their file names rather than one per shared path component.
    pub(crate) fn sort(&self, entries: &mut [MediaEntry], mode: SortMode) {
        // Keyed by the raw folder string: hashing a `Path` walks its components.
        let mut folders = entries
            .iter()
            .map(|entry| split_path(&entry.path).0.as_os_str())
            .collect::<Vec<_>>();
        folders.sort_unstable();
        folders.dedup();
        folders.sort_by(|a, b| self.compare_folders(Path::new(a), Path::new(b)));
        let rank = folders
            .iter()
            .enumerate()
            .map(|(rank, folder)| (*folder, rank))
            .collect::<HashMap<_, _>>();
        let keys = entries
            .iter()
            .map(|entry| {
                let (folder, name) = split_path(&entry.path);
                (rank[folder.as_os_str()], name, entry.discovered_order)
            })
            .collect::<Vec<_>>();
        let mut order = (0..entries.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| {
            let (a_folder, a_name, a_order) = keys[a];
            let (b_folder, b_name, b_order) = keys[b];
            let ordering = a_folder
                .cmp(&b_folder)
                .then_with(|| self.compare_names(a_name, b_name))
                .then(a_order.cmp(&b_order));
            match mode {
                SortMode::NameDesc => ordering.reverse(),
                _ => ordering,
            }
        });
        apply_permutation(entries, order);
    }

    /// Compare two file or folder names. Names the collation considers equal
    /// (for example canonically equivalent spellings) fall back to their raw
    /// bytes, so the order is total and the walk and the sort always agree.
    pub(crate) fn compare_names(&self, a: &OsStr, b: &OsStr) -> Ordering {
        if a == b {
            return Ordering::Equal;
        }
        let collated = match (a.to_str(), b.to_str()) {
            (Some(left), Some(right)) => self.compare_strs(left, right),
            _ => self.compare_strs(&a.to_string_lossy(), &b.to_string_lossy()),
        };
        collated.then_with(|| a.as_encoded_bytes().cmp(b.as_encoded_bytes()))
    }

    fn compare_strs(&self, a: &str, b: &str) -> Ordering {
        match &self.collator {
            Some(collator) => collator.compare(a, b),
            None => a.cmp(b),
        }
    }

    /// Path order: the parent folders component by component (an ancestor
    /// folder sorts before its descendants), then the file name. This is the
    /// reference definition; [`NameOrder::sort`] and the folder walk are
    /// tested against it.
    #[cfg(test)]
    pub(crate) fn compare_paths(&self, a: &Path, b: &Path) -> Ordering {
        let (a_folder, a_name) = split_path(a);
        let (b_folder, b_name) = split_path(b);
        self.compare_folders(a_folder, b_folder)
            .then_with(|| self.compare_names(a_name, b_name))
    }

    fn compare_folders(&self, a: &Path, b: &Path) -> Ordering {
        if a.as_os_str() == b.as_os_str() {
            return Ordering::Equal;
        }
        let mut left = a.components();
        let mut right = b.components();
        loop {
            match (left.next(), right.next()) {
                (Some(l), Some(r)) => {
                    let ordering = self.compare_names(l.as_os_str(), r.as_os_str());
                    if ordering != Ordering::Equal {
                        return ordering;
                    }
                }
                (None, Some(_)) => return Ordering::Less,
                (Some(_), None) => return Ordering::Greater,
                (None, None) => return Ordering::Equal,
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn compare_entries(
        &self,
        a: &MediaEntry,
        b: &MediaEntry,
        mode: SortMode,
    ) -> Ordering {
        let ordering = self
            .compare_paths(&a.path, &b.path)
            .then(a.discovered_order.cmp(&b.discovered_order));
        match mode {
            SortMode::NameDesc => ordering.reverse(),
            _ => ordering,
        }
    }
}

/// Reorder `entries` so position `i` holds what was at `order[i]`.
fn apply_permutation(entries: &mut [MediaEntry], mut order: Vec<usize>) {
    // Follow each cycle, swapping elements into place.
    for start in 0..order.len() {
        let mut current = start;
        while order[current] != start {
            let next = order[current];
            entries.swap(current, next);
            order[current] = current;
            current = next;
        }
        order[current] = current;
    }
}

fn split_path(path: &Path) -> (&Path, &OsStr) {
    (
        path.parent().unwrap_or(Path::new("")),
        path.file_name().unwrap_or(path.as_os_str()),
    )
}

fn build_collator(locale: Option<&str>) -> Option<CollatorBorrowed<'static>> {
    let options = CollatorOptions::default();
    let prefs = locale
        .and_then(|value| value.parse::<Locale>().ok())
        .map(CollatorPreferences::from)
        .unwrap_or_default();

    Collator::try_new(prefs, options).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ImageKind, MediaEntry, MediaKind};
    use std::{
        ffi::OsString,
        path::PathBuf,
        time::{Duration, SystemTime},
    };

    fn entry(name: &str, order: usize, modified_secs: Option<u64>) -> MediaEntry {
        MediaEntry {
            path: PathBuf::from(name),
            file_name: OsString::from(name),
            display_name: name.to_owned(),
            extension: Some("jpg".to_owned()),
            file_len: 0,
            created: None,
            modified: modified_secs.map(|secs| SystemTime::UNIX_EPOCH + Duration::from_secs(secs)),
            discovered_order: order,
            dimensions: None,
            media_kind: MediaKind::Image(ImageKind::Jpeg),
            exif_date: None,
            exif_orientation: None,
            dimensions_attempted: false,
            exif_attempted: false,
        }
    }

    #[test]
    fn newest_uses_stable_fallback() {
        let mut entries = vec![entry("a.jpg", 0, Some(1)), entry("b.jpg", 1, Some(5))];

        sort_entries(&mut entries, SortMode::Newest, None);

        assert_eq!(entries[0].display_name, "b.jpg");
    }

    #[test]
    fn name_desc_is_stable() {
        let mut entries = vec![entry("b.jpg", 0, None), entry("a.jpg", 1, None)];

        sort_entries(&mut entries, SortMode::NameDesc, Some("en"));

        assert_eq!(entries[0].display_name, "b.jpg");
    }

    #[test]
    fn name_sort_is_path_order_folder_then_name() {
        let names = [
            "root/b.jpg",
            "root/Sub/a.jpg",
            "root/a.jpg",
            "root/sub/A.jpg",
            "root/Sub/inner/z.jpg",
            "root/Äpple/x.jpg",
            "root/zeta/x.jpg",
        ];
        let mut entries = names
            .iter()
            .enumerate()
            .map(|(order, name)| entry(name, order, None))
            .collect::<Vec<_>>();

        sort_entries(&mut entries, SortMode::NameAsc, Some("en"));
        let sorted = entries
            .iter()
            .map(|entry| entry.path.to_str().unwrap().to_owned())
            .collect::<Vec<_>>();

        // Files of a folder first, then its subfolders, each by collation.
        assert_eq!(
            sorted,
            [
                "root/a.jpg",
                "root/b.jpg",
                "root/Äpple/x.jpg",
                "root/sub/A.jpg",
                "root/Sub/a.jpg",
                "root/Sub/inner/z.jpg",
                "root/zeta/x.jpg",
            ]
        );

        sort_entries(&mut entries, SortMode::NameDesc, Some("en"));
        let reversed = entries
            .iter()
            .map(|entry| entry.path.to_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(reversed, sorted.iter().rev().cloned().collect::<Vec<_>>());
    }

    #[test]
    fn the_ranked_sort_matches_the_entry_comparator() {
        let names = [
            "r/b/2.jpg",
            "r/a.jpg",
            "r/B/1.jpg",
            "r/b/1.jpg",
            "r/é/x.jpg",
            "r/e/x.jpg",
            "r/z.jpg",
            "r/a/b/c.jpg",
            "r/a/b.jpg",
            "s/a.jpg",
            "r/A.jpg",
        ];
        let entries = names
            .iter()
            .enumerate()
            .map(|(order, name)| entry(name, order, None))
            .collect::<Vec<_>>();
        let order = NameOrder::new(Some("en"));
        for mode in [SortMode::NameAsc, SortMode::NameDesc] {
            let mut ranked = entries.clone();
            order.sort(&mut ranked, mode);
            let mut compared = entries.clone();
            compared.sort_by(|a, b| order.compare_entries(a, b, mode));
            assert_eq!(ranked, compared, "{mode:?}");
        }
    }

    #[test]
    fn permutations_are_applied_in_place() {
        let mut entries = (0..6)
            .map(|order| entry(&format!("{order}.jpg"), order, None))
            .collect::<Vec<_>>();
        apply_permutation(&mut entries, vec![3, 0, 4, 1, 5, 2]);
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.discovered_order)
                .collect::<Vec<_>>(),
            [3, 0, 4, 1, 5, 2]
        );
    }

    #[test]
    fn collation_ties_fall_back_to_bytes_so_the_order_is_total() {
        let order = NameOrder::new(Some("en"));
        // NFC and NFD spellings of "é" collate equal but are different names.
        let nfc = OsStr::new("caf\u{e9}.jpg");
        let nfd = OsStr::new("cafe\u{301}.jpg");
        assert_ne!(order.compare_names(nfc, nfd), Ordering::Equal);
        assert_eq!(
            order.compare_names(nfc, nfd),
            order.compare_names(nfd, nfc).reverse()
        );
    }

    #[test]
    fn unicode_names_do_not_panic() {
        let mut entries = vec![entry("å.jpg", 0, None), entry("a.jpg", 1, None)];

        sort_entries(&mut entries, SortMode::NameAsc, Some("sv"));

        assert_eq!(entries.len(), 2);
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "benchmark: cargo test --release sorter::bench -- --ignored --nocapture"]
    fn bench_sorts() {
        let temp = tempfile::tempdir().unwrap();
        crate::scanner::bench::build_bench_tree(temp.path());
        let opts = crate::scanner::ScanOptions {
            root: temp.path().to_path_buf(),
            recursive: true,
            include_hidden: false,
            extensions: crate::cli::default_extensions_for(crate::state::MediaMode::Both),
        };
        let entries = crate::scanner::scan_directory(opts).unwrap();
        for mode in [SortMode::NameAsc, SortMode::Newest] {
            let mut copy = entries.clone();
            // A fixed, scrambled starting order, like an unsorted walk.
            copy.sort_by_key(|entry| (entry.discovered_order * 7919) % 50_021);
            let start = Instant::now();
            sort_entries(&mut copy, mode, None);
            eprintln!(
                "sort {mode:?} of {} entries: {:?}",
                copy.len(),
                start.elapsed()
            );
            if is_time_sort(mode) {
                let mut copy = entries.clone();
                copy.sort_by_key(|entry| (entry.discovered_order * 7919) % 50_021);
                let start = Instant::now();
                sort_entries_by_known_time(&mut copy, mode);
                eprintln!("  by filesystem time only: {:?}", start.elapsed());
            }
        }
    }
}
