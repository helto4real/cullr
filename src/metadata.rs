use std::{
    fs::File,
    io::BufReader,
    path::Path,
    time::{Duration, SystemTime},
};

use anyhow::{Context, Result, anyhow};
use exif::{In, Reader, Tag, Value};
use image::ImageReader;
use time::{PrimitiveDateTime, macros::format_description};

use crate::state::MediaEntry;

/// Time sorting must never turn a metadata lookup into an unbounded read of a
/// large TIFF/RAW container. Larger files fall back to filesystem timestamps.
const MAX_SORT_EXIF_SOURCE_BYTES: u64 = 64 * 1024 * 1024;

pub fn enrich_entry(entry: &mut MediaEntry) {
    enrich_entry_cancellable(entry, &|| false);
}

pub(crate) fn enrich_entry_cancellable(entry: &mut MediaEntry, cancelled: &impl Fn() -> bool) {
    if cancelled() {
        return;
    }
    if !entry.media_kind.is_image() {
        entry.dimensions_attempted = true;
        entry.exif_attempted = true;
        return;
    }

    if entry.dimensions.is_none() && !entry.dimensions_attempted {
        entry.dimensions_attempted = true;
        if let Ok((width, height)) = read_image_dimensions(&entry.path) {
            entry.dimensions = Some((width, height));
        }
    }

    if cancelled() {
        return;
    }
    if (entry.exif_date.is_none() || entry.exif_orientation.is_none()) && !entry.exif_attempted {
        entry.exif_attempted = true;
        if let Ok(exif) = read_exif_metadata(&entry.path) {
            entry.exif_date = entry.exif_date.or(exif.date);
            entry.exif_orientation = entry.exif_orientation.or(exif.orientation);
        }
    }
}

pub fn enrich_entries_for_time_sort(entries: &mut [MediaEntry]) {
    let completed = enrich_entries_for_time_sort_cancellable(entries, &|| false);
    debug_assert!(completed, "cancellation is disabled");
}

pub(crate) fn enrich_entries_for_time_sort_cancellable(
    entries: &mut [MediaEntry],
    cancelled: &impl Fn() -> bool,
) -> bool {
    for entry in entries {
        if cancelled() {
            return false;
        }
        if !entry.media_kind.is_image() {
            entry.exif_attempted = true;
            continue;
        }
        if entry.exif_date.is_none() && !entry.exif_attempted {
            entry.exif_attempted = true;
            if let Ok(exif) = read_exif_metadata_for_sort(&entry.path) {
                entry.exif_date = exif.date;
                entry.exif_orientation = entry.exif_orientation.or(exif.orientation);
            }
        }
    }
    !cancelled()
}

fn read_image_dimensions(path: &Path) -> Result<(u32, u32)> {
    ImageReader::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to detect image format for {}", path.display()))?
        .into_dimensions()
        .with_context(|| format!("failed to read image dimensions for {}", path.display()))
}

pub fn apply_orientation(
    image: image::DynamicImage,
    orientation: Option<u16>,
) -> image::DynamicImage {
    match orientation.unwrap_or(1) {
        2 => image.fliph(),
        3 => image.rotate180(),
        4 => image.flipv(),
        5 => image.rotate90().fliph(),
        6 => image.rotate90(),
        7 => image.rotate270().fliph(),
        8 => image.rotate270(),
        _ => image,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ExifMetadata {
    pub date: Option<SystemTime>,
    pub orientation: Option<u16>,
}

pub fn read_exif_metadata(path: &Path) -> Result<ExifMetadata> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let exif = Reader::new().read_from_container(&mut reader)?;

    let orientation = exif
        .get_field(Tag::Orientation, In::PRIMARY)
        .and_then(|field| field.value.get_uint(0))
        .and_then(|value| u16::try_from(value).ok())
        .filter(|value| (1..=8).contains(value));

    let date = exif
        .get_field(Tag::DateTimeOriginal, In::PRIMARY)
        .and_then(|field| ascii_value(&field.value))
        .and_then(parse_exif_datetime);

    Ok(ExifMetadata { date, orientation })
}

fn read_exif_metadata_for_sort(path: &Path) -> Result<ExifMetadata> {
    let file_len = path.metadata()?.len();
    if file_len > MAX_SORT_EXIF_SOURCE_BYTES {
        return Err(anyhow!(
            "skipping EXIF time sort for {} byte source",
            file_len
        ));
    }
    read_exif_metadata(path)
}

pub fn effective_date(entry: &MediaEntry) -> Option<SystemTime> {
    entry.exif_date.or(entry.created).or(entry.modified)
}

fn ascii_value(value: &Value) -> Option<String> {
    match value {
        Value::Ascii(values) => values
            .first()
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .map(|value| value.trim_matches(char::from(0)).trim().to_owned()),
        _ => None,
    }
}

fn parse_exif_datetime(value: String) -> Option<SystemTime> {
    let format = format_description!("[year]:[month]:[day] [hour]:[minute]:[second]");
    let parsed = PrimitiveDateTime::parse(&value, &format).ok()?;
    let timestamp = parsed.assume_utc().unix_timestamp();
    if timestamp >= 0 {
        Some(SystemTime::UNIX_EPOCH + Duration::from_secs(timestamp as u64))
    } else {
        SystemTime::UNIX_EPOCH.checked_sub(Duration::from_secs(timestamp.unsigned_abs()))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::state::{ImageKind, MediaKind, SortMode};
    use std::{ffi::OsString, fs::File, path::PathBuf};

    #[test]
    fn exif_datetime_parses() {
        assert!(parse_exif_datetime("2026:06:24 12:34:56".to_owned()).is_some());
    }

    #[test]
    fn effective_date_prefers_exif() {
        let exif = SystemTime::UNIX_EPOCH + Duration::from_secs(30);
        let created = SystemTime::UNIX_EPOCH + Duration::from_secs(10);
        let entry = MediaEntry {
            path: PathBuf::from("a.jpg"),
            file_name: OsString::from("a.jpg"),
            display_name: "a.jpg".to_owned(),
            extension: Some("jpg".to_owned()),
            file_len: 0,
            created: Some(created),
            modified: None,
            discovered_order: 0,
            dimensions: None,
            media_kind: MediaKind::Image(ImageKind::Jpeg),
            exif_date: Some(exif),
            exif_orientation: None,
            dimensions_attempted: false,
            exif_attempted: true,
        };

        assert_eq!(effective_date(&entry), Some(exif));
        let _ = SortMode::Newest;
    }

    #[test]
    fn dimensions_use_image_content_before_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("actually_jpeg.png");
        write_jpeg(&path, 24, 12);
        let mut entry = MediaEntry {
            path: path.clone(),
            file_name: OsString::from("actually_jpeg.png"),
            display_name: "actually_jpeg.png".to_owned(),
            extension: Some("png".to_owned()),
            file_len: path.metadata().unwrap().len(),
            created: None,
            modified: None,
            discovered_order: 0,
            dimensions: None,
            media_kind: MediaKind::Image(ImageKind::Png),
            exif_date: None,
            exif_orientation: None,
            dimensions_attempted: false,
            exif_attempted: false,
        };

        enrich_entry(&mut entry);

        assert_eq!(entry.dimensions, Some((24, 12)));
    }

    #[test]
    fn time_sort_skips_exif_for_oversized_sources() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.tiff");
        let file = File::create(&path).unwrap();
        file.set_len(MAX_SORT_EXIF_SOURCE_BYTES + 1).unwrap();

        let error = read_exif_metadata_for_sort(&path).unwrap_err();

        assert!(error.to_string().contains("skipping EXIF time sort"));
    }

    #[test]
    fn capture_time_is_read_from_exif() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dated.jpg");
        write_jpeg_with_capture_time(&path, "2020:01:02 03:04:05");
        let exif = read_exif_metadata(&path).unwrap();
        assert_eq!(
            exif.date,
            parse_exif_datetime("2020:01:02 03:04:05".to_owned())
        );
    }

    /// A small JPEG whose EXIF says it was captured at `datetime`.
    pub(crate) fn write_jpeg_with_capture_time(path: &Path, datetime: &str) {
        use exif::experimental::Writer;
        let field = exif::Field {
            tag: Tag::DateTimeOriginal,
            ifd_num: In::PRIMARY,
            value: Value::Ascii(vec![datetime.as_bytes().to_vec()]),
        };
        let mut writer = Writer::new();
        writer.push_field(&field);
        let mut tiff = std::io::Cursor::new(Vec::new());
        writer.write(&mut tiff, false).unwrap();
        let image = image::RgbImage::new(4, 4);
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode_image(&image)
            .unwrap();
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(tiff.get_ref());
        let mut bytes = jpeg[..2].to_vec();
        bytes.extend_from_slice(&[0xFF, 0xE1]);
        bytes.extend_from_slice(&u16::try_from(app1.len() + 2).unwrap().to_be_bytes());
        bytes.extend_from_slice(&app1);
        bytes.extend_from_slice(&jpeg[2..]);
        std::fs::write(path, bytes).unwrap();
    }

    fn write_jpeg(path: &Path, width: u32, height: u32) {
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % u8::MAX as u32) as u8, (y % u8::MAX as u32) as u8, 200])
        });
        let mut file = File::create(path).unwrap();
        image::codecs::jpeg::JpegEncoder::new(&mut file)
            .encode_image(&image)
            .unwrap();
    }
}
