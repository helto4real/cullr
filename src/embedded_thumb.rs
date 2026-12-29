//! The small picture that cameras and phones store in a photo's EXIF data.
//!
//! Reading it takes a fraction of a millisecond, against tens for decoding the
//! photo, so it can be shown until the photo's own thumbnail is ready. A wrong
//! picture is worse than none: whatever is unusual about a file gives `None`.
//!
//! Only JPEG files are read. The EXIF reader handles more formats, but may read
//! all of such a file to find the EXIF data.

use std::{
    fs::File,
    io::{BufRead, BufReader, Seek},
    path::Path,
};

use exif::{In, Reader, Tag};
use image::{GrayImage, RgbaImage, imageops};
use turbojpeg::{Decompressor, PixelFormat};

use crate::{decode::oriented_size, metadata::exif_orientation, rotate::orient};

/// Photos have a few dozen segments in front of the picture, or some hundreds
/// if a phone stores a depth map there.
const MAX_SEGMENTS: usize = 1024;
/// EXIF data holds at most 64 KB, but that is enough for a JPEG that claims to
/// be 65500 pixels wide. Most thumbnails are 160x120, and some phones' 512x384.
const MAX_EDGE: usize = 1024;
/// Below this, rounding to whole pixels says too little about the shape.
const MIN_EDGE: u32 = 16;
/// The brightest a pixel in a black bar may be. Some cameras store black as 16,
/// and compression spreads some light from the edge of the picture.
const MAX_BLACK: u8 = 32;
/// Lines by which a bar may be thinner or thicker than calculated. Cameras round
/// to an even number of lines, or to a whole block of the JPEG.
const BAR_SLACK: u32 = 2;

/// A photo's embedded thumbnail.
#[derive(Debug)]
pub struct EmbeddedThumb {
    /// Upright, and without the black bars it may be stored with.
    pub image: RgbaImage,
    /// Size of the upright photo, not of the thumbnail.
    pub source_size: (u32, u32),
}

/// Read the thumbnail embedded in a photo. `None` if there is none, or if it may
/// not show the photo as it is now.
pub fn read(path: &Path) -> Option<EmbeddedThumb> {
    read_from(&mut BufReader::new(File::open(path).ok()?))
}

fn read_from(reader: &mut (impl BufRead + Seek)) -> Option<EmbeddedThumb> {
    let header = read_header(reader)?;
    let exif = Reader::new().read_raw(header.exif).ok()?;
    let number = |tag| {
        let field = exif.get_field(tag, In::THUMBNAIL)?;
        usize::try_from(field.value.get_uint(0)?).ok()
    };
    let start = number(Tag::JPEGInterchangeFormat)?;
    let end = start.checked_add(number(Tag::JPEGInterchangeFormatLength)?)?;
    let mut thumb = Thumb::new(exif.buf().get(start..end)?)?;

    let photo_orientation = exif_orientation(&exif, In::PRIMARY);
    let source_size = oriented_size(header.size, photo_orientation);
    // The part that shows the photo, if this orientation turns the thumbnail
    // upright.
    let mut area_if = |orientation| {
        // Turning the upright size once more gives the size as stored.
        let stored = oriented_size(source_size, Some(orientation));
        Some((thumb.picture_area(stored)?, orientation))
    };
    // A thumbnail is stored turned like its photo and rarely has an orientation
    // of its own. If that differs, either may be right: some programs turn the
    // photo and leave the thumbnail, others write a meaningless 1. The shape
    // tells, unless it fits both.
    let by_photo = photo_orientation.unwrap_or(1);
    let by_thumb = exif_orientation(&exif, In::THUMBNAIL).unwrap_or(by_photo);
    let (area, orientation) = if by_photo == by_thumb {
        area_if(by_photo)?
    } else {
        match (area_if(by_photo), area_if(by_thumb)) {
            (Some(fit), None) | (None, Some(fit)) => fit,
            _ => return None,
        }
    };

    let mut image = RgbaImage::from_raw(
        thumb.width as u32,
        thumb.height as u32,
        thumb.decode(PixelFormat::RGBA)?,
    )?;
    if (area.width, area.height) != image.dimensions() {
        image = imageops::crop_imm(&image, area.x, area.y, area.width, area.height).to_image();
    }
    Some(EmbeddedThumb {
        image: orient(image, Some(orientation)),
        source_size,
    })
}

/// What the start of a photo tells.
struct Header {
    /// The EXIF data, without the name in front of it.
    exif: Vec<u8>,
    /// Size of the photo as stored.
    size: (u32, u32),
}

/// Read a JPEG up to the size of its picture, skipping everything but the EXIF
/// data, which comes before it. The EXIF reader could find that by itself, but
/// may search the whole file when there is none.
fn read_header(reader: &mut (impl BufRead + Seek)) -> Option<Header> {
    const EXIF_NAME: [u8; 6] = *b"Exif\0\0";

    if read_bytes(reader)? != [0xFF, 0xD8] {
        return None;
    }
    let mut exif = None;
    for _ in 0..MAX_SEGMENTS {
        let [0xFF, marker] = read_bytes(reader)? else {
            return None;
        };
        match marker {
            // A fill byte. The next one may be the marker.
            0xFF => {
                reader.seek_relative(-1).ok()?;
                continue;
            }
            // Markers without a length, and the start of the picture data.
            0x00 | 0x01 | 0xD0..=0xDA => return None,
            _ => {}
        }
        // The length counts its own two bytes.
        let mut length = usize::from(u16::from_be_bytes(read_bytes(reader)?)).checked_sub(2)?;
        match marker {
            // The start of a frame. The three left out are other tables.
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let [_, h1, h0, w1, w0] = read_bytes(reader)?;
                let width = u32::from(u16::from_be_bytes([w1, w0]));
                let height = u32::from(u16::from_be_bytes([h1, h0]));
                return (width > 0 && height > 0).then_some(Header {
                    exif: exif?,
                    size: (width, height),
                });
            }
            0xE1 if exif.is_none() && length >= EXIF_NAME.len() => {
                length -= EXIF_NAME.len();
                // Otherwise it is XMP data.
                if read_bytes(reader)? == EXIF_NAME {
                    let mut data = vec![0; length];
                    reader.read_exact(&mut data).ok()?;
                    exif = Some(data);
                    continue;
                }
            }
            _ => {}
        }
        reader.seek_relative(length as i64).ok()?;
    }
    None
}

fn read_bytes<const N: usize>(reader: &mut impl BufRead) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// Part of a thumbnail.
struct Area {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// A thumbnail as stored, not decoded yet.
struct Thumb<'a> {
    decompressor: Decompressor,
    jpeg: &'a [u8],
    width: usize,
    height: usize,
}

impl<'a> Thumb<'a> {
    fn new(jpeg: &'a [u8]) -> Option<Self> {
        let mut decompressor = Decompressor::new().ok()?;
        let header = decompressor.read_header(jpeg).ok()?;
        let (width, height) = (header.width, header.height);
        (width.max(height) <= MAX_EDGE).then_some(Self {
            decompressor,
            jpeg,
            width,
            height,
        })
    }

    fn decode(&mut self, format: PixelFormat) -> Option<Vec<u8>> {
        let pitch = self.width * format.size();
        let mut image = turbojpeg::Image {
            pixels: vec![0; pitch * self.height],
            width: self.width,
            pitch,
            height: self.height,
            format,
        };
        self.decompressor
            .decompress(self.jpeg, image.as_deref_mut())
            .ok()?;
        Some(image.pixels)
    }

    /// The part that shows a photo stored in the given size: everything, or what
    /// is between two black bars. `None` if the shapes differ in another way, as
    /// after the photo was cropped.
    fn picture_area(&mut self, photo: (u32, u32)) -> Option<Area> {
        let (width, height) = (self.width as u32, self.height as u32);
        let [thumb_x, thumb_y, photo_x, photo_y] = [width, height, photo.0, photo.1].map(f64::from);
        let scale = (thumb_x / photo_x).min(thumb_y / photo_y);
        // What the photo leaves empty at each end, along one of the axes.
        let empty_x = (thumb_x - photo_x * scale) / 2.0;
        let empty_y = (thumb_y - photo_y * scale) / 2.0;

        let mut area = Area {
            x: 0,
            y: 0,
            width,
            height,
        };
        // Programs round the size of a thumbnail in different ways, and nobody
        // sees a difference this small.
        let is_filled = |empty: f64, edge: f64| empty * 2.0 <= 1.0 + edge / 50.0;
        if !is_filled(empty_x, thumb_x) {
            let (first, count) = self.between_bars(empty_x, true)?;
            (area.x, area.width) = (first, count);
        } else if !is_filled(empty_y, thumb_y) {
            let (first, count) = self.between_bars(empty_y, false)?;
            (area.y, area.height) = (first, count);
        }
        (area.width.min(area.height) >= MIN_EDGE).then_some(area)
    }

    /// The first line and the number of lines between two black bars that are
    /// about `bar` thick. The lines are columns if `upright`, otherwise rows.
    fn between_bars(&mut self, bar: f64, upright: bool) -> Option<(u32, u32)> {
        // Brightness only: at half the resolution, as JPEGs store it, colour
        // leaks from the picture into the bars.
        let pixels = self.decode(PixelFormat::GRAY)?;
        let grey = GrayImage::from_raw(self.width as u32, self.height as u32, pixels)?;
        let (lines, length) = if upright {
            (grey.width(), grey.height())
        } else {
            (grey.height(), grey.width())
        };
        let is_black = |line: &u32| {
            (0..length).all(|at| {
                let (x, y) = if upright { (*line, at) } else { (at, *line) };
                grey.get_pixel(x, y).0[0] <= MAX_BLACK
            })
        };

        // A line that is only partly bar is cut as well.
        let whole = bar.ceil() as u32;
        let cut = |black: usize| {
            let black = black as u32;
            (black + BAR_SLACK >= whole).then_some(black.max(whole))
        };
        let most = (whole + BAR_SLACK) as usize;
        let first = cut((0..lines).take(most).take_while(is_black).count())?;
        let last = cut((0..lines).rev().take(most).take_while(is_black).count())?;
        Some((first, lines.checked_sub(first + last)?))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{
        decode::{DecodedImage, decode_rgba_cancellable},
        decode_size::DecodeSize,
    };
    use exif::{Field, Value, experimental::Writer};
    use image::Rgba;
    use std::io::Cursor;
    use turbojpeg::Subsamp;

    const BLACK: Rgba<u8> = Rgba([0, 0, 0, 255]);

    #[test]
    fn the_thumbnail_is_turned_like_the_photo() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("photo.jpg");
        let photo = jpeg(&picture(640, 480));
        for orientation in 1..=8 {
            // Some cameras repeat the orientation for the thumbnail.
            for own in [None, Some(orientation)] {
                let exif = exif(Some(orientation), own, Some(&jpeg(&picture(160, 120))));
                std::fs::write(&path, with_exif(&photo, &exif)).unwrap();

                let thumb = read(&path).unwrap();

                let DecodedImage { image, source_size } =
                    decode_rgba_cancellable(&path, DecodeSize::Capped(160), &|| false)
                        .unwrap()
                        .unwrap();
                assert_eq!(thumb.source_size, source_size);
                assert_alike(&thumb.image, &image);
            }
        }
    }

    #[test]
    fn an_orientation_of_its_own_counts_when_the_shape_says_so() {
        // Photo size, its orientation, that of the thumbnail, and the one that
        // turns the thumbnail upright.
        for (size, by_photo, by_thumb, expected) in [
            // The photo was turned upright, and the thumbnail left as it was.
            ((3000, 4000), Some(1), 6, Some(6)),
            ((3000, 4000), None, 8, Some(8)),
            // A program wrote 1 without turning anything.
            ((4000, 3000), Some(6), 1, Some(6)),
            // Both fit, so nothing tells which is right.
            ((4000, 3000), Some(1), 3, None),
            ((4000, 3000), Some(6), 8, None),
            ((4000, 3000), None, 2, None),
            // Not valid, so it does not count.
            ((4000, 3000), Some(3), 0, Some(3)),
            ((4000, 3000), Some(3), 9, Some(3)),
        ] {
            let stored = picture(160, 120);
            let exif = exif(by_photo, Some(by_thumb), Some(&jpeg(&stored)));
            let thumb = parse(&header(size, &exif));

            assert_eq!(
                thumb.is_some(),
                expected.is_some(),
                "{by_photo:?} {by_thumb}"
            );
            if let Some(thumb) = thumb {
                assert_alike(&thumb.image, &orient(stored, expected));
                assert_eq!(thumb.source_size, oriented_size(size, by_photo));
            }
        }
    }

    #[test]
    fn black_bars_are_cut_away() {
        // Thumbnail, photo, and the lines that are black before and after the
        // picture. Cameras round them differently.
        for (thumb, photo, before, after) in [
            ((160, 120), (6000, 4000), 7, 7),
            ((160, 120), (6000, 4000), 6, 6),
            ((160, 120), (6000, 4000), 6, 8),
            ((160, 120), (6000, 4000), 8, 8),
            ((160, 120), (4000, 2250), 15, 15),
            ((160, 120), (4000, 2250), 16, 16),
            // Columns instead of rows.
            ((160, 120), (3000, 3000), 20, 20),
            ((160, 120), (3000, 4000), 35, 35),
        ] {
            for black in [0, 16] {
                for orientation in [1, 3, 6] {
                    let columns = photo.0 * thumb.1 < photo.1 * thumb.0;
                    let content = if columns {
                        picture(thumb.0 - before - after, thumb.1)
                    } else {
                        picture(thumb.0, thumb.1 - before - after)
                    };
                    let mut stored =
                        RgbaImage::from_pixel(thumb.0, thumb.1, Rgba([black, black, black, 255]));
                    let (x, y) = if columns { (before, 0) } else { (0, before) };
                    imageops::replace(&mut stored, &content, x.into(), y.into());
                    let exif = exif(Some(orientation), None, Some(&jpeg(&stored)));

                    let read = parse(&header(photo, &exif)).unwrap();

                    let shown = orient(
                        read.image,
                        Some(if orientation == 6 { 8 } else { orientation }),
                    );
                    let (lost_x, lost_y) = (
                        content.width() - shown.width(),
                        content.height() - shown.height(),
                    );
                    assert!(
                        lost_x + lost_y <= 2 * BAR_SLACK,
                        "{photo:?}: {lost_x} {lost_y}"
                    );
                    // No black line is left, which the brightness tells.
                    let grey = image::DynamicImage::ImageRgba8(shown).into_luma8();
                    let (right, bottom) = (grey.width() - 1, grey.height() - 1);
                    for (x, y) in [(0, 0), (right, 0), (0, bottom), (right, bottom)] {
                        assert!(
                            grey.get_pixel(x, y).0[0] > 2 * MAX_BLACK,
                            "{photo:?} {before}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shapes_that_bars_do_not_explain_give_nothing() {
        let without_bars = jpeg(&picture(160, 120));
        let mut one_bar = picture(160, 120);
        imageops::replace(&mut one_bar, &RgbaImage::from_pixel(160, 14, BLACK), 0, 0);
        let mut grey_bars = picture(160, 120);
        for y in [0, 113] {
            let grey = RgbaImage::from_pixel(160, 7, Rgba([50, 50, 50, 255]));
            imageops::replace(&mut grey_bars, &grey, 0, y);
        }
        let mut thin_bars = picture(160, 120);
        for y in [0, 116] {
            imageops::replace(&mut thin_bars, &RgbaImage::from_pixel(160, 4, BLACK), 0, y);
        }
        for (thumb, photo, orientation) in [
            (&without_bars, (6000, 4000), 1),
            (&without_bars, (4000, 2250), 1),
            (&without_bars, (3000, 3000), 1),
            // Turned upright without a word about the thumbnail.
            (&without_bars, (3000, 4000), 1),
            (&without_bars, (3000, 4000), 6),
            (&jpeg(&one_bar), (6000, 4000), 1),
            (&jpeg(&thin_bars), (6000, 4000), 1),
            // Dark, but not a bar.
            (&jpeg(&grey_bars), (6000, 4000), 1),
            // Hardly anything would be left between the bars.
            (
                &jpeg(&RgbaImage::from_pixel(160, 120, BLACK)),
                (40000, 1000),
                1,
            ),
        ] {
            let exif = exif(Some(orientation), None, Some(thumb));
            assert!(parse(&header(photo, &exif)).is_none(), "{photo:?}");
        }
    }

    #[test]
    fn rounded_shapes_still_match() {
        for (thumb, photo) in [
            ((160, 107), (6000, 4000)),
            ((160, 106), (6000, 4000)),
            ((160, 90), (4000, 2250)),
            ((504, 376), (4032, 3024)),
            ((512, 288), (4032, 2268)),
            ((160, 120), (4000, 2992)),
        ] {
            let exif = exif(None, None, Some(&jpeg(&picture(thumb.0, thumb.1))));
            let read = parse(&header(photo, &exif)).unwrap();
            assert_eq!(read.image.dimensions(), thumb);
            assert_eq!(read.source_size, photo);
        }
    }

    #[test]
    fn files_without_a_thumbnail_give_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read(&dir.path().join("missing.jpg")).is_none());
        assert!(read(dir.path()).is_none());

        let photo = jpeg(&picture(640, 480));
        assert!(parse(&photo).is_none(), "no EXIF");
        assert!(parse(&with_exif(&photo, &exif(Some(6), None, None))).is_none());
        assert!(parse(&with_exif(&photo, &exif(Some(6), Some(6), None))).is_none());
        assert!(parse(b"").is_none());
        assert!(parse(b"\x89PNG\r\n\x1a\n").is_none());
    }

    #[test]
    fn other_segments_and_fill_bytes_are_skipped() {
        let exif = exif(None, None, Some(&jpeg(&picture(160, 120))));
        let mut file = vec![0xFF, 0xD8];
        push_segment(&mut file, 0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
        push_segment(&mut file, 0xE1, b"http://ns.adobe.com/xap/1.0/\0<x/>");
        push_segment(&mut file, 0xE1, b"Exif");
        file.extend_from_slice(&[0xFF; 3]);
        push_segment(&mut file, 0xE1, &[b"Exif\0\0", &exif[..]].concat());
        // Larger than what is read at a time.
        push_segment(&mut file, 0xE2, &[0xFF; 60_000]);
        push_segment(&mut file, 0xC4, &[0; 20]);
        push_segment(&mut file, 0xC2, &frame((4000, 3000)));

        assert_eq!(parse(&file).unwrap().source_size, (4000, 3000));
    }

    #[test]
    fn the_search_for_the_photo_size_ends() {
        let exif = exif(None, None, Some(&jpeg(&picture(160, 120))));
        let file = |segments| {
            let mut file = vec![0xFF, 0xD8];
            push_segment(&mut file, 0xE1, &[b"Exif\0\0", &exif[..]].concat());
            for _ in 0..segments {
                push_segment(&mut file, 0xFE, b"");
            }
            push_segment(&mut file, 0xC0, &frame((4000, 3000)));
            file
        };
        assert!(parse(&file(500)).is_some());
        assert!(parse(&file(MAX_SEGMENTS)).is_none());
    }

    #[test]
    fn truncated_files_give_nothing() {
        let file = header(
            (4000, 3000),
            &exif(None, None, Some(&jpeg(&picture(32, 24)))),
        );
        assert!(parse(&file).is_some());
        for length in 0..file.len() {
            assert!(parse(&file[..length]).is_none(), "{length}");
        }
    }

    #[test]
    fn a_thumbnail_that_is_cut_off_or_too_large_gives_nothing() {
        let whole = jpeg(&picture(160, 120));
        for length in [0, 1, 2, 20, whole.len() / 2] {
            let exif = exif(None, None, Some(&whole[..length]));
            assert!(parse(&header((4000, 3000), &exif)).is_none(), "{length}");
        }

        // The same few bytes, but claiming to be a huge picture.
        let frame_at = whole
            .windows(4)
            .position(|bytes| bytes == [0xFF, 0xC0, 0, 17])
            .unwrap();
        for (size, accepted) in [
            ((160, 120), true),
            ((64_000, 48_000), false),
            ((0, 0), false),
        ] {
            let mut jpeg = whole.clone();
            jpeg[frame_at + 4..frame_at + 9].copy_from_slice(&frame(size));
            let exif = exif(None, None, Some(&jpeg));
            assert_eq!(parse(&header((4000, 3000), &exif)).is_some(), accepted);
        }
        assert!(parse(&header((0, 0), &exif(None, None, Some(&whole)))).is_none());
    }

    #[test]
    fn padding_after_the_thumbnail_is_ignored() {
        let mut thumb = jpeg(&picture(160, 120));
        thumb.extend_from_slice(&[0; 100]);
        let exif = exif(None, None, Some(&thumb));
        assert!(parse(&header((4000, 3000), &exif)).is_some());
    }

    #[test]
    fn a_thumbnail_outside_the_exif_data_gives_nothing() {
        let good = exif(None, None, Some(&jpeg(&picture(160, 120))));
        // A field is its tag, its type, a count of one and then the value.
        let value_at = |tag: u8| {
            let field = [2, tag, 0, 4, 0, 0, 0, 1];
            good.windows(8).position(|bytes| bytes == field).unwrap() + 8
        };
        let (start, length) = (value_at(1), value_at(2));
        for (at, value) in [
            (start, u32::MAX),
            (start, good.len() as u32),
            (start, good.len() as u32 + 1),
            (start, 0),
            (length, u32::MAX),
            (length, good.len() as u32),
            (length, 0),
        ] {
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&value.to_be_bytes());
            assert!(parse(&header((4000, 3000), &bad)).is_none(), "{value}");
        }
    }

    #[test]
    fn damaged_files_do_no_harm() {
        let file = header(
            (4000, 3000),
            &exif(Some(6), Some(1), Some(&jpeg(&picture(32, 24)))),
        );
        for at in 0..file.len() {
            for value in [0, 1, 0x7F, 0xFF, file[at] ^ 1, file[at] ^ 0x80] {
                let mut damaged = file.clone();
                damaged[at] = value;
                if let Some(thumb) = parse(&damaged) {
                    let (width, height) = thumb.image.dimensions();
                    assert!(width.max(height) as usize <= MAX_EDGE);
                }
            }
        }
    }

    fn parse(file: &[u8]) -> Option<EmbeddedThumb> {
        read_from(&mut Cursor::new(file))
    }

    /// Bright, and different in every corner, so that turning it shows.
    fn picture(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_fn(width, height, |x, y| {
            let red = 100 + x * 155 / width;
            let green = 100 + y * 155 / height;
            let blue = if x * 2 < width && y * 2 < height {
                230
            } else {
                90
            };
            Rgba([red as u8, green as u8, blue, 255])
        })
    }

    /// The file a camera makes of `photo`.
    pub(crate) fn photo_with(photo: &RgbaImage, thumb: &RgbaImage) -> Vec<u8> {
        with_exif(&jpeg(photo), &exif(None, None, Some(&jpeg(thumb))))
    }

    /// Compressed about as hard as cameras do it.
    pub(crate) fn jpeg(image: &RgbaImage) -> Vec<u8> {
        let mut compressor = turbojpeg::Compressor::new().unwrap();
        compressor.set_quality(75).unwrap();
        compressor.set_subsamp(Subsamp::Sub2x2).unwrap();
        compressor
            .compress_to_vec(turbojpeg::Image {
                pixels: image.as_raw().as_slice(),
                width: image.width() as usize,
                pitch: image.width() as usize * 4,
                height: image.height() as usize,
                format: PixelFormat::RGBA,
            })
            .unwrap()
    }

    /// EXIF data with the orientations of the photo and of its thumbnail.
    fn exif(photo: Option<u16>, thumb: Option<u16>, jpeg: Option<&[u8]>) -> Vec<u8> {
        let field = |ifd_num, orientation: u16| Field {
            tag: Tag::Orientation,
            ifd_num,
            value: Value::Short(vec![orientation]),
        };
        let fields = [
            photo.map(|orientation| field(In::PRIMARY, orientation)),
            thumb.map(|orientation| field(In::THUMBNAIL, orientation)),
            // The writer refuses to write nothing.
            Some(Field {
                tag: Tag::Make,
                ifd_num: In::PRIMARY,
                value: Value::Ascii(vec![b"cullr".to_vec()]),
            }),
        ];
        let mut writer = Writer::new();
        for field in fields.iter().flatten() {
            writer.push_field(field);
        }
        if let Some(jpeg) = jpeg {
            writer.set_jpeg(jpeg, In::THUMBNAIL);
        }
        let mut exif = Cursor::new(Vec::new());
        writer.write(&mut exif, false).unwrap();
        exif.into_inner()
    }

    fn with_exif(photo: &[u8], exif: &[u8]) -> Vec<u8> {
        let mut file = photo[..2].to_vec();
        push_segment(&mut file, 0xE1, &[b"Exif\0\0", exif].concat());
        file.extend_from_slice(&photo[2..]);
        file
    }

    /// A photo that ends where the reader has all it needs.
    fn header(size: (u32, u32), exif: &[u8]) -> Vec<u8> {
        let mut file = with_exif(&[0xFF, 0xD8], exif);
        push_segment(&mut file, 0xC0, &frame(size));
        file
    }

    /// The part of a frame segment that tells the size.
    fn frame((width, height): (u32, u32)) -> [u8; 5] {
        let [[h1, h0], [w1, w0]] =
            [height, width].map(|edge| u16::try_from(edge).unwrap().to_be_bytes());
        [8, h1, h0, w1, w0]
    }

    fn push_segment(file: &mut Vec<u8>, marker: u8, data: &[u8]) {
        file.extend_from_slice(&[0xFF, marker]);
        file.extend_from_slice(&u16::try_from(data.len() + 2).unwrap().to_be_bytes());
        file.extend_from_slice(data);
    }

    /// The same picture, whatever compressing did to it.
    fn assert_alike(a: &RgbaImage, b: &RgbaImage) {
        assert_eq!(a.dimensions(), b.dimensions());
        let pairs = a.as_raw().iter().zip(b.as_raw());
        let difference: u64 = pairs.map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
        let mean = difference as f64 / a.as_raw().len() as f64;
        assert!(mean < 4.0, "{mean}");
    }
}
