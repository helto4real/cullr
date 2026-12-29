//! Image decoding for the GPU frontend.
//!
//! JPEGs use libjpeg-turbo's scaled decode (1/8, 1/4 or 1/2) to skip most of the
//! IDCT work for large photos, and at 1/8 leave out the parts of a progressive file
//! that do not show; everything else falls back to the `image` crate.
//! What is still larger than asked for is resized with SIMD. The result is
//! oriented RGBA, ready to upload as a GPU texture.

use std::{path::Path, sync::OnceLock};

use anyhow::{Context, Result, anyhow};
use fast_image_resize::{FilterType, MulDiv, ResizeAlg, ResizeOptions, Resizer};
use image::{ColorType, DynamicImage, ImageDecoder, ImageFormat, buffer::ConvertBuffer};

use crate::{
    decode_size::{DecodeSize, capped_dimensions},
    metadata::read_exif_metadata,
    progressive_jpeg::keep_what_an_eighth_shows,
    rotate::orient,
};

const MIB: usize = 1024 * 1024;
/// Lower bound for the decode memory limit, so small machines can still open
/// typical camera files.
const MIN_DECODE_MEMORY_LIMIT_BYTES: usize = 512 * MIB;
/// Limit used when the platform cannot report its physical memory size.
const FALLBACK_DECODE_MEMORY_LIMIT_BYTES: usize = 2048 * MIB;

#[derive(Debug, thiserror::Error)]
#[error(
    "image decode would exceed the {} MiB memory limit (half of system memory)",
    .limit / MIB
)]
struct DecodeSafetyLimit {
    limit: usize,
}

/// Peak bytes that in-flight image decodes may hold at once, and therefore
/// the largest single decode. Half of physical memory leaves room for the
/// rest of the system while still bounding malformed or hostile files.
pub(crate) fn decode_memory_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| decode_memory_limit_for(physical_memory_bytes()))
}

fn decode_memory_limit_for(physical_memory_bytes: Option<u64>) -> usize {
    physical_memory_bytes
        .map(|bytes| usize::try_from(bytes / 2).unwrap_or(usize::MAX))
        .unwrap_or(FALLBACK_DECODE_MEMORY_LIMIT_BYTES)
        .max(MIN_DECODE_MEMORY_LIMIT_BYTES)
}

#[cfg(unix)]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    // SAFETY: sysconf has no preconditions; it only reads system configuration.
    let (pages, page_size) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    let pages = u64::try_from(pages).ok().filter(|pages| *pages > 0)?;
    let page_size = u64::try_from(page_size).ok().filter(|size| *size > 0)?;
    pages.checked_mul(page_size)
}

#[cfg(windows)]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    // SAFETY: MEMORYSTATUSEX is plain old data, so all-zero bytes are valid.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is writable and its dwLength is set as the API requires.
    let succeeded = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    (succeeded && status.ullTotalPhys > 0).then_some(status.ullTotalPhys)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn physical_memory_bytes() -> Option<u64> {
    None
}

/// Conservatively estimate the peak bytes a decode may retain, including the
/// second RGBA-sized allocation needed to convert the image into egui's
/// texture input on a worker thread. The GUI reserves this before starting
/// work, so parallel workers cannot each materialize a maximum-sized image at
/// the same time.
pub(crate) fn estimated_color_image_decode_bytes(path: &Path, size: DecodeSize) -> Result<usize> {
    estimate_image_decode(path, size, decode_memory_limit())
}

/// [`estimated_color_image_decode_bytes`], failing if it exceeds `limit`.
fn estimate_image_decode(path: &Path, size: DecodeSize, limit: usize) -> Result<usize> {
    let encoded_bytes = std::fs::metadata(path)
        .ok()
        .and_then(|metadata| usize::try_from(metadata.len()).ok())
        .unwrap_or(0);
    if encoded_bytes > limit {
        return Err(DecodeSafetyLimit { limit }.into());
    }

    let reader = image::ImageReader::open(path)
        .ok()
        .and_then(|reader| reader.with_guessed_format().ok());
    let is_jpeg = reader.as_ref().and_then(image::ImageReader::format) == Some(ImageFormat::Jpeg);
    let Some(decoder) = reader.and_then(|reader| reader.into_decoder().ok()) else {
        return Ok(limit);
    };
    let (stored, color) = (decoder.dimensions(), decoder.color_type());

    // Whether EXIF turns the picture on its side is not known here, and may
    // decide how large it is shown, so assume the larger one.
    let largest = |edge: fn(DecodeSize, (u32, u32)) -> u32| {
        edge(size, stored).max(edge(size, (stored.1, stored.0)))
    };
    let best = largest(DecodeSize::best_edge);
    let peak = if is_jpeg {
        let least = largest(DecodeSize::least_edge);
        jpeg_peak_bytes(encoded_bytes, stored, least, best)
    } else {
        image_crate_peak_bytes(encoded_bytes, stored, color, best)
    };
    Ok(peak
        .filter(|bytes| *bytes <= limit)
        .ok_or(DecodeSafetyLimit { limit })?)
}

/// Peak bytes of a JPEG decode by libjpeg-turbo. `None` if they overflow. Not
/// counted are its coefficients for a progressive file, nor the full-size decode
/// by the `image` crate that a file it rejects falls back to.
fn jpeg_peak_bytes(
    encoded_bytes: usize,
    (width, height): (u32, u32),
    least: u32,
    best: u32,
) -> Option<usize> {
    let factor = pick_scaling_factor((width, height), least);
    let decoded = (
        factor.scale(width as usize) as u32,
        factor.scale(height as usize) as u32,
    );
    let decoding = encoded_bytes.checked_add(image_bytes(decoded, 4)?)?;
    Some(decoding.max(display_peak_bytes(decoded, ColorType::Rgba8, best)?))
}

/// Peak bytes of a decode by the `image` crate. `None` if they overflow.
fn image_crate_peak_bytes(
    encoded_bytes: usize,
    size: (u32, u32),
    color: ColorType,
    cap: u32,
) -> Option<usize> {
    // Some decoders assemble the picture in a buffer of their own, in up to four
    // bytes per pixel, before they fill the one they return.
    let decoding = image_bytes(size, usize::from(color.bytes_per_pixel()) + 4)?;
    let decoding = encoded_bytes.checked_add(decoding)?;
    Some(decoding.max(display_peak_bytes(size, color, cap)?))
}

/// Peak bytes of turning a decoded image into the egui texture input, which
/// frees what each step started from. `None` if they overflow.
fn display_peak_bytes(size: (u32, u32), color: ColorType, cap: u32) -> Option<usize> {
    let shown = capped_dimensions(size, cap);
    let mut bytes_per_pixel = usize::from(color.bytes_per_pixel());
    let mut peak = 0;
    if shown != size {
        if shrinks_as_rgba8(color) {
            peak = image_bytes(size, bytes_per_pixel + 4)?;
            bytes_per_pixel = 4;
        }
        // The resize goes one axis at a time, by way of an image that has the
        // new size along only one of them.
        let halfway = image_bytes((size.0, shown.1), bytes_per_pixel)?
            .max(image_bytes((shown.0, size.1), bytes_per_pixel)?);
        let resizing = image_bytes(size, bytes_per_pixel)?
            .checked_add(halfway)?
            .checked_add(image_bytes(shown, bytes_per_pixel)?)?;
        peak = peak.max(resizing);
    }
    // Rotating makes a copy, and so do the conversions to RGBA and to the
    // texture input. Whether the image is rotated is not known here.
    let copying = image_bytes(shown, bytes_per_pixel.max(4))?.checked_mul(2)?;
    Some(peak.max(copying))
}

fn image_bytes((width, height): (u32, u32), bytes_per_pixel: usize) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(bytes_per_pixel)
}

/// An image decoded for display.
#[derive(Debug)]
pub(crate) struct DecodedImage {
    pub(crate) image: image::RgbaImage,
    /// Size of the oriented image before it was scaled down.
    pub(crate) source_size: (u32, u32),
}

/// Decode an image to oriented RGBA for display, capped so neither axis exceeds
/// `cap` pixels (use `u32::MAX` for native resolution).
pub fn decode_rgba_capped(path: &Path, cap: u32) -> Result<image::RgbaImage> {
    decode_rgba(path, DecodeSize::Capped(cap))
}

/// Decode an image to oriented RGBA for display. JPEGs decode straight down via
/// libjpeg-turbo; other formats decode fully and are then downscaled. EXIF
/// orientation is read here so callers need no pre-enriched data.
pub fn decode_rgba(path: &Path, size: DecodeSize) -> Result<image::RgbaImage> {
    decode_rgba_cancellable(path, size, &|| false).map(|decoded| {
        decoded
            .expect("decode with cancellation disabled cannot be cancelled")
            .image
    })
}

pub(crate) fn decode_rgba_cancellable(
    path: &Path,
    size: DecodeSize,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<DecodedImage>> {
    decode_rgba_with_limit(path, size, decode_memory_limit(), cancelled)
}

fn decode_rgba_with_limit(
    path: &Path,
    size: DecodeSize,
    limit: usize,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<DecodedImage>> {
    if cancelled() {
        return Ok(None);
    }
    estimate_image_decode(path, size, limit)?;
    if cancelled() {
        return Ok(None);
    }
    let orientation = read_exif_metadata(path)
        .ok()
        .and_then(|exif| exif.orientation);
    if cancelled() {
        return Ok(None);
    }
    let least_edge = |stored| size.least_edge(oriented_size(stored, orientation));
    let Some(SourceImage {
        image,
        size: stored,
        has_alpha,
    }) = decode_source(path, least_edge, limit, cancelled)?
    else {
        return Ok(None);
    };
    let source_size = oriented_size(stored, orientation);
    let filter = if size.is_detailed() {
        FilterType::Lanczos3
    } else {
        // The triangle filter.
        FilterType::Bilinear
    };
    let image = shrink_to_cap(image, has_alpha, size.best_edge(source_size), filter)?;
    if cancelled() {
        return Ok(None);
    }
    // The cap is square, so orienting after the resize gives the same image
    // while rotating far fewer pixels.
    let image = orient(into_rgba8(image), orientation);
    Ok((!cancelled()).then_some(DecodedImage { image, source_size }))
}

/// Scale an image down so that neither axis exceeds `cap`. Without `has_alpha`,
/// an alpha channel is taken to be opaque.
fn shrink_to_cap(
    image: DynamicImage,
    has_alpha: bool,
    cap: u32,
    filter: FilterType,
) -> Result<DynamicImage> {
    let size = (image.width(), image.height());
    let (width, height) = capped_dimensions(size, cap);
    if (width, height) == size {
        return Ok(image);
    }

    let mut image = if shrinks_as_rgba8(image.color()) {
        DynamicImage::ImageRgba8(image.into_rgba8())
    } else {
        image
    };
    let mut resized = DynamicImage::new(width, height, image.color());
    // Averaging colours weighted by alpha keeps the hidden colour of transparent
    // pixels out of the edges next to them. Doing it here instead of in the
    // resizer reuses `image`, where that would allocate a copy.
    let alpha = has_alpha.then(MulDiv::new);
    if let Some(alpha) = &alpha {
        alpha.multiply_alpha_inplace(&mut image)?;
    }
    // A convolution widens the filter with the scale, so every source pixel
    // counts.
    let options = ResizeOptions::new()
        .resize_alg(ResizeAlg::Convolution(filter))
        .use_alpha(false);
    Resizer::new()
        .resize(&image, &mut resized, &options)
        .context("failed to resize the image")?;
    if let Some(alpha) = &alpha {
        alpha.divide_alpha_inplace(&mut resized)?;
    }
    Ok(resized)
}

/// Whether an image is converted to 8-bit RGBA before it is resized instead of
/// after. The screen gets 8 bits either way, and resizing 16-bit colour costs
/// more than converting it. Floats may exceed the range of 8 bits, so they have
/// to be averaged first.
fn shrinks_as_rgba8(color: ColorType) -> bool {
    matches!(color, ColorType::Rgb16 | ColorType::Rgba16)
}

/// `DynamicImage::into_rgba8`, which is ten times slower for grey images because
/// it takes them through a colour space conversion that changes nothing.
fn into_rgba8(image: DynamicImage) -> image::RgbaImage {
    match image {
        DynamicImage::ImageLuma8(grey) => grey.convert(),
        DynamicImage::ImageLumaA8(grey) => grey.convert(),
        DynamicImage::ImageLuma16(grey) => grey.convert(),
        DynamicImage::ImageLumaA16(grey) => grey.convert(),
        image => image.into_rgba8(),
    }
}

/// An image as stored, not oriented yet.
#[derive(Debug)]
struct SourceImage {
    image: DynamicImage,
    /// Full size, however far the JPEG decode scaled the image down.
    size: (u32, u32),
    /// Whether pixels may be transparent. False for a JPEG, although it is
    /// decoded to RGBA.
    has_alpha: bool,
}

/// Decode to an image whose longest edge is no shorter than `least_edge` of its
/// stored size, or whole, while doing as little work as possible (scaled JPEG
/// decode when applicable).
fn decode_source(
    path: &Path,
    least_edge: impl Fn((u32, u32)) -> u32,
    limit: usize,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<SourceImage>> {
    if cancelled() {
        return Ok(None);
    }
    let mut reader = image::ImageReader::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("failed to detect image format for {}", path.display()))?;
    // The image crate applies its own 512 MiB allocation cap by default; keep
    // it in step with the limit the decode was reserved against.
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(u64::try_from(limit).unwrap_or(u64::MAX));
    reader.limits(limits);

    if matches!(reader.format(), Some(ImageFormat::Jpeg)) {
        match decode_jpeg_scaled(path, least_edge, limit, cancelled) {
            Ok(Some(image)) => return Ok(Some(image)),
            Ok(None) => return Ok(None),
            Err(error) => {
                if error.downcast_ref::<DecodeSafetyLimit>().is_some() {
                    return Err(error);
                }
                tracing::debug!(
                    path = %path.display(),
                    %error,
                    "turbojpeg scaled decode failed; falling back to image crate"
                );
            }
        }
    }

    if cancelled() {
        return Ok(None);
    }
    let image = reader
        .decode()
        .with_context(|| format!("failed to decode {}", path.display()))?;
    if cancelled() {
        return Ok(None);
    }
    Ok(Some(SourceImage {
        size: (image.width(), image.height()),
        has_alpha: image.color().has_alpha(),
        image,
    }))
}

/// EXIF orientations 5..=8 rotate the image by 90°, swapping its display axes.
pub(crate) fn oriented_size((width, height): (u32, u32), orientation: Option<u16>) -> (u32, u32) {
    if matches!(orientation, Some(5..=8)) {
        (height, width)
    } else {
        (width, height)
    }
}

fn decode_jpeg_scaled(
    path: &Path,
    least_edge: impl Fn((u32, u32)) -> u32,
    limit: usize,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<SourceImage>> {
    if cancelled() {
        return Ok(None);
    }
    let read = || std::fs::read(path).with_context(|| format!("failed to read {}", path.display()));
    let mut data = read()?;
    if cancelled() {
        return Ok(None);
    }
    let mut decompressor = turbojpeg::Decompressor::new()
        .map_err(|error| anyhow!("turbojpeg init failed: {error}"))?;
    let header = decompressor
        .read_header(&data)
        .map_err(|error| anyhow!("turbojpeg header read failed: {error}"))?;

    let size = (header.width as u32, header.height as u32);
    let factor = pick_scaling_factor(size, least_edge(size));
    decompressor
        .set_scaling_factor(factor)
        .map_err(|error| anyhow!("turbojpeg rejected scaling factor: {error}"))?;

    let width = factor.scale(header.width);
    let height = factor.scale(header.height);
    let buffer_len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .filter(|bytes| *bytes <= limit.saturating_sub(data.len()))
        .ok_or(DecodeSafetyLimit { limit })?;
    let mut image = turbojpeg::Image {
        pixels: vec![0u8; buffer_len],
        width,
        pitch: width * 4,
        height,
        format: turbojpeg::PixelFormat::RGBA,
    };
    let shortened =
        factor == turbojpeg::ScalingFactor::ONE_EIGHTH && keep_what_an_eighth_shows(&mut data);
    if cancelled() {
        return Ok(None);
    }
    let mut decompressed = decompressor.decompress(&data, image.as_deref_mut());
    if decompressed.is_err() && shortened {
        // libjpeg-turbo does not notice every fault of a damaged file, and may
        // notice another one now. A file it accepts whole must not fail.
        if cancelled() {
            return Ok(None);
        }
        // Free the memory before the file is read again.
        drop(data);
        decompressed = decompressor.decompress(&read()?, image.as_deref_mut());
    }
    decompressed.map_err(|error| anyhow!("turbojpeg decompress failed: {error}"))?;

    let rgba = image::RgbaImage::from_raw(width as u32, height as u32, image.pixels)
        .context("turbojpeg produced an unexpected buffer size")?;
    if cancelled() {
        return Ok(None);
    }
    Ok(Some(SourceImage {
        image: DynamicImage::ImageRgba8(rgba),
        size,
        has_alpha: false,
    }))
}

/// The scales at which libjpeg-turbo decodes with SIMD, smallest first. It also
/// offers the eighths in between, but each of those is slower than the next
/// larger scale here.
const JPEG_SCALES: [turbojpeg::ScalingFactor; 4] = [
    turbojpeg::ScalingFactor::ONE_EIGHTH,
    turbojpeg::ScalingFactor::ONE_QUARTER,
    turbojpeg::ScalingFactor::ONE_HALF,
    turbojpeg::ScalingFactor::ONE,
];

/// Pick the smallest scale whose output still covers the size at `cap` in both
/// axes (so we never upscale).
fn pick_scaling_factor((width, height): (u32, u32), cap: u32) -> turbojpeg::ScalingFactor {
    let (target_width, target_height) = capped_dimensions((width, height), cap);
    JPEG_SCALES
        .into_iter()
        .find(|factor| {
            factor.scale(width as usize) >= target_width as usize
                && factor.scale(height as usize) >= target_height as usize
        })
        .unwrap_or(turbojpeg::ScalingFactor::ONE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progressive_jpeg::tests::{progressive as progressive_jpeg, with_colours_last};
    use image::{Luma, Rgb, Rgba, imageops::FilterType::Triangle};
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };
    use turbojpeg::raw;

    #[test]
    fn orienting_after_a_square_capped_resize_gives_the_same_dimensions() {
        let image = image::RgbaImage::new(301, 97);
        let resize = |image: image::RgbaImage| {
            DynamicImage::ImageRgba8(image)
                .resize(64, 64, Triangle)
                .into_rgba8()
        };
        for orientation in 1..=8 {
            let before = resize(orient(image.clone(), Some(orientation)));
            let after = orient(resize(image.clone()), Some(orientation));
            assert_eq!(
                before.dimensions(),
                after.dimensions(),
                "orientation {orientation}"
            );
        }
    }

    #[test]
    fn caps_oversized_images_on_both_axes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("big.png");
        image::RgbImage::new(2000, 1000).save(&path).unwrap();

        let rgba = decode_rgba_capped(&path, 512).unwrap();

        assert!(rgba.width() <= 512 && rgba.height() <= 512);
        assert_eq!(rgba.width(), 512); // long edge hits the cap
    }

    #[test]
    fn keeps_small_images_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("small.png");
        image::RgbImage::new(100, 80).save(&path).unwrap();

        let rgba = decode_rgba_capped(&path, 512).unwrap();

        assert_eq!((rgba.width(), rgba.height()), (100, 80));
    }

    #[test]
    fn decodes_jpeg_content_with_png_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("actually_jpeg.png");
        write_jpeg(&path, 32, 16);

        let rgba = decode_rgba_capped(&path, 512).unwrap();

        assert_eq!((rgba.width(), rgba.height()), (32, 16));
    }

    #[test]
    fn shrinking_matches_the_triangle_filter_of_the_image_crate() {
        for (width, height) in [(301, 200), (200, 301), (256, 3)] {
            let image = image::ImageBuffer::from_fn(width, height, |x, y| Rgb(picture(x, y)));
            let image = DynamicImage::ImageRgb16(image);
            for image in [
                DynamicImage::ImageLuma8(image.to_luma8()),
                DynamicImage::ImageLumaA8(image.to_luma_alpha8()),
                DynamicImage::ImageRgb8(image.to_rgb8()),
                DynamicImage::ImageRgba8(image.to_rgba8()),
                DynamicImage::ImageLuma16(image.to_luma16()),
                DynamicImage::ImageLumaA16(image.to_luma_alpha16()),
                DynamicImage::ImageRgba16(image.to_rgba16()),
                DynamicImage::ImageRgb32F(image.to_rgb32f()),
                DynamicImage::ImageRgba32F(image.to_rgba32f()),
                image,
            ] {
                for cap in [255, 166, 32, 1] {
                    let color = image.color();
                    let expected = image.resize(cap, cap, Triangle).to_rgba8();
                    let actual = into_rgba8(
                        shrink_to_cap(
                            image.clone(),
                            image.color().has_alpha(),
                            cap,
                            FilterType::Bilinear,
                        )
                        .unwrap(),
                    );

                    assert_eq!(actual.dimensions(), expected.dimensions());
                    // One step for each time a colour is rounded.
                    let difference = largest_difference(&actual, &expected);
                    assert!(
                        difference <= 2,
                        "{color:?} {width}x{height} at {cap}: {difference}"
                    );
                }
            }
        }
    }

    #[test]
    fn grey_images_convert_like_in_the_image_crate() {
        let grey = image::ImageBuffer::from_fn(256, 256, |x, y| Luma([(x * 256 + y) as u16]));
        let grey = DynamicImage::ImageLuma16(grey);
        for image in [
            DynamicImage::ImageLuma8(grey.to_luma8()),
            DynamicImage::ImageLumaA8(grey.to_luma_alpha8()),
            DynamicImage::ImageLumaA16(grey.to_luma_alpha16()),
            grey,
        ] {
            assert!(into_rgba8(image.clone()) == image.to_rgba8());
        }
    }

    #[test]
    fn floats_beyond_white_are_averaged_before_they_are_clipped() {
        // Half of the pixels are four times as bright as white, so their average
        // is white. Clipped first, it would be grey.
        let image = image::Rgb32FImage::from_fn(64, 64, |x, y| {
            Rgb([if (x + y) % 2 == 0 { 4.0 } else { 0.0 }; 3])
        });

        let shrunk = into_rgba8(
            shrink_to_cap(
                DynamicImage::ImageRgb32F(image),
                false,
                8,
                FilterType::Bilinear,
            )
            .unwrap(),
        );

        assert_eq!(shrunk.get_pixel(4, 4), &Rgba([255; 4]));
    }

    #[test]
    fn transparent_pixels_do_not_colour_their_neighbours() {
        // Opaque red next to transparent green.
        let image = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(300, 100, |x, _| {
            Rgba(if x < 149 {
                [255, 0, 0, 255]
            } else {
                [0, 255, 0, 0]
            })
        }));
        for image in [DynamicImage::ImageRgba16(image.to_rgba16()), image] {
            for filter in [FilterType::Bilinear, FilterType::Lanczos3] {
                let shrunk = into_rgba8(shrink_to_cap(image.clone(), true, 70, filter).unwrap());

                let mut blended = 0;
                for Rgba([red, green, blue, alpha]) in shrunk.pixels() {
                    assert_eq!((*green, *blue), (0, 0));
                    assert!(*alpha == 0 || *red >= 250, "red {red} at alpha {alpha}");
                    blended += usize::from((1..255).contains(alpha));
                }
                assert!(blended > 0, "the edge must fall inside a pixel");
            }
        }
    }

    #[test]
    fn jpeg_scale_is_the_smallest_fast_one_that_covers_the_cap() {
        for (size, cap, expected) in [
            ((8000, 4000), 8000, 1),
            ((8000, 4000), 4001, 1),
            ((8000, 4000), 4000, 2),
            ((8000, 4000), 2001, 2),
            ((8000, 4000), 2000, 4),
            ((4000, 8000), 1000, 8),
            ((8000, 4000), 10, 8),
            ((100, 80), u32::MAX, 1),
            // Rounded up, half of 4001 is 2001.
            ((4001, 3001), 2001, 2),
        ] {
            let factor = pick_scaling_factor(size, cap);
            assert_eq!((factor.num(), factor.denom()), (1, expected), "{size:?}");
        }
    }

    #[test]
    fn jpeg_scale_never_goes_below_the_target() {
        for width in (1..700).step_by(13) {
            for height in (1..700).step_by(17) {
                for cap in [1, 7, 64, 150, 333, 699] {
                    let factor = pick_scaling_factor((width, height), cap);
                    let (target_width, target_height) = capped_dimensions((width, height), cap);
                    assert!(factor.scale(width as usize) >= target_width as usize);
                    assert!(factor.scale(height as usize) >= target_height as usize);
                }
            }
        }
    }

    #[test]
    fn jpegs_are_shown_upright_for_every_orientation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.jpg");
        // Uncapped, resized from a full decode, resized from half the size and
        // decoded straight to the cap.
        for cap in [u32::MAX, 300, 150, 200] {
            write_jpeg(&path, 400, 240);
            let stored = DynamicImage::ImageRgba8(decode_rgba_capped(&path, cap).unwrap());
            for orientation in 1..=8 {
                write_jpeg(&path, 400, 240);
                set_exif_orientation(&path, orientation);

                let shown = decode_rgba_capped(&path, cap).unwrap();

                let expected = match orientation {
                    1 => stored.clone(),
                    2 => stored.fliph(),
                    3 => stored.rotate180(),
                    4 => stored.flipv(),
                    5 => stored.rotate90().fliph(),
                    6 => stored.rotate90(),
                    7 => stored.rotate270().fliph(),
                    _ => stored.rotate270(),
                };
                assert!(shown == expected.to_rgba8(), "{orientation} at {cap}");
            }
        }
    }

    #[test]
    fn a_progressive_jpeg_looks_like_the_same_picture_in_one_scan() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.jpg");
        let progressive = progressive_jpeg((800, 600), raw::TJSAMP_TJSAMP_420, 80, 0);
        let baseline = turbojpeg::transform(&Default::default(), &progressive).unwrap();
        // Decoded at 1/8, 1/4 and 1/2, and whole.
        for cap in [90, 200, 400, 800] {
            std::fs::write(&path, &baseline).unwrap();
            let expected = decode_rgba_capped(&path, cap).unwrap();
            std::fs::write(&path, &progressive).unwrap();
            let shown = decode_rgba_capped(&path, cap).unwrap();

            assert!(shown == expected, "at {cap}");
        }
    }

    #[test]
    fn damage_that_does_not_show_at_an_eighth_does_no_harm() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.jpg");
        let mut jpeg = progressive_jpeg((800, 600), raw::TJSAMP_TJSAMP_420, 80, 0);
        std::fs::write(&path, &jpeg).unwrap();
        let expected = decode_rgba_capped(&path, 100).unwrap();
        // The last scan holds the last bit of the brightness.
        let end = jpeg.len() - 2;
        jpeg.splice(end - 500..end, []);
        std::fs::write(&path, &jpeg).unwrap();

        assert!(decode_rgba_capped(&path, 100).unwrap() == expected);
    }

    #[test]
    fn a_damaged_jpeg_that_libjpeg_turbo_accepts_is_not_rejected_when_shortened() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.jpg");
        let jpeg = progressive_jpeg((800, 600), raw::TJSAMP_TJSAMP_420, 80, 7);
        let jpeg = with_colours_last(&jpeg);
        std::fs::write(&path, &jpeg).unwrap();
        let expected = decode_rgba_capped(&path, 100).unwrap();
        // A stray byte before a restart marker in the last scan. libjpeg-turbo
        // may complain only when it comes to a segment after that scan.
        let restart = |at: &usize| jpeg[*at] == 0xFF && matches!(jpeg[at + 1], 0xD0..=0xD7);
        let accepted = |at| {
            let damaged = [&jpeg[..at], &[0], &jpeg[at..]].concat();
            let decoded = turbojpeg::decompress(&damaged, turbojpeg::PixelFormat::RGB);
            decoded.is_ok().then_some(damaged)
        };
        let restarts = (0..jpeg.len() - 1).rev().filter(restart).take(20);
        let jpeg = restarts.into_iter().find_map(accepted).unwrap();
        assert!(keep_what_an_eighth_shows(&mut jpeg.clone()));
        std::fs::write(&path, &jpeg).unwrap();

        // The `image` crate would decode it whole and shrink that.
        assert!(decode_rgba_capped(&path, 100).unwrap() == expected);
    }

    #[test]
    fn jpeg_safety_limit_is_a_terminal_decode_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.jpg");
        write_jpeg(&path, 256, 256);

        // The scaled JPEG buffer exceeds the limit; the decode must not fall
        // back to the image crate, which would allocate the same buffer.
        let error = decode_source(&path, |_| u32::MAX, 64 * 1024, &|| false).unwrap_err();

        assert!(error.downcast_ref::<DecodeSafetyLimit>().is_some());
    }

    #[test]
    fn image_crate_allocations_follow_the_decode_limit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.png");
        image::RgbImage::new(256, 256).save(&path).unwrap();

        let error = decode_source(&path, |_| u32::MAX, 64 * 1024, &|| false).unwrap_err();

        assert!(error.chain().any(|cause| matches!(
            cause.downcast_ref::<image::ImageError>(),
            Some(image::ImageError::Limits(_))
        )));
    }

    #[test]
    fn rejects_an_oversized_encoded_file_before_reading_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.jpg");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(MIB as u64 + 1).unwrap();

        let error = estimate_image_decode(&path, DecodeSize::Capped(512), MIB).unwrap_err();

        assert!(error.downcast_ref::<DecodeSafetyLimit>().is_some());
    }

    #[test]
    fn accepts_a_large_16_bit_image_within_the_limit() {
        // An uncompressed 8000 px 16-bit RGBA TIFF stays well below the limit of
        // a machine with 8 GiB of memory.
        let limit = decode_memory_limit_for(Some(8 * 1024 * MIB as u64));
        let file = 8000 * 8000 * 8;
        for cap in [320, 3840, u32::MAX] {
            let peak = image_crate_peak_bytes(file, (8000, 8000), ColorType::Rgba16, cap).unwrap();

            assert!((512 * MIB..limit).contains(&peak), "{peak} at {cap}");
        }
    }

    #[test]
    fn an_image_too_large_to_count_exceeds_every_limit() {
        let size = (u32::MAX, u32::MAX);
        assert_eq!(
            image_crate_peak_bytes(0, size, ColorType::Rgba32F, u32::MAX),
            None
        );
    }

    #[test]
    fn the_estimate_covers_the_peak_of_the_decode_and_the_conversion() {
        let dir = tempfile::tempdir().unwrap();
        let image = image::ImageBuffer::from_fn(800, 600, |x, y| Rgb(picture(x, y)));
        let image = DynamicImage::ImageRgb16(image);
        let mut paths = Vec::new();
        let mut save = |image: DynamicImage, extension: &str| {
            let path = dir.path().join(format!("{}.{extension}", paths.len()));
            image.save(&path).unwrap();
            paths.push(path);
        };
        save(image.to_luma8().into(), "png");
        save(image.to_rgb8().into(), "png");
        save(image.to_rgba8().into(), "png");
        save(image.to_rgba16().into(), "png");
        save(image.to_rgb8().into(), "webp");
        save(image.to_rgb8().into(), "gif");
        save(image.to_rgb32f().into(), "tiff");
        for orientation in [1, 3, 5, 6] {
            let path = dir.path().join(format!("{orientation}.jpg"));
            write_jpeg(&path, 800, 600);
            set_exif_orientation(&path, orientation);
            paths.push(path);
        }

        let path = dir.path().join("progressive.jpg");
        let jpeg = progressive_jpeg((800, 600), raw::TJSAMP_TJSAMP_444, 95, 0);
        std::fs::write(&path, jpeg).unwrap();
        paths.push(path);

        let capped = [70, 400, 730, u32::MAX].map(DecodeSize::Capped);
        // Shrunk from the whole picture, decoded to half and to a quarter, and
        // larger lying down than standing up or the other way round.
        let shown = [(500, 500), (260, 260), (130, 130), (500, 150), (140, 600)]
            .map(|pane| DecodeSize::Shown { pane, cap: 3840 });
        for path in paths {
            for size in capped.into_iter().chain(shown) {
                let peak = peak_allocated_bytes(|| {
                    let image = decode_rgba(&path, size).unwrap();
                    let size = [image.width() as usize, image.height() as usize];
                    eframe::egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw());
                });
                let estimate = estimated_color_image_decode_bytes(&path, size).unwrap();

                // Tables and I/O buffers do not grow with the area.
                assert!(
                    peak <= estimate + MIB / 8,
                    "{} at {size:?}: {peak} bytes, estimated {estimate}",
                    path.display()
                );
            }
        }
    }

    #[test]
    fn decode_memory_limit_is_half_of_physical_memory() {
        assert_eq!(
            decode_memory_limit_for(Some(16 * 1024 * MIB as u64)),
            8 * 1024 * MIB
        );
        assert_eq!(
            decode_memory_limit_for(Some(256 * MIB as u64)),
            MIN_DECODE_MEMORY_LIMIT_BYTES
        );
        assert_eq!(
            decode_memory_limit_for(None),
            FALLBACK_DECODE_MEMORY_LIMIT_BYTES
        );
    }

    #[test]
    fn reports_physical_memory() {
        assert!(physical_memory_bytes().is_some_and(|bytes| bytes > 0));
        assert!(decode_memory_limit() >= MIN_DECODE_MEMORY_LIMIT_BYTES);
    }

    #[test]
    fn reports_the_oriented_uncapped_size_and_predicts_every_capped_one() {
        let dir = tempfile::tempdir().unwrap();
        for (width, height) in [(400, 300), (401, 299), (133, 411), (40, 30)] {
            for orientation in [1, 6] {
                let jpeg = dir.path().join("image.jpg");
                write_jpeg(&jpeg, width, height);
                set_exif_orientation(&jpeg, orientation);
                let png = dir.path().join("image.png");
                image::RgbImage::new(width, height).save(&png).unwrap();

                // A PNG written here has no EXIF, so it is not rotated.
                for (path, source_size, tolerance) in [
                    (
                        &jpeg,
                        oriented_size((width, height), Some(orientation.into())),
                        1,
                    ),
                    (&png, (width, height), 0),
                ] {
                    for cap in [64, 150, 370, u32::MAX] {
                        let decoded =
                            decode_rgba_cancellable(path, DecodeSize::Capped(cap), &|| false)
                                .unwrap()
                                .unwrap();

                        assert_eq!(decoded.source_size, source_size);
                        let predicted = capped_dimensions(source_size, cap);
                        let actual = decoded.image.dimensions();
                        // Only a scaled-down JPEG is rounded twice.
                        let tolerance = if actual == source_size { 0 } else { tolerance };
                        assert!(
                            predicted.0.abs_diff(actual.0) <= tolerance
                                && predicted.1.abs_diff(actual.1) <= tolerance,
                            "{source_size:?} at {cap}: {predicted:?} but got {actual:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_decode_for_a_pane_fits_the_upright_picture_and_is_good_enough() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.jpg");
        // A pane much wider than it is high, so turning the picture matters.
        let size = DecodeSize::Shown {
            pane: (800, 120),
            cap: 3840,
        };
        for (orientation, source_size, expected) in
            [(1, (600, 400), (270, 180)), (6, (400, 600), (120, 180))]
        {
            write_jpeg(&path, 600, 400);
            set_exif_orientation(&path, orientation);

            let decoded = decode_rgba_cancellable(&path, size, &|| false)
                .unwrap()
                .unwrap();

            assert_eq!(decoded.source_size, source_size);
            assert_eq!(decoded.image.dimensions(), expected);
        }

        // Half the size is good enough here, so it is not shrunk from the whole.
        let size = DecodeSize::Shown {
            pane: (300, 144),
            cap: 3840,
        };
        write_jpeg(&path, 600, 400);
        let half = decode_rgba(&path, size).unwrap();
        assert_eq!(half.dimensions(), (300, 200));
        assert!(size.is_met_by(half.dimensions(), (600, 400)));
    }

    /// Insert an EXIF segment that holds only an orientation tag.
    fn set_exif_orientation(path: &Path, orientation: u8) {
        let mut segment = b"\xff\xe1\x00\x22Exif\0\0MM\0\x2a\0\0\0\x08\0\x01".to_vec();
        segment.extend_from_slice(b"\x01\x12\0\x03\0\0\0\x01\0");
        segment.extend_from_slice(&[orientation, 0, 0, 0, 0, 0, 0]);
        let mut jpeg = std::fs::read(path).unwrap();
        jpeg.splice(2..2, segment);
        std::fs::write(path, jpeg).unwrap();
    }

    fn write_jpeg(path: &Path, width: u32, height: u32) {
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % u8::MAX as u32) as u8, (y % u8::MAX as u32) as u8, 180])
        });
        let mut file = std::fs::File::create(path).unwrap();
        image::codecs::jpeg::JpegEncoder::new(&mut file)
            .encode_image(&image)
            .unwrap();
    }

    thread_local! {
        /// Bytes this thread holds, and the most it has held. A test may free
        /// what another thread allocated, so the first can be negative.
        static ALLOCATED: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
    }

    /// The system allocator, counting per thread because tests run in parallel.
    /// Memory allocated inside C libraries is not seen.
    struct CountingAllocator;

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    fn count_allocation(change: isize) {
        // Fails while a thread is being torn down, which no test measures.
        let _ = ALLOCATED.try_with(|allocated| {
            let (current, peak) = allocated.get();
            let current = current + change;
            allocated.set((current, peak.max(current)));
        });
    }

    // SAFETY: every call is passed on unchanged to the system allocator, and
    // counting neither allocates nor panics.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count_allocation(layout.size() as isize);
            // SAFETY: the caller upholds the contract.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            count_allocation(layout.size() as isize);
            // SAFETY: the caller upholds the contract.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            count_allocation(-(layout.size() as isize));
            // SAFETY: the caller upholds the contract.
            unsafe { System.dealloc(pointer, layout) }
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            count_allocation(size as isize - layout.size() as isize);
            // SAFETY: the caller upholds the contract.
            unsafe { System.realloc(pointer, layout, size) }
        }
    }

    /// The most bytes `run` holds at once on top of what is held already.
    fn peak_allocated_bytes(run: impl FnOnce()) -> usize {
        let before = ALLOCATED.with(|allocated| {
            let (current, _) = allocated.get();
            allocated.set((current, current));
            current
        });
        run();
        let (_, peak) = ALLOCATED.with(Cell::get);
        (peak - before) as usize
    }

    /// Smooth areas, sharp edges and fine detail, in 16 bits per channel.
    fn picture(x: u32, y: u32) -> [u16; 3] {
        let edge = if (x / 37 + y / 23).is_multiple_of(2) {
            0
        } else {
            30_000
        };
        [
            (x * 90 % 65_536) as u16,
            (y * 40 % 35_000 + edge) as u16,
            ((x * 7919 + y * 104_729) % 65_536) as u16,
        ]
    }

    fn largest_difference(a: &image::RgbaImage, b: &image::RgbaImage) -> u8 {
        let pairs = a.as_raw().iter().zip(b.as_raw());
        pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
    }
}
