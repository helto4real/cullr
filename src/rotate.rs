//! Turning decoded pictures upright.
//!
//! A quarter turn reads the source along its columns. Taken row by row, every
//! pixel of a large picture then comes from another part of memory, so the
//! turns here go square by square.

use image::{RgbaImage, imageops};

/// Side of the squares, in pixels. Of 8, 16, 32 and 64 this was the fastest.
const SQUARE: usize = 32;
const PIXEL_BYTES: usize = 4;

/// Turn an image upright, given its EXIF orientation.
pub(crate) fn orient(mut image: RgbaImage, orientation: Option<u16>) -> RgbaImage {
    match orientation {
        Some(2) => imageops::flip_horizontal_in_place(&mut image),
        Some(3) => imageops::rotate180_in_place(&mut image),
        Some(4) => imageops::flip_vertical_in_place(&mut image),
        Some(5) => return swap_axes(&image, false, false),
        Some(6) => return rotate_clockwise(&image),
        Some(7) => return swap_axes(&image, true, true),
        Some(8) => return rotate_counter_clockwise(&image),
        _ => {}
    }
    image
}

pub(crate) fn rotate_clockwise(image: &RgbaImage) -> RgbaImage {
    swap_axes(image, false, true)
}

pub(crate) fn rotate_counter_clockwise(image: &RgbaImage) -> RgbaImage {
    swap_axes(image, true, false)
}

/// The pixel at (x, y) comes from (y, x) of the source, counted from its right
/// edge with `from_right` and from its bottom edge with `from_bottom`.
fn swap_axes(source: &RgbaImage, from_right: bool, from_bottom: bool) -> RgbaImage {
    let (source_width, source_height) = source.dimensions();
    let mut turned = RgbaImage::new(source_height, source_width);
    if source.is_empty() {
        return turned;
    }

    let (columns, rows) = (source_width as usize, source_height as usize);
    let (from, _) = source.as_chunks::<PIXEL_BYTES>();
    let (to, _) = turned.as_chunks_mut::<PIXEL_BYTES>();
    for (band, to) in to.chunks_mut(SQUARE * rows).enumerate() {
        let top = band * SQUARE;
        for left in (0..rows).step_by(SQUARE) {
            let right = (left + SQUARE).min(rows);
            for (line, to) in to.chunks_exact_mut(rows).enumerate() {
                let column = if from_right {
                    columns - 1 - (top + line)
                } else {
                    top + line
                };
                for (x, to) in (left..right).zip(&mut to[left..right]) {
                    let row = if from_bottom { rows - 1 - x } else { x };
                    *to = from[row * columns + column];
                }
            }
        }
    }
    turned
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, Rgba, metadata::Orientation};

    /// Every pixel differs from the others.
    fn numbered(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_fn(width, height, |x, y| Rgba((y * width + x).to_le_bytes()))
    }

    #[test]
    fn every_orientation_matches_the_image_crate() {
        let sizes = [
            (0, 0),
            (0, 5),
            (1, 1),
            (1, 40),
            (40, 1),
            (32, 64),
            (31, 33),
            (65, 100),
        ];
        for (width, height) in sizes {
            let source = numbered(width, height);
            for exif in 1..=8 {
                let mut expected = DynamicImage::ImageRgba8(source.clone());
                expected.apply_orientation(Orientation::from_exif(exif).unwrap());

                let oriented = orient(source.clone(), Some(exif.into()));

                assert!(
                    oriented == expected.into_rgba8(),
                    "{exif} of {width}x{height}"
                );
            }
        }
    }

    #[test]
    fn an_unknown_orientation_changes_nothing() {
        let source = numbered(3, 2);
        for orientation in [None, Some(0), Some(9), Some(262)] {
            assert_eq!(orient(source.clone(), orientation), source);
        }
    }
}
