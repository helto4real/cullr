//! How many pixels to decode a picture to.

/// Pixels along each axis of a preview for every one it covers on screen.
///
/// The GPU takes one bilinear sample per screen pixel. A texture of exactly the
/// size shown goes soft whenever its pixels fall between those of the screen,
/// which its position decides. Compared with an ideal resize of detailed 12 to
/// 24 MP pictures, it keeps only 55-70 % of the contrast between neighbouring
/// pixels, whereas this much with a Lanczos filter keeps 93-100 % wherever it is.
const BEST_OVERSAMPLING: f64 = 1.5;
/// The least that will do. In between, a JPEG is left at the size libjpeg-turbo
/// scaled it to, and a texture made for a slightly smaller pane is kept. Any
/// lower, halved 12 MP photos end up further from the ideal than when the GPU
/// shrinks a 3840 px texture.
const LEAST_OVERSAMPLING: f64 = 1.35;

/// How large to decode a picture. It is never enlarged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeSize {
    /// Whole, unless an edge is longer than this.
    Capped(u32),
    /// Sharp when shown fitted into a pane of this many screen pixels, with no
    /// edge longer than `cap`.
    Shown { pane: (u32, u32), cap: u32 },
}

impl DecodeSize {
    /// The longest edge that a larger `picture` is scaled down to. Both sizes
    /// are of the picture as displayed, upright.
    pub(crate) fn best_edge(self, picture: (u32, u32)) -> u32 {
        self.edge(picture, BEST_OVERSAMPLING)
    }

    /// The longest edge from which on a decode of `picture` is good enough.
    pub(crate) fn least_edge(self, picture: (u32, u32)) -> u32 {
        self.edge(picture, LEAST_OVERSAMPLING)
    }

    fn edge(self, (width, height): (u32, u32), oversampling: f64) -> u32 {
        match self {
            Self::Capped(cap) => cap,
            Self::Shown { pane, cap } => {
                let (width, height) = (f64::from(width.max(1)), f64::from(height.max(1)));
                let scale = (f64::from(pane.0) / width).min(f64::from(pane.1) / height);
                let edge = (width.max(height) * scale * oversampling).ceil();
                edge.clamp(1.0, f64::from(cap.max(1))) as u32
            }
        }
    }

    /// Whether to scale down with a filter that costs more and keeps more
    /// detail. Thumbnails are small and many, so they do without.
    pub(crate) fn is_detailed(self) -> bool {
        matches!(self, Self::Shown { .. })
    }
}

/// Size of a `width` by `height` picture scaled down to edges of at most `cap`.
/// A scaled-down JPEG may differ by a pixel, because it is rounded twice.
pub(crate) fn capped_dimensions((width, height): (u32, u32), cap: u32) -> (u32, u32) {
    let width = f64::from(width.max(1));
    let height = f64::from(height.max(1));
    let cap = f64::from(cap.max(1));
    let scale = (cap / width).min(cap / height).min(1.0);
    (
        (width * scale).round().max(1.0) as u32,
        (height * scale).round().max(1.0) as u32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const PANE: (u32, u32) = (1900, 1037);
    const SHOWN: DecodeSize = DecodeSize::Shown {
        pane: PANE,
        cap: 3840,
    };

    fn best(size: DecodeSize, picture: (u32, u32)) -> (u32, u32) {
        capped_dimensions(picture, size.best_edge(picture))
    }

    #[test]
    fn a_preview_has_one_and_a_half_pixels_for_each_on_screen() {
        // Shown at 1383x1037, 1900x317, 778x1037 and 1037x1037.
        assert_eq!(best(SHOWN, (8000, 6000)), (2074, 1555));
        assert_eq!(best(SHOWN, (12000, 2000)), (2850, 475));
        assert_eq!(best(SHOWN, (6000, 8000)), (1167, 1556));
        assert_eq!(best(SHOWN, (5000, 5000)), (1556, 1556));
    }

    #[test]
    fn a_decode_is_neither_enlarged_nor_above_the_cap() {
        for picture in [(1, 1), (640, 480), (1556, 1556)] {
            assert_eq!(best(SHOWN, picture), picture);
        }
        let large_pane = |cap| DecodeSize::Shown {
            pane: (3840, 2160),
            cap,
        };
        assert_eq!(best(large_pane(3840), (8000, 6000)), (3840, 2880));
        assert_eq!(best(large_pane(2048), (8000, 6000)), (2048, 1536));
        assert_eq!(best(DecodeSize::Capped(320), (8000, 6000)), (320, 240));
    }
}
