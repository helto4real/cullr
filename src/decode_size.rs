//! How many pixels to decode a picture to, and when the pane that decides it
//! has stopped changing.

use std::time::Duration;

/// Pixels along each axis of a preview for every one it covers on screen.
///
/// The GPU takes one bilinear sample per screen pixel. A texture of exactly the
/// size shown goes soft when its pixels fall between those of the screen, which
/// its position decides. Next to an ideal resize of detailed 12 and 24 MP
/// pictures, it then keeps half to two thirds of the contrast between
/// neighbouring pixels. With this many and a Lanczos filter, over 90 % remains
/// wherever they fall.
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

    /// Whether a `texture` of `picture` is good enough. One with all the pixels
    /// of the picture always is.
    pub(crate) fn is_met_by(self, texture: (u32, u32), picture: (u32, u32)) -> bool {
        let least = capped_dimensions(picture, self.least_edge(picture));
        // A scaled-down JPEG may be a pixel short.
        texture.0.saturating_add(1) >= least.0 && texture.1.saturating_add(1) >= least.1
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

/// How long the pane must keep its size before previews that have become too
/// small are decoded again. Dragging an edge changes it every frame.
const SETTLE_TIME: Duration = Duration::from_millis(150);

/// The size of the pane that shows previews.
#[derive(Debug, Default)]
pub(crate) struct Pane {
    /// In screen pixels. `None` until it has been laid out.
    size: Option<(u32, u32)>,
    /// When the size changed, in seconds. `None` for the first size, which there
    /// is no reason to wait for.
    resized_at: Option<f64>,
}

impl Pane {
    /// Note the size the pane has at the time `now`, in seconds.
    pub(crate) fn lay_out(&mut self, size: (u32, u32), now: f64) {
        // A minimized window has no size, and will return to the one it had.
        if size.0 == 0 || size.1 == 0 || self.size == Some(size) {
            return;
        }
        if self.size.is_some() {
            self.resized_at = Some(now);
        }
        self.size = Some(size);
    }

    pub(crate) fn size(&self) -> Option<(u32, u32)> {
        self.size
    }

    /// How long until the size counts as settled. `None` if it does.
    pub(crate) fn settles_in(&self, now: f64) -> Option<Duration> {
        let elapsed = Duration::from_secs_f64((now - self.resized_at?).max(0.0));
        SETTLE_TIME
            .checked_sub(elapsed)
            .filter(|remaining| !remaining.is_zero())
    }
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

    #[test]
    fn a_texture_is_good_enough_with_enough_pixels_or_all_there_are() {
        let photo = (8000, 6000);
        assert!(SHOWN.is_met_by((2074, 1556), photo));
        assert!(SHOWN.is_met_by((3840, 2880), photo), "larger than needed");
        assert!(SHOWN.is_met_by((2000, 1500), photo), "a halved JPEG");
        assert!(!SHOWN.is_met_by((1383, 1037), photo), "soft");
        assert!(!SHOWN.is_met_by((320, 240), photo));

        // A picture without more pixels than that.
        assert!(SHOWN.is_met_by((700, 500), (700, 500)));
        assert!(SHOWN.is_met_by((699, 500), (700, 500)), "rounded");
        assert!(!SHOWN.is_met_by((320, 229), (700, 500)));
    }

    #[test]
    fn what_is_decoded_for_a_size_always_meets_it() {
        for width in (1..9000).step_by(307) {
            for height in (1..9000).step_by(411) {
                for pane in [(1, 1), (333, 900), PANE, (5000, 3000)] {
                    for cap in [64, 2048, 3840] {
                        let size = DecodeSize::Shown { pane, cap };
                        let picture = (width, height);
                        assert!(size.is_met_by(best(size, picture), picture));
                    }
                }
            }
        }
    }

    #[test]
    fn small_changes_of_the_pane_need_no_new_decode() {
        let texture = best(SHOWN, (8000, 6000));
        let pane = |height| DecodeSize::Shown {
            pane: (1900, height),
            cap: 3840,
        };
        // As when the status bar goes away.
        assert!(pane(1080).is_met_by(texture, (8000, 6000)));
        assert!(!pane(1200).is_met_by(texture, (8000, 6000)));
    }

    #[test]
    fn a_pane_settles_once_it_has_kept_its_size_for_a_while() {
        let settle = SETTLE_TIME.as_secs_f64();
        let mut pane = Pane::default();
        assert_eq!((pane.size(), pane.settles_in(0.0)), (None, None));
        pane.lay_out((800, 600), 5.0);
        assert_eq!(pane.size(), Some((800, 600)));
        assert_eq!(pane.settles_in(5.0), None, "the first size is final");

        // Each step of a drag starts the wait anew.
        for step in 0..10 {
            let now = 6.0 + f64::from(step) * settle / 2.0;
            pane.lay_out((801 + step, 600), now);
            assert_eq!(pane.settles_in(now), Some(SETTLE_TIME));
        }
        let last = 6.0 + 9.0 * settle / 2.0;
        pane.lay_out((810, 600), last + settle / 2.0);
        assert!(pane.settles_in(last + settle / 2.0).is_some());
        assert_eq!(pane.settles_in(last + settle + 0.001), None);
    }

    #[test]
    fn a_minimized_window_keeps_the_size_of_its_pane() {
        let mut pane = Pane::default();
        pane.lay_out((0, 0), 0.0);
        assert_eq!(pane.size(), None);
        pane.lay_out((800, 600), 1.0);
        pane.lay_out((0, 0), 2.0);
        assert_eq!(pane.size(), Some((800, 600)));
        assert_eq!(pane.settles_in(2.0), None);
    }
}
