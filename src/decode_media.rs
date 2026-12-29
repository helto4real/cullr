//! Decodes the picture of any kind of file: an image, or a video's first frame.

use std::path::Path;

use anyhow::Result;

use crate::{
    decode::{DecodedImage, decode_rgba_cancellable, estimated_color_image_decode_bytes},
    decode_size::DecodeSize,
    state::MediaKind,
    video,
};

/// Decode a file to about `size`. `reserve` gets the most bytes this may hold at
/// once, as soon as that is known, and returns a permit that is handed back with
/// the picture, or `None` to give up. `None` also means it was cancelled.
///
/// Thumbnails come through here too, those for the screen as well as those
/// decoded in the background. A faster source for them than the whole file, such
/// as the small picture a camera stores in it, belongs at the top.
pub(crate) fn decode_media<P>(
    path: &Path,
    kind: &MediaKind,
    size: DecodeSize,
    cancelled: &impl Fn() -> bool,
    reserve: impl FnOnce(usize) -> Result<Option<P>>,
) -> Result<Option<(DecodedImage, P)>> {
    match kind {
        MediaKind::Image(_) => {
            let bytes = estimated_color_image_decode_bytes(path, size)?;
            if cancelled() {
                return Ok(None);
            }
            let Some(permit) = reserve(bytes)? else {
                return Ok(None);
            };
            let decoded = decode_rgba_cancellable(path, size, cancelled)?;
            Ok(decoded.map(|decoded| (decoded, permit)))
        }
        // FFmpeg may retain a native-resolution source frame while producing
        // the scaled RGBA frame, so the reservation covers the stream's native
        // frames, which are known only once it is open.
        MediaKind::Video(_) => {
            let frame = video::decode_first_frame_rgba_reserving(path, size, cancelled, reserve)?;
            Ok(frame.map(
                |video::FirstFrame {
                     image,
                     source_size,
                     permit,
                 }| (DecodedImage { image, source_size }, permit),
            ))
        }
    }
}
