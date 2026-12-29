//! cullr patch: carry egui's textures from one OpenGL context to another.

#![allow(unsafe_code)]

use egui::{epaint::ImageDelta, Color32, ColorImage, TextureId, TextureOptions};
use glow::HasContext as _;

use super::canvas::{drain_errors, reset_pack_state};

/// A painter and how to make its context current.
pub(super) struct Side<'a> {
    pub painter: &'a mut egui_glow::Painter,
    pub make_current: &'a dyn Fn() -> Result<(), String>,
}

/// How many bytes of textures to move at a time. A larger texture goes alone.
const BATCH_BYTES: usize = 64 * 1024 * 1024;

/// A texture to move, as egui knows it.
struct Moving {
    id: TextureId,
    texture: glow::Texture,
    size: [usize; 2],
    options: TextureOptions,
}

impl Moving {
    fn byte_len(&self) -> usize {
        self.size[0] * self.size[1] * std::mem::size_of::<Color32>()
    }
}

/// Move all of egui's textures from one painter to another, keeping their ids.
/// Returns those that did not survive. Leaves either context current.
///
/// One batch is moved at a time and deleted at its source, so that they never
/// all exist twice.
pub(super) fn move_textures(
    egui_ctx: &egui::Context,
    from: &mut Side<'_>,
    to: &mut Side<'_>,
) -> Vec<TextureId> {
    // A size may be newer than the texture in OpenGL, if the app has replaced
    // the image since the last frame. What is moved is then of no use, but
    // the next frame uploads the new image before it draws anything.
    let textures: Vec<Moving> = egui_ctx
        .tex_manager()
        .read()
        .allocated()
        .filter_map(|(id, meta)| {
            // Without a texture, the next frame uploads it for the first time.
            Some(Moving {
                id: *id,
                texture: from.painter.texture(*id)?,
                size: meta.size,
                options: meta.options,
            })
        })
        .collect();

    let mut lost = Vec::new();
    for batch in batches(&textures) {
        let images = match (from.make_current)() {
            Ok(()) => {
                let images = read_textures(from.painter.gl(), batch);
                for moving in batch {
                    from.painter.free_texture(moving.id);
                }
                images
            }
            Err(err) => batch.iter().map(|_| Err(err.clone())).collect(),
        };
        for (moving, image) in batch.iter().zip(images) {
            let &Moving {
                id, size, options, ..
            } = moving;
            let moved = image.and_then(|image| {
                (to.make_current)()?;
                upload_texture(to.painter, id, &ImageDelta::full(image, options))
            });
            if let Err(err) = moved {
                if id == TextureId::default() && restore_font_atlas(egui_ctx, to, options).is_ok() {
                    continue;
                }
                log::warn!("Lost texture {id:?} of {size:?} pixels: {err}");
                lost.push(id);
            }
        }
    }
    lost
}

/// Split into runs of at most [`BATCH_BYTES`], or of one larger texture.
fn batches(textures: &[Moving]) -> impl Iterator<Item = &[Moving]> {
    let mut rest = textures;
    std::iter::from_fn(move || {
        let mut bytes = 0;
        let fitting = rest
            .iter()
            .take_while(|moving| {
                bytes += moving.byte_len();
                bytes <= BATCH_BYTES
            })
            .count();
        let (batch, others) = rest.split_at(fitting.max(1).min(rest.len()));
        rest = others;
        (!batch.is_empty()).then_some(batch)
    })
}

/// [`read_texture`] for each of them, but the GPU is only waited for once.
///
/// While another program keeps the GPU busy, every wait lasts as long as one of
/// that program's batches, tens of milliseconds, and reading one large texture
/// straight into memory waits many times.
fn read_textures(gl: &glow::Context, batch: &[Moving]) -> Vec<Result<ColorImage, String>> {
    read_through_buffer(gl, batch).unwrap_or_else(|err| {
        log::debug!("Reading textures one at a time: {err}");
        batch
            .iter()
            .map(|moving| read_texture(gl, moving.texture, moving.size))
            .collect()
    })
}

/// Have the GPU copy all the textures to a buffer in system memory, wait until
/// it is done and take them from there. An error means that none was read.
fn read_through_buffer(
    gl: &glow::Context,
    batch: &[Moving],
) -> Result<Vec<Result<ColorImage, String>>, String> {
    let version = gl.version();
    if version.major < 3 {
        return Err("this needs OpenGL 3".to_owned());
    }
    let total: usize = batch.iter().map(Moving::byte_len).sum();
    let total_i32 = i32::try_from(total).map_err(|err| err.to_string())?;
    if total == 0 {
        return Err("there is nothing to copy".to_owned());
    }

    drain_errors(gl);
    reset_pack_state(gl);
    // SAFETY: plain OpenGL calls. The buffer has room for every texture, and
    // is not used after it is deleted.
    unsafe {
        let buffer = gl.create_buffer()?;
        gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(buffer));
        gl.buffer_data_size(glow::PIXEL_PACK_BUFFER, total_i32, glow::STREAM_READ);
        let images = check(gl, "allocating a buffer").and_then(|()| {
            let copied = copy_to_bound_buffer(gl, batch);
            read_bound_buffer(gl, batch, copied, total_i32)
        });
        gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
        gl.delete_buffer(buffer);
        drain_errors(gl);
        images
    }
}

/// Start to copy the textures to the bound buffer, one after the other.
fn copy_to_bound_buffer(gl: &glow::Context, batch: &[Moving]) -> Vec<Result<(), String>> {
    let mut offset = 0;
    batch
        .iter()
        .map(|moving| {
            let start = offset;
            offset += moving.byte_len();
            if moving.byte_len() == 0 {
                return Ok(());
            }
            with_framebuffer(gl, moving.texture, || {
                // SAFETY: the pack state is reset and the buffer has room.
                unsafe {
                    gl.read_pixels(
                        0,
                        0,
                        moving.size[0] as i32,
                        moving.size[1] as i32,
                        glow::RGBA,
                        glow::UNSIGNED_BYTE,
                        glow::PixelPackData::BufferOffset(start as u32),
                    );
                }
                check(gl, "copying it")
            })
        })
        .collect()
}

/// Wait for the copies to be done and take them out of the bound buffer.
fn read_bound_buffer(
    gl: &glow::Context,
    batch: &[Moving],
    copied: Vec<Result<(), String>>,
    total: i32,
) -> Result<Vec<Result<ColorImage, String>>, String> {
    // SAFETY: the range is the whole buffer. It is read before it is unmapped,
    // as bytes, which need no alignment.
    unsafe {
        let start = gl.map_buffer_range(glow::PIXEL_PACK_BUFFER, 0, total, glow::MAP_READ_BIT);
        if start.is_null() {
            return Err(format!(
                "mapping a buffer: GL error {:#06x}",
                drain_errors(gl)
            ));
        }
        let mut rest = std::slice::from_raw_parts(start.cast_const(), total as usize);
        let images = batch
            .iter()
            .zip(copied)
            .map(|(moving, copied)| {
                let (bytes, others) = rest.split_at(moving.byte_len());
                rest = others;
                copied.map(|()| {
                    let mut image = ColorImage::new(moving.size, Color32::TRANSPARENT);
                    bytemuck::cast_slice_mut(&mut image.pixels).copy_from_slice(bytes);
                    image
                })
            })
            .collect();
        gl.unmap_buffer(glow::PIXEL_PACK_BUFFER);
        check(gl, "reading a buffer")?;
        Ok(images)
    }
}

/// Without its font atlas egui shows no text, and the app cannot bring it back
/// since it does not own it. egui keeps a copy, so use that.
fn restore_font_atlas(
    egui_ctx: &egui::Context,
    to: &mut Side<'_>,
    options: TextureOptions,
) -> Result<(), String> {
    (to.make_current)()?;
    let image = egui_ctx.fonts(|fonts| fonts.image());
    upload_texture(
        to.painter,
        TextureId::default(),
        &ImageDelta::full(image, options),
    )
}

/// The texels of a texture made by [`egui_glow::Painter`], exactly as they
/// were uploaded: premultiplied, and still encoded if the format is sRGB.
fn read_texture(
    gl: &glow::Context,
    texture: glow::Texture,
    size: [usize; 2],
) -> Result<ColorImage, String> {
    let mut image = ColorImage::new(size, Color32::TRANSPARENT);
    if image.pixels.is_empty() {
        return Ok(image);
    }
    drain_errors(gl);
    reset_pack_state(gl);
    with_framebuffer(gl, texture, || {
        // SAFETY: the pack state is reset, so OpenGL fills `pixels` exactly.
        unsafe {
            gl.read_pixels(
                0,
                0,
                size[0] as i32,
                size[1] as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(bytemuck::cast_slice_mut(&mut image.pixels))),
            );
        }
        check(gl, "reading it")
    })?;
    Ok(image)
}

fn upload_texture(
    painter: &mut egui_glow::Painter,
    id: TextureId,
    delta: &ImageDelta,
) -> Result<(), String> {
    let [width, height] = delta.image.size();
    let max_side = painter.max_texture_side();
    if width.max(height) > max_side {
        return Err(format!(
            "larger than the {max_side} pixels this renderer can take"
        ));
    }
    let gl = painter.gl().clone();
    drain_errors(&gl);
    painter.set_texture(id, delta);
    let uploaded = check(&gl, "uploading it").and_then(|()| {
        // A debug build of the painter takes the error and only logs it, but
        // a texture without storage cannot be rendered to.
        match painter.texture(id) {
            Some(texture) if width > 0 && height > 0 => with_framebuffer(&gl, texture, || Ok(())),
            _ => Ok(()),
        }
    });
    // SAFETY: a plain state change.
    unsafe { gl.bind_texture(glow::TEXTURE_2D, None) };
    if uploaded.is_err() {
        painter.free_texture(id);
    }
    uploaded
}

/// Run `f` with a framebuffer bound that has `texture` as its picture.
fn with_framebuffer(
    gl: &glow::Context,
    texture: glow::Texture,
    f: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    // SAFETY: the framebuffer exists until it is deleted at the end.
    unsafe {
        let framebuffer = gl.create_framebuffer()?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(texture),
            0,
        );
        let result = match gl.check_framebuffer_status(glow::FRAMEBUFFER) {
            glow::FRAMEBUFFER_COMPLETE => f(),
            status => Err(format!("it is unusable: framebuffer status {status:#06x}")),
        };
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.delete_framebuffer(framebuffer);
        drain_errors(gl);
        result
    }
}

fn check(gl: &glow::Context, what: &str) -> Result<(), String> {
    match drain_errors(gl) {
        glow::NO_ERROR => Ok(()),
        error => Err(format!("{what}: GL error {error:#06x}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_keep_the_order_and_only_a_large_texture_exceeds_the_limit() {
        // In MiB, as the heights of textures 1 MiB per row.
        let split = |sizes: &[usize]| -> Vec<Vec<usize>> {
            let textures: Vec<Moving> = sizes
                .iter()
                .map(|&height| Moving {
                    id: TextureId::default(),
                    texture: glow::NativeTexture(std::num::NonZeroU32::MIN),
                    size: [1024 * 1024 / 4, height],
                    options: TextureOptions::LINEAR,
                })
                .collect();
            batches(&textures)
                .map(|batch| batch.iter().map(|moving| moving.size[1]).collect())
                .collect()
        };

        assert!(split(&[]).is_empty());
        assert_eq!(split(&[0]), [[0]]);
        assert_eq!(
            split(&[40, 24, 1, 200, 60, 5]),
            [vec![40, 24], vec![1], vec![200], vec![60], vec![5]]
        );
    }
}
