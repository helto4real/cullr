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

/// Move all of egui's textures from one painter to another, keeping their ids.
/// Returns those that did not survive. Leaves either context current.
///
/// One texture is moved at a time and deleted at its source, so that they
/// never all exist twice.
pub(super) fn move_textures(
    egui_ctx: &egui::Context,
    from: &mut Side<'_>,
    to: &mut Side<'_>,
) -> Vec<TextureId> {
    // A size may be newer than the texture in OpenGL, if the app has replaced
    // the image since the last frame. What is moved is then of no use, but
    // the next frame uploads the new image before it draws anything.
    let textures: Vec<(TextureId, [usize; 2], TextureOptions)> = egui_ctx
        .tex_manager()
        .read()
        .allocated()
        .map(|(id, meta)| (*id, meta.size, meta.options))
        .collect();

    let mut lost = Vec::new();
    for (id, size, options) in textures {
        let Some(texture) = from.painter.texture(id) else {
            continue; // The next frame uploads it for the first time.
        };
        let image = (from.make_current)().and_then(|()| {
            let image = read_texture(from.painter.gl(), texture, size);
            from.painter.free_texture(id);
            image
        });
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
    lost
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
