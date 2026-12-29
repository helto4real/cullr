//! cullr patch: an OpenGL context on the CPU, and the picture it draws into.
//!
//! The context comes from Mesa's software renderer, llvmpipe, whatever driver
//! the GPU uses. It draws into a pbuffer, which unlike a framebuffer object is
//! the default framebuffer, so [`egui_glow::Painter`], paint callbacks and
//! screenshots work as they do in a window.

#![allow(unsafe_code)]

use std::{num::NonZeroU32, sync::Arc};

use glow::HasContext as _;
use glutin::{
    api::egl,
    config::{Config, ConfigSurfaceTypes, ConfigTemplateBuilder, GlConfig as _},
    context::{ContextAttributesBuilder, NotCurrentContext, PossiblyCurrentContext},
    display::{Display, GetGlDisplay as _, GlDisplay as _},
    prelude::PossiblyCurrentGlContext as _,
    surface::{GlSurface as _, PbufferSurface, Surface, SurfaceAttributesBuilder},
};

/// `GL_PACK_INVERT_MESA`: read pixels top row first.
const PACK_INVERT: u32 = 0x8758;

/// The bytes of a pixel, both here and in the window's buffers.
pub(super) const BYTES_PER_PIXEL: usize = 4;

/// What the CPU draws into. It needs a context from [`Canvas::new`].
pub(super) struct Canvas {
    config: Config,
    surface: Surface<PbufferSurface>,
    size: [u32; 2],
}

impl Canvas {
    /// Open Mesa's software renderer. Leaves the current context alone.
    pub fn new(
        depth_bits: u8,
        stencil_bits: u8,
        size: [u32; 2],
    ) -> Result<(NotCurrentContext, Self), String> {
        let device = egl::device::Device::query_devices()
            .map_err(|err| format!("listing the EGL devices: {err}"))?
            .find(|device| device.extensions().contains("EGL_MESA_device_software"))
            .ok_or("Mesa's software renderer is not installed")?;
        // SAFETY: the device comes from EGL and there is no native display.
        let display = unsafe { egl::display::Display::with_device(&device, None) }
            .map(Display::Egl)
            .map_err(|err| format!("opening the software renderer: {err}"))?;

        let template = ConfigTemplateBuilder::new()
            .with_surface_type(ConfigSurfaceTypes::PBUFFER)
            .with_depth_size(depth_bits)
            .with_stencil_size(stencil_bits)
            .build();
        // SAFETY: the template names no native window.
        let config = unsafe { display.find_configs(template) }
            .map_err(|err| format!("listing the software renderer's configs: {err}"))?
            // EGL lists deeper colors first, but those need converting.
            .min_by_key(|config| {
                (
                    config.color_buffer_type() != Some(RGB8),
                    config.num_samples(),
                )
            })
            .ok_or("the software renderer has no config that fits")?;

        // SAFETY: there is no native window to outlive.
        let context = unsafe {
            display.create_context(&config, &ContextAttributesBuilder::new().build(None))
        }
        .map_err(|err| format!("creating the software context: {err}"))?;
        let surface = create_pbuffer(&config, size)?;
        Ok((
            context,
            Self {
                config,
                surface,
                size,
            },
        ))
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Give the picture this size, and make it and `context` current.
    pub fn make_current(
        &mut self,
        context: &PossiblyCurrentContext,
        size: [u32; 2],
    ) -> Result<(), String> {
        if self.size != size {
            let surface = create_pbuffer(&self.config, size)?;
            context
                .make_current(&surface)
                .map_err(|err| format!("switching to the resized picture: {err}"))?;
            self.surface = surface;
            self.size = size;
            Ok(())
        } else {
            self.make_current_again(context)
        }
    }

    /// Like [`Self::make_current`], with the size it has.
    pub fn make_current_again(&self, context: &PossiblyCurrentContext) -> Result<(), String> {
        if context.is_current() && self.surface.is_current(context) {
            return Ok(());
        }
        context
            .make_current(&self.surface)
            .map_err(|err| format!("making the software context current: {err}"))
    }

    /// Copy the picture to `target` as rows of B, G, R, A bytes, the top one
    /// first. The context must be current.
    pub fn read(&self, gl: &glow::Context, target: &mut [u8]) -> Result<(), String> {
        let [width, height] = self.size.map(|side| side as usize);
        let row_bytes = width * BYTES_PER_PIXEL;
        assert_eq!(target.len(), row_bytes * height, "wrong buffer size");
        drain_errors(gl);
        // OpenGL's first row is the bottom one. Mesa can turn that around
        // while it copies, which saves a second pass over the picture.
        let inverts = gl.supported_extensions().contains("GL_MESA_pack_invert");
        reset_pack_state(gl);
        // SAFETY: the state is reset, so OpenGL fills `target` exactly.
        unsafe {
            if inverts {
                gl.pixel_store_i32(PACK_INVERT, 1);
            }
            gl.read_pixels(
                0,
                0,
                width as i32,
                height as i32,
                glow::BGRA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(target)),
            );
            if inverts {
                gl.pixel_store_i32(PACK_INVERT, 0);
            }
        }
        match drain_errors(gl) {
            glow::NO_ERROR => {}
            error => return Err(format!("reading the picture: GL error {error:#06x}")),
        }
        if !inverts {
            flip_rows(target, row_bytes);
        }
        Ok(())
    }
}

/// Put the last row first.
pub(super) fn flip_rows(pixels: &mut [u8], row_bytes: usize) {
    let height = pixels.len() / row_bytes;
    let (top, bottom) = pixels.split_at_mut(height / 2 * row_bytes);
    let bottom = bottom.rchunks_exact_mut(row_bytes);
    for (top, bottom) in top.chunks_exact_mut(row_bytes).zip(bottom) {
        top.swap_with_slice(bottom);
    }
}

const RGB8: glutin::config::ColorBufferType = glutin::config::ColorBufferType::Rgb {
    r_size: 8,
    g_size: 8,
    b_size: 8,
};

fn create_pbuffer(config: &Config, size: [u32; 2]) -> Result<Surface<PbufferSurface>, String> {
    let [width, height] = size.map(|side| NonZeroU32::new(side).unwrap_or(NonZeroU32::MIN));
    let attributes = SurfaceAttributesBuilder::<PbufferSurface>::new().build(width, height);
    // SAFETY: a pbuffer has no native counterpart.
    unsafe { config.display().create_pbuffer_surface(config, &attributes) }
        .map_err(|err| format!("creating a {width}x{height} picture: {err}"))
}

/// The OpenGL functions of `config`'s driver.
pub(super) fn load_gl(config: &Config) -> Arc<glow::Context> {
    let display = config.display();
    // SAFETY: the loader belongs to the driver of the current context.
    Arc::new(unsafe {
        glow::Context::from_loader_function_cstr(|name| display.get_proc_address(name))
    })
}

/// Undo what the app may have set, which decides where pixels are written.
pub(super) fn reset_pack_state(gl: &glow::Context) {
    // SAFETY: plain state changes.
    unsafe {
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        let version = gl.version();
        if !version.is_embedded || version.major >= 3 {
            gl.pixel_store_i32(glow::PACK_ROW_LENGTH, 0);
            gl.pixel_store_i32(glow::PACK_SKIP_ROWS, 0);
            gl.pixel_store_i32(glow::PACK_SKIP_PIXELS, 0);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
        }
    }
}

/// The first of OpenGL's pending errors. The rest are dropped.
pub(super) fn drain_errors(gl: &glow::Context) -> u32 {
    let mut first = glow::NO_ERROR;
    // A lost context reports errors forever.
    for _ in 0..16 {
        // SAFETY: glGetError has no preconditions.
        match unsafe { gl.get_error() } {
            glow::NO_ERROR => break,
            error if first == glow::NO_ERROR => first = error,
            _ => {}
        }
    }
    first
}
