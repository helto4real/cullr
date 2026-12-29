//! cullr patch: move the window between the GPU and the CPU while it is open.
//!
//! [`GlutinWindowContext`] always holds one config, one context and one thing
//! to draw into. For the GPU that is the window's EGL surface. For the CPU it
//! is a [`CpuWindow`]: Mesa's software renderer draws into a [`Canvas`], and a
//! [`ShmPresenter`] copies that to the window. [`change`] replaces them all.

#![allow(unsafe_code)]

mod canvas;
mod shm_presenter;
#[cfg(test)]
mod tests;
mod texture_transfer;

use std::sync::Arc;

use egui::{ViewportBuilder, ViewportId};
use glow::HasContext as _;
use glutin::{
    config::{Config, ConfigTemplateBuilder},
    context::{NotCurrentContext, PossiblyCurrentContext},
    display::{Display, DisplayApiPreference, GlDisplay as _},
    prelude::{NotCurrentGlContext as _, PossiblyCurrentGlContext as _},
    surface::{GlSurface as _, Surface, WindowSurface},
};
use raw_window_handle::{HasDisplayHandle as _, HasWindowHandle as _, RawDisplayHandle};
use winit::{event_loop::ActiveEventLoop, window::Window};

use super::GlutinWindowContext;
use crate::{
    draw_device::{PresentError, Presented},
    native::epi_integration,
    DrawDevice, DrawDeviceChange, NativeOptions,
};
use canvas::Canvas;
use shm_presenter::ShmPresenter;
use texture_transfer::{move_textures, Side};

/// What is needed to create a context and a painter after launch.
pub(super) struct DrawOptions {
    gpu_config_template: ConfigTemplateBuilder,
    depth_bits: u8,
    stencil_bits: u8,
    shader_version: Option<egui_glow::ShaderVersion>,
    dithering: bool,
}

impl DrawOptions {
    pub fn new(native_options: &NativeOptions) -> Self {
        Self {
            gpu_config_template: super::config_template_builder(native_options),
            depth_bits: native_options.depth_buffer,
            stencil_bits: native_options.stencil_buffer,
            shader_version: native_options.shader_version,
            dithering: native_options.dithering,
        }
    }

    fn create_painter(&self, config: &Config) -> Result<egui_glow::Painter, String> {
        let gl = canvas::load_gl(config);
        egui_glow::Painter::new(gl, "", self.shader_version, self.dithering)
            .map_err(|err| err.to_string())
    }
}

/// The root window while the CPU draws it.
pub(super) struct CpuWindow {
    // Before the window, whose surface it uses.
    presenter: ShmPresenter,
    canvas: Canvas,

    /// Why the frame being drawn cannot be shown.
    frame_error: Option<String>,

    /// The GPU's config and with it its display, which take no video memory.
    /// `None` if the GPU has not been used yet.
    gpu_config: Option<Config>,

    window: Arc<Window>,
}

impl CpuWindow {
    fn new(
        window: &Arc<Window>,
        options: &DrawOptions,
        gpu_config: Option<Config>,
    ) -> Result<(NotCurrentContext, Self), String> {
        let presenter = create_presenter(window)?;
        let (context, canvas) = Canvas::new(
            options.depth_bits,
            options.stencil_bits,
            window.inner_size().into(),
        )?;
        let cpu = Self {
            presenter,
            canvas,
            frame_error: None,
            gpu_config,
            window: window.clone(),
        };
        Ok((context, cpu))
    }

    /// egui may replace the window.
    pub fn set_window(&mut self, window: &Arc<Window>) -> Result<(), String> {
        if !Arc::ptr_eq(&self.window, window) {
            self.presenter = create_presenter(window)?;
            self.window = window.clone();
        }
        Ok(())
    }

    /// Make the context current, for a picture of `size` pixels. Returns
    /// whether it is worthwhile to draw one.
    pub fn begin_frame(
        &mut self,
        context: Option<&PossiblyCurrentContext>,
        size: [u32; 2],
    ) -> bool {
        self.frame_error = match context {
            Some(context) => self.canvas.make_current(context, size).err(),
            None => Some("there is no context".to_owned()),
        };
        self.presenter.begin() && self.frame_error.is_none()
    }

    /// Show what was drawn since [`Self::begin_frame`].
    pub fn present(&mut self, gl: &glow::Context) -> Result<Presented, PresentError> {
        if let Some(err) = self.frame_error.take() {
            return Err(PresentError::Failed(err));
        }
        let Self {
            presenter, canvas, ..
        } = self;
        presenter.present(canvas.size(), |pixels| canvas.read(gl, pixels))
    }
}

fn create_presenter(window: &Window) -> Result<ShmPresenter, String> {
    let display = window.display_handle().map_err(|err| err.to_string())?;
    let window = window.window_handle().map_err(|err| err.to_string())?;
    ShmPresenter::new(display.as_raw(), window.as_raw())
}

/// The config that the window's display offers for the GPU, or an error if
/// there is none. `Ok(None)` where the CPU cannot draw the window anyway.
pub(super) fn find_gpu_config(
    event_loop: &ActiveEventLoop,
    template: &ConfigTemplateBuilder,
) -> crate::Result<Option<Config>> {
    match event_loop.display_handle().map(|handle| handle.as_raw()) {
        Ok(handle @ RawDisplayHandle::Wayland(_)) => find_config(handle, template).map(Some),
        _ => Ok(None),
    }
}

fn find_config(
    handle: RawDisplayHandle,
    template: &ConfigTemplateBuilder,
) -> crate::Result<Config> {
    let template = template.clone().build();
    // SAFETY: winit keeps the display open while its event loop exists.
    let display = unsafe { Display::new(handle, DisplayApiPreference::Egl) }?;
    // SAFETY: the template names no native window.
    let config = unsafe { display.find_configs(template.clone()) }?.next();
    config.ok_or_else(|| crate::Error::NoGlutinConfigs(template, "the list is empty".into()))
}

/// Like `GlowWinitApp::create_gpu_window`, without the GPU.
pub(super) fn create_cpu_window(
    egui_ctx: &egui::Context,
    event_loop: &ActiveEventLoop,
    native_options: &NativeOptions,
    viewport_builder: ViewportBuilder,
    window_settings: Option<egui_winit::WindowSettings>,
) -> Result<(GlutinWindowContext, egui_glow::Painter), String> {
    let display = event_loop.display_handle().map_err(|err| err.to_string())?;
    if !matches!(display.as_raw(), RawDisplayHandle::Wayland(_)) {
        return Err("this needs Wayland".to_owned());
    }

    let attributes =
        egui_winit::create_winit_window_attributes(egui_ctx, event_loop, viewport_builder.clone());
    let window = event_loop
        .create_window(attributes)
        .map_err(|err| format!("creating the window: {err}"))?;
    egui_winit::apply_viewport_builder_to_window(egui_ctx, &window, &viewport_builder);
    epi_integration::apply_window_settings(&window, window_settings);
    let window = Arc::new(window);

    let options = DrawOptions::new(native_options);
    let (context, cpu) = CpuWindow::new(&window, &options, None)?;
    let mut glutin = GlutinWindowContext::with_window(
        egui_ctx,
        native_options,
        viewport_builder,
        Some(window),
        cpu.canvas.config().clone(),
        context,
    );
    let painter = glutin.start_cpu(cpu)?;
    glutin
        .initialize_window(ViewportId::ROOT, event_loop)
        .map_err(|err| err.to_string())?;
    Ok((glutin, painter))
}

/// Draw the window with `device` from now on, if possible. `painter` is
/// replaced, and its context is current afterwards.
pub(super) fn change(
    glutin: &mut GlutinWindowContext,
    painter: &mut egui_glow::Painter,
    event_loop: &ActiveEventLoop,
    device: DrawDevice,
) -> DrawDeviceChange {
    let result = if device == glutin.draw_device() {
        Ok(Vec::new())
    } else {
        try_change(glutin, painter, event_loop, device)
    };
    let (error, lost_textures) = match result {
        Ok(lost_textures) => (None, lost_textures),
        Err(err) => (Some(err), Vec::new()),
    };
    DrawDeviceChange {
        device: glutin.draw_device(),
        error,
        lost_textures,
    }
}

fn try_change(
    glutin: &mut GlutinWindowContext,
    painter: &mut egui_glow::Painter,
    event_loop: &ActiveEventLoop,
    device: DrawDevice,
) -> Result<Vec<egui::TextureId>, String> {
    if glutin.viewports.len() > 1 {
        return Err("all windows but the root must be closed first".to_owned());
    }

    // Nothing of the old is touched until the new has proved to work.
    let old = glutin.take_drawing().ok_or("there is no context")?;
    let mut new_painter = match glutin.open(device, event_loop, &old) {
        Ok(new_painter) => new_painter,
        Err(err) => {
            glutin.release_context();
            if let Err(err) = old.make_current() {
                log::error!("Returning to the old renderer: {err}");
            }
            glutin.put_drawing(old);
            return Err(err);
        }
    };
    let new = glutin
        .take_drawing()
        .ok_or("the new renderer has no context")?;

    let mut lost = move_textures(
        &glutin.egui_ctx,
        &mut Side {
            painter,
            make_current: &|| old.make_current(),
        },
        &mut Side {
            painter: &mut new_painter,
            make_current: &|| new.make_current(),
        },
    );
    lost.extend(
        (0..glutin.native_textures.get())
            .map(super::native_texture_id)
            .filter(|id| painter.texture(*id).is_some()),
    );

    // OpenGL objects can only be deleted in their own context. If that fails
    // they go with the context, which is what returns the video memory anyway.
    match old.make_current() {
        Ok(()) => {
            painter.destroy();
            // SAFETY: the context is current.
            unsafe { painter.gl().finish() };
        }
        Err(err) => log::warn!("Cleaning up the old renderer: {err}"),
    }
    *painter = new_painter;
    old.close();

    if let Err(err) = new.make_current() {
        log::error!("Continuing with the new renderer: {err}");
    }
    canvas::drain_errors(painter.gl());
    glutin.put_drawing(new);

    let max_texture_side = painter.max_texture_side();
    glutin.max_texture_side = Some(max_texture_side);
    for viewport in glutin.viewports.values_mut() {
        if let Some(egui_winit) = &mut viewport.egui_winit {
            egui_winit.set_max_texture_side(max_texture_side);
        }
    }
    Ok(lost)
}

/// Everything in [`GlutinWindowContext`] that belongs to one device.
struct Drawing {
    config: Config,
    context: PossiblyCurrentContext,
    target: Target,
}

enum Target {
    Gpu(Surface<WindowSurface>),
    Cpu(Box<CpuWindow>),
}

impl Drawing {
    fn make_current(&self) -> Result<(), String> {
        let context = &self.context;
        match &self.target {
            Target::Gpu(surface) => {
                if context.is_current() && surface.is_current(context) {
                    return Ok(());
                }
                // Without VRAM the window's buffers may be what fails, and
                // textures can be read without them.
                let result = context.make_current(surface);
                if let (Err(_), PossiblyCurrentContext::Egl(context)) = (&result, context) {
                    if context.make_current_surfaceless().is_ok() {
                        return Ok(());
                    }
                }
                result.map_err(|err| format!("making the GPU's context current: {err}"))
            }
            Target::Cpu(cpu) => cpu.canvas.make_current_again(context),
        }
    }

    /// EGL puts off destroying what is current, but glutin destroys the native
    /// window under a surface at once, so the order matters.
    fn close(self) {
        let Self {
            config: _config, // It keeps the display open, so it goes last.
            context,
            target,
        } = self;
        match context.make_not_current() {
            Ok(context) => {
                drop(target);
                drop(context);
            }
            Err(err) => log::warn!("Releasing the old context: {err}"),
        }
    }
}

impl GlutinWindowContext {
    /// Take out what draws the root window. The config stays, as a clone.
    fn take_drawing(&mut self) -> Option<Drawing> {
        let root = self.viewports.get_mut(&ViewportId::ROOT)?;
        if self.cpu.is_none() && root.gl_surface.is_none() {
            return None;
        }
        let context = if let Some(context) = self.current_gl_context.take() {
            context
        } else {
            self.not_current_gl_context
                .take()?
                .treat_as_possibly_current()
        };
        let target = if let Some(cpu) = self.cpu.take() {
            Target::Cpu(Box::new(cpu))
        } else {
            Target::Gpu(root.gl_surface.take()?)
        };
        Some(Drawing {
            config: self.gl_config.clone(),
            context,
            target,
        })
    }

    fn put_drawing(&mut self, drawing: Drawing) {
        self.gl_config = drawing.config;
        self.current_gl_context = Some(drawing.context);
        self.not_current_gl_context = None;
        match drawing.target {
            Target::Cpu(cpu) => self.cpu = Some(*cpu),
            Target::Gpu(surface) => {
                if let Some(root) = self.viewports.get_mut(&ViewportId::ROOT) {
                    root.gl_surface = Some(surface);
                }
            }
        }
    }

    /// Destroy the context and what it draws into, in the order that EGL needs.
    pub(super) fn release_context(&mut self) {
        if let Some(drawing) = self.take_drawing() {
            drawing.close();
        }
        self.current_gl_context = None;
        self.not_current_gl_context = None;
    }

    /// Start to draw with `device`, next to what [`Self::take_drawing`] took.
    fn open(
        &mut self,
        device: DrawDevice,
        event_loop: &ActiveEventLoop,
        old: &Drawing,
    ) -> Result<egui_glow::Painter, String> {
        let window = self
            .window_opt(ViewportId::ROOT)
            .ok_or("there is no window")?;
        match device {
            DrawDevice::Cpu => {
                let (context, cpu) =
                    CpuWindow::new(&window, &self.draw_options, Some(old.config.clone()))?;
                self.not_current_gl_context = Some(context);
                self.start_cpu(cpu)
            }
            DrawDevice::Gpu => {
                let known_config = match &old.target {
                    Target::Cpu(cpu) => cpu.gpu_config.clone(),
                    Target::Gpu(_) => None,
                };
                self.start_gpu(event_loop, &window, known_config)
                    .map_err(|err| err.to_string())
            }
        }
    }

    /// `not_current_gl_context` must be the one that came with `cpu`.
    fn start_cpu(&mut self, mut cpu: CpuWindow) -> Result<egui_glow::Painter, String> {
        self.gl_config = cpu.canvas.config().clone();
        let context = self
            .not_current_gl_context
            .take()
            .ok_or("there is no context")?
            .treat_as_possibly_current();
        let size = cpu.canvas.size();
        cpu.canvas.make_current(&context, size)?;
        self.current_gl_context = Some(context);
        self.cpu = Some(cpu);
        self.draw_options.create_painter(&self.gl_config)
    }

    fn start_gpu(
        &mut self,
        event_loop: &ActiveEventLoop,
        window: &Window,
        known_config: Option<Config>,
    ) -> crate::Result<egui_glow::Painter> {
        let error = |err: String| crate::Error::from(egui_glow::PainterError::from(err));
        self.gl_config = if let Some(config) = known_config {
            config
        } else {
            let display = window
                .display_handle()
                .map_err(|err| error(err.to_string()))?;
            find_config(display.as_raw(), &self.draw_options.gpu_config_template)?
        };
        let handle = window
            .window_handle()
            .map_err(|err| error(err.to_string()))?;
        let context = super::create_gl_context(&self.gl_config, Some(handle.as_raw()))?;
        self.not_current_gl_context = Some(context);
        // Creates the surface and makes the context current.
        self.initialize_window(ViewportId::ROOT, event_loop)?;
        let mut painter = self
            .draw_options
            .create_painter(&self.gl_config)
            .map_err(error)?;

        // Have the driver allocate the window's buffers now, while there is a
        // way back if they do not fit.
        painter.clear(window.inner_size().into(), [0.0; 4]);
        // SAFETY: the context is current.
        unsafe { painter.gl().finish() };
        match canvas::drain_errors(painter.gl()) {
            glow::NO_ERROR => Ok(painter),
            code => {
                painter.destroy();
                Err(error(format!("drawing on the GPU: GL error {code:#06x}")))
            }
        }
    }
}
