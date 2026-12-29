//! cullr patch: stands in for `draw_device.rs` where the CPU cannot draw the
//! window, since that takes Linux, Wayland and Mesa.

// These functions look like the ones they stand in for.
#![allow(
    dead_code,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_pass_by_value,
    clippy::unnecessary_wraps,
    clippy::unused_self
)]

use std::sync::Arc;

use egui::ViewportBuilder;
use glutin::{
    config::{Config, ConfigTemplateBuilder},
    context::PossiblyCurrentContext,
};
use winit::{event_loop::ActiveEventLoop, window::Window};

use super::GlutinWindowContext;
use crate::{
    draw_device::{PresentError, Presented},
    DrawDevice, DrawDeviceChange, NativeOptions,
};

const UNSUPPORTED: &str = "drawing on the CPU needs Linux and Wayland";

pub(super) struct DrawOptions;

impl DrawOptions {
    pub fn new(_native_options: &NativeOptions) -> Self {
        Self
    }
}

/// Never made here.
pub(super) struct CpuWindow;

impl CpuWindow {
    pub fn set_window(&mut self, _window: &Arc<Window>) -> Result<(), String> {
        Err(UNSUPPORTED.to_owned())
    }

    pub fn begin_frame(
        &mut self,
        _context: Option<&PossiblyCurrentContext>,
        _size: [u32; 2],
    ) -> bool {
        false
    }

    pub fn present(&mut self, _gl: &glow::Context) -> Result<Presented, PresentError> {
        Err(PresentError::Failed(UNSUPPORTED.to_owned()))
    }
}

pub(super) fn find_gpu_config(
    _event_loop: &ActiveEventLoop,
    _template: &ConfigTemplateBuilder,
) -> crate::Result<Option<Config>> {
    Ok(None)
}

pub(super) fn create_cpu_window(
    _egui_ctx: &egui::Context,
    _event_loop: &ActiveEventLoop,
    _native_options: &NativeOptions,
    _viewport_builder: ViewportBuilder,
    _window_settings: Option<egui_winit::WindowSettings>,
) -> Result<(GlutinWindowContext, egui_glow::Painter), String> {
    Err(UNSUPPORTED.to_owned())
}

pub(super) fn change(
    glutin: &mut GlutinWindowContext,
    _painter: &mut egui_glow::Painter,
    _event_loop: &ActiveEventLoop,
    device: DrawDevice,
) -> DrawDeviceChange {
    let now = glutin.draw_device();
    DrawDeviceChange {
        device: now,
        error: (device != now).then(|| UNSUPPORTED.to_owned()),
        lost_textures: Vec::new(),
    }
}

impl GlutinWindowContext {
    pub(super) fn release_context(&mut self) {}
}
