//! cullr patch: which processor draws the window, and how the app changes it.
//!
//! The work is done in `native/glow_integration/draw_device.rs`.

/// Which processor draws the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawDevice {
    /// The driver that OpenGL picks for the window, normally a graphics card's.
    Gpu,

    /// Mesa's software renderer. No video memory is allocated.
    ///
    /// Needs Linux, Wayland and Mesa.
    Cpu,
}

/// The outcome of [`crate::Frame::request_draw_device`].
#[derive(Clone, Debug)]
pub struct DrawDeviceChange {
    /// What draws the window now.
    pub device: DrawDevice,

    /// Why the requested device could not be used; the window is still drawn by `device`.
    pub error: Option<String>,

    /// Textures that did not survive the change; their handles draw nothing.
    ///
    /// Includes every texture registered with [`crate::Frame::register_native_glow_texture`],
    /// since only the app knows what is in it.
    pub lost_textures: Vec<egui::TextureId>,
}

/// What became of a picture that the CPU drew.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(all(target_os = "linux", feature = "wayland")), expect(dead_code))]
pub(crate) enum Presented {
    Shown,

    /// The compositor is still using every buffer. Try again after this time.
    Busy(std::time::Duration),
}

#[derive(Debug)]
#[cfg_attr(not(all(target_os = "linux", feature = "wayland")), expect(dead_code))]
pub(crate) enum PresentError {
    /// The connection to the compositor is dead, so the window is too.
    Disconnected(String),

    /// This picture was not shown, but a later one may be.
    Failed(String),
}

/// What [`crate::Frame`] knows about the drawing.
pub(crate) struct DrawDeviceState {
    pub device: DrawDevice,
    pub requested: Option<DrawDevice>,
    pub present_failed: bool,
}

impl Default for DrawDeviceState {
    fn default() -> Self {
        Self {
            device: DrawDevice::Gpu,
            requested: None,
            present_failed: false,
        }
    }
}

impl crate::Frame {
    /// What draws the window.
    pub fn draw_device(&self) -> DrawDevice {
        self.draw_device.device
    }

    /// Move the window to `device` once the current frame is done.
    ///
    /// Then, or if that fails, [`crate::App::draw_device_changed`] is called. A change repaints
    /// the window; a failed one does not. Ignored by the `wgpu` renderer.
    ///
    /// The window, egui's state and egui's textures stay. [`Self::gl`] is a new
    /// context, without any of the objects that the app made in the old one.
    pub fn request_draw_device(&mut self, device: DrawDevice) {
        self.draw_device.requested = Some(device);
    }

    /// Whether the last frame could not be presented (`EGL_BAD_ALLOC` when VRAM is full).
    ///
    /// The window then still shows an older frame, and another attempt follows shortly.
    pub fn present_failed(&self) -> bool {
        self.draw_device.present_failed
    }
}
