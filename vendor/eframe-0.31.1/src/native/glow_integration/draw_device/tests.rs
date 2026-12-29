//! None of these open a window or need a display server.
//!
//! `cargo test --locked -p eframe` in cullr's folder runs them. Timings:
//! `cargo test --release --locked -p eframe -- --ignored --nocapture speed`

#![allow(unsafe_code, clippy::print_stderr, clippy::undocumented_unsafe_blocks)]

mod compositor;

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use egui::{
    epaint::ImageDelta, Color32, ColorImage, TextureFilter, TextureHandle, TextureId,
    TextureOptions, TextureWrapMode,
};
use glow::HasContext as _;
use glutin::{
    api::egl::{device::Device, display::Display as EglDisplay},
    config::{ConfigSurfaceTypes, ConfigTemplateBuilder},
    context::{NotCurrentGlContext as _, PossiblyCurrentContext},
    display::{Display, GlDisplay as _},
};

use super::{
    canvas::{drain_errors, flip_rows, load_gl, Canvas},
    shm_presenter::{retry_delay, ShmPresenter},
    texture_transfer::{move_textures, Side},
};
use crate::draw_device::{PresentError, Presented};
use compositor::{Desktop, Picture};

// ----------------------------------------------------------------------------
// Contexts

/// A software context with a painter, current on this thread.
struct Software {
    canvas: Canvas,
    context: PossiblyCurrentContext,
    painter: egui_glow::Painter,
}

impl Software {
    /// `None` if Mesa's software renderer is not installed.
    fn new(size: [u32; 2]) -> Option<Self> {
        let is_installed = Device::query_devices().is_ok_and(|mut devices| {
            devices.any(|device| device.extensions().contains("EGL_MESA_device_software"))
        });
        if !is_installed {
            eprintln!("skipped: Mesa's software renderer is not installed");
            return None;
        }
        let (context, mut canvas) = Canvas::new(0, 0, size).unwrap();
        let context = context.treat_as_possibly_current();
        canvas.make_current(&context, size).unwrap();
        let painter = egui_glow::Painter::new(load_gl(canvas.config()), "", None, true).unwrap();
        Some(Self {
            canvas,
            context,
            painter,
        })
    }

    fn gl(&self) -> &glow::Context {
        self.painter.gl()
    }

    /// The canvas, as a compositor would read it.
    fn picture(&self) -> Picture {
        let size = self.canvas.size();
        let mut bytes = vec![0; size[0] as usize * size[1] as usize * 4];
        self.canvas.read(self.gl(), &mut bytes).unwrap();
        let pixels = bytes
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes([p[0], p[1], p[2], 0]))
            .collect();
        Picture { size, pixels }
    }
}

impl Drop for Software {
    fn drop(&mut self) {
        self.canvas.make_current_again(&self.context).unwrap();
        self.painter.destroy();
    }
}

/// Fill a rectangle that is given from the top left corner.
fn fill(gl: &glow::Context, height: u32, [x, y, w, h]: [u32; 4], [r, g, b]: [f32; 3]) {
    unsafe {
        gl.enable(glow::SCISSOR_TEST);
        let from_bottom = height - y - h;
        gl.scissor(x as i32, from_bottom as i32, w as i32, h as i32);
        gl.clear_color(r, g, b, 1.0);
        gl.clear(glow::COLOR_BUFFER_BIT);
        gl.disable(glow::SCISSOR_TEST);
    }
}

/// A picture that shows it if rows, columns or colors are mixed up.
fn draw_corners(gl: &glow::Context, size: [u32; 2]) -> Picture {
    fill(gl, size[1], [0, 0, size[0], size[1]], [0.0, 0.0, 0.0]);
    fill(gl, size[1], [0, 0, 2, 1], [1.0, 0.0, 0.0]);
    fill(gl, size[1], [size[0] - 1, 0, 1, 2], [0.0, 1.0, 0.0]);
    fill(gl, size[1], [0, size[1] - 1, 1, 1], [0.0, 0.0, 1.0]);
    let mut pixels = vec![0; size[0] as usize * size[1] as usize];
    let mut set = |x: u32, y: u32, color| pixels[(y * size[0] + x) as usize] = color;
    set(0, 0, 0xff_0000);
    set(1, 0, 0xff_0000);
    set(size[0] - 1, 0, 0x00_ff00);
    set(size[0] - 1, 1, 0x00_ff00);
    set(0, size[1] - 1, 0x00_00ff);
    Picture { size, pixels }
}

#[test]
fn the_picture_is_read_upright_with_the_right_colors_and_size() {
    let Some(mut software) = Software::new([7, 5]) else {
        return;
    };
    for size in [[7, 5], [333, 201], [64, 64], [5, 1031]] {
        software
            .canvas
            .make_current(&software.context, size)
            .unwrap();
        let expected = draw_corners(software.gl(), size);
        // What the app may have left behind must not matter.
        unsafe {
            software.gl().pixel_store_i32(glow::PACK_ALIGNMENT, 8);
            software.gl().pixel_store_i32(glow::PACK_ROW_LENGTH, 4096);
            software.gl().pixel_store_i32(glow::PACK_SKIP_ROWS, 3);
        }
        assert_eq!(software.picture(), expected);

        // Screenshots use the painter, and expect an ordinary framebuffer.
        let screenshot = software.painter.read_screen_rgba(size);
        let pixels = screenshot
            .pixels
            .iter()
            .map(|p| u32::from_be_bytes([0, p.r(), p.g(), p.b()]))
            .collect();
        assert_eq!(Picture { size, pixels }, expected);
        assert_eq!(drain_errors(software.gl()), glow::NO_ERROR);
    }
}

/// For a renderer that cannot do it while it copies.
#[test]
fn rows_are_flipped() {
    let mut rows = [0, 1, 2, 3, 4, 5];
    flip_rows(&mut rows, 2);
    assert_eq!(rows, [4, 5, 2, 3, 0, 1]);
    flip_rows(&mut rows, 3);
    assert_eq!(rows, [3, 0, 1, 4, 5, 2]);
    flip_rows(&mut rows, 6);
    assert_eq!(rows, [3, 0, 1, 4, 5, 2]);
}

#[test]
fn egui_and_paint_callbacks_draw_into_the_picture() {
    let size = [320, 200];
    let Some(mut software) = Software::new(size) else {
        return;
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let (ctx, output) = run_egui(size, {
        let calls = calls.clone();
        move |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::background());
            let rect = |x: f32, y: f32| egui::Rect::from_min_size([x, y].into(), [40.0; 2].into());
            painter.rect_filled(rect(0.0, 0.0), 0.0, Color32::RED);
            let calls = calls.clone();
            let clear = move |_, painter: &egui_glow::Painter| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert!(painter.intermediate_fbo().is_none());
                // The scissor rectangle is the callback's own.
                unsafe {
                    painter.gl().clear_color(0.0, 0.0, 1.0, 1.0);
                    painter.gl().clear(glow::COLOR_BUFFER_BIT);
                }
            };
            painter
                .with_clip_rect(rect(80.0, 100.0))
                .add(egui::PaintCallback {
                    rect: rect(80.0, 100.0),
                    callback: Arc::new(egui_glow::CallbackFn::new(clear)),
                });
        }
    });
    software.painter.clear(size, [0.0, 1.0, 0.0, 1.0]);
    paint(&mut software.painter, &ctx, size, output);

    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let picture = software.picture();
    let at = |x: u32, y: u32| picture.pixels[(y * size[0] + x) as usize];
    assert_eq!(at(20, 20), 0xff_0000);
    assert_eq!(at(100, 120), 0x00_00ff);
    assert_eq!([at(100, 80), at(20, 180), at(300, 20)], [0x00_ff00; 3]);
    assert_eq!(drain_errors(software.gl()), glow::NO_ERROR);
}

// ----------------------------------------------------------------------------
// Textures

fn run_egui(size: [u32; 2], ui: impl FnMut(&egui::Context)) -> (egui::Context, egui::FullOutput) {
    let ctx = egui::Context::default();
    let output = run_egui_again(&ctx, size, ui);
    (ctx, output)
}

fn run_egui_again(
    ctx: &egui::Context,
    size: [u32; 2],
    ui: impl FnMut(&egui::Context),
) -> egui::FullOutput {
    let size = egui::vec2(size[0] as f32, size[1] as f32);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(Default::default(), size)),
        max_texture_side: Some(16384),
        ..Default::default()
    };
    ctx.run(input, ui)
}

fn paint(
    painter: &mut egui_glow::Painter,
    ctx: &egui::Context,
    size: [u32; 2],
    output: egui::FullOutput,
) {
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    painter.paint_and_update_textures(
        size,
        output.pixels_per_point,
        &primitives,
        &output.textures_delta,
    );
}

/// Every byte value in every channel, also in combinations that premultiplied
/// alpha does not allow.
fn noise(size: [usize; 2], seed: u32) -> ColorImage {
    let mut state = seed;
    let pixels = (0..size[0] * size[1])
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let [r, g, b, a] = (state ^ (state >> 15)).to_be_bytes();
            Color32::from_rgba_premultiplied(r, g, b, a)
        })
        .collect();
    ColorImage { size, pixels }
}

fn options(index: usize) -> TextureOptions {
    let filters = [TextureFilter::Linear, TextureFilter::Nearest];
    let wraps = [
        TextureWrapMode::ClampToEdge,
        TextureWrapMode::Repeat,
        TextureWrapMode::MirroredRepeat,
    ];
    TextureOptions {
        magnification: filters[index % 2],
        minification: filters[index / 2 % 2],
        wrap_mode: wraps[index % 3],
        mipmap_mode: (index % 4 == 3).then_some(TextureFilter::Linear),
    }
}

/// The filters and wrap modes that OpenGL uses for a texture.
fn parameters(painter: &egui_glow::Painter, id: TextureId) -> [i32; 4] {
    let gl = painter.gl();
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, painter.texture(id));
        [
            glow::TEXTURE_MAG_FILTER,
            glow::TEXTURE_MIN_FILTER,
            glow::TEXTURE_WRAP_S,
            glow::TEXTURE_WRAP_T,
        ]
        .map(|name| gl.get_tex_parameter_i32(glow::TEXTURE_2D, name))
    }
}

/// What a texture holds. Unlike the code under test, this does not read it
/// through a framebuffer.
fn texels(painter: &egui_glow::Painter, id: TextureId, size: [usize; 2]) -> Vec<Color32> {
    let mut pixels = vec![Color32::PLACEHOLDER; size[0] * size[1]];
    let gl = painter.gl();
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, painter.texture(id));
        gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
        gl.get_tex_image(
            glow::TEXTURE_2D,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelPackData::Slice(Some(bytemuck::cast_slice_mut(&mut pixels))),
        );
    }
    assert_eq!(drain_errors(gl), glow::NO_ERROR);
    pixels
}

/// Upload textures and a font atlas with one context, move them to another
/// and back, and check them after every step.
fn check_round_trip(
    first: (&mut egui_glow::Painter, &dyn Fn() -> Result<(), String>),
    second: (&mut egui_glow::Painter, &dyn Fn() -> Result<(), String>),
) {
    let ctx = egui::Context::default();
    let sizes = [[1, 1], [3, 5], [257, 129], [1021, 7], [64, 64], [2, 777]];
    let textures: Vec<(TextureHandle, ColorImage)> = sizes
        .iter()
        .enumerate()
        .map(|(i, size)| {
            let image = noise(*size, i as u32);
            (
                ctx.load_texture(format!("{i}"), image.clone(), options(i)),
                image,
            )
        })
        .collect();

    first.1().unwrap();
    let output = run_egui_again(&ctx, [64, 64], |ctx| {
        ctx.debug_painter()
            .debug_text([0.0; 2].into(), egui::Align2::LEFT_TOP, Color32::RED, "Aå");
    });
    paint(first.0, &ctx, [64, 64], output);
    let font_atlas = || {
        let image = ctx.fonts(|fonts| fonts.image());
        let pixels: Vec<Color32> = image.srgba_pixels(None).collect();
        (image.size, pixels)
    };
    assert!(font_atlas().1.iter().any(|pixel| pixel.a() > 0));
    let expected_parameters: Vec<_> = textures
        .iter()
        .map(|(handle, _)| parameters(first.0, handle.id()))
        .collect();

    // Not uploaded yet, so there is nothing to move and nothing is lost.
    let _pending = ctx.load_texture("pending", noise([4, 4], 9), TextureOptions::LINEAR);

    let (mut from, mut to) = (first, second);
    for round in 0..4 {
        let lost = move_textures(
            &ctx,
            &mut Side {
                painter: from.0,
                make_current: from.1,
            },
            &mut Side {
                painter: to.0,
                make_current: to.1,
            },
        );
        assert_eq!(lost, [], "round {round}");
        to.1().unwrap();
        for ((handle, image), expected) in textures.iter().zip(&expected_parameters) {
            assert!(from.0.texture(handle.id()).is_none());
            assert!(
                texels(to.0, handle.id(), image.size) == image.pixels,
                "round {round}: {:?} changed",
                image.size
            );
            assert_eq!(parameters(to.0, handle.id()), *expected);
        }
        let (size, pixels) = font_atlas();
        assert!(texels(to.0, TextureId::default(), size) == pixels);
        std::mem::swap(&mut from, &mut to);
    }
}

#[test]
fn textures_keep_their_ids_contents_and_options() {
    let (Some(mut a), Some(mut b)) = (Software::new([64, 64]), Software::new([64, 64])) else {
        return;
    };
    check_round_trip(
        (&mut a.painter, &|| a.canvas.make_current_again(&a.context)),
        (&mut b.painter, &|| b.canvas.make_current_again(&b.context)),
    );
}

/// The real thing, except for the window. Uses a few MiB of video memory.
#[test]
fn textures_survive_a_round_trip_between_a_gpu_and_the_cpu() {
    let Some(mut software) = Software::new([64, 64]) else {
        return;
    };
    let mut tested = 0;
    for device in Device::query_devices().unwrap() {
        if device.extensions().contains("EGL_MESA_device_software") {
            continue;
        }
        let Some((context, mut painter)) = surfaceless(&device) else {
            continue;
        };
        eprintln!("testing with {}", unsafe {
            painter.gl().get_parameter_string(glow::RENDERER)
        });
        let PossiblyCurrentContext::Egl(egl_context) = &context else {
            unreachable!()
        };
        let make_current = || {
            egl_context
                .make_current_surfaceless()
                .map_err(|err| err.to_string())
        };
        check_round_trip(
            (&mut painter, &make_current),
            (&mut software.painter, &|| {
                software.canvas.make_current_again(&software.context)
            }),
        );
        make_current().unwrap();
        painter.destroy();
        tested += 1;
    }
    if tested == 0 {
        eprintln!("skipped: no EGL device is a usable GPU");
    }
}

/// A context without a window on a GPU, current on this thread.
fn surfaceless(device: &Device) -> Option<(PossiblyCurrentContext, egui_glow::Painter)> {
    let display = unsafe { EglDisplay::with_device(device, None) }.ok()?;
    let template = ConfigTemplateBuilder::new()
        .with_surface_type(ConfigSurfaceTypes::empty())
        .with_depth_size(0)
        .with_stencil_size(0)
        .build();
    let display = Display::Egl(display);
    let config = unsafe { display.find_configs(template) }.ok()?.next()?;
    let context = super::super::create_gl_context(&config, None).ok()?;
    let context = context.treat_as_possibly_current();
    let PossiblyCurrentContext::Egl(egl_context) = &context else {
        return None;
    };
    egl_context.make_current_surfaceless().ok()?;
    // Some devices are only a second way to reach the software renderer.
    let gl = load_gl(&config);
    if unsafe { gl.get_parameter_string(glow::RENDERER) }.contains("llvmpipe") {
        return None;
    }
    let painter = egui_glow::Painter::new(gl, "", None, true).ok()?;
    Some((context, painter))
}

#[test]
fn a_texture_that_cannot_be_moved_is_reported_and_the_others_survive() {
    let (Some(mut a), Some(mut b)) = (Software::new([64, 64]), Software::new([64, 64])) else {
        return;
    };
    let ctx = egui::Context::default();
    let load = |name: &str, seed| {
        let image = noise([16, 9], seed);
        (
            ctx.load_texture(name, image.clone(), TextureOptions::LINEAR),
            image,
        )
    };
    let (good, broken, unreadable) = (load("good", 1), load("broken", 2), load("unreadable", 3));
    a.canvas.make_current_again(&a.context).unwrap();
    let output = run_egui_again(&ctx, [64, 64], |ctx| {
        ctx.debug_painter()
            .debug_text([0.0; 2].into(), egui::Align2::LEFT_TOP, Color32::RED, "A");
    });
    paint(&mut a.painter, &ctx, [64, 64], output);
    let too_large = ctx.load_texture("too large", noise([20, 20], 4), TextureOptions::LINEAR);
    a.painter.set_texture(
        too_large.id(),
        &ImageDelta::full(noise([20, 20], 4), TextureOptions::LINEAR),
    );
    // Stands for a GPU that takes larger textures than the CPU does.
    ctx.tex_manager().write().set(
        too_large.id(),
        ImageDelta::full(
            noise([b.painter.max_texture_side() + 1, 1], 5),
            TextureOptions::LINEAR,
        ),
    );
    unsafe {
        a.gl()
            .delete_texture(a.painter.texture(broken.0.id()).unwrap());
        a.gl()
            .delete_texture(a.painter.texture(TextureId::default()).unwrap());
    }

    let mut lost = move_textures(
        &ctx,
        &mut Side {
            painter: &mut a.painter,
            make_current: &|| a.canvas.make_current_again(&a.context),
        },
        &mut Side {
            painter: &mut b.painter,
            make_current: &|| b.canvas.make_current_again(&b.context),
        },
    );
    lost.sort();
    assert_eq!(lost, [broken.0.id(), too_large.id()]);
    b.canvas.make_current_again(&b.context).unwrap();
    for id in &lost {
        assert!(b.painter.texture(*id).is_none());
    }
    for (handle, image) in [&good, &unreadable] {
        assert!(texels(&b.painter, handle.id(), image.size) == image.pixels);
    }
    // egui's own copy replaces the font atlas.
    let atlas = ctx.fonts(|fonts| fonts.image());
    let expected: Vec<Color32> = atlas.srgba_pixels(None).collect();
    assert!(texels(&b.painter, TextureId::default(), atlas.size) == expected);
}

#[test]
fn ids_of_registered_textures_are_not_used_again_with_a_new_painter() {
    let Some(mut software) = Software::new([8, 8]) else {
        return;
    };
    let count = std::cell::Cell::new(0);
    let register = |software: &mut Software| {
        let native = unsafe { software.gl().create_texture().unwrap() };
        let id = super::super::register_native_texture(&mut software.painter, &count, native);
        assert_eq!(software.painter.texture(id), Some(native));
        id
    };
    let first = [register(&mut software), register(&mut software)];
    drop(software);
    let mut software = Software::new([8, 8]).unwrap();
    assert!(!first.contains(&register(&mut software)));
}

// ----------------------------------------------------------------------------
// Presenting

/// One frame as the event loop does it. The picture depends on `seed`.
fn present(
    presenter: &mut ShmPresenter,
    size: [u32; 2],
    seed: u32,
) -> Result<Presented, PresentError> {
    presenter.begin();
    presenter.present(size, |pixels| {
        assert_eq!(pixels.len(), size[0] as usize * size[1] as usize * 4);
        for (pixel, value) in pixels.chunks_exact_mut(4).zip(expected(size, seed).pixels) {
            pixel.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    })
}

fn expected(size: [u32; 2], seed: u32) -> Picture {
    let pixels = (0..size[0] * size[1])
        .map(|i| (i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(0x9e37)) & 0xff_ffff)
        .collect();
    Picture { size, pixels }
}

/// A presenter that is ready, since the compositor has answered it.
fn desktop() -> Option<(Desktop, ShmPresenter)> {
    let mut desktop = Desktop::new()?;
    let presenter = desktop.presenter();
    desktop.run();
    Some((desktop, presenter))
}

#[track_caller]
fn assert_shown(result: Result<Presented, PresentError>) {
    assert_eq!(result.unwrap(), Presented::Shown);
}

#[track_caller]
fn assert_busy(result: Result<Presented, PresentError>) -> Duration {
    match result {
        Ok(Presented::Busy(delay)) => delay,
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_first_picture_waits_for_the_compositor_without_blocking() {
    let Some(mut desktop) = Desktop::new() else {
        return;
    };
    let mut presenter = desktop.presenter();
    assert_busy(present(&mut presenter, [30, 20], 1));
    desktop.run();
    assert_shown(present(&mut presenter, [30, 20], 1));
    desktop.run();
    assert_eq!(desktop.state.on_screen, Some(expected([30, 20], 1)));
}

#[test]
fn held_buffers_never_block_and_the_last_picture_is_shown_in_the_end() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    let size = [31, 17];
    for seed in 0..3 {
        assert_shown(present(&mut presenter, size, seed));
        desktop.run();
    }
    // The window is hidden, say, and the compositor keeps everything.
    let start = Instant::now();
    for seed in 3..100 {
        let delay = assert_busy(present(&mut presenter, size, seed));
        // However often the app repaints, the retry comes soon.
        assert!(delay <= start.elapsed().max(Duration::from_millis(4)));
        desktop.run();
    }
    assert!(start.elapsed() < Duration::from_secs(2));
    std::thread::sleep(Duration::from_millis(30));
    assert!(assert_busy(present(&mut presenter, size, 100)) >= Duration::from_millis(30));
    assert_eq!(desktop.state.commits, 3);

    // `release` checks that nobody wrote to the buffer meanwhile.
    desktop.release(1);
    assert_shown(present(&mut presenter, size, 13));
    desktop.run();
    assert_eq!(desktop.state.on_screen, Some(expected(size, 13)));
    // Busy again, and the delay starts from the beginning.
    assert_eq!(
        assert_busy(present(&mut presenter, size, 14)).as_millis(),
        4
    );
    desktop.release(3);
    assert_shown(present(&mut presenter, size, 15));
}

#[test]
fn retries_get_rarer_the_longer_the_buffers_are_busy() {
    let mut busy = Duration::ZERO;
    let delays = [(); 10].map(|()| {
        let delay = retry_delay(busy);
        busy += delay;
        delay.as_millis()
    });
    assert_eq!(delays, [4, 4, 8, 16, 32, 64, 128, 250, 250, 250]);
}

#[test]
fn a_compositor_that_copies_at_once_needs_one_buffer() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    for seed in 0..10 {
        assert_shown(present(&mut presenter, [31, 17], seed));
        desktop.run();
        assert_eq!(desktop.state.on_screen, Some(expected([31, 17], seed)));
        desktop.release(1);
    }
    assert_eq!(desktop.state.pools_made, 1);
}

/// The picture was not drawn if there was no buffer when it was begun, so it
/// must not be shown even if there is one at its end.
#[test]
fn a_picture_that_was_not_drawn_is_not_shown() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    for seed in 0..3 {
        assert_shown(present(&mut presenter, [8, 8], seed));
        desktop.run();
    }
    assert!(!presenter.begin());
    desktop.release(3);
    let result = presenter.present([8, 8], |_| panic!("there is no picture"));
    assert_busy(result);
    assert!(presenter.begin());
}

#[test]
fn a_resize_shows_the_new_size_whatever_the_compositor_holds() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    let sizes = [
        [40, 30],
        [41, 30],
        [44, 33], // Still fits in the memory for the first.
        [20, 50],
        [400, 300],
        [399, 300],
        [10, 10], // Gives the memory back.
        [1, 1],
        [400, 300],
    ];
    // Between none and all of the buffers are in use when the size changes.
    for held in 0..=2 {
        for (seed, size) in sizes.into_iter().cycle().take(40).enumerate() {
            assert_shown(present(&mut presenter, size, seed as u32));
            desktop.run();
            assert_eq!(desktop.state.on_screen, Some(expected(size, seed as u32)));
            let release = desktop.held().saturating_sub(held);
            desktop.release(release);
        }
    }

    // All are in use: nothing is shown until one is free, and then the
    // picture has the size of that moment.
    while desktop.held() < 3 {
        assert_shown(present(&mut presenter, [40, 30], 0));
        desktop.run();
    }
    let on_screen = desktop.state.on_screen.clone();
    assert_busy(present(&mut presenter, [90, 80], 1));
    desktop.run();
    assert_eq!(desktop.state.on_screen, on_screen);
    desktop.release(1);
    assert_shown(present(&mut presenter, [91, 80], 2));
    desktop.run();
    assert_eq!(desktop.state.on_screen, Some(expected([91, 80], 2)));
}

#[test]
fn a_resize_reuses_memory() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    for step in 0..20 {
        assert_shown(present(&mut presenter, [100 + step, 100 + step], step));
        desktop.run();
        desktop.release(1);
    }
    assert_eq!(desktop.state.pools_made, 1);
}

#[test]
fn impossible_sizes_are_an_error_and_not_the_end() {
    let Some((_desktop, mut presenter)) = desktop() else {
        return;
    };
    for size in [[0, 5], [40_000, 40_000]] {
        presenter.begin();
        let result = presenter.present(size, |_| Ok(()));
        assert!(matches!(result, Err(PresentError::Failed(_))), "{result:?}");
    }
    assert_shown(present(&mut presenter, [8, 8], 0));
}

#[test]
fn a_picture_that_cannot_be_read_is_not_shown() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    presenter.begin();
    let result = presenter.present([8, 8], |_| Err("no memory".to_owned()));
    assert!(matches!(result, Err(PresentError::Failed(_))), "{result:?}");
    desktop.run();
    assert_eq!(desktop.state.commits, 0);
    assert_shown(present(&mut presenter, [8, 8], 0));
}

#[test]
fn a_dead_connection_is_an_error() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    assert_shown(present(&mut presenter, [8, 8], 0));
    desktop.run();
    desktop.crash();
    let result = present(&mut presenter, [8, 8], 1);
    assert!(
        matches!(result, Err(PresentError::Disconnected(_))),
        "{result:?}"
    );
}

#[test]
fn a_protocol_error_is_an_error() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    assert_shown(present(&mut presenter, [8, 8], 0));
    desktop.run();
    desktop.complain();
    for _ in 0..2 {
        let result = present(&mut presenter, [8, 8], 1);
        let Err(PresentError::Disconnected(err)) = &result else {
            panic!("{result:?}")
        };
        assert!(err.contains("rotocol error 3"), "{err}");
    }
}

#[test]
fn a_compositor_without_shared_memory_is_an_error() {
    let Some(mut desktop) = Desktop::with_shm(false) else {
        return;
    };
    let mut presenter = desktop.presenter();
    desktop.run();
    let result = present(&mut presenter, [8, 8], 0);
    assert!(matches!(result, Err(PresentError::Failed(_))), "{result:?}");
}

/// Going to the GPU and back, over and over, on the same connection.
#[test]
fn presenters_can_come_and_go_while_their_buffers_are_on_the_screen() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    for round in 0..5 {
        for seed in 0..=round % 3 {
            assert_shown(present(&mut presenter, [50, 40], 10 * round + seed));
        }
        drop(presenter);
        desktop.run();
        assert!(desktop.state.on_screen.is_some());
        presenter = desktop.presenter();
        desktop.run();
        // The compositor is done with buffers that do not exist any more.
        desktop.release(desktop.held());
    }
    assert_shown(present(&mut presenter, [50, 40], 99));
    desktop.run();
    assert_eq!(desktop.state.on_screen, Some(expected([50, 40], 99)));
}

#[test]
fn what_the_cpu_draws_reaches_the_screen_unchanged() {
    let Some((mut desktop, mut presenter)) = desktop() else {
        return;
    };
    let Some(mut software) = Software::new([8, 8]) else {
        return;
    };
    for size in [[120, 81], [121, 81], [64, 200]] {
        assert!(presenter.begin());
        software
            .canvas
            .make_current(&software.context, size)
            .unwrap();
        let expected = draw_corners(software.gl(), size);
        assert_shown(presenter.present(size, |pixels| {
            software.canvas.read(software.painter.gl(), pixels)
        }));
        desktop.run();
        assert_eq!(desktop.state.on_screen, Some(expected));
    }
}

// ----------------------------------------------------------------------------
// Timings

#[test]
#[ignore = "prints timings"]
fn speed() {
    for size in [[1903, 2100], [3840, 2160]] {
        speed_at(size);
    }

    for (count, side) in [(500, 256), (20, 2048)] {
        let start = Instant::now();
        let (Some(mut a), Some(mut b)) = (Software::new([64, 64]), Software::new([64, 64])) else {
            return;
        };
        eprintln!("two software contexts: {:.1?}", start.elapsed());
        let ctx = egui::Context::default();
        let image = noise([side, side], 1);
        let _handles: Vec<_> = (0..count)
            .map(|_| {
                let handle = ctx.load_texture("", image.clone(), TextureOptions::LINEAR);
                a.canvas.make_current_again(&a.context).unwrap();
                a.painter.set_texture(
                    handle.id(),
                    &ImageDelta::full(image.clone(), TextureOptions::LINEAR),
                );
                handle
            })
            .collect();
        let start = Instant::now();
        let lost = move_textures(
            &ctx,
            &mut Side {
                painter: &mut a.painter,
                make_current: &|| a.canvas.make_current_again(&a.context),
            },
            &mut Side {
                painter: &mut b.painter,
                make_current: &|| b.canvas.make_current_again(&b.context),
            },
        );
        assert!(lost.is_empty());
        eprintln!(
            "moving {count} textures of {side}x{side}: {:.1?}",
            start.elapsed()
        );
    }
}

fn speed_at(size: [u32; 2]) {
    let (Some((mut desktop, mut presenter)), Some(mut software)) = (desktop(), Software::new(size))
    else {
        return;
    };
    let ctx = egui::Context::default();
    let photo = ctx.load_texture("photo", noise([2560, 1920], 1), TextureOptions::LINEAR);
    let mut times: [Vec<Duration>; 3] = Default::default();
    for frame in 0..60 {
        // A picture that fills the window, with text over it.
        let output = run_egui_again(&ctx, size, |ctx| {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    let rect = ui.max_rect();
                    ui.put(
                        rect,
                        egui::Image::new(&photo).fit_to_exact_size(rect.size()),
                    );
                });
            egui::SidePanel::left("files").show(ctx, |ui| {
                for i in 0..100 {
                    ui.label(format!("file number {i} in frame {frame}"));
                }
            });
        });
        assert!(presenter.begin());
        let start = Instant::now();
        software
            .canvas
            .make_current(&software.context, size)
            .unwrap();
        software.painter.clear(size, [0.0, 0.0, 0.0, 1.0]);
        paint(&mut software.painter, &ctx, size, output);
        // Otherwise the copy would wait for the drawing.
        unsafe { software.gl().finish() };
        let drawn = Instant::now();
        assert_shown(presenter.present(size, |pixels| {
            software.canvas.read(software.painter.gl(), pixels)
        }));
        let shown = Instant::now();
        for (times, time) in times
            .iter_mut()
            .zip([drawn - start, shown - drawn, shown - start])
        {
            times.push(time);
        }
        desktop.run();
        desktop.release(1);
    }
    for (what, mut times) in ["drawing", "copying", "both"].into_iter().zip(times) {
        // The first frame uploads the photo and compiles the shaders.
        let first = times[0];
        times.sort();
        eprintln!(
            "{size:?} {what}: median {:.2?}, worst but one {:.2?}, first {first:.2?}",
            times[times.len() / 2],
            times[times.len() - 2],
        );
    }
}
