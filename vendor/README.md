# Vendored crates

## FFmpeg bindings

Cullr vendors the published `ffmpeg-next` and `ffmpeg-sys-next` 8.1.0 crates so
it can carry a small FFmpeg 9 compatibility patch until upstream provides the
same support.

The local changes:

- detect FFmpeg 9 from libavcodec 63;
- use `avcodec_get_supported_config()` after the legacy `AVCodec` fields were
  removed;
- account for codec IDs removed or added in FFmpeg 9;
- account for frame and packet side-data variants added in FFmpeg 9;
- leave the C string functions (`memcpy` and the like) that the FFmpeg headers
  pull in out of the bindings, marked `cullr patch`, since Rust 1.98 warns about
  their generated declarations; and
- add a catch-all arm, marked `cullr patch`, to each conversion from an FFmpeg
  enum that gains values in minor releases (`AVCodecID`, `AVPixelFormat`,
  `AVSampleFormat`, and the packet and frame side-data types), so that a system
  FFmpeg upgrade (9.1 did) does not stop the build. An unnamed codec, pixel or
  sample format converts to `None`; an unnamed side-data type is kept as
  `Type::Unknown(raw)`. An unused `init_filter` stub is no longer defined.

`Cargo.toml` overrides only these two crate versions through
`[patch.crates-io]`. Remove the override and this directory once an upstream
release with equivalent FFmpeg 9 support is adopted.

## eframe

Cullr vendors the published `eframe` 0.31.1 crate (checksum
`d0dfe0859f3fb1bc6424c57d41e10e9093fe938f426b691e42272c2f336d915c`) with two
changes to its OpenGL integration, both marked `cullr patch`.

### A failed buffer swap does not quit the app

EGL reports such a failure as `EGL_BAD_ALLOC` when another process, such as
image generation, has filled VRAM, most often right after a resize such as
entering fullscreen. Upstream then exits the app.

The change, in `src/native/glow_integration.rs`, logs a failed swap, drops that
frame and repaints again after 100 ms. The window stays usable and recovers once
VRAM is available. Upstream eframe 0.37 still propagates the error, so remove
the override only once an upstream release treats swap failures as non-fatal.

### The window can move between the GPU and the CPU

The app can have its open window drawn on the CPU, by Mesa's llvmpipe, and back
on the GPU, for when other programs need the graphics card:

- `Frame::request_draw_device` asks for a change once the frame is done, and
  `App::draw_device_changed` reports the outcome;
- `Frame::draw_device`, `CreationContext::draw_device` and
  `Frame::present_failed` tell the state; and
- `NativeOptions::cpu_fallback` starts on the CPU if the GPU cannot be used.

This works on Linux with Wayland and Mesa, for apps with one window. Elsewhere a
request reports an error and changes nothing.

The new code, below `src/`:

- `draw_device.rs`: the public types, and the methods on `Frame`;
- `native/glow_integration/draw_device.rs`: the change itself. It opens the new
  context and painter first, then moves the textures, then closes the old ones;
- `native/glow_integration/draw_device/texture_transfer.rs`: carries egui's
  textures over with the same ids, in batches of 64 MiB. Each batch waits for
  the GPU once: one texture at a time takes seconds when it is busy;
- `native/glow_integration/draw_device/canvas.rs`: the software context and the
  pbuffer that it draws into;
- `native/glow_integration/draw_device/shm_presenter.rs`: copies the picture to
  the window through `wl_shm`, and never waits for the compositor; and
- `native/glow_integration/draw_device_unsupported.rs`: stands in for all this on
  other platforms.

`glow_integration.rs` calls them, and has parts of `GlutinWindowContext::new`
split out so that they can be used after launch too. While the CPU draws,
`NativeOptions::multisampling` and `vsync` have no effect, and a transparent
window is opaque.

`Cargo.toml` gains `bytemuck`, `memmap2`, `rustix`, `wayland-backend` and
`wayland-client` for the `wayland` feature on Linux, all of which `winit` and
`egui` depend on already. It loses the development dependency on `directories`,
which only a test for another feature used.

The tests open no window. They skip what Mesa's software renderer or
libwayland is missing for:

```sh
cargo test --locked -p eframe
cargo test --release --locked -p eframe -- --ignored --nocapture speed
```
