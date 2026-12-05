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
`d0dfe0859f3fb1bc6424c57d41e10e9093fe938f426b691e42272c2f336d915c`) because
its OpenGL integration exits the app when the root window's buffer swap fails.
EGL reports such a failure as `EGL_BAD_ALLOC` when another process, such as
image generation, has filled VRAM, most often right after a resize such as
entering fullscreen.

The local change, in `src/native/glow_integration.rs` and marked
`cullr patch`, logs a failed swap, drops that frame and repaints again after
100 ms. The window stays usable and recovers once VRAM is available. Upstream
eframe 0.37 still propagates the error, so remove the override only once an
upstream release treats swap failures as non-fatal.
