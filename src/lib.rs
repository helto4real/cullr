pub mod browser;
pub mod cli;
pub mod clipboard;
pub mod decode;
mod decode_queue;
pub mod delete;
#[expect(dead_code, reason = "nothing feeds the policy yet")]
mod draw_policy;
#[expect(dead_code, reason = "nothing asks for readings yet")]
mod gpu_monitor;
pub mod gui;
pub mod metadata;
pub mod refresh;
pub mod scanner;
pub mod software_gl;
pub mod sorter;
pub mod state;
pub mod video;
mod vram;
pub mod watcher;
