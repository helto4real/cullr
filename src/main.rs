use anyhow::Context;
use clap::Parser;
use cullr::{
    cli::{Cli, RenderMode},
    gui, software_gl,
};

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let render_mode = cli.render_mode().unwrap_or_else(|error| error.exit());
    if render_mode == RenderMode::Cpu {
        // SAFETY: nothing has started a thread or loaded OpenGL yet.
        unsafe { software_gl::force()? };
    }
    init_tracing();
    gui::run(cli).context("cullr failed")
}

fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .try_init();
}
