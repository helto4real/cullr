use std::path::PathBuf;

use clap::{CommandFactory, Parser, ValueEnum, error::ErrorKind};

use crate::state::{MediaMode, SortMode};

#[derive(Debug, Clone, Parser)]
#[command(
    name = "cullr",
    version,
    about = "Fast GPU-windowed media viewer and culler"
)]
pub struct Cli {
    /// Media file(s) or directory to open. One file opens its folder positioned on it.
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    #[arg(short = 'd', long = "directory", value_name = "DIR")]
    pub directory: Option<PathBuf>,

    #[arg(long)]
    pub recursive: bool,

    #[arg(long = "file_ext", value_name = "EXTS")]
    pub file_ext: Option<String>,

    #[arg(long, value_enum, default_value_t = CliMediaMode::Both)]
    pub media: CliMediaMode,

    #[arg(long, value_enum)]
    pub sort: Option<CliSortMode>,

    #[arg(long, value_enum, default_value_t = CliViewMode::Auto)]
    pub view: CliViewMode,

    #[arg(long)]
    pub locale: Option<String>,

    #[arg(long)]
    pub dry_run_delete: bool,

    #[arg(long)]
    pub hidden: bool,

    #[arg(long)]
    pub auto_next: bool,

    /// What draws the window. `auto` uses the GPU unless it is full, busy or
    /// unusable, or the window is left in the background; `cpu` uses no VRAM
    /// (Linux, needs Mesa).
    #[arg(long, value_enum, default_value_t = RenderMode::Auto)]
    pub render: RenderMode,

    /// Short for `--render cpu`.
    #[arg(long)]
    pub no_gpu: bool,
}

/// What may draw the window.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum RenderMode {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum CliSortMode {
    Newest,
    Oldest,
    Name,
    NameDesc,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum CliMediaMode {
    Both,
    Image,
    Video,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum CliViewMode {
    Auto,
    Browser,
}

impl From<CliMediaMode> for MediaMode {
    fn from(value: CliMediaMode) -> Self {
        match value {
            CliMediaMode::Both => Self::Both,
            CliMediaMode::Image => Self::Image,
            CliMediaMode::Video => Self::Video,
        }
    }
}

impl Cli {
    /// What may draw the window, from `--render` and `--no-gpu` together.
    ///
    /// `--no-gpu` also decides over a spelled-out `--render auto`: a launch
    /// that finds the GPU full repeats its own command line plus `--no-gpu`.
    pub fn render_mode(&self) -> Result<RenderMode, clap::Error> {
        match (self.no_gpu, self.render) {
            (false, mode) => Ok(mode),
            (true, RenderMode::Auto | RenderMode::Cpu) => Ok(RenderMode::Cpu),
            (true, RenderMode::Gpu) => Err(Self::command().error(
                ErrorKind::ArgumentConflict,
                "the argument '--no-gpu' cannot be used with '--render gpu'",
            )),
        }
    }

    pub fn resolved_extensions(&self) -> Vec<String> {
        let media_mode = MediaMode::from(self.media);
        self.file_ext.as_deref().map_or_else(
            || default_extensions_for(media_mode),
            |raw| {
                raw.split(',')
                    .map(|part| part.trim().trim_start_matches('.').to_ascii_lowercase())
                    .filter(|part| !part.is_empty() && media_mode.allows_extension(part))
                    .collect()
            },
        )
    }

    pub fn initial_sort_mode(&self) -> SortMode {
        match self.sort {
            Some(CliSortMode::Newest) => SortMode::Newest,
            Some(CliSortMode::Oldest) => SortMode::Oldest,
            Some(CliSortMode::Name) => SortMode::NameAsc,
            Some(CliSortMode::NameDesc) => SortMode::NameDesc,
            None => SortMode::Discovered,
        }
    }
}

pub fn default_extensions_for(media_mode: MediaMode) -> Vec<String> {
    media_mode.default_extensions()
}

pub const IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "gif", "bmp", "tiff", "tif", "avif", "qoi", "ico",
];

pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "webm", "avi", "mpg", "mpeg", "m2v", "ts", "m2ts", "mts", "wmv",
    "flv", "3gp", "3g2", "ogv",
];

fn owned(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

impl MediaMode {
    pub fn default_extensions(self) -> Vec<String> {
        match self {
            Self::Both => IMAGE_EXTENSIONS
                .iter()
                .chain(VIDEO_EXTENSIONS)
                .map(|value| (*value).to_owned())
                .collect(),
            Self::Image => owned(IMAGE_EXTENSIONS),
            Self::Video => owned(VIDEO_EXTENSIONS),
        }
    }

    pub fn allows_extension(self, ext: &str) -> bool {
        let ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        match self {
            Self::Both => is_image_extension(&ext) || is_video_extension(&ext),
            Self::Image => is_image_extension(&ext),
            Self::Video => is_video_extension(&ext),
        }
    }
}

pub fn is_image_extension(ext: &str) -> bool {
    IMAGE_EXTENSIONS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(ext))
}

pub fn is_video_extension(ext: &str) -> bool {
    VIDEO_EXTENSIONS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(ext))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn default_extensions_include_images_and_videos() {
        let cli = Cli {
            paths: Vec::new(),
            directory: None,
            recursive: false,
            file_ext: None,
            media: CliMediaMode::Both,
            sort: None,
            view: CliViewMode::Auto,
            locale: None,
            dry_run_delete: false,
            hidden: false,
            auto_next: false,
            render: RenderMode::Auto,
            no_gpu: false,
        };

        let extensions = cli.resolved_extensions();

        assert!(extensions.contains(&"jpg".to_owned()));
        assert!(extensions.contains(&"mp4".to_owned()));
    }

    #[test]
    fn media_mode_filters_explicit_extensions() {
        let cli = Cli {
            paths: Vec::new(),
            directory: None,
            recursive: false,
            file_ext: Some("jpg,mp4,txt".to_owned()),
            media: CliMediaMode::Video,
            sort: None,
            view: CliViewMode::Auto,
            locale: None,
            dry_run_delete: false,
            hidden: false,
            auto_next: false,
            render: RenderMode::Auto,
            no_gpu: false,
        };

        assert_eq!(cli.resolved_extensions(), vec!["mp4".to_owned()]);
    }

    #[test]
    fn image_and_video_defaults_are_separate() {
        assert!(!default_extensions_for(MediaMode::Image).contains(&"mp4".to_owned()));
        assert!(!default_extensions_for(MediaMode::Video).contains(&"jpg".to_owned()));
    }

    #[test]
    fn auto_next_flag_parses() {
        let cli = Cli::parse_from(["cullr", "--auto-next", "/tmp/media"]);

        assert!(cli.auto_next);
        assert_eq!(cli.paths, vec![PathBuf::from("/tmp/media")]);
    }

    #[test]
    fn render_mode_combines_both_options() {
        let cases: [(&[&str], RenderMode); 7] = [
            (&[], RenderMode::Auto),
            (&["--render", "auto"], RenderMode::Auto),
            (&["--render", "gpu"], RenderMode::Gpu),
            (&["--render", "cpu"], RenderMode::Cpu),
            (&["--no-gpu"], RenderMode::Cpu),
            (&["--no-gpu", "--render", "cpu"], RenderMode::Cpu),
            // What a restart at launch makes of an explicit default.
            (&["--no-gpu", "--render", "auto"], RenderMode::Cpu),
        ];
        for (arguments, expected) in cases {
            let cli = Cli::parse_from([&["cullr"], arguments].concat());

            assert_eq!(cli.render_mode().unwrap(), expected, "{arguments:?}");
        }
    }

    #[test]
    fn no_gpu_conflicts_with_rendering_on_the_gpu() {
        let error = Cli::parse_from(["cullr", "--render", "gpu", "--no-gpu"])
            .render_mode()
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
        assert!(Cli::try_parse_from(["cullr", "--render", "tpu"]).is_err());
    }

    #[test]
    fn browser_view_flag_parses() {
        let cli = Cli::parse_from(["cullr", "--view", "browser", "/tmp/media"]);

        assert_eq!(cli.view, CliViewMode::Browser);
        assert_eq!(cli.paths, vec![PathBuf::from("/tmp/media")]);
    }

    #[test]
    fn positional_paths_are_optional_and_repeatable() {
        let cli = Cli::parse_from(["cullr"]);
        assert!(cli.paths.is_empty());

        let cli = Cli::parse_from(["cullr", "/tmp/a.jpg"]);
        assert_eq!(cli.paths, vec![PathBuf::from("/tmp/a.jpg")]);

        let cli = Cli::parse_from(["cullr", "/tmp/a.jpg", "/tmp/b.mp4"]);
        assert_eq!(
            cli.paths,
            vec![PathBuf::from("/tmp/a.jpg"), PathBuf::from("/tmp/b.mp4")]
        );
    }
}
