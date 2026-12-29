//! Free video memory tracking for the OpenGL renderer.
//!
//! Other GPU users, such as image generation, can fill VRAM until the driver
//! cannot allocate the window's own buffers. cullr samples the free VRAM the
//! driver reports and, while it is low, gives back its cached textures so the
//! window can keep presenting frames.

use std::time::{Duration, Instant};

use eframe::glow::{self, HasContext};

const MIB: u64 = 1024 * 1024;
/// Below this much free VRAM, cullr keeps only the textures it shows.
pub(crate) const PRESSURE_ENTER_FREE_BYTES: u64 = 384 * MIB;
/// Above this much free VRAM, cullr resumes normal caching. The gap to
/// [`PRESSURE_ENTER_FREE_BYTES`] keeps cache refills from flipping the state.
pub(crate) const PRESSURE_LEAVE_FREE_BYTES: u64 = 1024 * MIB;
/// Least total VRAM for free VRAM to decide what draws the window. Integrated
/// GPUs often have less, all but a little of it in use, and borrow system
/// memory.
pub(crate) const LAUNCH_MIN_TOTAL_BYTES: u64 = 2048 * MIB;
/// How often free VRAM is read while frames are painted.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Free VRAM a texture upload must leave for the window's own buffers, which
/// the driver reallocates on resizes such as entering fullscreen.
pub(crate) const UPLOAD_RESERVE_BYTES: u64 = 128 * MIB;
/// Extra free VRAM, beyond a texture's own size, before a refused or failed
/// texture is tried again.
const RETRY_MARGIN_BYTES: u64 = 256 * MIB;
/// Least time between a texture's failed upload and the next attempt, so an
/// upload the driver keeps rejecting cannot loop at the frame rate.
pub(crate) const RETRY_DELAY: Duration = Duration::from_secs(3);

/// `GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX`, in KiB.
const NVX_DEDICATED_VIDMEM: u32 = 0x9047;
/// `GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX`, in KiB.
const NVX_CURRENT_AVAILABLE_VIDMEM: u32 = 0x9049;
/// `GL_TEXTURE_FREE_MEMORY_ATI`; the first of its four values is the total
/// free pool in KiB.
const ATI_TEXTURE_FREE_MEMORY: u32 = 0x87FC;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Probe {
    Nvx,
    AtiMeminfo,
    /// The renderer has no VRAM of its own: textures live in system memory.
    SystemMemory,
}

impl Probe {
    fn detect(gl: &glow::Context) -> Option<Self> {
        let extensions = gl.supported_extensions();
        if extensions.contains("GL_NVX_gpu_memory_info") {
            // SAFETY: the extension is advertised by the current context and
            // the query writes a single integer.
            let dedicated_kib = unsafe { gl.get_parameter_i32(NVX_DEDICATED_VIDMEM) };
            Some(Self::from_dedicated_vidmem(dedicated_kib))
        } else if extensions.contains("GL_ATI_meminfo") {
            Some(Self::AtiMeminfo)
        } else {
            None
        }
    }

    /// Mesa's software renderer answers the query but has no VRAM, so its free
    /// VRAM is always 0. That must not be mistaken for a GPU that is full.
    fn from_dedicated_vidmem(dedicated_kib: i32) -> Self {
        if dedicated_kib == 0 {
            Self::SystemMemory
        } else {
            Self::Nvx
        }
    }

    fn free_bytes(self, gl: &glow::Context) -> Option<u64> {
        let kib = match self {
            // SAFETY: the extension is advertised by the current context and
            // the query writes a single integer.
            Self::Nvx => unsafe { gl.get_parameter_i32(NVX_CURRENT_AVAILABLE_VIDMEM) },
            Self::AtiMeminfo => {
                let mut values = [0i32; 4];
                // SAFETY: the extension is advertised by the current context
                // and the query writes exactly four integers.
                unsafe { gl.get_parameter_i32_slice(ATI_TEXTURE_FREE_MEMORY, &mut values) };
                values[0]
            }
            Self::SystemMemory => return None,
        };
        u64::try_from(kib).ok().map(|kib| kib.saturating_mul(1024))
    }
}

/// Whether free VRAM is low, with hysteresis between entering and leaving.
pub(crate) fn next_pressure(pressured: bool, free_bytes: u64) -> bool {
    if pressured {
        free_bytes < PRESSURE_LEAVE_FREE_BYTES
    } else {
        free_bytes < PRESSURE_ENTER_FREE_BYTES
    }
}

/// Free VRAM, if it is so low at launch that cullr should leave the GPU alone.
///
/// Only drivers that also report their total VRAM are considered. Mesa's AMD
/// driver counts no other process's use, so it never reports low VRAM here.
pub(crate) fn shortage_at_launch(gl: &glow::Context) -> Option<u64> {
    if Probe::detect(gl)? != Probe::Nvx {
        return None;
    }
    // SAFETY: `Probe::Nvx` means the current context advertises the extension,
    // and the query writes a single integer.
    let total_kib = unsafe { gl.get_parameter_i32(NVX_DEDICATED_VIDMEM) };
    let total_bytes = u64::try_from(total_kib).ok()?.saturating_mul(1024);
    let free_bytes = Probe::Nvx.free_bytes(gl)?;
    tracing::debug!(
        free_mib = free_bytes / MIB,
        total_mib = total_bytes / MIB,
        "VRAM at launch"
    );
    is_launch_shortage(free_bytes, total_bytes).then_some(free_bytes)
}

fn is_launch_shortage(free_bytes: u64, total_bytes: u64) -> bool {
    total_bytes >= LAUNCH_MIN_TOTAL_BYTES && next_pressure(false, free_bytes)
}

/// A change in VRAM pressure, reported with the free VRAM that caused it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PressureChange {
    pub(crate) pressured: bool,
    pub(crate) free_bytes: u64,
}

/// One read of free VRAM, with the pressure change it caused, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VramReading {
    pub(crate) free_bytes: u64,
    pub(crate) change: Option<PressureChange>,
}

/// Whether uploading `texture_bytes` would leave too little free VRAM for the
/// window's buffers.
pub(crate) fn upload_would_exhaust(texture_bytes: u64, free_bytes: u64) -> bool {
    texture_bytes
        .checked_add(UPLOAD_RESERVE_BYTES)
        .is_none_or(|needed| needed > free_bytes)
}

/// Why a texture is not shown: it needs more VRAM than the GPU has free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VramShortfall {
    pub(crate) needed_bytes: u64,
    /// Free VRAM when the texture was refused, when the driver reports it.
    pub(crate) free_bytes: Option<u64>,
    /// Whether the driver rejected the upload, rather than cullr declining it.
    pub(crate) upload_failed: bool,
    /// Whether textures live in system memory, not VRAM.
    pub(crate) system_memory: bool,
    pub(crate) at: Instant,
}

impl VramShortfall {
    /// Whether enough VRAM is free again, and enough time has passed, to try
    /// the texture again.
    pub(crate) fn retry_due(&self, free_bytes: Option<u64>, now: Instant) -> bool {
        now.saturating_duration_since(self.at) >= RETRY_DELAY
            && free_bytes
                .is_none_or(|free| free >= self.needed_bytes.saturating_add(RETRY_MARGIN_BYTES))
    }

    /// The explanation shown where the image `name` would be.
    pub(crate) fn describe(&self, name: &str) -> String {
        let needed = self.needed_bytes.div_ceil(MIB);
        if self.system_memory {
            return format!(
                "Not enough free memory to show {name}\nIt needs {needed} MiB of RAM.\n\
                 It loads once enough is released."
            );
        }
        let cause = if self.upload_failed {
            format!("The GPU ran out of memory while uploading it ({needed} MiB).")
        } else {
            match self.free_bytes {
                Some(free) => format!("It needs {needed} MiB; {} MiB is free.", free / MIB),
                None => format!("It needs {needed} MiB."),
            }
        };
        format!(
            "Not enough free video memory to show {name}\n{cause}\n\
             Another program, such as image generation, is using the video memory.\n\
             It loads once enough is released."
        )
    }
}

/// Drain OpenGL's error flags, reporting whether any was `GL_OUT_OF_MEMORY`.
/// Only called after frames that uploaded textures: on some drivers the query
/// waits for the GPU.
pub(crate) fn take_out_of_memory(gl: &glow::Context) -> bool {
    let mut out_of_memory = false;
    // Each call clears one flag; an implementation has only a few of them.
    for _ in 0..16 {
        // SAFETY: glGetError has no preconditions on a current context.
        match unsafe { gl.get_error() } {
            glow::NO_ERROR => break,
            glow::OUT_OF_MEMORY => out_of_memory = true,
            error => tracing::debug!(error, "OpenGL error after texture upload"),
        }
    }
    out_of_memory
}

/// Samples the driver's free VRAM on the UI thread, where the GL context is
/// current. Drivers without a memory query, and renderers without VRAM, never
/// report pressure.
#[derive(Default)]
pub(crate) struct VramMonitor {
    probe: Option<Option<Probe>>,
    last_sample: Option<Instant>,
    pressured: bool,
}

impl VramMonitor {
    /// Read free VRAM if a sample is due.
    pub(crate) fn sample(&mut self, gl: &glow::Context, now: Instant) -> Option<VramReading> {
        if self
            .last_sample
            .is_some_and(|last| now.saturating_duration_since(last) < SAMPLE_INTERVAL)
        {
            return None;
        }
        self.last_sample = Some(now);
        let probe = *self.probe.get_or_insert_with(|| {
            let probe = Probe::detect(gl);
            tracing::debug!(?probe, "free VRAM query");
            probe
        });
        let free_bytes = probe?.free_bytes(gl)?;
        Some(VramReading {
            free_bytes,
            change: self.observe(free_bytes),
        })
    }

    /// Whether textures live in system memory, known after the first sample.
    pub(crate) fn uses_system_memory(&self) -> bool {
        self.probe == Some(Some(Probe::SystemMemory))
    }

    fn observe(&mut self, free_bytes: u64) -> Option<PressureChange> {
        let pressured = next_pressure(self.pressured, free_bytes);
        (pressured != self.pressured).then(|| {
            self.pressured = pressured;
            PressureChange {
                pressured,
                free_bytes,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_starts_below_the_enter_threshold() {
        assert!(!next_pressure(false, PRESSURE_ENTER_FREE_BYTES));
        assert!(next_pressure(false, PRESSURE_ENTER_FREE_BYTES - 1));
    }

    #[test]
    fn pressure_holds_until_free_memory_passes_the_leave_threshold() {
        assert!(next_pressure(true, PRESSURE_ENTER_FREE_BYTES + MIB));
        assert!(next_pressure(true, PRESSURE_LEAVE_FREE_BYTES - 1));
        assert!(!next_pressure(true, PRESSURE_LEAVE_FREE_BYTES));
    }

    #[test]
    fn only_a_full_dedicated_gpu_is_left_alone_at_launch() {
        let total = 24 * 1024 * MIB;
        assert!(is_launch_shortage(0, total));
        assert!(is_launch_shortage(PRESSURE_ENTER_FREE_BYTES - 1, total));
        assert!(!is_launch_shortage(PRESSURE_ENTER_FREE_BYTES, total));
        // An integrated GPU with a small carve-out is always nearly full.
        assert!(!is_launch_shortage(100 * MIB, 512 * MIB));
    }

    #[test]
    fn uploads_must_leave_room_for_the_window_buffers() {
        assert!(!upload_would_exhaust(
            100 * MIB,
            100 * MIB + UPLOAD_RESERVE_BYTES
        ));
        assert!(upload_would_exhaust(
            100 * MIB,
            100 * MIB + UPLOAD_RESERVE_BYTES - 1
        ));
        assert!(upload_would_exhaust(u64::MAX, u64::MAX));
    }

    #[test]
    fn shortfall_retries_after_the_delay_once_memory_is_free() {
        let at = Instant::now();
        let shortfall = VramShortfall {
            needed_bytes: 256 * MIB,
            free_bytes: Some(100 * MIB),
            upload_failed: false,
            system_memory: false,
            at,
        };
        let enough = Some(256 * MIB + RETRY_MARGIN_BYTES);

        assert!(!shortfall.retry_due(enough, at + RETRY_DELAY - Duration::from_millis(1)));
        assert!(!shortfall.retry_due(Some(300 * MIB), at + RETRY_DELAY));
        assert!(shortfall.retry_due(enough, at + RETRY_DELAY));
        // Without a memory query, only the delay paces retries.
        assert!(shortfall.retry_due(None, at + RETRY_DELAY));
    }

    #[test]
    fn shortfall_explains_the_missing_memory() {
        let shortfall = VramShortfall {
            needed_bytes: 256 * MIB,
            free_bytes: Some(100 * MIB),
            upload_failed: false,
            system_memory: false,
            at: Instant::now(),
        };
        assert!(shortfall.describe("a.jpg").starts_with(
            "Not enough free video memory to show a.jpg\nIt needs 256 MiB; 100 MiB is free."
        ));

        let failed = VramShortfall {
            upload_failed: true,
            ..shortfall
        };
        assert!(
            failed
                .describe("a.jpg")
                .contains("\nThe GPU ran out of memory while uploading it (256 MiB).")
        );
    }

    #[test]
    fn shortfall_in_system_memory_does_not_blame_the_gpu() {
        let message = VramShortfall {
            needed_bytes: 256 * MIB,
            free_bytes: None,
            upload_failed: true,
            system_memory: true,
            at: Instant::now(),
        }
        .describe("a.jpg");

        assert!(message.contains("256 MiB of RAM"));
        assert!(!message.contains("GPU"));
        assert!(!message.contains("video memory"));
    }

    #[test]
    fn a_renderer_without_vram_is_not_a_full_gpu() {
        assert_eq!(Probe::from_dedicated_vidmem(0), Probe::SystemMemory);
        assert_eq!(Probe::from_dedicated_vidmem(24 * 1024 * 1024), Probe::Nvx);
    }

    #[test]
    fn monitor_reports_only_state_changes() {
        let mut monitor = VramMonitor::default();

        assert_eq!(monitor.observe(8 * 1024 * MIB), None);
        assert_eq!(
            monitor.observe(100 * MIB),
            Some(PressureChange {
                pressured: true,
                free_bytes: 100 * MIB,
            })
        );
        assert_eq!(monitor.observe(500 * MIB), None);
        assert_eq!(
            monitor.observe(2 * 1024 * MIB),
            Some(PressureChange {
                pressured: false,
                free_bytes: 2 * 1024 * MIB,
            })
        );
    }
}
