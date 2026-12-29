//! Rendering without the GPU, for `--no-gpu`.
//!
//! Decoding always runs on the CPU; only the window is drawn with OpenGL. With
//! `--no-gpu`, OpenGL is served by Mesa's software renderer, so cullr itself
//! allocates no VRAM and textures live in ordinary RAM.
//!
//! This is for the whole process: OpenGL picks its driver once. On Wayland,
//! eframe can also move the open window to the software renderer and back (see
//! [`crate::draw_controller`]). Elsewhere, cullr replaces itself with
//! `cullr --no-gpu` when it finds at launch that the GPU is full.

use anyhow::{Result, bail};
use eframe::glow::{self, HasContext};

#[cfg(target_os = "linux")]
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

/// Where libglvnd looks for EGL drivers when the environment names no others.
#[cfg(target_os = "linux")]
const EGL_VENDOR_DIRS: &[&str] = &[
    "/etc/glvnd/egl_vendor.d",
    "/usr/local/share/glvnd/egl_vendor.d",
    "/usr/share/glvnd/egl_vendor.d",
];

/// Make OpenGL load Mesa's software renderer in this process.
///
/// [`verify`] checks the outcome once a context exists.
///
/// # Safety
///
/// Changes environment variables, so no other thread may be running. Must also
/// be called before anything loads OpenGL, which reads them only then.
#[cfg(target_os = "linux")]
pub unsafe fn force() -> Result<()> {
    let egl_vendor = find_mesa_egl_vendor(&egl_vendor_candidates());
    for (name, value) in environment(egl_vendor.as_deref()) {
        // SAFETY: the caller guarantees that no other thread is running.
        unsafe { std::env::set_var(name, value) };
    }
    // Would otherwise pick another Mesa driver, such as zink on a GPU.
    // SAFETY: as above.
    unsafe { std::env::remove_var("MESA_LOADER_DRIVER_OVERRIDE") };
    Ok(())
}

/// # Safety
///
/// Always safe here; the Linux version changes environment variables.
#[cfg(not(target_os = "linux"))]
pub unsafe fn force() -> Result<()> {
    bail!("--no-gpu is only supported on Linux so far")
}

/// Whether Mesa, which has the software renderer, is installed.
#[cfg(target_os = "linux")]
pub(crate) fn is_available() -> bool {
    find_mesa_egl_vendor(&egl_vendor_candidates()).is_some()
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn is_available() -> bool {
    false
}

/// Replace this process with the same command plus `--no-gpu`. Returns only
/// if that failed.
#[cfg(target_os = "linux")]
pub(crate) fn relaunch() -> anyhow::Error {
    use std::os::unix::process::CommandExt;

    let executable = match std::env::current_exe() {
        Ok(path) => path,
        Err(error) => return anyhow::Error::new(error).context("cannot find cullr's executable"),
    };
    close_gpu_devices_on_exec();
    let error = std::process::Command::new(executable)
        .args(relaunch_arguments(std::env::args_os().skip(1)))
        .exec();
    anyhow::Error::new(error).context("cannot restart cullr without the GPU")
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn relaunch() -> anyhow::Error {
    anyhow::anyhow!("--no-gpu is only supported on Linux so far")
}

/// The flag goes first: after a `--` it would be taken for a path.
#[cfg(target_os = "linux")]
fn relaunch_arguments(arguments: impl Iterator<Item = OsString>) -> Vec<OsString> {
    std::iter::once(OsString::from("--no-gpu"))
        .chain(arguments)
        .collect()
}

/// A device the driver left open across `exec` could keep its VRAM allocated.
/// Other descriptors are left alone: an AppImage needs one to stay mounted.
#[cfg(target_os = "linux")]
fn close_gpu_devices_on_exec() {
    let Ok(descriptors) = std::fs::read_dir("/proc/self/fd") else {
        return;
    };
    for entry in descriptors.flatten() {
        let is_gpu = std::fs::read_link(entry.path())
            .is_ok_and(|target| is_gpu_device(&target.to_string_lossy()));
        let descriptor = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse().ok());
        if let (true, Some(descriptor)) = (is_gpu, descriptor) {
            // SAFETY: only sets a flag; an invalid descriptor is an error.
            unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) };
        }
    }
}

#[cfg(target_os = "linux")]
fn is_gpu_device(path: &str) -> bool {
    path.starts_with("/dev/nvidia") || path.starts_with("/dev/dri/")
}

/// The variables that select the software renderer. `egl_vendor` is the
/// libglvnd file for Mesa: naming it keeps other vendors' drivers unloaded.
#[cfg(target_os = "linux")]
fn environment(egl_vendor: Option<&Path>) -> Vec<(&'static str, OsString)> {
    let mut variables = vec![
        ("LIBGL_ALWAYS_SOFTWARE", OsString::from("true")),
        ("GALLIUM_DRIVER", OsString::from("llvmpipe")),
        ("__GLX_VENDOR_LIBRARY_NAME", OsString::from("mesa")),
    ];
    if let Some(path) = egl_vendor {
        variables.push(("__EGL_VENDOR_LIBRARY_FILENAMES", path.into()));
    }
    variables
}

/// EGL driver files in the order to consider them: those the environment
/// already names, then every file in the directories libglvnd would search.
#[cfg(target_os = "linux")]
fn egl_vendor_candidates() -> Vec<PathBuf> {
    let listed = |name| {
        std::env::var_os(name)
            .map(|value| std::env::split_paths(&value).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let mut candidates = listed("__EGL_VENDOR_LIBRARY_FILENAMES");
    let directories = listed("__EGL_VENDOR_LIBRARY_DIRS")
        .into_iter()
        .chain(EGL_VENDOR_DIRS.iter().map(PathBuf::from));
    for directory in directories {
        let Ok(entries) = std::fs::read_dir(directory) else {
            continue;
        };
        let mut files: Vec<_> = entries
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        files.sort();
        candidates.extend(files);
    }
    candidates
}

/// The first candidate that loads Mesa. Recognized by the library it names,
/// since distributions are free to name and number the file itself.
#[cfg(target_os = "linux")]
fn find_mesa_egl_vendor(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates
        .iter()
        .find(|path| {
            std::fs::read_to_string(path).is_ok_and(|content| content.contains("libEGL_mesa"))
        })
        .cloned()
}

/// Fail unless OpenGL really is drawn by the CPU, rather than quietly using
/// the GPU after all.
pub(crate) fn verify(gl: Option<&glow::Context>) -> Result<()> {
    let Some(gl) = gl else {
        bail!("--no-gpu: no OpenGL context to check");
    };
    // SAFETY: the context is current while eframe creates the app.
    let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
    tracing::debug!(renderer, "OpenGL renderer");
    if !is_software_renderer(&renderer) {
        bail!(
            "--no-gpu needs Mesa's software renderer (llvmpipe), but OpenGL uses \
             \"{renderer}\". Install Mesa's OpenGL drivers, or run without --no-gpu"
        );
    }
    Ok(())
}

fn is_software_renderer(renderer: &str) -> bool {
    let renderer = renderer.to_ascii_lowercase();
    ["llvmpipe", "softpipe", "software rasterizer"]
        .iter()
        .any(|name| renderer.contains(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_cpu_renderers_are_accepted() {
        assert!(is_software_renderer("llvmpipe (LLVM 21.1.0, 256 bits)"));
        assert!(is_software_renderer("softpipe"));
        assert!(is_software_renderer("Software Rasterizer"));
        assert!(!is_software_renderer("NVIDIA GeForce RTX 4090/PCIe/SSE2"));
        assert!(!is_software_renderer("AMD Radeon RX 7900 XTX (radeonsi)"));
        assert!(!is_software_renderer("Mesa Intel(R) UHD Graphics 770"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mesa_is_recognized_by_the_library_its_file_names() {
        let temp = tempfile::tempdir().unwrap();
        let write = |name: &str, library: &str| {
            let path = temp.path().join(name);
            let content = format!(r#"{{"ICD": {{"library_path": "{library}"}}}}"#);
            std::fs::write(&path, content).unwrap();
            path
        };
        let nvidia = write("10_nvidia.json", "libEGL_nvidia.so.0");
        let mesa = write("60_other_name.json", "libEGL_mesa.so.0");
        let missing = temp.path().join("missing.json");

        assert_eq!(
            find_mesa_egl_vendor(&[missing, nvidia.clone(), mesa.clone()]),
            Some(mesa)
        );
        assert_eq!(find_mesa_egl_vendor(&[nvidia]), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn relaunch_keeps_the_command_line_after_the_flag() {
        let arguments = ["--recursive", "--", "-odd-name.jpg"].map(OsString::from);

        let relaunched = relaunch_arguments(arguments.into_iter());

        assert_eq!(
            relaunched,
            ["--no-gpu", "--recursive", "--", "-odd-name.jpg"].map(OsString::from)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_gpu_devices_are_closed() {
        assert!(is_gpu_device("/dev/nvidiactl"));
        assert!(is_gpu_device("/dev/dri/renderD128"));
        assert!(!is_gpu_device("/dev/null"));
        assert!(!is_gpu_device("pipe:[1234]"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn egl_vendor_is_only_named_when_found() {
        let names = |vendor| {
            environment(vendor)
                .into_iter()
                .map(|(name, _)| name)
                .collect::<Vec<_>>()
        };

        assert!(names(Some(Path::new("/mesa.json"))).contains(&"__EGL_VENDOR_LIBRARY_FILENAMES"));
        assert!(!names(None).contains(&"__EGL_VENDOR_LIBRARY_FILENAMES"));
        assert!(names(None).contains(&"LIBGL_ALWAYS_SOFTWARE"));
    }
}
