//! Readings of the graphics card cullr draws with, for the whole system.
//!
//! They need no OpenGL context, so they go on while the window is drawn on the
//! CPU. NVIDIA's driver is asked through its management library, AMD's through
//! files in sysfs. Whatever is missing, fails or makes no sense only means that
//! there is no reading.
//!
//! No other card is read: asking a laptop's second GPU can keep it awake.

use std::ffi::{CStr, c_void};

use crate::draw_policy::GpuReading;

#[cfg(target_os = "linux")]
mod egl;
#[cfg(target_os = "linux")]
mod nvml;
#[cfg(target_os = "linux")]
mod sysfs;

/// Looks up a driver function by name; null if there is none.
pub(crate) type GetProcAddress<'a> = &'a dyn Fn(&CStr) -> *const c_void;

/// Reads a card once.
pub(crate) type ReadCard = Box<dyn FnMut() -> GpuReading>;

/// A graphics card, by its name in `/sys/class/drm`.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrmCard(String);

/// Never exists: cards are only told apart on Linux.
#[cfg(not(target_os = "linux"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DrmCard {}

/// The card that draws the window. Must be asked where the window's OpenGL
/// context is current, with the functions of that context.
#[cfg(target_os = "linux")]
#[expect(dead_code, reason = "gui.rs does not switch a running window yet")]
pub(crate) fn current_card(get_proc_address: GetProcAddress) -> Option<DrmCard> {
    let card = egl::current_device_file(get_proc_address)
        .as_deref()
        .and_then(DrmCard::from_device_file);
    tracing::debug!(?card, "graphics card of the window");
    card
}

#[cfg(not(target_os = "linux"))]
#[expect(dead_code, reason = "gui.rs does not switch a running window yet")]
pub(crate) fn current_card(_get_proc_address: GetProcAddress) -> Option<DrmCard> {
    None
}

/// Prepare to read `card`, or without one the only card there is to read.
/// `None` if its driver reports nothing. May take a while.
#[cfg(target_os = "linux")]
pub(crate) fn open(card: Option<&DrmCard>) -> Option<ReadCard> {
    let device = sysfs::find_device(std::path::Path::new("/sys/class/drm"), card);
    tracing::debug!(?card, ?device, "graphics card to watch");
    match device? {
        sysfs::Device::Amd(folder) => Some(Box::new(move || sysfs::read_amd(&folder))),
        sysfs::Device::Nvidia { bus_id } => nvml::open(&bus_id),
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn open(_card: Option<&DrmCard>) -> Option<ReadCard> {
    None
}

#[cfg(target_os = "linux")]
impl DrmCard {
    /// From a path such as `/dev/dri/card1`.
    fn from_device_file(path: &str) -> Option<Self> {
        path.strip_prefix("/dev/dri/").and_then(Self::from_name)
    }

    /// Outputs, such as `card1-DP-1`, are no cards.
    fn from_name(name: &str) -> Option<Self> {
        let number = name.strip_prefix("card")?;
        (!number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| Self(name.to_owned()))
    }
}

/// The function `name`, if there is one.
///
/// # Safety
///
/// `F` must be a function pointer with the C signature of that function.
#[cfg(target_os = "linux")]
unsafe fn find_function<F: Copy>(get_proc_address: GetProcAddress, name: &CStr) -> Option<F> {
    const { assert!(size_of::<F>() == size_of::<*const c_void>()) };
    let address = get_proc_address(name);
    // SAFETY: the address is not null, `F` is as large, and the caller
    // guarantees that it describes the function there.
    (!address.is_null()).then(|| unsafe { std::mem::transmute_copy(&address) })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn cards_are_told_from_other_device_files() {
        let card = |path| DrmCard::from_device_file(path).map(|card| card.0);

        assert_eq!(card("/dev/dri/card0").as_deref(), Some("card0"));
        assert_eq!(card("/dev/dri/card12").as_deref(), Some("card12"));
        for path in [
            "",
            "/dev/dri/",
            "/dev/dri/card",
            "/dev/dri/card1-DP-1",
            "/dev/dri/card1/../card0",
            "/dev/dri/renderD128",
            "/dev/nvidia0",
        ] {
            assert_eq!(card(path), None, "{path}");
        }
    }
}
