//! Asks EGL which device file belongs to the window's display.

use std::ffi::{CStr, c_char, c_void};

use super::{GetProcAddress, find_function};

const EGL_TRUE: u32 = 1;
const EGL_EXTENSIONS: i32 = 0x3055;
const EGL_DEVICE_EXT: i32 = 0x322C;
const EGL_DRM_DEVICE_FILE_EXT: i32 = 0x3233;

type GetCurrentDisplay = unsafe extern "C" fn() -> *mut c_void;
type QueryString = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
type QueryDisplayAttrib = unsafe extern "C" fn(*mut c_void, i32, *mut isize) -> u32;
type QueryDeviceString = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;

/// The device file, such as `/dev/dri/card1`, behind the current EGL display.
/// `None` without EGL, as on X11, and for a renderer that runs on the CPU.
pub(super) fn current_device_file(get_proc_address: GetProcAddress) -> Option<String> {
    // SAFETY: the type matches the EGL specification.
    let get_current_display: GetCurrentDisplay =
        unsafe { find_function(get_proc_address, c"eglGetCurrentDisplay")? };
    // SAFETY: as above.
    let query_string: QueryString = unsafe { find_function(get_proc_address, c"eglQueryString")? };

    // An address alone does not mean that an extension is supported.
    // SAFETY: a null display asks for the extensions that need none. The result
    // is null or a string that stays valid.
    let extensions = unsafe { string(query_string(std::ptr::null_mut(), EGL_EXTENSIONS)) }?;
    if !lists(&extensions, "EGL_EXT_device_base") && !lists(&extensions, "EGL_EXT_device_query") {
        return None;
    }
    // SAFETY: the types match the specification of the extension.
    let query_display_attrib: QueryDisplayAttrib =
        unsafe { find_function(get_proc_address, c"eglQueryDisplayAttribEXT")? };
    // SAFETY: as above.
    let query_device_string: QueryDeviceString =
        unsafe { find_function(get_proc_address, c"eglQueryDeviceStringEXT")? };

    // SAFETY: has no preconditions.
    let display = unsafe { get_current_display() };
    if display.is_null() {
        return None;
    }
    let mut device = 0isize;
    // SAFETY: the display is current, so it is valid, and the call writes one
    // `EGLAttrib`, which is as large as a pointer.
    let found = unsafe { query_display_attrib(display, EGL_DEVICE_EXT, &mut device) };
    if found != EGL_TRUE || device == 0 {
        return None;
    }
    let device = std::ptr::without_provenance_mut(device.cast_unsigned());
    // SAFETY: EGL just returned this device; devices are never freed. The
    // result is null or a string that stays valid.
    let extensions = unsafe { string(query_device_string(device, EGL_EXTENSIONS)) }?;
    if !lists(&extensions, "EGL_EXT_device_drm") {
        return None;
    }
    // SAFETY: as above, and the device supports this name.
    unsafe { string(query_device_string(device, EGL_DRM_DEVICE_FILE_EXT)) }
}

/// # Safety
///
/// `text` must be null or a valid C string.
unsafe fn string(text: *const c_char) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: not null, so a valid C string according to the caller.
    let text = unsafe { CStr::from_ptr(text) };
    text.to_str().ok().map(str::to_owned)
}

fn lists(extensions: &str, name: &str) -> bool {
    extensions.split_ascii_whitespace().any(|item| item == name)
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, ptr};

    use super::*;

    /// What the fake driver below answers.
    #[derive(Clone, Copy)]
    struct Driver {
        missing: Option<&'static CStr>,
        display: usize,
        client_extensions: Option<&'static CStr>,
        device_found: u32,
        device: isize,
        device_extensions: Option<&'static CStr>,
        device_file: Option<&'static CStr>,
    }

    const WORKING: Driver = Driver {
        missing: None,
        display: 0x10,
        client_extensions: Some(c"EGL_EXT_client_extensions EGL_EXT_device_base"),
        device_found: EGL_TRUE,
        device: 0x20,
        device_extensions: Some(c"EGL_EXT_device_drm EGL_EXT_device_drm_render_node"),
        device_file: Some(c"/dev/dri/card1"),
    };

    thread_local! {
        static DRIVER: Cell<Driver> = const { Cell::new(WORKING) };
    }

    fn pointer(text: Option<&'static CStr>) -> *const c_char {
        text.map_or(ptr::null(), CStr::as_ptr)
    }

    unsafe extern "C" fn get_current_display() -> *mut c_void {
        ptr::without_provenance_mut(DRIVER.get().display)
    }

    unsafe extern "C" fn query_string(display: *mut c_void, name: i32) -> *const c_char {
        assert!(display.is_null());
        assert_eq!(name, EGL_EXTENSIONS);
        pointer(DRIVER.get().client_extensions)
    }

    unsafe extern "C" fn query_display_attrib(
        display: *mut c_void,
        name: i32,
        value: *mut isize,
    ) -> u32 {
        assert_eq!(display.addr(), DRIVER.get().display);
        assert_eq!(name, EGL_DEVICE_EXT);
        // SAFETY: the caller passes a valid pointer.
        unsafe { value.write(DRIVER.get().device) };
        DRIVER.get().device_found
    }

    unsafe extern "C" fn query_device_string(device: *mut c_void, name: i32) -> *const c_char {
        assert_eq!(device.addr(), DRIVER.get().device.cast_unsigned());
        match name {
            EGL_EXTENSIONS => pointer(DRIVER.get().device_extensions),
            EGL_DRM_DEVICE_FILE_EXT => pointer(DRIVER.get().device_file),
            _ => panic!("unexpected name {name:#x}"),
        }
    }

    fn get_proc_address(name: &CStr) -> *const c_void {
        if DRIVER.get().missing == Some(name) {
            return ptr::null();
        }
        match name.to_str().unwrap() {
            "eglGetCurrentDisplay" => get_current_display as *const c_void,
            "eglQueryString" => query_string as *const c_void,
            "eglQueryDisplayAttribEXT" => query_display_attrib as *const c_void,
            "eglQueryDeviceStringEXT" => query_device_string as *const c_void,
            name => panic!("unexpected function {name}"),
        }
    }

    fn device_file(driver: Driver) -> Option<String> {
        DRIVER.set(driver);
        current_device_file(&get_proc_address)
    }

    #[test]
    fn finds_the_device_file_of_the_current_display() {
        assert_eq!(device_file(WORKING).as_deref(), Some("/dev/dri/card1"));
    }

    #[test]
    fn a_driver_that_cannot_tell_gives_no_device_file() {
        let mut drivers = vec![
            Driver {
                display: 0,
                ..WORKING
            },
            Driver {
                client_extensions: None,
                ..WORKING
            },
            Driver {
                client_extensions: Some(c"EGL_EXT_device_base_of_another_kind"),
                ..WORKING
            },
            Driver {
                device_found: 0,
                ..WORKING
            },
            Driver {
                device: 0,
                ..WORKING
            },
            Driver {
                device_extensions: None,
                ..WORKING
            },
            // Mesa's renderer on the CPU.
            Driver {
                device_extensions: Some(c"EGL_MESA_device_software"),
                ..WORKING
            },
            Driver {
                device_file: None,
                ..WORKING
            },
            Driver {
                device_file: Some(c"\xff"),
                ..WORKING
            },
        ];
        for name in [
            c"eglGetCurrentDisplay",
            c"eglQueryString",
            c"eglQueryDisplayAttribEXT",
            c"eglQueryDeviceStringEXT",
        ] {
            drivers.push(Driver {
                missing: Some(name),
                ..WORKING
            });
        }
        for (index, driver) in drivers.into_iter().enumerate() {
            assert_eq!(device_file(driver), None, "driver {index}");
        }
    }
}
