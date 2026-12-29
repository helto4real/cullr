//! Reads an NVIDIA card through NVML, the library behind `nvidia-smi`.
//!
//! It belongs to the driver, so it is loaded only once there is a card to ask,
//! and cullr runs without it.

use std::{
    ffi::{CStr, CString, c_char, c_int, c_uint, c_void},
    ptr,
};

use libloading::Library;

use super::{GetProcAddress, ReadCard, find_function};
use crate::draw_policy::GpuReading;

const NVML_SUCCESS: c_int = 0;

/// `nvmlMemory_t`, in bytes.
#[derive(Default)]
#[repr(C)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

/// `nvmlUtilization_t`: percentages of the time since the last sample.
#[repr(C)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

type DeviceHandle = *mut c_void;

/// The part of NVML that cullr uses, by the versioned names that `nvml.h` maps
/// its function names to.
#[derive(Clone, Copy)]
struct Functions {
    init: unsafe extern "C" fn() -> c_int,
    shutdown: unsafe extern "C" fn() -> c_int,
    device_by_bus_id: unsafe extern "C" fn(*const c_char, *mut DeviceHandle) -> c_int,
    memory_info: unsafe extern "C" fn(DeviceHandle, *mut Memory) -> c_int,
    utilization: unsafe extern "C" fn(DeviceHandle, *mut Utilization) -> c_int,
}

impl Functions {
    /// `None` if one is missing, as in a driver too old to have it.
    ///
    /// # Safety
    ///
    /// `get_proc_address` must look names up in NVML.
    unsafe fn find(get_proc_address: GetProcAddress) -> Option<Self> {
        // SAFETY: the types of the fields match the declarations in `nvml.h`.
        unsafe {
            Some(Self {
                init: find_function(get_proc_address, c"nvmlInit_v2")?,
                shutdown: find_function(get_proc_address, c"nvmlShutdown")?,
                device_by_bus_id: find_function(
                    get_proc_address,
                    c"nvmlDeviceGetHandleByPciBusId_v2",
                )?,
                memory_info: find_function(get_proc_address, c"nvmlDeviceGetMemoryInfo")?,
                utilization: find_function(get_proc_address, c"nvmlDeviceGetUtilizationRates")?,
            })
        }
    }
}

/// Load NVML and prepare to read the card at `bus_id`, such as `0000:01:00.0`.
pub(super) fn open(bus_id: &str) -> Option<ReadCard> {
    // SAFETY: NVML's initializers have no requirements. It comes from the
    // driver, through the same search path as the driver's OpenGL.
    let library = unsafe { Library::new("libnvidia-ml.so.1") }
        .inspect_err(|error| tracing::debug!(%error, "cannot load NVML"))
        .ok()?;
    let get_proc_address = |name: &CStr| {
        // SAFETY: only the address is taken; `Functions` gives it its type.
        unsafe { library.get::<*const c_void>(name.to_bytes_with_nul()) }
            .map_or(ptr::null(), |address| *address)
    };
    // SAFETY: the library is NVML.
    let functions = unsafe { Functions::find(&get_proc_address) };
    if functions.is_none() {
        tracing::debug!("NVML lacks a function");
    }
    read_with(functions?, Some(library), bus_id)
}

fn read_with(functions: Functions, library: Option<Library>, bus_id: &str) -> Option<ReadCard> {
    let nvml = Nvml::start(functions, library)?;
    let device = nvml.device(bus_id)?;
    Some(Box::new(move || nvml.read(device)))
}

/// NVML, initialized until dropped.
struct Nvml {
    functions: Functions,
    /// Keeps the functions loaded; tests have their own.
    _library: Option<Library>,
}

impl Nvml {
    fn start(functions: Functions, library: Option<Library>) -> Option<Self> {
        // SAFETY: may be called at any time. It initializes no GPU yet.
        let result = unsafe { (functions.init)() };
        if result != NVML_SUCCESS {
            // Such as a library newer than the running driver, after an update.
            tracing::debug!(result, "cannot start NVML");
            return None;
        }
        Some(Self {
            functions,
            _library: library,
        })
    }

    fn device(&self, bus_id: &str) -> Option<DeviceHandle> {
        let bus_id = CString::new(bus_id).ok()?;
        let mut device = ptr::null_mut();
        // SAFETY: NVML is initialized, the string is valid, and the call writes
        // one handle.
        let result = unsafe { (self.functions.device_by_bus_id)(bus_id.as_ptr(), &mut device) };
        if result != NVML_SUCCESS || device.is_null() {
            tracing::debug!(result, ?bus_id, "NVML does not know the card");
            return None;
        }
        Some(device)
    }

    /// `device` must come from [`Self::device`].
    fn read(&self, device: DeviceHandle) -> GpuReading {
        let mut memory = Memory::default();
        // SAFETY: the handle is valid while NVML is initialized, and the call
        // writes one `nvmlMemory_t`.
        let result = unsafe { (self.functions.memory_info)(device, &mut memory) };
        let memory = (result == NVML_SUCCESS && memory.total > 0 && memory.free <= memory.total)
            .then_some(memory);

        // Not a percentage, in case the call writes nothing.
        let mut utilization = Utilization {
            gpu: c_uint::MAX,
            memory: c_uint::MAX,
        };
        // SAFETY: as above, with one `nvmlUtilization_t`.
        let result = unsafe { (self.functions.utilization)(device, &mut utilization) };
        let busy_percent = (result == NVML_SUCCESS)
            .then(|| u8::try_from(utilization.gpu).ok())
            .flatten()
            .filter(|busy| *busy <= 100);

        GpuReading {
            free_vram: memory.as_ref().map(|memory| memory.free),
            total_vram: memory.as_ref().map(|memory| memory.total),
            busy_percent,
        }
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: undoes the initialization this value stands for. No handle
        // is used afterwards, and the library is still loaded.
        unsafe { (self.functions.shutdown)() };
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const BUS_ID: &str = "0000:01:00.0";
    const HANDLE: usize = 0x30;
    /// `NVML_ERROR_NOT_SUPPORTED`.
    const NOT_SUPPORTED: c_int = 3;
    /// `NVML_ERROR_LIB_RM_VERSION_MISMATCH`.
    const VERSION_MISMATCH: c_int = 18;

    /// What the fake library below answers: a result, then the values.
    #[derive(Clone, Copy)]
    struct Answers {
        init: c_int,
        device: (c_int, usize),
        memory: (c_int, u64, u64),
        utilization: (c_int, c_uint),
    }

    const WORKING: Answers = Answers {
        init: NVML_SUCCESS,
        device: (NVML_SUCCESS, HANDLE),
        memory: (NVML_SUCCESS, 24 * GIB, 20 * GIB),
        utilization: (NVML_SUCCESS, 42),
    };

    thread_local! {
        static ANSWERS: Cell<Answers> = const { Cell::new(WORKING) };
        /// Successful initializations not yet undone.
        static RUNNING: Cell<i32> = const { Cell::new(0) };
    }

    unsafe extern "C" fn init() -> c_int {
        let result = ANSWERS.get().init;
        if result == NVML_SUCCESS {
            RUNNING.set(RUNNING.get() + 1);
        }
        result
    }

    unsafe extern "C" fn shutdown() -> c_int {
        RUNNING.set(RUNNING.get() - 1);
        NVML_SUCCESS
    }

    unsafe extern "C" fn device_by_bus_id(
        bus_id: *const c_char,
        device: *mut DeviceHandle,
    ) -> c_int {
        assert_eq!(RUNNING.get(), 1);
        // SAFETY: the caller passes a valid string and a valid pointer.
        unsafe {
            assert_eq!(CStr::from_ptr(bus_id).to_str(), Ok(BUS_ID));
            device.write(ptr::without_provenance_mut(ANSWERS.get().device.1));
        }
        ANSWERS.get().device.0
    }

    unsafe extern "C" fn memory_info(device: DeviceHandle, memory: *mut Memory) -> c_int {
        assert_eq!((RUNNING.get(), device.addr()), (1, HANDLE));
        let (result, total, free) = ANSWERS.get().memory;
        let used = total.wrapping_sub(free);
        // SAFETY: the caller passes a valid pointer.
        unsafe { memory.write(Memory { total, free, used }) };
        result
    }

    unsafe extern "C" fn utilization(device: DeviceHandle, rates: *mut Utilization) -> c_int {
        assert_eq!((RUNNING.get(), device.addr()), (1, HANDLE));
        let (result, gpu) = ANSWERS.get().utilization;
        // SAFETY: the caller passes a valid pointer.
        unsafe { rates.write(Utilization { gpu, memory: 0 }) };
        result
    }

    const FUNCTIONS: Functions = Functions {
        init,
        shutdown,
        device_by_bus_id,
        memory_info,
        utilization,
    };

    fn open_with(answers: Answers) -> Option<ReadCard> {
        ANSWERS.set(answers);
        read_with(FUNCTIONS, None, BUS_ID)
    }

    fn read_once(answers: Answers) -> GpuReading {
        let mut read = open_with(answers).expect("NVML starts and knows the card");
        read()
    }

    #[test]
    fn reads_the_memory_and_load_of_the_card() {
        let mut read = open_with(WORKING).unwrap();
        assert_eq!(
            read(),
            GpuReading {
                free_vram: Some(20 * GIB),
                total_vram: Some(24 * GIB),
                busy_percent: Some(42),
            }
        );
        assert_eq!(RUNNING.get(), 1);

        drop(read);
        assert_eq!(RUNNING.get(), 0);
    }

    #[test]
    fn a_library_that_does_not_start_or_know_the_card_reads_nothing() {
        for answers in [
            Answers {
                init: VERSION_MISMATCH,
                ..WORKING
            },
            Answers {
                device: (NOT_SUPPORTED, HANDLE),
                ..WORKING
            },
            Answers {
                device: (NVML_SUCCESS, 0),
                ..WORKING
            },
        ] {
            assert!(open_with(answers).is_none());
            assert_eq!(RUNNING.get(), 0, "shut down exactly when started");
        }
        assert!(read_with(FUNCTIONS, None, "0000:01\0:00.0").is_none());
        assert_eq!(RUNNING.get(), 0);
    }

    #[test]
    fn values_that_fail_or_make_no_sense_are_left_out() {
        for memory in [
            (NOT_SUPPORTED, 24 * GIB, 20 * GIB),
            (NVML_SUCCESS, 0, 0),
            (NVML_SUCCESS, 24 * GIB, 24 * GIB + 1),
            (NVML_SUCCESS, 24 * GIB, u64::MAX),
        ] {
            assert_eq!(
                read_once(Answers { memory, ..WORKING }),
                GpuReading {
                    busy_percent: Some(42),
                    ..GpuReading::default()
                },
                "{memory:?}"
            );
        }
        for utilization in [
            (NOT_SUPPORTED, 42),
            (NVML_SUCCESS, 101),
            // 42 in the lowest byte.
            (NVML_SUCCESS, 256 + 42),
            (NVML_SUCCESS, c_uint::MAX),
        ] {
            assert_eq!(
                read_once(Answers {
                    utilization,
                    ..WORKING
                }),
                GpuReading {
                    free_vram: Some(20 * GIB),
                    total_vram: Some(24 * GIB),
                    busy_percent: None,
                },
                "{utilization:?}"
            );
        }
    }

    #[test]
    fn a_card_that_fails_later_stops_reporting_and_can_recover() {
        let mut read = open_with(WORKING).unwrap();
        ANSWERS.set(Answers {
            memory: (NOT_SUPPORTED, 0, 0),
            utilization: (NOT_SUPPORTED, 0),
            ..WORKING
        });
        assert_eq!(read(), GpuReading::default());

        ANSWERS.set(WORKING);
        assert_eq!(read().busy_percent, Some(42));
    }

    #[test]
    fn a_library_without_one_of_the_functions_is_not_used() {
        let names = [
            (c"nvmlInit_v2", init as *const c_void),
            (c"nvmlShutdown", shutdown as *const c_void),
            (
                c"nvmlDeviceGetHandleByPciBusId_v2",
                device_by_bus_id as *const c_void,
            ),
            (c"nvmlDeviceGetMemoryInfo", memory_info as *const c_void),
            (
                c"nvmlDeviceGetUtilizationRates",
                utilization as *const c_void,
            ),
        ];
        let find_without = |missing: Option<&CStr>| {
            let get_proc_address = |name: &CStr| {
                names
                    .iter()
                    .find(|(known, _)| *known == name && missing != Some(name))
                    .map_or(ptr::null(), |(_, address)| *address)
            };
            // SAFETY: the functions above have the types of NVML's.
            unsafe { Functions::find(&get_proc_address) }
        };

        let functions = find_without(None).expect("every function is there");
        ANSWERS.set(WORKING);
        let mut read = read_with(functions, None, BUS_ID).unwrap();
        assert_eq!(read().busy_percent, Some(42));
        for (name, _) in names {
            assert!(find_without(Some(name)).is_none(), "{name:?}");
        }
    }
}
