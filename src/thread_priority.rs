//! Lets a thread step aside for everything else on the computer.

/// Make the calling thread run only when nothing else wants the processor, and
/// read from the disk after others. Returns whether that worked.
///
/// On a busy machine such a thread may stand still for long, also while it holds
/// a lock, so nothing important may wait for it. There is no way back either:
/// Linux does not let ordinary users leave this priority.
#[cfg(target_os = "linux")]
pub(crate) fn yield_to_everything() -> bool {
    // SAFETY: all fields are integers, for which zero is valid. Which ones there
    // are depends on the C library.
    let parameters: libc::sched_param = unsafe { std::mem::zeroed() };
    // The kernel derives the priority for the disk from this policy.
    // SAFETY: `parameters` outlives the call, and 0 means the calling thread.
    unsafe { libc::sched_setscheduler(0, libc::SCHED_IDLE, &parameters) == 0 }
}

#[cfg(windows)]
pub(crate) fn yield_to_everything() -> bool {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN,
    };

    // This mode covers the processor, the disk and memory.
    // SAFETY: GetCurrentThread returns a constant that stands for the calling
    // thread. It has the right to change itself.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN) != 0 }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub(crate) fn yield_to_everything() -> bool {
    false
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn only_the_calling_thread_yields() {
        // SAFETY: 0 means the calling thread.
        let policy = || unsafe { libc::sched_getscheduler(0) };
        let before = policy();

        let yielding = std::thread::spawn(move || (yield_to_everything(), policy()));

        assert_eq!(yielding.join().unwrap(), (true, libc::SCHED_IDLE));
        assert_eq!(policy(), before);
    }
}
