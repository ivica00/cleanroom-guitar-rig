//! Lightweight zero-external-C-build real-time thread priority promotion across
//! Windows, macOS, Linux, Raspberry Pi 5, and Android.

/// Attempt to elevate the current thread to real-time audio priority.
/// Returns `true` if elevated, `false` if OS permissions prevented elevation (non-fatal).
pub fn promote_current_thread_for_audio() -> bool {
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let param = libc::sched_param { sched_priority: 70 };
            let rc = libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param);
            if rc == 0 {
                return true;
            }
            // Fallback: lower RT priority if limits.conf caps rtprio below 70
            let param_low = libc::sched_param { sched_priority: 20 };
            libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param_low) == 0
        }
    }

    #[cfg(target_os = "macos")]
    {
        // QOS_CLASS_USER_INTERACTIVE (0x21) gives CoreAudio-class responsiveness without root.
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        unsafe { pthread_set_qos_class_self_np(0x21, 0) == 0 }
    }

    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
        }
        const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) != 0 }
    }

    #[cfg(target_os = "android")]
    {
        // Oboe / AAudio already spawns its own SCHED_FIFO callback thread via Android AudioFlinger.
        true
    }

    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    )))]
    {
        false
    }
}
