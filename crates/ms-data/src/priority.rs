//! Background work yields the CPU to osu!: a first start rates the whole library on every core, which at normal
//! priority took osu!'s frames on some PCs (a tester's FPS fell and the PC looked frozen). Low priority costs no speed
//! while cores are free: it only loses where osu! wants the core.

/// Lower the calling thread below osu!. Unix: this thread and every thread it starts afterwards (nice is per thread
/// and copied at spawn), so calling it at the top of the worker's thread covers all of its work. Windows doesn't copy
/// a thread's priority to the threads it starts, so the whole process goes to below-normal (every thread, library
/// pools included); `launch_normal` gives what we start (osu!, the browser) its usual priority back.
pub fn background() {
    #[cfg(unix)]
    // SAFETY: plain syscall on the calling thread (Linux) or process (macOS); failure leaves the priority unchanged.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
    #[cfg(windows)]
    // SAFETY: the current-process pseudo handle is always valid.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetPriorityClass, BELOW_NORMAL_PRIORITY_CLASS};
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    }
}

/// A program we start for the player (osu!, explorer) at normal priority: Windows otherwise hands it our below-normal
/// class. Unix: a child gets the nice of the thread that starts it and nice can only go up, so osu! started from a
/// worker thread (a convert handed over while osu! was closed) runs at the worker's nice 10, level with our own work as
/// before.
pub fn launch_normal(command: &mut std::process::Command) -> &mut std::process::Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(windows_sys::Win32::System::Threading::NORMAL_PRIORITY_CLASS);
    }
    command
}

#[cfg(all(test, unix))]
mod tests {
    #[test]
    fn background_lowers_the_thread_and_what_it_starts_not_its_parent() {
        // SAFETY: getpriority on the calling thread.
        let nice = || unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let parent = nice();
        let (own, child) = std::thread::spawn(move || {
            super::background();
            (nice(), std::thread::spawn(nice).join().unwrap())
        })
        .join()
        .unwrap();
        assert!(own >= 10 && child == own, "worker {own}, its thread {child}");
        if cfg!(target_os = "linux") {
            assert_eq!(nice(), parent);
        }
    }
}
