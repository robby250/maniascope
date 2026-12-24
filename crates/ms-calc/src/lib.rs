//! ManiaScope difficulty calculator. calc_id is a constant: moving source files must not re-analyse a library.
pub mod anchor;
pub mod arm;
pub mod background;
pub mod card;
pub mod chart;
pub mod compute;
pub mod demand;
pub mod execution;
pub mod features;
pub mod flow;
pub mod forest;
pub mod gestures;
pub mod hp;
pub mod kern;
pub mod layout;
pub mod lazer;
pub mod mods;
pub mod model;
pub mod notefeat;
pub mod notenet;
pub mod params;
pub mod pattern;
pub mod py;
pub mod rng;
pub mod scroll;
pub mod skills;
pub mod structure;
pub mod taxonomy;
pub mod tick;
pub mod val;

// Every binary links the calculator: its many short-lived vectors made the system allocator ~9 % of a chart's analysis.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// An ended thread's memory goes back to the allocator. mimalloc hooks the thread's end with MSVC pragmas, which MinGW ignores:
/// on Windows every ended thread kept its heap (~.7 MB each, 3.8 GB after 4 min, 2026-12-24; a player reached 107 GB over a
/// session with 1.23.0).
/// `.CRT$XLBZ`: the loader calls these by name, so behind std's thread-local destructors (`XLB`), which still free, and before MinGW's
/// (`XLC`, `XLD`), which drop the variable mimalloc finds the heap by. The self-test checks it.
#[cfg(all(windows, target_env = "gnu"))]
mod thread_end {
    use std::ffi::c_void;

    // Safety: called by the Windows loader on the ending thread itself.
    unsafe extern "system" fn ended(_: *mut c_void, reason: u32, _: *mut c_void) {
        if reason == 3 { // DLL_THREAD_DETACH
            libmimalloc_sys::mi_thread_done();
        }
    }

    #[link_section = ".CRT$XLBZ"]
    #[used]
    static ENDED: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = ended;
}

/// `mi_option_purge_delay` (mimalloc.h's list; the crate doesn't name it).
const PURGE_DELAY: std::ffi::c_int = 15;

/// Freed memory goes back to the system after .1 s, not mimalloc's 1 s: ~.1 GB of the app's peak (2026-12-24). No huge pages either:
/// a freed part of one stays in use (~.2 GB while a calculator update re-rates the library on 22 threads, at the same speed; G835LX's
/// kernel hands them out unasked). A calibration run keeps the defaults: it never shares the PC with a game.
pub fn give_memory_back() {
    #[cfg(target_os = "linux")]
    // Safety: a flag of this process, no pointers.
    unsafe {
        libc::prctl(libc::PR_SET_THP_DISABLE, 1, 0, 0, 0);
    }
    // Safety: an option's value, read by every later purge.
    unsafe { libmimalloc_sys::mi_option_set(PURGE_DELAY, 100) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_purge_delay_is_the_option_set() {
        // Safety: reads and sets one option.
        let get = || unsafe { libmimalloc_sys::mi_option_get(super::PURGE_DELAY) };
        assert_eq!(get(), 1000, "mimalloc moved its options, or its default");
        super::give_memory_back();
        assert_eq!(get(), 100);
    }
}

// A refit takes the sha256 of calib/difficulty.json; a rules-only change (labels, same stars) that of it plus the rule commit.
pub const CALC_ID: &str = "deeef00b8d3f";
