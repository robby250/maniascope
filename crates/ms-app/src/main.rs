//! ManiaScope: glanceable osu!mania difficulty for the selected map, and what to play next.
#![cfg_attr(windows, windows_subsystem = "windows")]
mod app;
mod backdrop;
mod cleanup;
mod fmt;
mod mainview;
mod playlist;
mod public;
mod resize;
mod settings;
mod statsview;
mod theme;
mod viewer;
mod watcher;
mod windows;

use app::{App, Msg};
use eframe::egui::{self, ViewportBuilder};
use ms_data::paths::cache;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A second launch raises the first instance's window. With MANIASCOPE_REC set (another data folder: two versions side by side,
/// tools/side-by-side.sh) the port follows that folder, so each folder has its own single instance.
fn instance_port() -> u16 {
    std::env::var("MANIASCOPE_REC").map_or(24051, |p| 24100 + (p.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)) % 900) as u16)
}

const ICON: &[u8] = include_bytes!("../../../assets/icon.png");

/// Linux has no installer: this puts the running exe in the application menu.
fn install_desktop() -> i32 {
    let (Ok(exe), Some(home)) = (std::env::current_exe(), std::env::var_os("HOME")) else { return 1 };
    // The XDG spec ignores an empty or relative value.
    let apps = std::env::var_os("XDG_DATA_HOME").map(std::path::PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| std::path::Path::new(&home).join(".local/share"));
    let (icon, entry) = (apps.join("icons/maniascope.png"), apps.join("applications/maniascope.desktop"));
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(apps.join("icons"))?;
        std::fs::create_dir_all(apps.join("applications"))?;
        std::fs::write(&icon, ICON)?;
        std::fs::write(&entry, format!(include_str!("../../../assets/maniascope.desktop"), exe = exe.display(), icon = icon.display()))
    };
    match write() {
        Ok(()) => { println!("{}", entry.display()); 0 }
        Err(e) => { eprintln!("{e}"); 1 }
    }
}

fn lifecycle(message: &str) {
    eprintln!("[{}] viewer pid={} {message}", ms_data::store::local_stamp(), std::process::id());
}

/// The windowed exe has no console: prints, panics and native warnings go to maniascope.log (previous run:
/// maniascope.prev.log) in the cache folder.
fn log_to_file() {
    let dir = cache();
    let log = dir.join("maniascope.log");
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::rename(&log, dir.join("maniascope.prev.log"));
    let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(&log) else { return };
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn dup2(old: i32, new: i32) -> i32;
        }
        for fd in [1, 2] {
            // SAFETY: both descriptors are open; dup2 replaces the standard stream for the whole process.
            unsafe { dup2(file.as_raw_fd(), fd) };
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::{SetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
        // SAFETY: the handle stays open for the process' life (`forget` below).
        unsafe {
            SetStdHandle(STD_OUTPUT_HANDLE, file.as_raw_handle() as _);
            SetStdHandle(STD_ERROR_HANDLE, file.as_raw_handle() as _);
        }
    }
    std::mem::forget(file);
    // stderr: stdout lines never reached a Windows player's log (2026-12-21)
    eprintln!("[{}] ManiaScope {} calc {}, {} {}, {}", ms_data::store::local_stamp(), env!("CARGO_PKG_VERSION"), ms_rec::engine::CALC_ID, std::env::consts::OS, std::env::consts::ARCH, std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default());
}

/// This process' private memory and its peak, bytes: Windows' commit charge (what runs the PC out of memory), Linux's resident
/// plus swapped pages.
#[cfg(windows)]
fn memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: `c` is a plain out struct of the size passed; the pseudo handle is always valid.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        // PagefileUsage, not PROCESS_MEMORY_COUNTERS_EX's PrivateUsage: the same commit charge, and Wine leaves the latter 0
        (GetProcessMemoryInfo(GetCurrentProcess(), &mut c, std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32) != 0).then_some((c.PagefileUsage as u64, c.PeakPagefileUsage as u64))
    }
}

#[cfg(not(windows))]
fn memory() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |key: &str| status.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).unwrap_or(0) * 1024;
    Some((kb("VmRSS:") + kb("VmSwap:"), kb("VmHWM:") + kb("VmSwap:")))
}

/// The log's clock and memory line: every 5 minutes, and at once when memory moved 256 MB. A player's ManiaScope grew to 107 GB
/// over a session and took osu! down with it (Windows 2026-12-20); its log had no time and no size to say when or behind what.
fn memory_log() {
    let _ = std::thread::Builder::new().name("memory log".into()).spawn(|| {
        let mut last: Option<(u64, Instant)> = None;
        loop {
            if let Some((now, peak)) = memory() {
                if last.is_none_or(|(m, at)| now.abs_diff(m) >= 256 << 20 || at.elapsed() >= Duration::from_secs(300)) {
                    eprintln!("[{}] memory {:.2} GB, peak {:.2} GB", ms_data::store::local_stamp(), now as f64 / 1e9, peak as f64 / 1e9);
                    last = Some((now, Instant::now()));
                }
            }
            std::thread::sleep(Duration::from_secs(10));
        }
    });
}

fn crash_log() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let text = format!("\n=== {} @ {} ===\n{info}\n{}\n", std::thread::current().name().unwrap_or("?"), ms_data::store::local_stamp(), std::backtrace::Backtrace::force_capture());
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(cache().join("crash.log")) {
            let _ = f.write_all(text.as_bytes());
        }
        default(info);
    }));
}

/// CI/support check without a game: calculator identity, a full analysis, dan table.
fn self_test() -> i32 {
    let data = include_bytes!("../../../packaging/selftest.osu");
    let chart = ms_calc::chart::parse(data).expect("self-test chart");
    let prm = ms_calc::features::shared_params();
    let res = ms_calc::compute::compute(&chart, 1., true, &prm).expect("analysis");
    // shown stars (osu!'s scale, `anchor`): the internal rating's scale moves with every calibration (22.8 at 722a47eeb209)
    let overall = ms_calc::card::shown_stars(&res);
    assert!(1. < overall && overall < 20., "{overall}");
    assert!(ms_rec::dans::tiers("7K Regular").is_some(), "dan table missing or built by another calculator");
    // ended threads give their memory back: on Windows they kept ~.7 MB each until 1.24.0 (`ms_calc`'s thread_end)
    let held = || memory().map_or(0, |(now, _)| now) >> 20;
    let run = |n: usize| (0..n).for_each(|_| {
        std::thread::spawn(|| std::hint::black_box((0..2000).map(|i| vec![1u8; 16 + i * 37 % 6000]).collect::<Vec<_>>()).len()).join().expect("a thread");
    });
    run(20);
    let before = held();
    run(400);
    let grown = held().saturating_sub(before);
    assert!(grown < 100, "400 ended threads kept {grown} MB");
    println!("self-test OK {} {overall:.2}", ms_rec::engine::CALC_ID);
    0
}

fn webmaps(args: &[String]) -> i32 {
    let command = args.first().map_or("", String::as_str);
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    // --wants JSON: the window's per-keymode choice (`webmaps::Want`); --pp-floor ★: the new-ranked-PP-maps run for --keys
    let wants: Vec<ms_data::webmaps::Want> = value("--wants").and_then(|w| serde_json::from_str(w).ok()).unwrap_or_default();
    let keys: Vec<i64> = value("--keys").map_or_else(Vec::new, |k| k.split(',').filter_map(|x| x.parse().ok()).collect());
    let pp = value("--pp-floor").and_then(|f| f.parse().ok()).map(|floor| ms_data::webmaps::PpAuto { keys, floor });
    let prm = ms_calc::features::shared_params();
    match ms_data::webmaps::crawl(&wants, command == "check", false, None, ms_rec::engine::CALC_ID, &prm, pp) {
        Ok(()) => 0,
        Err(ms_data::webmaps::CrawlError::Stopped) => 0,
        Err(ms_data::webmaps::CrawlError::Failed(e)) => {
            eprintln!("{e}");
            1
        }
    }
}

struct Shell {
    app: Option<Arc<Mutex<App>>>, // shared with the windows that draw on their own frames (`windows::deferred`)
    error: Option<String>,
}

/// One frame of the playlist window.
fn playlist_window(app: &mut App, ui: &mut egui::Ui) {
    theme::dark_frame(ui.ctx());
    // width sets the scale, height only shows more or fewer rows (user 2026-11-22)
    let width = ui.ctx().input(|i| i.content_rect().width());
    theme::scaled(ui, theme::fit(width / settings::LIST.0));
    egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(theme::px(12.) as i8)).show(ui, |ui| app.playlist_ui(ui));
    let c = ui.ctx().clone();
    app.track_playlist(&c);
    if c.input(|i| i.viewport().close_requested()) {
        app.s.recs_open = false;
        app.request_save();
    }
}

impl eframe::App for Shell {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.app.is_none() && self.error.is_none() {
            theme::apply(ctx);
            match App::new(ctx) {
                Ok(app) => {
                    lifecycle("opened");
                    listen(app.mail.clone());
                    self.app = Some(Arc::new(Mutex::new(app)));
                }
                Err(e) => self.error = Some(e), // otherwise the process lingers with no window (Windows friends, v0.3.8)
            }
        }
        if let Some(app) = &self.app {
            let mut app = app.lock().unwrap_or_else(|e| e.into_inner());
            if app.pump(ctx) {
                for id in app.open_windows() {
                    ctx.request_repaint_of(id); // their messages arrive here, in the main window's frames
                }
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let Some(shared) = &self.app else {
            theme::scaled(ui, 1.);
            theme::backdrop(ui, &[], false);
            egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(12)).show(ui, |ui| {
                ui.label("ManiaScope could not start");
                ui.label(format!("{}\nPlease send the log files in\n{}", self.error.as_deref().unwrap_or(""), cache().display()));
            });
            return;
        };
        let (playlist, sides) = {
            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
            let app = &mut *guard;
            let size = ctx.input(|i| i.content_rect().size());
            theme::scaled(ui, app.main_scale(size));
            theme::backdrop(ui, &app.backdrop.layers(&ctx), app.s.black_bg);
            let m = |v: f32| theme::px(v) as i8;
            egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(egui::Margin { left: m(10.), right: m(10.), top: m(8.), bottom: m(2.) })).show(ui, |ui| app.main_ui(ui));
            app.track_window(&ctx);
            if app.list_open.swap(app.s.recs_open, Ordering::Relaxed) != app.s.recs_open && app.s.recs_open {
                app.q.put(ms_rec::worker::Task::Refresh); // closed, nothing was built: catch up now
            }
            let playlist = if !app.s.recs_open {
                app.recs_opened = None;
                None
            } else {
                // Kept from opening: fed the tracked values, egui re-sends every change as a resize or move on each repaint, and
                // repaints run constantly in game (a player: only this window, only in game, only once moved and resized).
                let ((w, h), at) = *app.recs_opened.get_or_insert((app.s.recs_win, app.s.recs_pos));
                let mut b = ViewportBuilder::default().with_title("ManiaScope · Playlist").with_inner_size(theme::window_in(&ctx, [w, h])).with_app_id("maniascope");
                if let Some(p) = at {
                    b = b.with_position(p); // Windows/X11 only: Wayland ignores it (a compositor window rule places them there)
                }
                if app.s.keep_above {
                    b = b.with_always_on_top();
                }
                Some(b)
            };
            let sides = app.side_windows(&ctx);
            app.after_frame(&ctx);
            (playlist, sides)
        };
        if let Some(b) = playlist {
            windows::deferred(&ctx, shared, windows::playlist_id(), b, playlist_window);
        }
        for (id, b, draw) in sides {
            windows::deferred(&ctx, shared, id, b, draw);
        }
        if ctx.input(|i| i.viewport().close_requested()) {
            lifecycle("close requested");
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(app) = &self.app {
            app.lock().unwrap_or_else(|e| e.into_inner()).shutdown();
        }
        lifecycle("destroy");
    }
}

/// `--side-by-side OLD_BINARY` (user 2026-11-12: "a way to run 2 different maniascope versions at the same time to compare"):
/// OLD runs on a copy of the data folder (files changed since the last copy are copied again), this build on the real one with
/// MANIASCOPE_REC set, so each has its own instance port. Settings in the config folder are shared.
fn side_by_side(args: &[String]) -> i32 {
    let Some(old) = args.first() else {
        eprintln!("usage: maniascope --side-by-side OLD_BINARY");
        return 2;
    };
    let real = ms_data::paths::rec_dir();
    let copy = ms_data::paths::data().with_file_name("maniascope-side").join("rec");
    fn sync(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for e in std::fs::read_dir(from)?.flatten() {
            let (src, dst) = (e.path(), to.join(e.file_name()));
            let meta = e.metadata()?;
            if meta.is_dir() {
                sync(&src, &dst)?;
            } else if std::fs::metadata(&dst).map_or(true, |d| d.len() != meta.len() || d.modified().ok() < meta.modified().ok()) {
                std::fs::copy(&src, &dst)?;
            }
        }
        Ok(())
    }
    eprintln!("copying {} → {}", real.display(), copy.display());
    if let Err(e) = sync(&real, &copy) {
        eprintln!("copy failed: {e}");
        return 1;
    }
    let spawn = |bin: &std::ffi::OsStr, rec: &std::path::Path| std::process::Command::new(bin).env("MANIASCOPE_REC", rec).spawn();
    let me = std::env::current_exe().map(|p| p.into_os_string()).unwrap_or_else(|_| "maniascope".into());
    match (spawn(old.as_ref(), &copy), spawn(&me, &real)) {
        (Ok(mut a), Ok(mut b)) => {
            let _ = (a.wait(), b.wait());
            0
        }
        (a, b) => {
            eprintln!("could not start: {:?} {:?}", a.err(), b.err());
            1
        }
    }
}

fn listen(mail: app::Mail) {
    let Ok(listener) = TcpListener::bind(("127.0.0.1", instance_port())) else { return };
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            let mut hello = [0u8; 10];
            if matches!((&s).read(&mut hello), Ok(10)) && &hello == b"maniascope" {
                mail.send(Msg::Raise);
            }
        }
    });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--self-test") => std::process::exit(self_test()),
        Some("--install-desktop") => std::process::exit(install_desktop()),
        Some("--webmaps") => std::process::exit(webmaps(&args[1..])),
        Some("--side-by-side") => std::process::exit(side_by_side(&args[1..])),
        _ => {}
    }
    if let Ok(mut other) = TcpStream::connect(("127.0.0.1", instance_port())) {
        let _ = other.write_all(b"maniascope");
        return; // single instance: the running window comes forward
    }
    log_to_file();
    memory_log();
    crash_log();
    let s = settings::Ui::load();
    let (w, h) = s.win; // details add their rows once an analysis shows
    let mut view = ViewportBuilder::default().with_title("ManiaScope").with_app_id("maniascope").with_inner_size(theme::window([w, h])).with_min_inner_size(theme::window([200., 120.]));
    if let Some(p) = s.win_pos {
        view = view.with_position(p);
    }
    if s.keep_above {
        view = view.with_always_on_top();
    }
    if let Ok(icon) = eframe::icon_data::from_png_bytes(ICON) {
        view = view.with_icon(icon);
    }
    // Windows: DirectX first. A VM or remote desktop has no OpenGL 2 ("egui_glow requires opengl 2.0+").
    #[cfg(windows)]
    let renderers = [eframe::Renderer::Wgpu, eframe::Renderer::Glow];
    #[cfg(not(windows))]
    let renderers = [eframe::Renderer::Glow];
    for renderer in renderers {
        let options = eframe::NativeOptions { viewport: view.clone(), renderer, ..Default::default() };
        match eframe::run_native("ManiaScope", options, Box::new(|_| Ok(Box::new(Shell { app: None, error: None })))) {
            Ok(()) => break,
            Err(e) => eprintln!("ManiaScope could not start with {renderer}: {e}"),
        }
    }
    lifecycle("application loop exited");
}
