//! The app's state and everything that is not drawing: messages from the worker, the watcher and the analysis thread.
use crate::fmt::{self, Line};
use crate::settings::{Ui as Settings, MODES};
use crate::viewer::{self, Analysis, Viewer};
use crate::watcher::{self, Event, Obs, Tracker};
use eframe::egui;
use ms_calc::features::standard_params;
use ms_data::feedback;
use ms_data::imports::score_allowed;
use ms_data::paths::rec_dir;
use ms_data::store::{connect, kv_get, kv_set, now, played_keys, set_tracking, tracking_enabled, Db};
use ms_rec::catalog::Pick;
use ms_rec::engine::Card;
use ms_rec::history::{default_client, Shown};
use ms_rec::navigation::{perform, same_map};
use ms_rec::stats::Current;
use ms_rec::worker::{spawn, Config, Done as Sent, Hooks, Job, Out, Queue, Task, Verdict};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

pub const DEBUG_ENV: &str = "MANIASCOPE_DEBUG";

pub enum Msg {
    Watch(Event),
    Rec(Out),
    Analysed(viewer::Done),
    Raise,
    Web(Box<crate::windows::WebInfo>),
    Backdrop(std::path::PathBuf, Option<Box<crate::backdrop::Images>>),
}

/// Sends to the UI and wakes it: a hidden window still runs `logic`.
#[derive(Clone)]
pub struct Mail {
    tx: Sender<Msg>,
    ctx: egui::Context,
}

impl Mail {
    pub fn send(&self, m: Msg) {
        let _ = self.tx.send(m);
        self.ctx.request_repaint_of(egui::ViewportId::ROOT); // its frames take the messages (`pump`)
    }
}

pub struct View {
    pub shown: Vec<Pick>,
    pub pending: Option<Out>,
    pub ready: bool,
    pub target: Option<Pick>,
    pub target_msg: String,
    pub target_tip: Option<String>,
    pub note: String,
    pub note_tip: String,
    pub phase: String, // the form phase, for the SET line's tooltip
    pub loaded: bool,
    pub analysing: Option<(String, usize, usize)>,
    pub big: bool, // this analysis run began with most of the library left (a first launch or a calculator change)
    pub revision: u64,
    pub hover: bool,
    pub settings: bool,
    pub warmup: bool, // the list's phase: Skip warmup shows only then
    pub key_counts: std::collections::BTreeMap<i64, usize>, // your maps and converts per keymode in this tab
    pub skill_counts: std::collections::BTreeMap<String, usize>, // the same per leading included skill ("" none), Skills tab
    pub nps_pool: std::collections::BTreeMap<i64, Vec<f64>>, // eligible maps' NPS per keymode, sorted: the Variety ↔ NPS slider's map count
    pub played: bool, // the target was finished: Next moves on instead of skipping it
}

pub struct Selected {
    pub path: PathBuf,
    pub rate: f64,
    pub mods: String,
    pub result: Result<Arc<Analysis>, String>,
}

/// A newer selection is being analysed: its own title from the file header, the old analysis cleared so it can't be read as
/// the new map's.
pub struct Pending {
    pub title: String,
    pub artist: String,
    pub version: String,
    pub creator: String,
    pub context: String,
}

#[derive(Default)]
pub struct Open {
    pub menu: bool,
    pub profile: Option<bool>, // first run
    pub profile_text: String,
    pub history: bool,
    pub history_only: bool,
    pub history_text: String,
    pub web: bool,
    pub cleanup: bool,
    pub rename: Option<(usize, String)>, // a playlist being renamed: (index, text)
    pub delete: Option<usize>,           // a playlist whose Delete waits for a second click
    pub drag: Option<(usize, f32)>,      // a tab being dragged: its strip place and where the pointer holds it
    pub share: bool,                     // "Share replays for calibration…" waits for its Yes
}

pub struct App {
    pub s: Settings,
    pub rx: Receiver<Msg>,
    pub mail: Mail,
    pub q: Arc<Queue>,
    pub halt: Arc<AtomicBool>,
    pub play: Arc<Mutex<Option<Value>>>,
    pub busy: Arc<AtomicBool>,
    pub game: Arc<AtomicBool>,
    pub list_open: Arc<AtomicBool>, // the playlist window, read by the worker (main.rs keeps it current)
    pub client_name: Arc<Mutex<String>>,
    pub db: Db,
    pub viewer: Arc<Viewer>,
    pub backdrop: crate::backdrop::Backdrop,
    pub obs: Obs,
    pub shown: Option<Selected>,
    pub pending: Option<Pending>,
    pub generation: u64,
    pub requested: Option<(PathBuf, Option<SystemTime>, f64, String)>,
    pub live: Option<f64>,
    pub card: Option<Box<Card>>,
    pub card_note: Option<String>,
    pub views: HashMap<&'static str, View>,
    pub stats: Option<Box<Current>>,
    pub cleanup: crate::cleanup::CleanupView,
    pub stats_open: bool,
    pub stats_wait: Option<(String, usize, usize)>,
    pub chips_open: HashSet<(i64, String)>,
    pub revision: u64,
    pub selection_id: u64,
    pub units: Shown,
    pub result: Option<(Vec<Line>, String)>,
    pub status_text: String,
    pub delivery: Option<(String, String, Option<f32>, bool)>, // the pick on its way into osu!: identity, text, share, failed
    pub jobs: Vec<BgJob>, // the worker's running jobs, one line and bar each, in `Job` order
    pub blocker: Option<String>,
    pub foot: String,
    pub recs_opened: Option<((f32, f32), Option<(f32, f32)>)>,
    pub open: Open,
    pub save_at: Option<Instant>,
    pub page: Option<std::path::PathBuf>, // where the overlay page went, in the player's own tosu
    pub tracking: Option<bool>, // None: release builds have no pause switch
    pub debug: bool,
    pub web: crate::windows::WebView,
    pub resized: Option<(f32, f32)>,
    pub extra: f32, // height the details rows add to the window now
    pub extra_scale: f32, // the window's scale `extra` was measured at
    pub clipboard: Option<arboard::Clipboard>,
    pub flash: Option<(String, Instant)>, // a short footer note ("Copied") and when it goes
    profile_asked: bool, // the Stats pages are built once in the background for the main window's "you" comparisons
    keys_checked: Option<Instant>,
}

fn view() -> View {
    View { shown: Vec::new(), pending: None, ready: false, target: None, target_msg: String::new(), target_tip: None, note: String::new(), note_tip: String::new(), phase: String::new(), loaded: false, analysing: None, big: false, revision: 0, hover: false, settings: false, warmup: false, played: false, key_counts: Default::default(), skill_counts: Default::default(), nps_pool: Default::default() }
}

/// Only source/debug runs get the pause switch (user 2026-10-01). Release builds have no way back on, so an old pause is
/// closed instead of excluding every later play.
/// The welcome prompt: once, and never on a linked install (Python only asked in the exe, so source runs never set the flag).
fn asks_profile(db: &Db) -> bool {
    ["first_run_asked", "user_id", "website_username"].iter().all(|k| kv_get(db, k).is_none())
}

fn tracking_switch(db: &Db, debug: bool) -> Option<bool> {
    if debug {
        return Some(tracking_enabled(db).unwrap_or(true));
    }
    let _ = set_tracking(db, true, None, None);
    None
}

impl App {
    /// The window's state, with no worker or watcher behind it.
    fn bare(ctx: &egui::Context, s: Settings, db_path: &std::path::Path) -> Result<App, String> {
        let (tx, rx) = channel();
        let mail = Mail { tx, ctx: ctx.clone() };
        let db = connect(db_path).map_err(|e| e.to_string())?;
        let debug = std::env::var(DEBUG_ENV).is_ok_and(|v| v == "1");
        let client = kv_get(&db, "client").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| default_client().to_string());
        let miss_ratio = kv_get(&db, "stable_miss_ratio").and_then(|v| v.as_f64()).unwrap_or(0.88);
        let (q, halt) = (Arc::new(Queue::default()), Arc::new(AtomicBool::new(false)));
        let (busy, game) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let play = Arc::new(Mutex::new(None));
        let tracking = tracking_switch(&db, debug);
        let list_open = Arc::new(AtomicBool::new(s.recs_open));
        let backdrop = crate::backdrop::Backdrop::new(mail.clone());
        let mut app = App {
            s, rx, list_open, mail, q, halt, play, busy, game, client_name: Arc::new(Mutex::new(client.clone())), viewer: Arc::default(), backdrop, db,
            obs: Obs { note: "starting…".into(), ..Obs::default() }, shown: None, pending: None, generation: 0, requested: None, live: None, card: None, card_note: None,
            views: MODES.into_iter().map(|m| (m, view())).collect(), stats: None, cleanup: Default::default(), stats_open: false, stats_wait: None, chips_open: HashSet::new(), revision: 0, selection_id: 0,
            units: Shown { client, miss_ratio }, result: None, status_text: String::new(), delivery: None, jobs: Vec::new(), blocker: None, foot: String::new(), recs_opened: None, open: Open::default(), save_at: None, page: None, tracking, debug,
            web: Default::default(), resized: None, extra: 0., extra_scale: 1., clipboard: arboard::Clipboard::new().ok(), flash: None, profile_asked: false, keys_checked: None,
        };
        app.auto_keys(true);
        if !debug && asks_profile(&app.db) {
            let _ = kv_set(&app.db, "first_run_asked", &json!(true));
            app.open.profile = Some(true);
            app.open.profile_text = kv_get(&app.db, "website_username").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
        }
        Ok(app)
    }

    pub fn new(ctx: &egui::Context) -> Result<App, String> {
        let db_path = rec_dir().join("rec.db");
        let mut app = App::bare(ctx, Settings::load(), &db_path)?;
        app.sync_rec();
        // The worker: the UI thread never waits on it.
        let (mail, q, halt, play, busy, game, open) = (app.mail.clone(), app.q.clone(), app.halt.clone(), app.play.clone(), app.busy.clone(), app.game.clone(), app.list_open.clone());
        let m = mail.clone();
        let hooks = Hooks { emit: Arc::new(move |o| m.send(Msg::Rec(o))), busy: { let b = busy; Arc::new(move || b.load(Ordering::Relaxed)) }, game: { let g = game; Arc::new(move || g.load(Ordering::Relaxed)) }, list_open: Arc::new(move || open.load(Ordering::Relaxed)) };
        let _ = spawn(crate::public::load, q.clone(), hooks, halt.clone(), db_path);
        let (v, m) = (app.viewer.clone(), mail.clone());
        std::thread::Builder::new().name("selected".into()).spawn(move || { let prm = standard_params(); v.run(&prm, |d| m.send(Msg::Analysed(d))); }).map_err(|e| e.to_string())?;
        let (m, stop) = (mail, halt);
        let (tx2, rx2) = channel();
        std::thread::spawn(move || for e in rx2 { m.send(Msg::Watch(e)); });
        let names = app.client_name.clone();
        let tracker = Tracker::new(tx2, q, play);
        std::thread::Builder::new().name("watcher".into()).spawn(move || watcher::run(tracker, stop, move || names.lock().unwrap().clone())).map_err(|e| e.to_string())?;
        Ok(app)
    }

    /// Until the first lazer import lands (or the player picks), recheck what they play.
    fn auto_keys(&mut self, first: bool) {
        if self.s.keys_auto.is_empty() {
            return;
        }
        if !first && self.keys_checked.is_some_and(|t| t.elapsed() < Duration::from_secs(15)) {
            return;
        }
        self.keys_checked = Some(Instant::now());
        let played = played_keys(&self.db, 300, 0.1).unwrap_or_default();
        if played.is_empty() {
            return;
        }
        for m in std::mem::take(&mut self.s.keys_auto) {
            if first {
                self.s.keys.insert(m, played.clone());
            } else {
                self.set_keys(&m, played.clone());
            }
        }
    }

    pub fn request_save(&mut self) {
        self.save_at = Some(Instant::now() + Duration::from_millis(700));
    }

    pub fn sync_rec(&mut self) {
        self.revision += 1;
        // Settings apply at once; this answers "how do I refresh?" (a player, 2026-10-31).
        let mode = self.mode();
        if !self.s.keys[mode].is_empty() {
            self.views.get_mut(mode).expect("a tab").note = "Applied · updating the list…".into();
        }
        for v in self.views.values_mut() {
            v.revision = self.revision;
        }
        let s = &self.s;
        self.q.put(Task::Configure(Box::new(Config {
            mode: s.mode.clone(), keys: s.keys.clone(), action: s.next_action.clone(), revision: self.revision, practice_skills: Some(s.practice.clone()), nps_focus: Some(s.nps_focus),
            acc_targets: s.targets.clone(), rates: s.rates.clone(), web_bias: s.web_bias.clone(), web_weighted: s.web_weighted.clone(), key_weights: s.key_weights.clone(), by_count: s.by_count.clone(), converts: s.converts.clone(), pp_settings: Some(s.pp.clone()), pp_mix: Some(s.mix.clone()), skills_focus: Some(s.skills_focus), skills_mix: Some(s.skills_mix.clone()), skill_weights: Some(s.skill_weights.clone()), skill_tuning: Some(s.skill_tuning()),
        })));
        self.request_save();
    }

    pub fn mode(&self) -> &'static str {
        MODES.into_iter().find(|m| *m == self.s.mode).unwrap_or("pp")
    }

    pub fn set_mode(&mut self, mode: &str) {
        if MODES.contains(&mode) && mode != self.s.mode {
            self.s.mode = mode.to_string();
            self.sync_rec();
        }
    }

    pub fn set_keys(&mut self, mode: &str, keys: Vec<i64>) {
        self.s.keys.insert(mode.to_string(), keys.clone());
        self.s.keys_auto.remove(mode);
        // a skill tree whose keymodes are all off keeps no picks (user 2026-11-28: Invert picked for 5K–10K kept its slider
        // after 5K–10K were taken off); no keymode at all is a pass-through state and keeps them
        if mode == "skills" && !keys.is_empty() {
            for t in 0..2 {
                if !keys.iter().any(|&k| ms_model::skills::tree_index(k) == t) {
                    self.s.practice = ms_model::skills::with_tree(&self.s.practice, t, Vec::new());
                }
            }
        }
        let v = self.views.get_mut(mode).expect("a tab");
        v.shown.clear();
        (v.ready, v.pending) = (false, None);
        if v.target.as_ref().is_some_and(|t| !keys.contains(&t.keys)) {
            v.target = None;
            v.target_msg.clear();
        }
        v.note = if keys.is_empty() { "Select at least one keymode".into() } else { "Refreshing…".into() };
        self.sync_rec();
    }

    pub fn set_skills(&mut self, selected: Vec<String>) {
        let selected = ms_model::skills::normalize(&selected);
        if selected == self.s.practice {
            return;
        }
        self.s.practice = selected;
        self.clear_custom(format!("Finding {} maps at your current level…", ms_model::skills::label(&self.s.practice)));
        self.sync_rec();
    }

    /// The custom playlist slot's list starts over: other skills or another playlist.
    pub fn clear_custom(&mut self, note: String) {
        let v = self.views.get_mut("skills").expect("a tab");
        v.shown.clear();
        (v.ready, v.pending, v.target) = (false, None, None);
        v.target_msg.clear();
        v.note = note;
    }

    pub fn set_stats(&mut self, open: bool) {
        if open != self.stats_open {
            self.stats_open = open;
            // Opens on the selected map's keymode, else the one viewed last.
            if let Some(k) = self.analysis().map(|a| a.keys).filter(|_| open) {
                self.s.stats_keys = Some(k);
                self.request_save();
            }
            self.q.put(Task::Stats(open));
        }
    }

    pub fn next_enabled(&self) -> bool {
        !self.s.keys[self.mode()].is_empty() && self.views[self.mode()].ready
    }

    /// One button for Next and Skip (user 2026-11-02): a pick left unplayed is skipped, kept away about 12 h.
    pub fn next(&mut self) {
        let mode = self.mode();
        let skip = self.views[mode].target.is_some() && !self.views[mode].played;
        self.flush_pool(mode);
        if !self.views[mode].shown.is_empty() {
            self.activate(mode, 0, Some(skip));
        }
    }

    pub fn activate(&mut self, mode: &'static str, index: usize, skip: Option<bool>) {
        let view = &self.views[mode];
        let Some(mut c) = view.shown.get(index).cloned() else { return };
        if view.revision != self.revision || !self.s.keys[mode].contains(&c.keys) || (mode == "skills" && c.practice_skills != self.s.practice) {
            return;
        }
        c.mode = mode.to_string();
        c.selection = if skip.is_none() { "list" } else { "next" }.to_string();
        let selected_at = now();
        let action = if self.live.is_some() { "copy" } else { self.s.next_action.as_str() };
        let auto = ms_data::store::kv_get(&self.db, ms_rec::worker::AUTO_DOWNLOAD).and_then(|v| v.as_bool()).unwrap_or(true);
        let done = perform(&mut c, action, &self.units.client, auto);
        self.selection_id += 1;
        let (sel, rev) = (self.selection_id, self.revision);
        let result = Some(Sent { copy: done.copy.clone(), msg: done.msg.clone(), sent: done.sent, unavailable: done.unavailable });
        // Navigation uses the completed snapshot now; the worker only logs this selection and refreshes the rest.
        self.q.put(match skip {
            None => Task::Open { pick: Box::new(c.clone()), mode: Some(mode.into()), revision: Some(rev), result, selected_at: Some(selected_at), selection_id: sel },
            Some(skip) => Task::Next { skip, mode: Some(mode.into()), revision: Some(rev), candidate: Some(Box::new(c.clone())), result, selected_at: Some(selected_at), selection_id: sel },
        });
        if done.unavailable {
            self.status_text = done.msg;
        } else {
            let msg = format!("{} · set {} manually", done.msg, c.var);
            self.on_rec(Out::Target { mode: mode.to_string(), revision: rev, selection_id: sel, c: Some(Box::new(c.clone())), msg, copy: done.copy });
        }
        let id = c.identity();
        for v in self.views.values_mut() {
            v.shown.retain(|o| o.identity() != id);
            v.ready = !v.shown.is_empty();
        }
    }

    pub fn flush_pool(&mut self, mode: &'static str) {
        let (revision_now, selection) = (self.revision, self.selection_id);
        let view = self.views.get_mut(mode).expect("a tab");
        let Some(Out::Pool { revision, selection_id, phase, shown, note, summary, progress, building, .. }) = view.pending.take() else { return };
        if revision != revision_now || selection_id < selection {
            return;
        }
        view.loaded = !building || !shown.is_empty();
        if !shown.is_empty() {
            self.blocker = None;
        }
        view.warmup = phase == "warmup";
        // the form phase only in the tooltip, not on the playlist (user 2026-11-21)
        let phase = match phase.as_str() { "warmup" => "Warming up", "build" => "Warmed up", "push" => "Strong form", "recover" => "Easing off", "fading" => "Fading", other => other };
        view.note = note;
        view.phase = phase.to_string();
        view.note_tip = [phase, view.note.as_str(), summary.as_str()].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n");
        view.analyse(progress);
        view.ready = !shown.is_empty();
        view.shown = shown;
    }

    fn set_target(&mut self, mode: &str, c: Option<Box<Pick>>, msg: String, copy: Option<String>) {
        let Some(view) = MODES.into_iter().find(|m| *m == mode).and_then(|m| self.views.get_mut(m)) else { return };
        view.target_tip = Some([Some(msg.as_str()), c.as_ref().map(|c| c.why.as_str()), copy.as_deref()].into_iter().flatten().filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n")).filter(|t| !t.is_empty());
        view.target = c.map(|c| *c);
        view.target_msg = msg;
        view.played = false;
        if let (Some(text), Some(clip)) = (copy, self.clipboard.as_mut()) {
            let _ = clip.set_text(text);
        }
        self.overlay_update();
    }

    pub(crate) fn on_rec(&mut self, msg: Out) {
        match msg {
            Out::Progress { mode, progress } => {
                if let Some(v) = MODES.into_iter().find(|m| *m == mode).and_then(|m| self.views.get_mut(m)) {
                    v.analyse(progress);
                }
            }
            Out::Stats(data) => self.stats = Some(data),
            Out::Cleanup(state) => self.cleanup.state = Some(state),
            Out::Delivery { identity, text, progress, failed } => self.delivery = (!text.is_empty()).then_some((identity, text, progress, failed)),
            Out::Status { text, progress, blocking, learning, job } => {
                if blocking {
                    self.blocker = Some(text.clone());
                    // the playlist window carries the reason; the main window only notes it for a while
                    self.flash = Some(("Recommendations unavailable: see the playlist window".into(), Instant::now() + Duration::from_secs(15)));
                }
                let (done, total) = progress.unwrap_or((0, 0));
                if job == Job::Note {
                    // A later import/replay note must not hide why there are no recommendations at all.
                    let joined: Vec<&str> = self.blocker.iter().map(String::as_str).chain([text.as_str()]).filter(|t| !t.is_empty()).collect();
                    self.status_text = if joined.len() == 2 && joined[0] == joined[1] { joined[0].to_string() } else { joined.join("\n") };
                } else {
                    self.jobs.retain(|j| j.job != job);
                    if !text.is_empty() || total > 0 {
                        // a few new maps show in the playlist window only (user 2026-11-13: "annoying if it keeps showing up on main window")
                        let at = self.jobs.partition_point(|j| j.job < job);
                        self.jobs.insert(at, BgJob { job, text: text.clone(), progress: (total > 0).then_some((done, total)), main: learning != Some(false) });
                    }
                }
                if let Some(on) = learning { // Stats has no list to show meanwhile: it keeps its own banner
                    let eta = text.rsplit_once(" · ~").map(|x| format!(" · ~{}", x.1)).unwrap_or_default();
                    self.stats_wait = (on && total > 0).then(|| (format!("Learning your level from your plays · {} / {} charts analysed{eta}: your stats fill in as this runs", ms_rec::engine::commas(done), ms_rec::engine::commas(total)), done, total));
                }
            }
            Out::Pool { mode, revision, selection_id, phase, shown, note, summary, progress, key_counts, skill_counts, nps_pool, building } => {
                if !self.profile_asked {
                    self.profile_asked = true;
                    self.q.put(Task::Profile); // a model is ready: the main window can compare maps with you
                }
                let Some(m) = MODES.into_iter().find(|m| *m == mode) else { return };
                if revision != self.revision || selection_id < self.selection_id {
                    return;
                }
                let view = self.views.get_mut(m).expect("a tab");
                view.key_counts.clone_from(&key_counts);
                view.skill_counts.clone_from(&skill_counts);
                view.nps_pool = nps_pool;
                view.pending = Some(Out::Pool { mode, revision, selection_id, phase, shown, note, summary, progress, key_counts, skill_counts, nps_pool: Default::default(), building });
                if !view.hover || !view.ready {
                    self.flush_pool(m);
                }
            }
            Out::Result(v) => {
                let v: Box<Verdict> = v;
                // The words stay on screen; the hover gives the number behind them.
                let sigma = v.z.map_or(String::new(), |z| format!("\n{z:+.1}σ from the prediction{}", v.expected.map_or(String::new(), |e| format!(" (~{:.2}%)", 100. * e))));
                self.result = Some((fmt::result_lines(&v), format!("{}\n{}{sigma}", v.title, v.text)));
                for m in MODES.into_iter().filter(|m| v.targets.iter().any(|t| t == m)) {
                    self.views.get_mut(m).expect("a tab").played = true;
                }
                if self.s.auto_next && v.targets.contains(&self.s.mode) && self.next_enabled() {
                    self.next();
                }
            }
            Out::History(text) => self.open.history_text = text,
            Out::Card { c, note, path, rate } => {
                if path.is_some() && (path != self.obs.path || rate != self.obs.rate) {
                    return;
                }
                self.card = c;
                self.card_note = note;
                self.overlay_update();
            }
            Out::Copy { text, msg } => {
                if let Some(clip) = self.clipboard.as_mut() {
                    let _ = clip.set_text(text);
                }
                self.status_text = msg;
            }
            Out::Target { mode, revision, selection_id, c, msg, copy } => {
                if revision != self.revision || selection_id < self.selection_id {
                    return;
                }
                self.set_target(&mode, c, msg, copy);
            }
        }
    }

    fn on_obs(&mut self, obs: Obs) {
        if let Some(client) = obs.client.as_ref().filter(|c| matches!(c.as_str(), "lazer" | "stable")) {
            if Some(client) != self.obs.client.as_ref() {
                self.q.put(Task::Client(client.clone())); // the worker ignores the one it already serves
                self.units.client = client.clone();
                self.units.miss_ratio = kv_get(&self.db, "stable_miss_ratio").and_then(|v| v.as_f64()).unwrap_or(self.units.miss_ratio);
                *self.client_name.lock().unwrap() = client.clone();
            }
        }
        if (&obs.path, obs.rate, &obs.mods) != (&self.obs.path, self.obs.rate, &self.obs.mods) {
            self.q.put(Task::Selected { path: obs.path.clone(), rate: obs.rate, mods: obs.mods.clone() });
            self.on_rec(Out::Card { c: None, note: obs.path.as_ref().map(|_| "Updating selected-map prediction…".to_string()), path: None, rate: None });
        }
        self.game.store(obs.source == Some("game") && obs.path.is_some(), Ordering::Relaxed);
        self.obs = obs;
        self.refresh();
    }

    fn on_score(&mut self, score: Value, path: PathBuf, fresh: bool, attempt: Option<Value>) {
        if !score_allowed(&self.db, &score, attempt.as_ref().filter(|_| fresh), true).unwrap_or(true) {
            self.foot = "play excluded: tracking was paused".into();
            return;
        }
        self.q.put(Task::Score { score: score.clone(), path: path.clone(), fresh, play: attempt });
        let mut score = score;
        if let Some(o) = score.as_object_mut() {
            o.remove("mods_list");
        }
        if score_allowed(&self.db, &score, None, false).unwrap_or(false) {
            // feedback.json (7.5 MB on G835LX) is parsed and rewritten whole: off the UI thread, one writer at a time
            self.foot = format!("score saved for calibration: {:.2}% {}", score["accuracy"].as_f64().unwrap_or(0.), score["rank"].as_str().unwrap_or(""));
            static WRITER: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let path = path.to_string_lossy().into_owned();
            std::thread::spawn(move || {
                let _one = WRITER.lock();
                let mut db = feedback::load();
                if feedback::add_score(&mut db, &score, &path) {
                    let _ = feedback::save(&db);
                }
            });
        }
    }

    pub fn tracking_toggled(&mut self, enabled: bool) {
        self.tracking = Some(enabled);
        let start = self.play.lock().unwrap().as_ref().and_then(|p| p["t"].as_f64());
        let _ = set_tracking(&self.db, enabled, None, start);
        self.q.put(Task::Tracking);
        self.status_text = if enabled { "Tracking resumed for the next play" } else { "Tracking paused: controller plays will be excluded" }.into();
    }

    /// → (path, rate, rate known) for what should be on display now.
    pub fn effective(&self) -> (Option<PathBuf>, f64, bool) {
        (self.obs.path.clone(), self.obs.rate.filter(|r| *r != 0.).unwrap_or(1.), self.obs.rate.is_some())
    }

    /// The selection's mods as the analysis takes them (`ms_calc::mods` tag): "" for the chart as written.
    fn mods(&self) -> String {
        self.obs.mods.as_ref().map_or_else(String::new, |m| {
            let p = ms_calc::mods::plan(m);
            match (p.tag(), p.random == Some(None)) {
                (t, true) if t.is_empty() => viewer::RANDOM_ESTIMATE.to_string(),
                (t, true) => format!("{t}+{}", viewer::RANDOM_ESTIMATE),
                (t, false) => t,
            }
        })
    }

    /// Reconcile the display with the effective state and ask for an analysis if needed.
    pub fn refresh(&mut self) {
        let (path, rate, _) = self.effective();
        let mods = self.mods();
        let Some(path) = path else {
            self.generation += 1; // invalidate anything in flight
            self.requested = None;
            self.viewer.request(None);
            (self.shown, self.pending) = (None, None);
            self.update_status();
            return;
        };
        if self.shown.as_ref().is_some_and(|s| (&s.path, s.rate, &s.mods) == (&path, rate, &mods)) {
            // Returning to the already displayed chart must invalidate a newer in-flight selection too. Otherwise its
            // delayed result can replace the chart the user has actually settled on.
            if self.requested.take().is_some() {
                self.generation += 1;
                self.viewer.request(None);
            }
            self.pending = None;
        } else {
            // Repeated observations while this selection is computing must not invalidate its own result or queue it again.
            let stamp = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
            let key = (path.clone(), stamp, rate, mods.clone());
            if self.requested.as_ref() != Some(&key) {
                self.requested = Some(key);
                self.generation += 1;
                self.backdrop.want(&path);
                let request = viewer::Request { generation: self.generation, path: path.clone(), rate, mods };
                match self.viewer.cached(&request) {
                    Some(hit) => {
                        self.viewer.request(None);
                        self.on_analysed(viewer::Done { request, result: Ok(hit) });
                    }
                    None => {
                        self.pending = Some(self.header(&path, rate));
                        self.viewer.request(Some(request));
                    }
                }
            }
        }
        self.update_status();
    }

    fn header(&self, path: &std::path::Path, rate: f64) -> Pending {
        let meta = std::fs::read(path).ok().and_then(|d| ms_data::lazer_index::metadata(&d)).unwrap_or_default();
        let get = |a: &str, b: &str| meta.get(a).or_else(|| meta.get(b)).cloned().unwrap_or_default();
        let keys = get("CircleSize", "CircleSize").split('.').next().unwrap_or("").to_string();
        let mut title = get("Title", "TitleUnicode");
        if title.is_empty() {
            title = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        }
        Pending { title, artist: get("Artist", "ArtistUnicode"), version: get("Version", "Version"), creator: get("Creator", "Creator"), context: format!("{}{rate:.2}×", if keys.is_empty() { String::new() } else { format!("{keys}K  ·  ") }) }
    }

    fn on_analysed(&mut self, d: viewer::Done) {
        if d.request.generation != self.generation {
            return; // includes callbacks queued before a newer selection
        }
        self.requested = None;
        self.pending = None;
        let r = d.request;
        self.shown = Some(Selected { path: r.path, rate: r.rate, mods: r.mods, result: d.result });
        self.update_status();
        self.overlay_update();
    }

    pub fn update_status(&mut self) {
        let o = &self.obs;
        self.foot = if o.source == Some("game") && o.path.is_some() {
            // Working is silent: this line is for what needs a look (user 2026-11-01).
            [o.note.as_str(), if o.rate.is_none() { "showing 1.00×" } else { "" }].iter().filter(|t| !t.is_empty()).copied().collect::<Vec<_>>().join(" · ")
        } else if o.source == Some("log") {
            format!("lazer via log: {}{}", o.note, if o.path.is_some() { " · showing 1.00×" } else { "" })
        } else {
            o.note.clone()
        };
    }

    pub fn analysis(&self) -> Option<&Arc<Analysis>> {
        if self.pending.is_some() { None } else { self.shown.as_ref().and_then(|s| s.result.as_ref().ok()) }
    }

    /// What the main window shows, plus the expected accuracy and the pick, for the overlay page.
    pub fn overlay_update(&mut self) {
        if !self.s.overlay {
            return;
        }
        let mut state = json!({});
        if let Some(a) = self.analysis() {
            let step = (a.timeline.len() / 120).max(1);
            let dan = self.s.display.info.then(|| a.dan()).flatten();
            state = json!({"title": a.title, "artist": a.artist, "version": format!("[{}]  {}", a.version, a.creator), "rating": ms_rec::shown::stars(a.keys, a.overall), "context": fmt::context(a, dan.as_deref(), ""), "nps": a.nps,
                           "ln": (100. * a.ln_notes / a.notes.max(1) as f64).round(), "skills": a.entries.iter().take(self.s.display.skills).map(|e| json!({"name": e.name, "tags": e.tags, "rating": ms_rec::shown::stars(a.keys, e.rating)})).collect::<Vec<_>>(),
                           "timeline": a.timeline.chunks(step).map(|c| c.iter().copied().fold(f64::MIN, f64::max)).collect::<Vec<_>>()});
        }
        if let Some(c) = &self.card {
            state["expected"] = json!(format!("~{:.1}%", 100. * self.units.acc(c.acc_mid)));
            let notes: Vec<String> = c.random.then(|| "≈ with Random".to_string()).into_iter().collect();
            state["form"] = json!(notes.join(" · "));
        }
        if let Some(p) = &self.views[self.mode()].target {
            state["pick"] = json!({"title": p.title, "expected": format!("~{:.1}%", 100. * self.units.acc(fmt::pick_acc(p, &self.obs, self.card.as_deref()))), "set": format!("{:.2}× {}", p.rate, fmt::wanted_mod(p.rate))});
        }
        // Only a tosu the player runs themselves: ManiaScope no longer needs one.
        let Some(dir) = ms_rec::navigation::running_tosu().map(|exe| ms_data::tools::overlay_dir(&exe)) else { return };
        if self.page.as_ref() != Some(&dir) {
            let _ = ms_data::tools::install_overlay(&dir);
            self.page = Some(dir.clone());
        }
        ms_data::tools::write_overlay_state(&dir, &state);
    }

    pub fn toggle_overlay(&mut self, on: bool) {
        self.s.overlay = on;
        self.request_save();
        self.overlay_update();
    }

    /// A PP map picked from the NPS list reads like one in the PP list (user 2026-10-31).
    pub fn card_is_pp(&self) -> bool {
        let pick = self.views[self.mode()].target.as_ref();
        self.mode() == "pp" || matches!((&self.card, pick), (Some(c), Some(p)) if p.purpose == "nps_mix" && same_map(p, None, Some(&c.md5), c.bid))
    }

    /// The messages that arrived, and the timers; true if there were messages.
    pub fn pump(&mut self, ctx: &egui::Context) -> bool {
        let mut got = false;
        while let Ok(m) = self.rx.try_recv() {
            got = true;
            match m {
                Msg::Rec(o) => self.on_rec(o),
                Msg::Analysed(d) => self.on_analysed(d),
                Msg::Raise => ctx.send_viewport_cmd(egui::ViewportCommand::Focus),
                Msg::Web(info) => self.web_show(*info),
                Msg::Backdrop(chart, images) => self.backdrop.arrived(ctx, chart, images),
                Msg::Watch(Event::Obs(o)) => self.on_obs(o),
                Msg::Watch(Event::Status(t)) => self.foot = t,
                Msg::Watch(Event::Score { score, path, fresh, attempt }) => self.on_score(score, path, fresh, attempt),
                Msg::Watch(Event::Progress(live, paused)) => {
                    self.live = live;
                    // a paused game leaves the CPU to background analysis (user 2026-11-13)
                    self.busy.store(live.is_some() && !paused, Ordering::Relaxed);
                }
            }
        }
        self.auto_keys(false);
        if let Some(at) = self.save_at {
            let left = at.saturating_duration_since(Instant::now());
            if left.is_zero() {
                self.save_at = None;
                self.s.save();
            } else {
                ctx.request_repaint_after(left);
            }
        }
        self.web_tick(ctx);
        got
    }

    pub fn shutdown(&mut self) {
        self.s.save();
        self.halt.store(true, Ordering::Relaxed);
        self.viewer.stop();
        self.web_pause();
    }
}

#[cfg(test)]
#[path = "ui_tests.rs"]
mod ui_tests;

/// A web page or folder in the desktop's default app.
pub fn open_external(target: &str) {
    let program = if cfg!(windows) { "explorer" } else { "xdg-open" };
    let _ = ms_data::priority::launch_normal(std::process::Command::new(program).arg(target)).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
}

impl App {
    /// Text to the clipboard, and "Copied" in the main window's footer for 2 s.
    pub fn copy(&mut self, text: String) {
        if let Some(clip) = self.clipboard.as_mut() {
            let _ = clip.set_text(text);
        }
        self.flash = Some(("Copied".to_string(), Instant::now() + Duration::from_secs(2)));
    }

    /// Settings' "Share replays for calibration…": the zip is written beside the app's data off the UI thread, then its
    /// folder opens; the playlist window's status line reports it.
    pub fn share_replays(&mut self) {
        let (mail, db_path) = (self.mail.clone(), rec_dir().join("rec.db"));
        let dir = ms_data::paths::data().join("share");
        let to = dir.join(format!("maniascope-replays-{}.zip", ms_data::store::now() as i64));
        let say = move |text: String| mail.send(Msg::Rec(Out::Status { text, progress: None, blocking: false, learning: None, job: Job::Note }));
        say("Saving your replays for calibration…".into());
        std::thread::spawn(move || {
            let done = std::fs::create_dir_all(&dir).map_err(|e| e.to_string())
                .and_then(|()| ms_data::store::connect(&db_path).map_err(|e| e.to_string()))
                .and_then(|db| ms_data::share::export(&db, &to));
            match done {
                Ok(n) => {
                    say(format!("Saved {n} replays for calibration: {}", to.display()));
                    open_external(&dir.to_string_lossy());
                }
                Err(e) => say(format!("Could not save replays: {e}")),
            }
        });
    }

    /// The keymode's Stats page, once the background profile is in.
    pub fn you(&self, keys: i64) -> Option<&ms_rec::stats::Page> {
        self.stats.as_ref()?.pages.get(&keys)
    }
}

/// A running worker job's line and bar (`Out::Status` with a `Job` other than Note).
pub struct BgJob {
    pub job: Job,
    pub text: String,
    pub progress: Option<(usize, usize)>,
    pub main: bool, // the main window shows it too
}

impl App {
    /// The first counted job: (its line, done, total).
    pub fn bg_progress(&self, main: bool) -> Option<(String, usize, usize)> {
        self.jobs.iter().filter(|j| j.main || !main).find_map(|j| j.progress.map(|(d, t)| (j.text.clone(), d, t)))
    }

    /// The note and every job's line, one per row: what the empty list and a disabled Next say.
    pub fn status_lines(&self) -> String {
        std::iter::once(self.status_text.as_str()).chain(self.jobs.iter().map(|j| j.text.as_str())).filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n")
    }

    /// Every job's line, for the playlist window's status line.
    pub fn job_lines(&self) -> String {
        self.jobs.iter().map(|j| j.text.as_str()).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" · ")
    }
}

/// The tab's "Analysing maps" bar.
impl View {
    fn analyse(&mut self, progress: Option<(usize, usize)>) {
        let next = analysing(progress);
        if self.analysing.is_none() {
            self.big = next.as_ref().is_some_and(|a| a.2 - a.1.min(a.2) >= a.2 / 2);
        }
        self.analysing = next;
    }
}

fn analysing(progress: Option<(usize, usize)>) -> Option<(String, usize, usize)> {
    let (done, total) = progress.unwrap_or((0, 0));
    (total > 0).then(|| (format!("Analysing maps · {} / {}", ms_rec::engine::commas(done), ms_rec::engine::commas(total)), done, total))
}
