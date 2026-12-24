//! The window against scripted worker messages. Nothing here touches the real data, clipboard or game.
use super::*;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use std::sync::atomic::AtomicUsize;

fn app(prefs: Value, ctx: &egui::Context) -> App {
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("ms-ui-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = App::bare(ctx, Settings::from_json(&prefs), &dir.join("rec.db")).unwrap();
    a.clipboard = None;
    a.s.next_action = "copy".to_string(); // never the client
    a.open.profile = None;
    a.tracking = None;
    a
}

fn prefs() -> Value {
    json!({"recommendation_mode": "nps", "pp_keys": [4, 6, 9], "nps_keys": [7], "skills_keys": [4, 7], "practice_skills": ["ln", "sv"], "next_action": "copy"})
}

fn harness(a: App) -> Harness<'static, App> {
    Harness::builder().with_size(egui::vec2(520., 760.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a)
}

fn pick(sha: char) -> Pick {
    Pick { sha: Some(sha.to_string().repeat(64)), md5: Some(sha.to_string().repeat(32)), title: format!("Cosmo: Cyber Shaman {sha}"), artist: Some("Cosmo".into()), song: Some("Cyber Shaman".into()),
           version: Some("Local difficulty".into()), keys: 7, rate: 0.87, var: "HT 0.87×".into(), purpose: "nps".into(), ..Pick::default() }
}

fn pool(a: &App, mode: &str, revision: u64, shown: Vec<Pick>) -> Out {
    Out::Pool { mode: mode.into(), revision, selection_id: a.selection_id, phase: "warmup".into(), shown, note: "Synthetic UI check · target ~94%".into(), summary: "No actual prediction".into(), progress: None, key_counts: Default::default(), skill_counts: Default::default(), nps_pool: Default::default(), building: false }
}

fn tasks(a: &App) -> Vec<Task> {
    std::iter::from_fn(|| a.q.get(Duration::ZERO)).collect()
}

fn nexts(t: &[Task]) -> usize {
    t.iter().filter(|x| matches!(x, Task::Next { .. })).count()
}

#[test]
fn the_expected_accuracy_waits_for_enough_of_the_players_own_plays() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.pending = Some(crate::app::Pending { title: "Map".into(), artist: String::new(), version: String::new(), creator: String::new(), context: String::new() });
    a.card_note = Some("Waiting for osu! to report the playback rate and mods".into());
    let mut h = Harness::builder().with_size(egui::vec2(430., 240.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
    h.step();
    h.get_by_label_contains("Waiting for osu!");
    h.state_mut().card = Some(Box::new(ms_rec::engine::Card { acc_mid: 0.962, sure: false, ..Default::default() }));
    h.step();
    assert!(h.query_by_label_contains("Expected").is_none() && h.query_by_label_contains("Waiting").is_none());
    h.state_mut().card.as_mut().unwrap().sure = true;
    h.step();
    h.get_by_label_contains("Expected ~96.2%");
    assert!(h.query_by_label_contains("pp").is_none(), "no stars, no pp");
    h.state_mut().card.as_mut().unwrap().pp_expected = Some(312.4); // unranked maps too (a player 2026-11-08: a pp counter)
    h.step();
    h.get_by_label_contains("~312pp");
    h.state_mut().s.display.prediction = false;
    h.step();
    assert!(h.query_by_label_contains("Expected").is_none(), "its switch hides it");
}

#[test]
fn each_main_window_row_has_its_switch() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.pending = Some(crate::app::Pending { title: "Gems Pack".into(), artist: "gems".into(), version: "Kamaboko".into(), creator: "gemboyong".into(), context: "4K · 1.00×".into() });
    a.foot = "Importing scores".into();
    let mut h = Harness::builder().with_size(egui::vec2(430., 240.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
    h.step();
    let rows = ["Gems Pack", "Kamaboko", "4K · 1.00×", "Importing scores"];
    for r in rows {
        h.get_by_label_contains(r);
    }
    let d = &mut h.state_mut().s.display;
    (d.title, d.version, d.info, d.status) = (false, false, false, false);
    h.step();
    for r in rows {
        assert!(h.query_by_label_contains(r).is_none(), "{r} still shown");
    }
}

#[test]
fn each_skill_is_smaller_than_the_one_before() {
    let s = crate::mainview::skill_sizes(&[7.6, 7.5, 7.5, 2.]);
    assert_eq!(s[0], 1.);
    assert!(s.windows(2).all(|w| w[1] < w[0] || w[1] == 0.), "{s:?}");
    assert_eq!(s[3], 0.);
}

#[test]
fn the_main_window_saves_its_size_without_a_window_position() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.s.win = (400., 200.);
    let mut h = Harness::builder().with_size(egui::vec2(430., 240.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| {
        a.main_ui(ui);
        a.track_window(&ui.ctx().clone());
    }, a);
    h.step();
    assert_eq!(h.state().s.win, (430., 240.), "the harness has no inner_rect, like Wayland");
    h.get_by_label_contains("Details").click();
    h.step();
    assert!(h.state().s.details && h.state().s.win == (430., 240.));
}

#[test]
fn an_empty_pick_hints_at_next_and_a_pp_pick_keeps_its_gain() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let mut p = pick('a');
    (p.purpose, p.gain, p.p_up) = ("nps_mix".into(), Some(3.2), Some(0.4));
    let list = pool(&a, "nps", a.revision, vec![p]);
    a.on_rec(list);
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("Press Next");
    h.state_mut().next();
    h.step();
    assert!(h.query_by_label_contains("Press Next").is_none());
    h.get_by_label("PP +3.2pp · 40%");
}

fn next_skips(t: &[Task]) -> Vec<bool> {
    t.iter().filter_map(|x| if let Task::Next { skip, .. } = x { Some(*skip) } else { None }).collect()
}

#[test]
fn next_skips_an_unplayed_pick_and_moves_on_from_a_played_one() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    tasks(&a);
    let list = pool(&a, "nps", a.revision, vec![pick('a'), pick('b'), pick('c')]);
    a.on_rec(list);
    a.next();
    a.next();
    assert_eq!(next_skips(&tasks(&a)), [false, true], "no pick yet, then pick a left unplayed");
    a.on_rec(Out::Result(verdict(&["nps"])));
    a.next();
    assert_eq!(next_skips(&tasks(&a)), [false], "pick b was played");
}

#[test]
fn skip_warmup_shows_only_while_the_tab_warms_up() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let list = pool(&a, "nps", a.revision, vec![pick('a')]);
    a.on_rec(list);
    let mut h = harness(a);
    h.step();
    h.get_by_label("Skip warmup").click();
    h.step();
    assert!(tasks(h.state()).iter().any(|t| matches!(t, Task::SkipWarmup)));
    let Out::Pool { mode, revision, selection_id, shown, note, summary, progress, key_counts, skill_counts, nps_pool, building, .. } = pool(h.state(), "nps", h.state().revision, vec![pick('a')]) else { unreachable!() };
    h.state_mut().on_rec(Out::Pool { mode, revision, selection_id, phase: "build".into(), shown, note, summary, progress, key_counts, skill_counts, nps_pool, building });
    h.step();
    assert!(h.query_by_label("Skip warmup").is_none());
}

#[test]
fn the_playlist_no_longer_repeats_the_selected_map() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.card = Some(Box::new(ms_rec::engine::Card { acc_mid: 0.962, sure: true, ..Default::default() }));
    let mut h = harness(a);
    h.step();
    assert!(h.query_by_label_contains("SELECTED").is_none() && h.query_by_label_contains("Expected").is_none());
}

#[test]
fn a_row_keeps_its_hover_over_the_text_inside_it() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let revision = a.revision;
    let out = pool(&a, "nps", revision, vec![pick('a')]);
    a.on_rec(out);
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("Local difficulty").hover();
    h.step();
    h.step();
    assert_eq!(h.output().platform_output.cursor_icon, egui::CursorIcon::PointingHand);
}

#[test]
fn a_tab_without_its_first_list_says_it_is_loading_not_that_nothing_fits() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.s.mode = "pp".into();
    let revision = a.revision;
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("Loading PP suggestions");
    // another playlist picked: the worker's pool is rebuilt, and its empty list in the meantime says so (user 2026-12-06)
    let mut p = pool(h.state(), "pp", revision, Vec::new());
    if let Out::Pool { building, .. } = &mut p {
        *building = true;
    }
    h.state_mut().on_rec(p);
    h.step();
    h.get_by_label_contains("Loading PP suggestions");
    let p = pool(h.state(), "pp", revision, Vec::new());
    h.state_mut().on_rec(p);
    h.step();
    h.get_by_label_contains("Nothing to suggest yet.");
}

#[test]
fn a_stale_list_is_ignored_and_the_current_one_enables_next() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let revision = a.revision;
    let stale = pool(&a, "nps", revision - 1, vec![pick('a')]);
    a.on_rec(stale);
    assert!(!a.next_enabled());
    let fresh = pool(&a, "nps", revision, vec![pick('a')]);
    a.on_rec(fresh);
    assert!(a.next_enabled());
    let mut h = harness(a);
    h.step();
    h.get_by_label("Next");
}

#[test]
fn one_status_line_and_bar_the_workers_progress_first_else_this_tabs_analysis() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let revision = a.revision;
    a.on_rec(Out::Status { text: "Analysing 11 new or updated maps in the background · 0 done".into(), progress: Some((30, 120)), blocking: false, learning: Some(true), job: ms_rec::worker::Job::Fill });
    let mut p = pool(&a, "nps", revision, vec![pick('a')]);
    if let Out::Pool { progress, .. } = &mut p {
        *progress = Some((5, 50));
    }
    a.on_rec(p);
    assert_eq!(a.bg_progress(false).map(|p| (p.1, p.2)), Some((30, 120)));
    assert!(a.stats_wait.as_ref().is_some_and(|w| w.0.contains("30 / 120")));
    a.on_rec(Out::Status { text: String::new(), progress: None, blocking: false, learning: Some(false), job: ms_rec::worker::Job::Fill });
    assert!(a.stats_wait.is_none() && a.bg_progress(false).is_none());
    assert!(a.views["nps"].analysing.as_ref().is_some_and(|x| x.0.contains("5 / 50")));
    let done = pool(&a, "nps", revision, vec![pick('a')]);
    a.on_rec(done);
    assert!(a.views["nps"].analysing.is_none());
}

#[test]
fn missing_population_data_is_explained_in_the_playlist_and_only_noted_in_the_main_window() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.on_rec(Out::Status { text: "Recommendations unavailable: could not download the population data".into(), progress: None, blocking: true, learning: None, job: ms_rec::worker::Job::Note });
    a.on_rec(Out::Card { c: None, note: None, path: None, rate: None });
    assert!(a.status_text.contains("could not download"), "the playlist status line carries the reason");
    assert!(a.flash.as_ref().is_some_and(|f| f.0.contains("playlist window") && f.1 > Instant::now()), "the main window notes it for a while");
    assert!(a.card_note.is_none(), "no prediction line stuck on the error");
}

#[test]
fn the_main_window_shows_the_analysis_bar_in_its_status_row_until_the_library_is_done() {
    // user 2026-11-13: the bar and its count belong in the empty status row at the bottom, never over the card's graph
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    let analysis = crate::viewer::Analysis {
        path: "x.osu".into(), rate: 1., mods: String::new(), keys: 7, title: "Black Lotus".into(), artist: "wa.".into(), version: "Another".into(), creator: "Blocko".into(),
        overall: 7.05, press: 7.05, notes: 2400, ln_notes: 0., nps: Some(28.1), span: Some((0., 105_000.)), timeline: (0..60).map(|i| 4. + (i as f64 / 6.).sin()).collect(),
        entries: Vec::new(), tags: Vec::new(), also: Vec::new(), bars: Vec::new(), peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: None, dan_course: false, course: None,
    };
    a.shown = Some(crate::app::Selected { path: "x.osu".into(), rate: 1., mods: String::new(), result: Ok(std::sync::Arc::new(analysis)) });
    a.on_rec(Out::Status { text: "Analysing maps · 104,075 / 104,226".into(), progress: Some((104_075, 104_226)), blocking: false, learning: None, job: ms_rec::worker::Job::CarryRest });
    let (w, ht) = (430., 250.);
    let mut h = Harness::builder().with_size(egui::vec2(w, ht)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
    h.step();
    if let Ok(path) = std::env::var("MS_SHOT") {
        h.render().expect("render").save(path).expect("save");
    }
    let r = h.get_by_label_contains("Analysing maps").rect();
    // the status row: 22 px reserved under the graph, the 8 px window margin, the 3 px bar under the text (Nunito's line is 1 px taller)
    assert!(r.top() >= ht - 22. - 8. - 6. && r.bottom() <= ht - 8., "in the status row: {r:?}");
    h.state_mut().on_rec(Out::Status { text: String::new(), progress: None, blocking: false, learning: None, job: ms_rec::worker::Job::CarryRest });
    h.step();
    assert!(h.query_by_label_contains("Analysing").is_none(), "gone once done");
    // a few new maps later: the playlist window's bar only (user 2026-11-13: "annoying if it keeps showing up")
    h.state_mut().on_rec(Out::Status { text: "Analysing 3 new or updated maps in the background · 1 done".into(), progress: Some((1, 3)), blocking: false, learning: Some(false), job: ms_rec::worker::Job::Fill });
    h.step();
    assert!(h.query_by_label_contains("Analysing 3 new").is_none(), "not in the main window");
    // jobs side by side keep their own bars: the library's re-rating stays on the main window while the background analysis and
    // plain notes update (user 2026-12-06: it flashed on and off on the first start after an update)
    h.state_mut().on_rec(Out::Status { text: "Updating the rest of your library in the background · 10 / 900 charts".into(), progress: Some((10, 900)), blocking: false, learning: None, job: ms_rec::worker::Job::CarryRest });
    h.state_mut().on_rec(Out::Status { text: "Analysing 3 new or updated maps in the background · 2 done".into(), progress: Some((2, 3)), blocking: false, learning: Some(false), job: ms_rec::worker::Job::Fill });
    h.state_mut().on_rec(Out::Status { text: "Up to date with osu!lazer".into(), progress: None, blocking: false, learning: None, job: ms_rec::worker::Job::Note });
    h.step();
    h.get_by_label_contains("Updating the rest of your library");
}

#[test]
fn the_difficulty_row_stays_one_row_and_runs_under_the_mod_pill() {
    // user 2026-11-22: "[Xceon feat. Mayumi Morinaga - Tsumi to Batsu]  Trixta" put the mapper on a row of its own although the
    // row had room under the rate pill; one that does not fit ends in …
    let card = |version: &str, width: f32| {
        let ctx = egui::Context::default();
        let mut a = app(prefs(), &ctx);
        let analysis = crate::viewer::Analysis {
            path: "x.osu".into(), rate: 1.01, mods: String::new(), keys: 4, title: "4k Speed Training Pack Vol.6".into(), artist: "Various Artists".into(), version: version.into(), creator: "Trixta".into(),
            overall: 7.05, press: 7.05, notes: 2400, ln_notes: 0., nps: Some(28.1), span: Some((0., 105_000.)), timeline: (0..60).map(|i| 4. + (i as f64 / 6.).sin()).collect(),
            entries: Vec::new(), tags: Vec::new(), also: Vec::new(), bars: Vec::new(), peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: None, dan_course: false, course: None,
        };
        a.shown = Some(crate::app::Selected { path: "x.osu".into(), rate: 1.01, mods: String::new(), result: Ok(std::sync::Arc::new(analysis)) });
        a.obs.mods = Some(vec![serde_json::json!({"acronym": "DT", "settings": {"speed_change": 1.01}})]);
        let mut h = Harness::builder().with_size(egui::vec2(width, 250.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
        h.step();
        let row = h.get_by_label_contains("Trixta").rect();
        (row, h.get_by_label_contains("4K").rect().top())
    };
    let (short, below_short) = card("Easy", 500.);
    let (long, below_long) = card("Xceon feat. Mayumi Morinaga - Tsumi to Batsu", 500.);
    assert_eq!((long.height(), below_long), (short.height(), below_short), "one row, the line under it where it was");
    let (cut, below_cut) = card("Xceon feat. Mayumi Morinaga - Tsumi to Batsu and a good deal more than the card is wide", 500.);
    assert_eq!((cut.height(), below_cut), (short.height(), below_short), "too long: still one row");
    assert!(cut.right() <= 500. && cut.right() > 500. - 30., "cut at the card's edge, under the pill: {cut:?}");
}

#[test]
fn next_uses_the_finished_list_and_a_hover_only_defers_painting() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    tasks(&a);
    let revision = a.revision;
    let first = pool(&a, "nps", revision, vec![pick('a')]);
    a.on_rec(first);
    a.next(); // a fake worker never drains its queue: Next still navigates
    assert_eq!(nexts(&tasks(&a)), 1);
    assert_eq!(a.views["nps"].target.as_ref().map(|t| t.sha.clone()), Some(pick('a').sha));
    assert!(!a.next_enabled(), "the pick left the list");
    a.next();
    assert_eq!(nexts(&tasks(&a)), 0, "a second press with nothing left is no task");
    // A completed refresh wins even when hover deferred painting it.
    a.views.get_mut("nps").unwrap().hover = true;
    let mut b = pick('b');
    b.pred.acc_mid = 0.951;
    let fresh = pool(&a, "nps", revision, vec![b, pick('c')]);
    a.on_rec(fresh);
    a.next();
    assert_eq!(a.views["nps"].target.as_ref().map(|t| t.pred.acc_mid), Some(0.951));
    assert!(a.next_enabled());
    // A stale target can't move the selection.
    let stale = Out::Target { mode: "nps".into(), revision: revision - 1, selection_id: a.selection_id, c: Some(Box::new(pick('z'))), msg: "stale".into(), copy: Some("STALE".into()) };
    a.on_rec(stale);
    assert_eq!(a.views["nps"].target.as_ref().map(|t| t.sha.clone()), Some(pick('b').sha));
}

fn verdict(targets: &[&str]) -> Box<Verdict> {
    Box::new(Verdict { title: "t".into(), text: "x".into(), acc: 0.95, expected: None, z: None, rate: None, when: None, news: Vec::new(), targets: targets.iter().map(|m| m.to_string()).collect() })
}

#[test]
fn a_finished_play_moves_on_only_in_its_own_tab() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.s.auto_next = true;
    a.sync_rec();
    let list = pool(&a, "nps", a.revision, vec![pick('b'), pick('c')]);
    a.on_rec(list);
    a.on_rec(Out::Result(verdict(&["pp"])));
    assert!(a.views["nps"].target.is_none());
    a.on_rec(Out::Result(verdict(&["nps"])));
    assert_eq!(a.views["nps"].target.as_ref().map(|t| t.sha.clone()), Some(pick('b').sha));
}

#[test]
fn keymodes_are_per_tab_and_none_disables_next() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let list = pool(&a, "nps", a.revision, vec![pick('a')]);
    a.on_rec(list);
    a.set_keys("pp", vec![4, 5, 6, 8, 9]);
    assert_eq!(a.s.keys["nps"], [7]);
    a.set_keys("nps", Vec::new());
    assert!(!a.next_enabled());
    assert_eq!(a.views["nps"].note, "Select at least one keymode");
    a.set_keys("nps", vec![7]);
    assert_eq!(a.s.keys["pp"], [4, 5, 6, 8, 9]);
    assert!(!a.s.keys_auto.contains("nps"));
}

#[test]
fn a_row_from_an_older_skill_filter_opens_nothing_and_stale_lists_stay_out() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.set_mode("skills");
    a.sync_rec();
    let old = Pick { practice_skills: a.s.practice.clone(), purpose: "skills".into(), ..pick('a') };
    let list = pool(&a, "skills", a.revision, vec![old]);
    a.on_rec(list);
    assert!(a.next_enabled());
    a.set_skills(vec!["sv".to_string()]);
    tasks(&a);
    a.activate("skills", 0, None);
    assert!(a.views["skills"].shown.is_empty() && tasks(&a).is_empty());
    let stale = pool(&a, "skills", a.revision - 1, vec![pick('a')]);
    a.on_rec(stale);
    assert!(a.views["skills"].shown.is_empty());
    a.set_skills(Vec::new());
    assert!(a.s.practice.is_empty());
}

#[test]
fn stats_is_not_a_fourth_mode() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.set_mode("skills");
    tasks(&a);
    a.set_stats(true);
    assert!(matches!(tasks(&a).last(), Some(Task::Stats(true))));
    assert_eq!(a.mode(), "skills");
}

#[test]
fn the_convert_row_needs_a_selected_map() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.open.menu = true;
    let mut h = Harness::builder().with_size(egui::vec2(400., 620.)).allow_missing_glyphs().build_ui_state(|ui, a: &mut App| a.menu_ui(ui), a);
    h.step();
    h.get_by_label("10K").click();
    h.run();
    assert!(h.state().open.menu, "a press with no map does nothing");
    for gone in ["Next playlist", "Rate", "New session", "Follow osu!'s rate (Auto)"] {
        assert!(h.query_by_label(gone).is_none(), "{gone}");
    }
    h.get_by_label("Keys, dan, rate, length, LN %");
}

#[test]
fn one_checked_skill_gets_its_slider_and_any_clears_it() {
    let ctx = egui::Context::default();
    let mut a = app(json!({"recommendation_mode": "skills", "skills_keys": [7], "practice_skills": ["chordjack", "!sv"]}), &ctx);
    a.views.get_mut("skills").unwrap().settings = true;
    let mut h = harness(a);
    h.step();
    assert_eq!(h.get_all_by_label("✓ Chordjack").count(), 3, "the chip, and its slider row with the slider");
    assert_eq!(h.get_all_by_label("Other maps").count(), 2, "the row and its slider");
    assert_eq!(h.get_all_by_label("✕ SV").count(), 3, "the chip, and its slider row with the slider");
    h.get_by_label("Any").click();
    h.run();
    assert!(h.state().s.practice.is_empty());
    assert!(h.query_by_label("Other maps").is_none());
}

#[test]
fn the_focus_slider_names_the_side_it_leans_to() {
    use crate::playlist::focus_label;
    assert_eq!([focus_label(0.), focus_label(0.25), focus_label(0.5), focus_label(0.75)], ["100% variety", "75% variety", "Even mix", "75% NPS"]);
}

#[test]
fn a_linked_install_is_not_asked_for_its_profile() {
    let dir = std::env::temp_dir().join(format!("ms-profile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let db = ms_data::store::connect(&dir.join("rec.db")).unwrap();
    assert!(super::asks_profile(&db));
    ms_data::store::kv_set(&db, "user_id", &serde_json::json!(1)).unwrap();
    assert!(!super::asks_profile(&db));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn gear_flips_the_tab_to_its_settings_and_another_tab_shows_its_list() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.views.get_mut("nps").unwrap().settings = true;
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("Mix in likely PP gains");
    assert_eq!(h.get_by_label("⚙").rect().height(), h.get_by_label("Stats").rect().height(), "the cog never makes the tabs taller");
    h.state_mut().set_mode("pp");
    h.step();
    assert!(h.query_by_label_contains("Mix in likely PP gains").is_none());
}

#[test]
fn chip_rows_wrap_inside_the_width() {
    let rows = crate::playlist::wrap_rows(&[40., 50., 60., 200.], 100., 4.);
    assert_eq!(rows, [vec![0, 1], vec![2], vec![3]]);
}

#[test]
fn every_skill_chip_stays_inside_the_settings_page() {
    for width in [430., 320., 900.] {
        let ctx = egui::Context::default();
        let mut a = app(json!({"recommendation_mode": "skills", "skills_keys": [7]}), &ctx);
        a.views.get_mut("skills").unwrap().settings = true;
        let mut h = Harness::builder().with_size(egui::vec2(width, 760.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a);
        h.run(); // the second frame cuts rows from the drawn widths
        h.get_by_label("Any");
        for chip in ["Stream", "Chordstream", "Trills", "Chordjack", "Jacks", "LN", "Technical", "Stamina", "SV", "Vibro", "Mash", "Inverse mod"] {
            let right = h.get_by_label(chip).rect().right() as f32;
            assert!(right <= width, "{chip} ends at {right} of {width}");
        }
        if width > 800. {
            assert!((h.get_by_label("Vibro").rect().top() - h.get_by_label("Any").rect().top()).abs() < 6., "the first row fills a wide window");
        }
        if let Ok(path) = std::env::var("MS_SHOT") { h.render().expect("render").save(format!("{path}-{width}.png")).expect("save"); }
    }
}

#[test]
fn clicking_the_open_tab_closes_its_settings_like_the_cog() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.views.get_mut("nps").unwrap().settings = true;
    let mut h = harness(a);
    h.step();
    h.get_by_label("NPS").click();
    h.run_steps(4);
    assert!(!h.state().views["nps"].settings);
    assert!(h.query_by_label_contains("Mix in likely PP gains").is_none());
}

#[test]
fn a_pp_map_in_the_nps_list_keeps_its_pp_details_on_the_row() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let row = Pick { purpose: "nps_mix".into(), gain: Some(3.1), p_up: Some(0.45), best: Some(400.), ranked: true, ..pick('a') };
    let list = pool(&a, "nps", a.revision, vec![row]);
    a.on_rec(list);
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("+3.1pp");
    assert!(h.get_all_by_label_contains("best 400pp").count() >= 1);
}

#[test]
fn unchosen_keymodes_follow_what_the_player_plays() {
    let ctx = egui::Context::default();
    let mut a = app(json!({"recommendation_mode": "nps", "skills_keys": [7]}), &ctx);
    assert_eq!(a.s.keys["nps"], [7]);
    assert!(a.s.keys_auto.contains("nps"));
    for i in 0..30 {
        let keys = if i < 24 { 4 } else if i < 28 { 7 } else { 10 }; // 80 % 4K, 13 % 7K, 7 % 10K
        a.db.execute("INSERT INTO installed(sha256,keys) VALUES(?,?)", rusqlite::params![format!("s{i}"), keys]).unwrap();
        a.db.execute("INSERT INTO scores(key,src,sha256,played) VALUES(?,?,?,?)", rusqlite::params![format!("k{i}"), "realm", format!("s{i}"), format!("2026-09-{:02}", i + 1)]).unwrap();
    }
    a.keys_checked = None;
    a.auto_keys(false);
    assert!(a.s.keys["nps"] == [4, 7] && a.s.keys["skills"] == [7] && a.s.keys_auto.is_empty());
    let saved = a.s.to_json();
    assert_eq!(saved["nps_keys"], json!([4, 7]));
}

fn osu_file(dir: &std::path::Path, name: &str) -> PathBuf {
    let mut text = "osu file format v14\n\n[General]\nMode: 3\n\n[Metadata]\nTitle:t\nVersion:v\n\n[Difficulty]\nCircleSize:7\n\n[TimingPoints]\n0,500,4,1,0,100,1,0\n\n[HitObjects]\n".to_string();
    for i in 0..200 {
        text.push_str(&format!("{},192,{},1,0,0:0:0:0:\n", (i % 7) * 73 + 36, 1000 + i * 60));
    }
    std::fs::create_dir_all(dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

fn observed(path: &std::path::Path, rate: f64) -> Obs {
    Obs { source: Some("game"), path: Some(path.to_path_buf()), rate: Some(rate), ..Obs::default() }
}

#[test]
fn identical_observations_do_not_invalidate_their_pending_analysis() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    let dir = std::env::temp_dir().join(format!("ms-ui-obs-{}", std::process::id()));
    let file = osu_file(&dir, "a.osu");
    a.obs = observed(&file, 1.);
    a.refresh();
    let first = a.generation;
    for _ in 0..10 {
        a.refresh();
    }
    assert_eq!(a.generation, first);
    a.obs = observed(&file, 0.98);
    a.refresh();
    assert_eq!(a.generation, first + 1);
    assert!(a.pending.is_some(), "the header shows the new map until its analysis lands");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_late_result_for_another_chart_cannot_replace_the_settled_one() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    let dir = std::env::temp_dir().join(format!("ms-ui-late-{}", std::process::id()));
    let (first, second) = (osu_file(&dir, "a.osu"), osu_file(&dir, "b.osu"));
    a.obs = observed(&first, 1.);
    a.refresh();
    let done = |generation, path: &PathBuf| {
        let result = viewer::analyse(path, 1., "", &shared_params()).map(Arc::new);
        viewer::Done { request: viewer::Request { generation, path: path.clone(), rate: 1., mods: String::new() }, result }
    };
    a.on_analysed(done(a.generation, &first));
    assert!(a.shown.is_some() && a.pending.is_none());
    a.obs = observed(&second, 1.);
    a.refresh();
    let old = a.generation;
    a.obs = observed(&first, 1.);
    a.refresh();
    assert!(a.generation > old && a.requested.is_none() && a.pending.is_none());
    a.on_analysed(done(old, &second));
    assert_eq!(a.shown.as_ref().map(|s| s.path.clone()), Some(first));
    let _ = std::fs::remove_dir_all(dir);
}

/// Windows has no system fallback here, so a glyph the embedded fonts lack draws as a box (`☰`, user 2026-11-01).
#[test]
fn every_character_in_the_window_is_in_the_embedded_fonts() {
    let ctx = egui::Context::default();
    crate::theme::apply(&ctx);
    ctx.run_ui(Default::default(), |_| {}).textures_delta.clear();
    let sources = [include_str!("mainview.rs"), include_str!("playlist.rs"), include_str!("windows.rs"), include_str!("fmt.rs"), include_str!("app.rs"), include_str!("statsview.rs")];
    let font = egui::FontId::proportional(crate::theme::body());
    let missing: std::collections::BTreeSet<char> = sources.iter().flat_map(|s| s.chars()).filter(|c| !c.is_ascii()).filter(|&c| !ctx.fonts_mut(|f| f.has_glyph(&font, c))).collect();
    assert!(missing.is_empty(), "{missing:?}");
}

#[test]
fn clicking_the_title_copies_its_search_text_and_says_so() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    let dir = std::env::temp_dir().join(format!("ms-ui-title-{}", std::process::id()));
    let file = osu_file(&dir, "a.osu");
    a.obs = observed(&file, 1.);
    a.refresh();
    let result = viewer::analyse(&file, 1., "", &shared_params()).map(Arc::new);
    let generation = a.generation;
    a.on_analysed(viewer::Done { request: viewer::Request { generation, path: file, rate: 1., mods: String::new() }, result });
    let mut h = Harness::builder().with_size(egui::vec2(430., 300.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
    h.step();
    assert!(h.query_by_label_contains("Copied").is_none());
    h.get_by_label_contains("[v]").click();
    h.run();
    h.get_by_label_contains("Copied");
    assert_eq!(crate::mainview::search_text(h.state().analysis().unwrap()), " - t [v]");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn ctrl_click_copies_a_row_without_picking_or_skipping() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let list = pool(&a, "nps", a.revision, vec![pick('a'), Pick { version: Some("Second".into()), ..pick('b') }]);
    a.on_rec(list);
    tasks(&a);
    let mut h = harness(a);
    h.step();
    h.get_by_label_contains("Second").click_modifiers(egui::Modifiers::COMMAND);
    h.run();
    let t = tasks(h.state());
    assert!(!t.iter().any(|x| matches!(x, Task::Next { .. } | Task::Open { .. })), "no pick");
    assert!(h.state().flash.is_some(), "copied");
    h.get_by_label_contains("Second").click();
    h.run();
    assert!(tasks(h.state()).iter().any(|x| matches!(x, Task::Open { .. } | Task::Next { .. })), "a plain click still picks");
}

#[test]
fn right_click_next_skips_the_current_pick_for_12_hours() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let list = pool(&a, "nps", a.revision, vec![pick('a'), pick('b')]);
    a.on_rec(list);
    a.views.get_mut("nps").unwrap().target = Some(pick('c'));
    tasks(&a);
    let mut h = harness(a);
    h.step();
    h.get_by_label("Next").click_secondary();
    h.run();
    h.get_by_label("Skip for 12 h").click();
    h.run();
    let t = tasks(h.state());
    assert!(t.iter().any(|x| matches!(x, Task::Snooze { pick, mode } if mode == "nps" && pick.sha == pick_sha('c'))), "a snooze of the current pick");
    assert_eq!(nexts(&t), 0);
}

fn pick_sha(sha: char) -> Option<String> {
    pick(sha).sha
}

#[test]
fn stats_open_on_the_selected_maps_keymode_and_remember_the_last_one() {
    let ctx = egui::Context::default();
    let mut a = app(json!({"stats_keys": 4, "stats_expanded": ["7:ln"]}), &ctx);
    assert_eq!(a.s.stats_keys, Some(4));
    a.set_stats(true);
    a.set_stats(false);
    assert_eq!(a.s.stats_keys, Some(4), "no map selected: the last one viewed");
    let dir = std::env::temp_dir().join(format!("ms-ui-stats-{}", std::process::id()));
    let file = osu_file(&dir, "a.osu");
    a.obs = observed(&file, 1.);
    a.refresh();
    let result = viewer::analyse(&file, 1., "", &shared_params()).map(Arc::new);
    let generation = a.generation;
    a.on_analysed(viewer::Done { request: viewer::Request { generation, path: file, rate: 1., mods: String::new() }, result });
    a.set_stats(true);
    assert_eq!(a.s.stats_keys, Some(7));
    let back = Settings::from_json(&a.s.to_json());
    assert_eq!((back.stats_keys, back.expanded.iter().cloned().collect::<Vec<_>>()), (Some(7), vec![(7, "ln".to_string())]));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn rows_carry_website_and_convert_badges() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let convert = |c, web| Pick { convert_of: Some("src".into()), source_keys: 4, source_web: web, ..pick(c) };
    let list = pool(&a, "nps", a.revision, vec![Pick { installed: true, ..pick('a') }, pick('b'), convert('c', false), convert('d', true)]);
    a.on_rec(list);
    let mut h = harness(a);
    h.step();
    assert_eq!(h.query_all_by_label("WEB").count(), 2, "the website map and the website convert");
    assert_eq!(h.query_all_by_label("4K→7K").count(), 2);
    // On the right, so the rate and title start where an unmarked row's do (user 2026-11-03).
    for b in h.query_all_by_label("WEB").chain(h.query_all_by_label("4K→7K")) {
        assert!(b.rect().left() > 400., "badge at {:?}", b.rect());
    }
}

#[test]
fn playlist_tabs_open_their_own_presets_and_the_wheel_only_scrolls_the_strip() {
    let ctx = egui::Context::default();
    let mut a = app(json!({"recommendation_mode": "skills", "skills_keys": [7], "practice_skills": ["ln"]}), &ctx);
    a.s.playlists[0].0 = "Holds".into();
    for n in 0..6 {
        a.s.add_playlist(format!("Jacks {n}"));
    }
    a.set_skills(vec!["chordjack".into()]);
    let mut h = Harness::builder().with_size(egui::vec2(300., 400.)).allow_missing_glyphs().build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a);
    h.run_steps(4);
    h.get_by_label("Holds").click();
    h.run_steps(4);
    assert_eq!((h.state().s.playlist, h.state().s.practice.clone()), (0, vec!["ln".to_string()]));
    let before = h.get_by_label("PP").rect().left();
    h.get_by_label("NPS").hover();
    h.run_steps(4);
    for _ in 0..10 {
        h.event(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: egui::vec2(0., -40.), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Wheel, modifiers: Default::default() });
        h.step();
    }
    h.run_steps(4);
    assert!(h.get_by_label("PP").rect().left() < before, "the strip scrolled sideways");
    assert_eq!((h.state().s.playlist, h.state().mode()), (0, "skills"), "the open tab stayed");
}

#[test]
fn tabs_drag_like_browser_tabs_and_pp_moves_too() {
    let ctx = egui::Context::default();
    let mut a = app(json!({"recommendation_mode": "nps", "nps_keys": [7]}), &ctx);
    a.s.playlists[0].0 = "Holds".into();
    a.s.add_playlist("Jacks".into());
    let mut h = Harness::builder().with_size(egui::vec2(600., 400.)).allow_missing_glyphs().build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a);
    h.run_steps(4);
    let (pp, nps, jacks) = (h.get_by_label("PP").rect(), h.get_by_label("NPS").rect().left(), h.get_by_label("Jacks").rect().right());
    let pointer = |h: &mut Harness<'_, App>, pos: egui::Pos2, pressed: Option<bool>| {
        h.event(egui::Event::PointerMoved(pos));
        if let Some(pressed) = pressed {
            h.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
        }
        h.step();
    };
    pointer(&mut h, pp.center(), Some(true));
    for i in 1..=12 {
        pointer(&mut h, pp.center() + egui::vec2((jacks - pp.center().x) * i as f32 / 12., 0.), None);
    }
    h.run_steps(20); // held: it keeps repainting
    assert!(h.get_by_label("NPS").rect().left() < nps - 1., "the others slid aside while PP was held");
    let end = pp.center() + egui::vec2(jacks - pp.center().x, 0.);
    pointer(&mut h, end, Some(false));
    h.run_steps(4);
    assert_eq!(h.state().s.tabs().last(), Some(&crate::settings::Tab::Mode("pp")), "PP dropped at the end");
    assert!(h.get_by_label("PP").rect().left() > h.get_by_label("Jacks").rect().left());
}

#[test]
fn a_card_row_carries_its_modifier_tags_beside_the_name() {
    // Tech/Stamina are tags beside a skill's name: Tech before it, Stamina after (user 2026-11-12).
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    let entry = |name: &str, rating: f64, tags: &[&str]| crate::viewer::Entry { name: name.into(), rating, parts: Vec::new(), tags: tags.iter().map(|t| t.to_string()).collect() };
    let analysis = crate::viewer::Analysis {
        path: "x.osu".into(), rate: 1., mods: String::new(), keys: 7, title: "Cyber Shaman".into(), artist: "Cosmo".into(), version: "Local difficulty".into(), creator: "someone".into(),
        overall: 6.1, press: 4.5, notes: 2400, ln_notes: 900., nps: Some(14.2), span: Some((0., 150_000.)), timeline: (0..60).map(|i| 4. + (i as f64 / 6.).sin()).collect(),
        entries: vec![entry("LN Release", 6.0, &["Tech"]), entry("Stream", 5.6, &["Stamina"]), entry("Chordjack", 4.9, &[])], tags: Vec::new(), also: Vec::new(), bars: Vec::new(),
        peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: Some(84.4), dan_course: false, course: None,
    };
    a.s.display.o2jam = true;
    a.shown = Some(crate::app::Selected { path: "x.osu".into(), rate: 1., mods: String::new(), result: Ok(std::sync::Arc::new(analysis)) });
    a.s.display.skills = 3;
    let mut h = Harness::builder().with_size(egui::vec2(460., 260.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.main_ui(ui), a);
    h.step();
    h.get_by_label_contains("O2Jam Lv. 84"); // beside the dan, off by default (user 2026-11-13)
    // a rice chart: no O2Jam level (user 2026-12-06, the LN dans' rule)
    let rice = crate::viewer::Analysis {
        path: "x.osu".into(), rate: 1., mods: String::new(), keys: 7, title: "Cyber Shaman".into(), artist: "Cosmo".into(), version: "Local difficulty".into(), creator: "someone".into(),
        overall: 6.1, press: 6.1, notes: 2400, ln_notes: 0., nps: Some(14.2), span: Some((0., 150_000.)), timeline: Vec::new(),
        entries: vec![entry("Stream", 5.6, &["Stamina"])], tags: Vec::new(), also: Vec::new(), bars: Vec::new(),
        peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: Some(84.4), dan_course: false, course: None,
    };
    assert_eq!(rice.o2jam_shown(), None);
    h.get_by_label_contains("Tech LN Release"); // Tech before the name (user 2026-11-12); the second row is one painted galley, seen in the screenshot
    // MS_SHOT=path: a themed screenshot of this card (software Vulkan is enough).
    if let Ok(path) = std::env::var("MS_SHOT") {
        h.render().expect("render").save(path).expect("save");
    }
}

#[test]
fn slider_values_and_the_website_button_stay_inside_the_settings_page() {
    // user 2026-11-13: "80% NPS · 7899 m…" and "0.4× per ma…" ran past the right edge at ~440 px.
    for width in [440., 320.] {
        let mut h = Harness::builder().with_size(egui::vec2(width, 200.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, v: &mut f64| {
            crate::playlist::slider(ui, "Variety to high NPS", v, (0., 1., 0.05), 0.5, |x| format!("{} · 78,999 maps", crate::playlist::focus_label(x)), None);
            crate::playlist::slider(ui, "Website maps", v, (0., 1., 0.05), 0.5, |_| "10.0× per map, weighted".to_string(), None);
        }, 0.8);
        h.step();
        for text in ["80% NPS · 78,999 maps", "10.0× per map, weighted"] {
            let right = h.get_by_label(text).rect().right() as f32;
            assert!(right <= width, "{text} ends at {right} of {width}");
        }
    }
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.views.get_mut("nps").unwrap().settings = true;
    let mut h = Harness::builder().with_size(egui::vec2(440., 760.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a);
    h.step();
    let right = h.get_by_label("Website maps…").rect().right() as f32;
    assert!(right <= 440., "Website maps ends at {right}");
}

#[test]
fn no_text_or_button_runs_past_any_settings_page() {
    use egui::accesskit::Role;
    use egui_kittest::kittest::NodeT;
    for mode in ["nps", "skills", "pp"] {
        for width in [440., 360.] {
            let ctx = egui::Context::default();
            let mut a = app(json!({"recommendation_mode": mode, "skills_keys": [7], "pp_keys": [6, 7, 8]}), &ctx);
            a.views.get_mut(mode).unwrap().settings = true;
            let mut h = Harness::builder().with_size(egui::vec2(width, 2400.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.playlist_ui(ui), a);
            h.step();
            let past: Vec<String> = h.query_all(egui_kittest::kittest::by().predicate(|n| matches!(n.role(), Role::Label | Role::Button) && n.bounding_box().is_some_and(|r| r.x1 / f64::from(crate::theme::ZOOM) > width as f64 + 0.5)))  // the box is in pixels
                .map(|n| format!("{:?} ends at {:.0}", n.accesskit_node().label(), n.rect().right())).collect();
            assert!(past.is_empty(), "{mode} at {width}: {past:?}");
        }
    }
}

#[test]
fn closing_details_returns_the_window_to_its_compact_size() {
    // user 2026-11-14: closing Details still grew the window downwards. The compositor applies our resizes a few frames late.
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.s.win = (430., 240.);
    let analysis = crate::viewer::Analysis {
        path: "x.osu".into(), rate: 1., mods: String::new(), keys: 7, title: "T".into(), artist: "A".into(), version: "V".into(), creator: "C".into(),
        overall: 5., press: 5., notes: 2400, ln_notes: 0., nps: Some(20.), span: Some((0., 105_000.)), timeline: vec![4.; 60],
        entries: Vec::new(), tags: Vec::new(), also: Vec::new(), bars: (0..4).map(|i| (format!("s{i}"), format!("S{i}"), 0.5)).collect(), peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: None, dan_course: false, course: None,
    };
    a.shown = Some(crate::app::Selected { path: "x.osu".into(), rate: 1., mods: String::new(), result: Ok(std::sync::Arc::new(analysis)) });
    let mut h = Harness::builder().with_size(egui::vec2(430., 240.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| {
        a.main_ui(ui);
        a.track_window(&ui.ctx().clone());
    }, a);
    let mut want = egui::vec2(430., 240.);
    let settle = |h: &mut Harness<'static, App>, want: &mut egui::Vec2| for i in 0..8 {
        h.step();
        if let Some((w, ht)) = h.state().resized { *want = egui::vec2(w, ht) }
        if i == 3 { h.set_size(*want); }
    };
    settle(&mut h, &mut want);
    let mut heights = Vec::new();
    for _ in 0..3 {
        h.get_by_label_contains("Details").click();
        settle(&mut h, &mut want);
        heights.push(want.y);
        h.get_by_label_contains("Details").click();
        settle(&mut h, &mut want);
        heights.push(want.y);
    }
    eprintln!("{heights:?} {:?}", h.state().s.win);
    assert!(heights.iter().skip(1).step_by(2).all(|&y| y == 240.), "closed back to 240: {heights:?}");
    assert!(heights.iter().step_by(2).all(|&y| y > 240. && y == heights[0]), "open grows by the rows each time: {heights:?}");
}

/// MS_SHOT=dir (MS_SHOT_BG=an image, MS_SHOT_CARD=the rows' own, else the same): every window as it looks, for a human to judge. Asserts nothing about the look.
#[test]
fn the_windows_for_a_look() {
    let Ok(dir) = std::env::var("MS_SHOT") else { return };
    if !std::path::Path::new(&dir).is_dir() {
        return; // the single-file shots of other tests share the variable
    }
    let entry = |name: &str, rating: f64, tags: &[&str]| crate::viewer::Entry { name: name.into(), rating, parts: vec![name.to_lowercase()], tags: tags.iter().map(|t| t.to_string()).collect() };
    let analysis = std::sync::Arc::new(crate::viewer::Analysis {
        path: "x.osu".into(), rate: 1.1, mods: "IN".into(), keys: 7, title: "Sea of Stars".into(), artist: "Kyutatsuki".into(), version: "Interstellar Expedition".into(), creator: "tyrcs".into(),
        overall: 8.4, press: 8.4, notes: 2400, ln_notes: 900., nps: Some(31.1), span: Some((0., 308_000.)), timeline: (0..160).map(|i| 4. + 2. * (i as f64 / 9.).sin() + (i as f64 / 2.3).cos()).collect(),
        entries: vec![entry("Stream", 8.7, &[]), entry("Chordstream", 7.9, &["Stamina"]), entry("LN", 6.7, &[])], tags: Vec::new(), also: Vec::new(),
        bars: [("Stream", 8.74), ("Chordstream", 7.88), ("Bracket", 4.55), ("Jacks", 1.5), ("LN General", 6.75), ("Stamina", 9.9)].iter().map(|(n, v)| (n.to_lowercase(), n.to_string(), *v)).collect(),
        peak_nps: None, bid: None, names: Vec::new(), tech: Vec::new(), dan_vibro: Default::default(), dan_mix: Vec::new(), o2jam: None, dan_course: false, course: None,
    });
    let make = |details: bool, settings: bool, web: bool| {
        let ctx = egui::Context::default();
        let mut a = app(prefs(), &ctx);
        a.sync_rec();
        a.obs.rate = Some(1.1);
        a.shown = Some(crate::app::Selected { path: "x.osu".into(), rate: 1.1, mods: "IN".into(), result: Ok(analysis.clone()) });
        a.s.details = details;
        a.views.get_mut("nps").unwrap().settings = settings;
        (a.open.menu, a.open.web) = (true, web);
        let long = |c| Pick { song: Some("Hatsuki Yura - Yoiyami Hanabi feat. a long list of singers and a remix credit that runs on and on".into()), ..pick(c) };
        let shown = "abcd".chars().map(|c| Pick { source_web: c == 'b', ..if c == 'c' { long(c) } else { pick(c) } }).collect();
        let list = pool(&a, "nps", 1, shown);
        a.on_rec(list);
        a
    };
    let image = std::env::var("MS_SHOT_BG").ok().and_then(|p| std::fs::read(p).ok());
    let card = std::env::var("MS_SHOT_CARD").ok().and_then(|p| std::fs::read(p).ok()).or_else(|| image.clone());
    let shot = |name: &str, size: egui::Vec2, a: App, draw: fn(&mut egui::Ui, &mut App)| {
        let (image, card) = (image.clone(), card.clone());
        let mut h = Harness::builder().with_size(size).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(move |ui, a: &mut App| {
            if ui.ctx().cumulative_pass_nr() == 0 {
                if let Some(i) = image.as_deref().and_then(crate::backdrop::decode) {
                    a.backdrop.want(std::path::Path::new("x.osu"));
                    a.backdrop.arrived(ui.ctx(), "x.osu".into(), Some(Box::new(i)));
                }
                // each row's own image: the same picture for every pick but the website one
                for c in "acd".chars() {
                    let sha = c.to_string().repeat(64);
                    a.backdrop.card(vec![sha.clone()]);
                    a.backdrop.card_arrived(ui.ctx(), sha, card.as_deref().and_then(crate::backdrop::decode_card));
                }
            }
            draw(ui, a)
        }, a);
        for _ in 0..40 {
            h.step(); // past the fades
        }
        h.render().expect("render").save(format!("{dir}/{name}.png")).expect("save");
    };
    let list: fn(&mut egui::Ui, &mut App) = |ui, a| {
        let width = ui.ctx().input(|i| i.content_rect().width());
        crate::theme::scaled(ui, crate::theme::fit(width / crate::settings::LIST.0));
        egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(crate::theme::px(12.) as i8)).show(ui, |ui| a.playlist_ui(ui));
    };
    let menu: fn(&mut egui::Ui, &mut App) = |ui, a| {
        a.pump(ui.ctx());
        if !a.web.loaded() {
            std::thread::sleep(std::time::Duration::from_millis(20)); // the Website tab's first read
        }
        crate::theme::scaled(ui, 1.);
        crate::theme::backdrop(ui, &[], false);
        egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(10)).show(ui, |ui| a.menu_ui(ui));
    };
    let mods = |list: Value| { let mut a = make(false, false, false); a.obs.mods = list.as_array().cloned(); a };
    let black = |mut a: App| { a.s.black_bg = true; a };
    let lazer = json!([{"acronym": "DT", "settings": {"speed_change": 1.1}}, {"acronym": "IN"}]);
    let many = json!([{"acronym": "HT", "settings": {"speed_change": 0.9}}, {"acronym": "HD"}, {"acronym": "MR"}, {"acronym": "IN"}, {"acronym": "CS"}, {"acronym": "NF"}, {"acronym": "DA", "settings": {"overall_difficulty": 9.5}}]);
    let (w, h) = (crate::settings::MAIN.0, crate::settings::MAIN.1 + 3.);
    shot("main", egui::vec2(w, h), mods(lazer.clone()), main_window);
    shot("main-details", egui::vec2(w, h + 133.), { let mut a = mods(lazer.clone()); a.s.details = true; a.extra = 133.; a }, main_window);
    shot("main-mods", egui::vec2(w, h), mods(many), main_window);
    shot("main-playing", egui::vec2(w, h), { let mut a = mods(lazer.clone()); a.live = Some(120_000.); a }, main_window);
    shot("main-black", egui::vec2(w, h), black(mods(lazer.clone())), main_window);
    shot("main-big", egui::vec2(w * 1.5, h * 1.5), mods(lazer), main_window);
    shot("playlist", egui::vec2(444., 484.), make(false, false, false), list);
    let set = |mut a: App| { a.views.get_mut("nps").unwrap().target = Some(Pick { invert_of: Some("a".repeat(64)), ..pick('a') }); a };
    shot("playlist-set", egui::vec2(444., 484.), set(make(false, false, false)), list);
    shot("playlist-set-black", egui::vec2(444., 484.), black(set(make(false, false, false))), list);
    shot("playlist-black", egui::vec2(444., 484.), black(make(false, false, false)), list);
    shot("playlist-wide", egui::vec2(666., 600.), make(false, false, false), list);
    shot("playlist-settings", egui::vec2(520., 820.), make(false, true, false), list);
    shot("settings", egui::vec2(470., 520.), make(false, false, false), menu);
    shot("settings-web", egui::vec2(470., 520.), make(false, false, true), menu);
    shot("settings-narrow", egui::vec2(260., 700.), make(false, false, false), menu);
    shot("settings-web-narrow", egui::vec2(260., 700.), make(false, false, true), menu);
}

/// The main window as `main.rs` draws it: its scale from its size, its backdrop, its panel.
fn main_window(ui: &mut egui::Ui, a: &mut App) {
    let (ctx, size) = (ui.ctx().clone(), ui.ctx().input(|i| i.content_rect().size()));
    crate::theme::scaled(ui, a.main_scale(size));
    crate::theme::backdrop(ui, &a.backdrop.layers(&ctx), a.s.black_bg);
    let m = |v: f32| crate::theme::px(v) as i8;
    egui::CentralPanel::default().frame(egui::Frame::new().inner_margin(egui::Margin { left: m(10.), right: m(10.), top: m(8.), bottom: m(2.) })).show(ui, |ui| a.main_ui(ui));
}

#[test]
fn the_main_window_scales_by_its_tighter_side_and_black_leaves_only_the_cards() {
    let ctx = egui::Context::default();
    let a = app(prefs(), &ctx);
    // user 2026-11-22: "scale everything up/down when scaling it diagonally, while trying to maintain the current proportions"
    let (w, h) = crate::settings::MAIN;
    assert_eq!((a.main_scale(egui::vec2(w, h)), a.main_scale(egui::vec2(2. * w, 2. * h)), a.main_scale(egui::vec2(2. * w, h)), a.main_scale(egui::vec2(w, 3. * h))), (1., 2., 1., 1.));
    let button = |size: egui::Vec2, black: bool| {
        let mut a = app(prefs(), &ctx);
        a.s.black_bg = black;
        let mut h = Harness::builder().with_size(size).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(main_window, a);
        h.run();
        let rect = h.get_by_label_contains("Details").rect();
        let image = h.render().expect("render");
        (rect.height(), *image.get_pixel(1, image.height() / 2))
    };
    let (small, big, black) = (button(egui::vec2(w, h), false), button(egui::vec2(2. * w, 2. * h), false), button(egui::vec2(w, h), true));
    assert!((big.0 / small.0 - 2.).abs() < 0.05, "a button twice as high in a window twice the size: {} {}", small.0, big.0);
    assert_eq!(black.1 .0[..3], [0, 0, 0], "black between the cards, for the colour key");
    assert_ne!(small.1 .0[..3], [0, 0, 0], "the purple backdrop without the option");
}

#[test]
fn settings_is_one_window_with_the_website_maps_as_its_second_tab() {
    // user 2026-11-21: "settings menu with 2 tabs at the top, one general, one website charts"
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.views.get_mut("nps").unwrap().settings = true;
    let mut h = harness(a);
    h.step();
    h.get_by_label("Website maps…").click();
    h.run();
    assert!(h.state().open.menu && h.state().open.web, "the playlist's button opens Settings on that tab");
    let a = std::mem::replace(h.state_mut(), app(prefs(), &ctx));
    let mut h = Harness::builder().with_size(egui::vec2(700., 620.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| { a.pump(ui.ctx()); a.menu_ui(ui) }, a);
    h.step();
    // the tab's first show reads its choice off the UI thread (it froze the window, user 2026-11-22)
    let asked = std::time::Instant::now();
    while h.query_by_label("Next downloads website maps into osu!").is_none() && asked.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(5));
        h.step();
    }
    h.get_by_label("Next downloads website maps into osu!");
    assert!(h.query_by_label("Always on top").is_none());
    h.get_by_label("General").click();
    h.run();
    h.get_by_label("Always on top");
    assert!(!h.state().open.web && h.query_by_label("Next downloads website maps into osu!").is_none());
}

#[test]
fn the_share_question_wraps_inside_settings_and_sits_after_the_profile_button() {
    // user 2026-11-22: "the window expands because of that text that appears to confirm, it should not expand text should wrap"
    let ctx = egui::Context::default();
    let mut h = Harness::builder().with_size(egui::vec2(584., 560.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.menu_ui(ui), app(prefs(), &ctx));
    h.step();
    assert!(h.get_by_label("osu! profile…").rect().left() < h.get_by_label("Share replays for calibration…").rect().left());
    h.get_by_label("Share replays for calibration…").click();
    h.run();
    let (text, yes) = (h.get_by_label_contains("Save all your replays").rect(), h.get_by_label("Yes, save").rect());
    assert!(text.right() <= 584. && yes.right() <= 584. && yes.top() >= text.bottom() - 1., "text {text:?}, Yes {yes:?}");
}

#[test]
fn settings_narrowed_wraps_instead_of_running_off_the_window() {
    // user 2026-11-22: "make all text in the settings wrap so that if the window is resized to be smaller it won't be offscreen"
    let ctx = egui::Context::default();
    let mut h = Harness::builder().with_size(egui::vec2(260., 900.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.menu_ui(ui), app(prefs(), &ctx));
    h.run();
    for label in ["Black background (colour key for streaming)", "Auto next after finishing the pick", "Share replays for calibration…", "Expected accuracy, form, PP gain", "10K"] {
        let r = h.get_by_label(label).rect();
        assert!(r.right() <= 260., "{label} ends at {} in a window 260 wide", r.right());
    }
    let slider = h.get_by_role(egui::accesskit::Role::Slider).rect();
    assert!(slider.right() <= 260., "the slider ends at {}", slider.right());
}

#[test]
fn a_main_window_size_saved_before_the_cards_grows_once() {
    let old = Settings::from_json(&json!({"w": 500., "h": 300.}));
    assert_eq!(old.win, (500., 334.));
    assert_eq!(Settings::from_json(&old.to_json()).win, (500., 334.), "saved again, it stays");
    let new = Settings::from_json(&json!({}));
    assert!((new.win.0 - 455.45).abs() < 0.01 && (new.win.1 - 312.73).abs() < 0.01 && new.recs_win == (455.45, 492.73), "a first start opens at the user's sizes: {:?} {:?}", new.win, new.recs_win);
}

#[test]
fn the_cleanup_panel_counts_live_and_deletes_only_after_a_second_click() {
    use egui_kittest::kittest::NodeT;
    use ms_rec::cleanup::{CopySet, Scan, SetRow, Why};
    let ctx = egui::Context::default();
    let a = app(prefs(), &ctx);
    let mut h = Harness::builder().with_size(egui::vec2(520., 520.)).allow_missing_glyphs().with_context_setup(crate::theme::apply).build_ui_state(|ui, a: &mut App| a.cleanup_ui(ui), a);
    h.set_size(egui::vec2(520., 900.));
    h.step();
    assert!(tasks(h.state()).iter().any(|t| matches!(t, Task::CleanupScan)), "opening reads the library");
    let row = |title: &str, why: Why, file: &str| SetRow { title: title.into(), status: ms_rec::cleanup::Status::Unranked, mania: true, diffs: vec![("Easy".into(), why)], files: vec![("audio.mp3".into(), file.into())], hashes: vec![] };
    let sets = vec![row("Artist - Easy Song", Why::Easy(0.3), "a"), row("Artist - Hard Song", Why::Easy(0.9), "b"), row("Artist - Broken Song", Why::Broken, "c")];
    let uses = [("a", 2_000_000_000u64), ("b", 1), ("c", 500_000_000), ("r11", 300_000_000), ("r12", 400_000_000)].iter().map(|(k, b)| (k.to_string(), (1, *b))).collect();
    let files = ["x.osu", "x11.osu", "x12.osu", "audio.mp3", "audio11.mp3", "audio12.mp3"].map(|f| (f.to_string(), f.replace(".osu", "o").replace("audio", "r").replace(".mp3", "")));
    let copies = vec![CopySet { title: "Artist - Fast Song".into(), copies: vec![("X 1.1x".into(), "X".into(), 1.1), ("X 1.2x".into(), "X".into(), 1.2)], files: files.to_vec(), drop: ["x11o", "x12o", "r11", "r12"].map(String::from).to_vec(), ranked: false }];
    let scan = Scan { client: "lazer".into(), sets, kept: 40_000, uses, root: Default::default(), levels: vec![(4, 16.), (7, 12.8)], max_rate: 1.5, copies, total: 200_000_000_000 };
    let scan = std::sync::Arc::new(scan);
    h.state_mut().cleanup.state = Some(ms_rec::worker::Cleanup::Scan(scan.clone()));
    h.run();
    h.get_by_label("Deletes 2 sets (2 difficulties), freeing 2.5 GB.");
    if let Ok(path) = std::env::var("MS_SHOT") { h.render().expect("render").save(format!("{path}-cleanup.png")).expect("save"); }
    h.get_by_label("Broken: unreadable, under 50 notes, or no audio").click();
    h.run();
    h.get_by_label("Deletes 1 sets (1 difficulties), freeing 2.0 GB.");
    h.get_by_label("Delete 1 sets…").click();
    h.run();
    assert!(!tasks(h.state()).iter().any(|t| matches!(t, Task::Cleanup { .. })), "the first click only asks");
    h.get_by_label("Yes, delete").click();
    h.run();
    assert!(tasks(h.state()).iter().any(|t| matches!(t, Task::Cleanup { picked, .. } if picked == &vec![0])));
    // rate copies: lazer imports the trimmed sets, so it has to run
    h.state_mut().cleanup.state = Some(ms_rec::worker::Cleanup::Scan(scan.clone()));
    h.run();
    h.get_by_label("2 rate copies in 1 sets, freeing 0.7 GB.");
    assert!(h.get_by_label("Delete 2 rate copies…").accesskit_node().is_disabled(), "osu! closed");
    h.state_mut().obs.client = Some("lazer".into()); // osu! open on a non-mania map: no selected chart, still running
    h.run();
    h.get_by_label("Delete 2 rate copies…").click();
    h.run();
    assert!(!tasks(h.state()).iter().any(|t| matches!(t, Task::CleanupCopies { .. })), "the first click only asks");
    h.get_by_label("Yes, delete").click();
    h.run();
    assert!(tasks(h.state()).iter().any(|t| matches!(t, Task::CleanupCopies { .. })));
    // other rulesets: each ruleset and set status, all picked when the option is first ticked
    h.state_mut().cleanup.state = Some(ms_rec::worker::Cleanup::Scan(scan));
    h.run();
    assert!(h.query_by_label("taiko").is_none());
    h.get_by_label("Difficulties of other rulesets (osu!, taiko, catch)").click();
    h.run();
    h.get_by_label("taiko").click();
    h.run();
    assert_eq!((h.state().cleanup.rules.rulesets, h.state().cleanup.rules.statuses), ([true, false, true], [true; 3]));
}

#[test]
fn taking_off_a_trees_keymodes_drops_its_picks() {
    // user 2026-11-28: Invert picked for 5K–10K kept its slider after 5K–10K were taken off
    let ctx = egui::Context::default();
    let mut a = app(json!({"recommendation_mode": "skills", "skills_keys": [4, 7]}), &ctx);
    a.set_skills(vec!["4k:stream".into(), format!("wide:{}", ms_model::skills::INVERT_MOD)]);
    a.set_keys("skills", vec![4]);
    assert_eq!(a.s.practice, vec!["4k:stream".to_string()]);
}

/// Stats' Expected vs actual (plan 2026-12-19): one bar per band with plays, families as lines, an empty window says so.
/// MS_SHOT=PATH saves the section.
#[test]
fn stats_check_shows_bands_and_families() {
    let plays: Vec<(f64, f64, String, Vec<&'static str>)> = (0..80).map(|i| {
        let expected = 0.93 + 0.0006 * i as f64;
        let actual = expected + if expected >= 0.975 { 0.008 } else if expected < 0.94 { -0.012 } else { 0.001 * ((i % 5) as f64 - 2.) };
        (expected, actual, format!("{:064}", i / 2), if i % 3 == 0 { vec!["chordjack"] } else { vec!["stream"] })
    }).collect();
    let check = ms_rec::stats::check(&plays);
    assert_eq!(check.bands.iter().map(|b| b.n).sum::<usize>(), 80);
    // MS_SHOT_DB=rec.db MS_SHOT_KEYS=4 MS_SHOT=out.png: the same view over a real history's last CHECK_DAYS (for a report shot).
    if let (Ok(db), Ok(shot)) = (std::env::var("MS_SHOT_DB"), std::env::var("MS_SHOT")) {
        let keys: i64 = std::env::var("MS_SHOT_KEYS").ok().and_then(|k| k.parse().ok()).unwrap_or(4);
        let real = ms_rec::stats::checks(&ms_data::feats::reader(std::path::Path::new(&db)).unwrap()).unwrap().remove(&keys).unwrap_or_default();
        let mut h = Harness::builder().with_size(egui::vec2(640., 420.)).allow_missing_glyphs().with_context_setup(crate::theme::apply)
            .build_ui_state(|ui, c: &mut ms_rec::stats::Check| { egui::CentralPanel::default().show(ui, |ui| crate::statsview::check_ui(ui, c)); }, real);
        h.step();
        h.render().expect("render").save(shot).expect("save");
        return;
    }
    let mut h = Harness::builder().with_size(egui::vec2(640., 260.)).allow_missing_glyphs().with_context_setup(crate::theme::apply)
        .build_ui_state(|ui, c: &mut ms_rec::stats::Check| { egui::CentralPanel::default().show(ui, |ui| crate::statsview::check_ui(ui, c)); }, check);
    h.step();
    h.get_by_label_contains("Last 30 days, 80 plays");
    h.get_by_label_contains("Stream:");
    if let Ok(path) = std::env::var("MS_SHOT") {
        h.render().expect("render").save(path).expect("save");
    }
    let mut empty = Harness::builder().with_size(egui::vec2(640., 120.)).allow_missing_glyphs().with_context_setup(crate::theme::apply)
        .build_ui_state(|ui, c: &mut ms_rec::stats::Check| crate::statsview::check_ui(ui, c), ms_rec::stats::Check::default());
    empty.step();
    empty.get_by_label_contains("No plays with a saved Expected");
}

#[test]
fn every_row_is_one_size_and_a_long_title_stops_at_two_rows() {
    let ctx = egui::Context::default();
    let mut a = app(prefs(), &ctx);
    a.sync_rec();
    let song = |c, s: &str| Pick { song: Some(s.into()), ..pick(c) };
    let long = "Hatsuki Yura - Yoiyami Hanabi feat. a very long list of singers and a remix credit that runs on and on";
    let list = pool(&a, "nps", a.revision, vec![song('a', "Short"), song('b', &long[..60]), song('c', long), Pick { description: long.repeat(2), ..song('d', "Short") }]);
    a.on_rec(list);
    let mut h = harness(a);
    h.step();
    let tops: Vec<f32> = h.query_all_by_label_contains("0.87×").map(|n| n.rect().top()).collect();
    assert_eq!(tops.len(), 4);
    let pitch: Vec<f32> = tops.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(pitch.iter().all(|p| (p - pitch[0]).abs() < 0.5), "one row height for a one-row, two-row and long title and a long skill line, each title at its row's top: {pitch:?}");
}
