//! The queue, the lists and what an offer records, on a real fit of a synthetic player.
use super::*;
use crate::testkit::*;
use ms_data::store::log_event as log;
use std::sync::mpsc::{channel, Receiver};
use ms_model::choices::{Choice, ChoiceList, Metadata};

fn selected(sha: &str) -> Task {
    Task::FeatureReady { sha: sha.into(), features: None, refit: false }
}

#[test]
fn progress_counts_unanalysable_charts_as_done() {
    let state = |failed| ListState { total: 10, analyzed: 9, failed, ..ListState::default() };
    assert_eq!(state(1).progress(), None);
    assert_eq!(state(0).progress(), Some((9, 10)));
    assert_eq!(ListState { build_failed: true, ..state(0) }.progress(), None, "a stopped build ends the wait");
}

#[test]
fn the_selected_card_is_not_queued_behind_post_play_rebuilds() {
    let q = Queue::default();
    q.put(Task::Publish);
    q.put(Task::Void);
    q.put(selected("a"));
    q.put(Task::Refresh);
    q.put(selected("b"));
    let order: Vec<&str> = std::iter::from_fn(|| q.get(Duration::ZERO)).map(|t| match t {
        Task::FeatureReady { .. } => "card",
        Task::Publish => "publish",
        Task::Void => "void",
        Task::Refresh => "refresh",
        _ => "other",
    }).collect();
    assert_eq!(order, ["card", "card", "publish", "void", "refresh"]);
}

struct Live {
    w: Worker,
    rx: Receiver<Out>,
    world: World,
}

fn hooks(busy: Check) -> (Hooks, Receiver<Out>) {
    let (tx, rx) = channel();
    let tx = Mutex::new(tx);
    (Hooks { emit: Arc::new(move |m| { let _ = tx.lock().unwrap().send(m); }), busy, game: Arc::new(|| false), list_open: Arc::new(|| true) }, rx)
}

fn busy(on: bool) -> Check {
    Arc::new(move || on)
}

/// A worker with its fit, and every chart in the NPS and Skills lists' restart caches.
fn live(tag: &str, plays: usize, check: Check) -> Live {
    sandbox();
    let world = world(tag, spread, plays);
    let shas = install(&world);
    let refs: Vec<Value> = shas.iter().map(|s| json!([s.0, 1.])).collect();
    for mode in ["nps", "skills"] {
        kv_set(&world.db, &format!("playlist_cache:{mode}"), &json!({"version": 1, "calc": "previous", "choices": refs, "analyzed": refs.len()})).unwrap();
    }
    kv_set(&world.db, "realm_import", &json!({"t": 1})).unwrap();
    let (h, rx) = hooks(check);
    let path = world.dir.join("rec.db");
    let mut w = Worker::new(Arc::new(Queue::default()), h, Arc::default(), connect(&path).unwrap(), path);
    w.public = Some(world.public.clone());
    w.rec = Some(engine(&world));
    w.generation = 1;
    w.mode = "nps".into();
    w.restore_local("nps").unwrap();
    Live { w, rx, world }
}

/// The player's comfort accuracy lies under the fixture's forecasts (90–96 %): a cold session offers PP maps above it only.
fn comfortable(mut l: Live) -> Live {
    l.w.rec.as_mut().unwrap().r.references.insert(7, crate::pp::Reference { comfort: 0.9, ..Default::default() });
    l
}

fn pools(l: &Live) -> Vec<Vec<Pick>> {
    l.rx.try_iter().filter_map(|m| if let Out::Pool { shown, .. } = m { Some(shown) } else { None }).collect()
}

/// The NPS list dealt from nothing.
fn fresh_list(l: &mut Live) -> Vec<Pick> {
    l.w.playlists.insert("nps", Vec::new());
    l.w.list("nps").unwrap().1
}

fn shas(rows: &[Pick]) -> Vec<String> {
    rows.iter().filter_map(|c| c.sha.clone()).collect()
}

fn events(l: &Live, kind: &str) -> Vec<(f64, Value)> {
    l.world.db.prepare("SELECT t, info FROM events WHERE kind=? ORDER BY id").unwrap().query_map([kind], |r| Ok((r.get::<_, f64>(0)?, serde_json::from_str(&r.get::<_, String>(1)?).unwrap()))).unwrap().map(std::result::Result::unwrap).collect()
}

fn done() -> Done {
    Done { copy: Some("already copied".into()), msg: "Copied".into(), sent: false, unavailable: false }
}

#[test]
fn the_list_keeps_its_rows_and_records_the_selection_at_once() {
    let mut l = live("order", 240, busy(false));
    let shown = fresh_list(&mut l);
    assert!(shown.len() >= 3, "{}", shown.len());
    // User 2026-11-14: "why does the playlist update when i press next … the order of songs changes".
    assert_eq!(shas(&l.w.list("nps").unwrap().1), shas(&shown), "a background update leaves every row where it is");
    // A later filter change cannot discard a selection already made.
    l.w.revision = 2;
    let at = now() - 1.;
    l.w.t_next(false, Some("nps".into()), Some(1), Some(Box::new(shown[0].clone())), Some(done()), Some(at), 1).unwrap();
    assert_eq!(events(&l, "next")[0].0, at);
    let offer = events(&l, "offer").remove(0);
    assert_eq!(offer.0, at);
    assert_eq!(offer.1["accuracy"].as_f64(), Some(shown[0].pred.acc_mid));
    let target = l.rx.try_iter().find_map(|m| if let Out::Target { copy, selection_id, .. } = m { Some((copy, selection_id)) } else { None });
    assert_eq!(target, Some((None, 1)));
    let after = shas(&l.w.list("nps").unwrap().1);
    assert_eq!(after[..shown.len() - 1], shas(&shown)[1..], "the rest moved up as it was");
    assert!(!after.contains(&shown[0].sha.clone().unwrap()), "an offered pick does not come back");
}

#[test]
fn a_row_that_left_the_tab_is_replaced_where_it_was() {
    let mut l = live("replaced", 240, busy(false));
    let shown = fresh_list(&mut l);
    assert!(shown.len() >= 4, "{}", shown.len());
    // rows 1 and 3 stay, row 0 is another keymode's now and row 2's chart was deleted
    let mut queue = vec![shown[1].clone(), shown[0].clone(), shown[3].clone(), shown[2].clone()];
    queue[1].keys = 4;
    queue[3].sha = Some("f".repeat(64));
    l.w.playlists.insert("nps", queue);
    let again = shas(&l.w.list("nps").unwrap().1);
    assert_eq!((&again[0], &again[2]), (&shas(&shown)[1], &shas(&shown)[3]), "the rows that stand keep their places");
    assert!(again.len() == shown.len() && again.contains(&shas(&shown)[0]) && again.contains(&shas(&shown)[2]), "the open places and the end were dealt again: {again:?}");
}

#[test]
fn a_row_that_moves_up_after_a_play_is_aimed_at_the_target() {
    let mut l = live("aimed", 240, busy(false));
    let list = fresh_list(&mut l);
    let (played, mut b) = (list[0].clone(), list[1].clone());
    b.rate = 1.37; // its prepared rate, never aimed
    l.w.playlists.insert("nps", vec![b.clone()]);
    l.w.targets.insert("nps".into(), Box::new(played));
    let shown = l.w.list("nps").unwrap().1;
    let mut aimed = b.clone();
    l.w.aim(&mut aimed, "nps").unwrap();
    assert_ne!(aimed.rate, 1.37, "the fixture must aim somewhere else");
    assert_eq!((shown[0].sha.clone(), shown[0].rate), (b.sha, aimed.rate), "1.10.0: kept at 1.37 because it was first in the queue");
}

/// A Builder batch holds the database and then takes the store: `aim`, storing a new rate, must not hold the store while it
/// waits for the database (G835LX 2026-12-22: both stood still until the 30 s busy timeout, the selected card behind them).
#[test]
fn aiming_beside_a_builder_batch_never_locks_both_out() {
    let mut l = live("aimlock", 40, busy(false));
    let mut pick = fresh_list(&mut l)[0].clone();
    pick.rate = 1.07; // not analysed yet
    let (store, path) = (l.w.store.clone(), l.w.db_path.clone());
    let (began, held) = channel();
    let batch = std::thread::spawn(move || {
        let db = connect(&path).unwrap();
        let tx = db.unchecked_transaction().unwrap();
        began.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(500)); // the aim reaches its own write meanwhile
        drop(store.write().unwrap());
        tx.commit().unwrap();
    });
    held.recv().unwrap();
    let started = Instant::now();
    l.w.aim(&mut pick, "nps").unwrap();
    assert!(started.elapsed() < Duration::from_secs(15), "{:?}", started.elapsed());
    batch.join().unwrap();
}

#[test]
fn a_local_queue_rechecks_readiness_after_a_prediction_refresh_and_pp_does_not() {
    let mut l = live("ready", 240, busy(false));
    let rec = l.w.rec.as_ref().unwrap();
    let n = rec.now_state(&l.world.db, DEFAULT_TARGET).unwrap();
    let store = l.w.store.read().unwrap();
    let rows: Vec<Pick> = l.world.charts.iter().map(|(sha, md5, _)| {
        Pick { sha: Some(sha.clone()), md5: Some(md5.clone()), keys: 7, rate: 1., var: "NM".into(), purpose: "nps".into(), installed: true, f: Some(Arc::new(store.feats(sha, 1.).unwrap().clone())), ..Pick::default() }
    }).collect();
    drop(store);
    let fits = |c: &Pick| {
        let rec = l.w.rec.as_ref().unwrap();
        let f = c.f.as_ref().unwrap();
        rec.model().eligible(&rec.predict(f, c.md5.as_ref().unwrap(), None, 1., &n).unwrap().shown, n.target)
    };
    let want: Vec<String> = rows.iter().filter(|c| fits(c)).filter_map(|c| c.sha.clone()).collect();
    assert!(!want.is_empty() && want.len() < rows.len(), "{}", want.len());
    l.w.playlists.insert("nps", rows.clone());
    // the rows that stayed (the dealt ones say why they are there), in their order
    let stayed: Vec<String> = shas(&l.w.list("nps").unwrap().1.into_iter().filter(|c| c.why.is_empty()).collect::<Vec<_>>());
    assert_eq!(stayed, want[..want.len().min(20)]);
    // PP owns another eligibility policy.
    l.w.playlists.insert("pp", rows[..4].to_vec());
    assert_eq!(shas(&l.w.list("pp").unwrap().1)[..4], shas(&rows[..4]));
}

#[test]
fn a_stale_click_or_filter_opens_nothing() {
    let mut l = live("stale", 240, busy(false));
    l.w.revision = 5;
    l.w.mode = "skills".into();
    l.w.practice_skills = vec!["ln".to_string()];
    let c = Pick { sha: Some("a".repeat(64)), keys: 7, mode: "skills".into(), purpose: "skills".into(), rate: 1., var: "NM".into(), practice_skills: vec!["ln".into()], ..Pick::default() };
    l.w.playlists.insert("skills", vec![c.clone()]);
    l.w.t_next(false, Some("skills".into()), Some(4), None, None, None, 0).unwrap();
    l.w.t_open(Box::new(Pick { practice_skills: vec!["sv".into()], ..c.clone() }), Some("skills".into()), Some(5), None, None, 0).unwrap();
    assert!(events(&l, "offer").is_empty());
    l.w.t_open(Box::new(c), Some("skills".into()), Some(5), Some(done()), None, 0).unwrap();
    assert_eq!(events(&l, "offer").len(), 1);
}

fn published(l: &Live, mode: &str) -> Published {
    let w = &l.w;
    Published { mode: mode.into(), candidates: Arc::default(), catalog: Arc::default(), selected_skills: w.practice_skills.clone(), total: 0, analyzed: 0, failed: 0, error: String::new(),
                revision: w.local_request, generation: w.generation, keys_by_mode: (w.keys["nps"].clone(), w.keys["skills"].clone()) }
}

#[test]
fn a_retained_pick_and_its_candidate_read_from_newer_features() {
    let mut l = live("retained", 240, busy(false));
    let list = fresh_list(&mut l);
    let mut old = list[0].clone();
    let (sha, rate) = (old.sha.clone().unwrap(), old.rate);
    let (nps, description, length) = (old.nps, old.description.clone(), old.length);
    old.description = "Old".into();
    old.skill = Some("Old".into());
    old.nps = Some(1.);
    old.length = 1.;
    old.family = Some("old family".into());
    old.why = "1.0 raw NPS · Old · expect ~95.0%".into();
    l.w.playlists.insert("nps", vec![old.clone()]);
    let stale = Choice { sha: sha, md5: old.md5.clone().unwrap(), keys: 7, rate, value: 0., installed: true, convert: false, source_web: false, playcount: -1.,
        facts: Arc::new(Metadata { family: "old family".into(), group: "rice".into(), nps: 1., length: 1., description: "Old".into(), ..Metadata::default() }), acc_mid: 0.95, pred: old.pred, generated_at: 0., learning: false, target: 0.96 };
    l.w.mode = "skills".into(); // nothing publishes this list: the test reads what accept left
    l.w.states.get_mut("nps").unwrap().restored = false;
    let mut p = published(&l, "nps");
    p.candidates = Arc::new(ChoiceList { items: vec![Arc::new(stale)], forecast: Arc::default() });
    l.w.t_nps_update(Update::Ready(p)).unwrap();
    let c = &l.w.playlists["nps"][0];
    assert_eq!((c.nps, &c.description), (nps, &description));
    assert!((c.length - length).abs() < 1e-9); // the first row's is scaled to its aimed rate
    assert_eq!(c.skill.as_ref(), Some(&description));
    assert_eq!(c.why, format!("{:.1} raw NPS · {description} · expect ~95.0%", nps.unwrap()));
    assert_ne!(c.family.as_deref(), Some("old family"));
    let candidate = &l.w.states["nps"].candidates.items[0];
    assert_eq!((Some(candidate.nps), &candidate.description), (nps, &description));
    assert_eq!(candidate.family, c.family.clone().unwrap());
}

#[test]
fn the_first_real_build_replaces_the_installed_only_restart_list() {
    let mut l = live("restart", 240, busy(false));
    l.w.mode = "skills".into();
    let old = Pick { sha: Some("o".into()), keys: 7, rate: 1., ..Pick::default() };
    l.w.playlists.insert("nps", vec![old.clone()]);
    let first = published(&l, "nps");
    l.w.t_nps_update(Update::Ready(first)).unwrap();
    assert!(l.w.playlists["nps"].is_empty());
    l.w.playlists.insert("nps", vec![old]);
    let later = published(&l, "nps");
    l.w.t_nps_update(Update::Ready(later)).unwrap();
    assert_eq!(l.w.playlists["nps"].len(), 1, "later builds keep the displayed order");
}

#[test]
fn a_builder_failure_is_scoped_keeps_the_list_and_clears_on_ready() {
    let mut l = live("failure", 240, busy(false));
    let saved = kv_get(&l.world.db, "playlist_cache:nps");
    let candidates = l.w.states["nps"].candidates.clone();
    let (revision, generation) = (l.w.local_request, l.w.generation);
    let failed = |revision| Update::Failed { error: "worker exited".into(), mode: "nps".into(), revision, generation };
    l.w.t_nps_update(failed(revision + 1)).unwrap();
    assert!(!l.w.states["nps"].build_failed, "a stale failure changes nothing");
    l.w.t_nps_update(failed(revision)).unwrap();
    assert!(Arc::ptr_eq(&l.w.states["nps"].candidates, &candidates));
    assert_eq!(kv_get(&l.world.db, "playlist_cache:nps"), saved);
    let note = l.w.list("nps").unwrap().2;
    assert!(note.contains("worker exited") && !note.contains("looking for maps"), "{note}");
    l.w.t_nps_update(Update::Ready(published(&l, "nps"))).unwrap();
    assert!(!l.w.states["nps"].build_failed && l.w.states["nps"].error.is_empty());
    assert!(!l.w.list("nps").unwrap().2.contains("worker exited"));
}

fn configure(mode: &str, revision: u64) -> Config {
    Config { mode: mode.into(), revision, ..Config::default() }
}

#[test]
fn the_focus_and_website_sliders_touch_only_their_list_and_a_late_event_cannot_win() {
    let mut l = live("focus", 240, busy(false));
    let row = Pick { sha: Some("a".repeat(64)), keys: 7, rate: 1., ..Pick::default() };
    l.w.playlists.insert("nps", vec![row.clone()]);
    l.w.playlists.insert("pp", vec![row.clone()]);
    l.w.t_configure(Config { nps_focus: Some(1.), ..configure("nps", 1) }).unwrap();
    assert_eq!(l.w.nps_focus, 1.);
    assert_eq!((l.w.playlists["nps"].len(), l.w.playlists["pp"].len()), (fresh_len(&l), 1));
    l.w.t_configure(Config { nps_focus: Some(0.), ..configure("nps", 0) }).unwrap();
    assert_eq!(l.w.nps_focus, 1., "a superseded slider event cannot win");
    l.w.playlists.insert("skills", vec![row]);
    l.w.t_configure(Config { web_bias: [("skills".to_string(), 0.)].into_iter().collect(), ..configure("nps", 2) }).unwrap();
    assert_eq!((l.w.web_bias["nps"], l.w.web_bias["skills"]), (0.5, 0.));
    assert!(l.w.playlists["skills"].is_empty());
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(builder::normalize_focus(bad), 0.5);
    }
    assert_eq!((builder::normalize_focus(-1.), builder::normalize_focus(2.)), (0., 1.));
}

fn fresh_len(l: &Live) -> usize {
    l.w.playlists["nps"].len()
}

#[test]
fn rapid_filter_changes_skip_superseded_catalogue_searches() {
    let mut l = live("rapid", 240, busy(false));
    let skills = |s: &str, revision| Config { practice_skills: Some(vec![s.to_string()]), keys: [("skills".to_string(), vec![7])].into_iter().collect(), ..configure("skills", revision) };
    l.w.q.put(Task::Configure(Box::new(skills("sv", 1))));
    l.w.q.put(Task::Configure(Box::new(skills("!sv", 2))));
    let requested = l.w.local_request;
    let (first, second) = (l.w.q.get(Duration::ZERO).unwrap(), l.w.q.get(Duration::ZERO).unwrap());
    let (Task::Configure(first), Task::Configure(second)) = (first, second) else { panic!() };
    l.w.t_configure(*first).unwrap();
    assert_eq!((l.w.local_request, pools(&l).len()), (requested, 0));
    l.w.t_configure(*second).unwrap();
    assert_eq!(l.w.local_request, requested + 1);
    assert_eq!(pools(&l).len(), 1);
    assert_eq!((l.w.practice_skills.clone(), l.w.revision), (vec!["!sv".to_string()], 2));
}

#[test]
fn pp_maps_mix_into_the_nps_list_only_when_on_and_stay_pp_rows() {
    let mut l = comfortable(live("mix", 240, busy(false)));
    let last = |l: &Live| pools(l).pop().unwrap();
    l.w.publish(None).unwrap();
    assert!(last(&l).iter().all(|c| c.purpose != "nps_mix"));
    log(&l.world.db, "offer", Some("md5:x"), Some(now() - 300.), &json!({"mode": "pp"})).unwrap();
    log(&l.world.db, "offer", Some("sha:n9"), Some(now() - 200.), &json!({"mode": "nps"})).unwrap();
    l.w.session_cache = None;
    let mix = PpMix { on: true, every: 4, chance: 0., ..PpMix::default() };
    l.w.t_configure(Config { pp_mix: Some(mix), ..configure("nps", 1) }).unwrap();
    let shown = last(&l);
    let places: Vec<usize> = shown.iter().enumerate().filter(|(_, c)| c.purpose == "nps_mix").map(|(i, _)| i).collect();
    assert_eq!(places[0], 2, "one NPS pick since the last PP offer: after two more");
    let mixed = shown[2].clone();
    assert!(mixed.gain.is_some());
    // A refresh keeps it a PP row with its details.
    l.w.publish(None).unwrap();
    let again = last(&l);
    assert!(again.iter().any(|c| c.purpose == "nps_mix" && c.gain.is_some()));
    l.w.open(mixed, "nps", "list", Some(done()), Some(now()), 0, false).unwrap();
    let info = events(&l, "offer").pop().unwrap().1;
    assert_eq!((info["mode"].as_str(), info["purpose"].as_str()), (Some("pp"), Some("nps_mix")));
}

/// User 2026-12-12: Kairikou came at HT +5pp 74 % while NM gave +40pp 83 %; the mix should show the biggest gains past its bars.
#[test]
fn the_mix_takes_each_maps_biggest_gain_past_its_bars_biggest_first() {
    let mut l = comfortable(live("mixgain", 240, busy(false)));
    l.w.t_configure(Config { pp_mix: Some(PpMix { on: true, every: 2, min_gain: 0., chance: 0., ht_chance: 0. }), ..configure("nps", 1) }).unwrap();
    let n = l.w.session().unwrap();
    let keys = l.w.keys["nps"].clone();
    let all = l.w.pp_scored(&keys, &n).unwrap();
    let rows = l.w.pp_rows("nps", &n).unwrap();
    assert!(!rows.is_empty() && rows.windows(2).all(|w| w[0].gain >= w[1].gain), "biggest gains first");
    let mut bids = HashSet::new();
    for r in &rows {
        assert!(bids.insert(r.bid), "one row per map");
        let most = all.iter().filter(|c| c.bid == r.bid && c.ranked).map(|c| c.gain.unwrap_or(0.)).fold(0., f64::max);
        assert_eq!(r.gain.unwrap_or(0.), most, "its rate with the biggest gain");
    }
}

#[test]
fn a_pp_row_in_a_skills_list_carries_the_lists_skill_selection() {
    let mut l = comfortable(live("mixskills", 240, busy(false)));
    log(&l.world.db, "offer", Some("md5:x"), Some(now() - 900.), &json!({"mode": "pp"})).unwrap();
    l.w.session_cache = None;
    let mix = PpMix { on: true, every: 4, chance: 0., ..PpMix::default() };
    l.w.t_configure(Config { skills_mix: Some(mix), practice_skills: Some(vec!["chordjack".into()]), ..configure("skills", 1) }).unwrap();
    let row = pools(&l).pop().unwrap().into_iter().find(|c| c.purpose == "nps_mix").expect("a PP row");
    assert_eq!(row.practice_skills, vec!["chordjack".to_string()]);
}

#[test]
fn a_due_pp_row_reaches_the_top_when_no_map_was_offered_yet() {
    // Aegleseeker (2026-11-15): the queue's first row was kept in front of the PP row after every play, so Next never took it.
    let mut l = comfortable(live("due", 240, busy(false)));
    log(&l.world.db, "offer", Some("md5:x"), Some(now() - 900.), &json!({"mode": "pp"})).unwrap();
    for i in 0..5 {
        log(&l.world.db, "offer", Some(&format!("sha:n{i}")), Some(now() - 800. + 100. * f64::from(i)), &json!({"mode": "nps"})).unwrap();
    }
    l.w.session_cache = None;
    let mix = PpMix { on: true, every: 4, chance: 0., ..PpMix::default() };
    l.w.t_configure(Config { pp_mix: Some(mix), ..configure("nps", 1) }).unwrap();
    assert_eq!(pools(&l).pop().unwrap()[0].purpose, "nps_mix", "five NPS offers since the last PP one: the PP row is next");
}

#[test]
fn the_replay_catch_up_runs_with_queued_work_but_not_during_gameplay() {
    let playing = Arc::new(AtomicBool::new(true));
    let flag = playing.clone();
    let mut l = live("replay", 30, Arc::new(move || flag.load(Ordering::Relaxed)));
    let past = Instant::now() - Duration::from_secs(1);
    l.w.replay_due = Some(past);
    l.w.q.put(Task::Tracking);
    l.w.catch_up_replays();
    assert_eq!(l.w.replay_due, Some(past));
    playing.store(false, Ordering::Relaxed);
    l.w.catch_up_replays();
    assert_eq!(l.w.replay_due, None);
    let end = Instant::now() + Duration::from_secs(10);
    let mut seen = false;
    while !seen && Instant::now() < end {
        seen = matches!(l.w.q.get(Duration::from_millis(50)), Some(Task::ReplayDone { .. }));
    }
    assert!(seen);
}

#[test]
fn a_post_play_rebuild_waits_for_a_selection_and_yields_to_it() {
    let mut l = live("yield", 240, busy(false));
    l.w.refresh_later();
    l.w.refresh_later(); // coalesced
    l.w.q.put(Task::Tracking);
    l.w.q.put(selected(""));
    let names: Vec<&str> = std::iter::from_fn(|| l.w.q.get(Duration::ZERO)).map(|t| match t {
        Task::FeatureReady { .. } => "selected",
        Task::Refresh => "refresh",
        _ => "other",
    }).collect();
    assert_eq!(names, ["selected", "other", "refresh"]);
    l.w.q.put(Task::Tracking);
    l.w.q.put(selected(""));
    l.w.yield_urgent(); // inside a rebuild: only the selection runs
    assert!(matches!(l.w.q.get(Duration::ZERO), Some(Task::Tracking)));
    assert!(l.w.q.get(Duration::ZERO).is_none());
}

#[test]
fn a_selection_runs_while_an_analysis_is_still_working() {
    let mut l = live("during", 0, busy(false));
    let q = l.w.q.clone();
    let taken = l.w.while_urgent(|| {
        q.put(Task::Tracking);
        q.put(selected(""));
        let end = Instant::now() + Duration::from_secs(20);
        while !q.lanes.lock().unwrap()[0].is_empty() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(5));
        }
        q.lanes.lock().unwrap()[0].is_empty()
    });
    assert!(taken, "the selection ran before the analysis ended");
    assert!(matches!(l.w.q.get(Duration::ZERO), Some(Task::Tracking)), "other work waits for the rebuild");
}

#[test]
fn the_first_run_learns_the_level_before_suggesting() {
    let mut l = live("first", 0, busy(false));
    l.w.first_import = true;
    l.w.publish(None).unwrap();
    *l.w.learning.lock().unwrap() = Some("Analysing…".into());
    l.w.first_import = false;
    l.w.publish(None).unwrap();
    assert!(pools(&l).is_empty(), "the reason, not 4K Beginner maps");
    *l.w.learning.lock().unwrap() = None;
    l.w.first_import = true;
    l.w.t_imported(Some(ms_data::imports::Imported { user_id: None, seen: 0, new: 11049, installed: 52988, stable_loss: None, changed: true }), 0, true, None).unwrap();
    assert!(!l.w.first_import);
    assert!(l.w.refit_running, "the import restarts the fit");
    assert!(l.w.jobs.filling.load(Ordering::SeqCst), "and the analysis of the played charts");
}

fn file(l: &Live, i: usize) -> String {
    let p = l.world.dir.join(format!("chart{i}.osu"));
    std::fs::write(&p, chart_bytes(i)).unwrap();
    p.to_string_lossy().into_owned()
}

#[test]
fn a_start_keeps_its_displayed_difficulty_forecast_and_actual_rate() {
    let mut l = live("start", 240, busy(false));
    let (path, sha) = (file(&l, 5), l.world.charts[5].0.clone());
    l.w.t_start(&json!({"sha": sha, "path": path, "rate": 1., "mods": [], "t": 100.})).unwrap();
    let saved = events(&l, "start").remove(0).1;
    let forecast = &saved["accuracy_forecast"];
    assert!(saved["difficulty"].as_f64().unwrap() > 0. && saved["rate"] == 1. && saved["expected"].as_f64().unwrap() > 0.);
    assert_eq!((forecast["target"].as_str(), forecast["kind"].as_str()), (Some("native_displayed_lazer"), Some("usual_range")));
    assert_eq!((forecast["sha256"].as_str(), forecast["md5"].as_str()), (Some(sha.as_str()), Some(l.world.charts[5].1.as_str())));
    assert_eq!(forecast["mid"], saved["expected"]);
    assert_eq!((saved["calculator"].as_str(), saved["predictor"].as_str()), (Some(CALC_ID), Some(PREDICTOR_ID)));
    assert_eq!(saved["expected_lo"], forecast["lo"]);
    assert!(saved["display_mu"].as_f64().is_some() && saved["mu"] != saved["display_mu"]);
    // A rate with no analysis has no pre-play estimate.
    l.w.t_start(&json!({"sha": sha, "path": path, "rate": 0.78, "mods": [{"acronym": "HT", "settings": {"speed_change": 0.78}}], "t": 101.})).unwrap();
    let missing = events(&l, "start").remove(1).1;
    assert!(missing["difficulty"].is_null() && missing["expected"].is_null());
    assert_eq!(missing["rate"], 0.78);
}

#[test]
fn an_updated_map_keeps_its_offer_link_without_reusing_the_old_revision() {
    let mut l = live("updated", 240, busy(false));
    let list = fresh_list(&mut l);
    let offered = Pick { bid: Some(1123210), rate: 1.25, var: "DT 1.25×".into(), purpose: "nps".into(), ..list[0].clone() };
    l.w.open(offered.clone(), "nps", "list", Some(done()), None, 0, false).unwrap();
    let path = l.world.dir.join("updated.osu");
    let text = "osu file format v14\n[Metadata]\nArtist:Artist\nTitle:Updated\nVersion:Hard\nBeatmapID:1123210\n";
    std::fs::write(&path, text).unwrap();
    let (sha, md5) = hashes(text.as_bytes());
    let dt = vec![json!({"acronym": "DT", "settings": {"speed_change": 1.25}})];
    l.w.t_selected(Some(path.clone()), Some(1.25), Some(dt.clone())).unwrap();
    let message = l.rx.try_iter().find_map(|m| if let Out::Target { msg, .. } = m { (msg.contains("chart selected")).then_some(msg) } else { None }).unwrap();
    assert!(message.contains("updated chart selected"), "{message}");
    let (beatmap, info): (String, String) = l.world.db.query_row("SELECT beatmap, info FROM events WHERE kind='selected'", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
    assert_eq!(beatmap, format!("md5:{md5}"));
    assert_eq!(serde_json::from_str::<Value>(&info).unwrap()["offered_revision"].as_str(), offered.identity().as_deref());
    l.w.t_start(&json!({"sha": sha, "path": path, "rate": 1.25, "mods": dt, "t": now()})).unwrap();
    let start = events(&l, "start").remove(0).1;
    assert!(start["offer_id"].as_i64().is_some());
    assert_eq!(start["purpose"], "nps");
    assert_eq!((start["sha"].as_str(), start["md5"].as_str()), (Some(sha.as_str()), Some(md5.as_str())));
    assert_eq!(start["offered_accuracy"].as_f64(), Some(offered.pred.acc_mid));
    assert!(!same_map(&offered, Some("different"), None, Some(-1)) && !same_map(&offered, Some("different"), None, Some(123)));
}

#[test]
fn an_offer_logs_the_forecast_it_was_opened_with() {
    // An opened pick is aimed at the target again (user 2026-11-30: a list's rate and forecast date from when it was built), so
    // the offer logs the aimed rate and forecast, never the list's older ones.
    let mut l = live("forecast", 240, busy(false));
    let list = fresh_list(&mut l);
    l.w.t_open(Box::new(list[1].clone()), Some("nps".into()), Some(l.w.revision.wrapping_sub(1)), Some(done()), Some(1990.), 0).unwrap();
    let (t, saved) = events(&l, "offer").remove(0);
    assert_eq!(t, 1990.);
    let mut aimed = list[1].clone();
    l.w.aim(&mut aimed, "nps").unwrap();
    assert_eq!((saved["rate"].as_f64(), saved["accuracy_forecast"]["rate"].as_f64()), (Some(aimed.rate), Some(aimed.rate)));
    assert_eq!(saved["accuracy"].as_f64(), Some(aimed.pred.acc_mid));
    assert_eq!(saved["accuracy_forecast"]["mid"].as_f64(), Some(aimed.pred.acc_mid));
    assert!(saved["accuracy_forecast_recorded_at"].as_f64().unwrap() > 1990.);
    assert_eq!(saved["calculator"].as_str(), Some(CALC_ID));
}

#[test]
fn a_live_result_reads_its_chart_and_keeps_its_metadata_fresh() {
    let mut l = live("score", 240, busy(false));
    let (path, sha) = (file(&l, 2), l.world.charts[2].0.clone());
    l.world.db.execute("UPDATE installed SET title='Renamed' WHERE sha256=?", [&sha]).unwrap();
    let score = json!({"sha256": sha, "score": 123, "hits": {"geki": 100}, "mods_list": [], "rate": 1., "played": "2026-09-28T12:00:00Z"});
    l.w.t_score(&score, Path::new(&path), true, None).unwrap();
    let bid: i64 = l.world.db.query_row("SELECT beatmap_id FROM scores WHERE sha256=? AND src='live'", [&sha], |r| r.get(0)).unwrap();
    assert_eq!(bid, 1002);
    assert!(l.rx.try_iter().any(|m| matches!(m, Out::Result(v) if v.title.contains("Renamed"))));
}

/// One builder run to its publication (or the end of the request).
fn built(l: &mut Live, mode: &str, setup: impl FnOnce(&mut Builder)) -> (Builder, Vec<Update>) {
    let r = l.w.request_of(mode).unwrap();
    let mut b = Builder::new(l.w.store.clone(), l.w.rec.as_ref().unwrap().prm.clone());
    let (out, stop) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicBool::new(false)));
    let (o, s) = (out.clone(), stop.clone());
    b.emit = Arc::new(move |u: Update| {
        s.store(matches!(&u, Update::Ready(p) if !p.candidates.items.is_empty()), Ordering::Relaxed); // the request's one list
        o.lock().unwrap().push(u);
    });
    let s = stop;
    b.wanted = Arc::new(move || s.load(Ordering::Relaxed));
    setup(&mut b);
    b.build(&l.world.db, &r).unwrap();
    let updates = std::mem::take(&mut *out.lock().unwrap());
    (b, updates)
}

fn last_ready(updates: &[Update]) -> &Published {
    updates.iter().rev().find_map(|u| if let Update::Ready(p) = u { Some(p) } else { None }).expect("a publication")
}

#[test]
fn the_builder_works_only_for_the_active_list() {
    let mut l = live("active", 240, busy(false));
    let (_, none) = built(&mut l, "pp", |_| {});
    assert!(none.is_empty(), "PP never waits for an invisible tab");
    let (_, skills) = built(&mut l, "skills", |_| {});
    assert_eq!(last_ready(&skills).mode, "skills");
    let (_, nps) = built(&mut l, "nps", |_| {});
    assert_eq!(last_ready(&nps).mode, "nps");
}

/// G835LX 2026-12-23: the list after a play read the store twice while the worker waited to write an aimed rate; both stopped for good.
#[test]
fn a_repeated_list_is_published_beside_a_waiting_writer() {
    let mut l = live("writer", 240, busy(false));
    let (mut b, _) = built(&mut l, "nps", |_| {});
    let (r, store, path) = (l.w.request_of("nps").unwrap(), l.w.store.clone(), l.w.db_path.clone());
    b.wanted = Arc::new(|| false);
    b.build(&l.world.db, &r).unwrap(); // the whole request, so the next one is the same list again
    let (over, done) = (Arc::new(AtomicBool::new(false)), std::sync::mpsc::channel());
    let stop = over.clone();
    std::thread::spawn(move || while !stop.load(Ordering::Relaxed) {
        drop(store.write().unwrap());
    });
    std::thread::spawn(move || {
        let db = ms_data::store::connect(&path).unwrap();
        for _ in 0..200 {
            let shown = Arc::new(AtomicBool::new(false));
            let published = shown.clone();
            b.emit = Arc::new(move |u: Update| if matches!(u, Update::Ready(_)) { published.store(true, Ordering::Relaxed) });
            b.wanted = Arc::new(move || shown.load(Ordering::Relaxed));
            b.build(&db, &r).unwrap();
        }
        done.0.send(()).unwrap();
    });
    let finished = done.1.recv_timeout(Duration::from_secs(120));
    over.store(true, Ordering::Relaxed);
    assert!(finished.is_ok(), "the builder and the writer wait for each other");
}

/// The list after a play stands on the scoring behind the one before it, but the played chart; the next one is one play further.
#[test]
fn a_list_after_a_play_starts_from_the_last_scoring() {
    let mut l = live("scored", 240, busy(false));
    let (mut b, _) = built(&mut l, "nps", |_| {});
    b.wanted = Arc::new(|| false);
    let first = l.w.request_of("nps").unwrap();
    let played = l.w.states["nps"].catalog.values().next().unwrap().clone();
    let (tables, key) = (first.tables_for.clone(), played.md5.clone().unwrap());
    let after = crate::builder::Request { tables_for: Arc::new(move |k| {
        let mut t = tables(k);
        t.by_keys.values_mut().for_each(|s| s.session += 0.05);
        t.charts.insert(key.clone(), Default::default());
        t
    }), ..first.clone() };
    let mut list = |r: &crate::builder::Request| -> std::collections::HashMap<(String, u64), f64> {
        let out = Arc::new(Mutex::new(Vec::new()));
        let o = out.clone();
        b.emit = Arc::new(move |u: Update| if let Update::Ready(p) = u { o.lock().unwrap().push(p) });
        b.build(&l.world.db, r).unwrap();
        let lists = std::mem::take(&mut *out.lock().unwrap());
        assert_eq!(lists.len(), 1);
        lists[0].candidates.items.iter().map(|c| ((c.sha.clone(), c.rate.to_bits()), c.acc_mid)).collect()
    };
    list(&first); // the whole library analysed
    let (before, at_once, next) = (list(&first), list(&after), list(&after));
    let same = |a: &std::collections::HashMap<(String, u64), f64>, b: &std::collections::HashMap<(String, u64), f64>, own: bool| a.iter().filter(|(k, _)| (k.0 == played.sha256) == own).all(|(k, v)| b.get(k) == Some(v));
    assert!(before.len() > 10 && same(&at_once, &before, false), "the rest of the library waits for the scoring behind the list");
    assert!(!same(&at_once, &before, true) || before.keys().all(|k| k.0 != played.sha256), "the played chart is scored under the session as it is");
    assert!(!same(&next, &before, false), "the next list is one play further");
}

#[test]
fn only_analysed_rates_are_offered_and_a_broken_chart_counts_as_done() {
    let mut l = live("rates", 240, busy(false));
    let broken = "b".repeat(64);
    let path = ms_data::paths::local_file(&broken, &sandbox()).unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "not a chart").unwrap();
    l.world.db.execute("INSERT OR REPLACE INTO installed VALUES (?,5000,5000,'broken',1,7,8,180,'broken','a','v')", [&broken]).unwrap();
    let (_, updates) = built(&mut l, "nps", |_| {});
    let p = last_ready(&updates);
    assert_eq!((p.total, p.failed), (25, 1));
    let store = l.w.store.read().unwrap();
    let refs = p.candidates.restart_refs();
    assert!(!refs.is_empty());
    for (sha, rate) in refs {
        assert!(store.has_rate(&sha, rate), "{sha} {rate}");
        assert!((ms_model::predict::MIN_RATE..=ms_model::predict::MAX_RATE).contains(&rate));
    }
}

#[test]
fn a_one_rate_range_offers_only_that_rate() {
    let mut l = live("one-rate", 240, busy(false));
    l.w.rates.insert("nps", (1., 1.));
    let (_, updates) = built(&mut l, "nps", |_| {});
    let refs = last_ready(&updates).candidates.restart_refs();
    assert!(!refs.is_empty());
    assert!(refs.iter().all(|(_, rate)| *rate == 1.), "{refs:?}");
    // The fixture's charts are analysed at 1.00× only: a range above it keeps them all out.
    l.w.rates.insert("nps", (1.05, 1.5));
    let (_, updates) = built(&mut l, "nps", |_| {});
    assert!(last_ready(&updates).candidates.restart_refs().iter().all(|(_, rate)| *rate >= 1.05));
}

#[test]
fn a_restart_keeps_the_saved_lists_converts() {
    let mut l = live("restart-converts", 240, busy(false));
    let saved = l.w.states["nps"].catalog.keys().next().unwrap().clone();
    let rec = l.w.rec.as_mut().unwrap();
    rec.r.installed = Arc::new(rec.r.installed.iter().filter(|(_, i)| i.sha256 != saved).map(|(k, i)| (k.clone(), i.clone())).collect()); // a convert has no library row
    l.world.db.execute("INSERT INTO converts VALUES ('src',7,?,4,?,'m','A','T','V','C',5,NULL,8,90,1,0)", rusqlite::params![ms_convert::CONVERTER_ID, saved]).unwrap();
    l.world.db.execute("INSERT OR IGNORE INTO installed(sha256, keys) VALUES ('src', 4)", []).unwrap(); // its source is in the library
    l.w.converts.get_mut("nps").unwrap().insert(7, Setting { on: true, sources: vec![4], often: 0.5, weighted: true });
    l.w.restored.clear();
    l.w.restore_local("nps").unwrap();
    assert_eq!(l.w.states["nps"].catalog[&saved].convert_of.as_deref(), Some("src"));
}

#[test]
fn a_filter_nothing_matches_offers_nothing() {
    let mut l = live("filter", 240, busy(false));
    l.w.practice_skills = vec!["sv".into()];
    let (_, updates) = built(&mut l, "skills", |_| {});
    assert!(last_ready(&updates).candidates.restart_refs().is_empty());
}

#[test]
fn a_request_publishes_its_list_once() {
    let mut l = live("once", 240, busy(false));
    let r = l.w.request_of("nps").unwrap();
    let mut b = Builder::new(l.w.store.clone(), l.w.rec.as_ref().unwrap().prm.clone());
    let out = Arc::new(Mutex::new(Vec::new()));
    let o = out.clone();
    b.emit = Arc::new(move |u: Update| o.lock().unwrap().push(u));
    b.build(&l.world.db, &r).unwrap(); // to the end: the whole library analysed
    let lists = out.lock().unwrap().iter().filter(|u| matches!(u, Update::Ready(_))).count();
    assert_eq!(lists, 1, "one publication per request; analysis after it reports progress only");
}

#[test]
fn a_newer_request_ends_the_running_build_and_gameplay_pauses_it() {
    let mut l = live("interrupt", 240, busy(false));
    let (_, none) = built(&mut l, "nps", |b| b.wanted = Arc::new(|| true));
    assert!(none.iter().all(|u| !matches!(u, Update::Ready(_))), "superseded at once: no publication");
    let (_, paused) = built(&mut l, "nps", |b| {
        b.busy = Arc::new(|| true);
        let start = Instant::now();
        b.wanted = Arc::new(move || start.elapsed() > Duration::from_millis(100));
    });
    assert!(paused.iter().all(|u| !matches!(u, Update::Ready(_))), "gameplay holds the analysis");
    let (_, whole) = built(&mut l, "nps", |_| {});
    assert!(!last_ready(&whole).candidates.restart_refs().is_empty(), "the next request still completes");
}

#[test]
fn the_next_pick_is_offered_at_its_target_rate() {
    let mut l = live("aim", 240, busy(false));
    let shown = fresh_list(&mut l);
    let prepared = l.w.prepared("nps").1;
    let before = prepared.list.items[prepared.find(&shown[0].identity().unwrap()).unwrap()].clone(); // as the list was built: not aimed
    let n = l.w.session().unwrap();
    let target = l.w.rec.as_ref().unwrap().model().central_target(n.target, n.view.warm_flag);
    let head = &shown[0];
    assert_eq!(head.sha, l.w.playlists["nps"][0].sha);
    let (off, was) = ((head.pred.acc_mid - target).abs(), (before.acc_mid - target).abs());
    assert!(was > ms_model::predict::ACC_TOL, "the fixture's head was already on target: {was}");
    // the chart's rating can step over the target between two rates: then neither neighbour is nearer
    let nearest = || [head.rate - 0.01, head.rate + 0.01].map(|r| ms_calc::py::round_digits(r, 2)).into_iter().all(|r| {
        let f = l.w.store.read().unwrap().feats(head.sha.as_ref().unwrap(), r).expect("aim analysed both neighbours");
        let e = l.w.rec.as_ref().unwrap().expected(&l.w.db, &f, head.sha.as_ref().unwrap(), head.md5.as_ref().unwrap(), head.bid, r, &n, None).unwrap();
        (e.shown.acc_mid - target).abs() >= off
    });
    assert!(off < was && (off <= ms_model::predict::ACC_TOL || nearest()), "head at {:.2}× predicts {:.4}, target {target:.4} (was {:.2}×)", head.rate, head.pred.acc_mid, before.rate);
    assert_eq!(head.var, crate::catalog::rate_label(head.rate));
}

/// User 2026-12-10: each chart is scored once, at its own target: the keymode's own range (94.5–95.5 %, where the
/// fixture's maps read at 1.0×), not the main 90 %, each row at its own draw. A second keymode gives the first its share row.
#[test]
fn each_row_is_listed_at_its_own_target() {
    let mut l = live("targets", 240, busy(false));
    let range = (0.945, 0.955);
    l.w.acc_targets.insert("nps", (0.9, 0.9));
    let keys = l.w.keys["nps"].clone();
    l.w.key_targets.insert("nps", keys.iter().map(|&k| (k, range)).collect());
    l.w.keys.get_mut("nps").unwrap().push(if keys.contains(&4) { 10 } else { 4 });
    l.w.restored.remove("nps");
    l.w.restore_local("nps").unwrap();
    let shown = fresh_list(&mut l);
    let model = l.w.rec.as_ref().unwrap().model();
    let rows: Vec<&Pick> = shown.iter().filter(|c| c.purpose != "nps_mix" && c.purpose != "warmup" && !c.learning).collect();
    assert!(rows.len() >= 3, "{} rows", rows.len());
    let goals: HashSet<String> = rows.iter().map(|c| format!("{:.4}", c.target.unwrap())).collect();
    assert!(goals.len() > 1, "a draw per chart, not one value: {goals:?}");
    for c in rows {
        let goal = c.target.unwrap();
        assert!((range.0..=range.1).contains(&goal), "{goal} outside the keymode's own range");
        assert!(model.eligible(&c.pred, goal), "{:.2}× predicts {:.4} for {goal:.4}", c.rate, c.pred.acc_mid);
    }
}

#[test]
fn after_a_play_only_the_current_pick_re_aims_its_rate_at_the_target() {
    let mut l = live("reaim", 240, busy(false));
    let list = fresh_list(&mut l);
    // 0.3× faster: the fixture's 1.0× picks sit above the target, so a smaller step can land on it
    let mut pick = list.iter().find(|c| c.rate + 0.3 <= builder::DEFAULT_RATES.1).cloned().expect("a pick with room to speed up");
    pick.rate = ((pick.rate + 0.3) * 100.).round() / 100.; // an offer the newest results no longer support
    pick.var = crate::catalog::rate_label(pick.rate);
    l.w.target = Some(Box::new(pick.clone()));
    l.w.targets.insert("nps".into(), Box::new(pick.clone()));
    let rest = l.w.playlists["nps"].iter().map(|c| (c.identity(), c.rate)).collect::<Vec<_>>();
    l.w.retarget(Some((pick.sha.as_deref().unwrap(), pick.md5.as_deref(), pick.bid))).unwrap();
    assert_eq!(l.w.target.as_ref().unwrap().rate, pick.rate, "the map just played keeps its pick");
    l.w.retarget(None).unwrap();
    let n = l.w.session().unwrap();
    let target = l.w.rec.as_ref().unwrap().model().central_target(n.target, n.view.warm_flag);
    let now = l.w.target.clone().unwrap();
    assert_ne!(now.rate, pick.rate);
    assert!((now.pred.acc_mid - target).abs() <= 0.002, "{:.2}× predicts {:.4}, target {target:.4}", now.rate, now.pred.acc_mid);
    let (sha, md5) = (now.sha.clone().unwrap(), now.md5.clone().unwrap_or_default());
    for r in [now.rate - 0.01, now.rate + 0.01].map(|r| (r * 100.).round() / 100.) {
        let e = l.w.rec.as_mut().unwrap().expectation(&l.world.db, &sha, &md5, r, &n).unwrap().expect("the neighbours were analysed");
        assert!((e.0.shown.acc_mid - target).abs() >= (now.pred.acc_mid - target).abs(), "{r:.2}× is nearer the target than the pick's {:.2}×", now.rate);
    }
    assert_eq!(now.var, crate::catalog::rate_label(now.rate));
    assert_eq!(l.w.targets["nps"].rate, now.rate);
    assert!(l.rx.try_iter().any(|m| matches!(m, Out::Target { c: Some(c), .. } if c.rate == now.rate)));
    assert_eq!(l.w.playlists["nps"].iter().map(|c| (c.identity(), c.rate)).collect::<Vec<_>>(), rest, "the rest of the list keeps its offers");
}

/// User 2026-11-30: Next opened the list's 1.19× (~96.0 % when the list was built), 94.0 % by the time it was picked.
#[test]
fn a_pick_the_window_already_opened_is_re_aimed_with_the_newest_results() {
    let mut l = live("opened", 240, busy(false));
    let list = fresh_list(&mut l);
    let mut pick = list.iter().find(|c| c.rate + 0.3 <= builder::DEFAULT_RATES.1).cloned().expect("a pick with room to speed up");
    pick.rate = ((pick.rate + 0.3) * 100.).round() / 100.; // a list rate the newest results no longer support
    pick.var = crate::catalog::rate_label(pick.rate);
    pick.f = None; // a row restored from the list's cache after a restart (user 2026-11-30: Bookmaker kept its old 1.04×)
    let sent = Done { copy: None, msg: String::new(), sent: true, unavailable: false };
    l.w.t_next(false, Some("nps".into()), None, Some(Box::new(pick.clone())), Some(sent), None, l.w.selection_id + 1).unwrap();
    let n = l.w.session().unwrap();
    let target = l.w.rec.as_ref().unwrap().model().central_target(n.target, n.view.warm_flag);
    let now = l.w.target.clone().unwrap();
    assert_ne!(now.rate, pick.rate);
    assert!((now.pred.acc_mid - target).abs() <= 0.002, "{:.2}× predicts {:.4}, target {target:.4}", now.rate, now.pred.acc_mid);
}

#[test]
fn a_closed_playlist_window_builds_and_publishes_nothing() {
    let mut l = live("closed", 240, busy(false));
    let open = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let o = open.clone();
    l.w.h.list_open = Arc::new(move || o.load(std::sync::atomic::Ordering::Relaxed));
    l.w.request_nps();
    l.w.publish(None).unwrap();
    assert!(l.w.slot.request.lock().unwrap().is_none());
    assert!(pools(&l).is_empty());
    open.store(true, std::sync::atomic::Ordering::Relaxed);
    l.w.request_nps();
    l.w.publish(None).unwrap();
    assert!(l.w.slot.request.lock().unwrap().is_some());
    assert_eq!(pools(&l).len(), 1);
}

#[test]
fn a_menu_convert_is_taken_out_of_the_queue_with_its_own_map_and_the_rest_keep_their_order() {
    let q = Queue::default();
    q.put(Task::Publish);
    q.put(Task::ConvertSelected { path: "a.osu".into(), keys: 7 });
    q.put(Task::Refit);
    let taken = q.take(|t| matches!(t, Task::ConvertSelected { .. }));
    assert!(matches!(taken.as_slice(), [Task::ConvertSelected { path, keys: 7 }] if path.as_os_str() == "a.osu"));
    assert!(matches!(q.get(Duration::ZERO), Some(Task::Publish)));
    assert!(matches!(q.get(Duration::ZERO), Some(Task::Refit)));
}

#[test]
fn inverse_mod_rates_your_maps_under_invert_while_picked_on_lazer() {
    let mut l = live("invert", 240, busy(false));
    l.w.practice_skills = vec![skills::INVERT_MOD.into()];
    l.w.rates.insert("skills", (0.5, 2.)); // this world's charts rate 10+ under Invert, the player 2.5-5: only half speed fits
    let (b, _) = built(&mut l, "skills", |_| {});
    let inverted: Vec<&Arc<Inst>> = b.catalog.values().filter(|i| i.invert_of.is_some()).collect();
    assert!(!inverted.is_empty());
    let mut source = crate::evidence::FeatureSource { public: l.w.rec.as_ref().unwrap().public.clone(), calc: CALC_ID.to_string(), cache: Default::default() };
    let local = crate::catalog::local_shas(&l.world.db).unwrap();
    for i in inverted {
        assert!(local.contains(&i.sha256), "in the library through its source: the list keeps it");
        let src = i.invert_of.as_deref().unwrap();
        assert_eq!(crate::modcharts::find(&l.world.db, src, "IN").unwrap().as_deref(), Some(i.sha256.as_str()));
        assert!(b.catalog[src].invert_of.is_none() && i.md5 != b.catalog[src].md5);
        // rated as played: the source under Invert, counting only as Inverse mod
        let f = source.lookup(&l.world.db, &source.key(&i.sha256, 1.)).unwrap().expect("rated at 1×");
        assert_eq!(f.fget("invert", 0.), 1.);
        assert_eq!(skills::demanded(&f), vec![skills::INVERT_MOD]);
    }
    // osu!stable has no Invert: the entries leave.
    l.w.shown.client = "stable".into();
    let (b, _) = built(&mut l, "skills", |_| {});
    assert!(b.catalog.values().all(|i| i.invert_of.is_none()));
}

#[test]
fn another_playlists_skills_drop_the_held_pool() {
    // user 2026-11-29: switching playlists showed the other playlist's maps, refilled from its pool under the new name
    let mut l = live("switch", 240, busy(false));
    let row = Pick { sha: Some("a".repeat(64)), keys: 7, rate: 1., mode: "skills".into(), ..Pick::default() };
    let skills = |s: &str| Some(vec![s.to_string()]);
    l.w.t_configure(Config { practice_skills: skills("chordjack"), ..configure("skills", 1) }).unwrap();
    l.w.states.insert("skills", ListState { total: 5, ..ListState::default() });
    l.w.playlists.insert("skills", vec![row.clone()]);
    l.w.t_configure(Config { practice_skills: skills("chordjack"), ..configure("skills", 2) }).unwrap();
    assert_eq!(l.w.states["skills"].total, 5, "the same skills keep their pool");
    l.w.t_configure(Config { practice_skills: skills("stream"), ..configure("skills", 3) }).unwrap();
    assert!(l.w.states["skills"].total == 0 && l.w.playlists["skills"].is_empty());
}

#[test]
fn the_stats_pages_build_off_the_worker_and_reach_the_window_when_built() {
    let mut l = live("profile", 240, busy(false));
    l.w.run_task(Task::Profile); // returns at once: the build runs on a thread of its own
    assert!(!l.rx.try_iter().any(|m| matches!(m, Out::Stats(_))));
    let Some(Task::ProfileBuilt { generation, built }) = l.w.q.get(Duration::from_secs(120)) else { panic!("the build hands its pages back") };
    assert!(built.is_ok());
    l.w.run_task(Task::ProfileBuilt { generation, built });
    assert!(l.rx.try_iter().any(|m| matches!(m, Out::Stats(_))));
    l.w.run_task(Task::Stats(true)); // opening Stats reads the built pages, no second build
    assert!(l.rx.try_iter().any(|m| matches!(m, Out::Stats(_))));
    assert!(l.w.profile_building.is_none());
}

#[test]
fn a_start_that_failed_after_an_update_leaves_the_last_fit_alone() {
    let mut l = live("failed-start", 60, busy(false));
    l.w.rec.as_mut().unwrap().r.calc = "previous".into();
    l.w.starting = true;
    l.w.t_started(Err("the population pack is not there".into())).unwrap();
    l.w.t_refit(); // as after an import that found plays
    assert!(!l.w.refit_running, "nothing of this calculator to fit");
    l.w.rec.as_mut().unwrap().r.calc = CALC_ID.into();
    l.w.t_refit();
    assert!(l.w.refit_running);
}
