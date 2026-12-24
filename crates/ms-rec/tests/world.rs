//! The real fit, Stats and worker on a synthetic player.
#[path = "../src/testkit.rs"]
#[allow(dead_code)]
mod testkit;

use ms_data::store::kv_set;
use ms_rec::engine::{Card, Engine};
use ms_rec::worker::{spawn, Config, Hooks, Out, Queue, Task};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use testkit::*;

struct Running {
    q: Arc<Queue>,
    rx: Receiver<Out>,
    halt: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.halt.store(true, Ordering::Relaxed);
        self.q.put(Task::Publish);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Running {
    /// The first message `pick` accepts, within 20 s.
    fn wait<T>(&self, what: &str, mut pick: impl FnMut(Out) -> Option<T>) -> T {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            match self.rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
                Ok(m) => {
                    if let Some(v) = pick(m) {
                        return v;
                    }
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }

    fn card(&self, what: &str, want: impl Fn(&Option<Box<Card>>, &Option<String>) -> bool) -> (Option<Box<Card>>, Option<String>) {
        self.wait(what, |m| match m {
            Out::Card { c, note, .. } if want(&c, &note) => Some((c, note)),
            _ => None,
        })
    }
}

fn run(w: &World, busy: bool) -> Running {
    sandbox();
    let (tx, rx) = channel();
    let tx = Mutex::new(tx);
    let hooks = Hooks { emit: Arc::new(move |m| { let _ = tx.lock().unwrap().send(m); }), busy: Arc::new(move || busy), game: Arc::new(|| false), list_open: Arc::new(|| true) };
    let (q, halt) = (Arc::new(Queue::default()), Arc::new(AtomicBool::new(false)));
    let public = w.public.clone();
    let thread = spawn(move |_| Ok(public), q.clone(), hooks, halt.clone(), w.dir.join("rec.db"));
    Running { q, rx, halt, thread: Some(thread) }
}

#[test]
fn the_ability_number_inverts_the_shared_model_and_the_session_overlay_is_separate() {
    // the Level target lies inside the fixture charts' 3.1–8.0★ (`sloped`'s, 3.3★, under their lowest ★ bin)
    let w = world("ability", |o| 1. - 0.06 * (o / 5.).powi(2), 240);
    let e = engine(&w);
    let profile = ms_rec::stats::build(&ms_rec::stats::Basis::of(&e), &w.db).unwrap();
    let group = |p: &ms_rec::stats::Profile| p.pages[&7].groups["overall"].clone();
    let base = group(&profile).value.unwrap();
    let truth = 5. * ((1. - ms_rec::stats::TARGET) / 0.06).sqrt();
    assert!((base - truth).abs() < 0.02, "{base} {truth}");
    let now = ms_data::store::now();
    let cold = ms_rec::stats::current(&profile, &e.state_at(&w.db, 0.94, now).unwrap(), &e);
    let (current, shown) = (cold.pages[&7].groups["overall"].current.unwrap(), cold.pages[&7].groups["overall"].value.unwrap());
    assert!(current < shown, "{current} {shown}");
    assert_eq!(group(&profile).value, Some(base));
    ms_data::store::log_event(&w.db, "skip_warmup", None, None, &serde_json::json!({})).unwrap();
    let warm = ms_rec::stats::current(&profile, &e.state_at(&w.db, 0.94, ms_data::store::now()).unwrap(), &e);
    assert!((warm.pages[&7].groups["overall"].current.unwrap() - shown).abs() < 1e-6);
}

#[test]
fn on_the_dan_ladder_the_level_is_where_the_dan_songs_cross_their_pass_mark() {
    // Players at 96 % around 7★ and 9★: both inside the 7K Regular ladder, read from its songs, not from their own charts.
    let level = |tag: &str, at: f64| {
        let w = world(tag, move |o| 1. - 0.04 * (o / at).powi(2), 240);
        let g = ms_rec::stats::build(&ms_rec::stats::Basis::of(&engine(&w)), &w.db).unwrap().pages[&7].groups["overall"].clone();
        g.value.unwrap()
    };
    let (low, high) = (level("dan-low", 7.), level("dan-high", 9.));
    let t = ms_rec::dans::tiers("7K Regular").unwrap();
    assert!(t[0].1.exp() < low && low < high && high < t[t.len() - 1].1.exp(), "{low} {high}");
    // The pass mark is 96 % in stable's units, below 96 % displayed in lazer, and a practised song plays better: above
    // the 96 % point of their own charts (7★ and 9★, where the own-charts reading lands).
    assert!(low > 7.15 && high > 9.2, "{low} {high}");
    assert!(!ms_rec::dans::ability(7, high, "overall").unwrap().starts_with("below"));
}

#[test]
fn sparse_and_unmeasured_limits_are_not_numeric_ratings() {
    // ≥ 99.8 % up to the hardest fixture chart (9★) and over every dan song: 95 % sits near 40★, past the ladder's top tier
    // (at 0.0005 it sat near 20★, inside the 7K Regular ladder, where the dan songs measure a level)
    let w = world("sparse", |o| 1. - 0.0001 * (o / 2.).powi(2), 240);
    let profile = ms_rec::stats::build(&ms_rec::stats::Basis::of(&engine(&w)), &w.db).unwrap();
    let g = &profile.pages[&7].groups["overall"];
    assert!(g.value.is_none() && g.extrapolated, "{:?}", g.value);
    assert!(profile.pages[&10].groups["overall"].value.is_none());
    let few = world("few", sloped, 2);
    assert!(ms_rec::stats::build(&ms_rec::stats::Basis::of(&engine(&few)), &few.db).unwrap().pages[&7].groups["overall"].value.is_none());
}

#[test]
fn history_follows_the_monthly_level_and_marks_the_peak() {
    // Seven months of plays, the oldest clearly better than the rest.
    let w = dated("history", 2400, 210., |o, age| { let v = sloped(o); if age > 170. { 1. - (1. - v) * 0.5 } else { v } });
    let e = engine(&w);
    let profile = ms_rec::stats::build(&ms_rec::stats::Basis::of(&e), &w.db).unwrap();
    let page = &profile.pages[&7];
    let now = page.groups["overall"].value.unwrap();
    assert!(page.history.len() >= 2, "{:?}", page.history);
    assert!((page.history.last().unwrap().level - now).abs() < 1e-9);
    let peak = page.peak.unwrap();
    assert_eq!(peak, (page.history[0].month, page.history[0].level));
    assert!(page.history.iter().all(|h| h.near >= 1. && h.plays as f64 >= h.near), "each month counts its plays, the near ones among them");
    assert_eq!(page.history.iter().map(|h| h.plays).sum::<usize>(), 2400, "every play counted in its month");
    assert!(peak.1 > now);
    let shown = ms_rec::stats::current(&profile, &e.state_at(&w.db, 0.94, ms_data::store::now()).unwrap(), &e);
    assert!(!shown.pages[&7].session && shown.pages[&7].peak.unwrap().1 > shown.pages[&7].groups["overall"].value.unwrap());
}

#[test]
fn the_saved_list_is_published_before_the_background_import_can_finish() {
    let w = world("saved", spread, 240);
    let shas = install(&w);
    kv_set(&w.db, "realm_import", &json!({"t": 1})).unwrap();
    // Every installed chart and one unknown: which of them the band offers depends on the calculator, so the check is the set.
    let mut choices: Vec<serde_json::Value> = shas.iter().map(|s| json!([s.0, 1.0])).collect();
    choices.push(json!(["f".repeat(64), 1.0]));
    kv_set(&w.db, "playlist_cache:nps", &json!({"version": 1, "calc": "previous", "choices": choices, "analyzed": shas.len() + 1})).unwrap();
    // busy: the import thread is held for as long as the test runs.
    let r = run(&w, true);
    r.q.put(Task::Configure(Box::new(Config { mode: "nps".into(), revision: 1, ..Config::default() })));
    let saved = r.wait("first list", |m| match m {
        Out::Pool { mode, shown, .. } if mode == "nps" && !shown.is_empty() => Some(shown),
        _ => None,
    });
    assert!(saved.iter().all(|p| shas.iter().any(|s| Some(&s.0) == p.sha.as_ref())), "the unknown chart stays out");
    // Still answers the UI while the import waits.
    r.q.put(Task::History(false));
    r.wait("history", |m| matches!(m, Out::History(_)).then_some(()));
}

#[test]
fn the_card_names_a_pending_rate_a_failure_and_the_mods_it_leaves_out() {
    let w = world("card", sloped, 240);
    let r = run(&w, false);
    let file = w.dir.join("chart.osu");
    std::fs::write(&file, "fixture").unwrap();
    let dt = vec![json!({"acronym": "DT", "settings": {"speed_change": 1.25}})];
    r.wait("started", |m| matches!(m, Out::Status { text, .. } if text.is_empty()).then_some(()));
    let valid = w.dir.join("valid.osu");
    std::fs::write(&valid, chart_bytes(40)).unwrap();
    r.q.put(Task::Selected { path: Some(valid.clone()), rate: Some(1.25), mods: Some(dt.clone()) });
    r.card("pending", |_, n| n.as_deref() == Some("Calculating prediction at 1.25×…"));
    r.q.put(Task::Selected { path: Some(file.clone()), rate: Some(1.25), mods: Some(dt) });
    r.card("failed", |_, n| n.as_deref().is_some_and(|n| n.starts_with("Prediction unavailable at 1.25×: ")));
    r.q.put(Task::Selected { path: Some(file), rate: None, mods: None });
    r.card("unknown", |_, n| n.as_deref().is_some_and(|n| n.contains("Waiting for osu!")));
    // user 2026-11-19: "when auto is on it should still say the expected acc without auto"
    r.q.put(Task::Selected { path: Some(valid), rate: Some(1.), mods: Some(vec![json!({"acronym": "AT"}), json!({"acronym": "HO"})]) });
    let card = r.card("mods", |c, _| c.is_some()).0.unwrap();
    assert_eq!((card.mods.join(" "), card.without.join(" ")), ("HO".to_string(), "AT".to_string()));
}

#[test]
fn the_selected_charts_prediction_is_calculated_during_play() {
    let w = world("during", sloped, 240);
    let r = run(&w, true);
    r.wait("started", |m| matches!(m, Out::Status { text, .. } if text.is_empty()).then_some(()));
    let file = w.dir.join("chart.osu");
    std::fs::write(&file, chart_bytes(30)).unwrap();
    r.q.put(Task::Selected { path: Some(file), rate: Some(1.25), mods: Some(vec![json!({"acronym": "DT", "settings": {"speed_change": 1.25}})]) });
    let (card, _) = r.card("card", |c, _| c.is_some());
    assert_eq!(card.unwrap().keys, 7);
}

#[test]
fn the_library_keeps_only_charts_that_can_be_played() {
    let w = world("library", sloped, 0);
    let shas = install(&w);
    let (present, missing_audio, no_chart) = (&shas[0].0, &shas[1].0, &shas[2].0);
    std::fs::remove_file(ms_data::paths::local_file(no_chart, &sandbox()).unwrap()).unwrap();
    w.db.execute("INSERT INTO installed_local(sha256,audio_sha,audio_required) VALUES (?,'nope',1)", [missing_audio]).unwrap();
    w.db.execute("UPDATE installed SET keys=3 WHERE sha256=?", [&shas[3].0]).unwrap();
    let (found, error) = ms_rec::catalog::library(&w.db, "lazer").unwrap();
    assert!(error.is_empty(), "{error}");
    let found: Vec<&str> = found.iter().map(|i| i.sha256.as_str()).collect();
    assert!(found.contains(&present.as_str()));
    for gone in [missing_audio, no_chart, &shas[3].0] {
        assert!(!found.contains(&gone.as_str()));
    }
}

#[test]
fn a_new_ranked_revision_is_not_hidden_by_its_snapshot_status() {
    use ms_rec::catalog::installed_by_md5;
    let w = world("ranked", sloped, 0);
    install(&w);
    let qualified = w.charts.len() - 1;
    let count = |db: &ms_data::store::Db| {
        let installed = installed_by_md5(db).unwrap();
        ms_rec::ranked::base(&w.public, &[7], &w.dir.join("rec.db")).iter().filter(|v| v.md5 == w.charts[qualified].1 && ms_rec::pp::status(v, &installed).is_some()).count()
    };
    assert_eq!(count(&w.db), 1, "the installed revision says ranked");
    w.db.execute("UPDATE installed SET status=-2 WHERE md5=?", [&w.charts[qualified].1]).unwrap();
    assert_eq!(count(&w.db), 0, "nor is a newer unranked status ignored");
}

#[test]
fn the_card_matches_its_list_entry_and_a_custom_rate_shows_no_pp() {
    let w = world("cardlist", spread, 240);
    let shas = install(&w);
    let mut e = engine(&w);
    e.r.references.insert(7, ms_rec::pp::Reference { comfort: 0.9, ..Default::default() }); // under the fixture's forecasts: a cold session offers above it only
    let n = Arc::new(e.state_at(&w.db, 0.94, ms_data::store::now()).unwrap());
    let rows = e.scorer(&w.db, &[7], &n).run(&w.dir.join("rec.db")).unwrap();
    let c = rows.iter().find(|c| c.rate == 1. && c.gain.unwrap_or(0.) > 0. && shas.iter().any(|s| Some(&s.1) == c.md5.as_ref())).expect("an improvable chart");
    let path = ms_data::paths::local_file(c.sha.as_ref().unwrap(), &sandbox()).unwrap();
    let data = std::fs::read(&path).unwrap();
    let card = e.card(&w.db, &data, c.rate, &n).unwrap().unwrap();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6 * b.abs().max(1.);
    assert!(close(card.acc_mid, c.pred.acc_mid), "{} {}", card.acc_mid, c.pred.acc_mid);
    let (lo, hi, _, gain, chance) = card.pp.unwrap();
    assert!(close(gain, c.gain.unwrap()) && close(chance, c.p_up.unwrap()) && close(lo, c.pp_lo.unwrap()) && close(hi, c.pp_hi.unwrap()));
    // The PP gain comes from the PP target, the shown accuracy from the display target.
    assert!(c.pp_pred.as_ref().unwrap().mu != c.pred.mu);
    let fs = Engine::analyse(&data, 1.2, &e.prm).unwrap();
    e.store(&w.db, c.sha.as_ref().unwrap(), &fs).unwrap();
    // Off the ranked pp the chance is to pass the pp of the top-pp own play, each play at its own rate (user 2026-12-12).
    for (key, rate, acc) in [("beat-a", 1., 0.95), ("beat-b", 1.1, 0.9)] {
        w.db.execute("INSERT INTO scores(key,src,sha256,md5,rate,stats,acc) VALUES (?1,'lazer',?2,?3,?4,'[900,50,10,0,0,0]',?5)", rusqlite::params![key, c.sha, c.md5, rate, acc]).unwrap();
    }
    let custom = e.card(&w.db, &data, 1.2, &n).unwrap().unwrap();
    assert!(!custom.ranked);
    let pp_of = |rate: f64, acc: f64| { let (st, h) = ms_calc::features::stars_at(&data, rate).unwrap(); ms_rec::pp::pp_scale(st, f64::from(h)) * (5. * acc - 4.) };
    let b = custom.beat.unwrap();
    let plays: Vec<(f64, f64)> = w.db.prepare("SELECT COALESCE(rate,1),acc FROM scores WHERE src!='public' AND (sha256=?1 OR md5=?2) AND stats IS NOT NULL AND acc IS NOT NULL").unwrap()
        .query_map(rusqlite::params![c.sha, c.md5], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().map(Result::unwrap).collect();
    let (rate, top) = plays.iter().map(|&(r, a)| (r, pp_of(r, a))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
    assert!(close(b.pp, top) && b.rate == rate, "{} {top}", b.pp);
    assert!((0. ..=1.).contains(&b.chance));
}

/// User 2026-12-06: switching custom playlists "should switch instantly": the playlist switched back to shows its rows at
/// once, before its pool is rebuilt.
#[test]
fn a_playlist_switched_back_to_shows_its_rows_before_the_rebuild() {
    let w = world("parked", spread, 240);
    install(&w);
    let r = run(&w, false);
    let skills = |s: &str| Some(vec![s.to_string()]);
    let config = |revision, s: &str| Task::Configure(Box::new(Config { mode: "skills".into(), revision, practice_skills: skills(s), ..Config::default() }));
    let rows = |m: Out| match m {
        Out::Pool { mode, shown, building, .. } if mode == "skills" => Some((shown.iter().filter_map(|p| p.identity()).collect::<Vec<_>>(), building)),
        _ => None,
    };
    r.q.put(config(1, "stream"));
    let first = r.wait("the stream playlist", |m| rows(m).filter(|(s, building)| !s.is_empty() && !building).map(|x| x.0));
    r.q.put(config(2, "jack"));
    r.wait("the jack playlist", |m| matches!(m, Out::Pool { ref mode, revision: 2, .. } if mode == "skills").then_some(()));
    r.q.put(config(3, "stream"));
    let (back, building) = r.wait("back on stream", |m| match m {
        Out::Pool { revision: 3, .. } => rows(m),
        _ => None,
    });
    assert!(building, "the first list comes before the rebuild");
    assert_eq!(back, first, "its rows, at once");
}

#[test]
fn a_keymode_joining_with_a_playlist_switch_reads_its_stored_analyses() {
    // 4K charts analysed earlier: when 4K joins the catalogue after the 7K list loaded every stored row, the list counts
    // them analysed from their stored rows, not as charts waiting for an analysis.
    let w = world("joining", spread, 240);
    install(&w);
    let root = sandbox();
    for i in 0..6 {
        let (sha, md5) = (format!("{:064x}", 0x4000 + i), format!("{:032x}", 0x4000 + i));
        let path = ms_data::paths::local_file(&sha, &root).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let chart = osu(4, 160. - 12. * i as f64, i);
        std::fs::write(&path, &chart).unwrap();
        let f = ms_calc::features::chart_features(&chart, &[1.], &ms_calc::features::standard_params()).unwrap().remove(0).1;
        w.db.execute("INSERT OR REPLACE INTO feats(key,data) VALUES (?,?)", rusqlite::params![format!("{sha}@1.000|{}", ms_rec::engine::CALC_ID), ms_data::codec::encode(&ms_calc::val::Val::Dict(f))]).unwrap();
        w.db.execute("INSERT OR REPLACE INTO installed VALUES (?,?,?,?,1,4,8,180,?,'a','v')", rusqlite::params![sha, 5000 + i, 5000 + i, md5, format!("four {i}")]).unwrap();
    }
    let r = run(&w, false);
    let config = |revision, keys: i64| Task::Configure(Box::new(Config { mode: "skills".into(), revision, keys: [("skills".to_string(), vec![keys])].into(), ..Config::default() }));
    let built = |revision: u64, keys: i64| move |m: Out| match m {
        Out::Pool { ref mode, revision: v, building: false, progress, ref key_counts, .. } if mode == "skills" && v == revision && key_counts.keys().all(|k| *k == keys) => Some((progress, key_counts.clone())),
        _ => None,
    };
    r.q.put(config(1, 7));
    r.wait("the 7K list", built(1, 7));
    r.q.put(config(2, 4));
    let (progress, counts) = r.wait("the 4K list", built(2, 4));
    assert_eq!((progress, counts), (None, [(4, 6)].into()), "all six analysed");
}
