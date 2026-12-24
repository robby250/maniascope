//! recdata.feats_batch: the stored feature dict of a chart at a rate, from the calculator's result.
use crate::background::background_map;
use crate::chart;
use crate::compute;
use crate::model;
use crate::params::Params;
use crate::py::round_digits;
use crate::val::{Dict, Key, Val};
use serde_json::Value;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

type Slot<T> = Arc<OnceLock<T>>;

/// The last few calculations by key. A caller that finds one running waits for it instead of repeating it.
struct Recent<T> {
    slots: Mutex<VecDeque<(u64, Slot<T>)>>,
    size: usize,
}

impl<T: Clone> Recent<T> {
    const fn new(size: usize) -> Self {
        Recent { slots: Mutex::new(VecDeque::new()), size }
    }

    fn get(&self, key: u64, make: impl FnOnce() -> T) -> T {
        let slot = {
            let mut slots = self.slots.lock().unwrap();
            match slots.iter().find(|s| s.0 == key) {
                Some(s) => s.1.clone(),
                None => {
                    let slot: Slot<T> = Arc::default();
                    slots.push_back((key, slot.clone()));
                    if slots.len() > self.size {
                        slots.pop_front();
                    }
                    slot
                }
            }
        };
        slot.get_or_init(make).clone()
    }
}

static SELECTED: Recent<Result<Arc<Dict>, String>> = Recent::new(4);

/// compute() for the selected chart. The card and the prediction ask for the same analysis at the same moment, from two
/// threads: this is one calculation of it. Batches stay on compute(): they would only churn these slots.
pub fn compute_selected(data: &[u8], parsed: &chart::Chart, rate: f64, sv: bool, prm: &Params) -> Result<Arc<Dict>, String> {
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    (data, rate.to_bits(), sv, prm.id()).hash(&mut hash);
    SELECTED.get(hash.finish(), || compute::compute_card(parsed, rate, sv, prm).map(Arc::new))
}

/// Skills whose share of the overall a chart row stores (`sk`): what Stats, skill picks and the card read.
/// calib/difficulty.json: the frozen chart-only calibration.
pub fn standard_params() -> Params {
    // MS_DIFFICULTY (a path): a calibration candidate in place of the shipped one, as MS_KNOBS for the rules
    let model: Value = match std::env::var("MS_DIFFICULTY") {
        Ok(path) => serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))).expect("a difficulty.json"),
        Err(_) => serde_json::from_str(include_str!("../../../calib/difficulty.json")).expect("difficulty.json"),
    };
    // MS_KNOBS (JSON): rule knobs for a calibration screen (open loop: the old constants re-tuned with each new system). The app
    // never sets it; a screened pack goes to its own MANIASCOPE_REC.
    let knobs = std::env::var("MS_KNOBS").ok().and_then(|k| serde_json::from_str(&k).ok()).unwrap_or(Value::Null);
    Params::new(model, &knobs).expect("difficulty.json parameters")
}

/// The app's one copy of `standard_params`, without the trees' JSON (`Params::lean`): each engine, the per-note model and the
/// card's analysis held their own 95 MB. A calibration that changes `Params::model` takes `standard_params`.
pub fn shared_params() -> Arc<Params> {
    static SHARED: OnceLock<Arc<Params>> = OnceLock::new();
    SHARED.get_or_init(|| Arc::new(standard_params().lean())).clone()
}

/// The calibration a past calculator used: calib/carry.json holds what differs from today's, null for a key it lacked.
pub fn params_of(calc: &str) -> Result<Params, String> {
    fn merge(to: &mut Value, patch: &Value) {
        let (Some(to), Some(patch)) = (to.as_object_mut(), patch.as_object()) else { return };
        for (k, v) in patch {
            match (v.is_object(), to.get_mut(k)) {
                (_, _) if v.is_null() => { to.remove(k); }
                (true, Some(at)) => merge(at, v),
                _ => { to.insert(k.clone(), v.clone()); }
            }
        }
    }
    let patches: Value = serde_json::from_str(include_str!("../../../calib/carry.json")).map_err(|e| e.to_string())?;
    let mut model = standard_params().model;
    merge(&mut model, patches.get(calc).ok_or_else(|| format!("no calibration kept for {calc}"))?);
    Params::new(model, &Value::Null) // today's rules: the calibration differs, the rules can't be rebuilt
}

/// Rows stored under a calibration with display units (score_units, before 2026-11-04) back in rating units.
pub fn restore_feature(f: &mut Dict) {
    if let Some(Val::Dict(pre)) = f.pop("preunit_features") {
        for (k, v) in pre.0 {
            if let Key::S(k) = k {
                f.set(&k, v);
            }
        }
        f.pop("preunit_overall");
    }
}

/// A chart's stored features moved to `after`'s calibration, without its file; None if it doesn't move.
/// `sk`/`stam` are shares of the overall, so they move with it.
///
/// The joint stage reads the chart's per-hand flow, which older rows lack: `flow` finds it. No chart, no joint move.
pub fn recalibrated(f: &Dict, after: &Params, rate: f64, flow: &dyn Fn() -> Option<crate::flow::Flow>) -> Option<Dict> {
    let mut f = f.clone();
    restore_feature(&mut f);
    let keys = f.f("keys") as usize;
    let raw = f.fget("raw_overall", f.f("overall"));
    // The joint stage reads the chart's level: the one under `after`'s rules (it was read before the move, so wide keymodes'
    // carried rows got their level-dependent columns at the old rules' level, 2026-11-04).
    with_joint(&mut f, after, rate, raw, flow);
    // The rating `after` gives, computed, not the stored one times after/before: a fresh analysis matches final_rating to
    // ±1 %, but a row carried several times kept what each older calibration's ratio left behind (10K +.21 log, 2026-11-04).
    let (overall, baseline) = (
        model::final_rating(after, keys, raw, f.dict("execution")) * f.fget("note_factor", 1.),
        model::baseline_rating(after, keys, raw, f.dict("execution")),
    );
    if !overall.is_finite() || overall <= 0. || (overall - f.f("overall")).abs() < 1e-12 {
        return None;
    }
    f.set("overall", overall);
    f.set("baseline_overall", baseline);
    Some(f)
}

/// A chart's rating under `after`'s rules over `before`'s (the chord-rule checks in `calib chordtest`).
pub fn rule_ratio(c: &crate::chart::Chart, rate: f64, before: &Params, after: &Params) -> Option<f64> {
    let overall = |p: &Params| crate::compute::compute(c, rate, true, p).ok()?.dict("scores").map(|s| s.f("overall"));
    Some(overall(after)? / overall(before)?).filter(|r| r.is_finite() && *r > 0.)
}

/// One stored row carried, with its chart when that can be found.
/// A row analysed under other rules (its `rules` stamp; none before 2026-11-05) is analysed again when its chart is found,
/// since a ratio would carry the old skill shares and stamina along. Without its file only the calibration moves and the
/// old stamp stays, so a later carry that finds the file still analyses it. The stamp is per row, not per calculator pair:
/// a row carried without its file once (stable charts until 2026-11-05) sat under each newer calculator's id with the
/// old analysis, which a calculator-level check can't see.
pub fn carried(f: &Dict, after: &Params, rate: f64, chart: &dyn Fn() -> Option<std::rc::Rc<crate::chart::Chart>>) -> Option<Dict> {
    let stale = !matches!(f.get("rules"), Some(Val::Str(s)) if *s == rules_stamp(after));
    let found = if stale { chart() } else { None };
    let Some(c) = found else {
        return recalibrated(f, after, rate, &|| chart().map(|c| crate::flow::flow(&c, rate, &after.k)));
    };
    let res = compute::compute(&c, rate, true, after).ok()?;
    let mut fresh = features_of(&res, after);
    for kept in ["stars", "hits"] { // lazer's own star rating, read from the file's bytes when the row was made
        if let Some(v) = f.get(kept) {
            fresh.set(kept, v.clone());
        }
    }
    Some(fresh)
}

/// [fill, variety] of the chart's rows (notes at one time): fill = mean notes a row over the keys; variety = distinct key sets
/// over the most it could hold (rows, or every non-empty set of the keys). A chart that strikes most keys at once and only a
/// few ways is not patterned (`ms_model` offers it as Mash only). [0, 1] under 20 rows.
pub fn shapes(chart: &chart::Chart) -> [f64; 2] {
    let mut rows: Vec<u64> = Vec::new();
    for (i, &c) in chart.col.iter().enumerate() {
        let bit = 1u64 << c.min(63);
        match rows.last_mut() {
            Some(r) if i > 0 && chart.t[i] == chart.t[i - 1] => *r |= bit,
            _ => rows.push(bit),
        }
    }
    if rows.len() < 20 || chart.keys == 0 {
        return [0., 1.];
    }
    let notes: u32 = rows.iter().map(|r| r.count_ones()).sum();
    let n = rows.len();
    rows.sort_unstable();
    rows.dedup();
    let distinct = rows.len();
    let most = n.min((1usize << chart.keys.min(20)) - 1);
    [notes as f64 / n as f64 / chart.keys as f64, distinct as f64 / most as f64]
}

/// The share of hand-rows (one hand's notes at one time; the middle key of an odd keymode with the left hand) that strike the
/// same keys as that hand's previous row: a hand trilling or jacking one chord. Results on such charts swing twice as wide
/// (plan 2026-11-26 3a: own walk-forward forecasts, z² from .37 to 1.1 above .45; Dance with the devil 10K .62, Sink to the
/// Deep Sea World 10K .95). 0 under 20 rows.
pub fn hand_repeat(chart: &chart::Chart) -> f64 {
    let left: u64 = (1 << chart.keys.div_ceil(2)) - 1;
    let (mut prev, mut rows, mut repeats, mut n) = ([0u64; 2], 0usize, 0usize, 0usize);
    let mut i = 0;
    while i < chart.len() {
        let mut m = 0u64;
        let t = chart.t[i];
        while i < chart.len() && chart.t[i] == t {
            m |= 1 << chart.col[i].min(63);
            i += 1;
        }
        rows += 1;
        for (h, part) in [m & left, m & !left].into_iter().enumerate() {
            if part != 0 {
                n += 1;
                repeats += usize::from(part == prev[h]);
                prev[h] = part;
            }
        }
    }
    if rows < 20 { 0. } else { repeats as f64 / n.max(1) as f64 }
}

/// The rules a row was analysed under: the rule knobs' hash (calibration moves without a new analysis).
pub fn rules_stamp(prm: &Params) -> String {
    prm.rules
        .get_or_init(|| {
            use sha2::Digest;
            let mut knobs = serde_json::to_string(&prm.k.dump()).unwrap_or_default();
            // a row rated with another note model is another analysis
            if prm.k.NOTE_W != 0.0 || prm.k.NOTE_W_TOP != 0.0 {
                knobs += crate::notenet::Pop::id();
            }
            sha2::Sha256::digest(knobs.as_bytes()).iter().take(6).map(|b| format!("{b:02x}")).collect()
        })
        .clone()
}

fn with_joint(f: &mut Dict, after: &Params, rate: f64, raw: f64, flow: &dyn Fn() -> Option<crate::flow::Flow>) {
    let keys = f.f("keys");
    let joint = &after.model["joint"]["modes"][(f.f("keys") as i64).to_string()];
    let length = f.fget("length", 0.);
    let calibration = f.get("calibration_features").map_or_else(Vec::new, Val::list_f);
    let od = f.fget("od", 8.);
    let Some(e) = f.dict_mut("execution").filter(|_| joint.is_object()) else { return };
    let Some(vector) = e.get("residual_vector").map(Val::list_f).filter(|v| !v.is_empty()) else { return };
    let stored = crate::flow::Flow::stored(e);
    // The chart's own flow first: a stored one is from the rules the row was analysed under (the middle key moved 2026-11-03).
    let Some(found) = flow().or(stored) else { return };
    found.store(e);
    e.set("joint_factor", model::joint_shift(joint, after.forest(), keys, &crate::flow::joint_row(&vector, length, raw, rate, found, &crate::flow::extra_inputs(&calibration, e, od))).exp());
}

/// recdata._feats_at for a calculated result.
pub fn features_of(res: &Dict, prm: &Params) -> Dict {
    let demand = res;
    let scores = demand.dict("scores").cloned().unwrap_or_default();
    let o = scores.get("overall").filter(|v| v.truthy()).cloned().unwrap_or(Val::Int(0));
    let overall = o.f();
    let notes = res.get("notes").cloned().unwrap_or(Val::Int(0));
    let mut sk = Dict::new();
    if overall != 0. {
        for k in crate::taxonomy::kept().map(|s| s.name()) {
            if let Some(v) = scores.get(k).filter(|v| v.truthy()) {
                sk.set(k, round_digits(v.f() / overall, 4));
            }
        }
    }
    let mut f = Dict::new();
    f.set("keys", res.get("keys").cloned().unwrap_or(Val::Int(0)));
    f.set("overall", o);
    f.set("od", res.get("od").cloned().unwrap_or(Val::F(0.)));
    // a re-rating (`carried`) keeps them too: the calc 14be → cc36 carry dropped "invert" from 52k Invert charts, which
    // then read as their source's skills (Vibro offered inverted, user 2026-11-21)
    // `note_factor`: what the population's note model did to the ratings (`model::note_correction`); a calibration move
    // without the chart's file keeps it (`recalibrated`)
    // `presence`: how much of the map each skill is (card::presence); `shapes`: its chords' fill and variety (`shapes`);
    // `hand_repeat`: how often a hand re-strikes its last chord (`hand_repeat`); `arm_share`: the notes' mean lag loss at the
    // chart's rating (ArmState), the gap part "arm"
    for kept in ["window_shift", "invert", "note_factor", "note_rating", "note_far", "presence", "shapes", "hand_repeat", "arm_share"] {
        if let Some(v) = res.get(kept) {
            f.set(kept, v.clone());
        }
    }
    f.set("ln", res.f("ln_notes") / notes.f().max(1.));
    f.set("notes", notes);
    f.set("length", res.get("length").cloned().unwrap_or(Val::Int(0)));
    // Sustained share: the stamina rating (minutes-long windows) over the overall, 1 for an unrated chart.
    let stamina = if overall != 0. { scores.fget("stamina", overall) / overall } else { 1. };
    f.set("stam", stamina);
    f.set("sk", Val::Dict(sk));
    // the card's whole-Stream rating as a share of the overall, beside `sk` (the model's inputs and top_skill read every `sk` key)
    for key in [crate::card::STREAM_FAMILY, crate::card::CHORDJACK_CARD] {
        if let Some(v) = scores.get(key).filter(|_| overall != 0.) {
            f.set(key, round_digits(v.f() / overall, 4));
        }
    }
    f.set("description", if res.fget("notes", 0.) >= 2. { crate::card::describe(res, &prm.k).0 } else { "Sparse".to_string() });
    let or_empty = |k: &str| res.get(k).cloned().unwrap_or_else(|| Val::Dict(Dict::new()));
    f.set("endurance", or_empty("endurance"));
    f.set("raw_overall", res.get("raw_overall").cloned().unwrap_or(Val::F(overall)));
    f.set("calibration_features", res.get("calibration_features").cloned().unwrap_or(Val::List(Vec::new())));
    f.set("execution", or_empty("execution"));
    if let Some(s) = res.get("structure").filter(|v| v.truthy()) {
        f.set("nps", s.clone());
    }
    f.set("baseline_overall", demand.get("baseline_overall").cloned().unwrap_or(Val::F(overall)));
    f.set("tech_profile", or_empty("tech_profile"));
    f.set("archetype_profile", or_empty("archetype_profile"));
    f.set("rules", rules_stamp(prm));
    f
}

/// lazer's notes from the hit objects `chart::parse_with_objects` kept, as rosu's own parse reads them (x truncated, a hold's
/// end at least its start, a stable sort by time): lazer's stars without reading the file twice.
pub fn lazer_notes(keys: usize, objects: &[chart::Object]) -> crate::lazer::Notes {
    crate::lazer::Notes::new(keys as f32, objects.iter().map(|&(t, e, x, hold)| (t as f64, (e.max(t) - t) as f64, x as i32 as f32, hold)))
}

/// lazer's notes from rosu's parse of the file (a value the chart doesn't keep whole); None for a file that isn't a mania map.
fn lazer_notes_of(data: &[u8]) -> Option<crate::lazer::Notes> {
    use rosu_pp::model::hit_object::HitObjectKind;
    let map = rosu_pp::Beatmap::from_bytes(data).ok().filter(|m| m.mode == rosu_pp::model::mode::GameMode::Mania)?;
    let objects: Option<Vec<_>> = map.hit_objects.iter().map(|h| match &h.kind {
        HitObjectKind::Circle => Some((h.start_time, 0.0, h.pos.x, false)),
        HitObjectKind::Hold(d) => Some((h.start_time, d.duration, h.pos.x, true)),
        HitObjectKind::Spinner(d) => Some((h.start_time, d.duration, h.pos.x, true)),
        HitObjectKind::Slider(_) => None, // ponytail: a slider in a mania file (never seen) has no stars; port rosu's slider length if one turns up
    }).collect();
    Some(crate::lazer::Notes::new(map.cs, objects?.into_iter()))
}

/// lazer's star rating and hit count of a chart at any rate (the card's pp at a rate the analysis didn't star).
pub fn stars_at(data: &[u8], rate: f64) -> Option<(f64, u32)> {
    Some(lazer_notes_of(data)?.stars(rate))
}

/// {rate: features} of one chart's bytes.
pub fn chart_features(data: &[u8], rates: &[f64], prm: &Params) -> Result<Vec<(f64, Dict)>, String> {
    let layout = std::sync::OnceLock::new();
    features_with(data, rates, prm, &|parsed, rate| {
        let l = layout.get_or_init(|| Arc::new(crate::layout::Layout::new(parsed)));
        compute::compute_stored(parsed, rate, true, Some(l), prm).map(Arc::new)
    })
}

/// chart_features of the selected chart, on the card's calculation.
pub fn selected_features(data: &[u8], rate: f64, prm: &Params) -> Result<Vec<(f64, Dict)>, String> {
    features_with(data, &[rate], prm, &|parsed, rate| compute_selected(data, parsed, rate, true, prm))
}

fn features_with(data: &[u8], rates: &[f64], prm: &Params, calculate: &dyn Fn(&chart::Chart, f64) -> Result<Arc<Dict>, String>) -> Result<Vec<(f64, Dict)>, String> {
    let (parsed, objects) = chart::parse_with_objects(data).map_err(|e| match e {
        chart::ChartError::Chart(m) | chart::ChartError::Value(m) => m,
    })?;
    let mut out = Vec::with_capacity(rates.len());
    for &rate in rates {
        let res = calculate(&parsed, rate)?;
        crate::tick::lap("compute tail");
        let f = features_of(&res, prm);
        crate::tick::lap("features_of");
        out.push((rate, f));
    }
    if out.iter().any(|x| matches!(x.0, r if r == 0.75 || r == 1. || r == 1.5)) {
        if let Some(notes) = objects.map(|o| lazer_notes(parsed.keys, &o)).or_else(|| lazer_notes_of(data)) {
            for (rate, f) in &mut out {
                let (stars, hits) = notes.stars(*rate);
                f.set("stars", stars);
                f.set("hits", Val::Int(i64::from(hits)));
            }
            crate::tick::lap("lazer stars");
        }
    }
    Ok(out)
}

/// chart_features for many charts on `threads` background threads (0 = default); a broken chart is its own error.
pub fn features_batch(jobs: &[(Vec<u8>, Vec<f64>)], threads: usize, prm: &Params) -> Vec<Result<Vec<(f64, Dict)>, String>> {
    background_map(jobs, threads, |(data, rates)| chart_features(data, rates, prm))
}

#[cfg(test)]
mod shared_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Same-time notes out of column order, an unsorted line, holds of every length, a fractional time: the port's stars and
    /// judgement counts equal rosu-pp's at every rate, from the kept objects and from the file.
    #[test]
    fn lazer_stars_equal_rosus() {
        let mut text = "osu file format v14\n[General]\nMode:3\n[Difficulty]\nCircleSize:7\nOverallDifficulty:8\n[HitObjects]\n".to_string();
        for i in 0..300 {
            let t = 1000 + i * 150;
            // a hold listed before the notes at its time, on a higher column (Chart sorts these by column)
            text += &format!("{},192,{t},128,0,{}:0:0:0:0:\n", [448, 320][i % 2], t + [0, 300, 700][i % 3]);
            text += &format!("{},192,{t},1,0,0:0:0:0:\n", [192, 64][i % 2]);
            text += &format!("{},192,{t},1,0,0:0:0:0:\n", [36, 256, 100][i % 3]);
        }
        text += "200,192,500,1,0,0:0:0:0:\n"; // a line out of time order
        let rosu = |data: &[u8], rate: f64| {
            let d = rosu_pp::Difficulty::new().mods(if rate == 0.75 { 256 } else if rate == 1.5 { 64 } else { 0 }).lazer(true);
            match if [0.75, 1., 1.5].contains(&rate) { d } else { d.clock_rate(rate) }.calculate(&rosu_pp::Beatmap::from_bytes(data).unwrap()) {
                rosu_pp::any::DifficultyAttributes::Mania(a) => (a.stars, a.n_objects + a.n_hold_notes),
                _ => unreachable!(),
            }
        };
        let data = text.as_bytes();
        let kept = lazer_notes(7, &chart::parse_with_objects(data).unwrap().1.unwrap());
        let fractional = text.replace(",500,1,", ",500.5,1,");
        for rate in [0.75, 1.0, 1.5, 1.15] {
            assert_eq!(kept.stars(rate), rosu(data, rate));
            assert_eq!(stars_at(fractional.as_bytes(), rate), Some(rosu(fractional.as_bytes(), rate)));
        }
        // a fractional time: rosu keeps it, the chart truncates it, so the file is read again
        assert!(chart::parse_with_objects(text.replace(",500,1,", ",500.5,1,").as_bytes()).unwrap().1.is_none());
    }

    /// A 10K whole-hand jumptrill re-strikes each hand's chord every time; a stream of singles that never repeats a column on a
    /// hand doesn't; a chord jack does.
    #[test]
    fn hand_repeat_reads_hands_restriking_their_chord() {
        let chart = |rows: &dyn Fn(usize) -> Vec<usize>| {
            let mut text = "osu file format v14\n[General]\nMode:3\n[Difficulty]\nCircleSize:10\nOverallDifficulty:8\n[HitObjects]\n".to_string();
            for i in 0..200 {
                for c in rows(i) {
                    text += &format!("{},192,{},1,0,0:0:0:0:\n", 512 * c / 10 + 25, 1000 + i * 100);
                }
            }
            chart::parse(text.as_bytes()).unwrap()
        };
        let trill = hand_repeat(&chart(&|i| if i % 2 == 0 { vec![0, 1, 2, 3] } else { vec![6, 7, 8, 9] }));
        let stream = hand_repeat(&chart(&|i| vec![[0, 2, 1, 3, 4, 9, 7, 5, 8, 6][i % 10]]));
        let jack = hand_repeat(&chart(&|i| if (i / 4) % 2 == 0 { vec![1, 2, 7] } else { vec![2, 3, 8] }));
        assert!(trill > 0.98 && stream == 0. && (0.6..0.9).contains(&jack), "{trill} {stream} {jack}");
    }

    #[test]
    fn callers_at_the_same_moment_share_one_calculation() {
        static RECENT: Recent<u64> = Recent::new(2);
        static RUNS: AtomicUsize = AtomicUsize::new(0);
        let threads: Vec<_> = (0..8).map(|_| std::thread::spawn(|| RECENT.get(1, || {
            RUNS.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            7
        }))).collect();
        assert!(threads.into_iter().all(|t| t.join().unwrap() == 7));
        assert_eq!(RUNS.load(Ordering::SeqCst), 1);
        // Another key leaves it, the slots stay bounded.
        [2, 3].iter().for_each(|&k| { RECENT.get(k, || k); });
        assert_eq!(RECENT.slots.lock().unwrap().len(), 2);
        assert_eq!(RECENT.get(1, || 9), 9);
    }

    /// A 4K two-hand vibro (rows [1,2] / [3,4], OD 6): at the rate where its rolls start to fit the great window
    /// the rating fell by a quarter in one step (user 2026-11-19: "weird to see difficulty fall when you increase the rate").
    #[test]
    fn a_rating_does_not_drop_at_the_rate_where_rolls_start_to_mash() {
        let vibro = |gap: i64| {
            let mut text = "osu file format v14\n[General]\nMode:3\n[Difficulty]\nCircleSize:4\nOverallDifficulty:6\n[HitObjects]\n".to_string();
            for i in 0..600 {
                for c in if i % 2 == 0 { [0, 1] } else { [2, 3] } {
                    text += &format!("{},192,{},1,0,0:0:0:0:\n", 64 + 128 * c, 1000 + i * gap);
                }
            }
            chart::parse(text.as_bytes()).unwrap()
        };
        // the rolls fit the great window from 1.4x on
        let c = vibro((1400.0 * vibro(100).great_window()).round() as i64);
        let worst_step = |ramp: Option<f64>| {
            let mut prm = standard_params();
            if let Some(r) = ramp { prm.k.MASH_RAMP = r; }
            let r: Vec<f64> = (0..=24).map(|i| compute::compute(&c, 1.0 + 0.05 * f64::from(i), true, &prm).unwrap().dict("scores").unwrap().f("overall")).collect();
            r.windows(2).map(|w| w[1] / w[0]).fold(f64::INFINITY, f64::min)
        };
        assert!(worst_step(Some(0.0)) < 0.85, "without the ramp the chart must show the drop: {}", worst_step(Some(0.0)));
        assert!(worst_step(None) > 0.97, "{}", worst_step(None));
    }

    #[test]
    fn the_selected_chart_keeps_the_batch_numbers() {
        let mut text = "osu file format v14\n[General]\nMode:3\n[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n[HitObjects]\n".to_string();
        (0..400).for_each(|i| text += &format!("{},192,{},1,0,0:0:0:0:\n", 64 + 128 * (i % 4), 1000 + i * 90));
        let prm = standard_params();
        let c = chart::parse(text.as_bytes()).unwrap();
        assert_eq!(*compute_selected(text.as_bytes(), &c, 1.1, true, &prm).unwrap(), compute::compute(&c, 1.1, true, &prm).unwrap());
        assert_eq!(selected_features(text.as_bytes(), 1.1, &prm).unwrap(), chart_features(text.as_bytes(), &[1.1], &prm).unwrap());
        // A different calculator is a different key.
        let mut model = prm.model.clone();
        model["joint"]["limit"] = serde_json::json!(0.1);
        assert_ne!(Params::new(model, &Value::Null).unwrap().id(), prm.id());
        assert_eq!(standard_params().id(), prm.id());
        let shared = shared_params();
        assert!(shared.model["joint"]["forest"].is_null() && shared.id() == prm.id());
        assert_eq!(compute::compute(&c, 1.1, true, &shared).unwrap(), compute::compute(&c, 1.1, true, &prm).unwrap());
        // Stars at any rate (the card's pp), between the rated rates and equal to them on them.
        let (s1, s15, s11) = (stars_at(text.as_bytes(), 1.).unwrap().0, stars_at(text.as_bytes(), 1.5).unwrap().0, stars_at(text.as_bytes(), 1.1).unwrap().0);
        assert!(s1 < s11 && s11 < s15, "{s1} {s11} {s15}");
        assert_eq!(stars_at(text.as_bytes(), 1.5).unwrap().0, rosu_stars_dt(text.as_bytes()));
    }

    fn rosu_stars_dt(data: &[u8]) -> f64 {
        match rosu_pp::Difficulty::new().mods(64).lazer(true).calculate(&rosu_pp::Beatmap::from_bytes(data).unwrap()) {
            rosu_pp::any::DifficultyAttributes::Mania(a) => a.stars,
            _ => unreachable!(),
        }
    }
}

