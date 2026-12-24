//! Full analysis of a chart at a rate (skill_calc.compute/_compute).
use crate::card;
use crate::chart::Chart;
use crate::demand::{self, Geometry, Parts, Run, P};
use crate::execution::{self, Info};
use crate::gestures;
use crate::model;
use crate::params::Params;
use crate::pattern;
use crate::scroll;
use crate::skills::{self, Series, Sk};

use crate::structure;
use crate::val::{Dict, Key, Val};

pub const MODEL_VERSION: &str = "3.5-technical-presence";

pub struct Trace {
    pub total: Vec<f64>,
    pub series: Series,
    pub switch: Vec<f64>,
    pub parts: Parts,
    pub result: Dict,
    /// Each slice's evidence density where it can slice (skills::slice).
    pub densities: Vec<(Sk, Vec<f64>)>,
}

#[derive(Default)]
pub struct Shared {
    pub trace: Option<Vec<(bool, Trace)>>,
    pub geometry: Option<Geometry>,
    pub plain_runs: Option<Vec<Run>>,
    pub mix_lift: Option<f64>, // `Run::mix` of the physical pass (mean of the hand splits)
    pub execution: Option<Info>,
    pub gestures: Option<gestures::Analysis>,
    pub tech_profile: Option<[f64; 3]>,
    pub quadstream: Option<(Vec<f64>, f64)>,
    pub endurance: Option<((f64, f64), Vec<f64>)>,
    pub end_series: Option<Vec<Vec<f64>>>,
    pub structure: Option<Dict>,
    /// The chart's flow with the chart it was read from: an SV chart's physical pass and its SV pass read the same one.
    pub flow: Option<(usize, crate::flow::Flow)>,
    /// The physical pass of an SV chart: only its rating, calibration features and execution are read, so the card's parts
    /// (tags, where the tech is, the timeline, the press rating) are left out.
    pub lean: bool,
    pub stored: bool, // a stored row: no card-only parts (where the tech sits, the timeline, the press rating)
    /// One chart on idle cores (the card): the chart-only analyses run on a second thread beside the demand pass. Bulk paths
    /// fill every core with charts and leave it off.
    pub parallel: bool,
    /// The chart's rate-free layout (`features_with` builds one per chart for all its rates).
    pub layout: Option<std::sync::Arc<crate::layout::Layout>>,
    /// Shares of the physical hold load (`demand::PRESS_SAME`'s role) to rate the press rating at as well, from the same bins:
    /// `press_grid` = each one's raw press rating over the shipped share's (calibration only, `compute_press_grid`).
    pub press_grid: Option<Vec<f64>>,
}

/// Rates every skill series. A series `rated` already holds unchanged keeps its rating: the pass after
/// execution::attribute changes few series, and rating them all again cost a fifth of a chart's analysis.
fn series_dict_scores(sc: &mut Dict, series: &Series, judged: &skills::Judged, keys: usize, prm: &Params, rated: &mut Vec<(Vec<f64>, f64)>, only: Option<&[&str]>) {
    for &key in &series.keys {
        if key == Sk::switch || only.is_some_and(|o| !o.contains(&key.name())) {
            continue;
        }
        let s = series.get(key);
        let r = match rated.iter().find(|(v, _)| v.as_slice() == s) { // the rating reads only the series: equal ones share it
            Some(hit) => hit.1,
            None => {
                let r = skills::rating(s, judged, keys, &prm.k);
                rated.push((s.to_vec(), r));
                r
            }
        };
        sc.set(key.name(), r);
    }
}

/// The demand of a chart from its runs: the mean of the two hand splits of an odd keymode.
fn sides(runs: Vec<Run>) -> (Vec<f64>, Parts) {
    if runs.len() == 2 {
        let t: Vec<f64> = runs[0].totals.iter().zip(&runs[1].totals).map(|(l, r)| (l + r) / 2.0).collect();
        let mut p = runs[0].parts.clone();
        for (x, y) in p.data.iter_mut().zip(&runs[1].parts.data) {
            *x = (*x + y) / 2.0;
        }
        (t, p)
    } else {
        let r = runs.into_iter().next().unwrap();
        (r.totals, r.parts)
    }
}

pub fn compute_inner(chart: &Chart, rate: f64, sv: bool, shared: &mut Shared, prm: &Params) -> Result<Dict, String> {
    let _runs = crate::structure::RunScope::open();
    let k = &prm.k;
    if !(rate > 0.0) || !rate.is_finite() {
        return Err(format!("invalid rate: {rate}"));
    }
    // analysed as played: notes the player strikes as one gesture (Chart::mashed) are one row
    let (written, played) = (chart, chart.played(rate, k));
    let chart = played.as_ref().map_or(chart, |p| &p.0);
    let n = chart.len();
    let keys = chart.keys;
    // the pass's one row list: every analysis reads it; the layout's atoms when no times merge at this rate
    let laid = played.is_none().then(|| shared.layout.as_ref().and_then(|l| l.rows_at(chart, rate))).flatten();
    let atoms = laid.is_some();
    let fam = if played.is_none() { shared.layout.as_ref().map(|l| l.family.clone()) } else { None };
    let rows = laid.unwrap_or_else(|| demand::rows(chart, rate));
    let mut res = Dict::new();
    res.set("model", MODEL_VERSION);
    res.set("keys", keys);
    res.set("rate", rate);
    res.set("notes", n);
    res.set("ln_notes", chart.t.iter().zip(&chart.end).filter(|(t, e)| e > t).count());
    if chart.window_shift != 0.0 {
        res.set("window_shift", chart.window_shift); // a mod moved the hit windows: the forecast's window law reads it
    }
    if chart.invert {
        res.set("invert", 1.); // the Skills tab's "Inverse mod" dimension (ms_model::skills::INVERT_MOD)
    }
    let mut sc = Dict::new();
    sc.set("overall", 0.0);
    for s in crate::taxonomy::rated(keys) {
        sc.set(s.name(), 0.0);
    }
    res.set("scores", sc.clone());
    res.set("timeline", Val::List(Vec::new()));
    res.set("sv", if chart.sv.is_empty() { "constant" } else if sv { "included" } else { "ignored" });
    if n < 2 {
        // The structure stamp marks the analysis current: without it a 0/1-note chart was analysed again forever and the
        // library bar stopped short (a player 2026-11-06: "10,099 / 10,126" in every version).
        res.set("structure", structure::structure(chart, rate, &rows, fam.as_deref(), k));
        return Ok(res);
    }
    crate::tick::lap("played+head");
    let (read, runs) = if shared.parallel && shared.gestures.is_none() {
        // what reads only the chart, beside the demand pass (a card's wall time; the same work as one thread)
        let flow_at = written as *const Chart as usize;
        let want_flow = prm.model["joint"]["modes"][keys.to_string()].is_object() && !matches!(shared.flow, Some((at, _)) if at == flow_at);
        let want_structure = shared.structure.is_none();
        let (side, demand) = std::thread::scope(|s| {
            let side = s.spawn(|| {
                let _runs = crate::structure::RunScope::open();
                let g = if prm.off("gestures") { gestures::Analysis::default() } else { gestures::analyse(chart, rate, &rows, k) };
                let q = (!prm.off("quadstream")).then(|| pattern::quadstream(chart, rate, &rows, k.BIN));
                let st = want_structure.then(|| structure::structure(chart, rate, &rows, fam.as_deref(), k));
                let f = want_flow.then(|| crate::flow::flow_of(written, chart, rate, &rows, k));
                (g, q, st, f)
            });
            let demand = demand_pass(chart, rate, &rows, atoms, sv, keys, shared, prm);
            (side.join(), demand)
        });
        let (g, q, st, f) = side.map_err(|_| "the analysis crashed on this chart".to_string())?;
        shared.gestures = Some(g);
        shared.quadstream = shared.quadstream.take().or(q);
        shared.structure = shared.structure.take().or(st);
        if let Some(f) = f {
            shared.flow = Some((flow_at, f));
        }
        demand?
    } else {
        demand_pass(chart, rate, &rows, atoms, sv, keys, shared, prm)?
    };
    crate::tick::lap("demand_pass.rest");
    let any_strain = read.as_ref().is_some_and(|r| r.0.iter().any(|&x| x != 0.0));
    if shared.end_series.is_none() {
        shared.end_series = Some(model::endurance_series(&runs.iter().map(|r| &r.fine).collect::<Vec<_>>(), k.PHASES));
    }
    shared.endurance = Some(if prm.off("endurance") {
        ((0.0, 0.0), vec![0.0; runs[0].totals.len()])
    } else {
        model::endurance_of(shared.end_series.as_ref().unwrap(), k.BIN, k.END_REF_Q)
    });
    crate::tick::lap("endurance");
    if shared.mix_lift.is_none() {
        shared.mix_lift = Some(runs.iter().map(|r| r.mix).sum::<f64>() / runs.len() as f64);
    }
    let bracket_back = runs.iter().map(|r| r.bracket_back).sum::<f64>() / runs.len() as f64;
    let (mut total, mut parts) = sides(runs);
    crate::tick::lap("merge runs");

    if shared.execution.is_none() {
        shared.execution = Some(execution::analyse(chart, shared.geometry.as_ref().unwrap(), k.BIN));
    }
    crate::tick::lap("execution::analyse");
    // a mashed passage is struck, not read note by note: its demand eases by MASH_EASE of the share of its written rows
    // that merged into one gesture (Chart::mashed; user 2026-11-15: A Fool Moon Night's all-key mash sections ~98.5–99 % on
    // OD 4). The mash detector's share eased ordinary 4K patterns too (dump TEST +.0003).
    if let (true, Some((_, gestures))) = (k.MASH_EASE > 0.0, played.as_ref()) {
        let (g, bin) = (shared.geometry.as_ref().unwrap(), k.BIN);
        let at = |t: f64| ((t / 1000.0 / rate - g.times[0]) / bin).max(0.0) as usize;
        let (mut rows, mut gone) = (vec![0.0f64; total.len()], vec![0.0f64; total.len()]);
        for w in 0..written.len() {
            if w == 0 || written.t[w] != written.t[w - 1] {
                if let Some(x) = rows.get_mut(at(written.t[w])) { *x += 1.0; }
            }
        }
        // A roll that just fits the span is barely one strike: it eases in full only from MASH_RAMP of the span inside, so
        // a rating does not drop at the rate where a chart's rolls start to fit (user 2026-11-19; a 4K vibro dan chart
        // read 20.9 at 1.4x and 15.6 at 1.5x).
        let mut all = vec![0.0f64; total.len()];
        for m in gestures {
            let b = at(m.t);
            if b < gone.len() {
                all[b] += m.rows;
                gone[b] += m.rows * if k.MASH_RAMP > 0.0 { (m.inside / k.MASH_RAMP).min(1.0) } else { 1.0 };
            }
        }
        // Until then the passage is part read as written: its demand lies between the two charts' by the same share.
        if k.MASH_RAMP > 0.0 && gone.iter().zip(&all).any(|(g, a)| g < a) {
            let (wt, wp) = sides(demand_pass(written, rate, &demand::rows(written, rate), false, sv, keys, &mut Shared::default(), prm)?.1);
            for b in (0..total.len().min(wt.len())).filter(|&b| gone[b] < all[b]) {
                let w = gone[b] / all[b];
                total[b] = wt[b] + w * (total[b] - wt[b]);
                for &p in parts.keys.clone().iter().filter(|&&p| wp.has(p)) {
                    let (v, x) = (&mut parts.get_mut(p)[b], wp.get(p)[b]);
                    *v = x + w * (*v - x);
                }
            }
        }
        let m: Vec<f64> = rows.iter().zip(&gone).map(|(w, g)| if *w > 0.0 { (g / w).min(1.0) } else { 0.0 }).collect();
        // the wider the great window, the more a mash's spread still lands in it (user: "OD4 so it's very easy to manip")
        let window = chart.great_window() / crate::gestures::great_window(8.0);
        let ease: Vec<f64> = (0..total.len()).map(|b| 1.0 - (k.MASH_EASE * window * m.get(b).copied().unwrap_or(0.0)).min(0.9)).collect();
        total.iter_mut().zip(&ease).for_each(|(t, e)| *t *= e);
        for &p in parts.keys.clone().iter().filter(|&&p| !demand::non_demand(p)) {
            parts.get_mut(p).iter_mut().zip(&ease).for_each(|(v, e)| *v *= e);
        }
    }
    crate::tick::lap("mash ease");

    let tracing = shared.trace.is_some();
    let g = shared.geometry.as_ref().unwrap();
    let mut judged = skills::Judged::new(&g.times, if chart.no_release { &g.times } else { &g.ends }, total.len(), shared.endurance.as_ref().unwrap().1.clone(), k);
    if k.ARM_W != 0.0 {
        // ponytail: the middle key of an odd keymode goes with the left hand; read both splits if a centre-heavy chart misrates
        // vibro notes are the vibro technique, not the arm (4K Anime Vibro Pack read 20 → 31 with them): out of the arm's rows
        let rows: Vec<demand::Row> = g.rows.iter().map(|r| demand::Row { mask: (r.start..r.end).filter(|&i| !g.vib[i]).fold(0u32, |m, i| m | 1u32 << g.columns[i]), ..*r }).collect();
        judged.arm = Some(skills::ArmState::new(&rows, demand::hand_masks(keys, true), keys, total.len(), chart.great_window(), k));
    }
    crate::tick::lap("arm state");
    // The play's state (place, arm lag) is read once, at the chart's first rating without its scroll reading: a scroll change
    // moves the sv rating, never another skill's state (rhythm_tech; read with SV in, the tech rating moved with the SV).
    let unread: Option<Vec<f64>> = (parts.keys.contains(&P::sv_raw) && parts.get(P::sv_raw).iter().any(|&v| v != 0.0))
        .then(|| total.iter().zip(parts.get(P::sv_raw)).map(|(t, s)| (t - s / k.BIN).max(0.0)).collect());
    let fixed = skills::rating_fixing(unread.as_deref().unwrap_or(&total), &judged, keys, k);
    crate::tick::lap("rating_fixing");
    let leveled = k.SURF.iter().any(|&c| c != 0.0) || [k.OD_POW, k.OD_POW_L, k.SWITCH_W, k.SWITCH_L, k.VIB_L, k.OD_LN, k.OD_LN_L, k.LN_TOP, k.LN_TOP_MIX, k.SUSTAIN_W, k.ALTJ_LW].iter().any(|&c| c != 0.0);
    if leveled {
        // the level the terms read is the same SV-free first pass (gate altj3: read with SV in, ALTJ_L moved Tech with the scroll)
        let first = fixed;
        let sustain = if k.SUSTAIN_W != 0.0 && first > 0.0 { skills::window_rating(unread.as_deref().unwrap_or(&total), &judged, keys, k.SUSTAIN_WINDOW, k) / first } else { 0.0 };
        surfaces(&mut total, &mut parts, first, keys, k);
        // share of the chart's notes inside vibro runs: top players' vibro surplus grows with it (panel 2026-11-17: run share
        // < .1 −.26, .25–.5 −.84, ≥ .5 −1.64), so speed charts with short bursts (REFORM Kappa/Iota Speed, .14/.09) keep theirs
        let run_share = if k.VIB_L != 0.0 { structure::vibro_notes(chart, rate, k).iter().map(Vec::len).sum::<usize>() as f64 / n.max(1) as f64 } else { 0.0 };
        level_terms(&mut total, &mut parts, first, chart.great_window() / crate::gestures::great_window(8.0), run_share, sustain, keys, k);
    }
    crate::tick::lap("first+surfaces+level_terms");

    let overall = if leveled || unread.is_some() { skills::rating(&total, &judged, keys, k) } else { fixed }; // every rating reads that state
    sc.set("overall", overall);
    if let Some(d) = judged.arm.as_ref().and_then(skills::ArmState::share) {
        res.set("arm_share", d); // the notes' mean lag loss at the chart's rating (the forecast's gap part "arm")
    }
    // The press rating: the chart with its holds as taps (releases not judged, each bin without its hold term but for what
    // pressing costs more while the same hand holds: `P::ln_same`). The regular dans read it: an LN chart's regular dan is
    // what hitting its notes asks, not its hold control (user 2026-11-19: the LN Stellium course read "Reg Stellium+"; 2026-11-22:
    // "ignore the release part of the LN, but … holding a LN makes pressing other notes with the same hand physically harder",
    // no second analysis). One more rating of the series' bins; `model::apply` gives it the chart's own families correction, the note model
    // its reading of the chart as taps.
    let lean = shared.lean;
    let (press, press_total) = if !lean && !shared.stored && parts.keys.contains(&P::ln) && parts.get(P::ln).iter().any(|&v| v != 0.0) {
        let same = parts.get(P::ln_same);
        let rice: Vec<f64> = total.iter().zip(parts.get(P::ln)).enumerate().map(|(b, (t, l))| (t - l * (1.0 - demand::press_kept(keys) * same[b])).clamp(0.0, *t)).collect();
        let taps = skills::Judged::new(&g.times, &g.times, total.len(), judged.fatigue.clone(), k);
        judged.share_state(&taps);
        let press = skills::rating(&rice, &taps, keys, k);
        if let Some(grid) = shared.press_grid.as_ref() {
            let ln = parts.get(P::ln);
            let at = |x: f64| -> Vec<f64> { total.iter().zip(ln).enumerate().map(|(b, (t, l))| (t - l * (1.0 - x * same[b])).clamp(0.0, *t)).collect() };
            let ratios: Vec<f64> = grid.iter().map(|&x| skills::rating(&at(x), &taps, keys, k) / press.max(1e-9)).collect();
            res.set("press_grid", ratios);
        }
        (press, Some(rice))
    } else {
        (overall, None)
    };
    res.set("press_overall", press);
    crate::tick::lap("overall+press");
    // Sustained demand: the same rating on minutes-long windows, so a uniformly hard chart keeps it near the overall.
    sc.set("stamina", skills::stamina_rating(&total, &judged, keys, k));
    crate::tick::lap("overall+press+stamina ratings");
    let mut series = skills::attribute(&parts, &total, keys, false, k);
    crate::tick::lap("attribute");
    let mut rated = Vec::new();
    if shared.gestures.is_none() {
        // Off: empty series (every reader is length-guarded), zero features, no roll plans.
        shared.gestures = Some(if prm.off("gestures") {
            gestures::Analysis::default()
        } else {
            gestures::analyse(chart, rate, &rows, k)
        });
    }
    crate::tick::lap("gestures");
    if shared.quadstream.is_none() {
        shared.quadstream =
            Some(if prm.off("quadstream") { (vec![0.0; total.len()], 0.0) } else { pattern::quadstream(chart, rate, &rows, k.BIN) });
    }
    crate::tick::lap("quadstream");
    let (changed, extra, own) = if prm.off("execution") {
        (parts.clone(), Vec::new(), Vec::new())
    } else {
        execution::attribute(
            &parts, &total, &mut series, chart, rate, shared.execution.as_ref().unwrap(), shared.gestures.as_ref().unwrap(),
            shared.quadstream.as_ref().unwrap(), k,
        )
    };
    crate::tick::lap("execution::attribute");

    parts = changed;
    let quad: &[f64] = shared.quadstream.as_ref().map_or(&[], |q| &q.0);
    let densities = skills::slice(&mut series, &parts, &total, &skills::Evidence { own: &own, quad, shift: shared.gestures.as_ref().map_or(&[][..], |g| &g.series[crate::gestures::s::VIBRO_SHIFT]), interleaved: interleaved(chart, &g.rows) * bracket_back }, keys, overall, k);
    crate::tick::lap("slice");
    series_dict_scores(&mut sc, &series, &judged, keys, prm, &mut rated, Some(&model::VECTOR_SKILLS));
    crate::tick::lap("series ratings 1");
    let mut psk = Dict::new();
    for (key, v) in &sc.0 {
        if let Key::S(s) = key {
            if model::VECTOR_SKILLS.contains(&s.as_str()) {
                psk.set(s, v.f() / 0.05f64.max(overall));
            }
        }
    }
    res.set("physical_sk", psk);
    let mut ex = Dict::new();
    for (name, v) in extra {
        ex.set(name, v);
    }
    if let Some(d) = judged.arm.as_ref().and_then(skills::ArmState::share) {
        ex.set("arm_share", d); // the families fit's input (flow::TAIL)
    }
    if let Some(g) = shared.geometry.as_ref() {
        ex.set("hole_walk", demand::hole_walk_share(&g.rows, demand::hand_masks(keys, true))); // the families fit's input (flow::TAIL)
    }
    if let Some(m) = shared.mix_lift.filter(|m| *m != 0.0) {
        ex.set("mix_factor", 1.0 + m); // the switch strain, applied after the families fit (demand::Run::mix)
    }
    res.set("execution", ex);
    if shared.tech_profile.is_none() {
        shared.tech_profile = Some(pattern::tech_profile(chart, &rows, shared.execution.as_ref().unwrap(), k));
    }
    let tp = shared.tech_profile.unwrap_or([0.0; 3]);
    let mut tpd = Dict::new();
    tpd.set("version", pattern::TECH_PROFILE_VERSION);
    tpd.set("technical", tp[0]);
    tpd.set("patterntech", tp[1]);
    tpd.set("rhythmtech", tp[2]);
    if !prm.off("tech_profile") {
        res.set("tech_profile", tpd);
    }
    crate::tick::lap("psk+tech_profile");
    let switch = series.remove(Sk::switch);
    series_dict_scores(&mut sc, &series, &judged, keys, prm, &mut rated, None);
    crate::tick::lap("series ratings 2");
    // 5K+ split Stream into a fast and a slow base (`delay`, `stream`) and the card ranked the family by the stronger half.
    // The card's Stream row is the family as a whole, × STREAM_FAMILY (the hardest charts lead with it as often as with the
    // stronger half); the model keeps the halves.
    if k.STREAM_FAMILY != 0.0 && series.has(Sk::delay) && series.has(Sk::stream) {
        sc.set(card::STREAM_FAMILY, k.STREAM_FAMILY * skills::rating(&card::stream_family(&series), &judged, keys, k));
    }
    if k.CHORDJACK_CARD != 1.0 && sc.f("chordjack") > 0.0 {
        sc.set(card::CHORDJACK_CARD, k.CHORDJACK_CARD * sc.f("chordjack"));
    }
    if !lean {
        res.set("tags", card::tags(&series, &sc, &judged, keys, k));
    }
    crate::tick::lap("tags");
    if !lean && !shared.stored {
        res.set("tech_where", Val::List(card::tech_where(&series, &parts, chart.t[0] / 1000.0, rate, k)));
    }
    crate::tick::lap("tech_where");
    if !lean {
        res.set("presence", Val::Dict(card::presence(&series)));
    }
    res.set("shapes", Val::floats(&crate::features::shapes(chart)));
    res.set("hand_repeat", crate::features::hand_repeat(chart));
    if !lean && !shared.stored {
        res.set("timeline", Val::floats(&skills::local_levels(&total, k.LOCAL_WINDOW, k)));
    }
    crate::tick::lap("timeline");
    res.set("scores", sc);
    let ((load, peak), ftl) = shared.endurance.clone().unwrap();
    let mut en = Dict::new();
    en.set("load", load);
    en.set("peak", peak);
    res.set("endurance", en);
    res.set("fatigue_timeline", Val::floats(&ftl));
    let rs: Vec<(f64, u32)> = g.rows.iter().map(|r| (chart.t[r.start], r.mask)).collect();
    let mut pressure = 0.0f64;
    let mut pairs = 0usize;
    for w2 in rs.windows(2) {
        let gap = (w2[1].0 - w2[0].0) / 1000.0 / rate;
        if 0.0 < gap && gap < 0.25 {
            pressure += ((w2[0].1 & w2[1].1).count_ones() as f64 / keys as f64).powf(2.0) * 2f64.min(0.125 / gap);
            pairs += 1;
        }
    }
    res.set("jack_width", pressure / 1usize.max(pairs) as f64);
    crate::tick::lap("endurance out+jack_width");
    let sv_physical = sv && !chart.sv.is_empty() && any_strain;
    if sv_physical {
        shared.lean = !tracing; // a trace keeps the whole result
        let physical = compute_inner(written, rate, false, shared, prm); // the written chart: this pass mashes it the same way
        shared.lean = lean;
        let physical = physical?;
        res.set("no_sv_overall", physical.dict("scores").unwrap().f("overall"));
        let summary = read.as_ref().unwrap().2;
        let mut rd = Dict::new();
        for (name, v) in scroll::FEATURES.iter().zip(summary) {
            rd.set(name, v);
        }
        res.set("reading", rd);
        let mut base = Dict::new();
        base.set("raw", physical.f("raw_overall"));
        base.set("features", physical.get("calibration_features").unwrap().clone());
        base.set("execution", physical.get("execution").unwrap().clone());
        res.dict_mut("execution").unwrap().set("scroll_base", base);
    }
    crate::tick::lap("(physical pass glue)");
    if shared.structure.is_none() {
        shared.structure = Some(structure::structure(chart, rate, &rows, fam.as_deref(), k));
    }
    res.set("structure", shared.structure.clone().unwrap());
    crate::tick::lap("structure");
    let length = chart.last_end() - chart.t[0];
    res.set("length", if length.fract() == 0.0 && length.abs() < 9e15 { Val::Int(length as i64) } else { Val::F(length) });
    if prm.model["joint"]["modes"][chart.keys.to_string()].is_object() {
        if let Some(e) = res.dict_mut("execution") {
            let at = written as *const Chart as usize;
            let f = match shared.flow { Some((from, f)) if from == at => f, _ => crate::flow::flow_of(written, chart, rate, &rows, &prm.k) };
            f.store(e);
            shared.flow = Some((at, f));
        }
    }
    crate::tick::lap("flow");
    // the rich inputs' note records, read again by the population's note model below when they hold its columns
    let mut made: Option<(crate::notefeat::Need, Vec<[f32; crate::notefeat::W]>)> = None;
    // and the population net's bin inputs from them, which it reads again at the corrected rating
    let mut made_inputs: Option<crate::notenet::Inputs> = None;
    if k.RICH_IN != 0.0 && !tracing {
        // W4: the rich families inputs (flow::TAIL), read by the fit before the correction it makes
        let scores = res.dict("scores").cloned().unwrap_or_default();
        let named = |n: &str| series.keys.iter().find(|p| p.name() == n).map_or(&[][..], |&p| series.get(p));
        let of = |n: &str| -> Option<(Vec<f64>, f64)> {
            if n == "total" { Some((total.clone(), overall)) } else { series.keys.iter().find(|p| p.name() == n).map(|&p| (series.get(p).to_vec(), scores.fget(n, 0.0))) }
        };
        let pop = crate::notenet::Pop::shipped().filter(|_| k.RICH_NET != 0.0);
        let need = crate::notefeat::Need { chains: pop.is_some_and(|n| n.need().chains), shapes: true, loads: pop.is_some_and(|n| n.need().loads) };
        // the note records serve the run columns and the net's pass only
        let records = (pop.is_some() || k.RICH_DROP != 4.0).then(|| crate::notefeat::records_of(written, rate, &total, named("chordjack"), k.BIN, need));
        crate::tick::lap("rich records");
        let net = pop.and_then(|n| {
            let mut x = n.inputs(records.as_deref()?, chart.keys, &total, &named, k.BIN)?;
            let b = n.at(&mut x, overall);
            let (theta, far) = n.read(&b);
            made_inputs = Some(x);
            Some((b, theta, far))
        });
        let rich = crate::flow::rich_inputs(&of, &judged.notes, overall, records.as_deref(), net.as_ref().map(|(b, t, f)| (b, *t, *f)), k);
        if let Some(e) = res.dict_mut("execution") {
            rich.into_iter().for_each(|(n, v)| e.set(n, v));
        }
        crate::tick::lap("rich inputs");
        made = records.map(|r| (need, r));
    }
    model::apply(prm, &mut res, chart.od, rate);
    crate::tick::lap("model::apply");
    // The population's note model reads the notes as written and this pass's strain, as its records were made (`notefeat::
    // chart_records`); in the no-SV sub-pass too (its rating is the card's without-SV side: without the net it read 24.38 against
    // the constant-scroll chart's 24.39), not in a trace (the records' own source).
    // on top of the fitted calculator only: the net's level curves are fitted against its ratings
    if !tracing && (k.NOTE_W != 0.0 || k.NOTE_W_TOP != 0.0) && prm.model["joint"]["modes"][chart.keys.to_string()].is_object() {
        // the switch strain (`mix_factor`) sits outside every public-fitted corrector (model::final_from_base): the public scores hold
        // no chart in its regime, so the net reads, and is compared at, the rating without it (with it, its level curve took most
        // of BURDEN [st_3]'s lift back: note factor .873 against Snow Drive's 1.005, plan 2026-12-02)
        let mix = res.dict("execution").map_or(1.0, |e| e.fget("mix_factor", 1.0));
        let shipped = res.dict("scores").map_or(0.0, |s| s.f("overall")) / mix;
        if let Some(net) = crate::notenet::Pop::shipped().filter(|n| n.moves(chart.keys, res.fget("notes", 0.0), shipped)) {
            let named = |n: &str| series.keys.iter().find(|p| p.name() == n).map_or(&[][..], |&p| series.get(p));
            let want = net.need();
            let (note, far) = match (made.take(), made_inputs.as_mut()) {
                // the rich pass's records serve when they hold the net's columns
                (Some((had, _)), Some(x)) if had.holds(want) => net.rating_of(&net.at(x, shipped)),
                (Some((had, r)), None) if had.holds(want) => net.rating(&r, shipped, chart.keys, &total, &named, k.BIN),
                _ => {
                    let records = crate::notefeat::records_of(written, rate, &total, named("chordjack"), k.BIN, want);
                    crate::tick::lap("note records_of");
                    net.rating(&records, shipped, chart.keys, &total, &named, k.BIN)
                }
            };
            crate::tick::lap("note records");
            // the press rating takes the net's reading of the chart as taps: the held chart's factor is the net's verdict on its
            // holds (4K stairs with every third note held: ×0.89 against ×0.99 on its Hold Off copy, which read the press 6 % under it)
            let press_note = press_total.as_ref().map(|rice| {
                let mut taps = written.clone();
                taps.end.clone_from(&taps.t);
                let records = crate::notefeat::records_of(&taps, rate, rice, named("chordjack"), k.BIN, net.need());
                crate::tick::lap("press records_of");
                net.rating(&records, res.fget("press_overall", shipped * mix) / mix, chart.keys, rice, &named, k.BIN).0
            });
            model::note_correction(prm, &mut res, net, note, press_note, mix);
            res.set("note_far", far); // the chart's curve over ability: the forecast's "shape" part (ms-model gap_parts)
        }
    }
    crate::tick::lap("note model");
    if tracing {
        let tr = Trace { total, series, switch, parts, result: res.clone(), densities };
        let t = shared.trace.as_mut().unwrap();
        t.retain(|(key, _)| *key != sv);
        t.push((sv, tr));
    }
    Ok(res)
}

/// The share of a hand's disjoint chord-group moves that interleave (one group's fingers inside the other's span), averaged
/// over the hand splits (odd keymodes: the middle key with each hand in turn, user 2026-11-03: "a thumb is a finger"); 1 with
/// no such moves. Disjoint moves that never interleave are chordstream (user 2026-10-11: cigarettes).
pub fn interleaved(chart: &Chart, rows: &[demand::Row]) -> f64 {
    let keys = chart.keys;
    let rs: Vec<(f64, u32)> = rows.iter().map(|r| (r.t, r.mask)).collect();
    let lefts: Vec<[u32; 2]> = demand::splits(keys).iter().map(|&cl| demand::hand_masks(keys, cl)).collect();
    let mut out = 0.0;
    for &hands in &lefts {
        let (mut moves, mut inter) = (0usize, 0usize);
        for w2 in rs.windows(2) {
            for h in hands {
                let (pa, pb) = (w2[0].1 & h, w2[1].1 & h);
                if pa != 0 && pb != 0 && pa & pb == 0 && pa.count_ones().max(pb.count_ones()) >= 2 {
                    moves += 1;
                    inter += (crate::kern::inner(pa, keys) & pb != 0 || crate::kern::inner(pb, keys) & pa != 0) as usize;
                }
            }
        }
        out += if moves > 0 { inter as f64 / moves as f64 } else { 1.0 } / lefts.len() as f64;
    }
    out
}

/// Full analysis of a parsed chart at a constant rate (skill_calc.compute).
pub fn compute(chart: &Chart, rate: f64, sv: bool, prm: &Params) -> Result<Dict, String> {
    compute_with(chart, rate, sv, &mut Shared::default(), prm)
}

/// `compute` for the card: one chart, its chart-only analyses on a second thread.
pub fn compute_card(chart: &Chart, rate: f64, sv: bool, prm: &Params) -> Result<Dict, String> {
    compute_with(chart, rate, sv, &mut Shared { parallel: true, ..Shared::default() }, prm)
}

/// `compute` with the press rating at each physical-hold share of `grid` too (`Shared::press_grid`).
pub fn compute_press_grid(chart: &Chart, rate: f64, sv: bool, grid: &[f64], prm: &Params) -> Result<Dict, String> {
    compute_with(chart, rate, sv, &mut Shared { press_grid: Some(grid.to_vec()), ..Shared::default() }, prm)
}

/// `compute` for a stored row (`features::features_of`): without where the tech sits, which no row keeps.
pub fn compute_stored(chart: &Chart, rate: f64, sv: bool, layout: Option<&std::sync::Arc<crate::layout::Layout>>, prm: &Params) -> Result<Dict, String> {
    compute_with(chart, rate, sv, &mut Shared { stored: true, layout: layout.cloned(), ..Shared::default() }, prm)
}

fn compute_with(chart: &Chart, rate: f64, sv: bool, shared: &mut Shared, prm: &Params) -> Result<Dict, String> {
    let mut result = compute_inner(chart, rate, sv, shared, prm)?;
    let mut ap = Dict::new();
    ap.set("version", 3i64);
    result.set("archetype_profile", ap);
    Ok(result)
}

type Reading = (Vec<f64>, Vec<[f64; 5]>, [f64; 4]);

/// The SV reading and the demand runs of a pass (the plain pass takes the runs the SV pass left).
fn demand_pass(chart: &Chart, rate: f64, rows: &[demand::Row], atoms: bool, sv: bool, keys: usize, shared: &mut Shared, prm: &Params) -> Result<(Option<Reading>, Vec<Run>), String> {
    let k = &prm.k;
    let read = if sv && !prm.off("sv_reading") { Some(scroll::reading(chart, rate, prm)?) } else { None };
    let any_strain = read.as_ref().is_some_and(|r| r.0.iter().any(|&x| x != 0.0));
    let runs = if !sv && shared.plain_runs.is_some() {
        shared.plain_runs.take().unwrap() // the one plain pass (compute) reads it once
    } else {
        let want_plain = sv && !chart.sv.is_empty() && any_strain;
        crate::tick::lap("scroll::reading");
        let g = demand::geometry(chart, rate, rows, k);
        crate::tick::lap("geometry");
        let mut rs = Vec::new();
        let mut plains = Vec::new();
        let lay = shared.layout.clone();
        let bits = atoms.then(|| lay.as_ref().map(|l| &l.info_bits[..])).flatten();
        let base = demand::base(chart, &g, read.as_ref().map(|r| &r.0[..]), bits, k);
        crate::tick::lap("base");
        let topo = |cl: bool| atoms.then(|| lay.as_ref().map(|l| l.hand_topo(cl))).flatten();
        let one = |cl: bool| demand::demand_with(chart, &g, &base, cl, topo(cl), read.as_ref().map(|r| &r.1[..]), want_plain, k);
        // odd keymodes: the middle key with each hand, two independent passes (a fifth of a 7K chart's time), on this thread: the
        // bulk paths fill every core, and on the card a thread per split gained 2 % (2026-11-20)
        let both: Vec<_> = demand::splits(keys).iter().map(|&cl| one(cl)).collect();
        for (run, plain) in both {
            rs.push(run);
            if let Some(p) = plain {
                plains.push(p);
            }
        }
        shared.geometry = Some(g);
        if want_plain {
            shared.plain_runs = Some(plains);
        }
        rs
    };
    Ok((read, runs))
}

/// Pattern strength surfaces (plan 2026-11-16 curves): each demand part × e^(SURF[5p..5p+5]·(x, x², L, x·L, L²)) with
/// x = ln(keys/7) and L = ln(first-pass overall / SURF_REF); each bin's total moves by its parts' weighted share, so all-zero
/// coefficients leave it exactly as it was.
/// Plan 2026-11-16 B6/B7, over L = ln(first-pass overall / LEVEL_REF) (default 0 = off):
/// - hit window: every bin × (great window / OD 8's)^−(OD_POW + OD_POW_L·L) (a tight window costs more at the top?);
/// - pattern switching: bin × (1 + SWITCH_W·e^(SWITCH_L·L)·(1 − cos(parts of b, parts of b−1))), the change of pattern mix
///   between neighbouring bins.
fn level_terms(total: &mut [f64], parts: &mut Parts, first: f64, window: f64, run_share: f64, sustain: f64, keys: usize, k: &crate::params::Knobs) {
    let l = (first.max(1e-6) / k.LEVEL_REF).ln();
    let nb = parts.nbins;
    let mut m = vec![1.0f64; nb];
    // Sustained load (own 7K plays 2026-11-18: maps whose 180 s rating stays near the overall score .31 ± .06 pp under the forecast,
    // n 293; short or peaky maps don't): every bin × (1 + SUSTAIN_W·(keys/7)^SUSTAIN_X·e^(SUSTAIN_L·L)·max(0, sustain − SUSTAIN_R)),
    // sustain = the SUSTAIN_WINDOW-second rating / the overall.
    if k.SUSTAIN_W != 0.0 {
        let f = 1.0 + k.SUSTAIN_W * (keys as f64 / 7.0).powf(k.SUSTAIN_X) * (k.SUSTAIN_L * l).exp() * (sustain - k.SUSTAIN_R).max(0.0);
        m.iter_mut().for_each(|v| *v *= f);
    }
    if k.OD_POW != 0.0 || k.OD_POW_L != 0.0 {
        m.iter_mut().for_each(|v| *v *= window.powf(-(k.OD_POW + k.OD_POW_L * l)));
    }
    if k.SWITCH_W != 0.0 {
        let demand: Vec<_> = parts.keys.iter().copied().filter(|&p| !demand::non_demand(p)).collect();
        let w = k.SWITCH_W * (k.SWITCH_L * l).exp();
        for b in 1..nb {
            let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for &p in &demand {
                let (x, y) = (parts.data[p as usize * nb + b], parts.data[p as usize * nb + b - 1]);
                ab += x * y; aa += x * x; bb += y * y;
            }
            if aa > 0.0 && bb > 0.0 {
                m[b] *= 1.0 + w * (1.0 - ab / (aa * bb).sqrt()).max(0.0);
            }
        }
    }
    if k.VIB_L != 0.0 && parts.keys.contains(&P::vib) {
        let vib = &parts.data[P::vib as usize * nb..(P::vib as usize + 1) * nb];
        m.iter_mut().zip(vib).for_each(|(v, s)| *v *= (k.VIB_L * l * run_share * s.clamp(0.0, 1.0)).exp());
    }
    // 3c attempt 3 (gates altj/altj2 lost 4K rows at all levels while the hard-play loop saw none; 3c's replays: 4K single
    // trills lose more on own mid-level plays, not on top ones): every bin × (1 + ALTJ_LW·e^(ALTJ_L·L)·its share of rows that
    // are fast alternating re-strikes)
    if k.ALTJ_LW != 0.0 && parts.keys.contains(&P::altj) {
        let w = k.ALTJ_LW * (k.ALTJ_L * l).exp();
        let (alt, rows) = (parts.get(P::altj), parts.get(P::rows));
        m.iter_mut().enumerate().for_each(|(b, v)| if rows[b] > 0.0 { *v *= 1.0 + w * alt[b] / rows[b] });
    }
    let (before, mut after) = (parts_sum(parts), vec![0.0f64; nb]);
    let ln_m =if k.OD_LN != 0.0 || k.OD_LN_L != 0.0 {
        window.powf(-(k.OD_LN + k.OD_LN_L * l))
    } else { 1.0 };
    // LN ease at the top only (zero below the hinge), strongest in LN-heavy stretches: top players and the per-note net agree
    // LN-heavy stretches play easier than rated (study 2026-11-18), own replays the reverse at lower levels (LN_BASE)
    let top = (l - k.LN_TOP_L0).max(0.0);
    let mut ln_f = vec![ln_m; nb];
    let mix = k.LN_TOP_MIX * (keys as f64 / 7.0).powf(k.LN_TOP_MIX_X);
    if top > 0.0 && (k.LN_TOP != 0.0 || mix != 0.0) {
        let share: Vec<f64> = (0..nb).map(|b| {
            let (mut lnv, mut all) = (0.0, 0.0);
            for &p in parts.keys.iter().filter(|&&p| !demand::non_demand(p)) {
                let v = parts.data[p as usize * nb + b];
                all += v;
                if matches!(p, P::ln | P::ln_rel) { lnv += v }
            }
            if all > 0.0 { lnv / all } else { 0.0 }
        }).collect();
        let w = (k.LN_TOP_WIN / k.BIN).round() as usize;
        let mut acc = 0.0;
        for b in 0..nb {
            acc += share[b] - if w > 0 && b >= w { share[b - w] } else { 0.0 };
            let s = if w == 0 { 1.0 } else { acc / (b + 1).min(w) as f64 };
            // top players: LN-heavy stretches easier, mixed ones (rice under held LNs) harder (7K panel by level × LN share)
            ln_f[b] = ln_m * (-k.LN_TOP * top * s.max(0.0).powf(k.LN_TOP_P)).exp(); // the rolling sum drifts below 0: NaN at a fractional power
            m[b] *= (mix * top * (4.0 * s * (k.LN_TOP_MIX_C - s) / (k.LN_TOP_MIX_C * k.LN_TOP_MIX_C)).max(0.0)).exp();
        }
    }
    for &p in parts.keys.clone().iter().filter(|&&p| !demand::non_demand(p)) {
        let is_ln = matches!(p, P::ln | P::ln_rel);
        parts.data[p as usize * nb..(p as usize + 1) * nb].iter_mut().zip(&m).enumerate().for_each(|(b, (v, f))| { *v *= f * if is_ln { ln_f[b] } else { 1.0 }; after[b] += *v; });
    }
    // the total follows its demand parts (an LN-only factor moves only their share of it)
    follow(total, parts, |b| if before[b] > 0.0 { after[b] / before[b] } else { m[b] });
}

/// Scales the total per bin and its scroll reading with it, so `total − sv_raw/BIN` (the SV-free total skills and execution
/// read) stays the notes' own (gate altj3: a bin-varying factor left sv_raw behind and moved Tech with the scroll).
fn follow(total: &mut [f64], parts: &mut Parts, f: impl Fn(usize) -> f64) {
    let nb = parts.nbins;
    let sv = if parts.keys.contains(&P::sv_raw) { Some(P::sv_raw as usize * nb) } else { None };
    for (b, t) in total.iter_mut().enumerate() {
        let g = f(b);
        *t *= g;
        if let Some(o) = sv { parts.data[o + b] *= g }
    }
}

fn parts_sum(parts: &Parts) -> Vec<f64> {
    let nb = parts.nbins;
    let mut s = vec![0.0f64; nb];
    for &p in parts.keys.iter().filter(|&&p| !demand::non_demand(p)) {
        parts.data[p as usize * nb..(p as usize + 1) * nb].iter().enumerate().for_each(|(b, v)| s[b] += v);
    }
    s
}

fn surfaces(total: &mut [f64], parts: &mut Parts, first: f64, keys: usize, k: &crate::params::Knobs) {
    let (x, l) = ((keys as f64 / 7.0).ln(), (first.max(1e-6) / k.SURF_REF).ln());
    let basis = [x, x * x, l, x * l, l * l];
    let nb = parts.nbins;
    let (mut before, mut after) = (vec![0.0f64; nb], vec![0.0f64; nb]);
    for &p in parts.keys.clone().iter().filter(|&&p| !demand::non_demand(p)) {
        let c = &k.SURF[5 * p as usize..5 * p as usize + 5];
        let m = c.iter().zip(&basis).map(|(c, b)| c * b).sum::<f64>().exp();
        let s = &mut parts.data[p as usize * nb..(p as usize + 1) * nb];
        for (b, v) in s.iter_mut().enumerate() {
            before[b] += *v;
            *v *= m;
            after[b] += *v;
        }
    }
    follow(total, parts, |b| if before[b] > 0.0 { after[b] / before[b] } else { 1.0 });
}
