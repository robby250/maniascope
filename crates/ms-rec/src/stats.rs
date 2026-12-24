//! Player ability in chart-difficulty units, using the existing personal model. A skill estimate is the difficulty giving
//! 96% displayed accuracy on a diverse set of that player's representative chart shapes. It is not a raw regression
//! coefficient, an average of personal bests, or a claimed population percentile. No chart analyses or model fits are
//! started by this page.
use crate::dans;
use crate::engine::{Engine, Now};
use crate::evidence::{personal_row, Evidence, FeatureSource};
use crate::history::play_history;
use crate::catalog::SUPPORTED_KEYS;
use ms_calc::py::round_digits;
use ms_calc::val::Dict;
use ms_data::store::{Db, Result};
use ms_model::personal::{self, Fit};
use ms_model::session::{WARMUP_MAX, WARMUP_MINUTES};
use ms_model::predict::{ChartSession, Feats, HashMap, KeyState, PredModel, PredSession};
use ms_model::skills;
use ms_model::warmup::Model;
use std::collections::BTreeMap;
use std::sync::Arc;

pub const TARGET: f64 = 0.96; // user 2026-11-10: "we should put this at like 96%" (was .94)
// Stats reads the best of 3 attempts on a good day (user 2026-11-17; was one top-30 % attempt at recent form): the expected
// best of three draws on the player's attempt-to-attempt spread (E max of 3 N(0,1)), on a top-40 % day of the keymode's
// fitted day-to-day form (FormPrior). Own 7K rice 10th+ → Gamma, LN Gamma → Azimuth−, 4K Gamma− → Gamma+; tester LN 9th− kept.
const BEST_OF_3_Z: f64 = 0.846;

const GOOD_DAY_Z: f64 = 0.253; // top-40 % day (user: "a tiny bit worse" than top 30 %)

/// Per keymode, the sd of log lazer miss between completed attempts of one chart at one rate (pooled, degrees-of-freedom
/// corrected): how much better than its average a good attempt goes. Keymodes with under 20 repeated charts take every
/// keymode's pool. Only recorded attempts (lazer, stable): the website keeps one best per map, so two website rows of a chart
/// are a ~95 % and a ~99.9 % score years apart, not two tries (user 2026-12-06: 4K read Gamma, plays and offers Beta−;
/// they made the 4K spread 0.59 against 7K's 0.29).
fn attempt_sd(rows: &[&Evidence]) -> HashMap<i64, f64> {
    let mut groups: HashMap<(i64, &str, u64), Vec<f64>> = HashMap::default();
    for r in rows.iter().filter(|r| r.completed && r.y_lazer < 0. && crate::evidence::recorded(&r.src)) {
        groups.entry((r.keys, r.chart.as_str(), r.rate.to_bits())).or_default().push(r.y_lazer);
    }
    let mut by: HashMap<i64, (f64, f64, usize)> = HashMap::default(); // squares, degrees of freedom, charts
    for ((k, _, _), v) in groups.iter().filter(|g| g.1.len() >= 2) {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        for key in [*k, 0] {
            let e = by.entry(key).or_default();
            e.0 += v.iter().map(|y| (y - m).powi(2)).sum::<f64>();
            e.1 += v.len() as f64 - 1.;
            e.2 += 1;
        }
    }
    let sd = |e: &(f64, f64, usize)| (e.0 / e.1).sqrt();
    let all = by.get(&0).filter(|e| e.2 >= 20).map_or(0., sd);
    by.iter().filter(|(k, _)| **k != 0).map(|(k, e)| (*k, if e.2 >= 20 { sd(e) } else { all })).collect()
}

const FORM_SESSIONS: usize = 12;
const BINS: usize = 10;                 // rating deciles of the keymode's charts a ★ level reads
const HISTORY_BW: f64 = 1.;            // months: Gaussian smoothing of the monthly history (a peak month stays visible)
const HISTORY_SUPPORT: f64 = 20.;      // smoothed plays near the level a month needs to be measured, not rough
const HISTORY_ROUGH: f64 = 3.;         // under it a month is left out of the history
const VIBRO: &str = "vibro";

#[derive(Clone, Default)]
pub struct Group {
    pub value: Option<f64>,
    pub low: f64,
    pub high: f64,
    pub current: Option<f64>,
    pub slope: f64,
    pub maps: usize,
    pub plays: usize,
    pub newest: f64,
    pub confidence: &'static str,
    pub references: usize,
    pub tested_to: f64,
    pub extrapolated: bool,
    pub activation: f64,
    pub dan: Option<String>, // Vibro: its dan from the vibro dan songs (vibro tiers are in vibro speed, not ★)
}

#[derive(Clone, Default)]
pub struct FormSession {
    pub t: f64,
    pub hours: f64,
    pub plays: Vec<(f64, f64, &'static str)>, // clock, value, mark
}

#[derive(Clone, Default)]
pub struct FormHistory {
    pub sessions: Vec<FormSession>,
    pub warmup: f64,
    pub fatigue: f64,       // points lost per hour of play past the onset
    pub fatigue_onset: f64, // minutes of recent play before fatigue costs
    pub fatigue_tau: f64,   // minutes: how fast played load recovers
    pub good_day: f64, // the form a good day adds to the shown level, log miss against the model (− = better): −GOOD_DAY_Z·√(day-to-day form variance)
}

/// One month of the level history (`Ctx::history`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Month {
    pub month: i64,
    pub level: f64,
    pub plays: usize, // the month's recorded plays of the keymode, every chart (Random, Vibro too) and level
    pub near: f64, // those near the player's limit, the ones the level reads
    pub rough: bool, // fewer than HISTORY_SUPPORT (smoothed) near ones: drawn dotted
}

#[derive(Clone, Default)]
pub struct Page {
    pub keys: i64,
    pub groups: BTreeMap<String, Group>,
    pub order: Vec<String>,
    pub history: Vec<Month>,
    pub now: f64,
    pub form: Option<FormHistory>,
    pub evidence: (usize, usize, f64),
    pub peak: Option<(i64, f64)>,
    pub maps: usize,
    pub plays: usize,
    pub check: Check,
    pub session: bool,
}

/// Expected vs actual over the last CHECK_DAYS (`check`).
#[derive(Clone, Default)]
pub struct Check {
    pub bands: Vec<CheckBand>,
    pub families: Vec<CheckFamily>,
    pub plays: usize,
}

#[derive(Clone, Default)]
pub struct CheckBand {
    pub name: &'static str,
    pub n: usize,
    pub expected: f64, // mean forecast (shown accuracy, 0–1)
    pub actual: f64,   // median result
    pub above: f64,    // share of plays above their forecast
}

#[derive(Clone, Default)]
pub struct CheckFamily {
    pub family: String,
    pub delta: f64, // mean result − forecast, shown points
    pub charts: usize,
    pub above: f64,
}

pub struct Profile {
    pub pages: BTreeMap<i64, Page>,
}

pub struct Current {
    pub target: f64,
    pub pages: BTreeMap<i64, Page>,
    pub phase: String,
}

/// Each tier's (log miss, songs) made non-decreasing up the ladder by pooling violators weighted by their songs, so every
/// dan song has a say and one song predicted easy can't carry a tier past harder ones (user 2026-11-11: "check expected acc
/// on all dan songs").
fn pooled(y: &[Option<(f64, f64)>]) -> Vec<Option<f64>> {
    let mut blocks: Vec<(f64, f64, Vec<usize>)> = Vec::new(); // (mean, weight, tiers)
    for (j, &(v, w)) in y.iter().enumerate().filter_map(|(j, v)| v.as_ref().map(|v| (j, v))) {
        blocks.push((v, w, vec![j]));
        while blocks.len() > 1 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
            let (v2, w2, j2) = blocks.pop().unwrap();
            let (v1, w1, j1) = blocks.last_mut().unwrap();
            *v1 = (*v1 * *w1 + v2 * w2) / (*w1 + w2);
            *w1 += w2;
            j1.extend(j2);
        }
    }
    let mut out = vec![None; y.len()];
    for (v, _, js) in blocks {
        js.into_iter().for_each(|j| out[j] = Some(v));
    }
    out
}

/// The fractional tier where the tiers' log(1 − acc) crosses `goal`: a tier below the easiest or above the hardest when
/// every known one is on the same side.
fn crossing(y: &[Option<f64>], goal: f64) -> Option<f64> {
    let known: Vec<(usize, f64)> = y.iter().enumerate().filter_map(|(j, v)| v.map(|v| (j, v))).collect();
    let Some(j) = known.iter().filter(|x| x.1 <= goal).map(|x| x.0).max() else { // none at or above the goal
        return known.first().map(|k| k.0 as f64 - 1.);
    };
    let Some(&(i, v)) = known.iter().find(|k| k.0 > j) else { return Some(j as f64 + 1.) };
    let at = y[j].unwrap();
    Some(j as f64 + (i - j) as f64 * (goal - at) / (v - at))
}

/// Fractional tier where per-tier (log miss vs mark, songs) crosses the mark. Past the group's own songs inside the ladder
/// the songs measure nothing: LN General has songs to 4th only (hard LN songs all read a specialty), so a Gamma player
/// read 6th from the low tiers' slope. Off the ladder's ends it stays (below 0th, Stellium+).
/// Inside the ladder the crossing is read off a local-linear fit over the tiers (songs as weights, DAN_BANDWIDTH tiers): where
/// several tiers sit at the mark, the first one past it decided alone, and 0.1 log miss (~0.5 % accuracy) moved a reading
/// by five tiers (user 2026-11-15, an LN player's Inverse: 5th–9th all within ±0.17 of their mark, read 4.8 or 9+).
/// → (tier, the fit's slope there in log miss per tier; None off the ladder's ends).
fn dan_crossing(y: &[Option<(f64, f64)>]) -> Option<(f64, Option<f64>)> {
    (y.iter().flatten().count() >= 2).then_some(())?;
    let at = crossing(&pooled(y), 0.)?;
    let (first, last) = (y.iter().position(Option::is_some)?, y.iter().rposition(Option::is_some)?);
    (!(at > last as f64 && last + 1 < y.len()) && !(at < first as f64 && first > 0)).then_some(())?;
    if at < first as f64 || at > last as f64 {
        return Some((at, None));
    }
    let mut prev = (first as f64, local_line(y, first as f64));
    if prev.1 .0 >= 0. {
        return Some((at, Some(prev.1 .1)));
    }
    for i in 1..=(last - first) * 100 {
        let x = first as f64 + i as f64 / 100.;
        let v = local_line(y, x);
        if v.0 >= 0. {
            let t = (0. - prev.1 .0) / (v.0 - prev.1 .0);
            return Some((prev.0 + (x - prev.0) * t, Some(prev.1 .1 + t * (v.1 - prev.1 .1))));
        }
        prev = (x, v);
    }
    Some((at, Some(prev.1 .1)))
}

/// Piecewise-linear through (at, value) anchors, flat past the ends.
fn anchored(anchors: &[(f64, f64)], at: f64) -> f64 {
    if at <= anchors[0].0 {
        return anchors[0].1;
    }
    anchors.windows(2).find(|w| at <= w[1].0).map_or(anchors[anchors.len() - 1].1, |w| w[0].1 + (w[1].1 - w[0].1) * (at - w[0].0) / (w[1].0 - w[0].0).max(1e-12))
}

/// A dan chart's credit in tiers at accuracy `acc` against its pass mark `bar`, mania-tracker's rule (MIT, aleju03/mania-hub
/// `algorithms/player/dan-credit.ts`): over the mark up to +1.5 tiers by the share of the headroom to 100 % used (7K rice on
/// its own accuracy curve, 4K LN by the margin itself); under it down to −1.5 (LN −1.75) within 5 % (LN 3 %, 4K LN 6 %),
/// further under none. Rice forgives a near miss (1 % under: −0.51), LN hardly (−1.25).
/// ponytail: its half bonus for 4K jack-led rice charts is left out: a reading sits at or under the mark, where it never applies.
fn dan_credit(acc: f64, bar: f64, ln: bool, keys: i64) -> Option<f64> {
    const ABOVE: [(f64, f64); 6] = [(0., 0.), (0.25, 0.), (0.675, 0.2), (0.75, 0.7), (0.875, 1.1), (1., 1.5)];
    const BELOW: &[(f64, f64)] = &[(0., 0.), (0.2, -0.5075), (0.8, -1.25), (1., -1.5)];
    const LN_BELOW: &[(f64, f64)] = &[(0., 0.), (1. / 3., -1.25), (2. / 3., -1.5), (1., -1.75)];
    const LN4_ABOVE: [(f64, f64); 6] = [(0., 0.), (0.01, 0.), (0.015, 0.15), (0.02, 0.3), (0.025, 0.5), (0.027, 0.7)];
    const LN4_BELOW: &[(f64, f64)] = &[(0., 0.), (1. / 6., -0.5075), (4. / 6., -1.25), (5. / 6., -1.5), (1., -1.75)];
    const RICE7_ACC: [(f64, f64); 9] = [(0.96, 0.96), (0.965, 0.973), (0.97, 0.9782), (0.975, 0.9829), (0.98, 0.988), (0.985, 0.9919), (0.99, 0.995), (0.995, 0.9984), (1., 1.)];
    let (window, below) = match (ln, keys) {
        (true, 4) => (0.06, LN4_BELOW),
        (true, _) => (0.03, LN_BELOW),
        _ => (0.05, BELOW),
    };
    let delta = acc - bar;
    if delta < -window - 1e-9 {
        return None;
    }
    if delta < -1e-9 {
        return Some(anchored(below, (-delta / window).min(1.)));
    }
    if ln && keys == 4 {
        return Some(anchored(&LN4_ABOVE, delta));
    }
    let delta = if !ln && keys == 7 && acc >= RICE7_ACC[0].0 { anchored(&RICE7_ACC, acc) - bar } else { delta };
    Some(anchored(&ABOVE, (delta.max(0.) / (1. - bar).max(0.04)).min(1.)))
}

/// How far under the mark a dan reading still credits (`dan_reading`).
const NEAR_MISS: f64 = 0.01;

/// mania-tracker's near-miss credit on the ladder's fitted accuracy curve: the best tier + credit along it, down to 1 % under
/// the mark (its first anchor on rice, LN and 4K LN alike). Rice forgives that 1 % for half a tier, LN hardly, so rice reads
/// up to a third of a tier past the mark's crossing and LN at it (user 2026-11-15: rice read a third to half a tier under
/// mania-tracker while LN matched). Further under, its credits come from rare real passes; predicted, every hard song
/// would credit there and rice read Azimuth. Off the ladder's ends the crossing stays.
/// → (credited tier, the fit's slope at the chosen point in log miss per tier).
fn dan_reading(y: &[Option<(f64, f64)>], bar: f64, ln: bool, keys: i64) -> Option<(f64, Option<f64>)> {
    let (at, slope) = dan_crossing(y)?;
    if slope.is_none() {
        return Some((at, None));
    }
    let (first, last) = (y.iter().position(Option::is_some)?, y.iter().rposition(Option::is_some)?);
    let best = (0..=(last - first) * 100).filter_map(|i| {
        let x = first as f64 + i as f64 / 100.;
        let (v, s) = local_line(y, x);
        let acc = 1. - (1. - bar) * v.exp();
        (acc >= bar - NEAR_MISS).then_some(())?;
        Some((x + dan_credit(acc, bar, ln, keys)?, s))
    }).max_by(|a, b| a.0.total_cmp(&b.0));
    Some(best.map_or((at, slope), |(p, s)| (p.max(at), Some(s))))
}

/// The tiers' weighted local-linear fit at tier `x` → (value, slope per tier).
fn local_line(y: &[Option<(f64, f64)>], x: f64) -> (f64, f64) {
    let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0., 0.);
    for (j, (v, m)) in y.iter().enumerate().filter_map(|(j, v)| v.map(|v| (j as f64 - x, v))) {
        let w = m * (-0.5 * (j / DAN_BANDWIDTH).powi(2)).exp();
        (s, sx, sy, sxx, sxy) = (s + w, sx + w * j, sy + w * v, sxx + w * j * j, sxy + w * j * v);
    }
    let d = s * sxx - sx * sx;
    if d.abs() < 1e-12 { (sy / s, 0.) } else { ((sy * sxx - sx * sxy) / d, (s * sxy - sx * sy) / d) }
}

/// Tiers each side whose songs shape a dan reading's local fit.
const DAN_BANDWIDTH: f64 = 1.5;

/// One reading for every Stats row (plan 2026-11-11 P5): bins of charts in difficulty order, each bin's (log of its mean
/// predicted miss against its mark, charts, ln rating); where the pooled curve crosses the mark. → (ln rating there, the
/// curve's slope there in log miss per ln rating, the bins' spread around the curve in log miss). None off the ends.
fn reading(bins: &[Option<(f64, f64, f64)>]) -> Option<(f64, f64, f64)> {
    let pooled = pooled(&bins.iter().map(|b| b.map(|b| (b.0, b.1))).collect::<Vec<_>>());
    let at = crossing(&pooled, 0.)?;
    let known: Vec<(f64, f64, f64)> = bins.iter().zip(&pooled).filter_map(|(b, p)| Some((b.as_ref()?.2, (*p)?, b.as_ref()?.1))).collect();
    (known.len() >= 2 && at >= 0. && at <= (bins.len() - 1) as f64).then_some(())?;
    // the bracketing bins: the last at or under the mark and the next one over it
    let j = bins.iter().zip(&pooled).enumerate().filter(|(i, (b, p))| b.is_some() && p.is_some_and(|p| p <= 0.) && (*i as f64) <= at).map(|x| x.0).max()?;
    let i = (j + 1..bins.len()).find(|&i| bins[i].is_some()).unwrap_or(j);
    let (xj, pj) = (bins[j]?.2, pooled[j]?);
    let (x, slope) = if i == j { (xj, 0.) } else {
        let (xi, pi) = (bins[i]?.2, pooled[i]?);
        let t = if pi > pj { (0. - pj) / (pi - pj) } else { 0. };
        (xj + t * (xi - xj), if xi > xj { (pi - pj) / (xi - xj) } else { 0. })
    };
    let w: f64 = known.iter().map(|k| k.2).sum();
    let spread = (bins.iter().zip(&pooled).filter_map(|(b, p)| Some(b.as_ref()?.1 * (b.as_ref()?.0 - (*p)?).powi(2))).sum::<f64>() / w).sqrt();
    Some((x, slope, spread))
}

/// ★ bins: charts (ln rating, predicted miss) in BINS equal-count rating quantiles, each against TARGET.
fn rating_bins(mut charts: Vec<(f64, f64)>) -> Vec<Option<(f64, f64, f64)>> {
    charts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = charts.len();
    let bins = BINS.min(n);
    (0..bins).map(|b| {
        let part = &charts[b * n / bins..(b + 1) * n / bins];
        let m = part.len() as f64;
        (m > 0.).then(|| ((part.iter().map(|c| c.1).sum::<f64>() / m).max(1e-6).ln() - (1. - TARGET).ln(), m, part.iter().map(|c| c.0).sum::<f64>() / m))
    }).collect()
}

struct Ctx<'a> {
    model: &'a PredModel,
    fit: &'a Fit,
    warmup: &'a Arc<Model>,
    b: &'a Basis,
    dicts: HashMap<(String, u64), Arc<Dict>>,
    shown: (f64, f64), // displayed log miss = a + b · the model's
    attempt_sd: HashMap<i64, f64>, // attempt_sd
    stable_loss: ms_data::store::StableLoss, // the player's stable loss from lazer's, for stable dan marks
}

impl Ctx<'_> {
    fn feats(&self, r: &Evidence) -> &Feats {
        &self.b.fitted.rows.feats[r.f]
    }

    fn dict(&self, r: &Evidence) -> Option<&Arc<Dict>> {
        self.dicts.get(&(r.chart.clone(), r.rate.to_bits()))
    }

    /// Predicted lazer miss of a chart as the playlist predicts an unseen one: rested, warm, neutral form, no rust, practised
    /// once (the model's retry gain). `id` never matches a played chart, so own scores on it get no say.
    fn miss(&self, f: &Feats, id: &str, rate: f64) -> Option<f64> {
        let families = self.b.c.families.len();
        let neutral = KeyState { form: vec![0.; families + 1], penalty: vec![0.; families], session: 0., session_tau: 1., fatigue: 0., activation: vec![10.; families], warmth: 10., rust: 0. };
        let mut session = PredSession { warm: true, by_keys: HashMap::default(), charts: HashMap::default() };
        session.by_keys.insert(f.keys, neutral);
        session.charts.insert(id.to_string(), ChartSession { retried: true, ..ChartSession::default() });
        let miss = (1. - self.model.predict(f, id, None, rate, &session).ok()?.acc_mid).max(1e-6);
        Some((self.shown.0 + self.shown.1 * miss.ln()).exp())
    }

    /// Rating on the series' dan ladder where the player's predicted accuracy on the group's dan songs crosses the series'
    /// pass mark (user 2026-11-11: "estimated acc on each dan course/map", "each dan's acc target"). Overall reads every
    /// song of a tier (the course's accuracy), a skill only the songs demanding it. Predicted as the playlist predicts an
    /// unseen chart, rested, warm and in neutral form, practised once (the model's retry gain): own scores on dan charts
    /// get no say, old ones would drag it (user 2026-11-11). None below two tiers with such songs.
    fn dan_value(&self, series: &str, group: &str) -> Option<(f64, Option<f64>)> {
        let (at, slope) = self.dan_position(series, group)?;
        // Off the ladder the songs measure nothing: the own-charts reading stays, and the dan reads "below 0th" or "Stellium+".
        let tiers = dans::tiers(series)?;
        (-0.5..=tiers.len() as f64 - 0.5).contains(&at).then_some(())?;
        // log miss per ln rating: per tier over the ladder's ln rating per tier there
        let j = (at.floor().max(0.) as usize).min(tiers.len().saturating_sub(2));
        let step = tiers.get(j + 1).map_or(0., |t| t.1 - tiers[j].1);
        Some((dans::rating_at(series, at)?, slope.filter(|s| *s > 0. && step > 0.).map(|s| s / step)))
    }

    /// The player's fractional tier on the series for `group`, read from the predicted accuracy on its songs (`dan_reading`).
    fn dan_position(&self, series: &str, group: &str) -> Option<(f64, Option<f64>)> {
        let tiers = dans::tiers(series)?;
        // Each tier's own pass mark, y = log miss against it (crossing at 0). A stable mark is met in stable units: each song's
        // lazer miss × the player's stable/lazer miss ratio at that accuracy × e^(STABLE_LN_Y × LN share) (user 2026-11-13:
        // "doing the acc targets for all dans for stable then converting the acc to lazer").
        let pass = |tier: &str| dans::pass(series, tier);
        let songs = dans::songs(series, &self.b.c);
        let (mut y, mut bar) = (Vec::new(), None);
        // Each song counts by its standing in the skill (user 2026-11-13: every 7K skill read the same 7.7): dan songs hold every
        // skill above the card's cut, so counting each counted song fully made every skill's songs the same set.
        let weight = |skills: &[(&str, f64)]| if group == "overall" { 1. } else { skills.iter().find(|s| s.0 == group).map_or(0., |s| s.1).powi(2) };
        let floor = skills::cut().powi(2);
        for (tier, _) in tiers {
            let picked: Vec<(String, &Feats, f64)> = songs.get(tier).into_iter().flatten().enumerate()
                .map(|(i, (f, skills))| (format!("dan:{series}:{tier}:{i}"), f, weight(skills))).filter(|p| p.2 >= floor).collect();
            let Some((mark, stable)) = pass(tier) else { y.push(None); continue };
            bar.get_or_insert(mark);
            let misses: Vec<(f64, f64)> = picked.iter().filter_map(|(id, f, w)| {
                let lazer = self.miss(f, id, 1.)? * (-BEST_OF_3_Z * self.attempt_sd.get(&f.keys).copied().unwrap_or(0.)).exp();
                Some((if stable { self.stable_loss.stable(lazer) * (crate::evidence::STABLE_LN_Y * f.z_tail[0]).exp() } else { lazer }, *w))
            }).collect();
            let mass: f64 = misses.iter().map(|m| m.1).sum();
            y.push((mass > 0.).then(|| ((misses.iter().map(|m| m.0 * m.1).sum::<f64>() / mass).max(1e-6).ln() - (1. - mark).ln(), mass)));
        }
        dan_reading(&y, bar?, series.contains("LN"), series.split('K').next().and_then(|k| k.parse().ok()).unwrap_or(7))
    }

    /// [(month, ability)]: today's overall ability moved by how much better or worse each month's recorded plays went
    /// against their predictions. Lazer keeps every play; website/stable top-100s keep only bests and are left out, so a
    /// new install shows little or no history. Months with less than HISTORY_SUPPORT (smoothed) plays near the player's
    /// level are rough (shown dotted), under HISTORY_ROUGH left out (user 2026-12-06: 158 easy 4K plays in November and
    /// the history still ended in May; "the graph should show until present day and show with dots if there's not enough
    /// data").
    /// `local`: the keymode's recorded plays, counted per month for the tooltip (user 2026-12-20: "49 plays in december"
    /// beside 164, the 49 being only those near the limit).
    fn history(&self, keys: i64, overall: Option<&Group>, local: &[&Evidence]) -> Vec<Month> {
        let (Some(g), Some((start, se, sw, count))) = (overall.filter(|g| g.value.is_some()), self.fit.monthly.get(&keys)) else { return Vec::new() };
        let n = sw.len();
        let smooth = |i: usize, v: &[f64]| (0..n).map(|j| (-0.5 * ((i as f64 - j as f64) / HISTORY_BW).powi(2)).exp() * v[j]).sum::<f64>();
        let months: Vec<usize> = (0..n).filter(|&i| smooth(i, count) >= HISTORY_ROUGH && sw[i] > 0.).collect(); // plays, not their weights
        let Some(&last) = months.last() else { return Vec::new() };
        let level = |i: usize| smooth(i, se) / smooth(i, sw);
        let now = level(last); // the latest played month is today's ability
        let plays = |m: i64| local.iter().filter(|r| r.t.floor() as i64 == m).count();
        months.into_iter().map(|i| Month { month: start + i as i64, level: g.value.unwrap() * ((now - level(i)) / g.slope).exp(), plays: plays(start + i as i64), near: count[i],
                                           rough: smooth(i, count) < HISTORY_SUPPORT }).collect()
    }

    /// The last sessions play by play: accuracy points against the model's rested expectation (at 95 %), each play marked
    /// warm-up, peak, bad or fading; the fitted warm-up cost and fatigue per hour beside them.
    fn form_history(&self, keys: i64, local: &[&Evidence]) -> Option<FormHistory> {
        if !self.fit.keys.contains(&keys) {
            return None;
        }
        let c = &self.b.c;
        let rows: Vec<personal::Row> = local.iter().map(|r| personal_row(r, r.y, 0.)).collect();
        let transfer = crate::recommender::family_transfer(c);
        let steps = personal::steps(c, &rows, &self.b.fitted.rows.feats, &transfer, personal::GAP, personal::COOLING);
        let mut ids: Vec<i64> = steps.iter().map(|s| s.session).collect();
        ids.sort_unstable();
        ids.dedup();
        let keep: std::collections::HashSet<i64> = ids[ids.len().saturating_sub(FORM_SESSIONS)..].iter().copied().collect();
        let points = |shift: f64| 100. * 0.05 * (1. - shift.clamp(-3., 3.).exp());
        let p = self.warmup.parameters(keys);
        let unit = if p.log_rate { 3. } else { 1. };
        let mut sessions: Vec<(i64, Vec<&personal::Step>)> = Vec::new();
        for s in steps.iter().filter(|s| keep.contains(&s.session)) {
            match sessions.iter_mut().find(|x| x.0 == s.session) {
                Some(x) => x.1.push(s),
                None => sessions.push((s.session, vec![s])),
            }
        }
        if sessions.is_empty() {
            return None;
        }
        let out = sessions.into_iter().map(|(_, plays)| {
            let at = |s: &personal::Step| local[s.row];
            let first = at(plays[0]).ts.unwrap_or(0.) - plays[0].seconds;
            // Warm-up = the live phase's rule. The fitted readiness loss can't mark it: with 10-minute cooling it stays
            // above any threshold all session, so every play read as warm-up (user 2026-11-02).
            let cold = warm_up_marks(plays.iter().map(|s| s.seconds));
            // fading: the play began with played load past the fitted onset (every keymode's completions, as live)
            let tired = |start: f64| personal::fatigue_hours(self.warmup.history.iter().filter(|c| c.end <= start)
                .map(|c| personal::tiring(c.played_seconds / 60., start - c.end, p.fatigue_tau)).sum(), p.fatigue_onset) > 0.;
            let values: Vec<(f64, f64, bool, bool)> = plays.iter().zip(cold).map(|(s, cold)| {
                let r = at(s);
                let m = self.model.personal(self.feats(r), &r.chart, r.b, round_digits(r.rate, 3)).0;
                let start = r.ts.unwrap_or(0.) - s.seconds;
                ((start - first) / 60., points(r.y_lazer - m), cold, p.fatigue > 0. && tired(start))
            }).collect();
            let n = values.len() as f64;
            let centre = values.iter().map(|v| v.1).sum::<f64>() / n;
            let spread = 0.3f64.max((values.iter().map(|v| (v.1 - centre).powi(2)).sum::<f64>() / n).sqrt());
            let marked: Vec<(f64, f64, &'static str)> = values.iter().map(|&(clock, value, cold, tired)| {
                let mark = if cold { "warm-up" } else if value < centre - spread { "bad" } else if tired && value < centre { "fading" } else if value > centre + spread { "peak" } else { "" };
                (round_digits(clock, 1), round_digits(value, 2), mark)
            }).collect();
            FormSession { t: first, hours: marked[marked.len() - 1].0 / 60., plays: marked }
        }).collect();
        let mean = p.amplitudes.iter().sum::<f64>() / p.amplitudes.len() as f64;
        let prior = &self.warmup.prior;
        let tau = prior.by_key.get(&keys).map_or(prior.global_variance, |b| b.0);
        Some(FormHistory { sessions: out, warmup: -points(unit * (p.session + mean)), fatigue: -points(unit * p.fatigue), fatigue_onset: p.fatigue_onset, fatigue_tau: p.fatigue_tau, good_day: -GOOD_DAY_Z * tau.max(0.).sqrt() })
    }
}

/// What `build` reads of the engine: shared parts, so the profile builds on a thread of its own while selections are served.
pub struct Basis {
    pub fitted: Arc<crate::recommender::Fitted>,
    pub public: Arc<ms_data::public::Public>,
    pub calc: String,
    pub c: Arc<ms_model::predict::Consts>,
}

impl Basis {
    pub fn of(rec: &Engine) -> Self {
        Basis { fitted: rec.r.fitted.clone(), public: rec.public.clone(), calc: rec.source.calc.clone(), c: rec.c.clone() }
    }
}

pub fn build(b: &Basis, db: &Db) -> Result<Profile> {
    let f = &b.fitted;
    let target = f.display.as_ref().unwrap_or(&f.pp);
    // Without a displayed-accuracy model the pp model's log miss maps to the displayed one by the fitted line.
    let shown = if f.display.is_some() { (0., 1.) } else { f.shown };
    let usable: Vec<&Evidence> = f.rows.rows.iter().filter(|r| SUPPORTED_KEYS.contains(&r.keys) && !r.rd && f.rows.feats[r.f].overall > 0.1).collect();
    // The representative charts' features, once: Feats keep no display fields.
    let mut source = FeatureSource { public: b.public.clone(), calc: b.calc.clone(), cache: HashMap::default() };
    let mut dicts: HashMap<(String, u64), Arc<Dict>> = HashMap::default();
    source.prefetch(db, usable.iter().filter_map(|r| Some(source_key(r.sha.as_deref()?, r.rate))))?;
    for r in &usable {
        let id = (r.chart.clone(), r.rate.to_bits());
        if let std::collections::hash_map::Entry::Vacant(e) = dicts.entry(id) {
            let md5 = (r.chart.len() == 32).then_some(r.chart.as_str());
            if let (Some(d), _) = source.of(db, r.sha.as_deref(), md5, r.b, Some(r.rate))? {
                e.insert(d);
            }
        }
    }
    let ctx = Ctx { model: &target.model, fit: &target.fit, warmup: &target.warmup, b, dicts, shown, stable_loss: ms_data::store::StableLoss::of(db)?, attempt_sd: attempt_sd(&usable) };
    let month = crate::evidence::now_months();
    let mut pages = BTreeMap::new();
    // Vibro charts are mashed: only the Vibro skill reads them (Consts::vibro_chart).
    let vibro = |r: &Evidence| b.c.vibro_chart(&f.rows.feats[r.f]);
    let of_keys = |keys: i64| usable.iter().filter(|r| r.keys == keys && !vibro(r)).copied().collect::<Vec<&Evidence>>();
    let vibro_of = |keys: i64| usable.iter().filter(|r| r.keys == keys && vibro(r)).copied().collect::<Vec<&Evidence>>();
    for keys in SUPPORTED_KEYS {
        let rows = of_keys(keys);
        let known = ctx.fit.keys.contains(&keys);
        // The keymode's analysed charts, once per chart and rate: predicted miss and rating, whatever was scored on them.
        let mut charts: HashMap<(&str, u64), &Evidence> = HashMap::default();
        let vibro_rows = vibro_of(keys);
        for &row in rows.iter().chain(&vibro_rows) {
            charts.entry((row.chart.as_str(), ms_calc::py::round_digits(row.rate, 2).to_bits())).or_insert(row);
        }
        let predicted: HashMap<(&str, u64), (f64, f64)> = if known {
            charts.iter().filter_map(|(k, r)| Some((*k, (ctx.feats(r).overall.ln(), ctx.miss(ctx.feats(r), &format!("stats:{}", r.chart), ms_calc::py::round_digits(r.rate, 2))?)))).collect()
        } else { HashMap::default() };
        let mut names = vec!["overall".to_string()];
        names.extend(skills::dimensions(keys).iter().filter(|n| n.key != skills::INVERT_MOD).map(|n| n.key.clone())); // a mod, not a skill of the player's
        let mut groups: BTreeMap<String, Group> = BTreeMap::new();
        let shown = |r: &Evidence| ctx.dict(r).map_or(0., |d| d.f("overall"));
        for group in &names {
            // Vibro charts are mashed: only Vibro reads them; every other row reads the charts counted for it (P3's rank).
            let member = |r: &Evidence| if group == VIBRO { b.c.vibro_chart(ctx.feats(r)) } else {
                !b.c.vibro_chart(ctx.feats(r)) && (group == "overall" || ctx.dict(r).is_some_and(|d| skills::demanded(d).contains(&group.as_str())))
            };
            let relevant: Vec<(&(&str, u64), &&Evidence)> = charts.iter().filter(|(_, r)| member(r)).collect();
            let played: Vec<&&Evidence> = rows.iter().chain(&vibro_rows).filter(|r| r.src != "public" && member(r)).collect();
            let newest = played.iter().map(|r| r.ts.unwrap_or(0.)).fold(0., f64::max);
            let count = relevant.len();
            let read = reading(&rating_bins(relevant.iter().filter_map(|(k, _)| predicted.get(*k).copied()).collect()));
            let mut g = Group { maps: count, plays: played.len(), newest, references: count.min(BINS),
                                tested_to: relevant.iter().map(|(_, r)| shown(r)).fold(0., f64::max), ..Group::default() };
            match read {
                Some((x, slope, spread)) if slope > 0. => {
                    let value = x.exp();
                    (g.value, g.slope, g.low, g.high) = (Some(value), slope, value * (-spread / slope).exp(), value * (spread / slope).exp());
                    g.confidence = if played.len() >= 40 { "Strong history" } else if played.len() >= 10 { "Moderate history" } else { "Limited history" };
                }
                _ => {
                    // Off the charts' range: every chart predicted under (or over) the mark measures no limit.
                    g.extrapolated = count > 0 && known;
                    g.confidence = if !known || count == 0 { "Not enough evidence" } else { "Limit not measured" };
                }
            }
            groups.insert(group.clone(), g);
        }
        // One source for a skill's ★ and its dan: the dan songs' reading replaces the charts' where it exists (the same
        // estimator on the series' tiers and pass marks).
        let overall_slope = groups.get("overall").map_or(1., |g| if g.slope > 0. { g.slope } else { 1. });
        for (name, g) in groups.iter_mut().filter(|(n, _)| known && !n.ends_with("vibro")) {
            let Some(series) = dans::series(keys, dans::ability_kind(name)) else { continue };
            let Some((v, slope)) = ctx.dan_value(series, name) else { continue };
            (g.low, g.high) = match g.value { Some(old) => (g.low * v / old, g.high * v / old), None => (v, v) };
            if g.value.is_none() {
                (g.confidence, g.extrapolated) = ("From the dan songs", false);
            }
            // the value is the ladder's: so is its slope (the charts' slope, near 0 on a flat set, made today's form move
            // an LN player's Inverse 9.1 → 14.7, 2026-11-15)
            g.slope = slope.unwrap_or(overall_slope);
            g.value = Some(v);
        }
        if let Some(g) = groups.get_mut(VIBRO).filter(|g| g.value.is_some()) {
            g.dan = ctx.dan_position("4K Vibro", "overall").and_then(|(at, _)| dans::named("4K Vibro", at)).filter(|_| keys == 4);
        }
        let local: Vec<&Evidence> = rows.iter().filter(|r| r.src != "public").copied().collect();
        let form = ctx.form_history(keys, &local);
        if let Some(f) = form.as_ref().filter(|f| f.good_day != 0.) {
            for (_, g) in groups.iter_mut().filter(|(n, g)| g.value.is_some() && g.slope > 0. && n.as_str() != VIBRO) {
                let k = (-f.good_day / g.slope).exp();
                (g.value, g.low, g.high) = (g.value.map(|v| v * k), g.low * k, g.high * k);
            }
        }
        let all_local: Vec<&Evidence> = f.rows.rows.iter().filter(|r| r.keys == keys && r.src != "public").collect(); // Random and Vibro too
        let history = ctx.history(keys, groups.get("overall"), &all_local);
        pages.insert(keys, Page { keys, order: names, history: history.clone(), now: month, form, evidence: (local.len(), rows.len() - local.len(), rows.iter().map(|r| r.ts.unwrap_or(0.)).fold(0., f64::max)),
                                  peak: history.iter().filter(|h| !h.rough).map(|h| (h.month, h.level)).max_by(|a, b| a.1.total_cmp(&b.1)), maps: charts.len(), plays: rows.len(), groups, ..Page::default() });
    }
    let mut checks = checks(db)?;
    for (keys, page) in &mut pages {
        page.check = checks.remove(keys).unwrap_or_default();
    }
    Ok(Profile { pages })
}

/// Expected vs actual (plan 2026-12-19, replacing the blind-spot sentences): each keymode's last CHECK_DAYS of plays with a
/// frozen pre-play forecast, banded by that forecast, in the active client's units as they were shown.
pub fn checks(db: &Db) -> Result<HashMap<i64, Check>> {
    let units = crate::history::Shown::of(db)?;
    let latest = played_since(db, CHECK_DAYS)?;
    let mut by_keys: HashMap<i64, Vec<(f64, f64, String, Vec<&'static str>)>> = HashMap::default();
    for row in play_history(db, latest.0, false, None)? {
        let (Some(expected), Some(keys), Some(t)) = (row.expected, row.keys, row.played.as_deref().and_then(ms_data::store::timestamp)) else { continue };
        if t < latest.1 {
            continue;
        }
        let families = row.prediction.get("features").filter(|f| f.is_object()).map(ms_data::codec::from_json)
            .and_then(|v| if let ms_calc::val::Val::Dict(f) = v { Some(skills::matched_families(&f)) } else { None }).unwrap_or_default();
        by_keys.entry(keys).or_default().push((units.acc(expected), units.play(&row.stats, row.actual), row.sha256.clone().unwrap_or_default(), families));
    }
    Ok(by_keys.into_iter().map(|(k, p)| (k, check(&p))).collect())
}

/// The Stats check's window (user 2026-12-19: "last 30 days per keymode").
pub const CHECK_DAYS: f64 = 30.;
/// Forecast bands of the check (`calib recommendation_audit`'s bands): a band from CHECK_SOLID plays is drawn solid.
pub const CHECK_CUTS: [f64; 4] = [0.94, 0.955, 0.965, 0.975];
pub const CHECK_SOLID: usize = 20;
const CHECK_FAMILY_MIN: usize = 10;

/// (own plays to read, the window's first time): the newest scores of the last `days`.
fn played_since(db: &Db, days: f64) -> Result<(usize, f64)> {
    let since = ms_data::store::now() - days * 86400.;
    let mut times: Vec<String> = Vec::new();
    for t in db.prepare("SELECT played FROM scores WHERE src!='public' AND played IS NOT NULL")?.query_map([], |r| r.get::<_, String>(0))? {
        times.push(t?);
    }
    Ok((times.iter().filter(|t| ms_data::store::timestamp(t).is_some_and(|x| x >= since)).count(), since))
}

/// The check of one keymode's plays (forecast, result, chart, families; shown units): per band the plays, mean forecast, median
/// result and share above the forecast; per family (≥ CHECK_FAMILY_MIN charts, a chart's retries averaged first) the mean miss in
/// points and the share of charts above, largest miss first.
pub fn check(plays: &[(f64, f64, String, Vec<&'static str>)]) -> Check {
    let names = ["< 94", "94–95.5", "95.5–96.5", "96.5–97.5", "≥ 97.5"];
    let bands = names.iter().enumerate().map(|(b, name)| {
        let inside: Vec<&(f64, f64, String, Vec<&str>)> = plays.iter().filter(|p| CHECK_CUTS.iter().filter(|c| p.0 >= **c).count() == b).collect();
        let n = inside.len();
        let mut results: Vec<f64> = inside.iter().map(|p| p.1).collect();
        results.sort_by(f64::total_cmp);
        let median = if n == 0 { f64::NAN } else if n % 2 == 1 { results[n / 2] } else { (results[n / 2 - 1] + results[n / 2]) / 2. };
        CheckBand { name, n, expected: if n == 0 { f64::NAN } else { inside.iter().map(|p| p.0).sum::<f64>() / n as f64 }, actual: median,
                    above: if n == 0 { f64::NAN } else { inside.iter().filter(|p| p.1 > p.0).count() as f64 / n as f64 } }
    }).collect();
    let mut charts: BTreeMap<&str, BTreeMap<&str, Vec<f64>>> = BTreeMap::new();
    for p in plays {
        for family in &p.3 {
            charts.entry(*family).or_default().entry(p.2.as_str()).or_default().push(100. * (p.1 - p.0));
        }
    }
    let mut families: Vec<CheckFamily> = charts.into_iter().filter(|c| c.1.len() >= CHECK_FAMILY_MIN).map(|(family, by_chart)| {
        let means: Vec<f64> = by_chart.values().map(|e| e.iter().sum::<f64>() / e.len() as f64).collect();
        CheckFamily { family: family.to_string(), delta: means.iter().sum::<f64>() / means.len() as f64, charts: means.len(), above: means.iter().filter(|m| **m > 0.).count() as f64 / means.len() as f64 }
    }).collect();
    families.sort_by(|a, b| b.delta.abs().total_cmp(&a.delta.abs()));
    Check { bands, families, plays: plays.len() }
}

fn source_key(sha: &str, rate: f64) -> String {
    format!("{sha}@{:.3}|{}", round_digits(rate, 3), crate::engine::CALC_ID)
}

/// Cheap session overlay. This never alters the persistent skill estimate.
pub fn current(profile: &Profile, n: &Now, rec: &Engine) -> Current {
    let f = &rec.r.fitted;
    let warmup = &f.display.as_ref().unwrap_or(&f.pp).warmup;
    let view = &n.view;
    let mut pages = BTreeMap::new();
    for (keys, old) in &profile.pages {
        let keys = *keys;
        let mut page = old.clone();
        let shown_form = page.form.as_ref().map_or(0., |f| f.good_day); // already in the level: the session moves it from there
        for (group, row) in &mut page.groups {
            let skill = if group == "overall" { None } else { skills::session_skill(group, keys) };
            let family = skill.map(|s| rec.c.family(s));
            row.activation = view.activation(keys, family);
            if let Some(value) = row.value {
                let cold = if view.warm_flag { 0. } else { warmup.penalty(&rec.c, keys, skill, row.activation, 0., None, view.session_clock(), view.fatigue(keys)) };
                let correction = view.correction(keys, skill) + cold - if group == VIBRO { 0. } else { shown_form };
                row.current = Some(value * (-correction / row.slope).exp());
            }
        }
        let shown = |v: f64| v;
        page.history = old.history.iter().map(|&h| Month { level: shown(h.level), ..h }).collect();
        page.peak = old.peak.map(|(m, v)| (m, shown(v)));
        // Before a session is warm the session marker only shows the cold start, not the player's form.
        page.session = view.activation(keys, None) >= 1.5;
        pages.insert(keys, page);
    }
    Current { target: TARGET, pages, phase: n.session.phase().to_string() }
}

/// Per play of a session (map lengths in seconds): still warming up, i.e. fewer than WARMUP_MAX maps and WARMUP_MINUTES
/// played before it.
fn warm_up_marks(seconds: impl Iterator<Item = f64>) -> Vec<bool> {
    let mut played = 0.;
    seconds.enumerate().map(|(i, s)| {
        let cold = i < WARMUP_MAX && played < WARMUP_MINUTES;
        played += s / 60.;
        cold
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::{rating_bins, reading, warm_up_marks, TARGET};

    #[test]
    fn attempt_spread_counts_recorded_tries_not_website_bests() {
        let row = |src: &str, chart: &str, y: f64| crate::evidence::Evidence { y, y_lazer: y, keys: 4, t: 0., chart: chart.into(), sha: None, f: 0, convert: false, src: src.into(), client: None,
                                                    ts: Some(1.), b: None, rate: 1., key: "k".into(), rd: false, completed: true, ln: 0., overall: 1., family: "c".into() };
        let mut rows: Vec<crate::evidence::Evidence> = (0..20).flat_map(|i| [row("realm", &format!("c{i}"), -3.), row("realm", &format!("c{i}"), -3.2)]).collect();
        rows.extend((0..20).flat_map(|i| [row("public", &format!("w{i}"), -3.), row("public", &format!("w{i}"), -6.9)]));
        let sd = super::attempt_sd(&rows.iter().collect::<Vec<_>>())[&4];
        assert!((sd - 0.1f64.hypot(0.1)).abs() < 1e-9, "{sd}");
    }

    #[test]
    fn a_session_warms_after_three_maps_or_eight_minutes() {
        assert_eq!(warm_up_marks([120., 120., 120., 120., 120.].into_iter()), [true, true, true, false, false]);
        assert_eq!(warm_up_marks([300., 300., 120.].into_iter()), [true, true, false]);
    }
    use super::{crossing, dan_credit, dan_crossing, dan_reading, pooled};

    #[test]
    fn a_level_is_where_the_pooled_rating_bins_cross_the_target() {
        // 200 charts from ★ 4 to 12, predicted log miss rising 2.5 per ln ★ through the target at ★ 8.
        let charts: Vec<(f64, f64)> = (0..200).map(|i| {
            let x = (4. + 8. * i as f64 / 199.).ln();
            (x, (1. - TARGET) * (2.5 * (x - 8f64.ln())).exp())
        }).collect();
        let (x, slope, spread) = reading(&rating_bins(charts.clone())).unwrap();
        assert!((x.exp() - 8.).abs() < 0.15 && (slope - 2.5).abs() < 0.05 && spread < 0.05, "{} {slope} {spread}", x.exp());
        // One easy chart predicted hard pools with its neighbours instead of moving the level much.
        let mut odd = charts.clone();
        odd[10].1 = 0.5;
        assert!((reading(&rating_bins(odd)).unwrap().0.exp() - 8.).abs() < 0.4);
        // Every chart under the mark: no limit measured.
        assert!(reading(&rating_bins(charts.iter().map(|c| (c.0, 0.001)).collect())).is_none());
    }

    #[test]
    fn a_dan_reading_needs_songs_on_both_sides_of_the_mark() {
        let under = |v: f64| Some((v, 2.));
        // songs to 4th of 15 tiers, all passed: unmeasured, not "one tier past the last song"
        let mut y = vec![under(-1.9), under(-1.8), under(-1.5), under(-1.3), under(-1.1)];
        y.resize(15, None);
        assert_eq!(dan_crossing(&y), None);
        // every tier passed: Stellium+ stays readable (off the top)
        let all: Vec<_> = (0..15).map(|i| under(-2. + 0.1 * i as f64)).collect();
        assert_eq!(dan_crossing(&all).map(|x| x.0), Some(15.));
        // a bracketed crossing reads as before
        let mut mid = vec![under(-1.), under(-0.5), under(0.5)];
        mid.resize(15, None);
        assert!((dan_crossing(&mid).unwrap().0 - 1.5).abs() < 0.2);
        // a flat stretch at the mark reads in its middle, and 0.1 log miss moves it by about a tier, not five (an LN player's Inverse)
        let flat = |shift: f64| -> Vec<_> { [-1.4, -1.38, -1.16, -0.47, -0.2, 0.1, -0.02, 0.1, 0.17, 0.03, 0.46, 0.71, 1.13, 1.6, 1.79].iter().map(|v| under(v + shift)).collect() };
        let (low, mid, high) = (dan_crossing(&flat(0.05)).unwrap().0, dan_crossing(&flat(0.)).unwrap().0, dan_crossing(&flat(-0.05)).unwrap().0);
        assert!((4.5..9.).contains(&mid) && high - low < 1.5, "{low} {mid} {high}");
    }

    #[test]
    fn a_dan_reads_like_mania_tracker_rice_forgives_a_near_miss_and_ln_hardly() {
        assert_eq!(dan_credit(0.96, 0.96, false, 7), Some(0.));
        assert!((dan_credit(0.95, 0.96, false, 7).unwrap() + 0.5075).abs() < 1e-9);
        assert!((dan_credit(0.94, 0.95, true, 7).unwrap() + 1.25).abs() < 1e-9);
        assert_eq!(dan_credit(0.90, 0.96, false, 7), None);
        assert_eq!(dan_credit(1., 0.96, false, 7), Some(1.5));
        // accuracy falls 1.5 % a tier through the 96 % mark at tier 5: rice reads past the crossing, LN (95 %) about at it
        let y: Vec<_> = (0..12).map(|t| Some(((0.04 + 0.015 * (t as f64 - 5.)).max(0.002).ln() - 0.04f64.ln(), 2.))).collect();
        let lny: Vec<_> = y.iter().map(|v| v.map(|v| (v.0 + 0.04f64.ln() - 0.05f64.ln(), v.1))).collect();
        let lift = |y: &[Option<(f64, f64)>], bar: f64, ln: bool| dan_reading(y, bar, ln, 7).unwrap().0 - dan_crossing(y).unwrap().0;
        let (rice, ln) = (lift(&y, 0.96, false), lift(&lny, 0.95, true));
        assert!((0.05..0.6).contains(&rice) && ln.abs() < 0.05, "{rice} {ln}");
    }

    #[test]
    fn the_dan_is_where_predicted_accuracy_crosses_the_target() {
        let y = |x: f64| x.ln();
        // 94 % at log(1 − acc) = ln .06: tier 1 is easier, tier 2 harder, linear between them.
        let goal = y(0.06);
        let at = crossing(&[Some(y(0.02)), Some(y(0.04)), Some(y(0.08))], goal).unwrap();
        assert!((at - (1. + (goal - y(0.04)) / (y(0.08) - y(0.04)))).abs() < 1e-12);
        assert_eq!(crossing(&[Some(y(0.01)), Some(y(0.02)), Some(y(0.03))], goal), Some(3.)); // beyond the top
        assert_eq!(crossing(&[Some(y(0.1)), Some(y(0.2))], goal), Some(-1.)); // below the first
        assert_eq!(crossing(&[None, Some(y(0.02)), None, Some(y(0.08))], goal), Some(1. + 2. * (goal - y(0.02)) / (y(0.08) - y(0.02))));
        assert_eq!(crossing(&[None, None], goal), None);
        // A tier predicted easier than the one below pools with it by song count; a gap stays a gap.
        assert_eq!(pooled(&[Some((-3., 2.)), None, Some((-4.5, 1.)), Some((-1., 1.))]), vec![Some(-3.5), None, Some(-3.5), Some(-1.)]);
    }
}
