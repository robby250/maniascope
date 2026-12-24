//! Per-hand flow and pattern change (user 2026-11-01: "on 10k per hand patterns and how good they flow matterns A LOT more than on
//! 7k", "mental and physical endurance are different"). Descriptors only: what they weigh is fitted per keymode.
use crate::chart::Chart;

use crate::params::Knobs;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flow {
    pub broken: f64,  // speed-weighted share of a hand's notes out of finger order: not a roll, not a trill
    pub skip: f64,    // speed-weighted fingers jumped over per note
    pub change: f64,  // share of rows making a pair the last FLOW_MEMORY rows didn't have
    pub fast_ln: f64, // share of LN heads rolling onto a neighbour
    pub split: f64,   // speed-weighted share of a hand's rows that are a chord with a finger left out inside it (`1011`)
    pub imbalance: f64, // density²-weighted |L − R| / (L + R) of 1 s bins: one hand carrying the load (MinaCalc HandBalance)
    pub even: f64,      // speed-weighted share of notes whose neighbour finger repeats at the same interval (Sunny unevenness)
    pub coupling: f64,  // jack load × cross-column share of 0.5 s bins, Sunny's √S·T^1.5 over √S
    pub roll: f64,      // speed-weighted share of notes continuing a one-step roll at even timing (MinaCalc WideRangeRoll)
    pub flam: f64,      // jack-speed-weighted share of notes 1–30 ms off another column's note (MinaCalc WideRangeJJ)
    pub ohj: f64,       // speed-weighted share of a hand's jumps following a jump sharing a finger (MinaCalc OHJ, CJOHAnchor)
    pub ring: f64,      // share of ring-finger notes with a neighbour finger pressing within 0.15 s (enslaving: the ring is least independent)
    pub polyrate: f64,  // share of the slower hand's notes in 1 s stretches where the hands run at different rates (bimanual interference)
    pub isolated: f64,  // share of notes more than 0.4 s after any note: timed without a rhythmic reference (scalar timing)
    pub variety: f64,   // re-judge (masking audit): Interlude Variety on rhythm
    pub chaos: f64,     // re-judge: MinaCalc Chaos
    pub jack_comp: f64, // re-judge: Interlude jack compensation
    pub vibro_run: f64, // share of notes re-tapping their column at ≥ 9/s more than 2 s into such a run (arm-tension vibro burns out)
    pub gaps: [f64; 4], // share of a hand's presses after a gap of < 90, 90–130, 130–180, 180–260 ms on that hand (rest: ≥ 260)
    pub hold_tap: [f64; 2], // share of a hand's presses while it holds a long note: after ≥ 180 ms, faster
    pub shape_load: f64, // per hand press: distinct shapes of that hand over the last 2 s × its presses/s over the last 30 s
}

impl Flow {
    /// Kept with the chart's other execution numbers: the next calibration needn't read the file again.
    pub fn store(&self, execution: &mut crate::val::Dict) {
        for (name, v) in [("flow_broken", self.broken), ("flow_skip", self.skip), ("flow_change", self.change), ("fast_ln", self.fast_ln), ("flow_split", self.split), ("imbalance", self.imbalance), ("even", self.even), ("coupling", self.coupling), ("roll", self.roll), ("flam", self.flam), ("ohj", self.ohj), ("ring", self.ring), ("polyrate", self.polyrate), ("isolated", self.isolated), ("vibro_run", self.vibro_run), ("variety", self.variety), ("chaos", self.chaos), ("jack_comp", self.jack_comp)].into_iter().chain(GAP_NAMES.into_iter().zip(self.gaps)).chain(HOLD_NAMES.into_iter().zip(self.hold_tap)).chain([("shape_load", self.shape_load)]) {
            execution.set(name, v);
        }
    }

    /// The flow `store` kept, when it holds every descriptor (an older row lacks the newest: read the chart again).
    pub fn stored(e: &crate::val::Dict) -> Option<Flow> {
        e.get("shape_load")?;
        let g = |k: &str| e.fget(k, 0.);
        Some(Flow { broken: g("flow_broken"), skip: g("flow_skip"), change: g("flow_change"), fast_ln: g("fast_ln"), split: g("flow_split"), imbalance: g("imbalance"), even: g("even"), coupling: g("coupling"), roll: g("roll"), flam: g("flam"), ohj: g("ohj"), ring: g("ring"), polyrate: g("polyrate"), isolated: g("isolated"), vibro_run: g("vibro_run"), variety: g("variety"), chaos: g("chaos"), jack_comp: g("jack_comp"), gaps: GAP_NAMES.map(g), hold_tap: HOLD_NAMES.map(g), shape_load: g("shape_load") })
    }
}

pub const NAMES: [&str; 25] = ["flow_broken", "flow_skip", "mental", "fast_ln", "flow_split", "imbalance", "even", "coupling", "roll", "flam", "ohj", "ring", "polyrate", "isolated", "vibro_run", "variety", "chaos", "jack_comp", GAP_NAMES[0], GAP_NAMES[1], GAP_NAMES[2], GAP_NAMES[3], HOLD_NAMES[0], HOLD_NAMES[1], "shape_load"];
pub const HOLD_NAMES: [&str; 2] = ["hold_tap_slow", "hold_tap_fast"];
/// The per-hand gap profile (open loop round 3): rate pairs of one chart put the error on the gap a hand moves at, + at
/// 180–260 ms and under 90, − at 130–180 (`calib motifs --rates`, 4K and 7K): the speed curve's shape, not a pattern.
pub const GAP_NAMES: [&str; 4] = ["gap_90", "gap_130", "gap_180", "gap_260"];
const GAP_EDGES: [f64; 4] = [0.09, 0.13, 0.18, 0.26];

/// How much of a gap counts as under `edge`: 1 → 0 over ±10 % of it (log scale). A hard edge let a 2 % rate step move a
/// hand's presses across a band at once: +9 % rating from 0.92× to 0.94× (rate_sweep_is_smooth_and_uncapped, 2026-11-06).
fn under(gap: f64, edge: f64) -> f64 {
    let r = gap / edge;
    // outside ±20 % of the edge the ramp is exactly 0 or 1: no log (four edges per press, at most one of them near)
    if r > 1.2 {
        return 0.;
    }
    if r < 0.8 {
        return 1.;
    }
    (0.5 - r.ln() / 0.2).clamp(0., 1.)
}
pub const DIRECT: usize = crate::model::SR_NAMES_LEN + NAMES.len();

/// Under about 5–7 stars processing is the limit, on physically hard maps the arms are (user 2026-11-01).
fn mental_weight(stars: f64) -> f64 {
    ((9. - stars) / 3.).clamp(0., 1.)
}

/// The joint stage's inputs: the residual stage's, the new descriptors, then each over log rate and log stars. `raw` is the demand
/// before any fitted stage, so taking a stage out doesn't move the inputs.
pub fn joint_row(residual: &[f64], length_ms: f64, raw: f64, rate: f64, f: Flow, extra: &[f64]) -> Vec<f64> {
    let mut v = residual.to_vec();
    v.resize(crate::model::SR_NAMES_LEN, 0.);
    let stars = raw.max(0.05);
    v.extend([f.broken, f.skip, f.change * (1. - (-length_ms / 1000. / rate / 120.).exp()) * mental_weight(stars), f.fast_ln, f.split, f.imbalance, f.even, f.coupling, f.roll, f.flam, f.ohj, f.ring, f.polyrate, f.isolated, f.vibro_run, f.variety, f.chaos, f.jack_comp]);
    v.extend(f.gaps);
    v.extend(f.hold_tap);
    v.push(f.shape_load);
    let (r, l) = (rate.ln(), stars.ln() - 1.8);
    v.extend((0..DIRECT).map(|i| v[i] * r).collect::<Vec<_>>());
    v.extend((0..DIRECT).map(|i| v[i] * l).collect::<Vec<_>>());
    v.push(l);
    v.extend(&extra[..EXTRA.len()]);
    v.push(r); // log rate alone, after the extras: its curvature is a pair column (R11)
    v.extend(&extra[EXTRA.len()..]);
    v
}

/// Mechanism inputs the old stages read (`modes`, `execution`, `gestures`) that the residual vector lacks, appended after
/// the level so older joint bundles keep their column indices. The OD terms are the hit window's share of each mechanism.
pub const EXTRA: [&str; 10] = ["od_rice", "od_ln", "od_jack", "wide_jacks", "endurance", "cj_endurance", "smooth_switch", "vibro_sustain", "vibro_locked", "window"];
/// Inputs added after the log rate (so older bundles keep every index): `arm_share`, the notes' mean lag loss at the chart's raw
/// rating (plan 2026-12-02: the families fit took the arm state's lift back as ordinary chordjack over-rating without it);
/// `hole_walk`, the share of hole moves that walk on (demand::hole_walk_share; own 7K error rises with it). The switch strain is no
/// input: it applies after the fit (model::final_from_base `mix_factor`; a `mix_share` input, gate hm10, clamped st_3 to the public edge).
pub const TAIL: [&str; 50] = [
    "arm_share", "hole_walk",
    // W4 (plan 2026-12-04, `rich_inputs`): how each skill's difficulty is spread over the chart (ln of its bins' 50/90/99th
    // percentile and max level over its rating), the hardest 10/30/60 s against the overall, the spread of 10 s sections,
    // the longest and usual chord/column/repeat runs and shape counts, and the population net's reading of the bins
    "sp_total_50", "sp_total_90", "sp_total_99", "sp_total_max", "sp_stream_50", "sp_stream_90", "sp_stream_99", "sp_stream_max",
    "sp_jumpstream_50", "sp_jumpstream_90", "sp_jumpstream_99", "sp_jumpstream_max", "sp_handstream_50", "sp_handstream_90", "sp_handstream_99", "sp_handstream_max",
    "sp_chordjack_50", "sp_chordjack_90", "sp_chordjack_99", "sp_chordjack_max", "sp_jackspeed_50", "sp_jackspeed_90", "sp_jackspeed_99", "sp_jackspeed_max",
    "sp_ln_50", "sp_ln_90", "sp_ln_99", "sp_ln_max", "sp_technical_50", "sp_technical_90", "sp_technical_99", "sp_technical_max",
    "win_10", "win_30", "win_60", "sec_cv",
    "run_chord_max", "run_chord_90", "run_col_max", "run_col_90", "run_rep_max", "run_rep_90", "shapes_max", "shapes_90",
    "net_50", "net_90", "net_max", "net_far",
    // New inputs go last: a bundle's columns are indices into the row, so one inserted before others moves every later column
    // (2026-12-09: an input put before W4 rerated 722a's dans4k by its shipped bundle).
];

/// The skills whose spread `rich_inputs` reads ("total" is the overall's series).
pub const SPREAD: [&str; 8] = ["total", "stream", "jumpstream", "handstream", "chordjack", "jackspeed", "ln", "technical"];

/// W4 inputs of a chart-rate (names as in TAIL), from the pass's per-bin series, judgements per bin, ratings, the notes'
/// records (run columns; None: 0) and the population net's bins with its rating θ (None: 0). Levels are `skills::local_levels`
/// at LOCAL_WINDOW over the bins holding notes; every value is a ln ratio or ln(1 + count), so 0 is "as the rating says".
pub fn rich_inputs(
    series: &dyn Fn(&str) -> Option<(Vec<f64>, f64)>, notes: &[f64], overall: f64, records: Option<&[[f32; crate::notefeat::W]]>,
    net: Option<(&crate::notenet::Bins, f64, f64)>, k: &crate::params::Knobs,
) -> Vec<(&'static str, f64)> {
    let mut out: Vec<(&'static str, f64)> = Vec::new();
    let q = |v: &mut Vec<f64>, p: f64| -> f64 {
        if v.is_empty() { return 0. }
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    let ln_over = |x: f64, r: f64| if x > 0. && r > 0. { (x / r).ln() } else { 0. };
    let names = &TAIL[2..];
    let mut at = 0;
    let kept = |family: f64, v: f64| if k.RICH_DROP == family { 0. } else { v };
    for skill in SPREAD {
        let (vals, rating) = series(skill).unwrap_or_default();
        let mut lv: Vec<f64> = crate::skills::local_levels(&vals, k.LOCAL_WINDOW, k).into_iter().zip(notes).filter(|(l, n)| **n > 0. && *l > 0.).map(|(l, _)| l).collect();
        for p in [0.5, 0.9, 0.99, 1.0] {
            out.push((names[at], kept(1., ln_over(q(&mut lv, p), rating))));
            at += 1;
        }
    }
    let total = series("total").map(|s| s.0).unwrap_or_default();
    for w in [10.0, 30.0, 60.0] {
        let top = crate::skills::local_levels(&total, w, k).into_iter().fold(0f64, f64::max);
        out.push((names[at], kept(2., ln_over(top, overall))));
        at += 1;
    }
    // sections: non-overlapping 10 s spans with notes, their mean demand's level
    let span = 1usize.max((10.0 / k.BIN) as usize);
    let sec: Vec<f64> = total.chunks(span).zip(notes.chunks(span)).filter(|(_, n)| n.iter().sum::<f64>() > 0.)
        .map(|(t, _)| crate::skills::star(k.SCALE * (t.iter().sum::<f64>() / t.len() as f64).max(0.).sqrt() / k.LOCAL_TOL, k)).collect();
    let mean = sec.iter().sum::<f64>() / sec.len().max(1) as f64;
    let sd = (sec.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sec.len().max(1) as f64).sqrt();
    out.push((names[at], kept(3., if mean > 0. { sd / mean } else { 0. })));
    at += 1;
    let col = |n: &str| crate::notefeat::COLUMNS.iter().position(|c| *c == n).expect("a notefeat column");
    for c in ["chord_run", "col_run", "rep_run", "shapes_2s"] {
        let c = col(c);
        let mut v: Vec<f64> = records.map_or_else(Vec::new, |r| r.iter().map(|r| f64::from(r[c]).max(0.)).collect());
        out.push((names[at], kept(4., q(&mut v, 1.0).ln_1p())));
        out.push((names[at + 1], kept(4., q(&mut v, 0.9).ln_1p())));
        at += 2;
    }
    match net {
        Some((b, theta, far)) => {
            let mut v: Vec<f64> = b.d.iter().map(|d| f64::from(*d) - theta).collect();
            for p in [0.5, 0.9, 1.0] {
                out.push((names[at], q(&mut v, p)));
                at += 1;
            }
            out.push((names[at], if far.is_finite() { far } else { 0. }));
        }
        None => names[at..].iter().for_each(|n| out.push((n, 0.))),
    }
    out
}

/// `window`: log of the great window's width against OD 8's, (64 − 3·OD) ms (lazer's mania windows don't scale with rate).
/// Wider windows make every pattern easier to hit accurately; it was 7K's `score_units` term only.
pub fn extra_inputs(calibration: &[f64], execution: &crate::val::Dict, od: f64) -> Vec<f64> {
    EXTRA.iter().chain(&TAIL).map(|name| match (*name, crate::model::FEATURES.iter().position(|f| f == name)) {
        ("window", _) => ((64. - 3. * od.clamp(0., 10.)) / 40.).ln(),
        (_, Some(i)) => calibration.get(i).copied().unwrap_or(0.),
        (_, None) => execution.fget(name, 0.),
    }).collect()
}

/// Index of the chart's level (log raw stars − 1.8) in the joint row.
pub const LEVEL: usize = 3 * DIRECT;

/// Each mechanism column again, weighted by how far the chart is past the point where the arms, not processing, set the
/// limit: a logistic step at level `l0` with width `s` (rung C1; `mental_weight` is the same idea for one term). Bounded,
/// unlike the ×stars columns, so a 12★ map can't stretch a weight fitted on 6★ ones.
/// The families fit's columns beyond the joint row, as its bundle's `spec` says, in fit order: one arms block per regime
/// step `[l0, s]`, then products of two row inputs `[a, b]` (level² is the raw→rating curve's bend), then each skill past
/// `dominant` (the pattern that defines the chart). The fit and the app both build columns here, so they can't drift.
pub fn extended(row: &[f64], spec: &serde_json::Value) -> Vec<f64> {
    extended_with(row, row, spec)
}

/// `extended` with the products built from `pin` (the app pins the level inside the fitted range, see `joint_shift`).
pub fn extended_with(row: &[f64], pin: &[f64], spec: &serde_json::Value) -> Vec<f64> {
    // the TAIL inputs go after every built column too, so a bundle fitted before them keeps its column indices
    let (row, tail) = row.split_at(row.len().saturating_sub(TAIL.len()));
    let mut out = row.to_vec();
    let pair = |v: &serde_json::Value| (v[0].as_f64().unwrap_or(0.), v[1].as_f64().unwrap_or(0.));
    for step in spec["arms"].as_array().into_iter().flatten() {
        let (l0, s) = pair(step);
        out.extend(arms(row, l0, s));
    }
    for p in spec["pairs"].as_array().into_iter().flatten() {
        let (a, b) = pair(p);
        out.push(pin[a as usize] * pin[b as usize]);
    }
    if let Some(t) = spec["dominant"].as_f64() {
        out.extend(row[..crate::model::SR_SKILLS.len()].iter().map(|v| (v - t).max(0.)));
    }
    out.extend(tail);
    out
}

pub fn arms(row: &[f64], l0: f64, s: f64) -> Vec<f64> {
    let w = 1. / (1. + (-(row[LEVEL] - l0) / s).exp());
    row[..DIRECT].iter().chain(&row[LEVEL + 1..LEVEL + 1 + EXTRA.len()]).map(|v| v * w).collect()
}

/// Which hand plays a column and where on it. The middle key of an odd keymode goes with the left hand or the right one,
/// both read and averaged (user 2026-11-03: "a thumb is a finger … do 3"); it used to sit outside both hands' order.
pub fn hand(col: usize, keys: usize, centre_left: bool) -> (usize, f64) {
    ((crate::demand::hand_masks(keys, centre_left)[1] >> col & 1) as usize, col as f64)
}



/// Of the chart as written: read as played (`Chart::played`), flams on the written notes (a mashed roll's spread).
pub fn flow(written: &Chart, rate: f64, k: &Knobs) -> Flow {
    let played = written.played(rate, k).map(|p| p.0);
    let chart = played.as_ref().unwrap_or(written);
    flow_of(written, chart, rate, &crate::demand::rows(chart, rate), k)
}

/// `flow` with the chart as played already at hand (compute's).
pub fn flow_of(written: &Chart, chart: &Chart, rate: f64, rs: &[crate::demand::Row], k: &Knobs) -> Flow {
    crate::tick::lap("f.before");
    let scale = 0.001 / rate;
    let rows: Vec<(f64, u32)> = rs.iter().map(|r| (r.t, r.mask)).collect();
    let splits = crate::demand::splits(chart.keys);
    let (mut broken, mut skip, mut split, mut imbalance, mut ohj, mut ring, mut polyrate, mut variety, mut chaos) = (0., 0., 0., 0., 0., 0., 0., 0., 0.);
    let holds = held(chart, &rs);
    let (mut gaps, mut hold_tap, mut shape_load) = ([0.; 4], [0.; 2], 0.);
    for &centre_left in splits {
        crate::tick::lap("f.head");
        let (b, s) = order(chart, &rs, centre_left, k);
        crate::tick::lap("f.order");
        let part = splits.len() as f64;
        let h = hand_pass(&rows, &holds, chart.keys, centre_left, k);
        crate::tick::lap("f.hand_pass");
        broken += b / part;
        skip += s / part;
        split += h.split / part;
        imbalance += h.imbalance / part;
        ohj += h.ohj / part;
        ring += h.ring / part;
        polyrate += h.polyrate / part;
        variety += h.variety / part;
        chaos += h.chaos / part;
        shape_load += shape_loads(&rows, chart.keys, centre_left) / part;
        crate::tick::lap("f.shape_loads");
        (0..4).for_each(|i| gaps[i] += h.gaps[i] / part);
        (0..2).for_each(|i| hold_tap[i] += h.hold_tap[i] / part);
    }
    crate::tick::lap("f.head");
    let even = evenness(chart, scale, k);
    crate::tick::lap("f.evenness");
    let coupling = coupling(chart, scale, k);
    crate::tick::lap("f.coupling");
    let roll = rolls(chart, &rs, k);
    crate::tick::lap("f.rolls");
    let flam = flams(written, scale, k);
    crate::tick::lap("f.flams");
    let isolated = isolation(&rows);
    crate::tick::lap("f.isolation");
    let vibro_run = vibro_runs(chart, rate, k);
    crate::tick::lap("f.vibro_runs");
    let jack_comp = jack_compensation(chart, scale, k);
    crate::tick::lap("f.jack_comp");
    let (mut changed, mut seen) = (0usize, Vec::with_capacity(k.FLOW_MEMORY));
    for pair in rows.windows(2) {
        let p = (pair[0].1, pair[1].1);
        changed += usize::from(!seen.contains(&p));
        if seen.len() == k.FLOW_MEMORY {
            seen.remove(0);
        }
        seen.push(p);
    }
    let heads: Vec<(f64, u8)> = (0..chart.len()).filter(|&n| chart.end[n] > chart.t[n]).map(|n| (chart.t[n] * scale, chart.col[n])).collect();
    let rolled = heads.windows(2).filter(|w| w[1].0 - w[0].0 <= k.FAST_LN && w[1].0 > w[0].0 && w[1].1.abs_diff(w[0].1) == 1).count();
    Flow { broken, skip, change: changed as f64 / rows.len().max(2).saturating_sub(1) as f64, fast_ln: rolled as f64 / heads.len().max(1) as f64, split, imbalance, even, coupling, roll, flam, ohj, ring, polyrate, isolated, vibro_run, variety, chaos, jack_comp, gaps, hold_tap, shape_load }
}

/// Each row's columns held by a long note pressed before it and released after it (aligned with `rows`).
pub fn held(chart: &Chart, rows: &[crate::demand::Row]) -> Vec<u32> {
    let mut active: Vec<(f64, u8)> = Vec::new();
    rows.iter()
        .map(|r| {
            let t = chart.t[r.start];
            active.retain(|a| a.0 > t);
            let m = active.iter().fold(0, |m, a| m | 1 << a.1);
            active.extend((r.start..r.end).filter(|&i| chart.end[i] > chart.t[i]).map(|i| (chart.end[i], chart.col[i])));
            m
        })
        .collect()
}

/// The per-hand descriptors of one hand split, in one pass over the rows (each was its own pass; values unchanged).
struct HandPass {
    split: f64,
    imbalance: f64,
    ohj: f64,
    ring: f64,
    polyrate: f64,
    variety: f64,
    chaos: f64,
    gaps: [f64; 4],
    hold_tap: [f64; 2],
}

/// - split: split hand chords, the hand holding a finger up between two pressing ones (finger enslaving). Replays, 7K and
///   10K alike: about +1 pp lost on each such note against an adjacent chord at the same speed and size (2026-11-04). A
///   chart-level hand-shape entropy (2 s, Hick–Hyman) beside it didn't help the fit.
/// - imbalance: one hand carrying a 1 s stretch, |L − R| / (L + R) weighted by the stretch's notes squared.
/// - ohj: one-hand jump chains, a hand's ≥ 2-note row right after (≤ FLOW_LINK) another sharing a column.
/// - ring: the ring finger (6K+, second column from each hand's outer edge) pressed with a neighbour finger within 0.15 s,
///   a share of its notes; the least independent finger (PMC5167409).
/// - polyrate: bimanual interference, per 1 s stretch where both hands play ≥ 2 rows at different rates the slower hand's
///   rows by 1 − rate ratio (Panzer 2021).
/// - variety: Interlude's variety on rhythm, each hand's gap in quarter-octave buckets, distinct (hand, bucket) in ±0.75 s.
/// - chaos: MinaCalc's Chaos, the longer of two consecutive hand gaps over the shorter, distance from a whole ratio.
/// - gaps: each hand's presses by the gap since that hand's last press (GAP_EDGES), shares of all presses.
/// - hold_tap: presses on a hand holding a long note (round 3 `calib motifs`: 7K taps under a same-hand hold play harder,
///   TRAIN t up to +11), shares of all hand presses [gap ≥ 180 ms, faster].
fn hand_pass(rows: &[(f64, u32)], held: &[u32], keys: usize, centre_left: bool, k: &Knobs) -> HandPass {
    let hm = crate::demand::hand_masks(keys, centre_left);
    let rings: Option<[usize; 2]> = (keys >= 6).then(|| {
        let cols: [Vec<usize>; 2] = [0, 1].map(|h| (0..keys).filter(|&c| hand(c, keys, centre_left).0 == h).collect());
        [cols[0][1], cols[1][cols[1].len() - 2]]
    });
    let start = rows.first().map_or(0., |r| r.0); // bins from the first note: the chart's offset can't move them
    let mut bins = vec![[0.; 4]; rows.iter().map(|r| r.0 - start).fold(0., f64::max).div_euclid(1.) as usize + 1]; // notes L R, rows L R
    let mut last = [f64::NEG_INFINITY; 2];
    let (mut prev, mut gap) = ([0u32; 2], [f64::INFINITY; 2]);
    let mut last_col = vec![f64::NEG_INFINITY; keys];
    let (mut s_total, mut s_split, mut j_total, mut j_chain, mut r_total, mut r_hit, mut c_total, mut c_chaos) = (0., 0., 0., 0., 0., 0., 0., 0.);
    let (mut gaps, mut hold, mut presses) = ([0.; 4], [0.; 2], 0.);
    let mut marks: Vec<(f64, i32)> = Vec::with_capacity(2 * rows.len());
    for (&(t, mask), &held) in rows.iter().zip(held) {
        let hands = [mask & hm[0], mask & hm[1]];
        let holding = [held & hm[0], held & hm[1]];
        let bin = &mut bins[(t - start).floor() as usize];
        for h in 0..2 {
            bin[h] += hands[h].count_ones() as f64;
        }
        if let Some(rings) = rings {
            for h in 0..2 {
                let r = rings[h];
                if mask >> r & 1 == 1 {
                    r_total += 1.;
                    let near = [r.wrapping_sub(1), r + 1].into_iter().filter(|&o| o < keys && hand(o, keys, centre_left).0 == h);
                    if near.into_iter().any(|o| t - last_col[o] <= 0.15) { // a chord with the neighbour is one motion, not a conflict
                        r_hit += 1.;
                    }
                }
            }
            (0..keys).filter(|&c| mask >> c & 1 == 1).for_each(|c| last_col[c] = t);
        }
        for h in 0..2 {
            if hands[h] == 0 {
                continue;
            }
            bin[2 + h] += 1.;
            let g = t - last[h];
            let weight = 1. / g.max(k.FLOW_FLOOR);
            s_total += weight;
            if (hands[h] & !(hands[h] << 1)).count_ones() > 1 {
                s_split += weight;
            }
            j_total += weight;
            if g <= k.FLOW_LINK && hands[h].count_ones() > 1 && prev[h].count_ones() > 1 && hands[h] & prev[h] != 0 {
                j_chain += weight;
            }
            let bucket = if g > k.FLOW_LINK { -1 } else { ((g.max(k.FLOW_FLOOR) * 1000.).log2() * 4.).round() as i32 };
            marks.push((t, bucket * 2 + h as i32));
            if g <= k.FLOW_LINK && gap[h] <= k.FLOW_LINK {
                let ratio = g.max(gap[h]) / g.min(gap[h]).max(1e-3);
                let frac = ratio.fract();
                c_total += weight;
                c_chaos += weight * frac.min(1. - frac);
            }
            presses += 1.;
            let mut below = 0.;
            for (b, &e) in GAP_EDGES.iter().enumerate() {
                let s = under(g, e);
                gaps[b] += s - below;
                below = s;
            }
            if holding[h] != 0 {
                let fast = under(g, 0.18);
                (hold[0], hold[1]) = (hold[0] + 1. - fast, hold[1] + fast);
            }
            (last[h], prev[h], gap[h]) = (t, hands[h], g);
        }
    }
    let (mut num, mut den, mut rows_all, mut slow) = (0., 0., 0., 0.);
    for [l, r, lr, rr] in bins {
        let n = l + r;
        num += n * (l - r).abs();
        den += n * n;
        rows_all += lr + rr;
        if lr >= 2. && rr >= 2. {
            slow += lr.min(rr) * (1. - lr.min(rr) / lr.max(rr));
        }
    }
    let share = |a: f64, b: f64| if b > 0. { a / b } else { 0. };
    HandPass {
        split: share(s_split, s_total), imbalance: share(num, den), ohj: share(j_chain, j_total), ring: share(r_hit, r_total),
        polyrate: share(slow, rows_all), variety: variety(&marks), chaos: share(c_chaos, c_total),
        gaps: gaps.map(|v| share(v, presses)), hold_tap: hold.map(|v| share(v, presses)),
    }
}

/// Per mark, the distinct (hand, bucket) pairs within ±0.75 s, averaged, /10; counts dense from the smallest key.
fn variety(marks: &[(f64, i32)]) -> f64 {
    let base = marks.iter().map(|m| m.1).min().unwrap_or(0);
    let mut count = vec![0usize; marks.iter().map(|m| (m.1 - base) as usize + 1).max().unwrap_or(0)];
    let (mut distinct, mut lo, mut hi, mut total) = (0usize, 0, 0, 0.);
    for i in 0..marks.len() {
        while hi < marks.len() && marks[hi].0 <= marks[i].0 + 0.75 {
            let e = &mut count[(marks[hi].1 - base) as usize];
            distinct += usize::from(*e == 0);
            *e += 1;
            hi += 1;
        }
        while marks[lo].0 < marks[i].0 - 0.75 {
            let e = &mut count[(marks[lo].1 - base) as usize];
            *e -= 1;
            distinct -= usize::from(*e == 0);
            lo += 1;
        }
        total += distinct as f64;
    }
    total / marks.len().max(1) as f64 / 10.
}

/// Chord shapes a hand must be ready for while it has been busy (round 3 R22, own 10K replays, `calib rows`: at equal local
/// demand a note loses more where its hand's shapes keep changing and the last 30 s were dense; natives up to +1.2 pp, 7K→10K
/// converts +2–5 pp, which play harder than rated, the loss growing through the map). Per hand press: distinct shapes of that
/// hand over the last 2 s × that hand's presses per second over the last 30 s, averaged over presses.
fn shape_loads(rows: &[(f64, u32)], keys: usize, centre_left: bool) -> f64 {
    let (mut total, mut n) = (0., 0.);
    for h in 0..2 {
        let mine = crate::demand::hand_masks(keys, centre_left)[h];
        let hr: Vec<(f64, u32)> = rows.iter().filter(|r| r.1 & mine != 0).map(|r| (r.0, r.1 & mine)).collect();
        // shape counts over the last 2 s, dense by mask (≤ 2^keys): no hashing per press
        let (mut lo2, mut lo30, mut seen, mut distinct) = (0, 0, vec![0u32; 1 << keys], 0usize);
        for (i, &(t, m)) in hr.iter().enumerate() {
            distinct += usize::from(seen[m as usize] == 0);
            seen[m as usize] += 1;
            while hr[lo2].0 < t - 2. {
                let k = hr[lo2].1 as usize;
                seen[k] -= 1;
                distinct -= usize::from(seen[k] == 0);
                lo2 += 1;
            }
            while hr[lo30].0 < t - 30. {
                lo30 += 1;
            }
            total += distinct as f64 * (i - lo30) as f64 / 30.;
            n += 1.;
        }
    }
    if n > 0. { total / n } else { 0. }
}

/// One `[f64; 2]` bin per `width` seconds from 0 up to the last offset (empty bins add exact zeros where a map skipped them).
fn dense_bins(offsets: impl Iterator<Item = f64>, width: f64) -> Vec<[f64; 2]> {
    vec![[0.; 2]; offsets.fold(0., f64::max).div_euclid(width) as usize + 1]
}

/// Sunny's unevenness, inverted: a note whose neighbouring finger on the same hand is repeating at the same interval
/// (|Δ| < 20 ms, both under 0.5 s) moves with it as one motion. Speed-weighted share.
fn evenness(chart: &Chart, scale: f64, k: &Knobs) -> f64 {
    let keys = chart.keys;
    let (mut last, mut gap) = (vec![f64::NEG_INFINITY; keys], vec![f64::INFINITY; keys]);
    let (mut total, mut even) = (0., 0.);
    for n in 0..chart.len() {
        let (c, t) = (chart.col[n] as usize, chart.t[n] * scale);
        let d = t - last[c];
        if d <= 0.5 {
            let weight = 1. / d.max(k.FLOW_FLOOR);
            total += weight;
            let paired = [c.wrapping_sub(1), c + 1].into_iter().filter(|&o| o < keys && same_hand(o, c, keys)).any(|o| t - last[o] <= d && (gap[o] - d).abs() < 0.02);
            if paired {
                even += weight;
            }
        }
        gap[c] = d;
        last[c] = t;
    }
    if total > 0. { even / total } else { 0. }
}

fn same_hand(a: usize, b: usize, keys: usize) -> bool {
    (a < keys / 2) == (b < keys / 2) || (keys % 2 == 1 && (a == keys / 2 || b == keys / 2))
}

/// Sunny's same-column × cross-column coupling: per 0.5 s bin S = Σ 1/jack gap, X = Σ 1/gap of notes off the previous
/// note's column, T = X/(X+S+1); √S·T^1.5 summed over √S summed: jack-heavy stretches that also move across columns.
fn coupling(chart: &Chart, scale: f64, k: &Knobs) -> f64 {
    let mut last = vec![f64::NEG_INFINITY; chart.keys];
    let (mut prev_t, mut prev_c) = (f64::NEG_INFINITY, usize::MAX);
    let start = chart.t.first().map_or(0., |t| t * scale);
    let mut bins = dense_bins(chart.t.iter().map(|t| t * scale - start), 0.5);
    for n in 0..chart.len() {
        let (c, t) = (chart.col[n] as usize, chart.t[n] * scale);
        let bin = &mut bins[((t - start) * 2.).floor() as usize];
        // the window's edge fades (COUPLE_FADE): at a hard edge every re-strike of a steady pattern crossed it at one rate
        let fade = if k.COUPLE_FADE > 0. { 1. - crate::kern::smooth(t - last[c], 0.5 - k.COUPLE_FADE, 0.5) } else if t - last[c] <= 0.5 { 1. } else { 0. };
        if fade > 0. {
            bin[0] += fade / (t - last[c]).max(k.FLOW_FLOOR);
        }
        if c != prev_c && t > prev_t && t - prev_t <= k.FLOW_LINK {
            bin[1] += 1. / (t - prev_t).max(k.FLOW_FLOOR);
        }
        last[c] = t;
        (prev_t, prev_c) = (t, c);
    }
    // a re-strike-weighted mean, falling toward 0 as the chart's re-strikes thin out (COUPLE_FLOOR per note bin): as a plain
    // mean it jumped from 0 to ~0.8 at the first re-strike (a steady stream at 0.70× → 0.72×: test rate_sweep_is_smooth_and_uncapped)
    let (mut num, mut den, mut used) = (0., 0., 0.);
    for [s, x] in bins {
        num += s.sqrt() * (x / (x + s + 1.)).powf(1.5);
        den += s.sqrt();
        used += f64::from(u8::from(s + x > 0.));
    }
    if den > 0. { num / (den + k.COUPLE_FLOOR * used) } else { 0. }
}

/// Interlude's jack compensation: a re-tap of a column through a same-hand neighbour (c·o·c); its jack gap over its stream
/// gap, log2, √, ≤ 1, is how far the stream (not the jack) sets it. Here the jack's share, 1 − that, speed-weighted.
fn jack_compensation(chart: &Chart, scale: f64, k: &Knobs) -> f64 {
    let keys = chart.keys;
    let mates: Vec<Vec<usize>> = (0..keys).map(|c| (0..keys).filter(|&o| o != c && same_hand(o, c, keys)).collect()).collect();
    let mut last = vec![f64::NEG_INFINITY; keys];
    let (mut total, mut jack) = (0., 0.);
    for n in 0..chart.len() {
        let (c, t) = (chart.col[n] as usize, chart.t[n] * scale);
        let jd = t - last[c];
        if jd <= 0.5 {
            let weight = 1. / jd.max(k.FLOW_FLOOR);
            total += weight;
            let between = mates[c].iter().filter(|&&o| last[o] > last[c] && last[o] < t).map(|&o| t - last[o]).fold(f64::INFINITY, f64::min);
            if between.is_finite() {
                jack += weight * (1. - (jd / between).log2().max(0.).sqrt().min(1.));
            }
        }
        last[c] = t;
    }
    if total > 0. { jack / total } else { 0. }
}

/// MinaCalc's rolls: a single note one column on from the previous single, the same way as the step before, its gap within
/// 20 % of that step's: a roll the hand sweeps, not a stream it reads.
fn rolls(chart: &Chart, rows: &[crate::demand::Row], k: &Knobs) -> f64 {
    let singles: Vec<(f64, i32)> = rows.iter().filter(|r| r.end - r.start == 1).map(|r| (r.t, chart.col[r.start] as i32)).collect();
    let (mut total, mut roll) = (0., 0.);
    for w in singles.windows(3) {
        let (g1, g2) = (w[1].0 - w[0].0, w[2].0 - w[1].0);
        if g2 > k.FLOW_LINK {
            continue;
        }
        let weight = 1. / g2.max(k.FLOW_FLOOR);
        total += weight;
        let (s1, s2) = (w[1].1 - w[0].1, w[2].1 - w[1].1);
        if s1 == s2 && s1.abs() == 1 && (g2 - g1).abs() <= 0.2 * g1 {
            roll += weight;
        }
    }
    if total > 0. { roll / total } else { 0. }
}

/// MinaCalc's flammed jumpjacks: a note 1–30 ms off another column's note (a chord played as a flam), weighted by how fast
/// its column jacks; share of the jack-weighted notes.
fn flams(chart: &Chart, scale: f64, k: &Knobs) -> f64 {
    let mut last = vec![f64::NEG_INFINITY; chart.keys];
    let (mut total, mut flam) = (0., 0.);
    for n in 0..chart.len() {
        let (c, t) = (chart.col[n] as usize, chart.t[n] * scale);
        let jd = t - last[c];
        last[c] = t;
        if jd > 0.5 {
            continue;
        }
        let weight = 1. / jd.max(k.FLOW_FLOOR);
        total += weight;
        let near = |m: usize| chart.col[m] as usize != c && (chart.t[m] * scale - t).abs() > 0.0005 && (chart.t[m] * scale - t).abs() <= 0.03;
        let lo = (0..n).rev().take_while(|&m| t - chart.t[m] * scale <= 0.03).any(near);
        let hi = (n + 1..chart.len()).take_while(|&m| chart.t[m] * scale - t <= 0.03).any(near);
        if lo || hi {
            flam += weight;
        }
    }
    if total > 0. { flam / total } else { 0. }
}

/// Notes more than 0.4 s after the previous row: timed alone, the timing spread grows with the interval (scalar timing).
fn isolation(rows: &[(f64, u32)]) -> f64 {
    let alone = rows.windows(2).filter(|w| w[1].0 - w[0].0 > 0.4).map(|w| w[1].1.count_ones() as f64).sum::<f64>();
    let notes = rows.iter().map(|r| r.1.count_ones() as f64).sum::<f64>();
    if notes > 0. { alone / notes } else { 0. }
}

/// A note more than 2 s into a vibro run (`structure::column_runs`) counts (arm-tension vibro tires fast, user 2026-11-05:
/// "very fatiguing and intense"; wrist vibro doesn't, so the fit's level arms decide who it costs).
fn vibro_runs(chart: &Chart, rate: f64, k: &Knobs) -> f64 {
    let long = crate::structure::vibro_notes(chart, rate, k).iter().flat_map(|r| r.iter().map(move |&i| chart.t[i] - chart.t[r[0]])).filter(|&d| d / 1000. / rate > 2.).count();
    long as f64 / chart.len().max(1) as f64
}

/// (broken, skip) of both hands' finger order, the middle key of an odd keymode with the left hand or not.
fn order(chart: &Chart, rows: &[crate::demand::Row], centre_left: bool, k: &Knobs) -> (f64, f64) {
    let mut hands: [Vec<(f64, f64)>; 2] = Default::default();
    for r in rows {
        let (mut sum, mut count) = ([0.; 2], [0.; 2]);
        for i in r.start..r.end {
            let (h, at) = hand(chart.col[i] as usize, chart.keys, centre_left);
            sum[h] += at;
            count[h] += 1.;
        }
        for h in 0..2 {
            if count[h] > 0. {
                hands[h].push((r.t, sum[h] / count[h]));
            }
        }
    }
    let (mut total, mut broken, mut skip) = (0., 0., 0.);
    for notes in &hands {
        for w in notes.windows(3) {
            let (gap1, gap2) = (w[1].0 - w[0].0, w[2].0 - w[1].0);
            let (s1, s2) = (w[1].1 - w[0].1, w[2].1 - w[1].1);
            if gap1 > k.FLOW_LINK || gap2 > k.FLOW_LINK || s1 == 0. || s2 == 0. {
                continue; // a jack has no order; its cost is elsewhere
            }
            let weight = 1. / gap2.max(k.FLOW_FLOOR);
            total += weight;
            skip += weight * (s2.abs() - 1.).max(0.);
            if s1 * s2 < 0. && (w[2].1 - w[0].1).abs() > 1e-9 {
                broken += weight;
            }
        }
    }
    let share = |v: f64| if total > 0. { v / total } else { 0. };
    (share(broken), share(skip))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rich_inputs_read_spread_windows_and_runs_and_are_named_as_the_tail() {
        let k = crate::params::Knobs::default();
        let notes = vec![2.0; 400];
        let even = vec![10.0; 400];
        let spiky: Vec<f64> = (0..400).map(|i| if i % 40 < 6 { 40.0 } else { 5.0 }).collect();
        let read = |t: &Vec<f64>| -> Vec<(&'static str, f64)> {
            let r = crate::skills::rating(t, &crate::skills::Judged::with(notes.clone(), Vec::new()), 7, &k);
            rich_inputs(&|n: &str| (n == "total").then(|| (t.clone(), r)), &notes, r, None, None, &k)
        };
        let (e, s) = (read(&even), read(&spiky));
        assert_eq!(e.iter().map(|x| x.0).collect::<Vec<_>>(), TAIL[2..].to_vec());
        let get = |v: &[(&str, f64)], n: &str| v.iter().find(|x| x.0 == n).unwrap().1;
        // an even chart's bins all sit where its rating does; a spiky one's top bins far over it, its sections apart
        assert!(get(&s, "sp_total_max") > get(&e, "sp_total_max") + 0.2, "{} {}", get(&s, "sp_total_max"), get(&e, "sp_total_max"));
        assert!(get(&s, "win_10") > get(&e, "win_10") && get(&s, "sec_cv") >= get(&e, "sec_cv"));
        // no records, no net, a missing skill: zeros
        assert_eq!(get(&s, "run_chord_max"), 0.0);
        assert_eq!(get(&s, "net_far"), 0.0);
        assert_eq!(get(&s, "sp_chordjack_max"), 0.0);
        // group ablation: a dropped family reads 0, the others as before
        let r = crate::skills::rating(&spiky, &crate::skills::Judged::with(notes.clone(), Vec::new()), 7, &k);
        let dropped = rich_inputs(&|n: &str| (n == "total").then(|| (spiky.clone(), r)), &notes, r, None, None, &crate::params::Knobs { RICH_DROP: 2.0, ..k.clone() });
        assert_eq!(get(&dropped, "win_10"), 0.0);
        assert_eq!(get(&dropped, "sp_total_max"), get(&s, "sp_total_max"));
        assert_eq!(get(&dropped, "sec_cv"), get(&s, "sec_cv"));
    }

    fn flow(c: &Chart, rate: f64) -> Flow {
        super::flow(c, rate, &Knobs::default())
    }

    fn chart(keys: usize, cols: &[u8], step: f64) -> Chart {
        let t: Vec<f64> = (0..cols.len()).map(|i| i as f64 * step).collect();
        Chart { keys, end: t.clone(), t, col: cols.to_vec(), ..Chart::default() }
    }

    /// level² reads the level pinned at its fitted edge (Iota past Theta), the level column itself is clamped as before.
    #[test]
    fn products_read_the_level_inside_its_fitted_range() {
        // a full row (level, extras, log rate, TAIL): the pair is built after the log rate, before the TAIL inputs
        let pair = LEVEL + 2 + EXTRA.len();
        let model = serde_json::json!({"spec": {"pairs": [[LEVEL, LEVEL]]}, "columns": [LEVEL, pair], "low": [0., 0.], "high": [1.38, 9.],
                                       "mean": [0., 0.], "sd": [1., 1.], "coeff": [0., -0.1], "limit": 9.});
        let at = |l: f64| {
            let mut row = vec![0.; pair + TAIL.len()];
            row[LEVEL] = l;
            crate::model::joint_shift(&model, None, 7., &row)
        };
        assert_eq!(at(1.5), at(1.38));
        assert!((at(1.2) + 0.1 * 1.44).abs() < 1e-12);
    }

    fn repeated(pattern: &[u8], n: usize) -> Vec<u8> {
        pattern.iter().copied().cycle().take(n).collect()
    }

    /// A long note on column 0 from 0 to 1000 ms: column 1's taps inside it read as held, the one after it not.
    #[test]
    fn taps_under_a_long_note_are_held() {
        let c = Chart { keys: 4, t: vec![0., 200., 400., 1200.], end: vec![1000., 200., 400., 1200.], col: vec![0, 1, 1, 1], ..Default::default() };
        assert_eq!(held(&c, &crate::demand::rows(&c, 1.)), vec![0, 1, 1, 0]);
    }

    /// 7K: column 0 held 0–2000 ms while column 1 (same hand) taps every 250 ms: slow taps under a hold; column 5 taps
    /// alone on the other hand.
    #[test]
    fn taps_beside_a_held_finger_count_per_hand() {
        let mut c = Chart { keys: 7, t: vec![0.], end: vec![2000.], col: vec![0], ..Chart::default() };
        for i in 1..8 {
            for col in [1, 5] {
                c.t.push(i as f64 * 250.);
                c.end.push(i as f64 * 250.);
                c.col.push(col);
            }
        }
        let h = flow(&c, 1.).hold_tap;
        assert!((h[0] - 7. / 15.).abs() < 1e-9 && h[1] == 0., "{h:?}");
    }

    /// 4K hands alternating every 100 ms: each hand presses every 200 ms (the 180–260 band); one hand alone at 100 ms
    /// lands in 90–130. At rate 2 the alternation moves down to 90–130.
    #[test]
    fn shape_load_grows_with_changing_shapes_under_load() {
        let same = flow(&chart(10, &repeated(&[0, 1], 600), 100.), 1.).shape_load;
        let varied = flow(&chart(10, &repeated(&[0, 1, 2, 3, 0, 2, 1, 3], 600), 100.), 1.).shape_load;
        let sparse = flow(&chart(10, &repeated(&[0, 1, 2, 3, 0, 2, 1, 3], 600), 1000.), 1.).shape_load;
        assert!(varied > 1.5 * same && varied > 5. * sparse, "{same} {varied} {sparse}");
    }

    #[test]
    fn the_gap_profile_reads_each_hands_own_gap() {
        let alt = flow(&chart(4, &repeated(&[0, 3], 200), 100.), 1.).gaps;
        assert!(alt[3] > 0.98 && alt[..3].iter().all(|v| *v == 0.), "{alt:?}");
        let one = flow(&chart(4, &repeated(&[0, 1], 200), 100.), 1.).gaps;
        assert!(one[1] > 0.98, "{one:?}");
        assert!(flow(&chart(4, &repeated(&[0, 3], 200), 100.), 2.).gaps[1] > 0.98);
    }

    #[test]
    fn the_same_notes_out_of_order_read_broken() {
        let rolled = flow(&chart(10, &repeated(&[0, 1, 2, 3, 4], 400), 100.), 1.);
        let broken = flow(&chart(10, &repeated(&[0, 2, 1, 4, 3], 400), 100.), 1.);
        assert!(broken.broken > rolled.broken + 0.3 && broken.skip > rolled.skip, "{rolled:?} {broken:?}");
    }

    #[test]
    fn the_middle_key_of_an_odd_keymode_is_in_a_hand() {
        // 7K: rolls through the middle key against the same notes out of order. Left out of both hands, each hand kept two
        // columns, which have no order to break.
        let roll = flow(&chart(7, &repeated(&[1, 2, 3, 4, 5], 300), 100.), 1.);
        let broken = flow(&chart(7, &repeated(&[1, 3, 2, 5, 4], 300), 100.), 1.);
        assert!(broken.broken > roll.broken + 0.2, "{roll:?} {broken:?}");
    }

    #[test]
    fn one_hand_alone_is_imbalanced_and_alternating_hands_are_not() {
        assert!((flow(&chart(4, &repeated(&[0, 1], 400), 100.), 1.).imbalance - 1.).abs() < 1e-9);
        assert!(flow(&chart(4, &repeated(&[0, 3], 400), 100.), 1.).imbalance < 0.05);
    }

    #[test]
    fn neighbours_jacking_together_read_even() {
        // [01] jumpjacks: both fingers repeat at one interval; a 0-2 split on 7K has no neighbour moving with it.
        let rows = |pair: [u8; 2]| {
            let cols: Vec<u8> = std::iter::repeat_n(pair, 200).flatten().collect();
            let t: Vec<f64> = (0..cols.len()).map(|i| (i / 2) as f64 * 150.).collect();
            Chart { keys: 7, end: t.clone(), t, col: cols, ..Chart::default() }
        };
        assert!(flow(&rows([0, 1]), 1.).even > 0.9);
        assert_eq!(flow(&rows([0, 2]), 1.).even, 0.);
    }

    /// Notes from (ms, column) pairs, sorted.
    fn notes(keys: usize, mut n: Vec<(f64, u8)>) -> Chart {
        n.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let t: Vec<f64> = n.iter().map(|p| p.0).collect();
        Chart { keys, end: t.clone(), col: n.iter().map(|p| p.1).collect(), t, ..Chart::default() }
    }

    #[test]
    fn jacks_moving_across_columns_couple_and_a_lone_jack_does_not() {
        assert_eq!(flow(&chart(4, &[0; 200], 100.), 1.).coupling, 0.);
        assert!(flow(&chart(4, &repeated(&[0, 1], 100), 100.), 1.).coupling > 0.1);
    }

    #[test]
    fn a_flammed_jumpjack_reads_flammed_and_a_chord_or_trill_does_not() {
        let flammed = notes(4, (0..200).flat_map(|i| [(i as f64 * 120., 0), (i as f64 * 120. + 8., 1)]).collect());
        let trill = flow(&chart(4, &repeated(&[0, 1], 100), 60.), 1.);
        let (f, chord) = (flow(&flammed, 1.), flow(&notes(4, (0..200).flat_map(|i| [(i as f64 * 120., 0), (i as f64 * 120., 1)]).collect()), 1.));
        assert!(f.flam > 0.9 && chord.flam == 0. && trill.flam == 0.);
    }

    #[test]
    fn a_ring_finger_right_after_its_neighbour_conflicts_and_one_in_a_chord_does_not() {
        // 7K left hand 0 1 2 (+ middle key): the ring finger is column 1.
        assert!(flow(&chart(7, &repeated(&[0, 1], 200), 100.), 1.).ring > 0.9);
        assert_eq!(flow(&notes(7, (0..200).flat_map(|i| [(i as f64 * 300., 0), (i as f64 * 300., 1)]).collect()), 1.).ring, 0.);
        assert_eq!(flow(&chart(4, &repeated(&[0, 1], 200), 100.), 1.).ring, 0.);
    }

    #[test]
    fn hands_at_different_rates_interfere_and_matched_hands_do_not() {
        let hands = |right: f64| notes(4, (0..40).map(|i| (i as f64 * 100., 0)).chain((0..(4000. / right) as usize).map(|i| (i as f64 * right + 10., 3))).collect());
        assert!(flow(&hands(200.), 1.).polyrate > 0.1);
        assert!(flow(&hands(100.), 1.).polyrate < 1e-9);
    }

    #[test]
    fn sparse_notes_are_isolated_and_a_stream_is_not() {
        assert!((flow(&chart(4, &repeated(&[0, 1], 50), 600.), 1.).isolated - 0.98).abs() < 0.03);
        assert_eq!(flow(&chart(4, &repeated(&[0, 1], 50), 100.), 1.).isolated, 0.);
    }

    #[test]
    fn a_long_vibro_run_burns_and_a_short_one_does_not() {
        let long = flow(&chart(4, &[0; 400], 80.), 1.).vibro_run; // 32 s at 12.5/s
        let short = flow(&chart(4, &[0; 20], 80.), 1.).vibro_run; // 1.6 s
        assert!(long > 0.9 && short == 0., "{long} {short}");
    }

    #[test]
    fn an_even_sweep_rolls_and_a_split_stream_does_not() {
        assert!(flow(&chart(4, &repeated(&[0, 1, 2, 3], 50), 50.), 1.).roll > 0.4);
        assert_eq!(flow(&chart(4, &repeated(&[0, 2, 1, 3], 50), 50.), 1.).roll, 0.);
    }

    #[test]
    fn one_hand_jumps_in_a_row_chain_and_alternating_hands_do_not() {
        let jumps = |hands: &[[u8; 2]]| notes(7, (0..200).flat_map(|i| hands[i % hands.len()].map(|c| (i as f64 * 150., c))).collect());
        assert!(flow(&jumps(&[[0, 1]]), 1.).ohj > 0.9);
        assert_eq!(flow(&jumps(&[[0, 1], [4, 5]]), 1.).ohj, 0.);
    }

    #[test]
    fn a_trill_flows() {
        assert_eq!(flow(&chart(7, &repeated(&[0, 1], 200), 100.), 1.).broken, 0.);
    }

    #[test]
    fn two_columns_a_hand_have_no_order_to_break() {
        assert_eq!(flow(&chart(4, &repeated(&[0, 1, 0, 0, 1, 1], 300), 100.), 1.).broken, 0.);
    }

    #[test]
    fn repeating_one_pattern_stops_being_new() {
        let same = flow(&chart(7, &repeated(&[0, 1, 2], 600), 100.), 1.);
        let cols: Vec<u8> = (0..600u32).scan(1u32, |x, _| { *x = x.wrapping_mul(1664525).wrapping_add(1013904223); Some((*x >> 24) as u8 % 7) }).collect();
        assert!(same.change < 0.02 && flow(&chart(7, &cols, 100.), 1.).change > same.change + 0.1);
    }

    #[test]
    fn long_notes_rolling_onto_a_neighbour_are_counted() {
        let mut c = chart(7, &repeated(&[0, 1, 2], 90), 30.);
        c.end = c.t.iter().map(|t| t + 200.).collect();
        assert!(flow(&c, 1.).fast_ln > 0.5);
        assert_eq!(flow(&chart(7, &repeated(&[0, 1, 2], 90), 30.), 1.).fast_ln, 0.);
    }

    #[test]
    fn a_hand_chord_with_a_finger_left_out_reads_split() {
        // 10K left hand: [0,2] leaves the ring finger up between two pressing ones, [0,1] doesn't; the right hand plays [5,6].
        let rows = |pairs: &[[u8; 2]]| {
            let cols: Vec<u8> = pairs.iter().cycle().take(400).flatten().copied().collect();
            let t: Vec<f64> = (0..cols.len()).map(|i| (i / 2) as f64 * 100.).collect();
            Chart { keys: 10, end: t.clone(), t, col: cols, ..Chart::default() }
        };
        assert!((flow(&rows(&[[0, 2], [5, 6]]), 1.).split - 0.5).abs() < 0.01);
        assert_eq!(flow(&rows(&[[0, 1], [5, 6]]), 1.).split, 0.);
    }
}
