//! Skill keys and the per-skill series (skill_calc.skills / _attribute).
use crate::demand::{Parts, P};
use crate::taxonomy::Density;
use crate::params::Knobs;
use crate::py;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Sk {
    stream, jumpstream, handstream, dump, jumptrill, splittrill, jackspeed, chordjack, ln, sv, delay,
    chordstream, bracket, jack, quadstream, minijack, longjack, vibro, shield,
    ln_tech, ln_inverse, ln_release, ln_general,
    sv_fast, sv_slow, sv_accel, sv_stutter, sv_brake, trill1h, anchor, patterntech, rhythmtech, technical,
    mash, stamina, overall, switch,
}
pub const NSK: usize = 37;
pub const SK_NAMES: [&str; NSK] = [
    "stream", "jumpstream", "handstream", "dump", "jumptrill", "splittrill", "jackspeed", "chordjack", "ln", "sv",
    "delay", "chordstream", "bracket", "jack", "quadstream", "minijack", "longjack", "vibro", "shield",
    "ln_tech", "ln_inverse", "ln_release", "ln_general", "sv_fast", "sv_slow", "sv_accel", "sv_stutter", "sv_brake", "trill1h", "anchor",
    "patterntech", "rhythmtech", "technical", "mash", "stamina", "overall", "_switch",
];
pub const ALL_SK: [Sk; NSK] = {
    use Sk::*;
    [
        stream, jumpstream, handstream, dump, jumptrill, splittrill, jackspeed, chordjack, ln, sv, delay,
        chordstream, bracket, jack, quadstream, minijack, longjack, vibro, shield,
        ln_tech, ln_inverse, ln_release, ln_general, sv_fast, sv_slow, sv_accel, sv_stutter, sv_brake, trill1h, anchor, patterntech, rhythmtech, technical,
        mash, stamina, overall, switch,
    ]
};
impl Sk {
    pub fn name(self) -> &'static str {
        SK_NAMES[self as usize]
    }
    pub fn from_name(s: &str) -> Option<Sk> {
        SK_NAMES.iter().position(|&n| n == s).map(|i| ALL_SK[i])
    }
}

/// The skill with the same key as a demand part.
pub fn sk_of(p: P) -> Option<Sk> {
    Sk::from_name(crate::demand::P_NAMES[p as usize])
}

/// Ordered per-skill series (a Python dict of lists).
#[derive(Clone, Debug)]
pub struct Series {
    pub nbins: usize,
    pub keys: Vec<Sk>,
    pub data: Vec<f64>, // [NSK × nbins], rows of absent keys stay zero
    /// A key's list may be shorter than nbins (Python zip() truncation in execution.attribute).
    pub lens: [usize; NSK],
}
impl Series {
    pub fn new(nbins: usize, keys: Vec<Sk>) -> Series {
        Series { nbins, keys, data: vec![0.0; NSK * nbins], lens: [nbins; NSK] }
    }
    #[inline]
    pub fn get(&self, s: Sk) -> &[f64] {
        let o = s as usize * self.nbins;
        &self.data[o..o + self.lens[s as usize]]
    }
    #[inline]
    pub fn get_mut(&mut self, s: Sk) -> &mut [f64] {
        let o = s as usize * self.nbins;
        &mut self.data[o..o + self.lens[s as usize]]
    }
    /// Replace a key's list (len ≤ nbins).
    pub fn set(&mut self, s: Sk, v: &[f64]) {
        let o = s as usize * self.nbins;
        assert!(v.len() <= self.nbins);
        self.data[o..o + v.len()].copy_from_slice(v);
        self.data[o + v.len()..o + self.nbins].iter_mut().for_each(|x| *x = 0.0);
        self.lens[s as usize] = v.len();
    }
    pub fn has(&self, s: Sk) -> bool {
        self.keys.contains(&s)
    }
    pub fn remove(&mut self, s: Sk) -> Vec<f64> {
        self.keys.retain(|&k| k != s);
        let v = self.get(s).to_vec();
        self.get_mut(s).iter_mut().for_each(|x| *x = 0.0);
        v
    }
}

/// ±h bins sums.
pub fn win(v: &[f64], h: usize) -> Vec<f64> {
    // summed afresh per bin (2h+1 ≤ 9 values): a running sum kept ~1e-17 of what left it, and a ratio of two windows (SV kinds
    // over their SV part) read 4 or 8 where both were empty (audit A7: Fast SV never shown). Same order for every series, so
    // a part ≤ its base bin by bin stays ≤ it in the window.
    let n = v.len();
    let mut out = vec![0.0; n];
    for j in 0..=2 * h {
        // out[i] += v[i + j − h] for every i with that bin inside the chart (one offset at a time: vector adds)
        let (lo, hi) = (h.saturating_sub(j), (n + h).saturating_sub(j).min(n));
        if lo < hi {
            out[lo..hi].iter_mut().zip(&v[lo + j - h..hi + j - h]).for_each(|(o, x)| *o += x);
        }
    }
    out
}

/// The demand parts of the keymode's base skills (taxonomy: the Base rows measured on it).
pub fn base_parts(keys: usize) -> Vec<P> {
    crate::taxonomy::TABLE.iter().filter(|r| r.role == crate::taxonomy::Role::Base && crate::taxonomy::measured(r.sk, keys))
        .map(|r| crate::demand::P_NAMES.iter().position(|n| *n == r.sk.name()).map(|i| crate::demand::ALL_P[i]).expect("a base skill is a demand part")).collect()
}

/// Per-skill demand series: every base skill = the bin's total × its part's share of the base parts (plan 2026-11-11: one
/// rule; it was total × part / the largest part, so the largest part took the bin's whole demand. A p-norm between the two
/// was screened: p = 1 fit 4K best and tied 7K). The modifiers
/// (technical, pattern, rhythm) are the same notes seen for one property. Slices come after execution (`slice`).
pub fn attribute(parts: &Parts, total: &[f64], keys: usize, technical_only: bool, k: &Knobs) -> Series {
    let nb = total.len();
    let pk = base_parts(keys);
    let pw: Vec<Vec<f64>> = pk.iter().map(|&p| win(parts.get(p), EVIDENCE_WIN)).collect();
    let p_tech = win(parts.get(P::technical), EVIDENCE_WIN);
    let p_rows = win(parts.get(P::rows), EVIDENCE_WIN);
    let rodd = win(parts.get(P::rodd), k.RT_WIN);
    let rrows = win(parts.get(P::rows), k.RT_WIN);
    let pp: Vec<f64> = parts.get(P::pins).iter().zip(parts.get(P::psw)).map(|(a, c)| a + c).collect();
    let podd = win(&pp, k.RT_WIN);
    let psw = win(parts.get(P::psw), k.RT_WIN);
    let nosv: Vec<f64> = total.iter().zip(parts.get(P::sv_raw)).map(|(t, s)| 0f64.max(t - s / k.BIN)).collect();
    let mut names: Vec<Sk> =
        if technical_only { vec![Sk::technical, Sk::patterntech, Sk::rhythmtech] } else { crate::taxonomy::rated(keys) };
    names.push(Sk::switch);
    names.retain(|&s| s != Sk::stamina);
    let mut se = Series::new(nb, names);
    let pk_sk: Vec<Sk> = pk.iter().map(|&p| sk_of(p).unwrap()).collect();
    let nbn = se.nbins;
    let at = |s: Sk, b: usize| s as usize * nbn + b;
    for b in 0..nb {
        let base = py::sum(pw.iter().map(|x| x[b]));
        if base + p_tech[b] == 0.0 || total[b] == 0.0 {
            continue;
        }
        if !technical_only && base > 0.0 {
            for (x, &s) in pw.iter().zip(&pk_sk) {
                se.data[at(s, b)] = total[b] * x[b] / base;
            }
        }
        if p_rows[b] != 0.0 && rrows[b] > 0.5 {
            let rt = 1f64.min(0f64.max(rodd[b]) / (k.RT_FULL * rrows[b]));
            let pt = 1f64.min(0f64.max(podd[b]) / (k.PT_FULL * rrows[b]));
            se.data[at(Sk::rhythmtech, b)] = nosv[b] * rt;
            se.data[at(Sk::patterntech, b)] = nosv[b] * pt;
            se.data[at(Sk::switch, b)] = nosv[b] * 1f64.min(0f64.max(psw[b]) / (k.PT_FULL * rrows[b]));
            se.data[at(Sk::technical, b)] = nosv[b] * (1.0 - (1.0 - rt) * (1.0 - pt));
        }
    }
    se
}

/// Bins each side of a bin that the base parts and every slice's evidence are summed over.
pub const EVIDENCE_WIN: usize = 2;

/// Per-bin evidence the parts don't hold: vibro runs (execution) and quad texture (pattern::quadstream).
pub struct Evidence<'a> {
    pub own: &'a [f64],
    pub quad: &'a [f64],
    /// gestures VIBRO_SHIFT per bin: fast runs under changing chords
    pub shift: &'a [f64],
    /// compute::interleaved: the chart's share of interleaving disjoint chord-group moves.
    pub interleaved: f64,
}

/// The ±EVIDENCE_WIN sums of the parts a chart's slices read, each made once (every slice summed its own, the base parts
/// once per share slice).
#[derive(Default)]
pub struct Wins {
    part: Vec<Option<Vec<f64>>>,
    base: Option<Vec<f64>>,
}
impl Wins {
    fn of(&mut self, parts: &Parts, p: P) -> &[f64] {
        if self.part.is_empty() {
            self.part = vec![None; crate::demand::NP];
        }
        self.part[p as usize].get_or_insert_with(|| win(parts.get(p), EVIDENCE_WIN))
    }
    fn base(&mut self, parts: &Parts, keys: usize, nb: usize) -> &[f64] {
        if self.base.is_none() {
            let mut acc = vec![0.0; nb];
            for q in base_parts(keys) {
                let v = self.of(parts, q).to_vec();
                acc = acc.iter().zip(&v).map(|(a, b)| a + b).collect();
            }
            self.base = Some(acc);
        }
        self.base.as_deref().unwrap()
    }
}

/// A slice's evidence density in each bin (taxonomy::Density over ±EVIDENCE_WIN bins).
pub fn density(d: Density, parts: &Parts, series: &Series, total: &[f64], ev: &Evidence, keys: usize, k: &Knobs, wins: &mut Wins) -> Vec<f64> {
    let nb = total.len();
    let ratio = |a: &[f64], b: &[f64]| -> Vec<f64> { (0..nb).map(|i| if b[i] > 0.0 { a[i] / b[i] } else { 0.0 }).collect() };
    let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
    let per = |p: P, q: P, wins: &mut Wins| {
        let a = wins.of(parts, p).to_vec();
        ratio(&a, wins.of(parts, q))
    };
    match d {
        // quad texture's embedded minijacks are its own (user 2026-11-14: Doof Doof Untz Untz reads Quadstream, then Minijacks)
        Density::PerRow(P::mj) => per(P::mj, P::rows, wins).into_iter().enumerate().map(|(i, x)| x * (1.0 - at(ev.quad, i))).collect(),
        Density::PerRow(p) => per(p, P::rows, wins),
        Density::Ratio(p, q) => per(p, q, wins),
        Density::Share(p) | Density::Interleaved(p) => {
            let a = wins.of(parts, p).to_vec();
            let gate = if matches!(d, Density::Interleaved(_)) { ev.interleaved } else { 1.0 };
            ratio(&a, wins.base(parts, keys, nb)).into_iter().map(|x| x * gate).collect()
        }
        Density::Technical => {
            let nosv: Vec<f64> = total.iter().zip(parts.get(P::sv_raw)).map(|(t, s)| 0f64.max(t - s / k.BIN)).collect();
            ratio(series.get(Sk::technical), &nosv)
        }
        Density::VibroRuns => (0..nb).map(|i| at(ev.own, i)).collect(),
        Density::Quad => (0..nb).map(|i| at(ev.quad, i)).collect(),
    }
}

/// The chart level the ramps are stated at (a reference point: `calib ramps` refits lo and hi around it).
pub const RAMP_LEVEL: f64 = 5.0;

/// One ramp for every slice: 0 at or under `lo`, 1 at or over `hi`, linear between; both × (keys/7)^e × (level/RAMP_LEVEL)^g,
/// `level` the chart's raw overall (harder charts hold more of every specialty's evidence).
pub fn ramp(x: f64, r: [f64; 4], keys: usize, level: f64) -> f64 {
    ramp_at(x, ramp_edges(r, keys, level))
}

/// A ramp's (lo, hi) on a chart: the same for every bin (it took two powers per bin).
pub fn ramp_edges(r: [f64; 4], keys: usize, level: f64) -> (f64, f64) {
    let s = (keys as f64 / 7.0).powf(r[2]) * (level.max(0.1) / RAMP_LEVEL).powf(r[3]);
    (r[0] * s, r[1] * s)
}

fn ramp_at(x: f64, (lo, hi): (f64, f64)) -> f64 {
    if hi <= lo { (x >= hi) as u8 as f64 } else { ((x - lo) / (hi - lo)).clamp(0.0, 1.0) }
}

/// Slices, layered over their bases (plan 2026-11-12: the base keeps its whole demand, as in 1.9.0). A slice takes ramp(its
/// density) of what its density is measured against: a density per note row or a share of the bin (Minijacks, Vibro, Dump,
/// Bracket, 1H Trill, Anchors, Shields, Quadstream) of the bin's whole demand, as 1.9.0 did; a density inside a base's demand
/// (LN Tech/Inverse/Release, the SV kinds) of that base, where they share at most all of it and a Rest row (LN General)
/// holds what they leave. Slicing every type from its base's share left Minijacks nearly nothing on a jumpstream chart. A
/// slice of the bin takes its share out of the bases it slices in other families (Minijacks out of Chordjack).
/// → each slice's density in the bins it can take from (`calib ramps` fits the ramps on them).
pub fn slice(series: &mut Series, parts: &Parts, total: &[f64], ev: &Evidence, keys: usize, level: f64, k: &Knobs) -> Vec<(Sk, Vec<f64>)> {
    use crate::taxonomy::{Role, TABLE};
    let nb = series.nbins;
    let mut wins = Wins::default();
    let slices: Vec<(Sk, &[Sk], Density, Vec<f64>)> = TABLE.iter().filter(|r| series.has(r.sk)).filter_map(|r| match r.role {
        Role::Slice(of) => {
            let d = density(r.density?, parts, series, total, ev, keys, k, &mut wins);
            Some((r.sk, of, r.density?, d))
        }
        _ => None,
    }).collect();
    // the population a slice's ramp is read on: the bins it can take from (its bases' demand, or any demand for a slice of the bin)
    let seen: Vec<(Sk, Vec<f64>)> = slices.iter().map(|(s, of, d0, d)| {
        let can = |b: usize| if within(*d0) { of.iter().any(|&o| series.get(o).get(b).is_some_and(|x| *x > 0.0)) } else { total.get(b).is_some_and(|x| *x > 0.0) };
        (*s, (0..nb).filter(|&b| can(b)).map(|b| d[b]).collect())
    }).collect();
    let slices: Vec<(Sk, &[Sk], bool, Vec<f64>)> = slices.into_iter().map(|(s, of, d, x)| {
        let edges = ramp_edges(k.ramp(s), keys, level);
        let mut share: Vec<f64> = x.into_iter().map(|x| ramp_at(x, edges)).collect();
        if s == Sk::vibro {
            // anchored jacks at vibro speed: at most VIBRO_SHIFT of the bin, the chordjack keeps the rest (shown 2nd, not 1st)
            share.iter_mut().zip(ev.shift).for_each(|(v, &x)| *v = v.max(k.VIBRO_SHIFT * 1f64.min(x / 0.8)));
        }
        (s, of, within(d), share)
    }).collect();
    for (s, _, _, r) in slices.iter().filter(|s| !s.2) {
        let v: Vec<f64> = (0..series.get(*s).len()).map(|b| total.get(b).copied().unwrap_or(0.0) * r[b]).collect();
        series.set(*s, &v);
    }
    let bases: Vec<Sk> = TABLE.iter().filter(|r| r.role == Role::Base && series.has(r.sk)).map(|r| r.sk).collect();
    // A slice of the bin over a base of another family takes its notes out of that base (Minijacks out of Chordjack, 1H Trill
    // out of Stream: 1.9.0 moved jack bursts out of every jack part); within its own family it stays layered.
    let family = |s: Sk| crate::taxonomy::of(s).family;
    for &base in &bases {
        let over: Vec<&[f64]> = slices.iter().filter(|s| !s.2 && s.1.contains(&base) && family(s.0) != family(base)).map(|s| &s.3[..]).collect();
        if over.is_empty() {
            continue;
        }
        let cut: Vec<f64> = (0..nb).map(|b| over.iter().map(|s| s[b]).sum::<f64>().min(1.0)).collect();
        if cut.iter().any(|c| *c > 0.0) {
            series.get_mut(base).iter_mut().zip(&cut).for_each(|(x, c)| *x *= 1.0 - c);
        }
    }
    let rests: Vec<(Sk, Sk)> = TABLE.iter().filter(|r| series.has(r.sk)).filter_map(|r| match r.role { Role::Rest(of) => Some((r.sk, of)), _ => None }).collect();
    // a Rest row starts as its whole base: bins no slice reaches keep it all
    for &(rest, of) in &rests {
        let v = series.get(of).to_vec();
        series.set(rest, &v);
    }
    for base in bases {
        let mine: Vec<&(Sk, &[Sk], bool, Vec<f64>)> = slices.iter().filter(|s| s.2 && s.1.contains(&base)).collect();
        if mine.is_empty() {
            continue;
        }
        for b in 0..nb.min(series.get(base).len()) {
            let whole = series.get(base)[b];
            let r: f64 = mine.iter().map(|s| s.3[b]).sum();
            if whole == 0.0 || r == 0.0 {
                continue;
            }
            let norm = r.max(1.0);
            for s in &mine {
                if let Some(x) = series.get_mut(s.0).get_mut(b) {
                    *x += whole * s.3[b] / norm;
                }
            }
            // a slice from another family takes its share out of this base (Minijacks out of Chordjack)
            let out: f64 = mine.iter().filter(|s| family(s.0) != family(base)).map(|s| s.3[b] / norm).sum();
            series.get_mut(base)[b] = whole * (1.0 - out);
            for &rest in &rests {
                if rest.1 == base {
                    if let Some(x) = series.get_mut(rest.0).get_mut(b) {
                        *x = whole * (1.0 - r / norm);
                    }
                }
            }
        }
    }
    seen
}

/// A density measured inside its base's demand (a ratio of two of its parts, or the technical share where the base is): the
/// slice takes that base's demand. Any other density counts note rows or the bin's share: the slice takes the bin's total.
fn within(d: Density) -> bool {
    matches!(d, Density::Ratio(..) | Density::Technical)
}

pub fn star(level: f64, k: &Knobs) -> f64 {
    k.STAR_A * level.powf(k.STAR_B)
}

// ---- rating: the level at which a player's expected accuracy over the chart's notes reaches the target ----
// One function rates the overall, every skill, stamina and the card's archetypes (user 2026-11-04: "i care about expected
// accuracy in the final diff rating on all skillsets"). It replaced the peak model (hardest 2/8/30/120 s windows), which
// let a short hard stretch rate a mostly easy chart as hard.

/// What every rating of a chart weights and scales its bins by: the judgements in each bin (accuracy is an average over
/// them; a long note is judged at its head and its release) and the hands' fatigue there (model::endurance).
#[derive(Clone, Debug, Default)]
pub struct Judged {
    pub notes: Vec<f64>,
    pub fatigue: Vec<f64>,
    /// (1 + w·fatigue)^p per bin, made once per chart: every skill's rating reads the same factor.
    factor: std::sync::OnceLock<Vec<f64>>,
    /// `factor` × the play's state (place, arm lag) from the chart's first rating (`rating_fixing`): every later rating
    /// reads it in one solve.
    state: std::sync::OnceLock<Vec<f64>>,
    /// The chart's rows as the arm state reads them (ARM_W on).
    pub arm: Option<ArmState>,
}

/// The arm state (`crate::arm`) on a chart's bins: at a skill, the share of each bin's judgements the lag takes.
#[derive(Debug, Default)]
pub struct ArmState {
    arm: crate::arm::Arm,
    bin: Vec<u32>,
    size: Vec<f32>,
    window: f64,
    /// The notes' mean lag loss at the chart's rating.
    share: std::sync::OnceLock<f64>,
    /// Each bin's level factor from the lag alone at the chart's rating (`settle`; empty = no lag), for W1 form 2 (`CJ_ARM`).
    lift: std::sync::OnceLock<Vec<f64>>,
}

impl Clone for ArmState {
    fn clone(&self) -> ArmState {
        ArmState { arm: self.arm.clone(), bin: self.bin.clone(), size: self.size.clone(), window: self.window, share: std::sync::OnceLock::new(), lift: std::sync::OnceLock::new() }
    }
}

impl ArmState {
    /// `rows` with real times, `hand_mask` = `demand::hand_masks`, `window` = the chart's great window (s); bins as `Judged::new`.
    pub fn new(rows: &[crate::demand::Row], hand_mask: [u32; 2], keys: usize, bins: usize, window: f64, k: &Knobs) -> ArmState {
        let t0 = rows.first().map_or(0.0, |r| r.t);
        let top = bins.saturating_sub(1);
        ArmState { arm: crate::arm::Arm::new(rows, hand_mask, keys, k), bin: rows.iter().map(|r| (((r.t - t0) / k.BIN).max(0.0) as usize).min(top) as u32).collect(),
            size: rows.iter().map(|r| (r.end - r.start) as f32).collect(), window, share: std::sync::OnceLock::new(), lift: std::sync::OnceLock::new() }
    }

    pub fn share(&self) -> Option<f64> {
        self.share.get().copied()
    }

    /// Per bin of `b`: what the lag leaves of its judgements for a player of `skill`, 1 − ARM_W·lost notes / judgements.
    fn survival(&self, skill: f64, keys: usize, k: &Knobs, b: &Bins, bins: usize) -> Vec<f32> {
        let mut lost = vec![0.0f32; bins];
        for ((o, &bin), &n) in self.arm.play(crate::arm::tau(skill, keys, k), self.window, k).iter().zip(&self.bin).zip(&self.size) {
            lost[bin as usize] += o.1 * n;
        }
        b.at.iter().zip(&b.n).map(|(&i, &n)| (1.0 - k.ARM_W as f32 * lost[i as usize] / n.max(1.0)).clamp(0.0, 1.0)).collect()
    }

    /// The rating with the lag in: the skill whose loss, each bin's e^−x times what the lag leaves at that skill, meets `target`
    /// (the lag falls as the skill rises: bisection from `rating`, the rating without it). `factor` takes each bin's lag as
    /// the level factor that loses the same at that skill, so every later rating of the chart reads it as any other state.
    #[allow(clippy::too_many_arguments)]
    fn settle(&self, b: &Bins, lp: &Levels, notes: &[f64], p: f64, target: f64, rating: f64, keys: usize, k: &Knobs, factor: &mut [f64]) -> f64 {
        let den: f64 = notes.iter().sum();
        let at = |s: f64| {
            let q = self.survival(s, keys, k, b, factor.len());
            let scale = s.powf(-p) as f32;
            let loss: f64 = lp.x.iter().zip(&lp.n).zip(&q).map(|((x, n), q)| f64::from(*n * (1.0 - q * exp32(-(x * scale).min(80.0))))).sum();
            (loss / den.max(1e-9), q)
        };
        let (l0, q0) = at(rating);
        if l0 <= target * (1.0 + 1e-6) {
            let _ = self.lift.set(Vec::new());
            let _ = self.share.set(b.n.iter().zip(&q0).map(|(n, q)| f64::from(n * (1.0 - q))).sum::<f64>() / den.max(1e-9));
            return rating;
        }
        let (mut lo, mut hi) = (rating, rating * 1.25);
        for _ in 0..16 {
            if at(hi).0 <= target { break }
            (lo, hi) = (hi, hi * 1.25);
        }
        for _ in 0..18 {
            let mid = (lo * hi).sqrt();
            if at(mid).0 > target { lo = mid } else { hi = mid }
        }
        let s = (lo * hi).sqrt();
        let (q, scale) = (at(s).1, s.powf(-p));
        let mut lift = vec![1.0f64; factor.len()];
        for ((&i, &x), &q) in b.at.iter().zip(&lp.x).zip(&q) {
            if q < 1.0 {
                lift[i as usize] = 1.0 - f64::from(q.max(1e-3)).ln() / (f64::from(x) * scale).max(1e-9);
                factor[i as usize] *= lift[i as usize];
            }
        }
        let _ = self.lift.set(lift);
        let _ = self.share.set(b.n.iter().zip(&q).map(|(n, q)| f64::from(n * (1.0 - q))).sum::<f64>() / den.max(1e-9));
        s
    }
}

impl Judged {
    pub fn new(times: &[f64], ends: &[f64], bins: usize, fatigue: Vec<f64>, k: &Knobs) -> Judged {
        let mut notes = vec![0.0f64; bins];
        if let (Some(&t0), Some(last)) = (times.first(), bins.checked_sub(1)) {
            let mut add = |t: f64| notes[(((t - t0) / k.BIN).max(0.0) as usize).min(last)] += 1.0;
            for (&t, &e) in times.iter().zip(ends) {
                add(t);
                if e > t {
                    add(e);
                }
            }
        }
        Judged { notes, fatigue, ..Default::default() }
    }

    pub fn with(notes: Vec<f64>, fatigue: Vec<f64>) -> Judged {
        Judged { notes, fatigue, ..Default::default() }
    }

    pub fn share_state(&self, other: &Judged) {
        if let Some(st) = self.state.get() {
            let _ = other.state.set(st.clone());
        }
    }

    #[cfg(test)]
    fn clone_for_test(&self) -> Judged {
        Judged { notes: self.notes.clone(), fatigue: self.fatigue.clone(), arm: self.arm.clone(), ..Default::default() }
    }

    fn factor(&self, keys: usize, k: &Knobs) -> &[f64] {
        self.factor.get_or_init(|| {
            let fw = fatigue_weight(keys, k);
            (0..self.notes.len()).map(|i| pow(1.0 + fw * self.fatigue.get(i).copied().unwrap_or(0.0), k.ACC_POWER)).collect()
        })
    }
}

/// Each bin's level from the mean demand of its trailing `window` seconds (a chart's first seconds have less behind them).
/// At LOCAL_WINDOW it is the difficulty a note meets (the timeline); at STAMINA_WINDOW it is the sustained demand, so a
/// short chart has little of it.
pub fn local_levels(series: &[f64], window: f64, k: &Knobs) -> Vec<f64> {
    let w = 1usize.max((window / k.BIN) as usize);
    let mut acc = 0.0f64;
    (0..series.len())
        .map(|i| {
            acc = 0f64.max(acc + series[i] - if i >= w { series[i - w] } else { 0.0 });
            star(k.SCALE * (acc / w as f64).sqrt() / k.LOCAL_TOL, k)
        })
        .collect()
}

/// The skill whose expected accuracy over the notes reaches the target, as MinaCalc searches the rating that reaches its
/// goal accuracy. A note at level l loses 1 − exp(−(l/skill)^p) of its accuracy: little far below the skill, at most a
/// miss far above it, so a short hard burst costs its own notes and not the whole chart (a peak model's error).
/// With any of the level curves on (ACC_POWER_LVL … FATIGUE_W_XL), a second pass reads the power, target, window and fatigue
/// weight at the first pass's level (plan 2026-11-16 curves).
pub fn rating(series: &[f64], judged: &Judged, keys: usize, k: &Knobs) -> f64 {
    rate(series, judged, keys, Pool::Overall, k).0
}

/// `rating` of a skill series, pooled as its group (W2, plan 2026-12-04: learned pooling).
pub fn rating_as(series: &[f64], judged: &Judged, keys: usize, pool: Pool, k: &Knobs) -> f64 {
    rate(series, judged, keys, pool, k).0
}

/// How a skill's bins add up into its rating (W2): every group reads the same solve, with its own target share and power as
/// × e^(T + TX·x) and × e^(P + PX·x), x = ln(keys/7) (all 0: the overall's). Speed skills, jacks, LN and technical skills may
/// want a different share of the hardest notes: a jack chart is lost on its fastest bursts, a stream chart over its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    Overall,
    Speed,
    Jack,
    Ln,
    Tech,
}

impl Pool {
    pub fn of(skill: &str) -> Pool {
        match skill {
            "chordjack" | "minijack" | "longjack" | "jackspeed" => Pool::Jack,
            "ln" | "ln_release" | "ln_inverse" | "ln_tech" | "shield" => Pool::Ln,
            "technical" | "patterntech" | "rhythmtech" | "vibro" | "sv" => Pool::Tech,
            "stream" | "jumpstream" | "handstream" | "delay" | "chordstream" | "bracket" | "jumptrill" | "splittrill" | "trill1h" | "anchor" => Pool::Speed,
            _ => Pool::Overall,
        }
    }

    /// (target ×, power ×) of the group at `keys`.
    fn scale(self, keys: usize, k: &Knobs) -> (f64, f64) {
        let x = (keys as f64 / 7.0).ln();
        let [t, tx, p, px] = match self {
            Pool::Overall => return (1.0, 1.0),
            Pool::Speed => k.POOL_SPEED,
            Pool::Jack => k.POOL_JACK,
            Pool::Ln => k.POOL_LN,
            Pool::Tech => k.POOL_TECH,
        };
        ((t + tx * x).exp(), (p + px * x).exp())
    }
}

/// W2 form B's curve at `keys`: POOL_Q × e^(POOL_QX·ln(keys/7)) (one shape, its strength a curve over keymodes).
fn pool_quantile(keys: usize, k: &Knobs) -> [f64; 5] {
    let s = (k.POOL_QX * (keys as f64 / 7.0).ln()).exp();
    k.POOL_Q.map(|c| c * s)
}

/// The weights of the 10 s and 60 s trailing means in a bin's local level (W2 A1), at `keys`: (1 − a − b)·m₂ + a·m₁₀ + b·m₆₀.
fn pool_mix(keys: usize, k: &Knobs) -> [f64; 2] {
    let x = (keys as f64 / 7.0).ln();
    [k.POOL_M10 * (k.POOL_M10X * x).exp(), k.POOL_M60 * (k.POOL_M60X * x).exp()]
}

/// `rating`, and the play's state it found kept on `judged` for every later rating of the chart (plan 2026-11-28, R39):
/// whether a bin is played shifted and where it sits in the play are the play's, not one skill's (the overall's series
/// reads it; without the level curves only).
pub fn rating_fixing(series: &[f64], judged: &Judged, keys: usize, k: &Knobs) -> f64 {
    let (r, st) = rate(series, judged, keys, Pool::Overall, k);
    if let Some(st) = st.filter(|_| flat(k)) {
        let _ = judged.state.set(st);
    }
    r
}

fn rate(series: &[f64], judged: &Judged, keys: usize, pool: Pool, k: &Knobs) -> (f64, Option<Vec<f64>>) {
    let (tm, pm) = pool.scale(keys, k);
    let mix = pool_mix(keys, k);
    let p0 = k.ACC_POWER * pm;
    let unit = pow(k.STAR_A * (k.SCALE / k.LOCAL_TOL).powf(k.STAR_B), p0);
    let mut bins = Bins::of(series, k.LOCAL_WINDOW, &judged.notes, p0, mix, k);
    let qw = pool_quantile(keys, k);
    bins.weigh(&judged.notes, qw);
    // the state and the fatigue factor are at ACC_POWER: a group with its own power reads them at its own
    if let Some(state) = judged.state.get() {
        let state = jack_lift(state, judged, keys, pool, k);
        return (solve(&bins.scaled(unit, &at_power(&state, pm)), &judged.notes, p0, (k.ACC_TARGET * tm).clamp(1e-3, 0.5), None), None);
    }
    let target0 = if tm == 1.0 { k.ACC_TARGET } else { (k.ACC_TARGET * tm).clamp(1e-3, 0.5) }; // `search`'s target when the group is the overall's
    let first = solve(&bins.scaled(unit, &at_power(judged.factor(keys, k), pm)), &judged.notes, p0, target0, None);
    if pool != Pool::Overall && (tm != 1.0 || pm != 1.0) {
        // a skill read without the overall's state (no rating_fixing before it, or the level curves on): its group's first pass
        // ponytail: with the level curves on, a group with its own target/power skips their second pass; give it one if both ship
        return (first, None);
    }
    if (flat(k) && k.POS_W == 0.0 && (k.ARM_W == 0.0 || judged.arm.is_none())) || !(first > 0.0) {
        return (first, None);
    }
    let (l, x) = ((first / k.LEVEL_REF).ln(), (keys as f64 / 7.0).ln());
    let at = |a: f64, b: f64| (a * l + b * x * l).exp();
    let p = k.ACC_POWER * at(k.ACC_POWER_LVL, k.ACC_POWER_XL);
    let fw = fatigue_weight(keys, k) * at(k.FATIGUE_W_L, k.FATIGUE_W_XL);
    // without the level curves p and fw are the first pass's, so its cached factor is the same numbers
    let factor: Vec<f64> = if p == k.ACC_POWER && fw == fatigue_weight(keys, k) { judged.factor(keys, k).to_vec() } else {
        (0..judged.notes.len()).map(|i| pow(1.0 + fw * judged.fatigue.get(i).copied().unwrap_or(0.0), p)).collect()
    };
    let window = k.LOCAL_WINDOW * at(k.LOCAL_WINDOW_L, k.LOCAL_WINDOW_XL);
    let mut factor = state_factor(judged, keys, k, p, factor);
    // the second pass: the first's bins at the same window and power, re-scaled; Newton from the first rating
    let other;
    let (b2, unit2) = if window == k.LOCAL_WINDOW && p == k.ACC_POWER { (&bins, unit) } else {
        other = { let mut o = Bins::of(series, window, &judged.notes, p, mix, k); o.weigh(&judged.notes, qw); o };
        (&other, pow(k.STAR_A * (k.SCALE / k.LOCAL_TOL).powf(k.STAR_B), p))
    };
    let lp = b2.scaled(unit2, &factor);
    let target = (k.ACC_TARGET * at(k.ACC_TARGET_L, k.ACC_TARGET_XL)).clamp(1e-3, 0.5);
    let mut r = solve(&lp, &judged.notes, p, target, Some(p * first.ln()));
    if let Some(a) = judged.arm.as_ref().filter(|_| k.ARM_W != 0.0 && r > 0.0) {
        r = a.settle(b2, &lp, &judged.notes, p, target, r, keys, k, &mut factor);
    }
    (r, Some(factor))
}

/// W1 form 2 (plan 2026-12-04, R33): the jack group reads the arm's lag factor once more, ^CJ_ARM·(keys/7)^CJ_ARMX, so a chord
/// jack chart past the arm limit gains on its jack skills faster with rate than the overall does (the lag grows with rate there).
fn jack_lift<'a>(state: &'a [f64], judged: &Judged, keys: usize, pool: Pool, k: &Knobs) -> std::borrow::Cow<'a, [f64]> {
    let lift = judged.arm.as_ref().and_then(|a| a.lift.get()).filter(|l| !l.is_empty() && pool == Pool::Jack && k.CJ_ARM != 0.0);
    match lift {
        Some(l) => {
            let e = k.CJ_ARM * (keys as f64 / 7.0).powf(k.CJ_ARMX);
            state.iter().zip(l).map(|(s, l)| s * l.powf(e)).collect::<Vec<f64>>().into()
        }
        None => state.into(),
    }
}

/// Factors made at ACC_POWER, read at ACC_POWER × `pm`.
fn at_power(f: &[f64], pm: f64) -> std::borrow::Cow<'_, [f64]> {
    if pm == 1.0 { f.into() } else { f.iter().map(|v| v.powf(pm)).collect::<Vec<f64>>().into() }
}

fn flat(k: &Knobs) -> bool {
    [k.ACC_POWER_LVL, k.ACC_POWER_XL, k.ACC_TARGET_L, k.ACC_TARGET_XL, k.LOCAL_WINDOW_L, k.LOCAL_WINDOW_XL, k.FATIGUE_W_L, k.FATIGUE_W_XL].iter().all(|&c| c == 0.0)
}

/// The fatigue `factor` × place (the arm's lag joins it in `ArmState::settle`).
fn state_factor(judged: &Judged, keys: usize, k: &Knobs, p: f64, mut factor: Vec<f64>) -> Vec<f64> {
    if k.POS_W != 0.0 {
        place(&judged.notes, &mut factor, k.POS_W * (keys as f64 / 7.0).powf(k.POS_X), k.POS_Q, p);
    }
    factor
}

/// The stamina rating: the same accuracy level with the sustained demand (STAMINA_WINDOW) in place of the local one.
pub fn stamina_rating(series: &[f64], judged: &Judged, keys: usize, k: &Knobs) -> f64 {
    window_rating(series, judged, keys, k.STAMINA_WINDOW, k)
}

/// The rating with the demand averaged over `window` seconds.
pub fn window_rating(series: &[f64], judged: &Judged, keys: usize, window: f64, k: &Knobs) -> f64 {
    search(&powered(series, window, judged, keys, k), &judged.notes, k)
}

/// x^p, exact multiplications for a whole p.
fn pow(x: f64, p: f64) -> f64 {
    if p.fract() == 0.0 { x.powi(p as i32) } else { x.powf(p) }
}

/// (level^p, judgements) of each bin with notes and demand, where level = `fatigued(local_levels(..))`, straight from the
/// demand: star(c·√m)^p = (A·c^B)^p · m^(B·p/2), one power per bin and no level vector (most of a rating's cost was there).
fn powered(series: &[f64], window: f64, judged: &Judged, keys: usize, k: &Knobs) -> Levels {
    powered_with(series, window, &judged.notes, judged.factor(keys, k), k.ACC_POWER, k)
}

/// The bins a rating reads, in single precision (ratings agree with double precision to ~1e-6): level^p and judgements.
#[derive(Default)]
struct Levels {
    x: Vec<f32>,
    n: Vec<f32>,
}

/// e^x for |x| ≤ 87, relative error 2e-7; no branch, so a loop over it runs four lanes at a time.
#[inline(always)]
fn exp32(x: f32) -> f32 {
    let k = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (x - k * 0.693_359_4) + k * 2.121_944_4e-4; // ln 2 in two parts
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((unsafe { k.to_int_unchecked::<i32>() } + 127) as u32) << 23)
}

/// ln x of a positive normal x, absolute error ~1e-7 per unit of the result.
#[inline(always)]
fn ln32(x: f32) -> f32 {
    let bits = x.to_bits();
    let m = f32::from_bits(bits & 0x007f_ffff | 0x3f80_0000);
    let big = m > std::f32::consts::SQRT_2;
    let m = if big { 0.5 * m } else { m };
    let e = ((bits >> 23) as i32 - 127 + big as i32) as f32;
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0))))) + e * std::f32::consts::LN_2
}

/// `powered` at power `p` with each bin's fatigue factor (1 + w·fatigue)^p given.
fn powered_with(series: &[f64], window: f64, notes: &[f64], factor: &[f64], p: f64, k: &Knobs) -> Levels {
    Bins::of(series, window, notes, p, [0.0; 2], k).scaled(pow(k.STAR_A * (k.SCALE / k.LOCAL_TOL).powf(k.STAR_B), p), factor)
}

/// The judged bins with a level (index, mean demand^(STAR_B·p/2), notes) before their scale: one pass of the rating's
/// second solve re-scales them instead of reading the series again.
struct Bins {
    at: Vec<u32>,
    e: Vec<f32>,
    n: Vec<f32>,
    /// W2 form B: each bin's weight in the loss by where its level sits among the chart's notes (`weigh`); empty = all 1
    w: Vec<f32>,
}

impl Bins {
    /// `mix`: the weights of the 10 s and 60 s trailing means beside the window's (`pool_mix`; [0, 0] reads the window alone).
    fn of(series: &[f64], window: f64, notes: &[f64], p: f64, mix: [f64; 2], k: &Knobs) -> Bins {
        let w = 1usize.max((window / k.BIN) as usize);
        let mut out = Bins { at: Vec::with_capacity(series.len()), e: Vec::with_capacity(series.len()), n: Vec::with_capacity(series.len()), w: Vec::new() };
        let mut acc = 0.0f64;
        let mixed = mix != [0.0; 2];
        let (w10, w60) = (1usize.max((10.0 / k.BIN) as usize), 1usize.max((60.0 / k.BIN) as usize));
        let (mut a10, mut a60) = (0.0f64, 0.0f64);
        for i in 0..series.len() {
            acc = 0f64.max(acc + series[i] - if i >= w { series[i - w] } else { 0.0 });
            let n = notes.get(i).copied().unwrap_or(0.0);
            let m = if mixed {
                a10 = 0f64.max(a10 + series[i] - if i >= w10 { series[i - w10] } else { 0.0 });
                a60 = 0f64.max(a60 + series[i] - if i >= w60 { series[i - w60] } else { 0.0 });
                ((1.0 - mix[0] - mix[1]) * acc / w as f64 + mix[0] * a10 / w10 as f64 + mix[1] * a60 / w60 as f64).max(0.0)
            } else {
                acc / w as f64
            };
            if acc > 0.0 && n > 0.0 && m > 0.0 {
                out.at.push(i as u32);
                out.e.push((m as f32).max(f32::MIN_POSITIVE));
                out.n.push(n as f32);
            }
        }
        let q = (k.STAR_B * p / 2.0) as f32;
        out.e.iter_mut().for_each(|x| *x = exp32((q * ln32(*x)).clamp(-87.0, 87.0)));
        out
    }

    /// level^p = (unit·factor)·e, as `raise` multiplies it
    fn scaled(&self, unit: f64, factor: &[f64]) -> Levels {
        let n = if self.w.is_empty() { self.n.clone() } else { self.n.iter().zip(&self.w).map(|(n, w)| n * w).collect() };
        Levels { x: self.at.iter().zip(&self.e).map(|(&i, &e)| (unit * factor[i as usize]) as f32 * e).collect(), n }
    }

    /// W2 form B (plan 2026-12-04, learned pooling): weight each bin's judgements by ln w = `curve` read piecewise-linearly at
    /// the bin's note quantile (0, .25, .5, .75, 1: its notes' middle among all the chart's judgements ordered by demand level,
    /// the notes of bins without demand lowest), normalised so the judgements' total is unchanged (the loss stays a share of
    /// every note). One rule over all bins: the shape decides whether the hardest stretch or the body of the chart sets the
    /// rating, where the target and power (form A) only move one point of it.
    fn weigh(&mut self, notes: &[f64], curve: [f64; 5]) {
        if curve == [0.0; 5] || self.n.is_empty() {
            return;
        }
        let total: f64 = notes.iter().sum();
        let inside: f64 = self.n.iter().map(|&n| f64::from(n)).sum();
        let zero = (total - inside).max(0.0);
        let ln_w = |q: f64| {
            let t = (q.clamp(0.0, 1.0) * 4.0).min(3.999_999);
            let j = t as usize;
            curve[j] + (curve[j + 1] - curve[j]) * (t - j as f64)
        };
        let mut order: Vec<usize> = (0..self.e.len()).collect();
        order.sort_by(|&a, &b| self.e[a].total_cmp(&self.e[b]));
        let mut w = vec![0.0f64; self.e.len()];
        // bins of one level share their group's middle quantile (time order must not split a tie)
        let mut below = zero;
        for group in order.chunk_by(|&a, &b| self.e[a] == self.e[b]) {
            let n: f64 = group.iter().map(|&i| f64::from(self.n[i])).sum();
            let wi = ln_w((below + 0.5 * n) / total.max(1e-9)).exp();
            group.iter().for_each(|&i| w[i] = wi);
            below += n;
        }
        let weighted = w.iter().zip(&self.n).map(|(w, &n)| w * f64::from(n)).sum::<f64>() + zero * ln_w(0.5 * zero / total.max(1e-9)).exp();
        let norm = total / weighted.max(1e-12);
        self.w = w.iter().map(|w| (w * norm) as f32).collect();
    }
}

/// Plan 2026-11-26 Stage 6 (`lossmap --lens endure`): within a play, loss beyond the demand doubles from the first fifth to the
/// last on every keymode, own and top, while the demand's expected loss stays flat; it follows the play's fraction, not seconds
/// (time on task and retries: a bad start is restarted, a bad end is kept). A bin's level × (1 + w·(2f − 1)), f its place
/// between the chart's first and last judged bin.
/// `q` shapes it: (q + 1)·f^q − 1 averages 0 over the chart; q = 1 is the linear ramp, a larger q weights only the end
/// (map screen R29: maps whose demand sits in their last 40 % play harder, 4K +.074, 7K +.071).
fn place(notes: &[f64], factor: &mut [f64], w: f64, q: f64, p: f64) {
    let (Some(a), Some(b)) = (notes.iter().position(|n| *n > 0.0), notes.iter().rposition(|n| *n > 0.0)) else { return };
    if b > a {
        for i in a..=b {
            let f = (i - a) as f64 / (b - a) as f64;
            factor[i] *= pow((1.0 + w * ((q + 1.0) * f.powf(q) - 1.0)).max(0.0), p);
        }
    }
}

/// w = FATIGUE_W·(keys/7)^FATIGUE_W_KEYS.
pub fn fatigue_weight(keys: usize, k: &Knobs) -> f64 {
    k.FATIGUE_W * (keys as f64 / 7.0).powf(k.FATIGUE_W_KEYS)
}

/// `levels` × (1 + w·fatigue), bin by bin.
pub fn fatigued(mut levels: Vec<f64>, fatigue: &[f64], w: f64) -> Vec<f64> {
    if w != 0.0 {
        levels.iter_mut().zip(fatigue).for_each(|(l, f)| *l *= 1.0 + w * f);
    }
    levels
}

/// `rating` from levels already made (the SV-reading calibration builds them from its own window sums).
/// ponytail: one pass, the level curves (ACC_POWER_LVL …) don't reach it; give it `rating`'s second pass if they ship.
pub fn accuracy_rating(levels: &[f64], notes: &[f64], k: &Knobs) -> f64 {
    let (x, n) = levels.iter().zip(notes).filter(|(l, n)| **l > 0.0 && **n > 0.0).map(|(l, n)| (pow(*l, k.ACC_POWER) as f32, *n as f32)).unzip();
    search(&Levels { x, n }, notes, k)
}

/// The search behind every rating, on (level^p, judgements) of the bins with notes; `notes` holds every bin's judgements.
fn search(lp: &Levels, notes: &[f64], k: &Knobs) -> f64 {
    solve(lp, notes, k.ACC_POWER, k.ACC_TARGET, None)
}

/// Σ n·(1 − e^−x·scale) and Σ n·x·scale·e^−x·scale over the bins: the loss at a skill and its slope's size.
fn lost(lp: &Levels, scale: f32) -> (f64, f64) {
    let (mut loss, mut slope) = (0.0f64, 0.0f64);
    let (mut l, mut s) = ([0.0f32; 64], [0.0f32; 64]);
    for (x, n) in lp.x.chunks(64).zip(lp.n.chunks(64)) {
        let m = x.len().min(n.len());
        // a plain loop over slices: the compiler runs it four lanes at a time (it kept a closure per bin scalar)
        for i in 0..m {
            let v = (x[i] * scale).min(80.0); // from 80, e^−x is nothing in single precision
            let e = exp32(-v);
            l[i] = n[i] * (1.0 - e);
            s[i] = n[i] * v * e;
        }
        loss += l[..m].iter().map(|v| *v as f64).sum::<f64>();
        slope += s[..m].iter().map(|v| *v as f64).sum::<f64>();
    }
    (loss, slope)
}

/// `start`: a ln(skill^p) to begin Newton from (the first pass's rating for the second), else the uniform-chart guess.
fn solve(lp: &Levels, notes: &[f64], p: f64, target: f64, start: Option<f64>) -> f64 {
    let den: f64 = notes.iter().sum();
    let mean = lp.x.iter().zip(&lp.n).map(|(x, n)| *n as f64 * *x as f64).sum::<f64>() / den.max(1e-9);
    if den <= 0.0 || mean <= 0.0 {
        return 0.0;
    }
    // v = ln(skill^p); loss(v) = Σ n·(1 − e^−x)/den with x = level^p·e^−v falls monotonically and, at a small target, almost
    // as e^−v: Newton on ln(loss) takes about 4 steps.
    let at = |v: f64| {
        let (loss, slope) = lost(lp, (-v).exp() as f32);
        (loss / den, -slope / den)
    };
    let (mut lo, mut hi) = (mean.ln() - 3.0 * p * 10f64.ln(), mean.ln() + 3.0 * p * 10f64.ln());
    if lp.n.iter().map(|n| *n as f64).sum::<f64>() / den <= target {
        return (lo / p).exp(); // too few of the chart's notes to lose the target even all missed: the search's floor
    }
    if at(lo).0 <= target {
        return (lo / p).exp(); // under the target even at the floor
    }
    let mut v = start.filter(|v| *v > lo && *v < hi).unwrap_or_else(|| mean.ln() - (-(1.0 - target).ln()).ln()); // the guess is exact when every note meets the same level
    for _ in 0..100 {
        let (loss, slope) = at(v);
        if loss > target { lo = v } else { hi = v }
        let step = if loss > 0.0 && slope < 0.0 { ((loss / target).ln() * loss / slope).clamp(-3.0, 3.0) } else { 3.0 }; // no loss: skill far too high
        if step.abs() < 1e-5 {
            v -= step; // Newton is quadratic here: what this step leaves is ~step², below the single-precision sums' own 1e-7
            break;
        }
        // a step leaving the bracket bisects it (never the converged point: that sits on the bracket's edge)
        v = if v - step > lo && v - step < hi { v - step } else { 0.5 * (lo + hi) };
        if hi - lo < 1e-10 {
            break;
        }
    }
    (v / p).exp()
}

#[cfg(test)]
mod rating_tests {
    use super::*;

    #[test]
    fn a_short_hard_burst_counts_by_its_notes_not_as_the_whole_chart() {
        let k = Knobs::default();
        let j = Judged::with(vec![1.0; 400], Vec::new());
        let easy = vec![1.0; 400];
        let mut burst = easy.clone();
        burst[200..216].iter_mut().for_each(|x| *x = 9.0);
        let hard = vec![9.0; 400];
        let r = |s: &[f64], k: &Knobs| rating(s, &j, 7, k);
        let (e, b, h) = (r(&easy, &k), r(&burst, &k), r(&hard, &k));
        // A peak model rates the burst chart near the hard one; on accuracy it sits much closer to the easy one.
        assert!(e < b && b < h && (b / e).ln() < 0.5 * (h / e).ln(), "{e} {b} {h}");
    }

    #[test]
    fn pooling_groups_and_the_window_mix_move_only_what_they_name() {
        // W2: a spiky series (a 4 s burst every 20 s) and an even one of the same mean
        let j = Judged::with(vec![1.0; 400], Vec::new());
        let spiky: Vec<f64> = (0..400).map(|i| if i % 40 < 8 { 5.0 } else { 0.25 }).collect();
        let mean = spiky.iter().sum::<f64>() / 400.0;
        let even = vec![mean; 400];
        let off = Knobs::default();
        // every pooling knob at 0, or a group's knobs on another group: bit-identical
        assert_eq!(rating_as(&spiky, &j, 7, Pool::Speed, &off).to_bits(), rating(&spiky, &j, 7, &off).to_bits());
        let jack = Knobs { POOL_JACK: [-0.5, 0.0, 0.3, 0.0], ..Knobs::default() };
        assert_eq!(rating_as(&spiky, &j, 7, Pool::Speed, &jack).to_bits(), rating_as(&spiky, &j, 7, Pool::Speed, &off).to_bits());
        // a smaller target share reads the hardest bins: the spiky chart rises against the even one
        let gap = |p: Pool, k: &Knobs| rating_as(&spiky, &j, 7, p, k) / rating_as(&even, &j, 7, p, k);
        assert!(gap(Pool::Jack, &jack) > gap(Pool::Jack, &off) * 1.02, "{} {}", gap(Pool::Jack, &jack), gap(Pool::Jack, &off));
        // the 10 s / 60 s mix smooths the bursts: the spiky chart falls toward the even one, which stays (its means agree)
        let mix = Knobs { POOL_M10: 0.3, POOL_M60: 0.3, ..Knobs::default() };
        assert!(gap(Pool::Overall, &mix) < gap(Pool::Overall, &off) * 0.98, "{} {}", gap(Pool::Overall, &mix), gap(Pool::Overall, &off));
        assert!((rating(&even[..], &j, 7, &mix) / rating(&even, &j, 7, &off) - 1.0).abs() < 0.05);
    }

    #[test]
    fn the_quantile_weights_move_a_spiky_chart_and_leave_an_even_one() {
        // W2 form B: weight rising with the bin's note quantile puts the bursts first, falling puts the body first
        let j = Judged::with(vec![1.0; 400], Vec::new());
        let spiky: Vec<f64> = (0..400).map(|i| if i % 40 < 8 { 5.0 } else { 0.25 }).collect();
        let even = vec![spiky.iter().sum::<f64>() / 400.0; 400];
        let off = Knobs::default();
        let up = Knobs { POOL_Q: [-1.0, -0.5, 0.0, 0.5, 1.0], ..Knobs::default() };
        let down = Knobs { POOL_Q: [1.0, 0.5, 0.0, -0.5, -1.0], ..Knobs::default() };
        assert_eq!(rating(&spiky, &j, 7, &Knobs { POOL_QX: 2.0, ..off.clone() }).to_bits(), rating(&spiky, &j, 7, &off).to_bits());
        let gap = |k: &Knobs| rating(&spiky, &j, 7, k) / rating(&even, &j, 7, k);
        assert!(gap(&up) > gap(&off) * 1.02 && gap(&down) < gap(&off) * 0.98, "{} {} {}", gap(&up), gap(&off), gap(&down));
        // the even chart has only its start ramp (the trailing mean filling) to reweigh
        let moved = |c: &[f64]| (rating(c, &j, 7, &up) / rating(c, &j, 7, &off)).ln().abs();
        assert!(moved(&even) < 0.1 * moved(&spiky), "{} {}", moved(&even), moved(&spiky));
        // the curve's strength over keymodes: at POOL_QX 1, 10K reads it × 10/7
        let at10 = |qx: f64| rating(&spiky, &j, 10, &Knobs { POOL_QX: qx, ..up.clone() });
        assert!(at10(1.0) > at10(0.0));
    }

    #[test]
    fn later_ratings_read_the_play_state_the_first_found() {
        // place only (the same factor for every series): the kept state rates a series as its own two passes do
        let k = Knobs { POS_W: 0.2, ..Knobs::default() };
        let mut ramp: Vec<f64> = (0..400).map(|i| 1.0 + i as f64 / 100.0).collect();
        let (j, fresh) = (Judged::with(vec![1.0; 400], Vec::new()), Judged::with(vec![1.0; 400], Vec::new()));
        let own = rating(&ramp, &fresh, 7, &k);
        assert!((rating_fixing(&vec![3.0; 400], &j, 7, &k) - rating(&vec![3.0; 400], &fresh, 7, &k)).abs() < 1e-9);
        assert!((rating(&ramp, &j, 7, &k) / own - 1.0).abs() < 1e-5, "{own}");
        // the arm's lag: a skill's rating reads the overall's state, not one from its own losses
        let k = Knobs { ARM_W: 1.0, ARM_TAU: 0.2, ..Knobs::default() };
        let mut j = Judged::with(vec![1.0; 400], Vec::new());
        j.arm = Some(ArmState::new(&full_chords(0.11, 200.0), crate::demand::hand_masks(7, true), 7, 400, 0.04, &k));
        let overall = rating_fixing(&vec![9.0; 400], &j, 7, &k);
        ramp.iter_mut().for_each(|x| *x *= 0.5);
        assert!(overall > 0.0 && rating(&ramp, &j, 7, &k) != rating(&ramp, &j.clone_for_test(), 7, &k));
    }

    /// 7K full chords every `gap` s for `secs` s, as the arm reads rows.
    fn full_chords(gap: f64, secs: f64) -> Vec<crate::demand::Row> {
        (0..(secs / gap) as usize).map(|i| crate::demand::Row { t: i as f64 * gap, mask: 0x7f, start: 7 * i, end: 7 * i + 7 }).collect()
    }

    #[test]
    fn the_arm_lifts_a_chart_past_its_limit_and_leaves_one_under_it() {
        let k = Knobs { ARM_W: 1.0, ..Knobs::default() };
        let rated = |gap: f64, arm: bool| {
            let rows = full_chords(gap, 60.0);
            let bins = (60.0 / k.BIN) as usize;
            let mut j = Judged::with(vec![7.0 / gap * k.BIN; bins], Vec::new());
            if arm {
                j.arm = Some(ArmState::new(&rows, crate::demand::hand_masks(7, true), 7, bins, 0.04, &k));
            }
            rating(&vec![40.0; bins], &j, 7, &k) // rates ~3.6
        };
        assert!((rated(0.25, true) / rated(0.25, false) - 1.0).abs() < 1e-5, "4 rows/s (the second pass solves where the first searched): under any limit: {} {}", rated(0.25, true), rated(0.25, false));
        assert!(rated(0.09, true) > 1.2 * rated(0.09, false), "11 rows/s: {} {}", rated(0.09, true), rated(0.09, false));
    }

    #[test]
    fn the_jack_group_reads_the_arm_lag_again_and_more_the_faster_the_chart() {
        // W1 form 2: past the arm limit the jack skills gain with CJ_ARM, and gain more at a faster rate; under it, nothing moves
        let jack = |gap: f64, cj: f64| {
            let k = Knobs { ARM_W: 1.0, CJ_ARM: cj, ..Knobs::default() };
            let rows = full_chords(gap, 60.0);
            let bins = (60.0 / k.BIN) as usize;
            let mut j = Judged::with(vec![7.0 / gap * k.BIN; bins], Vec::new());
            j.arm = Some(ArmState::new(&rows, crate::demand::hand_masks(7, true), 7, bins, 0.04, &k));
            let overall = rating_fixing(&vec![40.0; bins], &j, 7, &k);
            let series = vec![30.0; bins];
            (overall, rating_as(&series, &j, 7, Pool::Jack, &k), rating_as(&series, &j, 7, Pool::Speed, &k))
        };
        let (o0, j0, s0) = jack(0.25, 0.0);
        let (o1, j1, s1) = jack(0.25, 1.0);
        assert_eq!((o0.to_bits(), j0.to_bits(), s0.to_bits()), (o1.to_bits(), j1.to_bits(), s1.to_bits()), "under the limit");
        let lift = |gap: f64| {
            let ((o0, j0, s0), (o1, j1, s1)) = (jack(gap, 0.0), jack(gap, 1.0));
            assert_eq!((o0.to_bits(), s0.to_bits()), (o1.to_bits(), s1.to_bits()), "the overall and other groups keep theirs");
            j1 / j0
        };
        let (slow, fast) = (lift(0.1), lift(0.09));
        assert!(slow > 1.0 && fast > slow, "{slow} {fast}");
    }

    #[test]
    fn the_arm_off_rates_bit_identical_whatever_its_constants() {
        let rate = |k: Knobs| {
            let rows = full_chords(0.09, 60.0);
            let bins = (60.0 / k.BIN) as usize;
            let mut j = Judged::with(vec![7.0 / 0.09 * k.BIN; bins], Vec::new());
            j.arm = Some(ArmState::new(&rows, crate::demand::hand_masks(7, true), 7, bins, 0.04, &k));
            rating(&vec![40.0; bins], &j, 7, &k)
        };
        let off = Knobs { ARM_W: 0.0, ..Knobs::default() };
        assert_eq!(rate(off.clone()).to_bits(), rate(Knobs { ARM_TAU: 0.3, ARM_RES: 0.05, ARM_SW: 0.8, ..off }).to_bits());
    }

    #[test]
    fn a_hard_end_costs_more_than_a_hard_start() {
        let j = Judged::with(vec![1.0; 400], Vec::new());
        let mut start = vec![1.0; 400];
        start[..40].iter_mut().for_each(|x| *x = 9.0);
        let end: Vec<f64> = start.iter().rev().copied().collect();
        let ratio = |k: &Knobs| rating(&end, &j, 7, k) / rating(&start, &j, 7, k);
        assert!(ratio(&Knobs { POS_W: 0.2, ..Knobs::default() }) > 1.05 * ratio(&Knobs::default()));
        // the hard tenth is the last one: a steeper shape weights it more
        assert!(ratio(&Knobs { POS_W: 0.2, POS_Q: 3.0, ..Knobs::default() }) > ratio(&Knobs { POS_W: 0.2, ..Knobs::default() }));
    }

    #[test]
    fn an_empty_window_sums_to_exactly_zero() {
        let w = win(&[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0], 1);
        assert_eq!(&w[5..], &[0.0, 0.0]); // the running sum left 1.1e-16 here
        assert!((w[1] - 0.6).abs() < 1e-12);
        let v: Vec<f64> = (0..23).map(|i| ((i * 37 % 11) as f64).sqrt()).collect();
        for h in [0, 2, 4, 30] {
            let naive: Vec<f64> = (0..v.len()).map(|i| v[i.saturating_sub(h)..(i + h + 1).min(v.len())].iter().sum()).collect();
            assert_eq!(win(&v, h), naive);
        }
    }

    #[test]
    fn notes_weight_the_bins() {
        let k = Knobs::default();
        let series = [1.0, 1.0, 9.0, 9.0];
        let (sparse_hard, dense_hard) = ([4.0, 4.0, 1.0, 1.0], [1.0, 1.0, 4.0, 4.0]);
        let at = |notes: [f64; 4]| Judged::with(notes.to_vec(), Vec::new());
        assert!(rating(&series, &at(dense_hard), 7, &k) > rating(&series, &at(sparse_hard), 7, &k));
        assert_eq!(Judged::new(&[10.0, 10.2, 11.0, 11.1], &[10.0, 10.2, 11.0, 12.6], 4, Vec::new(), &k).notes, vec![2.0, 0.0, 2.0, 1.0]);
    }

    #[test]
    fn tired_hands_make_the_same_notes_harder() {
        let mut k = Knobs::default();
        k.FATIGUE_W = 0.2;
        let series = vec![4.0; 100];
        let fresh = Judged::with(vec![1.0; 100], vec![0.0; 100]);
        let tired = Judged::with(vec![1.0; 100], vec![1.0; 100]);
        assert!(rating(&series, &tired, 7, &k) > 1.15 * rating(&series, &fresh, 7, &k));
    }
}
