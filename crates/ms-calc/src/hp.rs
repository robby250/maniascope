//! osu!mania health and the chance a play fails on it (user 2026-12-15: warn on the card when the forecast accuracy is likely
//! to fail the chart's HP drain). Health is lazer's `ManiaHealthProcessor` (ppy/osu, which keeps stable's rules): no drain
//! over time; each judgement moves health by an amount set by the HP drain rate and by a recovery multiplier that the legacy
//! drain search (`LegacyDrainingHealthProcessor.ComputeDrainRate`) finds for the chart. Health starts full, stays in 0–1, and
//! the play fails when it reaches 0. Stable judges a hold once: its judgement moves health as a note's does, and its drain
//! search counts the hold once (`multiplier`'s `releases`). Checked on a stable player's 2,189 replays against the life bar
//! each records (`calib hp_stable`): simulated against recorded health rms .052, bias .000; lazer's search on stable plays
//! read .079, −.027 (health too low, fail chance too high on hold maps); no hold ticks, no drain over time.

/// Which judgement of a note: a note, a hold's head, a hold's release.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Note,
    Head,
    Tail,
}

/// lazer's `IBeatmapDifficultyInfo.DifficultyRange`: `min` at 0, `mid` at 5, `max` at 10, linear between.
fn range(d: f64, min: f64, mid: f64, max: f64) -> f64 {
    if d > 5. {
        mid + (max - mid) * (d - 5.) / 5.
    } else if d < 5. {
        mid + (mid - min) * (d - 5.) / 5.
    } else {
        mid
    }
}

/// The chart's HP drain rate (lazer's default 5 when the file has none) and its break periods (ms) from its .osu text.
pub fn read(data: &[u8]) -> (f64, Vec<(f64, f64)>) {
    let text = String::from_utf8_lossy(data);
    let (mut drain, mut breaks, mut section) = (5., Vec::new(), "");
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line;
        } else if section == "[Difficulty]" {
            if let Some(v) = line.strip_prefix("HPDrainRate:") {
                drain = v.trim().parse().unwrap_or(drain);
            }
        } else if section == "[Events]" {
            let p: Vec<&str> = line.split(',').map(str::trim).collect();
            if p.len() >= 3 && (p[0] == "2" || p[0] == "Break") {
                if let (Ok(a), Ok(b)) = (p[1].parse::<f64>(), p[2].parse::<f64>()) {
                    breaks.push((a, b));
                }
            }
        } else if section == "[HitObjects]" {
            break;
        }
    }
    breaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    (drain, breaks)
}

/// lazer's `HpMultiplierNormal` for objects (start, end ms, by start; a hold's end past its start) at HP drain `drain`: the
/// legacy search lowers a trial drain per ms until a perfect play keeps health above a floor, and raises the multiplier 1 %
/// each time the end health or the recovery per object falls short. `releases`: a hold recovers at its head and its release
/// (lazer), else once (stable).
pub fn multiplier(t: &[f64], end: &[f64], breaks: &[(f64, f64)], drain: f64, releases: bool) -> f64 {
    let perfect = 0.0055 - 0.0005 * drain;
    if t.is_empty() || perfect <= 0. {
        return 1.; // lazer: no objects, or a search that diverges (it resets the multiplier to 1)
    }
    let (lowest_ever, lowest_end, need) = (range(drain, 0.975, 0.8, 0.3), range(drain, 0.99, 0.9, 0.4), range(drain, 0.04, 0.02, 0.));
    let (mut drop, mut mult) = (0.00025, 1f64);
    loop {
        let (mut hp, mut uncapped, mut last, mut br, mut fail) = (1f64, 1f64, t[0], 0, false);
        for i in 0..t.len() {
            while br < breaks.len() && breaks[br].1 <= t[i] {
                last = t[i]; // no drain across a break
                br += 1;
            }
            let gap = drop * (t[i] - last); // negative when an earlier hold is still held: health rises, as in lazer
            (uncapped, hp) = ((uncapped - gap).max(0.), (hp - gap).max(0.));
            last = end[i];
            if hp <= lowest_ever {
                (fail, drop) = (true, drop * 0.96);
                break;
            }
            let cut = drop * (end[i] - t[i]);
            let overkill = (cut - hp).max(0.);
            (uncapped, hp) = ((uncapped - cut).max(0.), (hp - cut).max(0.));
            // a hold's head and release in lazer, once in stable (its body gives nothing); a note itself
            let inc = mult * perfect;
            for _ in 0..if releases && end[i] > t[i] { 2 } else { 1 } {
                uncapped += inc;
                hp = (hp + inc).clamp(0., 1.);
            }
            if overkill > 0. && hp - overkill <= lowest_ever {
                (fail, drop) = (true, drop * 0.96);
                break;
            }
        }
        if !fail && hp < lowest_end {
            (fail, drop, mult) = (true, drop * 0.94, mult * 1.01);
        }
        if !fail && (uncapped - 1.) / (t.len() as f64) < need {
            (fail, drop, mult) = (true, drop * 0.96, mult * 1.01);
        }
        if !mult.is_finite() {
            return 1.;
        }
        if !fail {
            return mult;
        }
    }
}

/// The health rules of a play: the drain rate as played (mods applied) and the chart's multiplier.
#[derive(Clone, Copy, Debug)]
pub struct Health {
    pub drain: f64,
    pub mult: f64,
}

impl Health {
    /// Health moved by a judgement: 0 Perfect … 5 Miss (lazer's order, as `notefeat`'s `j`).
    pub fn delta(&self, kind: Kind, j: u8) -> f64 {
        let d = self.drain;
        match j {
            5 => -(d + 1.) * if kind == Kind::Note { 0.0075 } else { 0.00375 },
            4 => -(d + 1.) * 0.0016,
            3 => 0.,
            2 => self.mult * (0.004 - 0.0004 * d),
            1 => self.mult * (0.005 - 0.0005 * d),
            _ => self.mult * (0.0055 - 0.0005 * d),
        }
    }
}

/// How a play fails: health at 0 (unless No Fail), Sudden Death on a miss, Perfect below a Great (below a Perfect with its
/// "require perfect hits"), Easy's extra lives (each refills health once).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rules {
    pub no_fail: bool,
    pub sudden_death: bool,
    pub perfect: bool,
    pub perfect_hits: bool,
    pub lives: u32,
}

/// What a play's mods do to health: Difficulty Adjust's drain rate, Hard Rock's ×1.4 (at most 10) or Easy's ×0.5, the rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Play {
    pub drain: Option<f64>,
    pub scale: f64,
    pub rules: Rules,
}

impl Default for Play {
    fn default() -> Play {
        Play { drain: None, scale: 1., rules: Rules::default() }
    }
}

impl Play {
    /// The drain rate played on a chart of drain `chart`.
    pub fn drain(&self, chart: f64) -> f64 {
        self.drain.unwrap_or((chart * self.scale).min(10.))
    }
}

impl Rules {
    /// Whether judgements `js` (in time order) fail the play.
    pub fn fails(&self, h: &Health, js: impl Iterator<Item = (Kind, u8)>) -> bool {
        if self.no_fail {
            return false;
        }
        let (mut hp, mut lives) = (1f64, self.lives);
        for (k, j) in js {
            if (self.sudden_death && j == 5) || (self.perfect && j >= if self.perfect_hits { 1 } else { 2 }) {
                return true;
            }
            hp = (hp + h.delta(k, j)).clamp(0., 1.);
            if hp < 1e-7 {
                if lives == 0 {
                    return true;
                }
                (hp, lives) = (1., lives - 1);
            }
        }
        false
    }
}

/// A judgement's outcome at z = d − θ (the per-note net's difficulty over the player's ability): per kind, on a grid of z,
/// P(j ≤ k) for k = 0 … 4 (`calib hp_fit` counts them on the developer's replays).
pub struct Judge {
    lo: f64,
    step: f64,
    cum: [Vec<[f32; 5]>; 3],
}

const SHIPPED: &str = include_str!("../../../calib/hpjudge.json");

impl Judge {
    pub fn parse(text: &str) -> Result<Judge, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let f = |k: &str| v[k].as_f64().ok_or(format!("hpjudge: {k}"));
        let grid = |k: &str| -> Result<Vec<[f32; 5]>, String> {
            v[k].as_array().ok_or(format!("hpjudge: {k}"))?.iter().map(|r| {
                let r: Vec<f32> = r.as_array().ok_or("hpjudge row")?.iter().map(|x| x.as_f64().unwrap_or(1.) as f32).collect();
                r.try_into().map_err(|_| "hpjudge row of 5".to_string())
            }).collect()
        };
        let j = Judge { lo: f("lo")?, step: f("step")?, cum: [grid("note")?, grid("head")?, grid("tail")?] };
        if j.cum.iter().any(|c| c.is_empty() || c.len() != j.cum[0].len()) {
            return Err("hpjudge: grids".into());
        }
        Ok(j)
    }

    pub fn shipped() -> &'static Judge {
        static J: std::sync::OnceLock<Judge> = std::sync::OnceLock::new();
        J.get_or_init(|| Judge::parse(SHIPPED).expect("calib/hpjudge.json"))
    }

    pub fn new(lo: f64, step: f64, cum: [Vec<[f32; 5]>; 3]) -> Judge {
        Judge { lo, step, cum }
    }

    /// The judgement a uniform draw `u` gives at z.
    pub fn draw(&self, kind: Kind, z: f64, u: f32) -> u8 {
        let g = &self.cum[kind as usize];
        let i = (((z - self.lo) / self.step).round().max(0.) as usize).min(g.len() - 1);
        g[i].iter().position(|&c| u < c).unwrap_or(5) as u8
    }
}

/// xorshift64*: the simulation's draws (uniform, and normal by Box–Muller).
pub struct Draws(u64, Option<f64>);

impl Draws {
    pub fn new(seed: u64) -> Draws {
        Draws(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1, None)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Box–Muller: each pair of uniforms gives two normals.
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.1.take() {
            return z;
        }
        let (a, b) = (((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64, (self.next() >> 11) as f64 / (1u64 << 53) as f64);
        let (r, (sin, cos)) = ((-2. * a.ln()).sqrt(), (std::f64::consts::TAU * b).sin_cos());
        self.1 = Some(r * sin);
        r * cos
    }
}

/// A play's judgements in time order: (time s, index into the per-note difficulties, kind).
pub type Seq = Vec<(f64, usize, Kind)>;

/// The judgements of a chart (times ms) in the order `Net::difficulties` lists them (each head, then its release when
/// `releases`), sorted by when they are judged.
pub fn sequence(t: &[f64], end: &[f64], releases: bool) -> Seq {
    let mut out = Vec::with_capacity(t.len() * 2);
    for i in 0..t.len() {
        let hold = end[i] > t[i];
        out.push((t[i] / 1000., out.len(), if hold && releases { Kind::Head } else { Kind::Note }));
        if hold && releases {
            out.push((end[i] / 1000., out.len(), Kind::Tail));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// The passing form's steps along `seq` (σ, τ s): per judgement, how much of the form it keeps from the one before and the
/// spread of the fresh part (1, 0 at the same time or without a form).
pub fn steps(seq: &Seq, (sigma, tau): (f64, f64)) -> Vec<(f64, f64)> {
    let mut last = seq.first().map_or(0., |s| s.0);
    seq.iter().map(|&(t, ..)| {
        if sigma <= 0. || t <= last {
            return (1., 0.);
        }
        let a = (-(t - last) / tau).exp();
        last = t;
        (a, sigma * (1. - a * a).sqrt())
    }).collect()
}

/// One simulated play at ability θ: each judgement of `seq` drawn at z = d − θ − w(t), w the play's passing form (a
/// stationary Ornstein–Uhlenbeck path of spread σ, `steps` along it), into `out` in `seq`'s order.
#[allow(clippy::too_many_arguments)]
pub fn draw_play(seq: &Seq, d: &[f32], theta: f64, judge: &Judge, sigma: f64, steps: &[(f64, f64)], rng: &mut Draws, out: &mut Vec<(Kind, u8)>) {
    out.clear();
    let mut w = if sigma > 0. { sigma * rng.normal() } else { 0. };
    for (&(_, i, k), &(a, fresh)) in seq.iter().zip(steps) {
        if fresh > 0. {
            w = w * a + fresh * rng.normal();
        }
        out.push((k, judge.draw(k, f64::from(d[i]) - theta - w, rng.uniform())));
    }
}

/// Share of `sims` simulated plays at ability θ that fail (`draw_play`; `wobble` = σ, τ s of the passing form).
#[allow(clippy::too_many_arguments)]
pub fn fail_share(seq: &Seq, d: &[f32], theta: f64, health: &Health, rules: &Rules, judge: &Judge, wobble: (f64, f64), sims: usize, seed: u64) -> f64 {
    let (mut rng, st, mut js) = (Draws::new(seed), steps(seq, wobble), Vec::with_capacity(seq.len()));
    let mut failed = 0;
    for _ in 0..sims {
        draw_play(seq, d, theta, judge, wobble.0, &st, &mut rng, &mut js);
        failed += usize::from(rules.fails(health, js.iter().copied()));
    }
    failed as f64 / sims.max(1) as f64
}

/// The standard normal's quantile at p (Acklam's rational approximation, relative error < 1.2e-9).
pub fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let tail = |q: f64| (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.);
    let p = p.clamp(1e-12, 1. - 1e-12);
    if p < 0.02425 {
        tail((-2. * p.ln()).sqrt())
    } else if p > 1. - 0.02425 {
        -tail((-2. * (1. - p).ln()).sqrt())
    } else {
        let (q, r) = (p - 0.5, (p - 0.5) * (p - 0.5));
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.)
    }
}

/// The ability at which `d` loses `loss` on average under a passing form of spread `sigma` (σ(z) averaged over a normal
/// w ≈ σ(z / √(1 + π σ²/8))).
pub fn theta_for(d: &[f32], loss: f64, sigma: f64) -> f64 {
    let k = (1. + std::f64::consts::PI * sigma * sigma / 8.).sqrt();
    let scaled: Vec<f32> = d.iter().map(|&x| (x as f64 / k) as f32).collect();
    crate::notenet::theta_of(&scaled, loss) * k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_moves_as_lazer_says() {
        let h = Health { drain: 8., mult: 2. };
        assert!((h.delta(Kind::Note, 5) + 9. * 0.0075).abs() < 1e-12);
        assert!((h.delta(Kind::Tail, 5) + 9. * 0.00375).abs() < 1e-12);
        assert!((h.delta(Kind::Head, 4) + 9. * 0.0016).abs() < 1e-12);
        assert_eq!(h.delta(Kind::Note, 3), 0.);
        assert!((h.delta(Kind::Note, 0) - 2. * 0.0015).abs() < 1e-12);
    }

    #[test]
    fn the_legacy_search_raises_recovery_until_each_object_recovers_enough() {
        // 1000 notes 200 ms apart: the multiplier rises in 1 % steps until a perfect judgement recovers the drain's share
        // (0.032 at HP 2, 0.008 at HP 8), the trial drain falling as it goes
        let t: Vec<f64> = (0..1000).map(|i| i as f64 * 200.).collect();
        for (d, need) in [(2., 0.032), (8., 0.008)] {
            let m = multiplier(&t, &t, &[], d, true);
            let r = m * (0.0055 - 0.0005 * d) / need;
            assert!((1.0..1.05).contains(&r), "HP {d}: multiplier {m}, recovery over need {r}");
        }
        assert_eq!(multiplier(&[], &[], &[], 8., true), 1.);
    }

    #[test]
    fn stable_counts_a_hold_once_in_the_drain_search() {
        // 500 holds 300 ms long, 400 ms apart: two recoveries per hold (lazer) need a smaller multiplier than one (stable)
        let t: Vec<f64> = (0..500).map(|i| i as f64 * 400.).collect();
        let end: Vec<f64> = t.iter().map(|x| x + 300.).collect();
        let (lazer, stable) = (multiplier(&t, &end, &[], 8., true), multiplier(&t, &end, &[], 8., false));
        assert!(stable > 1.5 * lazer, "lazer {lazer}, stable {stable}");
        assert_eq!(multiplier(&t, &t, &[], 8., true), multiplier(&t, &t, &[], 8., false), "notes alike");
    }

    #[test]
    fn misses_in_a_row_fail_and_no_fail_never_does() {
        let h = Health { drain: 10., mult: 1. };
        let misses = |n: usize| std::iter::repeat_n((Kind::Note, 5u8), n);
        let r = Rules::default();
        assert!(!r.fails(&h, misses(12)), "11 × .0825 < 1");
        assert!(r.fails(&h, misses(13)));
        assert!(!Rules { no_fail: true, ..r }.fails(&h, misses(100)));
        assert!(!Rules { lives: 2, ..r }.fails(&h, misses(38)));
        assert!(Rules { sudden_death: true, ..r }.fails(&h, misses(1)));
        assert!(Rules { perfect: true, ..r }.fails(&h, std::iter::once((Kind::Note, 2u8))));
        assert!(!Rules { perfect: true, ..r }.fails(&h, std::iter::once((Kind::Note, 1u8))));
    }

    #[test]
    fn a_player_far_below_the_notes_fails_and_far_above_passes() {
        let t: Vec<f64> = (0..1000).map(|i| i as f64 * 150.).collect();
        let (seq, d) = (sequence(&t, &t, true), vec![0f32; 1000]);
        let h = Health { drain: 8., mult: multiplier(&t, &t, &[], 8., true) };
        let share = |theta: f64, rules: Rules| fail_share(&seq, &d, theta, &h, &rules, Judge::shipped(), (0.5, 7.), 64, 1);
        assert!(share(-4., Rules::default()) > 0.9);
        assert!(share(8., Rules::default()) < 0.05);
        assert_eq!(share(-4., Rules { no_fail: true, ..Rules::default() }), 0.);
        assert!((theta_for(&d, 0.5, 0.5) - 0.).abs() < 1e-6, "half lost at d = θ");
    }

    #[test]
    fn normal_quantiles() {
        for (p, z) in [(0.5, 0.), (0.975, 1.959964), (0.01, -2.326348), (0.9, 1.281552)] {
            assert!((normal_quantile(p) - z).abs() < 1e-5, "{p}");
        }
    }

    #[test]
    fn the_file_gives_drain_and_breaks() {
        let (d, b) = read(b"osu file format v14\n[Difficulty]\nHPDrainRate:7.5\n[Events]\n2,1000,5000\nBreak,9000,12000\n[HitObjects]\n");
        assert_eq!((d, b), (7.5, vec![(1000., 5000.), (9000., 12000.)]));
        assert_eq!(read(b"osu file format v14\n").0, 5.);
    }
}
