//! The arm state of chord jacks (plan 2026-12-02), a lag queue. A hand that re-strikes a column needs a minimum time since its
//! last row: τ (the player's, `tau`) × (re-struck fingers / the hand's columns)^ARM_N × (1 + the cost of changing its shape) × (1 + its fatigue). A row gap shorter than that
//! adds the difference to the player's debt; a longer gap or a break takes it back. Debt past the burst reserve ARM_RES is lag. Lag is lateness: it costs judgements through
//! the chart's hit windows, and past ARM_SHED the player drops rows to catch up.
//! Own replays, 2026-12-02 (Kataomoi Samba 0.85×): a 13-row burst at 8.5 rows/s is clean for 8 rows, rows 9–13 are hit 40–57 ms
//! late and lose 15–48 %; a 0.5 s break clears it; fresh, 55 rows at 8.2 rows/s show none; in a 211-row run at 8.3 rows/s lateness
//! stops near +20 ms and loss stays 13–16 %. Full chords repeated hold at ≤ 8.1 rows/s for a whole chart and break at 8.3–8.5.
//! `calib lossmap --lens lag` runs this code on replays beside their measured lateness and loss.
use crate::demand::Row;
use crate::params::Knobs;

/// A hand's part in a row; `gap` 0 = the hand does not play it.
#[derive(Clone, Copy, Debug, Default)]
struct Hand {
    gap: f32,   // seconds since the hand's previous row (f32::MAX: its first)
    jack: bool, // a column of its previous row is struck again
    sw: f32,    // ARM_SW·kx·share^ARM_SW_P: the shape change's cost in time, share = changed fingers / fingers in either row
    sd: f32,    // ARM_SD_SW·kx·share^ARM_SW_P: the spread it adds
    keep: f32,  // e^(−gap/ARM_REC): what the hand's fatigue keeps over the gap
    work: f32,  // ((1 + sw)/gap)^ARM_FAT_Q
    n: f32,     // (re-struck fingers / the hand's columns)^ARM_N: the whole hand is the arm, one finger a finger jack
    lb: f32,    // its fingers back after sitting out one row (not a 2-cycle) × (1 + ARM_LOCK_L · the hand's lock) (`LOCK_ROWS`, `LOCK_GAP`)
}

/// The lock's window in hand rows and the hand gap under which a return counts (own replays: the last 8 rows, hand rows ≤ .2 s).
pub(crate) const LOCK_ROWS: f64 = 8.0;
const LOCK_GAP: f64 = 0.2;
const SHAPES_SEEN: usize = 16; // ≈ 2 s of a hand jacking at 8 rows/s (notefeat's `surp_hand` reads 2 s)

/// A chart's rows as the arm reads them (the parts no player changes, made once).
#[derive(Clone, Debug, Default)]
pub struct Arm {
    hands: Vec<[Hand; 2]>,
    gap: Vec<f32>, // the row gap (f32::MAX: the first row)
    notes: Vec<f32>,
}

/// The player's minimum time between a hand's re-strikes of all its fingers, seconds: ARM_TAU at LEVEL_REF on 7K, over keymodes
/// e^(ARM_TAU_X·x − ARM_TAU_X2·x²), x = ln(keys/7) (own lens fits: 4K ×.67, 10K no gain at any τ: the arm peaks at 7K).
pub fn tau(skill: f64, keys: usize, k: &Knobs) -> f64 {
    let x = (keys as f64 / 7.0).ln();
    k.ARM_TAU * (k.LEVEL_REF / skill.max(1e-6)).powf(k.ARM_TAU_L) * (k.ARM_TAU_X * x - k.ARM_TAU_X2 * x * x).exp()
}

impl Arm {
    /// `rows` in time order with real times; `hand_mask` = `demand::hand_masks`.
    pub fn new(rows: &[Row], hand_mask: [u32; 2], keys: usize, k: &Knobs) -> Arm {
        Arm::of(rows.iter().map(|r| (r.t, r.mask)), hand_mask, keys, k)
    }

    pub fn of(rows: impl Iterator<Item = (f64, u32)>, hand_mask: [u32; 2], keys: usize, k: &Knobs) -> Arm {
        let kx = (keys as f64 / 7.0).powf(k.ARM_SW_X);
        let width = hand_mask.map(|m| f64::from(m.count_ones().max(1)));
        let (mut last, mut prev, mut before, mut row_t) = ([f64::NEG_INFINITY; 2], [0u32; 2], [0u32; 2], f64::NEG_INFINITY);
        let (mut dir, mut lock, mut before2) = ([0i32; 2], [0.0f64; 2], [0u32; 2]);
        let mut recent: [std::collections::VecDeque<u32>; 2] = Default::default(); // the hand's last SHAPES_SEEN shapes
        let (mut hands, mut gaps, mut notes) = (Vec::new(), Vec::new(), Vec::new());
        for (t, mask) in rows {
            let mut out = [Hand::default(); 2];
            for h in 0..2 {
                let m = mask & hand_mask[h];
                if m == 0 {
                    continue;
                }
                let gap = t - last[h];
                let x = &mut out[h];
                x.gap = if gap.is_finite() { gap.max(1e-3) as f32 } else { f32::MAX };
                x.keep = if gap.is_finite() && k.ARM_REC > 0.0 { (-gap / k.ARM_REC).exp() as f32 } else { 0.0 };
                if m & prev[h] != 0 && gap.is_finite() {
                    let share = f64::from((m ^ prev[h]).count_ones()) / f64::from((m | prev[h]).count_ones());
                    // a hand going back to its shape of two rows before (x-Aria, the ET pack) plays as one learned motion (R26)
                    let cycle = if m == before[h] { k.SW_CYCLE } else { 1.0 };
                    let walk = if share > 0.0 { crate::demand::hole_walk(&mut dir[h], prev[h], m, k) } else { 1.0 };
                    let s = if share > 0.0 { kx * share.powf(k.ARM_SW_P) * cycle * walk } else { 0.0 };
                    x.jack = true;
                    x.sw = (k.ARM_SW * s) as f32;
                    x.sd = (k.ARM_SD_SW * s) as f32;
                    x.n = (f64::from((m & prev[h]).count_ones()) / width[h]).powf(k.ARM_N) as f32;
                    x.work = (f64::from(x.n) * (1.0 + k.ARM_SW * s) / gap.max(1e-3)).powf(k.ARM_FAT_Q) as f32;
                }
                // a finger back after sitting out one row, unless the hand alternates two shapes (B A B A: x-Aria's returns lose
                // .005 on own replays; A A B A is a skip out of a repeated chord, the costliest return); more when the hand was mashing a chord (own
                // replays, every speed band: loss .05 → .10 → .14 and early hits .04 → .09 as its last 8 rows go from changing to
                // repeating). Per row, own charts: BURDEN [st_3] .024, Lone Challenger .084, Snow Drive .006, Never to Fade Away .001
                // × a step in the shape's surprise (bits against the hand's recent shapes), 1/(1 + e^(−ARM_LOCK_S·(bits − ARM_LOCK_B))),
                // bounded (a power of bits sent fresh shapes at 4–5 bits ×1000): Snow Drive's hands cycle a few
                // shapes (1.07 bits a return, its returns cost no more than its jacks), st_3's hole walks (2.16), Lone Challenger 2.75;
                // pooled replays without st_3: locked returns lose .072 under 1 bit, .103 over 2.5
                if gap <= LOCK_GAP && !(m == before[h] && before2[h] == prev[h]) {
                    let seen = recent[h].iter().filter(|&&r| r == m).count() as f64;
                    let bits = -((seen + 0.5) / (recent[h].len() as f64 + 1.0)).log2();
                    x.lb = (lock[h].powf(k.ARM_LOCK_L) * if k.ARM_LOCK_S > 0.0 { 1.0 / (1.0 + (-k.ARM_LOCK_S * (bits - k.ARM_LOCK_B)).exp()) } else { 1.0 } * f64::from((m & before[h] & !prev[h]).count_ones())) as f32;
                }
                if gap > LOCK_GAP {
                    recent[h].clear();
                }
                if recent[h].len() == SHAPES_SEEN {
                    recent[h].pop_front();
                }
                recent[h].push_back(m);
                // a mashed chord: the same shape of 2+ fingers again (a lone finger repeating is a minijack, not a lock)
                lock[h] += (f64::from(u8::from(m == prev[h] && m.count_ones() >= 2)) - lock[h]) / LOCK_ROWS;
                (last[h], before2[h], before[h], prev[h]) = (t, before[h], prev[h], m);
            }
            hands.push(out);
            notes.push(mask.count_ones().max(1) as f32);
            gaps.push(if row_t.is_finite() { (t - row_t).max(1e-3) as f32 } else { f32::MAX });
            row_t = t;
        }
        Arm { hands, gap: gaps, notes }
    }

    /// Each row's (lag in seconds, share of its notes lost) for a player whose `tau` is given; `window` = the great window (s).
    pub fn play(&self, tau: f64, window: f64, k: &Knobs) -> Vec<(f32, f32)> {
        let (tau, sd0, shed, fat_w) = (tau as f32, k.ARM_SD as f32, k.ARM_SHED as f32, (k.ARM_FAT * tau.powf(k.ARM_FAT_Q)) as f32);
        let res = k.ARM_RES as f32;
        let drop = k.ARM_DROP as f32;
        let late = Late::new(window, k);
        // debt: the time the hand owes; the first ARM_RES of it is the burst reserve (a short burst over the limit stays on time),
        // the rest is lag
        let (mut debt, mut fat) = (0.0f32, [0.0f32; 2]);
        let (lock_w, lock_p) = (k.ARM_LOCK as f32, k.ARM_LOCK_P as f32);
        self.hands.iter().zip(&self.gap).zip(&self.notes).map(|((hs, &row_gap), &notes)| {
            let (mut d, mut sd, mut back) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
            for (h, x) in hs.iter().enumerate() {
                if x.gap == 0.0 {
                    continue;
                }
                fat[h] *= x.keep;
                if x.jack {
                    let base = tau * x.n * (1.0 + x.sw);
                    let need = base * (1.0 + fat[h]);
                    // the returns' early hits (cbrush) under the arm's load: ARM_LOCK × lb × (need / gap)^ARM_LOCK_P (own replays: a skip
                    // out of a repeated chord costs no more than a jack on Snow Drive 0.95× / Never to Fade Away 0.83×, jacks at .02, and
                    // twice a jack on BURDEN [st_3] from 1.05×, jacks at .06–.12)
                    if lock_w != 0.0 && x.lb > 0.0 {
                        back += lock_w * x.lb * (need / x.gap).powf(lock_p);
                    }
                    fat[h] += fat_w * x.work;
                    if need - x.gap > d {
                        (d, sd) = (need - x.gap, need * sd0.hypot(x.sd));
                    }
                } else if -x.gap > d {
                    (d, sd) = (-x.gap, 0.0);
                }
            }
            let mu = debt + d;
            // the expected debt after a row whose time is uncertain by sd: E max(0, N(mu, sd)) (a soft edge: near the limit a
            // slow row falls behind and a fast one cannot get ahead)
            debt = if !(mu > -1.0) { 0.0 } else if sd > 1e-5 { let z = mu / sd; sd * (-0.5 * z * z).exp() * 0.398_942_3 + mu * cdf(z) } else { mu.max(0.0) };
            let mut lag = (debt - res).max(0.0);
            let mut missed = 0.0f32;
            if lag > shed {
                missed = ((lag - shed) / row_gap).min(1.0);
                lag = shed;
                debt = res + shed;
            }
            let lost = drop * missed + (1.0 - missed) * late.loss(lag);
            (lag, (lost + (1.0 - lost) * (back / notes).min(1.0)).min(1.0))
        }).collect()
    }
}

/// Φ(z) by the logistic 1/(1 + e^(−1.702 z)) (within .01).
#[inline]
fn cdf(z: f32) -> f32 {
    1.0 / (1.0 + (-1.702 * z.clamp(-40.0, 40.0)).exp())
}

/// What a lateness costs in judgements: a hit at lag + N(0, ARM_SIG) against lazer's windows (great, +33, +63, +87 ms; from
/// 300 each step loses 100, 100, 50, 50 of 305), less what the same scatter loses with no lag.
struct Late {
    edges: [f32; 4],
    inv: f32,
    zero: f32,
}

impl Late {
    fn new(window: f64, k: &Knobs) -> Late {
        let w = window as f32;
        let mut l = Late { edges: [w, w + 0.033, w + 0.063, w + 0.087], inv: 1.0 / (k.ARM_SIG as f32).max(1e-4), zero: 0.0 };
        l.zero = l.raw(0.0);
        l
    }

    fn raw(&self, lag: f32) -> f32 {
        let p = |e: f32| cdf((lag - e) * self.inv);
        (100.0 * p(self.edges[0]) + 100.0 * p(self.edges[1]) + 50.0 * p(self.edges[2]) + 50.0 * p(self.edges[3])) / 305.0
    }

    fn loss(&self, lag: f32) -> f32 {
        if lag <= 0.0 { 0.0 } else { (self.raw(lag) - self.zero).max(0.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knobs() -> Knobs {
        // near the lens fit on own 7K replays (calib lossmap --lens lag --late-w 0), with the shed, drop, reserve and scatter the
        // tests were written at (the shipped values move with every refit; these check the mechanism, not the fit)
        Knobs { ARM_TAU: 0.12, ARM_TAU_L: 0.2, ARM_N: 0.15, ARM_SW: 0.17, ARM_SD: 0.03, ARM_SD_SW: 0.3, ARM_FAT: 0.0003, ARM_SHED: 0.045, ARM_DROP: 1.0, ARM_RES: 0.0, ARM_SIG: 0.015, ..Knobs::default() }
    }

    /// `n` rows `gap` s apart from `t0`; `shape(i)` = the row's columns.
    fn chart(t0: f64, n: usize, gap: f64, shape: impl Fn(usize) -> u32) -> Vec<(f64, u32)> {
        (0..n).map(|i| (t0 + i as f64 * gap, shape(i))).collect()
    }

    fn mean_loss(rows: &[(f64, u32)], tau: f64, k: &Knobs) -> f64 {
        let a = Arm::of(rows.iter().copied(), crate::demand::hand_masks(7, true), 7, k);
        let out = a.play(tau, 0.04, k);
        out.iter().map(|x| f64::from(x.1)).sum::<f64>() / out.len() as f64
    }

    #[test]
    fn full_chords_are_free_below_the_limit_and_lost_above_it() {
        let k = knobs();
        let slow = mean_loss(&chart(0., 400, 0.135, |_| 0x7f), 0.12, &k);
        let fast = mean_loss(&chart(0., 400, 0.112, |_| 0x7f), 0.12, &k);
        assert!(slow < 0.01, "7.4 rows/s under a 120 ms hand: {slow}");
        assert!(fast > 0.15, "8.9 rows/s over it: {fast}");
    }

    #[test]
    fn a_shed_row_loses_only_its_drop_share() {
        // past the limit the dropped rows cost ARM_DROP of their notes; under it nothing changes
        let k = Knobs { ARM_SHED: 0.01, ..knobs() }; // shed well inside the great window: the loss is the dropped rows
        let half = Knobs { ARM_DROP: 0.5, ..k };
        let fast = chart(0., 400, 0.112, |_| 0x7f);
        let (all, part) = (mean_loss(&fast, 0.12, &k), mean_loss(&fast, 0.12, &half));
        assert!(part < 0.75 * all && part > 0.3 * all, "drop .5 {part} vs 1 {all}");
        let slow = chart(0., 400, 0.135, |_| 0x7f);
        assert_eq!(mean_loss(&slow, 0.12, &k), mean_loss(&slow, 0.12, &half));
    }

    #[test]
    fn a_moving_hole_falls_behind_where_the_repeated_chord_does_not() {
        // a hole walking through each hand (the slower hand sets the pace: a full hand beside it would hide it); chord width
        // neutral (ARM_N 0), so only the shape change differs
        let k = Knobs { ARM_N: 0.0, ..knobs() };
        let repeat = mean_loss(&chart(0., 400, 0.123, |_| 0x7f), 0.12, &k);
        let hole = mean_loss(&chart(0., 400, 0.123, |i| 0x7f & !(1 << (i % 4)) & !(16 << (i % 3))), 0.12, &k);
        assert!(hole > repeat + 0.02, "moving hole {hole} vs repeat {repeat}");
    }

    #[test]
    fn a_two_shape_cycle_drains_less_than_a_walking_hole() {
        // the same share of each hand switching every row: two shapes in turn (the ET pack) against a hole walking (BURDEN [st_3])
        let k = Knobs { ARM_N: 0.0, SW_CYCLE: 0.2, ..knobs() };
        let cycle = mean_loss(&chart(0., 400, 0.123, |i| 0x7f & !(if i % 2 == 0 { 1 } else { 4 }) & !(if i % 2 == 0 { 16 } else { 64 })), 0.12, &k);
        let walk = mean_loss(&chart(0., 400, 0.123, |i| 0x7f & !(1 << (i % 3)) & !(16 << (i % 3))), 0.12, &k);
        assert!(walk > cycle + 0.01, "walk {walk} vs cycle {cycle}");
    }

    #[test]
    fn a_finger_back_out_of_a_mashed_chord_loses_where_one_out_of_a_changing_chord_does_not() {
        // 8 rows/s just under the arm's limit (τ .1 s): the full chord with every 4th row leaving column 1 out (a skip out of a
        // repeated chord) against holes alternating on columns 0 and 2 (B A B A: its returns are free). ARM_LOCK 0 = no loss from it.
        let k = Knobs { ARM_LOCK: 0.5, ARM_LOCK_L: 1.0, ..knobs() };
        let locked = mean_loss(&chart(0., 400, 0.125, |i| if i % 4 == 3 { 0x7f & !2 } else { 0x7f }), 0.1, &k);
        let changing = mean_loss(&chart(0., 400, 0.125, |i| 0x7f & !(1 << [0, 2][i % 2])), 0.1, &k);
        let off = mean_loss(&chart(0., 400, 0.125, |i| if i % 4 == 3 { 0x7f & !2 } else { 0x7f }), 0.1, &knobs());
        assert!(locked > changing + 0.005 && locked > off + 0.005, "locked {locked} changing {changing} off {off}");
    }

    #[test]
    fn a_break_clears_the_lag_and_a_short_burst_escapes_it() {
        let k = knobs();
        let a = Arm::of(chart(0., 13, 0.112, |_| 0x7f).into_iter().chain(chart(2.0, 13, 0.112, |_| 0x7f)), crate::demand::hand_masks(7, true), 7, &k);
        let out = a.play(0.12, 0.04, &k);
        assert!(out[12].0 > out[3].0 && out[3].1 < 0.05, "lag builds over the burst: {:?} {:?}", out[3], out[12]);
        assert!(out[14].0 < out[12].0 * 0.5, "the break clears it: {:?} after {:?}", out[14], out[12]);
    }

    #[test]
    fn a_burst_inside_the_reserve_stays_on_time() {
        // 8 rows over the limit fit an ARM_RES of 8 × the deficit; the run past it falls behind
        let k = Knobs { ARM_RES: 0.05, ARM_SD: 0.0, ARM_SD_SW: 0.0, ..knobs() };
        let a = Arm::of(chart(0., 30, 0.112, |_| 0x7f).into_iter(), crate::demand::hand_masks(7, true), 7, &k);
        let out = a.play(0.12, 0.04, &k);
        assert!(out[..7].iter().all(|x| x.0 == 0.0), "{:?}", &out[..7]);
        assert!(out[20].0 > 0.0, "{:?}", out[20]);
    }

    #[test]
    fn a_stream_never_lags() {
        let k = knobs();
        assert_eq!(mean_loss(&chart(0., 400, 0.05, |i| 1 << (i % 7)), 0.12, &k), 0.0);
    }

    #[test]
    fn a_long_run_tires_the_hand() {
        let k = knobs();
        let rows = chart(0., 600, 0.123, |_| 0x7f);
        let a = Arm::of(rows.iter().copied(), crate::demand::hand_masks(7, true), 7, &k);
        let out = a.play(0.12, 0.04, &k);
        assert!(out[550].1 > out[50].1, "late in the run {:?} vs early {:?}", out[550], out[50]);
    }
}
