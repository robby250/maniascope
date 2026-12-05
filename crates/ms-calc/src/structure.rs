//! Chart-only geometry descriptors (chart_structure.py), numpy semantics within 1e-9.
use crate::chart::Chart;
use crate::params::Knobs;
use crate::py;
use crate::val::{Dict, Val};
use sha2::{Digest, Sha256};

/// A stored analysis of another version is redone: 3 = rows carry the LN types in `sk` (2026-11-06).
pub const STRUCTURE_VERSION: i64 = 6; // 4: vibro_runs / vibro_rest (2026-11-11); 5: one vibro run rule (2026-11-13); 6: unhittable (2026-11-16)

/// numpy pairwise summation (np.add.reduce on a contiguous float64 array).
pub fn np_sum(a: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = a.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= BLOCK {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

pub fn np_std(a: &[f64]) -> f64 {
    let m = np_mean(a);
    let sq: Vec<f64> = a.iter().map(|x| (x - m) * (x - m)).collect();
    (np_sum(&sq) / a.len() as f64).sqrt()
}

/// np.percentile(a, q), method 'linear'.
pub fn np_percentile(a: &[f64], q: f64) -> f64 {
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = s.len();
    let virt = (n - 1) as f64 * (q / 100.0);
    let prev = virt.floor();
    let pi = (prev as usize).min(n - 1);
    let ni = (pi + 1).min(n - 1);
    let t = virt - prev;
    let (a0, b0) = (s[pi], s[ni]);
    let d = b0 - a0;
    if t >= 0.5 {
        b0 - d * (1.0 - t)
    } else {
        a0 + d * t
    }
}

/// The share of rows a hand can mash (families input `repeat`): rows inside a run of identical rows, a run of L counting
/// (L − 2) / (`run` − 2) of its rows, in full from `run` on (BURDEN [st_3] repeats 21 % of its rows in pairs and threes, 3 % in runs
/// of 8 or more; [fullplate] 75 % / 72 %: plan 2026-12-02, the user: "you can mash all the keys" on fullplate, not on st_3).
/// `run` 0 = every row equal to the one before, the share of pairs.
fn repeated_rows(masks: &[u32], run: f64) -> f64 {
    if run <= 0.0 {
        return masks.windows(2).filter(|w| w[0] == w[1]).count() as f64 / 1usize.max(masks.len() - 1) as f64;
    }
    let mut sum = 0.0;
    for r in masks.chunk_by(|a, b| a == b) {
        let len = r.len() as f64;
        sum += len * ((len - 2.0) / (run - 2.0).max(1e-9)).clamp(0.0, 1.0);
    }
    sum / masks.len().max(1) as f64
}

/// `family`: the chart's `family_of` when the layout holds it.
pub fn structure(chart: &Chart, rate: f64, rows: &[crate::demand::Row], family: Option<&str>, k: &Knobs) -> Dict {
    let mut d = Dict::new();
    d.set("version", STRUCTURE_VERSION);
    let n = chart.len();
    if n < 2 {
        d.set("nps", Val::None);
        return d;
    }
    let heads = &chart.t;
    let span = heads[n - 1] - heads[0];
    let max_end = chart.end.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let play_span = max_end - heads[0];
    if span <= 0.0 {
        d.set("nps", Val::None);
        return d;
    }
    let row_times: Vec<f64> = rows.iter().map(|r| heads[r.start]).collect(); // chart ms
    let masks: Vec<u32> = rows.iter().map(|r| r.mask).collect();
    let sizes: Vec<f64> = masks.iter().map(|m| m.count_ones() as f64).collect();
    let overlap: Vec<f64> = masks
        .windows(2)
        .map(|w| (w[0] & w[1]).count_ones() as f64 / w[0].count_ones().max(w[1].count_ones()) as f64)
        .collect();
    let repeated = repeated_rows(&masks, k.REPEAT_RUN);
    let runs = vibro_notes(chart, rate, k);
    let fast_count: usize = runs.iter().map(Vec::len).sum();
    let longest = runs.iter().map(|r| (heads[r[r.len() - 1]] - heads[r[0]]) / 1000.0 / rate).fold(0.0f64, f64::max);
    let family = family.map_or_else(|| family_of(chart), str::to_string);
    let idx: Vec<usize> = heads.iter().map(|&x| ((x - heads[0]) / 5000.0) as usize).collect();
    let nb = idx.iter().copied().max().unwrap() + 1;
    let mut bin_counts = vec![0.0f64; nb];
    for &i in &idx {
        bin_counts[i] += 1.0;
    }
    for b in &mut bin_counts {
        *b /= 5.0;
    }
    let mean = n as f64 / (span / 1000.0);
    let cycles = [1usize, 2, 4, 8]
        .iter()
        .map(|&lag| {
            let c = (lag..masks.len()).filter(|&i| masks[i] == masks[i - lag]).count();
            c as f64 / 1usize.max(masks.len().saturating_sub(lag)) as f64
        })
        .fold(None, |m: Option<f64>, x| Some(match m { Some(m) if m >= x => m, _ => x }))
        .unwrap_or(0.0);
    let flat = 0f64.max(1.0 - np_std(&bin_counts) / 1f64.max(mean) / 0.35);
    let size_mean = np_mean(&sizes);
    let wide = 1f64.min(0f64.max(size_mean - 1.5) / 1.5);
    let mut drill = 0f64.max((cycles - 0.65) / 0.35) * flat * wide;
    let ge_keys: Vec<f64> = sizes.iter().map(|&s| (s >= chart.keys as f64) as u8 as f64).collect();
    let all_keys = np_mean(&ge_keys);
    drill = drill.max(0f64.max((all_keys - 0.45) / 0.55) * flat);
    let ge3: Vec<f64> = sizes.iter().map(|&s| (s >= 3.0) as u8 as f64).collect();
    let active_v: Vec<f64> = bin_counts.iter().map(|&b| (b > 0.4 * mean) as u8 as f64).collect();
    let rhythm = if row_times.len() > 1 {
        let diff: Vec<f64> = row_times.windows(2).map(|w| w[1] - w[0]).collect();
        np_std(&diff) / 1f64.max(np_mean(&diff))
    } else {
        0.0
    };
    d.set("nps", mean * rate);
    d.set("head_span", span / 1000.0);
    d.set("play_span", play_span / 1000.0);
    d.set("family", family);
    d.set("chord", size_mean);
    d.set("wide", np_mean(&ge3));
    d.set("repeat", repeated);
    d.set("overlap", if overlap.is_empty() { 0.0 } else { np_mean(&overlap) });
    d.set("burst", np_percentile(&bin_counts, 95.0) / mean.max(1e-6));
    d.set("active", np_mean(&active_v));
    d.set("rhythm", rhythm);
    d.set("vibro_share", fast_count as f64 / n as f64);
    let v = vibro_runs(chart, rate, k);
    d.set("vibro_runs", v.share); d.set("vibro_rest", v.rest); d.set("vibro_speed", v.speed);
    let judged = n as f64 + (0..n).filter(|&i| chart.end[i] > chart.t[i]).count() as f64;
    d.set("unhittable", chart.stacked / (chart.stacked + judged)); // share of judgements stacked notes lose (Chart::stacked)
    d.set("vibro_longest", longest);
    d.set("vibro_focused", fast_count as f64 / n as f64 > 0.6 && repeated > 0.65 && longest > 3.0);
    d.set("periodicity", cycles);
    d.set("all_keys", all_keys);
    d.set("drill", 1f64.min(drill));
    d
}

pub const VIBRO_ONLY: f64 = 0.02; // with VIBRO_REST: 45/48 vibro dan courses, 0/56 REFORM, 0/172 LN, 0/232 other (2026-11-13 run rule)
pub const VIBRO_REST: f64 = 14.0; // notes/s outside any column run; 12–16 hold the same counts

/// A column run and how it reads.
#[derive(Clone)]
pub struct Run {
    pub notes: Vec<usize>,
    /// Vibro, else Longjacks
    pub vibro: bool,
}

thread_local! {
    // column_runs of the chart-rate being computed: structure, demand, flow and execution each read it (5–6 passes per
    // chart-rate, 7 % of analysis time). Only while a `RunScope` is open, so a freed chart's address can't hit.
    static RUNS: std::cell::RefCell<(u32, Option<(usize, usize, u64, [u64; 7], Vec<Run>)>)> = const { std::cell::RefCell::new((0, None)) };
}

/// Keeps `column_runs` results for the chart-rate being computed until dropped (compute_inner holds one).
pub struct RunScope;

impl RunScope {
    pub fn open() -> RunScope {
        RUNS.with(|r| r.borrow_mut().0 += 1);
        RunScope
    }
}

impl Drop for RunScope {
    fn drop(&mut self) {
        RUNS.with(|r| {
            let mut r = r.borrow_mut();
            r.0 -= 1;
            if r.0 == 0 {
                r.1 = None;
            }
        });
    }
}

/// The one column run (user 2026-11-13): a column re-struck under LJ_GAP s apart at `rate`, VIBRO_MIN hits or more; a
/// re-hit slower than VIBRO_GAP with a row without it struck between ends it (a stream or roll through the hand, or a trill
/// with the other hand: user 2026-11-14, NANO DEATH!!!!!'s 1-2 trill read Longjacks), faster the hand vibrates over its columns as one (the 4K vibro dans' 45 notes/s rolls). Chords on the hit rows never end
/// it. A run is Vibro when its median re-hit gap is under VIBRO_GAP × r^VIBRO_P, r = the share of its hits where the hand
/// strikes the same chord as at the hit before: simple repetition reads vibro down to VIBRO_GAP (≈158 BPM 1/4, user: "never
/// slower than like 160 bpm"), an anchor under changing chords reads Longjacks even at vibro speed ("the threshold should vary
/// based on how complicated the patterns are"). A hold re-struck that fast is mashed like a tap (Vibro Dansen's 42 ms holds).
/// Labelled runs (2026-11-13): vibro dans' run notes 62 % vibro, REFORM jack songs 12 %, 7K jack practice and DESTRUCTION
/// 3,2,1 [Absolute Zero] 0 %. Execution, demand, structure, flow and the dans all read it.
pub fn column_runs(chart: &Chart, rate: f64, k: &Knobs) -> Vec<Run> {
    let key = (chart.t.as_ptr() as usize, chart.len(), rate.to_bits(), [k.LJ_GAP.to_bits(), k.VIBRO_GAP.to_bits(), k.VIBRO_MIN as u64, k.VIBRO_P.to_bits(), k.VIBRO_LEN_REF.to_bits(), k.VIBRO_LEN_P.to_bits(), k.VIBRO_GAP_LONG.to_bits()]);
    let hit = RUNS.with(|r| r.borrow().1.as_ref().filter(|c| (c.0, c.1, c.2, c.3) == key).map(|c| c.4.clone()));
    if let Some(runs) = hit {
        return runs;
    }
    let runs = column_runs_of(chart, rate, k);
    RUNS.with(|r| {
        let mut r = r.borrow_mut();
        if r.0 > 0 {
            r.1 = Some((key.0, key.1, key.2, key.3, runs.clone()));
        }
    });
    runs
}

fn column_runs_of(chart: &Chart, rate: f64, k: &Knobs) -> Vec<Run> {
    let (gap, hand_gap) = (1000.0 * k.LJ_GAP * rate, 1000.0 * k.VIBRO_GAP * rate); // chart ms
    let keys = chart.keys;
    // each hand's columns as a mask, the per-column flags as bits: a row is a few mask operations (it looped keys × keys)
    let hm = crate::demand::hand_masks(keys, true);
    let mine = |c: usize| hm[(hm[1] >> c & 1) as usize];
    let mut open: Vec<Vec<usize>> = vec![Vec::new(); keys];
    let mut chord: Vec<Vec<u32>> = vec![Vec::new(); keys]; // the hand's chord at each hit of the open run
    let mut left = 0u32; // a row without this column was struck since this column's last hit
    // another finger of the hand played between two of this column's hits: not one finger's repetition, so never Longjacks;
    // a vibro run stays (a mashed roll, the hand vibrating over two columns; user 2026-11-15: REFORM Kappa Speed's 16–30 ms rows)
    let (mut between, mut alternated) = (0u32, 0u32);
    let mut out = Vec::new();
    let mut gaps: Vec<f64> = Vec::new();
    // a closed run leaves its buffers behind, empty: most "runs" are one note and never reach the list
    let mut close = |notes: &mut Vec<usize>, chords: &mut Vec<u32>, alternated: bool, out: &mut Vec<Run>| {
        if notes.len() >= k.VIBRO_MIN {
            gaps.clear();
            gaps.extend(notes.windows(2).map(|w| chart.t[w[1]] - chart.t[w[0]]));
            gaps.sort_by(f64::total_cmp);
            let r = chords.windows(2).filter(|w| w[0] == w[1]).count() as f64 / (chords.len() - 1) as f64;
            let vibro = gaps[gaps.len() / 2] < 1000.0 * rate * vibro_gap(notes.len() as f64, k) * r.powf(k.VIBRO_P);
            if vibro || !alternated {
                out.push(Run { vibro, notes: notes.clone() });
            }
        }
        notes.clear();
        chords.clear();
    };
    for &crate::demand::Row { mask: row, start: i, end: m, .. } in &crate::demand::rows(chart, rate) {
        for x in i..m {
            let c = chart.col[x] as usize;
            let bit = 1u32 << c;
            if open[c].last().is_some_and(|&a| (left & bit != 0 && chart.t[x] - chart.t[a] >= hand_gap) || chart.t[x] - chart.t[a] >= gap) {
                close(&mut open[c], &mut chord[c], alternated & bit != 0, &mut out);
                alternated &= !bit;
            }
            if !open[c].is_empty() {
                alternated |= between & bit;
            }
            open[c].push(x);
            chord[c].push(row & mine(c));
            left &= !bit;
            between &= !bit;
        }
        left |= !row;
        // a hit by another finger of the hand between two of this column's ends the run: repetition is one finger
        // (user 2026-11-15: REFORM Eta–Kappa speed and stamina maps read Longjacks first at 1.1–1.5×)
        for h in hm {
            if row & h != 0 {
                between |= h & !row;
            }
        }
    }
    for c in 0..keys {
        close(&mut open[c], &mut chord[c], alternated >> c & 1 == 1, &mut out);
    }
    out
}

/// The re-hit gap (s, played) under which a run of `len` hits is vibro: VIBRO_GAP at VIBRO_LEN_REF hits, × (len/ref)^VIBRO_LEN_P
/// up to VIBRO_GAP_LONG (150 BPM: long full-chord runs at 155–157 BPM are vibro, user 2026-11-14)
/// (user 2026-11-14: "for shorter runs the bpm needs to be higher …, for longer continuous jacks it needs to be lower"; their
/// vibro ~170–180 BPM, above ~165 generally vibro). Column runs and the same-chord gesture both read it.
pub fn vibro_gap(len: f64, k: &Knobs) -> f64 {
    (k.VIBRO_GAP * (len.max(1.0) / k.VIBRO_LEN_REF).powf(k.VIBRO_LEN_P)).min(k.VIBRO_GAP_LONG)
}

/// The notes of the chart's vibro runs (`column_runs`).
pub fn vibro_notes(chart: &Chart, rate: f64, k: &Knobs) -> Vec<Vec<usize>> {
    column_runs(chart, rate, k).into_iter().filter(|r| r.vibro).map(|r| r.notes).collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Vibro {
    pub share: f64,
    pub speed: f64,
    pub rest: f64,
    pub rating: f64, // the chart's vibro skill rating: 0 from `vibro_runs`, set by whoever places it on the vibro dans
}

/// Share of notes in vibro runs (`column_runs`), their median hits per second, and the other notes per second of chart.
/// Rolls count too: their columns repeat just as fast.
pub fn vibro_runs(chart: &Chart, rate: f64, k: &Knobs) -> Vibro {
    let all = column_runs(chart, rate, k);
    let jacks: usize = all.iter().map(|r| r.notes.len()).sum(); // Longjacks runs aren't the rest a rice dan would read either
    let runs: Vec<Vec<usize>> = all.into_iter().filter(|r| r.vibro).map(|r| r.notes).collect();
    let inrun: usize = runs.iter().map(Vec::len).sum();
    let mut gaps: Vec<f64> = runs.iter().flat_map(|r| r.windows(2).map(|w| (chart.t[w[1]] - chart.t[w[0]]) / rate)).collect();
    gaps.sort_by(f64::total_cmp);
    let n = chart.len();
    let span = if n == 0 { 0. } else { (chart.t[n - 1] - chart.t[0]) / rate / 1000. };
    Vibro { share: inrun as f64 / n.max(1) as f64, speed: if gaps.is_empty() { 0. } else { 1000. / gaps[gaps.len() / 2] },
            rest: if span != 0. { (n - jacks) as f64 / span } else { 0. }, rating: 0. }
}

/// Mostly vibro runs with little else: the rice/LN dan would name the wrong skill.
pub fn vibro_only(v: &Vibro) -> bool {
    v.share >= VIBRO_ONLY && v.rest < VIBRO_REST
}

/// The chart's pattern family: layout plus coarse normalized phrase timing (variety only, never accuracy merging). No rate
/// enters it: `Layout` makes it once per chart.
pub fn family_of(chart: &Chart) -> String {
    let (n, heads) = (chart.len(), &chart.t);
    let span = heads[n - 1] - heads[0];
    let num = 64usize.min(n);
    let step = (n - 1) as f64 / (num - 1) as f64;
    let mut sample: Vec<usize> = (0..num).map(|i| (i as f64 * step + 0.0) as usize).collect();
    *sample.last_mut().unwrap() = n - 1;
    let mut h = Sha256::new();
    h.update([chart.keys as u8]);
    h.update(&chart.col);
    h.update(chart.t.iter().zip(&chart.end).map(|(t, e)| (e > t) as u8).collect::<Vec<u8>>());
    for &i in &sample {
        let v = py::round((heads[i] - heads[0]) / span * 200.0) as i16;
        h.update(v.to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>()[..24].to_string()
}

#[cfg(test)]
mod tests {
    use super::repeated_rows;

    #[test]
    fn repeats_count_by_their_run_length() {
        // pairs inside a changing pattern (st_3-like) against one chord held for a section (fullplate-like)
        let pairs: Vec<u32> = (0..40).map(|i| [0b111_0111, 0b110_1111, 0b101_1111][(i / 2) % 3]).collect();
        let held: Vec<u32> = (0..40).map(|i| if i < 32 { 0x7f } else { 1 << (i % 7) }).collect();
        assert!((repeated_rows(&pairs, 0.0) - 20.0 / 39.0).abs() < 1e-12); // 0: the share of adjacent pairs, as before
        assert_eq!(repeated_rows(&pairs, 8.0), 0.0);
        assert!((repeated_rows(&held, 8.0) - 32.0 / 40.0).abs() < 1e-12);
        assert!(repeated_rows(&held, 8.0) > repeated_rows(&pairs, 8.0) + 0.5);
    }
}
