//! Per-action effort → per-bin demand (skill_calc._demand_geometry/_demand and their row evidence).
use crate::chart::Chart;
use crate::kern::{inner, off_grid, smooth, v, v_run};
use crate::params::Knobs;
use crate::py;

/// Demand parts: one row of the [P::N × nbins] matrix each (order = skill_calc's all_keys).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum P {
    stream, jumpstream, handstream, jumptrill, splittrill, jackspeed, chordjack, ln, sv, delay,
    chordstream, jack, technical, bracket, dump, odd, rodd, pins, psw, oht, anc, rows, sv_raw,
    ln_rel, mj, sus, lj, shield, inv, hyb, vib, sv_fast, sv_slow, sv_accel, sv_stutter, sv_brake,
    cover, stag, lnend, used, ln_same, altj,
}
pub const NP: usize = 42;
pub const P_NAMES: [&str; NP] = [
    "stream", "jumpstream", "handstream", "jumptrill", "splittrill", "jackspeed", "chordjack", "ln", "sv", "delay",
    "chordstream", "jack", "technical", "bracket", "dump", "odd", "rodd", "pins", "psw", "oht", "anc", "rows",
    "sv_raw", "ln_rel", "mj", "sus", "lj", "shield", "inv", "hyb", "vib", "sv_fast", "sv_slow", "sv_accel",
    "sv_stutter", "sv_brake", "cover", "stag", "lnend", "used", "ln_same", "altj",
];
/// Every part in declaration order (P_NAMES' order).
pub const ALL_P: [P; NP] = {
    use P::*;
    [
        stream, jumpstream, handstream, jumptrill, splittrill, jackspeed, chordjack, ln, sv, delay,
        chordstream, jack, technical, bracket, dump, odd, rodd, pins, psw, oht, anc, rows, sv_raw,
        ln_rel, mj, sus, lj, shield, inv, hyb, vib, sv_fast, sv_slow, sv_accel, sv_stutter, sv_brake,
        cover, stag, lnend, used, ln_same, altj,
    ]
};
pub const PARTS_4K: [P; 9] = [P::stream, P::jumpstream, P::handstream, P::jumptrill, P::splittrill, P::jackspeed, P::chordjack, P::ln, P::sv];
pub const PARTS_5K: [P; 8] = [P::delay, P::stream, P::chordstream, P::jumptrill, P::jack, P::chordjack, P::ln, P::sv];
pub const SV_KINDS: [P; 5] = [P::sv_fast, P::sv_slow, P::sv_accel, P::sv_stutter, P::sv_brake];
const TAIL: [P; 31] = [
    P::technical, P::bracket, P::dump, P::odd, P::rodd, P::pins, P::psw, P::oht, P::anc, P::rows, P::sv_raw, P::ln_rel, P::mj, P::sus, P::lj, P::shield, P::inv, P::hyb,
    P::vib, P::sv_fast, P::sv_slow, P::sv_accel, P::sv_stutter, P::sv_brake, P::cover, P::stag, P::lnend, P::used, P::ln_same, P::altj,
    // padding never read (TAIL_LEN)
    P::stream,
];
const TAIL_LEN: usize = 30;

/// Output order of the parts dict for a keymode.
pub fn part_keys(wide: bool) -> Vec<P> {
    let mut out: Vec<P> = if wide { PARTS_5K.to_vec() } else { PARTS_4K.to_vec() };
    out.extend_from_slice(&TAIL[..TAIL_LEN]);
    out
}

/// A closed burst of same-column re-hits: short ones are minijacks at each re-hit's speed weight, longer ones sustained jacks.
fn add_burst(comp: &mut [f64], nbins: usize, burst: &[(usize, f64)], max: usize) {
    for &(b, w) in burst {
        if burst.len() <= max { comp[(P::mj as usize) * nbins + b] += w } else { comp[(P::sus as usize) * nbins + b] += 1.0 }
    }
}

/// Share of the same-hand hold load the press rating keeps (`P::ln_same`, compute's `press_overall`). The user (2026-11-22): a
/// chart with holds reads "very slightly harder than hold-off on average, because some parts of the LN are physical".
/// On the 181 dan charts with ≥ 20 % holds against the Hold Off chart's own rating (2026-11-22, per-hand removal, no LN
/// skill in the row): mean +0.9 % at 0 (45 % of the charts under Hold Off), +2.1 % at 0.07 (29 %; 4K +0.8 %, 7K +3.4 %),
/// +2.6 % at 0.1, +4.2 % at 0.2; about +2 % was asked.
pub const PRESS_SAME: f64 = 0.07; // `ln_same`'s unit; the share the press rating keeps is `press_kept`

/// The share of the physical hold load (pressing while the same hand holds, `P::ln_same`) the press rating keeps, by keymode;
/// the rest of the hold demand (releases, inverse, LN timing) stays out. User 2026-12-06: "keeping the LN hold while tapping
/// other notes part of the diff and excluding release and the rest is a good approach", a part of it, rising with keys.
/// `calib hold_share` (players whose LN is stronger than their regular level, same-difficulty charts) put it at 0.65 + 0.10 ×
/// (keys − 4): with it the LN Stellium course read Reg Stellium++, over the user's ceiling (calib/dan_reading_targets.tsv,
/// Reg Zenith+). 7K's 0.31 is the share that puts that course's songs' median at the ceiling (`calib dan_table` over scales
/// of the line: 0.45 Stellium−, 0.31 Zenith+ at 13.50, pass marks counted, `dans::regular`); the keymode slope keeps the
/// fit's 4K/7K ratio: 4K 0.21, 10K 0.41.
pub fn press_kept(keys: usize) -> f64 {
    (PRESS_KEPT.0 + PRESS_KEPT.1 * (keys as f64 - 4.)).clamp(0., 1.)
}
pub const PRESS_KEPT: (f64, f64) = (0.214, 0.032);

#[inline]
pub fn non_demand(p: P) -> bool {
    matches!(p, P::odd | P::rodd | P::pins | P::psw | P::oht | P::anc | P::rows | P::sv_raw | P::mj | P::sus | P::lj | P::shield | P::inv | P::hyb | P::vib | P::cover | P::stag | P::lnend | P::used | P::ln_same | P::altj)
}

/// Part series, keyed like the Python dict (`keys` = its order).
#[derive(Clone, Debug)]
pub struct Parts {
    pub nbins: usize,
    pub data: Vec<f64>,
    pub keys: Vec<P>,
}
impl Parts {
    #[inline]
    pub fn get(&self, p: P) -> &[f64] {
        let o = p as usize * self.nbins;
        &self.data[o..o + self.nbins]
    }
    #[inline]
    pub fn get_mut(&mut self, p: P) -> &mut [f64] {
        let o = p as usize * self.nbins;
        &mut self.data[o..o + self.nbins]
    }
    pub fn has(&self, p: P) -> bool {
        self.keys.contains(&p)
    }
}

/// One `_demand` run: (parts, totals, fine per side).
#[derive(Clone, Debug)]
pub struct Run {
    pub parts: Parts,
    pub totals: Vec<f64>,
    pub fine: [Vec<f64>; 3],
    /// The switch strain's lift of the chart's demand: Σ press·mix ÷ Σ demand. Applied after the families fit (`mix_factor` = 1 + this,
    /// model::final_from_base): the public scores hold no chart in the regime (gate hm10: mix share q995 .015, BURDEN [st_3] .54), so a
    /// fit that saw the lift took it back through the mash inputs st_3 shares with full-chord mash charts.
    pub mix: f64,
    /// The share of the bracket credit from hands going back to their shape of the row before last (A→B→A): 1 without other
    /// credit (BRACKET_MOVE 0, every keymode up to 7K). The Bracket label reads it (`skills::Evidence`): the credit of a shape
    /// change that doesn't return is difficulty, not the pattern (user 2026-12-22: Fortuna [Another (7K to 10K)], 7.5 % returns,
    /// read Bracket on 10K where every move got full credit; its 7K source leads Chordjack).
    pub bracket_back: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub t: f64,
    pub mask: u32,
    pub start: usize,
    pub end: usize,
}
impl Row {
    #[inline]
    pub fn size(&self) -> u32 {
        self.mask.count_ones()
    }
}

/// Hand-independent rows and repeat evidence for one chart/rate calculation.
pub struct Geometry {
    pub times: Vec<f64>,
    pub ends: Vec<f64>,
    pub columns: Vec<u8>,
    pub vib: Vec<bool>,
    /// in a Longjacks run (`structure::column_runs`)
    pub lj: Vec<bool>,
    pub rows: Vec<Row>,
    pub roll: Vec<bool>,
}

/// The chart's rows at `rate`: notes within 3 ms of real time of the row's first note. The one row rule of every analysis.
pub fn rows(chart: &Chart, rate: f64) -> Vec<Row> {
    let (n, limit, inv) = (chart.len(), 3.0 * rate, 0.001 / rate);
    let mut rows = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        let mut m = i + 1;
        while m < n && chart.t[m] - chart.t[i] <= limit {
            m += 1;
        }
        let mask = chart.col[i..m].iter().fold(0u32, |a, &c| a | 1 << c);
        rows.push(Row { t: chart.t[i] * inv, mask, start: i, end: m });
        i = m;
    }
    rows
}

/// `rows` = `rows(chart, rate)`, built once per pass by the caller.
pub fn geometry(chart: &Chart, rate: f64, rows: &[Row], k: &Knobs) -> Geometry {
    let inv = 0.001 / rate;
    let n = chart.len();
    let times: Vec<f64> = chart.t.iter().map(|&t| t * inv).collect();
    let ends: Vec<f64> = chart.end.iter().map(|&e| e * inv).collect();
    let columns = chart.col.clone();
    let mut vib = vec![false; n];
    let mut lj = vec![false; n];
    for r in crate::structure::column_runs(chart, rate, k) {
        r.notes.iter().for_each(|&i| if r.vibro { vib[i] = true } else { lj[i] = true });
    }
    let rows = rows.to_vec();
    let nr = rows.len();
    let mut roll = vec![false; nr];
    let mut run: Vec<usize> = Vec::new();
    let mut run_step: Option<i64> = None;
    let keys = chart.keys as i64;
    for r in 0..=nr {
        let cs = if r < nr { rows[r].mask } else { 0 };
        let single = cs.count_ones() == 1;
        let step = if single && !run.is_empty() && rows[r - 1].mask.count_ones() == 1 {
            Some((cs.trailing_zeros() as i64 - rows[r - 1].mask.trailing_zeros() as i64).rem_euclid(keys))
        } else {
            None
        };
        if let Some(s) = step {
            if (s == 1 || s == keys - 1) && (run.len() < 2 || Some(s) == run_step) {
                run.push(r);
                run_step = step;
                continue;
            }
        }
        if run.len() >= k.ROLL_MIN {
            for &x in &run {
                roll[x] = true;
            }
        }
        run.clear();
        if single {
            run.push(r);
        }
        run_step = None;
    }
    Geometry { times, ends, columns, vib, lj, rows, roll }
}

/// Row families for Pattern Tech switches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trill {
    None,
    Jumptrill,
    Splittrill,
}

/// Pattern Tech evidence per row (inserted repeats, chained switches).
/// Each row's trill family under a hand split: four rows of chords (≥ 2 notes) within 3 × TRILL_GAP whose hands alternate one
/// against the other (Jumptrill), or, under 5K, two disjoint chords of both hands alternating (Split Trill). Demand and the
/// tech profile read the same.
pub fn trills(rows: &[Row], keys: usize, centre_left: bool, k: &Knobs) -> Vec<Trill> {
    let [lo, hi] = hand_masks(keys, centre_left);
    let hands = |m: u32| ((m & lo != 0) as u8) | ((m & hi != 0) as u8) << 1;
    let nr = rows.len();
    let mut trill = vec![Trill::None; nr];
    for r in 3..nr {
        let (a, bb, cc, dd) = (rows[r - 3].mask, rows[r - 2].mask, rows[r - 1].mask, rows[r].mask);
        if a.count_ones().min(bb.count_ones()).min(cc.count_ones()).min(dd.count_ones()) >= 2 && rows[r].t - rows[r - 3].t < 3.0 * k.TRILL_GAP {
            let (ha, hb, hc, hd) = (hands(a), hands(bb), hands(cc), hands(dd));
            let kind = if ha.count_ones() == 1 && hb.count_ones() == 1 && ha != hb && ha == hc && hb == hd {
                Trill::Jumptrill
            } else if keys < 5 && cc == a && dd == bb && a & bb == 0 && ha.count_ones() == 2 && hb.count_ones() == 2 {
                Trill::Splittrill
            } else {
                Trill::None
            };
            if kind != Trill::None {
                for x in &mut trill[r - 3..=r] {
                    *x = kind;
                }
            }
        }
    }
    trill
}

pub fn pattern_evidence(rows: &[Row], trill: &[Trill], k: &Knobs) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len();
    let rep: Vec<bool> =
        (0..n).map(|r| r > 0 && rows[r].mask & rows[r - 1].mask != 0 && rows[r].t - rows[r - 1].t < 0.25).collect();
    let mut ins = vec![0.0; n];
    let mut sws = vec![0.0; n];
    let mut last: Option<f64> = None;
    for r in 0..n {
        let t = rows[r].t;
        let g = if r > 0 { t - rows[r - 1].t } else { 1.0 };
        if rep[r] && r >= 3 && !(rep[r - 1] || rep[r - 2] || r + 1 < n && rep[r + 1]) {
            ins[r] = smooth(1.0 / g, 6.0, 12.0) * smooth(1.0 / (rows[r - 1].t - rows[r - 2].t), 6.0, 12.0);
        }
        if r >= 3
            && r + 2 < n
            && trill[r] != trill[r - 1]
            && trill[r - 1] == trill[r - 2]
            && trill[r - 2] == trill[r - 3]
            && trill[r] == trill[r + 1]
            && trill[r + 1] == trill[r + 2]
        {
            let sw = smooth(1.0 / g, 5.0, 10.0);
            if let Some(l) = last {
                if t - l < k.PT_CHAIN {
                    sws[r] = sw;
                }
            }
            if sw > 0.3 {
                last = Some(t);
            }
        }
    }
    (ins, sws)
}

/// 1H Trill runs with the other hand playing in between: the hand's own rows alternate two single columns at a steady
/// gap ≤ 0.2 s, and the other hand plays on at most 3 of the run's rows (its own or between) and chords at most one trill row (more is a chord pattern or bracket) and never alternates two columns itself (that is
/// a split trill or bracket). hand_patterns only finds trills where the other hand is silent: the user's 2,201 7K charts
/// never rated 1H Trill above .28 (2026-11-10, "0 1h trill plays").
/// What 1H Trill and Anchor read of a hand split that no rate changes: the candidate rows by their masks alone.
pub struct HandTopo {
    /// last row of each four-row single-note trill window of one hand (the rest of the row nearly that hand only)
    trill: Vec<usize>,
    /// four rows of one hand trilling single notes while the other hand stays out of a pattern (`mixed_trills`)
    mixed: Vec<[usize; 4]>,
    /// each column's rows
    occs: Vec<Vec<usize>>,
}

pub fn hand_topo(rows: &[Row], hand_mask: [u32; 2], keys: usize) -> HandTopo {
    let n = rows.len();
    let mut trill = Vec::new();
    for hm in hand_mask {
        for r in 3..n {
            let (a, b) = (rows[r - 3].mask & hm, rows[r - 2].mask & hm);
            if a != 0
                && b != 0
                && a & (a - 1) == 0
                && b & (b - 1) == 0
                && a == rows[r - 1].mask & hm
                && b == rows[r].mask & hm
                && a != b
                && ((rows[r - 3].mask != a) as u32
                    + (rows[r - 2].mask != b) as u32
                    + (rows[r - 1].mask != a) as u32
                    + (rows[r].mask != b) as u32)
                    <= 1
            {
                trill.push(r);
            }
        }
    }
    let mut mixed = Vec::new();
    let mut between: Vec<u32> = Vec::new();
    for (h, &hm) in hand_mask.iter().enumerate() {
        let other = hand_mask[1 - h];
        let mine: Vec<usize> = (0..n).filter(|&r| rows[r].mask & hm != 0).collect();
        for w in mine.windows(4) {
            let m = [0, 1, 2, 3].map(|x| rows[w[x]].mask & hm);
            if m.iter().any(|x| x & (x - 1) != 0) || m[0] == m[1] || m[0] != m[2] || m[1] != m[3] {
                continue;
            }
            between.clear();
            between.extend((w[0]..=w[3]).map(|r| rows[r].mask & other).filter(|&x| x != 0));
            let alternating = between.len() >= 3 && between.windows(3).all(|t| t[0] == t[2] && t[0] != t[1] && t[0] & (t[0] - 1) == 0);
            // Chords on two of the four trill rows are a chord pattern (4K "[13]2[14]2" chordjack), not one hand trilling.
            let chords = w.iter().filter(|&&r| rows[r].mask & other != 0).count();
            if between.len() <= 3 && !alternating && chords <= 1 {
                mixed.push([w[0], w[1], w[2], w[3]]);
            }
        }
    }
    // every column's rows in one walk over the rows (it walked them once per column)
    let mut occs: Vec<Vec<usize>> = vec![Vec::new(); keys];
    for (r, row) in rows.iter().enumerate() {
        let mut m = row.mask;
        while m != 0 {
            if let Some(o) = occs.get_mut(m.trailing_zeros() as usize) {
                o.push(r);
            }
            m &= m - 1;
        }
    }
    HandTopo { trill, mixed, occs }
}

/// Row membership of 1H Trill and Anchor at the rows' rate; `mixed`: one hand's trill beside the other's notes counts.
fn hand_patterns(rows: &[Row], topo: &HandTopo, keys: usize, mixed: bool) -> (Vec<bool>, Vec<bool>) {
    let n = rows.len();
    let mut oht = vec![false; n];
    let mut anc = vec![false; n];
    for &r in &topo.trill {
        let g = [rows[r - 1].t - rows[r - 2].t, rows[r].t - rows[r - 1].t, 0.0];
        let g0 = rows[r - 2].t - rows[r - 3].t;
        let gaps = [g0, g[0], g[1]];
        let mx = gaps.iter().cloned().fold(f64::MIN, f64::max);
        let mn = gaps.iter().cloned().fold(f64::MAX, f64::min);
        if mx <= 0.2 && mx <= 1.6 * mn {
            for x in &mut oht[r - 3..=r] {
                *x = true;
            }
        }
    }
    if mixed {
        for w in &topo.mixed {
            let gaps = [0, 1, 2].map(|x| rows[w[x + 1]].t - rows[w[x]].t);
            let (mx, mn) = gaps.iter().fold((f64::MIN, f64::MAX), |a, &g| (a.0.max(g), a.1.min(g)));
            if !(mx > 0.2 || mx > 1.6 * mn) {
                w.iter().for_each(|&r| oht[r] = true);
            }
        }
    }
    let mut others = vec![0usize; keys];
    for c in 0..keys {
        let bit = 1u32 << c;
        let occ = &topo.occs[c];
        let mut run: Vec<usize> = occ.first().copied().into_iter().collect();
        for (x, &a) in occ.iter().enumerate() {
            let z = occ.get(x + 1).copied();
            if let Some(z) = z {
                if (2..=4).contains(&(z - a)) && rows[z].t - rows[a].t < 0.5 {
                    run.push(z);
                    continue;
                }
            }
            if run.len() >= 5 && run.len() * 3 > run[run.len() - 1] - run[0] {
                others.iter_mut().for_each(|o| *o = 0);
                for r in run[0]..=run[run.len() - 1] {
                    let m = rows[r].mask & !bit;
                    for x in 0..keys {
                        if m >> x & 1 == 1 {
                            others[x] += 1;
                        }
                    }
                }
                let distinct = others.iter().filter(|&&o| o > 0).count();
                let mx = others.iter().copied().max().unwrap_or(0);
                if distinct >= 3 && mx as f64 <= 0.6 * run.len() as f64 {
                    for x in &mut anc[run[0]..=run[run.len() - 1]] {
                        *x = true;
                    }
                }
            }
            run.clear();
            run.extend(z);
        }
    }
    (oht, anc)
}

/// The one hand split: each hand's columns as a mask. An odd keymode's middle key goes with the left hand or with the right
/// one, both read and averaged (`splits`; user 2026-11-03: "a thumb is a finger … do 3").
pub fn hand_masks(keys: usize, centre_left: bool) -> [u32; 2] {
    let left = keys / 2 + (centre_left && keys % 2 == 1) as usize;
    let lo = ((1u64 << left) - 1) as u32;
    [lo, ((1u64 << keys) - 1) as u32 & !lo]
}

/// The splits a keymode reads: the middle key with the left hand, then with the right; one split on an even keymode.
pub fn splits(keys: usize) -> &'static [bool] {
    if keys % 2 == 1 { &[true, false] } else { &[true] }
}

/// Each column's hand (0 left, 1 right) under a split.
pub fn hand_of(keys: usize, centre_left: bool) -> Vec<u8> {
    let m = hand_masks(keys, centre_left);
    (0..keys).map(|c| (m[1] >> c & 1) as u8).collect()
}

/// Extra outputs of a run on an SV chart: the same physical work without the reading part.
pub struct Plain {
    pub run: Run,
}

/// A row's work that no hand split changes: its gap, share, bins, cross-hand and technical effort, SV reading and rhythm
/// evidence. An odd keymode's two splits read one copy (each made its own).
pub struct BaseRow {
    gap: f64,
    prev_gap: f64,
    share: f64,
    b: usize,
    fb: usize,
    cross: f64,
    tech: f64,
    read: f64,
    top: usize,
    odd_v: f64,
    rodd: f64,
}

/// The hand-independent part of a `demand` run: every row's `BaseRow` and each bin's pattern information.
pub struct Base {
    rows: Vec<BaseRow>,
    info: Vec<f64>,
    /// Per bin, its rows' mean surprise (bits ÷ keys); empty while SURP_W is off.
    surp: Vec<f64>,
}

/// `bits`: the rows' pattern-information bits when the layout holds them (`Layout::info_bits`, rows = the chart's atoms).
/// A hole move (one finger in, one out of the hand's shape): the hole's step in columns, signed; 0 for any other change.
pub fn hole_step(prev: u32, m: u32) -> i32 {
    if (m & !prev).count_ones() == 1 && (prev & !m).count_ones() == 1 {
        (prev & !m).trailing_zeros() as i32 - (m & !prev).trailing_zeros() as i32
    } else {
        0
    }
}

/// × SW_WALK on a hole move to the next column on in the same direction as the hand's last one (user 2026-12-02: "that 1 missing
/// note changes every chord and goes descending … or ascending"; own 7K plays: error rises with the walking share of hole moves,
/// −.011 at none, +.046 at .10–.15 over 27 charts, BURDEN [st_3] .26 at +.33). `dir` carries the last step over repeated rows.
pub fn hole_walk(dir: &mut i32, prev: u32, m: u32, k: &Knobs) -> f64 {
    let d = hole_step(prev, m);
    let walk = d.abs() == 1 && d == *dir;
    *dir = d;
    if walk { k.SW_WALK } else { 1.0 }
}

/// Share of a chart's hole moves inside fast hand jacks (re-strike within 1/6.5 s) that walk on (`hole_walk`): the families fit's
/// `hole_walk` input (flow::TAIL) and `calib lossmap --lens switches`' column of the same name.
pub fn hole_walk_share(rows: &[Row], hand_mask: [u32; 2]) -> f64 {
    let (mut moves, mut walks) = (0u32, 0u32);
    for h in 0..2 {
        let (mut last, mut prev, mut dir) = (f64::NEG_INFINITY, 0u32, 0i32);
        for r in rows {
            let m = r.mask & hand_mask[h];
            if m == 0 {
                continue;
            }
            if r.t - last <= 1.0 / 6.5 && m & prev != 0 {
                if m != prev {
                    let d = hole_step(prev, m);
                    if d != 0 {
                        moves += 1;
                        walks += u32::from(d.abs() == 1 && d == dir);
                    }
                    dir = d;
                }
            } else {
                dir = 0;
            }
            (last, prev) = (r.t, m);
        }
    }
    if moves == 0 { 0.0 } else { f64::from(walks) / f64::from(moves) }
}

pub fn base(chart: &Chart, g: &Geometry, strain: Option<&[f64]>, bits: Option<&[f64]>, k: &Knobs) -> Base {
    let keys = chart.keys;
    let row_share: Vec<f64> = (0..=keys).map(|c| (c as f64).powf(-k.ROW_SHARE)).collect();
    let n = g.times.len();
    let (times, roll) = (&g.times, &g.roll);
    let t0 = times[0];
    let max_end = g.ends.iter().cloned().fold(f64::MIN, f64::max);
    let (bin, phases) = (k.BIN, k.PHASES);
    let nbins = ((max_end - t0) / bin) as usize + 1;
    let nfine = nbins * phases;
    let zero = vec![0.0; if strain.is_none() { n } else { 0 }];
    let reading: &[f64] = strain.unwrap_or(&zero);
    let w_cross = if keys >= 5 { k.W_CROSS_WIDE } else { k.W_CROSS };
    let flam = k.FLAM;
    let mut prev_row_t = 0.0f64;
    let mut prev_gap = 0.0f64;
    let mut pp_gap = 0.0f64;
    let mut grid = 0.0f64;
    let mut ev_t = 0.0f64;
    let mut ev_gap = 0.0f64;
    let mut ev_grid = 0.0f64;
    let mut ev_seen = false;
    let mut after_roll = false;
    let mut rows = Vec::with_capacity(g.rows.len());
    for (ri, row) in g.rows.iter().enumerate() {
        let (i, j) = (row.start, row.end);
        let t = times[i];
        let size = j - i;
        let gap = if ri > 0 { t - prev_row_t } else { 0.0 };
        let share = row_share.get(size).copied().unwrap_or_else(|| (size as f64).powf(-k.ROW_SHARE))
            * if k.ROW_FAST != 0.0 && size > 1 && ri > 0 { (size as f64).powf(-k.ROW_FAST * (1.0 - smooth(gap, k.ROW_FAST_LO, k.ROW_FAST_HI))) } else { 1.0 };
        let b = ((t - t0) / bin) as usize;
        let fb = (nfine - 1).min(((t - t0) * phases as f64 / bin) as usize);
        let cross = if gap != 0.0 { w_cross * v(gap, flam, 2.0) } else { 0.0 };
        // gap / prev_gap's octaves: read up to four times a row (irregularity, grid, roll), one log2
        let octaves = std::cell::Cell::new(f64::NAN);
        let ratio = || {
            if octaves.get().is_nan() {
                octaves.set((gap / prev_gap).log2().abs());
            }
            octaves.get()
        };
        let mut rodd = 0.0;
        let mut tech = 0.0;
        if gap != 0.0 && gap < 0.5 {
            let irr = if gap < 0.04 {
                1.0
            } else if prev_gap != 0.0 && prev_gap < 0.5 {
                let x = ratio();
                let frac = (x - py::round(x)).abs();
                if x < 0.08 {
                    0.0
                } else {
                    1f64.min(2.2 * 0f64.max(frac - 0.06) + 0.25 * x.min(1.0))
                }
            } else {
                0.0
            };
            tech = k.W_TECH * v(gap, flam, 2.0) * irr;
        }
        let mut read = 0.0;
        let mut top = i;
        for ni in i..j {
            if reading[ni] > reading[top] {
                top = ni;
            }
        }
        if gap != 0.0 {
            let speed = 6.0 * v(gap, flam, 2.0);
            // reading cost × speed^SV_SPEED, pivot 10 rows/s (rate pairs, plan 2026-11-20 C2: slowjam 2897720 −.60 at 0.75×, +1.04 at 1.5×)
            // × (keys/7)^SV_X: one weight read 4K SV charts too hard and 7K too easy (plan 2026-11-26 Stage 6, same players)
            read = k.W_SV * (chart.keys as f64 / 7.0).powf(k.SV_X) * reading[top] * if k.SV_SPEED == 0.5 { speed.sqrt() } else { speed.sqrt() * (speed / 60.0).powf(k.SV_SPEED - 0.5) };
        }
        let mut odd_v = 0.0;
        if gap != 0.0 && gap < 0.04 {
            let nxt = if j < n { times[j] - t } else { 1.0 };
            odd_v = if !(prev_gap != 0.0 && prev_gap < 0.06 || nxt < 0.06) { 1.0 } else { 0.0 };
        } else if gap != 0.0
            && (0.06..0.5).contains(&gap)
            && (grid != 0.0 || (prev_gap != 0.0 && (0.06..0.5).contains(&prev_gap) && !(pp_gap != 0.0 && pp_gap < 0.06)))
            && !(prev_gap != 0.0 && prev_gap < 0.06 && pp_gap != 0.0 && pp_gap < 0.06)
        {
            let x = if grid != 0.0 { (gap / grid).log2().abs() } else { ratio() };
            odd_v = 1f64.min(2.2 * 0f64.max((x - py::round(x)).abs() - 0.06));
        }
        if gap != 0.0 && (0.06..0.5).contains(&gap) && prev_gap != 0.0 && ratio() < 0.06 {
            grid = gap;
        }
        let nxt = if j < n { times[j] - t } else { 0.0 };
        let rolling = roll[ri]
            && gap != 0.0
            && (prev_gap != 0.0 && ratio() < 0.06 || (nxt != 0.0 && (gap / nxt).log2().abs() < 0.06));
        if ri == 0 || gap >= k.R_EVENT {
            let eg = if ev_seen { t - ev_t } else { 0.0 };
            let judged = !(rolling || after_roll);
            let evref = if ev_grid != 0.0 { ev_grid } else { ev_gap };
            if judged && eg != 0.0 && eg < 0.5 && (ev_grid != 0.0 || (ev_gap != 0.0 && ev_gap < 0.5)) {
                rodd = (if gap != 0.0 && gap < 0.04 { odd_v } else { 0.0 }).max(off_grid(eg, evref, ev_grid != 0.0));
            } else if judged && gap != 0.0 && gap < 0.04 {
                rodd = odd_v;
            }
            if rolling {
            } else if eg != 0.0 && eg < 0.5 && ev_gap != 0.0 && (eg / ev_gap).log2().abs() < 0.06 {
                ev_grid = eg;
            } else if eg == 0.0 || eg >= 0.5 {
                ev_grid = 0.0;
            }
            ev_t = t;
            ev_gap = eg;
            after_roll = rolling;
            ev_seen = true;
        } else {
            rodd = odd_v;
        }
        rows.push(BaseRow { gap, prev_gap, share, b, fb, cross, tech, read, top, odd_v, rodd });
        pp_gap = prev_gap;
        prev_gap = gap;
        prev_row_t = t;
    }
    // Pattern information (replay study 2026-11-17: Sea of Stars' gap to Onus/Blossom follows the surprise bits per second of its
    // chord sequence at high density): each row's −log2 under an order-1 chain over the last 128 rows (notefeat's), per keymode bit
    // (÷ keys), summed per bin; the bin's total × e^(PATTERN_INFO · max(0, that − PATTERN_INFO_B)).
    let at = |r: &Row| (nbins - 1).min(((r.t - t0) / bin) as usize);
    // each row's surprise, bits ÷ keys, under an order-1 chain over the last `mem` rows (the layout's when it holds them)
    let row_bits = |mem: usize| -> Vec<f64> {
        match bits.filter(|_| mem == 128) {
            Some(b) => b.to_vec(),
            None => {
                let mut chain = crate::notefeat::Markov::new(2f64.powi(keys as i32) - 1., mem);
                let mut prev = 0u32;
                g.rows.iter().map(|r| { let x = chain.step(prev, r.mask) / keys as f64; prev = r.mask; x }).collect()
            }
        }
    };
    let bits128 = std::cell::OnceCell::new(); // PATTERN_INFO and row surprise read the same 128-row chain: run once
    let bits128 = || bits128.get_or_init(|| row_bits(128));
    let info: Vec<f64> = if k.PATTERN_INFO == 0.0 { Vec::new() } else {
        let mut out = vec![0.0f64; nbins];
        g.rows.iter().zip(bits128()).for_each(|(r, x)| out[at(r)] += x);
        out
    };
    // Plan 2026-11-26 Stage 5 (`MS_SCREEN` map screen): at equal rating, 7K charts whose rows are less predictable play harder
    // (Spearman +.20 with mean row surprise, both halves), whatever their density; PATTERN_INFO only prices dense bursts.
    // The chain remembers SURP_MEM rows; a row's bits are read on the 7K scale × (7/keys)^SURP_NORM (1 = bits ÷ keys).
    // SURP_HAND blends in each hand's half-row read against that hand's own history (columns below keys/2 left, the rest right):
    // the whole-row chain hurt 10K three times (a jumptrill both hands repeat is predictable as a row, not easier to hit).
    let hand_bits = |mem: usize| -> Vec<f64> {
        let half = keys / 2;
        let masks = [(1u32 << half) - 1, ((1u32 << keys) - 1) & !((1u32 << half) - 1)];
        let mut chains = masks.map(|m| (crate::notefeat::Markov::new(f64::from(m.count_ones()).exp2() - 1., mem), 0u32));
        let shift = [0, half as u32];
        g.rows.iter().map(|r| {
            let mut x = 0.0;
            for (h, (chain, prev)) in chains.iter_mut().enumerate() {
                let m = (r.mask & masks[h]) >> shift[h];
                if m != 0 {
                    x += chain.step(*prev, m);
                    *prev = m;
                }
            }
            x / keys as f64
        }).collect()
    };
    let surp: Vec<f64> = if k.SURP_W == 0.0 { Vec::new() } else {
        let (mut sum, mut n) = (vec![0.0f64; nbins], vec![0.0f64; nbins]);
        let scale = (7.0 / keys as f64).powf(k.SURP_NORM - 1.0);
        let mem = k.SURP_MEM.round().max(8.0) as usize;
        let own;
        let whole: &[f64] = if mem == 128 { bits128() } else { own = row_bits(mem); &own };
        let hand = if k.SURP_HAND == 0.0 { Vec::new() } else { hand_bits(mem) };
        let x = |i: usize| if hand.is_empty() { whole[i] } else { (1.0 - k.SURP_HAND) * whole[i] + k.SURP_HAND * hand[i] };
        g.rows.iter().enumerate().for_each(|(i, r)| { sum[at(r)] += x(i) * scale; n[at(r)] += 1.0 });
        sum.iter().zip(&n).map(|(x, c)| if *c > 0.0 { x / c } else { 0.0 }).collect()
    };
    Base { rows, info, surp }
}

/// One `_demand` run (see skill_calc._demand).
pub fn demand(chart: &Chart, g: &Geometry, centre_left: bool, strain: Option<&[f64]>, kinds: Option<&[[f64; 5]]>, want_plain: bool, k: &Knobs) -> (Run, Option<Run>) {
    demand_with(chart, g, &base(chart, g, strain, None, k), centre_left, None, kinds, want_plain, k)
}

/// `demand` on a `base` made once for the chart's hand splits.
/// `topo`: the split's `hand_topo` of these rows when the layout holds it.
/// The column is a middle or ring finger (roles from the hand's inside: index, middle, ring, pinky; 10K's inner columns are
/// thumbs; the odd centre is neither).
fn mid_ring(keys: usize, c: usize) -> bool {
    let w = keys / 2;
    if w < 2 || (keys % 2 == 1 && c == w) {
        return false;
    }
    let inner = w - 1 - if c < w { c } else { keys - 1 - c };
    matches!(if w >= 5 { inner as isize - 1 } else { inner as isize }, 1 | 2)
}

/// A column's finger cost (plan 2026-11-26 Stage 5, `calib lossmap --lens finger`: at equal demand middle and ring fingers
/// lose 15–30 % more than the index, the left hand 6–11 % more than the right on 4K/7K). Fingers from the inside of each
/// hand: index, middle, ring, pinky; 10K's inner columns are the thumbs. An odd keymode's centre (thumb) is `W_CENTRE`'s.
/// × (1 + FING_MR·(keys/7)^FING_MR_X) on middle and ring, × (1 + W_LEFT·(keys/7)^W_LEFT_X) on the left hand. 0 = off.
fn finger_factor(keys: usize, c: usize, k: &Knobs) -> f64 {
    let w = keys / 2;
    if w < 2 || (keys % 2 == 1 && c == w) {
        return 1.0;
    }
    let left = c < w;
    let x = keys as f64 / 7.0;
    let mr = if mid_ring(keys, c) { 1.0 + k.FING_MR * x.powf(k.FING_MR_X) } else { 1.0 };
    mr * if left { 1.0 + k.W_LEFT * x.powf(k.W_LEFT_X) } else { 1.0 }
}

pub fn demand_with(chart: &Chart, g: &Geometry, base: &Base, centre_left: bool, topo: Option<&HandTopo>, kinds: Option<&[[f64; 5]]>, want_plain: bool, k: &Knobs) -> (Run, Option<Run>) {
    crate::tick::lap("d.before");
    let keys = chart.keys;
    let wide = keys >= 5;
    let x = (keys as f64 / 7.0).ln(); // keymode curves: quadratics in ln(keys/7), 0 at 7K (plan 2026-11-11: no hinge at 7K)
    let v_fast = k.V_FAST * (k.V_FAST_A * x + k.V_FAST_B * x * x).exp();
    // One curve over keymodes (user 2026-11-03: "gradients over the 4k-10k spectrum").
    let w_jack = k.W_JACK * (7.0 / keys as f64).powf(k.W_JACK_KEYS);
    let w_group = k.W_GROUP * (k.GROUP_A * x + k.GROUP_B * x * x).exp();
    let fing: Vec<f64> = (0..keys).map(|c| finger_factor(keys, c, k)).collect();
    let rel_opp_x = (keys as f64 / 7.0).powf(k.REL_OPP_X);
    let reentry_x = k.REENTRY * (keys as f64 / 7.0).powf(k.REENTRY_X);
    let ln_head_x = k.LN_HEAD * (keys as f64 / 7.0).powf(k.LN_HEAD_X);
    let flamt_x = k.W_FLAMT * (keys as f64 / 7.0).powf(k.W_FLAMT_X) / crate::gestures::great_window(chart.od);
    let gap_x = k.GAP_W * (keys as f64 / 7.0).powf(k.GAP_W_X);
    let mut since_rest = 1usize; // rows since the last rest of REENTRY_GAP s (the chart's start counts)
    let fing_burst = k.FING_BURST * (keys as f64 / 7.0).powf(k.FING_BURST_X);
    let mut mr_recent: [std::collections::VecDeque<f64>; 2] = Default::default(); // the hand's middle/ring presses in the last 1 s
    // hand row rate (map screen on base4: a hand's rows per second vs chart residual 4K −.05, 7K −.15, 5–9K +.17, 10K +.44, both
    // halves): a hand's row × (1 + HROW_W·ln(keys/HROW_K)·max(0, its rows in the last 1 s / HROW_R − 1)); ln: one sign-free curve
    let hrow_w = k.HROW_W * (keys as f64 / k.HROW_K.max(1.0)).ln();
    let mut hrow_recent: [std::collections::VecDeque<f64>; 2] = Default::default();
    let jack_share = k.JACK_SHARE * (k.JACK_SHARE_A * x + k.JACK_SHARE_B * x * x).exp();
    let jack_p = k.JACK_P * (keys as f64 / 4.0).powf(k.JACK_P_KEYS);
    // the share of a partly jacked row's other notes called chordjack: × jacked/size (plan 2026-11-26 Stage 4)
    let jf_m = k.JF_M * (keys as f64 / 7.0).powf(k.JF_MX);
    let w_altj = k.W_ALTJ * (keys as f64 / 7.0).powf(k.ALTJ_KEYS);
    // bracket credit of a shape change that does not return (A→B→C): wider hands retarget more fingers on any change
    let bracket_move = (k.BRACKET_MOVE + k.BRACKET_MOVE_KEYS * (keys as f64 - 7.0) / 3.0).clamp(0.0, 1.0);
    let run_finger: [f64; 32] = std::array::from_fn(|r| ((1 + r) as f64 / k.JACK_RUN_REF).powf(k.JACK_RUN_P));
    let run_arm: [f64; 32] = std::array::from_fn(|r| ((1 + r) as f64 / k.JACK_RUN_REF).powf(k.JACK_ARM_RUN_P));
    let arm_v = k.JACK_ARM_V * (keys as f64 / 4.0).powf(k.JACK_ARM_KEYS);
    let arm_at = k.JACK_ARM * arm_v * (arm_v / 12.0).powf(jack_p);
    // Per-row and per-note powers with few distinct inputs, computed once (same calls, same values).
    let by_count = |e: f64| -> Vec<f64> { (0..=keys).map(|c| (c as f64).powf(e)).collect() };
    let jack_split = by_count(-jack_share);
    let shapes_t = k.SHAPES_T * (10.0 / keys as f64).powf(k.SHAPES_KEYS);
    let mix_edge = k.MIX_V * (7.0 / keys as f64).powf(k.MIX_KEYS);
    let sw_ret = k.SW_RET * (keys as f64 / 7.0).powf(k.SW_RET_KEYS);
    let vf_jacked = 1.0 - k.VF_JACK * (4.0 / keys as f64).powf(k.VF_JACK_KEYS);
    let rhd_n = k.RHD_N * (keys as f64 / 7.0).powf(k.RHD_X);
    // max(1, x)^p is exactly 1 for x ≤ 1: no pow call.
    let above_one = |x: f64, p: f64| if x > 1.0 { x.powf(p) } else { 1.0 };
    let hand_of = hand_of(keys, centre_left);
    let n = g.times.len();
    let times = &g.times;
    let ends = &g.ends;
    let columns = &g.columns;
    let t0 = times[0];
    let max_end = ends.iter().cloned().fold(f64::MIN, f64::max);
    let bin = k.BIN;
    let phases = k.PHASES;
    let nbins = ((max_end - t0) / bin) as usize + 1;
    let nfine = nbins * phases;
    // per-column state in fixed arrays, a column masked to 0–31 (as the rows' u32 masks hold it): no bounds check per note
    const C: usize = 31;
    let mut order = [0usize; 32];
    let mut seen = 0u32;
    let mut last_head = [0.0f64; 32];
    let mut last_end = [0.0f64; 32];
    let mut col_gap = [0.0f64; 32]; // a column's previous head-to-head gap (0 = none yet)
    let mut last_size = [0usize; 32];
    let mut hold_weight = [0.0f64; 32];
    let mut nseen = 0usize;
    let mut previous_hand = [0.0f64; 2];
    let mut previous_mask = [0u32; 2];
    let mut sw_strain = [0.0f64; 2]; // each hand's switch strain (`mix`)
    let mut before_mask = [0u32; 2]; // the hand's shape before `previous_mask`
    let mut before_hand = [f64::NAN; 2]; // when the hand played `before_mask`
    let mut before_row_t = f64::NAN; // the chart row before `prev_row_t`
    let mut hole_dir = [0i32; 2]; // the hand's last hole move (`hole_step`), kept over repeated rows
    let hand_mask = hand_masks(keys, centre_left);
    // the return rule's state (SW_RET): each hand's shape chain (surprise bits) and lock (share of its recent rows repeating a chord)
    let mut sw_chain: [_; 2] = std::array::from_fn(|h| crate::notefeat::Markov::new(f64::from(hand_mask[h].count_ones()).exp2() - 1., 64)); // masks shifted to the hand's first column at `step`: the table, not the map (the right hand's masks ran through a hash)
    let mut sw_lock = [0.0f64; 2];
    let mut held_until = f64::MIN; // the latest release so far: past it no column is held and the hold scan finds nothing
    let mut jrun = [0usize; 32];
    let mut lj_row = [0u32; 32]; // the row of each column's last hit
    let mut burst: Vec<(usize, f64)> = Vec::new(); // bin, the re-hit's minijack weight
    crate::tick::lap("d.setup");
    let rows = &g.rows;
    let trill = trills(rows, keys, centre_left, k);
    crate::tick::lap("d.trill");
    let (p_ins, p_sw) = pattern_evidence(rows, &trill, k);
    crate::tick::lap("d.evidence");
    let own;
    let topo = match topo {
        Some(t) => t,
        None => {
            own = hand_topo(rows, hand_mask, keys);
            &own
        }
    };
    let (oht, anc) = hand_patterns(rows, topo, keys, k.OHT_MIX > 0.0);
    crate::tick::lap("d.hand_patterns");
    let keys_out = part_keys(wide);
    let mut comp = vec![0.0f64; NP * nbins];
    let mut hands = vec![0.0f64; 3 * nbins];
    let mut dropped = vec![0.0f64; 2 * nbins]; // per hand: the hold load the press rating drops
    let mut fine = vec![0.0f64; 3 * nfine];
    let (mut mix_part, mut mix_all) = (0.0f64, 0.0f64);
    let (mut bracket_ret, mut bracket_all) = (0.0f64, 0.0f64); // `Run::bracket_back`
    let mut plain_x = if want_plain { vec![0.0f64; nbins] } else { Vec::new() };
    let mut sv_read = vec![0.0f64; nbins]; // each bin's SV reading: the pattern multipliers (info_x) leave it out
    let mut plain_fine_x = if want_plain { vec![0.0f64; nfine] } else { Vec::new() };
    let mut rows_by_size = [vec![0usize; nbins], vec![0usize; nbins], vec![0usize; nbins]];
    let o = |p: P| p as usize; // comp is part-major, as `Parts` holds it (no transpose at the end)
    let mut prev_row_t = 0.0f64;
    let mut prev_row_mask = 0u32;
    let mut pending: Vec<(f64, usize)> = Vec::with_capacity(48);
    let mut shapes_seen: [Vec<(f64, u32)>; 2] = [Vec::new(), Vec::new()];
    let mut shapes_from = [0usize; 2];
    let mut hand_recent: [Vec<f64>; 2] = [Vec::new(), Vec::new()]; // a hand's note heads in the last RHD_SPAN s
    let mut shape_count: [Vec<(u32, u32)>; 2] = [Vec::new(), Vec::new()]; // (shape, times in the window)
    let flam = k.FLAM;
    // Rows keep the plain taper (the run rule on row gaps moved no keymode's map error and the top charts by 1 %).
    // The curve is fitted over 4K–10K: under 4K it stops at 4K's share (4 / keys would give a 1K run 4× its speed). The column
    // gap's part moves no keymode's map error (no public play has a column re-hit under the knee): it is what keeps charts
    // apart once sped up past it (REFORM Theta / Kappa at 2×: 70.2 / 71.1 without it, 74.6 / 83.4 with).
    let flam_run = k.FLAM_RUN * (4.0 / keys.max(4) as f64).powf(k.FLAM_RUN_KEYS);
    crate::tick::lap("d.alloc");
    for (ri, row) in rows.iter().enumerate() {
        let (i, j) = (row.start, row.end);
        let t = times[i];
        let size = j - i;
        let &BaseRow { gap, prev_gap, share, b, fb, cross, tech, read, top, odd_v, rodd } = &base.rows[ri];
        since_rest = if ri == 0 || t - prev_row_t >= k.REENTRY_GAP { 1 } else { since_rest.saturating_add(1) };
        // re-entry after a rest (Stage 5, `lossmap --lens reentry`: the first row after ≥ 2 s loses 1.5–1.9×, hit early)
        let reentry = if reentry_x != 0.0 { 1.0 + reentry_x * (-((since_rest - 1) as f64) / k.REENTRY_N).exp() } else { 1.0 };
        // a near-chord (Stage 5, `lossmap --lens near`: heads 10–35 ms from another lose 1.09–1.16× on 7K top against true
        // chords' .70): played as one chord, each note lands about half the gap off, so × (1 + W_FLAMT·(keys/7)^x·gap / Great window)
        let reentry = if flamt_x != 0.0 {
            let after = rows.get(ri + 1).map_or(f64::INFINITY, |r| times[r.start] - t);
            let near = if ri > 0 { (t - prev_row_t).min(after) } else { after };
            if near > 0.003 && near <= k.FLAM { reentry * (1.0 + flamt_x * near) } else { reentry }
        } else {
            reentry
        };
        // scalar timing (map screen, Stage 5: at equal rating 7K charts with longer gaps between rows play harder, +.16 with the
        // mean gap, both halves; releases showed the same, `--lens release`): a press is timed from the last action, and the error
        // of a timed interval grows with it, so × (1 + GAP_W·(keys/7)^x·ln(1 + gap/.25 s))
        let reentry = if gap_x != 0.0 && ri > 0 { reentry * (1.0 + gap_x * (1.0 + (t - prev_row_t) / 0.25).ln()) } else { reentry };
        let tr: Option<usize> = match trill[ri] {
            Trill::None => None,
            Trill::Jumptrill => Some(o(P::jumptrill)),
            Trill::Splittrill => Some(o(P::splittrill)),
        };
        rows_by_size[size.min(3) - 1][b] += 1;
        comp[(o(P::technical)) * nbins + b] += tech;
        comp[(o(P::sv)) * nbins + b] += read;
        comp[(o(P::sv_raw)) * nbins + b] += read;
        if read != 0.0 {
            if let Some(kinds) = kinds.filter(|x| !x.is_empty()) {
                for (q, &f) in SV_KINDS.iter().zip(kinds[top].iter()) {
                    comp[(o(*q)) * nbins + b] += read * f;
                }
            }
        }
        hands[b * 3 + 2] += cross + tech + read;
        fine[fb * 3 + 2] += cross + tech + read;
        sv_read[b] += read;
        if want_plain {
            plain_x[b] += cross + tech + 0.0;
            plain_fine_x[fb] += cross + tech + 0.0;
        }
        comp[(o(P::rodd)) * nbins + b] += rodd; // 0 where the row adds none
        comp[(o(P::rows)) * nbins + b] += 1.0;
        comp[(o(P::pins)) * nbins + b] += p_ins[ri];
        comp[(o(P::psw)) * nbins + b] += p_sw[ri];
        comp[(o(P::oht)) * nbins + b] += oht[ri] as u8 as f64;
        comp[(o(P::anc)) * nbins + b] += anc[ri] as u8 as f64;
        let row_mask = row.mask;
        let any_vib = g.vib[i..j].iter().any(|&x| x);
        comp[(o(P::vib)) * nbins + b] += any_vib as u8 as f64;
        if gap != 0.0 && gap < 0.25 && row_mask & prev_row_mask != 0 {
            // a minijack in full up to MJ_FULL, none from MJ_NONE: slow re-hits read Minijacks first though the user saw none
            // and only while few columns re-hit: a re-hit of most of the keys is a chordjack/mash (user 2026-11-17: 10K
            // Wonder tale, 7–8-key chords twice at 128 ms, read Minijacks first)
            let wide_rehit = smooth((row_mask & prev_row_mask).count_ones() as f64 / keys as f64, k.MJ_WIDE_LO, k.MJ_WIDE_HI);
            burst.push((b, ((k.MJ_NONE - gap) / (k.MJ_NONE - k.MJ_FULL)).clamp(0.0, 1.0) * (1.0 - wide_rehit)));
        } else {
            add_burst(&mut comp, nbins, &burst, k.MJ_BURST);
            burst.clear();
        }
        let mut n_hand = [0usize; 2];
        let mut n_jack = [0usize; 2];
        let row_hand = [row_mask & hand_mask[0], row_mask & hand_mask[1]];
        let mut mirror = [1.0f64; 2];
        let mut eh = [0.0f64; 2];
        if row_mask.count_ones() as usize == size {
            for h in 0..2 {
                n_hand[h] = row_hand[h].count_ones() as usize;
                n_jack[h] = (row_hand[h] & previous_mask[h]).count_ones() as usize;
            }
        } else {
            // a column twice in one row (two notes within 3 ms): counted per note
            for ni in i..j {
                let c = columns[ni] as usize;
                let h = hand_of[c] as usize;
                n_hand[h] += 1;
                n_jack[h] += (previous_mask[h] >> c & 1) as usize;
            }
        }
        // Hardest-7K study (2026-11-18): top players lose more on column re-hits only while the same hand is dense (Absolute
        // Zero, Decipher ≥ 14 notes a hand in 0.5 s; Victory's re-hits in sparse hands cost nothing extra); each alone failed.
        let mut hand_dense = [0.0f64; 2];
        if k.RHD_W != 0.0 {
            for h in 0..2 {
                hand_recent[h].extend(std::iter::repeat_n(t, n_hand[h]));
                let gone = hand_recent[h].partition_point(|&x| x < t - k.RHD_SPAN);
                hand_recent[h].drain(..gone);
                hand_dense[h] = (hand_recent[h].len() as f64 / rhd_n - 1.0).max(0.0);
            }
        }
        let mut hrow = [1.0f64; 2];
        if hrow_w != 0.0 {
            for h in 0..2 {
                if n_hand[h] != 0 {
                    let q = &mut hrow_recent[h];
                    // (t − 1 s, t]: on a regular grid a row sits on the edge, and float rounding of the chart's offset decided it
                    while q.front().is_some_and(|x| *x <= t - 1.0 + 1e-6) {
                        q.pop_front();
                    }
                    q.push_back(t);
                    hrow[h] = (1.0 + hrow_w * (q.len() as f64 / k.HROW_R - 1.0).max(0.0)).max(0.2);
                }
            }
        }
        if n_jack[0] != 0 && n_jack[1] != 0 {
            let mh = if n_jack[0] <= n_jack[1] { 0 } else { 1 };
            mirror[mh] = k.MIRROR;
            // A partial mirror (some fingers of a hand jack, others move), on every keymode.
            // (MIRROR_SLOW, a fade of this discount on slow two-hand jacks, plan 2026-12-22: public 4K −.0008 map, own audit
            // +.0025 ± .0012 pp worse, no gain after the joint refit end-refit4: removed.)
            let mut partial = false;
            for h in 0..2 {
                let old_width = previous_mask[h].count_ones() as usize;
                partial = partial || !(n_jack[h] == n_hand[h] && n_hand[h] == old_width);
            }
            if partial {
                let speed = v(t - previous_hand[0], 0.07, 0.5).min(v(t - previous_hand[1], 0.07, 0.5));
                mirror[mh] += (1.0 - k.MIRROR) * smooth(speed, 7.0, 9.0);
            }
        }
        let mut altj_row = 0.0f64;
        let mut jack_effort = [0.0f64; 2];
        let mut inserted = [0.0f64; 2];
        let mut jack_arm = [f64::INFINITY; 2];
        for h in 0..2 {
            if n_jack[h] != 0 {
                let gap = t - previous_hand[h];
                let rest = w_jack * jack_split.get(n_jack[h]).copied().unwrap_or_else(|| (n_jack[h] as f64).powf(-jack_share)) * mirror[h];
                let vj = 1.0 / gap.max(0.02);
                jack_arm[h] = rest * arm_at * (vj / arm_v).powf(k.JACK_ARM_Q.max(0.0));
                jack_effort[h] = rest * vj * (vj / 12.0).powf(jack_p);
                inserted[h] = k.W_IJACK + (1.0 - k.W_IJACK) * smooth(vj, 7.0, 11.0);
                // an alternating re-strike: the other hand struck between (jumptrills, split trills). Plan 2026-11-26 3c: own and
                // top replays lose more than the demand says on these from ~7 hand rows/s (10K 1.30 vs 1.05, 7K top 1.66 vs .88)
                // 3c attempt 2 (gate altj: one weight for all lost 4K rows beyond their CI): the replays split them, single-note
                // trills underpriced on every keymode, whole-hand chord alternation only where a hand's chord is wide (7K/10K,
                // none on 4K top plays): W_ALTJ1 for one note, W_ALTJ × (chord − 1)^ALTJ_N for a chord
                if previous_hand[h] < prev_row_t {
                    let fast = smooth(vj, k.ALTJ_V - 1.0, k.ALTJ_V + 1.0);
                    if w_altj != 0.0 || k.W_ALTJ1 != 0.0 {
                        let w = if n_jack[h] == 1 { k.W_ALTJ1 } else { w_altj * ((n_jack[h] - 1) as f64).powf(k.ALTJ_N) };
                        jack_effort[h] *= 1.0 + w * fast;
                        jack_arm[h] *= 1.0 + w * fast;
                    }
                    // 3c attempt 3: the row's fast alternating re-strike, priced per bin over level (compute.rs level_terms)
                    altj_row = altj_row.max(fast);
                }
            }
        }
        comp[(o(P::altj)) * nbins + b] += altj_row;
        // How many chords the hand must have ready: user's duplicated-4K map is 44 NPS with few shapes and plays far easier than a
        // generated map at the same speed. Grows past what a 7K hand can reach, so wider keymodes pay it on their own.
        let mut many = [0.0f64; 2];
        if k.W_SHAPES != 0.0 {
            for h in 0..2 {
                if n_hand[h] >= 2 {
                    shapes_seen[h].push((t, row_hand[h]));
                    match shape_count[h].iter_mut().find(|s| s.0 == row_hand[h]) {
                        Some(s) => s.1 += 1,
                        None => shape_count[h].push((row_hand[h], 1)),
                    }
                }
                // rows come in time order: the expired shapes are a prefix, read from `shapes_from` (no shift per row)
                while shapes_from[h] < shapes_seen[h].len() && shapes_seen[h][shapes_from[h]].0 < t - 2.0 {
                    let x = shapes_seen[h][shapes_from[h]];
                    shapes_from[h] += 1;
                    let at = shape_count[h].iter().position(|s| s.0 == x.1).expect("a counted shape");
                    shape_count[h][at].1 -= 1;
                    if shape_count[h][at].1 == 0 {
                        shape_count[h].swap_remove(at);
                    }
                }
                if n_hand[h] >= 2 {
                    let count = shape_count[h].len() as f64; // the distinct shapes in the window (it scanned the window per row)
                    // up to shapes_t shapes the log is of exactly 1: 0, no call
                    many[h] = if count > shapes_t { k.W_SHAPES * (count / shapes_t).max(1.0).log2() } else { k.W_SHAPES * 0.0 };
                }
            }
        }
        // The hand's switch strain (plan 2026-12-02, cbrush): a row that keeps some of the hand's columns (a jack runs under it) and
        // changes others switches by s = (x·e^(1−x))^SW_Q, x = share / SW_PEAK, share = changed / fingers in either row (1 at the
        // peak share); the strain is the hand's recent switching, strain·q + s·(1 − q), q = e^(−gap/SW_REC) (× SW_KEEP on a repeated
        // shape): 0 s = each row alone, tens of seconds = the switching a whole song keeps up (user: st_3 "i have to recover
        // throughout the entire song"). Replays: st_3's moving hole loses ~2× its
        // neighbours from ~7 hand rows/s, x-Aria's hole alternating between hands far less (report Stage 1); × SW_CYCLE on a switch
        // back to the hand's shape two rows before.
        let mut mix = [0.0f64; 2];
        for h in 0..2 {
            if k.W_MIX == 0.0 || row_hand[h] == 0 {
                continue;
            }
            let gap = t - previous_hand[h];
            let held = row_hand[h] & previous_mask[h];
            let q = if k.SW_REC > 0.0 { (-gap / k.SW_REC).exp() } else { 0.0 };
            let mut keep = q;
            let bits = if k.SW_RET != 0.0 { let z = hand_mask[h].trailing_zeros(); sw_chain[h].step(previous_mask[h] >> z, row_hand[h] >> z) } else { 0.0 };
            let s = if held != 0 && row_hand[h] != previous_mask[h] {
                // the share rule only when it weighs (its powers ran on every switch row at SW_SHARE 0)
                let share_part = if k.SW_SHARE == 0.0 { 0.0 } else {
                    let x = f64::from((row_hand[h] ^ previous_mask[h]).count_ones()) / f64::from((row_hand[h] | previous_mask[h]).count_ones()) / k.SW_PEAK;
                    // back to the shape two rows before (x-Aria's hole alternating hands: 48 % of its switches, st_3's 20 %); a hole in a
                    // near-full hand is the one to cbrush (× the hand's pressed share^SW_FILL: own plays fill .5–.6 over-rated by the
                    // strain, st_3 and Kyukon [Oniguruma] .8 under-rated)
                    let fill = f64::from(row_hand[h].count_ones()) / f64::from(hand_mask[h].count_ones().max(1));
                    let walk = hole_walk(&mut hole_dir[h], previous_mask[h], row_hand[h], k);
                    let share = (x * (1.0 - x).exp()).powf(k.SW_Q) * fill.powf(k.SW_FILL) * walk * if row_hand[h] == before_mask[h] { k.SW_CYCLE } else { 1.0 };
                    k.SW_SHARE * share
                };
                // the replays' rule (report "Per-note residuals"): fingers back after sitting out one row, × the shape's surprise
                // against the hand's recent shapes, × the hand's lock (a skip out of a repeated chord the hand cannot predict)
                let back = f64::from((row_hand[h] & !previous_mask[h] & before_mask[h]).count_ones());
                share_part + if k.SW_RET != 0.0 { sw_ret * back * bits * sw_lock[h] } else { 0.0 }
            } else {
                if held != 0 {
                    keep *= k.SW_KEEP;
                }
                0.0
            };
            // a hand row that re-strikes nothing, or a rest over SW_BREAK, ends the jack and its strain (user: "if a hand gets a break
            // in chordjacks then strain must go down/reset"; own plays: st_3 keeps its jack 16–21 s, the switching charts it
            // over-rated break theirs every 1–8 s)
            sw_strain[h] = if held == 0 || gap > k.SW_BREAK { 0.0 } else { sw_strain[h] * keep + s * (1.0 - q) };
            if held != 0 {
                mix[h] = k.W_MIX * sw_strain[h].powf(k.SW_POW) * smooth(v(gap, 0.07, 0.5), mix_edge, mix_edge * 1.3);
            }
            if k.SW_RET != 0.0 {
                sw_lock[h] += (f64::from(u8::from(row_hand[h] == previous_mask[h] && row_hand[h].count_ones() >= 2)) - sw_lock[h]) / crate::arm::LOCK_ROWS;
            }
        }
        pending.clear();
        let mut jack_w = 0.0f64;
        for ni in i..j {
            let e = ends[ni];
            let c = columns[ni] as usize & C;
            let h = (hand_mask[1] >> c & 1) as usize;
            let jacked = previous_mask[h] >> c & 1 == 1;
            // the hand's latest head on another column (a jacked note skips the columns of its row and the hand's last one):
            // every such head is before this row, so the smallest gap is the gap to the latest
            let mut others = seen & hand_mask[h] & !(1 << c) & !(if jacked { row_mask | previous_mask[h] } else { 0 });
            let mut dh = 0.0f64;
            if others != 0 {
                let mut head = f64::MIN;
                while others != 0 {
                    head = head.max(last_head[others.trailing_zeros() as usize & C]);
                    others &= others - 1;
                }
                dh = t - head;
            }
            let was = seen >> c & 1 == 1;
            let dj = if was { (t - last_head[c]).min(1.0) } else { 1.0 };
            // the gap before a column's gap is its previous one; before a hand's, what the finger's own gap leaves (`v_run`)
            let vdj = v_run(dj, col_gap[c], flam, flam_run);
            let vdh = if dh != 0.0 { v_run(dh, if was { dj - dh } else { 0.0 }, flam, flam_run) } else { 0.0 };
            let e_hand = if dh != 0.0 {
                k.W_HAND * (vdh * vdj).sqrt() * share * above_one(vdh / v_fast, k.SPEED_P)
            } else {
                0.0
            };
            eh[h] += e_hand;
            let mut e_jack = if jacked {
                let r = jrun[c].min(31);
                (jack_effort[h] * run_finger[r]).min(jack_arm[h] * run_arm[r])
            } else {
                0.0
            };
            if jacked && prev_row_mask >> c & 1 == 0 {
                e_jack *= inserted[h];
            }
            // User: "when chords switch, it gets much harder, the higher the keycount is". Rejected on replays: entropy per row,
            // neighbour left up (W_ISO, overlaps the groups), fast jack premium, reviving V_FAST on 10K.
            let groups = (row_hand[h] & !(row_hand[h] << 1)).count_ones() as f64;
            let cost = 1. + many[h] + if size as f64 >= k.GROUP_SIZE { w_group * (groups - 1.) } else { 0. };
            // V_FINGER over keymodes (·(keys/7)^x) rejected 2026-11-07 (r6c): DevSelect better, DevConfirm 4K and 10K worse.
            let dense_rehit = 1.0 + k.RHD_W * (vdj / k.V_FINGER - 1.0).max(0.0) * hand_dense[h];
            let rice = (e_hand + e_jack) * above_one(vdj / k.V_FINGER, if jacked { vf_jacked } else { 1.0 }) * dense_rehit * cost;
            let rice = if keys % 2 == 1 && c == keys / 2 { rice * (1.0 + k.W_CENTRE) } else { rice } * fing[c];
            // middle/ring bursts (map screen R29: at equal rating 7K charts with more middle/ring presses in a hand's second
            // play easier, −.11, both halves, though each such note loses more in the lens): × (1 + FING_BURST·(keys/7)^x·n/4),
            // n = the hand's middle/ring presses in the last second; the sign is the search's
            let rice = if fing_burst != 0.0 && mid_ring(keys, c) && h < 2 {
                let q = &mut mr_recent[h];
                while q.front().is_some_and(|x| *x < t - 1.0) {
                    q.pop_front();
                }
                let n = q.len() as f64;
                q.push_back(t);
                rice * (1.0 + fing_burst * n / 4.0).max(0.2)
            } else {
                rice
            };
            let rice = rice * hrow.get(h).copied().unwrap_or(1.0);
            // release opposition (Stage 5, `lossmap --lens lnctx`: a press within 40 ms of another same-hand finger's release
            // loses 17–29 % more on 4K/7K): × (1 + REL_OPP·(keys/7)^REL_OPP_X·(1 − |release − press| / REL_OPP_W))
            let rice = if k.REL_OPP != 0.0 {
                let mut opp = 0.0f64;
                for &oc in &order[..nseen] {
                    let oc = oc & C;
                    if oc != c && hand_mask[h] >> oc & 1 == 1 && last_head[oc] < t - 0.003 && last_end[oc] - last_head[oc] > 0.003 {
                        opp = opp.max(1.0 - (last_end[oc] - t).abs() / k.REL_OPP_W);
                    }
                }
                rice * (1.0 + k.REL_OPP * rel_opp_x * opp)
            } else {
                rice
            } * reentry;
            // a long hold's head (Stage 5, `lossmap --lens lnctx`: 7K top heads of .25–.5 / .5–1 / 1 s+ holds lose 1.10 / 1.28 /
            // 1.81× against taps' .71): × (1 + LN_HEAD·(keys/7)^LN_HEAD_X·ln(max(1, hold / .25 s)))
            let rice = if ln_head_x != 0.0 && e - t > 0.25 { rice * (1.0 + ln_head_x * ((e - t) / 0.25).ln()) } else { rice };
            let mut held_same = 0.0f64;
            let mut held_other = 0.0f64;
            if held_until > t + 0.003 {
                for &oc in &order[..nseen] {
                    let oc = oc & C;
                    if oc != c && last_head[oc] < t - 0.003 && last_end[oc] > t + 0.003 {
                        if hand_mask[h] >> oc & 1 == 1 {
                            held_same += hold_weight[oc];
                        } else {
                            held_other += hold_weight[oc];
                        }
                    }
                }
            }
            let mut e_ln = (rice + k.LN_BASE * share)
                * (k.W_HOLD_SAME * if held_same > 0.0 { held_same.powf(0.7) } else { 0.0 } + k.W_HOLD_OTHER * held_other.min(1.0));
            if e - t <= 0.003 && held_same + held_other >= 0.5 && gap != 0.0 && gap < 0.15 {
                comp[(o(P::hyb)) * nbins + b] += 1.0;
            }
            if was && last_end[c] - last_head[c] <= 0.003 && e - t > 0.003 && t - last_head[c] < 0.12 {
                comp[(o(P::shield)) * nbins + b] += 1.0;
            }
            if was && last_end[c] - last_head[c] > 0.003 {
                let gg = t - last_end[c];
                if gg < 0.25 {
                    let rep = k.W_REPRESS
                        * v(gg, 0.04, 0.5)
                        * (1.0 - smooth(gg, 0.12, 0.25))
                        * smooth(last_end[c] - last_head[c], 0.06, 0.25)
                        * share;
                    e_ln += rep;
                    if gg < 0.12 && last_end[c] - last_head[c] >= 0.1 {
                        comp[(o(P::inv)) * nbins + b] += 1.0;
                    }
                }
            }
            hands[b * 3 + h] += rice + e_ln;
            fine[fb * 3 + h] += rice + e_ln;
            mix_part += rice * mix[h];
            mix_all += rice + e_ln;
            comp[(o(P::ln)) * nbins + b] += e_ln;
            // the hand's hold load the press rating drops: all of it but PRESS_SAME of what pressing costs more while the same
            // hand holds (the physical part of the hold term)
            dropped[b * 2 + h] += e_ln - if held_same > 0.0 { PRESS_SAME * (rice + k.LN_BASE * share) * k.W_HOLD_SAME * held_same.powf(0.7) } else { 0.0 };
            jrun[c] = if jacked { jrun[c] + 1 } else { 0 };
            // a Longjacks note: a tap in a column run whose row shares only this column with the run's previous row (more
            // shared columns are a chordjack)
            if g.lj[ni] && e - t <= 0.003 && last_end[c] - last_head[c] <= 0.003 && (row_mask & lj_row[c]).count_ones() == 1 {
                comp[(o(P::lj)) * nbins + b] += 1.0;
            }
            lj_row[c] = row_mask;
            if wide && e_jack != 0.0 && (jrun[c] >= 2 || n_hand[h] >= 2) {
                jack_w += 1.0;
                let part = if n_jack[h] >= 2 || n_hand[h] >= 2 { P::chordjack } else { P::jack };
                comp[(tr.unwrap_or(o(part))) * nbins + b] += rice;
            } else if wide && e_jack != 0.0 {
                pending.push((rice, h));
            } else if !wide && e_jack != 0.0 && prev_row_mask >> c & 1 == 1 {
                jack_w += 1.0;
                let part = if size >= 2 && was && last_size[c] >= 2 { P::chordjack } else { P::jackspeed };
                comp[(tr.unwrap_or(o(part))) * nbins + b] += rice;
            } else {
                pending.push((rice, h));
            }
        }
        comp[(o(P::odd)) * nbins + b] += odd_v;
        let split = k.W_SPLIT * eh[0].min(eh[1]);
        hands[b * 3 + 2] += split;
        fine[fb * 3 + 2] += split;
        if want_plain {
            plain_x[b] += split;
            plain_fine_x[fb] += split;
        }
        let fast = 1.0 - smooth(if gap != 0.0 { gap } else { 1.0 }, k.DELAY_GAP - 0.01, k.DELAY_GAP + 0.01);
        if wide {
            if k.W_ALT != 0.0 {
                for h in 0..2 {
                    if row_hand[h] != 0
                        && previous_mask[h] != 0
                        && n_jack[h] == 0
                        && previous_hand[h] == prev_row_t
                        && (inner(previous_mask[h], keys) & row_hand[h] != 0
                            || inner(row_hand[h], keys) & previous_mask[h] != 0)
                    {
                        let mut alt = 0.0;
                        for &(amount, hh) in &pending {
                            if hh == h {
                                alt += amount;
                            }
                        }
                        alt *= k.W_ALT;
                        hands[b * 3 + h] += alt;
                        fine[fb * 3 + h] += alt;
                        pending.push((alt, h));
                    }
                }
            }
            let jf = (jf_m * jack_w / size as f64).min(1.0);
            let mut cs_sum = 0.0;
            let mut ds_sum = 0.0;
            for &(amount, h) in &pending {
                if n_hand[h] >= 2 {
                    cs_sum += amount;
                } else {
                    ds_sum += amount;
                }
            }
            cs_sum += if size >= 3 { cross + split } else { 0.0 };
            ds_sum += if size < 3 { cross + split } else { 0.0 };
            comp[(tr.unwrap_or(o(P::chordstream))) * nbins + b] += cs_sum * (1.0 - jf);
            comp[(tr.unwrap_or(o(P::delay))) * nbins + b] += ds_sum * (1.0 - jf) * fast;
            comp[(tr.unwrap_or(o(P::stream))) * nbins + b] += ds_sum * (1.0 - jf) * (1.0 - fast);
            let part = if size >= 2 { P::chordjack } else { P::jack };
            comp[(tr.unwrap_or(o(part))) * nbins + b] += (cs_sum + ds_sum) * jf;
            for h in 0..2 {
                let old_width = previous_mask[h].count_ones() as usize;
                // not while the other hand jacks: a hand alternating beside a jacking hand is chordjack (user 2026-11-20; 27 % of
                // a chordjack map's bracket credit came from such rows, 9–15 % on charts named Bracket)
                if n_hand[h] != 0
                    && n_jack[h] == 0
                    && n_jack[1 - h] == 0
                    && previous_mask[h] != 0
                    && previous_hand[h] == prev_row_t
                    && n_hand[h].max(old_width) >= 2
                {
                    let mut other = 0.0;
                    for &(amount, hh) in &pending {
                        if hh == h {
                            other += amount;
                        }
                    }
                    // A hand going back to its shape of the row before last (A→B→A) brackets in full; any other shape change is
                    // mostly a chordstream moving on (user 2026-12-17: Bloopin' [Arcwin's 7K Teto Frog] read Bracket; its hands
                    // return on 8 % of these moves, charts named Bracket 41–54 %, named Stream 14–30 %)
                    let back = row_hand[h] == before_mask[h] && before_hand[h] == before_row_t;
                    let credit = other * (1.0 - jf) * if back { 1.0 } else { bracket_move };
                    comp[(o(P::bracket)) * nbins + b] += credit;
                    bracket_all += credit;
                    if back {
                        bracket_ret += credit;
                    }
                }
            }
        } else {
            let jf = if size >= 2 { 1f64.min(k.JF_4 * jf_m * jack_w / size as f64) } else { jack_w };
            let mut other = 0.0;
            for &(amount, _) in &pending {
                other += amount;
            }
            other = other + cross + split;
            comp[(tr.unwrap_or(o(P::stream))) * nbins + b] += other * (1.0 - jf);
            let part = if size >= 2 { P::chordjack } else { P::jackspeed };
            comp[(tr.unwrap_or(o(part))) * nbins + b] += other * jf;
            if tr.is_none() {
                let mut ds_sum = 0.0;
                for &(amount, h) in &pending {
                    if n_hand[h] < 2 {
                        ds_sum += amount;
                    }
                }
                ds_sum += if size < 3 { cross + split } else { 0.0 };
                // dumps are fast rice off an even grid (bursts, mixed snaps: 769 4K charts tagged "dump" against 900 others,
                // user 2026-11-14: FREEDOM DiVE [Black Another]'s even 1/4 jumpstream read Dump)
                let dump = ds_sum * (1.0 - jf) * fast;
                if dump != 0.0 {
                    // the log only where there is fast rice to call a dump (elsewhere the product is 0 whatever it says)
                    let uneven = if gap != 0.0 && prev_gap != 0.0 { smooth((gap / prev_gap).ln().abs(), 0.1, 0.3) } else { 0.0 };
                    comp[(o(P::dump)) * nbins + b] += dump * uneven;
                }
            }
        }
        for ni in i..j {
            let c = columns[ni] as usize & C;
            let e = ends[ni];
            col_gap[c] = if seen >> c & 1 == 1 { t - last_head[c] } else { 0.0 };
            if seen >> c & 1 == 0 {
                order[nseen & C] = c;
                nseen += 1;
                seen |= 1 << c;
            }
            last_head[c] = t;
            last_end[c] = e;
            held_until = held_until.max(e);
            last_size[c] = size;
            hold_weight[c] = smooth(e - t, 0.06, 0.25);
        }
        for h in 0..2 {
            if row_hand[h] != 0 {
                before_hand[h] = previous_hand[h];
                previous_hand[h] = t;
                before_mask[h] = previous_mask[h];
                previous_mask[h] = row_hand[h];
            }
        }
        before_row_t = prev_row_t;
        prev_row_t = t;
        prev_row_mask = row_mask;
    }
    crate::tick::lap("d.main");
    // releases and staggered LN actions, per hand
    let mut acts: [Vec<(f64, u8)>; 2] = [Vec::new(), Vec::new()];
    // only a long note's release reads them: a chart without one builds and sorts nothing
    let any_ln = (0..n).any(|ni| ends[ni] - times[ni] > 0.003);
    if any_ln {
        // heads come in (time, column) order; only the releases need sorting, then one merge (it sorted every action)
        let mut heads: [Vec<(f64, u8)>; 2] = [Vec::with_capacity(n), Vec::with_capacity(n)];
        let mut tails: [Vec<(f64, u8)>; 2] = [Vec::new(), Vec::new()];
        for ni in 0..n {
            let (t, e, c) = (times[ni], ends[ni], columns[ni]);
            let h = hand_of[c as usize] as usize;
            heads[h].push((t, c));
            if e - t > 0.003 {
                tails[h].push((e, c));
            }
        }
        for h in 0..2 {
            let (hd, tl) = (&mut heads[h], &mut tails[h]);
            if !hd.is_sorted_by(|x, y| x <= y) {
                hd.sort_by(|x, y| x.partial_cmp(y).unwrap());
            }
            tl.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap());
            let out = &mut acts[h];
            out.reserve(hd.len() + tl.len());
            let (mut x, mut y) = (0, 0);
            while x < hd.len() || y < tl.len() {
                if y == tl.len() || (x < hd.len() && hd[x] <= tl[y]) {
                    out.push(hd[x]);
                    x += 1;
                } else {
                    out.push(tl[y]);
                    y += 1;
                }
            }
        }
    }
    let ats: [Vec<f64>; 2] = [acts[0].iter().map(|x| x.0).collect(), acts[1].iter().map(|x| x.0).collect()];
    crate::tick::lap("d.rel.acts");
    let sync_share = by_count(-k.ROW_SHARE);
    let rel_hold_x = (keys as f64 / 7.0).powf(k.REL_HOLD_X);
    let rel_next_x = (keys as f64 / 7.0).powf(k.REL_NEXT_X);
    let rel_w_x = (keys as f64 / 7.0).powf(k.W_REL_X);
    let mut holds: Vec<Vec<(f64, f64)>> = vec![Vec::new(); keys]; // per column, in time order (a column's holds don't overlap)
    let mut col_heads: Vec<Vec<f64>> = vec![Vec::new(); keys];
    let mut used = vec![0u32; nbins]; // columns pressed or held in each bin: what the held share is a share of
    for ni in 0..n {
        let bin_of = |x: f64| (nbins - 1).min(((x - t0) / bin).max(0.0) as usize);
        let (first, last) = (bin_of(times[ni]), bin_of(ends[ni].max(times[ni])));
        used[first..=last].iter_mut().for_each(|m| *m |= 1 << columns[ni]);
        if k.REL_NEXT != 0.0 {
            col_heads[columns[ni] as usize].push(times[ni]);
        }
        if ends[ni] - times[ni] > 0.003 {
            holds[columns[ni] as usize].push((times[ni], ends[ni]));
        }
    }
    for (b, m) in used.iter().enumerate() {
        comp[(o(P::used)) * nbins + b] = f64::from(m.count_ones()) * bin;
    }
    crate::tick::lap("d.rel.used");
    for ni in 0..n {
        let (t, e, c) = (times[ni], ends[ni], columns[ni]);
        let ln_len = e - t;
        if ln_len <= 0.003 {
            continue;
        }
        let h = hand_of[c as usize] as usize;
        let at = &ats[h];
        // the release's own neighbours only: actions within 5 ms (in sync) and the last one before them, back to 0.18 s
        // (it walked the whole ±0.18 s window; same tests on the same values)
        let hi = at.partition_point(|&x| x <= e + 0.006);
        let mut sync = 1usize;
        let mut prev_d = 0.0f64;
        for oi in (0..hi).rev() {
            let ot = at[oi];
            if ot < e - 0.18 {
                break;
            }
            if acts[h][oi].1 == c {
                continue;
            }
            if (ot - e).abs() <= 0.005 {
                sync += 1;
            }
            if ot < e - 0.005 {
                prev_d = e - ot;
                break;
            }
        }
        let base = k.W_REL * rel_w_x * (k.LN_BASE + if prev_d != 0.0 { v(prev_d, flam, 2.0) } else { 0.0 });
        // No Release: a tail held past its time is Perfect, so the release asks for no timing
        // timing a release over a long hold or with no action near it (scalar timing: the error grows with the interval)
        let interval = if k.REL_HOLD != 0.0 || k.REL_ISO != 0.0 || k.REL_NEXT != 0.0 {
            let hold = 1.0 + k.REL_HOLD * rel_hold_x * (ln_len / 0.25).max(1.0).ln();
            let iso = if k.REL_ISO != 0.0 {
                let mut near = f64::INFINITY;
                for (hh, at) in ats.iter().enumerate() {
                    let i = at.partition_point(|&x| x < e);
                    for j in i.saturating_sub(3)..(i + 3).min(at.len()) {
                        if !(hh == h && acts[hh][j].1 == c && ((at[j] - e).abs() < 1e-9 || (at[j] - t).abs() < 1e-9)) {
                            near = near.min((at[j] - e).abs());
                        }
                    }
                }
                1.0 + k.REL_ISO * (near / 0.05).max(1.0).ln()
            } else { 1.0 };
            // nothing pressed next in the column: no coming press times the release (capped at 2 s, "none" included)
            let next = if k.REL_NEXT != 0.0 {
                let v = &col_heads[c as usize];
                let gap = v.get(v.partition_point(|&x| x <= e + 0.003)).map_or(f64::INFINITY, |&x| x - e);
                1.0 + k.REL_NEXT * rel_next_x * (gap / 0.2).clamp(1.0, 10.0).ln()
            } else { 1.0 };
            hold * iso * next
        } else { 1.0 };
        let eff = if chart.no_release { 0.0 } else { base * interval * sync_share.get(sync).copied().unwrap_or_else(|| (sync as f64).powf(-k.ROW_SHARE)) * smooth(ln_len, 0.06, 0.25) };
        let b = (nbins - 1).min(((e - t0) / bin) as usize);
        let fb = (nfine - 1).min(((e - t0) * phases as f64 / bin) as usize);
        hands[b * 3 + h] += eff;
        dropped[b * 2 + h] += eff;
        fine[fb * 3 + h] += eff;
        comp[(o(P::ln)) * nbins + b] += eff;
        comp[(o(P::ln_rel)) * nbins + b] += eff;
        // skills::attribute's LN shares: releases, the staggered ones (another finger of the hand holds on), held time
        comp[(o(P::lnend)) * nbins + b] += 1.0;
        let staggered = (0..keys).filter(|&oc| oc != c as usize && hand_of[oc] as usize == h).any(|oc| {
            let v = &holds[oc];
            let i = v.partition_point(|x| x.0 < e - 0.02);
            i > 0 && v[i - 1].1 > e + 0.02
        });
        if staggered {
            comp[(o(P::stag)) * nbins + b] += 1.0;
        }
        let first = (nbins - 1).min(((t - t0) / bin).max(0.0) as usize);
        for hb in first..=b {
            let (lo, hi) = (t0 + hb as f64 * bin, if hb == nbins - 1 { f64::INFINITY } else { t0 + (hb + 1) as f64 * bin });
            comp[(o(P::cover)) * nbins + hb] += 0f64.max(e.min(hi) - t.max(lo));
        }
    }
    crate::tick::lap("d.releases");
    // `ln_same`: the share s of the bin's hold term for which total − ln·(1 − PRESS_SAME·s) is the bin without each hand's
    // dropped load, √(left² + right²) + cross on what the hands keep. A share, because the later stages scale `ln`. Taking the
    // dropped load off the total in proportion read a chart whose holds sit on one hand under its own Hold Off chart (user
    // 2026-11-22: AXION [Pew's Insane] "Reg 1st+", "Reg 2nd−" with Hold Off; press 5.68 against 5.94).
    for b in 0..nbins {
        let (left, right, cv, ln) = (hands[b * 3], hands[b * 3 + 1], hands[b * 3 + 2], comp[(o(P::ln)) * nbins + b]);
        let total = (left * left + right * right).sqrt() + cv;
        comp[(o(P::ln_same)) * nbins + b] = if ln > 0.0 && total > 0.0 {
            let kept = ((left - dropped[b * 2]).max(0.0).powi(2) + (right - dropped[b * 2 + 1]).max(0.0).powi(2)).sqrt() + cv;
            (1.0 - (total - kept) * (left + right + cv) / (total * ln)) / PRESS_SAME
        } else {
            0.0
        };
    }
    add_burst(&mut comp, nbins, &burst, k.MJ_BURST);
    if !wide {
        for b in 0..nbins {
            let low = b.saturating_sub(2);
            let high = nbins.min(b + 3);
            let singles: usize = rows_by_size[0][low..high].iter().sum();
            let jumps: usize = rows_by_size[1][low..high].iter().sum();
            let chords: usize = rows_by_size[2][low..high].iter().sum();
            let count = singles + jumps + chords;
            if count != 0 && comp[(o(P::stream)) * nbins + b] != 0.0 {
                let hs = 1f64.min(k.HS_SAT * chords as f64 / count as f64);
                let js = (1.0 - hs) * 1f64.min(3.0 * jumps as f64 / count as f64);
                let work = comp[(o(P::stream)) * nbins + b];
                comp[(o(P::handstream)) * nbins + b] = work * hs;
                comp[(o(P::jumpstream)) * nbins + b] = work * js;
                comp[(o(P::stream)) * nbins + b] = work * (1.0 - hs - js);
            }
        }
    }
    let offsets: Vec<usize> = keys_out.iter().filter(|&&p| !non_demand(p)).map(|&p| o(p)).collect();
    let info = &base.info;
    let info_w = k.PATTERN_INFO * (keys as f64 / 7.0).powf(k.PATTERN_INFO_X);
    let surp_w = k.SURP_W * (keys as f64 / 7.0).powf(k.SURP_X);
    // SURP_FLOOR: rows more predictable than this get no discount (judge set F: 10K jumptrill/mash converts are predictable and
    // fell 9–17 % against ordinary 10K charts under the plain form, while they play harder than rated)
    let surp_x = |b: usize| base.surp.get(b).filter(|x| **x > 0.0).map_or(1.0, |x| (surp_w * (x.max(k.SURP_FLOOR) - 0.5)).exp());
    let info_x = |b: usize| surp_x(b) * if info.is_empty() { 1.0 } else { (info_w * (info[b] - k.PATTERN_INFO_B).max(0.0)).exp() };
    let plain = if want_plain {
        let mut pc = comp.clone();
        for b in 0..nbins {
            for p in [P::sv, P::sv_raw].iter().chain(SV_KINDS.iter()) {
                pc[(o(*p)) * nbins + b] = 0.0;
            }
        }
        let mut pt = vec![0.0f64; nbins];
        for b in 0..nbins {
            let (left, right, cv) = (hands[b * 3], hands[b * 3 + 1], plain_x[b]);
            let raw = left + right + cv; // the parts scale up to the total
            if raw > 0.0 {
                pt[b] = ((left * left + right * right).sqrt() + cv) / bin * info_x(b);
                let factor = pt[b] / raw;
                for &off in &offsets {
                    pc[(off) * nbins + b] *= factor;
                }
            }
        }
        Some(Run {
            parts: Parts { nbins, data: pc, keys: keys_out.clone() },
            totals: pt,
            fine: [side(&fine, 0), side(&fine, 1), plain_fine_x],
            mix: mix_part / mix_all.max(1e-12),
            bracket_back: if bracket_all > 0.0 { bracket_ret / bracket_all } else { 1.0 },
        })
    } else {
        None
    };
    let mut totals = vec![0.0f64; nbins];
    for b in 0..nbins {
        let (left, right, cv) = (hands[b * 3], hands[b * 3 + 1], hands[b * 3 + 2]);
        let raw = left + right + cv; // the parts scale up to the total
        if raw > 0.0 {
            // row surprise and pattern information price the pattern, not the SV reading: scaled with it, an SV chart's other
            // skills moved with its SV (`rhythm_tech` test, gate cand1 2026-11-28)
            let m = info_x(b);
            totals[b] = if m == 1.0 { ((left * left + right * right).sqrt() + cv) / bin } else { (((left * left + right * right).sqrt() + cv - sv_read[b]) * m + sv_read[b]) / bin };
            let factor = totals[b] / raw;
            for &off in &offsets {
                comp[(off) * nbins + b] *= factor;
            }
        }
    }
    let fine = [side(&fine, 0), side(&fine, 1), side(&fine, 2)];
    crate::tick::lap("d.tail");
    let bracket_back = if bracket_all > 0.0 { bracket_ret / bracket_all } else { 1.0 };
    (Run { parts: Parts { nbins, data: comp, keys: keys_out }, totals, fine, mix: mix_part / mix_all.max(1e-12), bracket_back }, plain)
}

/// One side (left, right, cross) of the interleaved fine bins.
fn side(fine: &[f64], h: usize) -> Vec<f64> {
    fine.iter().skip(h).step_by(3).copied().collect()
}

#[cfg(test)]
mod release_tests {
    use super::*;
    use crate::params::Knobs;

    fn ln_rel(notes: &[(f64, f64, u8)], k: &Knobs) -> f64 {
        let ch = Chart { keys: 7, t: notes.iter().map(|n| n.0).collect(), end: notes.iter().map(|n| n.1).collect(), col: notes.iter().map(|n| n.2).collect(), sv: Vec::new(), od: 8.0,
            od_free: false, window_shift: 0.0, no_release: false, stacked: 0., invert: false, title: String::new(), artist: String::new(), version: String::new(), creator: String::new() };
        let rows = rows(&ch, 1.0);
        let g = geometry(&ch, 1.0, &rows, k);
        demand(&ch, &g, false, None, None, false, k).0.parts.get(P::ln_rel).iter().sum()
    }

    #[test]
    fn a_long_hold_or_a_lone_release_asks_more_of_its_release() {
        // a 0.3 s hold with a tap 10 ms after its release, a 2 s hold the same, and a 0.3 s hold whose nearest action is 0.4 s off
        let short = [(1000.0, 1300.0, 0), (1310.0, 1310.0, 2)];
        let long = [(1000.0, 3000.0, 0), (3010.0, 3010.0, 2)];
        let lone = [(1000.0, 1300.0, 0), (1700.0, 1700.0, 2)];
        let off = Knobs::default();
        let mut on = Knobs::default();
        (on.REL_HOLD, on.REL_ISO) = (1.0, 1.0);
        for n in [&short[..], &long, &lone] {
            assert!(ln_rel(n, &off) > 0.0);
        }
        // off: bit-identical to the old release demand
        let mut zero = Knobs::default();
        (zero.REL_HOLD, zero.REL_ISO) = (0.0, 0.0);
        assert_eq!(ln_rel(&long, &off).to_bits(), ln_rel(&long, &zero).to_bits());
        // the short hold with a near tap is the reference: hold ≤ .25·e^0.18, nearest 10 ms → × (1 + ln 1.2)·1
        let r = |n: &[(f64, f64, u8)]| ln_rel(n, &on) / ln_rel(n, &off);
        assert!((r(&short) - (1.0 + (0.3f64 / 0.25).ln())).abs() < 1e-9, "{}", r(&short));
        assert!((r(&long) - (1.0 + 8f64.ln())).abs() < 1e-9, "{}", r(&long));
        assert!((r(&lone) - (1.0 + 1.2f64.ln()) * (1.0 + 8f64.ln())).abs() < 1e-9, "{}", r(&lone));
        // REL_NEXT: a column with nothing after its release reads the 2 s cap, one pressed again 0.3 s later ln 1.5
        let mut nx = Knobs::default();
        nx.REL_NEXT = 1.0;
        let again = [(1000.0, 1300.0, 0), (1310.0, 1310.0, 2), (1600.0, 1600.0, 0)];
        let q = |n: &[(f64, f64, u8)]| ln_rel(n, &nx) / ln_rel(n, &off);
        assert!((q(&short) - (1.0 + 10f64.ln())).abs() < 1e-9, "{}", q(&short));
        assert!((q(&again) - (1.0 + 1.5f64.ln())).abs() < 1e-9, "{}", q(&again));
    }

    fn total(notes: &[(f64, f64, u8)], k: &Knobs) -> f64 {
        total_k(4, notes, k)
    }

    fn total_k(keys: usize, notes: &[(f64, f64, u8)], k: &Knobs) -> f64 {
        run_k(keys, notes, k).totals.iter().sum()
    }

    fn run_k(keys: usize, notes: &[(f64, f64, u8)], k: &Knobs) -> Run {
        let ch = Chart { keys, t: notes.iter().map(|n| n.0).collect(), end: notes.iter().map(|n| n.1).collect(), col: notes.iter().map(|n| n.2).collect(), sv: Vec::new(), od: 8.0,
            od_free: false, window_shift: 0.0, no_release: false, stacked: 0., invert: false, title: String::new(), artist: String::new(), version: String::new(), creator: String::new() };
        let rows = rows(&ch, 1.0);
        let g = geometry(&ch, 1.0, &rows, k);
        demand(&ch, &g, false, None, None, false, k).0
    }

    #[test]
    fn a_press_against_a_same_hand_release_costs_more() {
        // 4K: a hold in column 0 released at 1300 ms; a press 10 ms later in column 1 (same hand) or column 2 (other hand)
        let same = [(1000.0, 1300.0, 0), (1310.0, 1310.0, 1), (1500.0, 1500.0, 1)];
        let other = [(1000.0, 1300.0, 0), (1310.0, 1310.0, 2), (1500.0, 1500.0, 2)];
        let far = [(1000.0, 1300.0, 0), (1400.0, 1400.0, 1), (1500.0, 1500.0, 1)];
        let off = Knobs::default();
        let mut on = Knobs::default();
        on.REL_OPP = 1.0;
        assert!(total(&same, &on) > total(&same, &off));
        assert_eq!(total(&other, &on).to_bits(), total(&other, &off).to_bits());
        assert_eq!(total(&far, &on).to_bits(), total(&far, &off).to_bits());
    }

    #[test]
    fn the_first_rows_after_a_rest_cost_more() {
        // 4K: a stream, a 2 s rest, the same stream again; with REENTRY on, the chart costs more, and a gapless stream of the
        // same notes gains only its first row
        let stream: Vec<(f64, f64, u8)> = (0..16).map(|i| (1000.0 + 125.0 * i as f64, 1000.0 + 125.0 * i as f64, (i % 4) as u8)).collect();
        let rest: Vec<(f64, f64, u8)> = stream.iter().chain(stream.iter().map(|n| (n.0 + 4000.0, n.1 + 4000.0, n.2)).collect::<Vec<_>>().iter()).copied().collect();
        let mut on = Knobs::default();
        on.REENTRY = 1.0;
        let off = Knobs::default();
        let gain = |n: &[(f64, f64, u8)]| total(n, &on) / total(n, &off);
        assert!(gain(&rest) > gain(&stream) && gain(&stream) > 1.0, "{} {}", gain(&rest), gain(&stream));
    }

    #[test]
    fn a_long_holds_head_costs_more() {
        // 4K: the same three presses as taps, as 0.2 s holds (under the .25 s floor) and as 1 s holds
        let notes = |len: f64| [(1000.0, 1000.0 + len, 0u8), (2500.0, 2500.0 + len, 1), (4000.0, 4000.0 + len, 2)];
        let mut on = Knobs::default();
        on.LN_HEAD = 1.0;
        let off = Knobs::default();
        assert_eq!(total(&notes(0.0), &on).to_bits(), total(&notes(0.0), &off).to_bits());
        assert_eq!(total(&notes(200.0), &on).to_bits(), total(&notes(200.0), &off).to_bits());
        assert!(total(&notes(1000.0), &on) > total(&notes(1000.0), &off));
    }

    #[test]
    fn middle_ring_bursts_follow_the_sign_of_fing_burst() {
        // left hand, middle (column 0) and index (column 1) trilled at 8 notes/s: every middle press has others in its second
        let trill: Vec<(f64, f64, u8)> = (0..200).map(|i| { let t = 1000.0 + 125.0 * i as f64; (t, t, (i % 2) as u8) }).collect();
        let at = |w: f64| total(&trill, &Knobs { FING_BURST: w, ..Knobs::default() });
        assert!(at(0.5) > at(0.0) && at(-0.5) < at(0.0));
    }

    #[test]
    fn a_sparse_chart_gains_on_a_dense_one() {
        let stream = |ms: f64| -> Vec<(f64, f64, u8)> { (0..200).map(|i| { let t = 1000.0 + ms * i as f64; (t, t, (i % 4) as u8) }).collect() };
        let (dense, sparse) = (stream(100.0), stream(400.0));
        let ratio = |k: &Knobs| total(&sparse, k) / total(&dense, k);
        assert!(ratio(&Knobs { GAP_W: 0.5, ..Knobs::default() }) > 1.1 * ratio(&Knobs::default()));
    }

    #[test]
    fn an_unpredictable_pattern_costs_more() {
        // the same 8 notes/s stream: a 1-2-3-4 loop against a scrambled order (an LCG over the columns)
        let notes = |col: &dyn Fn(usize) -> u8| -> Vec<(f64, f64, u8)> { (0..400).map(|i| { let t = 1000.0 + 125.0 * i as f64; (t, t, col(i)) }).collect() };
        let (looped, mixed) = (notes(&|i| (i % 4) as u8), notes(&|i| ((i * 2654435761usize) >> 13 & 3) as u8));
        let ratio = |k: &Knobs| total(&mixed, k) / total(&looped, k);
        let on = Knobs { SURP_W: 1.0, ..Knobs::default() };
        assert!(ratio(&on) > 1.05 * ratio(&Knobs::default()), "{} {}", ratio(&on), ratio(&Knobs::default()));
        // two-hand rows, the left hand looping, the right scrambled: each hand read on its own is the more predictable
        let rows: Vec<(f64, f64, u8)> = (0..400).flat_map(|i| { let t = 1000.0 + 125.0 * i as f64; [(t, t, (i % 2) as u8), (t, t, 2 + ((i * 2654435761usize) >> 13 & 1) as u8)] }).collect();
        let hand = Knobs { SURP_HAND: 1.0, ..on };
        assert!(total(&rows, &hand) < total(&rows, &on), "{} {}", total(&rows, &hand), total(&rows, &on));
    }

    #[test]
    fn busy_hands_cost_more_on_wide_keymodes_and_less_on_narrow_ones() {
        // both hands in every row, 10 rows/s (a jumptrill): over HROW_R hand rows/s, ln(keys/7) sets the sign
        let jt = |keys: u8| -> Vec<(f64, f64, u8)> { (0..300).flat_map(|i| { let t = 1000.0 + 100.0 * i as f64; let c = (i % 2) as u8; [(t, t, c), (t, t, keys / 2 + c)] }).collect() };
        let on = Knobs { HROW_W: 0.5, ..Knobs::default() };
        let off = Knobs::default();
        assert!(total_k(10, &jt(10), &on) > total_k(10, &jt(10), &off));
        assert!(total_k(4, &jt(4), &on) < total_k(4, &jt(4), &off));
        assert_eq!(total_k(7, &jt(7), &on).to_bits(), total_k(7, &jt(7), &off).to_bits());
    }

    #[test]
    fn a_hole_walking_inside_a_hand_strains_more_than_one_alternating_hands() {
        // 7K at 8 rows/s: st_3's hole walking through the left hand against x-Aria's hole alternating between the hands (each
        // hand a 2-cycle), and a repeated full chord that never switches
        let chart = |shape: &dyn Fn(usize) -> u32| -> Vec<(f64, f64, u8)> {
            (0..200).flat_map(|i| { let (m, t) = (shape(i), 1000.0 + 125.0 * i as f64); (0..7u8).filter(move |c| m >> c & 1 == 1).map(move |c| (t, t, c)) }).collect()
        };
        let (walk, alternate, full) = (chart(&|i| 0x7f & !(1 << (i % 4))), chart(&|i| 0x7f & !(if i % 2 == 0 { 2 } else { 32 })), chart(&|_| 0x7f));
        let on = Knobs { W_MIX: 2.0, MIX_V: 6.0, SW_REC: 0.3, SW_KEEP: 0.5, SW_CYCLE: 0.3, SW_SHARE: 1.0, SW_RET: 0.0, SW_POW: 1.0, ..Knobs::default() };
        let gain = |n: &[(f64, f64, u8)]| 1.0 + run_k(7, n, &on).mix; // the strain is the run's lift (`Run::mix`, applied after the families fit)
        assert!(gain(&walk) > gain(&alternate) * 1.05, "walk {} alternate {}", gain(&walk), gain(&alternate));
        assert_eq!(gain(&full), 1.0);
    }

    #[test]
    fn switching_kept_up_strains_the_hand_more_the_longer_it_lasts() {
        // 7K at 8 rows/s: a hole walking through the left hand for 10 s against the same for 60 s (st_3 1.10×: the loss of each third
        // of the song .036 → .103 → .150 on the same pattern); strain over ~60 s
        let walk = |secs: f64| -> Vec<(f64, f64, u8)> {
            (0..(secs * 8.0) as usize).flat_map(|i| { let (m, t) = (0x7fu32 & !(1 << (i % 4)), 1000.0 + 125.0 * i as f64); (0..7u8).filter(move |c| m >> c & 1 == 1).map(move |c| (t, t, c)) }).collect()
        };
        let on = Knobs { W_MIX: 2.0, MIX_V: 6.0, SW_REC: 60.0, SW_SHARE: 1.0, SW_RET: 0.0, SW_POW: 1.0, ..Knobs::default() };
        let per_note = |n: &[(f64, f64, u8)]| run_k(7, n, &on).mix;
        assert!(per_note(&walk(60.0)) > 2.0 * per_note(&walk(10.0)), "{} {}", per_note(&walk(60.0)), per_note(&walk(10.0)));
    }

    #[test]
    fn a_hole_walking_one_way_strains_more_than_one_jumping() {
        // 7K at 8 rows/s, the left hand's hole on the same four columns: in order (0 1 2 3 …) against jumping (0 2 1 3 …)
        let chart = |order: [u32; 4]| -> Vec<(f64, f64, u8)> {
            (0..240).flat_map(|i| { let (m, t) = (0x7fu32 & !(1 << order[i % 4]), 1000.0 + 125.0 * i as f64); (0..7u8).filter(move |c| m >> c & 1 == 1).map(move |c| (t, t, c)) }).collect()
        };
        let k = Knobs { W_MIX: 2.0, MIX_V: 6.0, SW_REC: 10.0, SW_WALK: 2.0, SW_SHARE: 1.0, SW_RET: 0.0, SW_POW: 1.0, ..Knobs::default() };
        let gain = |n: &[(f64, f64, u8)]| (1.0 + run_k(7, n, &k).mix) / (1.0 + run_k(7, n, &Knobs { SW_WALK: 1.0, ..k }).mix);
        assert!(gain(&chart([0, 1, 2, 3])) > gain(&chart([0, 2, 1, 3])) * 1.02);
    }

    #[test]
    fn hole_walk_share_counts_walking_hole_moves() {
        let rows = |order: [u32; 4]| -> Vec<Row> { (0..40).map(|i| Row { t: i as f64 * 0.125, mask: 0x7f & !(1 << order[i % 4]), start: 0, end: 0 }).collect() };
        let hm = hand_masks(7, true);
        assert!((hole_walk_share(&rows([0, 1, 2, 3]), hm) - 0.5).abs() < 0.05); // per cycle 1→2 and 2→3 walk, 0→1 follows a jump, 3→0 jumps
        assert_eq!(hole_walk_share(&rows([0, 2, 1, 3]), hm), 0.0);
    }

    #[test]
    fn a_hand_rest_resets_the_switch_strain() {
        // 7K, the left hand's hole walking at 8 rows/s for 30 s, a 1 s rest of the whole chart, then 30 s more: past SW_BREAK the
        // second half starts from no strain (user: "if a hand gets a break in chordjacks then strain must go down/reset")
        let walk: Vec<(f64, f64, u8)> = (0..480).flat_map(|i| {
            let (m, t) = (0x7fu32 & !(1 << (i % 4)), 1000.0 + 125.0 * i as f64 + if i >= 240 { 1000.0 } else { 0.0 });
            (0..7u8).filter(move |c| m >> c & 1 == 1).map(move |c| (t, t, c))
        }).collect();
        let on = Knobs { W_MIX: 2.0, MIX_V: 6.0, SW_REC: 60.0, SW_SHARE: 1.0, SW_RET: 0.0, SW_POW: 1.0, ..Knobs::default() };
        assert!(run_k(7, &walk, &Knobs { SW_BREAK: 0.5, ..on }).mix < run_k(7, &walk, &on).mix);
    }

    #[test]
    fn the_return_rule_strains_an_unpredictable_hole_out_of_a_repeated_chord() {
        // 7K at 8 rows/s, a full chord twice (the lock), then two rows with one hole each in the left hand (the first hole's finger
        // returns in the second row): holes placed by a scramble, the same two holes every time, or none
        let chart = |hole: &dyn Fn(usize) -> Option<u32>| -> Vec<(f64, f64, u8)> { (0..480).flat_map(|i| {
            let (m, t) = (0x7fu32 & !hole(i).map_or(0, |c| 1 << c), 1000.0 + 125.0 * i as f64);
            (0..7u8).filter(move |c| m >> c & 1 == 1).map(move |c| (t, t, c))
        }).collect() };
        let scramble = |i: usize| -> Option<u32> {
            let a = (i / 4 * 7 + i / 4 * i / 4 * 3) / 5 % 3;
            match i % 4 { 2 => Some(a as u32), 3 => Some(((a + 1 + i / 4 % 2) % 3) as u32), _ => None }
        };
        let fixed = |i: usize| -> Option<u32> { match i % 4 { 2 => Some(1), 3 => Some(2), _ => None } };
        let (moving, cycle, held) = (chart(&scramble), chart(&fixed), chart(&|_| None));
        let on = Knobs { W_MIX: 4.0, MIX_V: 5.0, SW_SHARE: 0.0, SW_RET: 1.0, SW_REC: 8.0, ..Knobs::default() };
        let off = Knobs { SW_RET: 0.0, ..on };
        // the lift (applied after the families fit, `mix_factor`): largest on the scramble, none on the held chord or with the rule off;
        // the demand itself carries none of it
        let lift = |n: &[(f64, f64, u8)], k: &Knobs| run_k(7, n, k).mix;
        let (m, c, h) = (lift(&moving, &on), lift(&cycle, &on), lift(&held, &on));
        assert!(m > c + 0.01 && c >= h && h == 0.0 && lift(&moving, &off) == 0.0, "moving {m} cycle {c} held {h}");
        assert_eq!(total_k(7, &moving, &on).to_bits(), total_k(7, &moving, &off).to_bits());
    }

    #[test]
    fn a_near_chord_costs_more_than_a_chord() {
        // 4K, one hand: two notes 20 ms apart (a flam) vs the same notes as a chord vs 200 ms apart
        let pair = |d: f64| [(800.0, 800.0, 1u8), (1000.0, 1000.0, 0), (1000.0 + d, 1000.0 + d, 1), (1500.0, 1500.0, 0)];
        let mut on = Knobs::default();
        on.W_FLAMT = 1.0;
        let off = Knobs::default();
        assert!(total(&pair(20.0), &on) > total(&pair(20.0), &off));
        assert_eq!(total(&pair(0.0), &on).to_bits(), total(&pair(0.0), &off).to_bits());
        assert_eq!(total(&pair(200.0), &on).to_bits(), total(&pair(200.0), &off).to_bits());
    }

    #[test]
    fn middle_and_ring_fingers_and_the_left_hand_cost_more() {
        let mut k = Knobs::default();
        assert!((0..10).all(|c| finger_factor(10, c, &k) == 1.0));
        (k.FING_MR, k.W_LEFT) = (1.0, 0.5);
        let f = |keys: usize| (0..keys).map(|c| finger_factor(keys, c, &k)).collect::<Vec<_>>();
        // 4K: middle index | index middle
        assert_eq!(f(4), [3.0, 1.5, 1.0, 2.0]);
        // 7K: ring middle index | thumb | index middle ring
        assert_eq!(f(7), [3.0, 3.0, 1.5, 1.0, 1.0, 2.0, 2.0]);
        // 10K: pinky ring middle index thumb | thumb index middle ring pinky
        assert_eq!(f(10), [1.5, 3.0, 3.0, 1.5, 1.5, 1.0, 1.0, 2.0, 2.0, 1.0]);
    }
}
