//! The accuracy predictor: base_of, chart affinity, shape, warm-up and session form for one or many (chart, rate).
use crate::choices::{Choice, Choices, Metadata, Proposal};
use crate::personal::Fit;
use crate::warmup::Model;
use ms_calc::background::background_map;
use ms_calc::val::{Dict, Val};
use serde_json::Value;
use std::collections::HashMap as StdMap;
use std::hash::BuildHasherDefault;
use std::sync::{Arc, OnceLock};

pub use ms_calc::val::Fx;

/// The accuracy targets of a tab (user 2026-12-10), model units: the main one, and the keymodes' and the Skills
/// playlist's skills' own. Each is one value (low = high) or a range. Each chart is scored once, at its own target.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Targets {
    pub main: (f64, f64),
    pub keys: StdMap<i64, (f64, f64)>,
    pub skills: StdMap<String, (f64, f64)>, // unscoped skill keys, as `Choice::matched`
    pub salt: u64,                          // a range's draws: the same chart gets the same target until it changes
}

impl Targets {
    pub fn one(target: f64) -> Targets {
        Targets { main: (target, target), ..Targets::default() }
    }

    /// A chart's range: its keymode's own, else the main one; when its skill (`skill`: the picked one it is listed for, its
    /// tag, `Choice::matched`'s first) has its own, averaged with that (user 2026-12-10: "Average"; the main one too, user
    /// 2026-12-12), each end on its own. Only that skill: a 4K vibro-pack chart led by Chordjack took Vibro's 91 % into an average under its
    /// Chordjack tag (user 2026-12-11).
    pub fn range(&self, keys: i64, skill: Option<&str>) -> (f64, f64) {
        let mean = |a: (f64, f64), b: (f64, f64)| ((a.0 + b.0) / 2., (a.1 + b.1) / 2.);
        let key = self.keys.get(&keys).copied().unwrap_or(self.main);
        skill.and_then(|s| self.skills.get(s)).map_or(key, |&own| mean(key, own))
    }

    /// A chart's target: inside a range, a draw of its own (by chart and salt), so the list holds maps for every part of it.
    pub fn for_chart(&self, keys: i64, skill: Option<&str>, sha: &str) -> f64 {
        let (lo, hi) = self.range(keys, skill);
        if hi <= lo {
            return lo;
        }
        let h = sha.bytes().fold(0xcbf2_9ce4_8422_2325u64 ^ self.salt, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        let h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd); // FNV-1a, then a murmur3 finish: its high bits barely move otherwise
        let h = h ^ (h >> 33);
        lo + (hi - lo) * ((h >> 11) as f64 / (1u64 << 53) as f64)
    }

    /// Every target a keymode's charts can get: its lowest and highest.
    pub fn span(&self, keys: i64) -> (f64, f64) {
        let mut out = self.range(keys, None);
        for s in self.skills.keys() {
            let r = self.range(keys, Some(s));
            out = (out.0.min(r.0), out.1.max(r.1));
        }
        out
    }
}

pub type HashMap<K, V> = StdMap<K, V, BuildHasherDefault<Fx>>;

pub type Res<T> = Result<T, String>;

pub(crate) fn err(m: &str) -> String {
    m.to_string()
}

/// {int keys: value} with the Python `.get(k, d[0])` fallback kept apart.
#[derive(Clone, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ByKeys<T> {
    pub map: HashMap<i64, T>,
}

impl<T> ByKeys<T> {
    pub fn get(&self, k: i64) -> Option<&T> {
        self.map.get(&k)
    }
}

impl<T> FromIterator<(i64, T)> for ByKeys<T> {
    fn from_iter<I: IntoIterator<Item = (i64, T)>>(i: I) -> Self {
        ByKeys { map: i.into_iter().collect() }
    }
}

/// recommend._interp: np.interp for one scalar on a short sorted list.
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let i = xs.partition_point(|&v| v <= x);
    if i == 0 {
        return ys[0];
    }
    if i == xs.len() {
        return ys[ys.len() - 1];
    }
    let (x0, x1) = (xs[i - 1], xs[i]);
    if x1 > x0 {
        ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0)
    } else {
        ys[i]
    }
}

#[derive(Clone, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Pop {
    pub slope: ByKeys<f64>,
    pub window: ByKeys<f64>,
    pub curve: ByKeys<f64>,
    pub knee: f64,
    pub mb: HashMap<i64, (f64, f64)>,
    pub mbr: HashMap<i64, Vec<(f64, f64, f64)>>, // b → [(log rate, effect, n)] in VARIANTS order
    pub tau2: f64,
    pub kappa: f64,
    pub gap: ByKeys<Vec<(usize, Vec<f64>)>>, // keys → [(GAP_SHARE_PARTS index, coefficients)]
    pub share_mean: ByKeys<Vec<f64>>,         // keys → mean share per part
}


impl Pop {
    pub fn slope(&self, k: i64) -> f64 {
        *self.slope.get(k).or(self.slope.get(0)).unwrap_or(&0.)
    }
    pub fn curve(&self, k: i64) -> f64 {
        *self.curve.get(k).or(self.curve.get(0)).unwrap_or(&0.)
    }
}

/// warmup.Model parameters of one keymode.
#[derive(Clone, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Mode {
    pub tau: f64,
    pub log_rate: bool,
    pub amplitudes: Vec<f64>,
    pub session: f64,
    pub session_tau: f64,   // minutes of clock time: how fast the session warm-up fades
    pub fatigue: f64,       // per hour of played load past the onset
    pub fatigue_tau: f64,   // minutes: how fast played load recovers
    pub fatigue_onset: f64, // minutes of load before it costs
}

/// warmup.score_rate_slope's inputs: the population's slope/curve/knee and the learned rate elasticities.
#[derive(Clone, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Slopes {
    pub slope: ByKeys<f64>,
    pub curve: ByKeys<f64>,
    pub knee: f64,
    pub elasticities: HashMap<i64, (f64, Vec<Option<f64>>)>, // keys → (keymode response, per family)
}

impl Slopes {
    /// The population's slope, curve and knee and warmup.rate_elasticities' {"<keys>": v, "<keys>:<family>": v}.
    pub fn new(slope: ByKeys<f64>, curve: ByKeys<f64>, knee: f64, flat: &StdMap<String, f64>, fams: &[String]) -> Slopes {
        let mut elasticities: HashMap<i64, (f64, Vec<Option<f64>>)> = HashMap::default();
        for (key, &v) in flat {
            let (k, fam) = key.split_once(':').map_or((key.as_str(), None), |(k, f)| (k, Some(f)));
            let Ok(k) = k.parse::<i64>() else { continue };
            let e = elasticities.entry(k).or_insert((f64::NAN, vec![None; fams.len()]));
            match fam {
                None => e.0 = v,
                Some(f) => if let Some(i) = fams.iter().position(|x| x == f) { e.1[i] = Some(v) },
            }
        }
        Slopes { slope, curve, knee, elasticities }
    }

    /// warmup.rate_elasticity: the family-weight blend of measured chart-rate responses.
    pub fn elasticity(&self, f: &Feats, weights: &[f64]) -> f64 {
        let (default, by_family) = match self.elasticities.get(&f.keys) {
            Some((d, fams)) => (if d.is_nan() { 1. } else { *d }, Some(fams)),
            None => (1., None),
        };
        let mut total = 0.;
        for (i, &w) in weights.iter().enumerate() {
            if w != 0. {
                total += w * by_family.and_then(|f| f[i]).unwrap_or(default);
            }
        }
        total
    }

    /// warmup.score_rate_slope
    pub fn physical(&self, f: &Feats, weights: &[f64]) -> f64 {
        let k = f.keys;
        let mut slope = *self.slope.get(k).or(self.slope.get(0)).unwrap_or(&2.);
        let curve = *self.curve.get(k).or(self.curve.get(0)).unwrap_or(&0.);
        slope += 2. * curve * (f.overall.max(0.05) / self.knee).ln().max(0.);
        (slope * self.elasticity(f, weights)).clamp(1., 8.)
    }
}

/// Skill names, warmup families, gap parts and knots (consts.json).
#[derive(Clone)]
pub struct Consts {
    pub gap_part_names: Vec<String>,
    pub names: Vec<String>,
    pub families: Vec<String>,    // warmup.FAMILIES
    pub members: Vec<(String, Vec<String>)>, // warmup.MEMBERS in order
    gap_parts: Vec<Vec<String>>,         // recdata.GAP_SHARE_PARTS members; empty = "all"
    pub gap_knots: Vec<f64>, // the population's gap curve knots (ln rating − level), clamped at the ends
    gap_shared: i64,
    gap_borrow: Vec<i64>,
    recent_families: Vec<String>,
    geometry: Vec<usize>,
    dominant_skip: Vec<String>,
    // derived: skill name → index into names, and per-name lookups
    pub idx: HashMap<String, usize>,
    fam_of: Vec<usize>,
    skip: Vec<bool>,
    member_idx: Vec<(usize, Vec<usize>)>, // family index → member skill indices (family_weights; no technical)
    gap_idx: Vec<Vec<usize>>,
    recent_idx: Vec<usize>,
}


impl Consts {

    /// A chart's share of gap part `p` (`gap_part_names` order, as `population::Variant` reads the pack): the strongest
    /// member skill (capped at 1), 1 for "all", the note model's `note_far` for "shape" (NaN unread), `arm_share` for "arm".
    pub fn part_share(&self, f: &Feats, p: usize) -> f64 {
        let members = &self.gap_idx[p];
        match self.gap_part_names[p].as_str() {
            "shape" => f.shape,
            "arm" => f.arm,
            _ if members.is_empty() => 1.,
            _ => members.iter().map(|&x| f.sk[x]).fold(0., f64::max).min(1.),
        }
    }

    /// `standard`, made once: what a saved model reads its constants from.
    pub fn shared() -> Arc<Consts> {
        static C: std::sync::OnceLock<Arc<Consts>> = std::sync::OnceLock::new();
        C.get_or_init(|| Arc::new(Consts::standard())).clone()
    }

    pub fn standard() -> Consts {
        let v: Value = serde_json::from_str(include_str!("consts.json")).expect("consts.json");
        let strings = |x: &Value| -> Vec<String> { x.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect() };
        Consts {
            gap_part_names: strings(&v["gap_part_names"]),
            names: strings(&v["names"]),
            families: strings(&v["families"]),
            members: v["members"].as_array().unwrap().iter().map(|m| (m[0].as_str().unwrap().to_string(), strings(&m[1]))).collect(),
            gap_parts: v["gap_parts"].as_array().unwrap().iter().map(strings).collect(),
            gap_knots: v["gap_knots"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect(),
            gap_shared: v["gap_shared"].as_i64().unwrap(),
            gap_borrow: v["gap_borrow"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect(),
            recent_families: strings(&v["recent_families"]),
            geometry: v["geometry"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
            dominant_skip: strings(&v["dominant_skip"]),
            idx: HashMap::default(),
            fam_of: Vec::new(),
            skip: Vec::new(),
            member_idx: Vec::new(),
            gap_idx: Vec::new(),
            recent_idx: Vec::new(),
        }
        .derive()
        .expect("consts.json names")
    }

    /// warmup.family(skill) as a FAMILIES index.
    /// A vibro chart: mashed, so its rating says nothing about rice, jacks or the keymode's Level. The user's 4K plays were
    /// mostly vibro packs rated 11–19★ at ~90 %, which read as a Delta 4K player and chordjack as the best skill (user
    /// 2026-11-10: "never anywhere near delta"). The dan label's note rule, not the calc's vibro share: sk vibro ≥ .4 also
    /// took REFORM Iota/Kappa and Delta–Eta songs, hard rice with vibro sections (user 2026-11-11).
    pub fn vibro_chart(&self, f: &Feats) -> bool {
        ms_calc::structure::vibro_only(&ms_calc::structure::Vibro { share: f.vibro.0, speed: 0., rest: f.vibro.1, rating: 0. })
    }

    pub fn family(&self, skill: &str) -> usize {
        let name = self.members.iter().find(|(_, m)| m.iter().any(|x| x == skill)).map(|(k, _)| k.as_str())
            .unwrap_or(if self.families.iter().any(|x| x == skill) { skill } else { "rice" });
        self.families.iter().position(|x| x == name).unwrap()
    }

    /// warmup.dominant(f)
    pub fn dominant(&self, f: &Feats) -> usize {
        f.dom
    }

    /// Strongest non-descriptive skill's family, first of equals in dict order ('rice' without one).
    fn pick_dominant(&self, order: impl Iterator<Item = (f64, usize, bool)>) -> usize {
        let mut best: Option<(usize, f64)> = None;
        for (v, fam, descriptive) in order {
            if !descriptive && best.is_none_or(|b| v > b.1) {
                best = Some((fam, v));
            }
        }
        best.map_or_else(|| self.family("rice"), |b| b.0)
    }

    /// recommend.zvec
    pub fn zvec(&self, f: &Feats, mu: f64) -> Vec<f64> {
        let load = f.z_tail[2];
        let near_limit = 1. / (1. + (-20f64).max(20f64.min(-2. * (mu + 3.2))).exp());
        let mut z = f.sk.clone();
        z.extend_from_slice(&f.z_tail);
        z.push(f.width.max(0.).sqrt() * load);
        match &f.geometry {
            Some(g) => z.extend_from_slice(g),
            None => z.extend(std::iter::repeat_n(0., self.geometry.len())),
        }
        z.push(load * near_limit);
        z
    }

    /// warmup.family_weights(f) as a weight per FAMILIES index.
    pub fn family_weights(&self, f: &Feats) -> Vec<f64> {
        let n = self.families.len();
        let mut w = vec![0.; n];
        let mut total = 0.;
        for (fam, members) in &self.member_idx {
            let m = members.iter().map(|&x| f.sk[x].max(0.)).fold(0., f64::max);
            w[*fam] = m * m;
            total += m * m;
        }
        if total != 0. {
            w.iter_mut().for_each(|x| *x /= total);
        } else {
            w = vec![0.; n];
            w[self.dominant(f)] = 1.;
        }
        w
    }

    /// These constants with other gap curve knots (`calib pattern_scan CONFIG@KNOTS`).
    pub fn with_gap_knots(&self, knots: Vec<f64>) -> Consts {
        Consts { gap_knots: knots, ..self.clone() }
    }

    /// recommend.recent_vec
    pub fn recent_vec(&self, f: &Feats) -> Vec<f64> {
        let mut v: Vec<f64> = self.recent_idx.iter().map(|&i| f.sk[i]).collect();
        v.push((v[v.len() - 1] - 0.7).max(0.));
        v
    }

    fn derive(mut self) -> Res<Consts> {
        self.idx = self.names.iter().enumerate().map(|(i, n)| (n.clone(), i)).collect();
        let at = |c: &Consts, n: &str| c.idx.get(n).copied().ok_or_else(|| err(&format!("{n} is not a skill name")));
        self.fam_of = self.names.iter().map(|n| self.family(n)).collect();
        self.skip = self.names.iter().map(|n| self.dominant_skip.contains(n)).collect();
        let mut member_idx = Vec::new();
        for (name, members) in &self.members {
            if name != "technical" {
                let fam = self.families.iter().position(|x| x == name).ok_or_else(|| err(name))?;
                member_idx.push((fam, members.iter().map(|m| at(&self, m)).collect::<Res<Vec<_>>>()?));
            }
        }
        self.member_idx = member_idx;
        self.gap_idx = self.gap_parts.iter().map(|m| m.iter().map(|x| at(&self, x)).collect()).collect::<Res<_>>()?;
        self.recent_idx = self.recent_families.iter().map(|x| at(&self, x)).collect::<Res<_>>()?;
        Ok(self)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct PredModel {
    #[serde(skip, default = "Consts::shared")]
    pub c: Arc<Consts>,
    pub pop: Arc<Pop>,
    pub levels: HashMap<i64, f64>,
    pub level: HashMap<i64, (f64, f64, f64)>, // keys → (level, level var, attempt sd)
    pub glob: f64,
    pub sd_all: f64,
    pub shape: HashMap<i64, (Vec<f64>, Vec<f64>, Vec<f64>)>, // keys → (zmean, zscale, beta)
    /// keys → (centre ln rating, personal steepness): log miss per ln rating beyond the population curve
    pub steep: HashMap<i64, (f64, f64)>,
    pub far: HashMap<i64, (f64, f64)>, // `Fit::far`
    pub centre: HashMap<i64, f64>, // `Fit::centre`
    pub recent: HashMap<i64, (Vec<f64>, Vec<f64>, Vec<f64>)>,
    pub convert: HashMap<i64, (f64, f64)>, // `Fit::convert`
    pub converts: Arc<std::collections::HashSet<String>>, // chart keys a keymode converter made (`ms_rec::evidence::Rows::converts`)
    pub aff: HashMap<String, (f64, f64)>,
    pub rate_aff: HashMap<String, (Vec<f64>, Vec<f64>, Vec<f64>)>, // chart → (log rates, values, counts)
    pub rate_support: HashMap<String, (f64, f64)>,
    pub rate_bandwidth: ByKeys<f64>,
    pub tau2_c: f64,
    pub kap_c: f64,
    pub shown: (f64, f64),
    pub judged_ln: f64, // added to log(1 − shown accuracy) per LN share: the client judges holds as stable does, 0 on lazer
    pub retry: f64,
    pub reading: crate::personal::Reading,
    pub plays: HashMap<String, crate::personal::Read>,
    pub sd_att: HashMap<i64, f64>,
    // warmup.Model
    pub slopes: Arc<Slopes>,
    pub modes: ByKeys<Mode>,
    pub fallback: Mode,
    /// Vibro charts are mashed, so they get their own personal fit (user 2026-11-14: "can't vibro charts have their own
    /// personal vibro fit"): own level on them and their own chart memory; `personal` reads a vibro chart from it.
    pub vibro: Option<Arc<PredModel>>,
    /// The player's vibro speed (`vibro_pace`): vibro offers stay within VIBRO_PACE of it.
    pub vibro_pace: Option<f64>,
}

/// A vibro offer's speed as shares of the player's vibro speed: slowest, fastest.
pub const VIBRO_PACE: (f64, f64) = (0.96, 1.04);


/// The player's vibro speed: median same-column hits/s of their last 30 vibro plays (5 at least), at the played rate.
pub fn vibro_pace(plays: &[(f64, f64)]) -> Option<f64> {
    let mut recent: Vec<(f64, f64)> = plays.iter().copied().filter(|p| p.1 > 0.).collect();
    recent.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut speeds: Vec<f64> = recent.into_iter().take(30).map(|p| p.1).collect();
    speeds.sort_by(f64::total_cmp);
    (speeds.len() >= 5).then(|| speeds[speeds.len() / 2])
}

/// One chart of a builder request.
#[derive(Clone)]
pub struct ScoreJob {
    pub sha: String,
    pub key: String,          // chart identity: md5, else sha256
    pub bid: Option<i64>,
    pub md5: String,
    pub keys: i64,
    pub installed: bool,
    pub playcount: f64,
    pub convert: bool,
    pub source_web: bool, // a convert whose source is a website chart
}

impl PredModel {
    /// A population-only model: `base_of` for many plays.
    pub fn population(c: Arc<Consts>, pop: Arc<Pop>) -> PredModel {
        PredModel { c, pop, levels: HashMap::default(), level: HashMap::default(), glob: 0., sd_all: 0., shape: HashMap::default(), steep: HashMap::default(), far: HashMap::default(), centre: HashMap::default(),
                    recent: HashMap::default(), convert: HashMap::default(), converts: Arc::default(), aff: HashMap::default(), rate_aff: HashMap::default(), rate_support: HashMap::default(),
                    rate_bandwidth: [(0, 1.)].into_iter().collect(), tau2_c: 0., kap_c: 1., shown: (0., 1.), judged_ln: 0., retry: 0., reading: Default::default(), plays: HashMap::default(),
                    sd_att: HashMap::default(), slopes: Arc::new(Slopes::default()), modes: ByKeys::default(),
                    fallback: Mode { tau: 8., log_rate: false, amplitudes: Vec::new(), ..Mode::default() }, vibro: None, vibro_pace: None }
    }

    /// A fitted Personal and its warm-up model.
    pub fn fitted(c: Arc<Consts>, pop: Arc<Pop>, levels: HashMap<i64, f64>, fit: &Fit, warmup: &Model, shown: (f64, f64), judged_ln: f64) -> PredModel {
        let level = fit.level.iter().map(|(&k, &l)| (k, (l, fit.level_var[&k], fit.sd_att.get(&k).copied().unwrap_or(fit.sd_all)))).collect();
        let shape = fit.beta.iter().map(|(&k, b)| (k, (fit.zmean[&k].clone(), fit.zscale[&k].clone(), b.clone()))).collect();
        let rate_aff = fit.rate_aff.iter().map(|(c, a)| {
            (c.clone(), (a.iter().map(|x| x.0.ln()).collect(), a.iter().map(|x| x.1).collect(), a.iter().map(|x| x.2).collect()))
        }).collect();
        PredModel { c, pop, levels, level, glob: fit.glob, sd_all: fit.sd_all, shape, steep: fit.steep.clone(), far: fit.far.clone(), centre: fit.centre.clone(), recent: fit.recent.clone(), convert: fit.convert.clone(), converts: Arc::default(), aff: fit.aff.clone(), rate_aff,
                    rate_support: fit.rate_support.clone(), rate_bandwidth: fit.rate_bandwidth.iter().map(|(&k, &v)| (k, v)).collect(), tau2_c: fit.tau2_c,
                    kap_c: fit.kap_c, shown, judged_ln, retry: fit.retry, reading: fit.reading, plays: fit.plays.clone(), sd_att: fit.sd_att.clone(), slopes: Arc::new(warmup.slopes.clone()),
                    modes: warmup.modes.iter().map(|(&k, v)| (k, v.clone())).collect(), fallback: warmup.fallback.clone(), vibro: None, vibro_pace: None }
    }

    /// nps.candidates_from's scoring of `jobs` into the request's Choices. `store` keeps the charts' features read
    /// across calls; its owner drops a chart whenever the chart's analyses change.
    #[allow(clippy::too_many_arguments)]
    pub fn score_into(&self, choices: &mut Choices, session: &PredSession, store: &FeatStore, jobs: &[ScoreJob],
                      selected: &[String], tuning: &crate::skills::Tuning, targets: &Targets, rates: (f64, f64), skills: bool, preference: bool, nps_weight: f64, now: f64) -> Res<()> {
        let wants_special = [0, 1].map(|t| crate::skills::wants_special(selected, t));
        let ctx = Ctx { target: targets.main.0, rates, warm: session.warm, skills, wants_special, learned: false, preference, version: store.version, nps_weight };
        let trees = &store.packer.trees;
        let ready = store.picked.clone().filter(|p| p.skills == selected && p.tuning == *tuning);
        let kept = ready.is_some();
        let picked = ready.unwrap_or_else(|| Arc::new(Picked::new(trees, selected, tuning)));
        let picks = Picks { picked: &picked, kept, fits: store.fits(self), trees };
        static EMPTY: Vec<Slot> = Vec::new();
        let parts: Vec<&[ScoreJob]> = jobs.chunks(64).collect();
        let scored = background_map(&parts, score_threads(), |part| Ok(part.iter().map(|j| {
            let slots = store.charts.get(&j.sha).unwrap_or(&EMPTY);
            // The picked skills a chart matches, strongest first, read once from its first analysed rate: its tag, its share slot
            // and its target follow the first (user 2026-12-11: a vibro target averaged into a chart tagged Chordjack).
            let first = slots.iter().find(|s| s.feats.is_some()).map(|s| picks.of(s));
            let skill = |i: u8| &picked.included[crate::skills::tree_index(j.keys)][usize::from(i)];
            let lead = first.as_ref().and_then(|p| p.matched.first()).map(|&i| skill(i).as_str());
            // each chart at its own target: its keymode's and its lead skill's (`Targets::range`)
            let target = targets.for_chart(j.keys, lead.filter(|_| skills), &j.sha);
            let r = self.score_chart(&Ctx { target, ..ctx }, &picks, slots, &j.key, j.bid, session)?;
            let slotted = lead.is_some();
            let Some((best, prop, p, learning)) = r else { return Ok((None, None)) };
            let choice = match (best, p) {
                (Some((rate, value)), Some(p)) => {
                    let s = slots.iter().find(|x| x.offer.rate == rate).ok_or_else(|| "an analysed rate left the store".to_string())?;
                    let kept = Some(&s.facts[usize::from(skills)]).filter(|_| picks.kept && picks.fits);
                    let facts = match kept.and_then(OnceLock::get) {
                        Some(f) => f.clone(),
                        None => {
                            let e = s.entry().ok_or_else(|| "a stored rate is unreadable".to_string())?;
                            let feats = e.feats.as_ref().unwrap();
                            let t = usize::from(feats.keys != 4);
                            let f = Arc::new(Metadata {
                                practice: if skills { e.skill.as_ref().map_or_else(String::new, |s| s.describe(&picked.sel[t], &trees[t])) } else { String::new() },
                                group: groups()[self.group(feats)].0.to_string(), nps: e.offer.nps, length: e.offer.play_span.unwrap_or(0.) / rate,
                                family: e.family, description: e.description, profile: e.profile,
                                matched: first.as_ref().map_or_else(Vec::new, |p| p.matched.iter().map(|&i| skill(i).clone()).collect()), leads: first.as_ref().is_some_and(|p| p.leads),
                            });
                            kept.map_or_else(|| f.clone(), |k| k.get_or_init(|| f.clone()).clone())
                        }
                    };
                    Some(Arc::new(Choice {
                        facts, acc_mid: p.acc_mid,
                        sha: j.sha.clone(), md5: j.md5.clone(), keys: j.keys, rate, value, installed: j.installed, convert: j.convert, source_web: j.source_web,
                        playcount: j.playcount, pred: p, generated_at: now, learning, target,
                    }))
                }
                _ => None,
            };
            Ok((choice, prop.map(|(quality, rate, group)| Proposal { quality, rate, keys: j.keys, group: group.to_string(), skill: skills && slotted })))
        }).collect::<Vec<Res<_>>>()));
        for (slot, j) in scored.into_iter().flat_map(|p| p.unwrap_or_else(|e| vec![Err(e)])).zip(jobs) {
            let at = choices.slot(&j.sha).ok_or_else(|| err(&format!("{} is not in this catalogue", j.sha)))?;
            choices.slots[at] = Some(slot?);
        }
        Ok(())
    }

    /// A vibro chart's rate window is where its runs land within VIBRO_PACE of the player's vibro speed; the accuracy target
    /// picks inside it (user 2026-11-17: "make the suggestions for vibro follow that rate": offered .75× and .77× to reach
    /// 96 %, played 1.0× and .9×, both at the ~84 ms a hit, 173–180 BPM, of the vibro charts taken as offered).
    fn vibro_rates(&self, entries: &[Slot], rates: (f64, f64)) -> (f64, f64) {
        let Some(pace) = self.vibro_pace else { return rates };
        let at_one = entries.iter().filter_map(|e| e.feats.as_ref().filter(|f| f.vibro_speed > 0. && self.c.vibro_chart(f)).map(|f| f.vibro_speed / e.offer.rate)).next();
        match at_one {
            Some(s) => {
                let (lo, hi) = (round2(VIBRO_PACE.0 * pace / s).clamp(rates.0, rates.1), round2(VIBRO_PACE.1 * pace / s).clamp(rates.0, rates.1));
                (lo, hi.max(lo))
            }
            None => rates,
        }
    }

    /// nps.central_target.
    pub fn central_target(&self, target: f64, warm: bool) -> f64 {
        let ctx = Ctx { target, rates: (MIN_RATE, MAX_RATE), warm, skills: false, wants_special: [[false; 2]; 2], learned: false, preference: false, version: 0, nps_weight: 0. };
        ctx.central()
    }

    /// nps.eligible: a prediction inside the tab's accuracy band.
    pub fn eligible(&self, p: &Prediction, target: f64) -> bool {
        let ctx = Ctx { target, rates: (MIN_RATE, MAX_RATE), warm: false, skills: false, wants_special: [[false; 2]; 2], learned: false, preference: false, version: 0, nps_weight: 0. };
        ctx.eligible(p)
    }

    /// nps.Builder.initial_value: a known chart's density at the rate that meets the target, for analysis order.
    pub fn initial_value(&self, store: &FeatStore, job: &ScoreJob, rate: f64, session: &PredSession, target: f64) -> Res<f64> {
        let (Some(f), Some((notes, length))) = (store.feats(&job.sha, rate), store.size(&job.sha, rate)) else { return Ok(0.) };
        let ctx = Ctx { target, rates: (MIN_RATE, MAX_RATE), warm: session.warm, skills: false, wants_special: [[false; 2]; 2], learned: false, preference: false, version: store.version, nps_weight: 0. };
        let p = self.predict(&f, &job.key, job.bid, rate, session)?;
        let need = rate * (ctx.rate_shift(&p, ctx.central()) / p.slope).exp();
        Ok(notes / length.max(1000.) * need.min(MAX_RATE) * if need < MIN_RATE * 0.85 { 0.05 } else { 1. })
    }

    /// Session.correction + Session.warmup_penalty, as Recommender.score adds them.
    pub fn session_shift(&self, f: &Feats, chart: &str, bid: Option<i64>, rate: f64, session: &PredSession) -> Res<f64> {
        Ok(self.predict(f, chart, bid, rate, session)?.shift)
    }
}

/// A chart is shapeless when its rows fill much of the keys (fill = mean notes a row / keys) yet strike few key sets (variety =
/// distinct row key sets / min(rows, 2^k − 1), `ms_calc::features::shapes`). User 2026-11-25: 10K "mashing all keys", "0 real
/// patterns". Two bands: fill ≥ .37 with variety < .2 (Sink to the Deep Sea World .441/.03, Dance with the devil .394/.131;
/// .37 sits in the convert cache's .360–.379 gap), and fill ≥ .29 with variety < .15 (user 2026-11-26: Fool Moon CRASH 10K
/// .34/.086 "isn't a real map either"). Public top-play charts: none in either band; the next real chordjack .56/.285.
const SHAPELESS: [(f64, f64); 2] = [(0.37, 0.2), (0.29, 0.15)];

/// Results on a chart whose hands keep re-striking their last chord swing wider than its demand says (plan 2026-11-26 3a: one
/// slip on a whole-hand jumptrill or a chord re-struck for minutes is hard to recover from, and the runs land either side).
/// u = max(0, hand_repeat − UNSTABLE_FROM) / (1 − UNSTABLE_FROM), the forecast's whole spread × (1 + UNSTABLE_SD · u). Fitted by
/// likelihood on the own walk-forward forecasts (1,938 plays to 2026-11-25, held out by song +11.8 / +17.3 log-lik; vertex
/// .45 / 4, flat over .40–.55 × 2.5–8); band coverage of the charts above the cut .25 → .88 on the widest third.
const UNSTABLE_FROM: f64 = 0.45;
pub const UNSTABLE_SD: f64 = 4.;
/// The card calls a chart unstable from this range multiplier (user 2026-11-26: clear cases only, about 1.5× a usual map's).
pub const UNSTABLE_SHOWN: f64 = 1.5;

/// u of a chart's `features::hand_repeat` (0 when unknown: rows analysed before it existed and not yet backfilled).
pub fn unstable_of(hand_repeat: f64) -> f64 {
    ((hand_repeat - UNSTABLE_FROM) / (1. - UNSTABLE_FROM)).max(0.)
}

/// How much wider than a usual chart's this chart's results swing (1 = usual).
pub fn spread_factor(f: &Feats) -> f64 {
    1. + UNSTABLE_SD * f.unstable
}

/// Charts analysed before `shapes` existed are patterned.
fn shapeless(f: &Dict) -> bool {
    f.get("shapes").map(Val::list_f).is_some_and(|s| s.len() == 2 && SHAPELESS.iter().any(|&(fill, variety)| s[0] >= fill && s[1] < variety))
}

/// What nps.candidates_from reads of one analysed chart-rate besides the prediction.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Offer {
    rate: f64,
    notes: f64,
    length: f64,
    version: Option<i64>,
    nps: f64,
    play_span: Option<f64>,
    drill: f64,
    /// 0 Vibro, 1 Mash: the card's lead skill when it is one of them. Not a map to play for its rating: a 7-key chord re-struck
    /// for two minutes (user 2026-11-14, offered 96 %, played 72 %) had no single-column runs for the structure's vibro test.
    /// A shapeless chart counts as Mash whatever its card leads with (MikuaBot's anemone, whole hands in turn, read Jumptrill).
    special: Option<usize>,
}

fn special(description: &str, shapeless: bool) -> Option<usize> {
    if shapeless {
        return Some(1);
    }
    let lead = description.split(" / ").next().unwrap_or("");
    ["Vibro", "Mash"].iter().position(|s| *s == lead)
}

/// The nps family (the chart's shape hash) and the card's description.
fn words(f: &Dict) -> (String, String) {
    // ponytail: descriptions in feats computed before 2026-11-02 still say "Delay" (now one Stream family) until the
    // next calculator run rewrites them; renamed here instead of recomputing every chart.
    let description = f.get("description").filter(|v| v.truthy()).map_or_else(String::new, |v| {
        let d = text(v).replace("Delay", "Stream");
        d.split_once(" / ").filter(|(a, b)| a == b).map_or(d.clone(), |(a, _)| a.to_string())
    });
    (f.dict("nps").and_then(|d| d.get("family")).filter(|v| !v.is_none()).map_or_else(String::new, text), description)
}

impl Offer {
    fn of(rate: f64, f: &Dict) -> Offer {
        // None reads as missing: fields of rates the filter skips first can be None.
        let num = |d: Option<&Dict>, k: &str| d.and_then(|d| d.get(k)).filter(|v| !v.is_none()).map(Val::f);
        let st = f.dict("nps");
        Offer {
            rate,
            notes: num(Some(f), "notes").unwrap_or(0.),
            length: num(Some(f), "length").unwrap_or(0.),
            version: num(st, "version").map(|v| v as i64),
            nps: num(st, "nps").unwrap_or(0.),
            play_span: num(st, "play_span"),
            drill: num(st, "drill").unwrap_or(0.),
            special: special(&words(f).1, shapeless(f)),
        }
    }

    /// nps._rateable without the Skills match: playable rate, long enough, current structure.
    fn static_ok(&self, version: i64) -> bool {
        (MIN_RATE..=MAX_RATE).contains(&self.rate) && self.notes >= 100. && self.length >= 10000.
            && self.version == Some(version) && self.nps != 0.
    }
}

/// One analysed chart-rate as lists and fits read it, stored packed (`Packed`).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Entry {
    offer: Offer,
    pub feats: Option<Feats>,    // None: not rateable in any request (Offer::static_ok)
    skill: Option<SkillValues>,  // with feats
    #[serde(with = "sparse")]
    profile: Vec<f64>,           // nps.profile, with feats
    pub family: String,
    description: String,
    pub notes: f64,
    pub stars: Option<f64>,
    pub hits: f64,
}

impl Entry {
    /// The structure version it was analysed under.
    pub fn version(&self) -> Option<i64> {
        self.offer.version
    }
}

/// `Entry` as bytes, headed by the layout's stamp.
pub type Packed = Box<[u8]>;

/// The packed form of analyses, without a store: the skill trees, the profile's names and the constants it depends on.
pub struct Packer {
    trees: Vec<Tree>, // 4K, wider (skill_practice.native_tree)
    profile: Vec<String>, // nps.PROFILE
    c: Arc<Consts>,
    version: i64,
}

/// nps.PROFILE: the skills a chart's profile lists.
pub fn profile_names() -> Vec<String> {
    ms_calc::taxonomy::kept().filter(|s| ms_calc::taxonomy::shown(*s)).map(|s| s.name().to_string()).collect()
}

impl Packer {
    pub fn standard() -> Packer {
        Packer::new(crate::skills::feat_trees(), profile_names(), Consts::shared(), ms_calc::structure::STRUCTURE_VERSION).expect("skill trees")
    }

    /// Per class (4K, wider) [(dimension, members)]; nps.PROFILE; the structure version.
    pub fn new(trees: Vec<Vec<(String, Vec<String>)>>, profile: Vec<String>, c: Arc<Consts>, version: i64) -> Res<Packer> {
        let trees: Vec<Tree> = trees.into_iter().map(|dims| Tree {
            // the technical family's dimensions read their practice value (tech_profile leaf)
            tech: dims.iter().enumerate().filter(|(_, d)| d.0.split('/').next() == Some("technical")).map(|(i, d)| (i, d.0.rsplit('/').next().unwrap().to_string())).collect(),
            members: dims.iter().map(|d| d.1.clone()).collect(),
            dims: dims.into_iter().map(|d| d.0).collect(),
        }).collect();
        if trees.len() != 2 {
            return Err(err("a packer needs the 4K and wider skill trees"));
        }
        Ok(Packer { trees, profile, c, version })
    }

    pub fn entry(&self, rate: f64, f: &Dict) -> Entry {
        let offer = Offer::of(rate, f);
        let (feats, skill, profile) = match Feats::of(f, &self.c) {
            Ok(feats) => {
                let skill = SkillValues::of(f, &self.trees[usize::from(feats.keys != 4)]);
                let profile = if offer.static_ok(self.version) { profile_of(f, &self.profile) } else { Vec::new() };
                (Some(feats), Some(skill), profile)
            }
            Err(_) => (None, None, Vec::new()),
        };
        let (family, description) = words(f);
        let num = |k: &str| f.get(k).filter(|v| !v.is_none()).map(Val::f);
        Entry { offer, feats, skill, profile, family, description, notes: num("notes").unwrap_or(0.), stars: num("stars"), hits: num("hits").unwrap_or(0.) }
    }

}

pub fn pack(e: &Entry) -> Packed {
    let mut out = crate::stamp::stamp().to_vec();
    out.extend(body(e));
    out.into()
}

pub(crate) fn body(e: &Entry) -> Vec<u8> {
    rmp_serde::to_vec(e).expect("an entry packs")
}

/// None: of another layout, or damaged.
pub fn unpack(b: &[u8]) -> Option<Entry> {
    rmp_serde::from_slice(b.strip_prefix(&crate::stamp::stamp())?).ok()
}

/// One analysed chart-rate in the store: what every scoring reads, the rest packed.
struct Slot {
    offer: Offer,
    feats: Option<Feats>, // `Feats::lite`; None: not rateable
    fixed: Option<Fixed>, // under `FeatStore::model`
    pick: Option<Pick>,   // under `FeatStore::picked`
    facts: [OnceLock<Arc<Metadata>>; 2], // under both, off and on the Skills list: made by the first scoring that offers it
    pack: crate::shelf::Row,
}

/// How a chart-rate answers the picked skills (`FeatStore::picked`).
#[derive(Clone)]
struct Pick {
    strength: f64,
    sv: bool,            // the picked SV dimension counts on it
    matched: Box<[u8]>,  // `SkillValues::matched`
    leads: bool,
}

/// The picked skills and what they mean in each tree.
struct Picked {
    skills: Vec<String>,
    tuning: crate::skills::Tuning,
    sel: Vec<Selection>,
    sv: [Option<usize>; 2], // per tree: the SV dimension picked in a Skills playlist
    included: Vec<Vec<String>>,
}

impl Picked {
    fn new(trees: &[Tree], selected: &[String], tuning: &crate::skills::Tuning) -> Picked {
        // each tree reads its own choices (`skills::SCOPES`)
        Picked {
            skills: selected.to_vec(), tuning: tuning.clone(), sel: trees.iter().enumerate().map(|(i, t)| t.select_tree(selected, i, tuning)).collect(),
            // SV (or one of its kinds) picked in a tree's Skills playlist: the tree's dimension it names
            sv: [0, 1].map(|t| crate::skills::for_tree(selected, t).iter().find(|k| k.split('/').next() == Some("sv")).and_then(|k| trees[t].dims.iter().position(|d| d == k))),
            included: (0..trees.len()).map(|t| crate::skills::for_tree(selected, t).into_iter().filter(|k| !k.starts_with('!')).collect()).collect(),
        }
    }

    fn of(&self, keys: i64, s: &SkillValues, trees: &[Tree]) -> Pick {
        let t = usize::from(keys != 4);
        let m = s.matched(&self.sel[t]);
        Pick {
            strength: s.strength(&self.sel[t]), sv: self.sv[t].is_some_and(|i| s.counts(i, crate::skills::cut())),
            // whether the chart leads with its first match (`Choice::leads`)
            leads: m.first().and_then(|&i| self.sel[t].positive[i]).is_some_and(|d| s.leads(d, &trees[t])), matched: m.into_iter().map(|i| i as u8).collect(),
        }
    }
}

/// skill_practice.dimensions/tree of one keymode class (4K or wider).
pub struct Tree {
    dims: Vec<String>,
    members: Vec<Vec<String>>,
    tech: Vec<(usize, String)>,    // practice_strengths: dims index → tech_profile leaf
}

/// One request's skill_practice.normalize selection against a Tree (None: not a dimension, strength 0).
struct Selection {
    excluded: Vec<(Option<usize>, f64)>, // with the percentile a map's share of it must stay under (skills::avoid_percentile)
    positive: Vec<Option<usize>>,
    other: bool,                         // charts with no included skill stay in the list
    cut: f64,                            // the standing a picked dimension needs to list a map (skills::LISTED)
}

impl Tree {
    /// Tree `t`'s selection out of the whole pick list. Skills picked in the other tree only: this tree's charts match
    /// nothing and come in only as "other maps" (user 2026-11-17: an empty wide tree matched everything, 4K Vibro practice
    /// offered 28 of 32 7K/10K charts with no vibro; 2026-11-18: leaving those keymodes out emptied 7K/10K from a tab with
    /// other maps at 1.3).
    fn select_tree(&self, selected: &[String], t: usize, tuning: &crate::skills::Tuning) -> Selection {
        let mut s = self.select(&crate::skills::for_tree(selected, t), tuning);
        if crate::skills::left_out(selected, if t == 0 { 4 } else { 7 }) {
            s.positive = vec![None];
        }
        s
    }

    fn select(&self, selected: &[String], tuning: &crate::skills::Tuning) -> Selection {
        let at = |k: &str| self.dims.iter().position(|d| d == k);
        // A child only the other keymode has (Stream/Dump on 7K) still asks for its family; an exclusion of one stays narrow.
        let wanted = |k: &str| at(k).or_else(|| k.split_once('/').and_then(|(p, _)| at(p)));
        Selection {
            excluded: selected.iter().filter_map(|k| k.strip_prefix('!')).map(|k| (at(k), crate::skills::avoid_percentile(tuning.hold(k)))).collect(),
            positive: selected.iter().filter(|k| !k.starts_with('!')).map(|k| wanted(k)).collect(),
            other: tuning.other > 0.,
            cut: crate::skills::LISTED,
        }
    }
}

/// skill_practice.strengths and practice_strengths of one chart-rate, per Tree dimension.
#[derive(serde::Serialize, serde::Deserialize)]
struct SkillValues {
    #[serde(with = "sparse")]
    values: Vec<f64>,
    practice: Vec<(usize, f64)>, // where it differs from `values`: a full copy per chart was 24 MB
    percent: Vec<(u8, u8)>,      // each dimension's (practice, raw) standing (skills::percentiles), whole percent
}

impl SkillValues {
    fn of(f: &Dict, tree: &Tree) -> SkillValues {
        let values: Vec<f64> = tree.members.iter().map(|members| crate::skills::member_value(f, members)).collect();
        let mut practice = Vec::new();
        // Technical practice needs actual technical character (tech_profile), not an awkward local peak.
        if let Some(profile) = f.dict("tech_profile").filter(|p| !p.0.is_empty()) {
            for (i, leaf) in &tree.tech {
                if let Some(capped) = profile.get(leaf).map(|v| 0f64.max(v.f()).sqrt()).filter(|c| *c < values[*i]) {
                    practice.push((*i, capped));
                }
            }
        }
        // a skill to practise covers its share of the map (skills::present); avoidance still reads the raw standing
        let percent = crate::skills::percentiles(f).into_iter().zip(&tree.members).map(|((p, r), m)| (if crate::skills::present(f, m) { (100. * p).round() as u8 } else { 0 }, (100. * r).round() as u8)).collect();
        SkillValues { values, practice, percent }
    }

    /// Dimension i counts on this chart at percentile `at`.
    fn counts(&self, i: usize, at: f64) -> bool {
        self.percent.get(i).is_some_and(|p| p.0 as f64 >= (100. * at).round())
    }

    /// Dimension i's family is the chart's strongest (standing 1: the card's lead family), so the chart leads with it.
    fn leads(&self, i: usize, tree: &Tree) -> bool {
        let family = tree.dims[i].split('/').next().and_then(|f| tree.dims.iter().position(|d| d == f)).unwrap_or(i);
        self.counts(family, 1.)
    }

    fn practice(&self, i: usize) -> f64 {
        self.practice.iter().find(|p| p.0 == i).map_or(self.values[i], |p| p.1)
    }

    /// An avoided skill reaches the percentile its step allows.
    fn avoided(&self, s: &Selection) -> bool {
        s.excluded.iter().any(|&(k, at)| k.is_some_and(|i| self.percent.get(i).is_some_and(|p| p.1 as f64 >= (100. * at).round())))
    }

    /// skill_practice.match(f, selected)[0]
    fn strength(&self, s: &Selection) -> f64 {
        if self.avoided(s) {
            return 0.;
        }
        if s.positive.is_empty() {
            return 1.;
        }
        let matched = s.positive.iter().flatten().filter(|&&i| self.counts(i, s.cut)).map(|&i| self.practice(i).min(1.)).fold(0., f64::max);
        if matched == 0. && s.other { 1. } else { matched }
    }

    /// skill_practice.describe_match: the two strongest matches, by raw strength.
    fn describe(&self, s: &Selection, tree: &Tree) -> String {
        if self.avoided(s) {
            return "Mixed skills".to_string();
        }
        let requested: Vec<usize> = if s.positive.is_empty() {
            (0..tree.dims.len()).filter(|&i| !tree.dims[i].contains('/')).collect()
        } else {
            s.positive.iter().flatten().copied().collect()
        };
        let mut matched: Vec<usize> = requested.into_iter().filter(|&i| self.counts(i, s.cut)).collect();
        matched.sort_by(|&a, &b| self.values[b].total_cmp(&self.values[a]));
        let names: Vec<&str> = matched.iter().take(2).map(|&i| crate::skills::name(&tree.dims[i])).collect();
        if names.is_empty() { "Mixed skills".to_string() } else { names.join(" / ") }
    }

    /// skill_practice.match(f, selected)[1], as indices into the included skills.
    /// Strongest first: the first is the chart's leading included skill (its share slot, `choices::slot`).
    fn matched(&self, s: &Selection) -> Vec<usize> {
        let mut m: Vec<(usize, usize)> = s.positive.iter().enumerate().filter_map(|(j, k)| k.filter(|&i| self.counts(i, s.cut)).map(|i| (j, i))).collect();
        m.sort_by(|a, b| self.values[b.1].total_cmp(&self.values[a.1]));
        m.into_iter().map(|x| x.0).collect()
    }
}

/// `FeatStore::prepared`: by chart, each rate's values.
pub struct Prepared(#[allow(clippy::type_complexity)] Vec<(String, Vec<(f64, Option<Fixed>, Option<Pick>)>)>);

/// nps.Builder's analysed library: sha → its rates in analysis order, read once. The owner drops a chart whenever
/// its analyses change.
pub struct FeatStore {
    charts: HashMap<String, Vec<Slot>>,
    pub packer: Arc<Packer>,
    pub version: i64,
    model: Option<Arc<PredModel>>, // whose `Fixed` the slots hold
    picked: Option<Arc<Picked>>,
    shelf: Arc<crate::shelf::Shelf>, // the rows of `Slot::pack`
}

impl FeatStore {
    pub fn new(packer: Arc<Packer>) -> Self {
        FeatStore { charts: HashMap::default(), version: packer.version, packer, model: None, picked: None, shelf: crate::shelf::Shelf::new() }
    }

    /// One analysed rate of a chart; an analysed rate is replaced where it stands, a new one comes last.
    pub fn put(&mut self, sha: &str, rate: f64, f: &Dict) {
        let e = self.packer.entry(rate, f);
        let pack = pack(&e);
        self.put_entry(sha, e, pack);
    }

    pub fn put_entry(&mut self, sha: &str, e: Entry, pack: Packed) {
        let slot = Slot { offer: e.offer, feats: e.feats.map(Feats::lite), fixed: None, pick: None, facts: Default::default(), pack: self.shelf.put(&pack) };
        let slots = self.charts.entry(sha.to_string()).or_default();
        slots.iter_mut().for_each(|s| s.facts = Default::default()); // the first rate's skills are in all of them
        match slots.iter_mut().find(|e| e.offer.rate == slot.offer.rate) {
            Some(old) => *old = slot,
            None => {
                slots.reserve_exact(1); // most charts have one or two rates: room for four at once was ~150 MB of nothing
                slots.push(slot);
            }
        }
    }

    /// The slots answer this fit and these picked skills from now on (`prepared` → `keep`: once a fit, not once a play).
    /// `score_into` works out whatever is missing itself.
    pub fn aimed(&mut self, model: &Arc<PredModel>, selected: &[String], tuning: &crate::skills::Tuning) {
        if !self.model.as_ref().is_some_and(|m| Arc::ptr_eq(m, model)) {
            self.charts.values_mut().flatten().for_each(|s| (s.fixed, s.facts) = (None, Default::default()));
            self.model = Some(model.clone());
        }
        if !self.picked.as_ref().is_some_and(|p| p.skills == selected && p.tuning == *tuning) {
            self.charts.values_mut().flatten().for_each(|s| (s.pick, s.facts) = (None, Default::default()));
            self.picked = Some(Arc::new(Picked::new(&self.packer.trees, selected, tuning)));
        }
    }

    /// What `jobs`' charts still lack under the fit and the skills of `aimed`: worked out under a reader's lock.
    pub fn prepared(&self, model: &PredModel, jobs: &[ScoreJob]) -> Prepared {
        let Some(picked) = self.picked.as_ref().filter(|_| self.fits(model)) else { return Prepared(Vec::new()) };
        let lacking: Vec<&ScoreJob> = jobs.iter().filter(|j| self.charts.get(&j.sha).is_some_and(|v| v.iter().any(|s| s.live(self.version) && (s.fixed.is_none() || s.pick.is_none())))).collect();
        let parts: Vec<&[&ScoreJob]> = lacking.chunks(256).collect();
        Prepared(background_map(&parts, score_threads(), |part| {
            Ok(part.iter().map(|j| (j.sha.clone(), self.charts[&j.sha].iter().filter(|s| s.live(self.version) && (s.fixed.is_none() || s.pick.is_none())).filter_map(|s| {
                let e = s.entry()?;
                let f = e.feats?;
                Some((s.offer.rate, s.fixed.is_none().then(|| model.fixed(&f, &j.key, j.bid, s.offer.rate)), e.skill.filter(|_| s.pick.is_none()).map(|v| picked.of(f.keys, &v, &self.packer.trees))))
            }).collect::<Vec<_>>())).collect::<Vec<_>>())
        }).into_iter().flatten().flatten().collect())
    }

    /// `prepared`'s answers into the slots; nothing else may have written to the store in between but `put`s of new analyses.
    pub fn keep(&mut self, made: Prepared) {
        for (sha, rows) in made.0 {
            let Some(slots) = self.charts.get_mut(&sha) else { continue };
            for (rate, fixed, pick) in rows {
                let Some(slot) = slots.iter_mut().find(|s| s.offer.rate == rate) else { continue };
                if fixed.is_some() { slot.fixed = fixed }
                if pick.is_some() { slot.pick = pick }
            }
        }
    }

    /// Rates analysed, in analysis order.
    pub fn rates(&self, sha: &str) -> Vec<f64> {
        self.charts.get(sha).map_or_else(Vec::new, |v| v.iter().map(|e| e.offer.rate).collect())
    }

    pub fn has_rate(&self, sha: &str, rate: f64) -> bool {
        self.charts.get(sha).is_some_and(|v| v.iter().any(|e| e.offer.rate == rate))
    }

    /// The chart has an analysis of the current structure version.
    pub fn current(&self, sha: &str) -> bool {
        self.charts.get(sha).is_some_and(|v| v.iter().any(|e| e.offer.version == Some(self.version)))
    }

    fn slot(&self, sha: &str, rate: f64) -> Option<&Slot> {
        self.charts.get(sha)?.iter().find(|e| e.offer.rate == rate)
    }

    pub fn feats(&self, sha: &str, rate: f64) -> Option<Feats> {
        self.slot(sha, rate)?.entry()?.feats
    }

    /// nps.group of an analysed rate.
    pub fn group(&self, sha: &str, rate: f64, model: &PredModel) -> Option<&'static str> {
        let known = self.slot(sha, rate)?.fixed.as_ref().filter(|_| self.fits(model)).map(|x| usize::from(x.group));
        known.or_else(|| self.feats(sha, rate).map(|f| model.group(&f))).map(|g| groups()[g].0)
    }

    /// The slots' `Fixed` are this model's.
    fn fits(&self, model: &PredModel) -> bool {
        self.model.as_ref().is_some_and(|m| std::ptr::eq(&**m, model))
    }

    /// What a list shows of an analysed rate; `practice` for the Skills list.
    pub fn metadata(&self, sha: &str, rate: f64, selected: &[String], tuning: &crate::skills::Tuning, practice: bool, model: &PredModel) -> Option<crate::choices::Metadata> {
        let e = self.slot(sha, rate)?.entry()?;
        let feats = e.feats.as_ref()?;
        let trees = &self.packer.trees;
        let tree = crate::skills::tree_index(feats.keys);
        let view = crate::skills::for_tree(selected, tree);
        let sel = trees[tree].select_tree(selected, tree, tuning);
        let included: Vec<&String> = view.iter().filter(|k| !k.starts_with('!')).collect();
        let skill = e.skill.as_ref().filter(|_| practice);
        let first = skill.and_then(|s| s.matched(&sel).first().and_then(|&i| sel.positive[i]));
        Some(crate::choices::Metadata {
            leads: skill.zip(first).is_some_and(|(s, d)| s.leads(d, &trees[tree])),
            group: groups()[model.group(feats)].0.to_string(), nps: e.offer.nps, length: e.offer.play_span.unwrap_or(e.offer.length / 1000.) / rate,
            matched: skill.map_or_else(Vec::new, |s| s.matched(&sel).into_iter().map(|i| included[i].clone()).collect()),
            practice: skill.map_or_else(String::new, |s| s.describe(&sel, &trees[tree])),
            profile: e.profile, description: e.description, family: e.family,
        })
    }

    /// (notes, length) of an analysed rate.
    pub fn size(&self, sha: &str, rate: f64) -> Option<(f64, f64)> {
        self.slot(sha, rate).map(|e| (e.offer.notes, e.offer.length))
    }

    pub fn contains(&self, sha: &str) -> bool {
        self.charts.contains_key(sha)
    }

    pub fn drop_chart(&mut self, sha: &str) {
        self.charts.remove(sha);
    }

    pub fn len(&self) -> usize {
        self.charts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.charts.is_empty()
    }
}

impl Slot {
    fn entry(&self) -> Option<Entry> {
        unpack(&self.pack.read()?)
    }

    fn live(&self, version: i64) -> bool {
        self.feats.is_some() && self.offer.static_ok(version)
    }
}

/// Every core but two (~0.4 s on one thread for 25k charts).
fn score_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |x| x.get()).saturating_sub(2).max(1)
}

/// Python's round(x, 2): correctly rounded on the exact binary value, as Rust's formatting.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap()
}

const MISS_TOL: f64 = 0.005;
// lazer's HT/DT range (user 2026-11-03: "0.5 to 2.0 max because that's the lazer range"). The fits saw plays at
// 0.70–1.50; rates past that come from the rate slope.
pub const MIN_RATE: f64 = 0.50;
pub const MAX_RATE: f64 = 2.00;
const MAX_TARGET: f64 = 0.985;
const MAX_HIGH: f64 = 0.99;
/// A rate further than this from the target gets the solved rate analysed (a 0.01× step moves the prediction ~0.15 pp).
pub const ACC_TOL: f64 = 0.001;

/// Whether (acc, value) beats `other` as a chart's offered rate: nearer the target in ACC_TOL steps, then the higher value.
fn nearer(a: (f64, f64), other: (f64, f64), target: f64) -> bool {
    let off = |acc: f64| ((acc - target).abs() / ACC_TOL).round();
    off(a.0) < off(other.0) || (off(a.0) == off(other.0) && a.1 > other.1)
}

/// How a scoring reads the slots' prepared values: `kept`, `fits`: they are of its picked skills and its fit.
struct Picks<'a> {
    picked: &'a Picked,
    kept: bool,
    fits: bool,
    trees: &'a [Tree],
}

impl Picks<'_> {
    fn of<'s>(&self, s: &'s Slot) -> std::borrow::Cow<'s, Pick> {
        match s.pick.as_ref().filter(|_| self.kept) {
            Some(p) => std::borrow::Cow::Borrowed(p),
            None => std::borrow::Cow::Owned(s.entry().and_then(|e| Some(self.picked.of(e.feats?.keys, &e.skill?, self.trees))).unwrap_or(Pick { strength: 0., sv: false, matched: Box::default(), leads: false })),
        }
    }
}

/// The request context of nps.candidates_from.
struct Ctx {
    target: f64, // the tab's accuracy target (session.acc_target)
    rates: (f64, f64), // the tab's HT/DT range: offered rates and proposals stay inside it
    warm: bool,
    skills: bool,
    wants_special: [[bool; 2]; 2], // per tree: [Vibro, Mash] picked in a Skills playlist
    learned: bool,                 // this chart is judged learned, in the wide SV band (`score_chart`)
    preference: bool,
    version: i64,
    nps_weight: f64, // a custom playlist's variety ↔ NPS slider: how much a map's NPS adds to its skill value
}

impl Ctx {
    fn err(&self) -> f64 {
        1. - self.target.min(MAX_TARGET)
    }
    /// nps.central_target. Jack-led charts used to aim a third closer to 100 %: a workaround for chordjacks rated too easy, gone
    /// with the chord rules of calculator 65c0a4cb63d6 (user 2026-11-02).
    fn central(&self) -> f64 {
        self.target.min(MAX_TARGET)
    }
    fn band(&self) -> (f64, f64) {
        let t = self.central();
        // SV practice on a learned map: half to twice the target's misses (96 % → 92–98 %, user 2026-11-27)
        if self.learned {
            return (1. - 2. * self.err(), MAX_HIGH.min(1. - 0.5 * self.err()));
        }
        (t - 0.25 * self.err(), MAX_HIGH.min(t + 0.25 * self.err()))
    }
    /// acc_mid already holds the warm-up over the whole play, so a cold opening gets no gate of its own (user 2026-11-30:
    /// "it should always aim for the target acc closest rate, even on warmup").
    fn eligible(&self, p: &Prediction) -> bool {
        let (low, high) = self.band();
        let slack = 0.1 * self.err();
        low - slack <= p.acc_mid && p.acc_mid <= MAX_HIGH.min(high + slack)
    }
    fn rate_shift(&self, p: &Prediction, target: f64) -> f64 {
        (1. - target).ln() - (1. - p.acc_mid).max(1e-6).ln()
    }
    /// How much density counts: the player's warm-up on the keymode. The chart family's own warm-up is already in the
    /// prediction (cold penalty, opening floor); reading it here too rewarded the family just played with density and
    /// locked the list onto it (user 2026-11-12: every 4K offer LN for a night, rice the night before).
    fn ready(&self, p: &Prediction) -> f64 {
        if self.warm { 1. } else { -(-p.warmth / p.tau).exp_m1() }
    }
    /// nps.practice_value (NPS) or skill_practice.value (Skills) at `rate`, with acc_mid → `acc`.
    fn value(&self, o: &Offer, strength: Option<f64>, nps: f64, p: &Prediction, acc: f64, rate: f64, target: f64) -> Option<f64> {
        let length = o.play_span.unwrap_or(o.length / 1000.) / rate;
        let quality = 1.5 * (90. / length.max(10.)).ln().max(0.) + 2.8 * o.drill + 0.18 * rate.ln().abs();
        if self.skills {
            let strength = strength.filter(|s| *s != 0.)?;
            let preference = if self.preference { 2.2 * strength.min(1.).max(0.01).ln() } else { 0. };
            return Some(1.1 * strength.max(0.01).ln() + preference - 14. * (acc - target).abs() - 0.40 * p.sdm - quality
                        - 0.15 * rate.ln().abs() + self.nps_weight * self.ready(p) * nps.max(1.).ln());
        }
        let ready = self.ready(p);
        Some(ready * nps.max(1.).ln() - 12. * (acc - target).abs() - (0.35 + 1. - ready) * p.sdm - quality)
    }
}

/// The fit families a chart can lead with (technical is a modifier, never a chart's pattern).
fn groups() -> &'static [(&'static str, Vec<&'static str>)] {
    static G: std::sync::OnceLock<Vec<(&'static str, Vec<&'static str>)>> = std::sync::OnceLock::new();
    G.get_or_init(|| ms_calc::taxonomy::fit_groups().into_iter().filter(|g| g.0 != "technical").map(|(k, m)| (k, m.iter().map(|s| s.name()).collect())).collect())
}

/// A chart-rate's forecast before the session (`PredModel::fixed`): a new play leaves it as it is.
#[derive(Clone)]
pub struct Fixed {
    weights: Box<[f64]>, // family_weights
    slope: f64,
    mu: f64,
    sdm: f64,
    sda: f64,
    sv: f64, // personal::sv_rating
    elasticity: f64,
    group: u8, // PredModel::group
}

/// Vectors that are mostly zeros, as (length, one bit a value, the others).
mod sparse {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let mut bits = vec![0u8; v.len().div_ceil(8)];
        let mut some = Vec::new();
        for (i, x) in v.iter().enumerate().filter(|(_, x)| x.to_bits() != 0) {
            bits[i / 8] |= 1 << (i % 8);
            some.push(*x);
        }
        (v.len() as u32, bits, some).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let (n, bits, some) = <(u32, Vec<u8>, Vec<f64>)>::deserialize(d)?;
        let mut some = some.into_iter();
        Ok((0..n as usize).map(|i| if bits.get(i / 8).is_some_and(|b| b & (1 << (i % 8)) != 0) { some.next().unwrap_or(0.) } else { 0. }).collect())
    }
}

/// What the predictor reads of one feature dict.
#[derive(Clone)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Feats {
    pub keys: i64,
    pub overall: f64,
    pub od: f64,
    pub window: f64,                   // Chart::window_shift: a mod moved the hit windows (0 on a plain chart)
    pub length: f64,
    #[serde(with = "sparse")]
    pub sk: Vec<f64>,                  // by Consts.names, missing = 0
    pub dom: usize,                    // warmup.dominant
    pub z_tail: [f64; 5],              // ln, stam, load, chord/keys, overlap
    pub width: f64,
    pub geometry: Option<Vec<f64>>,
    pub vibro: (f64, f64), // share of notes in vibro runs, notes/s outside them (structure v4)
    pub vibro_speed: f64,  // median same-column hits/s inside the vibro runs at this rate; 0 = none or not analysed yet
    pub unhittable: f64,   // share of judgements stacked notes lose (structure v6): the shown accuracy's ceiling is 1 − this
    pub shape: f64,        // the note model's curve over ability (`note_far`: the share of the 10 % loss left 2 abilities higher); NaN without one
    pub arm: f64,          // `arm_share`: the notes' mean lag loss at the chart's rating (the gap part "arm"); 0 unread
    pub unstable: f64,     // `unstable_of`: how much wider than a usual chart its results swing, 0 = usual
}

impl Feats {
    /// Without the vectors: what a forecast from its `Fixed` still reads.
    pub fn lite(self) -> Feats {
        Feats { sk: Vec::new(), geometry: None, ..self }
    }

    /// Only the skills: what dominant and family_weights read of an attempt's saved features.
    pub fn skills(sk: &Value, c: &Consts) -> Feats {
        let mut out = Feats::bare(0, 0., 0., c);
        let mut order = Vec::new();
        for (k, v) in sk.as_object().into_iter().flatten() {
            let v = v.as_f64().unwrap_or(0.);
            match c.idx.get(k) {
                Some(&i) => {
                    out.sk[i] = v;
                    order.push((v, c.fam_of[i], c.skip[i]));
                }
                None => order.push((v, c.family(k), c.dominant_skip.iter().any(|x| x == k))),
            }
        }
        out.dom = c.pick_dominant(order.into_iter());
        out
    }

    /// A chart known by its rating alone (nps.reach's search).
    pub fn bare(keys: i64, overall: f64, od: f64, c: &Consts) -> Feats {
        Feats { keys, overall, od, window: 0., length: 0., sk: vec![0.; c.names.len()], dom: c.family("rice"), z_tail: [0.; 5], width: 0., geometry: None, vibro: (0., 0.), vibro_speed: 0., unhittable: 0., shape: f64::NAN, arm: 0., unstable: 0. }
    }

    pub fn of(f: &Dict, c: &Consts) -> Res<Feats> {
        let need = |k: &str| f.get(k).filter(|v| !v.is_none()).ok_or_else(|| err(&format!("features lack {k}")));
        let keys = need("keys")?.f() as i64;
        let Val::Dict(sk_d) = need("sk")? else { return Err(err("features' sk is not a dict")) };
        let mut order = Vec::with_capacity(sk_d.0.len());
        let mut sk = vec![0.; c.names.len()];
        for (k, v) in &sk_d.0 {
            let ms_calc::val::Key::S(k) = k else { continue };
            let v = v.f();
            match c.idx.get(k) {
                Some(&i) => {
                    sk[i] = v;
                    order.push((v, c.fam_of[i], c.skip[i]));
                }
                None => order.push((v, c.family(k), c.dominant_skip.iter().any(|x| x == k))),
            }
        }
        let sub = |name: &str, key: &str, default: f64| f.dict(name).and_then(|d| d.get(key)).map_or(default, Val::f);
        let load = sub("endurance", "load", 0.);
        let chord = sub("nps", "chord", 1.);
        let overlap = sub("nps", "overlap", 0.);
        let list = |v: &Val| -> Option<Vec<Val>> {
            match v {
                Val::List(l) | Val::Tuple(l) => Some(l.clone()),
                _ => None,
            }
        };
        let width = f.get("calibration_features").and_then(list).and_then(|l| l.get(8).map(Val::f)).unwrap_or(0.);
        let geometry = f.dict("execution").and_then(|e| e.get("residual_vector")).filter(|v| v.truthy()).and_then(list)
            .map(|l| c.geometry.iter().map(|&i| l[i].f()).collect::<Vec<f64>>());
        Ok(Feats {
            keys,
            overall: need("overall")?.f(),
            od: need("od")?.f(),
            window: f.get("window_shift").map_or(0., Val::f),
            length: f.get("length").map_or(0., Val::f),
            sk,
            dom: c.pick_dominant(order.into_iter()),
            z_tail: [need("ln")?.f(), need("stam")?.f(), load, chord / (keys.max(1) as f64), overlap],
            width,
            geometry,
            vibro: (sub("nps", "vibro_runs", 0.), sub("nps", "vibro_rest", 0.)),
            vibro_speed: sub("nps", "vibro_speed", 0.),
            unhittable: sub("nps", "unhittable", 0.),
            shape: f.get("note_far").map_or(f64::NAN, Val::f),
            arm: f.get("arm_share").map_or(0., Val::f),
            unstable: unstable_of(f.get("hand_repeat").map_or(0., Val::f)),
        })
    }
}

/// Frozen Session tables of one request (the display target's session view).
pub struct PredSession {
    pub warm: bool,
    pub by_keys: HashMap<i64, KeyState>,
    pub charts: HashMap<String, ChartSession>, // charts with plays in the session window
}

pub struct KeyState {
    pub form: Vec<f64>,       // session_form posterior mean: shared + per family
    pub penalty: Vec<f64>,    // warmup penalty(keys, family, activation, 0, 1) per family
    pub session: f64,         // warmup session_cold(keys, session_clock)
    pub session_tau: f64,
    pub fatigue: f64,         // warmup fatigue(keys, session_clock)
    pub activation: Vec<f64>, // activation(keys, family) per family
    pub warmth: f64,          // activation(keys, None): minutes warmed up on the keymode, any family
    pub rust: f64,            // personal::Rust at now: time away from the keymode, warm or not
}

/// What the session knows of one played chart: Session.rate_penalty, chart_correction and retry read it.
#[derive(Clone, Default)]
pub struct ChartSession {
    pub last: Vec<(f64, f64)>,                       // (round(rate, 2), displayed accuracy) of each rate's last finish
    pub retried: bool,
    pub downrates: Vec<(f64, f64)>,                  // (played rate, age factor)
    pub attempts: Vec<(f64, f64, f64, Vec<f64>)>,    // (rate, age factor, error, family loading)
    pub reads: f64,                                  // this session's attempts of the chart: reads the fit hasn't seen
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prediction {
    pub mu: f64,
    pub base_mu: f64,
    pub shift: f64, // session correction + cold penalty (mu − base_mu − unread)
    pub cold: f64,
    pub fatigue: f64, // the session fatigue inside `cold` (`PredModel::blend` gives the per-note forecast the same)
    pub sdm: f64,
    pub sda: f64,
    pub sd: f64,
    /// Half the 80 % range on ln loss (`range`, the blend's part in it once blended): the card's, and the pp chance's spread.
    pub half: f64,
    pub acc_mid: f64,
    pub acc_lo: f64,
    pub acc_hi: f64,
    pub opening_acc: f64,
    pub activation: f64,
    pub warmth: f64, // the keymode's activation: how far into practice the player is, whatever the chart
    pub slope: f64,
    pub tau: f64,
    pub ln: f64, // the chart's LN share: a stable result on it converts to lazer units by it (ms_rec::evidence)
    /// The unread deficit (ln, `PredModel::unread_deficit`), inside `mu` and every accuracy: an offer's rate lands on the target
    /// with the first read counted (user 2026-11-20: "first read −0.2 … give me the end result 96% not 95.8%").
    pub unread: f64,
    /// What the deficit costs in accuracy (learned minus first-read, at construction): the per-note blend later moves acc_mid,
    /// so the note never subtracts a blended number from a plain one ("read 19× −0.3" on a no-SV map, 2026-11-21).
    pub read_cost: f64,
    pub reads: crate::personal::Read,
}

impl Prediction {
    /// The tooltip's note on what reading the chart costs (no deficit: None): "first read −5.2", "read 2× −1.7", "last read
    /// 2018 −3.1" (a last read over a year before `now`, months).
    pub fn read_note(&self, now: f64) -> Option<String> {
        let cost = 100. * self.read_cost;
        let r = self.reads;
        let what = if r.count == 0 { "first read".to_string() } else if now - r.last > 12. { format!("last read {}", 2000 + (r.last / 12.).floor() as i64) } else { format!("read {}×", r.count) };
        (cost >= 0.05).then(|| format!("{what} −{cost:.1}"))
    }
}

/// `PredModel::personal_parts`: each term of the personal forecast's mean (log(1 − accuracy)), mu = their sum.
#[derive(Clone, Debug, Default)]
pub struct PersonalParts {
    pub base: f64,
    pub level: f64,
    pub steep: f64,
    pub far: f64,
    pub shape: f64,
    pub shape_raw: Vec<f64>,
    pub shape_z: Vec<f64>,
    pub recent: f64,
    pub convert: f64,
    pub affinity: f64,
    pub affinity_support: f64,
    pub vibro: bool,
    pub mu: f64,
    pub sdm: f64,
    pub sda: f64,
}

/// The shown range holds 80 % of the results: ±BAND_Z standard deviations of a normal ln loss.
pub const BAND_Z: f64 = 1.2816;

/// Half the shown range on ln loss, for the model's own spread there `sd` and `activation` (minutes): RANGE.0 · sd^RANGE.1 ·
/// exp(RANGE.2 · exp(−activation / RANGE.3)), and in the blend × exp(RANGE_APART · |model − per-note|) (`PredModel::blend`).
/// The model's spread alone belongs to the model's forecast; the card shows the blend, whose misses are smaller and grow with
/// how far its two halves stand apart and with a cold start. Own walk-forward audit (2,591 plays, plan 2026-12-23 B4): ±.96 sd
/// held 92 % at 3.9 points wide; this holds 79 % at 2.3. Fitted on either half of the plays, the other half's interval score
/// 1.190 → .973 and .867 → .696; what else was tried adds nothing on both halves (keymode, SV, session place, days off).
const RANGE: [f64; 4] = [0.192, 0.36, 0.64, 10.];
const RANGE_APART: f64 = 0.85;

/// Half the shown range on ln loss, before the blend's part.
pub fn range(sd: f64, activation: f64) -> f64 {
    RANGE[0] * sd.max(0.).powf(RANGE[1]) * (RANGE[2] * (-activation / RANGE[3]).exp()).exp()
}

/// The card blend's weights (`PredModel::blend`): the blended ln loss = centre + w_model·(model − centre) + w_note·(per-note −
/// centre), centre = the player's usual loss in the keymode (`Fit::centre`). Each weight is one line over keys, its values at 4K
/// and 10K (flat outside). They live in `calib/notenet.json` (`forecast.blend_model` / `blend_note`), refitted with the net.
/// Until 2026-12-19 both were 0.5 × 1.125 at every keymode (`BLEND_STRETCH`, own audit 2026-11-23).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendCurve {
    pub model: [f64; 2],
    pub note: [f64; 2],
}

impl Default for BlendCurve {
    fn default() -> Self {
        BlendCurve { model: [0.5625; 2], note: [0.5625; 2] }
    }
}

impl BlendCurve {
    /// (w_model, w_note) at `keys`.
    pub fn at(&self, keys: i64) -> (f64, f64) {
        let t = ((keys as f64 - 4.) / 6.).clamp(0., 1.);
        (self.model[0] + t * (self.model[1] - self.model[0]), self.note[0] + t * (self.note[1] - self.note[0]))
    }
}

/// What `blend` combines, as card accuracies: the model's forecast, the per-note one (with the model's fatigue), the player's usual
/// loss in the keymode (None: none fitted, the model's stands in) and the hittable share. Start events record them
/// (`blend_inputs`) so the weights can be refitted on what the cards showed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlendInputs {
    pub model: f64,
    pub note: f64,
    pub centre: Option<f64>,
    pub ceiling: f64,
}

impl BlendInputs {
    /// The scale the blend is linear on: ln(1 − unmashed accuracy of the hittable notes).
    pub fn loss(&self, acc: f64) -> f64 {
        (1. - unmash((acc / self.ceiling).min(1.))).max(1e-9).ln()
    }

    pub fn acc(&self, loss: f64) -> f64 {
        self.ceiling * mash_floor(0f64.max(1f64.min(1. - (20f64.min(loss)).exp())))
    }

    /// (model − centre, per-note − centre) in loss.
    pub fn spread(&self) -> (f64, f64) {
        let c = self.loss(self.centre.unwrap_or(self.model));
        (self.loss(self.model) - c, self.loss(self.note) - c)
    }

    /// The blended loss under weights `w`, minus the model's.
    pub fn step(&self, w: (f64, f64)) -> f64 {
        let (m, n) = self.spread();
        w.0 * m + w.1 * n - m
    }

    /// The card's accuracy under weights `w`.
    pub fn blended(&self, w: (f64, f64)) -> f64 {
        self.acc(self.loss(self.model) + self.step(w))
    }
}


/// A learning offer's lowest forecast (user 2026-11-22: "At least 85 %"): a picked skill with no chart at the target in a
/// keymode offers its nearest charts instead (`Choice::learning`), and under this none.
pub const LEARN_FLOOR: f64 = 0.85;

// Mashing a map far above you still scores ~60–70 % (user 2026-11-06: "it's very hard to get below 50% acc"; own lowest
// completed lazer accuracy 68 % over 12,387 plays; the dumps hold top scores only, so this is not fitted). A soft minimum
// of miss rates: 90 % moves < 0.1 pp, 80 % ~0.3 pp, a model 30 % reads ~61 %.
const MASH_MISS: f64 = 0.4;
const MASH_P: f64 = 4.;

/// An accuracy with the mash floor applied.
pub fn mash_floor(acc: f64) -> f64 {
    let miss = 1. - acc;
    1. - miss / (1. + (miss / MASH_MISS).powf(MASH_P)).powf(1. / MASH_P)
}

/// The model accuracy whose mash floor gives `acc` (mash_floor's inverse; a miss rate at or above the floor's ceiling stays it).
pub fn unmash(acc: f64) -> f64 {
    let miss = (1. - acc).clamp(1e-9, MASH_MISS * 0.999);
    1. - (miss.powf(-MASH_P) - MASH_MISS.powf(-MASH_P)).powf(-1. / MASH_P)
}

impl PredModel {
    /// `p` moved to the weighted blend (`BlendCurve`) of its forecast and the per-note one `acc` (plan 2026-11-13b S7: the two
    /// together beat either on the walk-forward audit), every shown accuracy by the same step on the model scale; the per-note
    /// accuracy first takes the model's session fatigue.
    /// A vibro chart keeps its own fit's: the per-note net reads notes hit one by one, and vibro is mashed (user 2026-11-15:
    /// Death Melody listed near the target, set at 78.4 % once blended).
    pub fn blend(&self, p: &mut Prediction, f: &Feats, acc: f64, w: &BlendCurve) {
        let Some(inputs) = self.blend_inputs(p, f, acc) else { return };
        let step = inputs.step(w.at(f.keys));
        (p.mu, p.shift) = (p.mu + step / self.shown.1, p.shift + step / self.shown.1);
        let (mid, (m, n)) = (inputs.loss(p.acc_mid), inputs.spread());
        let wider = (RANGE_APART * (m - n).abs()).exp();
        p.half *= wider;
        for v in [&mut p.acc_lo, &mut p.acc_hi] {
            *v = inputs.acc(mid + step + wider * (inputs.loss(*v) - mid));
        }
        for v in [&mut p.acc_mid, &mut p.opening_acc] {
            *v = inputs.acc(inputs.loss(*v) + step);
        }
    }

    /// What `blend` combines; None on a vibro chart, which `blend` leaves alone.
    pub fn blend_inputs(&self, p: &Prediction, f: &Feats, acc: f64) -> Option<BlendInputs> {
        if self.c.vibro_chart(f) {
            return None;
        }
        // loss of the hittable notes = a + b·y + judged over the model scale y; the per-note forecast reads the hittable notes only
        let (a, b, judged) = (self.shown.0, self.shown.1, self.judged_ln * f.z_tail[0]);
        let scale = BlendInputs { ceiling: 1. - f.unhittable, ..BlendInputs::default() };
        // the per-note forecast has no session fatigue of its own (own walk-forward 2026-12-12: the blend's misses grew with
        // recent played minutes, −.009 → +.063 log error, the model's alone stayed flat): it takes the model's. It has the session
        // warm-up already: given the model's too, the first five minutes came out .13 log error too low (+.017 pp |error|). A load
        // term of its own in the θ forecast (thetafc held-out songs, τ 60–1920 × onset 0–120, own and tester, 2026-12-13) found
        // nothing: best −.0012 ± .0007 pp, the fitted sign mostly warm-up.
        let note = scale.acc((1. - unmash(acc)).max(1e-9).ln() + b * p.fatigue);
        Some(BlendInputs { model: p.acc_mid, note, centre: self.centre.get(&f.keys).map(|c| scale.acc(a + b * c + judged)), ..scale })
    }

    /// score_into for one chart: None (nothing rateable) or (best (rate, value), proposal (quality, rate, group),
    /// the best rate's prediction, whether the best is a learning offer: under the target at every rate of the range).
    #[allow(clippy::type_complexity)]
    fn score_chart(&self, ctx: &Ctx, picks: &Picks<'_>, entries: &[Slot], key: &str, bid: Option<i64>, session: &PredSession)
                   -> Res<Option<(Option<(f64, f64)>, Option<(f64, f64, &'static str)>, Option<Prediction>, bool)>> {
        let paced = Ctx { rates: self.vibro_rates(entries, ctx.rates), ..*ctx };
        let ctx = &paced;
        let mut rated: Vec<(&Offer, u8, Prediction, Option<f64>)> = Vec::new();
        let (mut learned, mut keys) = (false, 4);
        for e in entries {
            let Some(feats) = &e.feats else { continue };
            if !e.offer.static_ok(ctx.version) || !(ctx.rates.0 - 1e-6..=ctx.rates.1 + 1e-6).contains(&e.offer.rate) {
                continue;
            }
            let pick = ctx.skills.then(|| picks.of(e));
            let s = pick.as_ref().map(|p| p.strength);
            if s == Some(0.) {
                continue;
            }
            let fixed = match e.fixed.as_ref().filter(|_| picks.fits) {
                Some(x) => std::borrow::Cow::Borrowed(x),
                None => std::borrow::Cow::Owned(self.fixed(&e.entry().and_then(|e| e.feats).ok_or_else(|| err("a stored rate is unreadable"))?, key, bid, e.offer.rate)),
            };
            let p = self.predict_fixed(feats, &fixed, key, bid, e.offer.rate, session)?;
            learned |= pick.is_some_and(|p| p.sv);
            keys = feats.keys;
            rated.push((&e.offer, fixed.group, p, s));
        }
        if rated.is_empty() {
            return Ok(None);
        }
        // An SV map in an SV Skills playlist is judged as learned (user 2026-11-27: "count your acc AFTER learning the SV not
        // sightread"): its reading deficit leaves the accuracy the rate is solved on; the offer keeps the first-read forecast.
        let firsts: Vec<Prediction> = if learned { rated.iter().map(|r| r.2.clone()).collect() } else { Vec::new() };
        if learned {
            for r in &mut rated {
                let p = &mut r.2;
                (p.acc_mid, p.opening_acc) = ((p.acc_mid + p.read_cost).min(MAX_HIGH), (p.opening_acc + p.read_cost).min(MAX_HIGH));
            }
        }
        let own = Ctx { learned, ..*ctx };
        let ctx = &own;
        let target = ctx.central();
        // Rates whose last finish (14 days) missed the target by more than MISS_TOL: not offered again, the next rate
        // comes from that result (user 2026-10-13: "not get picked exactly the same rate even though it's not accurate").
        let missed = |rate: f64| session.charts.get(key).and_then(|c| c.last.iter().find(|x| x.0 == round2(rate))).map(|x| x.1).filter(|acc| (acc - target).abs() > MISS_TOL);
        let shift_of = |i: usize| ctx.rate_shift(&rated[i].2, target);
        let mut a = 0;
        for i in 1..rated.len() {
            if shift_of(i).abs() < shift_of(a).abs() {
                a = i;
            }
        }
        let (o, group, e, sa) = (rated[a].0, rated[a].1, &rated[a].2, rated[a].3);
        let r = o.rate;
        let mut slope = e.slope;
        if rated.len() > 1 {
            let mut nearest: Option<usize> = None;
            for (i, v) in rated.iter().enumerate() {
                if (v.0.rate - r).abs() > 0.015 && nearest.is_none_or(|n| (v.0.rate - r).abs() < (rated[n].0.rate - r).abs()) {
                    nearest = Some(i);
                }
            }
            if let Some(n) = nearest {
                let (rr, ee) = (rated[n].0.rate, &rated[n].2);
                let empirical = ((1. - ee.acc_mid).max(1e-6).ln() - (1. - e.acc_mid).max(1e-6).ln()) / (rr / r).ln();
                if empirical > 0.2 {
                    slope = 8f64.min(0.5f64.max(empirical));
                }
            }
        }
        let shift = ctx.rate_shift(e, target) / slope;
        let mut proposal = round2((r * shift.exp()).clamp(ctx.rates.0, ctx.rates.1));
        let has = |x: f64| entries.iter().any(|e| e.offer.rate == x);
        let eligible_a = ctx.eligible(e);
        if !eligible_a && has(proposal) && shift != 0. {
            let direction: i64 = if shift < 0. { -1 } else { 1 };
            let mut step = if direction < 0 { (r * 100. - 1e-8).floor() as i64 } else { (r * 100. + 1e-8).ceil() as i64 };
            while (ctx.rates.0..=ctx.rates.1).contains(&(step as f64 / 100.)) && has(step as f64 / 100.) {
                step += direction;
            }
            if (ctx.rates.0..=ctx.rates.1).contains(&(step as f64 / 100.)) {
                proposal = step as f64 / 100.;
            }
        }
        let anchor_missed = missed(r);
        if let Some(acc) = anchor_missed {
            // The anchor is a rate you just missed: move from your result, not the forecast.
            let shift = ((1. - target).ln() - (1. - acc).max(1e-6).ln()) / slope;
            proposal = round2((r * shift.exp()).clamp(ctx.rates.0, ctx.rates.1));
            if proposal == round2(r) {
                proposal = round2((r + if shift > 0. { 0.01 } else { -0.01 }).clamp(ctx.rates.0, ctx.rates.1));
            }
        }
        let mut prop = None;
        if !has(proposal) && (!eligible_a || (e.acc_mid - target).abs() > ACC_TOL || anchor_missed.is_some()) {
            let nps = if ctx.skills { o.nps } else { o.nps * proposal / r };
            if let Some(q) = ctx.value(o, sa, nps, e, target, proposal, target) {
                prop = Some((q, proposal, groups()[usize::from(group)].0));
            }
        }
        // The band only says which rates may be offered; the one offered is the closest to the target (user 2026-11-05: 0.82×
        // at 94.9 % for a 96 % target, because the denser rate scored higher anywhere in the band). Value breaks ties.
        let mut best: Option<(usize, f64)> = None;
        for (i, &(o, _, ref e, s)) in rated.iter().enumerate() {
            if missed(o.rate).is_some() || !ctx.eligible(e) || o.special.is_some_and(|i| !(ctx.skills && ctx.wants_special[crate::skills::tree_index(keys)][i])) {
                continue;
            }
            if let Some(v) = ctx.value(o, s, o.nps, e, e.acc_mid, o.rate, target) {
                if best.is_none_or(|b| nearer((e.acc_mid, v), (rated[b.0].2.acc_mid, b.1), target)) {
                    best = Some((i, v));
                }
            }
        }
        // No rate of the range reaches the target: on the Skills tab the rate nearest to it stands as a learning offer (user
        // 2026-11-22: 10K Invert never reached 96 % at any rate, so the skill was never offered there; "offer the easiest
        // anyway"). Too hard only, and under LEARN_FLOOR none is.
        let mut learning = false;
        if best.is_none() && ctx.skills {
            let low = ctx.band().0 - 0.1 * ctx.err();
            for (i, &(o, _, ref e, s)) in rated.iter().enumerate() {
                if missed(o.rate).is_some() || !(LEARN_FLOOR..low).contains(&e.acc_mid) || o.special.is_some_and(|i| !ctx.wants_special[crate::skills::tree_index(keys)][i]) {
                    continue;
                }
                if let Some(v) = ctx.value(o, s, o.nps, e, e.acc_mid, o.rate, target) {
                    if best.is_none_or(|b| nearer((e.acc_mid, v), (rated[b.0].2.acc_mid, b.1), target)) {
                        best = Some((i, v));
                    }
                }
            }
            learning = best.is_some();
        }
        // Picked with the first rate's target (as the Builder did); valued with its own, as the worker's re-score did.
        let best_out = best.and_then(|(i, _)| {
            let (o, e, s) = (rated[i].0, &rated[i].2, rated[i].3);
            ctx.value(o, s, o.nps, e, e.acc_mid, o.rate, ctx.central()).map(|v| (o.rate, v))
        });
        let mut firsts = firsts;
        Ok(Some((best_out, prop, best.map(|(i, _)| if learned { firsts.swap_remove(i) } else { rated.swap_remove(i).2 }), learning)))
    }
    /// nps._group: the chart's leading pattern family (GROUPS index): the strongest of each fit family's members.
    pub fn group(&self, f: &Feats) -> usize {
        let groups = groups();
        let g = |names: &[&str]| names.iter().map(|n| self.c.idx.get(*n).map_or(0., |&i| f.sk[i])).fold(f64::NEG_INFINITY, f64::max);
        let values: Vec<f64> = groups.iter().map(|m| g(&m.1)).collect();
        let mut best = 0;
        for i in 1..values.len() {
            if values[i] > values[best] {
                best = i;
            }
        }
        best
    }

    fn dominant(&self, f: &Feats) -> usize {
        self.c.dominant(f)
    }

    fn family_weights(&self, f: &Feats) -> Vec<f64> {
        self.c.family_weights(f)
    }

    fn mode(&self, k: i64) -> &Mode {
        self.modes.get(k).unwrap_or(&self.fallback)
    }


    fn gap_term(&self, f: &Feats, level: Option<f64>) -> f64 {
        self.gap_parts(f, level).iter().map(|x| x.1).sum()
    }

    /// The population's pattern-type corrections: (part index into `gap_part_names`, log term) per fitted part.
    pub fn gap_parts(&self, f: &Feats, level: Option<f64>) -> Vec<(usize, f64)> {
        // 8K–10K borrow nothing: 7K's whole made DEV worse, and 7K's × e^(−b·(keys − 7)) made the own walk-forward audit worse
        // at b = .3, .8 and 2 (plan 2026-12-08 6c)
        let k = if self.pop.gap.get(f.keys).is_some() {
            f.keys
        } else if self.c.gap_borrow.contains(&f.keys) {
            self.c.gap_shared
        } else {
            return Vec::new();
        };
        let (Some(parts), Some(level)) = (self.pop.gap.get(k), level) else { return Vec::new() };
        let means = self.pop.share_mean.get(k);
        let knots = &self.c.gap_knots;
        let g = ((f.overall.max(0.05)).ln() - level).clamp(knots[0], knots[knots.len() - 1]);
        let hats: Vec<f64> = (0..knots.len()).map(|i| {
            let kk = knots[i];
            let lo = if i > 0 { knots[i - 1] } else { kk - 1. };
            let hi = if i + 1 < knots.len() { knots[i + 1] } else { kk + 1. };
            1f64.min(0f64.max(((g - lo) / (kk - lo)).min((hi - g) / (hi - kk))))
        }).collect();
        let mut out = Vec::new();
        for (p, cs) in parts {
            // "shape": the chart's own curve over ability from the note model, nothing on a chart it did not rate
            // (a keymode borrowing the curves reads it against its own charts' mean)
            let shape = self.c.gap_part_names[*p] == "shape";
            let share = self.c.part_share(f, *p);
            if share.is_nan() {
                continue;
            }
            let mean = if shape { self.pop.share_mean.get(f.keys).or(means) } else { means }.map_or(0., |m| m[*p]);
            let mut s = 0.;
            for (c, h) in cs.iter().zip(&hats) {
                s += c * h;
            }
            out.push((*p, (share - mean) * s));
        }
        out
    }

    /// recommend.base_of → (value, n public rows)
    pub fn base_of(&self, f: &Feats, b: Option<i64>, rate: f64, level: Option<f64>) -> (f64, f64) {
        let pop = &self.pop;
        let s = pop.slope(f.keys);
        let c = *pop.window.get(f.keys).or(pop.window.get(0)).unwrap_or(&0.);
        let (mut mb, mut n_mb) = b.and_then(|b| pop.mb.get(&b).copied()).unwrap_or((0., 0.));
        if let Some(anchors) = b.and_then(|b| pop.mbr.get(&b)) {
            if rate > 0. && !anchors.is_empty() {
                let xs: Vec<f64> = anchors.iter().map(|a| a.0).collect();
                mb = interp(rate.ln(), &xs, &anchors.iter().map(|a| a.1).collect::<Vec<_>>());
                n_mb = interp(rate.ln(), &xs, &anchors.iter().map(|a| a.2).collect::<Vec<_>>());
            }
        }
        let lr = f.overall.max(0.05).ln();
        let curve = pop.curve(f.keys);
        let bend = (lr - pop.knee.ln()).max(0.).powi(2);
        (s * lr + curve * bend + c * (64. - 3. * f.od).max(10.).ln() + ms_calc::mods::window_law(f.window) + mb + self.gap_term(f, level), n_mb)
    }

    /// The deficit (ln) of the next play of a chart not yet learned (`personal::Reading`): 0 on a chart read before its first
    /// known play.
    pub fn unread_deficit(&self, f: &Feats, chart: &str, s: &PredSession) -> f64 {
        self.unread(f.keys, crate::personal::sv_rating(f, &self.c), chart, s)
    }

    fn unread(&self, keys: i64, sv: f64, chart: &str, s: &PredSession) -> f64 {
        let reads = self.plays.get(chart).map_or(0., |r| r.weight) + s.charts.get(chart).map_or(0., |c| c.reads);
        if reads.is_infinite() { 0. } else { self.reading.deficit(keys, sv, reads) }
    }

    pub fn chart_affinity(&self, chart: &str, rate: f64, k: i64) -> (f64, f64) {
        let (mut a, mut n_c) = self.aff.get(chart).copied().unwrap_or((0., 0.));
        if let Some((xs, vs, ns)) = self.rate_aff.get(chart) {
            if !xs.is_empty() && rate != 0. {
                a = interp(rate.ln(), xs, vs);
                n_c = interp(rate.ln(), xs, ns);
            }
        }
        if let Some(&(lo, hi)) = self.rate_support.get(chart) {
            if rate != 0. {
                let distance = 0f64.max((lo / rate).ln()).max((rate / hi).ln());
                let bw = *self.rate_bandwidth.get(k).or(self.rate_bandwidth.get(0)).unwrap();
                let transfer = (-0.5 * (distance / bw).powi(2)).exp();
                if a <= 0. || rate < lo {
                    a *= transfer;
                }
                n_c *= transfer * transfer;
            }
        }
        (a, n_c)
    }

    pub fn zvec(&self, f: &Feats, mu: f64) -> Vec<f64> {
        self.c.zvec(f, mu)
    }

    /// Personal.level_of, `recent_offset`: the terms of `personal` around the shape.
    /// The chart's distance from the player's level in the keymode, ln(overall) − level (what `gap_parts` reads, before its
    /// clamp to the knots); None without a level.
    pub fn gap_of(&self, f: &Feats) -> Option<f64> {
        self.levels.get(&f.keys).map(|l| f.overall.max(0.05).ln() - l)
    }

    pub fn level_of(&self, k: i64) -> f64 {
        self.level.get(&k).map_or(self.glob + 0.3, |l| l.0)
    }

    pub fn recent_offset(&self, f: &Feats) -> f64 {
        let Some((rm, rs, beta)) = self.recent.get(&f.keys) else { return 0. };
        let shares: Vec<f64> = self.c.recent_idx.iter().map(|&i| f.sk[i]).collect();
        let hinge = (shares[shares.len() - 1] - 0.7).max(0.);
        shares.iter().chain(std::iter::once(&hinge)).enumerate().map(|(i, v)| (v - rm[i]) / rs[i] * beta[i]).sum()
    }


    /// Personal.predict → (mu, model sd, attempt sd)
    pub fn personal(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64) -> (f64, f64, f64) {
        let p = self.personal_parts(f, chart, b, rate);
        (p.mu, p.sdm, p.sda)
    }

    /// `personal` term by term (the audit's shape trace reads these; one owner, so the trace can't drift from the forecast).
    pub fn personal_parts(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64) -> PersonalParts {
        if let Some(v) = self.vibro.as_ref().filter(|_| self.c.vibro_chart(f)) {
            return PersonalParts { vibro: true, ..v.personal_parts(f, chart, b, rate) };
        }
        let k = f.keys;
        let (base, n_mb) = self.base_of(f, b, rate, self.levels.get(&k).copied());
        let (l, lv, sd) = self.level.get(&k).copied().unwrap_or((self.glob + 0.3, 0.25, self.sd_all));
        let mut parts = PersonalParts { base, level: l, ..PersonalParts::default() };
        let mut mu = l + base;
        if let Some(&(centre, steep)) = self.steep.get(&k) {
            parts.steep = steep * (f.overall.max(0.05).ln() - centre);
            mu += parts.steep;
        }
        if let Some(&(centre, far)) = self.far.get(&k).filter(|_| f.shape.is_finite()) {
            parts.far = far * (f.shape - centre);
            mu += parts.far;
        }
        if let Some((zm, zs, beta)) = self.shape.get(&k) {
            let z = self.zvec(f, mu);
            parts.shape_z = (0..z.len()).map(|i| (z[i] - zm[i]) / zs[i]).collect();
            parts.shape_raw = z;
            parts.shape = parts.shape_z.iter().zip(beta).map(|(z, b)| z * b).sum();
            mu += parts.shape;
        }
        if self.recent.contains_key(&k) {
            parts.recent = self.recent_offset(f);
            mu += parts.recent;
        }
        if let Some(&(share, step)) = self.convert.get(&k) {
            parts.convert = step * (f64::from(u8::from(self.converts.contains(chart))) - share);
            mu += parts.convert;
        }
        let (a, n_c) = self.chart_affinity(chart, rate, k);
        (parts.affinity, parts.affinity_support) = (a, n_c);
        mu += a;
        let var = lv + self.pop.tau2 * self.pop.kappa / (n_mb + self.pop.kappa) + self.tau2_c * self.kap_c / (n_c + self.kap_c);
        PersonalParts { mu, sdm: var.sqrt(), sda: sd, ..parts }
    }


    /// Personal.rate_response: warmup.score_rate_slope + public/personal rate evidence around this rate.
    pub fn rate_response(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64, weights: &[f64]) -> f64 {
        let k = f.keys;
        let physical = self.slopes.physical(f, weights);
        let (lo, hi) = (rate / 1.01, rate * 1.01);
        let level = self.levels.get(&k).copied();
        let left = self.base_of(f, b, lo, level).0 + self.chart_affinity(chart, lo, k).0;
        let right = self.base_of(f, b, hi, level).0 + self.chart_affinity(chart, hi, k).0;
        (physical + (right - left) / (hi / lo).ln()).clamp(1., 8.)
    }

    /// Personal.rate_loss
    pub fn rate_loss(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64, loss: f64, weights: &[f64]) -> f64 {
        self.lost(f, chart, b, rate, loss, self.slopes.elasticity(f, weights))
    }

    fn lost(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64, loss: f64, elasticity: f64) -> f64 {
        if loss <= 0. {
            return 0.;
        }
        let k = f.keys;
        let slope = self.pop.slope(k);
        let curve = self.pop.curve(k);
        let knee = self.pop.knee.ln();
        let old = f.overall.max(0.05).ln();
        let new = (f.overall * (elasticity * loss).exp()).max(0.05).ln();
        let mut shift = slope * (new - old) + curve * ((new - knee).max(0.).powi(2) - (old - knee).max(0.).powi(2));
        if let Some(anchors) = b.and_then(|b| self.pop.mbr.get(&b)).filter(|a| !a.is_empty()) {
            let xs: Vec<f64> = anchors.iter().map(|a| a.0).collect();
            let ys: Vec<f64> = anchors.iter().map(|a| a.1).collect();
            shift += interp(rate.ln() + loss, &xs, &ys) - interp(rate.ln(), &xs, &ys);
        }
        if self.aff.contains_key(chart) {
            shift += self.chart_affinity(chart, rate * loss.exp(), k).0 - self.chart_affinity(chart, rate, k).0;
        }
        shift.max(0.)
    }

    /// Session.rate_penalty + chart_correction − retry of a chart with plays in the window. The shared form posterior
    /// marginalizes chart error; conditional on it, repeated measurements update the chart's own residual, so a bad
    /// forecast stays evidence about THIS chart even when downweighted as evidence about every other map.
    fn played(&self, f: &Feats, chart: &str, rate: f64, st: &KeyState, s: &PredSession, variance: f64) -> f64 {
        let Some(cs) = s.charts.get(chart) else { return 0. };
        let mut penalty: f64 = 0.;
        for &(actual, age) in cs.downrates.iter().filter(|d| rate > d.0) {
            penalty = penalty.max((2.8 * (rate / actual).ln()).min(0.8) * age);
        }
        let mut correction = 0.;
        if variance > 0. {
            let bandwidth = *self.rate_bandwidth.get(f.keys).or(self.rate_bandwidth.get(0)).unwrap_or(&1.);
            // a play on an unstable chart says less about it, both ways (user 2026-11-26)
            let noise = (self.sd_att.get(&f.keys).copied().unwrap_or(self.sd_all) * spread_factor(f)).powi(2).max(1e-4);
            let (mut precision, mut numerator) = (1. / variance.max(1e-6), 0.);
            for (at, age, error, loading) in &cs.attempts {
                let transfer = (-0.5 * ((rate / at).ln() / bandwidth).powi(2)).exp();
                let weight = transfer * age / noise;
                numerator += weight * (error - st.form[0] - loading.iter().zip(&st.form[1..]).map(|(a, b)| a * b).sum::<f64>());
                precision += weight;
            }
            correction = numerator / precision;
        }
        penalty + correction - if cs.retried { self.retry } else { 0. }
    }

    pub fn predict(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64, s: &PredSession) -> Res<Prediction> {
        self.predict_fixed(f, &self.fixed(f, chart, b, rate), chart, b, rate, s)
    }

    /// The part of `predict` that no play changes until the next fit.
    pub fn fixed(&self, f: &Feats, chart: &str, b: Option<i64>, rate: f64) -> Fixed {
        let weights = self.family_weights(f);
        let slope = self.rate_response(f, chart, b, rate, &weights);
        let (mu, sdm, sda) = self.personal(f, chart, b, rate);
        // the measured factor is on the whole spread (`hypot(sda, sdm)`); the chart's own swing is the attempt part, so sda takes it
        let x = spread_factor(f);
        let sda = ((x * x - 1.) * (sda * sda + sdm * sdm) + sda * sda).sqrt();
        Fixed { slope, mu, sdm, sda, sv: crate::personal::sv_rating(f, &self.c), elasticity: self.slopes.elasticity(f, &weights), group: self.group(f) as u8, weights: weights.into() }
    }

    /// The forecast of a chart-rate at the session's state. Of `f` only the numbers `Feats::lite` keeps are read.
    pub fn predict_fixed(&self, f: &Feats, fixed: &Fixed, chart: &str, b: Option<i64>, rate: f64, s: &PredSession) -> Res<Prediction> {
        let k = f.keys;
        let (weights, slope, sdm, sda) = (&fixed.weights[..], fixed.slope, fixed.sdm, fixed.sda);
        let mut mu = fixed.mu;
        let unread = self.unread(f.keys, fixed.sv, chart, s);
        let base_mu = mu;
        let mode = self.mode(k);
        let st = s.by_keys.get(&k).ok_or_else(|| err(&format!("predictor session lacks {k}K")))?;
        let dominant = || self.dominant(f);
        // Session._historical_cold at `seconds`, with the session's fatigue at `tired` of its value
        let historical_at = |seconds: f64, tired: f64| -> f64 {
            if s.warm {
                return 0.;
            }
            let d = 0f64.max(10f64.min(seconds / 60.));
            let over = |tau: f64| if d > 0.001 { -(-d / tau).exp_m1() * tau / d } else { 1. };
            let mean = over(mode.tau);
            let session = st.session * over(st.session_tau) + tired * st.fatigue;
            if mode.log_rate {
                let mut loss = 0.;
                for (i, &w) in weights.iter().enumerate() {
                    if w != 0. {
                        loss += w * st.penalty[i];
                    }
                }
                self.lost(f, chart, b, rate, loss * mean + session, fixed.elasticity)
            } else {
                st.penalty[dominant()] * mean + session
            }
        };
        let historical = |seconds: f64| historical_at(seconds, 1.);
        let seconds = f.length / 1000. / rate.max(0.01);
        let cold = historical(seconds) + st.rust;
        let fatigue = cold - historical_at(seconds, 0.) - st.rust;
        let mut correction = st.form[0];
        let total: f64 = weights.iter().sum();
        for (i, &w) in weights.iter().enumerate() {
            correction += if total > 0. { w / total } else { 1. / weights.len() as f64 } * st.form[i + 1];
        }
        let shift = correction + cold + self.played(f, chart, rate, st, s, sdm * sdm);
        mu += shift + unread;
        let (a, bb, judged) = (self.shown.0, self.shown.1, self.judged_ln * f.z_tail[0]);
        let shown = |y: f64| (1. - f.unhittable) * mash_floor(0f64.max(1f64.min(1. - (20f64.min(a + bb * y + judged)).exp())));
        let spread = sda.hypot(sdm);
        let opening = historical(0.) + st.rust;
        let activation = if s.warm {
            10.
        } else if !mode.log_rate {
            st.activation[dominant()]
        } else {
            weights.iter().zip(&st.activation).filter(|(w, _)| **w != 0.).map(|(w, v)| w * v).sum()
        };
        let half = range(bb * spread, activation);
        Ok(Prediction {
            mu,
            base_mu,
            shift,
            cold,
            fatigue,
            sdm,
            sda,
            sd: (sda * sda + sdm * sdm).sqrt(),
            acc_mid: shown(mu),
            half,
            acc_lo: shown(mu + half / bb),
            acc_hi: shown(mu - half / bb),
            opening_acc: shown(mu + 0f64.max(opening - cold)),
            activation,
            warmth: if s.warm { 10. } else { st.warmth },
            slope,
            tau: mode.tau,
            ln: f.z_tail[0],
            unread,
            read_cost: shown(mu - unread) - shown(mu),
            reads: {
                let mut r = self.plays.get(chart).copied().unwrap_or_default();
                let now = s.charts.get(chart).map_or(0., |c| c.reads);
                r.count += now as usize;
                if now > 0. {
                    r.last = f64::INFINITY; // this session
                }
                r
            },
        })
    }
}

/// nps.profile: skill shares and structure, unit length.
pub fn profile_of(f: &Dict, names: &[String]) -> Vec<f64> {
    let num = |d: Option<&Dict>, k: &str, default: f64| d.and_then(|d| d.get(k)).map_or(default, Val::f);
    let (sk, st) = (f.dict("sk"), f.dict("nps"));
    let mut v: Vec<f64> = names.iter().map(|k| num(sk, k, 0.)).collect();
    v.extend([0.65 * 2f64.min(num(st, "chord", 1.) - 1.), num(st, "wide", 0.), num(st, "repeat", 0.), num(st, "overlap", 0.),
              0.5 * 2f64.min(num(st, "burst", 1.)), 0.6 * num(st, "active", 0.5), 0.35 * 2f64.min(num(st, "rhythm", 0.))]);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(0.001);
    v.into_iter().map(|x| x / norm).collect()
}

/// str(value) of a stored identity.
fn text(v: &Val) -> String {
    match v {
        Val::Str(s) => s.clone(),
        Val::Int(i) => i.to_string(),
        Val::F(x) => x.to_string(),
        other => format!("{other:?}"),
    }
}

/// Measured rates, public map effects and the player's level.
#[cfg(test)]
mod model_tests {
    use super::*;

    #[test]
    fn unmash_inverts_the_mash_floor() {
        for acc in [0.99, 0.95, 0.85, 0.7, 0.65] {
            assert!((mash_floor(unmash(acc)) - acc).abs() < 1e-9, "{acc}");
        }
    }

    fn feats(keys: i64, overall: f64, skills: serde_json::Value, c: &Consts) -> Feats {
        let mut f = Feats::skills(&skills, c);
        (f.keys, f.overall, f.od) = (keys, overall, 8.);
        f
    }

    fn model(pop: Pop) -> PredModel {
        let c = Arc::new(Consts::standard());
        PredModel { c, pop: Arc::new(Pop { tau2: 0.1, kappa: 3., knee: 4., ..pop }), levels: HashMap::default(), level: [(7, (-3., 0.01, 0.2))].into_iter().collect(), glob: -3., sd_all: 0.2,
                    shape: HashMap::default(), steep: HashMap::default(), far: HashMap::default(), centre: HashMap::default(), recent: HashMap::default(), convert: HashMap::default(), converts: Arc::default(), aff: [("known".to_string(), (-0.6, 10.))].into_iter().collect(), rate_aff: HashMap::default(),
                    rate_support: [("known".to_string(), (1., 1.))].into_iter().collect(), rate_bandwidth: ByKeys { map: [(0, 0.18), (7, 0.12)].into_iter().collect() }, tau2_c: 0.12, kap_c: 2.,
                    shown: (0.75f64.ln(), 1.), judged_ln: 0., retry: 0., reading: Default::default(), plays: HashMap::default(), sd_att: [(7, 0.2)].into_iter().collect(), slopes: Arc::new(Slopes::default()), modes: ByKeys::default(), fallback: Mode::default(), vibro: None, vibro_pace: None }
    }

    fn plain(m: &PredModel) -> Feats {
        Feats::bare(7, 5., 8., &m.c)
    }

    #[test]
    fn vibro_pace_is_the_median_of_the_last_30_vibro_plays() {
        assert_eq!(vibro_pace(&[(1., 12.); 4]), None);
        let mut plays: Vec<(f64, f64)> = (0..30).map(|i| (100. + i as f64, 12.)).collect();
        plays.extend((0..40).map(|i| (i as f64, 8.))); // older and slower: outside the last 30
        plays.push((200., 0.)); // a chart with no runs
        assert_eq!(vibro_pace(&plays), Some(12.));
    }

    #[test]
    fn a_vibro_chart_is_mostly_runs_with_little_else() {
        let c = Consts::standard();
        let with = |share: f64, rest: f64| Feats { vibro: (share, rest), ..Feats::bare(4, 15., 8., &c) };
        assert!(c.vibro_chart(&with(0.6, 9.)), "a vibro dan song");
        assert!(!c.vibro_chart(&with(0.26, 27.6)), "REFORM Iota: a quarter vibro, dense rice besides");
        assert!(!c.vibro_chart(&with(0.01, 5.)), "almost no runs"); // VIBRO_ONLY .02 since calc bc901ee5b05a
    }

    #[test]
    fn a_vibro_chart_reads_the_vibro_fit_and_other_charts_the_ability_fit() {
        let mut m = model(Pop::default());
        let mut own = model(Pop::default());
        own.glob = -5.;
        own.level.clear();
        let own = Arc::new(own);
        m.vibro = Some(own.clone());
        let plain = plain(&m);
        let mut vibro = plain.clone();
        vibro.vibro = (1., 0.);
        assert!(m.c.vibro_chart(&vibro) && !m.c.vibro_chart(&plain));
        assert_eq!(m.personal(&plain, "known", None, 1.).0, model(Pop::default()).personal(&plain, "known", None, 1.).0);
        assert_eq!(m.personal(&vibro, "known", None, 1.), own.personal(&vibro, "known", None, 1.));
        assert!(m.personal(&vibro, "known", None, 1.).0 < m.personal(&plain, "known", None, 1.).0 - 1.);
        // the per-note forecast leaves a vibro chart alone
        let mut p = Prediction { acc_mid: 0.96, ..Prediction::default() };
        m.blend(&mut p, &vibro, 0.7, &BlendCurve::default());
        assert_eq!(p.acc_mid, 0.96);
    }

    /// Own audit 2026-11-23: the plain average of the model's and the net's forecast sat too close to the player's usual accuracy;
    /// weights 0.5 × 1.125 around the centre (the 2026-11-23 to 2026-12-19 rule) land 1.125× the average's distance from it.
    #[test]
    fn the_blend_lands_past_the_average_on_the_far_side_of_the_players_usual_loss() {
        let mut m = model(Pop::default());
        let f = plain(&m);
        let (a, bb) = m.shown;
        let y = |acc: f64| ((1. - acc).ln() - a) / bb;
        let blended = |m: &PredModel, w: &BlendCurve| {
            let mut p = Prediction { acc_mid: 0.93, mu: y(0.93), ..Prediction::default() };
            m.blend(&mut p, &f, 0.91, w);
            p
        };
        let average = blended(&m, &BlendCurve { model: [0.5; 2], note: [0.5; 2] }); // no centre: around the model's own
        assert!((y(average.acc_mid) - 0.5 * (y(0.93) + y(0.91))).abs() < 0.02, "{}", average.acc_mid);
        m.centre.insert(f.keys, y(0.96));
        let stretched = blended(&m, &BlendCurve::default());
        let ratio = (y(stretched.acc_mid) - y(0.96)) / (y(average.acc_mid) - y(0.96));
        assert!((ratio - 1.125).abs() < 0.02 && stretched.acc_mid < average.acc_mid, "{ratio} {} {}", stretched.acc_mid, average.acc_mid);
        assert!(((stretched.mu - average.mu) - (y(stretched.acc_mid) - y(average.acc_mid))).abs() < 0.01); // the model scale moves by the same step
        // the recorded inputs give the card's accuracy back
        let p = Prediction { acc_mid: 0.93, mu: y(0.93), ..Prediction::default() };
        let inputs = m.blend_inputs(&p, &f, 0.91).unwrap();
        assert!((inputs.blended(BlendCurve::default().at(f.keys)) - stretched.acc_mid).abs() < 1e-9);
        // a curve over keys: its ends at 4K and 10K, flat past them
        let w = BlendCurve { model: [0.4, 0.7], note: [0.6, 0.3] };
        assert_eq!((w.at(1), w.at(4), w.at(10), w.at(18)), ((0.4, 0.6), (0.4, 0.6), (0.7, 0.3), (0.7, 0.3)));
        assert!((w.at(7).0 - 0.55).abs() < 1e-12);
    }

    #[test]
    fn exact_rate_affinity_stays_intact_far_rate_weakens_and_uncertainty_grows() {
        let mut m = model(Pop::default());
        let f = plain(&m);
        let (exact, fast, slow) = (m.personal(&f, "known", None, 1.), m.personal(&f, "known", None, 1.5), m.personal(&f, "known", None, 0.75));
        assert!((exact.0 + 3.6).abs() < 1e-12);
        assert!(exact.0 < slow.0 && slow.0 < fast.0 && fast.0 < -3.);
        assert!(exact.1 < slow.1 && slow.1 < fast.1);
        // A bad high-rate history must also fade at a much easier rate.
        m.aff.insert("known".into(), (0.6, 10.));
        assert!(m.personal(&f, "known", None, 0.75).0 < m.personal(&f, "known", None, 1.).0);
    }

    #[test]
    fn interpolation_inside_measured_rate_range_is_preserved() {
        let mut m = model(Pop::default());
        m.rate_support.insert("known".into(), (0.75, 1.5));
        m.rate_aff.insert("known".into(), (vec![0.75f64.ln(), 1.5f64.ln()], vec![-0.7, -0.3], vec![5., 5.]));
        let f = plain(&m);
        assert!((m.personal(&f, "known", None, (0.75f64 * 1.5).sqrt()).0 + 3.5).abs() < 1e-12);
    }

    #[test]
    fn bad_lower_rate_result_does_not_disappear_on_uprates() {
        // the map's base rises 2·log(rate/.78)
        let mut pop = Pop::default();
        pop.mbr.insert(1, vec![(0.78f64.ln(), 0., 300.), (2f64.ln(), 2. * (2. / 0.78f64).ln(), 300.)]);
        let mut m = model(pop);
        m.aff.insert("known".into(), (0.6, 10.));
        m.rate_support.insert("known".into(), (0.78, 0.78));
        m.rate_bandwidth.map.insert(7, 0.08);
        let f = plain(&m);
        let p: Vec<(f64, f64, f64)> = [0.78, 0.79, 0.9, 1.].iter().map(|r| m.personal(&f, "known", Some(1), *r)).collect();
        assert!(p.windows(2).all(|w| w[1].0 > w[0].0 && w[1].1 > w[0].1));
        assert_eq!(m.chart_affinity("known", 0.9, 7).0, 0.6);
        let below = m.chart_affinity("known", 0.7, 7).0;
        assert!(0. < below && below < 0.6);
        assert_eq!(m.chart_affinity("unplayed", 0.9, 7), (0., 0.));
    }

    /// An unread SV chart's forecast and offer carry its reading deficit (user 2026-11-20: "first read −0.2 … give me the end
    /// result 96% not 95.8%"): the offer's rate is solved on `mu`, which holds it; it recovers with reads (the session's own
    /// attempts count at once).
    #[test]
    fn the_unread_deficit_is_in_the_forecast_the_offer_aims_with() {
        let mut m = model(Pop::default());
        m.reading = crate::personal::Reading { loss: 4., ..Default::default() };
        m.plays.insert("learned".into(), crate::personal::Read { weight: f64::INFINITY, count: 1, last: 0. });
        m.plays.insert("twice".into(), crate::personal::Read { weight: 2., count: 2, last: 300. });
        let mut f = plain(&m);
        f.sk[m.c.names.iter().position(|n| n == "sv").unwrap()] = 6. / f.overall; // SV rating 6
        let s = played_session(0., false);
        let (new, learned, twice) = (m.predict(&f, "new", None, 1., &s).unwrap(), m.predict(&f, "learned", None, 1., &s).unwrap(), m.predict(&f, "twice", None, 1., &s).unwrap());
        assert!(learned.unread == 0. && new.unread > twice.unread && twice.unread > 0.);
        assert!((new.mu - learned.mu - new.unread).abs() < 1e-12); // what the offer's rate is solved on
        assert!(new.acc_mid < twice.acc_mid && twice.acc_mid < learned.acc_mid);
        assert!((new.read_cost - (learned.acc_mid - new.acc_mid)).abs() < 1e-12); // the note's "−x" is the learned chart's gap
        assert_eq!(new.read_note(301.).unwrap().split(" −").next(), Some("first read"));
        assert_eq!(twice.read_note(301.).unwrap().split(" −").next(), Some("read 2×"));
        assert_eq!(twice.read_note(330.).unwrap().split(" −").next(), Some("last read 2025"));
        // the session's attempt of chart "a" is a read the fit hasn't seen
        let mut before = played_session(0., false);
        before.charts.clear();
        assert!(m.predict(&f, "a", None, 1., &s).unwrap().unread < m.predict(&f, "a", None, 1., &before).unwrap().unread);
    }

    /// Session tables: warm, one chart played with `error` against its forecast.
    fn played_session(error: f64, reset: bool) -> PredSession {
        use ms_data::store::Event;
        let c = Arc::new(Consts::standard());
        let start = serde_json::json!({"keys": 7, "skill": "chordstream", "length": 120, "mu": -3., "base_mu": -3., "sd": 0.3, "rate": 1.});
        let event = |id, t, kind: &str, info| Arc::new(Event { id, t, kind: kind.to_string(), beatmap: (kind != "reset").then(|| "md5:a".to_string()), info });
        let mut ev = vec![event(1, 1000., "start", start), event(2, 1120., "finish", serde_json::json!({"start_id": 1, "y": -3. + error, "key": "a"}))];
        if reset {
            ev.push(event(3, 1121., "reset", serde_json::json!({})));
        }
        let prior = crate::warmup::FormPrior { global_variance: 0.01, skill_variance: 0.01, by_key: HashMap::default(), noise_variance: 0.04 };
        let model = crate::warmup::Model::new(&crate::personal::WarmModels::default(), Slopes::default(), prior, c.families.len());
        let n = c.families.len();
        crate::session::Session::new(ev, 1122., Some(Arc::new(model)), c, Arc::new(vec![vec![1.; n]; n])).tables(&[7])
    }

    #[test]
    fn a_completed_error_updates_its_chart_without_claiming_every_chart_is_wrong() {
        let mut m = model(Pop::default());
        m.rate_bandwidth.map.insert(0, 0.15);
        m.rate_bandwidth.map.insert(7, 0.15);
        let f = plain(&m);
        let s = played_session(1., false);
        let shift = |chart: &str, rate: f64| m.predict(&f, chart, None, rate, &s).unwrap().shift;
        let (same, other) = (shift("a", 1.), shift("different", 1.));
        assert!(same - other > 0.4, "{same} {other}");
        assert!(shift("a", 1.5) - other < same - other);
        let reset = played_session(1., true);
        assert_eq!(m.predict(&f, "a", None, 1., &reset).unwrap().shift, m.predict(&f, "different", None, 1., &reset).unwrap().shift);
    }

    #[test]
    fn the_central_prediction_is_not_risk_shifted() {
        let mut m = model(Pop::default());
        m.aff.clear();
        let f = plain(&m);
        let n = m.c.families.len();
        let state = KeyState { form: vec![0.; n + 1], penalty: vec![0.; n], session: 0., session_tau: 8., fatigue: 0., activation: vec![0.; n], warmth: 0., rust: 0. };
        let s = PredSession { warm: true, by_keys: [(7, state)].into_iter().collect(), charts: HashMap::default() };
        let p = m.predict(&f, "m", None, 1., &s).unwrap();
        assert!((p.acc_mid - mash_floor(1. - 0.75 * p.mu.exp())).abs() < 1e-12);
        assert!(p.acc_lo < p.acc_mid && p.acc_mid < p.acc_hi);
    }

    /// Dance with the devil 10K (hand_repeat .62) swings wider than a usual chart; the centre doesn't move; a usual chart (.30)
    /// is unchanged.
    #[test]
    fn an_unstable_chart_widens_the_range_and_keeps_the_centre() {
        let mut m = model(Pop::default());
        m.aff.clear();
        let n = m.c.families.len();
        let state = KeyState { form: vec![0.; n + 1], penalty: vec![0.; n], session: 0., session_tau: 8., fatigue: 0., activation: vec![0.; n], warmth: 0., rust: 0. };
        let s = PredSession { warm: true, by_keys: [(7, state)].into_iter().collect(), charts: HashMap::default() };
        let at = |hr: f64| m.predict(&Feats { unstable: unstable_of(hr), ..plain(&m) }, "m", None, 1., &s).unwrap();
        let (usual, devil) = (at(0.30), at(0.62));
        assert_eq!(usual.sda, at(0.).sda);
        assert!(devil.mu == usual.mu && (devil.sd / usual.sd - spread_factor(&Feats { unstable: unstable_of(0.62), ..plain(&m) })).abs() < 1e-12);
        assert!(spread_factor(&Feats { unstable: unstable_of(0.62), ..plain(&m) }) >= UNSTABLE_SHOWN && devil.acc_lo < usual.acc_lo && devil.acc_hi > usual.acc_hi);
    }

    #[test]
    fn a_stable_player_is_shown_what_stable_judges_on_holds() {
        let mut m = model(Pop::default());
        m.aff.clear();
        let n = m.c.families.len();
        let state = KeyState { form: vec![0.; n + 1], penalty: vec![0.; n], session: 0., session_tau: 8., fatigue: 0., activation: vec![0.; n], warmth: 0., rust: 0. };
        let s = PredSession { warm: true, by_keys: [(7, state)].into_iter().collect(), charts: HashMap::default() };
        let (rice, mut holds) = (plain(&m), plain(&m));
        holds.z_tail[0] = 1.;
        let lost = |m: &PredModel, f: &Feats| 1. - m.predict(f, "m", None, 1., &s).unwrap().acc_mid;
        // lazer's loss before the mash floor (the central prediction is 1 − 0.75·e^mu, then floored)
        let lazer = 0.75 * m.predict(&holds, "m", None, 1., &s).unwrap().mu.exp();
        m.judged_ln = 0.186;
        assert!((lost(&m, &holds) - (1. - mash_floor(1. - lazer * 0.186f64.exp()))).abs() < 1e-12, "every note a hold: stable loses e^0.186 as much");
        assert_eq!(lost(&m, &rice), { m.judged_ln = 0.; lost(&m, &rice) }, "no holds, no change");
    }

    #[test]
    fn the_recent_family_offset_adds_a_chordjack_led_hinge_only_above_point_seven() {
        let mut m = model(Pop::default());
        let n = m.c.recent_idx.len() + 1;
        let mut beta = vec![0.; n];
        beta[n - 1] = 0.3;
        m.recent.insert(7, (vec![0.; n], vec![1.; n], beta));
        let f = |keys, share: f64| feats(keys, 5., serde_json::json!({"chordjack": share}), &m.c);
        let base = m.personal(&plain(&m), "x", None, 1.).0;
        assert!((m.personal(&f(7, 0.9), "x", None, 1.).0 - base - 0.3 * 0.2).abs() < 1e-12);
        assert_eq!(m.personal(&f(7, 0.6), "x", None, 1.).0, base);
    }

    #[test]
    fn the_mash_floor_lifts_hopeless_maps_and_leaves_normal_ones() {
        assert!((mash_floor(0.95) - 0.95).abs() < 1e-4 && (mash_floor(0.9) - 0.9).abs() < 1e-3);
        assert!((0.58..0.65).contains(&mash_floor(0.3)) && mash_floor(0.) > 0.55);
        assert!(mash_floor(0.3) < mash_floor(0.5) && mash_floor(0.5) < mash_floor(0.8), "still ordered");
    }

    #[test]
    fn personal_geometry_counts_width_and_overlap_once() {
        let m = model(Pop::default());
        let mut f = plain(&m);
        f.z_tail = [0., 1., 0.8, 2.3 / 7., 0.37];
        let g = m.c.geometry.len();
        f.geometry = Some(vec![0.; g]);
        let z = m.c.zvec(&f, -3.);
        let count = |x: f64| z.iter().filter(|v| (*v - x).abs() < 1e-12).count();
        assert_eq!((count(2.3 / 7.), count(0.37)), (1, 1));
        assert_eq!(z.len(), m.c.names.len() + 5 + 1 + g + 1);
        let bare = Feats { geometry: None, ..f };
        assert_eq!(z[z.len() - 1], m.c.zvec(&bare, -3.)[m.c.zvec(&bare, -3.).len() - 1]);
    }

    #[test]
    fn readiness_uses_the_same_execution_family_as_historical_fitting() {
        let c = Consts::standard();
        let f = Feats::skills(&serde_json::json!({"technical": 1., "mash": 0.95, "chordjack": 0.8}), &c);
        assert_eq!(c.dominant(&f), c.family("chordjack"));
    }

    #[test]
    fn smooth_public_rate_effect() {
        let mut pop = Pop { slope: ByKeys { map: [(0, 3.)].into_iter().collect() }, window: ByKeys { map: [(0, -0.9)].into_iter().collect() }, ..Pop::default() };
        pop.mb.insert(1, (0.1, 50.));
        pop.mbr.insert(1, vec![(0.75f64.ln(), 0.3, 10.), (0., 0.6, 20.), (1.5f64.ln(), 0.2, 10.)]);
        let m = model(pop);
        let f = plain(&m);
        let a = m.base_of(&f, Some(1), 1., None).0;
        assert!((a - m.base_of(&f, Some(1), 0.9999, None).0).abs() < 0.001 && (a - m.base_of(&f, Some(1), 1.0001, None).0).abs() < 0.001);
        // Hard Rock's windows (÷ 1.4) cost what the window law says; Easy's give less back
        let moved = |shift: f64| m.base_of(&Feats { window: shift, ..f.clone() }, Some(1), 1., None).0 - a;
        assert!((moved(-(1.4f64.ln())) - 0.5345).abs() < 1e-3 && (moved(1.4f64.ln()) + 0.3361).abs() < 1e-3 && moved(0.) == 0.);
    }

    #[test]
    fn jack_and_ln_follow_the_players_level_not_only_the_stars() {
        // Jack maps cost more once they pass the player's level; LN costs less near it (user 2026-10-01).
        let part = |c: &Consts, name: &str| c.gap_part_names.iter().position(|p| p == name).unwrap();
        let c = Consts::standard();
        let (jack_part, ln_part) = (part(&c, "jack"), part(&c, "ln"));
        let curves = vec![(jack_part, vec![-0.4, -0.4, 0., 0.2, 0.4, 0.2]), (ln_part, vec![0.2, 0.2, 0., -0.2, -0.2, 0.])];
        let with = |gap: Vec<(i64, Vec<(usize, Vec<f64>)>)>, means: Vec<(i64, Vec<f64>)>| model(Pop {
            slope: ByKeys { map: [(0, 2.)].into_iter().collect() }, window: ByKeys { map: [(0, 0.)].into_iter().collect() },
            gap: ByKeys { map: gap.into_iter().collect() }, share_mean: ByKeys { map: means.into_iter().collect() }, ..Pop::default() });
        let m = with(vec![(4, curves.clone())], Vec::new());
        let shift = |m: &PredModel, f: &Feats, level: f64| m.base_of(f, None, 1., Some(level)).0 - m.base_of(f, None, 1., None).0;
        let at = 5f64.ln();
        let jack = feats(4, 5., serde_json::json!({"jackspeed": 1.}), &m.c);
        let ln = feats(4, 5., serde_json::json!({"ln": 1.}), &m.c);
        assert!(shift(&m, &jack, at + 0.3) < 0. && 0. < shift(&m, &jack, at - 0.15), "easy for this player: cheap; above them: costly");
        assert!(shift(&m, &ln, at) < 0. && 0. < shift(&m, &ln, at + 0.3), "LN at their level: cheaper; far below: still costs");
        let six = feats(6, 5., serde_json::json!({"jackspeed": 1.}), &m.c);
        assert_eq!(shift(&m, &six, at - 0.15), 0., "6K borrows 7K's curves: none here");
        let borrowed = with(vec![(4, curves.clone()), (7, curves)], Vec::new());
        assert!(shift(&borrowed, &six, at - 0.15) > 0.);
        let nine = feats(9, 5., serde_json::json!({"jackspeed": 1.}), &m.c);
        assert_eq!(shift(&borrowed, &nine, at - 0.15), 0., "8K–10K keep none (DEV worse with 7K's)");
        // Centred parts describe "more than this keymode's usual mix": a chart at the mean share gets nothing.
        let chords = part(&c, "chords");
        let mut means = vec![0.; c.gap_part_names.len()];
        means[chords] = 0.5;
        let centred = with(vec![(7, vec![(chords, vec![0.3; 6])])], vec![(7, means)]);
        let of = |share: f64| shift(&centred, &feats(7, 5., serde_json::json!({"chordstream": share}), &centred.c), at);
        assert!(of(0.5) == 0. && of(1.) > 0. && 0. > of(0.));
        // "shape" reads the note model's curve of the chart (`note_far`), centred the same way; a chart the note model did not
        // rate gets nothing; a keymode borrowing the curves centres it on its own charts' mean
        let shape = part(&c, "shape");
        let mut means = vec![0.; c.gap_part_names.len()];
        means[shape] = -1.2;
        let mut six = vec![0.; c.gap_part_names.len()];
        six[shape] = -0.9;
        let shaped = with(vec![(7, vec![(shape, vec![0.3; 6])])], vec![(7, means), (6, six)]);
        let of = |keys: i64, far: f64| shift(&shaped, &Feats { shape: far, ..feats(keys, 5., serde_json::json!({"stream": 1.}), &shaped.c) }, at);
        assert!((of(7, -0.9) - 0.09).abs() < 1e-12 && (of(7, -1.5) + 0.09).abs() < 1e-12 && of(7, -1.2) == 0., "a flat curve costs a player over the chart more");
        assert!(of(7, f64::NAN) == 0. && of(6, -0.9) == 0. && (of(6, -0.6) - 0.09).abs() < 1e-12 && (of(5, -0.9) - 0.09).abs() < 1e-12, "6K: its own mean; 5K: none stored, 7K's");
        // the player's own answer to the curve (`Fit::far`): slope × (the chart's curve − their plays' centre) on their forecast
        // "arm" reads the chart's lag loss share (`arm_share`), centred on the keymode's mean
        let cb = part(&c, "arm");
        let mut means = vec![0.; c.gap_part_names.len()];
        means[cb] = 0.01;
        let brushed = with(vec![(7, vec![(cb, vec![-2.; 6])])], vec![(7, means)]);
        let of = |share: f64| shift(&brushed, &Feats { arm: share, ..feats(7, 5., serde_json::json!({"stream": 1.}), &brushed.c) }, at);
        assert!(of(0.01) == 0. && of(0.03) < 0. && of(0.) > 0.);
        let mut own = shaped;
        let mu = |m: &PredModel, far: f64| m.personal(&Feats { shape: far, ..feats(7, 5., serde_json::json!({"stream": 1.}), &m.c) }, "x", None, 1.).0;
        let (plain, none) = (mu(&own, -0.9), mu(&own, f64::NAN));
        own.far.insert(7, (-1.2, 0.5));
        assert!((mu(&own, -0.9) - plain - 0.15).abs() < 1e-12 && mu(&own, f64::NAN) == none, "{} {plain}", mu(&own, -0.9));
    }
}

/// Skill membership.
#[cfg(test)]
mod skill_tests {
    use super::*;
    use crate::skills::{dimensions, feat_trees, normalize, sliders, tree, wants_special};

    fn feature(keys: i64, sk: &[(&str, f64)]) -> Dict {
        let mut d = Dict::new();
        sk.iter().for_each(|(k, v)| d.set(k, *v));
        let mut f = Dict::new();
        f.set("keys", keys);
        f.set("sk", d);
        f
    }

    fn strength(f: &Dict, selected: &[&str]) -> f64 {
        let dims = &feat_trees()[usize::from(f.f("keys") as i64 != 4)];
        let t = Tree { dims: dims.iter().map(|d| d.0.clone()).collect(), members: dims.iter().map(|d| d.1.clone()).collect(),
                       tech: ["technical", "technical/patterntech", "technical/rhythmtech"].iter().filter_map(|k| dims.iter().position(|d| d.0 == *k).map(|i| (i, k.rsplit('/').next().unwrap().to_string()))).collect() };
        let selected: Vec<String> = normalize(&selected.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        SkillValues::of(f, &t).strength(&t.select(&selected, &crate::skills::Tuning::default()))
    }

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn tuned(f: &Dict, selected: &[&str], tuning: &crate::skills::Tuning) -> f64 {
        let dims = &feat_trees()[usize::from(f.f("keys") as i64 != 4)];
        let t = Tree { dims: dims.iter().map(|d| d.0.clone()).collect(), members: dims.iter().map(|d| d.1.clone()).collect(), tech: Vec::new() };
        SkillValues::of(f, &t).strength(&t.select(&normalize(&strings(selected)), tuning))
    }

    /// User 2026-12-12: Rocking Bye (Handstream, Chordjack minor on its card) was listed as Chordjack.
    #[test]
    fn a_picked_skill_lists_only_maps_it_nearly_leads() {
        let other = crate::skills::Tuning { other: 1., ..Default::default() };
        let minor = feature(4, &[("handstream", 1.), ("chordjack", 0.5)]);
        assert_eq!(tuned(&minor, &["chordjack"], &crate::skills::Tuning::default()), 0., "on the card, far under the lead");
        assert_eq!(tuned(&minor, &["chordjack"], &other), 1., "an other map");
        let near = feature(4, &[("handstream", 1.), ("chordjack", 0.85)]);
        assert!(tuned(&near, &["chordjack"], &crate::skills::Tuning::default()) > 0.);
    }

    #[test]
    fn a_tree_with_nothing_picked_matches_only_as_other_maps() {
        let dims = &feat_trees()[1];
        let t = Tree { dims: dims.iter().map(|d| d.0.clone()).collect(), members: dims.iter().map(|d| d.1.clone()).collect(), tech: Vec::new() };
        let f = feature(7, &[("stream", 1.0)]);
        let four = strings(&["4k:vibro"]);
        let with_other = crate::skills::Tuning { other: 1.3, ..Default::default() };
        assert_eq!(SkillValues::of(&f, &t).strength(&t.select_tree(&four, 1, &with_other)), 1.);
        assert_eq!(SkillValues::of(&f, &t).strength(&t.select_tree(&four, 1, &crate::skills::Tuning::default())), 0.);
        assert!(SkillValues::of(&f, &t).matched(&t.select_tree(&four, 1, &with_other)).is_empty());
    }

    /// A share at standing p against a top family of 1 (skills::relative).
    fn rank(_skill: &str, p: f64) -> f64 {
        p
    }

    #[test]
    fn avoid_steps_nest_and_the_middle_is_the_old_filter() {
        let sv = |p: f64| feature(7, &[("chordstream", 1.), ("sv", rank("sv", p))]);
        let c = crate::skills::cut(); // steps at (1 + c) / 2, c, c / 2: one chart between each pair
        let (lead, some, little) = (sv(0.95), sv((c + (1. + c) / 2.) / 2.), sv(0.75 * c));
        let hold = |h: f64| crate::skills::Tuning { avoid: [("sv".to_string(), h)].into(), ..Default::default() };
        let kept = |h: f64| [&lead, &some, &little].map(|f| tuned(f, &["!sv"], &hold(h)) > 0.);
        assert_eq!(kept(0.9), [false, true, true]);
        assert_eq!(kept(0.6), [false, false, true]);
        assert_eq!(kept(0.3), [false, false, false]);
        for f in [&lead, &some, &little] {
            assert_eq!(tuned(f, &["!sv"], &crate::skills::Tuning::default()), strength(f, &["!sv"]));
            assert_eq!(tuned(f, &["!sv"], &hold(0.6)), strength(f, &["!sv"]));
        }
    }

    #[test]
    fn other_maps_stay_only_when_the_slider_is_on() {
        let f = feature(7, &[("chordstream", 1.), ("sv", 0.7)]);
        let other = crate::skills::Tuning { other: 1., ..Default::default() };
        assert_eq!(tuned(&f, &["chordjack"], &crate::skills::Tuning::default()), 0.);
        assert_eq!(tuned(&f, &["chordjack"], &other), 1.);
        assert_eq!(tuned(&f, &["chordjack", "!sv"], &other), 0., "avoided maps stay out");
    }

    #[test]
    fn a_blacklist_is_material_and_works_without_positive_choices() {
        let f = feature(7, &[("chordstream", 1.), ("sv", 0.05)]);
        assert_eq!(strength(&f, &["!sv"]), 1.);
        assert!(strength(&f, &["chordstream", "!sv"]) > 0.);
        let hard = feature(7, &[("chordstream", 1.), ("sv", 0.8)]);
        assert_eq!(strength(&hard, &["!sv"]), 0.);
        assert_eq!(strength(&hard, &["chordstream", "!sv"]), 0.);
        assert_eq!(strength(&feature(7, &[("vibro", 1.)]), &["!vibro"]), 0.); // Vibro its own row since 2026-11-14
        assert!(wants_special(&strings(&["jackspeed"]), 0) == [false; 2]);
    }

    #[test]
    fn restored_parent_exceptions_agree_with_the_visible_children() {
        let selected = normalize(&strings(&["!ln", "ln/inverse"]));
        assert!(!selected.contains(&"!ln".to_string()));
        assert_eq!(crate::skills::state(&selected, "ln/inverse"), 1);
        assert_eq!(crate::skills::state(&selected, "ln/release"), -1);
        let choice: Vec<&str> = selected.iter().map(String::as_str).collect();
        assert!(strength(&feature(7, &[("ln", rank("ln", 0.2)), ("ln_inverse", 0.9)]), &choice) > 0.);
        assert_eq!(normalize(&selected), selected);
    }

    #[test]
    fn trills_are_independent_and_old_choices_migrate() {
        let keys = |k: i64| tree(k).iter().map(|s| s.key.clone()).collect::<Vec<_>>();
        assert!(keys(4).contains(&"trills".to_string()) && keys(7).contains(&"trills".to_string()));
        assert_eq!(normalize(&strings(&["!chordstream/jumptrill"])), strings(&["!trills/jumptrill"]));
        assert_eq!(normalize(&strings(&["jumpstream/splittrill"])), strings(&["trills/splittrill"]));
        let f = feature(7, &[("jumptrill", 1.)]);
        assert_eq!(strength(&f, &["trills/jumptrill"]), 1.);
        assert_eq!((strength(&f, &["chordstream"]), strength(&f, &["trills/trill1h"])), (0., 0.));
        // 7K has no Split Trill: asking for it there asks for its family.
        assert_eq!(strength(&f, &["trills/splittrill"]), 1.);
    }

    #[test]
    fn technical_practice_requires_presence_not_only_a_local_peak() {
        let with = |technical: f64, pattern: f64| {
            let mut f = feature(7, &[("chordstream", 1.), ("technical", 0.85), ("patterntech", 0.8)]);
            let mut profile = Dict::new();
            profile.set("technical", technical);
            profile.set("patterntech", pattern);
            profile.set("rhythmtech", 0.02);
            f.set("tech_profile", profile);
            f
        };
        // A practice value at a low population rank of its skill is no technical character.
        let weak = with(rank("technical", 0.2).powi(2), rank("patterntech", 0.2).powi(2));
        assert_eq!(strength(&weak, &["technical"]), 0.);
        assert_eq!(strength(&weak, &["technical/patterntech"]), 0.);
        assert_eq!(strength(&weak, &["!technical"]), 0., "a material forbidden passage stays forbidden");
        let present = with(0.85, 0.72);
        assert!(strength(&present, &["technical"]) > 0.8);
        assert!(strength(&present, &["technical/patterntech"]) >= 0.8);
    }

    #[test]
    fn keymode_taxonomy() {
        let names = |k: i64| tree(k).iter().map(|s| s.name).collect::<Vec<_>>();
        let (four, wide) = (names(4), names(7));
        for n in ["Stream", "Jumpstream", "Handstream", "Trills", "Jacks", "Chordjack"] {
            assert!(four.contains(&n), "{n}");
        }
        for n in ["Stream", "Chordstream", "Trills", "Jacks", "Chordjack"] {
            assert!(wide.contains(&n), "{n}");
        }
        assert!(!["Chords", "Delay", "Bracket"].iter().any(|n| four.contains(n) || wide.contains(n)));
        assert!(wants_special(&strings(&["vibro"]), 0)[0] && wants_special(&strings(&["jackspeed/vibro"]), 1)[0] && wants_special(&strings(&["mash"]), 0) == [false, true]);
        assert!(!normalize(&strings(&["trill"])).is_empty() && !normalize(&strings(&["trill"])).contains(&"trill".to_string()));
    }

    #[test]
    fn broad_membership_union_not_incidental_traces() {
        let f = feature(7, &[("ln", 1.), ("ln_release", 0.9), ("chordjack", 0.85), ("sv", rank("sv", 0.2))]);
        assert!(strength(&f, &["ln", "sv"]) > 0.);
        assert_eq!(strength(&f, &["sv"]), 0.);
        assert!(strength(&f, &["chordjack"]) > 0.8);
        assert_eq!(strength(&f, &[]), 1.);
        assert_eq!(normalize(&strings(&["ln", "ln", "sv", "release", "nonsense"])), ["ln", "sv"]);
    }

    #[test]
    fn jacks_related_but_not_same_as_chordjacks() {
        for leaf in ["jack", "minijack", "longjack"] {
            let f = feature(7, &[(leaf, 1.)]);
            assert!(strength(&f, &["jack"]) == 1. && strength(&f, &["chordjack"]) == 0., "{leaf}");
        }
        let cj = feature(7, &[("chordjack", 1.)]);
        // The explicit Jackspeed family is no longer the vague umbrella that silently included changing chords.
        assert!(strength(&cj, &["jackspeed"]) == 0. && strength(&cj, &["chordjack"]) == 1.);
        for leaf in ["jumptrill", "trill1h", "bracket"] {
            assert_eq!(strength(&feature(7, &[(leaf, 1.)]), &["trill"]), 1., "{leaf}");
        }
        assert_eq!(strength(&feature(4, &[("splittrill", 1.)]), &["jumpstream/splittrill"]), 1.);
        assert_eq!(strength(&feature(7, &[("splittrill", 1.)]), &["jumpstream/splittrill"]), 0.);
        assert_eq!(strength(&feature(7, &[("delay", 1.)]), &["technical"]), 0.);
    }

    #[test]
    fn listed_is_match_for_every_single_skill() {
        // One pass of standings must equal match(f, [g]) per group; listing asks for skills::LISTED, the card's SHOW less.
        for f in [feature(7, &[("ln", 0.9), ("stream", 0.85)]), feature(4, &[("jackspeed", 0.8), ("chordjack", 0.7)]), feature(7, &[("chordstream", 0.5), ("bracket", 0.48), ("sv", 0.2)])] {
            let dem = crate::skills::counted_at(&f, crate::skills::LISTED);
            assert!(!dem.is_empty());
            for g in dimensions(f.f("keys") as i64) {
                assert_eq!(strength(&f, &[g.key.as_str()]) > 0., dem.contains(&g.key.as_str()), "{}", g.key);
            }
        }
    }

    #[test]
    fn skill_shares() {
        let w = |v: &[(&str, f64)]| v.iter().map(|(k, x)| (k.to_string(), *x)).collect::<std::collections::HashMap<_, _>>();
        let v = |v: &[(&str, f64)]| v.iter().map(|(k, x)| (k.to_string(), *x)).collect::<Vec<_>>();
        assert_eq!(sliders(&strings(&["stream", "jackspeed", "!sv"]), &w(&[("stream", 2.)]), 0.), Some(v(&[("stream", 2.), ("jackspeed", 1.)])));
        assert_eq!(sliders(&strings(&["stream"]), &w(&[("stream", 3.)]), 0.5), Some(v(&[("stream", 3.), ("", 0.5)])));
        assert_eq!(sliders(&strings(&["stream"]), &w(&[("stream", 3.)]), 0.), None);
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;

    fn ctx(target: f64, warm: bool) -> Ctx {
        Ctx { target, rates: (MIN_RATE, MAX_RATE), warm, skills: false, wants_special: [[false; 2]; 2], learned: false, preference: false, version: 1, nps_weight: 0. }
    }

    /// SV practice on a learned map: half to twice the target's misses (96 % → 92–98 %); others keep the narrow band.
    #[test]
    fn a_learned_sv_map_takes_half_to_twice_the_targets_misses() {
        let narrow = ctx(0.96, true);
        let wide = Ctx { learned: true, ..ctx(0.96, true) };
        let (lo, hi) = wide.band();
        assert!((lo - 0.92).abs() < 1e-12 && (hi - 0.98).abs() < 1e-12, "{lo} {hi}");
        assert!((narrow.band().0 - 0.95).abs() < 1e-12 && (narrow.band().1 - 0.97).abs() < 1e-12);
    }

    fn prediction(acc: f64, opening: f64) -> Prediction {
        Prediction { acc_mid: acc, opening_acc: opening, tau: 6., ..Prediction::default() }
    }

    #[test]
    fn density_counts_by_the_keymodes_warm_up_not_the_family_just_played() {
        let offer = Offer { rate: 1., notes: 2000., length: 150_000., version: None, nps: 16., play_span: Some(150.), drill: 0., special: None };
        let value = |activation: f64, warmth: f64| {
            let p = Prediction { acc_mid: 0.96, sdm: 0.4, activation, warmth, ..prediction(0.96, 0.96) };
            ctx(0.96, false).value(&offer, None, 16., &p, 0.96, 1., 0.96).unwrap()
        };
        // 2 minutes into 4K after LN: an LN chart (its family warm) and a rice chart (cold) weigh density alike.
        assert_eq!(value(2., 2.), value(0.3, 2.));
        assert!(value(0.3, 6.) > value(0.3, 0.5), "a warmer keymode still counts density more");
    }

    #[test]
    fn jacks_get_no_separate_target_and_the_band_narrows_near_100() {
        assert!((ctx(0.94, false).central() - 0.94).abs() < 1e-9, "jacks get no separate target");
        let c = ctx(0.97, false);
        assert!((c.central() - 0.97).abs() < 1e-9);
        assert!(c.band().1 - c.band().0 < 0.02);
        let top = ctx(0.99, false);
        assert_eq!(top.central(), MAX_TARGET);
        assert!(top.band().1 <= MAX_HIGH);
    }

    /// User 2026-11-05: 0.82× at 94.9 % was offered for a 96 % target because the denser rate had the higher value.
    #[test]
    fn the_rate_nearest_the_target_is_offered_and_value_only_breaks_ties() {
        assert!(nearer((0.9598, 1.), (0.949, 5.), 0.96));
        assert!(!nearer((0.949, 5.), (0.9598, 1.), 0.96));
        assert!(nearer((0.9601, 2.), (0.9599, 1.), 0.96));
    }

    #[test]
    fn lazer_rates_half_to_double_are_offerable() {
        let offer = |rate| Offer { rate, notes: 500., length: 60000., version: Some(1), nps: 8., play_span: None, drill: 0., special: None };
        assert!([0.5, 0.55, 1.8, 2.0].iter().all(|&r| offer(r).static_ok(1)));
        assert!(!offer(0.45).static_ok(1) && !offer(2.05).static_ok(1));
    }

    #[test]
    fn charts_led_by_vibro_or_mash_are_special() {
        let led = |d: &str| special(d, false);
        assert_eq!((led("Vibro"), led("Mash / Stream"), led("Chordjack / Mash"), led("")), (Some(0), Some(1), None, None));
        assert_eq!(special("Jumptrill Stamina / Chordjack", true), Some(1), "shapeless: Mash whatever leads");
        let shapes = |s: [f64; 2]| {
            let mut f = Dict::new();
            f.set("shapes", Val::floats(&s));
            shapeless(&f)
        };
        // MikuaBot's anemone 10K; Sink to the Deep Sea World and Dance with the devil 10K; Fool Moon CRASH 10K (lower band); a
        // real 10K chordjack convert; a low-fill varied chart
        assert!(shapes([0.61, 0.007]) && shapes([0.441, 0.03]) && shapes([0.394, 0.131]) && shapes([0.34, 0.086]));
        assert!(!shapes([0.56, 0.285]) && !shapes([0.34, 0.17]) && !shapes([0.28, 0.05]) && !shapeless(&Dict::new()));
    }
}

#[cfg(test)]
mod targets_tests {
    use super::Targets;

    /// User 2026-12-10: a keymode's and a skill's own targets average ("Average"); only the chart's lead skill counts (user
    /// 2026-12-11); a range keeps both ends, and its draws stay inside it.
    #[test]
    fn a_charts_target_averages_its_keymodes_and_its_lead_skills_own() {
        let t = Targets { main: (0.95, 0.95), keys: [(10, (0.98, 0.98))].into_iter().collect(),
                          skills: [("jack".to_string(), (0.96, 0.96)), ("chordjack".to_string(), (0.94, 0.94))].into_iter().collect(), salt: 1 };
        let at = |k: i64, s: Option<&str>| t.range(k, s).0;
        assert_eq!(at(7, None), 0.95, "nothing of its own: the main target");
        assert_eq!(at(10, None), 0.98);
        assert!((at(7, Some("jack")) - 0.955).abs() < 1e-12, "a skill's own, averaged with the main target");
        assert_eq!(at(10, Some("stream")), 0.98, "a lead skill without its own: the keymode's");
        assert!((at(10, Some("jack")) - 0.97).abs() < 1e-12);
        let (lo, hi) = t.span(7);
        assert!((lo - 0.945).abs() < 1e-12 && (hi - 0.955).abs() < 1e-12, "a keymode reaches every target its charts can get");
        let ranged = Targets { main: (0.93, 0.97), ..Targets::default() };
        let draws: Vec<f64> = (0..50).map(|i| ranged.for_chart(7, None, &format!("chart{i}"))).collect();
        assert!(draws.iter().all(|d| (0.93..0.97).contains(d)) && draws.iter().any(|d| *d < 0.94) && draws.iter().any(|d| *d > 0.96));
        assert_eq!(ranged.for_chart(7, None, "a"), ranged.for_chart(7, None, "a"), "the same chart, the same draw");
    }
}
