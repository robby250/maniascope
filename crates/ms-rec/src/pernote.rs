//! The per-note forecast in the app (plan 2026-11-13b S7). The net (`calib/notenet.json`: `notefit --all-songs --save` on the
//! developer's replays, plus the ability forecast's coefficients) rates each note; a `notenet.json` in the data folder
//! replaces it. Each own play's ability θ is solved from its result and kept in `play_theta`, so the net's difficulties meet
//! every player at their own level; the next play's θ is forecast from them, and the card's expectation averages the
//! population model's accuracy with the per-note one.
use crate::evidence::evidence_mods;
use crate::pp::chart_path;
use ms_calc::notefeat::chart_records;
use ms_calc::notenet::{expected_loss, theta_of, Net};
use ms_data::store::{acc_lazer, parse_stats, Db};
use rusqlite::Result;
use serde_json::Value;

const SHIPPED: &str = include_str!("../../../calib/notenet.json");
const WINDOW: f64 = 15.; // days of history the ewma reads
const GAP: f64 = ms_model::session::SESSION_GAP / 86_400.; // the app's session rule, in days

pub struct PerNote {
    net: Net,
    coef: [f64; 6], // θ − ewma: constant, last same-keymode θ in the session − ewma, has one, session form, retry θ − ewma, has one
    clip: f64,      // a history play's θ enters the forecast at most this far from its keymode's EWMA before it
    // The chart's memory across sessions (user 2026-12-12, Aegleseeker: offered at 94.4–94.8 % seven times, finished 93.6–94.5 %;
    // the model's chart affinity reached only its half of the blend): strength, κ (plays' worth of prior at 0) and the rate
    // bandwidth (ln) of the shrunk mean of θ − ewma over the chart's plays in earlier sessions. `thetafc` fits them.
    chart: [f64; 3],
    convert: Option<f64>, // `convert_step`'s κ (`forecast.convert_kappa`; missing: no convert gap)
    blend: ms_model::predict::BlendCurve, // the card blend's weights (`forecast.blend_model` / `blend_note`; missing: the 2026-11-23 rule)
    weights: String, // the net's hash
    scroll: (f64, f64), // the scroll's law (`forecast.scroll`; missing: SCROLL)
    id: String, // `named`: another net or scroll law solves the history again
    // New weights solve the plays since `recent` (the ewma's window) before the first list and the older ones after it, newest
    // first (2026-12-13, G835LX: all 13,750 held the first list 480 s). Until `complete`, the forecast reads no θ before
    // `recent`, so a list never depends on how far the background got.
    recent: f64,
    complete: std::sync::atomic::AtomicBool,
    memo: std::sync::Mutex<Memo>,
    curves: std::sync::Mutex<std::collections::HashMap<Asked, Option<std::sync::Arc<Curve>>>>, // None: the chart can't be read
    // Difficulties made ahead: `prefill`'s (the walk-forward audit) and `ahead`'s (the app, those of the session's place now)
    made: std::sync::RwLock<std::collections::HashMap<DdKey, std::sync::Arc<Vec<f32>>>>,
    prm: std::sync::Arc<ms_calc::params::Params>, // the records' calculator, made once
}

/// An own play to solve: key, played, sha256, rate, stats, mods, client, notes.
type Row = (String, Option<String>, Option<String>, Option<f64>, Option<String>, Option<String>, Option<String>, Option<i64>);

/// An own play; θ None when not solvable (chart gone, unseeded Random, short).
#[derive(Clone)]
struct Past {
    t: f64, // days
    keys: i64,
    sha: String,
    rate: f64,
    plain: bool, // no mods but the rate: its θ was solved on the chart itself
    theta: Option<f64>,
    spread: f64, // the chart's `predict::spread_factor`: a play on an unstable chart moves the ability less (plan 2026-11-26)
    convert: bool, // the chart is a keymode convert (the `converts` table)
}

/// What `accuracy` already read or answered. An offer's rate search asks up to ~10 rates in a row and each re-read the chart
/// and the play history (2026-11-17 audit); the selected map's card then asks the offer's chart and rate again, and while a
/// list aims its next pick (G835LX 2026-12-13: the card waited 5–14 s behind it). The history and the answers hold for one
/// minute (the forecast's session place moves with the clock); a chart's parse holds until it is among the `CHARTS` oldest.
#[derive(Default)]
struct Memo {
    minute: i64,
    history: Option<std::sync::Arc<History>>,
    charts: std::collections::VecDeque<(String, std::sync::Arc<ms_calc::chart::Chart>)>,
    answers: std::collections::HashMap<Asked, Option<f64>>,
    /// The latest answers' difficulties, newest first: the card's fail chance reads its chart's (`fail_chance`).
    dd: std::collections::VecDeque<(Asked, std::sync::Arc<Vec<f32>>)>,
}

/// A chart (sha), its rate's bits, whether the client is stable.
type Asked = (String, u64, bool);

/// A chart-rate's per-note forecast without its net pass, for the PP rows: a list asks ~70 of them at every play, each at that
/// minute's place in the session. The session enters the net beside each note, so its difficulties move together with it: one pass
/// at `SEEN`, and by how much the ability that loses each of `SHIFT_AT` moves at the places of a grid (minutes × plays: hard notes
/// don't move as much as easy ones, one loss alone was .2 pp off at the start of a session), read between them
/// on the net's own scales. The selected map's card and the offered rate keep their own pass.
struct Curve {
    keys: i64,
    law: f64, // `window_law` of the chart's own windows
    /// Means of the sorted difficulties' equal parts
    d: Vec<f32>,
    shift: Vec<f32>, // SHIFT_AT × MINUTES × PLAYS
}

/// What a note's scroll reading (`scroll::reading`'s strain) adds to its difficulty: SCROLL.0 · strain^SCROLL.1. The net was
/// trained on charts read at one speed and knows no scroll: SV charts were forecast 94–98 % and came out 87–90 % (plan
/// 2026-12-23 B4). Own card error −.011 ± .006 pp over 2,471 plays (7K at SV share ≥ .1 −.25 ± .13, 10K −.13 ± .04, 4K unproven:
/// one chart carries it). Stronger laws (.8, .3; 1, .5) gain the same only through that chart and miss others by up to 9.5 pp.
const SCROLL: (f64, f64) = (0.5, 0.3);

/// The name solved θ are kept under: the net's hash and the scroll's law.
fn named(weights: &str, law: (f64, f64)) -> String {
    if law.0 == 0. { weights.to_string() } else { format!("{weights}~{}~{}", law.0, law.1) }
}

/// Each note's added difficulty from the chart's scroll changes; None without any.
fn scroll(c: &ms_calc::chart::Chart, rate: f64, prm: &ms_calc::params::Params, law: (f64, f64)) -> Option<Vec<f32>> {
    if c.sv.is_empty() || law.0 == 0. {
        return None;
    }
    let read = ms_calc::scroll::reading(c, rate, prm).ok()?.0;
    read.iter().any(|x| *x > 0.).then(|| read.iter().map(|x| (law.0 * x.max(0.).powf(law.1)) as f32).collect())
}

/// `d` (a judgement each: heads, and releases when `lazer`) with the chart's scroll in it.
fn scrolled(d: std::sync::Arc<Vec<f32>>, c: &ms_calc::chart::Chart, rate: f64, prm: &ms_calc::params::Params, law: (f64, f64), lazer: bool) -> std::sync::Arc<Vec<f32>> {
    let Some(add) = scroll(c, rate, prm, law) else { return d };
    let each = (0..c.len()).flat_map(|i| std::iter::repeat_n(add[i], if lazer && c.end[i] > c.t[i] { 2 } else { 1 }));
    std::sync::Arc::new(d.iter().zip(each).map(|(d, a)| d + a).collect())
}

const PARTS: usize = 128;
const SHIFT_AT: [f64; 2] = [0.03, 0.1];
const SEEN: (f64, f64) = (30., 9.);
const MINUTES: [f64; 9] = [0., 2., 6., 15., 30., 60., 120., 300., 720.];
const PLAYS: [f64; 8] = [0., 2., 5., 10., 20., 45., 120., 300.];

/// `x`'s place among `at` on the scale the net reads it (ln(1 + x)): (the knot before it, the part of the way to the next); past
/// the last one its line goes on.
fn between(at: &[f64], x: f64) -> (usize, f64) {
    let x = x.max(at[0]);
    let i = at.partition_point(|k| *k <= x).clamp(1, at.len() - 1) - 1;
    (i, (x.ln_1p() - at[i].ln_1p()) / (at[i + 1].ln_1p() - at[i].ln_1p()))
}

impl Curve {
    fn of(net: &Net, c: &ms_calc::chart::Chart, records: &[[f32; ms_calc::notefeat::W]], added: Option<&[f32]>, lazer: bool) -> Option<Curve> {
        let mut all = net.difficulties(records, SEEN, lazer);
        if all.is_empty() {
            return None;
        }
        // one judgement of each part: every n-th note of the chart missed the hard ones of a repeating pattern
        let ln = ms_calc::notefeat::COLUMNS.iter().position(|c| *c == "ln")?;
        let judged = |r: &[f32; ms_calc::notefeat::W]| if lazer && r[ln] > 0.5 { 2 } else { 1 };
        let of: Vec<(usize, usize)> = records.iter().enumerate().flat_map(|(i, r)| (0..judged(r)).map(move |tail| (i, tail))).collect();
        let add = |i: usize| added.map_or(0., |a| a[i]);
        all.iter_mut().zip(&of).for_each(|(d, o)| *d += add(o.0));
        let mut by: Vec<usize> = (0..all.len()).collect();
        by.sort_by(|&a, &b| all[a].total_cmp(&all[b]));
        let part = |q: usize| &by[q * by.len() / PARTS..((q + 1) * by.len() / PARTS).max(q * by.len() / PARTS + 1)];
        let d = (0..PARTS).map(|q| part(q).iter().map(|&i| all[i]).sum::<f32>() / part(q).len() as f32).collect();
        let picks: Vec<(usize, usize)> = (0..PARTS).map(|q| of[part(q)[part(q).len() / 2]]).collect();
        let some: Vec<[f32; ms_calc::notefeat::W]> = picks.iter().map(|p| records[p.0]).collect();
        let at = |p| {
            let (d, mut first) = (net.difficulties(&some, p, lazer), 0);
            let d = some.iter().zip(&picks).map(|(r, p)| { let z = d[first + p.1] + add(p.0); first += judged(r); z }).collect::<Vec<_>>();
            SHIFT_AT.map(|loss| theta_of(&d, loss))
        };
        let base = at(SEEN);
        let moved: Vec<[f64; 2]> = MINUTES.iter().flat_map(|&m| PLAYS.iter().map(move |&p| (m, p))).map(at).collect();
        let shift = (0..2).flat_map(|l| moved.iter().map(move |t| (t[l] - base[l]) as f32)).collect();
        Some(Curve { keys: c.keys as i64, law: ms_calc::mods::window_law(c.window_shift), d, shift })
    }

    /// By `SHIFT_AT`.
    fn shift(&self, place: (f64, f64)) -> [f64; 2] {
        let ((i, a), (j, b)) = (between(&MINUTES, place.0), between(&PLAYS, place.1));
        [0, 1].map(|l| {
            let at = |i: usize, j: usize| f64::from(self.shift[(l * MINUTES.len() + i) * PLAYS.len() + j]);
            (1. - a) * ((1. - b) * at(i, j) + b * at(i, j + 1)) + a * ((1. - b) * at(i + 1, j) + b * at(i + 1, j + 1))
        })
    }

    fn acc(&self, theta: f64, place: (f64, f64)) -> f64 {
        let [low, high] = self.shift(place);
        let t = ((expected_loss(&self.d, theta - low) / SHIFT_AT[0]).ln() / (SHIFT_AT[1] / SHIFT_AT[0]).ln()).clamp(0., 1.);
        1. - (expected_loss(&self.d, theta - low - t * (high - low)) * self.law.exp()).min(1.)
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![self.keys as u8];
        out.extend(self.law.to_le_bytes());
        self.shift.iter().chain(&self.d).for_each(|x| out.extend(x.to_le_bytes()));
        out
    }

    fn read(b: &[u8]) -> Option<Curve> {
        let places = SHIFT_AT.len() * MINUTES.len() * PLAYS.len();
        if b.len() != 9 + (places + PARTS) * 4 {
            return None;
        }
        let mut shift: Vec<f32> = b[9..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let d = shift.split_off(places);
        Some(Curve { keys: i64::from(b[0]), law: f64::from_le_bytes(b[1..9].try_into().unwrap()), d, shift })
    }
}

const CHARTS: usize = 4;
/// The fail chance's quantiles of the accuracy band, and simulated plays at each.
const QUANTILES: usize = 16;
const SIMS: usize = 64;
const FAIL_THREADS: usize = 4;
/// The play's passing form in the fail simulation (σ, τ s: `hp::fail_share`). `calib hp_fit` on the developer's replays (3,139
/// held-out-song plays, each scored at drains 6–10 on its own judgements): with every judgement on its own, plays the model gave
/// 10–20 % failed 39 % (log loss .137); σ 0.25–1.5 × τ 1–30 s, then 0.4–0.7 × 5–20 s: vertex σ 0.5, τ 7 s (.0957, flat within
/// .001 over σ 0.4–0.6 × τ 5–15 s); at drain 9 it gives 20.5 % against 20.5 % failed.
const WOBBLE: (f64, f64) = (0.5, 7.);

impl Memo {
    fn at(&mut self, minute: i64) -> &mut Memo {
        if self.minute != minute {
            (self.minute, self.history) = (minute, None);
            self.answers.clear();
            self.dd.clear();
        }
        self
    }

    /// New θ were solved: the history and every answer from it go.
    fn forget(&mut self) {
        self.history = None;
        self.answers.clear();
    }
}

/// A card's fail chance to simulate (`PerNote::fail_job`).
pub struct FailJob {
    seq: ms_calc::hp::Seq,
    d: std::sync::Arc<Vec<f32>>,
    health: ms_calc::hp::Health,
    rules: ms_calc::hp::Rules,
    thetas: Vec<f64>,
}

impl FailJob {
    /// The share of simulated plays that fail, over the band's quantiles (a few threads: G835LX runs osu! beside it).
    pub fn run(&self) -> f64 {
        let judge = ms_calc::hp::Judge::shipped();
        let at = |q: usize| ms_calc::hp::fail_share(&self.seq, &self.d, self.thetas[q], &self.health, &self.rules, judge, WOBBLE, SIMS, q as u64 + 1);
        let shares: Vec<f64> = std::thread::scope(|s| {
            let parts: Vec<_> = (0..FAIL_THREADS).map(|k| s.spawn(move || (k..self.thetas.len()).step_by(FAIL_THREADS).map(at).sum::<f64>())).collect();
            parts.into_iter().map(|p| p.join().unwrap_or(0.)).collect()
        });
        shares.iter().sum::<f64>() / self.thetas.len().max(1) as f64
    }
}

/// Every own play by time, θ clipped to `clip` around its keymode's ewma just before it.
struct History {
    plays: Vec<Past>,
    times: Vec<f64>, // the plays' `t`: a session's place and start read only these
    /// `PerNote::convert_step` by (keymode, time)
    convert: std::sync::Mutex<std::collections::HashMap<(i64, u64), Option<(f64, f64)>>>,
}

impl History {
    fn of(raw: Vec<Past>, clip: f64) -> History {
        // each play's clip reads only the plays before it: on the carry's threads (the walk-forward audit builds one per start)
        let idx: Vec<usize> = (0..raw.len()).collect();
        let theta: Vec<Option<f64>> = ms_calc::background::background_map(&idx, ms_data::store::carry_threads(), |&i| {
            let q = &raw[i];
            Ok(q.theta.map(|th| ewma(&raw, q.t, q.keys).map_or(th, |e| e + (th - e).clamp(-clip, clip))))
        }).into_iter().map(|r| r.ok().flatten()).collect();
        let mut plays = raw;
        plays.iter_mut().zip(theta).for_each(|(p, th)| p.theta = th);
        History { times: plays.iter().map(|p| p.t).collect(), plays, convert: Default::default() }
    }
}

/// A per-note pass's key: the chart (sha), the mods it is read under (`mods::tagged`'s tag, "" for the chart itself), the
/// rate, the play's place in its session and whether releases are judged (lazer).
type DdKey = (String, String, u64, u64, u64, bool);

fn dd_key(sha: &str, tag: &str, rate: f64, place: (f64, f64), lazer: bool) -> DdKey {
    (sha.to_string(), tag.to_string(), rate.to_bits(), place.0.to_bits(), place.1.to_bits(), lazer)
}

/// A per-note pass to make ahead (`PerNote::prefill`): sha, tag, rate, session place, lazer.
pub type DdJob = (String, String, f64, (f64, f64), bool);

/// When an own play is solved (`PerNote::solve`): its time (days), sha, the tag it was played under, rate, lazer, and the
/// lazer accuracy it scored; None for a play that isn't evidence (unseeded Random, short or failed, no time). One rule for
/// `solve` and the walk-forward audit's `prefill` jobs.
pub fn solvable(played: Option<&str>, sha: Option<&str>, rate: Option<f64>, stats: Option<&str>, mods: Option<&str>, client: Option<&str>, n: Option<i64>) -> Option<(f64, String, String, f64, bool, f64)> {
    // a modded play is solved on the chart as played; an unseeded Random's columns are unknown
    let m = evidence_mods(mods).filter(|m| m.random != Some(None))?;
    let (t, rate, stats) = (days(played?)?, rate.or(m.rate)?, parse_stats(stats?)?);
    let acc = acc_lazer(&stats);
    // short and failed plays aren't evidence (evidence_rows' rule)
    if acc < 0.5 || n.unwrap_or(0) < 100 {
        return None;
    }
    Some((t, sha?.to_string(), m.tag(), rate, !client.unwrap_or("").starts_with("stable"), acc))
}

/// A score's `played` time in days, as the forecast's history reads it.
pub fn days(played: &str) -> Option<f64> {
    chrono::DateTime::parse_from_rfc3339(played).ok().map(|d| d.timestamp_millis() as f64 / 86_400_000.)
}

/// Now in days, on the app's one clock (`store::now`: a benchmark pins it; the wall clock made two pinned runs differ), to the
/// end of the running minute: every pass of one minute is of one place in the session, so `ahead`'s are the ones asked for.
pub fn today() -> f64 {
    ((ms_data::store::now() / 60.).floor() + 1.) * 60. / 86_400.
}

impl PerNote {
    pub fn load() -> Option<PerNote> {
        let own = std::fs::read_to_string(ms_data::paths::data().join("notenet.json")).ok();
        PerNote::parse(own.as_deref().unwrap_or(SHIPPED)).map_err(|e| eprintln!("notenet.json: {e}")).ok()
    }

    fn parse(text: &str) -> std::result::Result<PerNote, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let f = &v["forecast"];
        let c = |k: &str| f[k].as_f64().ok_or(format!("forecast {k}"));
        let coef = [c("const")?, c("last")?, c("has_last")?, c("form")?, c("retry")?, c("has_retry")?];
        let clip = f["clip"].as_f64().unwrap_or(f64::INFINITY);
        let chart = [f["chart"].as_f64().unwrap_or(0.), f["chart_kappa"].as_f64().unwrap_or(1.), f["chart_bw"].as_f64().unwrap_or(1.)];
        let convert = f["convert_kappa"].as_f64();
        let pair = |k: &str, d: [f64; 2]| f[k].as_array().and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])).unwrap_or(d);
        let old = ms_model::predict::BlendCurve::default();
        let blend = ms_model::predict::BlendCurve { model: pair("blend_model", old.model), note: pair("blend_note", old.note) };
        // the weights' hash leaves the forecast out: a refitted forecast reads the same solved θ
        let mut weights = v.clone();
        if let Some(o) = weights.as_object_mut() {
            o.remove("forecast");
        }
        let weights = crate::engine::hashes(weights.to_string().as_bytes()).0[..12].to_string();
        let scroll = pair("scroll", [SCROLL.0, SCROLL.1]);
        // MS_NOTE_SCROLL=c,p: a calibration run's law
        let scroll = std::env::var("MS_NOTE_SCROLL").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))).unwrap_or((scroll[0], scroll[1]));
        Ok(PerNote { net: Net::parse(text)?, coef, clip, chart, convert, blend, id: named(&weights, scroll), weights, scroll, recent: today() - WINDOW,
                     complete: Default::default(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() })
    }

    /// The same net under another scroll law; the passes made ahead stay (they are the net's own).
    pub fn set_scroll(&mut self, law: (f64, f64)) {
        (self.scroll, self.id) = (law, named(&self.weights, law));
        self.complete = Default::default();
        (self.memo, self.curves) = (Default::default(), Default::default());
    }

    /// Makes the per-note passes of `jobs` ahead, on the carry's threads, for a replay of many forecasts one after another (the
    /// walk-forward audit: one pass per start and per newly solved play, one at a time, was half its time, 2026-12-22 ship prune).
    /// `solve` and `accuracy` read a made pass only under the same key, else run it themselves: a job guessed wrong costs only its time.
    pub fn prefill(&self, db: &Db, jobs: &[DdJob]) {
        self.make(db, jobs, None, ms_data::store::carry_threads());
    }

    /// The passes `accuracy` needs for one chart at `rates` (`data`: as there), side by side: an offer's rate search asks for
    /// them one after another, ~.25 s each on G533QR.
    pub fn ahead(&self, db: &Db, sha: &str, data: Option<&[u8]>, rates: &[f64], stable: bool, now: f64) {
        let Ok(past) = self.history(db, now) else { return };
        let at = place(&past.iter().map(|p| p.t).collect::<Vec<_>>(), now);
        let bits = (at.0.to_bits(), at.1.to_bits());
        if let Ok(mut m) = self.made.write() {
            m.retain(|k, _| (k.3, k.4) == bits);
        }
        let jobs: Vec<DdJob> = rates.iter().map(|&r| (sha.to_string(), String::new(), r, at, !stable)).filter(|j| self.made(&dd_key(&j.0, &j.1, j.2, j.3, j.4)).is_none()).collect();
        self.make(db, &jobs, data, crate::engine::CURVE_THREADS);
    }

    fn make(&self, db: &Db, jobs: &[DdJob], data: Option<&[u8]>, threads: usize) {
        let mut seen = std::collections::HashSet::new();
        let jobs: Vec<&DdJob> = jobs.iter().filter(|j| seen.insert(dd_key(&j.0, &j.1, j.2, j.3, j.4))).collect();
        // charts outside the game's store (generated Invert / keymode converts) are read here: the connection stays on this thread
        let mut local: std::collections::HashMap<&str, Vec<u8>> = std::collections::HashMap::new();
        for j in &jobs {
            if (data.is_some() || chart_path(Some(&j.0)).is_none()) && !local.contains_key(j.0.as_str()) {
                if let Some(d) = data.map(<[u8]>::to_vec).or_else(|| crate::modcharts::bytes(db, &j.0)) {
                    local.insert(&j.0, d);
                }
            }
        }
        let made = ms_calc::background::background_map(&jobs, threads, |(sha, tag, rate, at, lazer)| {
            let data = match local.get(sha.as_str()) {
                Some(d) => d.clone(),
                None => std::fs::read(chart_path(Some(sha)).ok_or("no chart")?).map_err(|e| e.to_string())?,
            };
            let c = ms_calc::chart::parse(&if tag.is_empty() { data } else { ms_calc::mods::tagged(&data, tag) }).map_err(|e| format!("{e:?}"))?;
            Ok(std::sync::Arc::new(self.net.difficulties(&chart_records(&c, *rate, &self.prm).map_err(|e| format!("{e:?}"))?, *at, *lazer)))
        });
        if let Ok(mut m) = self.made.write() {
            for (j, d) in jobs.iter().zip(made) {
                if let Ok(d) = d {
                    m.insert(dd_key(&j.0, &j.1, j.2, j.3, j.4), d);
                }
            }
        }
    }

    fn made(&self, key: &DdKey) -> Option<std::sync::Arc<Vec<f32>>> {
        self.made.read().ok()?.get(key).cloned()
    }

    /// The card blend's weights (`PredModel::blend`).
    pub fn blend(&self) -> &ms_model::predict::BlendCurve {
        &self.blend
    }

    /// Every own play up to `to` (days), by time, its θ when solved under these weights.
    fn history(&self, db: &Db, to: f64) -> Result<Vec<Past>> {
        let mut q = db.prepare_cached("SELECT s.played, s.sha256, p.keys, p.theta, p.spread, s.rate, s.mods, EXISTS(SELECT 1 FROM converts c WHERE c.sha=s.sha256) FROM scores s LEFT JOIN play_theta p ON p.key=s.key AND p.net=?
                                       WHERE s.src!='public'")?;
        let mut out: Vec<Past> = q.query_map([&self.id], |r| {
            Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<i64>>(2)?, r.get::<_, Option<f64>>(3)?, r.get::<_, Option<f64>>(4)?, r.get::<_, Option<f64>>(5)?, r.get::<_, Option<String>>(6)?, r.get::<_, bool>(7)?))
        })?.flatten().filter_map(|(played, sha, keys, theta, spread, rate, mods, convert)| {
            let m = evidence_mods(mods.as_deref());
            let t = days(played.as_deref()?)?;
            let theta = theta.filter(|_| t >= self.recent || self.complete.load(std::sync::atomic::Ordering::Relaxed));
            Some(Past { t, keys: keys.unwrap_or(0), sha: sha.unwrap_or_default(), rate: rate.or(m.as_ref().and_then(|m| m.rate)).unwrap_or(1.),
                        plain: m.is_some_and(|m| m.tag().is_empty()), theta, spread: spread.unwrap_or(1.), convert })
        }).filter(|p| p.t <= to).collect();
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        Ok(out)
    }

    /// Solves θ for the own plays that lack one (a chart parse and a net pass per play; every play, for the chart memory), newest
    /// first, saved every `CHUNK` plays so a closed app keeps what it solved. `recent`: only the plays the ewma reads (startup,
    /// a new play); the rest is the background's. `progress`: (solved, to solve). A play's θ reads only its own result and its
    /// place in its session, so solving later plays never leaks into earlier ones.
    pub fn fill(&self, db: &Db, recent: bool, progress: Option<&[std::sync::atomic::AtomicUsize; 2]>) -> Result<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        const CHUNK: usize = 256;
        db.execute_batch("CREATE TABLE IF NOT EXISTS play_theta(key TEXT, net TEXT, keys INTEGER, theta REAL, spread REAL, PRIMARY KEY(key, net))")?;
        // tables from before the spread column: add it, and the rows without it are solved again below
        if db.prepare("SELECT spread FROM play_theta LIMIT 0").is_err() {
            db.execute_batch("ALTER TABLE play_theta ADD COLUMN spread REAL")?;
        }
        let todo: Vec<Row> = db.prepare("SELECT s.key,s.played,s.sha256,s.rate,s.stats,s.mods,s.client,s.n FROM scores s
                                         WHERE s.src!='public'
                                         AND NOT EXISTS (SELECT 1 FROM play_theta p WHERE p.key=s.key AND p.net=? AND p.spread IS NOT NULL)")?
            .query_map([&self.id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)))?
            .collect::<Result<_>>()?;
        // rows of other nets are never read again (a calculator update re-stamps the net)
        db.execute("DELETE FROM play_theta WHERE net<>?", [&self.id])?;
        let at = |r: &Row| r.1.as_deref().and_then(days).unwrap_or(f64::NEG_INFINITY);
        let older = todo.iter().filter(|r| at(r) < self.recent).count();
        let mut todo: Vec<Row> = todo.into_iter().filter(|r| !recent || at(r) >= self.recent).collect();
        todo.sort_by(|a, b| at(b).total_cmp(&at(a)));
        if let Some(p) = progress {
            p[0].store(0, Relaxed);
            p[1].store(todo.len(), Relaxed);
        }
        let past = if todo.is_empty() { Vec::new() } else { self.history(db, f64::INFINITY)? };
        for (i, chunk) in todo.chunks(CHUNK).enumerate() {
            self.solve(db, &past, chunk)?;
            if let Some(p) = progress {
                p[0].store((i * CHUNK + chunk.len()).min(todo.len()), Relaxed);
            }
        }
        if !recent || older == 0 {
            self.complete.store(true, Relaxed);
            if let Ok(mut m) = self.memo.lock() {
                m.forget(); // its history was read without the older θ
            }
        }
        Ok(todo.len())
    }

    /// The plays the ewma reads are solved under these weights: a forecast made now reads the whole of its recent history.
    pub fn ready(&self, db: &Db) -> bool {
        db.query_row("SELECT 1 FROM play_theta WHERE net=? LIMIT 1", [&self.id], |_| Ok(())).is_ok()
    }

    /// Whether every own play is solved under these weights (`fill` without `recent` has run, or nothing was older).
    pub fn complete(&self) -> bool {
        self.complete.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn solve(&self, db: &Db, past: &[Past], todo: &[Row]) -> Result<()> {
        let times: Vec<f64> = past.iter().map(|p| p.t).collect();
        // each play is solved on its own (its result and place), so on all cores the carry may use
        let solved = ms_calc::background::background_map(todo, ms_data::store::carry_threads(), |(_, played, sha, rate, stats, mods, client, n)| {
            Ok((|| {
                let (t, sha, tag, rate, lazer, acc) = solvable(played.as_deref(), sha.as_deref(), *rate, stats.as_deref(), mods.as_deref(), client.as_deref(), *n)?;
                let data = std::fs::read(chart_path(Some(&sha))?).ok()?;
                let c = ms_calc::chart::parse(&if tag.is_empty() { data } else { ms_calc::mods::tagged(&data, &tag) }).ok()?;
                let at = place(&times, t);
                let d = match self.made(&dd_key(&sha, &tag, rate, at, lazer)) {
                    Some(d) => d,
                    None => std::sync::Arc::new(self.net.difficulties(&chart_records(&c, rate, &self.prm).ok()?, at, lazer)),
                };
                // the net reads the chart's own windows: a play under moved ones (Hard Rock, Easy, Difficulty Adjust) counts as the
                // loss the window law gives it there
                let spread = 1. + ms_model::predict::UNSTABLE_SD * ms_model::predict::unstable_of(ms_calc::features::hand_repeat(&c));
                let d = scrolled(d, &c, rate, &self.prm, self.scroll, lazer);
                Some((c.keys as i64, theta_of(&d[..], (1. - acc) * (-ms_calc::mods::window_law(c.window_shift)).exp()), spread))
            })())
        });
        let tx = db.unchecked_transaction()?;
        for ((key, ..), solved) in todo.iter().zip(solved) {
            let solved = solved.ok().flatten();
            // a play that can't be solved keeps spread 1, so it isn't looked at again
            tx.execute("INSERT OR REPLACE INTO play_theta VALUES (?,?,?,?,?)", rusqlite::params![key, self.id, solved.map(|s| s.0), solved.map(|s| s.1), solved.map_or(1., |s| s.2)])?;
        }
        tx.commit()
    }

    /// The per-note forecast's accuracy (lazer units) for chart `sha` at `rate`, played at `now` (days); None without enough
    /// history (three solved plays of the keymode in the window) or without the chart file.
    /// `data`: the chart's bytes when they aren't in the game's store yet (a convert not yet imported); else read from there.
    pub fn accuracy(&self, db: &Db, sha: &str, data: Option<&[u8]>, rate: f64, stable: bool, now: f64) -> Option<f64> {
        let minute = (now * 1440.).floor() as i64;
        let answer = (sha.to_string(), rate.to_bits(), stable);
        let (history, chart) = {
            let mut m = self.memo.lock().ok()?;
            let m = m.at(minute);
            if let Some(a) = m.answers.get(&answer) {
                return *a;
            }
            (m.history.clone(), m.charts.iter().find(|c| c.0 == sha).map(|c| c.1.clone()))
        };
        let h = match history {
            Some(h) => h,
            None => std::sync::Arc::new(History::of(self.history(db, now).ok()?, self.clip)),
        };
        let c = match chart {
            Some(c) => c,
            None => std::sync::Arc::new(ms_calc::chart::parse(&match data { Some(d) => d.to_vec(), None => crate::modcharts::bytes(db, sha)? }).ok()?),
        };
        let mut dd = None;
        let got = (|| {
            let convert = db.prepare_cached("SELECT 1 FROM converts WHERE sha=? LIMIT 1").and_then(|mut q| q.exists([sha])).unwrap_or(false);
            let theta = self.forecast(&h, now, c.keys as i64, sha, rate, convert)?;
            let at = place(&h.times, now);
            let d = match self.made(&dd_key(sha, "", rate, at, !stable)) {
                Some(d) => d,
                None => std::sync::Arc::new(self.net.difficulties(&chart_records(&c, rate, &self.prm).ok()?, at, !stable)),
            };
            let d = dd.insert(scrolled(d, &c, rate, &self.prm, self.scroll, !stable));
            Some(1. - (expected_loss(d, theta) * ms_calc::mods::window_law(c.window_shift).exp()).min(1.))
        })();
        if let Ok(mut m) = self.memo.lock() {
            let m = m.at(minute);
            m.history.get_or_insert(h);
            if !m.charts.iter().any(|x| x.0 == sha) {
                m.charts.push_front((sha.to_string(), c));
                m.charts.truncate(CHARTS);
            }
            if let Some(d) = dd {
                m.dd.push_front((answer.clone(), d));
                m.dd.truncate(CHARTS);
            }
            m.answers.insert(answer, got);
        }
        got
    }

    /// The forecast of each (sha, rate) for a list: `accuracy`'s answer where it was made this minute, else its `Curve`'s; None
    /// without either (`make_curves`).
    pub fn quick(&self, db: &Db, wanted: &[(&str, f64)], stable: bool, now: f64) -> Vec<Option<f64>> {
        let (history, answers) = {
            let Ok(mut m) = self.memo.lock() else { return vec![None; wanted.len()] };
            let m = m.at((now * 1440.).floor() as i64);
            (m.history.clone(), wanted.iter().map(|(sha, rate)| m.answers.get(&(sha.to_string(), rate.to_bits(), stable)).copied()).collect::<Vec<_>>())
        };
        let Some(h) = history.or_else(|| {
            let h = std::sync::Arc::new(History::of(self.history(db, now).ok()?, self.clip));
            self.memo.lock().ok()?.at((now * 1440.).floor() as i64).history = Some(h.clone());
            Some(h)
        }) else { return vec![None; wanted.len()] };
        let at = place(&h.times, now);
        wanted.iter().zip(answers).map(|((sha, rate), known)| known.unwrap_or_else(|| {
            let c = self.curve(db, sha, *rate, stable)?;
            let convert = db.prepare_cached("SELECT 1 FROM converts WHERE sha=? LIMIT 1").and_then(|mut q| q.exists([sha])).unwrap_or(false);
            Some(c.acc(self.forecast(&h, now, c.keys, sha, *rate, convert)?, at))
        })).collect()
    }

    fn curve_key(&self, sha: &str, rate: f64, stable: bool) -> String {
        format!("{sha}@{rate:.3}|{}|{}", self.id, if stable { "s" } else { "l" })
    }

    fn curve(&self, db: &Db, sha: &str, rate: f64, stable: bool) -> Option<std::sync::Arc<Curve>> {
        let asked = (sha.to_string(), rate.to_bits(), stable);
        if let Some(c) = self.curves.lock().ok()?.get(&asked) {
            return c.clone();
        }
        let c = std::sync::Arc::new(Curve::read(&ms_data::feats::curve(db, &self.curve_key(sha, rate, stable)).ok()??)?);
        self.curves.lock().ok()?.insert(asked, Some(c.clone()));
        Some(c)
    }

    /// Whether `quick` has a curve of (sha, rate), or knows there can be none.
    pub fn has_curve(&self, db: &Db, sha: &str, rate: f64, stable: bool) -> bool {
        self.curve(db, sha, rate, stable).is_some() || self.curves.lock().is_ok_and(|m| m.contains_key(&(sha.to_string(), rate.to_bits(), stable)))
    }

    /// Makes and keeps the curves of `wanted` (~2.5 net passes each) on `threads` threads.
    pub fn make_curves(&self, db: &Db, wanted: &[(String, f64)], stable: bool, threads: usize) {
        let data: Vec<Option<Vec<u8>>> = wanted.iter().map(|w| crate::modcharts::bytes(db, &w.0)).collect();
        let jobs: Vec<(&(String, f64), Option<Vec<u8>>)> = wanted.iter().zip(data).collect();
        let made = ms_calc::background::background_map(&jobs, threads, |((_, rate), data)| Ok((|| {
            let c = ms_calc::chart::parse(data.as_ref()?).ok()?;
            Curve::of(&self.net, &c, &chart_records(&c, *rate, &self.prm).ok()?, scroll(&c, *rate, &self.prm, self.scroll).as_deref(), !stable)
        })()));
        let mut keep = Vec::new();
        if let Ok(mut m) = self.curves.lock() {
            for ((sha, rate), c) in wanted.iter().zip(made) {
                let c = c.ok().flatten().map(std::sync::Arc::new);
                keep.extend(c.as_ref().map(|c| (self.curve_key(sha, *rate, stable), c.bytes())));
                m.insert((sha.clone(), rate.to_bits(), stable), c);
            }
        }
        if let Err(e) = ms_data::feats::put_curves(db, &keep) {
            eprintln!("per-note curves not kept: {e}");
        }
    }

    /// The weights' name: curves of others are dropped (`feats::keep_curves`).
    pub fn id(&self) -> &str {
        &self.id
    }

    /// What the chance a play now fails chart `data` (its `sha`) at `rate` on health (`ms_calc::hp`) needs, for the selected
    /// map's card only: the difficulties `accuracy` found for the card, the judgements in time order, the health rules, and the
    /// abilities at the quantiles of the card's band (`acc` = mid, lo, hi; lo and hi at ±`BAND_Z` sd of ln(1 − accuracy), read
    /// as a normal over ln(1 − accuracy)): each the ability that loses that much on the chart's notes. None without the
    /// difficulties, or with No Fail. `FailJob::run` simulates, off the worker.
    #[allow(clippy::too_many_arguments)]
    pub fn fail_job(&self, db: &Db, sha: &str, data: &[u8], rate: f64, stable: bool, now: f64, mods: &ms_calc::hp::Play, acc: (f64, f64, f64)) -> Option<FailJob> {
        use ms_calc::hp;
        if mods.rules.no_fail {
            return None;
        }
        let key = (sha.to_string(), rate.to_bits(), stable);
        let found = |me: &Self| me.memo.lock().ok()?.at((now * 1440.).floor() as i64).dd.iter().find(|x| x.0 == key).map(|x| x.1.clone());
        let d = match found(self) {
            Some(d) => d,
            None => {
                self.accuracy(db, sha, Some(data), rate, stable, now)?;
                found(self)?
            }
        };
        let c = ms_calc::chart::parse(data).ok()?;
        let seq = hp::sequence(&c.t, &c.end, !stable);
        if seq.len() != d.len() || seq.is_empty() {
            return None;
        }
        let (chart_drain, breaks) = hp::read(data);
        let drain = mods.drain(chart_drain);
        let (mid, lo, hi) = acc;
        let ln = |a: f64| (1. - a).max(1e-6).ln();
        let (up, down) = ((ln(lo) - ln(mid)) / ms_model::predict::BAND_Z, (ln(mid) - ln(hi)) / ms_model::predict::BAND_Z);
        let law = (-ms_calc::mods::window_law(c.window_shift)).exp(); // the net reads the chart's own windows (`solve`)
        let thetas = (0..QUANTILES).map(|q| {
            let z = hp::normal_quantile((q as f64 + 0.5) / QUANTILES as f64);
            hp::theta_for(&d, ((ln(mid) + z * if z > 0. { up } else { down }).exp() * law).min(1.), WOBBLE.0)
        }).collect();
        Some(FailJob { health: hp::Health { drain, mult: hp::multiplier(&c.t, &c.end, &breaks, drain, !stable) }, rules: mods.rules, seq, d, thetas })
    }

    /// thetafc's "ship: last+retry+form+chart": a same-keymode ewma (3-day decay, same session ×4), moved by the session's last
    /// same-keymode play, the session's form over every keymode (last three), a retry of this chart, the keymode's convert gap
    /// and the chart's memory. One disaster or career-best play moves it by at most `clip` (both sides; held-out 0.868 → 0.861
    /// at 0.35): `History`.
    fn forecast(&self, h: &History, now: f64, keys: i64, sha: &str, rate: f64, convert: bool) -> Option<f64> {
        let start = session_start(&h.times, now);
        let gap = self.convert_step(h, now, keys).map_or(0., |(share, step)| step * (f64::from(u8::from(convert)) - share));
        Some(self.form_forecast(h, now, keys, sha)? + gap + self.chart[0] * self.memory(h, start, sha, rate, gap))
    }

    /// What the keymode's converts leave apart from its native charts: a ridge (κ `convert_kappa` plays) of every earlier play's
    /// θ − form forecast on its centred convert flag, as (convert share, step); None without a convert play. The model half's
    /// `Fit::convert` reads it in-sample; this half, walk-forward (plan 2026-12-19 item b: 10K converts +.09 ln harder than
    /// the forecast in both halves, natives −.05).
    fn convert_step(&self, h: &History, now: f64, keys: i64) -> Option<(f64, f64)> {
        let kappa = self.convert?;
        let key = (keys, now.to_bits());
        if let Some(&got) = h.convert.lock().ok()?.get(&key) {
            return got;
        }
        let rows: Vec<(f64, f64, f64)> = h.plays.iter().filter(|p| p.t < now && p.keys == keys).filter_map(|p| {
            Some((f64::from(u8::from(p.convert)), p.theta? - self.form_forecast(h, p.t, keys, &p.sha)?, 1. / (p.spread * p.spread)))
        }).collect();
        let got = rows.iter().any(|r| r.0 > 0.).then(|| {
            let sw: f64 = rows.iter().map(|r| r.2).sum();
            let share = rows.iter().map(|r| r.2 * r.0).sum::<f64>() / sw;
            let (sxr, sxx) = rows.iter().fold((0., 0.), |(a, b), &(x, r, w)| (a + w * (x - share) * r, b + w * (x - share).powi(2)));
            (share, sxr / (sxx + kappa))
        });
        if let Ok(mut m) = h.convert.lock() {
            m.insert(key, got);
        }
        got
    }

    /// The forecast without the chart's memory.
    fn form_forecast(&self, h: &History, now: f64, keys: i64, sha: &str) -> Option<f64> {
        let past = &h.plays[..];
        // every session play reads its keymode's ewma at `now`: once per keymode (convert_step asks this of every earlier play)
        let mut at: Vec<(i64, Option<f64>)> = Vec::with_capacity(4);
        let mut ewma = |k: i64| match at.iter().find(|x| x.0 == k) {
            Some(x) => x.1,
            None => {
                let e = ewma(past, now, k);
                at.push((k, e));
                e
            }
        };
        let e = ewma(keys)?;
        let start = session_start(&h.times, now);
        let (mut last, mut retry, mut form) = (None, None, Vec::new());
        // `past` is by time: the session's plays are one slice
        let (lo, hi) = (h.times.partition_point(|t| *t < start), h.times.partition_point(|t| *t < now));
        for (p, th) in past[lo..hi].iter().filter_map(|p| Some((p, p.theta?))) {
            if p.keys == keys {
                last = Some(th - e);
            }
            if p.sha == sha {
                retry = Some(th - e);
            }
            if let Some(eq) = ewma(p.keys) {
                form.push(th - eq);
            }
        }
        let recent: Vec<f64> = form.iter().rev().take(3).copied().collect();
        let form = if recent.is_empty() { 0. } else { recent.iter().sum::<f64>() / recent.len() as f64 };
        let x = [1., last.unwrap_or(0.), f64::from(u8::from(last.is_some())), form, retry.unwrap_or(0.), f64::from(u8::from(retry.is_some()))];
        Some(e + x.iter().zip(&self.coef).map(|(a, b)| a * b).sum::<f64>())
    }

    /// The chart's memory: its plain plays before this session, each θ against the forecast it had (memory aside, the convert
    /// `gap` as now), weighted by rate closeness, shrunk by κ. Against the plain ewma it missed what the form terms add: a chart
    /// offered on good days whose plays come out at the usual level (user 2026-12-14, Aegleseeker; own walk-forward audit 2,412
    /// plays: |error| −.0018 ± .0009 pp, Aegleseeker's mean −.24 → −.14 pp; κ searched 1/2/4/8 → vertex 2.7, flat 2–4, 4 kept;
    /// β 0.5/1.14/2 → vertex 1.24, flat, 1.14 kept).
    fn memory(&self, h: &History, start: f64, sha: &str, rate: f64, gap: f64) -> f64 {
        let [beta, kappa, bw] = self.chart;
        if beta == 0. {
            return 0.;
        }
        let (mut sw, mut sr) = (0., 0.);
        for p in h.plays.iter().filter(|p| p.t < start && p.plain && p.sha == sha) {
            if let Some(r) = p.theta.zip(self.form_forecast(h, p.t, p.keys, sha)).map(|(th, f)| th - f - gap) {
                let w = (-0.5 * ((p.rate / rate).ln() / bw).powi(2)).exp();
                (sw, sr) = (sw + w, sr + w * r);
            }
        }
        sr / (sw + kappa)
    }
}

/// A keymode's ability just before `now`: EWMA over its solved plays of the window (3-day decay, same session ×4, a play on
/// an unstable chart by its precision 1/spread²); None under three plays.
fn ewma(past: &[Past], now: f64, k: i64) -> Option<f64> {
    let (mut sw, mut sm, mut n) = (0., 0., 0);
    let (lo, hi) = (past.partition_point(|p| p.t < now - WINDOW), past.partition_point(|p| p.t < now)); // `past` is by time
    for (p, th) in past[lo..hi].iter().filter_map(|p| Some((p, p.theta?))).filter(|(p, _)| p.keys == k) {
        let dt = now - p.t;
        let w = (-dt / 3.).exp() * if dt < 0.125 { 4. } else { 1. } / (p.spread * p.spread);
        (sw, sm, n) = (sw + w, sm + w * th, n + 1);
    }
    (n >= 3).then(|| sm / sw)
}

/// When the session holding time `t` began: the earliest play reached back from `t` without a gap over GAP (`t` itself when
/// the last play is longer ago).
fn session_start(times: &[f64], t: f64) -> f64 {
    let mut start = t;
    for &u in times[..times.partition_point(|u| *u < t)].iter().rev() {
        if start - u > GAP {
            break;
        }
        start = u;
    }
    start
}

/// A play's place in its session: (minutes since the session began, plays before it), from every own play's time (days, by
/// time).
pub fn place(times: &[f64], t: f64) -> (f64, f64) {
    let start = session_start(times, t);
    ((t - start) * 1440., (times.partition_point(|u| *u < t) - times.partition_point(|u| *u < start)) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_net_reads_the_current_calc() {
        // its `demand`/`cj` inputs are the calc's per-note strain, set by the rule knobs (a families refit leaves them): new
        // knobs retrain it (s7net notefit on fresh `calib rows`)
        let v: Value = serde_json::from_str(SHIPPED).unwrap();
        assert_eq!(v["rules"].as_str(), Some(ms_calc::features::rules_stamp(&ms_calc::features::standard_params()).as_str()), "calib/notenet.json was trained under other calc rules");
        assert!(PerNote::parse(SHIPPED).is_ok());
    }

    /// A list's rows read curves where the card runs the net: the same accuracy to .2 points at any place in a session (.15 at 200 plays, .1 before).
    #[test]
    fn a_curve_answers_as_the_net_does() {
        let pn = PerNote::parse(SHIPPED).unwrap();
        let mut worst = 0f64;
        for (data, rate) in [(crate::testkit::chart_bytes(12), 1.), (crate::testkit::osu_ln(7, 120., 5), 1.), (crate::testkit::osu(4, 90., 3), 1.5)] {
            let c = ms_calc::chart::parse(&data).unwrap();
            let records = chart_records(&c, rate, &pn.prm).unwrap();
            let curve = Curve::read(&Curve::of(&pn.net, &c, &records, None, true).unwrap().bytes()).unwrap();
            for at in [(0., 0.), (1., 1.), (4., 1.), (9., 3.), (22., 7.), (40., 14.), (80., 30.), (200., 60.), (600., 200.)] {
                let d = pn.net.difficulties(&records, at, true);
                for loss in [0.02, 0.05, 0.1] {
                    let theta = theta_of(&d, loss);
                    worst = worst.max((curve.acc(theta, at) - (1. - expected_loss(&d, theta) * curve.law.exp())).abs());
                }
            }
        }
        assert!(worst < 0.002, "{worst}");
    }

    fn p(min: f64, keys: i64, sha: &str, theta: f64) -> Past {
        Past { t: 100. + min / 1440., keys, sha: sha.into(), rate: 1., plain: true, theta: Some(theta), spread: 1., convert: false }
    }

    /// Converts scored under the native charts' level in earlier plays forecast lower and the natives higher, by the ridge of
    /// the walk-forward misses on the centred convert flag; a keymode without converts gets none.
    #[test]
    fn a_keymodes_converts_are_forecast_by_their_own_misses() {
        let mut past: Vec<Past> = (0..90).map(|i| Past { convert: i % 3 == 0, ..p(f64::from(i) * 300., 10, &format!("c{i}"), if i % 3 == 0 { 0.7 } else { 1. }) }).collect();
        past.extend((0..10).map(|i| p(f64::from(i) * 2_700. + 1., 7, "s", 1.)));
        past.sort_by(|a, b| a.t.total_cmp(&b.t));
        let net = r#"{"inputs": [], "mu": [], "sd": [], "l1": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l2": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l3": {"in": 1, "out": 1, "w": [0], "b": [0]}}"#;
        let pn = PerNote { blend: Default::default(), net: Net::parse(net).unwrap(), coef: [0.; 6], clip: f64::INFINITY, chart: [0., 1., 1.], convert: Some(10.), id: String::new(), weights: String::new(), scroll: (0., 1.), recent: 0., complete: true.into(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() };
        let h = History::of(past, pn.clip);
        let now = 100. + 27_000. / 1440.;
        let (conv, native) = (pn.forecast(&h, now, 10, "new", 1., true).unwrap(), pn.forecast(&h, now, 10, "new", 1., false).unwrap());
        let plain = PerNote { convert: None, ..pn };
        let e = plain.forecast(&h, now, 10, "new", 1., true).unwrap();
        assert!(conv < e && e < native && (-0.3..-0.2).contains(&(conv - native)), "{conv} {e} {native}");
        let k7 = plain.forecast(&h, now, 7, "s", 1., false).unwrap();
        let pn = PerNote { convert: Some(10.), ..plain };
        assert_eq!(pn.forecast(&h, now, 7, "s", 1., false).unwrap(), k7); // no 7K converts
    }

    /// A play on an unstable chart (spread 2) moves the ability a quarter as much as a usual one.
    #[test]
    fn a_play_on_an_unstable_chart_moves_the_ability_less() {
        let mut past: Vec<Past> = (0..3).map(|i| p(f64::from(i), 7, "x", 1.)).collect();
        past.push(p(3., 7, "y", 3.));
        let usual = ewma(&past, 100.1, 7).unwrap();
        past[3].spread = 2.;
        let unstable = ewma(&past, 100.1, 7).unwrap();
        let w = |s: f64| { let a: f64 = (0..3).map(|i| (-(0.1 - f64::from(i) / 1440.) / 3f64).exp()).sum(); let b = (-(0.1 - 3. / 1440.) / 3f64).exp() / (s * s); (a + 3. * b) / (a + b) };
        assert!((usual - w(1.)).abs() < 1e-9 && (unstable - w(2.)).abs() < 1e-9 && unstable < usual);
    }

    #[test]
    fn sessions_break_on_the_app_gap_and_the_forecast_reads_this_one() {
        // three days-old 7K plays at θ 1 set the ewma; tonight's session: 4K, then 7K at θ 2 on chart "a" 20 min later
        let mut past: Vec<Past> = (0..3).map(|i| Past { t: 98. + f64::from(i) * 0.01, keys: 7, sha: "x".into(), rate: 1., plain: true, theta: Some(1.), spread: 1., convert: false }).collect();
        past.extend([p(0., 4, "y", 0.), p(20., 7, "a", 2.)]);
        let now = 100. + 25. / 1440.;
        let (minutes, before) = place(&past.iter().map(|p| p.t).collect::<Vec<_>>(), now);
        assert!((minutes - 25.).abs() < 1e-6 && before == 2.);
        assert_eq!(place(&past.iter().map(|p| p.t).collect::<Vec<_>>(), 100. + 80. / 1440.).1, 0.); // 60 min after the last play: a new session
        let pn = PerNote { blend: Default::default(), net: Net::parse(r#"{"inputs": [], "mu": [], "sd": [], "l1": {"in": 1, "out": 1, "w": [0], "b": [0]},
            "l2": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l3": {"in": 1, "out": 1, "w": [0], "b": [0]}}"#).unwrap(),
                            coef: [0., 0.5, 0., 0., 0.25, 0.], clip: f64::INFINITY, chart: [0., 1., 1.], convert: None, id: String::new(), weights: String::new(), scroll: (0., 1.), recent: 0., complete: true.into(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() };
        let e = { let w2 = 4. * (-(5. / 1440.) / 3f64).exp(); let w1: f64 = (0..3).map(|i| (-(now - 98. - f64::from(i) * 0.01) / 3.).exp()).sum(); (w1 + 2. * w2) / (w1 + w2) };
        // last same-keymode play and a retry of "a" both read 2 − e
        let th = pn.forecast(&History::of(past.clone(), pn.clip), now, 7, "a", 1., false).unwrap();
        assert!((th - (e + 0.75 * (2. - e))).abs() < 1e-9, "{th} vs {e}");
        assert!(pn.forecast(&History::of(past.clone(), pn.clip), now, 4, "a", 1., false).is_none()); // one 4K play: no ewma
        // clipped at 0.1: the 7K play at θ 2 enters 0.1 over the ewma of 1 before it
        let pn = PerNote { clip: 0.1, ..pn };
        let e = { let w2 = 4. * (-(5. / 1440.) / 3f64).exp(); let w1: f64 = (0..3).map(|i| (-(now - 98. - f64::from(i) * 0.01) / 3.).exp()).sum(); (w1 + 1.1 * w2) / (w1 + w2) };
        let th = pn.forecast(&History::of(past, pn.clip), now, 7, "a", 1., false).unwrap();
        assert!((th - (e + 0.75 * (1.1 - e))).abs() < 1e-9, "{th} vs {e}");
    }

    /// Aegleseeker (user 2026-12-12): a chart scored under the ability in earlier sessions is forecast lower, by the shrunk mean of
    /// those misses; a play at a far rate, a modded play and this session's plays don't count.
    #[test]
    fn a_charts_misses_in_earlier_sessions_lower_its_forecast() {
        let at = |t: f64, sha: &str, rate: f64, plain: bool, theta: f64| Past { t, keys: 7, sha: sha.into(), rate, plain, theta: Some(theta), spread: 1., convert: false };
        // a steady θ 1 on other charts; "a" at θ 0.6 twice in earlier sessions, once at 1.5× and once modded at 0.2
        let mut past: Vec<Past> = (0..40).map(|i| at(80. + f64::from(i) * 0.5, "x", 1., true, 1.)).collect();
        past.extend([at(95.2, "a", 1., true, 0.6), at(97.2, "a", 1., true, 0.6), at(98.2, "a", 1.5, true, 0.6), at(98.7, "a", 1., false, 0.2)]);
        past.sort_by(|a, b| a.t.total_cmp(&b.t));
        let net = r#"{"inputs": [], "mu": [], "sd": [], "l1": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l2": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l3": {"in": 1, "out": 1, "w": [0], "b": [0]}}"#;
        let pn = PerNote { blend: Default::default(), net: Net::parse(net).unwrap(), coef: [0.; 6], clip: f64::INFINITY, chart: [0.5, 2., 0.05], convert: None, id: String::new(), weights: String::new(), scroll: (0., 1.), recent: 0., complete: true.into(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() };
        let h = History::of(past, pn.clip);
        let now = 100.;
        let e = ewma(&h.plays, now, 7).unwrap();
        // without form terms a play's forecast is its keymode's ewma
        let miss = |p: &Past| p.theta.unwrap() - pn.form_forecast(&h, p.t, p.keys, &p.sha).unwrap();
        let resid: Vec<f64> = h.plays.iter().filter(|p| p.sha == "a" && p.plain && p.rate == 1.).map(miss).collect();
        assert!(resid.len() == 2 && resid.iter().all(|r| *r < -0.3));
        let far = (-0.5 * (1.5f64.ln() / 0.05).powi(2)).exp(); // ~0: the 1.5× play
        let at15 = miss(h.plays.iter().find(|p| p.rate == 1.5).unwrap());
        let memory = (resid.iter().sum::<f64>() + far * at15) / (2. + far + 2.);
        let th = pn.forecast(&h, now, 7, "a", 1., false).unwrap();
        assert!((th - (e + 0.5 * memory)).abs() < 1e-9 && th < e - 0.07, "{th} vs {e}");
        assert!((pn.forecast(&h, now, 7, "z", 1., false).unwrap() - e).abs() < 1e-12); // a chart never played: no memory
        // a session that began at 96: only the play before it is memory
        assert!((pn.memory(&h, 96., "a", 1., 0.) - resid[0] / (1. + 2.)).abs() < 1e-12);
    }

    /// Aegleseeker (user 2026-12-14): a chart played right after strong plays, scored at the usual level, is a miss against the
    /// forecast it had (form raised it), not against the ewma: memory lowers the next forecast.
    #[test]
    fn a_chart_that_misses_what_form_promised_is_remembered() {
        let at = |t: f64, keys: i64, sha: &str, theta: f64| Past { t, keys, sha: sha.into(), rate: 1., plain: true, theta: Some(theta), spread: 1., convert: false };
        let mut past: Vec<Past> = (0..28).flat_map(|i| [at(80. + f64::from(i) * 0.5, 7, "x", 1.), at(80.1 + f64::from(i) * 0.5, 4, "w", 0.)]).collect();
        // each earlier session: two strong 4K plays (form over every keymode), then 7K "a" at the usual θ 1
        for day in [95., 97.] {
            past.extend([at(day, 4, "y", 1.), at(day + 0.002, 4, "y", 1.), at(day + 0.004, 7, "a", 1.)]);
        }
        past.sort_by(|a, b| a.t.total_cmp(&b.t));
        let net = r#"{"inputs": [], "mu": [], "sd": [], "l1": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l2": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l3": {"in": 1, "out": 1, "w": [0], "b": [0]}}"#;
        // the form term only: the session's last plays over their ewma
        let pn = PerNote { blend: Default::default(), net: Net::parse(net).unwrap(), coef: [0., 0., 0., 1., 0., 0.], clip: f64::INFINITY, chart: [1., 2., 0.1], convert: None, id: String::new(), weights: String::new(), scroll: (0., 1.), recent: 0., complete: true.into(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() };
        let h = History::of(past, pn.clip);
        let a = h.plays.iter().find(|p| p.sha == "a").unwrap();
        assert!(a.theta.unwrap() - ewma(&h.plays, a.t, 7).unwrap() > -0.05); // at the usual level: nothing against the ewma
        assert!(pn.memory(&h, 100., "a", 1., 0.) < -0.1); // well under what form promised
    }

    /// New weights (G835LX 2026-12-13: 13,750 plays held the first list 480 s): the startup solves only the ewma's window and the
    /// forecast reads no older θ until the background has solved the rest, so a list never depends on how far it got.
    #[test]
    fn new_weights_solve_the_window_first_and_read_older_plays_only_when_all_are_solved() {
        let db = rusqlite::Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE scores(key TEXT, played TEXT, sha256 TEXT, rate REAL, stats TEXT, mods TEXT, client TEXT, n INTEGER, src TEXT); CREATE TABLE converts(sha TEXT);
            CREATE TABLE play_theta(key TEXT, net TEXT, keys INTEGER, theta REAL, spread REAL, PRIMARY KEY(key, net));
            INSERT INTO play_theta VALUES ('solved old','n',7,1.5,1), ('stale','other',7,9,1);").unwrap();
        // day 100 = 1970-04-11; the window starts at day 100
        for (key, day) in [("solved old", "04-01"), ("old", "04-02"), ("old2", "03-01"), ("new", "04-15"), ("new2", "04-20")] {
            db.execute("INSERT INTO scores VALUES (?,?,'no chart',1,NULL,NULL,'lazer',500,'local')", [key, &format!("1970-{day}T12:00:00Z")]).unwrap();
        }
        db.execute("INSERT INTO scores VALUES ('web','1970-04-16T12:00:00Z','x',1,NULL,NULL,'lazer',500,'public')", []).unwrap();
        let net = r#"{"inputs": [], "mu": [], "sd": [], "l1": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l2": {"in": 1, "out": 1, "w": [0], "b": [0]}, "l3": {"in": 1, "out": 1, "w": [0], "b": [0]}}"#;
        let pn = PerNote { blend: Default::default(), net: Net::parse(net).unwrap(), coef: [0.; 6], clip: f64::INFINITY, chart: [0., 1., 1.], convert: None, id: "n".into(), weights: String::new(), scroll: (0., 1.), recent: 100., complete: false.into(), memo: Default::default(), curves: Default::default(), made: Default::default(), prm: ms_calc::features::shared_params() };
        let solved = |db: &Db| -> Vec<String> { db.prepare("SELECT key FROM play_theta ORDER BY key").unwrap().query_map([], |r| r.get(0)).unwrap().flatten().collect() };
        let progress: [std::sync::atomic::AtomicUsize; 2] = Default::default();
        assert_eq!(pn.fill(&db, true, Some(&progress)).unwrap(), 2);
        assert_eq!(progress.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)), [2, 2]);
        assert_eq!(solved(&db), ["new", "new2", "solved old"]); // the other net's row is gone
        assert!(!pn.complete());
        let thetas = |pn: &PerNote| pn.history(&db, f64::INFINITY).unwrap().iter().filter_map(|p| p.theta).collect::<Vec<f64>>();
        assert!(thetas(&pn).is_empty()); // the old play's θ waits for the rest
        assert_eq!(pn.fill(&db, false, None).unwrap(), 2);
        assert!(pn.complete());
        assert_eq!(solved(&db), ["new", "new2", "old", "old2", "solved old"]);
        assert_eq!(thetas(&pn), [1.5]);
        // nothing older left: a recent fill alone completes
        let again = PerNote { complete: false.into(), ..pn };
        assert_eq!(again.fill(&db, true, None).unwrap(), 0);
        assert!(again.complete());
    }
}
