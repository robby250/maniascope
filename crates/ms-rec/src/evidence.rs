//! recommend.py's evidence side: chart features for a score, the personal rows, keymode levels.
use chrono::Datelike;
use ms_calc::py::round_digits;
use ms_calc::val::{Dict, Val};
use ms_data::codec;
use ms_data::public::Public;
use ms_data::store::{acc_lazer, parse_stats, timestamp, Db, Result};
use ms_model::personal::{Best, Row};
use ms_model::predict::{Feats, HashMap};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;

/// Stable judges a hold once from its head and head + release error, harsher than lazer's separate head and tail. The
/// same 1,224 own lazer replays re-judged by stable's rule (`calib replay_review` stable_stats, 2026-11-05) had log(1 − acc)
/// higher by these × the chart's LN share; held-out MAE on charts over 30 % LN .20 pp (display) and .27 (acc320), against
/// .59 and 1.13 unconverted. A stable result is evidence in lazer units after this, on any LN share. It replaced a filter
/// that dropped stable plays above 35 % LN, which kept a stable LN player's level on rice (a player 2026-11-04: target 90 %,
/// "tot pot face 95", level never moved).
pub const STABLE_LN_Y: f64 = 0.186; // lazer's displayed accuracy
pub const STABLE_LN_Y320: f64 = 0.281; // acc320

pub fn months(iso: &str) -> Option<f64> {
    let part = |r: std::ops::Range<usize>| iso.get(r)?.parse::<f64>().ok();
    Some((part(0..4)? - 2000.) * 12. + part(5..7)? - 1. + part(8..10)? / 31.)
}

pub fn now_months() -> f64 {
    let d = chrono::Local::now().date_naive();
    (f64::from(d.year()) - 2000.) * 12. + f64::from(d.month()) - 1. + f64::from(d.day()) / 31.
}

pub fn y_of(acc: f64) -> f64 {
    (1. - acc.min(0.999)).max(1e-3).ln()
}

/// A score row with its features.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Evidence {
    pub y: f64,
    pub y_lazer: f64,
    pub keys: i64,
    pub t: f64,
    pub chart: String,
    pub sha: Option<String>,
    pub f: usize,           // into Rows.feats
    pub src: String,
    pub client: Option<String>,
    pub ts: Option<f64>,
    pub b: Option<i64>,
    pub rate: f64,
    pub key: String,
    pub rd: bool,
    pub completed: bool,
    pub ln: f64,
    pub overall: f64,
    pub family: String,     // nps.family, else the chart
    pub convert: bool,      // the chart is a keymode convert (`Rows::converts`)
}

#[derive(Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Rows {
    pub rows: Vec<Evidence>,
    pub feats: Vec<Feats>,
    /// Every local play of each chart, failed and short ones too (`personal::Reads`).
    pub reads: ms_model::personal::Reads,
    #[serde(skip)] // the audit's count, of its own fit
    pub skipped: std::collections::BTreeMap<&'static str, usize>,
    /// Charts made by a keymode converter, under both names (md5 and sha): `PredModel::converts`.
    pub converts: Arc<HashSet<String>>,
}

/// Analyses a source keeps from single lookups (~15 KB each).
const CACHED: usize = 2000;

/// Chart features for a (chart, rate): the local table first, else the public one when the md5 matches.
pub struct FeatureSource {
    pub public: Arc<Public>,
    pub calc: String,
    pub cache: HashMap<String, Arc<Dict>>,
}

impl FeatureSource {
    pub fn key(&self, sha: &str, rate: f64) -> String {
        format!("{sha}@{rate:.3}|{}", self.calc)
    }

    /// One query per 900 keys: 6.8k single reads took 0.4 s on a cold disk cache, batched 0.05 s.
    pub fn prefetch(&mut self, db: &Db, keys: impl Iterator<Item = String>) -> Result<()> {
        let mut seen = HashSet::new();
        let need: Vec<String> = keys.filter(|k| !self.cache.contains_key(k) && seen.insert(k.clone())).collect();
        for chunk in need.chunks(900) {
            let query = format!("SELECT key, data FROM feats WHERE key IN ({})", vec!["?"; chunk.len()].join(","));
            let mut statement = db.prepare(&query)?;
            let rows = statement.query_map(rusqlite::params_from_iter(chunk), |r| Ok((r.get::<_, String>(0)?, ms_data::feats::blob(r.get_ref(1)?))))?;
            for row in rows {
                let (key, data) = row?;
                if let Ok(Val::Dict(d)) = codec::load(&data) {
                    self.cache.insert(key, Arc::new(d));
                }
            }
        }
        Ok(())
    }

    pub fn lookup(&mut self, db: &Db, key: &str) -> Result<Option<Arc<Dict>>> {
        if let Some(f) = self.cache.get(key) {
            return Ok(Some(f.clone()));
        }
        if self.cache.len() > CACHED {
            self.cache.clear(); // a day of cards held every analysis they had read
        }
        self.prefetch(db, std::iter::once(key.to_string()))?;
        Ok(self.cache.get(key).cloned())
    }

    /// The snapshot's beatmap id of a score; None for a stale id: not the snapshot's chart.
    fn beatmap(&self, md5: Option<&str>, bid: Option<i64>) -> Option<i64> {
        let b = bid.filter(|&b| b > 0).or_else(|| md5.and_then(|m| self.public.md5_bid.get(m).copied()))?;
        (md5.is_some() && self.public.map_info(b).map(|m| m.md5.as_str()) == md5).then_some(b)
    }

    /// The pack holds this calculator's features of this file.
    fn published(&self, bid: i64, md5: Option<&str>) -> bool {
        self.public.meta.charts.binary_search_by(|c| c.0.cmp(&bid)).ok().map(|i| &self.public.meta.charts[i]).is_some_and(|c| c.2 == self.calc && Some(c.1.as_str()) == md5)
    }

    /// (features, the snapshot's beatmap id) of a score. `stars`/`hits` of the public row are not carried over: only
    /// the PP path reads them, from the public table.
    pub fn of(&mut self, db: &Db, sha: Option<&str>, md5: Option<&str>, bid: Option<i64>, rate: Option<f64>) -> Result<(Option<Arc<Dict>>, Option<i64>)> {
        let Some(rate) = rate else { return Ok((None, None)) };
        let b = self.beatmap(md5, bid);
        let rate = round_digits(if rate == 0. { 1. } else { rate }, 3);
        if let Some(sha) = sha {
            let key = self.key(sha, rate);
            if let Some(f) = self.lookup(db, &key)? {
                return Ok((Some(f), b));
            }
        }
        if let Some(bid) = b {
            if self.published(bid, md5) {
                // Kept, so one chart-rate is one object: the rows share it by address.
                let key = format!("public:{bid}@{rate}");
                if let Some(f) = self.cache.get(&key) {
                    return Ok((Some(f.clone()), b));
                }
                if let Some(Val::Dict(d)) = self.public.feature(bid, rate) {
                    let f = Arc::new(d);
                    self.cache.insert(key, f.clone());
                    return Ok((Some(f), b));
                }
            }
        }
        Ok((None, b))
    }
}

/// The analyses a fit reads, one object a chart-rate.
struct Known<'a> {
    source: &'a mut FeatureSource,
    rows: HashMap<String, Analysed>,
}

struct Analysed {
    entry: ms_model::predict::Entry,
    at: Option<usize>, // its place in `Rows::feats`, once a row used it
}

impl Known<'_> {
    fn read(&mut self, db: &Db, keys: Vec<String>) -> Result<()> {
        for r in crate::rows::of_keys(db, &keys)? {
            self.rows.insert(r.key, Analysed { entry: r.entry, at: None });
        }
        Ok(())
    }

    /// `FeatureSource::of` by the key in `rows`.
    fn of(&mut self, db: &Db, sha: Option<&str>, md5: Option<&str>, bid: Option<i64>, rate: f64) -> Result<(Option<String>, Option<i64>)> {
        let (b, rate) = (self.source.beatmap(md5, bid), round_digits(if rate == 0. { 1. } else { rate }, 3));
        if let Some(sha) = sha {
            let key = self.source.key(sha, rate);
            if !self.rows.contains_key(&key) {
                self.read(db, vec![key.clone()])?;
            }
            if self.rows.contains_key(&key) {
                return Ok((Some(key), b));
            }
        }
        let Some(bid) = b.filter(|&b| self.source.published(b, md5)) else { return Ok((None, b)) };
        let key = format!("public:{bid}@{rate}");
        if !self.rows.contains_key(&key) {
            let Some(Val::Dict(d)) = self.source.public.feature(bid, rate) else { return Ok((None, b)) };
            self.rows.insert(key.clone(), Analysed { entry: crate::rows::packer().entry(rate, &d), at: None });
        }
        Ok((Some(key), b))
    }
}

/// A score's mods (lazer's list, or stable's bits) as what they do; None: not the player's own play of a chart the
/// calculator can build. Stable's Random stays out: its seed is in the replay, not in the score.
pub fn evidence_mods(text: Option<&str>) -> Option<ms_calc::mods::Mods> {
    let mods: Value = text.and_then(|m| serde_json::from_str(m).ok()).unwrap_or(Value::Array(Vec::new()));
    let stable = mods.as_i64().map(ms_data::share::stable_mods);
    let m = ms_calc::mods::plan(stable.as_ref().unwrap_or(&mods).as_array().map_or(&[][..], Vec::as_slice));
    (m.tracked && !(stable.is_some() && m.random.is_some())).then_some(m)
}

/// recommend.evidence_rows.
pub fn evidence_rows(db: &Db, source: &mut FeatureSource) -> Result<Rows> {
    struct Raw { key: String, src: String, client: Option<String>, sha: Option<String>, md5: Option<String>, bid: Option<i64>, played: Option<String>,
                 mods: Option<String>, rate: Option<f64>, stats: Option<String>, acc: Option<f64>, n: Option<i64> }
    let mut statement = db.prepare("SELECT key,src,client,sha256,md5,beatmap_id,played,mods,rate,stats,acc,n FROM scores")?;
    let scores: Vec<Raw> = statement.query_map([], |r| Ok(Raw { key: r.get(0)?, src: r.get(1)?, client: r.get(2)?, sha: r.get(3)?, md5: r.get(4)?, bid: r.get(5)?,
        played: r.get(6)?, mods: r.get(7)?, rate: r.get(8)?, stats: r.get(9)?, acc: r.get(10)?, n: r.get(11)? }))?.collect::<Result<_>>()?;
    let mut known = Known { source, rows: HashMap::default() };
    known.read(db, scores.iter().filter(|r| r.rate.is_some()).filter_map(|r| {
        Some(format!("{}@{:.3}|{}", r.sha.as_ref()?, round_digits(r.rate?.max(0.) + f64::from(u8::from(r.rate? == 0.)), 3), known.source.calc))
    }).collect::<HashSet<_>>().into_iter().collect())?;
    let mut out = Rows { converts: Arc::new(convert_keys(db)), ..Rows::default() };
    for r in &scores {
        // a read of the chart: any local play but Constant Speed (it reads no SV), keyed as an unmodded play's chart
        let constant = r.mods.as_deref().is_some_and(|m| serde_json::from_str::<Value>(m).ok().and_then(|v| v.as_array().map(|a| a.iter().any(|x| x["acronym"] == "CS"))).unwrap_or(false));
        if r.src != "public" && !constant {
            if let (Some(t), Some(ts)) = (r.played.as_deref().and_then(months), r.played.as_deref().and_then(timestamp)) {
                // under both names a chart goes by (an unmodded play's chart is its md5, a modded chart's source its sha)
                for key in [r.md5.as_ref().filter(|m| !m.is_empty()), r.sha.as_ref()].into_iter().flatten() {
                    out.reads.entry(key.clone()).or_default().push((t, ts));
                }
            }
        }
        let Some((rate, m)) = evidence_mods(r.mods.as_deref()).and_then(|m| Some((r.rate.or(m.rate)?, m))) else {
            *out.skipped.entry("mods").or_default() += 1;
            continue;
        };
        let (rd, tag) = (m.random.is_some(), m.tag());
        let acc = r.acc.unwrap_or(0.);
        if acc == 0. || acc < 0.5 || r.n.unwrap_or(0) < 100 {
            *out.skipped.entry("short/failed").or_default() += 1;
            continue;
        }
        // a modded play is a play of its own chart (modcharts): no public twin, its own identity below
        let modded = if tag.is_empty() { None } else { r.sha.as_deref().map(|sha| crate::modcharts::find(db, sha, &tag)).transpose()?.flatten() };
        if !tag.is_empty() && modded.is_none() {
            *out.skipped.entry("no features").or_default() += 1; // the worker's fill builds the chart, then it counts
            continue;
        }
        let (key, b) = match &modded {
            Some(sha) => known.of(db, Some(sha), None, None, rate)?,
            None => known.of(db, r.sha.as_deref(), r.md5.as_deref(), r.bid, rate)?,
        };
        let Some(f) = key.and_then(|k| known.rows.get_mut(&k)) else {
            *out.skipped.entry("no features").or_default() += 1;
            continue;
        };
        let Some(t) = months(r.played.as_deref().unwrap_or("")) else { continue };
        let at = match f.at {
            Some(at) => at,
            None => {
                let Some(feats) = f.entry.feats.take() else { continue };
                out.feats.push(feats);
                f.at = Some(out.feats.len() - 1);
                out.feats.len() - 1
            }
        };
        let chart = modded.clone().or_else(|| r.md5.clone().filter(|m| !m.is_empty())).or_else(|| r.sha.clone()).unwrap_or_default();
        let ln = out.feats[at].z_tail[0];
        let family = if f.entry.family.is_empty() { chart.clone() } else { f.entry.family.clone() };
        let notes = f.entry.notes;
        let stats = r.stats.as_deref().and_then(parse_stats);
        let mods: Value = r.mods.as_deref().and_then(|m| serde_json::from_str(m).ok()).unwrap_or(Value::Array(Vec::new()));
        let stable = stable_judged(&r.key, r.client.as_deref(), &mods);
        let shift = if stable { ln } else { 0. };
        let ceiling = 1. - out.feats[at].unhittable; // stacked notes are sure misses: the fit reads the hittable notes
        let convert = [Some(&chart), r.sha.as_ref()].into_iter().flatten().any(|k| out.converts.contains(k));
        out.rows.push(Evidence {
            y: y_of(acc / ceiling) - STABLE_LN_Y320 * shift,
            y_lazer: y_of(stats.as_ref().map_or(0., acc_lazer) / ceiling) - STABLE_LN_Y * shift,
            keys: out.feats[at].keys,
            t,
            chart,
            sha: modded.or_else(|| r.sha.clone()),
            f: at,
            convert,
            src: r.src.clone(),
            client: r.client.clone(),
            ts: r.played.as_deref().and_then(timestamp),
            b,
            rate,
            key: r.key.clone(),
            rd,
            completed: completed(r.n.unwrap_or(0), notes, ln, !stable),
            ln,
            overall: out.feats[at].overall,
            family,
        });
    }
    // a modded chart (a Random shuffle, Invert) reads as its source: same SV, same plays
    let mut q = db.prepare("SELECT sha, source FROM mod_charts")?;
    let aliases: Vec<(String, String)> = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_>>()?;
    for (sha, source) in aliases {
        if let Some(v) = out.reads.get(&source).cloned() {
            out.reads.insert(sha, v);
        }
    }
    Ok(out)
}

/// A result judged by stable's rules: stable's own scores, and website scores marked Classic (legacy scores carry CL).
fn stable_judged(key: &str, client: Option<&str>, mods: &Value) -> bool {
    let classic = || mods.as_array().is_some_and(|m| m.iter().any(|x| x["acronym"].as_str().is_some_and(|a| a.eq_ignore_ascii_case("CL"))));
    key.starts_with("legacy|") || matches!(client, Some("stable" | "stable-live")) || client == Some("website") && classic()
}

/// lazer judges a hold's head and tail apart; stable merges them into one judgement. Asking stable for both left 348 of
/// a player's 441 plays out of the Stats line, most of their hard ones.
fn completed(judged: i64, notes: f64, ln: f64, lazer: bool) -> bool {
    judged as f64 >= 0.95 * notes * if lazer { 1. + ln } else { 1. }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let at = q / 100. * (sorted.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64)
}

/// Mean log stars of the plays within 70 % of the 90th percentile: where the player plays.
pub fn competence_level(log_ratings: &[f64]) -> f64 {
    let mut sorted = log_ratings.to_vec();
    sorted.sort_by(f64::total_cmp);
    let bar = percentile(&sorted, 90.) + 0.7f64.ln();
    let kept: Vec<f64> = log_ratings.iter().copied().filter(|&x| x >= bar).collect();
    kept.iter().sum::<f64>() / kept.len() as f64
}

/// {keys: competence level (log stars)} from the player's plays of the last year (all plays when fewer than 20), the
/// same zone the population fit centres its gap curves on.
/// A play the client recorded (lazer, stable, live): every attempt is kept; website rows are one best per map.
pub fn recorded(src: &str) -> bool {
    matches!(src, "realm" | "live" | "stable")
}

pub fn play_levels(rows: &[&Evidence], now: f64) -> HashMap<i64, f64> {
    let mut by: HashMap<i64, Vec<&Evidence>> = HashMap::default();
    rows.iter().for_each(|r| by.entry(r.keys).or_default().push(r));
    by.into_iter().map(|(k, rs)| {
        let recent: Vec<&&Evidence> = rs.iter().filter(|r| r.t >= now - 12.).collect();
        let use_: Vec<f64> = if recent.len() >= 20 { recent.iter().map(|r| r.overall.max(0.05).ln()).collect() } else { rs.iter().map(|r| r.overall.max(0.05).ln()).collect() };
        (k, competence_level(&use_))
    }).collect()
}

/// Every chart a keymode converter made (`converts`), by md5 and by sha; none without the table.
pub fn convert_keys(db: &Db) -> HashSet<String> {
    let Ok(mut q) = db.prepare("SELECT sha, md5 FROM converts") else { return HashSet::new() };
    let Ok(rows) = q.query_map([], |r| Ok((r.get::<_, Option<String>>(0)?, r.get::<_, Option<String>>(1)?))) else { return HashSet::new() };
    rows.flatten().flat_map(|(s, m)| [s, m]).flatten().filter(|k| !k.is_empty()).collect()
}

/// Row of the Personal fit: `y` and `base` chosen by the caller.
pub fn personal_row(r: &Evidence, y: f64, base: f64) -> Row {
    Row {
        keys: r.keys, y, base, t: r.t, ts: r.ts.unwrap_or(0.), public: r.src == "public", local: recorded(&r.src), rd: r.rd,
        completed: r.completed, chart: r.chart.clone(), rate: r.rate, rate3: round_digits(r.rate, 3), best: Best::Key(r.key.clone()),
        family: r.family.clone(), f: r.f, convert: r.convert,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stable_play_counts_each_hold_once() {
        assert!(completed(1000, 1000., 0.3, false));
        assert!(!completed(1000, 1000., 0.3, true));
        assert!(completed(1300, 1000., 0.3, true));
        assert!(!completed(900, 1000., 0.3, false));
        let (none, cl) = (serde_json::json!([]), serde_json::json!([{"acronym": "CL"}]));
        assert!(stable_judged("legacy|1", Some("osu-lazer"), &none) && !stable_judged("x", Some("g835lx-lazer"), &none) && stable_judged("st|x", Some("stable"), &none));
        assert!(stable_judged("web|1", Some("website"), &cl) && !stable_judged("web|2", Some("website"), &none));
    }

    #[test]
    fn a_stable_ln_player_is_rated_on_their_ln_plays_in_lazer_units() {
        // A player, 2026-11-04: stable plays on charts over 35 % LN were dropped, so a stable LN player's level never moved. Every
        // stable LN play now counts, converted to lazer units (stable judges each hold once from head + release, harsher).
        use crate::testkit::{engine, osu_ln, played_on, spread, World};
        let ln = |i: usize| osu_ln(7, 150. - 4. * i as f64, i);
        let (stable, lazer) = (played_on("ln-stable", 120, 30., |o, _| spread(o), ln, "stable"), played_on("ln-lazer", 120, 30., |o, _| spread(o), ln, "realm"));
        let level = |w: &World| engine(w).model().level.get(&7).expect("a 7K level from the LN plays").0;
        let gap = level(&lazer) - level(&stable);
        // the same accuracies judged by stable are the better play: STABLE_LN_Y × the LN share (every note a hold; the shown model)
        assert!((0.15..0.25).contains(&gap), "level gap {gap}");
    }

    #[test]
    fn stable_scores_are_the_players_own_plays() {
        // A player, 2026-11-08: stable scores weren't the player's own plays to the warm-up fit and session context, so a stable
        // player never got a warm-up curve and every map paid the generic cold penalty (+0.26 in ln(1 − acc) over their 11
        // tracked finishes; with their own curve +0.03).
        let row = |src: &str| personal_row(&Evidence { y: 0., y_lazer: 0., keys: 7, t: 0., chart: "c".into(), sha: None, f: 0, convert: false, src: src.into(), client: None, ts: Some(1.), b: None,
                                                       rate: 1., key: "k".into(), rd: false, completed: true, ln: 0., overall: 1., family: "c".into() }, 0., 0.).local;
        assert!(row("stable") && row("realm") && row("live") && !row("public"));
    }
}
