//! Dan equivalent of a chart: where it falls among the community dan charts (calib/dans.json). Anchors are the dan charts
//! themselves, rated by this calculator, not another calculator's scale (user 2026-10-01). Only chart content decides the
//! series and the place; titles never enter (user: "no cheating").
//!
//! Series: LN-heavy charts are placed among LN dans, the rest among rice dans; 4K charts with sustained same-column runs
//! are also placed among vibro dans. Every chart shows its rice dan (user 2026-12-23: "make sure the reform dan on 4k shows on
//! every map including vibro maps", in place of the vibro dan alone since 2026-10-01); one mostly made of vibro runs shows no LN
//! dan, its mashed holds read as fast LN. Vibro dans are placed by the chart's vibro rating together with its vibro speed
//! (`value_with`).
use ms_data::codec::from_json;
use ms_calc::val::Val;
use ms_model::predict::{Consts, Feats};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const TABLE: &str = include_str!("../../../calib/dans.json");
const COURSES: &str = include_str!("../../../calib/dan_courses.tsv");
const OFFSETS: &str = include_str!("../../../calib/stats_offsets.tsv");
pub const VIBRO_SHARE: f64 = 0.06; // share of notes in vibro runs: 119/132 vibro dan charts, 4/139 other 4K dan charts (2026-11-13 run rule)
pub const LN_LIFT: f64 = 0.25; // tiers (`ln_shown`): the smallest lift that can move the shown regular dan a notch (labels change every quarter tier off a dan, `named`); user 2026-12-06 chose it over 0.4, the fewest dan charts on the wrong side (series with LN dans: 0.5 18, 0.4 14, 0.3 22, 0.25 26: 19 of 292 REFORM charts show an LN dan too)
const LN_SHARE: f64 = 0.22;   // LN dans' charts hold >= 25% LN notes, rice dans' <= 19% (2026-10-01)

pub fn series(keys: i64, kind: &str) -> Option<&'static str> {
    match (keys, kind) {
        (4, "rice") => Some("4K REFORM"),
        (4, "ln") => Some("4K LN"),
        (6, "rice") => Some("6K Regular"),
        (6, "ln") => Some("6K LN"),
        (7, "rice") => Some("7K Regular"),
        (7, "ln") => Some("7K LN"),
        (10, "rice") => Some("10K Regular"),
        _ => None,
    }
}

pub fn short(series: &str) -> &'static str {
    match series {
        "7K Regular" => "Reg ",
        "7K LN" => "LN ",
        "4K LN" => "LN", // LN1 … LN17 (user 2026-11-16)
        "6K Regular" => "6K ",
        "6K LN" => "6K LN ",
        "10K Regular" => "10K ",
        _ => "",
    }
}

type Tiers = Vec<(String, f64)>;

struct Data {
    series: HashMap<String, Tiers>,
    lines: HashMap<String, Lines>, // each tier's songs: what a chart's own tiers are read from (`mix_tiers`)
    sigma: f64,                    // `mix_tiers`' width, searched by `calib dan_table`
    weights: VibroWeights,
    courses: HashMap<String, (String, String)>, // a tier's newest dan course, file SHA-256 → (series, tier)
    length: Length,
    course_files: HashSet<String>, // every dan course file, old sets too (SHA-256): the ones `length_factor` reads
}

/// The dan reading's length discount (`length_factor`): (song length s, slope at 4K, slope per key), from `calib dan_table`.
pub type Length = (f64, f64, f64);

/// What a dan course's rating is multiplied by before its dan is read: a full course rates above its own songs (longer, so
/// more stamina), and a course is the dan of its songs (user 2026-12-06: "a map longer like that ends up at the same dan as
/// its component songs"). Dan course files only (`is_course`): a long single song is read against the dans' single songs,
/// its length is real difficulty over theirs (user 2026-12-06: "the non-course long songs need to compare with the dan's
/// individual song, not with its course"). exp(−slope(keys) × ln(secs / song length)) past the dan songs' median length;
/// slope fitted on the courses against their own songs (`calib dan_table`).
pub fn length_factor_with(l: Length, keys: i64, secs: f64) -> f64 {
    let over = (secs / l.0).ln().max(0.);
    if over.is_finite() { (-(l.1 + l.2 * (keys as f64 - 4.)).max(0.) * over).exp() } else { 1. }
}

pub fn length_factor(keys: i64, secs: f64) -> f64 {
    length_factor_with(data().length, keys, secs)
}

fn data() -> &'static Data {
    static D: OnceLock<Data> = OnceLock::new();
    D.get_or_init(|| {
        let v: Value = serde_json::from_str(TABLE).unwrap_or(Value::Null);
        // Another calculator's ratings would misplace every chart.
        let v = if v["calc"] == crate::engine::CALC_ID { v } else { Value::Null };
        let series = v["series"].as_object().map_or_else(HashMap::new, |o| o.iter().map(|(k, tiers)| {
            (k.clone(), tiers.as_array().map_or_else(Vec::new, |t| t.iter().filter_map(|x| Some((x["tier"].as_str()?.to_string(), x["value"].as_f64()?))).collect()))
        }).collect());
        let lines = v["lines"].as_object().map_or_else(HashMap::new, |o| o.iter().map(|(k, tiers)| {
            let songs = |x: &Value| x.as_array().map_or_else(Vec::new, |l| l.iter().filter_map(|s| Some((s[0].as_f64()?, s[1].as_array()?.iter().map(|m| m.as_f64().unwrap_or(0.)).collect()))).collect());
            (k.clone(), tiers.as_array().map_or_else(Vec::new, |t| t.iter().filter_map(|x| Some((x["tier"].as_str()?.to_string(), songs(&x["songs"])))).collect()))
        }).collect());
        Data { series, lines, sigma: v["sigma"].as_f64().unwrap_or(f64::INFINITY), weights: std::array::from_fn(|i| v["vibro_weights"][i].as_f64().unwrap_or(0.)),
               length: (v["length"]["secs"].as_f64().unwrap_or(f64::INFINITY), v["length"]["slope"][0].as_f64().unwrap_or(0.), v["length"]["slope"][1].as_f64().unwrap_or(0.)),
               course_files: v["course_files"].as_array().map_or_else(HashSet::new, |a| a.iter().filter_map(|x| Some(x.as_str()?.to_string())).collect()),
               courses: v["courses"].as_object().map_or_else(HashMap::new, |o| o.iter().filter_map(|(sha, c)| Some((sha.clone(), (c["series"].as_str()?.to_string(), c["tier"].as_str()?.to_string())))).collect()) }
    })
}

/// (accuracy that clears the tier's dan, in stable's units?) from the `pass` column of calib/dan_courses.tsv: "96" stable
/// accuracy, "97v2" ScoreV2 (counts MAX above 300 like lazer). Each course's
/// own rule (checked 2026-11-11): Jinjin 7K regular 96 %, LN 95 % (forum t/304618); REFORM 96 % ("like other official
/// Reform Dan courses", set 1156299); CT's 10K 96 % normal clear (set 2084293); 4K LN v2 97 % ScoreV2 (set 891143). AXian's
/// 6K sets (2526107/128/129/142, 2531711, 2532062/64/67) name none: 96 % as the other regular dans. Staravia's Vibro
/// courses (563163/564238) ask only for a pass at HP 8.4–9.2 ("getting bad accuracy will not be very fatal"); the other
/// Vibro Dan Courses (973783/973787) state Beginner Clear 93 %, Expert 96 %: 93 %.
pub fn pass(series: &str, tier: &str) -> Option<(f64, bool)> {
    let row = COURSES.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).find(|f| f.len() > 8 && f[0] == series && f[2] == tier)?;
    let (number, v2) = row[8].strip_suffix("v2").map_or((row[8], false), |n| (n, true));
    Some((number.parse::<f64>().ok()? / 100., !v2))
}

pub fn tiers(series: &str) -> Option<&'static Tiers> {
    data().series.get(series)
}

/// {tier: [(features at 1.0×, the skills it demands)]} of the series' dan songs (a course without songs of its own split at
/// its song boundaries), in tier order of the table.
/// Per tier: each song and its standing in every skill (`skills::standing`, 0–1 of its strongest).
pub fn songs(series: &str, c: &Consts) -> HashMap<String, Vec<(Feats, Vec<(&'static str, f64)>)>> {
    // Read for Stats only: held for the app's life the parsed songs were 12 MB.
    let table: Value = serde_json::from_str(TABLE).unwrap_or(Value::Null);
    table["songs"][series].as_object().map_or_else(HashMap::new, |o| o.iter().map(|(tier, list)| {
        let feats = list.as_array().map_or_else(Vec::new, |l| l.iter().filter_map(|f| match from_json(f) {
            Val::Dict(d) => Some((Feats::of(&d, c).ok()?, ms_model::skills::standing(&d).into_iter().map(|v| (v.0, v.2)).collect())),
            _ => None,
        }).collect());
        (tier.clone(), feats)
    }).collect())
}

/// Rating at continuous tier index p (position's inverse), linear between and beyond the anchors.
pub fn rating_at(series: &str, p: f64) -> Option<f64> {
    let t = tiers(series).filter(|t| !t.is_empty())?;
    if t.len() == 1 {
        return Some(t[0].1.exp());
    }
    let j = (p.floor().max(0.) as usize).min(t.len() - 2);
    Some((t[j].1 + (p - j as f64) * (t[j + 1].1 - t[j].1)).exp())
}

pub use ms_calc::structure::{vibro_only, vibro_runs, Vibro};

/// Whether the file is a dan course (any set, old ones too): its dan is read with `length_factor`.
pub fn is_course(sha: &str) -> bool {
    data().course_files.contains(sha)
}

/// (series, tier) of a tier's newest dan course, by its file (calib/dans.json `courses`): `label` shows that tier on that series
/// whatever its rating, the chart's other dans read normally, older sets aren't pinned (user 2026-12-06: "the dan courses
/// were supposed to be pinned only on their specific lane the rest is calculated normally").
pub fn course(sha: &str) -> Option<(&'static str, &'static str)> {
    data().courses.get(sha).map(|(s, t)| (s.as_str(), t.as_str()))
}

fn value(series: &str, rating: f64, vibro: Option<&Vibro>) -> f64 {
    value_with(data().weights, series, rating, vibro)
}

/// The vibro dans' weights (`calib dan_table`, fitted on the courses): [difficulty, speed, at, slope, low, high].
pub type VibroWeights = [f64; 6];

/// The quantity a series' anchors are in: log stars. For vibro dans: difficulty × log vibro rating + speed × how much
/// faster the runs are than the courses' at that rating (log speed − at − slope × log rating), counted only as far as the
/// courses themselves differ (low…high). User 2026-11-22: "should take into account both difficulty and bpm not just bpm":
/// by log speed + log stars a 5★ chart with half-second LN rolls at 20.8 hits/s per column read "Vibro W+++++" (the courses
/// span 11.4–13.3; speed held 7 of their 12 tiers, so every hit/s past them added a tier). 12 courses left out one at a
/// time: 1.19 tiers off (rating alone 1.55, the old rule 1.13); that chart reads about Vibro 1.
pub fn value_with(weights: VibroWeights, series: &str, rating: f64, vibro: Option<&Vibro>) -> f64 {
    if series == "4K Vibro" {
        let [difficulty, speed, at, slope, low, high] = weights;
        let (r, s) = vibro.map_or((0., 0.), |v| (v.rating.max(1e-3).ln(), v.speed.max(1.).ln()));
        return difficulty * r + speed * (s - at - slope * r).clamp(low.min(high), high);
    }
    rating.max(1e-3).ln()
}

/// Continuous tier index (0 = first anchor) of value v, linear between and beyond the anchors.
pub fn position(t: &[(String, f64)], v: f64) -> f64 {
    if t.len() == 1 {
        return 0.;
    }
    let j = if v <= t[0].1 { 0 } else if v >= t[t.len() - 1].1 { t.len() - 2 } else { (0..t.len() - 1).find(|&i| t[i].1 <= v && v <= t[i + 1].1).unwrap_or(0) };
    let (lo, hi) = (t[j].1, t[j + 1].1);
    if hi - lo < 1e-9 { j as f64 + 0.5 } else { j as f64 + (v - lo) / (hi - lo) }
}

/// Nearest dan, with −/+ when the chart sits more than a quarter of the way to the next one.
pub fn place(series: &str, rating: f64, vibro: Option<&Vibro>) -> Option<String> {
    named(series, position(tiers(series).filter(|t| !t.is_empty())?, value(series, rating, vibro)))
}

/// A tier's songs: (log rating, skill `mix`).
pub type Lines = Vec<(String, Vec<(f64, Mix)>)>;
/// Each `mix_skills` skill's rating over the strongest one's (0–1).
pub type Mix = Vec<f64>;

/// The skills a chart's mix is read over: the base skills and the technical modifier (every keymode's). Not stamina: it grows
/// with length, so a full course's mix leaned on its tier's stamina songs and read a tier off its own songs (2026-12-06).
pub fn mix_skills() -> impl Iterator<Item = ms_calc::skills::Sk> {
    use ms_calc::{skills::Sk, taxonomy};
    taxonomy::TABLE.iter().filter(|r| r.role == taxonomy::Role::Base || r.sk == Sk::technical).map(|r| r.sk)
}

/// A chart's skill mix from its scores (`mix_skills`).
pub fn mix(score: impl Fn(&str) -> f64) -> Mix {
    let raw: Vec<f64> = mix_skills().map(|s| score(s.name()).max(0.)).collect();
    let top = raw.iter().copied().fold(0., f64::max);
    raw.iter().map(|r| if top > 0. { r / top } else { 0. }).collect()
}

/// Squared distance of two mixes; on the regular dans without the LN skills (they read the chart with holds as taps).
pub fn distance2(a: &[f64], b: &[f64], rice: bool) -> f64 {
    mix_skills().zip(a.iter().zip(b)).filter(|(s, _)| !(rice && ms_calc::taxonomy::of(*s).family == "ln")).map(|(_, (x, y))| (x - y).powi(2)).sum()
}

/// Median of (value, weight) pairs; at equal weights the plain median (an even count averages the middle two).
pub fn weighted_median(v: &mut [(f64, f64)]) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = v.iter().map(|x| x.1).sum();
    let mut cum = 0.;
    for i in 0..v.len() {
        cum += v[i].1;
        if (cum - total / 2.).abs() <= 1e-9 * total && i + 1 < v.len() {
            return (v[i].0 + v[i + 1].0) / 2.;
        }
        if cum > total / 2. {
            return v[i].0;
        }
    }
    v.last().map_or(0., |x| x.0)
}

/// [(tier, value)] in tier order, adjacent violators pooled; tied tiers share the gap up to the next block so each stays reachable.
pub fn ladder(series: &[(String, f64)]) -> Tiers {
    let mut blocks: Vec<(f64, usize, Vec<String>)> = Vec::new();
    for (tier, v) in series {
        blocks.push((*v, 1, vec![tier.clone()]));
        while blocks.len() > 1 && blocks[blocks.len() - 2].0 >= blocks[blocks.len() - 1].0 {
            let (v2, n2, t2) = blocks.pop().expect("two blocks");
            let (v1, n1, mut t1) = blocks.pop().expect("two blocks");
            t1.extend(t2);
            blocks.push(((v1 * n1 as f64 + v2 * n2 as f64) / (n1 + n2) as f64, n1 + n2, t1));
        }
    }
    let mut out = Vec::new();
    for (j, (value, n, names)) in blocks.iter().enumerate() {
        let step = blocks.get(j + 1).map_or(0., |b| (b.0 - value) / *n as f64);
        out.extend(names.iter().enumerate().map(|(i, name)| (name.clone(), value + i as f64 * step)));
    }
    out
}

/// The series' tiers as a chart of skill mix `m` reads them: each tier's line is the median of its songs' log ratings, each
/// song weighted exp(−d²/2σ²) by how far its mix is from the chart's, then `ladder`. User 2026-12-06: dan makers balance a
/// tier skill by skill, so a chart is measured against the songs that demand what it demands (Theta's jack song read Eta+
/// and Stellium's stream song Stellium++ against the plain medians; a 4-song tier spans more than a tier step).
pub fn mix_tiers(lines: &Lines, m: &[f64], sigma: f64, rice: bool) -> Tiers {
    let tiers: Vec<(String, f64)> = lines.iter().filter(|(_, songs)| !songs.is_empty()).map(|(tier, songs)| {
        let mut w: Vec<(f64, f64)> = songs.iter().map(|(v, sm)| (*v, if sigma.is_finite() { (-distance2(m, sm, rice) / (2. * sigma * sigma)).exp() } else { 1. })).collect();
        // all weights underflowing (a chart unlike every song of the tier): the plain median
        if w.iter().map(|x| x.1).sum::<f64>() < 1e-12 {
            w.iter_mut().for_each(|x| x.1 = 1.);
        }
        (tier.clone(), weighted_median(&mut w))
    }).collect();
    ladder(&tiers)
}

/// The tiers a chart reads on: its own (`mix_tiers`) with a mix on a series that has song lines, else the series' plain ones.
fn tiers_for(series: &str, m: Option<&[f64]>) -> Option<Tiers> {
    let d = data();
    let own = m.zip(d.lines.get(series)).filter(|(_, l)| !l.is_empty()).map(|(m, l)| mix_tiers(l, m, d.sigma, series_kind(series) == "rice"));
    own.or_else(|| tiers(series).cloned()).filter(|t| !t.is_empty())
}

fn series_kind(series: &str) -> &'static str {
    if [4, 6, 7, 10].iter().any(|&k| self::series(k, "ln") == Some(series)) { "ln" } else { "rice" }
}

/// The dan at fractional tier p of the series.
pub fn named(series: &str, p: f64) -> Option<String> {
    let t = tiers(series).filter(|t| !t.is_empty())?;
    let prefix = short(series);
    if p < -0.5 {
        return Some(format!("below {prefix}{}", t[0].0));
    }
    let top = t.len() as f64 - 1.;
    if p > top + 0.25 {
        // past the top dan (user 2026-11-18: a 7K map far above Stellium read only "Stellium+"): the first "+" adds ⅓ of a
        // tier step (position extends the last step), the second ⅔ (one step), each further "+" one more step
        let off = p - top;
        let plus = if off <= 2. / 3. { 1 } else { 1 + off.round() as usize };
        return Some(format!("{prefix}{}{}", t[t.len() - 1].0, "+".repeat(plus)));
    }
    let j = (p.round_ties_even().max(0.) as usize).min(t.len() - 1);
    let off = p - j as f64;
    Some(format!("{prefix}{}{}", t[j].0, if off > 0.25 { "+" } else if off < -0.25 { "−" } else { "" }))
}

pub fn kind(ln_share: f64) -> &'static str {
    if ln_share >= LN_SHARE { "ln" } else { "rice" }
}

/// The rating a chart reads its regular dan with: its press rating (holds as taps, `press_kept` of the physical hold load)
/// counted at the pass mark its holds are judged by (user 2026-12-06: "we do need to count the pass mark … so that dans are
/// balanced correctly"). A chart's holds belong to the LN dans in proportion to its LN share h: it clears at
/// (1 − h) × the regular dans' mark + h × the LN dans' (log miss), in stable's units where that mark is stable (stable judges
/// holds harder: misses × e^(STABLE_LN_Y × h); stable misses × STABLE_RATIO against lazer's), against a chart of the regular
/// dans without holds. The log-miss gap Δ moves the rating by −Δ / the score link's slope there (`LINK_SLOPE`). 7K (LN 95 %
/// stable vs 96 %): an 87 % LN chart reads 0.9 % lower; 4K (LN 97 % ScoreV2 vs REFORM 96 % stable) a 50 % LN chart ~10 % higher.
pub fn regular(keys: i64, press: f64, ln_share: f64) -> f64 {
    let (Some(rice), Some(ln)) = (series(keys, "rice").and_then(|s| first_pass(s)), series(keys, "ln").and_then(|s| first_pass(s))) else { return press };
    let h = ln_share.clamp(0., 1.);
    let unit = |(mark, stable): (f64, bool)| (1. - mark).ln() - if stable { STABLE_RATIO.ln() } else { 0. }; // the mark's lazer log miss
    let stable = (1. - h) * f64::from(u8::from(rice.1)) + h * f64::from(u8::from(ln.1));
    let gap = h * (unit(ln) - unit(rice)) - crate::evidence::STABLE_LN_Y * h * stable;
    let slope = LINK_SLOPE.0 + LINK_SLOPE.1 * (keys as f64 - 4.);
    press * (-gap / slope).exp()
}

/// The score link's d ln(1 − acc) / d ln rating at the top regular tiers (`calib hold_share --slope`, 2026-12-06: 4K 2.83, 7K
/// 3.70 at rating 21), a + b × (keys − 4).
const LINK_SLOPE: (f64, f64) = (2.83, 0.29);
/// A stable miss against lazer's at a dan mark when the player's own isn't known (Stats' default).
const STABLE_RATIO: f64 = 0.88;

/// The series' pass mark (its first tier's).
fn first_pass(series: &str) -> Option<(f64, bool)> {
    let tier = COURSES.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).find(|f| f.len() > 8 && f[0] == series)?.get(2).copied()?;
    pass(series, tier)
}

/// Whether a chart reads on the LN dans: its holds lift it at least LN_LIFT of a tier on the regular dans (its rating against
/// its rating with holds as taps, `press`). User 2026-12-06: Aegleseeker [Revelation] (25 % LN, a stream skill first) showed
/// only "Reg 10th" while its holds make it much harder; the share and leading-skill rule (30 %, user 2026-11-22) missed it.
/// The card's O2Jam level follows the same rule (user 2026-12-06): O2Jam's charts are LN charts, a rice chart's level had
/// nothing to read off.
pub fn ln_shown(keys: i64, rating: f64, press: f64) -> bool {
    series(keys, "rice").and_then(tiers).is_some_and(|t| ln_lift(t, rating, press) >= LN_LIFT)
}

/// Tiers the holds lift a chart on the regular tiers `t`.
pub fn ln_lift(t: &[(String, f64)], rating: f64, press: f64) -> f64 {
    if t.len() > 1 { position(t, rating.max(1e-3).ln()) - position(t, press.max(1e-3).ln()) } else { 0. }
}

/// `press`: the rating with holds as taps (compute's `press_overall`); the regular dans read it at the chart's pass mark
/// (`regular`, `ln_share` = its LN share of notes).
/// `mix`: the chart's skill mix (`mix`), its own tiers (`mix_tiers`). `course`: the chart is a dan course (`course`): its
/// series shows its tier, always, and the other series read normally.
/// `course_secs`: the chart's length in seconds at its rate when the file is a dan course (`is_course`), else None.
pub fn label(keys: i64, rating: f64, press: f64, ln_share: f64, course_secs: Option<f64>, mix: Option<&[f64]>, vibro: Option<&Vibro>, course: Option<(&str, &str)>) -> Option<String> {
    let long = course_secs.map_or(1., |s| length_factor(keys, s));
    // Vibro last: the rice/LN dan is the main reading (user 2026-10-01).
    let vibro = vibro.filter(|_| keys == 4);
    // Every chart reads on the regular dans first; an LN chart on the LN dans too (user 2026-11-15: a 71 % LN chart
    // showed only "LN Yokaze−", "regular first everywhere"; 2026-10-01: a 29 % LN rice chart only "LN Gamma").
    let mashed = vibro.is_some_and(vibro_only);
    let lanes = [
        (series(keys, "rice"), long * regular(keys, press, ln_share), None, true),
        (series(keys, "ln"), long * rating, None, !mashed && ln_shown(keys, rating, press)),
        // a chart mostly vibro reads on the Vibro dans whatever its run share (a 0.92× vibro marathon with
        // runs under VIBRO_SHARE showed no dan at all, 2026-12-06)
        (vibro.map(|_| "4K Vibro"), rating, vibro, mashed || vibro.is_some_and(|v| v.share >= VIBRO_SHARE)),
    ];
    let parts: Vec<String> = lanes.into_iter().filter_map(|(s, r, v, shown)| {
        let s = s?;
        match course.filter(|c| c.0 == s) {
            Some((_, tier)) => Some(format!("{}{tier}", short(s))),
            None if !shown => None,
            None if s == "4K Vibro" => place(s, r, v),
            None => named(s, position(&tiers_for(s, mix)?, value(s, r, None))),
        }
    }).collect();
    if parts.is_empty() { None } else { Some(parts.join(" · ")) }
}

/// The dan series kind a Stats skill is placed on: LN skills on the LN dans.
pub fn ability_kind(skill: &str) -> &'static str {
    ms_calc::taxonomy::family_label(skill.split('/').next().unwrap_or("")).map_or("rice", |f| f.1)
}

/// The dan a Stats value reads as: values come from the player's predicted accuracy on that skill's dan songs
/// (stats::dan_value), so the rating places directly. None for vibro (its dan is stats::Group::dan) and keymodes without dans.
pub fn ability(keys: i64, value: f64, skill: &str) -> Option<String> {
    let (series, p) = ability_position(keys, value, skill)?;
    named(series, p)
}

/// The series and fractional tier a Stats value reads at (`ability`).
pub fn ability_position(keys: i64, v: f64, skill: &str) -> Option<(&'static str, f64)> {
    if skill.ends_with("vibro") {
        return None;
    }
    let series = series(keys, ability_kind(skill))?;
    Some((series, position(tiers(series).filter(|t| !t.is_empty())?, value(series, v, None)) + stats_offset(series)))
}

/// Tiers added to every Stats reading on `series`: the readings are calibrated to the players' known dans
/// (calib/player_reference.tsv) with each calculator, as the stars are anchored to osu! (user 2026-11-18: a reading that
/// moved with a calc was counted against the calc). Fitted by `calib levels --fit-offsets` (calib/stats_offsets.tsv).
pub fn stats_offset(series: &str) -> f64 {
    static O: OnceLock<HashMap<String, f64>> = OnceLock::new();
    O.get_or_init(|| offsets(OFFSETS, None)).get(series).copied().unwrap_or(0.)
}

/// Each series' offset from `player\tseries\toffset\tn` rows: the players' means weighted by their reference counts,
/// leaving `without` out.
pub fn offsets(text: &str, without: Option<&str>) -> HashMap<String, f64> {
    let mut sums: HashMap<String, (f64, f64)> = HashMap::new();
    for f in text.lines().skip(1).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|f| f.len() == 4 && Some(f[0]) != without) {
        if let (Ok(o), Ok(n)) = (f[2].parse::<f64>(), f[3].parse::<f64>()) {
            let e = sums.entry(f[1].to_string()).or_default();
            *e = (e.0 + o * n, e.1 + n);
        }
    }
    sums.into_iter().filter(|(_, (_, n))| *n > 0.).map(|(k, (s, n))| (k, s / n)).collect()
}

/// Fractional tier of a dan as `named` writes it ("Gamma", "10th+", "Azimuth−"; series prefix optional; "++"/"−−" half a tier).
pub fn label_position(series: &str, label: &str) -> Option<f64> {
    let t = tiers(series)?;
    let name = label.strip_prefix(short(series)).unwrap_or(label);
    let base = name.trim_end_matches(['+', '−', '-']);
    let i = t.iter().position(|x| x.0 == base)?;
    let suffix = &name[base.len()..];
    let off = match suffix { "" => 0., "+" => 1. / 3., _ if i + 1 == t.len() && suffix.len() >= 2 && suffix.bytes().all(|c| c == b'+') => suffix.len() as f64 - 1., "++" => 0.5, "−" | "-" => -1. / 3., _ => -0.5 };
    Some(i as f64 + off)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_offsets_average_the_players_by_their_reference_counts() {
        let o = offsets("player\tseries\toffset\tn\nown\t7K LN\t0.2\t2\ntester\t7K LN\t-0.1\t1\nown\t4K REFORM\t0.17\t1\n", None);
        assert!((o["7K LN"] - 0.1).abs() < 1e-12 && (o["4K REFORM"] - 0.17).abs() < 1e-12 && !o.contains_key("7K Regular"));
        assert_eq!(offsets("player\tseries\toffset\tn\nown\t7K LN\t0.2\t2\n", Some("own")).get("7K LN"), None);
    }

    #[test]
    fn a_dan_label_reads_back_at_its_tier() {
        for p in [3., 4. + 1. / 3., 5. - 1. / 3.] {
            let label = named("7K Regular", p).unwrap();
            assert!((label_position("7K Regular", &label).unwrap() - p).abs() < 1e-9, "{label}");
        }
        assert_eq!(label_position("7K Regular", "Gamma++"), label_position("7K Regular", "Reg Gamma").map(|p| p + 0.5));
        // past the top dan: "+" ⅓, "++" one tier step, then one more step per "+"
        let top = tiers("7K Regular").unwrap().len() as f64 - 1.;
        for (p, plus) in [(0.4, "+"), (0.7, "++"), (1.3, "++"), (1.6, "+++"), (2.6, "++++")] {
            assert_eq!(named("7K Regular", top + p).unwrap(), format!("Reg Stellium{plus}"));
        }
        assert_eq!(label_position("7K Regular", "Stellium++"), Some(top + 1.));
        assert_eq!(label_position("7K Regular", "Stellium++++"), Some(top + 3.));
    }

    #[test]
    fn every_chart_reads_a_regular_dan_and_charts_its_holds_lift_an_ln_dan_too() {
        // user 2026-12-06: Aegleseeker [Revelation], 25 % LN under a stream skill, much harder for its holds, showed "Reg 10th" alone
        let kinds = |rating: f64, press: f64| label(7, rating, press, 0., None, None, None, None).unwrap_or_default().split(" · ").map(|p| p.starts_with("LN ")).collect::<Vec<_>>();
        let t = tiers("7K Regular").unwrap();
        let at = |p: f64| rating_at("7K Regular", p).unwrap();
        let p10 = t.iter().position(|x| x.0 == "10th").unwrap() as f64;
        assert_eq!(kinds(at(p10), at(p10)), [false], "a rice chart: the regular dan only");
        assert_eq!(kinds(at(p10 + LN_LIFT - 0.1), at(p10)), [false], "holds lift it under LN_LIFT: still the regular dan only");
        assert_eq!(kinds(at(p10 + LN_LIFT + 0.1), at(p10)), [false, true], "holds lift it past LN_LIFT: regular first, then LN");
        assert!(ln_shown(7, at(p10 + LN_LIFT + 0.1), at(p10)) && !ln_shown(7, at(p10 + LN_LIFT - 0.1), at(p10)));
    }

    #[test]
    fn the_regular_reading_counts_the_pass_mark_its_holds_are_judged_by() {
        // no holds: the press rating; 7K LN (95 % stable) a little lower; 4K LN (97 % ScoreV2) higher than REFORM's 96 % stable
        assert_eq!(regular(7, 20., 0.), 20.);
        let seven = regular(7, 20., 0.87) / 20.;
        assert!(seven < 1. && seven > 0.98, "{seven}");
        assert!(regular(4, 20., 0.5) > 20. * 1.05, "{}", regular(4, 20., 0.5));
        assert_eq!(regular(5, 20., 0.5), 20., "no dans: unchanged");
    }

    #[test]
    fn a_chart_reads_against_the_songs_whose_skills_it_shares() {
        // two tiers, each a jack song (easier) and a stream song: a jack chart reads on the jack songs, a stream chart on the stream ones
        let n = mix_skills().count();
        let one = |name: &str| (0..n).map(|i| if mix_skills().nth(i).unwrap().name() == name { 1. } else { 0. }).collect::<Mix>();
        let (jack, stream) = (one("jack"), one("stream"));
        let lines: Lines = vec![("A".into(), vec![(1.0, jack.clone()), (1.4, stream.clone())]), ("B".into(), vec![(1.2, jack.clone()), (1.6, stream.clone())])];
        let jt = mix_tiers(&lines, &jack, 0.3, true);
        assert!((position(&jt, 1.2) - 1.).abs() < 1e-9, "{jt:?}");
        let st = mix_tiers(&lines, &stream, 0.3, true);
        assert!((position(&st, 1.4) - 0.).abs() < 1e-9, "{st:?}");
        let plain = mix_tiers(&lines, &jack, f64::INFINITY, true);
        assert!((plain[0].1 - 1.2).abs() < 1e-9 && (plain[1].1 - 1.4).abs() < 1e-9, "infinite width: the plain medians {plain:?}");
    }

    #[test]
    fn every_dan_tier_has_its_courses_pass_mark() {
        assert_eq!(pass("7K LN", "1st"), Some((0.95, true)));
        assert_eq!(pass("4K LN", "1"), Some((0.97, false))); // ScoreV2
        assert_eq!(pass("4K LN", "17"), Some((0.97, false)), "Yeehee");
        assert_eq!(pass("4K REFORM", "Theta"), Some((0.96, true)));
        assert_eq!(pass("4K Vibro", "Vibro W"), Some((0.93, true)));
        for (series, tiers) in &data().series {
            for (tier, _) in tiers {
                assert!(pass(series, tier).is_some(), "{series} {tier}");
            }
        }
    }

    #[test]
    fn ladder_reads_its_own_anchors() {
        let t = tiers("7K Regular").expect("7K dans");
        assert_eq!(place("7K Regular", t[3].1.exp(), None), Some(format!("Reg {}", t[3].0)));
        assert!((rating_at("7K Regular", 3.).unwrap() - t[3].1.exp()).abs() < 1e-9);
    }

    #[test]
    fn a_long_vibro_run_counts_and_a_short_one_does_not() {
        let k = ms_calc::params::Knobs::default();
        let run = |n: usize| ms_calc::chart::Chart { keys: 4, t: (0..n).map(|i| i as f64 * 50.).collect(), end: (0..n).map(|i| i as f64 * 50.).collect(), col: vec![0; n], ..Default::default() };
        assert_eq!(vibro_runs(&run(10), 1., &k).share, 1.);
        assert_eq!(vibro_runs(&run(6), 1., &k).share, 0.);
    }
}

#[cfg(test)]
mod shipped_tests {
    use super::*;

    /// User 2026-11-22: Satori De Pon! [Star Burst 2!] (5.02★, vibro rating 5.6; 9 % of its notes in half-second LN rolls
    /// at 20.8 hits/s per column) read "Vibro W+++++" by its speed.
    #[test]
    fn a_fast_burst_on_an_easy_chart_reads_a_low_vibro_dan() {
        let at = |speed: f64, rating: f64| position(tiers("4K Vibro").unwrap(), value("4K Vibro", 0., Some(&Vibro { share: 0.1, speed, rest: 10., rating })));
        assert!(at(20.83, 5.63) < 1.5, "the burst chart reads {}", at(20.83, 5.63));
        // the dans' own speeds still count: the W course (13.3 hits/s; its song "w - DEATH! DEATH! DEATH!" rates 21.6 under
        // 1697b93698dc, was 18.5) reads the top, and never higher at the Vibro 1 speed. How much lower is the fitted speed
        // weight's (`calib dan_table`, never negative): .5 tier under 722a, ~0 since plan 2026-12-08's soft vibro membership put
        // the speed into the vibro rating
        assert!(at(13.3, 21.6) > 10. && at(11.5, 21.6) <= at(13.3, 21.6), "{} {}", at(13.3, 21.6), at(11.5, 21.6));
    }

    #[test]
    fn a_mostly_vibro_chart_shows_its_reform_dan_before_its_vibro_dan() {
        let v = Vibro { share: 0.04, speed: 12., rest: 8., rating: 5. };
        assert!(vibro_only(&v) && v.share < VIBRO_SHARE);
        let l = label(4, 5., 5., 0., None, None, Some(&v), None).unwrap();
        assert!(l.starts_with(&place("4K REFORM", 5., None).unwrap()) && l.contains("Vibro"), "{l}");
        // a vibro dan course: its own tier, and the REFORM dan too
        let l = label(4, 5., 5., 0.5, None, None, Some(&v), Some(("4K Vibro", "Vibro 6"))).unwrap();
        assert!(l.starts_with(&place("4K REFORM", regular(4, 5., 0.5), None).unwrap()) && l.ends_with(" · Vibro 6"), "{l}");
    }

    #[test]
    fn a_tiers_newest_dan_course_pins_only_its_own_series() {
        // user 2026-12-06: "LN zenith (the updated course) is pinned to LN zenith and its regular is calculated normally. and
        // the old courses dont get pinned on anything"
        let new = super::course("36cf8d4a5160258f00363b19debac9b1ce57052bcbc35d0e8f96aa50e51f4ad4"); // LN Dan Phase III [Zenith Dan]
        assert_eq!(new, Some(("7K LN", "Zenith")));
        assert_eq!(super::course("24f654824e26d562b23b1415f4da87f0fc33c1e76eed53d96659d249ac0a681a"), None, "Extra Level (LN) [Zenith Dan (Marathon)]");
        let shown = label(7, 3.0, 3.0, 0., None, None, None, new).unwrap();
        assert_eq!(shown, format!("{} · LN Zenith", place("7K Regular", 3.0, None).unwrap()));
        let rows: Vec<Vec<&str>> = super::COURSES.lines().skip(1).map(|l| l.split('\t').collect()).filter(|f: &Vec<&str>| f.len() > 7 && f[7] == "course").collect();
        let pinned = rows.iter().filter(|f| super::course(f[4]) == Some((f[0], f[2]))).count();
        assert!(pinned > 100 && pinned < rows.len(), "{pinned} of {}", rows.len());
    }

    #[test]
    fn shipped_dan_table_is_stamped_for_this_calculator() {
        // A calculator change without a new table hides every dan reading.
        assert!(tiers("7K Regular").is_some_and(|t| !t.is_empty()));
    }
}
