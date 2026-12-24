//! osu! folder cleanup (user 2026-11-21): whole beatmap sets with nothing usable go, to free their audio and images. A set
//! qualifies only when it is unranked or unsubmitted, never played and in no collection, and every difficulty is unusable:
//! too easy to be offered even at the fastest rate, broken, of a keymode the app can't offer, or (when asked) another
//! ruleset. Each deleted set is kept as an .osz (lazer: with a copy of client.realm) for a set number of days.
//! lazer: the sets are marked DeletePending (`realm::mark_sets_deleted`) and lazer removes them and their files on its next
//! start; osu! must be closed. lazer only (user 2026-11-26: the stable paths were never tried on a real stable install).
use crate::catalog::SUPPORTED_KEYS;
use ms_data::store::{kv_get, kv_set, Db};
use ms_data::{paths, realm};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Why one difficulty counts as unusable; `Unknown` keeps its set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    Easy(f64), // its 1× rating × the fastest rate, as a share of the player's level on its keymode
    Broken,    // unreadable, under MIN_NOTES notes, or its audio missing
    Keys,      // a keymode the app can't offer
    Other(u8), // another ruleset's difficulty: 0 osu!, 1 taiko, 2 catch
    Unknown,   // not rated yet
}

const MIN_NOTES: usize = 50;

/// The thresholds of the cleanup panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    pub easy: f64,    // too easy below this share of the level (at the fastest rate)
    pub broken: bool,
    pub keys: bool,
    pub other: bool,
    pub rulesets: [bool; 3], // with `other`: which rulesets' difficulties go (osu!, taiko, catch)
    pub statuses: [bool; 3], // with `other`: a set without mania difficulties goes when ranked, loved, unranked (user 2026-11-26)
    pub ranked_rates: bool,  // rate copies in ranked and loved sets go too (user 2026-11-27: off by default)
}

impl Default for Rules {
    /// 0.55: the share of the level under which nothing is ever offered (`builder::reach`).
    fn default() -> Rules {
        Rules { easy: 0.55, broken: true, keys: true, other: false, rulesets: [true; 3], statuses: [true; 3], ranked_rates: false }
    }
}

impl Rules {
    fn takes(&self, why: Why) -> bool {
        match why {
            Why::Easy(share) => share < self.easy,
            Why::Broken => self.broken,
            Why::Keys => self.keys,
            Why::Other(r) => self.other && self.rulesets[r as usize],
            Why::Unknown => false,
        }
    }
}

/// A set's online status as the cleanup groups it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Ranked, // ranked, approved or qualified
    Loved,
    Unranked, // pending, WIP, graveyard or never submitted
}

pub struct SetRow {
    pub title: String,
    pub status: Status,
    pub mania: bool, // it holds a mania difficulty: then only an unranked set goes
    pub diffs: Vec<(String, Why)>,
    pub files: Vec<(String, String)>, // (name in the set, content hash)
    pub hashes: Vec<String>,          // lazer: its difficulties' hashes (`mark_sets_deleted`)
}

#[derive(Default)]
pub struct Scan {
    pub client: String,
    pub sets: Vec<SetRow>,
    pub kept: usize,                         // sets ranked, loved, played or collected
    pub uses: HashMap<String, (u32, u64)>,   // file key → (sets using it, bytes)
    pub root: PathBuf,
    pub levels: Vec<(i64, f64)>,             // keymode → its level's rating
    pub max_rate: f64,
    pub copies: Vec<CopySet>,                // sets holding rate copies, any status
    pub total: u64,                          // bytes of every set's files (user 2026-11-26: "total space used by all beatmaps")
}

impl Scan {
    /// The sets these rules delete.
    pub fn select(&self, rules: &Rules) -> Vec<usize> {
        (0..self.sets.len()).filter(|&i| {
            let s = &self.sets[i];
            let status = if s.mania { s.status == Status::Unranked } else { rules.other && rules.statuses[s.status as usize] };
            status && s.diffs.iter().all(|d| rules.takes(d.1))
        }).collect()
    }

    /// (sets, rate copies, bytes freed) of trimming every rate copy.
    /// The sets whose rate copies go under `rules`.
    pub fn copies_taken<'a>(&'a self, rules: &'a Rules) -> impl Iterator<Item = &'a CopySet> + 'a {
        self.copies.iter().filter(|c| !c.ranked || rules.ranked_rates)
    }

    pub fn copies_freed(&self, rules: &Rules) -> (usize, usize, u64) {
        let bytes = self.copies_taken(rules).flat_map(|c| &c.drop).filter_map(|k| self.uses.get(k).filter(|u| u.0 == 1)).map(|u| u.1).sum();
        (self.copies_taken(rules).count(), self.copies_taken(rules).map(|c| c.copies.len()).sum(), bytes)
    }

    /// (sets, difficulties, bytes freed): a file shared with a set that stays frees nothing.
    pub fn freed(&self, picked: &[usize]) -> (usize, usize, u64) {
        let mut taken: HashMap<&str, u32> = HashMap::new();
        for &i in picked {
            for f in self.sets[i].files.iter().map(|f| f.1.as_str()).collect::<HashSet<_>>() {
                *taken.entry(f).or_default() += 1;
            }
        }
        let bytes = taken.iter().filter_map(|(f, n)| self.uses.get(*f).filter(|u| u.0 == *n).map(|u| u.1)).sum();
        (picked.len(), picked.iter().map(|&i| self.sets[i].diffs.len()).sum(), bytes)
    }
}

/// The chart's rating at `rate`, from its stored rating nearest that rate scaled by the rate ratio: the playlists rate a
/// chart only at the rates they offer, often not 1×.
fn rated_at(db: &Db, sha: &str, rate: f64, calc: &str) -> Option<f64> {
    let rows: Vec<(String, Vec<u8>)> = db.prepare_cached("SELECT key, data FROM feats WHERE key > ? AND key < ?").ok()?
        .query_map([format!("{sha}@"), format!("{sha}A")], |r| Ok((r.get(0)?, r.get(1)?))).ok()?.flatten().collect();
    rows.iter().filter_map(|(key, data)| {
        let (at, c) = key.split_once('@')?.1.split_once('|')?;
        let at: f64 = at.parse().ok().filter(|_| c == calc)?;
        match ms_data::codec::decode(data) { Ok(ms_calc::val::Val::Dict(f)) => Some((at, f.f("overall") * rate / at)), _ => None }
    }).min_by(|a, b| (a.0 - rate).abs().total_cmp(&(b.0 - rate).abs())).map(|x| x.1)
}

/// The rated share of a mania difficulty (`at_max`: its rating at the fastest rate), else whether its file is broken.
fn judge(at_max: Option<f64>, data: Option<Vec<u8>>, set_files: &HashSet<String>, keys: i64, levels: &HashMap<i64, f64>) -> Why {
    if !SUPPORTED_KEYS.contains(&keys) {
        return Why::Keys;
    }
    if let (Some(at_max), Some(level)) = (at_max, levels.get(&keys)) {
        return Why::Easy(at_max / level);
    }
    let Some(data) = data else { return Why::Broken };
    let audio = String::from_utf8_lossy(&data).lines().find_map(|l| l.strip_prefix("AudioFilename:").map(|a| a.trim().to_lowercase()));
    if audio.is_some_and(|a| !a.is_empty() && !set_files.contains(&a)) {
        return Why::Broken;
    }
    match ms_calc::chart::parse(&data) {
        Ok(c) if c.t.len() >= MIN_NOTES => Why::Unknown,
        _ => Why::Broken,
    }
}

fn played_shas(db: &Db) -> HashSet<String> {
    db.prepare("SELECT DISTINCT sha256 FROM scores WHERE sha256 IS NOT NULL").and_then(|mut q| q.query_map([], |r| r.get(0))?.collect()).unwrap_or_default()
}

/// The library's sets as the cleanup sees them. `levels`: the player's level rating per keymode; `max_rate`: the fastest
/// rate a playlist offers.
/// `progress(sets read, sets)` as it goes.
pub fn scan(db: &Db, client: &str, levels: &HashMap<i64, f64>, max_rate: f64, calc: &str, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<Scan, String> {
    let mut levels_out: Vec<(i64, f64)> = levels.iter().map(|(k, v)| (*k, *v)).collect();
    levels_out.sort_by_key(|x| x.0);
    if client != "lazer" {
        return Err("The cleanup works on osu!lazer only".into());
    }
    scan_lazer(db, levels, max_rate, calc, levels_out, progress)
}

/// `f` over `items` on every core, in order: reading and parsing every .osu of a big library takes most of a minute on one.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync, progress: &(dyn Fn(usize, usize) + Sync)) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut out: Vec<(usize, R)> = std::thread::scope(|sc| {
        let workers: Vec<_> = (0..threads).map(|_| sc.spawn(|| {
            let mut got = Vec::new();
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= items.len() {
                    return got;
                }
                got.push((i, f(&items[i])));
                let d = done.fetch_add(1, Relaxed) + 1;
                if d % 256 == 0 {
                    progress(d, items.len());
                }
            }
        })).collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    out.sort_unstable_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

fn scan_lazer(db: &Db, levels: &HashMap<i64, f64>, max_rate: f64, calc: &str, levels_out: Vec<(i64, f64)>, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<Scan, String> {
    let root = std::fs::canonicalize(paths::lazer_data()).unwrap_or_else(|_| paths::lazer_data());
    let (sets, collected) = ms_data::imports::with_copy(&root.join("client.realm"), realm::sets)?;
    let played = played_shas(db);
    let mut uses: HashMap<String, (u32, u64)> = HashMap::new();
    for s in &sets {
        for h in s.files.iter().map(|f| &f.1).collect::<HashSet<_>>() {
            uses.entry(h.clone()).or_default().0 += 1;
        }
    }
    let read = |k: &str| paths::local_file(k, &root).and_then(|p| std::fs::read(p).ok());
    // ranked and loved sets only when they hold no mania difficulty (other rulesets, user 2026-11-26)
    let status = |s: &realm::Set| {
        let mania = s.maps.iter().any(|m| m.mode == 3);
        if s.maps.iter().all(|m| realm::UNRANKED.contains(&m.status) || (m.status == realm::STATUS_NONE && s.online_id.is_none())) {
            Some(Status::Unranked)
        } else if mania {
            None
        } else if s.maps.iter().all(|m| matches!(m.status, 1..=3)) {
            Some(Status::Ranked)
        } else if s.maps.iter().all(|m| m.status == 4) {
            Some(Status::Loved)
        } else {
            None
        }
    };
    let candidate = |s: &realm::Set| {
        let touched = s.maps.iter().any(|m| m.played || played.contains(&m.hash) || m.md5.as_ref().is_some_and(|x| collected.contains(x)));
        status(s).is_some() && !touched && !s.maps.is_empty()
    };
    let rated: HashMap<&str, f64> = sets.iter().filter(|s| candidate(s)).flat_map(|s| &s.maps).filter(|m| m.mode == 3)
        .filter_map(|m| Some((m.hash.as_str(), rated_at(db, &m.hash, max_rate, calc)?))).collect();
    let per_set = par_map(&sets, |s| {
        let mut copies = None;
        if s.maps.iter().filter(|m| m.mode == 3).count() >= 2 {
            // the trimmed set replaces the old one only through the online id its .osu files carry; without it lazer
            // would keep both
            let replaces = |c: &CopySet| s.online_id.is_some_and(|id| c.files.iter().filter(|f| f.0.to_lowercase().ends_with(".osu") && !c.drop.contains(&f.1))
                .any(|f| read(&f.1).is_some_and(|d| String::from_utf8_lossy(&d).lines().any(|l| l.trim().strip_prefix("BeatmapSetID:").is_some_and(|v| v.trim() == id.to_string())))));
            copies = copy_set(&s.title, s.files.clone(), &read, &|m| collected.contains(m)).filter(replaces).map(|c| CopySet { ranked: ranked_set(s), ..c });
        }
        if !candidate(s) {
            return (copies, None);
        }
        let names: HashSet<String> = s.files.iter().map(|f| f.0.to_lowercase()).collect();
        let diffs = s.maps.iter().map(|m| {
            let why = if m.mode < 3 {
                Why::Other(m.mode)
            } else if m.mode != 3 {
                Why::Unknown // a custom ruleset's
            } else {
                let at_max = rated.get(m.hash.as_str()).copied();
                judge(at_max, at_max.is_none().then(|| read(&m.hash)).flatten(), &names, m.keys.round() as i64, levels)
            };
            (m.name.clone(), why)
        }).collect();
        (copies, Some(SetRow { title: s.title.clone(), status: status(s).unwrap(), mania: s.maps.iter().any(|m| m.mode == 3), diffs, files: s.files.clone(), hashes: s.maps.iter().map(|m| m.hash.clone()).collect() }))
    }, progress);
    let (mut rows, mut copies) = (Vec::new(), Vec::new());
    for (c, r) in per_set {
        copies.extend(c);
        rows.extend(r);
    }
    let kept = sets.len() - rows.len();
    let every: Vec<&String> = uses.keys().collect();
    let total = par_map(&every, |k| paths::local_file(k, &root).and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len()), &|_, _| {}).iter().sum();
    // sizes only for the files a deletion could free
    for key in rows.iter().flat_map(|r| r.files.iter().map(|f| &f.1)).chain(copies.iter().flat_map(|c| &c.drop)) {
        if let Some(u) = uses.get_mut(key).filter(|u| u.1 == 0) {
            u.1 = paths::local_file(key, &root).and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        }
    }
    copies.sort_by(|a, b| a.title.cmp(&b.title));
    Ok(Scan { client: "lazer".into(), sets: rows, kept, uses, root, levels: levels_out, max_rate, copies, total })
}

/// How far a copy's note may sit from where the rate puts it: both files round to whole ms.
const RATE_TOL: f64 = 3.;

/// The rate `b` plays `a` at when `b` is `a` resampled (stable's "rate difficulties", user 2026-11-26: the same song sped
/// up as extra difficulties, which lazer plays with a mod): the same keys and notes in the same columns, every time `a`'s
/// over one rate plus one offset, holds as holds ending where the rate puts them, all but 5 % of the notes (copies with a few
/// notes edited match 95–98 % on the user's library; versions re-edited for each speed ~92 %, an LN arc and its tap twin
/// share heads only). None otherwise, and for rates within 2 % of 1×.
pub fn rate_between(a: &ms_calc::chart::Chart, b: &ms_calc::chart::Chart) -> Option<f64> {
    rate_match(a, b).filter(|m| m.1 >= 0.95).map(|m| m.0)
}

/// (rate, share of the notes that land where it puts them) for a pair with note counts within 5 %.
fn rate_match(a: &ms_calc::chart::Chart, b: &ms_calc::chart::Chart) -> Option<(f64, f64)> {
    let (na, nb) = (a.t.len(), b.t.len());
    if a.keys != b.keys || na < 20 || nb < 20 || na.abs_diff(nb) * 20 > na.max(nb) {
        return None;
    }
    let r = (a.t[na - 1] - a.t[0]) / (b.t[nb - 1] - b.t[0]);
    if !(0.4..=2.5).contains(&r) || (r - 1.).abs() < 0.02 {
        return None;
    }
    let off = a.t[0] - r * b.t[0];
    let (mut i, mut j, mut hit) = (0, 0, 0);
    while i < na && j < nb {
        let dt = a.t[i] - (r * b.t[j] + off);
        let (hold_a, hold_b) = (a.end[i] > a.t[i], b.end[j] > b.t[j]);
        let same_end = hold_a == hold_b && (!hold_a || (a.end[i] - (r * b.end[j] + off)).abs() <= 2. * RATE_TOL);
        if dt.abs() <= RATE_TOL && a.col[i] == b.col[j] && same_end {
            (hit, i, j) = (hit + 1, i + 1, j + 1);
        } else if dt.abs() <= RATE_TOL {
            if a.col[i] < b.col[j] { i += 1 } else { j += 1 }
        } else if dt < 0. {
            i += 1;
        } else {
            j += 1;
        }
    }
    Some((r, hit as f64 / na.max(nb) as f64))
}

/// A difficulty name marked as a rate version: "1.1x", "x1.2", "[1,1x Rate]", "(220 BPM)", "x2", "90%"; "Original" is not.
fn rate_tagged(name: &str) -> bool {
    let n = name.to_lowercase();
    !n.contains("original") && (n.contains("rate") || n.contains("bpm") || n.split(|c: char| c.is_whitespace() || "[]()".contains(c)).any(|t| {
        let core = t.trim_start_matches('x').trim_end_matches('x').trim_end_matches('%');
        core.len() < t.len() && !core.is_empty() && core.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',')
    }))
}

/// The notes in an .osu, read without parsing it: the lines of its [HitObjects] section.
fn note_lines(data: &[u8]) -> usize {
    let text = String::from_utf8_lossy(data);
    text.split_once("[HitObjects]").map_or(0, |(_, rest)| rest.lines().filter(|l| !l.trim().is_empty()).count())
}

/// A set with a ranked, approved, qualified or loved difficulty: its rate copies go only with `Rules::ranked_rates` (user
/// 2026-11-27: rates of loved and ranked maps are wanted by default).
fn ranked_set(s: &realm::Set) -> bool {
    s.maps.iter().any(|m| matches!(m.status, 1..=4))
}

/// One set's rate copies and the files the set keeps without them.
pub struct CopySet {
    pub title: String,
    pub copies: Vec<(String, String, f64)>, // (difficulty, its 1× original, the rate it plays the original at)
    pub files: Vec<(String, String)>, // every file of the set: (name in the set, file key)
    pub drop: Vec<String>,            // file keys the trimmed set leaves out: the copies' .osu and audio only they use
    pub ranked: bool,                 // the set has a ranked or loved difficulty (`ranked_set`)
}

/// A set's rate copies. `files`: (name in the set, file key); `read`: a file's bytes; `collected`: an .osu's MD5 is in a
/// collection, so that copy stays. The original of each group of difficulties with the same notes is its member whose
/// audio the most difficulties of the set use (the song as uploaded; a copy has a resampled file of its own), then one
/// whose name has no rate in it, then the shortest audio file name (copies add a rate to it), then the one the others'
/// rates are roundest from (copies are made in steps of 0.05× or 0.1×). A copy goes only with its audio: one that shares
/// its audio with a difficulty that stays is a difficulty of its own.
pub fn copy_set(title: &str, files: Vec<(String, String)>, read: &dyn Fn(&str) -> Option<Vec<u8>>, collected: &dyn Fn(&str) -> bool) -> Option<CopySet> {
    struct D { file: usize, audio: String, md5: String, chart: ms_calc::chart::Chart }
    let mut osu = Vec::new(); // (file index, its audio, note lines, bytes) for every .osu
    for (i, (_, key)) in files.iter().enumerate().filter(|f| f.1 .0.to_lowercase().ends_with(".osu")) {
        let Some(data) = read(key) else { continue };
        let audio = String::from_utf8_lossy(&data).lines().find_map(|l| l.strip_prefix("AudioFilename:").map(|a| a.trim().to_lowercase())).unwrap_or_default();
        osu.push((i, audio, note_lines(&data), data));
    }
    // parsing is most of the scan: only difficulties with a partner of about as many notes
    let near = |n: usize| osu.iter().filter(|o| o.2.abs_diff(n) * 20 <= o.2.max(n)).count() > 1;
    let diffs: Vec<D> = osu.iter().filter(|o| o.2 >= 20 && near(o.2)).filter_map(|o| {
        let chart = ms_calc::chart::parse(&o.3).ok()?;
        Some(D { file: o.0, audio: o.1.clone(), md5: crate::engine::hashes(&o.3).1, chart })
    }).collect();
    let audio_of: Vec<(usize, String)> = osu.into_iter().map(|o| (o.0, o.1)).collect();
    let n = diffs.len();
    let mut rate = vec![vec![None; n]; n]; // rate[a][b]: b is a at this rate
    for a in 0..n {
        for b in a + 1..n {
            if let Some(r) = rate_between(&diffs[a].chart, &diffs[b].chart) {
                (rate[a][b], rate[b][a]) = (Some(r), Some(1. / r));
            }
        }
    }
    let uses = |audio: &str| audio_of.iter().filter(|o| o.1 == audio).count();
    // rel[m]: the rate m plays its group's first difficulty at, along the chain of matched pairs. Not every pair of one
    // set's copies matches directly (Sendan Life [130]…[170], user 2026-11-26: copies of copies drift past the tolerance),
    // so a copy's rate to the original is the chain's product; each run peeled off only the direct matches.
    let mut rel = vec![1.; n];
    let round = |o: usize, group: &[usize], rel: &[f64]| -> f64 { group.iter().filter(|&&m| m != o).map(|&m| { let r = rel[m] / rel[o]; (20. * r - (20. * r).round()).abs() }).sum() };
    let (mut seen, mut out) = (vec![false; n], Vec::new()); // out: (copy, original, rate)
    for start in 0..n {
        if seen[start] || rate[start].iter().all(Option::is_none) {
            continue;
        }
        let mut group = vec![start];
        seen[start] = true;
        let mut k = 0;
        while k < group.len() {
            for m in 0..n {
                if let (false, Some(r)) = (seen[m], rate[group[k]][m]) {
                    (seen[m], rel[m]) = (true, rel[group[k]] * r);
                    group.push(m);
                }
            }
            k += 1;
        }
        let key = |x: usize| (std::cmp::Reverse(uses(&diffs[x].audio)), rate_tagged(&diffs[x].chart.version), diffs[x].audio.len());
        let o = *group.iter().min_by(|&&x, &&y| key(x).cmp(&key(y)).then(round(x, &group, &rel).total_cmp(&round(y, &group, &rel)))).unwrap();
        let mut copies: Vec<usize> = group.iter().copied().filter(|&m| m != o && (rel[m] / rel[o] - 1.).abs() >= 0.02 && diffs[m].audio != diffs[o].audio && !collected(&diffs[m].md5)).collect();
        loop {
            let files: HashSet<usize> = copies.iter().map(|&m| diffs[m].file).collect();
            let shared = |m: usize| audio_of.iter().any(|a| a.1 == diffs[m].audio && !files.contains(&a.0));
            let before = copies.len();
            copies.retain(|&m| !shared(m));
            if copies.len() == before {
                break;
            }
        }
        out.extend(copies.into_iter().map(|m| (m, o, rel[m] / rel[o])));
    }
    if out.is_empty() {
        return None;
    }
    let gone: HashSet<usize> = out.iter().map(|c| diffs[c.0].file).collect();
    let kept_audio: HashSet<&str> = audio_of.iter().filter(|o| !gone.contains(&o.0)).map(|o| o.1.as_str()).collect();
    let copy_audio: HashSet<&str> = out.iter().map(|c| diffs[c.0].audio.as_str()).filter(|a| !kept_audio.contains(a)).collect();
    let drop = files.iter().enumerate().filter(|(i, f)| gone.contains(i) || copy_audio.contains(f.0.to_lowercase().as_str())).map(|f| f.1 .1.clone()).collect();
    let name = |d: usize| diffs[d].chart.version.clone();
    Some(CopySet { title: title.into(), copies: out.iter().map(|c| (name(c.0), name(c.1), c.2)).collect(), files, drop, ranked: false })
}

const BACKUPS: &str = "cleanup_backups";

/// What a run did.
pub struct Done {
    pub sets: usize,
    pub bytes: u64,
    pub backup: PathBuf,
}

/// Backs up, then deletes the picked sets. Nothing is deleted unless every backup was written.
pub fn run(db: &Db, scan: &Scan, picked: &[usize], keep_days: f64, now: f64, progress: &dyn Fn(usize, usize)) -> Result<Done, String> {
    if crate::navigation::game_running(&scan.client) {
        return Err("osu! is running: close it first".into());
    }
    let backup = new_backup()?;
    let fail = |e: String| {
        let _ = std::fs::remove_dir_all(&backup);
        e
    };
    let realm = scan.root.join("client.realm");
    std::fs::copy(&realm, backup.join("client.realm")).map_err(|e| fail(format!("client.realm backup: {e}")))?;
    let mut taken = HashSet::new();
    for (n, &i) in picked.iter().enumerate() {
        progress(n, picked.len());
        let s = &scan.sets[i];
        osz(scan, s.files.iter(), &backup.join(format!("{n:05} {}.osz", safe(&s.title)))).map_err(|e| fail(format!("backup of {}: {e}", s.title)))?;
        taken.insert(i);
    }
    let (_, _, bytes) = scan.freed(picked);
    let hashes: HashSet<String> = picked.iter().flat_map(|&i| scan.sets[i].hashes.iter().cloned()).collect();
    realm::mark_sets_deleted(&realm, &hashes).map_err(fail)?;
    remember(db, &backup, now + keep_days * 86400.)?;
    Ok(Done { sets: taken.len(), bytes, backup })
}

fn new_backup() -> Result<PathBuf, String> {
    let backup = paths::rec_dir().join("cleanup-backups").join(chrono::Local::now().format("%Y-%m-%d %H%M%S").to_string());
    std::fs::create_dir_all(&backup).map_err(|e| e.to_string())?;
    Ok(backup)
}

fn remember(db: &Db, backup: &Path, until: f64) -> Result<(), String> {
    let mut kept: Vec<Value> = kv_get(db, BACKUPS).and_then(|v| v.as_array().cloned()).unwrap_or_default();
    kept.push(json!({"dir": backup.to_string_lossy(), "until": until}));
    kv_set(db, BACKUPS, &Value::Array(kept)).map_err(|e| e.to_string())
}

fn safe(title: &str) -> String {
    title.chars().map(|c| if c.is_alphanumeric() || " -_.()[]".contains(c) { c } else { '_' }).take(120).collect()
}

/// An .osz of these set files ((name in the set, file key)).
fn osz<'a>(scan: &Scan, files: impl Iterator<Item = &'a (String, String)>, out: &Path) -> Result<(), String> {
    let files: Vec<(String, PathBuf)> = files.filter_map(|f| paths::local_file(&f.1, &scan.root).filter(|p| p.is_file()).map(|p| (f.0.clone(), p))).collect();
    let entries: Vec<(String, ms_convert::osz::Entry)> = files.iter().map(|(name, p)| (name.clone(), ms_convert::osz::Entry::File(p.as_path()))).collect();
    ms_convert::osz::write(out, &entries).map_err(|e| e.to_string())
}

/// Trims the rate copies out of their sets, each set backed up whole first (importing its .osz brings it back).
/// lazer, running: the trimmed set is imported over the old one; the same online id replaces it, the unchanged
/// difficulties keep their scores (by hash) and collections (by MD5), and lazer deletes the old set and the files nothing
/// uses any more, the copies' audio, on its next start.
pub fn run_copies(db: &Db, scan: &Scan, rules: &Rules, keep_days: f64, now: f64, progress: &dyn Fn(usize, usize)) -> Result<Done, String> {
    if !crate::navigation::game_running(&scan.client) {
        return Err("Start osu! first: it imports the trimmed sets".into());
    }
    let backup = new_backup()?;
    let inbox = crate::converts::import_dir("lazer")?;
    let total = scan.copies_taken(rules).count();
    for (n, c) in scan.copies_taken(rules).enumerate() {
        progress(n, total);
        let kept = |e: String| format!("{}: {e} (the sets before it are done; backups in {})", c.title, backup.display());
        osz(scan, c.files.iter(), &backup.join(format!("{n:05} {}.osz", safe(&c.title)))).map_err(kept)?;
        // lazer deletes an .osz it imported: gone = imported
        let path = inbox.join(format!("{} trimmed.osz", safe(&c.title)));
        osz(scan, c.files.iter().filter(|f| !c.drop.contains(&f.1)), &path).map_err(kept)?;
        crate::navigation::hand_over(&path, "lazer").map_err(kept)?;
        let start = std::time::Instant::now();
        while path.exists() {
            if start.elapsed() > IMPORT_WAIT {
                let _ = std::fs::remove_file(&path);
                return Err(kept("osu! didn't import the trimmed set (is it still running?)".into()));
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
    remember(db, &backup, now + keep_days * 86400.)?;
    Ok(Done { sets: total, bytes: scan.copies_freed(rules).2, backup })
}

const IMPORT_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Backups past their day are deleted (user 2026-11-21: "otherwise you forget and you don't save disk space").
pub fn expire(db: &Db, now: f64) {
    let Some(list) = kv_get(db, BACKUPS).and_then(|v| v.as_array().cloned()) else { return };
    let (due, keep): (Vec<Value>, Vec<Value>) = list.into_iter().partition(|b| b["until"].as_f64().is_some_and(|u| u <= now));
    for b in &due {
        if let Some(dir) = b["dir"].as_str() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
    if !due.is_empty() {
        let _ = kv_set(db, BACKUPS, &Value::Array(keep));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_and_loved_sets_keep_their_rates() {
        let set = |statuses: &[i64]| realm::Set { key: 0, online_id: Some(1), status: 0, title: String::new(), files: Vec::new(),
            maps: statuses.iter().map(|&status| realm::SetMap { hash: String::new(), md5: None, mode: 3, keys: 7., status, played: false, name: String::new() }).collect() };
        assert!(ranked_set(&set(&[4, -3, -3])), "loved original, local copies");
        assert!(ranked_set(&set(&[1, 1])));
        assert!(!ranked_set(&set(&[-2, -2])) && !ranked_set(&set(&[-3, -4])), "graveyard, unsubmitted, locally modified");
        let copy = |ranked| CopySet { title: String::new(), copies: vec![(String::new(), String::new(), 1.2)], files: Vec::new(), drop: Vec::new(), ranked };
        let scan = Scan { copies: vec![copy(false), copy(true)], ..Default::default() };
        assert_eq!(scan.copies_freed(&Rules::default()).0, 1, "off by default: the loved set keeps its copies");
        assert_eq!(scan.copies_freed(&Rules { ranked_rates: true, ..Rules::default() }).0, 2);
    }

    fn row(diffs: &[Why], files: &[&str]) -> SetRow {
        let mania = diffs.iter().any(|d| !matches!(d, Why::Other(_)));
        SetRow { title: String::new(), status: Status::Unranked, mania, diffs: diffs.iter().map(|w| (String::new(), *w)).collect(), files: files.iter().map(|f| (f.to_string(), f.to_string())).collect(), hashes: Vec::new() }
    }

    #[test]
    fn a_set_goes_only_when_every_difficulty_is_unusable_and_shared_files_stay() {
        let sets = vec![row(&[Why::Easy(0.3), Why::Broken], &["a", "shared"]), row(&[Why::Easy(0.3), Why::Easy(0.9)], &["b"]), row(&[Why::Easy(0.2), Why::Unknown], &["c"]), row(&[Why::Other(0), Why::Keys], &["d", "shared"]), row(&[Why::Other(1), Why::Other(0)], &["e"])];
        let uses = [("a", 1, 10), ("b", 1, 20), ("c", 1, 30), ("d", 1, 40), ("e", 1, 50), ("shared", 2, 100)].iter().map(|(k, n, b)| (k.to_string(), (*n as u32, *b as u64))).collect();
        let scan = Scan { client: "lazer".into(), sets, kept: 0, uses, root: PathBuf::new(), levels: Vec::new(), max_rate: 1.5, copies: Vec::new(), total: 0 };
        let rules = Rules::default();
        assert_eq!(scan.select(&rules), vec![0], "a usable difficulty or an unrated one keeps the set; other rulesets only on request");
        assert_eq!(scan.freed(&[0]), (1, 2, 10), "the shared file stays with set 3");
        let all = scan.select(&Rules { other: true, ..rules });
        assert_eq!((all.clone(), scan.freed(&all)), (vec![0, 3, 4], (3, 6, 200)));
        assert_eq!(scan.select(&Rules { other: true, rulesets: [true, false, true], ..rules }), vec![0, 3], "taiko unticked keeps its set");
        let mut ranked = scan;
        ranked.sets[4].status = Status::Ranked;
        assert_eq!(ranked.select(&Rules { other: true, ..rules }), vec![0, 3, 4], "a ranked set without mania goes with other rulesets");
        assert_eq!(ranked.select(&Rules { other: true, statuses: [false, true, true], ..rules }), vec![0, 3], "ranked unticked");
        ranked.sets[3].status = Status::Ranked;
        assert_eq!(ranked.select(&Rules { other: true, ..rules }), vec![0, 4], "a ranked set with a mania difficulty stays");
        assert!(ranked.select(&Rules { easy: 0.25, ..rules }).is_empty(), "a stricter cut keeps 0.3");
    }

    fn osu(version: &str, audio: &str, notes: &[(f64, usize)]) -> Vec<u8> {
        let mut s = format!("osu file format v14\n[General]\nAudioFilename: {audio}\nMode: 3\n[Metadata]\nVersion:{version}\n[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n[HitObjects]\n");
        for (t, col) in notes {
            s += &format!("{},192,{},1,0,0:0:0:0:\n", col * 128 + 64, t.round());
        }
        s.into_bytes()
    }

    #[test]
    fn rate_copies_go_with_their_own_audio_and_the_1x_difficulty_stays() {
        let base: Vec<(f64, usize)> = (0..200).map(|i| (1000. + 137. * i as f64, (i * 7 % 4) as usize)).collect();
        let at = |r: f64| base.iter().map(|&(t, c)| (t / r, c)).collect::<Vec<_>>();
        let mut edited = at(1.2);
        edited[50].1 = (edited[50].1 + 1) % 4; // a few notes changed still makes a copy
        let other: Vec<(f64, usize)> = (0..200).map(|i| (1000. + 211. * i as f64, (i % 4) as usize)).collect();
        let data: HashMap<String, Vec<u8>> = [
            ("a.osu", osu("Hard 1.1x", "audio 1.100x.mp3", &at(1.1))),
            ("b.osu", osu("Hard", "audio.mp3", &base)),
            ("c.osu", osu("Hard 1.2x", "audio 1.200x.mp3", &edited)),
            ("d.osu", osu("Normal", "audio.mp3", &other)),
            ("e.osu", osu("Hard 0.9x", "audio.mp3", &at(0.9))), // shares the song with a difficulty that stays: its own
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let files: Vec<(String, String)> = ["a.osu", "b.osu", "c.osu", "d.osu", "e.osu", "audio.mp3", "audio 1.100x.mp3", "Audio 1.200x.mp3", "bg.jpg"].iter().map(|f| (f.to_string(), f.to_string())).collect();
        let c = copy_set("t", files.clone(), &|k| data.get(k).cloned(), &|_| false).unwrap();
        let mut got: Vec<(String, String, String)> = c.copies.iter().map(|x| (x.0.clone(), x.1.clone(), format!("{:.2}", x.2))).collect();
        got.sort();
        assert_eq!(got, vec![("Hard 1.1x".into(), "Hard".into(), "1.10".into()), ("Hard 1.2x".into(), "Hard".into(), "1.20".into())]);
        let mut drop = c.drop.clone();
        drop.sort();
        assert_eq!(drop, ["Audio 1.200x.mp3", "a.osu", "audio 1.100x.mp3", "c.osu"]);
        let collected = crate::engine::hashes(&data["a.osu"]).1;
        let c = copy_set("t", files, &|k| data.get(k).cloned(), &|m| m == collected).unwrap();
        assert_eq!(c.copies.len(), 1, "a copy in a collection stays");
        // a copy of a copy whose notes drift past the tolerance from the original goes too, at the chain's rate
        let wobble = |v: &[(f64, usize)], r: f64| v.iter().enumerate().map(|(i, &(t, c))| (t / r + if i % 2 == 1 && i < v.len() - 1 { 1.5 } else { 0. }, c)).collect::<Vec<_>>();
        let (h, k) = (wobble(&base, 1.2), wobble(&wobble(&base, 1.2), 1.1));
        let data: HashMap<String, Vec<u8>> = [("g.osu", osu("Hard", "audio.mp3", &base)), ("h.osu", osu("Hard 1.2x", "h.mp3", &h)), ("k.osu", osu("Hard 1.32x", "k.mp3", &k))]
            .into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let files: Vec<(String, String)> = ["g.osu", "h.osu", "k.osu", "audio.mp3", "h.mp3", "k.mp3"].iter().map(|f| (f.to_string(), f.to_string())).collect();
        let c = copy_set("t", files, &|k| data.get(k).cloned(), &|_| false).unwrap();
        let mut got: Vec<(String, String)> = c.copies.iter().map(|x| (x.0.clone(), format!("{} {:.2}", x.1, x.2))).collect();
        got.sort();
        assert_eq!(got, vec![("Hard 1.2x".into(), "Hard 1.20".into()), ("Hard 1.32x".into(), "Hard 1.32".into())]);
        assert!(rate_tagged("Lv.80 [1.12x Rate]") && rate_tagged("Dear. Sua x2") && rate_tagged("cigarettes 0.95x") && !rate_tagged("Lv.80") && !rate_tagged("(Original BPM)") && !rate_tagged("NB5 Hard 54235"));
    }

    #[test]
    fn a_chart_rated_only_at_other_rates_is_judged_from_the_nearest() {
        let dir = crate::testkit::sandbox().join("cleanup-rates");
        std::fs::create_dir_all(&dir).unwrap();
        let db = ms_data::store::connect(&dir.join("rec.db")).unwrap();
        let put = |key: &str, overall: f64| {
            let mut f = ms_calc::val::Dict::default();
            f.set("overall", overall);
            db.execute("INSERT INTO feats(key,data) VALUES (?, ?)", rusqlite::params![key, ms_data::codec::encode(&ms_calc::val::Val::Dict(f))]).unwrap();
        };
        put("s@0.900|c", 9.);
        put("s@1.200|c", 12.);
        put("s@1.500|old", 99.);
        put("sa@1.500|c", 99.);
        assert_eq!(rated_at(&db, "s", 1.5, "c"), Some(15.), "1.2× is nearest 1.5×; the old calc and another chart are not read");
        assert_eq!(rated_at(&db, "t", 1.5, "c"), None);
    }
}
