//! nps.py: installed-map density and Skills lists. One coalescing, low-priority builder: sparse work is persistent,
//! feature batches enrich the cache and each publication uses exact analyses, never a scaling guess.
use crate::catalog::{library, Inst, Pick, rate_label};
use ms_calc::features::features_batch;
use ms_calc::params::Params;
use ms_calc::val::Val;
use ms_data::public::Public;
use ms_data::store::{kv_get, tracked_events, Db, Result};
use ms_data::webmaps::{web_dir, workers, Web};
use ms_model::choices::{ChoiceList, Choices, Forecast, Ranking};
use ms_model::predict::{Consts, FeatStore, Feats, HashMap, PredModel, PredSession, ScoreJob, Targets, MAX_RATE, MIN_RATE};
use ms_model::session::Session;
use ms_model::skills;
use rusqlite::OptionalExtension;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock};

pub use ms_calc::structure::STRUCTURE_VERSION; // offers of another version are skipped
pub const DEFAULT_TARGET: f64 = 0.95;
const STABLE_RATES: [f64; 3] = [0.75, 1., 1.5]; // stable has HT/NM/DT only (user 2026-10-31)
/// The skills of a chart's pattern profile: every shown skill (the skill table's rows).
/// The Invert mod's tag (`ms_calc::mods`).
/// lazer plays Invert as a mod on the source; stable gets a written chart (`modcharts::STABLE_INVERT`).
fn invert_tag(client: &str) -> &'static str {
    if client.starts_with("stable") { crate::modcharts::STABLE_INVERT } else { "IN" }
}

/// The Inverse mod skill is picked on this tab.
fn wants_invert(r: &Request) -> bool {
    r.mode == "skills" && skills::picked(&r.selected_skills, skills::INVERT_MOD)
}

/// A chart's 1× rating under Invert from its own: ln inverted = a + b·ln source per keymode, fitted on 38k pairs the
/// app rated (2026-11-21, calc 14be): Invert fills every gap with a hold, so an easy source lands far higher (7K: 2★ → 8.6, 7★
/// → 13.8; the guessed ×1.5 picked sources that came out far over the player and skipped the easy ones that fit).
fn invert_rating(keys: i64, overall: f64) -> f64 {
    let (a, b) = match keys { 4 => (1.483, 0.465), 5 => (1.800, 0.365), 6 => (1.792, 0.356), 8 => (2.113, 0.361), 9 => (2.148, 0.368), 10 => (1.946, 0.557), _ => (1.904, 0.371) };
    (a + b * overall.max(0.05).ln()).exp()
}

/// Maps at their targets that make a list without waiting for more rates: twice what a tab shows.
const ENOUGH: usize = if cfg!(test) { 10 } else { 40 }; // the test library has 24 charts

/// The fit's p10–p90 residual of `invert_rating` (ln ±0.2).
const INVERT_SPREAD: f64 = 1.2214;

/// `source` as rated under Invert: its metadata and the modded chart's sha, no file (`chart_bytes` builds it).
/// lazer: its online map is the source's (opened, then Invert turned on); stable: a chart of its own, named as written.
fn invert_inst(source: &Inst, sha: &str, md5: String, tag: &str) -> Inst {
    let online = tag != crate::modcharts::STABLE_INVERT && source.online_md5.is_some() && source.online_md5 == source.md5;
    let stable = tag == crate::modcharts::STABLE_INVERT; // the written chart has no online id: the source selected isn't it
    let version = if stable { format!("{} (Invert)", source.version) } else { source.version.clone() };
    let beatmap_id = if stable { None } else { source.beatmap_id };
    Inst { sha256: sha.to_string(), online_md5: online.then(|| md5.clone()), md5: Some(md5), path: None, invert_of: Some(source.sha256.clone()), version, beatmap_id, ..source.clone() }
}

/// A catalogue chart's bytes: a convert not yet imported from its kept copy, an Invert chart built from its source, else its
/// file (`root`: the client's store).
pub(crate) fn chart_bytes(db: &Db, inst: &Inst, root: &std::path::Path) -> Option<Vec<u8>> {
    // Invert first: an Invert chart of a convert carries the convert's `convert_of` (user 2026-12-01: ROKINA Schwerkraft
    // [Beginner (7K to 10K)] under Invert was rated as the plain convert, 0.47 against 5.29, forecast 99.2 %, played 86.4 %)
    if inst.invert_of.is_some() {
        return crate::modcharts::bytes(db, &inst.sha256);
    }
    if inst.convert_of.is_some() && !inst.installed {
        return crate::converts::bytes(inst, root);
    }
    inst.path.clone().or_else(|| ms_data::paths::local_file(&inst.sha256, root)).and_then(|p| std::fs::read(p).ok())
}

pub fn offerable(rate: f64, client: &str) -> bool {
    client != "stable" || STABLE_RATES.contains(&rate)
}

/// The nearest rate the client can play.
fn snap(rate: f64, client: &str) -> f64 {
    if client != "stable" {
        return rate;
    }
    STABLE_RATES.into_iter().min_by(|a, b| (a / rate).ln().abs().total_cmp(&(b / rate).ln().abs())).unwrap()
}

pub fn normalize_focus(value: f64) -> f64 {
    if value.is_finite() { value.clamp(0., 1.) } else { 0.5 }
}

/// 'Maps you don't have' slider → their odds against your own maps. Their list share rises linearly: 0 at the left
/// end, half in the middle, 80 % at the right (an exponent jumped 0 → 22 %, user 2026-10-26).
pub fn web_factor(value: f64) -> f64 {
    let value = normalize_focus(value);
    let share = if value <= 0.5 { value } else { 0.5 + 0.6 * (value - 0.5) };
    share / (1. - share)
}

/// The tab's displayed-accuracy target (Settings slider): 88–99 % (user 2026-12-10), default 95 %. A range (right-click on
/// the slider, user 2026-12-10) gives each chart its own accuracy inside it (`Targets::for_chart`); low = high is one
/// target. On the 0.5 pp grid. A keymode or a skill can have its own (user 2026-12-10).
pub fn normalize_target(value: (f64, f64)) -> (f64, f64) {
    let grid = |x: f64| if x.is_finite() { ((x * 200.).round() / 200.).clamp(0.88, 0.99) } else { DEFAULT_TARGET };
    let (lo, hi) = (grid(value.0), grid(value.1));
    (lo.min(hi), hi.max(lo))
}

/// A target range's middle.
pub fn middle(range: (f64, f64)) -> f64 {
    (range.0 + range.1) / 2.
}

/// NPS and Skills HT/DT range (user 2026-11-02: "default 0.75-1.5 … can be set to be 1.0-1.0 too in order to disable HT/DT").
pub const DEFAULT_RATES: (f64, f64) = (0.75, 1.5);

/// Inside lazer's HT/DT range, low ≤ high, on the 0.05 grid.
pub fn normalize_rates((lo, hi): (f64, f64)) -> (f64, f64) {
    if !lo.is_finite() || !hi.is_finite() {
        return DEFAULT_RATES;
    }
    let grid = |x: f64| ((x * 20.).round() / 20.).clamp(MIN_RATE, MAX_RATE);
    let (lo, hi) = (grid(lo), grid(hi));
    (lo.min(hi), hi.max(lo))
}

/// The rating the level + population curve alone put at accuracy `target` on keymode `k`: the player's level in stars.
pub fn level_rating(model: &PredModel, k: i64, target: f64, c: &Consts) -> f64 {
    let level = model.level.get(&k).map_or(model.glob + 0.3, |l| l.0);
    let y = (1. - target).ln();
    let (mut lo, mut hi) = (0.5f64.ln(), 60f64.ln());
    for _ in 0..40 {
        let mid = (lo + hi) / 2.;
        if level + model.base_of(&Feats::bare(k, mid.exp(), 8., c), None, 0., None).0 < y { lo = mid } else { hi = mid }
    }
    lo.exp()
}

/// {keys: (lo, hi)} ratings that can land near a target: website charts outside are never loaded. Every NPS candidate of
/// 2026-10-01 (4,513 website chart-rates) lay within 0.64–1.00 of the level's rating, so 0.55–1.10 loses none. Every
/// target a keymode's charts can get is inside (`Targets::span`): the maps for each are there, not only other rates.
pub fn reach(model: &PredModel, keys: &[i64], targets: &Targets, c: &Consts) -> HashMap<i64, (f64, f64)> {
    let tenth = |x: f64| (x * 10.).round() / 10.;
    keys.iter().map(|&k| {
        let (low, high) = targets.span(k); // a lower accuracy target puts the level at a higher rating
        (k, (tenth(0.55 * level_rating(model, k, high, c)), tenth(1.1 * level_rating(model, k, low, c))))
    }).collect()
}

/// Shrunk completion and offer rates per (keys, group). Next alone is never a positive vote.
pub fn taste(db: &Db, now: f64) -> Result<HashMap<(i64, String), f64>> {
    let reset: f64 = db.query_row("SELECT MAX(t) FROM events WHERE kind='taste_reset'", [], |r| r.get::<_, Option<f64>>(0))?.unwrap_or(0.);
    let since = reset.max(now - 90. * 86400.);
    let (mut offers, mut starts, mut completed) = (Vec::new(), HashMap::<i64, Option<i64>>::default(), HashSet::new());
    for e in tracked_events(db, since, &["offer", "start", "finish"], None, None)? {
        if e.t <= since {
            continue;
        }
        match e.kind.as_str() {
            "offer" if e.info.get("mode").and_then(Value::as_str) == Some("nps") => offers.push((e.id, e.info, 0.5f64.powf((now - e.t) / (30. * 86400.)))),
            "start" => { starts.insert(e.id, e.info.get("offer_id").and_then(Value::as_i64)); }
            "finish" => {
                if let Some(Some(o)) = e.info.get("start_id").and_then(Value::as_i64).and_then(|s| starts.get(&s)) {
                    completed.insert(*o);
                }
            }
            _ => {}
        }
    }
    type Context = (Option<i64>, u8, i64);
    let (mut counts, mut contexts): (BTreeMap<(Option<i64>, Option<String>, Context), (f64, f64)>, BTreeMap<Context, (f64, f64)>) = Default::default();
    for (id, info, weight) in &offers {
        let length = info.get("length").and_then(Value::as_f64).filter(|&l| l != 0.).unwrap_or(240.);
        let accuracy = info.get("accuracy").and_then(Value::as_f64).filter(|&a| a != 0.).unwrap_or(0.95);
        let keys = info.get("keys").and_then(Value::as_i64);
        let context = (keys, if length < 240. { 0 } else if length < 600. { 1 } else { 2 }, (accuracy * 100. / 3.).floor() as i64);
        let done = if completed.contains(id) { *weight } else { 0. };
        let g = counts.entry((keys, info.get("group").and_then(Value::as_str).map(str::to_string), context)).or_default();
        g.0 += weight;
        g.1 += done;
        let x = contexts.entry(context).or_default();
        x.0 += weight;
        x.1 += done;
    }
    let mut result: HashMap<(i64, String), (f64, f64)> = HashMap::default();
    for ((keys, group, context), (a, b)) in counts {
        let (ca, cb) = contexts[&context];
        let baseline = (cb + 2.) / (ca + 4.);
        if let (Some(k), Some(g)) = (keys, group) {
            let at = result.entry((k, g)).or_default();
            at.0 += a * ((b + 6. * baseline) / (a + 6.) - baseline);
            at.1 += a;
        }
    }
    Ok(result.into_iter().map(|(g, (score, count))| (g, (score / count.max(1.)).clamp(-0.25, 0.25))).collect())
}

/// What one builder request depends on.
#[derive(Clone)]
pub struct Request {
    pub model: Arc<PredModel>,         // the display target
    pub tables_for: Arc<dyn Fn(&[i64]) -> PredSession + Send + Sync>,
    pub session: Arc<Session>,
    pub public: Arc<Public>,
    pub calc: String,
    pub predictor: String,
    pub client: String,
    pub targets: Targets, // model units
    pub rates: (f64, f64), // this tab's HT/DT range
    pub keys: Vec<i64>,
    pub skills_keys: Vec<i64>,
    pub selected_skills: Vec<String>,
    pub tuning: skills::Tuning,
    pub converts: Vec<(i64, Vec<i64>)>, // this tab's enabled (target, source keymodes)
    pub mode: String,                  // nps, skills, or a tab that never waits for this
    pub nps_weight: f64,               // the custom playlist's slider (≥ 0), 0 elsewhere
    pub revision: u64,
    pub generation: u64,
}

/// One publication of a request.
pub struct Published {
    pub mode: String,
    pub candidates: Arc<ChoiceList>,
    pub catalog: Arc<HashMap<String, Arc<Inst>>>,
    pub selected_skills: Vec<String>,
    pub total: usize,
    pub analyzed: usize,
    pub failed: usize,
    pub error: String,
    pub revision: u64,
    pub generation: u64,
    pub keys_by_mode: (Vec<i64>, Vec<i64>),
}

pub enum Update {
    Ready(Published),
    Progress { mode: String, revision: u64, generation: u64, total: usize, analyzed: usize, failed: usize }, // background analysis after the publication
    Failed { error: String, mode: String, revision: u64, generation: u64 },
}

/// Calculator, keymodes, library and website versions, client, converts, inverts.
type CatalogKey = (String, Vec<i64>, Option<i64>, Option<std::time::SystemTime>, String, Vec<(i64, Vec<i64>)>, bool);
/// Tab, catalogue, website window, skills, sliders, targets, (rates, density weight).
type Asks = (String, Option<CatalogKey>, Option<Vec<(i64, u64, u64)>>, Vec<String>, skills::Tuning, Targets, (f64, f64, f64));

/// What a request needs once a library, a fit and a public pack, not once a play: the scoring jobs in catalogue order, made when
/// the store had taken the public rows and the fit's fixed parts.
struct Ready {
    catalog: Arc<HashMap<String, Arc<Inst>>>,
    public: Arc<Public>,
    model: Arc<PredModel>,
    jobs: Vec<ScoreJob>,
}

impl Ready {
    fn of(&self, b: &Builder, r: &Request) -> bool {
        Arc::ptr_eq(&self.catalog, &b.catalog) && Arc::ptr_eq(&self.public, &r.public) && Arc::ptr_eq(&self.model, &r.model)
    }
}

/// The whole library scored behind the last list (its warm flag, when): the list after the next play starts from it.
struct Scored {
    choices: Choices,
    warm: bool,
    at: std::time::Instant,
}

/// A session older than this has cooled or tired too far for its scoring to stand for the next list.
const SCORED_FOR: std::time::Duration = std::time::Duration::from_secs(900);

pub struct Builder {
    pub store: Arc<RwLock<FeatStore>>,
    pub(crate) catalog: Arc<HashMap<String, Arc<Inst>>>, // shared with each publication: a change makes a new one
    order: Vec<String>, // catalogue order: library, then website; equal-valued copies of a chart resolve by it
    rated: HashMap<String, f64>,
    rated_calc: String,
    catalog_key: Option<CatalogKey>,
    index_size: usize, // converts indexed before the next publication; grows, so the first show up quickly
    catalog_error: String,
    // The store outlives the catalogue: a playlist switch (other keymodes, converts, Invert) re-decoded and re-scored every
    // analysed chart, 7–24 s a switch (profile 2026-12-06). It resets only with the calculator, predictor or client.
    store_key: Option<(String, String, String)>,
    loaded: HashSet<String>, // charts whose stored rows up to `loaded_rowid` are all in the store
    // The whole library (every keymode) until it changes: a playlist switch re-read it and stat'ed every chart file, and
    // the convert index re-read it on every pass.
    library: Option<((Option<i64>, String), Arc<Vec<Inst>>, String)>,
    loaded_rowid: i64,
    loaded_from: &'static str, // the table those ids are of (`feats::schema`)
    web: HashSet<String>,
    window: Option<Vec<(i64, u64, u64)>>,
    ready: Option<Ready>,
    asked: Option<Asks>, // what the last published list was asked for, but the session
    scored: Option<Scored>,
    changed: HashSet<String>, // charts with rows stored since `scored`
    installed_md5: HashSet<String>,
    pub prm: Arc<Params>,
    pub wanted: Arc<dyn Fn() -> bool + Send + Sync>, // a newer request is waiting, or the app is closing
    pub busy: Arc<dyn Fn() -> bool + Send + Sync>,   // the existing gameplay pause policy
    pub game: Arc<dyn Fn() -> bool + Send + Sync>,   // the game is running
    pub emit: Arc<dyn Fn(Update) + Send + Sync>,
}

fn job(sha: &str, inst: &Inst) -> ScoreJob {
    ScoreJob { sha: sha.to_string(), key: inst.md5.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| inst.sha256.clone()), bid: None, md5: inst.md5.clone().unwrap_or_default(),
               keys: inst.keys, installed: inst.installed, playcount: inst.playcount.unwrap_or(0) as f64, convert: inst.convert_of.is_some(), source_web: inst.convert_of.is_some() && inst.source_web }
}

fn publish_job(sha: &str, inst: &Inst, public: &Public) -> ScoreJob {
    ScoreJob { bid: inst.md5.as_ref().and_then(|m| public.md5_bid.get(m).copied()), ..job(sha, inst) }
}

impl Builder {
    pub fn new(store: Arc<RwLock<FeatStore>>, prm: Arc<Params>) -> Builder {
        Builder { store, catalog: Arc::default(), ready: None, order: Vec::new(), rated: HashMap::default(), rated_calc: String::new(), catalog_key: None, catalog_error: String::new(), store_key: None, loaded: HashSet::new(), library: None, loaded_rowid: 0, loaded_from: "", web: HashSet::new(), window: None, asked: None, scored: None, changed: HashSet::new(), installed_md5: HashSet::new(), index_size: 256,
                  prm, wanted: Arc::new(|| false), busy: Arc::new(|| false), game: Arc::new(|| false), emit: Arc::new(|_| {}) }
    }

    /// A failed build's catalogue is not reusable.
    pub fn reset(&mut self) {
        (self.catalog_key, self.library) = (None, None);
    }

    /// The library under `library_version` (bumped only when it changes) and this client.
    fn library(&mut self, db: &Db, client: &str) -> Result<(Arc<Vec<Inst>>, String)> {
        let key = (kv_get(db, "library_version").and_then(|v| v.as_i64()), client.to_string());
        if self.library.as_ref().is_none_or(|l| l.0 != key) {
            let (full, error) = library(db, client)?;
            self.library = Some((key, Arc::new(full), error));
        }
        let l = self.library.as_ref().unwrap();
        Ok((l.1.clone(), l.2.clone()))
    }

    /// Worker._restore_local: the last list's references under this session, before the library is read. Saved choices
    /// are only chart/rate references, so they survive a calculator update and predictions are always current.
    pub fn restore(&mut self, db: &Db, r: &Request, refs: &[(String, f64)], installed: &mut dyn Iterator<Item = &Arc<Inst>>) -> Result<(Arc<ChoiceList>, Arc<HashMap<String, Arc<Inst>>>)> {
        // only the listed charts and what they are made from: reading every convert and Invert chart took 1.5 s
        let mut listed: HashSet<String> = refs.iter().map(|x| x.0.clone()).collect();
        let sources: Vec<Option<String>> = refs.iter().map(|x| db.prepare_cached("SELECT source FROM mod_charts WHERE sha=?")?.query_row([&x.0], |r| r.get(0)).optional()).collect::<Result<_>>()?;
        listed.extend(sources.into_iter().flatten());
        self.catalog = installed.filter(|i| listed.contains(&i.sha256)).map(|i| (i.sha256.clone(), i.clone())).collect::<HashMap<_, _>>().into();
        self.apply_converts(db, &r.converts, Some(&listed))?; // a saved list is half converts on 10K, none with a library row
        self.apply_inverts(db, wants_invert(r).then(|| invert_tag(&r.client)), Some(&listed))?;
        let key = |sha: &str, rate: f64| format!("{sha}@{rate:.3}|{}", r.calc);
        let mut rows: HashMap<String, crate::rows::Row> = crate::rows::of_keys(db, &refs.iter().map(|x| key(&x.0, x.1)).collect::<Vec<_>>())?.into_iter().map(|x| (x.key.clone(), x)).collect();
        let mut store = FeatStore::new(crate::rows::packer());
        let (mut catalog, mut order): (HashMap<String, Arc<Inst>>, Vec<String>) = Default::default();
        let mut found = Vec::new();
        for (sha, rate) in refs {
            let Some(inst) = self.catalog.get(sha) else { continue };
            if let Some(row) = rows.remove(&key(sha, *rate)) {
                found.push((sha, *rate, row.pack.clone()));
                store.put_entry(sha, row.entry, row.pack);
                if catalog.insert(sha.clone(), inst.clone()).is_none() {
                    order.push(sha.clone());
                }
            }
        }
        let allowed: Vec<i64> = if r.mode == "nps" { r.keys.clone() } else { r.skills_keys.clone() };
        let tables = (r.tables_for)(&allowed);
        let selected = skills::normalize(&r.selected_skills);
        let mut memo = Choices::new(order.clone(), Forecast { calc: r.calc.clone(), predictor: r.predictor.clone(), band_z: ms_model::predict::BAND_Z });
        let jobs: Vec<ScoreJob> = order.iter().map(|s| publish_job(s, &catalog[s], &r.public)).collect();
        r.model.score_into(&mut memo, &tables, &store, &jobs, &selected, &r.tuning, &r.targets, r.rates, r.mode == "skills", !selected.is_empty(), r.nps_weight, ms_data::store::now())
            .map_err(rusqlite::Error::InvalidParameterName)?;
        // joins the shared store: replacing it emptied another tab's loaded charts
        let mut shared = self.store.write().unwrap();
        for (sha, rate, pack) in found {
            if let Some(e) = ms_model::predict::unpack(&pack).filter(|_| !shared.has_rate(sha, rate)) {
                shared.put_entry(sha, e, pack);
            }
        }
        drop(shared);
        Ok((Arc::new(memo.snapshot()), Arc::new(catalog)))
    }

    fn wait_idle(&self) -> bool {
        while (self.busy)() {
            if (self.wanted)() {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        !(self.wanted)()
    }

    /// Website charts join NPS and Skills alike, marked not installed (Next offers the download). Only charts leaving or
    /// entering the window change; the installed library's analyses stay.
    fn swap_web(&mut self, db: &Db, r: &Request, allowed: &[i64], reaches: Option<&HashMap<i64, (f64, f64)>>, web: Option<&Web>) -> Result<()> {
        let mut wanted: HashMap<String, (usize, Vec<f64>)> = HashMap::default();
        if let Some(web) = web {
            for (i, m) in web.maps.iter().enumerate() {
                let chart = web_dir().join("osu").join(format!("{}.osu", m.sha));
                if !allowed.contains(&m.keys) || self.installed_md5.contains(&m.file_md5) || !chart.is_file() {
                    continue;
                }
                if let Some(rates) = web.window_rates(i, reaches.and_then(|x| x.get(&m.keys)).copied()) {
                    wanted.insert(m.sha.clone(), (i, rates));
                }
            }
        }
        let mut store = self.store.write().unwrap();
        for sha in self.web.iter().filter(|s| !wanted.contains_key(*s)).cloned().collect::<Vec<_>>() {
            Arc::make_mut(&mut self.catalog).remove(&sha);
            store.drop_chart(&sha);
            self.loaded.remove(&sha);
        }
        let mut added = Vec::new();
        let mut adding: Vec<(&String, &(usize, Vec<f64>))> = wanted.iter().filter(|x| !self.catalog.contains_key(x.0)).collect();
        adding.sort_by_key(|x| x.1 .0);
        for (sha, (i, rates)) in adding {
            let (web, m) = (web.unwrap(), &web.unwrap().maps[*i]);
            let inst = Inst { sha256: sha.clone(), beatmap_id: Some(m.bid), set_id: Some(m.set_id), md5: Some(m.file_md5.clone()), online_md5: Some(m.file_md5.clone()), status: m.status, keys: m.keys,
                              artist: m.artist.clone(), title: m.title.clone(), version: m.version.clone(), creator: Some(m.creator.clone()), path: Some(web_dir().join("osu").join(format!("{sha}.osu"))),
                              installed: false, playcount: Some(m.playcount), ..Inst::default() };
            let bid = r.public.md5_bid.get(&m.file_md5).copied();
            for &rate in rates {
                if !offerable(rate, &r.client) {
                    continue;
                }
                // Replace only offered web anchors; current SQLite below still wins.
                let public = bid.filter(|&b| public_current(&r.public, b, &m.file_md5, &r.calc))
                    .and_then(|b| r.public.feature(b, rate)).filter(|f| matches!(f, Val::Dict(d) if d.f("keys") as i64 == m.keys));
                if let Some(Val::Dict(f)) = public.or_else(|| web.feature(*i, rate)) {
                    store.put(sha, rate, &f);
                }
            }
            Arc::make_mut(&mut self.catalog).insert(sha.clone(), Arc::new(inst));
            added.push(sha.clone());
        }
        self.order.retain(|s| self.catalog.contains_key(s));
        self.order.extend(added.iter().cloned());
        drop(store);
        if self.loaded_rowid != 0 {
            // The SQLite cursor already passed these charts' rows: read just theirs (primary-key range per chart).
            crate::rows::of_charts(db, &added, &mut |rows| {
                put_rows(&mut self.store.write().unwrap(), rows, r, &|_| true);
                true
            })?;
        }
        self.web.retain(|s| wanted.contains_key(s));
        self.web.extend(added);
        Ok(())
    }

    /// Indexed converts join the catalogue when enabled. An imported one is a library row by now: it stays a convert, and
    /// leaves with its setting.
    fn apply_converts(&mut self, db: &Db, enabled: &[(i64, Vec<i64>)], only: Option<&HashSet<String>>) -> Result<()> {
        let mut gone: HashSet<String> = HashSet::new();
        // a convert leaves with its source: a chart deleted or hidden in lazer (user 2026-11-25) is no longer in `installed`
        let library: HashSet<String> = if only.is_some() { HashSet::new() } else { db.prepare("SELECT sha256 FROM installed")?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()? };
        let mut one = db.prepare_cached("SELECT 1 FROM installed WHERE sha256=?")?;
        for row in crate::converts::rows(db, only)? {
            let present = row.source_web || row.convert_of.as_ref().is_some_and(|s| if only.is_some() { one.exists([s]).unwrap_or(false) } else { library.contains(s) });
            let enabled = present && !row.sound_diff() && enabled.iter().any(|(t, s)| *t == row.keys && s.contains(&row.source_keys));
            let sha = row.sha256.clone();
            match Arc::make_mut(&mut self.catalog).get_mut(&sha) {
                Some(_) if !enabled => {
                    Arc::make_mut(&mut self.catalog).remove(&sha);
                    gone.insert(sha);
                }
                Some(inst) => {
                    let inst = Arc::make_mut(inst);
                    (inst.convert_of, inst.source_keys, inst.source_web) = (row.convert_of, row.source_keys, row.source_web);
                }
                None if enabled => {
                    self.order.push(sha.clone());
                    Arc::make_mut(&mut self.catalog).insert(sha, Arc::new(row));
                }
                None => {}
            }
        }
        if !gone.is_empty() {
            self.order.retain(|s| !gone.contains(s));
        }
        Ok(())
    }

    /// Charts already rated under Invert join the catalogue while the Inverse mod skill is picked, each beside its source.
    fn apply_inverts(&mut self, db: &Db, tag: Option<&str>, only: Option<&HashSet<String>>) -> Result<()> {
        Arc::make_mut(&mut self.catalog).retain(|_, i| i.invert_of.is_none());
        let catalog = &self.catalog;
        self.order.retain(|s| catalog.contains_key(s));
        let Some(tag) = tag else { return Ok(()) };
        let rows: Vec<(String, String, Option<String>)> = db.prepare("SELECT sha, source, md5 FROM mod_charts WHERE tag=?")?.query_map([tag], |x| Ok((x.get(0)?, x.get(1)?, x.get(2)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut hashed = Vec::new();
        for (sha, source, md5) in rows.into_iter().filter(|x| only.is_none_or(|o| o.contains(&x.0))) {
            // a convert is in the catalogue while its keymode's converts are on: under Invert it is a source like your own maps
            // (user 2026-11-21: 10K has few easy maps of its own); a website chart isn't
            let Some(src) = self.catalog.get(&source).filter(|i| i.installed || i.convert_of.is_some()) else { continue };
            // its md5 is what a play of it records (worker::as_played); rows from before the md5 column are hashed once
            let Some(md5) = md5.or_else(|| {
                let md5 = crate::engine::hashes(&crate::modcharts::bytes(db, &sha)?).1;
                hashed.push((md5.clone(), sha.clone()));
                Some(md5)
            }) else { continue };
            let inst = invert_inst(src, &sha, md5, tag);
            self.order.push(sha.clone());
            Arc::make_mut(&mut self.catalog).insert(sha, Arc::new(inst));
        }
        if !hashed.is_empty() {
            let tx = db.unchecked_transaction()?;
            for (md5, sha) in &hashed {
                tx.execute("UPDATE mod_charts SET md5=? WHERE sha=?", [md5, sha])?;
            }
            tx.commit()?;
        }
        Ok(())
    }

    /// Rates the next installed charts near the target under Invert and adds them to the catalogue; false: nothing left.
    fn index_inverts(&mut self, db: &Db, r: &Request, reaches: Option<&HashMap<i64, (f64, f64)>>) -> Result<bool> {
        if !wants_invert(r) {
            return Ok(false);
        }
        let tag = invert_tag(&r.client);
        let done: HashSet<String> = db.prepare("SELECT source FROM mod_charts WHERE tag=?")?.query_map([tag], |x| x.get(0))?.collect::<rusqlite::Result<_>>()?;
        let mut source = crate::evidence::FeatureSource { public: r.public.clone(), calc: r.calc.clone(), cache: Default::default() };
        let mut jobs: Vec<(Arc<Inst>, Vec<u8>)> = Vec::new();
        let root = crate::catalog::local_origin(&r.client).1;
        for sha in &self.order {
            let inst = &self.catalog[sha];
            // stable's Invert chart is written beside its source: only a map already in Songs
            let holds = inst.installed || (inst.convert_of.is_some() && tag != crate::modcharts::STABLE_INVERT);
            if !holds || inst.invert_of.is_some() || done.contains(sha) {
                continue;
            }
            // Invert turns gaps into holds: its rating is the source's under `invert_rating`, ±its spread, at this tab's rates
            // (0.55-2× let 98 % of the library through: 52k charts rated, user 2026-11-21)
            let window = reaches.and_then(|x| x.get(&inst.keys)).copied();
            let rated = source.lookup(db, &source.key(sha, 1.))?.map(|f| invert_rating(inst.keys, f.f("overall")));
            if window.zip(rated).is_some_and(|(w, v)| v * r.rates.1 * INVERT_SPREAD < w.0 || v * r.rates.0 / INVERT_SPREAD > w.1) {
                continue;
            }
            let Some(data) = chart_bytes(db, inst, &root).and_then(|d| crate::modcharts::build(&d, tag)) else { continue };
            jobs.push((inst.clone(), data));
            if jobs.len() == self.index_size {
                break;
            }
        }
        if jobs.is_empty() {
            return Ok(false);
        }
        self.index_size = (self.index_size * 4).min(4096);
        let cores = std::thread::available_parallelism().map_or(4, |x| x.get());
        let threads = if (self.game)() { (cores / 4).max(1) } else { workers(None) };
        let data: Vec<(Vec<u8>, Vec<f64>)> = jobs.iter().map(|(_, d)| (d.clone(), vec![1.])).collect();
        let done = features_batch(&data, threads, &self.prm);
        // the ratings are committed before what points at them: they are in another file
        let shas: Vec<String> = jobs.iter().map(|(_, bytes)| crate::engine::hashes(bytes).0).collect();
        let tx = db.unchecked_transaction()?;
        for (sha, fs) in shas.iter().zip(&done).filter_map(|(s, r)| Some((s, r.as_ref().ok()?))) {
            for (rate, f) in fs {
                ms_data::feats::put(&tx, &format!("{sha}@{rate:.3}|{}", r.calc), &Val::Dict(f.clone()))?;
            }
        }
        tx.commit()?;
        let tx = db.unchecked_transaction()?;
        let mut store = self.store.write().unwrap();
        for ((inst, bytes), result) in jobs.iter().zip(done) {
            let (sha, md5) = crate::modcharts::register(db, &inst.sha256, tag, bytes)?;
            let Ok(fs) = result else { continue };
            for (rate, f) in fs {
                store.put(&sha, rate, &f);
            }
            if !self.catalog.contains_key(&sha) {
                self.order.push(sha.clone());
                Arc::make_mut(&mut self.catalog).insert(sha.clone(), Arc::new(invert_inst(inst, &sha, md5, tag)));
            }
        }
        drop(store);
        tx.commit()?;
        Ok(true)
    }

    /// Converts the next charts, analyses them at 1× and adds them to the catalogue; false: nothing left.
    fn index_converts(&mut self, db: &Db, r: &Request, web: Option<&Web>, reaches: Option<&HashMap<i64, (f64, f64)>>) -> Result<bool> {
        if r.converts.is_empty() {
            return Ok(false);
        }
        let (library, _) = self.library(db, &r.client)?;
        let (none, root) = (HashMap::default(), crate::catalog::local_origin(&r.client).1);
        let mut source = crate::evidence::FeatureSource { public: r.public.clone(), calc: r.calc.clone(), cache: Default::default() };
        // A source's 1× rating, kept across requests for this calc: every list request re-decoded up to ~50k feature
        // records one query each to read one number (2026-11-17 audit). A chart analysed later has no entry yet: None
        // ("unrated converts anyway") is not kept.
        if self.rated_calc != r.calc {
            (self.rated, self.rated_calc) = (HashMap::default(), r.calc.clone());
        }
        let memo = &mut self.rated;
        let mut rated = |sha: &str| {
            if let Some(&v) = memo.get(sha) {
                return Some(v);
            }
            let key = source.key(sha, 1.);
            let v = source.lookup(db, &key).ok().flatten().map(|f| f.f("overall"));
            if let Some(v) = v {
                memo.insert(sha.to_string(), v);
            }
            v
        };
        let jobs = crate::converts::pending(db, &library, web, &self.installed_md5, &r.converts, reaches.unwrap_or(&none), &mut rated, &root, self.index_size)?;
        if jobs.is_empty() {
            return Ok(false);
        }
        self.index_size = (self.index_size * 4).min(4096);
        let cores = std::thread::available_parallelism().map_or(4, |x| x.get());
        let threads = if (self.game)() { (cores / 4).max(1) } else { workers(None) };
        let prm = self.prm.clone();
        let done = ms_calc::background::background_map(&jobs, threads, |j| crate::converts::run(j, &prm));
        // the ratings are committed before what points at them: they are in another file
        let tx = db.unchecked_transaction()?;
        for d in done.iter().flatten() {
            for (rate, f) in &d.features {
                ms_data::feats::put(&tx, &format!("{}@{rate:.3}|{}", d.sha, r.calc), &Val::Dict(f.clone()))?;
            }
        }
        tx.commit()?;
        let tx = db.unchecked_transaction()?;
        let mut store = self.store.write().unwrap();
        for (job, result) in jobs.iter().zip(&done) {
            crate::converts::store(db, job, result.as_ref().ok())?;
            let Ok(d) = result else { continue };
            for (rate, f) in &d.features {
                store.put(&d.sha, *rate, f);
            }
            if !self.catalog.contains_key(&d.sha) {
                self.order.push(d.sha.clone());
                Arc::make_mut(&mut self.catalog).insert(d.sha.clone(), Arc::new(crate::converts::inst(job, d)));
            }
        }
        drop(store);
        tx.commit()?;
        Ok(true)
    }

    /// The stored rows of catalogue charts the store hasn't loaded yet (a chart that joined with a playlist switch).
    fn load_missing(&mut self, db: &Db, r: &Request) -> Result<bool> {
        let missing: Vec<String> = self.order.iter().filter(|s| !self.loaded.contains(*s)).cloned().collect();
        if self.loaded_rowid == 0 {
            self.loaded.extend(missing); // load_new reads them with everything else
            return Ok(true);
        }
        for page in missing.chunks(512) {
            if !self.wait_idle() {
                return Ok(false);
            }
            crate::rows::of_charts(db, page, &mut |rows| {
                put_rows(&mut self.store.write().unwrap(), rows, r, &|_| true);
                true
            })?;
            self.loaded.extend(page.iter().cloned());
        }
        Ok(true)
    }

    /// Features stored since the last request: a stored row never changes in place, so newer rows have higher ids.
    fn load_new(&mut self, db: &Db, r: &Request) -> Result<bool> {
        let schema = ms_data::feats::schema(db)?;
        if schema != self.loaded_from {
            (self.loaded_from, self.loaded_rowid) = (schema, 0); // the rows moved to their own file: numbered anew
        }
        let upper = ms_data::feats::newest(db, schema)?;
        if self.loaded_rowid >= upper {
            return Ok(true);
        }
        let changed = std::cell::RefCell::new(HashSet::new());
        let wanted = |sha: &str| {
            let wanted = self.loaded.contains(sha) || self.catalog.contains_key(sha);
            if wanted && self.scored.is_some() && !changed.borrow().contains(sha) {
                changed.borrow_mut().insert(sha.to_string());
            }
            wanted
        };
        let read = crate::rows::after(db, schema, self.loaded_rowid, upper, &mut |rows| {
            put_rows(&mut self.store.write().unwrap(), rows, r, &wanted);
            self.wait_idle()
        });
        self.changed.extend(changed.into_inner());
        let whole = match read {
            Err(_) if ms_data::feats::schema(db)? != schema => return self.load_new(db, r), // the move ended under this read
            x => x?,
        };
        if whole {
            self.loaded_rowid = upper; // a stopped read starts over: its packed rows come first, in another order than the ids
        }
        Ok(whole)
    }

    /// `store`: the caller's own guard. A second read of the lock while a writer waits for the first stops both for good
    /// (G835LX 2026-12-23: a list after a play against the worker aiming its pick).
    fn snapshot(&self, r: &Request, list: ChoiceList, failed: usize, store: &FeatStore) -> Update {
        let total = self.catalog.len();
        let analyzed = self.catalog.keys().filter(|s| store.current(s)).count();
        Update::Ready(Published { mode: r.mode.clone(), candidates: Arc::new(list), catalog: self.catalog.clone(), selected_skills: r.selected_skills.clone(),
                                  total, analyzed, failed, error: self.catalog_error.clone(), revision: r.revision, generation: r.generation,
                                  keys_by_mode: (r.keys.clone(), r.skills_keys.clone()) })
    }

    /// The store and the analysis order behind a request: the public rows and the scoring jobs once a library, a fit and a public pack
    /// (`Ready`), what the fit and the skills make of each new row → (charts without an analysis, charts with an old one).
    fn prepare(&mut self, r: &Request, tables: &PredSession, selected: &[String], laps: &mut ms_data::laps::Laps) -> (Vec<String>, Vec<String>) {
        let ready = self.ready.take().filter(|x| x.of(self, r));
        if ready.is_none() {
            // Public features of the installed revisions fill what the local cache lacks.
            {
                let mut store = self.store.write().unwrap();
                for (sha, inst) in self.catalog.iter() {
                    let Some(md5) = inst.md5.as_ref() else { continue };
                    let Some(&bid) = r.public.md5_bid.get(md5) else { continue };
                    if !public_current(&r.public, bid, md5, &r.calc) {
                        continue;
                    }
                    for rate in r.public.rates(bid) {
                        if offerable(rate, &r.client) && !store.has_rate(sha, rate) {
                            if let Some(Val::Dict(f)) = r.public.feature(bid, rate).filter(|f| matches!(f, Val::Dict(d) if d.f("keys") as i64 == inst.keys)) {
                                store.put(sha, rate, &f);
                            }
                        }
                    }
                }
            }
        }
        r.public.release(); // its pages were a sixth of the peak until the build was through
        laps.lap("public rows");
        // Deterministic per-chart order spreads unplayed coverage across collections.
        let (mut unknown, mut enrich): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
        {
            let store = self.store.read().unwrap();
            for sha in &self.order {
                if !store.contains(sha) {
                    unknown.push(sha.clone());
                } else if !store.current(sha) {
                    enrich.push(sha.clone());
                }
            }
            unknown.sort_by_key(|s| Sha256::digest(s.as_bytes()));
            // Don't analyse only the global density leaders before variety exists: strong representatives of every
            // pattern and mode interleave; all of the remaining library still receives coverage.
            let nearest = |s: &str| store.rates(s).into_iter().min_by(|a, b| (a - 1.).abs().total_cmp(&(b - 1.).abs())).unwrap_or(1.);
            let mut sorted: Vec<(f64, String)> = enrich.drain(..).map(|s| {
                let v = r.model.initial_value(&store, &publish_job(&s, &self.catalog[&s], &r.public), nearest(&s), tables, r.targets.for_chart(self.catalog[&s].keys, None, &s));
                (v.unwrap_or(0.), s)
            }).collect();
            sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut groups: BTreeMap<(i64, &'static str), VecDeque<String>> = BTreeMap::new();
            for (_, sha) in sorted {
                let g = store.group(&sha, nearest(&sha), &r.model).unwrap_or("rice");
                groups.entry((self.catalog[&sha].keys, g)).or_default().push_back(sha);
            }
            while !groups.is_empty() {
                groups.retain(|_, q| {
                    if let Some(s) = q.pop_front() {
                        enrich.push(s);
                    }
                    !q.is_empty()
                });
            }
        }
        laps.lap("analysis order");
        let ready = ready.unwrap_or_else(|| Ready { catalog: self.catalog.clone(), public: r.public.clone(), model: r.model.clone(),
                                                    jobs: self.order.iter().filter_map(|s| self.catalog.get(s).map(|i| publish_job(s, i, &r.public))).collect() });
        // what this fit and these skills make of each chart, once: the scoring after every play reads it
        self.store.write().unwrap().aimed(&r.model, selected, &r.tuning);
        let made = self.store.read().unwrap().prepared(&r.model, &ready.jobs);
        self.store.write().unwrap().keep(made);
        self.ready = Some(ready);
        laps.lap("fit");
        (unknown, enrich)
    }

    fn keep_scored(&mut self, choices: &Choices, warm: bool) {
        self.scored = Some(Scored { choices: choices.clone(), warm, at: std::time::Instant::now() });
        self.changed.clear();
    }

    /// One request, published once: the whole library re-predicted and the charts that can reach the top analysed at their
    /// exact rates (user 2026-11-13: "merge them all into 1 stage") when too few are there without. Analysis goes on unpublished and joins
    /// the next request; returns when finished or superseded.
    pub fn build(&mut self, db: &Db, r: &Request) -> Result<()> {
        if r.mode != "nps" && r.mode != "skills" {
            return Ok(()); // PP never waits for an invisible tab
        }
        let allowed: Vec<i64> = if r.mode == "nps" { r.keys.clone() } else { r.skills_keys.clone() };
        let mut laps = ms_data::laps::Laps::default();
        let imported = kv_get(db, "library_version").and_then(|v| v.as_i64()); // bumped only when the library changes
        let web_path = web_dir().join("web.msp");
        let web_mtime = std::fs::metadata(&web_path).and_then(|m| m.modified()).ok();
        // another calculator's website list (the background carry hasn't reached it yet) offers nothing: its ratings aren't ours
        let web = web_mtime.and_then(|_| Web::shared().ok()).filter(|w| w.calc == r.calc);
        let reaches = (web_mtime.is_some() || !r.converts.is_empty() || wants_invert(r)).then(|| reach(&r.model, &allowed, &r.targets, &r.model.c));
        let window = reaches.as_ref().map(|x| {
            let mut v: Vec<(i64, u64, u64)> = x.iter().map(|(k, (a, b))| (*k, a.to_bits(), b.to_bits())).collect();
            v.sort_unstable();
            v
        });
        laps.lap("website file");
        // The website window follows the accuracy target: a target change swaps only the website charts. Keying the
        // whole catalogue on it re-decoded every analysed chart (user 2026-10-31).
        let store_key = Some((r.calc.clone(), r.predictor.clone(), r.client.clone()));
        if store_key != self.store_key {
            *self.store.write().unwrap() = FeatStore::new(crate::rows::packer());
            (self.store_key, self.catalog_key, self.loaded_rowid) = (store_key, None, 0);
            self.loaded.clear();
            self.web.clear();
        }
        let catalog_key = Some((r.calc.clone(), allowed.clone(), imported, web_mtime, r.client.clone(), r.converts.clone(), wants_invert(r)));
        if catalog_key != self.catalog_key {
            let (full, error) = self.library(db, &r.client)?;
            self.catalog_error = error;
            self.installed_md5 = full.iter().filter_map(|i| i.md5.clone()).collect();
            self.order = full.iter().filter(|i| allowed.contains(&i.keys)).map(|i| i.sha256.clone()).collect();
            self.catalog = Arc::new(full.iter().filter(|i| allowed.contains(&i.keys)).map(|i| (i.sha256.clone(), Arc::new(i.clone()))).collect());
            self.apply_converts(db, &r.converts, None)?;
            self.apply_inverts(db, wants_invert(r).then(|| invert_tag(&r.client)), None)?;
            self.index_size = 256;
            self.catalog_key = catalog_key;
            {
                let mut store = self.store.write().unwrap();
                for sha in self.web.drain() {
                    store.drop_chart(&sha);
                    self.loaded.remove(&sha);
                }
            }
            self.swap_web(db, r, &allowed, reaches.as_ref(), web.as_ref())?;
            self.window = window;
        } else if window != self.window {
            self.swap_web(db, r, &allowed, reaches.as_ref(), web.as_ref())?;
            self.window = window;
        }
        laps.lap("catalogue");
        if !self.load_missing(db, r)? || !self.load_new(db, r)? {
            return Ok(());
        }
        laps.lap("stored rows");
        let tables = (r.tables_for)(&allowed);
        let skills_mode = r.mode == "skills";
        let selected = skills::normalize(&r.selected_skills);
        let forecast = Forecast { calc: r.calc.clone(), predictor: r.predictor.clone(), band_z: ms_model::predict::BAND_Z };
        let score = |choices: &mut Choices, jobs: &[ScoreJob], store: &FeatStore| {
            r.model.score_into(choices, &tables, store, jobs, &selected, &r.tuning, &r.targets, r.rates, skills_mode, !selected.is_empty(), r.nps_weight, ms_data::store::now()).map_err(rusqlite::Error::InvalidParameterName)
        };
        let memo_forecast = forecast.clone();
        let asks: Asks = (r.mode.clone(), self.catalog_key.clone(), self.window.clone(), selected.clone(), r.tuning.clone(), r.targets.clone(), (r.rates.0, r.rates.1, r.nps_weight));
        // `shown`: the request's list is out. Only an empty one (nothing analysed yet) is replaced by the first that isn't.
        let (mut bad, mut count, mut emitted, mut shown) = (HashMap::<String, String>::default(), 0usize, false, false);
        // The same list under a new session: enough maps stand at their targets already, and that is the request's one publication.
        // The exact rates of others (2–3 s of analysis after every play) join the next request's. With the same library and fit
        // nothing else comes before it either.
        let again = self.asked.as_ref() == Some(&asks);
        let mut prepared = (!again || !self.ready.as_ref().is_some_and(|x| x.of(self, r))).then(|| self.prepare(r, &tables, &selected, &mut laps));
        let last = self.scored.take().filter(|s| again && prepared.is_none() && s.warm == tables.warm && s.at.elapsed() < SCORED_FOR);
        let mut memo = last.as_ref().map_or_else(|| Choices::new(self.order.clone(), forecast), |s| s.choices.unscored_copy());
        laps.lap("order");
        if again {
            let store = self.store.read().unwrap();
            let all = &self.ready.as_ref().unwrap().jobs;
            // One play moves the whole library's forecasts by a little: its list is dealt from the scoring behind the one before,
            // with the played and the newly analysed charts scored now (user 2026-12-23: a list's maps may differ a little for
            // speed). The worker forecasts every row it shows under the session as it is.
            let started = match last {
                Some(mut last) => {
                    let jobs: Vec<ScoreJob> = all.iter().filter(|j| self.changed.contains(&j.sha) || tables.charts.contains_key(&j.key)).cloned().collect();
                    score(&mut last.choices, &jobs, &store)?;
                    laps.lap("scoring");
                    Some(last.choices.snapshot())
                }
                None => None,
            };
            let standing = started.is_some();
            let snapshot = match started {
                Some(list) => list,
                None => {
                    score(&mut memo, all, &store)?;
                    memo.snapshot()
                }
            };
            laps.lap(if standing { "choices" } else { "scoring" });
            if snapshot.items.len() >= ENOUGH {
                (emitted, shown) = (true, true);
                (self.emit)(self.snapshot(r, snapshot, bad.len(), &store));
                laps.lap("publication");
                laps.log("list build", 1.);
            }
            drop(store);
            if standing {
                // the store let go between parts: the worker writes the rate it aims the list's first row at
                for part in all.chunks(8192) {
                    score(&mut memo, part, &self.store.read().unwrap())?;
                }
                laps.lap("scoring behind");
            }
            self.keep_scored(&memo, tables.warm);
        }
        if !self.wait_idle() {
            return Ok(());
        }
        let (unknown, enrich) = prepared.take().unwrap_or_else(|| self.prepare(r, &tables, &selected, &mut laps));
        let (mut told, mut unreported) = (std::time::Instant::now(), false); // last progress note, work since it
        let (mut refined, mut refined_counts, mut groups_done): (Vec<(String, f64)>, HashMap<String, u32>, BTreeMap<(i64, String), u32>) = Default::default();
        let mut pending_unknown: VecDeque<String> = unknown.into();
        let mut pending_enrich: VecDeque<String> = enrich.into();
        loop {
            if !self.wait_idle() {
                return Ok(());
            }
            let pass = std::time::Instant::now();
            let mut front = {
                let store = self.store.read().unwrap();
                let unscored: Vec<ScoreJob> = memo.unscored().iter().filter_map(|s| self.catalog.get(s).map(|i| publish_job(s, i, &r.public))).collect();
                score(&mut memo, &unscored, &store)?;
                let blocked: HashSet<String> = refined_counts.iter().filter(|x| *x.1 >= 6).map(|x| x.0.clone()).chain(bad.keys().cloned()).collect();
                laps.lap("scoring");
                memo.proposals(&refined, &blocked)
            };
            let mut jobs: Vec<(String, f64)> = Vec::new();
            {
                let store = self.store.read().unwrap();
                let group_of = |sha: &str, rate: f64| -> (i64, String) {
                    let near = store.rates(sha).into_iter().min_by(|a, b| (a - rate).abs().total_cmp(&(b - rate).abs())).unwrap_or(rate);
                    (self.catalog[sha].keys, store.group(sha, near, &r.model).unwrap_or("rice").to_string())
                };
                front.sort_by(|a, b| {
                    let score = |p: &(f64, String, f64)| p.0 - 0.45 * f64::from(*groups_done.get(&group_of(&p.1, p.2)).unwrap_or(&0)).ln_1p();
                    score(b).total_cmp(&score(a))
                });
                if count < 160 {
                    for (_, sha, wanted) in &front {
                        let rate = snap(*wanted, &r.client);
                        if rate != *wanted {
                            refined.push((sha.clone(), *wanted)); // the frontier stops offering a rate this client lacks
                        }
                        if store.has_rate(sha, rate) {
                            continue;
                        }
                        let seen = refined.iter().any(|x| x.0 == *sha && x.1 == rate);
                        if !seen && !bad.contains_key(sha) && refined_counts.get(sha).copied().unwrap_or(0) < 6 {
                            jobs.push((sha.clone(), rate));
                            refined.push((sha.clone(), rate));
                            *refined_counts.entry(sha.clone()).or_insert(0) += 1;
                            *groups_done.entry(group_of(sha, rate)).or_insert(0) += 1;
                            // 32 a pass: every pass rescans the library; 32 analyse in ~0.1 s.
                            if jobs.len() >= 32 {
                                break;
                            }
                        }
                    }
                }
            }
            let take = |pending_enrich: &mut VecDeque<String>, pending_unknown: &mut VecDeque<String>, bad: &HashMap<String, String>, store: &FeatStore| -> Vec<(String, f64)> {
                let mut out = Vec::new();
                // a chart without a row yet waits for the background carry, which moves its stored row here far sooner than
                // an analysis from nothing would (`Worker::carry_rest`)
                let unknown = if ms_data::store::CARRYING.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { 40 };
                for (queue, n) in [(pending_enrich, 24), (pending_unknown, unknown)] {
                    for _ in 0..n.min(queue.len()) {
                        let sha = queue.pop_front().unwrap();
                        if !bad.contains_key(&sha) {
                            let rate = store.rates(&sha).into_iter().min_by(|a, b| (a - 1.).abs().total_cmp(&(b - 1.).abs())).unwrap_or(1.);
                            out.push((sha, rate));
                        }
                    }
                }
                out
            };
            laps.lap("frontier");
            // Else once the frontier asks for no more rates.
            if !shown && jobs.is_empty() {
                let snapshot = memo.snapshot();
                if !emitted || !snapshot.items.is_empty() {
                    (emitted, shown) = (true, !snapshot.items.is_empty());
                    let update = self.snapshot(r, snapshot, bad.len(), &self.store.read().unwrap());
                    (self.emit)(update);
                    laps.lap("publication");
                    laps.log("list build", 1.);
                }
                if shown {
                    self.keep_scored(&memo, tables.warm);
                    self.asked = Some(asks.clone());
                }
            }
            jobs.extend(take(&mut pending_enrich, &mut pending_unknown, &bad, &self.store.read().unwrap()));
            // A useful exact shortlist needs no endless refinement, but unanalysed maps keep going until the library is
            // done: a calculator change left ~10k waiting for two weeks at 160 per update (user 2026-10-25).
            if jobs.is_empty() {
                // the last throttled note can be ~2 s of work behind: the bar stood at 104,146 / 104,257 with nothing left
                // to analyse (user 2026-11-14: "maps aren't analysing")
                if unreported {
                    unreported = false;
                    let analyzed = { let store = self.store.read().unwrap(); self.catalog.keys().filter(|s| store.current(s)).count() };
                    (self.emit)(Update::Progress { mode: r.mode.clone(), revision: r.revision, generation: r.generation, total: self.catalog.len(), analyzed, failed: bad.len() });
                }
                if !self.wait_idle() {
                    return Ok(());
                }
                // A picked skill's charts are analysed at the rate that fits them, the whole slot, behind the list: the
                // frontier above only reaches the best of the library (`Choices::slot_proposals`). Twice a chart at most.
                let twice: HashSet<&str> = refined_counts.iter().filter(|x| *x.1 >= 2).map(|x| x.0.as_str()).chain(bad.keys().map(String::as_str)).collect();
                let rest: Vec<(String, f64)> = {
                    let store = self.store.read().unwrap();
                    memo.slot_proposals(&twice, r.rates).into_iter().map(|(sha, rate)| (sha, snap(rate, &r.client))).filter(|(sha, rate)| !store.has_rate(sha, *rate)).take(256).collect()
                };
                drop(twice);
                if rest.is_empty() {
                    if !(self.index_converts(db, r, web.as_ref(), reaches.as_ref())? || self.index_inverts(db, r, reaches.as_ref())?) {
                        // what this build and the work beside it stored: read now, not before the next play's list (1.4–1.8 s after a start)
                        self.load_new(db, r)?;
                        return Ok(());
                    }
                    memo = Choices::new(self.order.clone(), memo_forecast.clone());
                    continue;
                }
                rest.iter().for_each(|(sha, _)| *refined_counts.entry(sha.clone()).or_insert(0) += 1);
                jobs = rest;
            }
            // A pass analyses for at least as long as its bookkeeping took: a fixed ~50 maps a pass left the tail of a
            // re-analysis at ~10/s.
            let (bookkeeping, analysing) = (pass.elapsed(), std::time::Instant::now());
            while !jobs.is_empty() {
                if !self.wait_idle() {
                    return Ok(());
                }
                let root = crate::catalog::local_origin(&r.client).1;
                let data: Vec<(Vec<u8>, Vec<f64>)> = jobs.iter().map(|(sha, rate)| (chart_bytes(db, &self.catalog[sha], &root).unwrap_or_default(), vec![*rate])).collect();
                // Beside a running game a full-core batch costs a laptop its turbo and heat headroom.
                let cores = std::thread::available_parallelism().map_or(4, |x| x.get());
                let threads = if (self.game)() { (cores / 4).max(1) } else { workers(None) };
                let done = features_batch(&data, threads, &self.prm);
                let tx = db.unchecked_transaction()?;
                {
                    let mut store = self.store.write().unwrap();
                    for ((sha, _), result) in jobs.iter().zip(done) {
                        match result {
                            Err(e) => { bad.insert(sha.clone(), e); }
                            Ok(fs) => {
                                for (rate, f) in fs {
                                    ms_data::feats::put(&tx, &format!("{sha}@{rate:.3}|{}", r.calc), &Val::Dict(f.clone()))?;
                                    store.put(sha, rate, &f);
                                }
                                memo.drop_chart(sha);
                                count += 1;
                                unreported = true;
                            }
                        }
                    }
                }
                tx.commit()?;
                if told.elapsed().as_secs() >= 2 {
                    (told, unreported) = (std::time::Instant::now(), false);
                    let store = self.store.read().unwrap();
                    let analyzed = self.catalog.keys().filter(|s| store.current(s)).count();
                    (self.emit)(Update::Progress { mode: r.mode.clone(), revision: r.revision, generation: r.generation, total: self.catalog.len(), analyzed, failed: bad.len() });
                }
                laps.lap("analysis");
                jobs = if analysing.elapsed() < bookkeeping { take(&mut pending_enrich, &mut pending_unknown, &bad, &self.store.read().unwrap()) } else { Vec::new() };
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }
}

/// Rows of this request's calculator and client into the store.
fn put_rows(store: &mut FeatStore, rows: Vec<crate::rows::Row>, r: &Request, wanted: &dyn Fn(&str) -> bool) {
    for row in rows {
        if let Some((sha, rate, calc)) = crate::rows::parts(&row.key) {
            if calc == r.calc && offerable(rate, &r.client) && wanted(sha) {
                store.put_entry(sha, row.entry, row.pack);
            }
        }
    }
}

/// The public features of a beatmap are of this calculator and this file revision.
fn public_current(public: &Public, bid: i64, md5: &str, calc: &str) -> bool {
    let chart = public.meta.charts.binary_search_by(|c| c.0.cmp(&bid)).ok().map(|x| &public.meta.charts[x]);
    !md5.is_empty() && chart.is_some_and(|c| c.2 == calc && c.1 == md5) && public.map_info(bid).is_some_and(|m| m.md5 == md5)
}

/// What the tab ranks with this session.
pub struct RankInputs<'a> {
    pub keys: Vec<i64>,
    pub mode: &'a str,
    pub taste: &'a HashMap<(i64, String), f64>,
    pub offered: &'a HashSet<String>, // offered a moment ago: back only once nothing else is left
    pub recent_sets: &'a HashSet<i64>, // what was just played or offered: a convert of those waits, it's the same song
    pub recent_convert_sets: &'a HashSet<i64>, // the converts among them: their real maps wait the same way
    pub seed: Option<String>,
    pub focus: f64,
    pub skills: bool, // the list is dealt by skill slots
}

/// A convert and its source are one song: a convert waits while its set was just played or offered, a real map only
/// after a convert of its set. Real maps otherwise never wait for a set: that's the normal list.
fn same_song_waits(convert: bool, inst: Option<&Inst>, recent_sets: &HashSet<i64>, recent_convert_sets: &HashSet<i64>) -> bool {
    inst.and_then(|i| i.set_id).is_some_and(|s| if convert { recent_sets } else { recent_convert_sets }.contains(&s))
}

/// The rows of a publication's prepared pool the tab's list may take, best first (`Prepared::rank`: entry, value, weight,
/// category share), and whether freshness was relaxed. `choices::deal` gives them their places.
pub fn rank(prepared: &ms_model::choices::Prepared, best: &[usize], slots: &BTreeMap<(i64, bool), Vec<f64>>, catalog: &HashMap<String, Arc<Inst>>, session: &Session, inputs: RankInputs<'_>) -> (Vec<(usize, f64, f64, f64)>, bool) {
    let recent: Vec<_> = session.attempts.iter().rev().take(6).rev().filter(|a| a.a.get("profile").is_some_and(|p| !p.is_null()) && a.meaningful).collect();
    let mode = inputs.mode;
    let freshness = |key: &str, length: f64, pool: f64| session.freshness(key, length, Some(mode), Some(pool), ms_model::session::EXPOSURE_S);
    let eventful = |key: &str| session.eventful(key);
    let waits = |c: &ms_model::choices::Choice| inputs.offered.contains(&c.identity()) || same_song_waits(c.convert, catalog.get(&c.sha).map(Arc::as_ref), inputs.recent_sets, inputs.recent_convert_sets);
    prepared.rank(best, slots, Ranking {
        keys: inputs.keys, nps: mode == "nps", taste: inputs.taste, eventful: &eventful, freshness: &freshness,
        recent_families: recent.iter().rev().take(4).rev().filter_map(|a| a.text("family").map(str::to_string)).collect(),
        recent_profiles: recent.iter().filter_map(|a| a.a.get("profile")?.as_array().map(|p| p.iter().filter_map(Value::as_f64).collect())).collect(),
        current_keys: session.current_keys(), waits: &waits,
        // A custom playlist's slider at "off" (< 0): no shuffle, the best skill match first.
        shuffle: inputs.seed.filter(|_| inputs.focus >= 0.).map(|s| (s, inputs.focus)), skills: inputs.skills,
    })
}

/// A ranked row as a list entry, its accuracy as the active client shows it.
#[allow(clippy::too_many_arguments)]
pub fn ranked_pick(prepared: &ms_model::choices::Prepared, (i, value, weight, share): (usize, f64, f64, f64), relax: bool, catalog: &HashMap<String, Arc<Inst>>, mode: &str, selected: &[String], store: &FeatStore,
                   shown: &crate::history::Shown, newest: &dyn Fn(&Pick) -> Option<ms_model::predict::Prediction>) -> Option<Pick> {
    let mut p = prepared_pick(prepared, i, catalog, mode, selected, store)?;
    p.pred = newest(&p).unwrap_or(p.pred);
    let c = &prepared.list.items[i];
    let headline = if mode == "nps" { format!("{:.1} raw NPS", c.nps) } else { c.practice.clone() };
    (p.value, p.weight, p.category_share) = (value, weight, share);
    p.why = format!("{headline} · {} · expect ~{:.1}%{}", c.description, 100. * shown.acc(p.pred.acc_mid), if relax { " · freshness relaxed" } else { "" });
    Some(p)
}

/// nps.prepared_choice: entry `i` of a prepared pool as a list entry.
pub fn prepared_pick(prepared: &ms_model::choices::Prepared, i: usize, catalog: &HashMap<String, Arc<Inst>>, mode: &str, selected: &[String], store: &FeatStore) -> Option<Pick> {
    let c = &prepared.list.items[i];
    let inst = catalog.get(&c.sha)?;
    Some(Pick {
        mode: mode.to_string(), purpose: mode.to_string(), sha: Some(c.sha.clone()), md5: inst.md5.clone(), bid: inst.beatmap_id.filter(|&b| b > 0), title: inst.name(), artist: Some(inst.artist.clone()),
        song: Some(inst.title.clone()), version: Some(inst.version.clone()), creator: inst.creator.clone(), keys: c.keys, rate: c.rate, var: rate_label(c.rate), installed: inst.installed,
        online_match: inst.beatmap_id.is_some_and(|b| b > 0) && inst.online_md5.is_some() && inst.online_md5 == inst.md5, nps: Some(c.nps), length: c.length, skill: Some(c.description.clone()),
        description: c.description.clone(), family: Some(c.family.clone()), group: Some(c.group.clone()), profile: c.profile.clone(), playcount: inst.playcount, value: c.value,
        practice_skills: if mode == "skills" { skills::normalize(selected) } else { Vec::new() }, matched_skills: c.matched.clone(), practice_description: c.practice.clone(),
        f: store.feats(&c.sha, c.rate).map(Arc::new), pred: c.pred.clone(), generated_at: c.generated_at, best_rank: 100000, convert_of: inst.convert_of.clone(), source_keys: inst.source_keys,
        source_web: inst.source_web, set_id: inst.set_id, invert_of: inst.invert_of.clone(), learning: c.learning, target: Some(c.target), ..Pick::default()
    })
}

#[cfg(test)]
mod convert_tests {
    use super::*;
    use std::path::Path;

    fn row(db: &Db, source: &str, sha: &str, target: i64, keys: i64) {
        db.execute("INSERT INTO converts VALUES (?,?,?,?,?,'m','A','T','V (7K to 10K)','C',5,NULL,8,90,1,0)", rusqlite::params![source, target, ms_convert::CONVERTER_ID, keys, sha]).unwrap();
        db.execute("INSERT OR IGNORE INTO installed(sha256, keys) VALUES (?, ?)", rusqlite::params![source, keys]).unwrap(); // its source is in the library
    }

    fn builder() -> Builder {
        Builder::new(Arc::new(RwLock::new(FeatStore::new(crate::rows::packer()))), Arc::new(ms_calc::features::standard_params()))
    }

    #[test]
    fn an_imported_convert_is_one_row_and_stays_a_convert() {
        let dir = std::env::temp_dir().join(format!("ms-convert-test-{}", std::process::id()));
        let db = ms_data::store::connect(&dir.join("rec.db")).unwrap();
        row(&db, "src", "out", 10, 7);
        let mut b = builder();
        // the realm import gave it a library row
        Arc::make_mut(&mut b.catalog).insert("out".into(), Arc::new(Inst { sha256: "out".into(), keys: 10, installed: true, ..Inst::default() }));
        b.order.push("out".into());
        b.apply_converts(&db, &[(10, vec![7])], None).unwrap();
        assert_eq!((b.catalog.len(), b.order.len()), (1, 1));
        assert!(b.catalog["out"].installed && b.catalog["out"].convert_of.as_deref() == Some("src"));
        // not imported: the row itself joins
        row(&db, "src2", "out2", 10, 7);
        b.apply_converts(&db, &[(10, vec![7])], None).unwrap();
        assert!(!b.catalog["out2"].installed && b.catalog.len() == 2);
        // its source deleted or hidden in lazer: it leaves too (user 2026-11-25)
        db.execute("DELETE FROM installed WHERE sha256='src2'", []).unwrap();
        b.apply_converts(&db, &[(10, vec![7])], None).unwrap();
        assert!(!b.catalog.contains_key("out2") && b.catalog.len() == 1);
        // turned off: gone, imported or not
        b.apply_converts(&db, &[], None).unwrap();
        assert!(b.catalog.is_empty() && b.order.is_empty(), "{:?}", b.order);
        let _ = std::fs::remove_dir_all(Path::new(&dir));
    }

    /// User 2026-11-21: "invert for converts for every keymode": 10K has few easy maps of its own to hold under Invert.
    #[test]
    fn a_convert_is_an_invert_source_while_its_keymodes_converts_are_on() {
        let dir = std::env::temp_dir().join(format!("ms-invert-convert-test-{}", std::process::id()));
        let db = ms_data::store::connect(&dir.join("rec.db")).unwrap();
        row(&db, "src", "out", 10, 7);
        for (sha, source) in [("inv", "out"), ("webinv", "web")] {
            db.execute("INSERT INTO mod_charts VALUES (?,?,'IN','m')", [sha, source]).unwrap();
        }
        let mut b = builder();
        Arc::make_mut(&mut b.catalog).insert("web".into(), Arc::new(Inst { sha256: "web".into(), keys: 10, ..Inst::default() })); // a website chart: nothing to turn Invert on
        b.order.push("web".into());
        b.apply_converts(&db, &[(10, vec![7])], None).unwrap();
        b.apply_inverts(&db, Some("IN"), None).unwrap();
        let i = &b.catalog["inv"];
        assert_eq!((i.invert_of.as_deref(), i.convert_of.as_deref(), i.installed, i.keys), (Some("out"), Some("src"), false, 10));
        assert!(!b.catalog.contains_key("webinv"));
        b.apply_converts(&db, &[], None).unwrap();
        b.apply_inverts(&db, Some("IN"), None).unwrap();
        assert!(!b.catalog.contains_key("inv"), "converts off: its Invert chart leaves with it");
        let _ = std::fs::remove_dir_all(Path::new(&dir));
    }

    #[test]
    fn a_convert_and_its_source_wait_for_each_other() {
        let inst = Inst { set_id: Some(5), ..Inst::default() };
        let recent: HashSet<i64> = [5].into_iter().collect();
        let none = HashSet::new();
        assert!(same_song_waits(true, Some(&inst), &recent, &none));
        assert!(!same_song_waits(false, Some(&inst), &recent, &none));
        assert!(same_song_waits(false, Some(&inst), &recent, &recent));
        assert!(!same_song_waits(true, Some(&inst), &none, &none));
    }
}
