//! rec.db: schema, key-value, event log, tracking pauses, scores (recdata.py's store half).
use crate::pyjson::dumps;
use chrono::{DateTime, Local, NaiveDateTime, TimeZone, Utc};
use rusqlite::{params, params_from_iter, types::Value as Sql, Connection, OptionalExtension, Row};
use serde_json::{json, Value};
use std::path::Path;

pub const SUPPORTED_KEYS: std::ops::RangeInclusive<i64> = 4..=10;
pub const RANKED_STATUS: [i64; 2] = [1, 2]; // ranked, approved; 4 = loved (warmup only)

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS scores(key TEXT PRIMARY KEY, src TEXT, local_id TEXT, online_id INTEGER,
  player_id INTEGER, sha256 TEXT, md5 TEXT, beatmap_id INTEGER, status INTEGER, played TEXT, imported TEXT,
  client TEXT, mods TEXT, rate REAL, ranked INTEGER, stats TEXT, acc REAL, n INTEGER, total INTEGER,
  pp REAL, fresh INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, t REAL, kind TEXT, beatmap TEXT, info TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS tracking_pauses(start REAL PRIMARY KEY, end REAL);
CREATE TABLE IF NOT EXISTS ignored_scores(key TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS converts(source_sha TEXT, target INTEGER, converter TEXT, source_keys INTEGER, sha TEXT, md5 TEXT,
  artist TEXT, title TEXT, version TEXT, creator TEXT, set_id INTEGER, bid INTEGER, od REAL, length REAL, playcount INTEGER,
  web INTEGER, PRIMARY KEY(source_sha, target, converter));
CREATE INDEX IF NOT EXISTS converts_sha ON converts(sha);
CREATE TABLE IF NOT EXISTS mod_charts(sha TEXT PRIMARY KEY, source TEXT, tag TEXT, md5 TEXT);
CREATE INDEX IF NOT EXISTS mod_charts_source ON mod_charts(source, tag);
CREATE TABLE IF NOT EXISTS installed(sha256 TEXT PRIMARY KEY, beatmap_id INTEGER, set_id INTEGER, md5 TEXT,
  status INTEGER, keys INTEGER, od REAL, length REAL, title TEXT, artist TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS installed_local(sha256 TEXT PRIMARY KEY, online_md5 TEXT, audio_sha TEXT,
  audio_required INTEGER, creator TEXT);
CREATE INDEX IF NOT EXISTS scores_bm ON scores(beatmap_id);
CREATE INDEX IF NOT EXISTS scores_sha ON scores(sha256);
CREATE INDEX IF NOT EXISTS scores_local ON scores(local_id);
CREATE INDEX IF NOT EXISTS installed_bid ON installed(beatmap_id);
CREATE INDEX IF NOT EXISTS installed_md5 ON installed(md5);
CREATE INDEX IF NOT EXISTS converts_md5 ON converts(md5);
CREATE INDEX IF NOT EXISTS events_t ON events(t);
";

pub type Db = Connection;

/// Charts carried so far / to carry in this run (own rows and website rows), for the app's progress line.
pub static CARRIED: [std::sync::atomic::AtomicUsize; 2] = [std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0)];

/// The app's worker keeps it current while a carry runs.
pub static GAME_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A carry of the rest of the library runs in the background (the app's two-phase start): the list builder leaves the
/// charts without a row of this calculator to it instead of analysing them from nothing.
pub static CARRYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The `sha@rate` names of `names` whose stored rating (any calculator's row) lies in its keymode's window `near`: what the
/// first list after a calculator change can offer. A name whose rating can't be read from its row's head counts as near.
pub fn near_names(db: &Db, names: &std::collections::HashSet<String>, near: &std::collections::HashMap<i64, (f64, f64)>) -> Result<std::collections::HashSet<String>> {
    let mut out = std::collections::HashSet::new();
    let mut q = db.prepare("SELECT key, substr(data, 1, 96) FROM feats")?;
    let mut rows = q.query([])?;
    while let Some(r) = rows.next()? {
        let key: String = r.get(0)?;
        let name = key.rsplit_once('|').map_or("", |n| n.0);
        if !names.contains(name) || out.contains(name) {
            continue;
        }
        let head = match r.get_ref(1)? {
            rusqlite::types::ValueRef::Blob(b) => crate::codec::rating(b),
            _ => None,
        };
        if head.is_none_or(|(k, overall)| near.get(&k).is_some_and(|w| (w.0..=w.1).contains(&overall))) {
            out.insert(name.to_string());
        }
    }
    Ok(out)
}

/// Threads of a carry batch: every core but two, half of them beside a running game (the wait after a calculator update is
/// this, user 2026-11-19; half always left a 24-core machine's other 12 idle with no game up).
/// MS_CARRY_THREADS: calibration boxes with no game use every core (the knob screens spend ~85 % of each run here).
pub fn carry_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(2, |x| x.get());
    std::env::var("MS_CARRY_THREADS").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| if GAME_UP.load(std::sync::atomic::Ordering::Relaxed) { cores / 2 } else { cores.saturating_sub(2) }.max(1))
}

/// Stored chart features moved to the calculator `to`, so a calibration change doesn't re-analyse the library. Charts it doesn't
/// move keep their bytes. Rows are copied, as every older calculator's were left; a stopped run resumes.
/// `from`: the source calculators, the first that holds a row wins. One key scan serves them all (two per source and call
/// were 168 before the first list, 3.8 s on the 12-02 bench copy, plan 2026-12-08 Stage 4).
/// `only`: the `sha@rate` names to carry (a fit reads only the played ones: 6,363 of 164,773 rows, plan 2026-11-13b S3); None: all.
/// Rows already under `to` are carried onto themselves: a dev tree keeps one id across knob, code and calibration changes, so
/// such a row may be another analysis (2026-12-18: the fast loop wrote 722a rows into the families fit's db on 12-08, and every
/// refit after read them instead of its own: own audit +.009 pp vs the shipped fit). Today's rules only recalibrate it.
pub fn carry_feats(db: &Db, from: &[&str], to: &str, after: &ms_calc::params::Params, chart: &(dyn Fn(&str) -> Option<ms_calc::chart::Chart> + Sync), only: Option<&std::collections::HashSet<String>>) -> Result<usize> {
    let split = |k: &str| k.rsplit_once('|').map(|(n, c)| (n.to_string(), c.to_string()));
    let mut there: std::collections::HashSet<String> = Default::default();
    let mut by_calc: std::collections::HashMap<String, Vec<String>> = Default::default();
    for key in db.prepare("SELECT key FROM feats ORDER BY key")?.query_map([], |r| r.get::<_, String>(0))? {
        let key = key?;
        let Some((name, calc)) = split(&key) else { continue };
        if (calc == to || from.contains(&calc.as_str())) && only.is_none_or(|o| o.contains(&name)) {
            by_calc.entry(calc).or_default().push(key);
        }
    }
    for name in carry_keys(db, &by_calc.remove(to).unwrap_or_default(), to, after, chart)? {
        there.insert(name);
    }
    let mut carried = 0;
    for source in from {
        // A launch during a crawl repeats the carry, and a second source calculator repeats most rows: only the missing cost anything.
        let keys: Vec<String> = by_calc.remove(*source).unwrap_or_default().into_iter().filter(|k| split(k).is_some_and(|(n, _)| !there.contains(&n))).collect();
        carried += keys.len();
        for name in carry_keys(db, &keys, to, after, chart)? {
            there.insert(name);
        }
    }
    Ok(carried)
}

/// `keys` (one source calculator's, in key order) carried to `to`; the names written.
fn carry_keys(db: &Db, keys: &[String], to: &str, after: &ms_calc::params::Params, chart: &(dyn Fn(&str) -> Option<ms_calc::chart::Chart> + Sync)) -> Result<Vec<String>> {
    let mut written = Vec::new();
    // A chart's rates sit together in key order, so its file is read and its convert remade once.
    let sha_of = |k: &str| k.rsplit_once('|').map_or(k, |n| n.0).rsplit_once('@').map_or("", |n| n.0).to_string();
    let charts: Vec<&[String]> = keys.chunk_by(|a, b| sha_of(a) == sha_of(b)).collect();
    CARRIED[1].fetch_add(charts.len(), std::sync::atomic::Ordering::Relaxed);
    let cell = crate::feats::cells(db)?;
    for batch in charts.chunks(1000) { // a batch waits for its slowest chart with the other threads idle: 200 left 2.5 of 14 cores unused
        CARRIED[0].fetch_add(batch.len(), std::sync::atomic::Ordering::Relaxed);
        let mut stored: Vec<Vec<(String, Vec<u8>)>> = Vec::with_capacity(batch.len());
        for group in batch {
            stored.push(group.iter().map(|key| Ok((key.clone(), db.query_row("SELECT data FROM feats WHERE key=?", [key], |r| Ok(crate::feats::blob(r.get_ref(0)?)))?))).collect::<Result<_>>()?);
        }
        let moved = ms_calc::background::background_map(&stored, carry_threads(), |group| {
            let file = std::cell::OnceCell::new();
            let sha = sha_of(&group[0].0);
            let chart = || file.get_or_init(|| chart(&sha).map(std::rc::Rc::new)).clone();
            if chart().is_none() {
                return Ok(Vec::new()); // no file, no rating: the row is dropped; the played-chart fill analyses it again once the file is back (user 2026-12-02)
            }
            Ok(group.iter().filter_map(|(key, data)| {
                // an unreadable row is left out and analysed again: copied, it would be the old calculator's under the new name
                let Ok(f) = crate::codec::load(data) else { return None };
                let name = key.rsplit_once('|').map_or("", |k| k.0);
                let rate = name.rsplit_once('@').map_or(1., |(_, r)| r.parse().unwrap_or(1.));
                let ms_calc::val::Val::Dict(f) = f else { return None };
                let moved = ms_calc::features::carried(&f, after, rate, &chart).unwrap_or(f);
                Some((format!("{name}|{to}"), cell(&ms_calc::val::Val::Dict(moved))))
            }).collect::<Vec<_>>())
        });
        let tx = db.unchecked_transaction()?;
        for rows in moved.into_iter().flatten().flatten() {
            crate::feats::put_cell(&tx, &rows.0, &rows.1)?;
            written.push(rows.0.rsplit_once('|').map_or(String::new(), |n| n.0.to_string()));
        }
        tx.commit()?;
    }
    Ok(written)
}

/// Stored rows of `calc` without `key` get it from their chart once (`add`), without analysing the chart again: a value added
/// to the analysis under one calculator would otherwise reach the library only at the next calculator change. Rows whose
/// chart is gone stay as they are. Returns the rows changed.
pub fn add_feature(db: &Db, calc: &str, key: &str, chart: &(dyn Fn(&str) -> Option<ms_calc::chart::Chart> + Sync), add: &(dyn Fn(&ms_calc::chart::Chart) -> ms_calc::val::Val + Sync)) -> Result<usize> {
    use ms_calc::val::Val;
    let keys: Vec<String> = db.prepare("SELECT key FROM feats WHERE key LIKE ? ORDER BY key")?.query_map([format!("%|{calc}")], |r| r.get(0))?.collect::<Result<_>>()?;
    let sha_of = |k: &str| k.rsplit_once('|').map_or(k, |n| n.0).rsplit_once('@').map_or("", |n| n.0).to_string();
    let charts: Vec<&[String]> = keys.chunk_by(|a, b| sha_of(a) == sha_of(b)).collect();
    let cell = crate::feats::cells(db)?;
    let mut changed = 0;
    for batch in charts.chunks(1000) { // the rows of a batch in memory at a time, not the library's
        let mut stored: Vec<Vec<(String, Vec<u8>)>> = Vec::with_capacity(batch.len());
        for group in batch {
            stored.push(group.iter().map(|k| Ok((k.clone(), db.query_row("SELECT data FROM feats WHERE key=?", [k], |r| Ok(crate::feats::blob(r.get_ref(0)?)))?))).collect::<Result<_>>()?);
        }
        let rows = ms_calc::background::background_map(&stored, carry_threads(), |group| {
            let lacking: Vec<(&String, ms_calc::val::Dict)> = group.iter().filter_map(|(k, d)| match crate::codec::load(d) {
                Ok(Val::Dict(f)) if f.get(key).is_none() => Some((k, f)),
                _ => None,
            }).collect();
            let Some(c) = lacking.first().and_then(|(k, _)| chart(&sha_of(k))) else { return Ok(Vec::new()) };
            let v = add(&c);
            Ok(lacking.into_iter().map(|(k, mut f)| {
                f.set(key, v.clone());
                (k.clone(), cell(&Val::Dict(f)))
            }).collect::<Vec<_>>())
        });
        let tx = db.unchecked_transaction()?;
        for (k, data) in rows.into_iter().flatten().flatten() {
            crate::feats::put_cell(&tx, &k, &data)?;
            changed += 1;
        }
        tx.commit()?;
    }
    Ok(changed)
}

/// Rows of every other calculator go: they are only ever read to carry them, and one calculator costs
/// about 1 GB (G835LX held eight). Nothing without rows of `calc`, so a failed carry can't cost the analyses. In small steps: other
/// connections write between them; `feats::sweep` gives the space back.
pub fn prune_feats(db: &Db, calc: &str) -> Result<Option<usize>> {
    let pattern = format!("%|{calc}");
    if db.query_row("SELECT 1 FROM feats WHERE key LIKE ? LIMIT 1", [&pattern], |_| Ok(())).optional()?.is_none() {
        return Ok(None);
    }
    let old: Vec<String> = db.prepare("SELECT key FROM feats WHERE key NOT LIKE ?")?.query_map([&pattern], |r| r.get(0))?.collect::<Result<_>>()?;
    for page in old.chunks(1000) {
        let tx = db.unchecked_transaction()?;
        for key in page {
            tx.prepare_cached("DELETE FROM feats WHERE key=?")?.execute([key])?;
        }
        tx.commit()?;
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    Ok(Some(old.len()))
}

pub type Result<T> = rusqlite::Result<T>;

/// The worker, NPS builder, feature fill and import each hold a connection. With a rollback journal every
/// feature-batch commit made the selected card's reads wait (WAL: readers never wait for a writer).
pub fn connect(path: &Path) -> Result<Db> {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut db = Connection::open(path)?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    // A deferred read-then-write transaction whose snapshot another connection committed past fails at once with "database
    // is locked", busy timeout or not (startup failed so on G835LX 2026-11-26); IMMEDIATE takes the write lock first and waits.
    db.set_transaction_behavior(rusqlite::TransactionBehavior::Immediate);
    db.query_row("PRAGMA journal_mode=WAL", [], |_| Ok(()))?;
    db.execute_batch(SCHEMA)?;
    crate::feats::attach(&db)?;
    // a log grown by a compaction or a long read stays that size on disk otherwise (G835LX: 1.67 GB beside a 1.76 GB database)
    db.execute_batch("PRAGMA main.journal_size_limit=67108864; PRAGMA f.journal_size_limit=67108864;")?;
    // md5 joined mod_charts 2026-11-21: restore read and hashed all 52k Invert files on every launch (22 s on G835LX)
    if !db.prepare("PRAGMA table_info(mod_charts)")?.query_map([], |r| r.get::<_, String>(1))?.flatten().any(|n| n == "md5") {
        db.execute("ALTER TABLE mod_charts ADD COLUMN md5 TEXT", [])?;
    }
    Ok(db)
}

pub fn kv_get(db: &Db, k: &str) -> Option<Value> {
    let text: Option<String> = db.query_row("SELECT v FROM kv WHERE k=?", [k], |r| r.get(0)).optional().ok().flatten();
    text.and_then(|t| serde_json::from_str(&t).ok())
}

pub fn kv_set(db: &Db, k: &str, v: &Value) -> Result<()> {
    db.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", params![k, dumps(v)]).map(|_| ())
}

pub fn now() -> f64 {
    match f64::from_bits(PINNED.load(std::sync::atomic::Ordering::Relaxed)) {
        0. => Utc::now().timestamp_micros() as f64 / 1e6,
        t => t,
    }
}

static PINNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stops the clock, so two benchmark runs compare predictions and lists.
pub fn pin_clock(t: f64) {
    PINNED.store(t.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// time.strftime("%FT%T"): local wall clock.
pub fn local_stamp() -> String {
    Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// time.strftime of a timestamp, local wall clock.
pub fn local_format(t: f64, format: &str) -> String {
    Local.timestamp_opt(t as i64, 0).single().map_or_else(String::new, |d| d.format(format).to_string())
}

/// An event's info as Python's `json.loads` read it, except that NaN and infinities (which its `json.dumps` wrote) become null.
pub fn event_info(text: &str) -> Value {
    serde_json::from_str(text).or_else(|_| serde_json::from_str(&finite_json(text))).unwrap_or_else(|_: serde_json::Error| json!({}))
}

fn finite_json(text: &str) -> String {
    let (mut out, mut quoted, mut escaped) = (String::with_capacity(text.len()), false, false);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if !quoted {
            if let Some(token) = ["-Infinity", "Infinity", "NaN"].iter().find(|t| rest.starts_with(**t)) {
                out.push_str("null");
                rest = &rest[token.len()..];
                continue;
            }
        }
        (quoted, escaped) = match (quoted, escaped, c) {
            (true, true, _) => (true, false),
            (true, false, '\\') => (true, true),
            (_, _, '"') => (!quoted, false),
            _ => (quoted, false),
        };
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

pub fn log_event(db: &Db, kind: &str, beatmap: Option<&str>, t: Option<f64>, info: &Value) -> Result<i64> {
    db.execute("INSERT INTO events(t, kind, beatmap, info) VALUES (?, ?, ?, ?)",
               params![t.unwrap_or_else(now), kind, beatmap, dumps(info)])?;
    Ok(db.last_insert_rowid())
}

/// Explicit player feedback beside the recorded attempt, never an automatic guess that an abort means failure.
/// A matching existing annotation is idempotent.
pub fn annotate_attempt(db: &Db, start_id: i64, reason: &str, note: &str, confidence: f64) -> std::result::Result<i64, String> {
    if !["failed", "interrupted", "experiment", "bored"].contains(&reason) {
        return Err("unsupported attempt reason".into());
    }
    if !confidence.is_finite() || !(0. ..=1.).contains(&confidence) {
        return Err("confidence must be between 0 and 1".into());
    }
    let start: Option<Option<String>> = db.query_row("SELECT beatmap FROM events WHERE id=? AND kind='start'", [start_id], |r| r.get(0))
        .optional().map_err(|e| e.to_string())?;
    let Some(beatmap) = start else { return Err("start event not found".into()) };
    let note: String = note.chars().take(1000).collect();
    let payload = json!({"start_id": start_id, "reason": reason, "note": note, "confidence": confidence, "source": "player"});
    let previous: Option<(i64, String)> = db.query_row(
        "SELECT id,info FROM events WHERE kind='attempt_note' AND json_extract(info,'$.start_id')=? ORDER BY id DESC LIMIT 1",
        [start_id], |r| Ok((r.get(0)?, r.get(1)?))).optional().map_err(|e| e.to_string())?;
    if let Some((id, info)) = previous {
        if serde_json::from_str::<Value>(&info).ok().as_ref() == Some(&payload) {
            return Ok(id);
        }
    }
    log_event(db, "attempt_note", beatmap.as_deref(), None, &payload).map_err(|e| e.to_string())
}

/// datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp(): no offset means local time.
pub fn timestamp(iso: &str) -> Option<f64> {
    let text = iso.replace('Z', "+00:00");
    if let Ok(t) = DateTime::parse_from_rfc3339(&text) {
        return Some(t.timestamp_micros() as f64 / 1e6);
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f%:z", "%Y-%m-%d %H:%M:%S%.f%:z"] {
        if let Ok(t) = DateTime::parse_from_str(&text, format) {
            return Some(t.timestamp_micros() as f64 / 1e6);
        }
    }
    let naive = ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M"].iter()
        .find_map(|f| NaiveDateTime::parse_from_str(&text, f).ok())
        .or_else(|| chrono::NaiveDate::parse_from_str(&text, "%Y-%m-%d").ok().and_then(|d| d.and_hms_opt(0, 0, 0)))?;
    Local.from_local_datetime(&naive).earliest().map(|t| t.timestamp_micros() as f64 / 1e6)
}

pub fn tracking_enabled(db: &Db) -> Result<bool> {
    Ok(db.query_row("SELECT 1 FROM tracking_pauses WHERE end IS NULL", [], |_| Ok(())).optional()?.is_none())
}

/// Pausing halfway through a play excludes that whole attempt.
pub fn set_tracking(db: &Db, enabled: bool, t: Option<f64>, start: Option<f64>) -> Result<()> {
    let t = t.unwrap_or_else(now);
    if enabled {
        db.execute("UPDATE tracking_pauses SET end=? WHERE end IS NULL", [t])?;
    } else if tracking_enabled(db)? {
        db.execute("INSERT INTO tracking_pauses VALUES (?, NULL)", [start.map_or(t, |s| t.min(s))])?;
    }
    Ok(())
}

pub fn tracking_allowed(db: &Db, end: Option<f64>, start: Option<f64>) -> Result<bool> {
    let Some(end) = end else {
        // Undated imports cannot be proved to fall outside a controller session.
        return Ok(db.query_row("SELECT 1 FROM tracking_pauses LIMIT 1", [], |_| Ok(())).optional()?.is_none());
    };
    Ok(db.query_row("SELECT 1 FROM tracking_pauses WHERE start<=? AND (end IS NULL OR end>?) LIMIT 1",
                    params![end, start.unwrap_or(end)], |_| Ok(())).optional()?.is_none())
}

#[derive(Clone)]
pub struct Event {
    pub id: i64,
    pub t: f64,
    pub kind: String,
    pub beatmap: Option<String>,
    pub info: Value,
}

/// Events outside tracking pauses, oldest first, in one query rather than a pause lookup per event.
/// fields: keep only these info keys (SQLite JSON), sparing the decode of large start payloads.
pub fn tracked_events(db: &Db, since: f64, kinds: &[&str], until: Option<f64>, fields: Option<&[&str]>) -> Result<Vec<Event>> {
    tracked_events_after(db, 0, since, kinds, until, fields)
}

/// `tracked_events` of the rows past id `after`.
pub fn tracked_events_after(db: &Db, after: i64, since: f64, kinds: &[&str], until: Option<f64>, fields: Option<&[&str]>) -> Result<Vec<Event>> {
    let info = fields.map_or_else(|| "e.info".to_string(), |fields| {
        let parts: Vec<String> = fields.iter().map(|k| format!("'{k}',json_extract(e.info,'$.{k}')")).collect();
        format!("json_object({}) AS info", parts.join(","))
    });
    let mut query = format!("SELECT e.id,e.t,e.kind,e.beatmap,{info} FROM events e WHERE e.t>=? AND NOT EXISTS (\
                             SELECT 1 FROM tracking_pauses p WHERE p.start<=e.t AND (p.end IS NULL OR p.end>e.t))");
    let mut args = vec![Sql::Real(since)];
    if !kinds.is_empty() {
        query += &format!(" AND e.kind IN ({})", vec!["?"; kinds.len()].join(","));
        args.extend(kinds.iter().map(|k| Sql::Text((*k).to_owned())));
    }
    if let Some(u) = until {
        query += " AND e.t<?";
        args.push(Sql::Real(u));
    }
    if after > 0 {
        query += " AND e.id>?";
        args.push(Sql::Integer(after));
    }
    query += " ORDER BY e.t,e.id";
    let mut statement = db.prepare(&query)?;
    let rows = statement.query_map(params_from_iter(args), event)?;
    rows.collect()
}

fn event(r: &Row<'_>) -> Result<Event> {
    let info: Option<String> = r.get(4)?;
    Ok(Event { id: r.get(0)?, t: r.get(1)?, kind: r.get(2)?, beatmap: r.get(3)?,
               info: info.and_then(|i| serde_json::from_str(&i).ok()).unwrap_or_else(|| json!({})) })
}

/// lazer mod list → (rate | None, ranked): `ms_calc::mods::plan`'s reading. A time ramp is rate 1 on its own chart.
pub fn variant(mods: &[Value]) -> (Option<f64>, bool) {
    let m = ms_calc::mods::plan(mods);
    (m.rate, m.ranked)
}

/// Whether a play in this context is the player's own result on a chart the calculator can build: it enters live residuals.
pub fn predictable_context(mods: &[Value], rate: f64) -> bool {
    rate.is_finite() && rate > 0. && ms_calc::mods::plan(mods).tracked
}

/// (perfect, great, good, ok, meh, miss)
pub type Stats = [i64; 6];

/// Mania pp accuracy and judgement count.
pub fn acc320(s: &Stats) -> (f64, i64) {
    let n: i64 = s.iter().sum();
    (if n != 0 { (320 * s[0] + 300 * s[1] + 200 * s[2] + 100 * s[3] + 50 * s[4]) as f64 / (320 * n) as f64 } else { 0. }, n)
}

/// What stable's results screen shows: MAX and 300 both count 300.
pub fn acc_stable(s: &Stats) -> f64 {
    let n: i64 = s.iter().sum();
    if n != 0 { (300 * (s[0] + s[1]) + 200 * s[2] + 100 * s[3] + 50 * s[4]) as f64 / (300 * n) as f64 } else { 0. }
}

/// What lazer's results screen shows: PERFECT 305, GREAT 300.
pub fn acc_lazer(s: &Stats) -> f64 {
    let n: i64 = s.iter().sum();
    if n != 0 { (305 * s[0] + 300 * s[1] + 200 * s[2] + 100 * s[3] + 50 * s[4]) as f64 / (305 * n) as f64 } else { 0. }
}

pub fn parse_stats(text: &str) -> Option<Stats> {
    let v: Vec<i64> = serde_json::from_str(text).ok()?;
    v.try_into().ok()
}

/// Stable's accuracy loss from lazer's on the same judgements: stable loss = slope · x² / (x + knee), x = lazer loss
/// (stable shows MAX as 300, so GREATs cost nothing there and the gap closes towards SS). Predictions stay in lazer units.
/// Fitted on the player's plays: within ±.05 pp in every accuracy band 88–99.7 % on two players (2026-12-17), where one
/// loss ratio for all levels showed 89 % plays .85 pp high and 99 % plays .28 pp low.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StableLoss {
    pub slope: f64,
    pub knee: f64,
}

impl StableLoss {
    /// The two fitted players' mean (stable tester .986 / .0073, own lazer plays .989 / .0059).
    pub const DEFAULT: StableLoss = StableLoss { slope: 0.987, knee: 0.0066 };

    pub fn stable(&self, lazer_loss: f64) -> f64 {
        let x = lazer_loss.max(0.);
        self.slope * x * x / (x + self.knee)
    }

    /// `stable`'s inverse.
    pub fn lazer(&self, stable_loss: f64) -> f64 {
        let y = stable_loss.max(0.);
        (y + (y * y + 4. * self.slope * y * self.knee).sqrt()) / (2. * self.slope)
    }

    /// Least squares over the player's latest 2,000 plays of ≥ 100 judgements: the knee searched (golden section), the
    /// slope solved for each; DEFAULT under 20 plays.
    pub fn fit(db: &Db) -> Result<StableLoss> {
        let mut statement = db.prepare("SELECT stats FROM scores WHERE stats IS NOT NULL ORDER BY played DESC LIMIT 2000")?;
        let stats = statement.query_map([], |r| r.get::<_, String>(0))?;
        let xy: Vec<(f64, f64)> = stats.filter_map(|s| parse_stats(&s.ok()?)).filter(|s| s.iter().sum::<i64>() >= 100).map(|s| (1. - acc_lazer(&s), 1. - acc_stable(&s))).collect();
        Ok(fit_loss(&xy).unwrap_or(Self::DEFAULT))
    }

    /// The last stable import's fit; fitted and saved now when none is saved.
    pub fn of(db: &Db) -> Result<StableLoss> {
        match kv_get(db, "stable_loss").and_then(|v| Some(StableLoss { slope: v["slope"].as_f64()?, knee: v["knee"].as_f64()? })) {
            Some(l) => Ok(l),
            None => {
                let l = Self::fit(db)?;
                l.save(db)?;
                Ok(l)
            }
        }
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        kv_set(db, "stable_loss", &json!({"slope": self.slope, "knee": self.knee}))
    }
}

fn fit_loss(xy: &[(f64, f64)]) -> Option<StableLoss> {
    if xy.len() < 20 {
        return None;
    }
    let at = |knee: f64| {
        let g: Vec<f64> = xy.iter().map(|&(x, _)| x * x / (x + knee)).collect();
        let gg: f64 = g.iter().map(|v| v * v).sum();
        let slope = if gg > 0. { g.iter().zip(xy).map(|(v, p)| v * p.1).sum::<f64>() / gg } else { 1. };
        (g.iter().zip(xy).map(|(v, p)| (p.1 - slope * v).powi(2)).sum::<f64>(), StableLoss { slope, knee })
    };
    let (mut a, mut b) = (1e-4f64, 0.05f64);
    let r = (5f64.sqrt() - 1.) / 2.;
    for _ in 0..60 {
        let (c, d) = (b - r * (b - a), a + r * (b - a));
        if at(c).0 < at(d).0 { b = d } else { a = c }
    }
    Some(at((a + b) / 2.).1).filter(|l| l.slope.is_finite() && l.slope > 0.)
}

fn stats_text(stats: &Stats) -> String {
    stats.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
}

/// One play across live/Realm sources, including identical achievements on different attempts.
pub fn score_key(sha: &str, total: i64, stats: &Stats, played: Option<&str>) -> String {
    let base = format!("lz|{sha}|{total}|{}", stats_text(stats));
    match played.and_then(timestamp) {
        Some(t) => format!("{base}|{t:.3}"),
        None => base,
    }
}

/// One stable play from scores.db and from tosu's results screen alike (their timestamps differ).
pub fn stable_key(sha: &str, total: i64, stats: &Stats) -> String {
    format!("st|{sha}|{total}|{}", stats_text(stats))
}

/// A row of `scores`; `key` may change to an older key of the same play.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Score {
    pub key: String,
    pub src: String,
    pub local_id: Option<String>,
    pub online_id: i64,
    pub player_id: Option<i64>,
    pub sha256: Option<String>,
    pub md5: Option<String>,
    pub beatmap_id: Option<i64>,
    pub status: Option<i64>,
    pub played: Option<String>,
    pub imported: String,
    pub client: Option<String>,
    pub mods: String,
    pub rate: Option<f64>,
    pub ranked: bool,
    pub stats: Stats,
    pub acc: f64,
    pub n: i64,
    pub total: i64,
    pub pp: Option<f64>,
    pub fresh: bool,
}

/// Insert, or fill in what a later source knows (online id, local id, status); never duplicates.
pub fn upsert_score(db: &Db, mut row: Score) -> Result<Option<String>> {
    if !tracking_allowed(db, row.played.as_deref().and_then(timestamp), None)?
        || db.query_row("SELECT 1 FROM ignored_scores WHERE key=?", [&row.key], |_| Ok(())).optional()?.is_some() {
        return Ok(None);
    }
    if row.key.starts_with("lz|") {
        let old = score_key(row.sha256.as_deref().unwrap_or(""), row.total, &row.stats, None);
        let previous: Option<Option<String>> = db.query_row("SELECT played FROM scores WHERE key=?", [&old], |r| r.get(0)).optional()?;
        if let Some(previous) = previous {
            if previous.as_deref().and_then(timestamp) == row.played.as_deref().and_then(timestamp) {
                row.key = old; // retain existing event references; no destructive migration
            }
        }
    }
    db.execute("INSERT INTO scores(key,src,local_id,online_id,player_id,sha256,md5,beatmap_id,status,played,imported,client,mods,\
                rate,ranked,stats,acc,n,total,pp,fresh) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) \
                ON CONFLICT(key) DO UPDATE SET online_id=MAX(COALESCE(online_id,0), COALESCE(excluded.online_id,0)), \
                local_id=COALESCE(local_id, excluded.local_id), status=COALESCE(excluded.status, status), \
                beatmap_id=COALESCE(beatmap_id, excluded.beatmap_id), md5=COALESCE(md5, excluded.md5), \
                played=COALESCE(played, excluded.played), ranked=MAX(COALESCE(ranked,0), COALESCE(excluded.ranked,0))",
               params![row.key, row.src, row.local_id, row.online_id, row.player_id, row.sha256, row.md5, row.beatmap_id, row.status,
                       row.played, row.imported, row.client, row.mods, row.rate, row.ranked as i64, dumps(&json!(row.stats)), row.acc, row.n,
                       row.total, row.pp, row.fresh as i64])?;
    Ok(Some(row.key))
}

/// Keymodes holding at least `share` of the player's latest n plays; empty before 20 plays.
pub fn played_keys(db: &Db, n: i64, share: f64) -> Result<Vec<i64>> {
    let mut statement = db.prepare("SELECT i.keys FROM scores s JOIN installed i ON i.sha256=s.sha256 WHERE s.src!='public' ORDER BY s.played DESC LIMIT ?")?;
    let rows: Vec<i64> = statement.query_map([n], |r| r.get::<_, Option<i64>>(0))?.filter_map(|k| k.ok().flatten()).filter(|k| SUPPORTED_KEYS.contains(k)).collect();
    if rows.len() < 20 {
        return Ok(Vec::new());
    }
    let mut out: Vec<i64> = rows.iter().copied().filter(|k| rows.iter().filter(|x| *x == k).count() as f64 >= share * rows.len() as f64).collect();
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Hand SQLite's freed heap back to the OS: glibc keeps it after the fit and each build (Rust's own is `ms_calc::give_memory_back`).
pub fn release_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // Safety: no arguments beyond the padding, callable from any thread.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> Db {
        connect(Path::new(":memory:")).unwrap()
    }

    #[test]
    fn stable_loss_fits_the_curve_and_inverts() {
        let truth = StableLoss { slope: 0.98, knee: 0.007 };
        let xy: Vec<(f64, f64)> = (1..60).map(|i| i as f64 * 0.002).map(|x| (x, truth.stable(x))).collect();
        let l = fit_loss(&xy).unwrap();
        assert!((l.slope - truth.slope).abs() < 1e-4 && (l.knee - truth.knee).abs() < 1e-5, "{l:?}");
        assert!(fit_loss(&xy[..19]).is_none());
        for x in [0., 0.001, 0.02, 0.1] {
            assert!((l.lazer(l.stable(x)) - x).abs() < 1e-12);
        }
        // the gap closes towards SS: a GREAT-only play loses nothing on stable
        assert!(l.stable(0.) == 0. && l.stable(0.002) / 0.002 < 0.3 && l.stable(0.1) / 0.1 > 0.9);
    }

    #[test]
    fn near_names_are_the_rows_rated_inside_their_keymodes_window() {
        let db = db();
        let row = |name: &str, keys: i64, overall: f64| {
            let mut d = ms_calc::val::Dict::new();
            d.set("keys", ms_calc::val::Val::Int(keys));
            d.set("overall", overall);
            d.set("sk", ms_calc::val::Val::List(vec![ms_calc::val::Val::F(0.5); 400])); // a real row is ~3 kB: its head is read alone
            db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params![format!("{name}|old"), crate::codec::encode(&ms_calc::val::Val::Dict(d))]).unwrap();
        };
        row("in@1.000", 7, 9.0);
        row("low@1.000", 7, 6.0);
        row("high@1.000", 7, 12.0);
        row("other@1.000", 4, 9.0); // a keymode without a window: not near
        row("unasked@1.000", 7, 9.0);
        db.execute("INSERT INTO feats(key,data) VALUES ('text@1.000|old', '{\"keys\": 7}')", []).unwrap(); // unreadable head: carried first, to be safe
        let names = ["in", "low", "high", "other", "text", "gone"].iter().map(|n| format!("{n}@1.000")).collect();
        let mut near: Vec<String> = near_names(&db, &names, &[(7, (7.5, 10.5))].into_iter().collect()).unwrap().into_iter().collect();
        near.sort();
        assert_eq!(near, ["in@1.000", "text@1.000"]);
    }

    #[test]
    fn pruning_takes_only_other_calculators_rows() {
        let dir = std::env::temp_dir().join(format!("ms-prune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = connect(&dir.join("rec.db")).unwrap();
        log_event(&db, "start", None, Some(1.), &json!({})).unwrap();
        kv_set(&db, "k", &json!(1)).unwrap();
        for key in ["a@1.000|old", "b@1.000|old"] {
            db.execute("INSERT INTO feats(key,data) VALUES (?,x'00')", [key]).unwrap();
        }
        assert_eq!(prune_feats(&db, "new").unwrap(), None, "no rows of the current calculator: nothing goes");
        db.execute("INSERT INTO feats(key,data) VALUES ('a@1.000|new',x'00')", []).unwrap();
        assert_eq!(prune_feats(&db, "new").unwrap(), Some(2));
        assert_eq!(prune_feats(&db, "new").unwrap(), Some(0));
        let rows: i64 = db.query_row("SELECT COUNT(*) FROM feats", [], |r| r.get(0)).unwrap();
        let events: i64 = db.query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0)).unwrap();
        assert_eq!((rows, events, kv_get(&db, "k")), (1, 1, Some(json!(1))));
        drop(db);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_transaction_that_reads_then_writes_survives_another_connections_commit() {
        let dir = std::env::temp_dir().join(format!("ms-busy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (connect(&dir.join("rec.db")).unwrap(), connect(&dir.join("rec.db")).unwrap());
        b.busy_timeout(std::time::Duration::from_millis(50)).unwrap();
        kv_set(&a, "k", &json!(0)).unwrap();
        let tx = a.unchecked_transaction().unwrap();
        assert_eq!(kv_get(&tx, "k"), Some(json!(0)));
        assert!(kv_set(&b, "k", &json!(1)).is_err(), "the other writer waits for the open transaction");
        kv_set(&tx, "k", &json!(2)).unwrap();
        tx.commit().unwrap();
        kv_set(&b, "k", &json!(3)).unwrap();
        assert_eq!(kv_get(&a, "k"), Some(json!(3)));
        drop((a, b));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_new_feature_reaches_stored_rows_with_a_chart_once() {
        use ms_calc::val::{Dict, Val};
        let db = db();
        let row = |done: bool| {
            let mut f = Dict::new();
            f.set("overall", 5.);
            if done {
                f.set("x", 7.);
            }
            crate::codec::encode(&Val::Dict(f))
        };
        for (key, data) in [("a@1.000|c", row(false)), ("a@1.500|c", row(false)), ("gone@1.000|c", row(false)), ("b@1.000|c", row(true)), ("a@1.000|old", row(false))] {
            db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params![key, data]).unwrap();
        }
        let chart = |sha: &str| (sha != "gone").then(ms_calc::chart::Chart::default);
        assert_eq!(add_feature(&db, "c", "x", &chart, &|_| Val::F(1.)).unwrap(), 2, "both rates of a; b had it, gone has no file");
        let x = |key: &str| {
            let Val::Dict(f) = crate::codec::decode(&db.query_row("SELECT data FROM feats WHERE key=?", [key], |r| r.get::<_, Vec<u8>>(0)).unwrap()).unwrap() else { panic!() };
            (f.get("x").map(Val::f), f.f("overall"))
        };
        assert_eq!([x("a@1.500|c"), x("b@1.000|c"), x("gone@1.000|c"), x("a@1.000|old")], [(Some(1.), 5.), (Some(7.), 5.), (None, 5.), (None, 5.)]);
    }

    #[test]
    fn carried_features_take_the_rating_the_new_calibration_gives() {
        use ms_calc::val::{Dict, Val};
        let after = ms_calc::features::standard_params();
        let chart = |keys: i64, cj: f64| {
            let mut f = Dict::new();
            let mut cf = vec![0.; 12];
            (cf[1], cf[6]) = (cj, 0.3);
            f.set("keys", keys);
            f.set("overall", 5.); f.set("baseline_overall", 5.); f.set("raw_overall", 8.); f.set("od", 8.);
            f.set("calibration_features", Val::floats(&cf));
            f.set("rules", ms_calc::features::rules_stamp(&after)); // today's rules: only the calibration moves
            crate::codec::encode(&Val::Dict(f))
        };
        let db = db();
        for (key, data) in [("a@1.000", chart(10, 0.95)), ("c@1.000", chart(7, 0.95)), ("gone@1.000", chart(7, 0.95))] {
            db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params![format!("{key}|old"), data]).unwrap();
        }
        let file = |sha: &str| (sha != "gone").then(ms_calc::chart::Chart::default);
        assert_eq!(carry_feats(&db, &["old"], "new", &after, &file, None).unwrap(), 3);
        assert_eq!(carry_feats(&db, &["old"], "new", &after, &file, None).unwrap(), 1, "a stopped run can repeat; the row without a file is tried again");
        let gone: i64 = db.query_row("SELECT COUNT(*) FROM feats WHERE key='gone@1.000|new'", [], |r| r.get(0)).unwrap();
        assert_eq!(gone, 0, "no file, no rating: left out");
        let at = |key: &str| db.query_row("SELECT data FROM feats WHERE key=?", [key], |r| r.get::<_, Vec<u8>>(0)).unwrap();
        for (key, keys) in [("a@1.000", 10), ("c@1.000", 7)] {
            let Val::Dict(moved) = crate::codec::decode(&at(&format!("{key}|new"))).unwrap() else { panic!() };
            // Not the stored 5 times a ratio: what `after` rates these inputs, as a fresh analysis would (the ratio kept old
            // calibrations' shifts when "before" wasn't the old calibration, 2026-11-04).
            let want = ms_calc::model::final_rating(&after, keys, 8., moved.dict("execution"));
            assert!((moved.f("overall") - want).abs() < 1e-9, "{key}: {} vs {want}", moved.f("overall"));
        }
        // With its file, a row across a rule change is the fresh analysis, lazer's stars kept.
        let c = ms_calc::chart::Chart { keys: 7, t: (0..400).map(|i| 1000. + 90. * f64::from(i)).collect(), end: (0..400).map(|i| 1000. + 90. * f64::from(i)).collect(),
            col: (0..400).map(|i| (i * 3 % 7) as u8).collect(), ..Default::default() };
        let mut old = Dict::new();
        old.set("keys", 7i64); old.set("overall", 5.); old.set("stars", 4.2);
        db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params!["b@1.000|old", crate::codec::encode(&Val::Dict(old))]).unwrap();
        carry_feats(&db, &["old"], "new", &after, &|_| Some(c.clone()), None).unwrap();
        let Val::Dict(moved) = crate::codec::decode(&at("b@1.000|new")).unwrap() else { panic!() };
        let fresh = ms_calc::features::features_of(&ms_calc::compute::compute(&c, 1., true, &after).unwrap(), &after);
        assert_eq!((moved.f("overall"), moved.f("stam"), moved.f("stars")), (fresh.f("overall"), fresh.f("stam"), 4.2));
        let (fresh_overall, fresh_stam) = (fresh.f("overall"), fresh.f("stam"));
        // A row analysed under today's rules isn't analysed again: only its calibration moves.
        let mut current = fresh;
        current.set("overall", 5.); current.set("stam", 0.123);
        db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params!["d@1.000|old", crate::codec::encode(&Val::Dict(current))]).unwrap();
        carry_feats(&db, &["old"], "new", &after, &|_| Some(c.clone()), None).unwrap();
        let Val::Dict(moved) = crate::codec::decode(&at("d@1.000|new")).unwrap() else { panic!() };
        assert_eq!(moved.f("stam"), 0.123, "same rules: the stored analysis stays");
        // A row already under the new id but analysed under other rules (a dev tree's knob change) is analysed again too.
        let mut other = Dict::new();
        other.set("keys", 7i64); other.set("overall", 5.); other.set("stam", 0.5); other.set("rules", "other");
        db.execute("INSERT INTO feats(key,data) VALUES (?,?)", params!["e@1.000|new", crate::codec::encode(&Val::Dict(other))]).unwrap();
        carry_feats(&db, &["old"], "new", &after, &|_| Some(c.clone()), None).unwrap();
        let Val::Dict(moved) = crate::codec::decode(&at("e@1.000|new")).unwrap() else { panic!() };
        assert_eq!((moved.f("overall"), moved.f("stam")), (fresh_overall, fresh_stam), "a stale row under the target id is the fresh analysis");
    }

    #[test]
    fn accuracies_and_keys() {
        let s = [100, 50, 10, 5, 2, 1];
        assert!((acc_lazer(&s) - (305. * 100. + 300. * 50. + 2000. + 500. + 100.) / (305. * 168.)).abs() < 1e-12);
        assert_eq!(acc320(&[0; 6]), (0., 0));
        assert_eq!(score_key("a", 5, &[1, 2, 3, 4, 5, 6], None), "lz|a|5|1,2,3,4,5,6");
        assert_eq!(score_key("a", 5, &[1, 2, 3, 4, 5, 6], Some("2026-10-01T10:00:00+00:00")), "lz|a|5|1,2,3,4,5,6|1790848800.000");
    }

    #[test]
    fn mods_decide_rate_and_ranked() {
        assert_eq!(variant(&[]), (Some(1.), true));
        assert_eq!(variant(&[json!({"acronym": "DT"})]), (Some(1.5), true));
        assert_eq!(variant(&[json!({"acronym": "DT", "settings": {"speed_change": 1.3}})]), (Some(1.3), false));
        assert_eq!(variant(&[json!({"acronym": "HT", "settings": {"adjust_pitch": true}})]), (Some(0.75), true));
        assert_eq!(variant(&[json!({"acronym": "WU"})]), (Some(1.), false));
        assert_eq!(variant(&[json!({"acronym": "AS"})]), (None, false));
        assert!(!predictable_context(&[json!({"acronym": "AT"})], 1.) && predictable_context(&[json!({"acronym": "IN"}), json!({"acronym": "CS"})], 1.));
        assert!(predictable_context(&[json!({"acronym": "NC", "settings": {"speed_change": 1.2}})], 1.2));
    }

    #[test]
    fn a_tracking_pause_hides_its_events_and_edits_are_never_stale() {
        let db = db();
        let start = log_event(&db, "start", Some("md5:a"), Some(100.), &json!({"keys": 7, "rate": 1.})).unwrap();
        log_event(&db, "finish", Some("md5:a"), Some(200.), &json!({"start_id": start, "y": -3.})).unwrap();
        let load = |db: &Db| crate::events::load_events(db, 0.).unwrap();
        assert_eq!(load(&db).len(), 2);
        set_tracking(&db, false, Some(150.), Some(100.)).unwrap();
        assert!(load(&db).is_empty());
        set_tracking(&db, true, Some(201.), None).unwrap();
        log_event(&db, "start", Some("md5:b"), Some(202.), &json!({"keys": 7, "rate": 1.1})).unwrap();
        assert_eq!(load(&db).iter().map(|e| e.beatmap.clone().unwrap()).collect::<Vec<_>>(), ["md5:b"]);
        db.execute("UPDATE events SET info=? WHERE t=202", [json!({"keys": 7, "rate": 1.2}).to_string()]).unwrap();
        assert_eq!(load(&db)[0].info["rate"], 1.2);
        for t in [99., 100., 150., 200., 201.] {
            log_event(&db, "selected", None, Some(t), &json!({})).unwrap();
        }
        let ids: Vec<(i64, f64)> = db.prepare("SELECT id,t FROM events WHERE t>=0 ORDER BY t,id").unwrap().query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().map(Result::unwrap).collect();
        let allowed: Vec<i64> = ids.iter().filter(|x| tracking_allowed(&db, Some(x.1), None).unwrap()).map(|x| x.0).collect();
        assert_eq!(tracked_events(&db, 0., &[], None, None).unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), allowed);
        assert!(tracked_events(&db, 0., &["start"], None, None).unwrap().iter().all(|e| e.kind == "start"));
    }

    #[test]
    fn events_and_tracking() {
        let db = db();
        let id = log_event(&db, "start", Some("md5:a"), Some(10.), &json!({"x": 1})).unwrap();
        log_event(&db, "finish", Some("md5:a"), Some(20.), &json!({"x": 2})).unwrap();
        assert_eq!(annotate_attempt(&db, id, "failed", "n", 1.).unwrap(), annotate_attempt(&db, id, "failed", "n", 1.).unwrap());
        set_tracking(&db, false, Some(15.), None).unwrap();
        assert!(!tracking_enabled(&db).unwrap());
        assert_eq!(tracked_events(&db, 0., &[], None, None).unwrap().len(), 1);
        set_tracking(&db, true, Some(25.), None).unwrap();
        assert!(tracking_allowed(&db, Some(26.), None).unwrap() && !tracking_allowed(&db, Some(20.), None).unwrap());
    }

    #[test]
    fn upsert_fills_in_later_knowledge() {
        let db = db();
        let row = Score { key: "lz|a|1|1,0,0,0,0,0".into(), src: "live".into(), sha256: Some("a".into()), total: 1, stats: [1, 0, 0, 0, 0, 0], ..Score::default() };
        upsert_score(&db, row.clone()).unwrap();
        upsert_score(&db, Score { online_id: 7, local_id: Some("u".into()), ..row }).unwrap();
        let (online, local): (i64, String) = db.query_row("SELECT online_id, local_id FROM scores", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        assert_eq!((online, local.as_str()), (7, "u"));
    }
}
