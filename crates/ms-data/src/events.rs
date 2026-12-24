//! Reading the event log the way sessions need it: exposures of the last two weeks, exact chart identities.
use crate::store::{acc_lazer, parse_stats, tracked_events, tracked_events_after, Db, Event, Result};
use rusqlite::OptionalExtension;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub const HISTORY_S: f64 = 3. * 86400.;       // events that shape form and predictions
pub const EXPOSURE_S: f64 = 14. * 86400.;     // offers and plays that keep a map back
const EXPOSURE_KINDS: [&str; 10] = ["offer", "next", "open", "skip", "snooze", "start", "finish", "abort", "reset", "void"];
const EXPOSURE_FIELDS: [&str; 8] = ["md5", "sha", "bid", "mode", "length", "played_seconds", "progress", "start_id"];

pub fn positive_id(v: &Value) -> Option<i64> {
    let n = match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|x| x.fract() == 0.).map(|x| x as i64)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    };
    n.filter(|&n| n > 0)
}

fn text(v: Option<&Value>) -> Option<String> {
    match v {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    }
}

/// Exact revision across rates; a sentinel online id is never an identity.
pub fn event_key(c: &Value) -> Option<String> {
    if let Some(md5) = text(c.get("md5")) {
        return Some(format!("md5:{md5}"));
    }
    if let Some(sha) = text(c.get("sha")).or_else(|| text(c.get("sha256"))) {
        return Some(format!("sha:{sha}"));
    }
    c.get("bid").and_then(positive_id).map(|b| format!("bid:{b}"))
}

pub fn legacy_key(value: &str) -> Option<String> {
    if value.starts_with("md5:") || value.starts_with("sha:") || value.starts_with("bid:") {
        return Some(value.to_string());
    }
    match value.len() {
        32 => Some(format!("md5:{value}")),
        64 => Some(format!("sha:{value}")),
        _ => positive_id(&json!(value)).map(|b| format!("bid:{b}")),
    }
}

fn exposures(db: &Db, start: f64, until: f64) -> Result<Vec<Event>> {
    let mut out = tracked_events(db, start, &EXPOSURE_KINDS, Some(until), Some(&EXPOSURE_FIELDS))?;
    for e in &mut out {
        if let Some(o) = e.info.as_object_mut() {
            o.retain(|_, v| !v.is_null());
        }
    }
    Ok(out)
}

/// Events since `since`, plus the older exposures back to two weeks, with `beatmap` resolved to the exact chart.
pub fn load_events(db: &Db, since: f64) -> Result<Vec<Arc<Event>>> {
    load_events_until(db, since, None)
}

/// `load_events` before `until` only (exclusive): the walk-forward audit's session at a start reads nothing later, and loading
/// every later event per start (their full start payloads) was a quarter of its time (2026-12-22 profile).
pub fn load_events_until(db: &Db, since: f64, until: Option<f64>) -> Result<Vec<Arc<Event>>> {
    let hour = (since / 3600.).floor() * 3600.;
    let mut events = exposures(db, hour - (EXPOSURE_S - HISTORY_S), hour)?;
    events.extend(exposures(db, hour, since)?);
    events.extend(tracked_events(db, since, &[], until, None)?);
    resolve(db, &mut events)?;
    trim(&mut events);
    Ok(events.into_iter().map(Arc::new).collect())
}

/// A start stores the chart's whole analysis; a session only ever reads its sk, and 14 days of it is tens of MB.
fn trim(events: &mut [Event]) {
    for e in events {
        if let Some(f) = e.info.get_mut("features").filter(|f| f.is_object()) {
            *f = json!({"sk": f.get("sk").cloned().unwrap_or(Value::Null)});
        }
    }
}

/// `load_events` for a live app, call after call: a stored event never changes, so only the rows since the last call are read
/// (a play writes 4–5 events, and reading 14 days again after each was .26 s apiece, 1.2 s of a list: G835LX 2026-12-23).
#[derive(Default)]
pub struct Recent {
    events: Vec<Event>, // unresolved: charts installed since may name them better
    last: i64,          // the newest row read; 0: nothing yet
    since: f64,
    pauses: Vec<(f64, Option<f64>)>, // a pause can cover events that were read before it
}

impl Recent {
    pub fn load(&mut self, db: &Db, since: f64) -> Result<Vec<Arc<Event>>> {
        let pauses: Vec<(f64, Option<f64>)> = db.prepare_cached("SELECT start,end FROM tracking_pauses ORDER BY start")?.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_>>()?;
        let newest: i64 = db.query_row("SELECT COALESCE(MAX(id),0) FROM events", [], |r| r.get(0))?;
        if pauses != self.pauses || since < self.since || newest < self.last {
            *self = Recent::default();
        }
        let oldest = (since / 3600.).floor() * 3600. - (EXPOSURE_S - HISTORY_S);
        let mut fresh = if self.last == 0 { exposures(db, oldest, since)? } else { Vec::new() };
        if newest > self.last {
            fresh.extend(tracked_events_after(db, self.last, if self.last == 0 { since } else { oldest }, &[], None, None)?);
            fresh.retain(|e| e.id <= newest); // a row another connection wrote meanwhile is the next call's
        }
        trim(&mut fresh);
        self.events.retain(|e| e.t >= oldest);
        // what has left the window of full events keeps what an exposure is read for
        let left = |e: &mut Event| {
            let exposure = EXPOSURE_KINDS.contains(&e.kind.as_str());
            if let Some(o) = e.info.as_object_mut().filter(|_| exposure) {
                o.retain(|k, v| EXPOSURE_FIELDS.contains(&k.as_str()) && !v.is_null());
            }
            exposure
        };
        let before = self.since;
        self.events.retain_mut(|e| !(before..since).contains(&e.t) || left(e));
        fresh.retain_mut(|e| e.t >= since || left(e));
        self.events.extend(fresh);
        self.events.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.id.cmp(&b.id)));
        (self.last, self.since, self.pauses) = (newest, since, pauses);
        let mut events = self.events.clone();
        resolve(db, &mut events)?;
        Ok(events.into_iter().map(Arc::new).collect())
    }
}

/// Events from `since` on, no older exposures.
pub fn events_since(db: &Db, since: f64) -> Result<Vec<Arc<Event>>> {
    let mut events = tracked_events(db, since, &[], None, None)?;
    resolve(db, &mut events)?;
    Ok(events.into_iter().map(Arc::new).collect())
}

fn resolve(db: &Db, events: &mut [Event]) -> Result<()> {
    let offers: HashMap<i64, Value> = events.iter().filter(|e| e.kind == "offer").map(|e| (e.id, e.info.clone())).collect();
    for e in events.iter_mut() {
        if e.kind == "finish" && e.info.get("y_lazer").is_none_or(Value::is_null) {
            if let Some(key) = text(e.info.get("key")) {
                let stats: Option<String> = db.query_row("SELECT stats FROM scores WHERE key=?", [key], |r| r.get(0)).optional()?.flatten();
                if let Some(s) = stats.as_deref().and_then(parse_stats) {
                    let a = acc_lazer(&s).min(0.999);
                    e.info["y_lazer"] = json!((1. - a).max(1e-3).ln());
                }
            }
        }
        if e.kind == "start" {
            let offered = e.info.get("offer_id").and_then(Value::as_i64).and_then(|id| offers.get(&id)).and_then(|o| o.get("rate")).cloned();
            if let (Some(rate), true) = (offered, e.info.get("offered_rate").is_none()) {
                e.info["offered_rate"] = rate;
            }
        }
    }
    let (mut sha_aliases, mut starts, mut observed) = (HashMap::<String, Option<String>>::new(), HashMap::new(), HashMap::<String, HashSet<String>>::new());
    for e in events.iter_mut() {
        if let (Some(sha), None) = (text(e.info.get("sha")), text(e.info.get("md5"))) {
            if !sha_aliases.contains_key(&sha) {
                let md5 = db.query_row("SELECT md5 FROM installed WHERE sha256=?", [&sha], |r| r.get::<_, Option<String>>(0)).optional()?.flatten();
                sha_aliases.insert(sha.clone(), md5);
            }
            if let Some(md5) = sha_aliases[&sha].clone() {
                e.info["md5"] = json!(md5);
            }
        }
        if let Some(key) = event_key(&json!({"md5": e.info.get("md5"), "sha": e.info.get("sha")})) {
            if e.kind == "start" {
                starts.insert(e.id, key.clone());
            }
            if let Some(b) = e.beatmap.as_ref().filter(|b| positive_id(&json!(b)).is_some()) {
                observed.entry(b.clone()).or_default().insert(key);
            }
        }
    }
    let mut aliases: HashMap<String, Option<String>> = observed.iter().filter(|(_, v)| v.len() == 1)
        .map(|(old, v)| (old.clone(), v.iter().next().cloned())).collect();
    for e in events.iter_mut() {
        let start = e.info.get("start_id").and_then(Value::as_i64).and_then(|s| starts.get(&s));
        let own = event_key(&json!({"md5": e.info.get("md5"), "sha": e.info.get("sha")}));
        if let (true, Some(key)) = (e.kind == "finish" || e.kind == "abort", start) {
            e.beatmap = Some(key.clone());
        } else if own.is_some() {
            e.beatmap = own;
        } else if let Some(old) = e.beatmap.clone() {
            if !aliases.contains_key(&old) {
                let mut matches: Vec<String> = Vec::new();
                if let Some(bid) = positive_id(&json!(old)) {
                    let mut q = db.prepare_cached("SELECT DISTINCT md5 FROM installed WHERE beatmap_id=? AND md5 IS NOT NULL LIMIT 2")?;
                    matches = q.query_map([bid], |r| r.get(0))?.collect::<Result<_>>()?;
                }
                aliases.insert(old.clone(), if matches.len() == 1 { Some(format!("md5:{}", matches[0])) } else { legacy_key(&old) });
            }
            e.beatmap = aliases[&old].clone();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The events a live app holds are the ones a full read gives, whatever was written, paused or left the window in between.
    #[test]
    fn recent_events_are_a_full_reads() {
        use crate::store::{connect, log_event, set_tracking};
        let same = |db: &Db, r: &mut Recent, since: f64| {
            let of = |v: Vec<Arc<Event>>| v.iter().map(|e| (e.id, e.t, e.kind.clone(), e.beatmap.clone(), e.info.clone())).collect::<Vec<_>>();
            let (a, b) = (of(r.load(db, since).unwrap()), of(load_events(db, since).unwrap()));
            assert_eq!(a, b, "since {since}");
            a.len()
        };
        let db = connect(std::path::Path::new(":memory:")).unwrap();
        let (t0, hour) = (100. * 86400., 3600.);
        let mut r = Recent::default();
        assert_eq!(same(&db, &mut r, t0), 0);
        let write = |i: usize, t: f64| {
            let sha = format!("{:064x}", i % 7);
            let offer = log_event(&db, "offer", None, Some(t), &json!({"sha": sha, "rate": 1.1, "mode": "nps", "note": "x"})).unwrap();
            let start = log_event(&db, "start", Some("12"), Some(t + 1.), &json!({"sha": sha, "md5": if i % 2 == 0 { json!("a".repeat(32)) } else { Value::Null }, "offer_id": offer, "length": 90.5, "features": {"sk": {"jack": 1.5}, "big": [1, 2]}})).unwrap();
            log_event(&db, "finish", None, Some(t + 90.), &json!({"start_id": start, "y": -3.})).unwrap();
            log_event(&db, "pp_result", None, Some(t + 91.), &json!({"start_id": start})).unwrap();
        };
        for i in 0..60 {
            write(i, t0 + i as f64 * 7. * hour);
            let since = t0 + i as f64 * 7. * hour - HISTORY_S;
            assert!(same(&db, &mut r, since) > 0);
            same(&db, &mut r, since + 60.);
        }
        let now = t0 + 60. * 7. * hour;
        write(3, now - 20. * hour); // recovered: a new row of an old time
        same(&db, &mut r, now - HISTORY_S);
        db.execute("INSERT INTO installed(sha256, md5, keys) VALUES (?, 'named', 7)", [format!("{:064x}", 1)]).unwrap();
        same(&db, &mut r, now - HISTORY_S);
        set_tracking(&db, false, Some(now - 30. * hour), None).unwrap();
        let paused = same(&db, &mut r, now - HISTORY_S);
        set_tracking(&db, true, Some(now - 10. * hour), None).unwrap();
        write(4, now);
        assert!(same(&db, &mut r, now - HISTORY_S) > paused);
        same(&db, &mut r, now - HISTORY_S - 7200.); // the clock went back
    }

    #[test]
    fn identities() {
        assert_eq!(event_key(&json!({"md5": "a", "sha": "b"})).as_deref(), Some("md5:a"));
        assert_eq!(event_key(&json!({"sha256": "b"})).as_deref(), Some("sha:b"));
        assert_eq!(event_key(&json!({"bid": -1})), None);
        assert_eq!(event_key(&json!({"bid": 5})).as_deref(), Some("bid:5"));
        assert_eq!(legacy_key("12").as_deref(), Some("bid:12"));
        assert_eq!(legacy_key(&"a".repeat(32)).as_deref(), Some(format!("md5:{}", "a".repeat(32)).as_str()));
    }
}
