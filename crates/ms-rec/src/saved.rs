//! The last fit, kept beside the database (`fit.bin`), so a start shows cards and lists from it while the new fit runs
//! (user 2026-12-23: "fix the 7s startup wait too").
use crate::engine::{Refit, CALC_ID};
use crate::pp::{Ledger, Reference};
use crate::evidence::{Evidence, Rows};
use crate::recommender::{judged, Fitted, Target, SHOWN_AS_FITTED};
use ms_data::public::Public;
use ms_data::store::{Db, Result as Sql};
use ms_model::personal::Fit;
use ms_model::predict::{Consts, Feats, HashMap};
use ms_model::warmup::Model;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"MSFIT02\0";
type Best = HashMap<i64, (f64, bool, Option<String>)>;

/// Which fit it is: another client or population fits its own. Another predictor's stands until the start's own fit replaces it: every
/// calculator ship changes the predictor too, and the first start after one waited for its fit (154 s on 4 cores of G533QR). A field read
/// with another meaning needs a new MAGIC.
#[derive(Serialize, Deserialize, PartialEq, Clone)]
struct Stamp {
    calc: String,
    client: String,
    snapshot: String,
    pop: i64,
}

/// The file's parts, read side by side: the fit's plays, their charts, and the two targets' fits (the models are made of them).
#[derive(Serialize, Deserialize)]
struct Head<'a> {
    stamp: Cow<'a, Stamp>,
    seen: i64,
    best: Cow<'a, Best>,
    missing: usize,
    ranks: Cow<'a, HashMap<i64, i64>>,
    references: Cow<'a, HashMap<i64, Reference>>,
    levels: Cow<'a, HashMap<i64, f64>>,
    shown: (f64, f64),
    stable: bool,
    rows: Cow<'a, Vec<Evidence>>,
    reads: Cow<'a, ms_model::personal::Reads>,
    converts: Cow<'a, std::collections::HashSet<String>>,
}

#[derive(Serialize)]
struct FitsOut<'a>(&'a Fit, &'a Option<Fit>, Option<f64>, &'a Model);

#[derive(Deserialize)]
struct FitsIn(Fit, Option<Fit>, Option<f64>, Model);

pub struct Saved {
    head: Head<'static>,
    /// The newest `scores` row the fit read: later results are observed again.
    pub seen: i64,
    feats: Vec<Feats>,
    pp: FitsIn,
    display: Option<FitsIn>,
}

fn file(db_path: &Path) -> PathBuf {
    db_path.with_file_name("fit.bin")
}

/// The newest `scores` row now (its rowid: a replaced score takes a new one).
pub fn newest(db: &Db) -> Sql<i64> {
    db.query_row("SELECT COALESCE(MAX(rowid),0) FROM scores", [], |r| r.get(0))
}

/// Writes `r`, fitted on scores up to `seen` for `client`. Written beside and renamed; the checksum finds a file cut by a power loss.
pub fn save(db_path: &Path, r: &Refit, public: &Public, client: &str, seen: i64) -> Result<(), String> {
    let stamp = Stamp { calc: r.calc.clone(), client: client.into(), snapshot: public.meta.snapshot.clone(), pop: public.meta.pop.version as i64 };
    let f = &r.fitted;
    let head = Head { stamp: Cow::Owned(stamp), seen, best: Cow::Borrowed(&r.ledger.best), missing: r.missing, ranks: Cow::Borrowed(&r.ranks), references: Cow::Borrowed(&r.references), levels: Cow::Borrowed(&f.levels),
                      shown: f.shown, stable: f.stable, rows: Cow::Borrowed(&f.rows.rows), reads: Cow::Borrowed(&f.rows.reads), converts: Cow::Borrowed(&f.rows.converts) };
    let fits = |t: &'_ Target| rmp_serde::to_vec_named(&FitsOut(&t.fit, &t.own, t.vibro_pace, &t.warmup));
    // by name: a fit another version wrote with other fields fails to read instead of reading wrong
    let parts = [rmp_serde::to_vec_named(&head), rmp_serde::to_vec_named(&f.rows.feats), fits(&f.pp), f.display.as_ref().map_or(Ok(Vec::new()), fits)].into_iter().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let mut body = Vec::with_capacity(parts.iter().map(Vec::len).sum::<usize>() + 32);
    parts.iter().for_each(|p| body.extend((p.len() as u64).to_le_bytes()));
    parts.iter().for_each(|p| body.extend(p));
    let (to, partial) = (file(db_path), db_path.with_file_name("fit.partial"));
    let mut out = Vec::with_capacity(body.len() + 40);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&Sha256::digest(&body));
    out.extend_from_slice(&body);
    std::fs::write(&partial, out).and_then(|()| std::fs::rename(&partial, &to)).map_err(|e| e.to_string())
}

/// The saved fit of `client`; None: none, damaged, or of another kind.
pub fn load(db_path: &Path, client: &str) -> Option<Saved> {
    let bytes = std::fs::read(file(db_path)).ok()?;
    let body = bytes.strip_prefix(MAGIC)?;
    let (sum, body) = body.split_at_checked(32)?;
    let (sizes, mut rest) = body.split_at_checked(32)?;
    let mut parts = [&[][..]; 4];
    for (part, n) in parts.iter_mut().zip(sizes.chunks_exact(8)) {
        (*part, rest) = rest.split_at_checked(u64::from_le_bytes(n.try_into().ok()?) as usize)?;
    }
    fn read<T: serde::de::DeserializeOwned>(b: &[u8]) -> Option<T> {
        rmp_serde::from_slice(b).map_err(|e| eprintln!("saved fit not readable ({e}): fitting again")).ok()
    }
    let (whole, head, feats, pp, display) = std::thread::scope(|s| {
        let whole = s.spawn(|| sum == Sha256::digest(body).as_slice());
        let (feats, pp) = (s.spawn(|| read::<Vec<Feats>>(parts[1])), s.spawn(|| read::<FitsIn>(parts[2])));
        let display = s.spawn(|| if parts[3].is_empty() { Some(None) } else { read::<FitsIn>(parts[3]).map(Some) });
        let head = read::<Head<'static>>(parts[0]);
        (whole.join().unwrap_or(false), head, feats.join().ok().flatten(), pp.join().ok().flatten(), display.join().ok().flatten())
    });
    if !whole {
        eprintln!("saved fit damaged: fitting again");
        return None;
    }
    let head = head?;
    if head.stamp.client != client {
        return None;
    }
    Some(Saved { seen: head.seen, head, feats: feats?, pp: pp?, display: display? })
}

/// Calculator `calc`'s population pack in any snapshot's folder (`calculators/<calc>/public.msp`).
pub fn pack(calc: &str) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(ms_data::paths::rolling()).ok()?.flatten().map(|e| e.path().join("calculators").join(calc).join("public.msp")).filter(|p| p.is_file()).collect();
    found.sort();
    found.pop()
}

/// Older calculators' packs (350 MB each, the Python app's `public.pkl` too) go; this one's and the one before it (`before`, else
/// the newest) stay (user 2026-12-23).
pub fn drop_packs(before: &Option<String>) {
    drop_packs_in(ms_data::paths::rolling(), before)
}

fn drop_packs_in(rolling: PathBuf, before: &Option<String>) {
    let list = |p: PathBuf| std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).collect::<Vec<_>>();
    let file = |d: &Path| ["public.msp", "public.pkl"].map(|f| d.join(f)).into_iter().find(|p| p.is_file());
    let packs: Vec<PathBuf> = list(rolling).into_iter().flat_map(|d| list(d.join("calculators"))).filter(|d| file(d).is_some()).collect();
    let name = |p: &Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    if !packs.iter().any(|p| name(p) == CALC_ID && p.join("public.msp").is_file()) {
        return; // this calculator's own is elsewhere: nothing is known to be spare
    }
    let made = |p: &PathBuf| file(p)?.metadata().and_then(|m| m.modified()).ok();
    let others = || packs.iter().filter(|p| name(p) != CALC_ID);
    let keep = before.clone().filter(|b| others().any(|p| name(p) == *b)).or_else(|| others().max_by_key(|p| made(p)).map(|p| name(p)));
    for p in others().filter(|p| Some(name(p)) != keep) {
        if let Err(e) = std::fs::remove_dir_all(p) {
            eprintln!("old pack {} kept: {e}", p.display());
        }
    }
}

impl Saved {
    pub fn calc(&self) -> &str {
        &self.head.stamp.calc
    }

    /// Fitted against this pack's population.
    pub fn of(&self, public: &Public) -> bool {
        (self.calc(), self.head.stamp.snapshot.as_str(), self.head.stamp.pop) == (public.meta.calc.as_str(), public.meta.snapshot.as_str(), public.meta.pop.version as i64)
    }

    /// The fit with the library as it is now; `public`: the pack it was fitted against (`of`).
    pub fn refit<E>(self, library: impl FnOnce() -> Result<(HashMap<String, Arc<crate::catalog::Inst>>, std::collections::HashSet<String>), E>, public: &Public, c: &Arc<Consts>) -> Result<Refit, E> {
        let h = self.head;
        let (levels, converts, stable) = (h.levels.into_owned(), Arc::new(h.converts.into_owned()), h.stable);
        let target = |f: FitsIn, pop: &ms_data::public::Population, shown| Target::of(c, Arc::new(ms_model::public::population(pop, c)), &levels, f.0, f.1, f.2, Arc::new(f.3), shown, judged(stable), &converts);
        let (pp, display) = std::thread::scope(|s| {
            let display = s.spawn(|| self.display.zip(public.meta.pop_lazer.as_ref()).map(|(f, pop)| target(f, pop, SHOWN_AS_FITTED)));
            (target(self.pp, &public.meta.pop, h.shown), display.join().expect("the shown target"))
        });
        let rows = Rows { rows: h.rows.into_owned(), feats: self.feats, reads: h.reads.into_owned(), skipped: Default::default(), converts: converts.clone() };
        let fitted = Fitted { rows, pp, display, shown: h.shown, stable, levels: levels.clone() };
        let library = library()?;
        Ok(Refit { calc: h.stamp.into_owned().calc, fitted: Arc::new(fitted), installed: Arc::new(library.0), local_shas: Arc::new(library.1), ledger: Ledger::new(h.best.into_owned()), missing: h.missing, ranks: h.ranks.into_owned(), references: h.references.into_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{engine, install, spread, world};

    #[test]
    fn a_saved_fit_predicts_as_the_one_it_was_and_only_for_its_own_kind() {
        let w = world("saved", spread, 120);
        install(&w);
        let e = engine(&w);
        let path = w.dir.join("rec.db");
        save(&path, &e.r, &w.public, "lazer", newest(&w.db).unwrap()).unwrap();
        let s = load(&path, "lazer").expect("the fit just saved");
        assert!(s.of(&w.public) && s.calc() == CALC_ID);
        let back = crate::engine::Engine::new(w.public.clone(), e.c.clone(), s.refit(|| crate::engine::library(&w.db), &w.public, &e.c).unwrap(), e.settings.clone());
        let at = ms_data::store::now();
        let (a, b) = (e.state_at(&w.db, 0.95, at).unwrap(), back.state_at(&w.db, 0.95, at).unwrap());
        for (sha, md5, _) in &w.charts {
            let row = crate::rows::of_keys(&w.db, &[format!("{sha}@1.000|{CALC_ID}")]).unwrap().remove(0);
            let f = row.entry.feats.unwrap();
            let (x, y) = (e.predict(&f, md5, None, 1., &a).unwrap(), back.predict(&f, md5, None, 1., &b).unwrap());
            assert_eq!((format!("{:?}", x.pp), format!("{:?}", x.shown)), (format!("{:?}", y.pp), format!("{:?}", y.shown)));
        }
        assert_eq!((back.r.ledger.total(), back.r.ranks.len(), back.r.references.len()), (e.r.ledger.total(), e.r.ranks.len(), e.r.references.len()));
        assert!(load(&path, "stable").is_none(), "another client's scores are in other units");
        let mut bytes = std::fs::read(file(&path)).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(file(&path), &bytes).unwrap();
        assert!(load(&path, "lazer").is_none(), "damaged");
        std::fs::write(file(&path), &bytes[..middle]).unwrap();
        assert!(load(&path, "lazer").is_none(), "cut");
    }

    #[test]
    fn only_this_calculators_pack_and_the_one_before_stay() {
        let dir = std::env::temp_dir().join(format!("ms-packs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let at = |c: &str| dir.join("snapshot/calculators").join(c);
        for (c, f) in [("a", "public.pkl"), ("b", "public.msp"), ("c", "public.msp"), ("d", "notes.txt")] {
            std::fs::create_dir_all(at(c)).unwrap();
            std::fs::write(at(c).join(f), "x").unwrap();
        }
        let left = || ["a", "b", "c", "d", CALC_ID].map(|c| at(c).is_dir());
        drop_packs_in(dir.clone(), &Some("b".into()));
        assert_eq!(left(), [true, true, true, true, false], "without this calculator's own pack nothing goes");
        std::fs::create_dir_all(at(CALC_ID)).unwrap();
        std::fs::write(at(CALC_ID).join("public.msp"), "x").unwrap();
        drop_packs_in(dir.clone(), &Some("b".into()));
        assert_eq!(left(), [false, true, false, true, true]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
