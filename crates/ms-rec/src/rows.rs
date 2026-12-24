//! Stored analyses as lists and fits read them: packed rows (`feats::hot`), made from the analysis where one is missing.
use ms_calc::background::background_map;
use ms_calc::val::Val;
use ms_data::feats::{self, Cell, Stored};
use ms_data::store::{Db, Result};
use ms_model::predict::{unpack, Entry, Packed, Packer};
use ms_model::stamp::stamp;
use std::sync::{Arc, OnceLock};

/// Rows read at a time: their analyses are in memory together.
const PAGE: usize = 2048;

pub fn packer() -> Arc<Packer> {
    static P: OnceLock<Arc<Packer>> = OnceLock::new();
    P.get_or_init(|| Arc::new(Packer::standard())).clone()
}

pub struct Row {
    pub key: String,
    pub entry: Entry,
    pub pack: Packed,
}

/// (sha, rate, calculator) of a stored key.
pub fn parts(key: &str) -> Option<(&str, f64, &str)> {
    let (sha, rest) = key.split_once('@')?;
    let (rate, calc) = rest.split_once('|')?;
    Some((sha, rate.parse().ok()?, calc))
}

fn entry(key: &str, data: &[u8]) -> Option<Entry> {
    let (_, rate, _) = parts(key)?;
    let Ok(Val::Dict(f)) = ms_data::codec::load(data) else { return None };
    Some(packer().entry(rate, &f))
}

/// The packed form of a stored analysis.
pub fn packed(key: &str, data: &[u8]) -> Option<Vec<u8>> {
    entry(key, data).map(|e| ms_model::predict::pack(&e).into())
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |x| x.get()).saturating_sub(2).clamp(1, 6)
}

/// `stored` unpacked; what had to be packed first goes in `made`. A damaged row is left out: it is analysed again.
fn read(stored: Vec<Stored>, made: &mut Vec<(i64, String, Vec<u8>)>) -> Vec<Row> {
    let parts_: Vec<&[Stored]> = stored.chunks(64).collect();
    let rows: Vec<Option<(Entry, Packed, bool)>> = background_map(&parts_, threads(), |part| Ok(part.iter().map(|s| {
        match &s.cell {
            Cell::Hot(b) => unpack(b).map(|e| (e, b.as_slice().into(), false)),
            Cell::Cold(b) => entry(&s.key, b).map(|e| { let p = ms_model::predict::pack(&e); (e, p, true) }),
        }
    }).collect::<Vec<_>>())).into_iter().zip(&parts_).flat_map(|(r, p)| r.unwrap_or_else(|_| p.iter().map(|_| None).collect())).collect();
    stored.into_iter().zip(rows).filter_map(|(s, r)| {
        let (entry, pack, new) = r?;
        if new {
            made.push((s.id, s.key.clone(), pack.to_vec()));
        }
        Some(Row { key: s.key, entry, pack })
    }).collect()
}

/// The rows of `keys`.
pub fn of_keys(db: &Db, keys: &[String]) -> Result<Vec<Row>> {
    let (mut out, mut made) = (Vec::with_capacity(keys.len()), Vec::new());
    for page in keys.chunks(PAGE) {
        out.extend(read(feats::of_keys(db, page, &stamp())?, &mut made));
    }
    feats::keep_hot(db, &made);
    Ok(out)
}

/// Every stored rate of each chart of `shas`, handed over in pages; false from `page` stops.
pub fn of_charts(db: &Db, shas: &[String], page: &mut dyn FnMut(Vec<Row>) -> bool) -> Result<bool> {
    let mut made = Vec::new();
    for part in shas.chunks(512) {
        let mut stored = Vec::new();
        for sha in part {
            stored.extend(feats::of_chart(db, sha, &stamp())?);
        }
        if !page(read(stored, &mut made)) {
            feats::keep_hot(db, &made);
            return Ok(false);
        }
    }
    feats::keep_hot(db, &made);
    Ok(true)
}

/// The rows of `from` (`feats::schema`) stored after `after` up to `to`, packed ones first, in pages; false from `page` stops.
pub fn after(db: &Db, from: &str, after: i64, to: i64, page: &mut dyn FnMut(Vec<Row>) -> bool) -> Result<bool> {
    let cold = feats::cold(db, from, after, to, &stamp())?;
    let mut at = after;
    loop {
        let stored = feats::hot(db, from, at, to, PAGE)?;
        let Some(last) = stored.last() else { break };
        at = last.id;
        // another build's layout: its row is among the cold ones
        let stored = stored.into_iter().filter(|s| matches!(&s.cell, Cell::Hot(b) if b.starts_with(&stamp()))).collect();
        if !page(read(stored, &mut Vec::new())) {
            return Ok(false);
        }
    }
    for ids in cold.chunks(PAGE) {
        let mut made = Vec::new();
        let go = page(read(feats::by_id(db, from, ids)?, &mut made));
        feats::keep_hot(db, &made);
        if !go {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{chart_bytes, osu_ln, world};

    #[test]
    fn a_packed_row_reads_back_as_the_analysis_it_came_from() {
        let w = world("packed", |_| 0.95, 1);
        let prm = ms_calc::features::standard_params();
        for (i, bytes) in [chart_bytes(3), osu_ln(7, 0.12, 5)].into_iter().enumerate() {
            let fs = ms_calc::features::features_batch(&[(bytes, vec![1., 1.25])], 1, &prm).remove(0).unwrap();
            let keys: Vec<String> = fs.iter().map(|(rate, f)| {
                let key = format!("chart{i}@{rate:.3}|c");
                feats::put(&w.db, &key, &Val::Dict(f.clone())).unwrap();
                key
            }).collect();
            let from_analysis = of_keys(&w.db, &keys).unwrap(); // packed and kept
            let from_pack = feats::of_keys(&w.db, &keys, &stamp()).unwrap();
            assert!(from_pack.iter().all(|s| matches!(s.cell, Cell::Hot(_))), "kept");
            let again = of_keys(&w.db, &keys).unwrap();
            assert_eq!((from_analysis.len(), again.len()), (2, 2));
            for (a, b) in from_analysis.iter().zip(&again) {
                assert_eq!((&a.key, &a.pack), (&b.key, &b.pack));
                assert_eq!(ms_model::predict::pack(&b.entry), a.pack, "nothing is lost in the packed form");
                let direct = fs.iter().find(|(r, _)| b.key.contains(&format!("@{r:.3}|"))).unwrap();
                assert_eq!((b.entry.notes, b.entry.version()), (direct.1.f("notes"), Some(ms_calc::structure::STRUCTURE_VERSION)));
            }
        }
    }
}
