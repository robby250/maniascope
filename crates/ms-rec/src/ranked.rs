//! The PP candidates: every ranked or loved difficulty of the population pack × NM/HT/DT, packed as the lists' rows are
//! (`predict::Packed`) and kept in `ranked.bin` beside the database: reading them out of the pack took 2 s at every start.
use crate::pp::{file_names, pp_scale, top_skill, VARIANTS};
use crate::rows::packer;
use ms_calc::background::background_map;
use ms_calc::val::Val;
use ms_data::public::Public;
use ms_model::stamp::stamp;
use ms_model::predict::{pack, unpack, Entry, Feats, Fixed, Packed};
use ms_model::shelf::{Row, Shelf};
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub struct Variant {
    pub bid: i64,
    pub rate: f64,
    pub var: &'static str,
    /// Without the skills (`Feats::lite`); `full` has them.
    pub f: Feats,
    pack: Row,
    pub md5: String,
    /// The pack's or the file's own; `pp::status` reads the installed revision's first.
    pub approved: i64,
    pub stars: f64,
    pub length: f64,
    pub scale: f64,
    pub skill: Option<String>,
    /// Artist, title, difficulty and set of a chart the pack doesn't have; None: the pack's.
    pub own: Option<([String; 3], i64)>,
}

impl Variant {
    /// None: without stars, or too short to count.
    pub fn of(bid: i64, (rate, var): (f64, &'static str), md5: String, approved: i64, own: Option<([String; 3], i64)>, e: Entry, pack: Row) -> Option<Variant> {
        let (stars, f) = (e.stars?, e.feats?);
        if e.notes < 100. {
            return None;
        }
        let skill = top_skill(&f, &ms_model::predict::Consts::shared());
        Some(Variant { bid, rate, var, pack, md5, approved, stars, length: f.length / 1000. / rate, scale: pp_scale(stars, e.hits), skill, own, f: f.lite() })
    }

    pub fn full(&self) -> Option<Feats> {
        unpack(&self.pack.read()?)?.feats
    }

    /// Artist, title, difficulty, set.
    pub fn names(&self, public: &Public) -> ([String; 3], i64) {
        self.own.clone().or_else(|| public.map_info(self.bid).map(|m| (file_names(&m.file), m.set))).unwrap_or_default()
    }
}

/// A fit's `Fixed` of each variant: the PP target's and the shown one's.
pub type Fits = Vec<Option<(Fixed, Option<Fixed>)>>;

/// The candidates of some keymodes, and what a fit makes of them once.
#[derive(Clone)]
pub struct Pool {
    pub keys: Vec<i64>,
    /// `base`: read by whoever needs it first (a start reads ahead).
    pub base: Arc<OnceLock<Vec<Variant>>>,
    /// Ranked since the pack (installed, or on the website): follows the library.
    pub newer: Arc<OnceLock<Vec<Variant>>>,
    pub fits: Arc<OnceLock<Fits>>,
}

impl Pool {
    pub fn of(keys: &[i64]) -> Pool {
        Pool { keys: keys.to_vec(), base: Arc::default(), newer: Arc::default(), fits: Arc::default() }
    }

    pub fn read(&self, public: &Public, db_path: &Path) {
        self.base.get_or_init(|| base(public, &self.keys, db_path));
    }

    pub fn all(&self) -> impl Iterator<Item = &Variant> {
        self.base.get().into_iter().flatten().chain(self.newer.get().into_iter().flatten())
    }

    /// The same pack's candidates under another fit or library.
    pub fn again(&self) -> Pool {
        Pool { keys: self.keys.clone(), base: self.base.clone(), newer: Arc::default(), fits: Arc::default() }
    }
}

const MAGIC: &[u8; 8] = b"MSRANK01";

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |x| x.get()).saturating_sub(1).max(1)
}

/// The pack and the row layout a file is of.
fn tag(public: &Public) -> String {
    format!("{}|{}|{}|{}|{:02x?}", public.meta.calc, public.meta.snapshot, public.meta.built, public.meta.charts.len(), stamp())
}

/// (bid, place in VARIANTS, keys, packed row) of a file's records; None: of another pack, or damaged.
fn records<'a>(bytes: &'a [u8], tag: &str) -> Option<Vec<(i64, usize, i64, &'a [u8])>> {
    let body = bytes.strip_prefix(MAGIC)?;
    let (body, sum) = body.split_at_checked(body.len().checked_sub(4)?)?;
    let mut crc = flate2::Crc::new();
    crc.update(body);
    if crc.sum().to_le_bytes() != sum {
        return None;
    }
    let (n, body) = body.split_at_checked(4)?;
    let (name, mut rest) = body.split_at_checked(u32::from_le_bytes(n.try_into().ok()?) as usize)?;
    if name != tag.as_bytes() {
        return None;
    }
    let mut out = Vec::new();
    while !rest.is_empty() {
        let (head, tail) = rest.split_at_checked(14)?;
        let (row, next) = tail.split_at_checked(u32::from_le_bytes(head[10..].try_into().ok()?) as usize)?;
        out.push((i64::from_le_bytes(head[..8].try_into().ok()?), usize::from(head[8]), i64::from(head[9]), row));
        rest = next;
    }
    Some(out)
}

fn write(path: &Path, tag: &str, rows: &[(i64, usize, i64, Packed)]) -> std::io::Result<()> {
    let mut body = Vec::with_capacity(rows.iter().map(|r| r.3.len() + 14).sum::<usize>() + tag.len() + 4);
    body.extend((tag.len() as u32).to_le_bytes());
    body.extend(tag.as_bytes());
    for (bid, at, keys, pack) in rows {
        body.extend(bid.to_le_bytes());
        body.extend([*at as u8, *keys as u8]);
        body.extend((pack.len() as u32).to_le_bytes());
        body.extend(&pack[..]);
    }
    let mut crc = flate2::Crc::new();
    crc.update(&body);
    let partial = path.with_extension("partial");
    let mut file = std::fs::File::create(&partial)?;
    for part in [&MAGIC[..], &body, &crc.sum().to_le_bytes()] {
        std::io::Write::write_all(&mut file, part)?;
    }
    drop(file);
    std::fs::rename(&partial, path)
}

/// The pack's candidates of `keys`, from the file beside the database at `db_path`, made when missing.
pub fn base(public: &Public, keys: &[i64], db_path: &Path) -> Vec<Variant> {
    let (path, tag) = (db_path.with_file_name("ranked.bin"), tag(public));
    let shelf = Shelf::new();
    let variant = |bid: i64, at: usize, e: Entry, row: &[u8]| {
        let m = public.map_info(bid)?;
        Variant::of(bid, *VARIANTS.get(at)?, m.md5.clone(), m.approved, None, e, shelf.put(row))
    };
    let bytes = std::fs::read(&path).unwrap_or_default();
    if let Some(rows) = records(&bytes, &tag) {
        let rows: Vec<_> = rows.into_iter().filter(|r| keys.contains(&r.2)).collect();
        let parts: Vec<_> = rows.chunks(512).collect();
        return background_map(&parts, threads(), |part| Ok(part.iter().filter_map(|&(bid, at, _, row)| variant(bid, at, unpack(row)?, row)).collect::<Vec<_>>())).into_iter().flatten().flatten().collect();
    }
    drop(bytes);
    let packer = packer();
    let parts: Vec<_> = public.meta.charts.chunks(128).collect();
    let rows: Vec<(i64, usize, i64, Packed)> = background_map(&parts, threads(), |part| {
        let rows: Vec<_> = part.iter().flat_map(|c| VARIANTS.iter().enumerate().filter_map(|(at, (rate, _))| {
            let Some(Val::Dict(d)) = public.feature(c.0, *rate) else { return None };
            let e = packer.entry(*rate, &d);
            Some((c.0, at, e.feats.as_ref()?.keys, pack(&e)))
        }).collect::<Vec<_>>()).collect();
        public.release(); // else the whole pack stays mapped in: .4 GB on the first list after an update
        Ok(rows)
    }).into_iter().flatten().flatten().collect();
    if let Err(e) = write(&path, &tag, &rows) {
        eprintln!("{} not kept: {e}", path.display());
    }
    let parts: Vec<_> = rows.chunks(512).collect();
    background_map(&parts, threads(), |part| Ok(part.iter().filter(|r| keys.contains(&r.2)).filter_map(|(bid, at, _, row)| variant(*bid, *at, unpack(row)?, row)).collect::<Vec<_>>())).into_iter().flatten().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{sloped, world};

    #[test]
    fn the_kept_candidates_are_the_packs() {
        let w = world("kept", sloped, 0);
        let db = w.dir.join("rec.db");
        let (made, kept) = (base(&w.public, &[7], &db), base(&w.public, &[7], &db));
        let file = db.with_file_name("ranked.bin");
        assert!(made.len() == w.charts.len() && file.is_file());
        let of = |v: &[Variant]| v.iter().map(|v| (v.bid, v.rate.to_bits(), v.pack.read().unwrap().into_owned(), v.md5.clone(), v.stars.to_bits(), v.scale.to_bits(), v.skill.clone())).collect::<Vec<_>>();
        assert_eq!(of(&made), of(&kept));
        let bytes = std::fs::read(&file).unwrap();
        assert!(records(&bytes, &tag(&w.public)).is_some() && records(&bytes, "another pack").is_none());
        let mut hurt = bytes.clone();
        hurt[bytes.len() / 2] ^= 1;
        assert!(records(&hurt, &tag(&w.public)).is_none());
        std::fs::write(&file, &hurt).unwrap();
        assert_eq!(of(&base(&w.public, &[7], &db)), of(&made), "a damaged file is made again");
        assert_eq!(std::fs::read(&file).unwrap(), bytes);
        assert!(base(&w.public, &[4], &db).is_empty());
    }
}
