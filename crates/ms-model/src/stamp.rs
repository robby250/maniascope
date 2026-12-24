//! What stored packed rows are of: a hash of the rows this build makes from made-up analyses. Hashing the sources instead made
//! every start after an update pack the whole library again (G835LX's data: 55 s on two cores before the first new list).
use crate::predict::{body, Consts, Packer};
use ms_calc::val::{Dict, Val};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

/// The first bytes of every packed row.
pub fn stamp() -> [u8; 4] {
    static STAMP: OnceLock<[u8; 4]> = OnceLock::new();
    *STAMP.get_or_init(|| of(&Packer::standard()))
}

fn of(packer: &Packer) -> [u8; 4] {
    let mut dice = Dice(1);
    let mut h = Sha256::new();
    let leaves = leaves();
    for _ in 0..800 {
        let f = analysis(&mut dice, &leaves);
        h.update(body(&packer.entry(dice.pick(&[0.5, 0.75, 1., 1.1, 1.5]), &f)));
    }
    h.finalize()[..4].try_into().unwrap()
}

/// The names the skill trees read a technical profile by.
fn leaves() -> Vec<String> {
    crate::skills::feat_trees().iter().flatten().filter_map(|x| x.0.rsplit('/').next().map(str::to_string)).collect()
}

/// splitmix64
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn to(&mut self, high: f64) -> f64 {
        high * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[(self.next() % of.len() as u64) as usize]
    }

    /// Now and then a field is missing.
    fn some(&mut self) -> bool {
        self.next() % 16 != 0
    }
}

/// An analysis with every field a packed row reads, each anywhere in its range, so a moved threshold shows too.
fn analysis(d: &mut Dice, leaves: &[String]) -> Dict {
    let mut f = Dict::new();
    f.set("keys", Val::Int(1 + (d.next() % 10) as i64));
    for (k, high) in [("overall", 20.), ("od", 10.), ("ln", 2.), ("stam", 2.), ("window_shift", 5.), ("length", 6e5), ("notes", 5000.), ("stars", 12.), ("hits", 6000.), ("note_far", 1.), ("arm_share", 1.), ("hand_repeat", 1.)] {
        if d.some() {
            f.set(k, Val::F(d.to(high)));
        }
    }
    if d.next() % 12 == 0 {
        f.set("invert", Val::F(1.));
    }
    if d.some() {
        f.set("shapes", Val::floats(&[d.to(0.6), d.to(0.3)]));
    }
    if d.some() {
        f.set("description", Val::Str(d.pick(&["Vibro", "Mash / Jack", "Delay / Stream", "Stream / Delay", "Chordjack / LN", "", "Jumptrill"]).to_string()));
    }
    let names = &Consts::shared().names;
    for (dict, high) in [("sk", 1.3), ("presence", 0.6), ("tech_profile", 1.)] {
        let mut v = Dict::new();
        names.iter().chain(leaves.iter().filter(|_| dict == "tech_profile")).for_each(|k| if d.next() % 3 != 0 {
            v.set(k, Val::F(d.to(high)));
        });
        if d.some() {
            f.set(dict, Val::Dict(v));
        }
    }
    let mut nps = Dict::new();
    nps.set("version", Val::Int(d.pick(&[ms_calc::structure::STRUCTURE_VERSION, ms_calc::structure::STRUCTURE_VERSION, ms_calc::structure::STRUCTURE_VERSION, 1])));
    for (k, high) in [("nps", 40.), ("play_span", 400.), ("drill", 1.), ("chord", 4.), ("overlap", 1.), ("wide", 1.), ("repeat", 1.), ("burst", 3.), ("active", 1.), ("rhythm", 3.), ("vibro_runs", 1.), ("vibro_rest", 40.), ("vibro_speed", 20.), ("unhittable", 0.5)] {
        if d.some() {
            nps.set(k, Val::F(d.to(high)));
        }
    }
    if d.some() {
        nps.set("family", Val::Str(format!("{:x}", d.next())));
    }
    if d.some() {
        f.set("nps", Val::Dict(nps));
    }
    for (dict, key, n) in [("endurance", "load", 0), ("execution", "residual_vector", 256)] {
        let mut v = Dict::new();
        v.set(key, if n == 0 { Val::F(d.to(1.)) } else { Val::floats(&(0..n).map(|_| d.to(1.)).collect::<Vec<_>>()) });
        if d.some() {
            f.set(dict, Val::Dict(v));
        }
    }
    if d.some() {
        f.set("calibration_features", Val::floats(&(0..12).map(|_| d.to(1.)).collect::<Vec<_>>()));
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each field of an analysis a packed row reads changes the stamp when it is read another way.
    #[test]
    fn the_stamp_follows_what_a_row_reads() {
        let packer = Packer::standard();
        assert_eq!(of(&packer), of(&packer));
        let rows = |edit: &dyn Fn(&mut Dict)| {
            let (mut dice, leaves) = (Dice(1), leaves());
            let mut h = Sha256::new();
            for _ in 0..200 {
                let mut f = analysis(&mut dice, &leaves);
                edit(&mut f);
                h.update(body(&packer.entry(1., &f)));
            }
            h.finalize()
        };
        let plain = rows(&|_| {});
        for path in ["keys", "overall", "od", "ln", "stam", "window_shift", "length", "notes", "stars", "hits", "note_far", "arm_share", "hand_repeat", "invert", "shapes", "description", "sk", "presence", "tech_profile", "calibration_features",
                     "nps/version", "nps/nps", "nps/play_span", "nps/drill", "nps/chord", "nps/overlap", "nps/wide", "nps/repeat", "nps/burst", "nps/active", "nps/rhythm", "nps/vibro_runs", "nps/vibro_rest", "nps/vibro_speed", "nps/unhittable", "nps/family",
                     "endurance/load", "execution/residual_vector"] {
            let without = rows(&|f| { match path.split_once('/') { Some((d, k)) => f.dict_mut(d).and_then(|x| x.pop(k)), None => f.pop(path) }; });
            assert_ne!(without, plain, "{path} is not among the probes");
        }
    }
}
