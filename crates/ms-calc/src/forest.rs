//! The families fit's tree stage (user 2026-12-04: "make it more precise"): boosted regression trees over the chart's plain joint
//! inputs (skills, mechanisms, level, the window, log rate, the arm's share) and its keymode, fitted by `calib joint` to what the
//! linear families correction leaves of the public map errors. Trees find the interactions a linear fit needs a hand-made product
//! for (a skill that bends with rate or level, a keymode where one mechanism matters more). Pooled over keymodes: thin keymodes
//! borrow the splits of the others and keep their own only where their data carries one. Read once per calculator
//! (`Params::forest`), applied inside `model::joint_shift` with the linear correction and faded with it at each keymode's top.
use serde_json::{json, Value};

/// The plain joint-row columns the trees read: every direct descriptor, the level, the extras, log rate and the TAIL inputs
/// (not the ×rate / ×level copies: a tree builds those interactions itself).
pub fn inputs(row_len: usize) -> Vec<usize> {
    let l = crate::flow::LEVEL;
    let tail = crate::flow::TAIL.len();
    (0..crate::flow::DIRECT).chain(l..l + 2 + crate::flow::EXTRA.len()).chain(row_len.saturating_sub(tail)..row_len).collect()
}

/// One tree, flattened: node i splits on input `feat[i]` (an index into the forest's inputs; `keys` is the last) at `thr[i]`
/// (≤ goes left), or is a leaf (`feat[i] < 0`) worth `value[i]`, plus, with linear leaves (W5, plan 2026-12-04), `slope[i][j]`
/// × (input `lin[j].input` clamped to [lo, hi] − its centre): a leaf keeps its trend past the data instead of its edge value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub feat: Vec<i32>,
    pub thr: Vec<f64>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub value: Vec<f64>,
    /// per node, empty for constant leaves
    pub slope: Vec<Vec<f64>>,
    /// the forest's leaf-model inputs (shared by its trees)
    pub lin: std::sync::Arc<Vec<Lin>>,
}

/// A leaf-model input: index into the forest's inputs, the centre its slope is about, and the range it is read in (the fit's
/// range ± a margin; infinite = the trend runs on).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lin {
    pub input: usize,
    pub centre: f64,
    pub lo: f64,
    pub hi: f64,
}

impl Lin {
    pub fn at(&self, x: &[f64]) -> f64 {
        x[self.input].clamp(self.lo, self.hi) - self.centre
    }
}

impl Tree {
    pub fn eval(&self, x: &[f64]) -> f64 {
        let i = self.leaf(x);
        match self.slope.get(i).filter(|s| !s.is_empty()) {
            Some(s) => self.value[i] + s.iter().zip(self.lin.iter()).map(|(b, l)| b * l.at(x)).sum::<f64>(),
            None => self.value[i],
        }
    }

    pub fn leaf(&self, x: &[f64]) -> usize {
        let mut i = 0;
        while self.feat[i] >= 0 {
            i = if x[self.feat[i] as usize] <= self.thr[i] { self.left[i] } else { self.right[i] } as usize;
        }
        i
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Forest {
    /// joint-row columns the trees read, in input order; the keymode follows them
    pub columns: Vec<usize>,
    pub trees: Vec<Tree>,
    /// W5: the trees act on every chart, not faded with the linear part at each keymode's top (`model::joint_shift`): the
    /// held-out top band decides (D18)
    pub unfaded: bool,
    /// every constant-leaf tree's nodes in one array, depth first (`Forest::new`); empty with linear leaves
    flat: Vec<Node>,
    roots: Vec<u32>,
    /// the deepest tree's depth in each run of `LANES` trees
    depth: Vec<u8>,
}

/// Trees walked side by side: a walk is a chain of dependent loads, so eight at once keep the core busy.
const LANES: usize = 8;

/// A node of the flat layout: a split on input `feat` at `thr` whose left child is the next node and right child `right`, or
/// a leaf worth `thr` that splits on the NaN input after the keymode (never ≤) to itself, so a walk of any length past it
/// stays put and needs no branch. The runtime walks one 16-byte node per level instead of five arrays per tree (2,000 trees
/// read twice a chart were 6 % of the calculator's time, calc 1697b93698dc).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Node {
    thr: f64,
    feat: i32,
    right: u32,
}

impl Forest {
    pub fn new(columns: Vec<usize>, trees: Vec<Tree>, unfaded: bool) -> Forest {
        let (mut flat, mut roots, mut depth): (Vec<Node>, Vec<u32>, Vec<u8>) = (Vec::new(), Vec::new(), Vec::new());
        let nan = columns.len() as i32 + 1;
        if trees.iter().all(|t| t.slope.iter().all(Vec::is_empty)) {
            for (n, t) in trees.iter().enumerate() {
                roots.push(flat.len() as u32);
                if n % LANES == 0 {
                    depth.push(0);
                }
                let mut stack = vec![(0usize, usize::MAX, 0u8)]; // (tree node, flat node whose right child it is, depth)
                while let Some((i, parent, d)) = stack.pop() {
                    if parent != usize::MAX {
                        flat[parent].right = flat.len() as u32;
                    }
                    let at = flat.len();
                    if t.feat[i] < 0 {
                        flat.push(Node { thr: t.value[i], feat: nan, right: at as u32 });
                        let deepest = depth.last_mut().unwrap();
                        *deepest = (*deepest).max(d);
                    } else {
                        flat.push(Node { thr: t.thr[i], feat: t.feat[i], right: 0 });
                        // the left subtree comes next, so it is pushed last
                        stack.push((t.right[i] as usize, at, d + 1));
                        stack.push((t.left[i] as usize, usize::MAX, d + 1));
                    }
                }
            }
        }
        Forest { columns, trees, unfaded, flat, roots, depth }
    }

    /// The tree inputs of a joint row (unextended) at `keys`.
    pub fn features(&self, row: &[f64], keys: f64) -> Vec<f64> {
        let mut x: Vec<f64> = self.columns.iter().map(|&c| row.get(c).copied().unwrap_or(0.)).collect();
        x.push(keys);
        x
    }

    /// The trees' log-rating shift of a joint row (unextended) at `keys`.
    pub fn shift(&self, row: &[f64], keys: f64) -> f64 {
        let mut x = self.features(row, keys);
        if self.roots.len() != self.trees.len() {
            return self.trees.iter().map(|t| t.eval(&x)).sum();
        }
        x.push(f64::NAN);
        let mut leaf = Vec::with_capacity(self.roots.len());
        for (chunk, &deepest) in self.roots.chunks(LANES).zip(&self.depth) {
            let mut at = [0usize; LANES];
            at.iter_mut().zip(chunk).for_each(|(a, &r)| *a = r as usize);
            let at = &mut at[..chunk.len()];
            for _ in 0..deepest {
                for i in at.iter_mut() {
                    let n = self.flat[*i];
                    *i = if x[n.feat as usize] <= n.thr { *i + 1 } else { n.right as usize };
                }
            }
            leaf.extend(at.iter().map(|&i| self.flat[i].thr));
        }
        leaf.iter().sum()
    }

    pub fn to_json(&self) -> Value {
        let trees: Vec<Value> = self.trees.iter().map(|t| {
            let mut v = json!({"feat": t.feat, "thr": t.thr, "left": t.left, "right": t.right, "value": t.value});
            if t.slope.iter().any(|s| !s.is_empty()) {
                v["slope"] = json!(t.slope);
            }
            v
        }).collect();
        let mut v = json!({"columns": self.columns, "trees": trees});
        if let Some(lin) = self.trees.first().map(|t| &t.lin).filter(|l| !l.is_empty()) {
            // JSON has no infinity: an unbounded side is written as null
            let side = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
            v["lin"] = Value::Array(lin.iter().map(|l| json!([l.input, l.centre, side(l.lo), side(l.hi)])).collect());
        }
        if self.unfaded {
            v["unfaded"] = json!(true);
        }
        v
    }

    pub fn from_json(v: &Value) -> Option<Forest> {
        let nums = |t: &Value, k: &str| -> Option<Vec<f64>> { t[k].as_array()?.iter().map(Value::as_f64).collect() };
        let lin: std::sync::Arc<Vec<Lin>> = std::sync::Arc::new(match v["lin"].as_array() {
            Some(a) => a.iter().map(|l| Some(Lin { input: l[0].as_u64()? as usize, centre: l[1].as_f64()?, lo: l[2].as_f64().unwrap_or(f64::NEG_INFINITY), hi: l[3].as_f64().unwrap_or(f64::INFINITY) })).collect::<Option<Vec<Lin>>>()?,
            None => Vec::new(),
        });
        let trees = v["trees"].as_array()?.iter().map(|t| Some(Tree {
            feat: nums(t, "feat")?.into_iter().map(|x| x as i32).collect(),
            thr: nums(t, "thr")?,
            left: nums(t, "left")?.into_iter().map(|x| x as u32).collect(),
            right: nums(t, "right")?.into_iter().map(|x| x as u32).collect(),
            value: nums(t, "value")?,
            slope: match t["slope"].as_array() {
                Some(a) => a.iter().map(|s| s.as_array().map(|s| s.iter().filter_map(Value::as_f64).collect())).collect::<Option<Vec<Vec<f64>>>>()?,
                None => Vec::new(),
            },
            lin: lin.clone(),
        })).collect::<Option<Vec<Tree>>>()?;
        let columns = v["columns"].as_array()?.iter().map(|c| c.as_u64().map(|c| c as usize)).collect::<Option<Vec<usize>>>()?;
        Some(Forest::new(columns, trees, v["unfaded"].as_bool().unwrap_or(false)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forest_reads_its_columns_and_the_keymode_and_survives_json() {
        // one stump on column 3, one on the keymode (input 2 = the last after two columns)
        let f = Forest::new(vec![1, 3], vec![
            Tree { feat: vec![1, -1, -1], thr: vec![0.5, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., -0.1, 0.2], ..Tree::default() },
            Tree { feat: vec![2, -1, -1], thr: vec![7.0, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., 0., 0.05], ..Tree::default() },
        ], false);
        let row = [9., 9., 9., 1.0];
        assert!((f.shift(&row, 7.) - 0.2).abs() < 1e-12);
        assert!((f.shift(&row, 10.) - 0.25).abs() < 1e-12);
        assert!((f.shift(&[9., 9., 9., 0.], 4.) + 0.1).abs() < 1e-12);
        assert_eq!(Forest::from_json(&f.to_json()), Some(f));
    }

    #[test]
    fn the_flat_layout_reads_what_the_trees_read() {
        // nodes stored out of depth-first order: 0 splits to 3 (left) and 1 (right), 3 splits to 4 and 2
        let t = Tree { feat: vec![0, -1, -1, 1, -1], thr: vec![0.5, 0., 0., 2.0, 0.], left: vec![3, 0, 0, 4, 0], right: vec![1, 0, 0, 2, 0],
            value: vec![0., 0.7, -0.3, 0., 0.11], ..Tree::default() };
        let u = Tree { feat: vec![2, -1, -1], thr: vec![5.0, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., 0.013, -0.029], ..Tree::default() };
        let f = Forest::new(vec![0, 1], vec![t, u.clone(), u], false);
        for x in [[0.1, 1.0], [0.1, 3.0], [0.9, 0.0], [0.5, 2.0]] {
            for keys in [4., 7.] {
                let row = f.features(&x, keys);
                assert_eq!(f.shift(&x, keys).to_bits(), f.trees.iter().map(|t| t.eval(&row)).sum::<f64>().to_bits());
            }
        }
        assert_eq!(f.shift(&[0.1, 3.0], 4.).to_bits(), (-0.3f64 + 0.013 + 0.013).to_bits());
    }

    #[test]
    fn linear_leaves_keep_their_slope_inside_their_range_and_survive_json() {
        // one stump on input 0; its right leaf has a slope on input 1 about 2, read in [0, 5] (above 5 it holds)
        let lin = std::sync::Arc::new(vec![Lin { input: 1, centre: 2., lo: 0., hi: 5. }]);
        let t = Tree { feat: vec![0, -1, -1], thr: vec![0.5, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., 0.1, 0.3],
            slope: vec![vec![], vec![], vec![0.2]], lin };
        let f = Forest::new(vec![4, 6], vec![t], true);
        assert!((f.trees[0].eval(&[1., 4.]) - (0.3 + 0.2 * 2.)).abs() < 1e-12);
        assert!((f.trees[0].eval(&[1., 9.]) - (0.3 + 0.2 * 3.)).abs() < 1e-12);
        assert!((f.trees[0].eval(&[0., 9.]) - 0.1).abs() < 1e-12);
        assert_eq!(Forest::from_json(&f.to_json()), Some(f.clone()));
        // unbounded sides go through JSON as null
        let open = Forest::new(f.columns.clone(), vec![Tree { lin: std::sync::Arc::new(vec![Lin { input: 1, centre: 0., lo: f64::NEG_INFINITY, hi: f64::INFINITY }]), ..f.trees[0].clone() }], f.unfaded);
        assert_eq!(Forest::from_json(&open.to_json()), Some(open));
    }
}
