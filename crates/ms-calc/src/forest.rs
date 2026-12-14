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
/// (≤ goes left), or is a leaf (`feat[i] < 0`) worth `value[i]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub feat: Vec<i32>,
    pub thr: Vec<f64>,
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub value: Vec<f64>,
}

impl Tree {
    pub fn eval(&self, x: &[f64]) -> f64 {
        self.value[self.leaf(x)]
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
    /// every tree's nodes in one array, depth first (`Forest::new`)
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
    pub fn new(columns: Vec<usize>, trees: Vec<Tree>) -> Forest {
        let (mut flat, mut roots, mut depth): (Vec<Node>, Vec<u32>, Vec<u8>) = (Vec::new(), Vec::new(), Vec::new());
        let nan = columns.len() as i32 + 1;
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
        Forest { columns, trees, flat, roots, depth }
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
        let trees: Vec<Value> = self.trees.iter().map(|t| json!({"feat": t.feat, "thr": t.thr, "left": t.left, "right": t.right, "value": t.value})).collect();
        json!({"columns": self.columns, "trees": trees})
    }

    pub fn from_json(v: &Value) -> Option<Forest> {
        let nums = |t: &Value, k: &str| -> Option<Vec<f64>> { t[k].as_array()?.iter().map(Value::as_f64).collect() };
        let trees = v["trees"].as_array()?.iter().map(|t| Some(Tree {
            feat: nums(t, "feat")?.into_iter().map(|x| x as i32).collect(),
            thr: nums(t, "thr")?,
            left: nums(t, "left")?.into_iter().map(|x| x as u32).collect(),
            right: nums(t, "right")?.into_iter().map(|x| x as u32).collect(),
            value: nums(t, "value")?,
        })).collect::<Option<Vec<Tree>>>()?;
        let columns = v["columns"].as_array()?.iter().map(|c| c.as_u64().map(|c| c as usize)).collect::<Option<Vec<usize>>>()?;
        Some(Forest::new(columns, trees))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_forest_reads_its_columns_and_the_keymode_and_survives_json() {
        // one stump on column 3, one on the keymode (input 2 = the last after two columns)
        let f = Forest::new(vec![1, 3], vec![
            Tree { feat: vec![1, -1, -1], thr: vec![0.5, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., -0.1, 0.2] },
            Tree { feat: vec![2, -1, -1], thr: vec![7.0, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., 0., 0.05] },
        ]);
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
            value: vec![0., 0.7, -0.3, 0., 0.11] };
        let u = Tree { feat: vec![2, -1, -1], thr: vec![5.0, 0., 0.], left: vec![1, 0, 0], right: vec![2, 0, 0], value: vec![0., 0.013, -0.029] };
        let f = Forest::new(vec![0, 1], vec![t, u.clone(), u]);
        for x in [[0.1, 1.0], [0.1, 3.0], [0.9, 0.0], [0.5, 2.0]] {
            for keys in [4., 7.] {
                let row = f.features(&x, keys);
                assert_eq!(f.shift(&x, keys).to_bits(), f.trees.iter().map(|t| t.eval(&row)).sum::<f64>().to_bits());
            }
        }
        assert_eq!(f.shift(&[0.1, 3.0], 4.).to_bits(), (-0.3f64 + 0.013 + 0.013).to_bits());
    }
}
