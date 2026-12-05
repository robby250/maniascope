//! Fits the families fit's tree stage (`ms_calc::forest`): gradient-boosted regression trees on histograms, weighted, with a
//! per-row multiplier (each map's share of the correction it keeps under its keymode's top, `model::family_fade`), so the
//! trees fit Σ w (r − m·F(x))² where the runtime applies m·F. The residual is the caller's (`resid`): own plays are compared
//! inside their sessions, so their part is cleaned with the prediction (`balance::Within`, a projection: its gradient is the
//! cleaned residual). Newton leaves with an L2 prior, a minimum hessian weight per leaf, row subsampling per tree (fixed seed:
//! a refit of the same data gives the same trees).
use ms_calc::forest::{Lin, Tree};
use std::sync::Arc;

fn par<A: Sync, T: Send>(items: &[A], f: impl Fn(&A) -> T + Sync) -> Vec<T> {
    ms_calc::background::background_map(items, 0, |a| Ok(f(a))).into_iter().map(|r: Result<T, String>| r.expect("no error path")).collect()
}

#[derive(Clone, Copy, Debug)]
pub struct Opts {
    pub trees: usize,
    pub depth: usize,
    pub learn: f64,
    /// a leaf's least share of the total hessian weight (w·m²)
    pub min_leaf: f64,
    /// L2 prior on leaf values, as a share of the total hessian weight
    pub l2: f64,
    pub subsample: f64,
    pub bins: usize,
    /// W5 linear leaves: L2 prior on a leaf's slopes, as a share of the total hessian weight (with `lin` empty: unused);
    /// at .002 (the value prior's) a slope fitted on [0, 1] kept 55 % of a linear trend at 2, at .0001 105 % (unit test)
    pub slope_l2: f64,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { trees: 2000, depth: 4, learn: 0.05, min_leaf: 0.004, l2: 0.002, subsample: 0.8, bins: 64, slope_l2: 0.0001 }
    }
}

/// Solves a·θ = b for a small symmetric positive definite a (Gaussian elimination with partial pivoting).
fn solve_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap_or(c);
        a.swap(c, p);
        b.swap(c, p);
        if a[c][c].abs() < 1e-300 {
            continue;
        }
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c][k] * x[k]).sum();
        x[c] = if a[c][c].abs() < 1e-300 { 0. } else { (b[c] - s) / a[c][c] };
    }
    x
}

/// Quantile edges per input over the fit rows; a value's bin is the number of edges under it, so "bin ≤ b" is "x ≤ edges[b]".
fn edges(x: &[Vec<f64>], nf: usize, bins: usize) -> Vec<Vec<f64>> {
    (0..nf).map(|f| {
        let mut v: Vec<f64> = x.iter().map(|r| r[f]).filter(|v| v.is_finite()).collect();
        v.sort_by(f64::total_cmp);
        let mut e: Vec<f64> = (1..bins).filter_map(|i| v.get(i * v.len() / bins).copied()).collect();
        e.dedup();
        e
    }).collect()
}

fn bin(e: &[f64], v: f64) -> u8 {
    if v.is_finite() { e.partition_point(|&b| b < v) as u8 } else { 0 }
}

/// The trees, in order (the learning rate is in their leaves): a caller reads prefixes to choose how many to keep.
/// `x` rows of inputs, `w` weights, `m` the runtime multiplier of each row, `resid` what is left of each row's error with the
/// trees so far predicting F (r − m·F for a plain row).
/// `lin`: the leaf-model inputs (W5; empty = constant leaves): each leaf solves value and slopes by Newton on [1, lin inputs].
pub fn boost(x: &[Vec<f64>], w: &[f64], m: &[f64], resid: &dyn Fn(&[f64]) -> Vec<f64>, o: &Opts, lin: &Arc<Vec<Lin>>) -> Vec<Tree> {
    let (n, nf) = (x.len(), x.first().map_or(0, Vec::len));
    if n == 0 || nf == 0 {
        return Vec::new();
    }
    let e = edges(x, nf, o.bins.min(255));
    // by input, so a histogram pass walks one column
    let xb: Vec<Vec<u8>> = (0..nf).map(|f| x.iter().map(|row| bin(&e[f], row[f])).collect()).collect();
    let h: Vec<f64> = w.iter().zip(m).map(|(w, m)| w * m * m).collect();
    let total: f64 = h.iter().sum();
    let (min_leaf, l2) = (o.min_leaf * total, o.l2 * total);
    let mut pred = vec![0f64; n];
    let mut rng = ms_calc::rng::Rng::new(29);
    let mut trees = Vec::with_capacity(o.trees);
    // MS_TREE_TRACE=<file>: every split's input, bin, gain and the runner-up input's gain, to find where two fits part
    let mut trace = std::env::var_os("MS_TREE_TRACE").and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::io::BufWriter::new);
    if let Some(tr) = trace.as_mut() {
        use std::io::Write;
        let _ = writeln!(tr, "fit n {n} inputs {nf} rows {:e}", x.iter().flatten().sum::<f64>());
    }
    for tree in 0..o.trees {
        let left = resid(&pred);
        let g: Vec<f64> = (0..n).map(|i| w[i] * m[i] * left[i]).collect();
        let rows: Vec<usize> = (0..n).filter(|_| o.subsample >= 1. || rng.random() < o.subsample).collect();
        let mut node = vec![0usize; n]; // node of each sampled row (index into `t`)
        let mut t = Tree { feat: vec![-1], thr: vec![0.], left: vec![0], right: vec![0], value: vec![0.], slope: Vec::new(), lin: lin.clone() };
        let mut open = vec![0usize];
        let mut split = vec![0u8]; // each node's split bin (x ≤ thr ⇔ bin ≤ split)
        for _ in 0..o.depth {
            let mut slot = vec![None; t.feat.len()]; // open node → its histogram slot
            open.iter().enumerate().for_each(|(s, &k)| slot[k] = Some(s));
            // the rows in open nodes, packed once per depth: (row, slot, gradient, hessian)
            let live: Vec<(usize, usize, f64, f64)> = rows.iter().filter_map(|&i| slot[node[i]].map(|s| (i, s * 256, g[i], h[i]))).collect();
            let mut tot = vec![(0f64, 0f64); open.len()];
            for &(_, s, gi, hi) in &live {
                tot[s / 256].0 += gi;
                tot[s / 256].1 += hi;
            }
            // each input's best split for every open node
            let inputs: Vec<usize> = (0..nf).collect();
            let best: Vec<Vec<(f64, u8)>> = par(&inputs, |&f| {
                let mut hist = vec![(0f64, 0f64); open.len() * 256];
                let col = &xb[f];
                for &(i, s, gi, hi) in &live {
                    let c = &mut hist[s + col[i] as usize];
                    c.0 += gi;
                    c.1 += hi;
                }
                (0..open.len()).map(|s| {
                    let (gt, ht) = tot[s];
                    let parent = gt * gt / (ht + l2);
                    let (mut gl, mut hl, mut top) = (0., 0., (0f64, 0u8));
                    for b in 0..e[f].len() {
                        let c = hist[s * 256 + b];
                        gl += c.0;
                        hl += c.1;
                        if hl < min_leaf || ht - hl < min_leaf { continue }
                        let gain = gl * gl / (hl + l2) + (gt - gl).powi(2) / (ht - hl + l2) - parent;
                        if gain > top.0 { top = (gain, b as u8) }
                    }
                    top
                }).collect()
            });
            let mut next = Vec::new();
            for (s, &k) in open.iter().enumerate() {
                let (gain, f, b) = (0..nf).map(|f| (best[f][s].0, f, best[f][s].1)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0., 0, 0));
                if let Some(tr) = trace.as_mut() {
                    use std::io::Write;
                    let second = (0..nf).filter(|&g| g != f).map(|g| best[g][s].0).fold(0., f64::max);
                    let _ = writeln!(tr, "{tree} {k} {f} {b} {gain:e} {second:e}");
                }
                if gain <= 1e-12 { continue }
                let (l, rt) = (t.feat.len() as u32, t.feat.len() as u32 + 1);
                split[k] = b;
                for _ in 0..2 {
                    split.push(0);
                    t.feat.push(-1);
                    t.thr.push(0.);
                    t.left.push(0);
                    t.right.push(0);
                    t.value.push(0.);
                }
                (t.feat[k], t.thr[k], t.left[k], t.right[k]) = (f as i32, e[f][b as usize], l, rt);
                next.extend([l as usize, rt as usize]);
            }
            if next.is_empty() { break }
            for &i in &rows {
                let k = node[i];
                if t.feat[k] >= 0 {
                    node[i] = if xb[t.feat[k] as usize][i] <= split[k] { t.left[k] } else { t.right[k] } as usize;
                }
            }
            open = next;
        }
        // Newton leaves from the sampled rows, shrunk by the learning rate
        if lin.is_empty() {
            let mut acc = vec![(0f64, 0f64); t.feat.len()];
            for &i in &rows {
                acc[node[i]].0 += g[i];
                acc[node[i]].1 += h[i];
            }
            for (k, (gs, hs)) in acc.into_iter().enumerate() {
                if t.feat[k] < 0 {
                    t.value[k] = o.learn * gs / (hs + l2);
                }
            }
        } else {
            // linear leaves: Σ h·z·zᵀ θ = Σ g·z, z = [1, lin inputs about their centres], ridge l2 on the value and slope_l2 on slopes
            let d = lin.len() + 1;
            let mut a = vec![vec![vec![0f64; d]; d]; t.feat.len()];
            let mut b = vec![vec![0f64; d]; t.feat.len()];
            let mut z = vec![0f64; d];
            for &i in &rows {
                z[0] = 1.;
                lin.iter().enumerate().for_each(|(j, l)| z[j + 1] = l.at(&x[i]));
                let (ak, bk) = (&mut a[node[i]], &mut b[node[i]]);
                for r in 0..d {
                    bk[r] += g[i] * z[r];
                    for c in 0..d {
                        ak[r][c] += h[i] * z[r] * z[c];
                    }
                }
            }
            t.slope = vec![Vec::new(); t.feat.len()];
            for k in 0..t.feat.len() {
                if t.feat[k] < 0 {
                    let mut ak = std::mem::take(&mut a[k]);
                    (0..d).for_each(|r| ak[r][r] += if r == 0 { l2 } else { o.slope_l2 * total });
                    let theta = solve_small(ak, std::mem::take(&mut b[k]));
                    t.value[k] = o.learn * theta[0];
                    t.slope[k] = theta[1..].iter().map(|v| o.learn * v).collect();
                }
            }
        }
        for i in 0..n {
            pred[i] += t.eval(&x[i]);
        }
        trees.push(t);
    }
    trees
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An interaction no linear column holds (input 0 matters only where input 1 is high), under weights and a multiplier:
    /// the trees find it, and their prediction × the multiplier matches it.
    #[test]
    fn boosted_trees_find_an_interaction_under_the_multiplier() {
        let mut rng = ms_calc::rng::Rng::new(5);
        let n = 4000;
        let x: Vec<Vec<f64>> = (0..n).map(|_| vec![rng.random(), rng.random(), rng.random()]).collect();
        let m: Vec<f64> = (0..n).map(|i| if i % 4 == 0 { 0.5 } else { 1. }).collect();
        let truth = |r: &[f64]| if r[1] > 0.5 { 0.3 * r[0] } else { 0. };
        let y: Vec<f64> = x.iter().zip(&m).map(|(r, m)| m * truth(r) + 0.01 * (rng.random() - 0.5)).collect();
        let w = vec![1.; n];
        let trees = boost(&x, &w, &m, &|p: &[f64]| y.iter().zip(&m).zip(p).map(|((y, m), p)| y - m * p).collect(), &Opts { trees: 300, ..Opts::default() }, &Arc::new(Vec::new()));
        let err: f64 = x.iter().map(|r| (trees.iter().map(|t| t.eval(r)).sum::<f64>() - truth(r)).powi(2)).sum::<f64>() / n as f64;
        let var: f64 = x.iter().map(|r| truth(r).powi(2)).sum::<f64>() / n as f64;
        assert!(err < 0.05 * var, "left {err:.5} of {var:.5}");
    }

    /// W5: a linear truth fitted on x ∈ [0, 1] and read at x = 2. Constant leaves hold their edge value; linear leaves keep
    /// the slope past the data (the reason for them), and a clamp at the fit's range brings the edge value back.
    #[test]
    fn linear_leaves_extrapolate_a_trend_past_the_data_and_constant_ones_do_not() {
        let mut rng = ms_calc::rng::Rng::new(7);
        let n = 3000;
        let x: Vec<Vec<f64>> = (0..n).map(|_| vec![rng.random(), rng.random()]).collect();
        let truth = |r: &[f64]| 0.5 * r[0] + if r[1] > 0.5 { 0.1 } else { 0. };
        let y: Vec<f64> = x.iter().map(|r| truth(r)).collect();
        let (w, m) = (vec![1.; n], vec![1.; n]);
        let fit_l = |lin: Vec<Lin>, sl: f64| boost(&x, &w, &m, &|p: &[f64]| y.iter().zip(p).map(|(y, p)| y - p).collect(), &Opts { trees: 300, slope_l2: sl, ..Opts::default() }, &Arc::new(lin));
        let fit = |lin: Vec<Lin>| fit_l(lin, Opts::default().slope_l2);
        let at = |trees: &[Tree], r: &[f64]| trees.iter().map(|t| t.eval(r)).sum::<f64>();
        let far = [2.0, 0.8];
        let constant = fit(Vec::new());
        let open = fit(vec![Lin { input: 0, centre: 0.5, lo: f64::NEG_INFINITY, hi: f64::INFINITY }]);
        let clamped = fit(vec![Lin { input: 0, centre: 0.5, lo: 0., hi: 1. }]);
        assert!((at(&open, &far) - truth(&far)).abs() < 0.1, "linear {:.3} truth {:.3}", at(&open, &far), truth(&far));
        assert!((at(&constant, &far) - truth(&[1.0, 0.8])).abs() < 0.05, "constant {:.3}", at(&constant, &far));
        assert!((at(&clamped, &far) - at(&clamped, &[1.0, 0.8])).abs() < 1e-9);
        // inside the data all three fit
        for t in [&constant, &open, &clamped] {
            assert!((at(t, &[0.5, 0.8]) - truth(&[0.5, 0.8])).abs() < 0.03);
        }
    }
}
