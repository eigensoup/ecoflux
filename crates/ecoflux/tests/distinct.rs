//! Distinct-visitor score: tile bounds against the exact diagonal of `M⁻¹`, the identity
//! `S(v) = φ_v / G_vv − h_v` against hitting probabilities computed directly, and the open-lattice
//! self-visit count against its Fourier integral.

use ecoflux::cpu::DIRS;
use ecoflux::{
    Backend, DistinctOptions, Landscape, SolveOptions, TileSolver, diagonal_bounds, diagonal_bounds_on, distinct,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn landscape(rows: usize, cols: usize, seed: u64) -> Landscape {
    let mut g = Rng(seed);
    let (mut p, mut h) = (Vec::new(), Vec::new());
    for _ in 0..rows * cols {
        let blocked = g.next() < 0.12;
        let hab = g.next() < 0.25;
        p.push(if blocked {
            0.0
        } else if hab {
            1.0
        } else {
            (0.05 + 0.95 * g.next()) as f32
        });
        h.push(if hab && !blocked { 1.0 } else { 0.0 });
    }
    Landscape::new(rows, cols, p, h).unwrap()
}

fn neighbours(rows: usize, cols: usize, u: usize) -> impl Iterator<Item = usize> {
    let (i, j) = ((u / cols) as isize, (u % cols) as isize);
    DIRS.into_iter().filter_map(move |(dr, dc)| {
        let (a, b) = (i + dr, j + dc);
        (a >= 0 && b >= 0 && (a as usize) < rows && (b as usize) < cols).then(|| a as usize * cols + b as usize)
    })
}

/// Solve the dense system `a x = rhs` (columns of `rhs` solved together), by Gauss–Jordan.
fn dense_solve(mut a: Vec<f64>, m: usize, mut rhs: Vec<f64>, k: usize) -> Vec<f64> {
    for c in 0..m {
        let piv = (c..m).max_by(|&x, &y| a[x * m + c].abs().total_cmp(&a[y * m + c].abs())).unwrap();
        for t in 0..m {
            a.swap(c * m + t, piv * m + t);
        }
        for t in 0..k {
            rhs.swap(c * k + t, piv * k + t);
        }
        let d = a[c * m + c];
        for r in 0..m {
            if r != c && a[r * m + c] != 0.0 {
                let f = a[r * m + c] / d;
                for t in c..m {
                    a[r * m + t] -= f * a[c * m + t];
                }
                for t in 0..k {
                    rhs[r * k + t] -= f * rhs[c * k + t];
                }
            }
        }
    }
    for r in 0..m {
        for t in 0..k {
            rhs[r * k + t] /= a[r * m + r];
        }
    }
    rhs
}

/// Active pixels and the dense matrix `M = P − αPAP` on them.
fn dense_m(land: &Landscape, alpha: f64) -> (Vec<usize>, Vec<f64>) {
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let act: Vec<usize> = (0..land.len()).filter(|&u| p[u] > 0.0).collect();
    let mut idx = vec![usize::MAX; land.len()];
    act.iter().enumerate().for_each(|(k, &u)| idx[u] = k);
    let m = act.len();
    let mut a = vec![0.0; m * m];
    for (k, &u) in act.iter().enumerate() {
        a[k * m + k] = p[u];
        for v in neighbours(land.rows, land.cols, u) {
            if p[v] > 0.0 {
                a[k * m + idx[v]] -= alpha * p[u] * p[v];
            }
        }
    }
    (act, a)
}

/// Exact diagonal of `M⁻¹`, on the full raster (zero on blocked pixels).
fn exact_diagonal(land: &Landscape, alpha: f64) -> Vec<f64> {
    let (act, a) = dense_m(land, alpha);
    let m = act.len();
    let mut id = vec![0.0; m * m];
    (0..m).for_each(|k| id[k * m + k] = 1.0);
    let inv = dense_solve(a, m, id, m);
    let mut out = vec![0.0; land.len()];
    act.iter().enumerate().for_each(|(k, &u)| out[u] = inv[k * m + k]);
    out
}

const SOLVERS: [TileSolver; 2] = [TileSolver::NestedDissection, TileSolver::Band];

#[test]
fn whole_raster_tile_is_exact() {
    let land = landscape(15, 19, 3);
    let opts = SolveOptions::with_dispersal(4.0);
    let exact = exact_diagonal(&land, opts.alpha());
    for solver in SOLVERS {
        let dopts = DistinctOptions { core: Some(64), halo: Some(64), solver, ..Default::default() };
        let b = diagonal_bounds(&land, &opts, &dopts).unwrap();
        for (u, &e) in exact.iter().enumerate() {
            assert!((b.lower[u] - e).abs() <= 1e-10 * e.max(1.0), "{solver:?}: lower {} vs {e} at {u}", b.lower[u]);
            assert!((b.upper[u] - e).abs() <= 1e-10 * e.max(1.0), "{solver:?}: upper {} vs {e} at {u}", b.upper[u]);
        }
    }
}

#[test]
fn nested_dissection_is_exact_on_larger_tiles() {
    // Several levels of dissection, blocked pixels on separators, rectangular raster.
    let land = landscape(41, 57, 17);
    let opts = SolveOptions::with_dispersal(8.0);
    let exact = exact_diagonal(&land, opts.alpha());
    let dopts = DistinctOptions { core: Some(64), halo: Some(0), max_halo: Some(0), ..Default::default() };
    let b = diagonal_bounds(&land, &opts, &dopts).unwrap();
    for (u, &e) in exact.iter().enumerate() {
        assert!((b.lower[u] - e).abs() <= 1e-10 * e.max(1.0), "lower {} vs {e} at {u}", b.lower[u]);
    }
}

#[test]
fn small_tiles_sandwich_the_exact_diagonal_and_nest() {
    for solver in SOLVERS {
        for (seed, d) in [(1, 2.5), (5, 6.0), (9, 15.0)] {
            let land = landscape(26, 23, seed);
            let opts = SolveOptions::with_dispersal(d);
            let exact = exact_diagonal(&land, opts.alpha());
            let mut prev: Option<(Vec<f64>, Vec<f64>)> = None;
            for halo in [0, 1, 2, 4, 8] {
                let dopts = DistinctOptions {
                    core: Some(5),
                    halo: Some(halo),
                    max_halo: Some(halo),
                    tolerance: 1e-12,
                    solver,
                    ..Default::default()
                };
                let b = diagonal_bounds(&land, &opts, &dopts).unwrap();
                for u in 0..land.len() {
                    let tol = 1e-12 * exact[u].max(1.0);
                    assert!(
                        b.lower[u] <= exact[u] + tol,
                        "{solver:?} seed {seed} halo {halo}: lower above exact at {u}"
                    );
                    assert!(
                        exact[u] <= b.upper[u] + tol,
                        "{solver:?} seed {seed} halo {halo}: upper below exact at {u}"
                    );
                    if let Some((lo, hi)) = &prev {
                        assert!(lo[u] <= b.lower[u] + tol && b.upper[u] <= hi[u] + tol, "bounds do not nest at {u}");
                    }
                }
                prev = Some((b.lower, b.upper));
            }
        }
    }
}

#[test]
fn solvers_agree() {
    let land = landscape(70, 64, 5);
    let opts = SolveOptions::with_dispersal(10.0);
    let run = |solver| {
        let dopts = DistinctOptions { halo: Some(9), max_halo: Some(9), solver, ..Default::default() };
        diagonal_bounds(&land, &opts, &dopts).unwrap()
    };
    let (a, b) = (run(TileSolver::NestedDissection), run(TileSolver::Band));
    for u in 0..land.len() {
        assert!((a.lower[u] - b.lower[u]).abs() <= 1e-11 * b.lower[u].max(1.0), "lower differs at {u}");
        assert!((a.upper[u] - b.upper[u]).abs() <= 1e-11 * b.upper[u].max(1.0), "upper differs at {u}");
    }
}

#[test]
fn targets_skip_without_changing_values() {
    let land = landscape(50, 47, 8);
    let opts = SolveOptions::with_dispersal(6.0);
    let dopts = DistinctOptions { core: Some(8), halo: Some(6), max_halo: Some(6), ..Default::default() };
    let all = diagonal_bounds(&land, &opts, &dopts).unwrap();
    // Targets only in the top-left quarter.
    let targets: Vec<bool> = (0..land.len()).map(|u| u / 47 < 20 && u % 47 < 20 && land.habitat[u] > 0.0).collect();
    let some = diagonal_bounds_on(&land, &opts, &dopts, &targets).unwrap();
    assert!(some.skipped > 0 && some.tiles < all.tiles);
    for (u, &target) in targets.iter().enumerate() {
        if target {
            assert_eq!((some.lower[u], some.upper[u]), (all.lower[u], all.upper[u]), "value changed at {u}");
        } else {
            assert_eq!((some.lower[u], some.upper[u]), (0.0, 0.0), "untargeted pixel {u} computed");
        }
    }
}

#[test]
fn compute_skips_unvisited_and_non_habitat() {
    // A barrier column cuts the raster; habitat only on the left, so the right has no visits.
    let (rows, cols) = (20, 30);
    let mut p = vec![0.8f32; rows * cols];
    let mut h = vec![0.0f32; rows * cols];
    for i in 0..rows {
        p[i * cols + 15] = 0.0;
        for j in 2..6 {
            h[i * cols + j] = 1.0;
            p[i * cols + j] = 1.0;
        }
    }
    let land = Landscape::new(rows, cols, p, h).unwrap();
    let opts = SolveOptions { rtol: 1e-12, ..SolveOptions::with_dispersal(4.0) };
    let full = distinct(&land, &opts, &DistinctOptions::default(), Backend::Cpu).unwrap();
    assert!(full.bounds.skipped > 0, "the unvisited right half should be skipped");
    for i in 0..rows {
        for j in 16..cols {
            assert_eq!(full.distinct[i * cols + j], 0.0);
        }
    }
    let hab = DistinctOptions { habitat_only: true, ..Default::default() };
    let only = distinct(&land, &opts, &hab, Backend::Cpu).unwrap();
    for u in 0..land.len() {
        if land.habitat[u] > 0.0 {
            assert_eq!(only.distinct[u], full.distinct[u]);
        } else {
            assert_eq!(only.distinct[u], 0.0);
        }
    }
}

#[test]
fn adaptive_halo_meets_tolerance() {
    for solver in SOLVERS {
        let land = landscape(60, 55, 11);
        let opts = SolveOptions::with_dispersal(5.0);
        let dopts = DistinctOptions {
            core: Some(12),
            halo: Some(2),
            max_halo: Some(60),
            tolerance: 1e-4,
            solver,
            ..Default::default()
        };
        let b = diagonal_bounds(&land, &opts, &dopts).unwrap();
        assert!(b.max_relative_gap <= 1e-4, "{solver:?}: gap {}", b.max_relative_gap);
        assert!(b.widened > 0);
    }
}

#[test]
fn identity_matches_hitting_probabilities() {
    // F(·, v) from its own linear system: F(v) = 1, F(u) = Σ_w Q(u, w) F(w), Q(u, w) = α p_w.
    let land = landscape(12, 13, 21);
    let opts = SolveOptions { rtol: 1e-13, ..SolveOptions::with_dispersal(5.0) };
    let alpha = opts.alpha();
    let dopts = DistinctOptions { core: Some(4), halo: Some(40), tolerance: 1e-12, ..Default::default() };
    let res = distinct(&land, &opts, &dopts, Backend::Cpu).unwrap();
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let act: Vec<usize> = (0..land.len()).filter(|&u| p[u] > 0.0).collect();
    for &v in act.iter().step_by(17) {
        let others: Vec<usize> = act.iter().copied().filter(|&u| u != v).collect();
        let mut idx = vec![usize::MAX; land.len()];
        others.iter().enumerate().for_each(|(k, &u)| idx[u] = k);
        let m = others.len();
        let (mut a, mut rhs) = (vec![0.0; m * m], vec![0.0; m]);
        for (k, &u) in others.iter().enumerate() {
            a[k * m + k] = 1.0;
            for w in neighbours(land.rows, land.cols, u) {
                if p[w] <= 0.0 {
                    continue;
                }
                if w == v {
                    rhs[k] += alpha * p[w];
                } else {
                    a[k * m + idx[w]] -= alpha * p[w];
                }
            }
        }
        let f = dense_solve(a, m, rhs, 1);
        let s: f64 = others.iter().enumerate().map(|(k, &u)| land.habitat[u] as f64 * f[k]).sum();
        let got = res.distinct[v] as f64;
        assert!((got - s).abs() <= 1e-5 * s.max(1.0), "pixel {v}: identity {got} vs hitting sum {s}");
        assert!(res.distinct_lower[v] as f64 <= s + 1e-5 && s - 1e-5 <= res.distinct_upper[v] as f64);
        // Distinct visitors never exceed visits.
        assert!(got + land.habitat[v] as f64 <= res.visits[v] as f64 * (1.0 + 1e-6));
    }
}

#[test]
fn open_habitat_self_visits() {
    // N(v, v) = (2π)⁻² ∫ dθ / (1 − (1 − q) λ(θ)); for ℓ = 5 (q = 0.06) this is 1.383069…
    // On an 81 × 81 raster the centre is 40 px from the edge, 16 decay lengths at ℓ = 5.
    let opts = SolveOptions::with_dispersal(5.0);
    let dopts =
        DistinctOptions { core: Some(81), halo: Some(0), tolerance: 1e-9, max_halo: Some(0), ..Default::default() };
    let centre = Landscape::new(81, 81, vec![1.0; 81 * 81], vec![0.0; 81 * 81]).unwrap();
    let b = diagonal_bounds(&centre, &opts, &dopts).unwrap();
    let mid = 40 * 81 + 40;
    let got = b.lower[mid];
    assert!((got - 1.383069).abs() < 1e-4, "self-visits {got}");
    assert!(b.upper[mid] - b.lower[mid] < 1e-6);
}

#[test]
fn monotone_in_permeability() {
    let land = landscape(10, 11, 33);
    let opts = SolveOptions { rtol: 1e-13, ..SolveOptions::with_dispersal(4.0) };
    let dopts = DistinctOptions { core: Some(64), halo: Some(64), ..Default::default() };
    let base = distinct(&land, &opts, &dopts, Backend::Cpu).unwrap();
    let mut g = Rng(99);
    for _ in 0..20 {
        let w = (g.next() * land.len() as f64) as usize;
        let mut l2 = land.clone();
        l2.permeability[w] = (l2.permeability[w] + 0.5).min(1.0);
        let up = distinct(&l2, &opts, &dopts, Backend::Cpu).unwrap();
        for u in 0..land.len() {
            if land.permeability[u] > 0.0 {
                assert!(
                    up.distinct[u] >= base.distinct[u] * (1.0 - 1e-5) - 1e-6,
                    "S decreased at {u} after raising p at {w}"
                );
            }
        }
    }
}
