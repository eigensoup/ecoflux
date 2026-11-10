//! Correctness of the solvers: against a dense direct solve, the Neumann (walk) series, and
//! CPU vs Metal.

use ecoflux::cpu::DIRS;
use ecoflux::{Backend, Landscape, SolveOptions, solve};

/// Small deterministic pseudo-random generator (SplitMix64), so tests need no dependency.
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

/// A landscape with ~15% impassable pixels, permeability in (0, 1], and sparse habitat.
fn landscape(rows: usize, cols: usize, seed: u64) -> Landscape {
    let mut g = Rng(seed);
    let mut p = Vec::with_capacity(rows * cols);
    let mut h = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        let blocked = g.next() < 0.15;
        let hab = g.next() < 0.1;
        p.push(if blocked {
            0.0
        } else if hab {
            1.0
        } else {
            (0.05 + 0.95 * g.next()) as f32
        });
        h.push(if hab { 1.0 } else { 0.0 });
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

/// Dense Gaussian elimination of (P − αPAP) φ = h on active pixels; returns ψ = Pφ.
fn dense(land: &Landscape, alpha: f64) -> Vec<f64> {
    let n = land.len();
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let act: Vec<usize> = (0..n).filter(|&u| p[u] > 0.0).collect();
    let mut idx = vec![usize::MAX; n];
    for (k, &u) in act.iter().enumerate() {
        idx[u] = k;
    }
    let m = act.len();
    let mut a = vec![0.0; m * (m + 1)];
    for (k, &u) in act.iter().enumerate() {
        a[k * (m + 1) + k] = p[u];
        for v in neighbours(land.rows, land.cols, u) {
            if p[v] > 0.0 {
                a[k * (m + 1) + idx[v]] -= alpha * p[u] * p[v];
            }
        }
        a[k * (m + 1) + m] = land.habitat[u] as f64;
    }
    for c in 0..m {
        let piv = (c..m).max_by(|&x, &y| a[x * (m + 1) + c].abs().total_cmp(&a[y * (m + 1) + c].abs())).unwrap();
        for k in 0..=m {
            a.swap(c * (m + 1) + k, piv * (m + 1) + k);
        }
        for r in 0..m {
            if r != c {
                let f = a[r * (m + 1) + c] / a[c * (m + 1) + c];
                for k in c..=m {
                    a[r * (m + 1) + k] -= f * a[c * (m + 1) + k];
                }
            }
        }
    }
    let mut psi = vec![0.0; n];
    for (k, &u) in act.iter().enumerate() {
        psi[u] = p[u] * a[k * (m + 1) + m] / a[k * (m + 1) + k];
    }
    psi
}

fn max_rel(a: &[f32], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max) / scale
}

#[test]
fn cpu_matches_dense_solve() {
    for (seed, d) in [(1, 1.5), (2, 3.0), (3, 12.0)] {
        let land = landscape(17, 13, seed);
        let opts = SolveOptions { rtol: 1e-12, ..SolveOptions::with_dispersal(d) };
        let sol = solve(&land, &opts, Backend::Cpu).unwrap();
        assert!(sol.converged);
        let err = max_rel(&sol.visits, &dense(&land, opts.alpha()));
        assert!(err < 1e-6, "seed {seed}, d {d}: max relative error {err}");
    }
}

#[test]
fn cpu_matches_walk_series() {
    // ψ = Σ_t (αPA)^t h: expected visits of killed walkers.
    let land = landscape(9, 11, 7);
    let opts = SolveOptions { rtol: 1e-12, ..SolveOptions::with_dispersal(2.0) };
    let alpha = opts.alpha();
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let mut term: Vec<f64> =
        land.habitat.iter().zip(&p).map(|(&h, &pu)| if pu > 0.0 { h as f64 } else { 0.0 }).collect();
    let mut psi = term.clone();
    for _ in 0..400 {
        let mut next = vec![0.0; land.len()];
        for u in 0..land.len() {
            if p[u] > 0.0 {
                next[u] = alpha * p[u] * neighbours(land.rows, land.cols, u).map(|v| term[v]).sum::<f64>();
            }
        }
        term = next;
        psi.iter_mut().zip(&term).for_each(|(s, t)| *s += t);
    }
    let sol = solve(&land, &opts, Backend::Cpu).unwrap();
    let err = max_rel(&sol.visits, &psi);
    assert!(err < 1e-6, "max relative error {err} (visits are f32)");
}

#[test]
fn degenerate_inputs() {
    let opts = SolveOptions::with_dispersal(4.0);
    for backend in backends() {
        // No habitat: zero visits.
        let land = Landscape::new(5, 6, vec![0.5; 30], vec![0.0; 30]).unwrap();
        let sol = solve(&land, &opts, backend).unwrap();
        assert!(sol.visits.iter().all(|&v| v == 0.0) && sol.converged);
        // All blocked.
        let land = Landscape::new(4, 4, vec![0.0; 16], vec![1.0; 16]).unwrap();
        assert!(solve(&land, &opts, backend).unwrap().visits.iter().all(|&v| v == 0.0));
        // One row, one column, one pixel.
        for (r, c) in [(1, 50), (50, 1), (1, 1)] {
            let land = Landscape::new(r, c, vec![1.0; r * c], vec![1.0; r * c]).unwrap();
            let cpu = solve(&land, &opts, Backend::Cpu).unwrap();
            let got = solve(&land, &opts, backend).unwrap();
            let cpu64: Vec<f64> = cpu.visits.iter().map(|&v| v as f64).collect();
            assert!(max_rel(&got.visits, &cpu64) < 1e-4, "{r}x{c} on {backend:?}");
        }
    }
}

#[test]
fn rejects_bad_input() {
    assert!(Landscape::new(2, 2, vec![1.5; 4], vec![0.0; 4]).is_err());
    assert!(Landscape::new(2, 2, vec![1.0; 4], vec![-1.0; 4]).is_err());
    assert!(Landscape::new(2, 2, vec![1.0; 3], vec![0.0; 4]).is_err());
    let land = landscape(4, 4, 1);
    assert!(solve(&land, &SolveOptions::with_dispersal(1.0), Backend::Cpu).is_err());
}

fn backends() -> Vec<Backend> {
    let mut v = vec![Backend::Cpu];
    if ecoflux::metal_device().is_some() {
        v.push(Backend::Metal);
    } else {
        eprintln!("no Metal device: skipping GPU checks");
    }
    v
}

#[test]
fn metal_matches_cpu() {
    if ecoflux::metal_device().is_none() {
        eprintln!("no Metal device: skipped");
        return;
    }
    for (rows, cols, seed, d) in [(257, 300, 11, 2.625), (64, 1031, 12, 5.5), (513, 129, 13, 40.0)] {
        let land = landscape(rows, cols, seed);
        let opts = SolveOptions { rtol: 1e-6, ..SolveOptions::with_dispersal(d) };
        let cpu = solve(&land, &SolveOptions { rtol: 1e-10, ..opts.clone() }, Backend::Cpu).unwrap();
        let gpu = solve(&land, &opts, Backend::Metal).unwrap();
        assert!(gpu.converged, "{rows}x{cols} d {d}: not converged ({} it)", gpu.iterations);
        let cpu64: Vec<f64> = cpu.visits.iter().map(|&v| v as f64).collect();
        let err = max_rel(&gpu.visits, &cpu64);
        eprintln!(
            "{rows}x{cols} d {d}: Metal {} it vs CPU {} it, max rel err {err:.2e}",
            gpu.iterations, cpu.iterations
        );
        assert!(err < 1e-4, "{rows}x{cols} d {d}: max relative error {err}");
    }
}
