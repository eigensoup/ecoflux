//! Reference solver: Jacobi-preconditioned conjugate gradients in f64 on the CPU (rayon).
//!
//! The operator is `(A φ)_u = p_u φ_u − α p_u Σ_{v ~ u} p_v φ_v` on pixels with `p_u > 0`, the
//! matrix `P − α P A P = L + K`. It is symmetric positive definite on the active pixels, and the
//! Jacobi preconditioner is `diag(P)⁻¹`.

use rayon::prelude::*;

use crate::model::{Landscape, Solution, SolveOptions};

/// The eight king's-move offsets (row, col).
pub const DIRS: [(isize, isize); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

const CHUNK: usize = 1 << 14;

/// `out = (P − α P A P) x` on active pixels, zero elsewhere.
pub fn apply(rows: usize, cols: usize, p: &[f64], alpha: f64, x: &[f64], out: &mut [f64]) {
    out.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        for (j, o) in row.iter_mut().enumerate() {
            let u = i * cols + j;
            let pu = p[u];
            if pu <= 0.0 {
                *o = 0.0;
                continue;
            }
            let mut s = 0.0;
            for (dr, dc) in DIRS {
                let (a, b) = (i as isize + dr, j as isize + dc);
                if a >= 0 && b >= 0 && (a as usize) < rows && (b as usize) < cols {
                    let v = a as usize * cols + b as usize;
                    s += p[v] * x[v];
                }
            }
            *o = pu * x[u] - alpha * pu * s;
        }
    });
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.par_chunks(CHUNK).zip(b.par_chunks(CHUNK)).map(|(x, y)| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>()).sum()
}

/// Solve on the CPU in f64.
pub fn solve(land: &Landscape, opts: &SolveOptions) -> Solution {
    let (rows, cols, n) = (land.rows, land.cols, land.len());
    let alpha = opts.alpha();
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let b: Vec<f64> = land.habitat.iter().zip(&p).map(|(&h, &pu)| if pu > 0.0 { h as f64 } else { 0.0 }).collect();
    let inv: Vec<f64> = p.iter().map(|&pu| if pu > 0.0 { 1.0 / pu } else { 0.0 }).collect();
    let bnorm = dot(&b, &b).sqrt();
    let mut x = vec![0.0; n];
    let mut r = b.clone();
    let mut z: Vec<f64> = r.par_iter().zip(&inv).map(|(a, b)| a * b).collect();
    let mut d = z.clone();
    let mut ad = vec![0.0; n];
    let mut rz = dot(&r, &z);
    let mut rnorm = bnorm;
    let mut it = 0;
    while it < opts.max_iter && rnorm > opts.rtol * bnorm {
        apply(rows, cols, &p, alpha, &d, &mut ad);
        let a = rz / dot(&d, &ad);
        x.par_iter_mut().zip(&d).for_each(|(x, d)| *x += a * d);
        r.par_iter_mut().zip(&ad).for_each(|(r, q)| *r -= a * q);
        z.par_iter_mut().zip(&r).zip(&inv).for_each(|((z, r), i)| *z = r * i);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        d.par_iter_mut().zip(&z).for_each(|(d, z)| *d = z + beta * *d);
        rz = rz_new;
        rnorm = dot(&r, &r).sqrt();
        it += 1;
    }
    let rel = if bnorm > 0.0 { rnorm / bnorm } else { 0.0 };
    Solution {
        visits: x.iter().zip(&p).map(|(x, p)| (x * p) as f32).collect(),
        iterations: it,
        relative_residual: rel,
        converged: rel <= opts.rtol,
        device: "cpu".into(),
    }
}
