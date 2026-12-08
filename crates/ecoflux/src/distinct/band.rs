//! Band `LDLᵀ` and the Takahashi recursion: `O(w⁴)` per `w × w` tile. Kept as a reference for
//! the nested-dissection solver.

use super::{Rect, TileMatrix};

/// Diagonal of the inverse of the Dirichlet (or, with `neumann`, Neumann) tile matrix on `core`,
/// row-major within the core; zero on blocked pixels.
pub(super) fn tile_diagonal(m: &TileMatrix, core: Rect, neumann: bool) -> Vec<f64> {
    let (n, w) = (m.len(), m.w);
    // Band storage: row i holds columns i−b ..= i at positions 0 ..= b (position = col − i + b).
    let b = w + 1;
    let s = b + 1;
    let mut a = vec![0.0f64; n * s];
    for i in 0..n {
        a[i * s + b] = m.diag(i, neumann);
        for (j, v) in m.neighbours(i) {
            if j < i {
                a[i * s + (j + b - i)] = v;
            }
        }
    }

    // LDLᵀ in place: a[i][pos(j)] ← L_ij for j < i, d[i] ← D_i.
    let mut d = vec![0.0f64; n];
    let mut t_row = vec![0.0f64; s]; // t_k = L_ik D_k for k in the band of row i
    for i in 0..n {
        let k0 = i.saturating_sub(b);
        for j in k0..i {
            // L_ij = (A_ij − Σ_{k<j} L_ik D_k L_jk) / D_j, over k ≥ i − b.
            let mut acc = a[i * s + (j + b - i)];
            let ri = &t_row[(k0 + b - i)..(j + b - i)];
            let rj = &a[j * s + (k0 + b - j)..j * s + b];
            acc -= ri.iter().zip(rj).map(|(x, y)| x * y).sum::<f64>();
            let lij = acc / d[j];
            a[i * s + (j + b - i)] = lij;
            t_row[j + b - i] = lij * d[j];
        }
        let mut di = a[i * s + b];
        for j in k0..i {
            di -= t_row[j + b - i] * a[i * s + (j + b - i)];
        }
        d[i] = di;
        debug_assert!(di > 0.0, "tile matrix not positive definite");
    }

    // Takahashi: rows from the bottom up to the first core row; Z overwrites L in the band.
    let first = m.local(core.r0, m.tile.c0);
    let mut x = vec![0.0f64; s]; // x[k − i] = L_ki for k in (i, i + b]
    let mut y = vec![0.0f64; s]; // y[k − i] = Σ_m Z_km x_m
    for i in (first..n).rev() {
        let top = (i + b).min(n - 1);
        for k in i + 1..=top {
            x[k - i] = a[k * s + (i + b - k)];
            y[k - i] = 0.0;
        }
        // Symmetric band mat-vec on the window: row r holds Z_rc for c in [r − b, r].
        for r in i + 1..=top {
            let row = &a[r * s + (i + 1 + b - r)..r * s + b];
            let xr = x[r - i];
            let mut acc = a[r * s + b] * xr;
            for (idx, (z, xv)) in row.iter().zip(&x[1..(r - i)]).enumerate() {
                acc += z * xv;
                y[1 + idx] += z * xr;
            }
            y[r - i] += acc;
        }
        let mut zii = 1.0 / d[i];
        for k in 1..=top - i {
            zii += x[k] * y[k];
            // Z_ik = −y_k, stored at row i + k, column i (where L_{i+k, i} was).
            a[(i + k) * s + (b - k)] = -y[k];
        }
        a[i * s + b] = zii;
    }
    let diag: Vec<f64> = (0..n).map(|i| a[i * s + b]).collect();
    m.core_values(&diag, core)
}
