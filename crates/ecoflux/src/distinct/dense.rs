//! Dense kernels for frontal matrices, row-major with explicit leading dimensions: GEMM (from
//! `matrixmultiply`), blocked Cholesky, recursive triangular inverse, and the inverse of a
//! symmetric positive definite matrix. All heavy work goes through GEMM.

/// `C ← α A B + β C` for `A` (m × k) and `B` (k × n), with arbitrary element strides.
///
/// # Safety
/// The pointers and strides must describe valid, non-overlapping-with-`C` matrices of the given
/// shapes (`A` and `B` may alias each other).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm(
    m: usize,
    k: usize,
    n: usize,
    alpha: f64,
    a: *const f64,
    rsa: usize,
    csa: usize,
    b: *const f64,
    rsb: usize,
    csb: usize,
    beta: f64,
    c: *mut f64,
    rsc: usize,
    csc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for i in 0..m {
            for j in 0..n {
                // SAFETY: (i, j) is inside C by the caller's contract.
                unsafe {
                    let p = c.add(i * rsc + j * csc);
                    *p *= beta;
                }
            }
        }
        return;
    }
    // SAFETY: forwarded from the caller's contract.
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            alpha,
            a,
            rsa as isize,
            csa as isize,
            b,
            rsb as isize,
            csb as isize,
            beta,
            c,
            rsc as isize,
            csc as isize,
        )
    }
}

const NB: usize = 64;

/// Lower Cholesky factor in place (right-looking, blocked). Reads and writes only the lower
/// triangle except for the trailing GEMM, which also overwrites the strict upper triangle.
/// Returns false if the matrix is not positive definite.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    let lda = n;
    let mut k = 0;
    while k < n {
        let kb = NB.min(n - k);
        // Diagonal block.
        for j in k..k + kb {
            let mut d = a[j * lda + j];
            for t in k..j {
                d -= a[j * lda + t] * a[j * lda + t];
            }
            if d.is_nan() || d <= 0.0 {
                return false;
            }
            let d = d.sqrt();
            a[j * lda + j] = d;
            for i in j + 1..k + kb {
                let mut s = a[i * lda + j];
                for t in k..j {
                    s -= a[i * lda + t] * a[j * lda + t];
                }
                a[i * lda + j] = s / d;
            }
        }
        // Panel below: A21 ← A21 L11⁻ᵀ, row by row.
        for i in k + kb..n {
            for j in k..k + kb {
                let mut s = a[i * lda + j];
                for t in k..j {
                    s -= a[i * lda + t] * a[j * lda + t];
                }
                a[i * lda + j] = s / a[j * lda + j];
            }
        }
        // Trailing update A22 ← A22 − A21 A21ᵀ.
        let r = n - k - kb;
        if r > 0 {
            let base = a.as_mut_ptr();
            // SAFETY: A21 (rows k+kb.., cols k..k+kb) and A22 (rows and cols k+kb..) are disjoint
            // regions of `a`.
            unsafe {
                let a21 = base.add((k + kb) * lda + k) as *const f64;
                gemm(r, kb, r, -1.0, a21, lda, 1, a21, 1, lda, 1.0, base.add((k + kb) * lda + k + kb), lda, 1);
            }
        }
        k += kb;
    }
    true
}

/// Inverse of a lower triangular matrix with zero strict upper triangle, in place (the result
/// also has zero strict upper triangle).
fn tri_inv(a: &mut [f64], off: usize, n: usize, lda: usize, scratch: &mut Vec<f64>) {
    if n <= NB {
        // X_jj = 1/L_jj, X_ij = −(Σ_{t=j}^{i−1} L_it X_tj) / L_ii.
        scratch.clear();
        scratch.resize(n * n, 0.0);
        for j in 0..n {
            scratch[j * n + j] = 1.0 / a[off + j * lda + j];
            for i in j + 1..n {
                let mut s = 0.0;
                for t in j..i {
                    s += a[off + i * lda + t] * scratch[t * n + j];
                }
                scratch[i * n + j] = -s / a[off + i * lda + i];
            }
        }
        for i in 0..n {
            a[off + i * lda..off + i * lda + n].copy_from_slice(&scratch[i * n..i * n + n]);
        }
        return;
    }
    let n1 = n / 2;
    let n2 = n - n1;
    tri_inv(a, off, n1, lda, scratch);
    tri_inv(a, off + n1 * lda + n1, n2, lda, scratch);
    // X21 = −X22 L21 X11.
    let mut t = vec![0.0; n2 * n1];
    let base = a.as_mut_ptr();
    // SAFETY: L21, X11 and X22 are disjoint blocks of `a`; `t` is separate.
    unsafe {
        let l21 = base.add(off + n1 * lda);
        gemm(n2, n1, n1, 1.0, l21, lda, 1, base.add(off), lda, 1, 0.0, t.as_mut_ptr(), n1, 1);
        gemm(n2, n2, n1, -1.0, base.add(off + n1 * lda + n1), lda, 1, t.as_ptr(), n1, 1, 0.0, l21, lda, 1);
    }
}

/// Inverse of the symmetric positive definite `n × n` matrix `a` (overwritten), as a full matrix.
/// Returns `None` if `a` is not positive definite.
pub(super) fn spd_inverse(a: &mut [f64], n: usize) -> Option<Vec<f64>> {
    if !cholesky(a, n) {
        return None;
    }
    for i in 0..n {
        a[i * n + i + 1..i * n + n].fill(0.0);
    }
    tri_inv(a, 0, n, n, &mut Vec::new());
    // A⁻¹ = L⁻ᵀ L⁻¹.
    let mut out = vec![0.0; n * n];
    // SAFETY: `a` is n × n and `out` is a separate n × n buffer.
    unsafe { gemm(n, n, n, 1.0, a.as_ptr(), 1, n, a.as_ptr(), n, 1, 0.0, out.as_mut_ptr(), n, 1) };
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spd_inverse_is_an_inverse() {
        for n in [1, 5, 64, 65, 150, 301] {
            // A = I·n + B Bᵀ / n with a deterministic B.
            let b: Vec<f64> = (0..n * n).map(|i| ((i * 7919 % 101) as f64 / 101.0) - 0.5).collect();
            let mut a = vec![0.0; n * n];
            unsafe { gemm(n, n, n, 1.0 / n as f64, b.as_ptr(), n, 1, b.as_ptr(), 1, n, 0.0, a.as_mut_ptr(), n, 1) };
            (0..n).for_each(|i| a[i * n + i] += 1.0);
            let orig = a.clone();
            let inv = spd_inverse(&mut a, n).unwrap();
            let mut prod = vec![0.0; n * n];
            unsafe { gemm(n, n, n, 1.0, orig.as_ptr(), n, 1, inv.as_ptr(), n, 1, 0.0, prod.as_mut_ptr(), n, 1) };
            let err =
                (0..n * n).map(|i| (prod[i] - if i % (n + 1) == 0 { 1.0 } else { 0.0 }).abs()).fold(0.0, f64::max);
            assert!(err < 1e-12, "n {n}: max |A A⁻¹ − I| = {err}");
        }
    }
}
