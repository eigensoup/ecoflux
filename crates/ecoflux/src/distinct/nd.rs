//! Nested dissection on one tile: the exact diagonal of the inverse of a tile matrix in `O(w³)`.
//!
//! The tile is split recursively by a full row or column of pixels, which separates the two
//! halves for the king's-move stencil. Each tree node owns its separator (or, at a leaf, all its
//! pixels) and has a *boundary*: the ring of pixels around its rectangle, which belong to ancestor
//! separators.
//!
//! **Factorisation** (bottom-up, multifrontal). A node assembles the frontal matrix on
//! `I = vars ∪ bnd` from the original entries of its own rows and the update matrices of its
//! children, then eliminates `vars`. With the frontal matrix `[A Bᵀ; B C]` it stores `A⁻¹` and
//! `Y = B A⁻¹`, and passes the Schur complement `C − Y Bᵀ` up to its parent.
//!
//! **Selected inversion** (top-down). Given `Z_bb`, the inverse of the whole matrix restricted to
//! its boundary,
//!
//! ```text
//! Z_xb = −Yᵀ Z_bb,        Z_xx = A⁻¹ + Yᵀ Z_bb Y,
//! ```
//!
//! and each child's `Z_bb` is a submatrix of the parent's `Z` on `I`. Subtrees that contain no
//! target pixel of the core are skipped.

use super::dense::{gemm, spd_inverse};
use super::{Prefix, Rect, TileMatrix};

/// Rectangles with at most this many pixels are leaves.
const LEAF: usize = 64;

struct Node {
    /// Subtree rectangle, tile-local.
    rect: Rect,
    vars: Vec<u32>,
    bnd: Vec<u32>,
    children: [Option<usize>; 2],
}

/// Build the dissection tree in postorder (children before parents; the root is last).
fn build(nodes: &mut Vec<Node>, r: Rect, h: usize, w: usize) -> usize {
    let (rh, rw) = (r.r1 - r.r0, r.c1 - r.c0);
    let mut children = [None, None];
    let mut vars = Vec::new();
    if rh * rw <= LEAF {
        for i in r.r0..r.r1 {
            vars.extend((r.c0..r.c1).map(|j| (i * w + j) as u32));
        }
    } else if rh >= rw {
        let s = r.r0 + rh / 2;
        let (a, b) = (Rect { r1: s, ..r }, Rect { r0: s + 1, ..r });
        children[0] = (!a.is_empty()).then(|| build(nodes, a, h, w));
        children[1] = (!b.is_empty()).then(|| build(nodes, b, h, w));
        vars.extend((r.c0..r.c1).map(|j| (s * w + j) as u32));
    } else {
        let s = r.c0 + rw / 2;
        let (a, b) = (Rect { c1: s, ..r }, Rect { c0: s + 1, ..r });
        children[0] = (!a.is_empty()).then(|| build(nodes, a, h, w));
        children[1] = (!b.is_empty()).then(|| build(nodes, b, h, w));
        vars.extend((r.r0..r.r1).map(|i| (i * w + s) as u32));
    }
    // The ring around r inside the tile.
    let mut bnd = Vec::new();
    for i in r.r0.saturating_sub(1)..(r.r1 + 1).min(h) {
        for j in r.c0.saturating_sub(1)..(r.c1 + 1).min(w) {
            if !((r.r0..r.r1).contains(&i) && (r.c0..r.c1).contains(&j)) {
                bnd.push((i * w + j) as u32);
            }
        }
    }
    nodes.push(Node { rect: r, vars, bnd, children });
    nodes.len() - 1
}

/// Stored factor of one node: `A⁻¹` (nx × nx) and `Y = B A⁻¹` (nb × nx).
struct Front {
    ainv: Vec<f64>,
    y: Vec<f64>,
}

const NONE: u32 = u32::MAX;

fn factor(m: &TileMatrix, nodes: &[Node], neumann: bool, pos: &mut [u32]) -> Vec<Front> {
    let mut upd: Vec<Option<Vec<f64>>> = (0..nodes.len()).map(|_| None).collect();
    let mut fronts = Vec::with_capacity(nodes.len());
    for (k, node) in nodes.iter().enumerate() {
        let (nx, nb) = (node.vars.len(), node.bnd.len());
        let ni = nx + nb;
        for (t, &v) in node.vars.iter().chain(&node.bnd).enumerate() {
            pos[v as usize] = t as u32;
        }
        // Assemble the original entries of the rows in `vars`.
        let mut f = vec![0.0; ni * ni];
        for (t, &v) in node.vars.iter().enumerate() {
            f[t * ni + t] = m.diag(v as usize, neumann);
            for (u, val) in m.neighbours(v as usize) {
                let pu = pos[u];
                if pu == NONE {
                    continue; // a descendant: assembled there
                }
                let pu = pu as usize;
                f[t * ni + pu] = val;
                if pu >= nx {
                    f[pu * ni + t] = val;
                }
            }
        }
        // Extend-add the children's update matrices.
        for &c in node.children.iter().flatten() {
            let u = upd[c].take().expect("child factored before parent");
            let cb = &nodes[c].bnd;
            let nc = cb.len();
            let idx: Vec<usize> = cb.iter().map(|&v| pos[v as usize] as usize).collect();
            debug_assert!(idx.iter().all(|&p| p < ni), "child boundary outside parent front");
            for a in 0..nc {
                let row = idx[a] * ni;
                for b in 0..nc {
                    f[row + idx[b]] += u[a * nc + b];
                }
            }
        }
        // Eliminate vars.
        let mut a11 = vec![0.0; nx * nx];
        for i in 0..nx {
            a11[i * nx..i * nx + nx].copy_from_slice(&f[i * ni..i * ni + nx]);
        }
        let ainv = spd_inverse(&mut a11, nx).expect("tile matrix is positive definite");
        let mut y = vec![0.0; nb * nx];
        let mut u = vec![0.0; nb * nb];
        for i in 0..nb {
            u[i * nb..i * nb + nb].copy_from_slice(&f[(nx + i) * ni + nx..(nx + i) * ni + ni]);
        }
        // SAFETY: B = f[nx.., ..nx] (stride ni), A⁻¹, Y and U are valid, separate buffers.
        unsafe {
            let b = f.as_ptr().add(nx * ni);
            gemm(nb, nx, nx, 1.0, b, ni, 1, ainv.as_ptr(), nx, 1, 0.0, y.as_mut_ptr(), nx, 1);
            gemm(nb, nx, nb, -1.0, y.as_ptr(), nx, 1, b, 1, ni, 1.0, u.as_mut_ptr(), nb, 1);
        }
        upd[k] = Some(u);
        for &v in node.vars.iter().chain(&node.bnd) {
            pos[v as usize] = NONE;
        }
        fronts.push(Front { ainv, y });
    }
    fronts
}

/// Diagonal of the inverse on every node whose subtree meets a wanted pixel (tile-sized,
/// zero elsewhere).
fn selected_diagonal(
    nodes: &[Node],
    fronts: &[Front],
    n: usize,
    wanted: &dyn Fn(Rect) -> bool,
    pos: &mut [u32],
) -> Vec<f64> {
    let mut out = vec![0.0; n];
    let mut zbb: Vec<Option<Vec<f64>>> = (0..nodes.len()).map(|_| None).collect();
    zbb[nodes.len() - 1] = Some(Vec::new());
    for k in (0..nodes.len()).rev() {
        let Some(z) = zbb[k].take() else { continue };
        let (node, fr) = (&nodes[k], &fronts[k]);
        let (nx, nb) = (node.vars.len(), node.bnd.len());
        // T = Yᵀ Z_bb (nx × nb), so that Z_xb = −T and Z_xx = A⁻¹ + T Y.
        let mut t = vec![0.0; nx * nb];
        // SAFETY: Y is nb × nx (read transposed), Z is nb × nb, T is nx × nb.
        unsafe { gemm(nx, nb, nb, 1.0, fr.y.as_ptr(), 1, nx, z.as_ptr(), nb, 1, 0.0, t.as_mut_ptr(), nb, 1) };
        for i in 0..nx {
            let mut d = fr.ainv[i * nx + i];
            for q in 0..nb {
                d += t[i * nb + q] * fr.y[q * nx + i];
            }
            out[node.vars[i] as usize] = d;
        }
        let kids: Vec<usize> = node.children.iter().flatten().copied().filter(|&c| wanted(nodes[c].rect)).collect();
        if kids.is_empty() {
            continue;
        }
        let mut zxx = fr.ainv.clone();
        // SAFETY: T is nx × nb, Y is nb × nx, Z_xx is nx × nx.
        unsafe { gemm(nx, nb, nx, 1.0, t.as_ptr(), nb, 1, fr.y.as_ptr(), nx, 1, 1.0, zxx.as_mut_ptr(), nx, 1) };
        for (q, &v) in node.vars.iter().chain(&node.bnd).enumerate() {
            pos[v as usize] = q as u32;
        }
        let zi = |p: usize, q: usize| -> f64 {
            match (p < nx, q < nx) {
                (true, true) => zxx[p * nx + q],
                (true, false) => -t[p * nb + q - nx],
                (false, true) => -t[q * nb + p - nx],
                (false, false) => z[(p - nx) * nb + q - nx],
            }
        };
        for c in kids {
            let idx: Vec<usize> = nodes[c].bnd.iter().map(|&v| pos[v as usize] as usize).collect();
            let nc = idx.len();
            let mut zc = vec![0.0; nc * nc];
            for a in 0..nc {
                for b in 0..nc {
                    zc[a * nc + b] = zi(idx[a], idx[b]);
                }
            }
            zbb[c] = Some(zc);
        }
        for &v in node.vars.iter().chain(&node.bnd) {
            pos[v as usize] = NONE;
        }
    }
    out
}

/// Dirichlet (lower) and Neumann (upper) diagonals of the inverse on `core`, row-major within the
/// core. Only subtrees containing a target pixel of the core (per `targets`) are inverted; other
/// core pixels may be zero.
pub(super) fn tile_bounds(m: &TileMatrix, core: Rect, targets: &Prefix) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::new();
    build(&mut nodes, Rect { r0: 0, r1: m.h, c0: 0, c1: m.w }, m.h, m.w);
    let (dr, dc) = (m.tile.r0, m.tile.c0);
    let wanted = |r: Rect| targets.any(r.shift(dr, dc).intersect(core));
    let mut pos = vec![NONE; m.len()];
    let mut halves = [false, true].map(|neumann| {
        let fronts = factor(m, &nodes, neumann, &mut pos);
        m.core_values(&selected_diagonal(&nodes, &fronts, m.len(), &wanted, &mut pos), core)
    });
    let hi = std::mem::take(&mut halves[1]);
    let lo = std::mem::take(&mut halves[0]);
    (lo, hi)
}
