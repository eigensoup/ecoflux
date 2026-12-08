//! Distinct-visitor score with certified bounds.
//!
//! For a source `h`, the distinct-visitor score of pixel `v` is `S(v) = Σ_{u≠v} h_u F(u, v)`,
//! where `F(u, v)` is the probability that a walker released at `u` ever visits `v`. With
//! `M = P − αPAP` and `G = M⁻¹` (see the crate docs),
//!
//! ```text
//! F(u, v) = G_uv / G_vv,        S(v) = φ_v / G_vv − h_v,        φ = G h,
//! ```
//!
//! and `N(v, v) = p_v G_vv` is the expected number of visits to `v` of a walker released there
//! (*self-visits*). `φ` is one ordinary solve. `G_vv` is the effective resistance from `v` to
//! ground, which depends mainly on the network near `v`. We bound it on overlapping tiles:
//!
//! * **Dirichlet** (pixels outside the tile shorted to ground) gives a lower bound;
//! * **Neumann** (edges leaving the tile cut, ground conductances kept) gives an upper bound.
//!
//! Both follow from Rayleigh monotonicity, and both tighten as the halo grows. The bounds on
//! `G_vv` carry over to certified bounds on `S(v)`. Proofs: `ecoflux-notes/distinct.tex`.
//!
//! Each tile's diagonal of the inverse is computed exactly, by default with nested dissection
//! (multifrontal factorisation and selected inversion, `O(w³)` for a `w × w` tile), or with a band
//! `LDLᵀ` factorisation and the Takahashi recursion (`O(w⁴)`).
//!
//! Only *target* pixels are computed. [`Distinct::compute`] skips pixels with no visits (where
//! `S = 0` exactly) and, with [`DistinctOptions::habitat_only`], pixels outside habitat.

mod band;
mod dense;
mod nd;

use rayon::prelude::*;

use crate::cpu::DIRS;
use crate::model::{Landscape, Solution, SolveOptions};
use crate::{Backend, Error, Result};

/// Exact solver for the diagonal of the inverse of one tile matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TileSolver {
    /// Nested dissection: multifrontal Cholesky and selected inversion, `O(w³)` per tile.
    #[default]
    NestedDissection,
    /// Band `LDLᵀ` and the Takahashi recursion, `O(w⁴)` per tile.
    Band,
}

/// Options for the tiled bounds on `G_vv`.
#[derive(Clone, Debug)]
pub struct DistinctOptions {
    /// Side of the square tile cores, in pixels. `None`: twice the initial halo, within [16, 256].
    pub core: Option<usize>,
    /// Initial halo width in pixels. `None`: chosen from `tolerance` (see [`default_halo`]).
    pub halo: Option<usize>,
    /// Target relative gap `(upper − lower) / lower` on `G_vv`. Tiles above it are recomputed
    /// with a halo 1.5 times wider, up to `max_halo`.
    pub tolerance: f64,
    /// Largest halo tried. `None`: four times the initial halo.
    pub max_halo: Option<usize>,
    /// Compute only habitat pixels (`h > 0`); other pixels get zero.
    pub habitat_only: bool,
    pub solver: TileSolver,
}

impl Default for DistinctOptions {
    fn default() -> Self {
        Self {
            core: None,
            halo: None,
            tolerance: 1e-2,
            max_halo: None,
            habitat_only: false,
            solver: TileSolver::default(),
        }
    }
}

/// Initial halo for dispersal distance `ℓ` and target relative gap `tol`.
///
/// Measured gaps fall as about `0.8 e^{−4.6 H/ℓ}` in the worst case, so `H = ℓ ln(0.8/tol)/4.6`,
/// kept within `[ℓ/4, 4ℓ]`. Tiles that miss the target are widened, so this only sets the cost.
pub fn default_halo(dispersal: f64, tol: f64) -> usize {
    let factor = ((0.8 / tol).ln() / 4.6).clamp(0.25, 4.0);
    (dispersal * factor).ceil().max(1.0) as usize
}

impl DistinctOptions {
    fn resolve(&self, dispersal: f64) -> (usize, usize, usize) {
        let halo = self.halo.unwrap_or_else(|| default_halo(dispersal, self.tolerance));
        let core = self.core.unwrap_or((2 * halo).clamp(16, 256)).max(1);
        let max_halo = self.max_halo.unwrap_or(4 * halo).max(halo);
        (core, halo, max_halo)
    }
}

/// Certified bounds on the diagonal of `G = M⁻¹`, row-major; zero on blocked and skipped pixels.
#[derive(Clone, Debug)]
pub struct DiagonalBounds {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// Largest `(upper − lower) / lower` over computed pixels.
    pub max_relative_gap: f64,
    /// Number of tiles computed, tiles skipped (no target pixel), and tiles recomputed with a
    /// wider halo.
    pub tiles: usize,
    pub skipped: usize,
    pub widened: usize,
}

/// Distinct-visitor score and its ingredients.
#[derive(Clone, Debug)]
pub struct Distinct {
    /// Expected visits `ψ = P φ` (the ordinary ecoflux score).
    pub visits: Vec<f32>,
    /// Self-visits `N(v, v) = p_v G_vv`, from the midpoint of the bounds on `G_vv`; zero where
    /// not computed.
    pub self_visits: Vec<f32>,
    /// `S(v) = φ_v / G_vv − h_v`, from the midpoint of the bounds on `G_vv`.
    pub distinct: Vec<f32>,
    /// Certified lower and upper bounds on `S(v)`, up to the error of the solve for `φ`.
    pub distinct_lower: Vec<f32>,
    pub distinct_upper: Vec<f32>,
    pub bounds: DiagonalBounds,
    /// Iterations and relative residual of the solve for `φ`.
    pub iterations: usize,
    pub relative_residual: f64,
    pub converged: bool,
    pub device: String,
}

/// Distinct-visitor score of `land`: one solve for `φ` on `backend`, tiled bounds on the CPU.
pub fn distinct(land: &Landscape, opts: &SolveOptions, dopts: &DistinctOptions, backend: Backend) -> Result<Distinct> {
    let sol = crate::solve(land, opts, backend)?;
    Distinct::compute(land, opts, dopts, sol)
}

impl Distinct {
    /// Bounds and scores from an ordinary solve `sol` of `land` with `opts`. Computes only pixels
    /// with positive visits (elsewhere `S = 0`), and only habitat with `dopts.habitat_only`.
    pub fn compute(land: &Landscape, opts: &SolveOptions, dopts: &DistinctOptions, sol: Solution) -> Result<Self> {
        let targets: Vec<bool> = sol
            .visits
            .iter()
            .zip(&land.habitat)
            .map(|(&psi, &h)| psi > 0.0 && (!dopts.habitat_only || h > 0.0))
            .collect();
        let bounds = diagonal_bounds_on(land, opts, dopts, &targets)?;
        Ok(Self::from_solution(land, sol, bounds))
    }

    /// Combine an ordinary solve of `land` with bounds on `G_vv` for the same landscape and options.
    pub fn from_solution(land: &Landscape, sol: Solution, bounds: DiagonalBounds) -> Self {
        let n = land.len();
        let (mut self_visits, mut s_mid, mut s_lo, mut s_hi) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for u in 0..n {
            let p = land.permeability[u] as f64;
            let (lo, hi) = (bounds.lower[u], bounds.upper[u]);
            if p <= 0.0 || lo <= 0.0 {
                continue;
            }
            let mid = 0.5 * (lo + hi);
            let phi = sol.visits[u] as f64 / p;
            let h = land.habitat[u] as f64;
            self_visits[u] = (p * mid) as f32;
            s_mid[u] = (phi / mid - h).max(0.0) as f32;
            s_lo[u] = (phi / hi - h).max(0.0) as f32;
            s_hi[u] = (phi / lo - h).max(0.0) as f32;
        }
        Distinct {
            visits: sol.visits,
            self_visits,
            distinct: s_mid,
            distinct_lower: s_lo,
            distinct_upper: s_hi,
            bounds,
            iterations: sol.iterations,
            relative_residual: sol.relative_residual,
            converged: sol.converged,
            device: sol.device,
        }
    }
}

/// Certified lower and upper bounds on `G_vv` for every passable pixel.
pub fn diagonal_bounds(land: &Landscape, opts: &SolveOptions, dopts: &DistinctOptions) -> Result<DiagonalBounds> {
    diagonal_bounds_on(land, opts, dopts, &vec![true; land.len()])
}

/// Certified lower and upper bounds on `G_vv` for the passable pixels where `targets` is true;
/// zero elsewhere.
pub fn diagonal_bounds_on(
    land: &Landscape,
    opts: &SolveOptions,
    dopts: &DistinctOptions,
    targets: &[bool],
) -> Result<DiagonalBounds> {
    land.validate()?;
    opts.validate()?;
    if dopts.tolerance.is_nan() || dopts.tolerance <= 0.0 {
        return Err(Error::Invalid("tolerance must be positive".into()));
    }
    if targets.len() != land.len() {
        return Err(Error::Invalid("targets must have one entry per pixel".into()));
    }
    let (core, halo0, max_halo) = dopts.resolve(opts.dispersal);
    let alpha = opts.alpha();
    let p: Vec<f64> = land.permeability.iter().map(|&v| v as f64).collect();
    let (rows, cols) = (land.rows, land.cols);
    let wanted: Vec<bool> = targets.iter().zip(&p).map(|(&t, &pu)| t && pu > 0.0).collect();
    let count = Prefix::new(&wanted, rows, cols);
    let cores: Vec<Rect> = (0..rows.div_ceil(core))
        .flat_map(|a| {
            (0..cols.div_ceil(core)).map(move |b| Rect {
                r0: a * core,
                r1: ((a + 1) * core).min(rows),
                c0: b * core,
                c1: ((b + 1) * core).min(cols),
            })
        })
        .collect();
    let active: Vec<Rect> = cores.iter().copied().filter(|&c| count.any(c)).collect();

    let results: Vec<(Rect, Vec<f64>, Vec<f64>, bool)> = active
        .par_iter()
        .map(|&core_rect| {
            let mut halo = halo0;
            let mut widened = false;
            loop {
                let tile = core_rect.grow(halo, rows, cols);
                let m = TileMatrix::new(&p, rows, cols, alpha, tile);
                let (lo, hi) = match dopts.solver {
                    TileSolver::NestedDissection => nd::tile_bounds(&m, core_rect, &count),
                    TileSolver::Band => {
                        (band::tile_diagonal(&m, core_rect, false), band::tile_diagonal(&m, core_rect, true))
                    }
                };
                let cw = core_rect.c1 - core_rect.c0;
                let gap = (0..lo.len())
                    .filter(|&k| {
                        let (i, j) = (core_rect.r0 + k / cw, core_rect.c0 + k % cw);
                        wanted[i * cols + j] && lo[k] > 0.0
                    })
                    .map(|k| (hi[k] - lo[k]) / lo[k])
                    .fold(0.0, f64::max);
                let whole = tile.r0 == 0 && tile.c0 == 0 && tile.r1 == rows && tile.c1 == cols;
                if gap <= dopts.tolerance || halo >= max_halo || whole {
                    return (core_rect, lo, hi, widened);
                }
                halo = ((halo as f64 * 1.5).ceil() as usize).min(max_halo);
                widened = true;
            }
        })
        .collect();

    let n = land.len();
    let (mut lower, mut upper) = (vec![0.0; n], vec![0.0; n]);
    let mut widened = 0;
    for (rect, lo, hi, w) in &results {
        widened += *w as usize;
        let cw = rect.c1 - rect.c0;
        for i in rect.r0..rect.r1 {
            for j in rect.c0..rect.c1 {
                let (u, k) = (i * cols + j, (i - rect.r0) * cw + (j - rect.c0));
                if wanted[u] {
                    lower[u] = lo[k];
                    upper[u] = hi[k];
                }
            }
        }
    }
    let max_relative_gap =
        lower.iter().zip(&upper).filter(|(l, _)| **l > 0.0).map(|(l, h)| (h - l) / l).fold(0.0, f64::max);
    Ok(DiagonalBounds {
        lower,
        upper,
        max_relative_gap,
        tiles: results.len(),
        skipped: cores.len() - active.len(),
        widened,
    })
}

/// Half-open pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
}

impl Rect {
    fn grow(self, h: usize, rows: usize, cols: usize) -> Rect {
        Rect {
            r0: self.r0.saturating_sub(h),
            r1: (self.r1 + h).min(rows),
            c0: self.c0.saturating_sub(h),
            c1: (self.c1 + h).min(cols),
        }
    }

    fn is_empty(&self) -> bool {
        self.r0 >= self.r1 || self.c0 >= self.c1
    }

    fn intersect(self, o: Rect) -> Rect {
        Rect { r0: self.r0.max(o.r0), r1: self.r1.min(o.r1), c0: self.c0.max(o.c0), c1: self.c1.min(o.c1) }
    }

    fn shift(self, dr: usize, dc: usize) -> Rect {
        Rect { r0: self.r0 + dr, r1: self.r1 + dr, c0: self.c0 + dc, c1: self.c1 + dc }
    }
}

/// Summed-area table of a boolean raster: counts in O(1) per rectangle.
struct Prefix {
    cols1: usize,
    s: Vec<u32>,
}

impl Prefix {
    fn new(mask: &[bool], rows: usize, cols: usize) -> Self {
        let cols1 = cols + 1;
        let mut s = vec![0u32; (rows + 1) * cols1];
        for i in 0..rows {
            let mut run = 0u32;
            for j in 0..cols {
                run += mask[i * cols + j] as u32;
                s[(i + 1) * cols1 + j + 1] = s[i * cols1 + j + 1] + run;
            }
        }
        Self { cols1, s }
    }

    fn any(&self, r: Rect) -> bool {
        if r.is_empty() {
            return false;
        }
        let c = self.cols1;
        self.s[r.r1 * c + r.c1] + self.s[r.r0 * c + r.c0] > self.s[r.r0 * c + r.c1] + self.s[r.r1 * c + r.c0]
    }
}

/// The Dirichlet and Neumann tile matrices of one tile, in tile-local row-major indices.
///
/// Blocked pixels are kept as decoupled identity rows. Off-diagonal entries are `−α p_u p_v`
/// between passable king's-move neighbours inside the tile. The Dirichlet diagonal is `p_u` (the
/// principal submatrix of `M`); the Neumann diagonal subtracts the conductances of edges that
/// leave the tile, keeping the ground conductance.
struct TileMatrix {
    /// The tile, in raster coordinates.
    tile: Rect,
    h: usize,
    w: usize,
    alpha: f64,
    p: Vec<f64>,
    diag_d: Vec<f64>,
    diag_n: Vec<f64>,
}

impl TileMatrix {
    fn new(p: &[f64], rows: usize, cols: usize, alpha: f64, t: Rect) -> Self {
        let (h, w) = (t.r1 - t.r0, t.c1 - t.c0);
        let mut lp = vec![0.0; h * w];
        let (mut diag_d, mut diag_n) = (vec![1.0; h * w], vec![1.0; h * w]);
        for li in 0..h {
            for lj in 0..w {
                let (gi, gj) = (t.r0 + li, t.c0 + lj);
                let pu = p[gi * cols + gj];
                let i = li * w + lj;
                lp[i] = pu;
                if pu <= 0.0 {
                    continue;
                }
                let mut cut = 0.0;
                for (dr, dc) in DIRS {
                    let (gr, gc) = (gi as isize + dr, gj as isize + dc);
                    if gr < 0 || gc < 0 || gr as usize >= rows || gc as usize >= cols {
                        continue; // off the raster: not an edge
                    }
                    let (gr, gc) = (gr as usize, gc as usize);
                    let pv = p[gr * cols + gc];
                    let outside = !(t.r0..t.r1).contains(&gr) || !(t.c0..t.c1).contains(&gc);
                    if pv > 0.0 && outside {
                        cut += alpha * pu * pv;
                    }
                }
                diag_d[i] = pu;
                diag_n[i] = pu - cut;
            }
        }
        Self { tile: t, h, w, alpha, p: lp, diag_d, diag_n }
    }

    fn len(&self) -> usize {
        self.h * self.w
    }

    fn diag(&self, i: usize, neumann: bool) -> f64 {
        if neumann { self.diag_n[i] } else { self.diag_d[i] }
    }

    /// Passable in-tile neighbours `j` of `i` with the entry `M_ij`.
    fn neighbours(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (li, lj) = ((i / self.w) as isize, (i % self.w) as isize);
        let pu = self.p[i];
        DIRS.into_iter().filter_map(move |(dr, dc)| {
            let (a, b) = (li + dr, lj + dc);
            if pu <= 0.0 || a < 0 || b < 0 || a as usize >= self.h || b as usize >= self.w {
                return None;
            }
            let j = a as usize * self.w + b as usize;
            let pv = self.p[j];
            (pv > 0.0).then(|| (j, -self.alpha * pu * pv))
        })
    }

    /// Tile-local index of raster pixel `(gi, gj)`.
    fn local(&self, gi: usize, gj: usize) -> usize {
        (gi - self.tile.r0) * self.w + (gj - self.tile.c0)
    }

    /// Extract the core's entries from a tile-sized diagonal (zero on blocked pixels).
    fn core_values(&self, diag: &[f64], core: Rect) -> Vec<f64> {
        let cw = core.c1 - core.c0;
        let mut out = vec![0.0; (core.r1 - core.r0) * cw];
        for gi in core.r0..core.r1 {
            for gj in core.c0..core.c1 {
                let i = self.local(gi, gj);
                if self.p[i] > 0.0 {
                    out[(gi - core.r0) * cw + (gj - core.c0)] = diag[i];
                }
            }
        }
        out
    }
}
