//! Inputs, options and outputs of a solve.

use crate::{Error, Result};

/// A landscape raster in row-major order.
#[derive(Clone, Debug)]
pub struct Landscape {
    pub rows: usize,
    pub cols: usize,
    /// Permeability in `[0, 1]`; pixels with `p = 0` are not in the graph.
    pub permeability: Vec<f32>,
    /// Source (habitat) value per pixel, `≥ 0`; ignored where `p = 0`.
    pub habitat: Vec<f32>,
}

impl Landscape {
    pub fn new(rows: usize, cols: usize, permeability: Vec<f32>, habitat: Vec<f32>) -> Result<Self> {
        let land = Self { rows, cols, permeability, habitat };
        land.validate()?;
        Ok(land)
    }

    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let n = self.len();
        if self.permeability.len() != n || self.habitat.len() != n {
            return Err(Error::Invalid(format!(
                "{}x{} grid needs {n} values; got permeability {}, habitat {}",
                self.rows,
                self.cols,
                self.permeability.len(),
                self.habitat.len()
            )));
        }
        if let Some(v) = self.permeability.iter().find(|v| !(0.0..=1.0).contains(*v)) {
            return Err(Error::Invalid(format!("permeability must lie in [0, 1]; found {v}")));
        }
        if let Some(v) = self.habitat.iter().find(|v| !(**v >= 0.0 && v.is_finite())) {
            return Err(Error::Invalid(format!("habitat must be finite and >= 0; found {v}")));
        }
        Ok(())
    }
}

/// Solver options.
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// Dispersal distance `ℓ` in pixels; the killing rate is `q = 1.5 / ℓ²`.
    pub dispersal: f64,
    /// Stop when `‖r‖ ≤ rtol ‖h‖`.
    pub rtol: f64,
    /// Iteration cap.
    pub max_iter: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self { dispersal: 10.0, rtol: 1e-6, max_iter: 100_000 }
    }
}

impl SolveOptions {
    pub fn with_dispersal(dispersal: f64) -> Self {
        Self { dispersal, ..Self::default() }
    }

    /// Killing rate `q = 1.5 / ℓ²`.
    pub fn killing(&self) -> f64 {
        1.5 / (self.dispersal * self.dispersal)
    }

    /// Edge weight `α = (1 − q) / 8`.
    pub fn alpha(&self) -> f64 {
        (1.0 - self.killing()) / 8.0
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let q = self.killing();
        if !(q > 0.0 && q < 1.0) {
            return Err(Error::Invalid(format!(
                "dispersal must exceed sqrt(1.5) ≈ 1.22 px so that q = 1.5/ℓ² < 1; got {}",
                self.dispersal
            )));
        }
        if self.rtol.is_nan() || self.rtol <= 0.0 {
            return Err(Error::Invalid("rtol must be positive".into()));
        }
        Ok(())
    }
}

/// Result of a solve.
#[derive(Clone, Debug)]
pub struct Solution {
    /// Expected visits `ψ = P φ`, row-major.
    pub visits: Vec<f32>,
    pub iterations: usize,
    /// `‖r‖ / ‖h‖` at exit.
    pub relative_residual: f64,
    pub converged: bool,
    /// Backend that ran the solve ("cpu" or the Metal device name).
    pub device: String,
}

/// Permeability from land-cover codes: `p = table[code]^θ`, and `p = 1` on habitat.
///
/// This is EcoScape's rule (transmission table per land-cover class) with the exponent `θ` of
/// the θ-family (`θ = 1`: killed network; `θ → ∞`: EcoScape's best-path limit).
pub fn permeability_from_table(codes: &[u16], table: &[(u16, f32)], theta: f32, habitat: &[f32]) -> Result<Vec<f32>> {
    if codes.len() != habitat.len() {
        return Err(Error::Invalid("codes and habitat differ in length".into()));
    }
    let mut lut = vec![0.0f32; 65536];
    for &(code, t) in table {
        if !(0.0..=1.0).contains(&t) {
            return Err(Error::Invalid(format!("transmission for class {code} is {t}, outside [0, 1]")));
        }
        lut[code as usize] = t;
    }
    Ok(codes.iter().zip(habitat).map(|(&c, &h)| if h > 0.0 { 1.0 } else { lut[c as usize].powf(theta) }).collect())
}
