//! # ecoflux
//!
//! Landscape connectivity as current in a killed electrical network, solved on the GPU.
//!
//! A landscape is a raster of pixels with a permeability `p ∈ [0, 1]` and a habitat (source)
//! value `h ≥ 0`. Pixels with `p > 0` are joined to their eight king's-move neighbours. With
//! dispersal distance `ℓ` (in pixels) the killing rate is `q = 1.5 / ℓ²` and `α = (1 − q) / 8`.
//! The network has conductance `c_uv = α p_u p_v` on each edge and `k_u = p_u − Σ_v c_uv` to
//! ground, so its grounded Laplacian is
//!
//! ```text
//! L + K = P − α P A P,        P = diag(p),  A = adjacency,
//! ```
//!
//! and the solver returns the expected visits `ψ = P φ` where `(L + K) φ = h`. Equivalently
//! `ψ = (I − α P A)⁻¹ h`: the expected number of visits to each pixel by walkers released from
//! habitat that step to a neighbour `v` with probability `α p_v` and are killed otherwise.
//!
//! Backends: [`Backend::Cpu`] (f64, rayon; the reference) and [`Backend::Metal`] (f32, Apple
//! GPUs; macOS only). [`Backend::Auto`] picks Metal when a device is present.

pub mod cpu;
pub mod distinct;
pub mod geotiff;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;

pub use distinct::{
    DiagonalBounds, Distinct, DistinctOptions, TileSolver, default_halo, diagonal_bounds, diagonal_bounds_on, distinct,
};
pub use model::{Landscape, Solution, SolveOptions, permeability_from_table};

/// Errors from ecoflux.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("GPU backend unavailable: {0}")]
    Unavailable(String),
    #[error("GPU error: {0}")]
    Gpu(String),
    #[error("TIFF error: {0}")]
    Tiff(#[from] tiff::TiffError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Where to run the solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Backend {
    /// Metal if available, otherwise CPU.
    #[default]
    Auto,
    /// Multithreaded CPU in f64.
    Cpu,
    /// Apple GPU through Metal, in f32.
    Metal,
}

impl std::str::FromStr for Backend {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" | "gpu" => Ok(Self::Metal),
            _ => Err(Error::Invalid(format!("unknown backend '{s}' (auto, cpu, metal)"))),
        }
    }
}

/// Name of the Metal device, if one is available on this machine.
pub fn metal_device() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        metal::device_name()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Solve the killed network on `land`; returns expected visits per pixel.
pub fn solve(land: &Landscape, opts: &SolveOptions, backend: Backend) -> Result<Solution> {
    land.validate()?;
    opts.validate()?;
    match backend {
        Backend::Cpu => Ok(cpu::solve(land, opts)),
        Backend::Metal => solve_metal(land, opts),
        Backend::Auto => {
            if metal_device().is_some() {
                solve_metal(land, opts)
            } else {
                Ok(cpu::solve(land, opts))
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn solve_metal(land: &Landscape, opts: &SolveOptions) -> Result<Solution> {
    metal::MetalSolver::new()?.solve(land, opts)
}

#[cfg(not(target_os = "macos"))]
fn solve_metal(_: &Landscape, _: &SolveOptions) -> Result<Solution> {
    Err(Error::Unavailable("Metal requires macOS".into()))
}
