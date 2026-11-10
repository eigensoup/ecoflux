# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-10

### Added
- `ecoflux` library: the killed-network solve `(P − αPAP) φ = h`, `ψ = Pφ`, on an 8-neighbour raster.
  - CPU backend (f64, rayon): the reference.
  - Metal backend (f32): fused matrix-free conjugate-gradient kernels; all scalars and the convergence
    test stay on the GPU, so iterations are batched without host round trips.
  - Permeability from a land-cover transmission table with the θ exponent (EcoScape's rule).
  - Pure-Rust single-band GeoTIFF reading and writing that carries georeferencing through unchanged.
- `ecoflux` CLI: `solve`, `info`, `devices`, `bench`.
- Tests against a dense direct solve, the walk (Neumann) series, and CPU vs Metal.
