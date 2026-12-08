# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `ecoflux exp init [DIR] [--tag TAG]`: get the experiments ready to run, for reproducing published
  results. Clones the experiments repository (at a tag), installs its locked Python environment
  (`uv sync --locked`) and sets `experiments_dir`; adopts an existing checkout instead.
- `requires_efx` in `experiments.toml`: the efx versions a registry works with (a semver requirement);
  `ecoflux exp` refuses to run it with any other version and says which to install.

## [0.2.0] - 2026-12-07

### Added
- `ecoflux env list|setup`: set up the baseline tools the experiments compare against (EcoScape,
  Omniscape) by running `envs/<name>/setup.sh` from the experiments checkout.
- PyPI package `ecoflux-cli` (maturin wheels holding both binaries): `uv tool install ecoflux-cli`.
- `efx`: a short alias for the `ecoflux` binary, installed alongside it.
- Config file (`~/.config/ecoflux/config.toml`, or `$XDG_CONFIG_HOME`, `$ECOFLUX_CONFIG`; `$ECOFLUX_DATA`
  overrides the data root): `ecoflux config init|show|path`.
- Dataset catalog and `ecoflux data list|fetch|verify|adopt|path|inventory`: streamed, resumable,
  checksummed downloads (IUCN habitat, TIGER states, BBS, BBS route paths); manual entries for the
  EcoScape reproduction archive and eBird; `adopt` moves an existing copy into the data root instead of
  downloading it again, leaving symlinks at the old paths.
- `ecoflux exp list|run|runs|show|log|stop|verify|rerun|path`: recorded, detached experiment runs
  driven by an `experiments.toml` registry (parameters, sweeps, follow-up steps, timeouts), with
  provenance (git commit and diff, input checksums, `uv.lock` hash), live status and progress, and
  output hashes. Config keys `experiments_dir` and `runs_dir`.
- `ecoflux solve --distinct`: the distinct-visitor score (expected number of other sources whose
  walker reaches each pixel), with certified lower and upper bounds and the self-visit raster
  (`--halo`, `--gap-tol`, `--habitat-only`, `--tile-solver`).
- `ecoflux solve` saves to `<maps_dir>/<name>.tif` when `-o` is omitted, with a `.toml` sidecar of the
  inputs and parameters; `ecoflux maps list|path`.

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
