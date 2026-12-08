<p align="center"><img src="https://raw.githubusercontent.com/eigensoup/ecoflux/main/assets/logo.png" width="260" alt="ecoflux logo: a teal-to-green landscape with a path between two points"></p>

# ecoflux

Landscape connectivity as current in a killed electrical network, solved on the GPU.

ecoflux computes, for every pixel of a landscape raster, the expected number of visits by
dispersing animals released from habitat. Walkers step to one of their eight neighbours in
proportion to its permeability and die at a rate set by the dispersal distance. The expected
visits solve one sparse linear system, which ecoflux solves matrix-free with conjugate gradients.
On Apple GPUs it uses fused Metal kernels.

It is the solver behind the continental connectivity experiments in the `ecoscape-qs` project.
There it reproduces and improves on [EcoScape](https://github.com/ecoscape-earth)'s connectivity
layers, validated against eBird and the North American Breeding Bird Survey.

## Model

A raster has permeability `p ∈ [0, 1]` and habitat `h ≥ 0`. Pixels with `p > 0` are joined to
their king's-move neighbours.

- **Dispersal.** With dispersal distance `ℓ` (pixels), the killing rate is `q = 1.5/ℓ²` and the
  edge weight is `α = (1 − q)/8`.
- **The network.** Each edge has conductance `c_uv = α p_u p_v`, and each pixel has a conductance
  `p_u − Σ_v c_uv` to ground.
- **The system.** Writing `P = diag(p)` and `A` for the adjacency matrix,

  ```
  (L + K) φ = h,    L + K = P − α P A P,    ψ = P φ = (I − α P A)⁻¹ h.
  ```

`ψ` is the expected-visits surface. It is the mean of any parallel walker simulation whose splits
are correct on average, whatever the correlation between walkers.

Permeability can be given directly, or from a land-cover raster and a per-class transmission
table, with `p = t^θ` and `p = 1` on habitat. `θ = 1` is the killed network. As `θ → ∞` the model
tends to EcoScape's best-path model.

## Install

With [uv](https://docs.astral.sh/uv/) (macOS on Apple silicon or Intel, Linux x86-64 or arm64):

```sh
uv tool install ecoflux-cli     # puts `ecoflux` and `efx` on your PATH
uvx --from ecoflux-cli ecoflux devices   # or run once without installing
```

The PyPI package is `ecoflux-cli` because `ecoflux` there is an unrelated project. Or download a
binary for your platform from the
[releases](https://github.com/eigensoup/ecoflux/releases) page:

- macOS on Apple silicon
- macOS on Intel
- Linux x86-64, CPU only

To build from source instead:

```sh
cargo install --git https://github.com/eigensoup/ecoflux ecoflux-cli
```

## Use

```sh
# Which devices are available
ecoflux devices

# From a permeability raster
ecoflux solve --habitat habitat.tif --permeability p.tif --dispersal 5.5 -o visits.tif

# From land cover and EcoScape's transmission table (map_code,transmission), with theta = 0.25
ecoflux solve --habitat habitat.tif --terrain terrain.tif --table transmission.csv \
    --theta 0.25 --dispersal 5.5 -o visits.tif

# Without -o, the map is saved in the maps directory with a .toml sidecar of its parameters
ecoflux solve --habitat habitat.tif --permeability p.tif --dispersal 5.5 --name my-map
ecoflux maps list

# Describe a raster, or time the solver
ecoflux info visits.tif
ecoflux bench --size 8192 --dispersal 5
```

All inputs must be on one grid. The output is float32, on the same grid and with the same
georeferencing.

`efx` is installed alongside `ecoflux` as a short name for the same program.

## Data

`ecoflux data` manages the input datasets under one data root (default `~/Data/ecoflux-data`):

```
~/Data/ecoflux-data/
  sources/<dataset>/   downloaded or placed by hand, one directory per dataset
  derived/             intermediate products of other projects
  maps/                ecoflux solve outputs, each with a .toml sidecar
  .ecoflux/state.toml  checksum cache
```

```sh
efx data list                 # status and size of every dataset
efx data fetch bbs tiger-states
efx data fetch --all -j 4     # skips what is already there
efx data verify               # published checksums; pins one for files that have none
efx data adopt ~/old/data -n  # dry run: what an existing copy would contribute
efx data adopt ~/old/data     # move it in (same filesystem), leaving symlinks behind
efx data inventory            # everything under the root, including uncatalogued items
ls "$(efx data path bbs)"
```

Downloads stream to `<file>.part`, resume with HTTP range requests where the server allows them,
retry transient failures, and are checked against the catalog's size and MD5/SHA-256 before they are
renamed into place. Zip archives are unpacked atomically. Datasets that cannot be downloaded (eBird,
which needs a data request, and the EcoScape reproduction archive) are listed with instructions.

The built-in catalog is [`crates/ecoflux-cli/src/catalog.toml`](crates/ecoflux-cli/src/catalog.toml).
`efx config init` writes `~/.config/ecoflux/config.toml` (`$XDG_CONFIG_HOME` and `$ECOFLUX_CONFIG` are
respected, and `$ECOFLUX_DATA` overrides the data root), where you can move the data root or the maps
directory and add or replace datasets.

## Experiments

`ecoflux exp` runs the scripts of a separate experiments checkout (`experiments_dir` in the config,
holding `experiments.toml`) as recorded runs under `<data_root>/runs/<experiment>/<id>/`. Each run
gets:

- `run.toml`: the resolved command lines, git commit, any uncommitted diff, input checksums and
  the `uv.lock` hash;
- `status.toml`: its live state;
- `log.txt`: everything the steps printed;
- `out/`: the results;
- `outputs.toml`: hashes of the results.

```sh
efx exp list                          # registered experiments and parameters
efx exp run bbs-periods --set species=stejay -f
efx exp runs                          # state, step i/n, duration, progress of every run
efx exp show                          # latest run: record, progress, newest outputs, log tail
efx exp log -f <run>   efx exp stop <run>   efx exp verify <run>   efx exp rerun <run>
```

Runs are detached into their own session, so they survive the terminal closing. Each step can
have a timeout, and a stop request interrupts the current step.

As a library:

```rust
use ecoflux::{Backend, Landscape, SolveOptions, solve};

let land = Landscape::new(rows, cols, permeability, habitat)?;
let sol = solve(&land, &SolveOptions::with_dispersal(5.5), Backend::Auto)?;
println!("{} iterations on {}", sol.iterations, sol.device);
```

## Performance

Measured on an Apple M4 Pro:

| Problem | ecoflux (Metal) | PyTorch MPS reference |
|---|---|---|
| Steller's Jay, California (4057 × 3587, θ = 0.25, ℓ = 5.5) | 0.27 s, 38 iterations | 1.8 s, 38 iterations |
| Synthetic 8192 × 8192, ℓ = 5 | 0.94 s, 28 iterations | — |

Both columns include moving the data to the GPU. Metal agrees with the f64 CPU reference to about
1e-6 relative error.

Each CG iteration takes five dispatches:

1. a fused stencil product that also returns its dot product;
2. a one-threadgroup reduction;
3. a fused vector update with two dot products;
4. a second reduction;
5. the new search direction.

Every scalar, and the convergence test, stays on the GPU. So up to 256 iterations go in one
command buffer without the host waiting on the GPU, and the solve stops at exactly the first
iterate that meets the tolerance.

## Roadmap

- **0.2:** data fetch and grid building (IUCN land cover, eBird ranges, state and range
  boundaries, BBS), exact resampling, and tiled continental solves with halos.
- **0.3:** a GPU walker simulator with residual and systematic splitting and counter-based random
  numbers, plus the θ family and nonlinear walk models.
- **Bindings:** Python (PyO3/maturin), npm (wasm and Node), and R (extendr).
- **More backends:** wgpu/Vulkan and CUDA.

## Development

```sh
cargo test --release          # Metal tests skip themselves without a GPU
cargo clippy --all-targets -- -D warnings
scripts/release.sh 0.2.0      # bump, changelog, tag, push; CI builds and publishes binaries
```

## License

MIT or Apache-2.0, at your option.
