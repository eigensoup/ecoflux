//! `ecoflux` (alias `efx`): landscape connectivity from the command line.

mod config;
mod data;
mod env;
mod exp;
mod exp_init;
mod maps;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use config::Config;
use ecoflux::geotiff::{self, Data, Raster};
use ecoflux::{Backend, Landscape, SolveOptions, TileSolver, permeability_from_table};

#[derive(Parser)]
#[command(
    name = "ecoflux",
    version,
    about = "Landscape connectivity as current in a killed electrical network, on the GPU"
)]
struct Cli {
    /// Config file [default: $ECOFLUX_CONFIG, else $XDG_CONFIG_HOME or ~/.config, /ecoflux/config.toml].
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Expected visits of killed walkers released from habitat (the killed-network solve).
    Solve(SolveArgs),
    /// Describe a GeoTIFF: size, type, georeferencing, value range.
    Info { path: PathBuf },
    /// List compute devices.
    Devices,
    /// Time the solver on a synthetic landscape.
    Bench(BenchArgs),
    /// Datasets: list, fetch, verify, adopt existing copies, inventory.
    #[command(subcommand)]
    Data(DataCommand),
    /// Saved maps (solver outputs) in the maps directory.
    #[command(subcommand)]
    Maps(MapsCommand),
    /// Experiments: run registered scripts as recorded runs, watch progress, vet outputs.
    #[command(subcommand)]
    Exp(ExpCommand),
    /// Baseline tools the experiments compare against (EcoScape, Omniscape): list, set up.
    #[command(subcommand)]
    Env(EnvCommand),
    /// The config file.
    #[command(subcommand)]
    Config(ConfigCommand),
}

#[derive(Subcommand)]
enum ExpCommand {
    /// Get the experiments ready to run: clone them (at a tag, to reproduce a paper), install their
    /// locked Python environment and point experiments_dir at them. Adopts an existing checkout.
    Init {
        /// Where to put the checkout, or an existing checkout to adopt.
        #[arg(default_value = "ecoflux-experiments")]
        dir: PathBuf,
        /// Tag or branch to check out, e.g. the one a paper cites [default: the default branch].
        #[arg(long)]
        tag: Option<String>,
        /// Repository to clone.
        #[arg(long, default_value = exp_init::DEFAULT_URL)]
        url: String,
        /// Skip `uv sync --locked`.
        #[arg(long)]
        no_sync: bool,
    },
    /// Registered experiments, their parameters and last run.
    List,
    /// Start a run (detached; it survives the terminal). RUN can be an experiment or a script path.
    Run {
        /// Experiment name, or a script such as scripts/exp_foo.py for an ad hoc run.
        name: String,
        /// Override a parameter: --set species=pilwoo,stejay (repeatable).
        #[arg(long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Follow the log until the run ends (Ctrl-C stops following, not the run).
        #[arg(long, short)]
        follow: bool,
        /// Niceness of the steps [default: from experiments.toml].
        #[arg(long)]
        nice: Option<i32>,
        /// Per-step time limit, e.g. 40m or 2h [default: from experiments.toml].
        #[arg(long)]
        timeout: Option<String>,
        /// Free-text note stored with the run.
        #[arg(long)]
        note: Option<String>,
        /// Run even if an input dataset is incomplete.
        #[arg(long)]
        force: bool,
        /// Print the resolved steps without running them.
        #[arg(long, short = 'n')]
        dry_run: bool,
        /// Extra arguments appended to every step (placeholders allowed).
        #[arg(last = true)]
        extra: Vec<String>,
    },
    /// Recorded runs, newest last.
    Runs {
        /// Only this experiment.
        experiment: Option<String>,
        #[arg(long, short = 'n', default_value_t = 30)]
        limit: usize,
    },
    /// A run's record, progress, newest outputs and log tail. RUN: latest, <experiment>, <experiment>/<id>, or an id prefix.
    Show {
        #[arg(default_value = "latest")]
        run: String,
        /// Log lines to show.
        #[arg(long, short = 'n', default_value_t = 15)]
        lines: usize,
    },
    /// Print a run's log.
    Log {
        #[arg(default_value = "latest")]
        run: String,
        /// Keep printing until the run ends.
        #[arg(long, short)]
        follow: bool,
    },
    /// Ask a run to stop (SIGINT to the current step, SIGKILL after a minute).
    Stop { run: String },
    /// Recheck a finished run's outputs against outputs.toml.
    Verify {
        #[arg(default_value = "latest")]
        run: String,
    },
    /// Start a new run with the same experiment, parameters and options.
    Rerun {
        run: String,
        #[arg(long, short)]
        follow: bool,
    },
    /// Print the runs directory, or a run's directory.
    Path { run: Option<String> },
    #[command(hide = true)]
    Supervise { run_dir: PathBuf },
}

#[derive(Subcommand)]
enum EnvCommand {
    /// Environments in the experiments checkout (envs/*/setup.sh) and whether each is set up.
    List,
    /// Build environments in place by running their setup.sh; reruns rebuild.
    Setup {
        /// Environments to set up, e.g. ecoscape omniscape.
        names: Vec<String>,
        /// Set up every environment.
        #[arg(long, conflicts_with = "names")]
        all: bool,
    },
}

#[derive(Subcommand)]
enum DataCommand {
    /// Each dataset's status and size on disk.
    List {
        /// Also show descriptions, sources and every file.
        #[arg(long, short)]
        verbose: bool,
    },
    /// Download missing datasets (streamed, resumable, checksummed); skip what is already there.
    Fetch {
        /// Datasets to fetch.
        names: Vec<String>,
        /// Fetch every dataset in the catalog.
        #[arg(long, conflicts_with = "names")]
        all: bool,
        /// Show what would be downloaded.
        #[arg(long, short = 'n')]
        dry_run: bool,
        /// Parallel downloads [default: `jobs` in the config, else 4].
        #[arg(long, short)]
        jobs: Option<usize>,
    },
    /// Check files against published checksums; pin a checksum for files that have none.
    Verify {
        /// Datasets to verify [default: all].
        names: Vec<String>,
        /// Rehash even files whose size and mtime are unchanged since the last verify.
        #[arg(long)]
        rehash: bool,
    },
    /// Move matching files from an existing directory into the data root instead of downloading.
    Adopt {
        /// Directory to search, e.g. an older data folder.
        dir: PathBuf,
        /// Show what would move, after checking sizes and checksums.
        #[arg(long, short = 'n')]
        dry_run: bool,
        /// Do not leave symlinks at the old paths.
        #[arg(long)]
        no_link: bool,
    },
    /// Print the data root, or a dataset's directory (for scripts: `$(efx data path bbs)/Routes.csv`).
    Path { name: Option<String> },
    /// Everything under the data root: datasets, maps, and anything not in the catalog.
    Inventory,
}

#[derive(Subcommand)]
enum MapsCommand {
    /// Saved maps with their solve parameters.
    List,
    /// Print the maps directory.
    Path,
}

#[derive(Subcommand)]
enum ConfigCommand {
    /// Print the effective configuration.
    Show,
    /// Write a commented config file (if none exists).
    Init,
    /// Print the config file path.
    Path,
}

#[derive(Args)]
struct SolveArgs {
    /// Habitat raster (values > 0 are sources).
    #[arg(long)]
    habitat: PathBuf,
    /// Permeability raster with values in [0, 1].
    #[arg(long, conflicts_with_all = ["terrain", "table"])]
    permeability: Option<PathBuf>,
    /// Land-cover raster of integer class codes (use with --table).
    #[arg(long, requires = "table")]
    terrain: Option<PathBuf>,
    /// CSV of `code,transmission` per land-cover class (EcoScape's transmission table; a header row is allowed).
    #[arg(long, requires = "terrain")]
    table: Option<PathBuf>,
    /// Exponent θ on the transmission table: p = t^θ (θ = 1 is the killed network).
    #[arg(long, default_value_t = 1.0)]
    theta: f32,
    /// Dispersal distance ℓ in pixels (killing rate q = 1.5/ℓ²).
    #[arg(long, short)]
    dispersal: f64,
    /// Relative residual tolerance.
    #[arg(long, default_value_t = 1e-6)]
    rtol: f64,
    /// Iteration cap.
    #[arg(long, default_value_t = 100_000)]
    max_iter: usize,
    /// auto, cpu or metal.
    #[arg(long, default_value = "auto")]
    backend: Backend,
    /// Output GeoTIFF of expected visits (float32) [default: <maps_dir>/<name>.tif].
    #[arg(long, short)]
    output: Option<PathBuf>,
    /// Map name in the maps directory [default: from the habitat path and parameters].
    #[arg(long, conflicts_with = "output")]
    name: Option<String>,
    /// Also write the distinct-visitor score (expected number of other sources whose walker
    /// reaches each pixel) next to the output: `.distinct.tif`, its certified bounds
    /// `.distinct-lower.tif` and `.distinct-upper.tif`, and `.self-visits.tif`.
    #[arg(long)]
    distinct: bool,
    /// Initial tile halo for --distinct, in pixels [default: from --gap-tol and the dispersal distance].
    #[arg(long, requires = "distinct")]
    halo: Option<usize>,
    /// Target relative gap between the certified bounds for --distinct. Looser is faster.
    #[arg(long, default_value_t = 1e-2, requires = "distinct")]
    gap_tol: f64,
    /// Compute --distinct only on habitat pixels (zero elsewhere).
    #[arg(long, requires = "distinct")]
    habitat_only: bool,
    /// Tile solver for --distinct: nd (nested dissection) or band.
    #[arg(long, default_value = "nd", requires = "distinct", value_parser = ["nd", "band"])]
    tile_solver: String,
}

#[derive(Args)]
struct BenchArgs {
    /// Grid side in pixels.
    #[arg(long, default_value_t = 4096)]
    size: usize,
    #[arg(long, short, default_value_t = 5.0)]
    dispersal: f64,
    #[arg(long, default_value = "auto")]
    backend: Backend,
    #[arg(long, default_value_t = 3)]
    repeats: usize,
}

pub fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    let cfg = || Config::load(cli.config.as_deref());
    match cli.command {
        Command::Solve(a) => solve(a, &cfg()?),
        Command::Info { path } => info(&path),
        Command::Devices => {
            println!("cpu: {} threads (f64)", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
            match ecoflux::metal_device() {
                Some(name) => println!("metal: {name} (f32)"),
                None => println!("metal: not available"),
            }
            Ok(())
        }
        Command::Bench(a) => bench(a),
        Command::Data(c) => {
            let cfg = cfg()?;
            match c {
                DataCommand::List { verbose } => data::list(&cfg, verbose),
                DataCommand::Fetch { names, all, dry_run, jobs } => data::fetch(&cfg, &names, all, dry_run, jobs),
                DataCommand::Verify { names, rehash } => data::verify(&cfg, &names, rehash),
                DataCommand::Adopt { dir, dry_run, no_link } => data::adopt(&cfg, &dir, dry_run, !no_link),
                DataCommand::Path { name } => {
                    let p = match name {
                        Some(n) => cfg.dir(cfg.dataset(&n)?),
                        None => cfg.data_root.clone(),
                    };
                    println!("{}", p.display());
                    Ok(())
                }
                DataCommand::Inventory => data::inventory(&cfg),
            }
        }
        Command::Maps(c) => {
            let cfg = cfg()?;
            match c {
                MapsCommand::List => maps::list(&cfg),
                MapsCommand::Path => {
                    println!("{}", cfg.maps_dir.display());
                    Ok(())
                }
            }
        }
        Command::Exp(c) => {
            let cfg = cfg()?;
            match c {
                ExpCommand::Init { dir, tag, url, no_sync } => {
                    exp_init::init(&cfg, exp_init::InitArgs { dir, tag, url, no_sync })
                }
                ExpCommand::List => exp::list(&cfg),
                ExpCommand::Run { name, set, follow, nice, timeout, note, force, dry_run, extra } => {
                    exp::run(&cfg, exp::RunArgs { name, set, extra, follow, nice, timeout, note, force, dry_run })
                }
                ExpCommand::Runs { experiment, limit } => exp::runs(&cfg, experiment.as_deref(), limit),
                ExpCommand::Show { run, lines } => exp::show(&cfg, &run, lines),
                ExpCommand::Log { run, follow } => exp::log(&cfg, &run, follow),
                ExpCommand::Stop { run } => exp::stop(&cfg, &run),
                ExpCommand::Verify { run } => exp::verify(&cfg, &run),
                ExpCommand::Rerun { run, follow } => exp::rerun(&cfg, &run, follow),
                ExpCommand::Path { run } => exp::path(&cfg, run.as_deref()),
                ExpCommand::Supervise { run_dir } => exp::supervise(&run_dir),
            }
        }
        Command::Env(c) => {
            let cfg = cfg()?;
            match c {
                EnvCommand::List => env::list(&cfg),
                EnvCommand::Setup { names, all } => env::setup(&cfg, &names, all),
            }
        }
        Command::Config(c) => {
            let cfg = cfg()?;
            match c {
                ConfigCommand::Path => println!("{}", cfg.path.display()),
                ConfigCommand::Init => {
                    ensure!(!cfg.path.exists(), "{} already exists", cfg.path.display());
                    std::fs::create_dir_all(cfg.path.parent().unwrap())?;
                    std::fs::write(&cfg.path, config::TEMPLATE)?;
                    println!("wrote {}", cfg.path.display());
                }
                ConfigCommand::Show => {
                    println!(
                        "config:    {}{}",
                        cfg.path.display(),
                        if cfg.loaded { "" } else { " (not found; defaults)" }
                    );
                    println!("data_root: {}", cfg.data_root.display());
                    println!("maps_dir:  {}", cfg.maps_dir.display());
                    println!("jobs:      {}", cfg.jobs);
                    println!(
                        "experiments_dir: {}",
                        cfg.experiments_dir
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "(not set)".into())
                    );
                    println!("runs_dir:  {}", cfg.runs_dir.display());
                    println!(
                        "datasets:  {}",
                        cfg.datasets.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ")
                    );
                }
            }
            Ok(())
        }
    }
}

fn read(path: &Path) -> Result<Raster> {
    geotiff::read(path).with_context(|| format!("reading {}", path.display()))
}

fn same_grid(a: &Raster, b: &Raster, what: &str) -> Result<()> {
    ensure!(
        (a.rows, a.cols) == (b.rows, b.cols),
        "{what} is {}x{} but habitat is {}x{}",
        b.rows,
        b.cols,
        a.rows,
        a.cols
    );
    if let (Some(x), Some(y)) = (a.georef.affine(), b.georef.affine()) {
        let tol = 1e-6 * x.iter().map(|v| v.abs()).fold(1.0, f64::max);
        ensure!(x.iter().zip(&y).all(|(u, v)| (u - v).abs() <= tol), "{what} and habitat are on different grids");
    }
    Ok(())
}

fn read_table(path: &Path) -> Result<Vec<(u16, f32)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (k, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 2 || f[0].is_empty() {
            continue;
        }
        match (f[0].parse::<u16>(), f[1].parse::<f32>()) {
            (Ok(c), Ok(t)) => out.push((c, t)),
            _ if k == 0 => continue, // header
            _ => bail!("{}:{}: expected `code,transmission`, got `{line}`", path.display(), k + 1),
        }
    }
    ensure!(!out.is_empty(), "{}: no rows", path.display());
    Ok(out)
}

fn solve(a: SolveArgs, cfg: &Config) -> Result<()> {
    let t0 = Instant::now();
    let hab = read(&a.habitat)?;
    let mut habitat = hab.data.to_f32();
    if let Some(nd) = hab.georef.nodata_value() {
        habitat.iter_mut().filter(|v| **v as f64 == nd).for_each(|v| *v = 0.0);
    }
    let permeability = match (&a.permeability, &a.terrain, &a.table) {
        (Some(p), None, None) => {
            let r = read(p)?;
            same_grid(&hab, &r, "permeability")?;
            let mut v = r.data.to_f32();
            if let Some(nd) = r.georef.nodata_value() {
                v.iter_mut().filter(|x| **x as f64 == nd).for_each(|x| *x = 0.0);
            }
            v
        }
        (None, Some(t), Some(tab)) => {
            let r = read(t)?;
            same_grid(&hab, &r, "terrain")?;
            permeability_from_table(&r.data.to_codes()?, &read_table(tab)?, a.theta, &habitat)?
        }
        _ => bail!("give either --permeability, or --terrain with --table"),
    };
    let land = Landscape::new(hab.rows, hab.cols, permeability, habitat)?;
    let opts = SolveOptions { dispersal: a.dispersal, rtol: a.rtol, max_iter: a.max_iter };
    let t1 = Instant::now();
    let sol = ecoflux::solve(&land, &opts, a.backend)?;
    let t2 = Instant::now();
    let output = match &a.output {
        Some(p) => p.clone(),
        None => {
            let name = a
                .name
                .clone()
                .unwrap_or_else(|| maps::default_name(&a.habitat, a.dispersal, a.table.as_ref().map(|_| a.theta)));
            cfg.maps_dir.join(format!("{name}.tif"))
        }
    };
    if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    geotiff::write(&output, land.rows, land.cols, &Data::F32(sol.visits.clone()), &hab.georef)
        .with_context(|| format!("writing {}", output.display()))?;
    let mut distinct_secs = 0.0;
    if a.distinct {
        let td = Instant::now();
        let solver = if a.tile_solver == "band" { TileSolver::Band } else { TileSolver::NestedDissection };
        let dopts = ecoflux::DistinctOptions {
            halo: a.halo,
            tolerance: a.gap_tol,
            habitat_only: a.habitat_only,
            solver,
            ..Default::default()
        };
        let d = ecoflux::Distinct::compute(&land, &opts, &dopts, sol.clone())?;
        let b = &d.bounds;
        let (tiles, skipped, widened, gap) = (b.tiles, b.skipped, b.widened, b.max_relative_gap);
        let stem = output.with_extension("");
        for (suffix, data) in [
            ("distinct", d.distinct),
            ("distinct-lower", d.distinct_lower),
            ("distinct-upper", d.distinct_upper),
            ("self-visits", d.self_visits),
        ] {
            let path = PathBuf::from(format!("{}.{suffix}.tif", stem.display()));
            geotiff::write(&path, land.rows, land.cols, &Data::F32(data), &hab.georef)
                .with_context(|| format!("writing {}", path.display()))?;
            eprintln!("wrote {}", path.display());
        }
        eprintln!(
            "distinct visitors: {tiles} tiles ({skipped} skipped, {widened} widened), max relative gap {gap:.1e}{}, {:.2} s",
            if gap > a.gap_tol { " (above --gap-tol: raise --halo)" } else { "" },
            td.elapsed().as_secs_f64()
        );
        distinct_secs = td.elapsed().as_secs_f64();
    }
    maps::write_sidecar(
        &output,
        &maps::Meta {
            habitat: &a.habitat,
            permeability: a.permeability.as_deref(),
            terrain: a.terrain.as_deref(),
            table: a.table.as_deref(),
            theta: a.table.as_ref().map(|_| a.theta),
            dispersal: a.dispersal,
            rtol: a.rtol,
            rows: land.rows,
            cols: land.cols,
            device: &sol.device,
            iterations: sol.iterations,
            relative_residual: sol.relative_residual,
            converged: sol.converged,
            solve_seconds: (t2 - t1).as_secs_f64(),
        },
    )?;
    eprintln!("wrote {}", output.display());
    eprintln!(
        "{}x{} px on {}: {} iterations, relative residual {:.1e}{}; read {:.2} s, solve {:.2} s, write {:.2} s",
        land.rows,
        land.cols,
        sol.device,
        sol.iterations,
        sol.relative_residual,
        if sol.converged { "" } else { " (NOT CONVERGED)" },
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        t2.elapsed().as_secs_f64() - distinct_secs
    );
    ensure!(sol.converged, "did not converge in {} iterations; raise --max-iter", a.max_iter);
    Ok(())
}

fn info(path: &Path) -> Result<()> {
    let r = read(path)?;
    let v = r.data.to_f32();
    let (mut lo, mut hi, mut nz) = (f32::INFINITY, f32::NEG_INFINITY, 0usize);
    for &x in &v {
        lo = lo.min(x);
        hi = hi.max(x);
        nz += (x != 0.0) as usize;
    }
    println!("{}: {} rows x {} cols, {}", path.display(), r.rows, r.cols, r.data.type_name());
    if let Some(a) = r.georef.affine() {
        println!("  origin ({}, {}), pixel {} x {}", a[2], a[5], a[0], a[4]);
    } else {
        println!("  no georeferencing");
    }
    if let Some(k) = &r.georef.geo_keys {
        // GeoKey 3072 = ProjectedCSTypeGeoKey, 2048 = GeographicTypeGeoKey.
        for e in k.chunks(4).skip(1) {
            if e.len() == 4 && (e[0] == 3072 || e[0] == 2048) && e[1] == 0 {
                println!("  EPSG:{}", e[3]);
            }
        }
    }
    if let Some(nd) = r.georef.nodata_value() {
        println!("  nodata {nd}");
    }
    println!("  values in [{lo}, {hi}], {nz} nonzero ({:.1}%)", 100.0 * nz as f64 / v.len().max(1) as f64);
    Ok(())
}

fn bench(a: BenchArgs) -> Result<()> {
    // Deterministic synthetic landscape: 10% habitat in 8 px blocks, 10% blocked in 4 px blocks.
    let n = a.size;
    let hash = |i: usize, j: usize, s: u64| {
        let mut z = ((i as u64) << 32) ^ j as u64 ^ s.wrapping_mul(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut p = vec![0.0f32; n * n];
    let mut h = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let u = i * n + j;
            if hash(i / 8, j / 8, 2) < 0.1 {
                p[u] = 1.0;
                h[u] = 1.0;
            } else if hash(i / 4, j / 4, 1) > 0.1 {
                p[u] = 0.05 + 0.95 * hash(i, j, 3);
            }
        }
    }
    let land = Landscape::new(n, n, p, h)?;
    let opts = SolveOptions::with_dispersal(a.dispersal);
    println!("{n}x{n} = {:.1}M px, dispersal {} px", (n * n) as f64 / 1e6, a.dispersal);
    for k in 0..a.repeats {
        let t = Instant::now();
        let sol = ecoflux::solve(&land, &opts, a.backend)?;
        let s = t.elapsed().as_secs_f64();
        println!(
            "  run {}: {} on {}: {} iterations, {:.3} s ({:.2} ms/iteration, {:.0} Mpx·it/s)",
            k + 1,
            if sol.converged { "converged" } else { "NOT converged" },
            sol.device,
            sol.iterations,
            s,
            1e3 * s / sol.iterations.max(1) as f64,
            (n * n * sol.iterations) as f64 / s / 1e6
        );
    }
    Ok(())
}
