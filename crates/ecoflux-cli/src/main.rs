//! `ecoflux`: landscape connectivity from the command line.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use ecoflux::geotiff::{self, Data, Raster};
use ecoflux::{Backend, Landscape, SolveOptions, permeability_from_table};

#[derive(Parser)]
#[command(
    name = "ecoflux",
    version,
    about = "Landscape connectivity as current in a killed electrical network, on the GPU"
)]
struct Cli {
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
    /// Output GeoTIFF of expected visits (float32).
    #[arg(long, short)]
    output: PathBuf,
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

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Solve(a) => solve(a),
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

fn solve(a: SolveArgs) -> Result<()> {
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
    geotiff::write(&a.output, land.rows, land.cols, &Data::F32(sol.visits), &hab.georef)
        .with_context(|| format!("writing {}", a.output.display()))?;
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
        t2.elapsed().as_secs_f64()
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
