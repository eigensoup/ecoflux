//! Timing and certified gap of the tiled distinct-visitor bounds on a synthetic landscape.
//!
//! `[SOLVERS=nd,band] cargo run --release --example distinct_bench -- <side> <dispersal> <halo>...`

use std::time::Instant;

use ecoflux::{DistinctOptions, Landscape, SolveOptions, TileSolver, diagonal_bounds};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let side: usize = args.first().map_or(512, |s| s.parse().unwrap());
    let ell: f64 = args.get(1).map_or(20.0, |s| s.parse().unwrap());
    let halos: Vec<usize> =
        if args.len() > 2 { args[2..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![ell as usize] };
    // Habitat blobs in a matrix of mixed permeability (deterministic hash noise, smoothed by blocks).
    let n = side * side;
    let hash = |i: usize, j: usize| {
        let mut z = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (j as u64).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 31)).wrapping_mul(0x94D049BB133111EB);
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut p, mut h) = (vec![0.0f32; n], vec![0.0f32; n]);
    for i in 0..side {
        for j in 0..side {
            let coarse = hash(i / 16, j / 16);
            let u = i * side + j;
            if coarse < 0.3 {
                p[u] = 1.0;
                h[u] = 1.0;
            } else if coarse < 0.4 {
                p[u] = 0.0;
            } else {
                p[u] = (0.02 + 0.6 * hash(i, j)) as f32;
            }
        }
    }
    let land = Landscape::new(side, side, p, h).unwrap();
    let opts = SolveOptions::with_dispersal(ell);
    // SOLVERS=nd,band selects the tile solvers (default: both).
    let solvers: Vec<TileSolver> = std::env::var("SOLVERS")
        .unwrap_or_else(|_| "nd,band".into())
        .split(',')
        .map(|s| if s == "band" { TileSolver::Band } else { TileSolver::NestedDissection })
        .collect();
    println!("side {side}, ell {ell}, threads {}", rayon::current_num_threads());
    for halo in halos {
        for solver in solvers.iter().copied() {
            let dopts = DistinctOptions {
                halo: Some(halo),
                max_halo: Some(halo),
                tolerance: 1.0,
                solver,
                ..Default::default()
            };
            let t = Instant::now();
            let b = diagonal_bounds(&land, &opts, &dopts).unwrap();
            let secs = t.elapsed().as_secs_f64();
            let mut gaps: Vec<f64> =
                b.lower.iter().zip(&b.upper).filter(|(l, _)| **l > 0.0).map(|(l, u)| (u - l) / l).collect();
            gaps.sort_by(f64::total_cmp);
            let med = gaps[gaps.len() / 2];
            println!(
                "{solver:?} halo {halo:4} ({:.2} ell): {:7.2} s, {:6.2} us/px, gap median {med:.2e}, max {:.2e}",
                halo as f64 / ell,
                secs,
                secs * 1e6 / n as f64,
                b.max_relative_gap
            );
        }
    }
}
