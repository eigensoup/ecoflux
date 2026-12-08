//! Saved maps: solver outputs, each with a `.toml` sidecar recording how it was made.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::Serialize;

use crate::config::Config;
use crate::data::human;

#[derive(Serialize)]
pub struct Meta<'a> {
    pub habitat: &'a Path,
    pub permeability: Option<&'a Path>,
    pub terrain: Option<&'a Path>,
    pub table: Option<&'a Path>,
    pub theta: Option<f32>,
    pub dispersal: f64,
    pub rtol: f64,
    pub rows: usize,
    pub cols: usize,
    pub device: &'a str,
    pub iterations: usize,
    pub relative_residual: f64,
    pub converged: bool,
    pub solve_seconds: f64,
}

#[derive(Serialize)]
struct Sidecar<'a> {
    ecoflux_version: &'a str,
    created_unix: u64,
    #[serde(flatten)]
    meta: &'a Meta<'a>,
}

pub fn sidecar_path(map: &Path) -> PathBuf {
    map.with_extension("toml")
}

/// Writes `<map>.toml` beside the map, with input paths made absolute.
pub fn write_sidecar(map: &Path, meta: &Meta) -> Result<()> {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let (h, p, t, tb) = (abs(meta.habitat), meta.permeability.map(abs), meta.terrain.map(abs), meta.table.map(abs));
    let meta = Meta { habitat: &h, permeability: p.as_deref(), terrain: t.as_deref(), table: tb.as_deref(), ..*meta };
    let s = Sidecar {
        ecoflux_version: env!("CARGO_PKG_VERSION"),
        created_unix: SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        meta: &meta,
    };
    let path = sidecar_path(map);
    std::fs::write(&path, toml::to_string(&s)?).with_context(|| format!("writing {}", path.display()))
}

/// `<grandparent>_<parent>[_<stem>]_d<ℓ>[_t<θ>]` from a habitat path such as
/// `.../stejay/US-CA/habitat.tif`, giving `stejay_US-CA_d5.5_t0.25`.
pub fn default_name(habitat: &Path, dispersal: f64, theta: Option<f32>) -> String {
    let abs = std::path::absolute(habitat).unwrap_or_else(|_| habitat.to_path_buf());
    let mut parts: Vec<String> = abs
        .parent()
        .into_iter()
        .flat_map(|p| p.iter().rev().take(2))
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    parts.reverse();
    let stem = habitat.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if !stem.is_empty() && stem != "habitat" {
        parts.push(stem);
    }
    parts.push(format!("d{dispersal}"));
    if let Some(t) = theta {
        parts.push(format!("t{t}"));
    }
    parts.retain(|s| !s.is_empty() && s != "/");
    parts.join("_")
}

pub fn list(cfg: &Config) -> Result<()> {
    println!("maps: {}", cfg.maps_dir.display());
    let mut maps = Vec::new();
    find_tifs(&cfg.maps_dir, &mut maps);
    maps.sort();
    if maps.is_empty() {
        println!("  (none yet; `ecoflux solve` without -o saves here)");
    }
    for m in maps {
        let size = std::fs::metadata(&m).map(|x| x.len()).unwrap_or(0);
        let info = std::fs::read_to_string(sidecar_path(&m))
            .ok()
            .and_then(|t| t.parse::<toml::Table>().ok())
            .map(|t| {
                let g = |k: &str| t.get(k).map(|v| v.to_string().trim_matches('"').to_string());
                let mut s = format!("d={}", g("dispersal").unwrap_or_default());
                if let Some(th) = g("theta") {
                    s += &format!(" θ={th}");
                }
                s + &format!(
                    " {}x{} {} it on {}",
                    g("rows").unwrap_or_default(),
                    g("cols").unwrap_or_default(),
                    g("iterations").unwrap_or_default(),
                    g("device").unwrap_or_default()
                )
            })
            .unwrap_or_else(|| "(no sidecar)".into());
        println!("  {:<40} {:>10}  {}", m.strip_prefix(&cfg.maps_dir).unwrap_or(&m).display(), human(size), info);
    }
    Ok(())
}

fn find_tifs(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            find_tifs(&p, out);
        } else if p.extension().is_some_and(|x| x == "tif" || x == "tiff") {
            out.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_from_habitat_path() {
        assert_eq!(default_name(Path::new("/d/stejay/US-CA/habitat.tif"), 5.5, Some(0.25)), "stejay_US-CA_d5.5_t0.25");
        assert_eq!(default_name(Path::new("/x/y/hab2.tif"), 3.0, None), "x_y_hab2_d3");
    }
}
