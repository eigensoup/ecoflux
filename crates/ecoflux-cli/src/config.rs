//! Configuration: where data and maps live, and the dataset catalog.
//!
//! The config file is `$ECOFLUX_CONFIG`, else `$XDG_CONFIG_HOME/ecoflux/config.toml`, else
//! `~/.config/ecoflux/config.toml` (the same on macOS and Linux). `$ECOFLUX_DATA` overrides
//! `data_root`.

use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

/// The built-in dataset catalog.
pub const CATALOG: &str = include_str!("catalog.toml");

pub const DEFAULT_DATA_ROOT: &str = "~/Data/ecoflux-data";

/// Written by `ecoflux config init`.
pub const TEMPLATE: &str = r#"# ecoflux configuration. Relative paths are relative to data_root; `~` is your home directory.

# Downloaded datasets go in <data_root>/sources, solver outputs in <maps_dir>.
data_root = "~/Data/ecoflux-data"
maps_dir = "maps"

# Parallel downloads.
jobs = 4

# Experiments: the checkout holding experiments.toml ($ECOFLUX_EXPERIMENTS overrides), and where
# runs are recorded.
# experiments_dir = "~/Projects/ecoflux-experiments"
runs_dir = "runs"

# Extra datasets, or replacements for built-in ones (same name). Run `ecoflux data list` to see
# the built-in catalog. Example:
#
# [[dataset]]
# name = "my-layers"
# description = "Hand-made layers"
# dir = "sources/my-layers"
# manual = "Copied from the lab share"
#
# [[dataset.file]]
# path = "habitat.tif"
# url = "https://example.org/habitat.tif"   # optional
# sha256 = "..."                            # optional
"#;

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct File {
    data_root: Option<String>,
    maps_dir: Option<String>,
    jobs: Option<usize>,
    experiments_dir: Option<String>,
    runs_dir: Option<String>,
    #[serde(default)]
    dataset: Vec<Dataset>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// Directory relative to the data root.
    pub dir: String,
    #[serde(default)]
    pub homepage: String,
    #[serde(default)]
    pub license: String,
    /// How to obtain the files that have no URL.
    pub manual: Option<String>,
    #[serde(default, rename = "file")]
    pub files: Vec<Entry>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub path: String,
    pub url: Option<String>,
    pub size: Option<u64>,
    pub md5: Option<String>,
    pub sha256: Option<String>,
    pub unzip: Option<String>,
    #[serde(default = "yes")]
    pub keep: bool,
    #[serde(default)]
    pub provides: Vec<String>,
    #[serde(default)]
    pub adopt: Vec<String>,
}

fn yes() -> bool {
    true
}

pub struct Config {
    pub path: PathBuf,
    pub loaded: bool,
    pub data_root: PathBuf,
    pub maps_dir: PathBuf,
    pub jobs: usize,
    /// Checkout of the experiments repo (holds `experiments.toml`).
    pub experiments_dir: Option<PathBuf>,
    pub runs_dir: PathBuf,
    pub datasets: Vec<Dataset>,
}

impl Config {
    pub fn load(explicit: Option<&Path>) -> Result<Config> {
        let path = match explicit {
            Some(p) => p.to_path_buf(),
            None => default_path()?,
        };
        let (file, loaded) = match std::fs::read_to_string(&path) {
            Ok(text) => (toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?, true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && explicit.is_none() => (File::default(), false),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let file: File = file;
        let root_text = std::env::var("ECOFLUX_DATA").ok().or(file.data_root).unwrap_or(DEFAULT_DATA_ROOT.into());
        let data_root = expand(&root_text)?;
        ensure!(data_root.is_absolute(), "data_root must be absolute (or start with ~): {root_text}");
        let maps_dir = data_root.join(expand(file.maps_dir.as_deref().unwrap_or("maps"))?);
        let runs_dir = data_root.join(expand(file.runs_dir.as_deref().unwrap_or("runs"))?);
        let experiments_dir = match std::env::var("ECOFLUX_EXPERIMENTS").ok().or(file.experiments_dir) {
            Some(e) => Some(expand(&e)?),
            None => None,
        };

        let mut datasets = toml::from_str::<File>(CATALOG).expect("built-in catalog parses").dataset;
        for d in file.dataset {
            match datasets.iter_mut().find(|x| x.name == d.name) {
                Some(slot) => *slot = d,
                None => datasets.push(d),
            }
        }
        for d in &datasets {
            relative(&d.dir).with_context(|| format!("dataset {}", d.name))?;
            for e in &d.files {
                for p in std::iter::once(&e.path).chain(&e.provides).chain(e.unzip.iter()) {
                    relative(p).with_context(|| format!("dataset {}", d.name))?;
                }
            }
        }
        Ok(Config {
            path,
            loaded,
            data_root,
            maps_dir,
            jobs: file.jobs.unwrap_or(4).max(1),
            experiments_dir,
            runs_dir,
            datasets,
        })
    }

    pub fn dataset(&self, name: &str) -> Result<&Dataset> {
        match self.datasets.iter().find(|d| d.name == name) {
            Some(d) => Ok(d),
            None => bail!(
                "no dataset `{name}`; known: {}",
                self.datasets.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ")
            ),
        }
    }

    pub fn dir(&self, d: &Dataset) -> PathBuf {
        self.data_root.join(&d.dir)
    }

    /// Where `ecoflux data verify` caches checksums.
    pub fn state_path(&self) -> PathBuf {
        self.data_root.join(".ecoflux").join("state.toml")
    }
}

fn home() -> Result<PathBuf> {
    match std::env::var_os("HOME") {
        Some(h) if !h.is_empty() => Ok(PathBuf::from(h)),
        _ => bail!("HOME is not set"),
    }
}

fn default_path() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("ECOFLUX_CONFIG") {
        return Ok(PathBuf::from(p));
    }
    let base = match std::env::var_os("XDG_CONFIG_HOME") {
        Some(x) if !x.is_empty() => PathBuf::from(x),
        _ => home()?.join(".config"),
    };
    Ok(base.join("ecoflux").join("config.toml"))
}

/// Sets `experiments_dir` in the config file at `path`, writing the template first if there is
/// none. Replaces an existing (or commented-out) `experiments_dir` line; otherwise inserts it before
/// the first table, since top-level keys must come before tables.
pub fn set_experiments_dir(path: &Path, dir: &Path) -> Result<()> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => TEMPLATE.to_string(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let quoted = dir.to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"");
    let line = format!("experiments_dir = \"{quoted}\"");
    let is_key = |l: &str| {
        let l = l.trim_start().trim_start_matches('#').trim_start();
        l.strip_prefix("experiments_dir").is_some_and(|r| r.trim_start().starts_with('='))
    };
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    match lines.iter().position(|l| is_key(l)) {
        Some(i) => lines[i] = line,
        None => {
            let at = lines.iter().position(|l| l.trim_start().starts_with('[')).unwrap_or(lines.len());
            lines.insert(at, line);
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    toml::from_str::<File>(&out).context("the edited config does not parse")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

/// Expands a leading `~`.
pub fn expand(p: &str) -> Result<PathBuf> {
    Ok(match p.strip_prefix('~') {
        Some("") => home()?,
        Some(rest) if rest.starts_with('/') => home()?.join(&rest[1..]),
        _ => PathBuf::from(p),
    })
}

/// Rejects absolute paths and `..`, so catalog paths stay inside the data root.
fn relative(p: &str) -> Result<()> {
    let ok = Path::new(p).components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    ensure!(ok, "path `{p}` must be relative and must not contain `..`");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_valid() {
        let file: File = toml::from_str(CATALOG).unwrap();
        let mut names: Vec<_> = file.dataset.iter().map(|d| &d.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), file.dataset.len(), "duplicate dataset names");
        for d in &file.dataset {
            relative(&d.dir).unwrap();
            for e in &d.files {
                assert!(e.url.is_some() || d.manual.is_some(), "{}: {} has no url and no manual note", d.name, e.path);
                if e.unzip.is_some() {
                    assert!(!e.provides.is_empty(), "{}: {} unzips but provides nothing", d.name, e.path);
                }
            }
        }
    }

    #[test]
    fn template_parses() {
        let f: File = toml::from_str(TEMPLATE).unwrap();
        assert_eq!(f.data_root.as_deref(), Some(DEFAULT_DATA_ROOT));
    }

    #[test]
    fn sets_experiments_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("sub/config.toml");
        let get = |p: &Path| toml::from_str::<File>(&std::fs::read_to_string(p).unwrap()).unwrap().experiments_dir;
        // No file: the template, with the commented example replaced.
        set_experiments_dir(&p, Path::new("/x/exps")).unwrap();
        assert_eq!(get(&p).as_deref(), Some("/x/exps"));
        // Existing key: replaced, not duplicated.
        set_experiments_dir(&p, Path::new("/y/exps")).unwrap();
        assert_eq!(get(&p).as_deref(), Some("/y/exps"));
        assert_eq!(std::fs::read_to_string(&p).unwrap().matches("experiments_dir =").count(), 1);
        // No key, with a table: inserted before the table, so it stays top level.
        std::fs::write(&p, "jobs = 2\n\n[[dataset]]\nname = \"a\"\ndir = \"a\"\n").unwrap();
        set_experiments_dir(&p, Path::new("/z/exps")).unwrap();
        assert_eq!(get(&p).as_deref(), Some("/z/exps"));
    }

    #[test]
    fn rejects_escaping_paths() {
        assert!(relative("../x").is_err());
        assert!(relative("/x").is_err());
        assert!(relative("a/./b").is_ok());
    }
}
