//! Baseline environments: the other connectivity tools the experiments compare against.
//!
//! Each environment is a directory `<experiments_dir>/envs/<name>/` holding a `setup.sh` that
//! builds it in place (a Python venv, a Julia project, ...) and fails with a hint when a
//! prerequisite is missing. Its first comment line describes it. `efx env setup` runs the script
//! with `$EFX` set to this binary and, on success, stamps `.efx-ready` in the directory.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use crate::config::Config;
use crate::exp::{local, now, repo};

const STAMP: &str = ".efx-ready";

struct Env {
    name: String,
    dir: PathBuf,
}

impl Env {
    fn script(&self) -> PathBuf {
        self.dir.join("setup.sh")
    }

    /// The first comment line after the shebang.
    fn description(&self) -> String {
        let text = fs::read_to_string(self.script()).unwrap_or_default();
        text.lines()
            .filter(|l| !l.starts_with("#!"))
            .find_map(|l| l.strip_prefix('#').map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("")
            .to_string()
    }

    /// When setup last succeeded.
    fn ready(&self) -> Option<u64> {
        fs::read_to_string(self.dir.join(STAMP)).ok()?.lines().next()?.trim().parse().ok()
    }
}

fn envs(cfg: &Config) -> Result<Vec<Env>> {
    let root = repo(cfg)?.join("envs");
    let mut out = Vec::new();
    for e in fs::read_dir(&root).with_context(|| format!("reading {}", root.display()))? {
        let dir = e?.path();
        if dir.join("setup.sh").is_file() {
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            out.push(Env { name, dir });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn list(cfg: &Config) -> Result<()> {
    let all = envs(cfg)?;
    ensure!(!all.is_empty(), "no envs/*/setup.sh in {}", repo(cfg)?.display());
    let w = all.iter().map(|e| e.name.len()).max().unwrap_or(0);
    for e in &all {
        let state = match e.ready() {
            Some(t) => format!("ready {}", local(t)),
            None => "not set up".into(),
        };
        println!("{:w$}  {:26}  {}", e.name, state, e.description());
    }
    Ok(())
}

pub fn setup(cfg: &Config, names: &[String], all: bool) -> Result<()> {
    let known = envs(cfg)?;
    let chosen: Vec<&Env> = if all {
        known.iter().collect()
    } else {
        ensure!(!names.is_empty(), "name an environment, or pass --all (see `efx env list`)");
        names
            .iter()
            .map(|n| match known.iter().find(|e| &e.name == n) {
                Some(e) => Ok(e),
                None => bail!(
                    "no environment `{n}`; known: {}",
                    known.iter().map(|e| e.name.as_str()).collect::<Vec<_>>().join(", ")
                ),
            })
            .collect::<Result<_>>()?
    };
    let exe = std::env::current_exe().context("locating this binary")?;
    let mut failed = Vec::new();
    for e in chosen {
        eprintln!("==> {}: {}", e.name, e.description());
        let _ = fs::remove_file(e.dir.join(STAMP));
        let ok = run_script(cfg, e, &exe)?;
        if ok {
            fs::write(e.dir.join(STAMP), format!("{}\nefx {}\n", now(), env!("CARGO_PKG_VERSION")))?;
            eprintln!("==> {}: ready", e.name);
        } else {
            eprintln!("==> {}: setup failed", e.name);
            failed.push(e.name.as_str());
        }
    }
    ensure!(failed.is_empty(), "setup failed for {}", failed.join(", "));
    Ok(())
}

fn run_script(cfg: &Config, e: &Env, exe: &Path) -> Result<bool> {
    let mut cmd = Command::new("bash");
    cmd.arg(e.script()).current_dir(&e.dir).env("EFX", exe);
    // Nested `efx` calls in the script see the same configuration.
    if cfg.loaded {
        cmd.env("ECOFLUX_CONFIG", &cfg.path);
    }
    let status = cmd.status().with_context(|| format!("running {}", e.script().display()))?;
    Ok(status.success())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn description_skips_shebang_and_blank_comments() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("setup.sh"), "#!/usr/bin/env bash\n#\n# Julia project for Omniscape.\n# more\n")
            .unwrap();
        let e = Env { name: "x".into(), dir: dir.path().into() };
        assert_eq!(e.description(), "Julia project for Omniscape.");
        assert_eq!(e.ready(), None);
        fs::write(dir.path().join(STAMP), "1700000000\nefx 0.1.0\n").unwrap();
        assert_eq!(e.ready(), Some(1_700_000_000));
    }
}
