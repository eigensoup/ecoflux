//! `efx exp init`: get an experiments checkout ready to run, for reproducing published results.
//!
//! Clones the experiments repository (at a tag, for a paper's exact version), checks that this
//! efx meets its `requires_efx`, builds its locked Python environment with `uv sync --locked`, and
//! points `experiments_dir` in the config at it. An existing checkout is adopted instead of cloned.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use crate::config::{self, Config};
use crate::exp::{git, registry};

pub const DEFAULT_URL: &str = "https://github.com/eigensoup/ecoflux-experiments";

pub struct InitArgs {
    pub dir: PathBuf,
    pub tag: Option<String>,
    pub url: String,
    pub no_sync: bool,
}

pub fn init(cfg: &Config, a: InitArgs) -> Result<()> {
    let dir = std::path::absolute(&a.dir)?;
    if dir.exists() {
        ensure!(
            dir.join("experiments.toml").is_file(),
            "{} exists and is not an experiments checkout (no experiments.toml)",
            dir.display()
        );
        if let Some(t) = &a.tag {
            bail!("{} already exists; to move it to {t}: git -C {} checkout {t}", dir.display(), dir.display());
        }
        eprintln!("using the existing checkout {}", dir.display());
    } else {
        clone(&a.url, a.tag.as_deref(), &dir)?;
    }
    // Parses the registry and enforces requires_efx before anything else is installed.
    let reg = registry(&dir)?;
    if !a.no_sync {
        run(Command::new("uv").args(["sync", "--locked", "--project"]).arg(&dir), "uv sync --locked")
            .context("installing the experiments' Python environment (is uv installed? https://docs.astral.sh/uv/)")?;
    }
    config::set_experiments_dir(&cfg.path, &dir)?;
    if std::env::var_os("ECOFLUX_EXPERIMENTS").is_some() {
        eprintln!("note: $ECOFLUX_EXPERIMENTS is set and overrides experiments_dir");
    }

    let at = git(&dir, &["describe", "--tags", "--always", "--dirty"]).unwrap_or_else(|| "?".into());
    println!("experiments: {} ({at}), {} registered", dir.display(), reg.len());
    println!("config:      experiments_dir set in {}", cfg.path.display());
    println!();
    println!("next:");
    println!("  efx data list            # inputs; `efx data fetch --all` downloads what can be");
    println!("  efx env setup --all      # EcoScape and Omniscape, for the baseline comparisons");
    println!("  efx exp list             # then `efx exp run <name>`");
    Ok(())
}

fn clone(url: &str, tag: Option<&str>, dir: &Path) -> Result<()> {
    let mut cmd = Command::new("git");
    cmd.args(["-c", "advice.detachedHead=false", "clone", "--quiet"]);
    if let Some(t) = tag {
        cmd.args(["--branch", t]);
    }
    cmd.arg(url).arg(dir);
    eprintln!("cloning {url}{} into {}", tag.map(|t| format!(" at {t}")).unwrap_or_default(), dir.display());
    run(&mut cmd, "git clone").context("cloning the experiments repository (check --url and --tag)")
}

fn run(cmd: &mut Command, what: &str) -> Result<()> {
    let status = cmd.status().with_context(|| format!("starting {what}"))?;
    ensure!(status.success(), "{what} failed ({status})");
    Ok(())
}
