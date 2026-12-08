//! Experiments: run registered scripts as recorded, repeatable runs, and inspect them.
//!
//! The registry is `experiments.toml` in the experiments checkout (`experiments_dir`). A run lives in
//! `<runs_dir>/<experiment>/<id>/`:
//!
//! - `run.toml`: what was run (resolved command lines, parameters, git commit, input checksums);
//! - `status.toml`: live state, rewritten by the supervisor (step, heartbeat, exit codes);
//! - `log.txt`: everything the steps print;
//! - `out/`: the working directory and `$ECOFLUX_OUT`, where results go;
//! - `progress`: optional `done total time message`, written by `ecoqs.out.progress`;
//! - `outputs.toml`: size and SHA-256 of every file in `out/` when the run ended;
//! - `git.diff`: uncommitted changes in the experiments checkout, if any.
//!
//! Runs are detached: a supervisor process in its own session runs the steps, so a run survives
//! the terminal closing. `efx exp stop` asks it to interrupt the current step.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::data::{self, human};

const DEFAULT_PYTHON: [&str; 7] = ["uv", "run", "--frozen", "--project", "{repo}", "python", "-u"];

// ---------------------------------------------------------------------------------------------
// Registry

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct Registry {
    /// efx versions this registry works with, as a semver requirement (e.g. ">=0.3, <0.4").
    requires_efx: Option<String>,
    #[serde(default)]
    defaults: Defaults,
    #[serde(default)]
    vars: BTreeMap<String, String>,
    #[serde(default)]
    experiment: Vec<Spec>,
}

impl Registry {
    /// Number of registered experiments.
    pub(crate) fn len(&self) -> usize {
        self.experiment.len()
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Defaults {
    python: Option<Vec<String>>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    nice: i32,
}

#[derive(Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
struct Spec {
    name: String,
    #[serde(default)]
    description: String,
    script: String,
    #[serde(default)]
    args: Vec<String>,
    /// Defaults for `{name}` placeholders; `--set name=value` overrides them.
    #[serde(default)]
    params: BTreeMap<String, String>,
    /// Parameters holding comma-separated lists: one step per combination of their values.
    #[serde(default)]
    foreach: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    /// Also copy each step's standard output to this file in `out/`.
    stdout: Option<String>,
    /// Per-step limit, e.g. "40m"; the step gets SIGINT, then SIGKILL a minute later.
    timeout: Option<String>,
    /// Pause between steps, e.g. "2m".
    cooldown: Option<String>,
    /// Steps run after all others succeed (e.g. a summary), with the full parameters.
    #[serde(default)]
    then: Vec<Then>,
    /// Continue with the next step when one fails.
    #[serde(default)]
    keep_going: bool,
    /// Datasets used without a `{data:...}` placeholder (found next to another one, say).
    #[serde(default)]
    inputs: Vec<String>,
    /// Niceness of this experiment's steps, overriding `[defaults] nice` (e.g. 0 for timing runs).
    nice: Option<i32>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Then {
    script: String,
    #[serde(default)]
    args: Vec<String>,
    stdout: Option<String>,
}

pub(crate) fn repo(cfg: &Config) -> Result<PathBuf> {
    match &cfg.experiments_dir {
        Some(d) => Ok(d.clone()),
        None => {
            bail!("set experiments_dir in {} (or $ECOFLUX_EXPERIMENTS) to the experiments checkout", cfg.path.display())
        }
    }
}

pub(crate) fn registry(repo: &Path) -> Result<Registry> {
    let p = repo.join("experiments.toml");
    let text = fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
    let r: Registry = toml::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
    if let Some(req) = &r.requires_efx {
        check_efx(req, env!("CARGO_PKG_VERSION")).with_context(|| p.display().to_string())?;
    }
    let mut names = BTreeSet::new();
    for e in &r.experiment {
        ensure!(names.insert(&e.name), "{}: experiment `{}` is defined twice", p.display(), e.name);
        ensure!(
            !e.name.is_empty() && !e.name.contains(['/', '.']),
            "{}: bad experiment name `{}`",
            p.display(),
            e.name
        );
        for f in &e.foreach {
            ensure!(e.params.contains_key(f), "{}: {}: foreach `{f}` has no default in params", p.display(), e.name);
        }
    }
    Ok(r)
}

/// Fails unless `version` (this efx) meets the registry's `requires_efx`.
fn check_efx(req: &str, version: &str) -> Result<()> {
    let r = semver::VersionReq::parse(req)
        .with_context(|| format!("requires_efx = \"{req}\" is not a semver requirement"))?;
    let v = semver::Version::parse(version)?;
    ensure!(
        r.matches(&v),
        "these experiments need efx {req}, and this is efx {v}: uv tool install 'ecoflux-cli{}'",
        req.replace(' ', "")
    );
    Ok(())
}

/// A registered experiment, or an ad hoc one for a script path (`scripts/exp_foo.py`).
fn find_spec(reg: &Registry, repo: &Path, name: &str) -> Result<Spec> {
    if let Some(s) = reg.experiment.iter().find(|e| e.name == name) {
        return Ok(s.clone());
    }
    if name.ends_with(".py") {
        let rel = Path::new(name);
        let rel =
            if rel.is_absolute() { rel.strip_prefix(repo).unwrap_or(rel).to_path_buf() } else { rel.to_path_buf() };
        ensure!(repo.join(&rel).is_file(), "no script {}", repo.join(&rel).display());
        let stem = rel.file_stem().unwrap().to_string_lossy().replace('_', "-");
        return Ok(Spec {
            name: format!("adhoc-{stem}"),
            script: rel.to_string_lossy().into_owned(),
            ..Default::default()
        });
    }
    bail!("no experiment `{name}`; see `efx exp list`, or give a script path such as scripts/exp_foo.py")
}

pub fn list(cfg: &Config) -> Result<()> {
    let repo = repo(cfg)?;
    let reg = registry(&repo)?;
    let runs = all_runs(cfg);
    println!("registry: {}", repo.join("experiments.toml").display());
    println!("runs:     {}", cfg.runs_dir.display());
    println!("{:<22} {:>4}  {:<10} description", "experiment", "runs", "last");
    for e in &reg.experiment {
        let mine: Vec<_> = runs.iter().filter(|r| r.experiment == e.name).collect();
        let last = mine.last().map(|r| r.state.clone()).unwrap_or_else(|| "-".into());
        println!("{:<22} {:>4}  {:<10} {}", e.name, mine.len(), last, e.description);
        let p: Vec<_> = e
            .params
            .iter()
            .map(|(k, v)| format!("{k}={}{}", short(v, 40), if e.foreach.contains(k) { " (each)" } else { "" }))
            .collect();
        if !p.is_empty() {
            println!("{:<22}        {}", "", p.join("  "));
        }
    }
    let adhoc: BTreeSet<_> =
        runs.iter().filter(|r| r.experiment.starts_with("adhoc-")).map(|r| &r.experiment).collect();
    if !adhoc.is_empty() {
        println!("ad hoc: {}", adhoc.into_iter().cloned().collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

fn short(s: &str, n: usize) -> String {
    if s.chars().count() <= n { s.into() } else { format!("{}…", s.chars().take(n).collect::<String>()) }
}

// ---------------------------------------------------------------------------------------------
// Resolving a spec into steps

struct Ctx<'a> {
    cfg: &'a Config,
    repo: &'a Path,
    run_dir: &'a Path,
    vars: &'a BTreeMap<String, String>,
    params: &'a BTreeMap<String, String>,
    inputs: BTreeSet<String>,
}

impl Ctx<'_> {
    fn expand(&mut self, s: &str) -> Result<String> {
        self.expand_depth(s, 0)
    }

    fn expand_depth(&mut self, s: &str, depth: usize) -> Result<String> {
        ensure!(depth < 16, "placeholders nest too deeply in `{s}`");
        let mut out = String::new();
        let mut rest = s;
        while let Some(i) = rest.find('{') {
            out.push_str(&rest[..i]);
            let Some(j) = rest[i..].find('}') else { bail!("unclosed `{{` in `{s}`") };
            let key = &rest[i + 1..i + j];
            let val = match key {
                "repo" => self.repo.display().to_string(),
                "run" => self.run_dir.display().to_string(),
                "out" => self.run_dir.join("out").display().to_string(),
                "data" => self.cfg.data_root.display().to_string(),
                k if k.starts_with("data:") => {
                    let d = self.cfg.dataset(&k[5..])?;
                    self.inputs.insert(d.name.clone());
                    self.cfg.dir(d).display().to_string()
                }
                k if self.params.contains_key(k) => self.params[k].clone(),
                k if self.vars.contains_key(k) => {
                    let v = self.vars[k].clone();
                    self.expand_depth(&v, depth + 1)?
                }
                k => bail!("unknown placeholder `{{{k}}}` in `{s}`"),
            };
            out.push_str(&val);
            rest = &rest[i + j + 1..];
        }
        out.push_str(rest);
        Ok(out)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct Step {
    label: String,
    argv: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    stdout: Option<String>,
}

struct Plan {
    steps: Vec<Step>,
    inputs: BTreeSet<String>,
}

#[allow(clippy::too_many_arguments)]
fn plan(
    cfg: &Config,
    reg: &Registry,
    repo: &Path,
    spec: &Spec,
    params: &BTreeMap<String, String>,
    extra: &[String],
    run_dir: &Path,
) -> Result<Plan> {
    let python: Vec<String> =
        reg.defaults.python.clone().unwrap_or_else(|| DEFAULT_PYTHON.iter().map(|s| s.to_string()).collect());
    // Cartesian product of the foreach parameters.
    let mut combos: Vec<Vec<(String, String)>> = vec![vec![]];
    for k in &spec.foreach {
        let values: Vec<&str> = params[k].split(',').map(str::trim).filter(|v| !v.is_empty()).collect();
        ensure!(!values.is_empty(), "parameter `{k}` is empty");
        combos = combos
            .into_iter()
            .flat_map(|c| values.iter().map(move |v| [c.clone(), vec![(k.clone(), v.to_string())]].concat()))
            .collect();
    }
    let mut steps = Vec::new();
    let mut inputs: BTreeSet<String> = spec.inputs.iter().cloned().collect();
    let mut make = |label: String,
                    script: &str,
                    args: &[String],
                    stdout: Option<&String>,
                    p: &BTreeMap<String, String>|
     -> Result<Step> {
        let mut ctx = Ctx { cfg, repo, run_dir, vars: &reg.vars, params: p, inputs: BTreeSet::new() };
        let mut argv = Vec::new();
        for a in &python {
            argv.push(ctx.expand(a)?);
        }
        argv.push(repo.join(script).display().to_string());
        for a in args.iter().chain(extra) {
            argv.push(ctx.expand(a)?);
        }
        let mut env = BTreeMap::new();
        for (k, v) in reg.defaults.env.iter().chain(&spec.env) {
            env.insert(k.clone(), ctx.expand(v)?);
        }
        let stdout = stdout.map(|s| ctx.expand(s)).transpose()?;
        inputs.extend(ctx.inputs);
        Ok(Step { label, argv, env, stdout })
    };
    for combo in &combos {
        let mut p = params.clone();
        p.extend(combo.iter().cloned());
        let label = if combo.is_empty() {
            spec.name.clone()
        } else {
            combo.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
        };
        steps.push(make(label, &spec.script, &spec.args, spec.stdout.as_ref(), &p)?);
    }
    for t in &spec.then {
        let label = format!("then {}", Path::new(&t.script).file_name().unwrap_or_default().to_string_lossy());
        steps.push(make(label, &t.script, &t.args, t.stdout.as_ref(), params)?);
    }
    Ok(Plan { steps, inputs })
}

// ---------------------------------------------------------------------------------------------
// Records

#[derive(Serialize, Deserialize)]
struct Git {
    commit: String,
    branch: String,
    dirty: bool,
    #[serde(default)]
    untracked: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Input {
    dataset: String,
    status: String,
    dir: String,
    /// SHA-256 of the dataset's files as last verified (`efx data verify`), by path.
    #[serde(default)]
    sha256: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize)]
struct RunRecord {
    id: String,
    experiment: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    note: String,
    created_unix: u64,
    created: String,
    host: String,
    ecoflux_version: String,
    /// The `efx` command line that started the run.
    invoked: Vec<String>,
    repo: String,
    git: Option<Git>,
    uv_lock_sha256: Option<String>,
    params: BTreeMap<String, String>,
    #[serde(default)]
    extra_args: Vec<String>,
    nice: i32,
    timeout_seconds: Option<u64>,
    cooldown_seconds: u64,
    keep_going: bool,
    #[serde(default)]
    rerun_of: Option<String>,
    #[serde(default)]
    inputs: Vec<Input>,
    #[serde(rename = "step")]
    steps: Vec<Step>,
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct StepResult {
    label: String,
    outcome: String,
    exit_code: Option<i32>,
    seconds: f64,
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct Status {
    /// queued, running, succeeded, failed, timeout, stopped.
    state: String,
    supervisor_pid: Option<u32>,
    child_pid: Option<u32>,
    step: usize,
    steps: usize,
    label: String,
    started_unix: Option<u64>,
    updated_unix: u64,
    finished_unix: Option<u64>,
    #[serde(default, rename = "result")]
    results: Vec<StepResult>,
}

fn write_toml<T: Serialize>(path: &Path, v: &T) -> Result<()> {
    let tmp = path.with_extension("toml.tmp");
    fs::write(&tmp, toml::to_string(v)?)?;
    fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))
}

fn read_toml<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Local time as `YYYY-MM-DD HH:MM:SS`.
pub(crate) fn local(t: u64) -> String {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let secs = t as libc::time_t;
    if unsafe { libc::localtime_r(&secs, &mut tm) }.is_null() {
        return t.to_string();
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

fn duration(s: u64) -> String {
    match s {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m{:02}s", s / 60, s % 60),
        s => format!("{}h{:02}m", s / 3600, (s % 3600) / 60),
    }
}

/// Parses "90s", "40m", "2h", "1h30m", or plain seconds.
fn parse_duration(s: &str) -> Result<u64> {
    let mut total = 0u64;
    let mut num = String::new();
    for c in s.trim().chars() {
        if c.is_ascii_digit() {
            num.push(c);
            continue;
        }
        let n: u64 = num.parse().with_context(|| format!("bad duration `{s}`"))?;
        total += n * match c {
            's' => 1,
            'm' => 60,
            'h' => 3600,
            'd' => 86400,
            _ => bail!("bad duration `{s}` (use s, m, h, d)"),
        };
        num.clear();
    }
    if !num.is_empty() {
        total += num.parse::<u64>().with_context(|| format!("bad duration `{s}`"))?;
    }
    Ok(total)
}

fn alive(pid: Option<u32>) -> bool {
    pid.is_some_and(|p| unsafe { libc::kill(p as libc::pid_t, 0) } == 0)
}

pub(crate) fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let o = Command::new("git").arg("-C").arg(repo).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim_end().to_string())
}

fn hostname() -> String {
    let mut buf = [0u8; 256];
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0 {
        let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        return String::from_utf8_lossy(&buf[..n]).into_owned();
    }
    "unknown".into()
}

// ---------------------------------------------------------------------------------------------
// Starting runs

pub struct RunArgs {
    pub name: String,
    pub set: Vec<String>,
    pub extra: Vec<String>,
    pub follow: bool,
    pub nice: Option<i32>,
    pub timeout: Option<String>,
    pub note: Option<String>,
    pub force: bool,
    pub dry_run: bool,
}

pub fn run(cfg: &Config, a: RunArgs) -> Result<()> {
    start(cfg, a, None)
}

fn start(cfg: &Config, a: RunArgs, rerun_of: Option<String>) -> Result<()> {
    let repo = repo(cfg)?;
    let reg = registry(&repo)?;
    let spec = find_spec(&reg, &repo, &a.name)?;
    let mut params = spec.params.clone();
    for kv in &a.set {
        let Some((k, v)) = kv.split_once('=') else { bail!("--set expects key=value, got `{kv}`") };
        ensure!(
            params.contains_key(k),
            "`{}` has no parameter `{k}` (has: {})",
            spec.name,
            params.keys().cloned().collect::<Vec<_>>().join(", ")
        );
        params.insert(k.into(), v.into());
    }

    // Run id: local start time, made unique within the experiment.
    let t = now();
    let stamp: String = local(t).chars().filter(|c| c.is_ascii_digit()).collect();
    let base = format!("{}-{}", &stamp[..8], &stamp[8..]);
    let exp_dir = cfg.runs_dir.join(&spec.name);
    let mut id = base.clone();
    let mut k = 2;
    while exp_dir.join(&id).exists() {
        id = format!("{base}-{k}");
        k += 1;
    }
    let run_dir = exp_dir.join(&id);

    let plan = plan(cfg, &reg, &repo, &spec, &params, &a.extra, &run_dir)?;
    let mut inputs = Vec::new();
    for name in &plan.inputs {
        let d = cfg.dataset(name)?;
        let status = data::dataset_status(cfg, d);
        ensure!(
            status == "ok" || a.force,
            "input dataset `{name}` is {status}; run `efx data fetch {name}` (or pass --force)"
        );
        inputs.push(Input {
            dataset: name.clone(),
            status: status.into(),
            dir: cfg.dir(d).display().to_string(),
            sha256: data::recorded_hashes(cfg, &cfg.dir(d))?,
        });
    }
    let timeout = a.timeout.as_deref().or(spec.timeout.as_deref()).map(parse_duration).transpose()?;
    let cooldown = spec.cooldown.as_deref().map(parse_duration).transpose()?.unwrap_or(0);
    let nice = a.nice.or(spec.nice).unwrap_or(reg.defaults.nice);

    if a.dry_run {
        println!("{} ({} step{})", spec.name, plan.steps.len(), if plan.steps.len() == 1 { "" } else { "s" });
        println!("inputs: {}", plan.inputs.iter().cloned().collect::<Vec<_>>().join(", "));
        for s in &plan.steps {
            println!("  [{}] {}", s.label, s.argv.join(" "));
        }
        return Ok(());
    }

    let git_info = git(&repo, &["rev-parse", "HEAD"]).map(|commit| {
        let porcelain = git(&repo, &["status", "--porcelain"]).unwrap_or_default();
        Git {
            commit,
            branch: git(&repo, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_default(),
            dirty: porcelain.lines().any(|l| !l.starts_with("??")),
            untracked: porcelain.lines().filter_map(|l| l.strip_prefix("?? ")).map(String::from).collect(),
        }
    });
    fs::create_dir_all(run_dir.join("out"))?;
    if let Some(g) = &git_info {
        if g.dirty {
            let diff = git(&repo, &["diff", "HEAD"]).unwrap_or_default();
            fs::write(run_dir.join("git.diff"), diff + "\n")?;
            eprintln!("note: the experiments checkout has uncommitted changes; saved them to git.diff");
        }
    } else {
        eprintln!("note: {} is not a git checkout, so the code version is not recorded", repo.display());
    }
    let lock = repo.join("uv.lock");
    let record = RunRecord {
        id: id.clone(),
        experiment: spec.name.clone(),
        description: spec.description.clone(),
        note: a.note.unwrap_or_default(),
        created_unix: t,
        created: local(t),
        host: hostname(),
        ecoflux_version: env!("CARGO_PKG_VERSION").into(),
        invoked: std::env::args().collect(),
        repo: repo.display().to_string(),
        git: git_info,
        uv_lock_sha256: lock.is_file().then(|| data::hash_file(&lock, false).map(|h| h.0)).transpose()?,
        params,
        extra_args: a.extra,
        nice,
        timeout_seconds: timeout,
        cooldown_seconds: cooldown,
        keep_going: spec.keep_going,
        rerun_of,
        inputs,
        steps: plan.steps,
    };
    write_toml(&run_dir.join("run.toml"), &record)?;
    write_toml(
        &run_dir.join("status.toml"),
        &Status { state: "queued".into(), steps: record.steps.len(), updated_unix: now(), ..Default::default() },
    )?;
    spawn_supervisor(&run_dir)?;
    let reference = format!("{}/{}", spec.name, id);
    println!("started {reference}");
    println!("  {}", run_dir.display());
    if a.follow {
        follow(&run_dir)
    } else {
        println!("  efx exp show {reference}    efx exp log -f {reference}    efx exp stop {reference}");
        Ok(())
    }
}

/// Starts `efx exp supervise <run_dir>` in its own session (no terminal, no SIGHUP). On macOS it
/// runs under `caffeinate -i` so the machine does not idle-sleep mid-run.
fn spawn_supervisor(run_dir: &Path) -> Result<()> {
    let exe = std::env::current_exe()?;
    let mut cmd = if cfg!(target_os = "macos") && Path::new("/usr/bin/caffeinate").exists() {
        let mut c = Command::new("/usr/bin/caffeinate");
        c.arg("-i").arg(&exe);
        c
    } else {
        Command::new(&exe)
    };
    let log = File::create(run_dir.join("supervisor.log"))?;
    cmd.arg("exp").arg("supervise").arg(run_dir).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    cmd.spawn().context("starting the run supervisor")?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Supervising

pub fn supervise(run_dir: &Path) -> Result<()> {
    let rec: RunRecord = read_toml(&run_dir.join("run.toml"))?;
    let status_path = run_dir.join("status.toml");
    let mut st: Status = read_toml(&status_path)?;
    st.state = "running".into();
    st.supervisor_pid = Some(std::process::id());
    st.started_unix = Some(now());
    st.steps = rec.steps.len();
    let out = run_dir.join("out");
    let log = Arc::new(Mutex::new(OpenOptions::new().create(true).append(true).open(run_dir.join("log.txt"))?));
    let say = |s: &str| {
        let _ = writeln!(log.lock().unwrap(), "{s}");
    };
    let stop_file = run_dir.join("stop");
    let n_main = rec.steps.iter().filter(|s| !s.label.starts_with("then ")).count();
    let mut failed = false;
    let mut final_state = "succeeded";

    for (i, step) in rec.steps.iter().enumerate() {
        if step.label.starts_with("then ") && failed {
            st.results.push(StepResult { label: step.label.clone(), outcome: "skipped".into(), ..Default::default() });
            continue;
        }
        if stop_file.exists() {
            final_state = "stopped";
            break;
        }
        st.step = i + 1;
        st.label = step.label.clone();
        st.updated_unix = now();
        write_toml(&status_path, &st)?;
        say(&format!("\n=== [{}/{}] {} ({})", i + 1, rec.steps.len(), step.label, local(now())));
        say(&format!("$ {}", step.argv.join(" ")));

        let t0 = Instant::now();
        let (outcome, code) = match run_step(&rec, step, &out, run_dir, &log, &mut st, &status_path) {
            Ok(r) => r,
            Err(e) => {
                say(&format!("error: {e:#}"));
                ("failed".to_string(), None)
            }
        };
        let secs = t0.elapsed().as_secs_f64();
        say(&format!("=== {} {} after {}", step.label, outcome, duration(secs as u64)));
        st.child_pid = None;
        st.results.push(StepResult {
            label: step.label.clone(),
            outcome: outcome.clone(),
            exit_code: code,
            seconds: secs,
        });
        st.updated_unix = now();
        write_toml(&status_path, &st)?;
        if outcome != "succeeded" {
            failed = true;
            final_state = match outcome.as_str() {
                "stopped" => "stopped",
                "timeout" => "timeout",
                _ => "failed",
            };
            if final_state == "stopped" || !rec.keep_going {
                break;
            }
        }
        // Cool down between main steps, waking early on a stop request.
        if i + 1 < n_main && rec.cooldown_seconds > 0 {
            say(&format!("cooldown {}", duration(rec.cooldown_seconds)));
            let until = Instant::now() + Duration::from_secs(rec.cooldown_seconds);
            while Instant::now() < until && !stop_file.exists() {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    }
    if failed && final_state == "succeeded" {
        final_state = "failed";
    }
    write_outputs(run_dir)?;
    st.state = final_state.into();
    st.finished_unix = Some(now());
    st.updated_unix = now();
    write_toml(&status_path, &st)?;
    say(&format!("\n=== run {final_state} ({})", local(now())));
    Ok(())
}

fn run_step(
    rec: &RunRecord,
    step: &Step,
    out: &Path,
    run_dir: &Path,
    log: &Arc<Mutex<File>>,
    st: &mut Status,
    status_path: &Path,
) -> Result<(String, Option<i32>)> {
    let mut argv = step.argv.clone();
    if rec.nice > 0 {
        argv.splice(0..0, ["nice".to_string(), "-n".into(), rec.nice.to_string()]);
    }
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .envs(&step.env)
        .env("ECOFLUX_OUT", out)
        .env("ECOFLUX_RUN", run_dir)
        .env("PYTHONUNBUFFERED", "1")
        .current_dir(out)
        .stdin(Stdio::null())
        .stderr(log.lock().unwrap().try_clone()?)
        .process_group(0);
    let tee = step.stdout.as_ref().map(|name| out.join(name));
    if tee.is_some() {
        cmd.stdout(Stdio::piped());
    } else {
        cmd.stdout(log.lock().unwrap().try_clone()?);
    }
    let mut child = cmd.spawn().with_context(|| format!("starting {}", argv[0]))?;
    let pid = child.id();
    st.child_pid = Some(pid);
    write_toml(status_path, st)?;

    let copier = match (tee, child.stdout.take()) {
        (Some(path), Some(mut pipe)) => {
            let log = Arc::clone(log);
            Some(std::thread::spawn(move || -> Result<()> {
                let mut f = File::create(path)?;
                let mut buf = [0u8; 64 << 10];
                loop {
                    let n = pipe.read(&mut buf)?;
                    if n == 0 {
                        return Ok(());
                    }
                    f.write_all(&buf[..n])?;
                    log.lock().unwrap().write_all(&buf[..n])?;
                }
            }))
        }
        _ => None,
    };

    let started = Instant::now();
    let stop_file = run_dir.join("stop");
    let mut interrupted: Option<(&str, Instant)> = None;
    let mut beat = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        let reason = if stop_file.exists() {
            Some("stopped")
        } else if rec.timeout_seconds.is_some_and(|t| started.elapsed().as_secs() >= t) {
            Some("timeout")
        } else {
            None
        };
        match (reason, interrupted) {
            (Some(r), None) => {
                unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGINT) };
                let _ = writeln!(log.lock().unwrap(), "--- {r}: sent SIGINT");
                interrupted = Some((r, Instant::now()));
            }
            (_, Some((_, at))) if at.elapsed() > Duration::from_secs(60) => {
                unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGKILL) };
            }
            _ => {}
        }
        if beat.elapsed() > Duration::from_secs(10) {
            st.updated_unix = now();
            write_toml(status_path, st)?;
            beat = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    if let Some(h) = copier {
        h.join().map_err(|_| anyhow::anyhow!("stdout copier panicked"))??;
    }
    let outcome = match interrupted {
        Some((r, _)) => r.to_string(),
        None if status.success() => "succeeded".into(),
        None => "failed".into(),
    };
    Ok((outcome, status.code()))
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
struct OutFile {
    size: u64,
    sha256: String,
}

fn out_files(dir: &Path, rel: &Path, acc: &mut Vec<(PathBuf, fs::Metadata)>) {
    for e in fs::read_dir(dir.join(rel)).into_iter().flatten().flatten() {
        let r = rel.join(e.file_name());
        let Ok(m) = e.metadata() else { continue };
        if m.is_dir() {
            out_files(dir, &r, acc);
        } else {
            acc.push((r, m));
        }
    }
}

fn hash_outputs(run_dir: &Path) -> Result<BTreeMap<String, OutFile>> {
    let out = run_dir.join("out");
    let mut files = Vec::new();
    out_files(&out, Path::new(""), &mut files);
    let mut m = BTreeMap::new();
    for (rel, meta) in files {
        let (sha256, _) = data::hash_file(&out.join(&rel), false)?;
        m.insert(rel.to_string_lossy().into_owned(), OutFile { size: meta.len(), sha256 });
    }
    Ok(m)
}

#[derive(Serialize, Deserialize)]
struct Outputs {
    files: BTreeMap<String, OutFile>,
}

fn write_outputs(run_dir: &Path) -> Result<()> {
    write_toml(&run_dir.join("outputs.toml"), &Outputs { files: hash_outputs(run_dir)? })
}

// ---------------------------------------------------------------------------------------------
// Inspecting runs

struct RunInfo {
    dir: PathBuf,
    id: String,
    experiment: String,
    created_unix: u64,
    state: String,
    status: Status,
}

/// The state shown to people: a `running` run whose supervisor is gone has died.
fn effective_state(st: &Status) -> String {
    match st.state.as_str() {
        "running" | "queued" if !alive(st.supervisor_pid) && now().saturating_sub(st.updated_unix) > 30 => {
            "died".into()
        }
        s => s.into(),
    }
}

fn all_runs(cfg: &Config) -> Vec<RunInfo> {
    let mut out = Vec::new();
    for e in fs::read_dir(&cfg.runs_dir).into_iter().flatten().flatten() {
        for r in fs::read_dir(e.path()).into_iter().flatten().flatten() {
            let dir = r.path();
            let Ok(rec) = read_toml::<RunRecord>(&dir.join("run.toml")) else { continue };
            let status: Status = read_toml(&dir.join("status.toml")).unwrap_or_default();
            out.push(RunInfo {
                id: rec.id,
                experiment: rec.experiment,
                created_unix: rec.created_unix,
                state: effective_state(&status),
                status,
                dir,
            });
        }
    }
    out.sort_by(|a, b| (a.created_unix, &a.id).cmp(&(b.created_unix, &b.id)));
    out
}

/// Resolves `latest`, `<experiment>` (its latest run), `<experiment>/<id>`, or a unique id prefix.
fn find_run(cfg: &Config, r: &str) -> Result<PathBuf> {
    let runs = all_runs(cfg);
    if r == "latest" || r == "last" {
        return runs.last().map(|x| x.dir.clone()).context("no runs yet");
    }
    if let Some((e, id)) = r.split_once('/') {
        let hits: Vec<_> = runs.iter().filter(|x| x.experiment == e && x.id.starts_with(id)).collect();
        return match hits.as_slice() {
            [one] => Ok(one.dir.clone()),
            [] => bail!("no run {r}"),
            _ => bail!("{r} is ambiguous"),
        };
    }
    if let Some(x) = runs.iter().rev().find(|x| x.experiment == r) {
        return Ok(x.dir.clone());
    }
    let hits: Vec<_> = runs.iter().filter(|x| x.id.starts_with(r)).collect();
    match hits.as_slice() {
        [one] => Ok(one.dir.clone()),
        [] => bail!("no run or experiment `{r}` (see `efx exp runs`)"),
        many => bail!(
            "`{r}` matches {} runs: {}",
            many.len(),
            many.iter().map(|x| format!("{}/{}", x.experiment, x.id)).collect::<Vec<_>>().join(", ")
        ),
    }
}

fn progress_text(run_dir: &Path) -> Option<String> {
    let t = fs::read_to_string(run_dir.join("progress")).ok()?;
    let mut it = t.trim().splitn(4, ' ');
    let done: f64 = it.next()?.parse().ok()?;
    let total: f64 = it.next()?.parse().ok()?;
    let at: u64 = it.next()?.parse().ok()?;
    let msg = it.next().unwrap_or("");
    let pct = if total > 0.0 { 100.0 * done / total } else { 0.0 };
    Some(format!("{done}/{total} ({pct:.0}%) {msg}  [{} ago]", duration(now().saturating_sub(at))))
}

pub fn runs(cfg: &Config, experiment: Option<&str>, limit: usize) -> Result<()> {
    let all = all_runs(cfg);
    let rows: Vec<_> = all.iter().filter(|r| experiment.is_none_or(|e| r.experiment == e)).collect();
    if rows.is_empty() {
        println!("no runs in {}", cfg.runs_dir.display());
        return Ok(());
    }
    println!("{:<40} {:<10} {:>7}  {:<19} {:>8}  current step", "run", "state", "step", "started", "time");
    for r in rows.iter().skip(rows.len().saturating_sub(limit)) {
        let s = &r.status;
        let end = s.finished_unix.unwrap_or_else(now);
        let took = s.started_unix.map(|t| duration(end.saturating_sub(t))).unwrap_or_default();
        let current = if r.state == "running" {
            progress_text(&r.dir).map(|p| format!("{}: {p}", s.label)).unwrap_or_else(|| s.label.clone())
        } else {
            String::new()
        };
        println!(
            "{:<40} {:<10} {:>7}  {:<19} {:>8}  {}",
            format!("{}/{}", r.experiment, r.id),
            r.state,
            format!("{}/{}", s.step, s.steps),
            local(r.created_unix),
            took,
            current
        );
    }
    Ok(())
}

pub fn show(cfg: &Config, r: &str, lines: usize) -> Result<()> {
    let dir = find_run(cfg, r)?;
    let rec: RunRecord = read_toml(&dir.join("run.toml"))?;
    let st: Status = read_toml(&dir.join("status.toml")).unwrap_or_default();
    let state = effective_state(&st);
    println!("{}/{}  {}", rec.experiment, rec.id, state);
    println!("  dir       {}", dir.display());
    if !rec.note.is_empty() {
        println!("  note      {}", rec.note);
    }
    println!("  started   {} on {}", rec.created, rec.host);
    if let Some(s) = st.started_unix {
        let end = st.finished_unix.unwrap_or_else(now);
        println!(
            "  time      {}{}",
            duration(end.saturating_sub(s)),
            if st.finished_unix.is_none() {
                format!(", heartbeat {} ago", duration(now().saturating_sub(st.updated_unix)))
            } else {
                String::new()
            }
        );
    }
    match &rec.git {
        Some(g) => println!(
            "  code      {} ({}){}",
            &g.commit[..g.commit.len().min(12)],
            g.branch,
            if g.dirty { " + uncommitted changes (git.diff)" } else { "" }
        ),
        None => println!("  code      not a git checkout"),
    }
    if !rec.params.is_empty() {
        println!("  params    {}", rec.params.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("  "));
    }
    if !rec.inputs.is_empty() {
        println!(
            "  inputs    {}",
            rec.inputs
                .iter()
                .map(|i| format!("{} ({} files hashed)", i.dataset, i.sha256.len()))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!(
        "  steps     {}/{}{}",
        st.step,
        st.steps,
        if st.label.is_empty() { String::new() } else { format!(": {}", st.label) }
    );
    for res in &st.results {
        println!(
            "            {:<9} {:>8}  {}{}",
            res.outcome,
            duration(res.seconds as u64),
            res.label,
            res.exit_code.map(|c| if c != 0 { format!(" (exit {c})") } else { String::new() }).unwrap_or_default()
        );
    }
    if let Some(p) = progress_text(&dir) {
        println!("  progress  {p}");
    }

    let mut files = Vec::new();
    out_files(&dir.join("out"), Path::new(""), &mut files);
    files.sort_by_key(|(_, m)| std::cmp::Reverse(m.modified().ok()));
    let total: u64 = files.iter().map(|(_, m)| m.len()).sum();
    println!("  outputs   {} file(s), {} in out/ (newest first)", files.len(), human(total));
    for (rel, m) in files.iter().take(12) {
        let age = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| duration(now().saturating_sub(d.as_secs())))
            .unwrap_or_default();
        println!("            {:>10}  {:>8} ago  {}", human(m.len()), age, rel.display());
    }
    if files.len() > 12 {
        println!("            ... {} more", files.len() - 12);
    }
    if lines > 0 {
        println!("  log (last {lines} lines of log.txt):");
        for l in tail(&dir.join("log.txt"), lines)? {
            println!("    {l}");
        }
    }
    Ok(())
}

fn tail(path: &Path, n: usize) -> Result<Vec<String>> {
    let Ok(mut f) = File::open(path) else { return Ok(vec![]) };
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(64 * 1024)))?;
    let lines: Vec<String> = BufReader::new(f).lines().map_while(Result::ok).collect();
    Ok(lines[lines.len().saturating_sub(n)..].to_vec())
}

pub fn log(cfg: &Config, r: &str, follow_log: bool) -> Result<()> {
    let dir = find_run(cfg, r)?;
    if follow_log {
        return follow(&dir);
    }
    let mut f = File::open(dir.join("log.txt")).context("no log yet")?;
    std::io::copy(&mut f, &mut std::io::stdout().lock())?;
    Ok(())
}

/// Prints the log as it grows until the run ends.
fn follow(dir: &Path) -> Result<()> {
    let path = dir.join("log.txt");
    let mut pos = 0u64;
    let mut buf = Vec::new();
    loop {
        let st: Status = read_toml(&dir.join("status.toml")).unwrap_or_default();
        if let Ok(mut f) = File::open(&path) {
            f.seek(SeekFrom::Start(pos))?;
            buf.clear();
            f.read_to_end(&mut buf)?;
            pos += buf.len() as u64;
            std::io::stdout().write_all(&buf)?;
            std::io::stdout().flush()?;
        }
        let state = effective_state(&st);
        if !matches!(state.as_str(), "running" | "queued") && buf.is_empty() {
            eprintln!("[run {state}]");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

pub fn stop(cfg: &Config, r: &str) -> Result<()> {
    let dir = find_run(cfg, r)?;
    let st: Status = read_toml(&dir.join("status.toml"))?;
    let state = effective_state(&st);
    ensure!(matches!(state.as_str(), "running" | "queued"), "run is {state}, not running");
    fs::write(dir.join("stop"), format!("{}\n", local(now())))?;
    if !alive(st.supervisor_pid) {
        if let Some(pid) = st.child_pid {
            unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGINT) };
        }
    }
    println!("asked {} to stop; the current step gets SIGINT (SIGKILL after 60 s)", dir.display());
    Ok(())
}

pub fn verify(cfg: &Config, r: &str) -> Result<()> {
    let dir = find_run(cfg, r)?;
    let recorded: Outputs =
        read_toml(&dir.join("outputs.toml")).context("the run has not finished (no outputs.toml)")?;
    let now_files = hash_outputs(&dir)?;
    let mut bad = 0;
    for (k, v) in &recorded.files {
        match now_files.get(k) {
            Some(n) if n == v => {}
            Some(_) => {
                bad += 1;
                println!("changed  {k}");
            }
            None => {
                bad += 1;
                println!("missing  {k}");
            }
        }
    }
    for k in now_files.keys().filter(|k| !recorded.files.contains_key(*k)) {
        bad += 1;
        println!("new      {k}");
    }
    ensure!(bad == 0, "{bad} output file(s) differ from outputs.toml");
    println!("{} output file(s) match outputs.toml", recorded.files.len());
    Ok(())
}

pub fn rerun(cfg: &Config, r: &str, follow: bool) -> Result<()> {
    let dir = find_run(cfg, r)?;
    let rec: RunRecord = read_toml(&dir.join("run.toml"))?;
    let repo = repo(cfg)?;
    if let (Some(g), Some(head)) = (&rec.git, git(&repo, &["rev-parse", "HEAD"])) {
        if g.commit != head {
            eprintln!("note: code changed since that run ({} -> {})", &g.commit[..12], &head[..12.min(head.len())]);
        }
    }
    let name = if rec.experiment.starts_with("adhoc-") {
        rec.steps
            .first()
            .and_then(|s| s.argv.iter().find(|a| a.ends_with(".py")).cloned())
            .context("cannot find the script")?
    } else {
        rec.experiment.clone()
    };
    let a = RunArgs {
        name,
        set: rec.params.iter().map(|(k, v)| format!("{k}={v}")).collect(),
        extra: rec.extra_args,
        follow,
        nice: Some(rec.nice),
        timeout: rec.timeout_seconds.map(|t| t.to_string()),
        note: Some(format!("rerun of {}/{}", rec.experiment, rec.id)),
        force: false,
        dry_run: false,
    };
    start(cfg, a, Some(format!("{}/{}", rec.experiment, rec.id)))
}

pub fn path(cfg: &Config, r: Option<&str>) -> Result<()> {
    let p = match r {
        Some(r) => find_run(cfg, r)?,
        None => cfg.runs_dir.clone(),
    };
    println!("{}", p.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_efx() {
        assert!(check_efx(">=0.3, <0.4", "0.3.2").is_ok());
        let e = check_efx(">=0.3, <0.4", "0.4.0").unwrap_err().to_string();
        assert!(e.contains("uv tool install 'ecoflux-cli>=0.3,<0.4'"), "{e}");
        assert!(check_efx(">=0.3, <0.4", "0.2.0").is_err());
        assert!(check_efx("not a version", "0.3.0").is_err());
    }

    #[test]
    fn durations() {
        assert_eq!(parse_duration("40m").unwrap(), 2400);
        assert_eq!(parse_duration("1h30m").unwrap(), 5400);
        assert_eq!(parse_duration("90").unwrap(), 90);
        assert!(parse_duration("3x").is_err());
        assert_eq!(duration(3725), "1h02m");
    }

    #[test]
    fn foreach_makes_the_product_and_then_steps_follow() {
        let reg: Registry = toml::from_str(
            r#"
            [vars]
            ROOT = "{repo}/r"
            [[experiment]]
            name = "grid"
            script = "s.py"
            args = ["{ROOT}", "--theta", "{theta}", "--scale", "{scale}"]
            params = { theta = "1,2", scale = "0.5,1,2", tag = "x" }
            foreach = ["theta", "scale"]
            env = { TAG = "{tag}" }
            then = [{ script = "sum.py", args = ["{theta}"] }]
            "#,
        )
        .unwrap();
        let t = tempfile::tempdir().unwrap();
        let cfg = Config {
            path: t.path().join("c.toml"),
            loaded: false,
            data_root: t.path().into(),
            maps_dir: t.path().join("maps"),
            jobs: 1,
            experiments_dir: None,
            runs_dir: t.path().join("runs"),
            datasets: vec![],
        };
        let spec = &reg.experiment[0];
        let p = plan(&cfg, &reg, Path::new("/repo"), spec, &spec.params, &[], Path::new("/run")).unwrap();
        assert_eq!(p.steps.len(), 7);
        assert_eq!(p.steps[0].label, "theta=1 scale=0.5");
        assert_eq!(&p.steps[0].argv[7..], ["/repo/s.py", "/repo/r", "--theta", "1", "--scale", "0.5"]);
        assert_eq!(p.steps[0].env["TAG"], "x");
        assert_eq!(p.steps[6].label, "then sum.py");
        assert_eq!(p.steps[6].argv.last().unwrap(), "1,2");
    }

    #[test]
    fn unknown_placeholders_are_errors() {
        let t = tempfile::tempdir().unwrap();
        let cfg = Config {
            path: t.path().join("c.toml"),
            loaded: false,
            data_root: t.path().into(),
            maps_dir: t.path().join("maps"),
            jobs: 1,
            experiments_dir: None,
            runs_dir: t.path().join("runs"),
            datasets: vec![],
        };
        let empty = BTreeMap::new();
        let mut ctx = Ctx {
            cfg: &cfg,
            repo: Path::new("/r"),
            run_dir: Path::new("/x"),
            vars: &empty,
            params: &empty,
            inputs: BTreeSet::new(),
        };
        assert!(ctx.expand("{nope}").is_err());
        assert_eq!(ctx.expand("{out}/a").unwrap(), "/x/out/a");
    }
}
