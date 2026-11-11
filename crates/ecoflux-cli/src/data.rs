//! Datasets on disk: status, streaming download, verification, adoption of existing copies, and
//! inventory of the data root.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{Config, Dataset, Entry};

// ---------------------------------------------------------------------------------------------
// Status

/// What is on disk for one catalog entry.
#[derive(Debug, PartialEq)]
pub enum Have {
    /// The file (or directory) is there, and unpacked if it should be.
    Present,
    /// The archive is gone but everything it provides is there.
    Extracted,
    /// The archive is there but not unpacked.
    NeedsUnzip,
    /// A file of the wrong size (for example an interrupted copy).
    WrongSize(u64),
    Missing,
}

pub fn have(dir: &Path, e: &Entry) -> Have {
    let provided = !e.provides.is_empty() && e.provides.iter().all(|q| dir.join(q).exists());
    match fs::metadata(dir.join(&e.path)) {
        Ok(m) => match e.size {
            Some(s) if m.is_file() && m.len() != s => Have::WrongSize(m.len()),
            _ if e.unzip.is_some() && !provided => Have::NeedsUnzip,
            _ => Have::Present,
        },
        Err(_) if provided => Have::Extracted,
        Err(_) => Have::Missing,
    }
}

pub(crate) fn dataset_status(cfg: &Config, d: &Dataset) -> &'static str {
    let dir = cfg.dir(d);
    if d.files.is_empty() {
        let nonempty = fs::read_dir(&dir).map(|mut r| r.next().is_some()).unwrap_or(false);
        return if nonempty { "ok" } else { "missing" };
    }
    let ok = d.files.iter().filter(|e| matches!(have(&dir, e), Have::Present | Have::Extracted)).count();
    match ok {
        n if n == d.files.len() => "ok",
        0 if !dir.exists() => "missing",
        _ => "partial",
    }
}

pub fn list(cfg: &Config, verbose: bool) -> Result<()> {
    println!("data root: {}", cfg.data_root.display());
    println!("{:<24} {:<8} {:>10}  dir", "dataset", "status", "on disk");
    for d in &cfg.datasets {
        let dir = cfg.dir(d);
        let (bytes, _) = du(&dir);
        let status = dataset_status(cfg, d);
        let size = if bytes > 0 { human(bytes) } else { "-".into() };
        println!("{:<24} {:<8} {:>10}  {}", d.name, status, size, d.dir);
        if verbose {
            println!("    {}", d.description);
            if !d.homepage.is_empty() {
                println!(
                    "    {}{}",
                    d.homepage,
                    if d.license.is_empty() { String::new() } else { format!(" ({})", d.license) }
                );
            }
        }
        if status != "ok" || verbose {
            for e in &d.files {
                println!("    {:<12} {}", describe(&have(&dir, e)), e.path);
            }
            if status != "ok" {
                if let Some(m) = &d.manual {
                    println!("    manual: {m}");
                }
            }
        }
    }
    Ok(())
}

fn describe(h: &Have) -> String {
    match h {
        Have::Present => "ok".into(),
        Have::Extracted => "extracted".into(),
        Have::NeedsUnzip => "not unpacked".into(),
        Have::WrongSize(n) => format!("bad size {n}"),
        Have::Missing => "missing".into(),
    }
}

// ---------------------------------------------------------------------------------------------
// Checksums, cached by (size, mtime) in <data_root>/.ecoflux/state.toml

#[derive(Serialize, Deserialize, Default)]
struct State {
    #[serde(default)]
    files: BTreeMap<String, Hashed>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
struct Hashed {
    size: u64,
    mtime: i64,
    sha256: String,
    md5: Option<String>,
}

impl State {
    fn load(cfg: &Config) -> Result<State> {
        match fs::read_to_string(cfg.state_path()) {
            Ok(t) => toml::from_str(&t).with_context(|| format!("parsing {}", cfg.state_path().display())),
            Err(_) => Ok(State::default()),
        }
    }

    fn save(&self, cfg: &Config) -> Result<()> {
        let p = cfg.state_path();
        fs::create_dir_all(p.parent().unwrap())?;
        let tmp = p.with_extension("toml.tmp");
        fs::write(&tmp, toml::to_string(self)?)?;
        fs::rename(&tmp, &p)?;
        Ok(())
    }

    /// Checksums of `path`, from the cache when its size and mtime are unchanged.
    fn hash(&mut self, cfg: &Config, path: &Path, want_md5: bool, rehash: bool) -> Result<Hashed> {
        let key = path.strip_prefix(&cfg.data_root).unwrap_or(path).to_string_lossy().into_owned();
        let (size, mtime) = stamp(path)?;
        if let Some(h) = self.files.get(&key) {
            if !rehash && h.size == size && h.mtime == mtime && (h.md5.is_some() || !want_md5) {
                return Ok(h.clone());
            }
        }
        let (sha256, md5) = hash_file(path, want_md5)?;
        let h = Hashed { size, mtime, sha256, md5 };
        self.files.insert(key, h.clone());
        Ok(h)
    }
}

/// SHA-256 of every file under `dir` recorded by the last verify, fetch or adopt, keyed by path
/// relative to the data root.
pub(crate) fn recorded_hashes(cfg: &Config, dir: &Path) -> Result<BTreeMap<String, String>> {
    let prefix = key(cfg, dir);
    Ok(State::load(cfg)?
        .files
        .into_iter()
        .filter(|(k, _)| Path::new(k).starts_with(&prefix))
        .map(|(k, h)| (k, h.sha256))
        .collect())
}

fn stamp(path: &Path) -> Result<(u64, i64)> {
    let m = fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    let mtime = m.modified()?.duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as i64).unwrap_or(0);
    Ok((m.len(), mtime))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 (and optionally MD5) of a file, streamed in 4 MiB blocks.
pub(crate) fn hash_file(path: &Path, want_md5: bool) -> Result<(String, Option<String>)> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut sha = Sha256::new();
    let mut md5 = want_md5.then(Md5::new);
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        if let Some(m) = md5.as_mut() {
            m.update(&buf[..n]);
        }
    }
    Ok((hex(&sha.finalize()), md5.map(|m| hex(&m.finalize()))))
}

/// Compares a file's checksums with the catalog's. `Ok(false)`: no published checksum.
fn check(e: &Entry, h: &Hashed) -> Result<bool> {
    if let Some(s) = e.size {
        ensure!(h.size == s, "size {} but expected {s}", h.size);
    }
    if let Some(want) = &e.sha256 {
        ensure!(h.sha256.eq_ignore_ascii_case(want), "sha256 {} but expected {want}", h.sha256);
    }
    if let Some(want) = &e.md5 {
        let got = h.md5.as_deref().unwrap_or("");
        ensure!(got.eq_ignore_ascii_case(want), "md5 {got} but expected {want}");
    }
    Ok(e.sha256.is_some() || e.md5.is_some())
}

pub fn verify(cfg: &Config, names: &[String], rehash: bool) -> Result<()> {
    let mut state = State::load(cfg)?;
    let mut bad = 0;
    for d in select(cfg, names, true)? {
        let dir = cfg.dir(d);
        for e in &d.files {
            let p = dir.join(&e.path);
            if !p.is_file() {
                println!("{:<24} {:<10} {}", d.name, describe(&have(&dir, e)), e.path);
                continue;
            }
            let before = state.files.get(&key(cfg, &p)).cloned();
            let h = state.hash(cfg, &p, e.md5.is_some(), rehash)?;
            let verdict = match check(e, &h) {
                Ok(true) => "verified".to_string(),
                Ok(false) => match before {
                    Some(b) if b.sha256 != h.sha256 => {
                        bad += 1;
                        "CHANGED since last verify".into()
                    }
                    _ => "pinned".into(),
                },
                Err(err) => {
                    bad += 1;
                    format!("BAD: {err}")
                }
            };
            println!("{:<24} {:<10} {}", d.name, verdict, e.path);
        }
        state.save(cfg)?;
    }
    ensure!(bad == 0, "{bad} file(s) failed verification");
    Ok(())
}

fn key(cfg: &Config, p: &Path) -> String {
    p.strip_prefix(&cfg.data_root).unwrap_or(p).to_string_lossy().into_owned()
}

fn select<'a>(cfg: &'a Config, names: &[String], default_all: bool) -> Result<Vec<&'a Dataset>> {
    if names.is_empty() {
        ensure!(default_all, "name the datasets to fetch, or pass --all (see `ecoflux data list`)");
        return Ok(cfg.datasets.iter().collect());
    }
    names.iter().map(|n| cfg.dataset(n)).collect()
}

// ---------------------------------------------------------------------------------------------
// Fetch

enum Task<'a> {
    Download { d: &'a Dataset, e: &'a Entry, url: &'a str },
    Unzip { d: &'a Dataset, e: &'a Entry },
}

pub fn fetch(cfg: &Config, names: &[String], all: bool, dry_run: bool, jobs: Option<usize>) -> Result<()> {
    let datasets = select(cfg, names, all)?;
    let mut tasks = Vec::new();
    let mut manual = Vec::new();
    for d in datasets {
        let dir = cfg.dir(d);
        if d.files.is_empty() && dataset_status(cfg, d) != "ok" {
            manual.push(d);
        }
        for e in &d.files {
            match (have(&dir, e), &e.url) {
                (Have::Present | Have::Extracted, _) => println!("{}: {} already present", d.name, e.path),
                (Have::NeedsUnzip, _) => tasks.push(Task::Unzip { d, e }),
                (_, Some(url)) => tasks.push(Task::Download { d, e, url }),
                (_, None) => {
                    if !manual.iter().any(|m: &&Dataset| m.name == d.name) {
                        manual.push(d);
                    }
                }
            }
        }
    }
    for d in &manual {
        println!("{}: needs manual download into {}", d.name, cfg.dir(d).display());
        if let Some(m) = &d.manual {
            println!("    {m}");
        }
    }
    for t in &tasks {
        match t {
            Task::Download { d, e, .. } => println!(
                "{}: download {}{}",
                d.name,
                e.path,
                e.size.map(|s| format!(" ({})", human(s))).unwrap_or_default()
            ),
            Task::Unzip { d, e } => println!("{}: unpack {}", d.name, e.path),
        }
    }
    if dry_run || tasks.is_empty() {
        return Ok(());
    }

    let state = Mutex::new(State::load(cfg)?);
    let queue = Mutex::new(tasks.into_iter());
    let errors = Mutex::new(Vec::new());
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .user_agent(concat!("ecoflux/", env!("CARGO_PKG_VERSION")))
        .build()
        .into();
    std::thread::scope(|s| {
        for _ in 0..jobs.unwrap_or(cfg.jobs).max(1) {
            s.spawn(|| {
                loop {
                    let Some(task) = queue.lock().unwrap().next() else { break };
                    let (d, e) = match &task {
                        Task::Download { d, e, .. } | Task::Unzip { d, e } => (*d, *e),
                    };
                    let dir = cfg.dir(d);
                    let label = format!("{}/{}", d.name, e.path);
                    let result = (|| -> Result<()> {
                        if let Task::Download { url, .. } = &task {
                            let h = download(&agent, url, &dir.join(&e.path), e, &label)?;
                            state.lock().unwrap().files.insert(key(cfg, &dir.join(&e.path)), h);
                        }
                        if let Some(into) = &e.unzip {
                            unzip(&dir.join(&e.path), &dir.join(into), &label)?;
                            if !e.keep {
                                fs::remove_file(dir.join(&e.path))?;
                            }
                        }
                        Ok(())
                    })();
                    match result {
                        Ok(()) => eprintln!("{label}: done"),
                        Err(err) => {
                            eprintln!("{label}: FAILED: {err:#}");
                            errors.lock().unwrap().push(label);
                        }
                    }
                }
            });
        }
    });
    state.into_inner().unwrap().save(cfg)?;
    let errors = errors.into_inner().unwrap();
    ensure!(errors.is_empty(), "failed: {}", errors.join(", "));
    Ok(())
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// Streams `url` to `<dest>.part`, resuming an earlier partial download where the server allows
/// it, checks size and checksums, then renames it to `dest`.
fn download(agent: &ureq::Agent, url: &str, dest: &Path, e: &Entry, label: &str) -> Result<Hashed> {
    fs::create_dir_all(dest.parent().unwrap())?;
    let part = with_suffix(dest, ".part");
    const TRIES: u32 = 5;
    for attempt in 1..=TRIES {
        match stream(agent, url, &part, e.size, label) {
            Ok(()) => break,
            Err(err) if attempt < TRIES && transient(&err) => {
                eprintln!("{label}: {err:#}; retrying ({attempt}/{})", TRIES - 1);
                std::thread::sleep(Duration::from_secs(2u64.pow(attempt)));
            }
            Err(err) => return Err(err),
        }
    }
    let (sha256, md5) = hash_file(&part, e.md5.is_some())?;
    let (size, _) = stamp(&part)?;
    let h = Hashed { size, mtime: 0, sha256, md5 };
    if let Err(err) = check(e, &h) {
        fs::remove_file(&part)?;
        bail!("download is corrupt ({err}); removed it, run fetch again");
    }
    fs::rename(&part, dest)?;
    Ok(Hashed { mtime: stamp(dest)?.1, ..h })
}

fn transient(err: &anyhow::Error) -> bool {
    match err.downcast_ref::<ureq::Error>() {
        Some(ureq::Error::StatusCode(c)) => *c >= 500 || *c == 408 || *c == 429,
        _ => true,
    }
}

fn stream(agent: &ureq::Agent, url: &str, part: &Path, size: Option<u64>, label: &str) -> Result<()> {
    let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if have > 0 && Some(have) == size {
        return Ok(());
    }
    let mut req = agent.get(url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.call()?;
    let resumed = resp.status().as_u16() == 206;
    let start = if resumed { have } else { 0 };
    let total =
        resp.headers().get("content-length").and_then(|v| v.to_str().ok()?.parse::<u64>().ok()).map(|n| n + start);
    let file = if resumed { OpenOptions::new().append(true).open(part)? } else { File::create(part)? };
    if resumed {
        eprintln!("{label}: resuming at {}", human(have));
    }
    let mut w = BufWriter::with_capacity(4 << 20, file);
    let mut r = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let (t0, mut last, mut done) = (Instant::now(), Instant::now(), start);
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n])?;
        done += n as u64;
        if last.elapsed() >= Duration::from_secs(5) {
            last = Instant::now();
            let rate = (done - start) as f64 / t0.elapsed().as_secs_f64();
            match total {
                Some(t) => eprintln!(
                    "{label}: {} / {} ({:.0}%, {}/s)",
                    human(done),
                    human(t),
                    100.0 * done as f64 / t as f64,
                    human(rate as u64)
                ),
                None => eprintln!("{label}: {} ({}/s)", human(done), human(rate as u64)),
            }
        }
    }
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    if let Some(t) = total {
        ensure!(done == t, "connection closed after {} of {}", human(done), human(t));
    }
    Ok(())
}

/// Extracts into a scratch directory beside `into`, then moves the members into place, so an
/// interrupted unpack never looks complete.
fn unzip(archive: &Path, into: &Path, label: &str) -> Result<()> {
    eprintln!("{label}: unpacking into {}", into.display());
    let scratch = archive.with_file_name(format!(".{}.unzip", archive.file_name().unwrap().to_string_lossy()));
    if scratch.exists() {
        fs::remove_dir_all(&scratch)?;
    }
    let mut z = zip::ZipArchive::new(File::open(archive)?).with_context(|| format!("opening {}", archive.display()))?;
    z.extract(&scratch).with_context(|| format!("unpacking {}", archive.display()))?;
    fs::create_dir_all(into)?;
    for child in fs::read_dir(&scratch)? {
        let child = child?;
        let to = into.join(child.file_name());
        ensure!(!to.exists(), "{} already exists; move it away and run fetch again", to.display());
        fs::rename(child.path(), to)?;
    }
    fs::remove_dir_all(&scratch)?;
    Ok(())
}

fn is_bare(e: &Entry) -> bool {
    e.url.is_none() && e.size.is_none() && e.md5.is_none() && e.sha256.is_none()
}

// ---------------------------------------------------------------------------------------------
// Adopt: move an existing copy into the data root instead of downloading it again

struct Cand {
    rel: PathBuf,
    abs: PathBuf,
    is_dir: bool,
    len: u64,
}

struct Move {
    from: PathBuf,
    to: PathBuf,
    note: String,
    hash: Option<Hashed>,
}

fn walk(root: &Path, rel: &Path, out: &mut Vec<Cand>) {
    let Ok(rd) = fs::read_dir(root.join(rel)) else { return };
    for ent in rd.flatten() {
        let Ok(m) = ent.path().symlink_metadata() else { continue };
        if m.file_type().is_symlink() {
            continue;
        }
        let r = rel.join(ent.file_name());
        out.push(Cand { abs: root.join(&r), rel: r.clone(), is_dir: m.is_dir(), len: m.len() });
        if m.is_dir() {
            walk(root, &r, out);
        }
    }
}

/// Renames `from` to `to`. Moving a directory changes its `..` entry, which needs write
/// permission on it, so a read-only directory is made owner-writable for the move and then
/// given its mode back.
fn relocate(from: &Path, to: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let ctx = || format!("moving {} (adopt needs the source and the data root on one filesystem)", from.display());
    match fs::rename(from, to) {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied && from.is_dir() => {
            let mode = fs::metadata(from)?.permissions().mode();
            fs::set_permissions(from, fs::Permissions::from_mode(mode | 0o200))?;
            let moved = fs::rename(from, to);
            let back = if moved.is_ok() { to } else { from };
            fs::set_permissions(back, fs::Permissions::from_mode(mode))?;
            moved.with_context(ctx)
        }
        r => r.with_context(ctx),
    }
}

pub fn adopt(cfg: &Config, src: &Path, dry_run: bool, link: bool) -> Result<()> {
    let src = src.canonicalize().with_context(|| format!("reading {}", src.display()))?;
    fs::create_dir_all(&cfg.data_root)?;
    let root = cfg.data_root.canonicalize()?;
    ensure!(!src.starts_with(&root) && !root.starts_with(&src), "{} and the data root overlap", src.display());

    let mut cands = Vec::new();
    walk(&src, Path::new(""), &mut cands);
    let mut state = State::load(cfg)?;
    let mut moves: Vec<Move> = Vec::new();

    for d in &cfg.datasets {
        let dir = cfg.dir(d);
        for e in &d.files {
            let mut targets: Vec<(&str, Vec<&str>, Option<&Entry>)> = vec![(
                e.path.as_str(),
                std::iter::once(e.path.as_str()).chain(e.adopt.iter().map(String::as_str)).collect(),
                Some(e),
            )];
            // A provided path that is also an entry (data.7z inside the tar) is matched as that
            // entry, so its checksum is checked.
            let entries: Vec<&str> = d.files.iter().map(|f| f.path.as_str()).collect();
            targets.extend(
                e.provides
                    .iter()
                    .filter(|q| !entries.contains(&q.as_str()))
                    .map(|q| (q.as_str(), vec![q.as_str()], None)),
            );
            for (target, pats, entry) in targets {
                let to = dir.join(target);
                if to.symlink_metadata().is_ok() {
                    continue;
                }
                let best = cands
                    .iter()
                    .filter(|c| !moves.iter().any(|m| c.abs.starts_with(&m.from)))
                    .filter(|c| pats.iter().any(|p| c.rel.ends_with(p)))
                    // An entry with a URL, size or checksum is a file; a bare entry may be a directory.
                    .filter(|c| entry.is_none_or(|e| !c.is_dir || is_bare(e)))
                    .min_by_key(|c| c.rel.components().count());
                let Some(c) = best else { continue };
                let mut hash = None;
                let mut note = if c.is_dir { format!("dir, {}", human(du(&c.abs).0)) } else { human(c.len) };
                if let Some(e) = entry.filter(|_| !c.is_dir) {
                    if let Some(s) = e.size {
                        if s != c.len {
                            println!("skip  {}: size {} but {} expects {s}", c.rel.display(), c.len, d.name);
                            continue;
                        }
                    }
                    if e.md5.is_some() || e.sha256.is_some() {
                        eprintln!("checking {} ...", c.rel.display());
                        let (sha256, md5) = hash_file(&c.abs, e.md5.is_some())?;
                        let h = Hashed { size: c.len, mtime: stamp(&c.abs)?.1, sha256, md5 };
                        if let Err(err) = check(e, &h) {
                            println!("skip  {}: {err}", c.rel.display());
                            continue;
                        }
                        note.push_str(", checksum ok");
                        hash = Some(h);
                    }
                }
                moves.push(Move { from: c.abs.clone(), to, note: format!("{} [{}]", note, d.name), hash });
            }
        }
    }

    if moves.is_empty() {
        println!("nothing in {} matches the catalog", src.display());
    }
    for m in &moves {
        println!("move  {}\n  ->  {}  ({})", m.from.display(), m.to.display(), m.note);
    }
    if dry_run {
        println!("dry run: nothing moved");
        return Ok(());
    }
    let result = moves.iter().try_for_each(|m| -> Result<()> {
        fs::create_dir_all(m.to.parent().unwrap())?;
        relocate(&m.from, &m.to)?;
        if link {
            std::os::unix::fs::symlink(&m.to, &m.from)
                .with_context(|| format!("linking {} back to {}", m.from.display(), m.to.display()))?;
        }
        if let Some(h) = &m.hash {
            state.files.insert(key(cfg, &m.to), h.clone());
        }
        Ok(())
    });
    state.save(cfg)?;
    result?;

    let mut rest = Vec::new();
    walk(&src, Path::new(""), &mut rest);
    let left: Vec<_> = rest.iter().filter(|c| !c.is_dir).collect();
    println!(
        "moved {} item(s){}; {} file(s), {} not in the catalog left in {}",
        moves.len(),
        if link { ", with symlinks left at the old paths" } else { "" },
        left.len(),
        human(left.iter().map(|c| c.len).sum()),
        src.display()
    );
    for c in left.iter().take(20) {
        println!("    {}", c.rel.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Inventory

/// Bytes and file count under `p`, not following symlinks.
pub fn du(p: &Path) -> (u64, u64) {
    let Ok(m) = p.symlink_metadata() else { return (0, 0) };
    if m.is_file() {
        return (m.len(), 1);
    }
    if !m.is_dir() {
        return (0, 0);
    }
    let mut out = (0, 0);
    for ent in fs::read_dir(p).into_iter().flatten().flatten() {
        let (b, n) = du(&ent.path());
        out = (out.0 + b, out.1 + n);
    }
    out
}

pub fn inventory(cfg: &Config) -> Result<()> {
    list(cfg, false)?;
    let mut owned: Vec<(PathBuf, String)> = cfg.datasets.iter().map(|d| (cfg.dir(d), d.name.clone())).collect();
    owned.push((cfg.maps_dir.clone(), "maps".into()));
    owned.push((cfg.data_root.join(".ecoflux"), "state".into()));

    let (mb, mn) = du(&cfg.maps_dir);
    println!("\nmaps: {mn} file(s), {} in {}", human(mb), cfg.maps_dir.display());

    let mut extra = Vec::new();
    uncatalogued(&cfg.data_root, &owned, &mut extra);
    if !extra.is_empty() {
        println!("\nnot in the catalog (add them to {} to track them):", cfg.path.display());
        for p in extra {
            let (b, n) = du(&p);
            println!(
                "    {:>10}  {:>6} file(s)  {}",
                human(b),
                n,
                p.strip_prefix(&cfg.data_root).unwrap_or(&p).display()
            );
        }
    }
    let (b, n) = du(&cfg.data_root);
    println!("\ntotal: {n} file(s), {}", human(b));
    Ok(())
}

fn uncatalogued(dir: &Path, owned: &[(PathBuf, String)], out: &mut Vec<PathBuf>) {
    for ent in fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = ent.path();
        if owned.iter().any(|(o, _)| p.starts_with(o)) {
            continue;
        }
        if owned.iter().any(|(o, _)| o.starts_with(&p)) {
            uncatalogued(&p, owned, out);
        } else {
            out.push(p);
        }
    }
}

pub fn human(n: u64) -> String {
    const U: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut x = n as f64;
    let mut i = 0;
    while x >= 1000.0 && i < U.len() - 1 {
        x /= 1000.0;
        i += 1;
    }
    if i == 0 { format!("{n} B") } else { format!("{x:.1} {}", U[i]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(path: &str) -> Entry {
        toml::from_str(&format!("path = \"{path}\"")).unwrap()
    }

    #[test]
    fn status_of_archive_and_extraction() {
        let t = tempfile::tempdir().unwrap();
        let mut e = entry("a.zip");
        e.unzip = Some(".".into());
        e.provides = vec!["a.tif".into()];
        assert_eq!(have(t.path(), &e), Have::Missing);
        fs::write(t.path().join("a.zip"), b"zz").unwrap();
        assert_eq!(have(t.path(), &e), Have::NeedsUnzip);
        fs::write(t.path().join("a.tif"), b"t").unwrap();
        assert_eq!(have(t.path(), &e), Have::Present);
        fs::remove_file(t.path().join("a.zip")).unwrap();
        assert_eq!(have(t.path(), &e), Have::Extracted);
        e.size = Some(5);
        fs::write(t.path().join("a.zip"), b"zz").unwrap();
        assert_eq!(have(t.path(), &e), Have::WrongSize(2));
    }

    #[test]
    fn hashes_match_reference() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("x");
        fs::write(&p, b"abc").unwrap();
        let (sha, md5) = hash_file(&p, true).unwrap();
        assert_eq!(sha, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(md5.unwrap(), "900150983cd24fb0d6963f7d28e17f72");
    }

    #[test]
    fn unzip_moves_members_into_place() {
        let t = tempfile::tempdir().unwrap();
        let zp = t.path().join("a.zip");
        let mut w = zip::ZipWriter::new(File::create(&zp).unwrap());
        w.start_file(
            "d/x.txt",
            zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        w.write_all(b"hi").unwrap();
        w.finish().unwrap();
        unzip(&zp, &t.path().join("out"), "test").unwrap();
        assert_eq!(fs::read(t.path().join("out/d/x.txt")).unwrap(), b"hi");
        assert!(!t.path().join(".a.zip.unzip").exists());
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human(999), "999 B");
        assert_eq!(human(2_454_999_319), "2.5 GB");
    }
}
