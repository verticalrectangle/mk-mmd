//! Built parts kept between builds (`model/partcache.py`): a part whose inputs did not change is given back, not made again.
//!
//! A part's inputs are the program that makes it (the bases' meshes are inside it) or the files its maker names, its maker,
//! the seed, the parts built before it (their keys, chained: a part made again makes every part after it again) and what
//! it read from the spec while it was made ([`Reads`]): the values of the keys it read (one that names a file counts with that
//! file's size and time), the keys it looked up that were not set, and which keys the tables it went through have.
//!
//! An entry holds the part (its textures, layers and what its maker said come with it) and what its maker tells the next
//! ones: up to [`KEEP`] a part and chain, in `<cache>/model_parts/<chain>/<reads>.{json,part}`. Chains nothing used for
//! [`STALE_DAYS`] go, and the least recently used entries once the cache passes [`MAX_BYTES`].

mod keep;

use anyhow::{Context, Result};
use mk_model_core::part::Part;
use mk_model_core::reads::Reads;
use mk_model_core::spec::{Source, Spec};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const KEEP: usize = 6;
pub const STALE_DAYS: u64 = 14;
pub const MAX_BYTES: u64 = 2 << 30;

/// Size and time of a file; null when it is not there.
fn stamp(path: &Path) -> Value {
    let of = || {
        let m = fs::metadata(path).ok().filter(fs::Metadata::is_file)?;
        let t = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
        Some(json!([m.len(), t.as_nanos() as u64]))
    };
    of().unwrap_or(Value::Null)
}

fn digest(v: &Value) -> String {
    blake3::hash(v.to_string().as_bytes()).to_hex()[..24].to_owned()
}

/// A value as the digest takes it: a string that names a file with the file's size and time.
fn seen(v: &toml::Value, dir: &Path) -> Value {
    match v {
        toml::Value::Array(a) => a.iter().map(|v| seen(v, dir)).collect(),
        toml::Value::Table(t) => t.iter().map(|(k, v)| (k.clone(), seen(v, dir))).collect(),
        toml::Value::String(s) => match Source::new(s, dir) {
            Ok(Source::File(f)) if !s.is_empty() && f.is_file() => json!([s, stamp(&f)]),
            _ => json!(s),
        },
        v => json!(v.to_string()),
    }
}

fn at<'a>(spec: &'a Spec, path: &[String]) -> Option<&'a toml::Value> {
    let (first, rest) = path.split_first()?;
    rest.iter().try_fold(spec.tab.get(first)?, |v, k| v.as_table()?.get(k))
}

/// What a part read, looked up in `spec` as it is now.
pub fn reads_digest(spec: &Spec, reads: &Reads) -> String {
    let mut rows = Vec::with_capacity(reads.seen.len() + reads.missed.len() + reads.listed.len());
    for p in &reads.seen {
        let v = match at(spec, p) {
            None => json!("<unset>"),
            Some(toml::Value::Table(_)) => json!("<table>"), // the keys read from it count on their own
            Some(v) => seen(v, &spec.dir),
        };
        rows.push(json!(["seen", p, v]));
    }
    rows.extend(reads.missed.iter().map(|p| json!(["missed", p, at(spec, p).is_some()])));
    for p in &reads.listed {
        let table = if p.is_empty() { Some(&spec.tab) } else { at(spec, p).and_then(toml::Value::as_table) };
        let keys = table.map(|t| t.keys().collect::<BTreeSet<_>>());
        rows.push(json!(["listed", p, keys]));
    }
    digest(&rows.into())
}

/// A part as it was made.
#[derive(Clone, Debug)]
pub struct Entry {
    pub part: Part,
    /// What its maker tells the makers after it, in the driver's own form.
    pub info: Vec<u8>,
    pub reads: Reads,
}

pub struct PartCache {
    root: PathBuf,
    /// The program that makes the parts.
    program: Value,
}

impl PartCache {
    /// The cache in `root` (None: mk's own).
    pub fn new(root: Option<PathBuf>) -> Result<PartCache> {
        let root = match root {
            Some(r) => r,
            None => mk_base::config::cache_dir()?.join("model_parts"),
        };
        Ok(PartCache { root, program: stamp(&std::env::current_exe()?) })
    }

    /// The folder of the part `name` made by `maker` (whatever tells one maker from another) after the parts whose keys are
    /// `prior`.
    pub fn chain(&self, name: &str, seed: u64, prior: &[String], maker: &str) -> PathBuf {
        self.root.join(digest(&json!([name, seed, maker, prior])))
    }

    /// The key and entry of a part in `chain` that read what `spec` says now, made by this program and by files that have
    /// not changed.
    pub fn find(&self, spec: &Spec, chain: &Path) -> Option<(String, Entry)> {
        for (_, meta) in newest(chain) {
            let read = || -> Result<Option<Entry>> {
                let r: Value = serde_json::from_slice(&fs::read(&meta)?)?;
                let reads = Reads { seen: paths(&r["seen"])?, missed: paths(&r["missed"])?, listed: paths(&r["listed"])? };
                let files = r["files"].as_object().context("no files")?;
                let same = r["program"] == self.program && files.iter().all(|(f, s)| stamp(Path::new(f)) == *s);
                if !same || r["reads"] != reads_digest(spec, &reads) {
                    return Ok(None);
                }
                let (part, info) = keep::read(&fs::read(meta.with_extension("part"))?)?;
                Ok(Some(Entry { part, info, reads }))
            };
            // an entry that does not read is as good as none
            if let Ok(Some(entry)) = read() {
                let _ = fs::File::open(&meta).and_then(|f| f.set_modified(SystemTime::now())); // the last used is tried first
                return Some((key(chain, &meta), entry));
            }
        }
        None
    }

    /// Keeps a part in `chain`; `files` are the ones its maker is written in. Gives its key, which the parts after it chain
    /// on. A cache that cannot be written keeps nothing, and the build goes on.
    pub fn store(&self, spec: &Spec, chain: &Path, reads: &Reads, files: &[PathBuf], part: &Part, info: &[u8]) -> String {
        let files: serde_json::Map<String, Value> = files.iter().map(|f| (f.display().to_string(), stamp(f))).collect();
        let read = reads_digest(spec, reads);
        let meta = chain.join(format!("{}.json", digest(&json!([read, self.program, files]))));
        let write = || -> Result<()> {
            fs::create_dir_all(chain)?;
            crate::glb::save(&meta.with_extension("part"), &keep::write(part, info)?)?;
            let about = json!({
                "seen": reads.seen, "missed": reads.missed, "listed": reads.listed, "reads": read, "program": self.program, "files": files,
            });
            crate::glb::save(&meta, about.to_string().as_bytes())?;
            newest(chain).iter().skip(KEEP).for_each(|(_, m)| remove(m));
            self.prune();
            Ok(())
        };
        let _ = write();
        key(chain, &meta)
    }

    /// Removes the chains nothing used for [`STALE_DAYS`], then the least recently used entries until the cache holds at most
    /// [`MAX_BYTES`].
    pub fn prune(&self) {
        let old = SystemTime::now() - Duration::from_secs(STALE_DAYS * 86400);
        let mut entries = Vec::new();
        for chain in fs::read_dir(&self.root).into_iter().flatten().flatten().map(|d| d.path()).filter(|d| d.is_dir()) {
            let mine = newest(&chain);
            if mine.iter().all(|m| m.0 < old) {
                let _ = fs::remove_dir_all(&chain);
            } else {
                entries.extend(mine);
            }
        }
        let size = |m: &Path| [m.to_owned(), m.with_extension("part")].iter().filter_map(|f| fs::metadata(f).ok()).map(|m| m.len()).sum::<u64>();
        entries.sort();
        let sizes: Vec<u64> = entries.iter().map(|e| size(&e.1)).collect();
        let mut total: u64 = sizes.iter().sum();
        for ((_, meta), size) in entries.iter().zip(sizes) {
            if total <= MAX_BYTES {
                break;
            }
            total -= size;
            remove(meta);
        }
    }
}

fn key(chain: &Path, meta: &Path) -> String {
    let name = |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into_owned();
    format!("{}:{}", name(chain.file_name()), name(meta.file_stem()))
}

/// The entries of a chain, the last used first.
fn newest(chain: &Path) -> Vec<(SystemTime, PathBuf)> {
    let files = fs::read_dir(chain).into_iter().flatten().flatten().map(|f| f.path());
    let mut out: Vec<_> = files
        .filter(|f| f.extension().is_some_and(|e| e == "json"))
        .filter_map(|f| Some((fs::metadata(&f).ok()?.modified().ok()?, f)))
        .collect();
    out.sort_by(|a, b| b.cmp(a));
    out
}

fn remove(meta: &Path) {
    let _ = fs::remove_file(meta);
    let _ = fs::remove_file(meta.with_extension("part"));
}

fn paths(v: &Value) -> Result<BTreeSet<Vec<String>>> {
    Ok(serde_json::from_value(v.clone())?)
}
