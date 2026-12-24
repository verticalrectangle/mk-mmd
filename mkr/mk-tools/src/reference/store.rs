//! Reference sets and where they are kept.
//!
//! `<cache>/ref/_models/*.task`: the networks, for every set. `<cache>/ref/<project | default>/<set>/`: `clips.json` (the
//! set: ids, authors, pages, licences; what is worth keeping), `clips/<id>.mp4`, `track/<id>.npz`, `contact_sheet.jpg`,
//! `measure.json`. Clips and tracks are other people's work and large: they stay in the cache, and `clean` deletes them.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr};
use mk_base::config;
use serde_json::{Map, Value, json};

use crate::common::{KEPT, local_time, make_room, read, usage, walk, write};

pub const DEFAULT: &str = "main";

/// Everything but letters, digits, `.`, `_` and `-` made one `_`.
fn slug(said: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
    let mut out = String::new();
    for c in said.chars() {
        if plain(c) {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    match out.trim_matches(['.', '_']) {
        "" => "default".into(),
        s => s.into(),
    }
}

pub fn root() -> Result<PathBuf> {
    Ok(config::cache_dir()?.join("ref"))
}

pub fn models() -> Result<PathBuf> {
    Ok(root()?.join("_models"))
}

/// Where a project's sets are.
pub fn scope(project: Option<&Project>) -> Result<PathBuf> {
    Ok(root()?.join(project.map_or_else(|| "default".into(), |p| slug(&p.name))))
}

/// The name of a set as given, or the usual one.
pub fn set_name(name: Option<&str>) -> Result<String> {
    let name = name.filter(|n| !n.is_empty()).unwrap_or(DEFAULT);
    let good = name.len() <= 64
        && name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    if good { Ok(name.into()) } else { Err(usage(format!("bad set name {}: letters, digits, '.', '_' and '-', at most 64", name.repr()))) }
}

fn bytes(path: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    if path.is_dir() { walk(path, &|_| true).iter().map(|p| size(p)).sum() } else { size(path) }
}

/// Deletes a file or folder that may be there; the bytes freed.
fn delete(path: &Path) -> Result<u64> {
    let n = bytes(path);
    let done = if path.is_dir() { std::fs::remove_dir_all(path) } else if path.exists() { std::fs::remove_file(path) } else { Ok(()) };
    done.with_context(|| path.display().to_string())?;
    Ok(n)
}

/// A set of clips.
pub struct Set {
    pub name: String,
    pub dir: PathBuf,
}

/// Whether a clip was new to its set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Put {
    Added,
    Updated,
}

/// What `clean` deletes.
#[derive(Clone, Copy)]
pub struct Clean {
    pub tracks: bool,
    /// The set itself.
    pub forget: bool,
}

impl Set {
    pub fn new(scope: &Path, name: Option<&str>) -> Result<Set> {
        let name = set_name(name)?;
        Ok(Set { dir: scope.join(&name), name })
    }

    pub fn file(&self) -> PathBuf {
        self.dir.join("clips.json")
    }

    pub fn video(&self, id: i64) -> PathBuf {
        self.dir.join("clips").join(format!("{id}.mp4"))
    }

    pub fn track(&self, id: i64) -> PathBuf {
        self.dir.join("track").join(format!("{id}.npz"))
    }

    pub fn sheet(&self) -> PathBuf {
        self.dir.join("contact_sheet.jpg")
    }

    pub fn measure(&self) -> PathBuf {
        self.dir.join("measure.json")
    }

    pub fn clips(&self) -> Result<Vec<Value>> {
        let path = self.file();
        if !path.exists() {
            return Ok(Vec::new());
        }
        let bad = |e: &dyn std::fmt::Display| usage(format!("{}: {e}", path.display()));
        let mut all: Value = serde_json::from_slice(&read(&path)?).map_err(|e| bad(&e))?;
        match all["clips"].take() {
            Value::Null => Ok(Vec::new()),
            Value::Array(v) if v.iter().all(|c| c["id"].is_i64()) => Ok(v),
            _ => Err(bad(&"`clips` is no list of clips with an id")),
        }
    }

    pub fn need_clips(&self) -> Result<Vec<Value>> {
        let all = self.clips()?;
        if all.is_empty() {
            return Err(usage(format!(
                "reference set {} has no clips ({}): `mk ref search QUERY`, then `mk ref add ID --set {}`",
                self.name.repr(), self.file().display(), self.name
            )));
        }
        Ok(all)
    }

    fn save(&self, clips: &[Value]) -> Result<()> {
        let path = self.file();
        make_room(&path)?;
        let part = path.with_extension("json.tmp");
        write(&part, pyjson::dumps(&json!({"schema": 1, "set": self.name, "clips": clips}), KEPT)? + "\n")?;
        std::fs::rename(&part, &path).with_context(|| path.display().to_string())
    }

    /// Adds a clip, or puts it in the place of the one with its id: why that one was kept stays unless said anew.
    pub fn put(&self, mut entry: Map<String, Value>, note: Option<&str>) -> Result<Put> {
        let mut all = self.clips()?;
        let old = all.iter().position(|c| c["id"] == entry["id"]);
        let kept = |key: &str| old.map(|i| all[i][key].clone()).filter(|v| !v.is_null());
        let added = kept("added").map_or_else(|| local_time("%Y-%m-%d").map(Value::from), Ok)?;
        let why = note.map(Value::from).or_else(|| kept("why")).unwrap_or_default();
        entry.insert("added".into(), added);
        entry.insert("why".into(), why);
        let put = match old {
            Some(i) => {
                all[i] = entry.into();
                Put::Updated
            }
            None => {
                all.push(entry.into());
                Put::Added
            }
        };
        self.save(&all)?;
        Ok(put)
    }

    pub fn usage(&self) -> Value {
        json!({"videos_bytes": bytes(&self.dir.join("clips")), "tracks_bytes": bytes(&self.dir.join("track")),
               "other_bytes": bytes(&self.sheet())})
    }

    /// Deletes the clips and the sheet made of them, and what else is asked; what was freed.
    pub fn clean(&self, how: Clean) -> Result<Map<String, Value>> {
        let mut freed = Map::new();
        freed.insert("videos_bytes".into(), delete(&self.dir.join("clips"))?.into());
        freed.insert("sheet_bytes".into(), delete(&self.sheet())?.into());
        if how.tracks {
            freed.insert("tracks_bytes".into(), delete(&self.dir.join("track"))?.into());
        }
        if how.forget {
            freed.insert("set_bytes".into(), delete(&self.dir)?.into());
        }
        Ok(freed)
    }
}

/// The names of the sets of a scope.
pub fn sets(scope: &Path) -> Result<Vec<String>> {
    if !scope.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for d in std::fs::read_dir(scope).with_context(|| scope.display().to_string())? {
        let d = d?;
        if d.path().join("clips.json").exists() {
            out.push(d.file_name().to_string_lossy().into_owned());
        }
    }
    out.sort();
    Ok(out)
}

/// [`Set::clean`] for every set of a scope, and the networks.
pub fn clean_all(scope: &Path, how: Clean) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    for name in sets(scope)? {
        let freed = Set { dir: scope.join(&name), name: name.clone() }.clean(how)?;
        out.insert(name, freed.into());
    }
    out.insert("_models".into(), json!({"models_bytes": delete(&models()?)?}));
    Ok(out)
}
