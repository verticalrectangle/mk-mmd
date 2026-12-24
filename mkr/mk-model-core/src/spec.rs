//! A character's spec: TOML files merged through their `[model] include` lists, and the bases inside the binary.
//!
//! Tables merge key by key, the including file on top; any other value (a list too) is replaced. `include = ["base:girl"]`
//! merges a complete character that ships with mk, and a path value `"base:girl/hand.npz"` names a file of that base.

use anyhow::{Context, Result, anyhow, bail};
use mk_base::config;
use mk_base::table::{deep_merge, number, whole};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use toml::{Table, Value};

macro_rules! base {
    ($name:literal: $($file:literal)*) => {
        ($name, &[$(($file, include_bytes!(concat!("../bases/", $name, "/", $file)))),*])
    };
}

/// A base's name, and its files by name.
type Base = (&'static str, &'static [(&'static str, &'static [u8])]);
const BASES: &[Base] = &[
    base!("girl": "model.toml" "proportions.toml" "colors.toml" "body.toml" "head.toml" "hair.toml" "outfit.toml" "body.npz" "hand.npz"),
    base!("rin": "model.toml" "colors.toml" "head.toml" "hair.toml" "outfit.toml"),
];

/// The names of the bases that ship with mk.
pub fn bases() -> impl Iterator<Item = &'static str> {
    BASES.iter().map(|b| b.0)
}

/// A file a spec names: one of a base's, inside the binary, or one on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Base { base: &'static str, file: &'static str },
    File(PathBuf),
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::Base { base, file } => write!(f, "base:{base}/{file}"),
            Source::File(p) => write!(f, "{}", p.display()),
        }
    }
}

impl Source {
    /// `~` expanded; `base:NAME[/file]` is a base's spec or another file of it; other relative paths are taken against
    /// `dir`.
    pub fn new(path: &str, dir: &Path) -> Result<Source> {
        let Some(rest) = path.strip_prefix("base:") else { return Ok(Source::File(config::under(dir, path))) };
        let (name, file) = rest.split_once('/').unwrap_or((rest, ""));
        let Some((base, files)) = BASES.iter().find(|b| b.0 == name) else {
            bail!("no model base '{name}'; bases: {}", bases().collect::<Vec<_>>().join(", "))
        };
        let file = if file.is_empty() { "model.toml" } else { file };
        let known = files.iter().find(|f| f.0 == file).ok_or_else(|| anyhow!("base:{name}/{file} does not exist"))?;
        Ok(Source::Base { base, file: known.0 })
    }

    /// The file's bytes; None when there is no such file.
    pub fn read(&self) -> Result<Option<Cow<'static, [u8]>>> {
        match self {
            Source::Base { base, file } => {
                let files = BASES.iter().find(|b| b.0 == *base).unwrap().1;
                Ok(files.iter().find(|f| f.0 == *file).map(|f| Cow::Borrowed(f.1)))
            }
            Source::File(p) => match std::fs::read(p) {
                Ok(b) => Ok(Some(Cow::Owned(b))),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e).with_context(|| p.display().to_string()),
            },
        }
    }

    /// What the paths inside this file are taken against.
    fn dir(&self) -> PathBuf {
        match self {
            Source::File(p) => p.parent().unwrap_or(Path::new("")).to_owned(),
            Source::Base { .. } => PathBuf::new(),
        }
    }

    /// A file `path` this one includes.
    fn beside(&self, path: &str) -> Result<Source> {
        match self {
            Source::Base { base, .. } if !path.starts_with("base:") => Source::new(&format!("base:{base}/{path}"), Path::new("")),
            _ => Source::new(path, &self.dir()),
        }
    }
}

/// The merged tables and where they came from.
#[derive(Clone, Debug)]
pub struct Spec {
    pub tab: Table,
    /// Every file read, in merge order.
    pub files: Vec<Source>,
    /// What the relative paths in it are taken against: the main file's folder.
    pub dir: PathBuf,
    /// The file that set each value (not the tables, by the keys to it); none for what the command line set.
    pub from: From,
}

pub type From = HashMap<Vec<String>, Source>;

/// `[model]` with its defaults.
#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub parts: Vec<String>,
    pub seed: u64,
    pub out: PathBuf,
    /// Metres a PMX unit.
    pub scale: f64,
    /// Metres from the floor to the top of her skull: the built parts are scaled to it.
    pub height: Option<f64>,
    pub comment: String,
}

/// The value at a dotted key.
pub fn dig<'a>(tab: &'a Table, dotted: &str) -> Option<&'a Value> {
    let mut keys = dotted.split('.');
    let first = tab.get(keys.next()?)?;
    keys.try_fold(first, |v, k| v.as_table()?.get(k))
}

/// `f` for the keys to every value of `t` that is no table.
fn leaves(t: &Table, at: &mut Vec<String>, f: &mut impl FnMut(&[String])) {
    for (k, v) in t {
        at.push(k.clone());
        match v {
            Value::Table(t) => leaves(t, at, f),
            _ => f(at),
        }
        at.pop();
    }
}

fn read(at: &Source, over: &[Source], files: &mut Vec<Source>, from: &mut From) -> Result<Table> {
    if over.contains(at) {
        let chain: Vec<_> = over.iter().chain([at]).map(Source::to_string).collect();
        bail!("include cycle: {}", chain.join(" -> "));
    }
    let bytes = at.read()?.ok_or_else(|| anyhow!("spec file {at} does not exist"))?;
    let text = std::str::from_utf8(&bytes).map_err(|e| anyhow!("{at}: {e}"))?;
    let mut own: Table = text.parse().map_err(|e| anyhow!("{at}: {e}"))?;
    let include = own.get_mut("model").and_then(Value::as_table_mut).and_then(|m| m.remove("include"));
    let bad = || anyhow!("{at}: [model] include must be a list of paths");
    let include = match include {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s],
        Some(Value::Array(a)) => a.iter().map(|v| Ok(v.as_str().ok_or_else(bad)?.to_owned())).collect::<Result<_>>()?,
        Some(_) => return Err(bad()),
    };
    let over: Vec<_> = over.iter().cloned().chain([at.clone()]).collect();
    let mut merged = Table::new();
    for path in include {
        merged = deep_merge(&merged, Some(&read(&at.beside(&path)?, &over, files, from)?));
    }
    files.push(at.clone());
    leaves(&own, &mut Vec::new(), &mut |k| _ = from.insert(k.to_vec(), at.clone())); // the last to set a key wins
    Ok(deep_merge(&merged, Some(&own)))
}

/// A command-line value as TOML (`0.3`, `true`, `[1, 2]`); anything else is the text itself.
fn value(text: &str) -> Value {
    let read = format!("v = {text}").parse::<Table>().ok().and_then(|mut t| t.remove("v"));
    read.unwrap_or_else(|| Value::String(text.to_owned()))
}

impl Spec {
    /// The spec at `path` (`base:NAME` for a base) with `overrides` (`a.b=1`) on top.
    pub fn load(path: &str, overrides: &[String]) -> Result<Spec> {
        let at = match Source::new(path, Path::new(""))? {
            Source::File(p) => Source::File(config::resolve(p)),
            base => base,
        };
        let (mut files, mut from) = (Vec::new(), From::new());
        let mut tab = read(&at, &[], &mut files, &mut from)?;
        for item in overrides {
            let (key, text) = item.split_once('=').ok_or_else(|| anyhow!("override '{item}': expected key=value"))?;
            let mut cur = &mut tab;
            let (path, last) = key.trim().rsplit_once('.').unwrap_or(("", key.trim()));
            for k in path.split('.').filter(|k| !k.is_empty()) {
                let v = cur.entry(k).or_insert_with(|| Value::Table(Table::new()));
                cur = v.as_table_mut().ok_or_else(|| anyhow!("override '{item}': {k} is not a table"))?;
            }
            let v = value(text.trim());
            let mut keys: Vec<String> = path.split('.').filter(|k| !k.is_empty()).chain([last]).map(str::to_owned).collect();
            match &v {
                Value::Table(t) => leaves(t, &mut keys, &mut |k| _ = from.remove(k)),
                _ => _ = from.remove(&keys),
            }
            cur.insert(last.to_owned(), v);
        }
        Ok(Spec { tab, files, dir: at.dir(), from })
    }

    pub fn get(&self, dotted: &str) -> Option<&Value> {
        dig(&self.tab, dotted)
    }

    /// The table at a dotted key; an empty one when it is not there.
    pub fn table(&self, dotted: &str) -> Cow<'_, Table> {
        self.get(dotted).and_then(Value::as_table).map_or_else(Default::default, Cow::Borrowed)
    }

    pub fn source(&self, path: &str) -> Result<Source> {
        Source::new(path, &self.dir)
    }

    pub fn model(&self) -> Result<Model> {
        let m = self.table("model");
        let text = |k: &str| m.get(k).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned));
        let parts: Vec<String> = m.get("parts").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(Into::into).collect();
        if parts.is_empty() {
            bail!(r#"[model] parts must list the parts to build, e.g. parts = ["body", "head"]"#);
        }
        let name = text("name").unwrap_or_else(|| "model".into());
        let out = text("out").unwrap_or_else(|| format!("~/mk-assets/models/{name}"));
        Ok(Model {
            parts,
            seed: m.get("seed").map_or(Ok(1), |v| whole(v, "[model] seed"))? as u64,
            out: config::under(&self.dir, out),
            scale: m.get("scale").map_or(Ok(0.08), |v| number(v, "[model] scale"))?,
            height: m.get("height").map(|v| number(v, "[model] height")).transpose()?,
            comment: text("comment").unwrap_or_default(),
            name,
        })
    }
}
