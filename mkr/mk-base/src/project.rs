//! A project folder and its `mk.toml`: includes, looks, outputs, cast, frames.

use crate::config::{self, resolve, under};
use crate::pyjson::{self, Repr};
use crate::quad;
use crate::reads::{Stood, state};
use crate::table::{Table, truthy, vector};
use crate::tomllib;
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};
use toml::Value;

pub const FILENAME: &str = "mk.toml";
/// An include by name: a look of the library.
const LOOK: &str = "look:";
/// A look of the library: its name and its file's text.
macro_rules! look {
    ($name:literal) => {
        ($name, include_str!(concat!("../looks/", $name, ".toml")))
    };
}
/// The library's looks.
const LOOKS: &[(&str, &str)] = &[look!("paper-dawn")];
/// The endings of a video file (a clip without one, and without a folder, is a slug of the asset registry).
const VIDEO_EXT: [&str; 11] =
    ["mp4", "mov", "m4v", "mkv", "webm", "avi", "mpg", "mpeg", "mts", "m2ts", "ogv"];

/// A delivered aspect: `[[output]]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub name: String,
    /// Width and height, pixels.
    pub size: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct Project {
    pub root: PathBuf,
    pub name: String,
    pub fps: f64,
    /// The scene's frame of clip time 0.
    pub frame0: i64,
    /// Seconds.
    pub duration: f64,
    /// Where a build saves the scene.
    pub blend: Option<PathBuf>,
    pub outputs: Vec<Output>,
    /// The merged tables.
    pub data: toml::Table,
    /// Every file read to make them, as it stood just before.
    pub files: Stood,
}

impl Project {
    // -------------------------------------------------------------------------------------------------- time
    /// The (fractional) frame of clip second `t`.
    pub fn frame(&self, t: f64) -> f64 {
        self.frame0 as f64 + t * self.fps
    }

    /// The clip second of frame `f`.
    pub fn time(&self, f: f64) -> f64 {
        (f - self.frame0 as f64) / self.fps
    }

    pub fn n_frames(&self) -> i64 {
        (self.duration * self.fps).round_ties_even() as i64
    }

    pub fn last_frame(&self) -> i64 {
        self.frame0 + self.n_frames() - 1
    }

    // -------------------------------------------------------------------------------------------------- paths
    /// A path of `mk.toml`: relative to the project's folder, `~` the home folder.
    pub fn path(&self, rel: impl AsRef<Path>) -> PathBuf {
        under(&self.root, rel)
    }

    /// The project's cache and look folder, made when it is not there.
    pub fn mk_dir(&self) -> Result<PathBuf> {
        let d = self.root.join(".mk");
        std::fs::create_dir_all(&d).with_context(|| d.display().to_string())?;
        Ok(d)
    }

    pub fn output(&self, name: &str) -> Result<&Output> {
        self.outputs.iter().find(|o| o.name == name).ok_or_else(|| {
            let have: Vec<&str> = self.outputs.iter().map(|o| o.name.as_str()).collect();
            anyhow!("no output named {} in {} (have {})", name.repr(), self.root.join(FILENAME).display(), have.repr())
        })
    }

    // -------------------------------------------------------------------------------------------------- tables
    /// The tables of the list `[[key]]`.
    pub fn entries(&self, key: &str) -> impl DoubleEndedIterator<Item = &toml::Table> {
        self.data.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_table)
    }

    /// A `[[cast]]` entry; with no name, the only one.
    pub fn cast_member(&self, name: Option<&str>) -> Result<&toml::Table> {
        let mut cast = self.entries("cast");
        let named = |c: &toml::Table| c.get("name").and_then(Value::as_str).map(str::to_owned);
        match name {
            None => match (cast.next(), cast.count()) {
                (Some(c), 0) => Ok(c),
                (first, more) => bail!(
                    "{} cast members in {}: say which one (cast = \"...\")",
                    more + first.is_some() as usize,
                    self.root.join(FILENAME).display()
                ),
            },
            Some(n) => cast.find(|c| c.get("name").and_then(Value::as_str) == Some(n)).ok_or_else(|| {
                let have: Vec<Option<String>> = self.entries("cast").map(named).collect();
                anyhow!("no cast member {} (have {})", n.repr(), have.repr())
            }),
        }
    }

    /// Collider specs, given inline or by the name of a `[colliders]` set.
    pub fn colliders<'a>(&'a self, spec: Option<&'a Value>) -> Result<&'a [Value]> {
        match spec {
            Some(Value::String(name)) => {
                let sets = self.data.get("colliders").and_then(Value::as_table);
                sets.and_then(|s| s.get(name)).and_then(Value::as_array).map(Vec::as_slice).ok_or_else(|| {
                    let have = pyjson::sorted(sets.into_iter().flat_map(|s| s.keys()));
                    anyhow!("no collider set {} in [colliders] (have {have})", name.repr())
                })
            }
            Some(Value::Array(a)) => Ok(a),
            Some(v) if truthy(v) => bail!("colliders = {}: expected a list or the name of a [colliders] set", v.repr()),
            _ => Ok(&[]),
        }
    }

    /// `tracks/<name>.json`: `{"frames": [...], "<channel>": [one value per frame], ...}`.
    pub fn track(&self, name: &str) -> Result<serde_json::Value> {
        let p = self.root.join("tracks").join(format!("{name}.json"));
        if !p.exists() {
            bail!("track {} not found ({})", name.repr(), p.display());
        }
        pyjson::read(&p)
    }

    // -------------------------------------------------------------------------------------------------- loading
    /// The project at `path`, a folder or its `mk.toml`.
    pub fn load(path: impl AsRef<Path>) -> Result<Project> {
        let mut path = resolve(path);
        if path.is_dir() {
            path.push(FILENAME);
        }
        if !path.exists() {
            bail!("{} not found", path.display());
        }
        let root = path.parent().unwrap_or(Path::new("/")).to_owned();
        let mut files = Vec::new();
        let mut data = read(&Source::File(path.clone()), &mut Vec::new(), &mut files)?;
        clip_grades(&mut data, &mut files)?;
        quad::add_wide_shots(&mut data)?;
        inline(&mut data, &root, &mut files)?;

        let none = toml::Table::new();
        let p = Table::new(data.get("project").and_then(Value::as_table).unwrap_or(&none), format!("{}: [project]", path.display()));
        let missing: Vec<&str> = ["fps", "frame0", "duration"].into_iter().filter(|k| !p.has(k)).collect();
        if !missing.is_empty() {
            return Err(anyhow!("{} needs {}", p.what(), missing.join(", ")));
        }
        let folder = root.file_name().unwrap_or_default().to_string_lossy();
        let name = p.str("name", &folder)?.to_owned();
        let (fps, frame0, duration) = (p.f64_req("fps")?, p.f64_req("frame0")?.trunc() as i64, p.f64_req("duration")?);
        let blend = p.str_opt("blend")?.filter(|b| !b.is_empty()).map(|b| under(&root, b));
        let mut outputs = Vec::new();
        for o in Table::new(&data, path.display().to_string()).tables("output")? {
            let size = vector::<2>(o.need("size")?, format_args!("{} size", o.what()))?;
            outputs.push(Output { name: o.str_req("name")?.to_owned(), size: size.map(|v| v as u32) });
        }
        Ok(Project { root, name, fps, frame0, duration, blend, outputs, data, files })
    }

    /// The nearest project at or above `start` (default: the working directory).
    pub fn find(start: Option<&Path>) -> Result<Option<Project>> {
        let mut here = resolve(start.unwrap_or(Path::new(".")));
        if here.is_file() {
            here.pop();
        }
        match here.ancestors().map(|d| d.join(FILENAME)).find(|p| p.exists()) {
            Some(p) => Project::load(p).map(Some),
            None => Ok(None),
        }
    }
}

/// A file of tables: one on the disk, or a look of the library.
#[derive(Clone, PartialEq)]
enum Source {
    File(PathBuf),
    Look(&'static str, &'static str),
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Source::File(p) => p.display().fmt(f),
            Source::Look(name, _) => write!(f, "{LOOK}{name}"),
        }
    }
}

/// The tables of `src` laid over those of the files its `[project] include` names, each read the same way and a later one
/// laid over an earlier one.
fn read(src: &Source, seen: &mut Vec<Source>, files: &mut Stood) -> Result<toml::Table> {
    if seen.contains(src) {
        let way: Vec<String> = seen.iter().chain([src]).map(Source::to_string).collect();
        bail!("include loops: {}", way.join(" -> "));
    }
    let text;
    let own: toml::Table = match src {
        Source::File(p) => {
            files.push((p.clone(), state(p)));
            text = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
            tomllib::loads(&text)
        }
        Source::Look(_, text) => tomllib::loads(text),
    }
    .map_err(|e| anyhow!("{src}: {e}"))?;
    let names: Vec<&str> = match own.get("project").and_then(|p| p.get("include")) {
        None => Vec::new(),
        Some(Value::String(s)) if !s.trim().is_empty() => vec![s],
        Some(v) => {
            let list = v.as_array().and_then(|a| {
                a.iter().map(|n| n.as_str().filter(|n| !n.trim().is_empty())).collect::<Option<Vec<_>>>()
            });
            list.ok_or_else(|| {
                let one = if v.is_str() { format!("[{}]", v.repr()) } else { v.repr() };
                anyhow!(
                    "{src}: [project] include = {one}: expected a file or a look (\"{LOOK}<name>\"), or a list of them"
                )
            })?
        }
    };
    let mut data = toml::Table::new();
    seen.push(src.clone());
    for name in names {
        data = over(data, read(&included(name, src)?, seen, files)?);
    }
    seen.pop();
    Ok(if data.is_empty() { own } else { over(data, own) })
}

/// The tables `own` laid over the tables `under`: tables merge key by key; a list of tables (`[[fx]]`) is joined, `own`'s
/// entries first, so where the first entry that fits counts the nearer file's does; anything else replaces what was there.
fn over(mut under: toml::Table, own: toml::Table) -> toml::Table {
    for (k, v) in own {
        match (under.get_mut(&k), v) {
            (Some(Value::Table(was)), Value::Table(v)) => *was = over(std::mem::take(was), v),
            (Some(Value::Array(was)), Value::Array(mut v)) if tables(was) && tables(&v) => {
                v.append(was);
                *was = v;
            }
            (Some(was), v) => *was = v,
            (None, v) => {
                under.insert(k, v);
            }
        }
    }
    under
}

fn tables(v: &[Value]) -> bool {
    v.iter().all(Value::is_table)
}

/// What an include of the file `by` names: a look of the library, or a path relative to that file's folder.
fn included(name: &str, by: &Source) -> Result<Source> {
    if let Some(look) = name.strip_prefix(LOOK) {
        let Some((n, text)) = LOOKS.iter().find(|(n, _)| *n == look) else {
            bail!("{by}: include {}: no such look (have {})", name.repr(), pyjson::sorted(LOOKS.iter().map(|(n, _)| n)));
        };
        return Ok(Source::Look(n, text));
    }
    let folder = match by {
        Source::File(p) => p.parent().unwrap_or(Path::new("/")),
        Source::Look(..) => Path::new("."),
    };
    let p = resolve(under(folder, name));
    if !p.is_file() {
        bail!("{by}: include {}: {} not found", name.repr(), p.display());
    }
    Ok(Source::File(p))
}

/// The frame effects of `kind`.
fn fx<'a>(data: &'a mut toml::Table, kind: &'a str) -> impl Iterator<Item = &'a mut toml::Table> {
    let fx = data.get_mut("fx").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_table_mut);
    fx.filter(move |fx| fx.get("kind").and_then(Value::as_str) == Some(kind))
}

/// Whether `clip` names a file rather than an asset of the registry.
fn is_file(clip: &str) -> bool {
    clip.contains(['/', '\\', '~'])
        || Path::new(clip).extension().is_some_and(|e| VIDEO_EXT.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// A cut-out that names its clip by a registry slug and gives no `grade` takes the grade stored with that clip (its
/// entry's `extra.grade`): a hand's skin is corrected once, where the clip is registered. An entry's own `grade` stands as
/// written (`false`: as shot).
fn clip_grades(data: &mut toml::Table, files: &mut Stood) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Entry {
        slug: String,
        extra: Option<Extra>,
    }
    #[derive(serde::Deserialize)]
    struct Extra {
        grade: Option<serde_json::Value>,
    }
    let mut registry: Option<Vec<Entry>> = None;
    for fx in fx(data, "cutout").filter(|fx| !fx.contains_key("grade")) {
        let Some(clip) = fx.get("clip").and_then(Value::as_str).filter(|c| !is_file(c)) else { continue };
        if registry.is_none() {
            let path = config::load()?.assets.join("registry.json");
            let named = || path.display().to_string();
            files.push((path.clone(), state(&path)));
            registry = Some(if path.exists() {
                serde_json::from_slice(&std::fs::read(&path).with_context(named)?).with_context(named)?
            } else {
                Vec::new()
            });
        }
        let entry = registry.iter().flatten().rev().find(|e| e.slug == clip);
        let grade = entry.and_then(|e| e.extra.as_ref()?.grade.as_ref());
        if let Some(grade) = grade.and_then(pyjson::to_toml) {
            fx.insert("grade".into(), grade);
        }
    }
    Ok(())
}

/// A formula entry's file read into it (`file` becomes {name, text}), and the pictures it reads as they lie from `root`.
fn formula(e: &mut toml::Table, root: &Path, files: &mut Stood) {
    if let Some(Value::String(name)) = e.get("file") {
        let p = under(root, name);
        files.push((p.clone(), state(&p)));
        let (key, said) = match std::fs::read_to_string(&p) {
            Ok(text) => ("text", text),
            Err(e) => ("error", e.to_string().split(" (os error").next().unwrap_or_default().to_owned()),
        };
        let file = toml::Table::from_iter([("name".to_owned(), Value::String(name.clone())), (key.to_owned(), Value::String(said))]);
        e.insert("file".into(), Value::Table(file));
    }
    for (_, v) in e.get_mut("reads").and_then(Value::as_table_mut).into_iter().flatten() {
        if let Value::String(p) = v
            && !["figure", "before", "after"].contains(&p.as_str())
        {
            *p = under(root, p.as_str()).to_string_lossy().into_owned();
        }
    }
}

/// The files some frame effects name, read into their entries: a dust's `strokes`, and the curves of a key's drift, a
/// stitch's floats and a tube's light (`values`; a curve that cannot be read is left without, and the check names it).
fn inline(data: &mut toml::Table, root: &Path, files: &mut Stood) -> Result<()> {
    for fx in fx(data, "dust") {
        let Some(Value::String(name)) = fx.get("strokes") else { continue };
        let p = under(root, name);
        files.push((p.clone(), state(&p)));
        let doc = std::fs::read(&p).map_err(anyhow::Error::from).and_then(|b| pyjson::loads(&b));
        let doc = doc.map_err(|e| anyhow!("[[fx]] dust: strokes {}: {e}", name.repr()))?;
        let strokes = if doc.is_object() { &doc["strokes"] } else { &doc };
        let strokes = pyjson::to_toml(strokes).ok_or_else(|| anyhow!("[[fx]] dust: strokes {}: no `strokes`", name.repr()))?;
        fx.insert("strokes".into(), strokes);
    }
    for fx in fx(data, "formula") {
        formula(fx, root, files);
        for (_, e) in fx.get_mut("aspect").and_then(Value::as_table_mut).into_iter().flatten() {
            if let Value::Table(e) = e {
                formula(e, root, files);
            }
        }
    }
    for (kind, part) in [("key", "drift"), ("stitch", "floats"), ("tube", "light")] {
        for fx in fx(data, kind) {
            let curve = fx.get_mut(part).and_then(|d| d.get_mut("curve")).and_then(Value::as_table_mut);
            let Some(curve) = curve else { continue };
            let text = |k: &str| curve.get(k).and_then(Value::as_str);
            let (Some(file), Some(way)) = (text("file"), text("path")) else { continue };
            let p = under(root, file);
            files.push((p.clone(), state(&p)));
            let Ok(doc) = pyjson::read(&p) else { continue };
            let values = way.split('.').try_fold(&doc, |v, k| v.as_object()?.get(k)).and_then(pyjson::to_toml);
            match values {
                Some(v) => drop(curve.insert("values".into(), v)),
                None => drop(curve.remove("values")),
            }
        }
    }
    Ok(())
}


/// The frames a `--frames` names: `181:280` (inclusive), `181:280:5` (a step), `100,140,200` (a list, ranges mixed in),
/// `t=1.5:3.0[:0.5]` (clip seconds), `all` (the project's clip). A frame between two whole ones keeps its fraction.
pub fn parse_frames(spec: &str, proj: Option<&Project>) -> Result<Vec<f64>> {
    let spec = spec.trim();
    let need = || {
        proj.ok_or_else(|| anyhow!("{} needs a project (mk.toml with fps, frame0, duration)", spec.repr()))
    };
    let real = |s: &str| {
        s.trim().parse::<f64>().map_err(|_| anyhow!("could not convert string to float: {}", s.repr()))
    };
    let int = |s: &str| {
        s.trim().parse::<i64>().map_err(|_| anyhow!("invalid literal for int() with base 10: {}", s.repr()))
    };
    let snap = |x: f64| {
        let r = x.round_ties_even();
        if (x - r).abs() < 1e-6 { r } else { x }
    };
    if spec.is_empty() {
        bail!("empty frame spec");
    }
    if spec == "all" {
        let p = need()?;
        return Ok((p.frame0..=p.last_frame()).map(|f| f as f64).collect());
    }
    if let Some(times) = spec.strip_prefix("t=") {
        let p = need()?;
        let parts = times.split(':').map(real).collect::<Result<Vec<_>>>()?;
        let [t0, t1, ..] = parts[..] else { return Ok(vec![snap(p.frame(parts[0]))]) };
        let step = parts.get(2).copied().unwrap_or(1.0 / p.fps);
        if step <= 0.0 || t1 < t0 {
            bail!("bad time range {}", spec.repr());
        }
        let times = (0u64..).map(|k| t0 + k as f64 * step).take_while(|t| *t <= t1 + 1e-9);
        let mut out: Vec<f64> = times.map(|t| snap(p.frame(t))).collect();
        // a range up to the clip's end ends on its last frame
        let end = p.last_frame() as f64 + 1.0;
        if out.iter().any(|f| *f < end) {
            out.retain(|f| *f < end);
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let bits: Vec<&str> = part.split(':').collect();
        let (a, b, step) = match bits[..] {
            [f] => {
                out.push(snap(real(f)?));
                continue;
            }
            [a, b] => (int(a)?, int(b)?, 1),
            [a, b, s] => (int(a)?, int(b)?, int(s)?),
            _ => bail!("bad range {}", part.repr()),
        };
        if step <= 0 || b < a {
            bail!("bad range {}", part.repr());
        }
        out.extend((a..=b).step_by(step as usize).map(|f| f as f64));
    }
    if out.is_empty() {
        bail!("no frames in {}", spec.repr());
    }
    Ok(out)
}
