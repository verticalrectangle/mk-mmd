//! What a check is asked in: the project, its cast, colliders, tracks and pictures; and how it reads its arguments.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result, anyhow, bail};
use mk_base::config::{expand, under};
use mk_base::np::py_round;
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr, from_toml};
use mkr_solve::geom::{Chain, Rig};
use serde_json::{Map, Value, json};

use crate::assets::Registry;
use crate::common;

/// A check's arguments, a report's detail.
pub type Table = Map<String, Value>;

/// A model's rig.json, as the checks read it.
pub struct RigFile {
    pub rig: Rig,
    /// Semantic bone name to the model's.
    pub map: HashMap<String, String>,
    /// Which chains branch.
    branching: Vec<bool>,
}

impl RigFile {
    fn read(path: &std::path::Path) -> Result<RigFile> {
        let v = pyjson::read(path)?;
        let map = v["map"].as_object().into_iter().flatten().filter_map(|(k, b)| Some((k.clone(), b.as_str()?.to_owned()))).collect();
        let branching = v["chains"].as_array().into_iter().flatten().map(|c| c["branching"].as_bool() == Some(true)).collect();
        let rig = serde_json::from_value(v).with_context(|| path.display().to_string())?;
        Ok(RigFile { rig, map, branching })
    }

    /// The model's name of a bone.
    pub fn bone<'a>(&'a self, name: &'a str) -> &'a str {
        self.map.get(name).map_or(name, String::as_str)
    }

    /// The bones of the collision bodies.
    pub fn body_bones(&self) -> impl Iterator<Item = &str> {
        self.rig.bodies.iter().filter(|b| b.geom.is_some()).filter_map(|b| b.bone.as_deref()).filter(|b| !b.is_empty())
    }

    /// The chains of `families` as the solver takes them: a branching one a trunk along its deepest branch, and branches
    /// that hang from the bone they grow from; a trunk bone ends at the head of the next.
    pub fn split_chains(&self, families: &[String]) -> Result<Vec<Chain>> {
        let mut out = Vec::new();
        for (c, &branching) in self.rig.chains.iter().zip(&self.branching).filter(|(c, _)| families.contains(&c.family)) {
            if !branching {
                out.push(c.clone());
                continue;
            }
            let n = c.bones.len();
            let mut kids: Vec<Vec<usize>> = vec![vec![]; n];
            for (i, &p) in c.parents.iter().enumerate() {
                if p >= 0 {
                    kids[p as usize].push(i);
                }
            }
            let mut height = vec![0; n];
            for i in (0..n).rev() {
                height[i] = 1 + kids[i].iter().map(|&k| height[k]).max().unwrap_or(0);
            }
            let mut todo = std::collections::VecDeque::from([(0, c.anchor.clone())]);
            while let Some((start, anchor)) = todo.pop_front() {
                let (mut seq, mut cur) = (vec![start], start);
                while let Some(&trunk) = kids[cur].iter().max_by_key(|&&k| (height[k], std::cmp::Reverse(k))) {
                    todo.extend(kids[cur].iter().filter(|&&k| k != trunk).map(|&k| (k, c.bones[cur].clone())));
                    seq.push(trunk);
                    cur = trunk;
                }
                let head = |i: usize| {
                    self.rig.bones.get(&c.bones[i]).map(|b| b.head).ok_or_else(|| anyhow!("the rig has no bone {}", c.bones[i].repr()))
                };
                let mut ends = seq[1..].iter().map(|&i| head(i)).collect::<Result<Vec<_>>>()?;
                ends.push(c.ends[cur]);
                out.push(Chain {
                    family: c.family.clone(),
                    root: Some(c.bones[start].clone()),
                    anchor,
                    bones: seq.iter().map(|&i| c.bones[i].clone()).collect(),
                    parents: (-1..seq.len() as i64 - 1).collect(),
                    ends,
                    body_radius: seq.iter().map(|&i| c.body_radius[i]).collect(),
                    ties: vec![],
                });
            }
        }
        Ok(out)
    }
}

/// The project a run of checks is of, when there is one.
pub struct Context<'a> {
    pub project: Option<&'a Project>,
    rigs: Mutex<HashMap<PathBuf, Arc<RigFile>>>,
}

/// The armature object a cast member gets: its `armature`, else its name with a capital and `_arm`.
fn armature_name(member: &toml::Table) -> Result<String> {
    let word = |k: &str| member.get(k).and_then(toml::Value::as_str).filter(|s| !s.is_empty());
    if let Some(a) = word("armature") {
        return Ok(a.to_owned());
    }
    let n = word("name").ok_or_else(|| anyhow!("a [[cast]] entry without a name"))?;
    let mut letters = n.chars();
    let first = letters.next().map(|c| c.to_uppercase().to_string()).unwrap_or_default();
    Ok(format!("{first}{}_arm", letters.as_str()))
}

impl<'a> Context<'a> {
    pub fn new(project: Option<&'a Project>) -> Context<'a> {
        Context { project, rigs: Mutex::default() }
    }

    /// The project, for a metric that has none without.
    pub fn need(&self, why: &str) -> Result<&'a Project> {
        self.project.ok_or_else(|| anyhow!("{why}"))
    }

    pub fn member(&self, args: &Table) -> Result<&'a toml::Table> {
        self.need("cast needs a project (mk.toml)")?.cast_member(args.get("cast").and_then(Value::as_str))
    }

    /// The armature object of the cast member the arguments mean.
    pub fn armature(&self, args: &Table) -> Result<String> {
        armature_name(self.member(args)?)
    }

    /// The armature the arguments mean ("" the scene's only one), and its model's description: `cast`, `armature`, `rig`.
    pub fn cast(&self, args: &Table) -> Result<(String, Option<Arc<RigFile>>)> {
        let mut arm = text(args, "armature").unwrap_or("").to_owned();
        let mut rig = text(args, "rig").map(PathBuf::from);
        let has_cast = self.project.is_some_and(|p| p.entries("cast").next().is_some());
        if text(args, "cast").is_some() || (has_cast && arm.is_empty() && rig.is_none()) {
            let c = self.member(args)?;
            arm = armature_name(c)?;
            let word = |k: &str| c.get(k).and_then(toml::Value::as_str).filter(|s| !s.is_empty());
            if let Some(r) = word("rig") {
                rig = Some(self.need("cast needs a project (mk.toml)")?.path(r));
            } else if let Some(a) = word("asset") {
                rig = Some(Registry::load()?.rig_path(a)?);
            }
        }
        let Some(path) = rig else { return Ok((arm, None)) };
        let mut path = expand(path);
        if let Some(p) = self.project {
            path = under(&p.root, path);
        }
        let mut kept = self.rigs.lock().expect("no reader panicked");
        let file = match kept.get(&path) {
            Some(f) => f.clone(),
            None => {
                let f = Arc::new(RigFile::read(&path)?);
                kept.insert(path, f.clone());
                f
            }
        };
        Ok((arm, Some(file)))
    }

    /// Collider specs given inline or as the name of a `[colliders]` set.
    pub fn colliders(&self, spec: Option<&Value>) -> Result<Vec<Value>> {
        match spec {
            Some(Value::String(name)) => {
                let p = self.project.ok_or_else(|| anyhow!("collider set {} needs a project", name.repr()))?;
                Ok(p.colliders(Some(&toml::Value::String(name.clone())))?.iter().map(from_toml).collect())
            }
            Some(Value::Array(a)) => Ok(a.clone()),
            _ => Ok(vec![]),
        }
    }

    /// `track:NAME.channel` on the frames; NaN where the track has no value.
    pub fn track(&self, reference: &str, frames: &[i64]) -> Result<Vec<Vec<f64>>> {
        let (name, channel) = reference["track:".len()..].split_once('.').unwrap_or((&reference["track:".len()..], ""));
        let p = self.project.ok_or_else(|| anyhow!("{reference}: tracks need a project"))?;
        let t = p.track(name)?;
        let have = || pyjson::sorted(t.as_object().into_iter().flatten().map(|e| e.0).filter(|k| *k != "frames"));
        let Some(values) = t[channel].as_array() else {
            bail!("{reference}: channel {} not in track {} (have {})", channel.repr(), name.repr(), have());
        };
        let numbers = |v: &Value| -> Vec<f64> {
            match v {
                Value::Array(a) => a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect(),
                Value::Bool(b) => vec![*b as u8 as f64],
                v => vec![v.as_f64().unwrap_or(f64::NAN)],
            }
        };
        let width = values.iter().find(|v| !v.is_null()).map_or(1, |v| numbers(v).len());
        let at: HashMap<i64, &Value> =
            t["frames"].as_array().into_iter().flatten().filter_map(|f| f.as_f64()).map(|f| f as i64).zip(values).collect();
        Ok(frames.iter().map(|f| match at.get(f) {
            Some(v) if !v.is_null() => numbers(v),
            _ => vec![f64::NAN; width],
        }).collect())
    }

    /// The pictures a glob names, relative to the project.
    pub fn images(&self, pattern: &str) -> Result<Vec<PathBuf>> {
        let base = self.project.map_or_else(|| std::env::current_dir().unwrap_or_default(), |p| p.root.clone());
        let files = common::glob(&under(&base, expand(pattern)));
        if files.is_empty() {
            bail!("no images match {}", pattern.repr());
        }
        Ok(files)
    }
}

// ------------------------------------------------------------------------------------------------ arguments
pub fn text<'a>(args: &'a Table, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

pub fn number(args: &Table, key: &str, default: f64) -> Result<f64> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| anyhow!("{key} = {}: a number is needed", v.repr())),
    }
}

/// A word or a list of them.
pub fn words(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
        _ => vec![],
    }
}

pub fn list(args: &Table, key: &str) -> Vec<String> {
    words(args.get(key))
}

/// A word or a list of them, or the default.
pub fn list_or(args: &Table, key: &str, default: &[&str]) -> Vec<String> {
    let l = list(args, key);
    if l.is_empty() { default.iter().map(|s| s.to_string()).collect() } else { l }
}

/// L, R or both.
pub fn sides(args: &Table) -> Vec<String> {
    list_or(args, "sides", &["L", "R"])
}

// ------------------------------------------------------------------------------------------------ numbers of a report
/// `round(v, digits)`
pub fn round(v: f64, digits: usize) -> Value {
    json!(py_round(v, digits))
}

/// The first index of the largest value.
pub fn argmax(v: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, x) in v.into_iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best.0
}

/// The five frames of the largest values, in order.
pub fn peaks(values: &[f64], frames: &[i64]) -> Value {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut f: Vec<i64> = order.iter().take(5).map(|&i| frames[i]).collect();
    f.sort_unstable();
    json!(f)
}

/// Runs of frames: `361-370, 375, 380-392`.
pub fn runs(frames: impl IntoIterator<Item = i64>) -> String {
    let mut out: Vec<[i64; 2]> = Vec::new();
    for f in frames {
        match out.last_mut() {
            Some(r) if r[1] + 1 == f => r[1] = f,
            _ => out.push([f, f]),
        }
    }
    out.iter().map(|[a, b]| if b > a { format!("{a}-{b}") } else { a.to_string() }).collect::<Vec<_>>().join(", ")
}

/// Counts by name, the largest first (those met first before their equals), at most `n`.
pub fn counted(counts: Vec<(String, usize)>, n: usize) -> Value {
    let mut c = counts;
    c.sort_by_key(|c| std::cmp::Reverse(c.1));
    c.truncate(n);
    Value::Object(c.into_iter().map(|(k, v)| (k, json!(v))).collect())
}

pub fn count(counts: &mut Vec<(String, usize)>, name: &str, n: usize) {
    match counts.iter_mut().find(|c| c.0 == name) {
        Some(c) => c.1 += n,
        None => counts.push((name.to_owned(), n)),
    }
}
