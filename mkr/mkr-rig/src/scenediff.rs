//! Two scene files compared datablock by datablock, by name: `mkr-rig diff A B` (docs/native_build.md, "Layer 3": the
//! scene a stage leaves through Blender's backend against the scene before a port, and later the native scene against
//! Blender's).
//!
//! Both are read whole ([`Side::read`]: [`Scene::read`] for its checks and the keys, and `scene.json` as a JSON tree
//! for the structure, so that every field the dump writes is compared, today's and tomorrow's). Compared:
//!
//! - `file`: the format, the Blender that wrote it, the enums' codes (not the `.blend`'s path, not the arrays' layout);
//! - `scene`: its settings and custom properties; `marker`s by name (frame order among equal names);
//! - `collection`s (children and objects as sets), `view_layer`s (layer collections by name);
//! - `object`s: every field and generic property, parent, parent inverse, the stored matrices, custom properties with
//!   their ranges and defaults, collections (a set); `constraint`s and `modifier`s by name in their stack's order;
//!   the pose's `pose_bone`s in the armature's order, each with its channels, IK settings and constraints;
//! - `armature`s with their rest `bone`s (parents first), `mesh`es, `shape_keys` with their `block`s in order,
//!   `curve`s (splines and points by position), `camera`s, `light`s, all generically;
//! - `action`s: their settings and `fcurve`s by `data_path[array_index]`, each its flags and modifiers and its KEYS:
//!   frames, values and handles within the tolerance, interpolation, handle types and easing exactly;
//! - `anim`: animation data by owner (`objects/NAME`, `materials/NAME/node_tree`): action, blend, NLA `track`s in
//!   order (bottom to top) with their `strip`s in order (their own F-curves, a meta strip's strips), `driver`s by their
//!   F-curve's `data_path[array_index]` (type, expression, `variable`s in order with their targets, the driver's
//!   F-curve and its keys).
//!
//! An order that carries no meaning does not matter (datablocks in the file, curves in an action, members of a
//! collection, drivers); an order that does is compared (constraint and modifier stacks, pose bones, rest bones, shape
//! key blocks, NLA tracks and strips, a driver's variables, keys, splines and points, every array).
//!
//! Numbers agree when `|a - b| <= tol * max(1, |a|, |b|)` (absolute below 1, relative above; `--tol`, default
//! [`TOL`]); a NaN equals a NaN, an infinity only itself. Keys are Blender's 32-bit floats as stored, compared in
//! 64-bit. Names that differ only by a per-run hash are mapped first ([`map_names`], `--map 'mmd_bind*'`): in each
//! `scene.json`'s text, before it is read, every name the pattern matches becomes `PREFIX#N[SUFFIX]`, numbered in the
//! order the names first come in that text (as `bakediff` does for bake.json): the dump writes the objects
//! (and their custom properties) before the actions, so a model's hashed nodes take their numbers from the order its
//! custom properties hold them, the same in two builds.
//!
//! Each difference is one [`Diff`]: a line a person can act on (`object 'x': rotation_mode 'XYZ' against
//! 'QUATERNION'`) and a path for `--ignore` globs (`object/x/rotation_mode`; `KIND/NAME` per level, then the field as
//! Python writes it: `object/Rig/pose_bone/upper/constraint/IK/props.pole_angle`, `action/A/fcurve/location[0]/keys`;
//! a glob that matches a datablock's path leaves out all of it; `*` crosses `/`). Keys of the matched F-curves are
//! compared in parallel (rayon), curve by curve; a curve's identical keys are found by comparing their bits.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::scene::{CurveKeys, KeyExt, Scene};

/// The default tolerance: well under one 32-bit step of a value above 8, above the noise of a value written once.
pub const TOL: f64 = 1e-6;

/// The top-level kinds, as `--only` and the paths name them.
pub const KINDS: [&str; 15] = [
    "file",
    "scene",
    "collection",
    "view_layer",
    "object",
    "armature",
    "mesh",
    "shape_keys",
    "curve",
    "camera",
    "light",
    "world",
    "material",
    "action",
    "anim",
];

/// `scene.json`'s lists of datablocks: (key, kind, how its records are compared).
const LISTS: [(&str, &str, Item); 13] = [
    ("collections", "collection", Item::Collection),
    ("view_layers", "view_layer", Item::Plain),
    ("objects", "object", Item::Object),
    ("armatures", "armature", Item::Armature),
    ("meshes", "mesh", Item::Plain),
    ("shape_keys", "shape_keys", Item::ShapeKeys),
    ("curves", "curve", Item::Plain),
    ("cameras", "camera", Item::Plain),
    ("lights", "light", Item::Plain),
    ("worlds", "world", Item::Plain),
    ("materials", "material", Item::Plain),
    ("actions", "action", Item::Action),
    ("anim", "anim", Item::Anim),
];

/// Blender's identifiers of the key codes (the codes `scene` checks the file against).
const INTERP: [&str; 13] =
    ["CONSTANT", "LINEAR", "BEZIER", "BACK", "BOUNCE", "CIRC", "CUBIC", "ELASTIC", "EXPO", "QUAD", "QUART", "QUINT", "SINE"];
const HANDLE: [&str; 5] = ["FREE", "AUTO", "VECTOR", "ALIGNED", "AUTO_CLAMPED"];
const EASING: [&str; 4] = ["AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT"];
const EXT_F32: [&str; 7] = ["handle_left.x", "handle_left.y", "handle_right.x", "handle_right.y", "back", "amplitude", "period"];
const EXT_U8: [&str; 3] = ["handle_left_type", "handle_right_type", "easing"];

#[derive(Debug, Clone)]
pub struct Options {
    /// See the module's doc for the rule.
    pub tol: f64,
    /// Globs over a difference's path: what they match is left out (a datablock, a field, a curve's keys).
    pub ignore: Vec<String>,
    /// Top-level kinds ([`KINDS`]) to compare; all when empty.
    pub only: Vec<String>,
}

impl Default for Options {
    fn default() -> Options {
        Options { tol: TOL, ignore: Vec::new(), only: Vec::new() }
    }
}

/// One side: its scene (keys, checks) and `scene.json` as a tree (hashed names mapped).
pub struct Side {
    pub scene: Scene,
    doc: Value,
}

impl Side {
    /// Reads the scene file in `dir`, its hashed names mapped by `map` ([`map_names`]); the scene and the tree in
    /// parallel.
    pub fn read(dir: impl AsRef<Path>, map: &[String]) -> Result<Side> {
        let dir = dir.as_ref();
        let (scene, doc) = rayon::join(
            || Scene::read(dir),
            || -> Result<Value> {
                let path = dir.join("scene.json");
                let text = std::fs::read_to_string(&path).with_context(|| format!("scene file: {}", path.display()))?;
                let text = map_names(&text, map)?;
                serde_json::from_str(&text).with_context(|| format!("scene file: {}", path.display()))
            },
        );
        Ok(Side { scene: scene?, doc: doc? })
    }
}

/// `text` with the names each pattern matches numbered in the order they first come: a pattern is a fixed start, one
/// `*` standing for the hash (an optional `-` and a run of ASCII letters and digits holding a digit) and an optional
/// fixed end; `mmd_bind*` makes `mmd_bind-9223363297650549922` `mmd_bind#0`.
pub fn map_names<'t>(text: &'t str, patterns: &[String]) -> Result<Cow<'t, str>> {
    let mut text = Cow::Borrowed(text);
    for p in patterns {
        let (pre, post) = p
            .split_once('*')
            .filter(|(pre, post)| !pre.is_empty() && !post.contains('*'))
            .ok_or_else(|| anyhow!("--map '{p}': a fixed start, one '*' for the hash, an optional fixed end (mmd_bind*)"))?;
        let mapped = {
            let t: &str = &text;
            let mut out = String::new();
            let mut seen: HashMap<&str, usize> = HashMap::new();
            let mut last = 0;
            for (i, _) in t.match_indices(pre) {
                if i < last {
                    continue;
                }
                let rest = &t[i + pre.len()..];
                let n = hash_len(rest);
                if n == 0 || !rest[n..].starts_with(post) {
                    continue;
                }
                if out.capacity() == 0 {
                    out.reserve(t.len());
                }
                let k = seen.len();
                let k = *seen.entry(&rest[..n]).or_insert(k);
                out.push_str(&t[last..i]);
                let _ = write!(out, "{pre}#{k}");
                last = i + pre.len() + n;
            }
            (last > 0).then(|| {
                out.push_str(&t[last..]);
                out
            })
        };
        if let Some(m) = mapped {
            text = Cow::Owned(m);
        }
    }
    Ok(text)
}

fn hash_len(s: &str) -> usize {
    let b = s.as_bytes();
    let start = usize::from(b.first() == Some(&b'-'));
    let run = b[start..].iter().take_while(|c| c.is_ascii_alphanumeric()).count();
    if b[start..start + run].iter().any(u8::is_ascii_digit) { start + run } else { 0 }
}

/// One difference.
#[derive(Debug, Clone)]
pub struct Diff {
    /// `object/Rig/pose_bone/upper/location`: what `--ignore` globs match.
    pub path: String,
    /// The line a person reads: `object 'Rig' pose_bone 'upper': location [0, 0.1, 0] against [0, 0.2, 0] (1.0e-1
    /// at [1])`.
    pub line: String,
    /// A numeric difference's largest `|a - b|` and the same over `max(1, |a|, |b|)` (what the tolerance bounds and
    /// the worst are ranked by).
    pub num: Option<(f64, f64)>,
    seq: usize,
}

/// Per kind: how many are only in A, only in B, differ, are the same.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    pub only_a: usize,
    pub only_b: usize,
    pub differ: usize,
    pub same: usize,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub tol: f64,
    /// Per kind in the order they first come (top-level kinds and those inside them: `pose_bone`, `fcurve`...).
    pub counts: Vec<(&'static str, Counts)>,
    /// In the walk's order (kind by kind, datablocks in A's order and then B's own).
    pub diffs: Vec<Diff>,
}

impl Report {
    pub fn same(&self) -> bool {
        self.diffs.is_empty()
    }

    pub fn counts(&self, kind: &str) -> Counts {
        self.counts.iter().find(|(k, _)| *k == kind).map(|c| c.1).unwrap_or_default()
    }

    /// The `worst` numeric differences, largest first.
    pub fn worst(&self, worst: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.diffs.len()).filter(|&i| self.diffs[i].num.is_some()).collect();
        idx.sort_by(|&i, &j| self.diffs[j].num.unwrap().1.total_cmp(&self.diffs[i].num.unwrap().1).then(i.cmp(&j)));
        idx.truncate(worst);
        idx
    }

    /// The report: the counts, the `worst` numeric differences, then every other difference.
    pub fn write(&self, out: &mut impl std::io::Write, worst: usize) -> std::io::Result<()> {
        writeln!(out, "tolerance {:e}: |a - b| <= tol * max(1, |a|, |b|); NaN equals NaN", self.tol)?;
        writeln!(out, "{:<12} {:>8} {:>8} {:>8} {:>8}", "kind", "only A", "only B", "differ", "same")?;
        for (k, c) in &self.counts {
            writeln!(out, "{:<12} {:>8} {:>8} {:>8} {:>8}", k, c.only_a, c.only_b, c.differ, c.same)?;
        }
        let top = self.worst(worst);
        if !top.is_empty() {
            writeln!(out, "worst {} numeric (of {}):", top.len(), self.diffs.iter().filter(|d| d.num.is_some()).count())?;
            for &i in &top {
                writeln!(out, "  {}", self.diffs[i].line)?;
            }
        }
        if self.diffs.len() > top.len() {
            writeln!(out, "{}differences ({}):", if top.is_empty() { "" } else { "other " }, self.diffs.len() - top.len())?;
            let shown: BTreeSet<usize> = top.into_iter().collect();
            for (i, d) in self.diffs.iter().enumerate() {
                if !shown.contains(&i) {
                    writeln!(out, "  {}", d.line)?;
                }
            }
        }
        if self.same() {
            writeln!(out, "SAME")
        } else {
            writeln!(out, "DIFFERENT: {} differences", self.diffs.len())
        }
    }

    pub fn to_json(&self) -> Value {
        let counts: Map<String, Value> = self
            .counts
            .iter()
            .map(|(k, c)| {
                (k.to_string(), json!({"only_a": c.only_a, "only_b": c.only_b, "differ": c.differ, "same": c.same}))
            })
            .collect();
        let diffs: Vec<Value> = self
            .diffs
            .iter()
            .map(|d| {
                let (abs, scaled) = d.num.map_or((None, None), |(a, s)| (Some(finite(a)), Some(finite(s))));
                json!({"path": d.path, "line": d.line, "diff": abs, "scaled": scaled})
            })
            .collect();
        json!({"same": self.same(), "tol": self.tol, "counts": counts, "diffs": diffs})
    }
}

fn finite(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { json!(x.to_string()) }
}

/// Compares two scene files.
pub fn diff(a: &Side, b: &Side, opt: &Options) -> Result<Report> {
    for k in &opt.only {
        ensure!(KINDS.contains(&k.as_str()), "--only {k}: not one of {}", KINDS.join(", "));
    }
    let mut w = Walk {
        a,
        b,
        tol: opt.tol,
        ignore: &opt.ignore,
        epath: String::new(),
        label: String::new(),
        field: String::new(),
        open: Vec::new(),
        entities: Vec::new(),
        diffs: Vec::new(),
        jobs: Vec::new(),
        seq: 0,
    };
    let wanted = |k: &str| opt.only.is_empty() || opt.only.iter().any(|o| o == k);
    if wanted("file") {
        if let Some(s) = w.enter("file", None, State::Both) {
            for key in ["format", "blender", "enums"] {
                let m = w.push_key(key);
                if !w.ignored() {
                    w.val(&a.doc[key], &b.doc[key]);
                }
                w.pop(m);
            }
            w.close(s);
        }
    }
    if wanted("scene") {
        let name = a.doc["scene"]["name"].as_str().unwrap_or("");
        if let Some(s) = w.enter("scene", Some(name), State::Both) {
            w.item(Item::Scene, &a.doc["scene"], &b.doc["scene"]);
            w.close(s);
        }
    }
    for (key, kind, item) in LISTS {
        if !wanted(kind) {
            continue;
        }
        let la = list(&a.doc[key], |v| key_of(item, v))?;
        let lb = list(&b.doc[key], |v| key_of(item, v))?;
        w.named(kind, item, &la, &lb, false);
    }

    let tol = opt.tol;
    let found: Vec<(usize, Vec<Note>)> = w
        .jobs
        .par_iter()
        .enumerate()
        .filter_map(|(j, job)| {
            let n = keys_apart(a.scene.keys(job.a), b.scene.keys(job.b), tol);
            (!n.is_empty()).then_some((j, n))
        })
        .collect();
    for (j, notes) in found {
        let job = &w.jobs[j];
        for &e in &job.open {
            w.entities[e].differs = true;
        }
        for (rest, num) in notes {
            w.diffs.push(Diff { path: job.path.clone(), line: format!("{}: {rest}", job.label), num, seq: job.seq });
        }
    }
    w.diffs.sort_by_key(|d| d.seq);

    let mut counts: Vec<(&'static str, Counts)> = Vec::new();
    for e in &w.entities {
        let i = match counts.iter().position(|(k, _)| *k == e.kind) {
            Some(i) => i,
            None => {
                counts.push((e.kind, Counts::default()));
                counts.len() - 1
            }
        };
        let c = &mut counts[i].1;
        match (e.state, e.differs) {
            (State::OnlyA, _) => c.only_a += 1,
            (State::OnlyB, _) => c.only_b += 1,
            (State::Both, true) => c.differ += 1,
            (State::Both, false) => c.same += 1,
        }
    }
    Ok(Report { tol, counts, diffs: w.diffs })
}

/// How a record's fields are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Item {
    Plain,
    Scene,
    Collection,
    Object,
    Pose,
    PoseBone,
    Armature,
    ShapeKeys,
    Action,
    FCurve,
    Anim,
    Track,
    Strip,
    Driver,
    Marker,
}

#[derive(Debug, Clone, Copy)]
enum Rule {
    Skip,
    Plain,
    /// A list of names whose order is not meaning.
    Set,
    Sub(Item),
    /// Records by name in an order that is meaning: (kind, item).
    Stack(&'static str, Item),
    Markers,
    /// F-curve indices, the curves by `data_path[array_index]`.
    Curves,
    Drivers,
}

fn rule(item: Item, key: &str) -> Rule {
    use Item as I;
    match (item, key) {
        (I::Scene, "markers") => Rule::Markers,
        (I::Collection, "children" | "objects") | (I::Object, "collections") => Rule::Set,
        (I::Object | I::PoseBone, "constraints") => Rule::Stack("constraint", I::Plain),
        (I::Object, "modifiers") => Rule::Stack("modifier", I::Plain),
        (I::Object, "pose") => Rule::Sub(I::Pose),
        (I::Pose, "bones") => Rule::Stack("pose_bone", I::PoseBone),
        (I::Armature, "bones") => Rule::Stack("bone", I::Plain),
        (I::ShapeKeys, "blocks") => Rule::Stack("block", I::Plain),
        (I::Action | I::Strip, "fcurves") => Rule::Curves,
        (I::FCurve, "keys" | "ext") | (I::Anim, "owner") | (I::Driver, "fcurve") => Rule::Skip,
        (I::Anim, "nla_tracks") => Rule::Stack("track", I::Track),
        (I::Anim, "drivers") => Rule::Drivers,
        (I::Track | I::Strip, "strips") => Rule::Stack("strip", I::Strip),
        (I::Driver, "variables") => Rule::Stack("variable", I::Plain),
        _ => Rule::Plain,
    }
}

/// A record's name in its list.
fn key_of(item: Item, v: &Value) -> Result<String> {
    if item == Item::Anim {
        let o = &v["owner"];
        let (Some(c), Some(n)) = (o["collection"].as_str(), o["name"].as_str()) else {
            bail!("scene file: animation data without an owner: {}", show(o))
        };
        return Ok(match o["embedded"].as_str() {
            Some(e) => format!("{c}/{n}/{e}"),
            None => format!("{c}/{n}"),
        });
    }
    v["name"].as_str().map(str::to_string).ok_or_else(|| anyhow!("scene file: a record without a name: {}", show(v)))
}

/// A list's records by name; a name that comes again gets `#2`, `#3`...
fn list<'v>(v: &'v Value, key: impl Fn(&'v Value) -> Result<String>) -> Result<Vec<(String, &'v Value)>> {
    match v {
        Value::Array(a) => keyed(a, key),
        Value::Null => Ok(Vec::new()),
        _ => bail!("scene file: not a list: {}", show(v)),
    }
}

fn keyed<'v>(
    items: impl IntoIterator<Item = &'v Value>,
    key: impl Fn(&'v Value) -> Result<String>,
) -> Result<Vec<(String, &'v Value)>> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    items
        .into_iter()
        .map(|x| {
            let k = key(x)?;
            let n = seen.entry(k.clone()).or_insert(0);
            *n += 1;
            Ok((if *n > 1 { format!("{k}#{n}") } else { k }, x))
        })
        .collect()
}

/// A driver list's drivers by their F-curve's `data_path[array_index]`.
fn driver_list<'v>(side: &Side, v: &'v Value) -> Option<Vec<(String, &'v Value)>> {
    let fc = &side.doc["fcurves"];
    list(v, |d| {
        let i = d["fcurve"].as_u64().ok_or_else(|| anyhow!("a driver without its F-curve"))? as usize;
        curve_key(&fc[i]).ok_or_else(|| anyhow!("a driver's F-curve without a path"))
    })
    .ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Both,
    OnlyA,
    OnlyB,
}

/// Markers in frame order (the order of equal names).
fn by_frame(v: &Value) -> Option<Vec<&Value>> {
    let mut m: Vec<&Value> = v.as_array()?.iter().collect();
    m.sort_by(|p, q| number(&p["frame"]).unwrap_or(0.0).total_cmp(&number(&q["frame"]).unwrap_or(0.0)));
    Some(m)
}

struct Entity {
    kind: &'static str,
    state: State,
    differs: bool,
}

/// A matched pair of F-curves whose keys are compared after the walk, in parallel.
struct Job {
    a: usize,
    b: usize,
    label: String,
    path: String,
    seq: usize,
    open: Vec<usize>,
}

struct Saved {
    epath: usize,
    label: usize,
    field: String,
}

type Note = (String, Option<(f64, f64)>);

struct Walk<'s> {
    a: &'s Side,
    b: &'s Side,
    tol: f64,
    ignore: &'s [String],
    /// `object/Rig/pose_bone/upper`.
    epath: String,
    /// `object 'Rig' pose_bone 'upper'`.
    label: String,
    /// The field inside the innermost record: `props.dof.focus_distance`, `targets[0].id`.
    field: String,
    /// The records being walked (indices into `entities`): a difference marks them all.
    open: Vec<usize>,
    entities: Vec<Entity>,
    diffs: Vec<Diff>,
    jobs: Vec<Job>,
    seq: usize,
}

impl Walk<'_> {
    fn path(&self) -> String {
        if self.field.is_empty() { self.epath.clone() } else { format!("{}/{}", self.epath, self.field) }
    }

    fn ignored(&self) -> bool {
        if self.ignore.is_empty() {
            return false;
        }
        let p = self.path();
        self.ignore.iter().any(|g| glob(g.as_bytes(), p.as_bytes()))
    }

    fn note(&mut self, rest: String, num: Option<(f64, f64)>) {
        let line = if self.field.is_empty() {
            format!("{}: {rest}", self.label)
        } else {
            format!("{}: {} {rest}", self.label, self.field)
        };
        for &e in &self.open {
            self.entities[e].differs = true;
        }
        self.seq += 1;
        self.diffs.push(Diff { path: self.path(), line, num, seq: self.seq });
    }

    /// Steps into a record (`None` when a glob leaves it out).
    fn enter(&mut self, kind: &'static str, name: Option<&str>, state: State) -> Option<Saved> {
        let saved = Saved { epath: self.epath.len(), label: self.label.len(), field: std::mem::take(&mut self.field) };
        if !self.epath.is_empty() {
            self.epath.push('/');
            self.label.push(' ');
        }
        self.epath.push_str(kind);
        self.label.push_str(kind);
        if let Some(n) = name {
            self.epath.push('/');
            self.epath.push_str(n);
            // A curve's or a driver's `data_path[array_index]` holds quotes of its own.
            let _ = if kind == "fcurve" || kind == "driver" { write!(self.label, " {n}") } else { write!(self.label, " '{n}'") };
        }
        if self.ignored() {
            self.leave(saved);
            return None;
        }
        self.entities.push(Entity { kind, state, differs: false });
        self.open.push(self.entities.len() - 1);
        Some(saved)
    }

    /// Steps out of a record's path and label (`close` also ends the record `enter` opened).
    fn leave(&mut self, s: Saved) {
        self.epath.truncate(s.epath);
        self.label.truncate(s.label);
        self.field = s.field;
    }

    fn push_key(&mut self, k: &str) -> usize {
        let m = self.field.len();
        if !self.field.is_empty() {
            self.field.push('.');
        }
        self.field.push_str(k);
        m
    }

    fn push_index(&mut self, i: usize) -> usize {
        let m = self.field.len();
        let _ = write!(self.field, "[{i}]");
        m
    }

    fn pop(&mut self, m: usize) {
        self.field.truncate(m);
    }

    fn only(&mut self, kind: &'static str, name: &str, state: State) {
        if let Some(s) = self.enter(kind, Some(name), state) {
            self.note(if state == State::OnlyA { "only in A".into() } else { "only in B".into() }, None);
            self.close(s);
        }
    }

    /// Leaves a record `enter` opened.
    fn close(&mut self, s: Saved) {
        self.open.pop();
        self.leave(s);
    }

    /// Two values of the same field.
    fn val(&mut self, a: &Value, b: &Value) {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) if !is_id(x) && !is_id(y) => self.map(Item::Plain, x, y),
            (Value::Array(x), Value::Array(y)) => self.array(x, y),
            _ => match (number(a), number(b)) {
                (Some(x), Some(y)) => {
                    if let Some(d) = apart(x, y, self.tol) {
                        let (sx, sy) = fmt2(x, y);
                        self.note(format!("{sx} against {sy} ({})", sci(d.0)), Some(d));
                    }
                }
                _ => {
                    if a != b {
                        self.note(format!("{} against {}", show(a), show(b)), None);
                    }
                }
            },
        }
    }

    /// Two records of `item`, or two values where one is not a record.
    fn item(&mut self, item: Item, a: &Value, b: &Value) {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => self.map(item, x, y),
            _ => self.val(a, b),
        }
    }

    fn map(&mut self, item: Item, x: &Map<String, Value>, y: &Map<String, Value>) {
        // side by side in the order of their names, whatever order each file has them in
        let mut sides = [x, y].map(|m| m.iter().collect::<Vec<_>>());
        sides.iter_mut().for_each(|s| s.sort_unstable_by_key(|(k, _)| *k));
        let [mut i, mut j] = sides.map(|s| s.into_iter().peekable());
        loop {
            let (k, va, vb) = match (i.peek(), j.peek()) {
                (None, None) => break,
                (Some((ka, _)), Some((kb, _))) if ka == kb => {
                    let ((k, va), (_, vb)) = (i.next().unwrap(), j.next().unwrap());
                    (k, Some(va), Some(vb))
                }
                (Some((ka, _)), Some((kb, _))) if ka < kb => {
                    let (k, va) = i.next().unwrap();
                    (k, Some(va), None)
                }
                (Some(_), None) => {
                    let (k, va) = i.next().unwrap();
                    (k, Some(va), None)
                }
                _ => {
                    let (k, vb) = j.next().unwrap();
                    (k, None, Some(vb))
                }
            };
            let r = rule(item, k);
            if matches!(r, Rule::Skip) {
                continue;
            }
            let m = self.push_key(k);
            if !self.ignored() {
                match (va, vb) {
                    (Some(a), Some(b)) => self.field_by(r, a, b),
                    (Some(a), None) => self.note(format!("only in A ({})", show(a)), None),
                    (None, Some(b)) => self.note(format!("only in B ({})", show(b)), None),
                    (None, None) => {}
                }
            }
            self.pop(m);
        }
    }

    fn field_by(&mut self, r: Rule, a: &Value, b: &Value) {
        match r {
            Rule::Skip => {}
            Rule::Plain => self.val(a, b),
            Rule::Sub(item) => self.item(item, a, b),
            Rule::Set => self.set(a, b),
            Rule::Stack(kind, item) => match (list(a, |v| key_of(item, v)), list(b, |v| key_of(item, v))) {
                (Ok(la), Ok(lb)) => self.named(kind, item, &la, &lb, true),
                _ => self.val(a, b),
            },
            Rule::Markers => self.markers(a, b),
            Rule::Curves => self.curves(a, b),
            Rule::Drivers => self.drivers(a, b),
        }
    }

    /// Records matched by name; `ordered`: their order is meaning, a change of it is a difference.
    fn named(&mut self, kind: &'static str, item: Item, la: &[(String, &Value)], lb: &[(String, &Value)], ordered: bool) {
        let ia: HashMap<&str, usize> = la.iter().enumerate().map(|(i, (k, _))| (k.as_str(), i)).collect();
        let ib: HashMap<&str, usize> = lb.iter().enumerate().map(|(i, (k, _))| (k.as_str(), i)).collect();
        if ordered {
            self.order(la.iter().map(|x| x.0.as_str()), lb.iter().map(|x| x.0.as_str()), &ia, &ib);
        }
        for (k, va) in la {
            match ib.get(k.as_str()) {
                Some(&j) => {
                    if let Some(s) = self.enter(kind, Some(k), State::Both) {
                        self.item(item, va, lb[j].1);
                        self.close(s);
                    }
                }
                None => self.only(kind, k, State::OnlyA),
            }
        }
        for (k, _) in lb {
            if !ia.contains_key(k.as_str()) {
                self.only(kind, k, State::OnlyB);
            }
        }
    }

    /// The order of the names both sides have.
    fn order<'k>(
        &mut self,
        la: impl Iterator<Item = &'k str>,
        lb: impl Iterator<Item = &'k str>,
        ia: &HashMap<&str, usize>,
        ib: &HashMap<&str, usize>,
    ) {
        let ca: Vec<&str> = la.filter(|k| ib.contains_key(k)).collect();
        let cb: Vec<&str> = lb.filter(|k| ia.contains_key(k)).collect();
        if let Some(i) = ca.iter().zip(&cb).position(|(x, y)| x != y) {
            let few = |c: &[&str]| {
                let mut s: Vec<String> = c[i..].iter().take(4).map(|k| format!("'{k}'")).collect();
                if c.len() > i + 4 {
                    s.push("...".into());
                }
                s.join(", ")
            };
            self.note(format!("order from {i}: {} against {}", few(&ca), few(&cb)), None);
        }
    }

    fn set(&mut self, a: &Value, b: &Value) {
        let strs = |v: &Value| -> Option<BTreeSet<String>> {
            v.as_array()?.iter().map(|x| x.as_str().map(str::to_string)).collect()
        };
        let (Some(x), Some(y)) = (strs(a), strs(b)) else { return self.val(a, b) };
        let only = |p: &BTreeSet<String>, q: &BTreeSet<String>| -> Vec<String> {
            p.difference(q).map(|k| format!("'{k}'")).collect()
        };
        let (oa, ob) = (only(&x, &y), only(&y, &x));
        if !oa.is_empty() || !ob.is_empty() {
            let mut s = String::new();
            if !oa.is_empty() {
                let _ = write!(s, "only in A [{}]", oa.join(", "));
            }
            if !ob.is_empty() {
                let _ = write!(s, "{}only in B [{}]", if s.is_empty() { "" } else { "; " }, ob.join(", "));
            }
            self.note(s, None);
        }
    }

    fn array(&mut self, x: &[Value], y: &[Value]) {
        let nums = |v: &[Value]| !v.is_empty() && v.iter().all(|e| number(e).is_some());
        if nums(x) && nums(y) {
            return self.numbers(x, y);
        }
        if x.len() != y.len() {
            return self.note(
                format!("{} items against {}: {} against {}", x.len(), y.len(), show_list(x), show_list(y)),
                None,
            );
        }
        for (i, (a, b)) in x.iter().zip(y).enumerate() {
            let m = self.push_index(i);
            if !self.ignored() {
                self.val(a, b);
            }
            self.pop(m);
        }
    }

    fn numbers(&mut self, x: &[Value], y: &[Value]) {
        if x.len() != y.len() {
            return self.note(
                format!("{} numbers against {}: {} against {}", x.len(), y.len(), show_list(x), show_list(y)),
                None,
            );
        }
        let mut worst: Option<(f64, f64, usize)> = None;
        let mut n = 0;
        for (i, (a, b)) in x.iter().zip(y).enumerate() {
            if let Some((d, s)) = apart(number(a).unwrap(), number(b).unwrap(), self.tol) {
                n += 1;
                if worst.is_none_or(|w| s > w.1) {
                    worst = Some((d, s, i));
                }
            }
        }
        let Some((d, s, i)) = worst else { return };
        let line = if x.len() <= 16 {
            let at = if x.len() > 1 { format!(" at [{i}]") } else { String::new() };
            format!("{} against {} ({}{at})", show_list(x), show_list(y), sci(d))
        } else {
            let (sa, sb) = fmt2(number(&x[i]).unwrap(), number(&y[i]).unwrap());
            format!("[{i}] {sa} against {sb} ({}); {n} of {} apart", sci(d), x.len())
        };
        self.note(line, Some((d, s)));
    }

    fn markers(&mut self, a: &Value, b: &Value) {
        let (Some(ma), Some(mb)) = (by_frame(a), by_frame(b)) else { return self.val(a, b) };
        let (Ok(la), Ok(lb)) = (keyed(ma, |x| key_of(Item::Marker, x)), keyed(mb, |x| key_of(Item::Marker, x))) else {
            return self.val(a, b);
        };
        self.named("marker", Item::Marker, &la, &lb, false);
    }

    /// F-curves named by index (an action's, a strip's), matched by `data_path[array_index]`.
    fn curves(&mut self, a: &Value, b: &Value) {
        let (Some(la), Some(lb)) = (self.curve_list(self.a, a), self.curve_list(self.b, b)) else {
            return self.val(a, b);
        };
        let ia: HashMap<&str, usize> = la.iter().map(|(k, i)| (k.as_str(), *i)).collect();
        let ib: HashMap<&str, usize> = lb.iter().map(|(k, i)| (k.as_str(), *i)).collect();
        for (k, i) in &la {
            match ib.get(k.as_str()) {
                Some(&j) => {
                    if let Some(s) = self.enter("fcurve", Some(k), State::Both) {
                        self.fcurve(*i, j);
                        self.close(s);
                    }
                }
                None => self.only("fcurve", k, State::OnlyA),
            }
        }
        for (k, _) in &lb {
            if !ia.contains_key(k.as_str()) {
                self.only("fcurve", k, State::OnlyB);
            }
        }
    }

    fn curve_list(&self, side: &Side, v: &Value) -> Option<Vec<(String, usize)>> {
        let fc = &side.doc["fcurves"];
        let mut seen: HashMap<String, usize> = HashMap::new();
        v.as_array()?
            .iter()
            .map(|i| {
                let i = i.as_u64()? as usize;
                let k = curve_key(&fc[i])?;
                let n = seen.entry(k.clone()).or_insert(0);
                *n += 1;
                Some((if *n > 1 { format!("{k}#{n}") } else { k }, i))
            })
            .collect()
    }

    /// F-curve `i` of A against `j` of B: its fields here, its keys as a job.
    fn fcurve(&mut self, i: usize, j: usize) {
        let (fa, fb) = (&self.a.doc["fcurves"][i], &self.b.doc["fcurves"][j]);
        self.item(Item::FCurve, fa, fb);
        let m = self.push_key("keys");
        if !self.ignored() {
            self.seq += 1;
            let label = if m == 0 { self.label.clone() } else { format!("{} {}", self.label, &self.field[..m]) };
            self.jobs.push(Job { a: i, b: j, label, path: self.path(), seq: self.seq, open: self.open.clone() });
        }
        self.pop(m);
    }

    fn drivers(&mut self, a: &Value, b: &Value) {
        let (Some(la), Some(lb)) = (driver_list(self.a, a), driver_list(self.b, b)) else { return self.val(a, b) };
        let ia: HashMap<&str, usize> = la.iter().enumerate().map(|(i, (k, _))| (k.as_str(), i)).collect();
        let ib: HashMap<&str, usize> = lb.iter().enumerate().map(|(i, (k, _))| (k.as_str(), i)).collect();
        for (k, da) in &la {
            match ib.get(k.as_str()) {
                Some(&j) => {
                    if let Some(s) = self.enter("driver", Some(k), State::Both) {
                        let db = lb[j].1;
                        self.item(Item::Driver, da, db);
                        if let (Some(ci), Some(cj)) = (da["fcurve"].as_u64(), db["fcurve"].as_u64()) {
                            let m = self.push_key("fcurve");
                            if !self.ignored() {
                                self.fcurve(ci as usize, cj as usize);
                            }
                            self.pop(m);
                        }
                        self.close(s);
                    }
                }
                None => self.only("driver", k, State::OnlyA),
            }
        }
        for (k, _) in &lb {
            if !ia.contains_key(k.as_str()) {
                self.only("driver", k, State::OnlyB);
            }
        }
    }
}

fn curve_key(fc: &Value) -> Option<String> {
    Some(format!("{}[{}]", fc["data_path"].as_str()?, fc["array_index"].as_i64()?))
}

/// Two curves' keys: their count; else the worst numeric key (frame, value, handles, back, amplitude, period), the
/// first key of another interpolation, the first of other handle types or easing, with how many keys each.
fn keys_apart(a: CurveKeys, b: CurveKeys, tol: f64) -> Vec<Note> {
    let mut out = Vec::new();
    let (na, nb) = (a.len(), b.len());
    if na != nb {
        let span = |k: &CurveKeys| match (k.frame.first(), k.frame.last()) {
            (Some(&s), Some(&e)) => format!("{}..{}", fmt(s as f64), fmt(e as f64)),
            _ => "none".into(),
        };
        let mut s = format!("{na} keys against {nb} (frames {} against {})", span(&a), span(&b));
        if let Some(i) = (0..na.min(nb)).find(|&i| apart(a.frame[i] as f64, b.frame[i] as f64, tol).is_some()) {
            let (fa, fb) = fmt2(a.frame[i] as f64, b.frame[i] as f64);
            let _ = write!(s, "; first apart at key {i}: frame {fa} against {fb}");
        }
        out.push((s, None));
        return out;
    }
    let bits = |x: &[f32], y: &[f32]| bytemuck::cast_slice::<f32, u32>(x) == bytemuck::cast_slice::<f32, u32>(y);
    let ext_bits = |x: Option<KeyExt>, y: Option<KeyExt>| match (x, y) {
        (Some(x), Some(y)) => {
            bytemuck::cast_slice::<[f32; 7], u32>(x.f32) == bytemuck::cast_slice::<[f32; 7], u32>(y.f32) && x.u8 == y.u8
        }
        (None, None) => true,
        _ => false,
    };
    if bits(a.frame, b.frame) && bits(a.value, b.value) && a.interp == b.interp && ext_bits(a.ext, b.ext) {
        return out;
    }
    let at = |i: usize| fmt(a.frame[i] as f64);

    // (scaled, abs, key, what, a, b)
    let mut worst: Option<(f64, f64, usize, &str, f64, f64)> = None;
    let mut n = 0;
    let mut consider = |i: usize, what: &'static str, x: f32, y: f32, hit: &mut bool| {
        if let Some((d, s)) = apart(x as f64, y as f64, tol) {
            *hit = true;
            if worst.is_none_or(|w| s > w.0) {
                worst = Some((s, d, i, what, x as f64, y as f64));
            }
        }
    };
    for i in 0..na {
        let mut hit = false;
        consider(i, "frame", a.frame[i], b.frame[i], &mut hit);
        consider(i, "value", a.value[i], b.value[i], &mut hit);
        if let (Some(ea), Some(eb)) = (a.ext, b.ext) {
            for c in 0..7 {
                consider(i, EXT_F32[c], ea.f32[i][c], eb.f32[i][c], &mut hit);
            }
        }
        n += usize::from(hit);
    }
    if let Some((s, d, i, what, x, y)) = worst {
        let (sx, sy) = fmt2(x, y);
        out.push((
            format!("key {i} (frame {}): {what} {sx} against {sy} ({}); {n} of {na} keys apart", at(i), sci(d)),
            Some((d, s)),
        ));
    }
    let code = |names: &[&str], c: u8| names.get(c as usize).map_or_else(|| format!("code {c}"), |s| s.to_string());
    let mut bad = (0..na).filter(|&i| a.interp[i] != b.interp[i]);
    if let Some(i) = bad.next() {
        out.push((
            format!(
                "key {i} (frame {}): interpolation {} against {}; {} of {na} keys",
                at(i),
                code(&INTERP, a.interp[i]),
                code(&INTERP, b.interp[i]),
                1 + bad.count()
            ),
            None,
        ));
    }
    match (a.ext, b.ext) {
        (Some(ea), Some(eb)) => {
            for (c, what) in EXT_U8.iter().enumerate() {
                let names: &[&str] = if c < 2 { &HANDLE } else { &EASING };
                let mut bad = (0..na).filter(|&i| ea.u8[i][c] != eb.u8[i][c]);
                if let Some(i) = bad.next() {
                    out.push((
                        format!(
                            "key {i} (frame {}): {what} {} against {}; {} of {na} keys",
                            at(i),
                            code(names, ea.u8[i][c]),
                            code(names, eb.u8[i][c]),
                            1 + bad.count()
                        ),
                        None,
                    ));
                }
            }
        }
        (Some(_), None) => out.push(("handles in A only".into(), None)),
        (None, Some(_)) => out.push(("handles in B only".into(), None)),
        (None, None) => {}
    }
    out
}

/// `None` when `x` and `y` agree within `tol` (see the module's doc), else `(|x - y|, |x - y| / max(1, |x|, |y|))`
/// (infinite against a NaN or an infinity of the other sign).
fn apart(x: f64, y: f64, tol: f64) -> Option<(f64, f64)> {
    if x == y || (x.is_nan() && y.is_nan()) {
        return None;
    }
    let d = (x - y).abs();
    let s = d / 1f64.max(x.abs()).max(y.abs());
    if s <= tol { None } else { Some((d, if s.is_nan() { f64::INFINITY } else { s })) }
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            "nan" => Some(f64::NAN),
            _ => None,
        },
        _ => None,
    }
}

fn is_id(m: &Map<String, Value>) -> bool {
    m.contains_key("id_type") && m.contains_key("name")
}

/// A number with 7 significant digits, an integer without a point.
fn fmt(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == x.trunc() && x.abs() < 1e15 {
        return format!("{}", x as i64);
    }
    let a = x.abs();
    if !(1e-4..1e9).contains(&a) {
        return format!("{x:.6e}");
    }
    let decimals = (6 - a.log10().floor() as i32).clamp(0, 15) as usize;
    let s = format!("{x:.decimals$}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

/// Two numbers that differ, with every digit when 7 do not tell them apart.
fn fmt2(x: f64, y: f64) -> (String, String) {
    let (a, b) = (fmt(x), fmt(y));
    if a == b { (format!("{x}"), format!("{y}")) } else { (a, b) }
}

fn sci(d: f64) -> String {
    if d.is_finite() { format!("{d:.1e}") } else { fmt(d) }
}

/// A value as a person reads it (Python's spelling), cut at 120 characters.
fn show(v: &Value) -> String {
    let s = match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(_) => fmt(number(v).unwrap_or(f64::NAN)),
        Value::String(s) => format!("'{s}'"),
        Value::Array(a) => show_list(a),
        Value::Object(m) if is_id(m) => {
            format!("{} '{}'", m["id_type"].as_str().unwrap_or("?"), m["name"].as_str().unwrap_or("?"))
        }
        Value::Object(_) => v.to_string(),
    };
    cut(s)
}

fn show_list(a: &[Value]) -> String {
    cut(format!("[{}]", a.iter().map(show).collect::<Vec<_>>().join(", ")))
}

fn cut(mut s: String) -> String {
    if s.len() > 120 {
        let mut n = 117;
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        s.truncate(n);
        s.push_str("...");
    }
    s
}

/// `*` any run (across `/`), `?` one character; the whole path.
fn glob(p: &[u8], s: &[u8]) -> bool {
    let (mut pi, mut si) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star = Some((pi, si));
            pi += 1;
        } else if let Some((sp, ss)) = star {
            pi = sp + 1;
            si = ss + 1;
            star = Some((sp, ss + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

const USAGE: &str = "usage: mkr-rig diff A B [--tol 1e-6] [--ignore GLOB]... [--only KIND]... [--map 'PREFIX*']... \
[--worst N] [--json OUT]";

/// `mkr-rig diff A B [--tol 1e-6] [--ignore GLOB]... [--only KIND]... [--map 'PREFIX*']... [--worst 20] [--json
/// OUT]`: prints the report (the counts per kind, the worst N numeric differences, every other one) and the times;
/// 0 when the scenes are the same, 1 when they differ.
pub fn cli(args: &[String]) -> Result<i32> {
    let mut opt = Options::default();
    let mut map = Vec::new();
    let mut worst = 20;
    let mut json_out: Option<PathBuf> = None;
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| anyhow!("{name} needs a value\n{USAGE}"));
        match arg.as_str() {
            "--tol" => opt.tol = value("--tol")?.parse().context("--tol")?,
            "--ignore" => opt.ignore.push(value("--ignore")?),
            "--only" => opt.only.push(value("--only")?),
            "--map" => map.push(value("--map")?),
            "--worst" => worst = value("--worst")?.parse().context("--worst")?,
            "--json" => json_out = Some(value("--json")?.into()),
            s if s.starts_with("--") => bail!("unknown option {s}\n{USAGE}"),
            s => pos.push(PathBuf::from(s)),
        }
    }
    let [pa, pb] = &pos[..] else { bail!("two scene files\n{USAGE}") };
    map_names("", &map)?;

    let t0 = Instant::now();
    let (a, b) = rayon::join(|| Side::read(pa, &map), || Side::read(pb, &map));
    let (a, b) = (a.with_context(|| pa.display().to_string())?, b.with_context(|| pb.display().to_string())?);
    let read = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let report = diff(&a, &b, &opt)?;
    let compared = t1.elapsed().as_secs_f64();
    let code = if report.same() { 0 } else { 1 };
    if let Some(p) = &json_out {
        std::fs::write(p, serde_json::to_vec_pretty(&report.to_json())?).with_context(|| p.display().to_string())?;
    }
    let keys = (a.scene.keys.frame.len(), b.scene.keys.frame.len());
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let written = (|| -> std::io::Result<()> {
        writeln!(out, "A {} ({} keys)\nB {} ({} keys)", pa.display(), keys.0, pb.display(), keys.1)?;
        report.write(&mut out, worst)?;
        writeln!(out, "read {read:.2} s, compared {compared:.2} s ({} threads)", rayon::current_num_threads())?;
        out.flush()
    })();
    match written {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => return Err(e.into()),
        _ => {}
    }
    // The trees and the keys are dropped by the process's end, not freed one by one.
    std::mem::forget((a, b));
    Ok(code)
}
