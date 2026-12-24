//! Which pictures of a render before are still right: a key for each frame and each of its layers, from every byte it is
//! drawn from (docs/design.md: Rendering). Grade A in what it tells apart; the keys themselves are this crate's own.
//!
//! The bake is read once into digests: what is part of every picture (the statics), each thing's own data (a mesh, an
//! armature, a camera), and, frame by frame, the rows of each thing and of the whole scene. A picture's key takes the
//! statics, the rows of the frames its shutter reaches, those of the things on screen near it and of its own camera, and
//! its look; so a look, a camera or a thing that is not in a picture leaves its key as it was.

use super::{RenderPlan, Settings};
use crate::cut::Item;
use anyhow::{Result, bail};
use mkr::bake::{Bake, row_of};
use mkr::layers::Item as Layer;
use rayon::prelude::*;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Counted up when a picture is drawn from something the keys did not know.
const VERSION: u32 = 1;
/// Frames before and after its own a picture may read rows of (the shutter's reach, with one to spare).
const REACH: usize = 2;
/// Blocks of `lit.bin` start on a multiple of this; the zeros before one are nobody's.
const ALIGN: u64 = 16;

pub type Key = [u8; 32];
type Digest = [u8; 16];

fn short(h: &blake3::Hasher) -> Digest {
    let mut out = [0; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum File {
    Bin,
    Lit,
}

/// The scope of rows a build of a part alone left in bake.bin (mk-bake, short.rs and moved.rs): nothing is drawn from them.
const NOBODY: &str = "-";

/// A run of rows, `per` bytes a frame, of one thing (`None`: of the scene).
struct Block<'a> {
    at: u64,
    per: u64,
    scope: Option<&'a str>,
    /// Which of the thing's runs it is.
    nth: u64,
    /// How many rows it has, and the frames they are of where not every frame has one.
    rows: u64,
    of: Vec<[usize; 2]>,
}

/// The binary files as their description points into them. The first walk of the description gathers the pieces it
/// names, which are then digested on every core; the second reads the digests.
struct Pieces<'a> {
    bin: &'a [u8],
    lit: &'a [u8],
    blocks: Vec<Block<'a>>,
    frames: u64,
    named: HashSet<(File, u64, u64)>,
    done: Option<HashMap<(File, u64, u64), Digest>>,
}

impl<'a> Pieces<'a> {
    fn of(&self, f: File) -> &'a [u8] {
        if f == File::Bin { self.bin } else { self.lit }
    }

    /// Where float `at` of `bake.bin` lies in the rows, if it does.
    fn row(&self, at: u64) -> Option<(&Block<'a>, u64)> {
        let i = self.blocks.partition_point(|b| b.at <= at * 4).checked_sub(1)?;
        let b = &self.blocks[i];
        (at * 4 < b.at + b.per * b.rows).then(|| (b, at * 4 - b.at))
    }

    /// What stands for an offset: which row it is, or the bytes there.
    fn put(&mut self, h: &mut Sink, f: File, at: Option<&Value>, bytes: u64) {
        let Some(at) = at.and_then(Value::as_u64) else {
            Names::default().put(h, at.unwrap_or(&Value::Null));
            return;
        };
        if f == File::Bin
            && let Some((b, within)) = self.row(at)
        {
            let scope = b.scope.unwrap_or("\0");
            h.update(b"row").update(scope.as_bytes()).update(&b.nth.to_le_bytes()).update(&within.to_le_bytes());
            return;
        }
        let from = if f == File::Bin { at * 4 } else { at };
        let key = (f, from, from + bytes);
        match &self.done {
            None => _ = self.named.insert(key),
            Some(done) => _ = h.update(b"bytes").update(&done[&key]).update(&bytes.to_le_bytes()),
        }
    }

    /// A piece the page alone reads: known, and of no picture.
    fn pass(&mut self, f: File, at: Option<&Value>, bytes: u64) {
        if let (None, Some(at)) = (&self.done, at.and_then(Value::as_u64))
            && !(f == File::Bin && self.row(at).is_some())
        {
            let from = if f == File::Bin { at * 4 } else { at };
            self.named.insert((f, from, from + bytes));
        }
    }

    fn digest(&mut self) {
        let list: Vec<_> = self.named.iter().copied().collect();
        let one = |&(f, a, b): &(File, u64, u64)| {
            let mut h = blake3::Hasher::new();
            match self.of(f).get(a as usize..b as usize) {
                Some(bytes) => h.update(bytes),
                None => h.update(b"past the end"),
            };
            ((f, a, b), short(&h))
        };
        self.done = Some(list.par_iter().map(one).collect());
    }

    /// The bytes no part of the description names: anything may read them.
    fn rest(&self, f: File) -> Digest {
        let data = self.of(f);
        let mut spans: Vec<[u64; 2]> = self.named.iter().filter(|p| p.0 == f).map(|p| [p.1, p.2]).collect();
        if f == File::Bin {
            spans.extend(self.blocks.iter().map(|b| [b.at, b.at + b.per * b.rows]));
        }
        spans.push([data.len() as u64; 2]);
        spans.sort_unstable();
        let (mut h, mut at) = (blake3::Hasher::new(), 0);
        for [a, b] in spans {
            if a > at {
                let gap = &data[at as usize..(a as usize).min(data.len())];
                let filler = f == File::Lit && a - at < ALIGN && a.is_multiple_of(ALIGN) && gap.iter().all(|x| *x == 0);
                if !filler {
                    h.update(&(a - at).to_le_bytes()).update(gap);
                }
            }
            at = at.max(b);
        }
        short(&h)
    }
}

/// What a walk of the description says, gathered so that it is hashed in bulk; the first walk only finds the pieces.
struct Sink {
    hash: blake3::Hasher,
    said: Vec<u8>,
    deaf: bool,
}

impl Sink {
    fn new(p: &Pieces) -> Sink {
        Sink { hash: blake3::Hasher::new(), said: Vec::new(), deaf: p.done.is_none() }
    }

    fn plain() -> Sink {
        Sink { hash: blake3::Hasher::new(), said: Vec::new(), deaf: false }
    }

    fn update(&mut self, bytes: &[u8]) -> &mut Sink {
        if !self.deaf {
            self.said.extend_from_slice(bytes);
            if self.said.len() >= 1 << 16 {
                self.flush();
            }
        }
        self
    }

    fn flush(&mut self) {
        self.hash.update(&self.said);
        self.said.clear();
    }

    fn done(&mut self) -> Digest {
        self.flush();
        short(&self.hash)
    }
}

/// A description read into a hash. Names a model's importer numbers afresh at every build (`mmd_bind12`) count by the
/// order they come in.
#[derive(Default)]
struct Names(HashMap<String, usize>);

impl Names {
    fn text(&mut self, h: &mut Sink, s: &str) {
        h.update(b"s");
        let mut rest = s;
        while let Some(i) = rest.find("mmd_bind") {
            let tail = &rest[i + 8..];
            let sign = usize::from(tail.starts_with('-'));
            let n = sign + tail[sign..].bytes().take_while(u8::is_ascii_digit).count();
            h.update(&rest.as_bytes()[..i + 8]);
            if n > sign {
                let next = self.0.len();
                let k = *self.0.entry(tail[..n].to_owned()).or_insert(next);
                h.update(b"#").update(&k.to_le_bytes());
                rest = &tail[n..];
            } else {
                rest = tail;
            }
        }
        h.update(rest.as_bytes()).update(&(s.len() as u64).to_le_bytes());
    }

    fn put(&mut self, h: &mut Sink, v: &Value) {
        match v {
            Value::Null => _ = h.update(b"0"),
            Value::Bool(b) => _ = h.update(if *b { b"t" } else { b"f" }),
            Value::Number(n) => match n.as_i64() {
                Some(i) => _ = h.update(b"i").update(&i.to_le_bytes()),
                None => _ = h.update(b"d").update(&n.as_f64().unwrap_or(f64::NAN).to_bits().to_le_bytes()),
            },
            Value::String(s) => self.text(h, s),
            Value::Array(a) => {
                h.update(b"[").update(&(a.len() as u64).to_le_bytes());
                a.iter().for_each(|v| self.put(h, v));
            }
            Value::Object(o) => {
                h.update(b"{").update(&(o.len() as u64).to_le_bytes());
                for (k, v) in o {
                    self.text(h, k);
                    self.put(h, v);
                }
            }
        }
    }
}

fn size_of(kind: Option<&Value>) -> u64 {
    match kind.and_then(Value::as_str) {
        Some("u16" | "i16") => 2,
        Some("u8" | "i8") => 1,
        _ => 4,
    }
}

fn count(o: &Map<String, Value>, key: &str, least: u64) -> u64 {
    o.get(key).and_then(Value::as_u64).filter(|n| *n > 0).unwrap_or(least)
}

fn list(v: Option<&Value>) -> impl Iterator<Item = &Value> {
    v.and_then(Value::as_array).into_iter().flatten()
}

fn members(v: Option<&Value>) -> impl Iterator<Item = (&String, &Value)> {
    v.and_then(Value::as_object).into_iter().flatten()
}

fn text<'v>(v: &'v Value, key: &str) -> &'v str {
    v.get(key).and_then(Value::as_str).unwrap_or_default()
}

/// What is walked of the description, into one hash a thing.
struct Walk<'a, 'p> {
    p: &'p mut Pieces<'a>,
    names: Names,
}

impl Walk<'_, '_> {
    /// An object with some of its keys read their own way: `own` says whether it took one.
    fn object(&mut self, h: &mut Sink, o: &Map<String, Value>, own: &mut dyn FnMut(&mut Self, &mut Sink, &str, &Value) -> bool) {
        h.update(b"{");
        for (k, v) in o {
            self.names.text(h, k);
            if !own(self, h, k, v) {
                self.names.put(h, v);
            }
        }
        h.update(b"}");
    }

    /// An object whose `offset` points at `bytes` of a file.
    fn at(&mut self, h: &mut Sink, v: &Value, f: File, bytes: impl Fn(&Map<String, Value>) -> u64) {
        let Some(o) = v.as_object() else { return self.names.put(h, v) };
        let n = bytes(o);
        self.object(h, o, &mut |w, h, k, v| {
            if k == "offset" {
                w.p.put(h, f, Some(v), n);
            }
            k == "offset"
        });
    }

    fn attributes(&mut self, h: &mut Sink, v: &Value, vertices: u64) {
        for (k, a) in members(Some(v)) {
            self.names.text(h, k);
            self.at(h, a, File::Lit, |a| vertices * count(a, "comp", 1) * size_of(a.get("type")));
        }
    }

    fn triangles(&mut self, h: &mut Sink, v: &Value) {
        self.at(h, v, File::Lit, |t| 12 * count(t, "count", 0));
    }

    fn animated(&mut self, h: &mut Sink, v: &Value) {
        let Some(o) = v.as_object().filter(|o| o.get("anim").is_some_and(|a| a.is_array())) else {
            return self.names.put(h, v);
        };
        self.object(h, o, &mut |w, h, k, v| {
            if k == "anim" {
                list(Some(v)).for_each(|a| w.at(h, a, File::Bin, |a| 4 * count(a, "size", 1) * count(a, "frames", 1)));
            }
            k == "anim"
        });
    }

    fn bend(&mut self, h: &mut Sink, v: &Value) {
        let Some(o) = v.as_object() else { return self.names.put(h, v) };
        let fans = count(o, "fans", 0);
        self.object(h, o, &mut |w, h, k, v| match (k, v) {
            ("center" | "ref" | "other", v) => {
                w.p.put(h, File::Lit, Some(v), 4 * fans);
                true
            }
            ("corners" | "edges" | "faces", Value::Object(t)) => {
                let (n, size) = (count(t, "count", 0), count(t, "size", 0));
                w.object(h, t, &mut |w, h, k, v| {
                    match k {
                        "offsets" => w.p.put(h, File::Lit, Some(v), 4 * (n + 1)),
                        "items" => w.p.put(h, File::Lit, Some(v), 4 * size),
                        _ => return false,
                    }
                    true
                });
                true
            }
            _ => false,
        });
    }

    fn mesh(&mut self, h: &mut Sink, m: &Map<String, Value>) {
        let (vertices, frames) = (count(m, "vertices", 0), self.p.frames);
        self.object(h, m, &mut |w, h, k, v| {
            match (k, v) {
                ("attributes", Value::Object(_)) => w.attributes(h, v, vertices),
                ("triangles", _) => w.triangles(h, v),
                ("matrix", Value::Object(_)) => w.at(h, v, File::Bin, |m| 48 * count(m, "frames", 1)),
                ("shown", Value::Number(_)) => w.p.put(h, File::Bin, Some(v), 4 * frames),
                ("object_attrs", Value::Object(_)) => {
                    for (k, a) in members(Some(v)) {
                        w.names.text(h, k);
                        w.at(h, a, File::Bin, |a| 16 * count(a, "frames", 1));
                    }
                }
                ("morphs", Value::Object(o)) => {
                    let n = list(o.get("names")).count() as u64;
                    w.object(h, o, &mut |w, h, k, v| {
                        match k {
                            "deltas" => w.p.put(h, File::Lit, Some(v), 12 * vertices * n),
                            "values" => w.p.put(h, File::Bin, Some(v), 4 * n * frames),
                            _ => return false,
                        }
                        true
                    });
                }
                ("bend", _) => w.bend(h, v),
                // its geometry frame by frame is part of its rows
                ("by_frame", Value::Object(o)) => w.object(h, o, &mut |_, _, k, _| k == "geoms" || k == "frames"),
                _ => return false,
            }
            true
        });
    }

    fn geometry(&mut self, h: &mut Sink, g: &Value) {
        let Some(o) = g.as_object().filter(|o| o.get("fit").is_none_or(Value::is_null)) else {
            return self.names.put(h, g);
        };
        let vertices = count(o, "vertices", 0);
        self.object(h, o, &mut |w, h, k, v| {
            match k {
                "attributes" => w.attributes(h, v, vertices),
                "triangles" => w.triangles(h, v),
                _ => return false,
            }
            true
        });
    }
}

/// The parts of the description that are nobody's picture: the page's own, and what a picture's key takes for itself.
const APART: [&str; 6] = ["nodes", "shown", "morphs", "by_frame", "per_frame", "medium"];

/// By thing, its digest; the scene's own; and by thing the digests of the geometry it has on each frame.
type Walked = (BTreeMap<String, Sink>, Sink, HashMap<String, Vec<Vec<Digest>>>);

fn walk(raw: &Map<String, Value>, p: &mut Pieces) -> Walked {
    let frames = p.frames as usize;
    let mut things: BTreeMap<String, Sink> = BTreeMap::new();
    let mut shapes: HashMap<String, Vec<Vec<Digest>>> = HashMap::new();
    let mut all = Sink::new(p);
    let mut w = Walk { p, names: Names::default() };
    let rows = |w: &mut Walk, h: &mut Sink, v: &Value, keys: &[&str]| {
        let Some(o) = v.as_object() else { return w.names.put(h, v) };
        w.object(h, o, &mut |w, h, k, v| {
            let own = keys.contains(&k);
            if own {
                w.p.put(h, File::Bin, Some(v), 0);
            }
            own
        });
    };
    let lit = raw.get("lit").and_then(Value::as_object);
    let screen: HashSet<&str> = list(lit.and_then(|l| l.get("screen")).and_then(|s| s.get("meshes")))
        .flat_map(|m| list(m.get("materials")))
        .filter_map(Value::as_str)
        .collect();
    let meshes = || list(lit.and_then(|l| l.get("meshes"))).filter_map(Value::as_object);
    // a material of meshes alone is part of theirs
    let owned: HashSet<&str> = meshes()
        .flat_map(|m| list(m.get("materials")))
        .filter_map(Value::as_str)
        .filter(|m| !screen.contains(m))
        .collect();
    for (key, v) in raw {
        if APART.contains(&key.as_str()) || key == "lit" {
            continue;
        }
        w.names.text(&mut all, key);
        match key.as_str() {
            "shots" => {
                // a shot's looks are in the keys of the pictures drawn in them
                for s in list(Some(v)) {
                    match s.as_object() {
                        Some(o) => w.object(&mut all, o, &mut |_, _, k, _| k == "styles"),
                        None => w.names.put(&mut all, s),
                    }
                }
            }
            "armatures" | "cameras" => {
                let scope = if key == "armatures" { "armature" } else { "camera" };
                for a in list(Some(v)) {
                    w.names.text(&mut all, text(a, "name"));
                    let h = things.entry(format!("{scope}:{}", text(a, "name"))).or_insert_with(|| Sink::new(w.p));
                    rows(&mut Walk { p: w.p, names: Names::default() }, h, a, &["offset", "clip_at", "runs"]);
                }
            }
            "materials" => {
                members(Some(v)).filter(|(k, _)| !owned.contains(k.as_str())).for_each(|(k, v)| {
                    w.names.text(&mut all, k);
                    w.names.put(&mut all, v);
                });
            }
            "looks" => {
                for (k, v) in members(Some(v)) {
                    w.names.text(&mut all, k);
                    if k == "tints" {
                        list(Some(v)).for_each(|t| rows(&mut w, &mut all, t, &["offset"]));
                    } else {
                        w.names.put(&mut all, v);
                    }
                }
            }
            "rings" => {
                for (k, v) in members(Some(v)) {
                    w.names.text(&mut all, k);
                    if k == "points" {
                        for (k, at) in members(Some(v)) {
                            w.names.text(&mut all, k);
                            w.p.put(&mut all, File::Bin, Some(at), 0);
                        }
                    } else {
                        w.names.put(&mut all, v);
                    }
                }
            }
            _ => w.names.put(&mut all, v),
        }
    }
    for (key, v) in lit.into_iter().flatten() {
        if key == "check" {
            continue;
        }
        w.names.text(&mut all, key);
        match key.as_str() {
            "view" => match v.as_object() {
                Some(o) => w.object(&mut all, o, &mut |_, _, k, _| k == "spans"),
                None => w.names.put(&mut all, v),
            },
            "cameras" => {
                for (name, c) in members(Some(v)) {
                    w.names.text(&mut all, name);
                    let h = things.entry(format!("camera:{name}")).or_insert_with(|| Sink::new(w.p));
                    rows(&mut Walk { p: w.p, names: Names::default() }, h, c, &["offset"]);
                }
            }
            "lights" => list(Some(v)).for_each(|l| w.at(&mut all, l, File::Bin, |l| 88 * count(l, "frames", 1))),
            "points" => {
                for (k, at) in members(Some(v)) {
                    w.names.text(&mut all, k);
                    rows(&mut w, &mut all, at, &["offset"]);
                }
            }
            "groups" => {
                for (k, g) in members(Some(v)) {
                    w.names.text(&mut all, k);
                    w.animated(&mut all, g);
                }
            }
            "materials" => {
                members(Some(v)).filter(|(k, _)| !owned.contains(k.as_str())).for_each(|(k, v)| {
                    w.names.text(&mut all, k);
                    w.animated(&mut all, v);
                });
            }
            "meshes" => list(Some(v)).for_each(|m| w.names.text(&mut all, text(m, "name"))),
            _ => w.names.put(&mut all, v),
        }
    }
    let mut looks: HashMap<&str, Digest> = HashMap::new();
    for name in &owned {
        let mut h = Sink::new(w.p);
        let mut own = Walk { p: w.p, names: Names::default() };
        own.animated(&mut h, lit.and_then(|l| l.get("materials")?.get(*name)).unwrap_or(&Value::Null));
        own.names.put(&mut h, raw.get("materials").and_then(|m| m.get(*name)).unwrap_or(&Value::Null));
        looks.insert(name, h.done());
    }
    for m in meshes() {
        let scope = format!("mesh:{}", m.get("name").and_then(Value::as_str).unwrap_or_default());
        let h = things.entry(scope.clone()).or_insert_with(|| Sink::new(w.p));
        let mut own = Walk { p: w.p, names: Names::default() };
        own.mesh(h, m);
        for x in list(m.get("materials")) {
            h.update(x.as_str().and_then(|x| looks.get(x)).unwrap_or(&[0; 16]));
        }
        let Some(bf) = m.get("by_frame").and_then(Value::as_object).filter(|b| b.get("geoms").is_some_and(Value::is_array))
        else {
            continue;
        };
        let geoms: Vec<Digest> = list(bf.get("geoms"))
            .map(|g| {
                let mut h = Sink::new(own.p);
                own.geometry(&mut h, g);
                h.done()
            })
            .collect();
        let at: Vec<Option<usize>> = list(bf.get("frames")).map(|i| i.as_u64().map(|i| i as usize)).collect();
        let on = shapes.entry(scope).or_insert_with(|| vec![Vec::new(); frames]);
        for (k, on) in on.iter_mut().enumerate() {
            on.push(at.get(k).copied().flatten().and_then(|i| geoms.get(i)).copied().unwrap_or([1; 16]));
        }
    }
    // what the page alone reads
    for e in list(raw.get("nodes")).filter_map(Value::as_object).filter(|e| count(e, "frames", 1) == 1) {
        w.p.pass(File::Bin, e.get("offset"), 48);
    }
    for g in list(raw.get("by_frame")).flat_map(|e| list(e.get("geoms"))).filter_map(Value::as_array) {
        if let [a, n, b, m] = g.as_slice() {
            w.p.pass(File::Bin, Some(a), 24 * n.as_u64().unwrap_or(0));
            w.p.pass(File::Bin, Some(b), 16 * m.as_u64().unwrap_or(0));
        }
    }
    (things, all, shapes)
}

/// A mesh, an armature or a camera: its own data and, frame by frame, its rows.
struct Thing {
    fixed: Digest,
    rows: Vec<Digest>,
    /// The frames near which it is on screen (none: all of them).
    near: Option<Vec<bool>>,
}

impl Thing {
    fn put(&self, h: &mut blake3::Hasher, k: usize) {
        h.update(&self.fixed);
        window(h, &self.rows, k);
    }
}

/// A bake's bytes, digested.
pub struct Signature {
    frame0: i64,
    fixed: Digest,
    rows: Vec<Digest>,
    things: Vec<Thing>,
    cameras: HashMap<String, Thing>,
    /// How the picture is developed on each frame (exposure, view).
    view: Vec<Digest>,
    /// By frame, all that a picture of it is made from but its camera and its look.
    frames: Vec<Digest>,
}

fn file(path: &Path) -> Digest {
    let mut h = blake3::Hasher::new();
    // a file that is not there is one like any other
    h.update(&std::fs::read(path).unwrap_or_default());
    short(&h)
}

impl Signature {
    pub fn of(bake: &Bake) -> Result<Signature> {
        let Some(raw) = bake.raw.as_object() else { bail!("the bake's description is not a table") };
        let n = bake.doc.frames;
        let bin: &[u8] = bytemuck::cast_slice(bake.floats());
        let mut blocks: Vec<Block> = list(raw.get("per_frame"))
            .filter_map(|r| {
                let r = r.as_array()?;
                let scope = r.get(2).and_then(Value::as_str);
                let of: Vec<[usize; 2]> = r.get(3).and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or_default();
                let rows = if of.is_empty() { n } else { of.iter().map(|r| r[1] - r[0]).sum() } as u64;
                Some(Block { at: 4 * r.first()?.as_u64()?, per: 4 * r.get(1)?.as_u64()?, scope, nth: 0, rows, of })
            })
            .collect();
        blocks.sort_by_key(|b| (b.at, b.per));
        let (mut nth, mut at): (HashMap<Option<&str>, u64>, u64) = (HashMap::new(), 0);
        for b in &mut blocks {
            if b.at < at || b.at + b.per * b.rows > bin.len() as u64 {
                bail!("bake.json's per_frame rows overlap or run past bake.bin");
            }
            let k = nth.entry(b.scope).or_default();
            (b.nth, *k, at) = (*k, *k + 1, b.at + b.per * b.rows);
        }
        let mut p =
            Pieces { bin, lit: bake.lit_bytes(), blocks, frames: n as u64, named: HashSet::new(), done: None };
        walk(raw, &mut p);
        p.digest();
        let (mut things, mut all, shapes) = walk(raw, &mut p);
        for f in [File::Bin, File::Lit] {
            all.update(&p.rest(f));
        }
        for name in ["view_lut.bin", "looks_lut.bin", "screen_lut.bin"] {
            all.update(&file(&bake.dir.join(name)));
        }
        let images: Vec<_> = members(raw.get("lit").and_then(|l| l.get("images"))).collect();
        let read = |(_, rec): &(&String, &Value)| rec.get("file").and_then(Value::as_str).map(|f| file(&bake.dir.join(f)));
        images.par_iter().map(read).collect::<Vec<_>>().iter().flatten().for_each(|d| _ = all.update(d));
        // the runs of each thing, and of the scene
        let mut runs: BTreeMap<Option<&str>, Vec<&Block>> = BTreeMap::new();
        p.blocks.iter().filter(|b| b.scope != Some(NOBODY)).for_each(|b| runs.entry(b.scope).or_default().push(b));
        for (scope, blocks) in &runs {
            let h = scope.map_or(&mut all, |s| things.entry(s.to_owned()).or_insert_with(|| Sink::new(&p)));
            blocks.iter().for_each(|b| _ = h.update(&b.per.to_le_bytes()));
        }
        let digest = |scope: Option<&str>| -> Vec<Digest> {
            let blocks = runs.get(&scope).map_or(&[][..], Vec::as_slice);
            let shape = scope.and_then(|s| shapes.get(s));
            if blocks.is_empty() && shape.is_none() {
                return Vec::new();
            }
            let row = |k: usize| {
                let mut h = blake3::Hasher::new();
                for b in blocks {
                    let a = (b.at + b.per * row_of(&b.of, k) as u64) as usize;
                    h.update(&bin[a..a + b.per as usize]);
                }
                shape.into_iter().flat_map(|s| &s[k]).for_each(|d| _ = h.update(d));
                short(&h)
            };
            (0..n).into_par_iter().with_min_len(64).map(row).collect()
        };
        let mut shown = shown(bake, raw, n);
        let list: Vec<(String, Sink)> = things.into_iter().collect();
        let nears: Vec<Option<Vec<bool>>> = list.iter().map(|(name, _)| shown.remove(name)).collect();
        let things: Vec<(String, Thing)> = list
            .into_par_iter()
            .zip(nears)
            .map(|((name, h), near)| {
                let mut named = h;
                named.update(name.as_bytes());
                let thing = Thing { fixed: named.done(), rows: digest(Some(&name)), near };
                (name, thing)
            })
            .collect();
        let mut sig = Signature {
            frame0: bake.doc.frame0,
            fixed: all.done(),
            rows: digest(None),
            things: Vec::with_capacity(things.len()),
            cameras: HashMap::new(),
            view: views(bake, raw, n),
            frames: Vec::new(),
        };
        for (name, t) in things {
            match name.strip_prefix("camera:") {
                Some(c) => _ = sig.cameras.insert(c.to_owned(), t),
                None => sig.things.push(t),
            }
        }
        sig.frames = (0..n).into_par_iter().map(|k| sig.near(k)).collect();
        Ok(sig)
    }

    /// What every picture of frame `k` is made from: the statics, how it is developed, and the rows and the data of all
    /// that is on screen near it but its camera.
    fn near(&self, k: usize) -> Digest {
        let mut h = blake3::Hasher::new();
        h.update(&VERSION.to_le_bytes()).update(&self.fixed).update(&self.view[k]);
        window(&mut h, &self.rows, k);
        for t in self.things.iter().filter(|t| t.near.as_ref().is_none_or(|n| n[k])) {
            t.put(&mut h, k);
        }
        short(&h)
    }

    /// The key of a picture through `camera`: `own` is all that makes it besides the scene.
    fn key(&self, frame: i64, camera: Option<&str>, own: &[&[u8]]) -> Option<Key> {
        let k = usize::try_from(frame - self.frame0).ok()?;
        let mut h = blake3::Hasher::new();
        h.update(self.frames.get(k)?);
        for o in own {
            h.update(&(o.len() as u64).to_le_bytes()).update(o);
        }
        if let Some(c) = camera.and_then(|c| self.cameras.get(c)) {
            c.put(&mut h, k);
        }
        Some(*h.finalize().as_bytes())
    }
}

/// The rows of the frames a shutter on frame `k` reaches (a clip's ends have fewer neighbours).
fn window(h: &mut blake3::Hasher, rows: &[Digest], k: usize) {
    match (k.checked_sub(REACH), rows.get(k + REACH)) {
        (Some(a), Some(_)) => _ = h.update(rows[a..=k + REACH].as_flattened()),
        _ => (0..=2 * REACH).for_each(|i| {
            h.update((k + i).checked_sub(REACH).and_then(|j| rows.get(j)).unwrap_or(&[0xff; 16]));
        }),
    }
}

/// How each frame is developed.
fn views(bake: &Bake, raw: &Map<String, Value>, n: usize) -> Vec<Digest> {
    let mut out = vec![[0; 16]; n];
    let mut luts: HashMap<&str, Digest> = HashMap::new();
    for s in list(raw.get("lit").and_then(|l| l.get("view")?.get("spans"))).filter_map(Value::as_object) {
        let mut h = Sink::plain();
        let lut = s.get("lut").map_or("", |l| text(l, "file"));
        h.update(luts.entry(lut).or_insert_with(|| file(&bake.dir.join(lut))));
        let mut names = Names::default();
        for (k, v) in s.iter().filter(|(k, _)| *k != "frames") {
            names.text(&mut h, k);
            match v.as_object().filter(|_| k == "lut") {
                Some(o) => o.iter().filter(|(k, _)| *k != "file").for_each(|(_, v)| names.put(&mut h, v)),
                None => names.put(&mut h, v),
            }
        }
        let ends: Vec<i64> = list(s.get("frames")).filter_map(Value::as_i64).collect();
        if let [a, b] = ends[..] {
            let (a, b) = ((a - bake.doc.frame0).max(0) as usize, (b - bake.doc.frame0 + 1).clamp(0, n as i64) as usize);
            out[a.min(b)..b].fill(h.done());
        }
    }
    out
}

/// The frames near which each mesh, and the armature that moves it, is on screen; those always there are left out.
fn shown(bake: &Bake, raw: &Map<String, Value>, n: usize) -> HashMap<String, Vec<bool>> {
    let mut on: HashMap<String, Vec<bool>> = HashMap::new();
    for m in list(raw.get("lit").and_then(|l| l.get("meshes"))) {
        let flags = m.get("shown").and_then(Value::as_u64).and_then(|at| bake.floats().get(at as usize..at as usize + n));
        let arm = m.get("armature").and_then(Value::as_str).map(|a| format!("armature:{a}"));
        for scope in std::iter::once(format!("mesh:{}", text(m, "name"))).chain(arm) {
            let e = on.entry(scope).or_insert_with(|| vec![false; n]);
            e.iter_mut().enumerate().for_each(|(k, e)| *e |= flags.is_none_or(|f| f[k] != 0.0));
        }
    }
    on.retain(|_, f| f.iter().any(|x| !x));
    for f in on.values_mut() {
        let near = |k: usize| f[k.saturating_sub(REACH)..(k + REACH + 1).min(n)].iter().any(|x| *x);
        *f = (0..n).map(near).collect();
    }
    on
}

/// The key of every picture of a render.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Keys {
    pub frames: BTreeMap<i64, Key>,
    /// By frame, its layers' in the render plan's order.
    pub layers: BTreeMap<i64, Vec<Key>>,
    pub keep: BTreeMap<i64, Key>,
    pub screen: BTreeMap<i64, Key>,
}

impl Keys {
    /// The keys of `plan`'s pictures; `program` tells one build of the renderer from another.
    pub fn of(plan: &RenderPlan, bake: &Bake, sig: &Signature, settings: &Settings, program: &[u8]) -> Keys {
        let mut h = blake3::Hasher::new();
        h.update(program).update(plan.output.as_bytes());
        for n in plan.size.into_iter().chain([settings.percent, settings.samples]) {
            h.update(&n.to_le_bytes());
        }
        h.update(&settings.shutter.unwrap_or(-1.0).to_le_bytes());
        if let Some(p) = &settings.params {
            let mut said = Sink::plain();
            p.iter().for_each(|(k, v)| {
                said.update(k.as_bytes());
                Names::default().put(&mut said, v);
            });
            h.update(&said.done());
        }
        let how = *h.finalize().as_bytes();
        let camera = |shot: &str| -> Option<&str> {
            bake.doc.shots.iter().find(|s| s.name == shot)?.cameras.get(&plan.output).map(String::as_str)
        };
        let cut = |f: i64| mkr::frames::shot_at(&bake.doc.shots, f).map(|s| s.name.as_str());
        let looks = plan.request.looks_of(&plan.output);
        let look = |job: Option<usize>| job.map_or(&[0u8; 32], |j| &plan.looks.digests[j]);
        let whole = |f: i64, what: &[u8]| sig.key(f, cut(f).and_then(camera), &[&how, what]);
        let per = |frames: &[i64], what: &(dyn Fn(i64) -> Vec<u8> + Sync)| -> BTreeMap<i64, Key> {
            frames.par_iter().filter_map(|&f| Some((f, whole(f, &what(f))?))).collect()
        };
        // what an item asks for besides its scene and its look, once an item
        let asked: Vec<Vec<u8>> = plan.asked.items.iter().map(|i| serde_json::to_vec(i).unwrap_or_default()).collect();
        let layers: Vec<(i64, &Vec<Layer>)> = plan.request.items.iter().map(|(f, l)| (*f, l)).collect();
        let layer = |f: i64, n: u32, l: &Layer| -> Option<Key> {
            let item: &Item = &plan.asked.items[n as usize];
            let mut h = blake3::Hasher::new();
            if let Layer::Bare { names, .. } | Layer::Figure { names, .. } = l {
                names.iter().for_each(|n| _ = h.update(n.as_bytes()).update(b"\n"));
            }
            if let Layer::Figure { look_names, .. } = l {
                look_names.values().flatten().for_each(|n| _ = h.update(b"<").update(n.as_bytes()));
            }
            let names = h.finalize();
            let own: [&[u8]; 4] = [&how, &asked[n as usize], names.as_bytes(), look(l.look_job(&plan.output))];
            sig.key(f, camera(item.shot()), &own)
        };
        Keys {
            frames: per(&plan.frames, &|f| {
                [b"frame".as_slice(), look(looks.and_then(|l| l.frames.get(&f).copied()))].concat()
            }),
            layers: layers
                .par_iter()
                .map(|(f, l)| (*f, l.iter().zip(plan.asked.ids(*f)).map(|(l, n)| layer(*f, *n, l).unwrap_or([0; 32])).collect()))
                .collect(),
            keep: plan.request.keep.as_ref().map_or_else(BTreeMap::new, |k| {
                let what = k.materials.join("\n");
                per(&k.frames, &|_| [b"keep".as_slice(), what.as_bytes()].concat())
            }),
            screen: per(&plan.request.screen, &|_| b"screen".to_vec()),
        }
    }

    /// The frames of the cut whose own picture is not the one `before` had.
    pub fn changed(&self, before: &Keys) -> Vec<i64> {
        self.frames.iter().filter(|(f, k)| before.frames.get(f) != Some(k)).map(|(f, _)| *f).collect()
    }
}
