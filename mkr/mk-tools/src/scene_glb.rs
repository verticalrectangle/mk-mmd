//! A build's scene.glb, written when it is missing (docs/native_build.md: "scene.glb"). The bake folder holds what mkr and
//! `mk render`'s plan read; scene.glb holds every mesh the bake draws from it (`bake.json` `nodes`) as a glTF exporter writes
//! them, read by the site's scene viewer and `mk export web`. Grade B.
//!
//! What the readers read, and so what [`write_native`] writes: each node of `nodes` by its name with its mesh (and skin:
//! `joints` as nodes named by the armature's bones, in the bake's bone order); each primitive's mode, POSITION (with min/max:
//! the viewer's bounds), NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0, indices, material and morph targets' POSITION (the bake's
//! `morphs` order: a target the bake never weights is all zeros); each material's name, baseColorFactor, baseColorTexture
//! (its image's bytes and mimeType), alphaMode, alphaCutoff and doubleSided. Nothing else (no node transforms: the bake's rows
//! place every node; no inverse binds, no extensions, no other material fields).
//!
//! The meshes are the bake's lit ones: a slot's triangles as a primitive; UV v flipped; normals rounded to 4 digits and
//! normalised in f32 in Blender's axes (a zero normal +Z), and for a mesh an armature deforms rotated by its node matrix in
//! f64 and normalised again; a "world" mesh's positions and targets through its matrix on frame0 in f64; weights of 1e-4 or
//! less dropped and the rest normalised in f32. Materials are read from the material records (`lit.materials`): the constant
//! or the picture behind the base colour and the opacity of the node that reaches the output.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use anyhow::{Context, Result, bail};
use glam::{DMat3, DVec3, Vec3};
use memmap2::Mmap;
use mk_base::pyjson::{self, Repr, Style};
use serde_json::{Map, Value, json};

use crate::common::{items, truthy};

const FLOAT: u32 = 5126;
const UINT: u32 = 5125;
const USHORT: u32 = 5123;
/// The least a skin weight may be.
const MIN_INFLUENCE: f32 = 1e-4;

/// The bake's scene.glb, written from the bake folder when it is missing.
pub fn scene_glb(bake: &Path) -> Result<PathBuf> {
    let glb = bake.join("scene.glb");
    if glb.is_file() {
        return Ok(glb);
    }
    if !bake.join("bake.json").is_file() {
        bail!("no bake at {}: `mk build` bakes it", bake.display());
    }
    let part = bake.join(format!("scene.{}.tmp.glb", std::process::id()));
    let made = write_native(bake, &part).and_then(|()| Ok(std::fs::rename(&part, &glb)?));
    if made.is_err() {
        drop(std::fs::remove_file(&part));
    }
    made.map(|()| glb)
}

// ------------------------------------------------------------------------------------------------------ the file
/// The glb being written: its JSON and one binary piece, an accessor per array.
struct Out {
    doc: Map<String, Value>,
    binary: Vec<u8>,
}

impl Out {
    fn new() -> Out {
        let doc = json!({"asset": {"version": "2.0", "generator": "mk native scene.glb"}, "scene": 0,
                         "scenes": [{"nodes": []}], "nodes": []});
        Out { doc: doc.as_object().cloned().unwrap_or_default(), binary: Vec::new() }
    }

    /// Adds to a list of the document; gives its place there.
    fn push(&mut self, list: &str, v: Value) -> usize {
        let l = self.doc.entry(list).or_insert_with(|| json!([]));
        let l = l.as_array_mut().map(|a| {
            a.push(v);
            a.len() - 1
        });
        l.unwrap_or(0)
    }

    fn view(&mut self, data: &[u8]) -> usize {
        self.binary.resize(self.binary.len().next_multiple_of(4), 0);
        let at = self.binary.len();
        self.binary.extend_from_slice(data);
        self.push("bufferViews", json!({"buffer": 0, "byteOffset": at, "byteLength": data.len()}))
    }

    fn accessor<T: bytemuck::NoUninit>(&mut self, a: &[T], component: u32, kind: &str) -> usize {
        let view = self.view(bytemuck::cast_slice(a));
        self.push("accessors", json!({"bufferView": view, "componentType": component, "count": a.len(), "type": kind}))
    }

    fn points(&mut self, a: &[Vec3]) -> usize {
        let (lo, hi) = a.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let i = self.accessor(a, FLOAT, "VEC3");
        self.doc["accessors"][i]["min"] = json!(lo.to_array().map(f64::from));
        self.doc["accessors"][i]["max"] = json!(hi.to_array().map(f64::from));
        i
    }

    /// A morph target's POSITION: only the rows that are not zero, or no bytes at all when all are.
    fn target(&mut self, d: &[Vec3]) -> usize {
        let moved: Vec<u32> = (0..d.len() as u32).filter(|i| d[*i as usize] != Vec3::ZERO).collect();
        let mut acc = json!({"componentType": FLOAT, "count": d.len(), "type": "VEC3"});
        if !moved.is_empty() {
            let indices = self.view(bytemuck::cast_slice(&moved));
            let values: Vec<Vec3> = moved.iter().map(|i| d[*i as usize]).collect();
            let values = self.view(bytemuck::cast_slice(&values));
            acc["sparse"] = json!({"count": moved.len(), "indices": {"bufferView": indices, "componentType": UINT},
                                   "values": {"bufferView": values}});
        }
        self.push("accessors", acc)
    }

    fn write(mut self, path: &Path) -> Result<()> {
        if !self.binary.is_empty() {
            let size = self.binary.len();
            self.push("buffers", json!({"byteLength": size}));
        }
        std::fs::write(path, join(&self.doc.into(), &self.binary)?).with_context(|| path.display().to_string())
    }
}

/// A .glb of its JSON and its binary piece.
pub fn join(doc: &Value, binary: &[u8]) -> Result<Vec<u8>> {
    let mut js = pyjson::dumps(doc, Style::COMPACT.utf8())?.into_bytes();
    js.resize(js.len().next_multiple_of(4), b' ');
    let padded = binary.len().next_multiple_of(4);
    let total = 20 + js.len() + if padded > 0 { 8 + padded } else { 0 };
    let mut out = Vec::with_capacity(total);
    let words = |out: &mut Vec<u8>, w: &[u32]| w.iter().for_each(|w| out.extend(w.to_le_bytes()));
    words(&mut out, &[0x4654_6C67, 2, total as u32, js.len() as u32, 0x4E4F_534A]);
    out.extend(js);
    if padded > 0 {
        words(&mut out, &[padded as u32, 0x004E_4942]);
        out.extend(binary);
        out.resize(total, 0);
    }
    Ok(out)
}

// ----------------------------------------------------------------------------------------------------- the meshes
/// glTF's axes to Blender's, and back.
fn to_blender(v: DVec3) -> DVec3 {
    DVec3::new(v.x, -v.z, v.y) + 0.0
}

fn to_gltf(v: DVec3) -> DVec3 {
    DVec3::new(v.x, v.z, -v.y) + 0.0
}

/// In f32, a zero vector left zero.
fn norm(v: Vec3) -> Vec3 {
    let n = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if n != 0.0 { v / n } else { v }
}

fn normal(n: Vec3, turn: Option<DMat3>) -> Vec3 {
    let b = to_blender(n.as_dvec3()).as_vec3();
    let b = Vec3::from(b.to_array().map(|c| (c * 1e4).round_ties_even() / 1e4));
    let mut b = if b == Vec3::ZERO { Vec3::Z } else { norm(b) };
    if let Some(t) = turn {
        b = norm((t * b.as_dvec3()).as_vec3());
    }
    to_gltf(b.as_dvec3()).as_vec3()
}

/// A vertex's four influences: those that count by weight, normalised; an empty place is joint 0, weight 0.
fn influences(j: [u16; 4], w: [f32; 4]) -> ([u16; 4], [f32; 4]) {
    let mut by: [(f32, u16); 4] = std::array::from_fn(|i| if w[i] > MIN_INFLUENCE { (w[i], j[i]) } else { (0.0, 0) });
    by.sort_by(|a, b| b.0.total_cmp(&a.0));
    let sum: f32 = by.iter().map(|b| b.0).sum();
    (by.map(|b| b.1), by.map(|b| if sum != 0.0 { b.0 / sum } else { b.0 }))
}

/// A file of numbers mapped into memory; none when it is not there.
struct Numbers(Option<Mmap>);

impl Numbers {
    fn open(p: &Path) -> Result<Numbers> {
        if !p.is_file() {
            return Ok(Numbers(None));
        }
        let f = std::fs::File::open(p)?;
        // SAFETY: a bake's files are written whole beside their place and renamed into it, never changed there.
        Ok(Numbers(Some(unsafe { Mmap::map(&f) }.with_context(|| p.display().to_string())?)))
    }

    /// `n` items from a byte on.
    fn at<T: bytemuck::Pod>(&self, offset: usize, n: usize) -> Result<Vec<T>> {
        let all = self.0.as_deref().unwrap_or_default();
        let b = all.get(offset..offset + n * size_of::<T>()).context("the bake's arrays end before its description")?;
        Ok(bytemuck::pod_collect_to_vec(b))
    }
}

fn int(v: &Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

fn by_name(list: &Value) -> HashMap<&str, &Value> {
    items(list).iter().filter_map(|v| Some((v["name"].as_str()?, v))).collect()
}

/// Which of a mesh's vertices some triangles use, in order, and the triangles by them.
fn used(tri: &[u32], n: usize) -> (Vec<u32>, Vec<u32>) {
    let mut at = vec![0u32; n];
    tri.iter().for_each(|i| at[*i as usize] = 1);
    let kept: Vec<u32> = (0..n as u32).filter(|i| at[*i as usize] == 1).collect();
    kept.iter().zip(0..).for_each(|(i, k)| at[*i as usize] = k);
    let tri = tri.iter().map(|i| at[*i as usize]).collect();
    (kept, tri)
}

/// Writes scene.glb of the bake from its own folder.
pub fn write_native(bake: &Path, out: &Path) -> Result<()> {
    let doc = pyjson::read(&bake.join("bake.json"))?;
    let lit = &doc["lit"];
    let (rows, lb) = (Numbers::open(&bake.join("bake.bin"))?, Numbers::open(&bake.join("lit.bin"))?);
    let (meshes, arms, morphs) = (by_name(&lit["meshes"]), by_name(&doc["armatures"]), by_name(&doc["morphs"]));
    let frames = int(&doc["frames"]);
    let mut o = Out::new();
    let mut mats = Materials { lit, bake, done: HashMap::new(), textures: HashMap::new() };
    let mut skins: HashMap<&str, usize> = HashMap::new();
    for e in items(&doc["nodes"]) {
        let name = e["name"].as_str().unwrap_or_default();
        let Some(&m) = meshes.get(name) else {
            bail!("{}: a node of the bake with no lit mesh to write it from", name.repr())
        };
        let (n, attrs) = (int(&m["vertices"]), &m["attributes"]);
        let at = |k: &str| int(&attrs[k]["offset"]);
        let rest: Vec<Vec3> = lb.at(at("position"), n)?;
        let normals: Vec<Vec3> = lb.at(at("normal"), n)?;
        let uv = attrs.as_object().and_then(|a| a.keys().find(|k| k.starts_with("uv:")));
        let uv: Option<Vec<[f32; 2]>> = uv.map(|k| lb.at(at(k), n)).transpose()?;
        let uv = uv.map(|v| v.into_iter().map(|[u, v]| [u, 1.0 - v]).collect::<Vec<_>>());
        let count = int(&m["triangles"]["count"]);
        let tris: Vec<u32> = lb.at(int(&m["triangles"]["offset"]), count * 3)?;
        let arm = e["armature"].as_str().filter(|a| !a.is_empty() && attrs.get("joints").is_some());
        // a world mesh stands where its matrix puts it on the first frame, reckoned in Blender's axes
        let world = if e["vertices"] == "world" {
            let r: Vec<f32> = rows.at(int(&m["matrix"]["offset"]) * 4, 12)?;
            let c = |i: usize| to_blender(DVec3::new(r[i].into(), r[i + 1].into(), r[i + 2].into()));
            // the columns are where glTF's axes go: its y is Blender's z, its z Blender's -y
            Some((DMat3::from_cols(c(0), -c(6), c(3)), c(9)))
        } else {
            None
        };
        let put = |p: Vec3| match world {
            Some((r, t)) => {
                let q = r * to_blender(p.as_dvec3()) + t;
                to_gltf(q.as_vec3().as_dvec3()).as_vec3()
            }
            None => p,
        };
        let points: Vec<Vec3> = rest.iter().map(|p| put(*p)).collect();
        let turn = arm.map(|_| world.map_or(DMat3::IDENTITY, |w| w.0));
        let normals: Vec<Vec3> = normals.iter().map(|v| normal(*v, turn)).collect();
        let skin: Option<(Vec<[u16; 4]>, Vec<[f32; 4]>)> = match arm {
            Some(_) => {
                let (j, w): (Vec<[u16; 4]>, Vec<[f32; 4]>) = (lb.at(at("joints"), n)?, lb.at(at("weights"), n)?);
                Some(j.into_iter().zip(w).map(|(j, w)| influences(j, w)).unzip())
            }
            None => None,
        };
        let targets = match morphs.get(name) {
            Some(row) => {
                let put: Option<&dyn Fn(Vec3) -> Vec3> = if world.is_some() { Some(&put) } else { None };
                Some(targets(name, row, &m["morphs"], frames, &rows, &lb, &rest, &points, put)?)
            }
            None => None,
        };
        let whole = [json!([0, 0, count])];
        let slots = Some(items(&m["slots"])).filter(|s| !s.is_empty()).unwrap_or(&whole);
        let mut prims = Vec::new();
        for s in slots {
            let (slot, start, len) = (int(&s[0]), int(&s[1]), int(&s[2]));
            if len == 0 {
                continue;
            }
            let (kept, tri) = used(&tris[start * 3..(start + len) * 3], n);
            fn pick<T: Copy>(a: &[T], kept: &[u32]) -> Vec<T> {
                kept.iter().map(|i| a[*i as usize]).collect()
            }
            let mut a = json!({"POSITION": o.points(&pick(&points, &kept)),
                               "NORMAL": o.accessor(&pick(&normals, &kept), FLOAT, "VEC3")});
            if let Some(uv) = &uv {
                a["TEXCOORD_0"] = json!(o.accessor(&pick(uv, &kept), FLOAT, "VEC2"));
            }
            if let Some((j, w)) = &skin {
                a["JOINTS_0"] = json!(o.accessor(&pick(j, &kept), USHORT, "VEC4"));
                a["WEIGHTS_0"] = json!(o.accessor(&pick(w, &kept), FLOAT, "VEC4"));
            }
            let mut prim = json!({"attributes": a, "indices": o.accessor(&tri, UINT, "SCALAR"), "mode": 4});
            if let Some(mat) = mats.index(&mut o, m["materials"][slot].as_str())? {
                prim["material"] = json!(mat);
            }
            if let Some(t) = &targets {
                let zeros = vec![Vec3::ZERO; kept.len()];
                let each = t.iter().map(|d| match d {
                    Some(d) => o.target(&pick(d, &kept)),
                    None => o.target(&zeros),
                });
                prim["targets"] = each.map(|at| json!({"POSITION": at})).collect::<Vec<_>>().into();
            }
            prims.push(prim);
        }
        let mut node = json!({"name": name});
        if !prims.is_empty() {
            node["mesh"] = json!(o.push("meshes", json!({"name": name, "primitives": prims})));
        }
        if let Some(arm) = arm {
            let skin = match skins.get(arm) {
                Some(s) => *s,
                None => {
                    let bones = arms.get(arm).map_or(&[][..], |a| items(&a["bones"]));
                    let joints: Vec<usize> = bones.iter().map(|b| o.push("nodes", json!({"name": b}))).collect();
                    let s = o.push("skins", json!({"name": arm, "joints": joints}));
                    skins.insert(arm, s);
                    s
                }
            };
            node["skin"] = json!(skin);
        }
        let at = o.push("nodes", node);
        if let Some(all) = o.doc["scenes"][0]["nodes"].as_array_mut() {
            all.push(json!(at));
        }
    }
    o.write(out)
}

/// Every morph target of a mesh in the order of the bake's rows; the lit mesh's own (those ever weighted) are known by their
/// row's values, one the bake never weights is `None`.
#[allow(clippy::too_many_arguments)]
fn targets(
    name: &str,
    row: &Value,
    own: &Value,
    frames: usize,
    rows: &Numbers,
    lb: &Numbers,
    rest: &[Vec3],
    points: &[Vec3],
    // where a mesh of the world's puts a point; one that is not keeps its deltas
    put: Option<&dyn Fn(Vec3) -> Vec3>,
) -> Result<Vec<Option<Vec<Vec3>>>> {
    let (count, n) = (int(&row["count"]), rest.len());
    let mut out: Vec<Option<Vec<Vec3>>> = vec![None; count];
    let names = items(&own["names"]);
    if names.is_empty() {
        return Ok(out);
    }
    let all: Vec<f32> = rows.at(int(&row["offset"]) * 4, count * frames)?;
    let values: Vec<f32> = rows.at(int(&own["values"]) * 4, names.len() * frames)?;
    for (k, morph) in names.iter().enumerate() {
        let same = |c: usize| (0..frames).all(|f| all[f * count + c] == values[f * names.len() + k]);
        let Some(c) = (0..count).find(|c| out[*c].is_none() && same(*c)) else {
            bail!("{}: morph {} matches no row of the bake's morphs", name.repr(), morph.repr());
        };
        let mut d: Vec<Vec3> = lb.at(int(&own["deltas"]) + k * n * 12, n)?;
        if let Some(put) = put {
            for ((d, r), p) in d.iter_mut().zip(rest).zip(points) {
                *d = put(*r + *d) - *p;
            }
        }
        out[c] = Some(d);
    }
    Ok(out)
}

// -------------------------------------------------------------------------------------------------- the materials
type Socket<'a> = &'a Value;

fn is(v: &Value, key: &str, what: &str) -> bool {
    v[key].as_str() == Some(what)
}

/// A node tree record with its links by socket: (node, socket's identifier).
struct Tree<'a> {
    nodes: &'a [Value],
    into: HashMap<(&'a str, &'a str), Vec<(&'a str, &'a str)>>,
    outof: HashMap<(&'a str, &'a str), Vec<(&'a str, &'a str)>>,
    groups: &'a Value,
}

/// The groups a place in a tree is inside of: each tree and its group node.
type Way<'a> = Vec<(Rc<Tree<'a>>, &'a Value)>;

impl<'a> Tree<'a> {
    fn of(rec: &'a Value, groups: &'a Value) -> Rc<Tree<'a>> {
        let (mut into, mut outof) = (HashMap::<_, Vec<_>>::new(), HashMap::<_, Vec<_>>::new());
        for l in items(&rec["links"]) {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| l[i].as_str().unwrap_or_default());
            into.entry((c, d)).or_default().push((a, b));
            outof.entry((a, b)).or_default().push((c, d));
        }
        Rc::new(Tree { nodes: items(&rec["nodes"]), into, outof, groups })
    }

    fn node(&self, name: &str) -> Option<&'a Value> {
        self.nodes.iter().find(|n| is(n, "name", name))
    }

    /// The links into an input of a node.
    fn links(&self, node: &'a Value, input: Socket<'a>) -> &[(&'a str, &'a str)] {
        let key = (node["name"].as_str().unwrap_or_default(), input["identifier"].as_str().unwrap_or_default());
        self.into.get(&key).map_or(&[], Vec::as_slice)
    }

    /// The tree inside a group node.
    fn sub(&self, node: &'a Value) -> Option<Rc<Tree<'a>>> {
        let g = &self.groups[node["group"].as_str().filter(|_| is(node, "type", "GROUP"))?]["tree"];
        g.is_object().then(|| Tree::of(g, self.groups))
    }

    fn kind(&self, kind: &str) -> Option<&'a Value> {
        self.nodes.iter().find(|n| is(n, "type", kind))
    }

    fn active_output(&self) -> Option<&'a Value> {
        self.nodes.iter().find(|n| is_output(n))
    }
}

fn is_output(n: &Value) -> bool {
    is(n, "type", "OUTPUT_MATERIAL") && truthy(&n["props"]["is_active_output"])
}

fn socket_named<'a>(list: &'a Value, key: &str, what: &str) -> Option<Socket<'a>> {
    items(list).iter().find(|s| is(s, key, what))
}

/// Which input of a node.
enum Key {
    At(usize),
    Id(&'static str),
    Name(&'static str),
}

/// What an input is set to.
enum Constant {
    Number(f64),
    List(Vec<f64>),
}

/// A place in a node tree: a node, one of its inputs, and the groups it is inside of. It moves back along the links, into
/// groups and out of them.
#[derive(Clone)]
struct Nav<'a> {
    tree: Rc<Tree<'a>>,
    node: &'a Value,
    input: Option<Socket<'a>>,
    out: Option<Socket<'a>>,
    stack: Way<'a>,
    moved: bool,
}

impl<'a> Nav<'a> {
    fn select(&mut self, key: Key) {
        let ins = &self.node["inputs"];
        self.input = match key {
            Key::At(i) => ins.get(i),
            Key::Id(k) => socket_named(ins, "identifier", k),
            Key::Name(k) => socket_named(ins, "name", k),
        };
    }

    fn at(&self, key: Key) -> Nav<'a> {
        let mut n = self.clone();
        n.select(key);
        n
    }

    /// The place of the output it came through among the node's.
    fn out_index(&self) -> usize {
        let id = self.out.map(|o| &o["identifier"]);
        items(&self.node["outputs"]).iter().position(|s| Some(&s["identifier"]) == id).unwrap_or(0)
    }

    fn move_back(&mut self) {
        self.moved = false;
        let Some(input) = self.input else { return };
        let Some(&(from, socket)) = self.tree.links(self.node, input).first() else { return };
        let Some(node) = self.tree.node(from) else { return };
        self.node = node;
        self.out = socket_named(&node["outputs"], "identifier", socket);
        self.input = None;
        self.moved = true;
        match node["type"].as_str() {
            Some("REROUTE") => {
                self.select(Key::At(0));
                self.move_back();
            }
            Some("GROUP") => {
                let Some(sub) = self.tree.sub(node) else { return };
                let Some(end) = sub.kind("GROUP_OUTPUT") else { return };
                let i = self.out_index();
                self.stack.push((std::mem::replace(&mut self.tree, sub), node));
                self.node = end;
                self.out = None;
                self.select(Key::At(i));
                self.move_back();
            }
            Some("GROUP_INPUT") => {
                let i = self.out_index();
                let Some((tree, group)) = self.stack.pop() else { return };
                (self.tree, self.node) = (tree, group);
                self.select(Key::At(i));
                self.move_back();
            }
            _ => {}
        }
    }

    /// The place behind the input, when something is linked to it.
    fn back(&self) -> Option<Nav<'a>> {
        let mut n = self.clone();
        n.move_back();
        n.moved.then_some(n)
    }

    /// What the input is set to: its own value, or that of a value node behind it.
    fn constant(&self) -> Option<Constant> {
        let s = self.input?;
        let list = |v: &Value, n: usize| -> Option<Vec<f64>> { items(v).iter().take(n).map(Value::as_f64).collect() };
        let kind = s["type"].as_str().unwrap_or_default();
        if self.tree.links(self.node, s).is_empty() {
            return match kind {
                "RGBA" => list(&s["value"], 3).map(Constant::List),
                "SHADER" => Some(Constant::List(vec![0.0; 3])),
                "VECTOR" => list(&s["value"], 3).map(Constant::List),
                "VALUE" => s["value"].as_f64().map(Constant::Number),
                _ => None,
            };
        }
        let b = self.back()?;
        let v = &b.out?["value"];
        match (kind, b.node["type"].as_str()?) {
            ("RGBA" | "SHADER", "RGB") => list(v, 3).map(Constant::List),
            ("VALUE", "VALUE") => v.as_f64().map(Constant::Number),
            _ => None,
        }
    }

    fn number(&self) -> Option<f64> {
        match self.constant()? {
            Constant::Number(v) => Some(v),
            Constant::List(_) => None,
        }
    }

    /// The two inputs of a multiplication behind this one.
    fn factors(&self) -> Option<[Nav<'a>; 2]> {
        let b = self.back()?;
        let p = &b.node["props"];
        let (mix, maths) = (is(b.node, "type", "MIX"), is(b.node, "type", "MATH"));
        match self.input?["type"].as_str()? {
            "RGBA" if mix && is(p, "data_type", "RGBA") && is(p, "blend_type", "MULTIPLY") => {
                let whole = b.at(Key::Name("Factor")).number() == Some(1.0);
                whole.then(|| [b.at(Key::Id("A_Color")), b.at(Key::Id("B_Color"))])
            }
            "VALUE" if maths && is(p, "operation", "MULTIPLY") => Some([b.at(Key::At(0)), b.at(Key::At(1))]),
            _ => None,
        }
    }

    /// A constant multiplied in: gives it and goes on along the other factor.
    fn multiplied_constant(&mut self) -> Option<Constant> {
        let [a, b] = self.factors()?;
        let (c, rest) = match a.constant() {
            Some(c) => (c, b),
            None => (b.constant()?, a),
        };
        *self = rest;
        Some(c)
    }

    /// Whether a colour of the vertices is behind the input.
    fn is_vertex_colour(&self) -> bool {
        self.back().is_some_and(|b| {
            is(b.node, "type", "VERTEX_COLOR")
                || is(b.node, "type", "ATTRIBUTE") && is(&b.node["props"], "attribute_type", "GEOMETRY")
        })
    }

    /// The factor of a colour or an opacity: a constant, or a constant multiplied in, past a colour of the vertices.
    fn factor(&self) -> Option<Constant> {
        let mut n = self.clone();
        for past in [false, true] {
            if let Some(c) = n.constant().or_else(|| n.multiplied_constant()) {
                return Some(c);
            }
            if past || n.is_vertex_colour() {
                return None;
            }
            let [a, b] = n.factors()?;
            n = match (a.is_vertex_colour(), b.is_vertex_colour()) {
                (true, _) => b,
                (_, true) => a,
                _ => return None,
            };
        }
        None
    }

    /// The first picture behind the input, through groups.
    fn picture(&self) -> Option<&'a str> {
        let name = self.node["name"].as_str()?;
        let node = picture_behind(&self.tree, name, self.input?["identifier"].as_str()?, &self.stack)?;
        node["image"].as_str().filter(|i| !i.is_empty())
    }
}

fn picture_behind<'a>(tree: &Rc<Tree<'a>>, node: &str, input: &str, way: &Way<'a>) -> Option<&'a Value> {
    let id = |s: Socket<'a>| s["identifier"].as_str();
    for (from, socket) in tree.into.get(&(node, input)).into_iter().flatten() {
        let n = tree.node(from)?;
        let name = || socket_named(&n["outputs"], "identifier", socket)?["name"].as_str();
        let found = match n["type"].as_str() {
            Some("GROUP") => tree.sub(n).and_then(|sub| {
                let end = sub.kind("GROUP_OUTPUT")?;
                let s = socket_named(&end["inputs"], "name", name()?)?;
                let mut way = way.clone();
                way.push((tree.clone(), n));
                picture_behind(&sub, end["name"].as_str()?, id(s)?, &way)
            }),
            Some("GROUP_INPUT") => way.split_last().and_then(|((outer, group), rest)| {
                let s = socket_named(&group["inputs"], "name", name()?)?;
                picture_behind(outer, group["name"].as_str()?, id(s)?, &rest.to_vec())
            }),
            Some("TEX_IMAGE") => Some(n),
            _ => items(&n["inputs"]).iter().find_map(|i| picture_behind(tree, from, id(i)?, way)),
        };
        if found.is_some() {
            return found;
        }
    }
    None
}

/// Whether an output of a node reaches the material's output.
fn reaches_output<'a>(tree: &Rc<Tree<'a>>, node: &'a Value, socket: &str, way: &Way<'a>) -> bool {
    let key = (node["name"].as_str().unwrap_or_default(), socket);
    tree.outof.get(&key).into_iter().flatten().any(|(to, at)| {
        let Some(to) = tree.node(to) else { return false };
        let name = || socket_named(&to["inputs"], "identifier", at)?["name"].as_str();
        let past = |tree: &Rc<Tree<'a>>, node: &'a Value, way: &Way<'a>| {
            let s = name().and_then(|n| socket_named(&node["outputs"], "name", n)).and_then(|s| s["identifier"].as_str());
            s.is_some_and(|s| reaches_output(tree, node, s, way))
        };
        match (to["type"].as_str(), way.split_last()) {
            (Some("GROUP"), _) => tree.sub(to).is_some_and(|sub| {
                let mut way = way.clone();
                way.push((tree.clone(), to));
                sub.kind("GROUP_INPUT").is_some_and(|gi| past(&sub, gi, &way))
            }),
            (Some("GROUP_OUTPUT"), Some(((outer, group), rest))) => past(outer, group, &rest.to_vec()),
            _ if is_output(to) => true,
            _ => items(&to["outputs"])
                .iter()
                .any(|o| reaches_output(tree, to, o["identifier"].as_str().unwrap_or_default(), way)),
        }
    })
}

/// The unmuted nodes of a kind, then those inside groups.
fn nodes_of<'a>(tree: &Rc<Tree<'a>>, way: &Way<'a>, kind: &str, out: &mut Vec<(&'a Value, Rc<Tree<'a>>, Way<'a>)>) {
    let on = || tree.nodes.iter().filter(|n| !truthy(&n["mute"]));
    out.extend(on().filter(|n| is(n, "type", kind)).map(|n| (n, tree.clone(), way.clone())));
    for n in on() {
        if let Some(sub) = tree.sub(n) {
            let mut way = way.clone();
            way.push((tree.clone(), n));
            nodes_of(&sub, &way, kind, out);
        }
    }
}

/// The input `name` of the first node of a kind that reaches the output.
fn socket<'a>(tree: &Rc<Tree<'a>>, kind: &str, name: &str) -> Option<Nav<'a>> {
    let mut all = Vec::new();
    nodes_of(tree, &Vec::new(), kind, &mut all);
    all.into_iter().find_map(|(node, tree, stack)| {
        let out = node["outputs"][0]["identifier"].as_str()?;
        let input = Some(socket_named(&node["inputs"], "name", name)?);
        reaches_output(&tree, node, out, &stack).then(|| Nav { tree, node, input, out: None, stack, moved: false })
    })
}

/// The colour of a material without light: a background that reaches the output, or a colour linked straight to it.
fn unlit<'a>(tree: &Rc<Tree<'a>>) -> Option<Nav<'a>> {
    socket(tree, "BACKGROUND", "Color").or_else(|| {
        let node = tree.active_output()?;
        let n = Nav { tree: tree.clone(), node, input: node["inputs"].get(0), out: None, stack: Vec::new(), moved: false };
        let b = n.back()?;
        is(b.out?, "type", "RGBA").then_some(n)
    })
}

/// A material's tree, an output fed by a group (an MMD material) fed instead by a plain surface: its colour the base
/// picture's (and the picture's opacity when the material blends), else the group's own colour.
fn plain(rec: &Value) -> Cow<'_, Value> {
    let tree = &rec["tree"];
    let (nodes, links) = (items(&tree["nodes"]), items(&tree["links"]));
    let whole = || -> Option<Value> {
        let out = nodes.iter().find(|n| is_output(n))?["name"].as_str()?;
        let surface = |l: &&Value| l[2] == out && l[3] == "Surface";
        let from = links.iter().find(surface)?[0].as_str()?;
        let group = nodes.iter().find(|n| is(n, "name", from)).filter(|n| is(n, "type", "GROUP"))?;
        const NAME: &str = "\0plain";
        let mut links: Vec<Value> = links.iter().filter(|l| !surface(l)).cloned().collect();
        let mut colour = json!([0.8, 0.8, 0.8, 1.0]);
        let picture = nodes.iter().find(|n| is(n, "name", "mmd_base_tex")).filter(|t| truthy(&t["image"]));
        if picture.is_some() {
            links.push(json!(["mmd_base_tex", "Color", NAME, "Base Color"]));
            if rec["settings"]["blend_method"].as_str().unwrap_or("OPAQUE") != "OPAQUE" {
                links.push(json!(["mmd_base_tex", "Alpha", NAME, "Alpha"]));
            }
        } else {
            let own = socket_named(&group["inputs"], "name", "Diffuse Color").map(|c| &c["value"]);
            let rgb = own.filter(|v| !v.is_null()).unwrap_or(&rec["settings"]["diffuse_color"]);
            colour = json!([rgb[0], rgb[1], rgb[2], 1.0]);
        }
        links.push(json!([NAME, "BSDF", out, "Surface"]));
        let mut all = nodes.to_vec();
        all.push(json!({
            "name": NAME, "type": "BSDF_PRINCIPLED", "mute": false, "props": {}, "group": null, "image": null,
            "outputs": [{"identifier": "BSDF", "name": "BSDF", "type": "SHADER"}],
            "inputs": [{"identifier": "Base Color", "name": "Base Color", "type": "RGBA", "value": colour},
                       {"identifier": "Alpha", "name": "Alpha", "type": "VALUE", "value": 1.0}],
        }));
        Some(json!({"nodes": all, "links": links}))
    };
    whole().map_or(Cow::Borrowed(tree), Cow::Owned)
}

/// How a material lets light through, where it cuts, and its opacity's factor.
fn opacity(nav: Option<Nav>) -> (Option<&'static str>, Option<f64>, Option<f64>) {
    let Some(mut nav) = nav else { return (None, None, None) };
    if nav.number() == Some(1.0) {
        return (Some("OPAQUE"), None, None);
    }
    let mut cut = None;
    if let Some(b) = nav.back().filter(|b| is(b.node, "type", "MATH")) {
        let op = |n: &Nav| n.node["props"]["operation"].as_str().map(str::to_owned);
        let ends = |n: &Nav| [0, 1].map(|i| n.at(Key::At(i)).number());
        let over = |n: &Nav<'_>| match ends(n) {
            [None, Some(c)] => Some(c),
            _ => None,
        };
        match op(&b).as_deref() {
            Some("ROUND") => {
                nav = b.at(Key::At(0));
                cut = Some(0.5);
            }
            Some("SUBTRACT") if ends(&b)[0] == Some(1.0) => {
                let less = b.at(Key::At(1)).back().filter(|n| is(n.node, "type", "MATH") && op(n).as_deref() == Some("LESS_THAN"));
                if let Some((n, c)) = less.and_then(|n| over(&n).map(|c| (n, c))) {
                    nav = n.at(Key::At(0));
                    cut = Some(c);
                }
            }
            Some("GREATER_THAN") => {
                if let Some(c) = over(&b) {
                    nav = b.at(Key::At(0));
                    cut = Some(c);
                }
            }
            _ => {}
        }
    }
    let factor = match nav.factor() {
        Some(Constant::Number(v)) => Some(v),
        _ => None,
    };
    match cut {
        Some(c) => (Some("MASK"), Some(c), factor),
        None if factor == Some(0.0) => (Some("MASK"), Some(0.5), factor),
        None => (Some("BLEND"), None, factor),
    }
}

/// The glb's materials, and their textures and images, by material name.
struct Materials<'a> {
    lit: &'a Value,
    bake: &'a Path,
    done: HashMap<&'a str, usize>,
    textures: HashMap<String, Option<usize>>,
}

impl<'a> Materials<'a> {
    fn index(&mut self, o: &mut Out, name: Option<&'a str>) -> Result<Option<usize>> {
        let Some((name, rec)) = name.and_then(|n| Some((n, self.lit["materials"].get(n)?))) else { return Ok(None) };
        if let Some(i) = self.done.get(name) {
            return Ok(Some(*i));
        }
        let mat = self.gather(o, name, rec)?;
        let i = o.push("materials", mat);
        self.done.insert(name, i);
        Ok(Some(i))
    }

    fn gather(&mut self, o: &mut Out, name: &str, rec: &Value) -> Result<Value> {
        let settings = &rec["settings"];
        let mut mat = json!({"name": name});
        if !truthy(&settings["use_backface_culling"]) {
            mat["doubleSided"] = json!(true);
        }
        let white = |c: &[f64; 4]| *c == [1.0; 4];
        if settings["use_nodes"] == false || rec["tree"].is_null() {
            let c = &settings["diffuse_color"];
            let c = [0, 1, 2, 3].map(|i| if i == 3 { 1.0 } else { c[i].as_f64().unwrap_or(1.0) });
            if !white(&c) {
                mat["pbrMetallicRoughness"] = json!({"baseColorFactor": c});
            }
            return Ok(mat);
        }
        let plain = plain(rec);
        let tree = Tree::of(&plain, &self.lit["groups"]);
        let unlit = unlit(&tree);
        let alpha = if unlit.is_some() { None } else { socket(&tree, "BSDF_PRINCIPLED", "Alpha") };
        let colour = unlit.or_else(|| socket(&tree, "BSDF_PRINCIPLED", "Base Color"));
        let (mode, cut, a) = opacity(alpha);
        let rgb = match colour.as_ref().and_then(Nav::factor) {
            Some(Constant::List(c)) => [0, 1, 2].map(|i| c.get(i).copied().unwrap_or(1.0).clamp(0.0, 1.0)),
            _ => [1.0; 3],
        };
        let factor = [rgb[0], rgb[1], rgb[2], a.unwrap_or(1.0)];
        let mut pbr = Map::new();
        if !white(&factor) {
            pbr.insert("baseColorFactor".into(), json!(factor));
        }
        if let Some(image) = colour.as_ref().and_then(Nav::picture) {
            if let Some(t) = self.texture(o, image)? {
                pbr.insert("baseColorTexture".into(), json!({"index": t}));
            }
        }
        if !pbr.is_empty() {
            mat["pbrMetallicRoughness"] = pbr.into();
        }
        if let Some(m) = mode.filter(|m| *m != "OPAQUE") {
            mat["alphaMode"] = json!(m);
        }
        if let Some(c) = cut.filter(|c| *c != 0.5) {
            mat["alphaCutoff"] = json!(c);
        }
        Ok(mat)
    }

    fn texture(&mut self, o: &mut Out, image: &str) -> Result<Option<usize>> {
        if let Some(t) = self.textures.get(image) {
            return Ok(*t);
        }
        let rec = &self.lit["images"][image];
        let made = if rec.is_null() || truthy(&rec["missing"]) {
            None
        } else {
            let path = self.bake.join(rec["file"].as_str().unwrap_or_default());
            let mut data = crate::common::read(&path)?;
            let mime = match rec["format"].as_str() {
                Some("JPEG") => "image/jpeg",
                Some("PNG") => "image/png",
                // a browser reads no other kind
                _ => {
                    let mut png = std::io::Cursor::new(Vec::new());
                    crate::draw::open(&path)?.write_to(&mut png, image::ImageFormat::Png)?;
                    data = png.into_inner();
                    "image/png"
                }
            };
            let view = o.view(&data);
            let name = image.rsplit_once('.').map_or(image, |n| n.0);
            let source = o.push("images", json!({"name": name, "mimeType": mime, "bufferView": view}));
            Some(o.push("textures", json!({"source": source})))
        };
        self.textures.insert(image.to_owned(), made);
        Ok(made)
    }
}
