//! mk's own model file (`model/vrm.py`, docs/design.md: VRM): a VRM 1.0 written beside the PMX. The structure is the
//! Python's exactly, numbers within 1e-5.
//!
//! A .vrm is one binary glTF 2.0 file with its textures inside and these extensions:
//!
//! - `VRMC_vrm`: the licence, the humanoid's bones, the expressions, the eyes, first person.
//! - `VRMC_springBone`: a spring for every physics chain, its strength by the chain's family, and the static rigid bodies as
//!   colliders, a group for every PMX collision group.
//! - `VRMC_node_constraint`: a rotation grant onto a bone the humanoid does not drive.
//! - `VRMC_materials_mtoon`: MMD's look: the lit colour, the toon ramp's darkest row and where its step is, the edge.
//! - `MK_rig`: what VRM cannot hold (`rig`): the way back to the PMX's rest, IK, the other morphs, bodies, joints, folds,
//!   cloth copies.
//!
//! The rest pose is VRM's T-pose, posed with the model's own weights and grants: every node keeps no rotation, vertices,
//! normals and morphs are the posed ones, and an IK bone sits where its target went.

mod config;
mod humanoid;
mod material;
mod rig;

pub use config::{Config, Look, Spring, config};
pub use rig::{rig_entries, rig_layers};

use crate::glb::{Bin, INDICES, Images, Of, VERTICES, gl, pack, save};
use crate::lab::{self, Model};
use crate::pmx_take::{to_model, turn_of};
use anyhow::{Result, ensure};
use glam::{DMat3, DVec3, Vec4};
use humanoid::humanoid;
use material::Mats;
use mk_base::np::py_round;
use mk_base::{bonemap, families, pyjson};
use mk_model::pmx::{self, Offsets};
use mk_model_core::layers::Layers;
use mk_model_core::pose::Rigid;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

const SPEC_VERSION: &str = "1.0";

// ------------------------------------------------------------------------------------------------ numbers
fn r6(v: f64) -> f64 {
    py_round(v, 6)
}

fn list<const N: usize>(v: [f64; N]) -> Value {
    json!(v.map(r6).to_vec())
}

/// A model-space vector in glTF's axes, to six digits.
fn vec(v: DVec3) -> Value {
    list(gl(v).to_array())
}

fn f64s<const N: usize>(v: [f32; N]) -> [f64; N] {
    v.map(f64::from)
}

/// A model-space rotation as glTF's x, y, z, w.
fn quat(r: DMat3) -> Value {
    let axes = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);
    let r = axes * r * axes.transpose();
    let m = |i: usize, j: usize| r.col(j)[i];
    let trace = m(0, 0) + m(1, 1) + m(2, 2);
    // by the largest of the four squares
    let d = [m(0, 0), m(1, 1), m(2, 2), trace];
    let i = (1..4).fold(0, |best, i| if d[i] > d[best] { i } else { best });
    let mut q = [0.0; 4];
    if i == 3 {
        q = [m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1), 1.0 + trace];
    } else {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        q[i] = 1.0 - trace + 2.0 * m(i, i);
        q[j] = m(j, i) + m(i, j);
        q[k] = m(k, i) + m(i, k);
        q[3] = m(k, j) - m(j, k);
    }
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    list(q.map(|v| v / n))
}

fn unique_names(names: &[String]) -> Vec<String> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(names.len());
    for n in names {
        let n = if n.is_empty() { "bone" } else { n };
        let name = match seen.get_mut(n) {
            Some(k) => {
                *k += 1;
                format!("{n}_{k}")
            }
            None => {
                seen.insert(n.to_owned(), 0);
                n.to_owned()
            }
        };
        out.push(name);
    }
    out
}

/// The model in its T-pose, as the file's parts are made from it.
struct Posed<'a> {
    m: &'a Model,
    pmx: &'a pmx::Model,
    unit: f64,
    turns: BTreeMap<usize, DMat3>,
    /// Each bone's transform.
    at: Vec<Rigid>,
    heads: Vec<DVec3>,
    tails: Vec<DVec3>,
}

impl Posed<'_> {
    fn bone(&self, b: i32) -> Option<usize> {
        usize::try_from(b).ok().filter(|b| *b < self.at.len())
    }

    /// Where a bone's transform (none: nothing's) takes a place given in PMX space.
    fn place(&self, bone: Option<usize>, p: [f32; 3]) -> DVec3 {
        let p = to_model(p) * self.unit;
        bone.map_or(p, |b| self.at[b].turn * p + self.at[b].shift)
    }

    fn turn(&self, bone: Option<usize>) -> DMat3 {
        bone.map_or(DMat3::IDENTITY, |b| self.at[b].turn)
    }
}

/// A physics chain: its bones from the root, and the rigid body that moves each.
struct Chain {
    bones: Vec<usize>,
    bodies: Vec<usize>,
    family: &'static str,
}

/// The chains of bones dynamic bodies move, from a root that hangs from one they do not; a branch is a chain of its own.
/// `skip`: the humanoid's bones, which no spring may move.
fn chains(p: &Posed, skip: &HashSet<usize>) -> Vec<Chain> {
    let mut dynamic: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, b) in p.pmx.bodies.iter().enumerate().filter(|(_, b)| b.mode != 0) {
        if let Some(bone) = p.bone(b.bone).filter(|b| !skip.contains(b)) {
            dynamic.entry(bone).or_insert(i);
        }
    }
    let parents = &p.m.rig.parents;
    let mut kids = vec![Vec::new(); parents.len()];
    for (&b, _) in &dynamic {
        if let Some(up) = parents[b] {
            kids[up].push(b);
        }
    }
    let mut out = Vec::new();
    for &root in dynamic.keys().filter(|b| parents[**b].is_none_or(|p| !dynamic.contains_key(&p))) {
        let mut stack = vec![root];
        while let Some(first) = stack.pop() {
            let mut bones = vec![first];
            while let [next, rest @ ..] = &kids[bones[bones.len() - 1]][..] {
                bones.push(*next);
                stack.extend(rest);
            }
            let family = families::classify(bones.iter().take(3).map(|&b| &p.m.bones[b]));
            out.push(Chain { bodies: bones.iter().map(|b| dynamic[b]).collect(), bones, family });
        }
    }
    out
}

/// Four bones and weights a vertex: a bone named twice merged, a vertex on none given to the first bone, and each row
/// summing to one in `f32`.
fn skin(m: &Model) -> (Vec<[u16; 4]>, Vec<[f32; 4]>, usize) {
    let mut free = 0;
    let row = |(b, w): (&[u32; 4], &[f64; 4])| {
        let (mut b, mut w) = (*b, *w);
        for k in 1..4 {
            for j in 0..k {
                if b[j] == b[k] && w[k] > 0.0 {
                    w[j] += w[k];
                    w[k] = 0.0;
                }
            }
        }
        (0..4).filter(|&k| w[k] <= 0.0).for_each(|k| b[k] = 0);
        let mut sum: f64 = w.iter().sum();
        if sum <= 0.0 {
            free += 1;
            (b[0], w[0], sum) = (0, 1.0, 1.0);
        }
        let mut w = w.map(|w| (w / sum) as f32);
        let top = (1..4).fold(0, |t, k| if w[k] > w[t] { k } else { t });
        w[top] = 0.0;
        w[top] = 1.0 - w.iter().sum::<f32>();
        (b.map(|b| b as u16), w)
    };
    let (b, w) = m.skin.bones.iter().zip(&m.skin.weights).map(row).unzip();
    (b, w, free)
}

/// What was written.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub vrm: PathBuf,
    pub mb: f64,
    pub bones: usize,
    pub humanoid: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub materials: usize,
    pub morph_targets: usize,
    pub expressions: Expressions,
    pub springs: usize,
    pub spring_joints: usize,
    pub colliders: usize,
    pub constraints: usize,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Expressions {
    pub preset: Vec<String>,
    pub custom: usize,
}

/// Writes a PMX as a VRM 1.0. Its texture paths are taken against `root`; `unit` metres a PMX unit; `layers` what the parts
/// know that a PMX cannot hold; `name` the model's title (None: the PMX's).
pub fn write(path: &Path, pmx: &pmx::Model, root: &Path, unit: f64, layers: &Layers, cfg: &Config, name: Option<&str>) -> Result<Report> {
    let title = name.or(Some(&pmx.name)).filter(|n| !n.is_empty()).unwrap_or("model");
    let mut warn = Vec::new();
    ensure!(!pmx.bones.is_empty() && !pmx.vertices.is_empty(), "the model has no bones or no vertices");
    ensure!(!pmx.faces.is_empty(), "the model has no triangles");
    ensure!(pmx.bones.len() <= usize::from(u16::MAX), "the model has {} bones: a VRM takes 65535", pmx.bones.len());
    let m = lab::plain(pmx, root, unit, title, "");
    let turns = m.rig.pose("tpose")?;
    let at = m.matrices(&turns);
    let (verts, normals) = m.skin.apply(&m.verts, &m.normals, &at);
    let posed = |all: &[DVec3]| -> Vec<DVec3> { all.iter().zip(&at).map(|(p, g)| g.turn * *p + g.shift).collect() };
    let (mut heads, mut tails) = (posed(&m.rig.heads), posed(&m.rig.tails));
    for (b, bone) in pmx.bones.iter().enumerate() {
        let target = bone.ik.as_ref().and_then(|ik| usize::try_from(ik.target).ok()).filter(|t| *t < heads.len());
        if let Some(t) = target {
            let from = m.rig.heads[t];
            (heads[b], tails[b]) = (heads[t] + (m.rig.heads[b] - from), tails[t] + (m.rig.tails[b] - from));
        }
    }
    let p = Posed { m: &m, pmx, unit, turns: turns.into_iter().collect(), at, heads, tails };
    let nb = p.heads.len();
    let parents = &m.rig.parents;
    let hum = humanoid(&m, &mut warn)?;
    let hum_bones: HashSet<usize> = hum.iter().map(|h| h.1).collect();

    let (joints, weights, free) = skin(&m);
    if free > 0 {
        warn.push(format!("{free} vertices had no weights: they follow the root bone"));
    }

    // ---- nodes: the bones (node i is bone i), the springs' ends, the mesh
    let names = unique_names(&m.bones);
    let mut nodes: Vec<Value> = (0..nb)
        .map(|b| json!({"name": names[b], "translation": vec(p.heads[b] - parents[b].map_or(DVec3::ZERO, |u| p.heads[u]))}))
        .collect();
    let mut children = vec![Vec::new(); nb];
    (0..nb).filter_map(|b| Some((parents[b]?, b))).for_each(|(up, b)| children[up].push(b));

    // ---- the mesh: a primitive a material over the same vertices
    let mut bin = Bin::default();
    let float = |v: DVec3| v.as_vec3().to_array();
    let pos = bin.places(&verts.iter().map(|v| float(gl(*v))).collect::<Vec<_>>());
    let normals: Vec<_> = normals.iter().map(|n| gl(*n)).map(|n| float(n / n.length().max(1e-12))).collect();
    let normal = bin.acc(&normals, "VEC3", Of::F32, VERTICES);
    let uv = bin.acc(&m.uv, "VEC2", Of::F32, VERTICES);
    let joints_acc = bin.acc(&joints, "VEC4", Of::U16, VERTICES);
    let weights_acc = bin.acc(&weights, "VEC4", Of::F32, VERTICES);
    let bind = |h: &DVec3| {
        let t = float(-gl(*h));
        [Vec4::X, Vec4::Y, Vec4::Z, Vec4::new(t[0], t[1], t[2], 1.0)].map(|c| c.to_array())
    };
    let bind = bin.acc(&p.heads.iter().map(bind).collect::<Vec<_>>(), "MAT4", Of::F32, None);

    // a morph turns with the bones its vertices hang on
    let n = verts.len();
    let blended = |v: usize| (0..4).fold(DMat3::ZERO, |r, k| r + p.at[usize::from(joints[v][k])].turn * f64::from(weights[v][k]));
    let morph = |o: &[(u32, [f32; 3])]| {
        let mut by: Vec<(u32, DVec3)> = o.iter().filter(|o| (o.0 as usize) < n).map(|&(v, d)| (v, to_model(d) * unit)).collect();
        by.sort_by_key(|b| b.0);
        by.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        by.retain(|b| b.1 != DVec3::ZERO);
        by.into_iter().map(|(v, d)| (v, float(gl(blended(v as usize) * d)))).unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let moved: Vec<_> = pmx
        .morphs
        .par_iter()
        .map(|s| match &s.offsets {
            Offsets::Vertex(o) => morph(o),
            _ => Default::default(),
        })
        .collect();
    let mut target_of: Vec<Option<usize>> = vec![None; pmx.morphs.len()];
    let (mut targets, mut target_names) = (Vec::new(), Vec::new());
    for (i, (at, by)) in moved.iter().enumerate().filter(|(_, m)| !m.0.is_empty()) {
        target_of[i] = Some(targets.len());
        targets.push(json!({"POSITION": bin.sparse(n, at, by)}));
        target_names.push(pmx.morphs[i].name.as_str());
    }

    let mut images = Images::read(m.textures.iter().flatten())?;
    let mats = Mats::new(pmx, root, cfg.outline, &mut bin, &mut images, &mut warn, |bin, i| {
        let mine = m.tris.iter().zip(&m.tri_mat).filter(|(_, mat)| **mat as usize == i);
        let tris: Vec<[u32; 3]> = mine.map(|(&[a, b, c], _)| [a, c, b]).collect();
        (!tris.is_empty()).then(|| bin.acc(tris.as_flattened(), "SCALAR", Of::U32, INDICES))
    })?;
    let primitives: Vec<Value> = mats
        .indices
        .iter()
        .map(|&(mat, indices)| {
            let mut prim = json!({
                "attributes": {"POSITION": pos, "NORMAL": normal, "TEXCOORD_0": uv, "JOINTS_0": joints_acc, "WEIGHTS_0": weights_acc},
                "indices": indices, "material": mat,
            });
            if !targets.is_empty() {
                prim["targets"] = json!(targets);
            }
            prim
        })
        .collect();

    // ---- springs and what they collide with
    let chains = chains(&p, &hum_bones);
    let mut springs = Vec::with_capacity(chains.len());
    let mut spring_joints = 0;
    for c in &chains {
        let s = cfg.spring(c.family);
        let mut js = Vec::with_capacity(c.bones.len() + 1);
        for (&b, &body) in c.bones.iter().zip(&c.bodies) {
            let body = &pmx.bodies[body];
            let size = body.size.map(|s| f64::from(s) * unit);
            let radius = if body.shape == 1 { size.iter().copied().fold(f64::INFINITY, f64::min) } else { size[0] };
            js.push(json!({
                "node": b, "hitRadius": py_round(radius, 5), "stiffness": s.stiffness, "gravityPower": s.gravity,
                "gravityDir": [0.0, -1.0, 0.0], "dragForce": s.drag,
            }));
        }
        let last = c.bones[c.bones.len() - 1];
        let end = p.tails[last] - p.heads[last];
        if end.length() > 1e-6 {
            children[last].push(nodes.len());
            js.push(json!({"node": nodes.len()}));
            nodes.push(json!({"name": format!("{}_end", names[last]), "translation": vec(end)}));
        }
        spring_joints += js.len();
        springs.push(json!({"name": m.bones[c.bones[0]], "joints": js}));
    }
    let mesh_node = nodes.len();
    let mesh_name = [m.names[0].as_str(), name.unwrap_or(""), "mesh"].into_iter().find(|n| !n.is_empty());
    nodes.push(json!({"name": mesh_name, "mesh": 0, "skin": 0}));
    for (b, c) in children.into_iter().enumerate().filter(|(_, c)| !c.is_empty()) {
        nodes[b]["children"] = c.into();
    }
    let on_springs: HashSet<usize> = chains.iter().flat_map(|c| &c.bones).copied().collect();
    let (colliders, groups) = colliders(&p, &on_springs);
    for (s, c) in springs.iter_mut().zip(&chains) {
        let mask = c.bodies.iter().fold(0, |mask, &b| mask | pmx.bodies[b].mask);
        let hits: Vec<usize> = groups.keys().enumerate().filter(|(_, g)| mask >> **g & 1 == 1).map(|(k, _)| k).collect();
        if !hits.is_empty() {
            s["colliderGroups"] = hits.into();
        }
    }

    // ---- constraints
    let (constraints, grants) = constraints(&p, &hum_bones, &mut warn);
    for (b, (source, weight)) in &constraints {
        nodes[*b]["extensions"] = json!({"VRMC_node_constraint": {
            "specVersion": SPEC_VERSION, "constraint": {"rotation": {"source": source, "weight": r6(*weight)}},
        }});
    }

    // ---- expressions
    let folds: HashSet<&str> = layers.folds.iter().map(|f| f.morph.as_str()).collect();
    let (preset, custom) = expressions(&Faces { pmx, mats: &mats, target_of: &target_of, mesh_node }, cfg, &folds);
    let mut meta = cfg.meta.clone();
    meta.retain(|_, v| !matches!(v, Value::Null) && v.as_str() != Some("") && v.as_array().is_none_or(|a| !a.is_empty()));
    meta.entry("name").or_insert_with(|| title.into());
    let authors: Vec<Value> = match meta.get("authors") {
        Some(Value::Array(a)) => a.iter().map(|a| a.as_str().map_or_else(|| a.to_string(), str::to_owned).into()).collect(),
        Some(Value::String(one)) => vec![one.clone().into()],
        _ => vec!["unknown".into()],
    };
    meta.insert("authors".into(), authors.into());
    let bones: Map<String, Value> = hum.iter().map(|(k, b)| (k.to_string(), json!({"node": b}))).collect();
    let mut vrm = json!({
        "specVersion": SPEC_VERSION, "meta": meta, "humanoid": {"humanBones": bones},
        "firstPerson": {"meshAnnotations": [{"node": mesh_node, "type": "auto"}]},
    });
    let report = Expressions { preset: preset.keys().map(String::from).collect::<std::collections::BTreeSet<_>>().into_iter().collect(), custom: custom.len() };
    let mut both = Map::new();
    if !preset.is_empty() {
        both.insert("preset".into(), preset.into());
    }
    if !custom.is_empty() {
        both.insert("custom".into(), custom.into());
    }
    if !both.is_empty() {
        vrm["expressions"] = both.into();
    }
    let bone_of = |n: &str| hum.iter().find(|h| h.0 == n).map(|h| p.heads[h.1]);
    if let (Some(l), Some(r), Some(head)) = (bone_of("leftEye"), bone_of("rightEye"), bone_of("head")) {
        let range = |degrees: f64| json!({"inputMaxValue": 90.0, "outputScale": degrees});
        vrm["lookAt"] = json!({
            "type": "bone", "offsetFromHeadBone": vec(0.5 * (l + r) - head), "rangeMapHorizontalInner": range(cfg.look.inner),
            "rangeMapHorizontalOuter": range(cfg.look.outer), "rangeMapVerticalDown": range(cfg.look.down),
            "rangeMapVerticalUp": range(cfg.look.up),
        });
    }
    let mut spring_ext = json!({"specVersion": SPEC_VERSION});
    if !colliders.is_empty() {
        spring_ext["colliders"] = json!(colliders);
        let group = |(g, c): (&u8, &Vec<usize>)| json!({"name": format!("group {g}"), "colliders": c});
        spring_ext["colliderGroups"] = groups.iter().map(group).collect();
    }
    if !springs.is_empty() {
        spring_ext["springs"] = json!(springs);
    }
    let mk = rig::rig(&p, &target_of, &chains, grants, &mats, layers, &mut bin, &mut warn)?;

    let mut used = vec!["VRMC_materials_mtoon", "VRMC_springBone", "VRMC_vrm", "MK_rig"];
    if !constraints.is_empty() {
        used.insert(2, "VRMC_node_constraint");
    }
    let mut mesh = json!({"name": title, "primitives": primitives});
    if !targets.is_empty() {
        mesh["weights"] = vec![0.0; targets.len()].into();
        mesh["extras"] = json!({"targetNames": target_names});
    }
    let roots: Vec<usize> = (0..nb).filter(|&b| parents[b].is_none()).collect();
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "mk-mmd (mk model vrm)"}, "extensionsUsed": used, "scene": 0,
        "scenes": [{"name": title, "nodes": roots.iter().chain([&mesh_node]).collect::<Vec<_>>()}], "nodes": nodes, "meshes": [mesh],
        "skins": [{"inverseBindMatrices": bind, "joints": (0..nb).collect::<Vec<_>>(), "skeleton": roots.first()}],
        "extensions": {"VRMC_vrm": vrm, "VRMC_springBone": spring_ext, "MK_rig": mk},
    });
    let materials = mats.gltf.len();
    doc["materials"] = mats.gltf.into();
    images.finish(&mut doc);
    let out = pack(doc, bin)?;
    save(path, &out)?;
    Ok(Report {
        vrm: path.to_owned(),
        mb: py_round(out.len() as f64 / 1e6, 2),
        bones: nb,
        humanoid: hum.len(),
        vertices: n,
        triangles: m.tris.len(),
        materials,
        morph_targets: targets.len(),
        expressions: report,
        springs: springs.len(),
        spring_joints,
        colliders: colliders.len(),
        constraints: constraints.len(),
        warnings: warn,
    })
}

/// The static bodies as spheres and capsules (a box is the capsule along its longest side), and which are in each PMX group.
fn colliders(p: &Posed, on_springs: &HashSet<usize>) -> (Vec<Value>, BTreeMap<u8, Vec<usize>>) {
    let (mut out, mut groups) = (Vec::new(), BTreeMap::<u8, Vec<usize>>::new());
    for body in p.pmx.bodies.iter().filter(|b| b.mode == 0) {
        let Some(b) = p.bone(body.bone).filter(|b| !on_springs.contains(b)) else { continue };
        let turn = p.at[b].turn * turn_of(body.rot);
        let off = p.place(Some(b), body.pos) - p.heads[b];
        let s = body.size.map(|s| f64::from(s) * p.unit);
        let shape = if body.shape == 0 {
            json!({"sphere": {"offset": vec(off), "radius": py_round(s[0], 5)}})
        } else {
            let (axis, half, radius) = if body.shape == 2 {
                (turn.z_axis, s[1] / 2.0, s[0])
            } else {
                let side = [s[0], s[2], s[1]];
                let k = (1..3).fold(0, |k, i| if side[i] > side[k] { i } else { k });
                let radius = (side[(k + 1) % 3] + side[(k + 2) % 3]) / 2.0;
                (turn.col(k), (side[k] - radius).max(0.0), radius)
            };
            json!({"capsule": {"offset": vec(off - axis * half), "radius": py_round(radius, 5), "tail": vec(off + axis * half)}})
        };
        groups.entry(body.group).or_default().push(out.len());
        out.push(json!({"node": b, "shape": shape}));
    }
    (out, groups)
}

type Constraints = BTreeMap<usize, (usize, f64)>;

/// The rotation grants VRM can hold (each bone's source and share), and all grants as `MK_rig` keeps them, with why a grant
/// is no constraint.
fn constraints(p: &Posed, hum: &HashSet<usize>, warn: &mut Vec<String>) -> (Constraints, Vec<Value>) {
    let (mut out, mut kept) = (Constraints::new(), Vec::new());
    let eyes = p.m.sem("eyes");
    for (b, bone) in p.pmx.bones.iter().enumerate() {
        let Some((g, parent)) = bone.grant.filter(|g| g.rotate || g.shift).and_then(|g| Some((g, p.bone(g.parent)?))) else { continue };
        let ratio = f64::from(g.ratio);
        // what both eyes turn comes from the eye on the bone's side, which VRM's look-at turns
        let source = if Some(parent) == eyes {
            bonemap::split_side(&bone.name, "").0.and_then(|side| p.m.sem(&format!("eye.{side}")))
        } else {
            Some(parent)
        };
        let why = if g.shift {
            Some("a moving grant".to_owned())
        } else if hum.contains(&b) {
            Some("onto a humanoid bone (the humanoid drives it)".to_owned())
        } else if source.is_none_or(|s| s == b) {
            Some("from both eyes, on a bone of neither side".to_owned())
        } else if !(ratio > 0.0 && ratio <= 1.0) {
            Some(format!("ratio {} (a constraint takes 0..1)", pyjson::g(ratio)))
        } else {
            None
        };
        if let (None, Some(s)) = (&why, source) {
            out.insert(b, (s, ratio));
        }
        kept.push(json!({
            "node": b, "source": parent, "ratio": r6(ratio), "rotate": g.rotate, "move": g.shift,
            "constraint": source.filter(|_| why.is_none()).map(|s| json!({"source": s})), "why": why,
        }));
    }
    // no chain of sources may come back to its bone
    for b in out.keys().copied().collect::<Vec<_>>() {
        let mut seen = HashSet::from([b]);
        let mut at = out.get(&b).map(|c| c.0);
        while let Some(s) = at.filter(|s| out.contains_key(s)) {
            if !seen.insert(s) {
                warn.push(format!("grant cycle through {}: no constraint", p.m.bones[b]));
                out.remove(&b);
                break;
            }
            at = out.get(&s).map(|c| c.0);
        }
    }
    (out, kept)
}

/// What the expressions are made of.
struct Faces<'a> {
    pmx: &'a pmx::Model,
    mats: &'a Mats,
    target_of: &'a [Option<usize>],
    mesh_node: usize,
}

/// The morph targets an expression takes and how much of each, and the colours it changes.
type Binds = (BTreeMap<usize, f64>, Vec<Value>);

impl Faces<'_> {
    /// Adds a morph at a share, groups unrolled.
    fn bind(&self, i: usize, share: f64, seen: &mut Vec<usize>, into: &mut Binds) {
        let mut take = |t: usize, w: f64| {
            let at = into.0.entry(t).or_insert(0.0);
            *at = (*at + w).min(1.0);
        };
        match &self.pmx.morphs[i].offsets {
            Offsets::Vertex(_) => {
                if let Some(t) = self.target_of[i] {
                    take(t, share);
                }
            }
            Offsets::Group(o) if !seen.contains(&i) => {
                let mut own = Binds::default();
                seen.push(i);
                for &(j, r) in o {
                    if let Some(j) = usize::try_from(j).ok().filter(|j| *j < self.pmx.morphs.len()) {
                        self.bind(j, share * f64::from(r), seen, &mut own);
                    }
                }
                seen.pop();
                own.0.into_iter().for_each(|(t, w)| take(t, w));
                into.1.extend(own.1);
            }
            Offsets::Material(o) => into.1.extend(self.mats.binds(self.pmx, o, share)),
            _ => {}
        }
    }

    fn expression(&self, (targets, colours): Binds, preset: &str) -> Option<Value> {
        if targets.is_empty() && colours.is_empty() {
            return None;
        }
        let bind = |(t, w): (usize, f64)| json!({"node": self.mesh_node, "index": t, "weight": r6(w)});
        let targets: Vec<Value> = targets.into_iter().filter(|t| t.1 > 0.0).map(bind).collect();
        let mut e = json!({"morphTargetBinds": targets, "isBinary": false});
        if !colours.is_empty() {
            e["materialColorBinds"] = colours.into();
        }
        if config::EMOTIONS.contains(&preset) {
            e["overrideBlink"] = "blend".into();
            e["overrideLookAt"] = "none".into();
            e["overrideMouth"] = if preset == "surprised" { "blend" } else { "none" }.into();
        }
        Some(e)
    }
}

/// VRM's own expressions, and every other vertex, group and material morph under its PMX name (fold shapes left out).
fn expressions(f: &Faces, cfg: &Config, folds: &HashSet<&str>) -> (Map<String, Value>, Map<String, Value>) {
    let morphs = &f.pmx.morphs;
    let sem: HashMap<&str, &str> = bonemap::morph_map(morphs.iter().map(|m| m.name.as_str())).into_iter().collect();
    let by_name: HashMap<&str, usize> = morphs.iter().enumerate().map(|(i, m)| (m.name.as_str(), i)).collect();
    let (mut preset, mut custom) = (Map::new(), Map::new());
    for (name, default) in config::PRESETS {
        let own = cfg.expressions.iter().find(|e| e.0 == *name).filter(|e| !e.1.is_empty());
        let entries: Vec<(&str, f64)> = match own {
            Some(e) => e.1.iter().map(|(m, w)| (m.as_str(), *w)).collect(),
            None => default.to_vec(),
        };
        let mut binds = Binds::default();
        for (m, w) in entries {
            if let Some(&i) = by_name.get(sem.get(m).copied().unwrap_or(m)) {
                f.bind(i, w, &mut Vec::new(), &mut binds);
            }
        }
        preset.extend(f.expression(binds, name).map(|e| (name.to_string(), e)));
    }
    for (i, m) in morphs.iter().enumerate() {
        if folds.contains(m.name.as_str()) || config::all_presets().any(|p| p == m.name) || custom.contains_key(&m.name) {
            continue;
        }
        let mut binds = Binds::default();
        f.bind(i, 1.0, &mut Vec::new(), &mut binds);
        custom.extend(f.expression(binds, "").map(|e| (m.name.clone(), e)));
    }
    (preset, custom)
}
