//! The meshes of a glTF file: the vertices of a mesh's primitives joined where they lie on one another, their normals,
//! colours and UV maps kept on the corners.

use super::file::{File, at, items};
use super::material::{Paints, UvOf};
use super::{Axes, Left, Names, Nodes, linear, name_of};
use crate::propcard::Tri;
use anyhow::{Context, Result, ensure};
use glam::{DMat3, DMat4, DVec3};
use mk_base::pyjson::Repr;
use mk_geo::Mesh;
use mk_geo::finish::with_corner_normals;
use mk_kit::Kit;
use mk_kit::kit::Obj;
use mk_scene::{AttributeData, Domain};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

/// The attribute that holds the colours of its corners.
pub const COLOURS: &str = "Color";

/// A mesh of the file, in the prop's axes and the file's measure.
pub struct Shape {
    v: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    /// Each triangle's place in `paints`.
    paint: Vec<u16>,
    /// The materials it is drawn with.
    paints: Vec<Option<usize>>,
    /// Per corner; its face's own where the file gives none.
    normals: Vec<DVec3>,
    colours: Option<Vec<[f32; 4]>>,
    /// The UV maps its materials read, in their order, v upwards.
    uv: Vec<Vec<[f32; 2]>>,
    /// Its morphs: the name, the weight it starts with, the move of every vertex.
    morphs: Vec<(String, f64, Vec<DVec3>)>,
}

/// The meshes by their number, a skinned one by its node's too: it is bent where that node stands.
pub struct Shapes(HashMap<(usize, Option<usize>), Shape>);

impl Shapes {
    pub fn of(&self, key: (usize, Option<usize>)) -> Option<&Shape> {
        self.0.get(&key)
    }

    /// The triangles of all that is shown, where they stand in the file.
    pub fn triangles(&self, nodes: &Nodes) -> Vec<Tri> {
        let mut out = Vec::new();
        for (i, key) in nodes.shows(self) {
            let (s, m) = (&self.0[&key], if key.1.is_some() { DMat4::IDENTITY } else { nodes.all[i].world });
            let mut v = s.v.clone();
            for (_, w, by) in s.morphs.iter().filter(|m| m.1 != 0.0) {
                v.iter_mut().zip(by).for_each(|(p, d)| *p += *d * *w);
            }
            v.iter_mut().for_each(|p| *p = m.transform_point3(*p));
            out.extend(s.tris.iter().map(|t| t.map(|i| v[i as usize])));
        }
        out
    }
}

impl Nodes {
    fn shows<'a>(&'a self, shapes: &'a Shapes) -> impl Iterator<Item = (usize, (usize, Option<usize>))> + 'a {
        self.order.iter().filter_map(|&i| Some((i, self.all[i].mesh?))).filter(|(_, k)| shapes.0.contains_key(k))
    }
}

/// Every mesh the shown nodes draw.
pub fn read(f: &File, nodes: &Nodes, axes: Axes, left: &mut Left) -> Result<Shapes> {
    let mut out = HashMap::new();
    for &i in &nodes.order {
        let Some(key) = nodes.all[i].mesh.filter(|k| !out.contains_key(k)) else { continue };
        let of = &f.doc["meshes"][key.0];
        let name = name_of(of, "mesh", key.0);
        let bones = match key.1 {
            Some(node) => Some(bones(f, nodes, at(&f.doc["nodes"][node]["skin"]).unwrap_or(usize::MAX), axes)?),
            None => None,
        };
        if bones.is_some() {
            left.say(format!("mesh {}: its bones; it stands in the pose of the file", name.repr()));
        }
        if let Some(s) = shape(f, of, &name, bones.as_deref(), axes, left).with_context(|| format!("mesh {}", name.repr()))? {
            out.insert(key, s);
        }
    }
    Ok(Shapes(out))
}

/// What each joint of a skin does to a vertex, in the prop's axes.
fn bones(f: &File, nodes: &Nodes, skin: usize, axes: Axes) -> Result<Vec<DMat4>> {
    let s = &f.doc["skins"][skin];
    let binds = at(&s["inverseBindMatrices"]).map(|a| f.rows::<16>(a)).transpose()?.unwrap_or_default();
    let turn = DMat4::from_mat3(DMat3::from_cols(axes.turned([1.0, 0.0, 0.0]), axes.turned([0.0, 1.0, 0.0]), axes.turned([0.0, 0.0, 1.0])));
    items(&s["joints"])
        .enumerate()
        .map(|(k, j)| {
            let node = at(j).and_then(|j| nodes.all.get(j)).with_context(|| format!("skin {skin} names a joint that is not there"))?;
            let bind = binds.get(k).map_or(DMat4::IDENTITY, |m| turn * DMat4::from_cols_array(m) * turn.transpose());
            Ok(node.world * bind)
        })
        .collect()
}

/// The triangles of a primitive's drawing mode, as corners into its vertices; `None`: points or lines.
fn triangles(mode: u64, i: &[u32]) -> Option<Vec<[u32; 3]>> {
    Some(match mode {
        4 => i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
        5 => i.windows(3).enumerate().map(|(k, t)| if k % 2 == 0 { [t[0], t[1], t[2]] } else { [t[1], t[0], t[2]] }).collect(),
        6 => i.windows(2).skip(1).map(|t| [i[0], t[0], t[1]]).collect(),
        _ => return None,
    })
}

fn shape(f: &File, of: &Value, name: &str, bones: Option<&[DMat4]>, axes: Axes, left: &mut Left) -> Result<Option<Shape>> {
    let mut s = Shape {
        v: Vec::new(), tris: Vec::new(), paint: Vec::new(), paints: Vec::new(), normals: Vec::new(), colours: None, uv: Vec::new(),
        morphs: Vec::new(),
    };
    let targets = items(&of["primitives"]).map(|p| items(&p["targets"]).count()).max().unwrap_or(0);
    for k in 0..targets {
        let name = of["extras"]["targetNames"][k].as_str().map_or_else(|| format!("morph{k}"), str::to_owned);
        s.morphs.push((name, of["weights"][k].as_f64().unwrap_or(0.0), Vec::new()));
    }
    let mut lies: HashMap<Vec<u32>, u32> = HashMap::new();
    let (mut colours, mut coloured) = (Vec::new(), false);
    let mut uvs: BTreeMap<usize, Vec<[f32; 2]>> = BTreeMap::new();
    for p in items(&of["primitives"]) {
        let a = &p["attributes"];
        let places = f.rows::<3>(at(&a["POSITION"]).context("a primitive without places")?)?;
        let n = places.len();
        let index: Vec<u32> = match at(&p["indices"]) {
            Some(i) => f.rows::<1>(i)?.into_iter().map(|[i]| i as u32).collect(),
            None => (0..n as u32).collect(),
        };
        ensure!(index.iter().all(|&i| (i as usize) < n), "a triangle of a vertex that is not there");
        let Some(tris) = triangles(p["mode"].as_u64().unwrap_or(4), &index) else {
            left.say(format!("mesh {}: its points and lines", name.repr()));
            continue;
        };
        let rows = |what: &str| at(&a[what]).map(|i| f.rows::<3>(i)).transpose();
        let (mut v, mut nrm) = (places.iter().map(|p| axes.turned(*p)).collect::<Vec<_>>(), rows("NORMAL")?.map(|r| r.into_iter().map(|p| axes.turned(p)).collect::<Vec<_>>()));
        if let (Some(b), Some(j), Some(w)) = (bones, at(&a["JOINTS_0"]), at(&a["WEIGHTS_0"])) {
            for (i, (j, w)) in f.rows::<4>(j)?.into_iter().zip(f.rows::<4>(w)?).enumerate().take(n) {
                let sum: f64 = w.iter().sum();
                let m = j.iter().zip(w).fold(DMat4::ZERO, |m, (j, w)| m + b.get(*j as usize).copied().unwrap_or(DMat4::IDENTITY) * (w / sum.max(1e-12)));
                v[i] = m.transform_point3(v[i]);
                if let Some(x) = nrm.as_mut().and_then(|x| x.get_mut(i)) {
                    *x = linear(&m).inverse().transpose() * *x;
                }
            }
            if !a["JOINTS_1"].is_null() {
                left.say(format!("mesh {}: a vertex's fifth bone and those after it", name.repr()));
            }
        }
        let moves = (0..targets)
            .map(|k| at(&p["targets"][k]["POSITION"]).map_or_else(|| Ok(vec![[0.0; 3]; n]), |i| f.rows::<3>(i)))
            .collect::<Result<Vec<_>>>()?;
        let vertex: Vec<u32> = (0..n)
            .map(|i| {
                // -0 lies on 0
                let bits = |v: DVec3| v.to_array().map(|x| (x as f32 + 0.0).to_bits());
                let key: Vec<u32> = std::iter::once(v[i]).chain(moves.iter().map(|m| DVec3::from(m[i]))).flat_map(bits).collect();
                *lies.entry(key).or_insert_with(|| {
                    s.v.push(v[i]);
                    s.morphs.iter_mut().zip(&moves).for_each(|(s, m)| s.2.push(axes.turned(m[i])));
                    s.v.len() as u32 - 1
                })
            })
            .collect();
        let material = at(&p["material"]);
        let slot = s.paints.iter().position(|m| *m == material).unwrap_or_else(|| {
            s.paints.push(material);
            s.paints.len() - 1
        });
        let from = 3 * s.tris.len();
        let kept: Vec<[u32; 3]> = tris.into_iter().filter(|t| {
            let [a, b, c] = t.map(|i| vertex[i as usize]);
            a != b && b != c && c != a
        }).collect();
        let corners = || kept.iter().flatten().map(|&i| i as usize);
        s.tris.extend(kept.iter().map(|t| t.map(|i| vertex[i as usize])));
        s.paint.resize(s.tris.len(), slot as u16);
        let flat = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|i| v[i as usize]);
            [(b - a).cross(c - a).normalize_or(DVec3::Z); 3]
        };
        match &nrm {
            Some(x) => s.normals.extend(corners().map(|i| x[i].normalize_or(DVec3::Z))),
            None => s.normals.extend(kept.iter().flat_map(flat)),
        }
        match at(&a["COLOR_0"]) {
            Some(i) => {
                let c: Vec<[f64; 4]> = match f.doc["accessors"][i]["type"] == "VEC3" {
                    true => f.rows::<3>(i)?.into_iter().map(|[r, g, b]| [r, g, b, 1.0]).collect(),
                    false => f.rows(i)?,
                };
                colours.extend(corners().map(|i| c[i].map(|x| x as f32)));
                coloured = true;
            }
            None => colours.resize(3 * s.tris.len(), [1.0; 4]),
        }
        for (k, UvOf { set, moved }) in super::material::maps(&f.doc["materials"][material.unwrap_or(usize::MAX)]).into_iter().enumerate() {
            let to = uvs.entry(k).or_default();
            to.resize(from, [0.0; 2]);
            match at(&a[format!("TEXCOORD_{set}")]) {
                Some(i) => {
                    let uv = f.rows::<2>(i)?;
                    to.extend(corners().map(|i| moved.of(uv[i])).map(|[u, v]| [u as f32, (1.0 - v) as f32]));
                }
                None => {
                    left.say(format!("mesh {}: a picture of its material, which reads UV map {set}, and it has none", name.repr()));
                    to.resize(3 * s.tris.len(), [0.0; 2]);
                }
            }
        }
        let known = ["POSITION", "NORMAL", "TANGENT", "COLOR_0", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1"];
        for k in a.as_object().into_iter().flatten().map(|x| x.0).filter(|k| !known.contains(&k.as_str()) && !k.starts_with("TEXCOORD")) {
            left.say(format!("mesh {}: its attribute {k}", name.repr()));
        }
    }
    if s.tris.is_empty() {
        return Ok(None);
    }
    s.uv = uvs.into_values().map(|mut u| {
        u.resize(3 * s.tris.len(), [0.0; 2]);
        u
    }).collect();
    s.colours = coloured.then_some(colours);
    Ok(Some(s))
}

/// The name of a mesh's UV map `k`.
pub fn map_name(k: usize) -> String {
    if k == 0 { "UVMap".into() } else { format!("UVMap.{k:03}") }
}

impl Shape {
    /// The mesh as an object.
    #[expect(clippy::too_many_arguments, reason = "what the whole model shares")]
    pub fn put(
        &self, kit: &mut Kit, name: &str, parent: Obj, names: &mut Names, paints: &mut Paints, axes: Axes, left: &mut Left,
    ) -> Result<Obj> {
        let v: Vec<DVec3> = self.v.iter().map(|p| *p * axes.scale).collect();
        let mesh = Mesh { v, q: Vec::new(), t: self.tris.clone(), qm: Vec::new(), tm: self.paint.clone(), uv: None, creases: Vec::new() };
        let mut stored = with_corner_normals(&mesh, &self.normals);
        // as the file has them, not as 16 bits hold them
        stored.corner_normals = self.normals.iter().map(|n| n.as_vec3()).collect();
        stored.uv = self.uv.first().cloned();
        let coloured = self.colours.is_some();
        let mats = self.paints.iter().map(|m| paints.material(kit, *m, coloured, names, left)).collect::<Result<Vec<_>>>()?;
        let o = kit.stored_object(name, stored, parent, |role| mats[role as usize], [0.0; 3]);
        for (k, uv) in self.uv.iter().enumerate().skip(1) {
            kit.uv_map(o, &map_name(k), uv.clone());
        }
        if let Some(c) = &self.colours {
            kit.attribute(o, COLOURS, Domain::Corner, AttributeData::Color(c.clone()));
        }
        for (morph, w, by) in &self.morphs {
            let p: Vec<DVec3> = mesh.v.iter().zip(by).map(|(p, d)| *p + *d * axes.scale).collect();
            let keys = kit.shape_key(o, morph, &p, w.max(1.0));
            if let Some(b) = kit.sc.edit(keys).blocks.last_mut() {
                (b.value, b.slider_min) = (*w, w.min(0.0));
            }
        }
        Ok(o)
    }
}
