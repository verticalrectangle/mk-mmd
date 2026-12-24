//! A lit mesh's static arrays: from its part's capture, or drawn here from the mesh a stage made or changed. Which of its
//! arrays the bake keeps is known after the walk; they go straight from where they are into lit.bin.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, anyhow, bail};
use glam::Vec3;
use mk_geo::finish::{Captured, Column, Domain, Stored};
use mk_mat::reads::Reads;
use mk_scene::part::Lit;
use mk_scene::{Attribute, AttributeData, Domain as On, MeshData};
use mkr_rig::bakerows::CornerColumn;
use mkr_rig::bend::{Done, csr};
use mkr_rig::scene::ShapeKeys;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

/// lit.bin being laid out: arrays in the order they are put, each on 16 bytes.
#[derive(Default)]
pub struct Layout<'a> {
    pub size: usize,
    pieces: Vec<(usize, Piece<'a>)>,
}

enum Piece<'a> {
    Held(&'a [u8]),
    Made(Vec<u8>),
}

impl<'a> Layout<'a> {
    fn at(&mut self, len: usize) -> usize {
        let at = self.size.next_multiple_of(16);
        self.size = at + len;
        at
    }
    pub fn held(&mut self, b: &'a [u8]) -> usize {
        let at = self.at(b.len());
        self.pieces.push((at, Piece::Held(b)));
        at
    }
    /// Arrays that follow one another as one.
    fn joined(&mut self, parts: impl Iterator<Item = &'a [u8]>) -> usize {
        let at = self.at(0);
        for b in parts {
            self.pieces.push((self.size, Piece::Held(b)));
            self.size += b.len();
        }
        at
    }
    fn made<T: bytemuck::Pod>(&mut self, v: Vec<T>) -> usize {
        let b = bytemuck::cast_slice(&v).to_vec();
        let at = self.at(b.len());
        self.pieces.push((at, Piece::Made(b)));
        at
    }

    /// The bytes, zeros between the arrays, in whole words.
    pub fn write(self) -> Vec<u32> {
        let mut out = vec![0u32; self.size.div_ceil(4)];
        mkr_rig::bakerows::huge(&mut out);
        // each array's own stretch of the buffer, the large ones in runs
        const RUN: usize = 1 << 20;
        let mut jobs: Vec<(&mut [u8], &[u8])> = Vec::with_capacity(self.pieces.len());
        let mut rest: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        let mut done = 0;
        for (at, p) in &self.pieces {
            let b: &[u8] = match p {
                Piece::Held(b) => b,
                Piece::Made(v) => v,
            };
            let (_, after) = std::mem::take(&mut rest).split_at_mut(at - done);
            let (mine, after) = after.split_at_mut(b.len());
            jobs.extend(mine.chunks_mut(RUN).zip(b.chunks(RUN)));
            (rest, done) = (after, at + b.len());
        }
        jobs.into_par_iter().for_each(|(to, from)| to.copy_from_slice(from));
        out
    }
}

/// The static part of one lit mesh.
pub enum Surface<'a> {
    /// As its part captured it; `added`: point attributes a stage gave it since, its geometry unchanged.
    Captured { lit: &'a Lit, rec: &'a Value, added: Vec<(String, usize, Vec<f32>)> },
    Drawn(Box<Drawn>),
}

/// A mesh drawn from its own data.
pub struct Drawn {
    geo: Captured,
    /// The sources of its columns, and each key's among them.
    keys: Vec<(String, usize)>,
    comps: Vec<usize>,
    /// Of one an armature moves: its mesh's vertices' bones, or why they do not pack.
    pub skin: Option<std::result::Result<Skin, String>>,
    pub morphs: Vec<Morph>,
    pub object_reads: Vec<String>,
}

impl Drawn {
    /// What is drawn (y up) and each key its materials read: its numbers a vertex, its values.
    pub fn drawn(&self) -> (&Captured, Vec<(&str, usize, &[f32])>) {
        (&self.geo, self.keys.iter().map(|(k, i)| (k.as_str(), self.comps[*i], self.geo.columns[*i].as_slice())).collect())
    }
}

/// The bones that move a mesh's vertices and their shares, `width` of each a vertex.
pub struct Skin {
    width: usize,
    joints: Vec<u16>,
    weights: Vec<f32>,
}

/// A shape key that moves a surface.
pub struct Morph {
    /// Its block.
    pub index: usize,
    pub name: String,
    deltas: Vec<[f32; 3]>,
}

fn attribute<'m>(m: &'m MeshData, name: &str) -> Option<&'m Attribute> {
    m.attributes.iter().find(|a| a.name == name)
}

fn floats(a: &AttributeData) -> (usize, Vec<f32>) {
    match a {
        AttributeData::Float(v) => (1, v.clone()),
        AttributeData::Int(v) => (1, v.iter().map(|&x| x as f32).collect()),
        AttributeData::Bool(v) => (1, v.iter().map(|&x| x as f32).collect()),
        AttributeData::Pair(v) => (2, v.as_flattened().to_vec()),
        AttributeData::Vector(v) => (3, v.as_flattened().to_vec()),
        AttributeData::Color(v) => (4, v.as_flattened().to_vec()),
    }
}

/// An attribute's values per corner; `None` for one a material cannot read.
fn per_corner(m: &MeshData, a: &Attribute) -> Option<Column> {
    let (comp, v) = floats(&a.data);
    let row = |i: usize| &v[i * comp..(i + 1) * comp];
    let data = match a.domain {
        On::Corner => v,
        On::Point => m.corner_verts.iter().flat_map(|&c| row(c as usize)).copied().collect(),
        On::Face => m.face_offsets.windows(2).enumerate().flat_map(|(f, w)| (w[0]..w[1]).flat_map(move |_| row(f))).copied().collect(),
        On::Edge => return None,
    };
    Some(Column { comp, data })
}

/// What of `reads` a mesh has: by source name, and each key's source.
fn columns(name: &str, m: &MeshData, reads: &Reads) -> Result<(BTreeMap<String, Column>, Vec<(String, String)>)> {
    let first_uv = m.uv.first().map(|u| u.0.as_str());
    let first_colour = m.attributes.iter().find(|a| matches!(a.data, AttributeData::Color(_))).map(|a| a.name.as_str());
    let (mut data, mut alias) = (BTreeMap::new(), Vec::new());
    for key in &reads.keys {
        let Some((kind, asked)) = key.split_once(':') else { continue };
        let source = match kind {
            "uv" => Some(asked).filter(|n| !n.is_empty()).or(first_uv).filter(|n| m.uv.iter().any(|u| u.0 == *n)),
            "color" => Some(asked).filter(|n| !n.is_empty()).or(first_colour),
            "attr" => Some(asked).filter(|n| !n.is_empty() && !n.starts_with('.')),
            "tangent" if m.uv.iter().any(|u| asked.is_empty() || u.0 == asked) => {
                bail!("'{name}': a material reads the tangents of a mesh a stage made: not made yet")
            }
            _ => None,
        };
        let Some(source) = source else { continue };
        if !data.contains_key(source) {
            let col = match m.uv.iter().find(|u| u.0 == source) {
                Some(u) => Some(Column { comp: 2, data: u.1.as_flattened().to_vec() }),
                None => attribute(m, source).and_then(|a| per_corner(m, a)),
            };
            let Some(col) = col else { continue };
            data.insert(source.to_owned(), col);
        }
        alias.push((key.clone(), source.to_owned()));
    }
    Ok((data, alias))
}

/// What of `reads` a mesh has, a corner's numbers after another's: for one whose frames a point cache plays.
pub fn corner_columns(name: &str, m: &MeshData, reads: &Reads) -> Result<Vec<CornerColumn>> {
    let (data, alias) = columns(name, m, reads)?;
    let one = |(key, source): (String, String)| CornerColumn { key, comp: data[&source].comp, values: data[&source].data.clone() };
    Ok(alias.into_iter().map(one).collect())
}

/// Most bones that move one vertex.
const MAX_BONES: usize = 8;

/// Each vertex' bones (places among the armature's `bones`: name, whether it deforms) and their shares, the heaviest
/// first, 4 or 8 of each a vertex; all 0 for a vertex the armature leaves alone. `Err`: why it cannot be packed.
fn skin(m: &MeshData, bones: &[(&str, bool)]) -> std::result::Result<Skin, String> {
    let place: HashMap<&str, u16> = bones.iter().enumerate().filter(|(_, b)| b.1).map(|(i, b)| (b.0, i as u16)).collect();
    let bone: Vec<Option<u16>> = m.vertex_groups.iter().map(|g| place.get(g.as_str()).copied()).collect();
    let of = |v: usize| (m.deform_offsets[v] as usize..m.deform_offsets[v + 1] as usize)
        .filter_map(|e| Some((bone[m.deform_groups[e] as usize]?, m.deform_weights[e]))).filter(|(_, w)| *w > 0.0);
    let n = m.positions.len();
    if m.deform_offsets.len() != n + 1 {
        return Err("its vertices have no weights".into());
    }
    let counts: Vec<usize> = (0..n).into_par_iter().map(|v| of(v).count()).collect();
    let over = counts.iter().filter(|c| **c > MAX_BONES).count();
    if over > 0 {
        return Err(format!("{over} vertices weighted to more than {MAX_BONES} bones"));
    }
    let width = if counts.iter().all(|c| *c <= 4) { 4 } else { 8 };
    let (mut joints, mut weights) = (vec![0u16; n * width], vec![0f32; n * width]);
    joints.par_chunks_exact_mut(width).zip(weights.par_chunks_exact_mut(width)).enumerate().for_each(|(v, (j, w))| {
        let mut mine: Vec<(u16, f32)> = of(v).collect();
        let sum: f64 = mine.iter().map(|x| f64::from(x.1)).sum();
        mine.sort_by(|a, b| b.1.total_cmp(&a.1));
        for ((j, w), x) in j.iter_mut().zip(w).zip(&mine) {
            // under that the armature leaves the vertex where it is
            (*j, *w) = (x.0, if sum > 1e-4 { (f64::from(x.1) / sum) as f32 } else { 0.0 });
        }
    });
    Ok(Skin { width, joints, weights })
}

/// Draws a mesh; `None` when it has no face. `mesh`: the same in the evaluator's form; `bones`: of the armature that moves
/// it.
pub fn draw(name: &str, m: &MeshData, mesh: &mkr_rig::meshcache::Mesh, reads: &Reads, slots: usize, keys: Option<&ShapeKeys>, bones: Option<&[(&str, bool)]>) -> Result<Option<Drawn>> {
    if m.faces() == 0 {
        return Ok(None);
    }
    let (data, alias) = columns(name, m, reads)?;
    let (names, mut cols): (Vec<String>, Vec<Column>) = data.into_iter().unzip();
    let kept = cols.len();
    if keys.is_some() || bones.is_some() {
        // it bends: two fans are never in one drawn vertex
        let fans = mkr_rig::bend::mesh_fans(mesh);
        cols.push(Column { comp: 1, data: fans.fan.iter().map(|&f| f as f32).collect() });
    }
    let v3 = |p: &[f32; 3]| Vec3::from_array(*p);
    let stored = Stored {
        positions: m.positions.iter().map(v3).collect(),
        corner_verts: m.corner_verts.clone(),
        face_offsets: m.face_offsets.clone(),
        triangles: m.triangles.clone(),
        triangle_faces: m.triangle_faces.clone(),
        material_index: m.material_index.iter().map(|&i| i.max(0) as u16).collect(),
        domain: Domain::Corner,
        corner_normals: m.corner_normals.iter().map(v3).collect(),
        ..Stored::default()
    };
    let mut geo = stored.capture(&cols, slots);
    geo.columns.truncate(kept);
    let mut morphs = Vec::new();
    if let Some(keys) = keys {
        let first = keys.blocks.first().ok_or_else(|| anyhow!("'{name}': shape keys without a block"))?;
        let at = |n: &str| m.shape_key(n).ok_or_else(|| anyhow!("'{name}': no positions of shape key '{n}'"));
        // drawn at rest as the reference key has it
        let base = at(&first.name)?;
        geo.positions = geo.src.iter().map(|&v| gl(base[v as usize].map(f64::from))).collect();
        for (index, b) in keys.blocks.iter().enumerate().skip(1) {
            let rel = b.relative_key.as_deref().unwrap_or(&first.name);
            if b.mute || rel == b.name {
                continue;
            }
            let (p, q) = (at(&b.name)?, at(rel)?);
            let w = (!b.vertex_group.is_empty()).then(|| m.weights(&b.vertex_group).unwrap_or_default());
            let deltas = geo.src.iter().map(|&v| {
                let v = v as usize;
                let w = w.as_ref().map_or(1.0, |w| w.get(v).copied().unwrap_or(0.0) as f64);
                gl(std::array::from_fn(|i| (p[v][i] as f64 - q[v][i] as f64) * w))
            }).collect();
            morphs.push(Morph { index, name: b.name.clone(), deltas });
        }
    }
    let comps = cols[..kept].iter().map(|c| c.comp).collect();
    let keys = alias.into_iter().map(|(k, s)| (k, names.iter().position(|n| *n == s).expect("a source just made"))).collect();
    let skin = bones.map(|b| skin(m, b));
    Ok(Some(Drawn { geo, keys, comps, skin, morphs, object_reads: reads.object.iter().cloned().collect() }))
}

/// Blender's axes to glTF's, a zero never negative (numpy's product sums from +0).
fn gl([x, y, z]: [f64; 3]) -> [f32; 3] {
    [(x + 0.0) as f32, (z + 0.0) as f32, (0.0 - y) as f32]
}

fn uint(v: &Value, k: &str) -> Result<usize> {
    v[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("a part's capture has no number '{k}'"))
}
fn width(spec: &Value) -> Result<usize> {
    Ok(uint(spec, "comp")? * match spec["type"].as_str() {
        Some("u8") => 1,
        Some("u16") => 2,
        _ => 4,
    })
}

/// The point attributes of `m` that the materials read and a capture lacks, its geometry the capture's (every captured
/// vertex is one of the mesh's points, every point is captured); `None` where the stage changed more.
pub fn added(lit: &Lit, rec: &Value, m: &MeshData, reads: &Reads) -> Option<Vec<(String, usize, Vec<f32>)>> {
    if !m.shape_keys.is_empty() || !reads.object.is_empty() {
        return None;
    }
    let geom = &rec["geom"];
    let held = &geom["attributes"];
    let mut new: Vec<(&str, usize, Vec<f32>)> = Vec::new();
    for key in reads.keys.iter().filter(|k| k.starts_with("attr:") && held.get(k.as_str()).is_none()) {
        let Some(a) = attribute(m, &key[5..]) else { continue }; // one the mesh lacks: a capture has none either
        if a.domain != On::Point {
            return None;
        }
        let (comp, v) = floats(&a.data);
        new.push((key, comp, v));
    }
    let n = uint(geom, "vertices").ok()?;
    let at = uint(&held["position"], "offset").ok()?;
    let captured: Vec<[u32; 3]> = lit.blob.get(at..at + 12 * n)?.chunks_exact(12).map(bytemuck::pod_read_unaligned).collect();
    let mut points: HashMap<[u32; 3], usize> = HashMap::with_capacity(m.positions.len());
    for (i, p) in m.positions.iter().enumerate() {
        let first = *points.entry(gl(p.map(f64::from)).map(f32::to_bits)).or_insert(i);
        // points at one place, told apart by nothing: one value
        if new.iter().any(|(_, c, v)| v[first * c..(first + 1) * c] != v[i * c..(i + 1) * c]) {
            return None;
        }
    }
    let idx: Vec<usize> = captured.iter().map(|p| points.get(p).copied()).collect::<Option<_>>()?;
    let mut used = idx.clone();
    used.sort_unstable();
    used.dedup();
    if used.len() != points.len() {
        return None;
    }
    Some(new.into_iter().map(|(k, c, v)| (k.to_owned(), c, idx.iter().flat_map(|&i| &v[i * c..(i + 1) * c]).copied().collect())).collect())
}

impl<'a> Surface<'a> {
    pub fn vertices(&self) -> Result<usize> {
        match self {
            Surface::Captured { rec, .. } => uint(&rec["geom"], "vertices"),
            Surface::Drawn(d) => Ok(d.geo.src.len()),
        }
    }

    /// The triangles' runs by material slot.
    pub fn slots(&self) -> Value {
        match self {
            Surface::Captured { rec, .. } => rec["geom"]["slots"].clone(),
            Surface::Drawn(d) => json!(d.geo.slots),
        }
    }

    /// The object attributes its materials read.
    pub fn object_reads(&self) -> Vec<String> {
        match self {
            Surface::Captured { rec, .. } => rec["object_reads"].as_array().into_iter().flatten().filter_map(|k| Some(k.as_str()?.into())).collect(),
            Surface::Drawn(d) => d.object_reads.clone(),
        }
    }

    /// The shape keys that can move it: block, name.
    pub fn morphs(&self) -> Vec<(usize, String)> {
        match self {
            Surface::Captured { rec, .. } => {
                let m = &rec["geom"]["morphs"];
                let names = m["names"].as_array().into_iter().flatten().filter_map(Value::as_str);
                let index = m["index"].as_array().into_iter().flatten().filter_map(Value::as_u64);
                index.zip(names).map(|(i, n)| (i as usize, n.into())).collect()
            }
            Surface::Drawn(d) => d.morphs.iter().map(|m| (m.index, m.name.clone())).collect(),
        }
    }

    /// Puts its arrays into lit.bin and their places into its record: attributes, skin, triangles, the deltas of the
    /// morphs that move (`live`: their blocks), the tables its normals bend by.
    pub fn put(&'a self, out: &mut Layout<'a>, rec: &mut Map<String, Value>, live: Option<&[usize]>, bend: Option<&Done>, mesh: Option<&mkr_rig::meshcache::Mesh>) -> Result<()> {
        let live = |i: usize| live.is_none_or(|l| l.contains(&i));
        let mut attrs = Map::new();
        let (tris, count, deltas) = match self {
            Surface::Captured { lit, rec, added } => {
                let g = &rec["geom"];
                let n = uint(g, "vertices")?;
                let slice = |at: usize, len: usize| lit.blob.get(at..at + len).ok_or_else(|| anyhow!("a part's capture ends before its arrays"));
                const SKIN: [&str; 4] = ["joints", "weights", "joints2", "weights2"];
                let held = g["attributes"].as_object().context("a part's capture without attributes")?;
                // an array two keys name goes in once
                let mut order: Vec<(usize, &String)> = held.iter().filter(|(k, _)| !SKIN.contains(&k.as_str()))
                    .map(|(k, s)| Ok((uint(s, "offset")?, k))).collect::<Result<_>>()?;
                order.sort_by_key(|x| x.0);
                let mut at: HashMap<usize, usize> = HashMap::new();
                for (o, k) in order {
                    if !at.contains_key(&o) {
                        at.insert(o, out.held(slice(o, n * width(&held[k])?)?));
                    }
                }
                let moved = |s: &Value, to: usize| {
                    let mut s = s.clone();
                    s["offset"] = to.into();
                    s
                };
                for (k, s) in held.iter().filter(|(k, _)| !SKIN.contains(&k.as_str())) {
                    attrs.insert(k.clone(), moved(s, at[&uint(s, "offset")?]));
                }
                let count = uint(&g["triangles"], "count")?;
                let tris = out.held(slice(uint(&g["triangles"], "offset")?, count * 12)?);
                for (k, comp, v) in added {
                    attrs.insert(k.clone(), json!({"offset": out.held(bytemuck::cast_slice(v)), "comp": comp, "type": "f32"}));
                }
                for k in SKIN {
                    if let Some(s) = held.get(k) {
                        attrs.insert(k.into(), moved(s, out.held(slice(uint(s, "offset")?, n * width(s)?)?)));
                    }
                }
                let moving: Vec<usize> = self.morphs().iter().enumerate().filter(|(_, m)| live(m.0)).map(|(j, _)| j).collect();
                let deltas = match moving.is_empty() {
                    true => None,
                    false => {
                        let from = uint(&g["morphs"], "deltas")?;
                        let rows = moving.iter().map(|j| slice(from + j * 12 * n, 12 * n)).collect::<Result<Vec<_>>>()?;
                        Some(out.joined(rows.into_iter()))
                    }
                };
                (tris, count, deltas)
            }
            Surface::Drawn(d) => {
                let g = &d.geo;
                let spec = |at: usize, comp: usize| json!({"offset": at, "comp": comp, "type": "f32"});
                attrs.insert("position".into(), spec(out.held(bytemuck::cast_slice(&g.positions)), 3));
                attrs.insert("normal".into(), spec(out.held(bytemuck::cast_slice(&g.normals)), 3));
                attrs.insert("generated".into(), spec(out.held(bytemuck::cast_slice(&g.generated)), 3));
                let at: Vec<usize> = g.columns.iter().map(|c| out.held(bytemuck::cast_slice(c))).collect();
                attrs.extend(d.keys.iter().map(|(k, i)| (k.clone(), spec(at[*i], d.comps[*i]))));
                if let Some(Ok(s)) = &d.skin {
                    for (from, joints, weights) in [(0, "joints", "weights"), (4, "joints2", "weights2")].into_iter().take(s.width / 4) {
                        let four = |v: &u32| *v as usize * s.width + from..*v as usize * s.width + from + 4;
                        let j: Vec<u16> = g.src.iter().flat_map(|v| &s.joints[four(v)]).copied().collect();
                        let w: Vec<f32> = g.src.iter().flat_map(|v| &s.weights[four(v)]).copied().collect();
                        attrs.insert(joints.into(), json!({"offset": out.made(j), "comp": 4, "type": "u16"}));
                        attrs.insert(weights.into(), spec(out.made(w), 4));
                    }
                }
                let tris = out.held(bytemuck::cast_slice(&g.triangles));
                let moving: Vec<&Morph> = d.morphs.iter().filter(|m| live(m.index)).collect();
                let deltas = (!moving.is_empty()).then(|| out.joined(moving.iter().map(|m| bytemuck::cast_slice(&m.deltas))));
                (tris, g.triangles.len(), deltas)
            }
        };
        if let Some(at) = deltas {
            rec["morphs"]["deltas"] = at.into();
        }
        if let (Some(f), Some(mesh)) = (bend, mesh) {
            let b = self.bend(f, mesh, out, &mut attrs)?;
            rec.insert("bend".into(), b);
        }
        rec.insert("attributes".into(), attrs.into());
        rec.insert("triangles".into(), json!({"offset": tris, "count": count}));
        Ok(())
    }

    /// The fit of a bending mesh in its own indexing, on the drawn vertices.
    fn bend(&self, f: &Done, m: &mkr_rig::meshcache::Mesh, out: &mut Layout<'a>, attrs: &mut Map<String, Value>) -> Result<Value> {
        let u32s = |lit: &Lit, at: usize, n: usize| -> Result<Vec<u32>> {
            let b = lit.blob.get(at..at + 4 * n).ok_or_else(|| anyhow!("a part's capture ends before its arrays"))?;
            Ok(b.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect())
        };
        let (src, corner, tri_loops) = match self {
            Surface::Captured { lit, rec, .. } => {
                let g = &rec["geom"];
                let loops = u32s(lit, uint(g, "tri_loops")?, 3 * uint(&g["triangles"], "count")?)?;
                (u32s(lit, uint(g, "src")?, uint(g, "vertices")?)?, u32s(lit, uint(g, "corner")?, uint(g, "corners")?)?,
                 loops.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect::<Vec<_>>())
            }
            Surface::Drawn(d) => (d.geo.src.clone(), d.geo.corner.clone(), d.geo.tri_loops.clone()),
        };
        let cv = &m.corner_verts;
        let faces = mkr_rig::bend::corner_faces(&m.face_offsets);
        let (nf, nfan) = (m.face_count(), f.fit.vertex.len());
        let mut any = vec![0u32; m.positions.len()];
        src.iter().enumerate().for_each(|(i, &v)| any[v as usize] = i as u32);
        let (mut fan, mut ab) = (vec![0u32; src.len()], vec![[0f32; 2]; src.len()]);
        for (c, &d) in corner.iter().enumerate() {
            fan[d as usize] = f.fan[c];
            ab[d as usize] = [f.fit.alpha[c] as f32, f.fit.beta[c] as f32];
        }
        let (corner_at, corners) = csr(&f.fan, nfan);
        let corners: Vec<u32> = corners.iter().flat_map(|&c| {
            let (a, b) = (m.face_offsets[faces[c as usize] as usize], m.face_offsets[faces[c as usize] as usize + 1]);
            let next = if c + 1 == b { a } else { c + 1 };
            let prev = if c == a { b - 1 } else { c - 1 };
            [faces[c as usize], any[cv[prev as usize] as usize], any[cv[next as usize] as usize]]
        }).collect();
        let edges: Vec<u32> = f.fit.edge_far.iter().map(|&v| any[v as usize]).collect();
        let (face_at, tris) = csr(&tri_loops.iter().map(|t| faces[t[0] as usize]).collect::<Vec<_>>(), nf);
        let on_drawn = |v: &[u32]| -> Vec<u32> { v.iter().map(|&v| any[v as usize]).collect() };

        attrs.insert("fan".into(), json!({"offset": out.made(fan), "comp": 1, "type": "u32"}));
        attrs.insert("bend".into(), json!({"offset": out.made(ab), "comp": 2, "type": "f32"}));
        let mut b = json!({
            "fans": nfan, "center": out.made(on_drawn(&f.fit.vertex)), "ref": out.made(on_drawn(&f.fit.reference)),
            "other": out.made(on_drawn(&f.fit.other)),
        });
        for (k, offsets, items) in [("corners", corner_at, corners), ("edges", f.fit.edge_offsets.clone(), edges), ("faces", face_at, tris)] {
            let (count, size) = (offsets.len() - 1, items.len());
            b[k] = json!({"count": count, "offsets": out.made(offsets), "items": out.made(items), "size": size});
        }
        Ok(b)
    }
}
