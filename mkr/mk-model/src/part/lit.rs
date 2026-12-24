//! A model's static capture for the bake (`lit.json`, `lit.bin`): the mesh split where its fans meet, as a renderer draws
//! it, the bones and weights of each vertex, the shape keys that move it, and what the bend fit reads of its fans.
//!
//! A PMX's normals and UVs are a vertex's, so a drawn vertex is a fan: no corner needs comparing.

use mkr_rig::scene::Object;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::armature::Rig;
use super::mesh::Rest;
use super::normals::Fans;

/// The arrays of one mesh and its record's `geom` (none: a mesh drawn anew each frame, or nothing to draw).
pub struct Geometry {
    pub blob: std::sync::Arc<Vec<u8>>,
    geom: Value,
    by_frame: bool,
}

/// `lit.bin` as it is laid out: each array at a multiple of 16 bytes.
#[derive(Default)]
struct Layout {
    size: usize,
}

impl Layout {
    fn put(&mut self, bytes: usize) -> usize {
        let at = self.size.next_multiple_of(16);
        self.size = at + bytes;
        at
    }
}

/// Blender's axes to the renderer's: Y up.
fn gl(p: [f32; 3]) -> [f32; 3] {
    [p[0], p[2], -p[1] + 0.0]
}

/// Fills `blob` from `at` with `row(i)` for `i < n`, in parallel.
fn fill<T: bytemuck::Pod + Send>(blob: &mut [u8], at: usize, n: usize, row: impl Fn(usize) -> T + Sync) {
    let bytes = &mut blob[at..at + n * size_of::<T>()];
    const BLOCK: usize = 16384;
    bytes.par_chunks_mut(BLOCK * size_of::<T>()).enumerate().for_each(|(b, out)| {
        for (i, o) in out.chunks_exact_mut(size_of::<T>()).enumerate() {
            o.copy_from_slice(bytemuck::bytes_of(&row(b * BLOCK + i)));
        }
    });
}

pub fn geometry(mesh: &Rest, fans: &Fans, rig: &Rig, second_uv: bool, warped: bool) -> Geometry {
    let nl = mesh.corner_vert.len();
    if warped || nl == 0 {
        return Geometry { blob: Default::default(), geom: Value::Null, by_frame: warped };
    }
    // the drawn vertices: fans by their vertex, then by their first corner (their number)
    let n = fans.len();
    let mut start = vec![0u32; mesh.positions.len() + 1];
    for &v in &fans.vertex {
        start[v as usize + 1] += 1;
    }
    for i in 1..start.len() {
        start[i] += start[i - 1];
    }
    let mut rank = vec![0u32; n];
    let mut fan_of = vec![0u32; n];
    for (f, &v) in fans.vertex.iter().enumerate() {
        let r = start[v as usize];
        start[v as usize] += 1;
        rank[f] = r;
        fan_of[r as usize] = f as u32;
    }
    let src: Vec<u32> = fan_of.iter().map(|&f| fans.vertex[f as usize]).collect();
    let first = |i: usize| fans.corners[fans.offsets[fan_of[i] as usize] as usize] as usize;

    let faces = nl / 3;
    let mut slots: Vec<[usize; 3]> = Vec::new();
    for (t, &m) in mesh.material_index.iter().enumerate() {
        match slots.last_mut() {
            Some(s) if s[0] == m as usize => s[2] += 1,
            _ => slots.push([m as usize, t, 1]),
        }
    }
    let ne = mesh.edges.len();
    let moved = &mesh.shape_keys[1.min(mesh.shape_keys.len())..];
    let mut l = Layout::default();
    let position = l.put(n * 12);
    let normal = l.put(n * 12);
    let generated = l.put(n * 12);
    // the named maps in the order of their names
    let mut maps: Vec<(&str, usize)> = Vec::new();
    for (name, _) in mesh.uv_maps.iter().filter(|m| (second_uv && m.0 == "UV1") || m.0 == "UVMap") {
        maps.push((name, 0));
    }
    maps.sort_unstable();
    for m in &mut maps {
        m.1 = l.put(n * 8);
    }
    let triangles = l.put(nl * 4);
    let src_at = l.put(n * 4);
    let corner = l.put(nl * 4);
    let tri_loops = l.put(nl * 4);
    let fan = l.put(nl * 4);
    let smooth = l.put(ne * 4);
    let next = l.put(nl * 4);
    let prev = l.put(nl * 4);
    let edge = l.put(nl * 4);
    let joints = l.put(n * 8);
    let weights = l.put(n * 16);
    let deltas = (!moved.is_empty()).then(|| l.put(moved.len() * n * 12));
    let mut blob = vec![0u8; l.size];

    let b = &mut blob[..];
    let base = &mesh.shape_keys[0].1;
    fill(b, position, n, |i| gl(base[src[i] as usize]));
    fill(b, normal, n, |i| {
        let v = mesh.corner_normals[first(i)].map(|x| x as f64);
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        gl(v.map(|x| (x / len) as f32))
    });
    let (loc, size) = (mesh.texspace_location, mesh.texspace_size);
    fill(b, generated, n, |i| {
        let p = mesh.positions[src[i] as usize];
        [0, 1, 2].map(|k| {
            let s = if size[k] != 0.0 { size[k] as f64 } else { 1.0 };
            (((p[k] as f64 - loc[k] as f64) / s) * 0.5 + 0.5) as f32
        })
    });
    for (name, at) in &maps {
        if let Some((_, uv)) = mesh.uv_maps.iter().find(|m| m.0 == *name) {
            fill(b, *at, n, |i| uv[first(i)].map(|x| x + 0.0));
        }
    }
    let drawn = |c: usize| rank[fans.of_corner[c] as usize];
    fill(b, triangles, nl, drawn);
    fill(b, src_at, n, |i| src[i]);
    fill(b, corner, nl, drawn);
    fill(b, tri_loops, nl, |c| c as u32);
    fill(b, fan, nl, |c| fans.of_corner[c]);
    fill(b, smooth, ne, |e| fans.smooth_edges[e] as u32);
    fill(b, next, nl, |c| if c % 3 == 2 { c as u32 - 2 } else { c as u32 + 1 });
    fill(b, prev, nl, |c| if c % 3 == 0 { c as u32 + 2 } else { c as u32 - 1 });
    fill(b, edge, nl, |c| mesh.corner_edge[c]);

    // the pose bone each group moves (the groups after the bones' move none)
    let bones: std::collections::HashMap<&str, u16> =
        rig.bones.iter().enumerate().filter(|(_, b)| b.use_deform).map(|(i, b)| (&*b.name, i as u16)).collect();
    let joint: Vec<Option<u16>> = mesh.groups.iter().map(|g| bones.get(&**g).copied()).collect();
    let skin: Vec<([u16; 4], [f32; 4])> = (0..mesh.positions.len())
        .into_par_iter()
        .map(|v| {
            let mut mine = [(0u16, 0.0f32); 4];
            let mut k = 0;
            for e in mesh.deform_offsets[v] as usize..mesh.deform_offsets[v + 1] as usize {
                let w = mesh.deform_weight[e];
                if let Some(j) = joint[mesh.deform_group[e] as usize].filter(|_| w > 0.0 && k < 4) {
                    mine[k] = (j, w);
                    k += 1;
                }
            }
            let sum: f64 = mine[..k].iter().map(|m| m.1 as f64).sum();
            mine[..k].sort_by(|a, b| b.1.total_cmp(&a.1));
            let share = |w: f32| if sum > 1e-4 { (w as f64 / sum) as f32 } else { 0.0 };
            (mine.map(|m| m.0), mine.map(|m| share(m.1)))
        })
        .collect();
    fill(b, joints, n, |i| skin[src[i] as usize].0);
    fill(b, weights, n, |i| skin[src[i] as usize].1);
    if let Some(at) = deltas {
        b[at..].par_chunks_exact_mut(n * 12).zip(moved).for_each(|(out, (_, key))| {
            for (o, &v) in out.chunks_exact_mut(12).zip(&src) {
                let (p, q) = (key[v as usize], base[v as usize]);
                let d = [0, 1, 2].map(|k| (p[k] as f64 - q[k] as f64) as f32);
                o.copy_from_slice(bytemuck::bytes_of(&gl(d)));
            }
        });
    }

    let f32s = |at: usize, comp: usize| json!({"offset": at, "comp": comp, "type": "f32"});
    let mut attributes = Map::new();
    attributes.insert("position".into(), f32s(position, 3));
    attributes.insert("normal".into(), f32s(normal, 3));
    attributes.insert("generated".into(), f32s(generated, 3));
    for (name, at) in &maps {
        let key = if *name == "UVMap" { "uv:".to_string() } else { format!("uv:{name}") };
        attributes.insert(key, f32s(*at, 2));
    }
    attributes.insert("joints".into(), json!({"offset": joints, "comp": 4, "type": "u16"}));
    attributes.insert("weights".into(), f32s(weights, 4));
    let morphs = deltas.map(|at| {
        let names: Vec<&str> = moved.iter().map(|m| &*m.0).collect();
        let index: Vec<usize> = (1..=moved.len()).collect();
        json!({"names": names, "index": index, "deltas": at, "count": moved.len()})
    });
    let geom = json!({
        "vertices": n, "attributes": attributes, "triangles": {"offset": triangles, "count": faces}, "slots": slots,
        "corners": nl, "src": src_at, "corner": corner, "tri_loops": tri_loops, "morphs": morphs,
        "bend_static": {"fans": n, "edges": ne, "fan": fan, "smooth_edge": smooth, "next": next, "prev": prev, "edge": edge},
    });
    Geometry { blob: std::sync::Arc::new(blob), geom, by_frame: false }
}

fn visible() -> Value {
    json!({"camera": true, "shadow": true, "diffuse": true, "glossy": true, "transmission": true, "volume_scatter": true,
           "holdout": false, "shadow_catcher": false})
}

/// The record of a mesh of nothing (the sliders').
pub fn empty_record(name: &str) -> Value {
    json!({"name": name, "kind": "static", "why": null, "materials": [null], "visible": visible(), "aspect": null,
           "object": {"color": [1.0, 1.0, 1.0, 1.0], "pass_index": 0}, "armature": null, "geom": null, "object_reads": []})
}

impl Geometry {
    /// The mesh object's record.
    pub fn record(&self, name: &str, arm: &str, materials: &[String]) -> Value {
        let mut r = empty_record(name);
        r["materials"] = if materials.is_empty() { json!([null]) } else { json!(materials) };
        if self.by_frame {
            r["kind"] = json!("by_frame");
            r["why"] = json!("modifiers: uv_warp");
            if let Some(r) = r.as_object_mut() {
                r.remove("object_reads");
            }
        } else {
            r["kind"] = json!("skinned");
            r["armature"] = json!(arm);
            r["geom"] = self.geom.clone();
        }
        r
    }
}

/// An object's record: its slots, whether it casts a shadow, and its box (`bounds` fills it for the part's folder).
pub fn object_record(o: &Object) -> Value {
    let slots: Vec<Option<&str>> = o.material_slots.iter().map(|s| s.material.as_deref()).collect();
    json!({"type": o.kind, "materials": slots, "shadow": true, "bound_box": vec![[0.0; 3]; 8]})
}
