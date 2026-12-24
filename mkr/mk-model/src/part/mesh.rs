//! The one mesh a PMX becomes: its vertices, edges and triangles, sharp edges, vertex groups, UV maps and shape keys, in
//! the order and to the bits Blender holds them after the import (found from recorded parts):
//!
//! - a vertex stays when a face names it, in the file's order; its place is `(x, z, y) · 0.08` in 32-bit floats;
//! - a triangle is the file's backwards; one with a vertex twice is dropped, and one whose vertices an earlier triangle
//!   of its own material has;
//! - an edge is numbered when a face first has it (from the face's last corner), in eight lists by its lower vertex
//!   modulo 8 for a mesh of more than a thousand faces (Blender's lists are one per thread, eight on our machines);
//! - an edge is sharp when both its ends touch an edge whose two faces fold back on each other (more than 179°);
//! - each vertex holds `mmd_edge_scale`, `mmd_vertex_order` (its number over how many), then its bones as the
//!   file has them, weights of one bone added and kept within 0 and 1.

use rayon::prelude::*;

use super::normals::{self, Fans};
use crate::pmx::{Kind, Model, Offsets};

/// Metres a PMX unit.
pub const SCALE: f32 = 0.08;
/// More faces than this and the edges are in [`LISTS`] lists.
const ONE_LIST: usize = 1000;
const LISTS: usize = 8;
/// The dot product of two faces' normals under which their edge is a fold (the cosine of 179 degrees).
const FOLD: f64 = -0.999_847_695_156_391_2;

/// PMX space to Blender's.
pub fn place(p: [f32; 3]) -> [f32; 3] {
    [p[0] * SCALE, p[2] * SCALE, p[1] * SCALE]
}

/// A direction of PMX space in Blender's.
pub fn turn(p: [f32; 3]) -> [f32; 3] {
    [p[0], p[2], p[1]]
}

/// A mesh's data: what a mesh dump holds (docs/native_build.md, "Meshes"), a mesh of triangles only.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rest {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub edges: Vec<[u32; 2]>,
    /// Three corners a triangle.
    pub corner_vert: Vec<u32>,
    pub corner_edge: Vec<u32>,
    pub corner_normals: Vec<[f32; 3]>,
    /// Shapes of the mesh with their corner normals, from which a reader finds the stored normals (`mesh_dump.probes`).
    pub probes: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)>,
    pub groups: Vec<String>,
    /// Vertex v's weights are `deform_offsets[v] .. deform_offsets[v + 1]`.
    pub deform_offsets: Vec<u32>,
    pub deform_group: Vec<u32>,
    pub deform_weight: Vec<f32>,
    /// Block names and positions, the reference first.
    pub shape_keys: Vec<(String, Vec<[f32; 3]>)>,
    pub sharp_edges: Vec<bool>,
    pub material_index: Vec<i32>,
    /// The material of each slot.
    pub material_names: Vec<String>,
    /// UV maps by name, a point a corner.
    pub uv_maps: Vec<(String, Vec<[f32; 2]>)>,
    pub texspace_location: [f32; 3],
    pub texspace_size: [f32; 3],
}

impl Rest {
    /// The scene's record of it.
    pub fn into_scene(self) -> mk_scene::MeshData {
        let n = self.corner_vert.len() as u32;
        mk_scene::MeshData {
            positions: self.positions,
            edges: self.edges,
            corner_verts: self.corner_vert,
            corner_edges: self.corner_edge,
            face_offsets: (0..=n).step_by(3).collect(),
            triangles: (0..n).step_by(3).map(|c| [c, c + 1, c + 2]).collect(),
            triangle_faces: (0..n / 3).collect(),
            material_index: self.material_index,
            corner_normals: self.corner_normals,
            custom_normals: true,
            vertex_groups: self.groups,
            deform_offsets: self.deform_offsets,
            deform_groups: self.deform_group,
            deform_weights: self.deform_weight,
            shape_keys: self.shape_keys,
            uv: self.uv_maps,
            attributes: vec![mk_scene::Attribute {
                name: "sharp_edge".into(),
                domain: mk_scene::Domain::Edge,
                data: mk_scene::AttributeData::Bool(self.sharp_edges.into_iter().map(u8::from).collect()),
            }],
            materials: self.material_names.into_iter().map(Some).collect(),
        }
    }
}

/// The mesh with what the rest of the part needs of the way it was made.
pub struct Built {
    pub mesh: Rest,
    pub fans: Fans,
    /// Materials with a face where an earlier material has one: drawn blended over it.
    pub over: Vec<bool>,
}

/// The names of the model's vertex morphs' shape keys (every morph's unique name is given), and the weights the UV
/// morphs need, by vertex of the file: `(group name, [(vertex, weight)])`.
pub struct Extra<'a> {
    pub morph_names: &'a [String],
    pub uv_groups: Vec<(String, Vec<(u32, f32)>)>,
}

pub fn build(model: &Model, name: &str, bone_names: &[String], extra: Extra, probes: bool) -> Built {
    let v = &model.vertices;
    let mut new = vec![u32::MAX; v.len()];
    for &i in &model.faces {
        new[i as usize] = 0;
    }
    let mut kept = Vec::with_capacity(v.len());
    for (i, n) in new.iter_mut().enumerate() {
        if *n == 0 {
            *n = kept.len() as u32;
            kept.push(i as u32);
        }
    }
    let nv = kept.len();
    let positions: Vec<[f32; 3]> = kept.par_iter().map(|&i| place(v.pos[i as usize])).collect();
    let mut custom: Vec<[f32; 3]> = kept.par_iter().map(|&i| turn(v.normal[i as usize])).collect();
    let (corner_vert, material_index) = triangles(model, &new, nv);
    let over = overlapped(model, &positions, &corner_vert, &material_index);
    let (edges, corner_edge) = edges(&corner_vert, nv);
    let users = users(&corner_edge, edges.len());
    let faces = normals::face_normals(&positions, &corner_vert);
    normals::fill(&mut custom, &positions, &corner_vert, &faces);
    let sharp_edges = sharp(&edges, &users, &positions, &corner_vert, nv);
    let fans = Fans::new(nv, &corner_vert, &users, &sharp_edges);

    let ((stored, corner_normals), (shape_keys, uv_maps)) = rayon::join(
        || {
            let spaces = fans.spaces(&positions, &corner_vert, &faces);
            let stored = fans.store(&spaces, &custom);
            let rest = fans.corner_normals(&spaces, &stored);
            (stored, rest)
        },
        || rayon::join(|| shape_keys(model, &new, &kept, &positions, extra.morph_names), || uv_maps(model, &kept, &corner_vert)),
    );
    let ((groups, deform_offsets, deform_group, deform_weight), probes) = rayon::join(
        || weights(model, bone_names, &new, &kept, &extra.uv_groups),
        || if probes { normals::probes(&fans, &positions, &edges, &corner_vert, &stored) } else { Vec::new() },
    );
    let (texspace_location, texspace_size) = texspace(&positions);
    let mesh = Rest {
        name: name.to_string(),
        positions,
        edges,
        corner_vert,
        corner_edge,
        corner_normals,
        probes,
        groups,
        deform_offsets,
        deform_group,
        deform_weight,
        shape_keys,
        sharp_edges,
        material_index,
        material_names: Vec::new(),
        uv_maps,
        texspace_location,
        texspace_size,
    };
    Built { mesh, fans, over }
}

/// The triangles that stay: their corners' vertices and their materials.
fn triangles(model: &Model, new: &[u32], nv: usize) -> (Vec<u32>, Vec<i32>) {
    let mut cv = Vec::with_capacity(model.faces.len());
    let mut mi = Vec::with_capacity(model.faces.len() / 3);
    // The triangles by their lowest vertex, a linked list a vertex: (middle, highest, next). A material starts anew.
    let mut head = vec![(u32::MAX, u32::MAX); nv];
    let mut seen: Vec<(u32, u32, u32)> = Vec::with_capacity(model.faces.len() / 3);
    let mut at = 0;
    for (m, material) in model.materials.iter().enumerate() {
        for t in model.faces[at..at + material.index_count].chunks_exact(3) {
            let f = [new[t[2] as usize], new[t[1] as usize], new[t[0] as usize]];
            let mut s = f;
            s.sort_unstable();
            if s[0] == s[1] || s[1] == s[2] {
                continue;
            }
            let h = &mut head[s[0] as usize];
            if h.0 != m as u32 {
                *h = (m as u32, u32::MAX);
            }
            let mut k = h.1;
            while k != u32::MAX && (seen[k as usize].0, seen[k as usize].1) != (s[1], s[2]) {
                k = seen[k as usize].2;
            }
            if k != u32::MAX {
                continue;
            }
            seen.push((s[1], s[2], h.1));
            h.1 = seen.len() as u32 - 1;
            cv.extend_from_slice(&f);
            mi.push(m as i32);
        }
        at += material.index_count;
    }
    (cv, mi)
}

/// Which materials have a triangle at the place of one of an earlier material (to a millionth of a metre).
fn overlapped(model: &Model, p: &[[f32; 3]], cv: &[u32], mi: &[i32]) -> Vec<bool> {
    let place = |i: u32| p[i as usize].map(|x| (x as f64 * 1e6).round() as i64);
    let mut keys: Vec<(u64, u32)> = cv
        .par_chunks_exact(3)
        .enumerate()
        .map(|(f, t)| {
            // a sum: the same for the corners in any order
            let h = t.iter().map(|&i| mix(place(i))).fold(0u64, u64::wrapping_add);
            (h, f as u32)
        })
        .collect();
    keys.par_sort_unstable();
    let mut over = vec![false; model.materials.len()];
    let sorted = |f: u32| {
        let f = f as usize * 3;
        let mut t = [place(cv[f]), place(cv[f + 1]), place(cv[f + 2])];
        t.sort_unstable();
        t
    };
    for group in keys.chunk_by(|a, b| a.0 == b.0).filter(|g| g.len() > 1) {
        for (i, &(_, f)) in group.iter().enumerate() {
            let m = mi[f as usize];
            if group[..i].iter().any(|&(_, e)| mi[e as usize] != m && sorted(e) == sorted(f)) {
                over[m as usize] = true;
            }
        }
    }
    over
}

fn mix(p: [i64; 3]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for x in p {
        h = (h ^ x as u64).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 32;
    }
    h
}

/// The edges and each corner's (to the next corner).
fn edges(cv: &[u32], nv: usize) -> (Vec<[u32; 2]>, Vec<u32>) {
    let lists = if cv.len() / 3 > ONE_LIST { LISTS } else { 1 };
    struct List {
        /// Per lower vertex of the list, its first entry.
        head: Vec<u32>,
        /// (the higher vertex, the next entry of the same lower one); an entry's number is its edge's in the list.
        entries: Vec<(u32, u32)>,
        edges: Vec<[u32; 2]>,
    }
    let made: Vec<List> = (0..lists as u32)
        .into_par_iter()
        .map(|which| {
            let n = lists as u32;
            let mut l = List {
                head: vec![u32::MAX; nv / lists + 1],
                entries: Vec::with_capacity(cv.len() / (2 * lists) + 64),
                edges: Vec::with_capacity(cv.len() / (2 * lists) + 64),
            };
            for t in cv.chunks_exact(3) {
                for (a, b) in [(t[2], t[0]), (t[0], t[1]), (t[1], t[2])] {
                    let (lo, hi) = (a.min(b), a.max(b));
                    if lo % n != which {
                        continue;
                    }
                    let h = &mut l.head[(lo / n) as usize];
                    let mut k = *h;
                    while k != u32::MAX && l.entries[k as usize].0 != hi {
                        k = l.entries[k as usize].1;
                    }
                    if k == u32::MAX {
                        l.entries.push((hi, *h));
                        *h = l.entries.len() as u32 - 1;
                        l.edges.push([lo, hi]);
                    }
                }
            }
            l
        })
        .collect();
    let mut base = Vec::with_capacity(lists);
    let mut n = 0;
    for l in &made {
        base.push(n);
        n += l.edges.len() as u32;
    }
    let mut ce = vec![0; cv.len()];
    ce.par_chunks_exact_mut(3).zip(cv.par_chunks_exact(3)).for_each(|(e, t)| {
        for (i, e) in e.iter_mut().enumerate() {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let (lo, hi) = (a.min(b), a.max(b));
            let which = lo as usize % lists;
            let l = &made[which];
            let mut k = l.head[lo as usize / lists];
            while l.entries[k as usize].0 != hi {
                k = l.entries[k as usize].1;
            }
            *e = base[which] + k;
        }
    });
    let edges = made.into_iter().map(|l| l.edges).collect::<Vec<_>>().concat();
    (edges, ce)
}

/// The corners on an edge: how many, and the first two.
#[derive(Clone, Copy)]
pub struct Users {
    pub count: u32,
    pub first: u32,
    pub second: u32,
}

fn users(ce: &[u32], ne: usize) -> Vec<Users> {
    let mut users = vec![Users { count: 0, first: u32::MAX, second: u32::MAX }; ne];
    for (c, &e) in ce.iter().enumerate() {
        let u = &mut users[e as usize];
        match u.count {
            0 => u.first = c as u32,
            1 => u.second = c as u32,
            _ => {}
        }
        u.count += 1;
    }
    users
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3).map(|k| a[k] as f64 * b[k] as f64).sum()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn sharp(edges: &[[u32; 2]], users: &[Users], p: &[[f32; 3]], cv: &[u32], nv: usize) -> Vec<bool> {
    // not `face_normals`: of a tiny triangle far from the origin Newell's sum keeps less
    let normal = |c: u32| {
        let f = c as usize / 3 * 3;
        let [a, b, c] = [0, 1, 2].map(|k| p[cv[f + k] as usize]);
        normals::unit32(cross([0, 1, 2].map(|k| a[k] - b[k]), [0, 1, 2].map(|k| b[k] - c[k])))
    };
    let folds: Vec<u32> = users
        .par_iter()
        .enumerate()
        .filter(|(_, u)| u.count == 2 && dot(normal(u.first), normal(u.second)) < FOLD)
        .map(|(e, _)| e as u32)
        .collect();
    if folds.is_empty() {
        return vec![false; edges.len()];
    }
    let mut at = vec![false; nv];
    for e in folds {
        for v in edges[e as usize] {
            at[v as usize] = true;
        }
    }
    edges.par_iter().map(|e| at[e[0] as usize] && at[e[1] as usize]).collect()
}

fn shape_keys(model: &Model, new: &[u32], kept: &[u32], rest: &[[f32; 3]], names: &[String]) -> Vec<(String, Vec<[f32; 3]>)> {
    let mut todo: Vec<(String, Option<&[(u32, [f32; 3])]>, usize)> = vec![("Basis".into(), None, 0)];
    if !model.vertices.sdef.is_empty() {
        todo.extend(["mmd_sdef_c", "mmd_sdef_r0", "mmd_sdef_r1"].iter().enumerate().map(|(i, n)| (n.to_string(), None, i + 1)));
    }
    for (m, name) in model.morphs.iter().zip(names) {
        if let Offsets::Vertex(o) = &m.offsets {
            todo.push((name.clone(), Some(o), 0));
        }
    }
    debug_assert_eq!(kept.len(), rest.len());
    todo.into_par_iter()
        .map(|(name, offsets, sdef)| {
            let mut p = rest.to_vec();
            for (v, d) in offsets.unwrap_or_default() {
                let i = new[*v as usize];
                if i != u32::MAX {
                    let d = place(*d);
                    let q = &mut p[i as usize];
                    *q = [q[0] + d[0], q[1] + d[1], q[2] + d[2]];
                }
            }
            if sdef > 0 {
                for (v, c) in &model.vertices.sdef {
                    let i = new[*v as usize];
                    if i == u32::MAX {
                        continue;
                    }
                    // R0 belongs to the bone that comes first in the armature
                    let b = model.vertices.bones[*v as usize];
                    let which = match sdef {
                        1 => 0,
                        k if b[0] > b[1] => 3 - (k - 1),
                        k => k - 1,
                    };
                    p[i as usize] = place(c[which]);
                }
            }
            (name, p)
        })
        .collect()
}

fn uv_maps(model: &Model, kept: &[u32], cv: &[u32]) -> Vec<(String, Vec<[f32; 2]>)> {
    let n = model.add_uv_count;
    // (name, additional channel, its second half)
    let mut maps = vec![("UVMap".to_string(), None)];
    maps.extend((0..n).map(|i| (format!("UV{}", i + 1), Some((i, 0)))));
    maps.extend((0..n).map(|i| (format!("_UV{}", i + 1), Some((i, 2)))));
    maps.into_par_iter()
        .map(|(name, from)| {
            let at = |c: &u32| {
                let v = kept[*c as usize] as usize;
                let [x, y] = match from {
                    None => model.vertices.uv[v],
                    Some((i, half)) => {
                        let q = model.vertices.add_uv[v * n + i];
                        [q[half], q[half + 1]]
                    }
                };
                [x, 1.0 - y]
            };
            (name, cv.par_iter().map(at).collect())
        })
        .collect()
}

type Weights = (Vec<String>, Vec<u32>, Vec<u32>, Vec<f32>);

fn weights(model: &Model, bones: &[String], new: &[u32], kept: &[u32], uv: &[(String, Vec<(u32, f32)>)]) -> Weights {
    let nb = bones.len();
    let mut groups = bones.to_vec();
    groups.push("mmd_edge_scale".into());
    groups.push("mmd_vertex_order".into());
    groups.extend(uv.iter().map(|(n, _)| n.clone()));
    let v = &model.vertices;
    let mut more: Vec<Vec<(u32, f32)>> = Vec::new();
    if !uv.is_empty() {
        more = vec![Vec::new(); kept.len()];
        for (g, (_, rows)) in uv.iter().enumerate() {
            for &(at, w) in rows {
                let i = new[at as usize];
                if i != u32::MAX {
                    more[i as usize].push(((nb + 2 + g) as u32, w));
                }
            }
        }
    }
    let count = kept.len() as f64;
    let row = |i: usize, push: &mut dyn FnMut(u32, f32)| {
        let at = kept[i] as usize;
        push(nb as u32, v.edge_scale[at].clamp(0.0, 1.0));
        push(nb as u32 + 1, (i as f64 / count) as f32);
        let k = v.kind[at];
        let mut mine = [(u32::MAX, 0.0f32); 4];
        let mut n = 0;
        for j in 0..k.bones() {
            // SDEF's two bones stand in the armature's order
            let j = if k == Kind::Sdef && v.bones[at][0] > v.bones[at][1] { 1 - j } else { j };
            let (mut b, w) = (v.bones[at][j], v.weights[at][j]);
            if b < 0 {
                if k == Kind::Bdef1 {
                    continue;
                }
                b = nb as i32 - 1; // the last bone, as a list read from its end
            }
            let b = b as u32;
            match mine[..n].iter_mut().find(|m| m.0 == b) {
                Some(m) => m.1 = (m.1 + w).clamp(0.0, 1.0),
                None => {
                    mine[n] = (b, w.clamp(0.0, 1.0));
                    n += 1;
                }
            }
        }
        for (b, w) in &mine[..n] {
            push(*b, *w);
        }
        if let Some(m) = more.get(i) {
            for &(g, w) in m {
                push(g, w);
            }
        }
    };
    const BLOCK: usize = 8192;
    let blocks: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> = (0..kept.len().div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| {
            let range = b * BLOCK..((b + 1) * BLOCK).min(kept.len());
            let mut o = (Vec::with_capacity(BLOCK), Vec::with_capacity(BLOCK * 4), Vec::with_capacity(BLOCK * 4));
            for i in range {
                row(i, &mut |g, w| {
                    o.1.push(g);
                    o.2.push(w);
                });
                o.0.push(o.1.len() as u32);
            }
            o
        })
        .collect();
    let total: usize = blocks.iter().map(|b| b.1.len()).sum();
    let mut offsets = Vec::with_capacity(kept.len() + 1);
    let (mut group, mut weight) = (Vec::with_capacity(total), Vec::with_capacity(total));
    offsets.push(0);
    for (o, g, w) in blocks {
        let base = group.len() as u32;
        offsets.extend(o.iter().map(|x| x + base));
        group.extend_from_slice(&g);
        weight.extend_from_slice(&w);
    }
    (groups, offsets, group, weight)
}

/// The centre and half size of the points' box (an empty mesh: Blender's unit space).
fn texspace(p: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    if p.is_empty() {
        return ([0.0; 3], [1.0; 3]);
    }
    let (lo, hi) = bounds(p);
    let mid = |k: usize| (lo[k] + hi[k]) / 2.0;
    // a flat mesh has a space of its own that way
    let half = |k: usize| if hi[k] > lo[k] { (hi[k] - lo[k]) / 2.0 } else { 1.0 };
    ([mid(0), mid(1), mid(2)], [half(0), half(1), half(2)])
}

pub fn bounds(p: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    p.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), q| {
        ([0, 1, 2].map(|k| lo[k].min(q[k])), [0, 1, 2].map(|k| hi[k].max(q[k])))
    })
}
