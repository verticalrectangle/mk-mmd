//! The parts of a character put together into one PMX model (`model/assemble.py`; vertices within 1e-5, everything that is
//! an index, a count or an order exact).
//!
//! Bones come parents first, materials in the order they are declared (the order they are drawn in), one PMX vertex for
//! every different (vertex, UV, normal) of a mesh, Catmull-Clark where a mesh asks for it, polygons cut into triangles, at
//! most four bones a vertex, and the vertex morphs, display frames, rigid bodies and joints. Model space (metres, Z up,
//! facing -Y) becomes PMX space as (x, y, z) -> (x, z, y) / scale; a turn is taken through its matrix to the Euler YXZ a
//! PMX keeps, negated and swapped. Triangles are written clockwise.

use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DVec2, DVec3, Vec3Swizzles};
use mk_geo::geo::{Faces, rot_x, rot_y, rot_z};
use mk_geo::subdiv::{SubdivOpts, subdivide};
use mk_model::pmx;
use mk_model_core::layers::Layers;
use mk_model_core::part::{Bone, Mesh, Mode, Morph, Panel, Part, Shape, SphereMode};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// The folder a PMX's textures are in, beside the file.
pub const TEX_DIR: &str = "tex";
const ROOT: &str = "全ての親";

/// How much there is of everything.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Stats {
    pub vertices: usize,
    pub triangles: usize,
    pub bones: usize,
    pub materials: usize,
    pub morphs: usize,
    pub bodies: usize,
    pub joints: usize,
    pub textures: usize,
    pub dynamic_bodies: usize,
    pub meshes: usize,
}

/// A character as one model.
#[derive(Clone, Debug)]
pub struct Assembled {
    pub pmx: pmx::Model,
    /// The texture files it names, in [`TEX_DIR`].
    pub textures: Vec<String>,
    pub stats: Stats,
    pub warnings: Vec<String>,
    /// What the parts know that a PMX cannot hold.
    pub layers: Layers,
}

/// What the model is called, and how big it is made.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub name: &'a str,
    /// Empty: `name`.
    pub name_en: &'a str,
    pub comment: &'a str,
    /// Metres a PMX unit.
    pub scale: f64,
    /// Whether the meshes that ask for it are subdivided.
    pub subdivide: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options { name: "model", name_en: "", comment: "", scale: 0.08, subdivide: true }
    }
}

// ------------------------------------------------------------------------------------------------ axes
pub(crate) fn swap(v: DVec3) -> DVec3 {
    v.xzy()
}

fn out3(v: DVec3) -> [f32; 3] {
    v.as_vec3().to_array()
}

/// The rotation of a turn about x, then y, then z.
pub fn matrix_xyz(e: DVec3) -> DMat3 {
    rot_z(e.z) * rot_y(e.y) * rot_x(e.x)
}

/// (ex, ey, ez) with R = Rz(ez) Rx(ex) Ry(ey): the turn about y comes first.
pub fn euler_yxz(r: &DMat3) -> DVec3 {
    let at = |row: usize, col: usize| r.col(col)[row];
    let s = at(2, 1);
    let ex = s.clamp(-1.0, 1.0).asin();
    if s.abs() < 1.0 - 1e-9 {
        DVec3::new(ex, (-at(2, 0)).atan2(at(2, 2)), (-at(0, 1)).atan2(at(1, 1)))
    } else {
        // y and z turn about the same axis here: all of it goes to y
        DVec3::new(ex, at(0, 2).atan2(at(0, 0)), 0.0)
    }
}

/// The rotation a PMX keeps for a turn about x, then y, then z in model space.
pub fn pmx_euler(e: DVec3) -> DVec3 {
    let e = euler_yxz(&matrix_xyz(e));
    -swap(e)
}

// ------------------------------------------------------------------------------------------------ bones
/// The bones with parents, and the bones they take a share of, before the ones that hang on them; else as they came.
pub fn order_bones<'a>(bones: &[&'a Bone]) -> Result<Vec<&'a Bone>> {
    #[derive(Clone, Copy, PartialEq)]
    enum State {
        New,
        Open,
        Done,
    }
    struct Walk<'a, 'b> {
        bones: &'b [&'a Bone],
        by: HashMap<&'a str, usize>,
        state: Vec<State>,
        out: Vec<&'a Bone>,
    }
    impl Walk<'_, '_> {
        fn emit(&mut self, i: usize) -> Result<()> {
            let b = self.bones[i];
            let slot = self.by[b.name.as_str()];
            match self.state[slot] {
                State::Done => return Ok(()),
                State::Open => bail!("bone dependency cycle through '{}'", b.name),
                State::New => self.state[slot] = State::Open,
            }
            for d in [Some(b.parent.as_str()), b.grant.as_ref().map(|g| g.parent.as_str())].into_iter().flatten() {
                if let Some(&d) = self.by.get(d) {
                    self.emit(d)?;
                }
            }
            self.state[slot] = State::Done;
            self.out.push(b);
            Ok(())
        }
    }
    let by = bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mut w = Walk { bones, by, state: vec![State::New; bones.len()], out: Vec::with_capacity(bones.len()) };
    for i in 0..bones.len() {
        w.emit(i)?;
    }
    Ok(w.out)
}

type Index<'a> = HashMap<&'a str, usize>;

fn find(index: &Index, name: &str, what: impl FnOnce() -> String) -> Result<i32> {
    index.get(name).map(|&i| i as i32).ok_or_else(|| anyhow!("{}: no '{name}' in the model", what()))
}

/// A bone as a PMX keeps it.
fn convert_bone(b: &Bone, index: &Index, inv: f64) -> Result<pmx::Bone> {
    let bone = |n: &str| find(index, n, || format!("bone '{}'", b.name));
    let unit = |v: DVec3| if v == DVec3::ZERO { v } else { v / v.length() };
    let rad = |v: [f64; 3]| v.map(|x| x.to_radians() as f32);
    Ok(pmx::Bone {
        name: b.name.clone(),
        name_en: b.name_en.clone(),
        pos: out3(swap(b.head) * inv),
        parent: if b.parent.is_empty() { -1 } else { bone(&b.parent)? },
        layer: b.layer,
        tail: if !b.tail_bone.is_empty() {
            pmx::Tail::Bone(bone(&b.tail_bone)?)
        } else {
            b.tail.map_or(pmx::Tail::Bone(-1), |t| pmx::Tail::Offset(out3(swap(t - b.head) * inv)))
        },
        rotatable: b.rotatable,
        movable: b.movable,
        visible: b.visible,
        controllable: b.visible || b.movable,
        grant: match &b.grant {
            None => None,
            Some(g) => {
                Some(pmx::Grant { rotate: g.rotate, shift: g.translate, parent: bone(&g.parent)?, ratio: g.ratio as f32 })
            }
        },
        fixed_axis: b.fixed_axis.map(|a| out3(swap(unit(a)))),
        local_axes: b.local.map(|[x, z]| (out3(swap(x)), out3(swap(z)))),
        after_physics: b.after_physics,
        ext_parent: None,
        ik: match &b.ik {
            None => None,
            Some(ik) => Some(pmx::Ik {
                target: bone(&ik.target)?,
                loops: ik.iterations as i32,
                angle: ik.angle.to_radians() as f32,
                links: ik
                    .chain
                    .iter()
                    .map(|l| Ok(pmx::IkLink { bone: bone(&l.bone)?, limit: l.limit.map(|[lo, hi]| (rad(lo), rad(hi))) }))
                    .collect::<Result<_>>()?,
            }),
        },
    })
}

/// The bones that carry skin, as segments: what a vertex without weights is given to.
struct Segments {
    bones: Vec<u32>,
    ends: Vec<(DVec3, DVec3)>,
}

impl Segments {
    fn new(bones: &[&Bone], index: &Index) -> Segments {
        let (mut out, mut ends) = (Vec::new(), Vec::new());
        for (i, b) in bones.iter().enumerate().filter(|(_, b)| b.deform) {
            let to = index.get(b.tail_bone.as_str()).filter(|_| !b.tail_bone.is_empty());
            out.push(i as u32);
            ends.push((b.head, to.map(|&t| bones[t].head).or(b.tail).unwrap_or(b.head)));
        }
        Segments { bones: out, ends }
    }

    fn nearest(&self, p: DVec3) -> Option<u32> {
        let far = |&(a, b): &(DVec3, DVec3)| {
            let (ab, ap) = (b - a, p - a);
            let t = (ap.dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
            (ap - t * ab).length()
        };
        let mut best = (f64::INFINITY, None);
        for (s, &b) in self.ends.iter().zip(&self.bones) {
            let d = far(s);
            if d < best.0 {
                best = (d, Some(b));
            }
        }
        best.1
    }
}

// ------------------------------------------------------------------------------------------------ polygons
/// The triangles of a simple polygon, as places in it; hollow corners are allowed.
fn ear_clip(poly: &[DVec3]) -> Vec<[usize; 3]> {
    let k = poly.len();
    let fan = |idx: &[usize]| (1..idx.len() - 1).map(|i| [idx[0], idx[i], idx[i + 1]]).collect::<Vec<_>>();
    let mut idx: Vec<usize> = (0..k).collect();
    let n: DVec3 = (0..k).map(|i| poly[i].cross(poly[(i + 1) % k])).sum();
    if k == 3 || n.length() < 1e-14 {
        return fan(&idx);
    }
    // seen along the axis it faces most
    let a = n.abs();
    let axis = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
    let flat: Vec<DVec2> = poly.iter().map(|p| [p.yz(), p.xz(), p.xy()][axis]).collect();
    let sign = if (n[axis] > 0.0) != (axis == 1) { 1.0 } else { -1.0 };
    let side = |o: usize, a: usize, b: usize| sign * (flat[a] - flat[o]).perp_dot(flat[b] - flat[o]);
    let mut out = Vec::with_capacity(k - 2);
    while idx.len() > 3 {
        let n = idx.len();
        let ear = (0..n).find(|&j| {
            let (a, b, c) = (idx[(j + n - 1) % n], idx[j], idx[(j + 1) % n]);
            side(a, b, c) > 1e-14
                && !idx.iter().any(|&q| {
                    q != a && q != b && q != c && side(a, b, q) >= -1e-14 && side(b, c, q) >= -1e-14 && side(c, a, q) >= -1e-14
                })
        });
        let Some(j) = ear else { break };
        out.push([idx[(j + n - 1) % n], idx[j], idx[(j + 1) % n]]);
        idx.remove(j);
    }
    out.extend(fan(&idx));
    out
}

/// The corners of every triangle (places in `faces.flat`) and the face it is of: the triangles first, then the quads' first
/// halves (cut along the shorter diagonal), their second halves, then the larger polygons.
pub fn triangulate(verts: &[DVec3], faces: &Faces) -> (Vec<[u32; 3]>, Vec<u32>) {
    let n = faces.flat.len() - 2 * faces.len().min(faces.flat.len() / 2);
    let (mut tris, mut of) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let sized = |k: usize| (0..faces.len()).map(|f| (f as u32, faces.span(f))).filter(move |(_, s)| s.len() == k);
    for (f, s) in sized(3) {
        let s = s.start as u32;
        tris.push([s, s + 1, s + 2]);
        of.push(f);
    }
    for half in 0..2 {
        for (f, s) in sized(4) {
            let p = |i: usize| verts[faces.flat[s.start + i] as usize];
            let across = (p(0) - p(2)).length() <= (p(1) - p(3)).length();
            let t = [[[1, 2, 3], [1, 3, 0]], [[0, 1, 2], [0, 2, 3]]][across as usize][half];
            tris.push(t.map(|i| (s.start + i) as u32));
            of.push(f);
        }
    }
    for f in 0..faces.len() {
        let s = faces.span(f);
        if s.len() > 4 {
            let poly: Vec<DVec3> = faces[f].iter().map(|&v| verts[v as usize]).collect();
            for t in ear_clip(&poly) {
                tris.push(t.map(|i| (s.start + i) as u32));
                of.push(f as u32);
            }
        }
    }
    (tris, of)
}

/// A unit normal per face corner. `custom` gives each vertex its own; else faces are averaged by their angle at the vertex,
/// apart on either side of the `sharp` edges; not `smooth`: every face flat.
pub fn corner_normals(verts: &[DVec3], faces: &Faces, smooth: bool, sharp: &[[u32; 2]], custom: Option<&[DVec3]>) -> Vec<DVec3> {
    let flat = &faces.flat;
    if let Some(n) = custom {
        let n: Vec<DVec3> = n.iter().map(|n| if n.length() > 1e-12 { *n / n.length() } else { *n }).collect();
        return flat.iter().map(|&v| n[v as usize]).collect();
    }
    let face: Vec<DVec3> = faces
        .iter()
        .map(|f| {
            let p = |i: usize| verts[f[i % f.len()] as usize];
            let n = (0..f.len()).fold(DVec3::ZERO, |n, i| n + p(i).cross(p(i + 1)));
            if n.length() > 1e-14 { n / n.length() } else { n }
        })
        .collect();
    let (mut own, mut face_of) = (Vec::with_capacity(flat.len()), Vec::with_capacity(flat.len()));
    for (i, f) in faces.iter().enumerate() {
        let k = f.len();
        for c in 0..k {
            let p = |i: usize| verts[f[i % k] as usize];
            let (a, b) = (p(c + 1) - p(c), p(c + k - 1) - p(c));
            own.push(face[i] * a.cross(b).length().atan2(a.dot(b)));
            face_of.push(i as u32);
        }
    }
    if !smooth {
        return face_of.iter().map(|&f| face[f as usize]).collect();
    }
    let mut sum = vec![DVec3::ZERO; verts.len()];
    for (&v, n) in flat.iter().zip(&own) {
        sum[v as usize] += *n;
    }
    let mut out: Vec<DVec3> = flat.iter().map(|&v| sum[v as usize]).collect();
    if !sharp.is_empty() {
        split(faces, sharp, &own, &mut out);
    }
    for (n, &f) in out.iter_mut().zip(&face_of) {
        let l = n.length();
        *n = if l > 1e-12 { *n / l } else { face[f as usize] };
    }
    out
}

/// Gives the corners at the ends of `sharp` edges the sum over their own side alone: corners belong together when they
/// share an edge that is not sharp.
fn split(faces: &Faces, sharp: &[[u32; 2]], own: &[DVec3], out: &mut [DVec3]) {
    let edge = |a: u32, b: u32| [a.min(b), a.max(b)];
    let sharp: HashSet<[u32; 2]> = sharp.iter().map(|&[a, b]| edge(a, b)).collect();
    let touched: HashSet<u32> = sharp.iter().flatten().copied().collect();
    // the corners of each touched vertex, with the vertices beside them
    let mut at: HashMap<u32, Vec<(usize, [u32; 2])>> = HashMap::with_capacity(touched.len());
    for i in 0..faces.len() {
        let (s, f) = (faces.span(i).start, &faces[i]);
        for (k, &v) in f.iter().enumerate().filter(|(_, v)| touched.contains(v)) {
            at.entry(v).or_default().push((s + k, [f[(k + 1) % f.len()], f[(k + f.len() - 1) % f.len()]]));
        }
    }
    let mut side = Vec::new();
    for (v, corners) in &at {
        side.clear();
        side.extend(0..corners.len());
        for (i, (_, beside)) in corners.iter().enumerate() {
            for &b in beside.iter().filter(|&&b| !sharp.contains(&edge(*v, b))) {
                for (j, (_, other)) in corners[..i].iter().enumerate() {
                    if other.contains(&b) && side[i] != side[j] {
                        let (from, to) = (side[i].max(side[j]), side[i].min(side[j]));
                        side.iter_mut().filter(|s| **s == from).for_each(|s| *s = to);
                    }
                }
            }
        }
        for (i, (c, _)) in corners.iter().enumerate() {
            let one = corners.iter().zip(&side).filter(|(_, s)| **s == side[i]);
            out[*c] = one.fold(DVec3::ZERO, |n, ((c, _), _)| n + own[*c]);
        }
    }
}

/// The four largest of the weights (`of` gives vertex and column), heaviest first, those under 1e-5 dropped, the rest
/// summing to one.
fn top4(columns: usize, of: impl Fn(usize) -> f64) -> ([usize; 4], [f64; 4]) {
    let (mut at, mut w) = ([0; 4], [0.0; 4]);
    for c in 0..columns {
        let v = of(c);
        if v < 1e-5 {
            continue;
        }
        if let Some(slot) = (0..4).find(|&s| v > w[s]) {
            at.copy_within(slot..3, slot + 1);
            w.copy_within(slot..3, slot + 1);
            (at[slot], w[slot]) = (c, v);
        }
    }
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        w.iter_mut().for_each(|w| *w /= sum);
    }
    (at, w)
}

// ------------------------------------------------------------------------------------------------ a mesh
/// A mesh as PMX vertices (still in model space) and triangles of them.
#[derive(Default)]
struct Flat {
    pos: Vec<DVec3>,
    normal: Vec<DVec3>,
    uv: Vec<DVec2>,
    bones: Vec<[u32; 4]>,
    weights: Vec<[f64; 4]>,
    tris: Vec<[u32; 3]>,
    /// The material of each triangle.
    mat: Vec<u32>,
    /// Each morph's vertices and how far they move.
    morphs: Vec<(String, Vec<(u32, DVec3)>)>,
    warnings: Vec<String>,
}

fn flatten(at: &str, mesh: &Mesh, subdivided: bool, bones: &Index, mats: &Index, segments: &Segments) -> Result<Flat> {
    let mut out = Flat::default();
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        out.warnings.push(format!("{at}: empty, skipped"));
        return Ok(out);
    }
    let corners = mesh.faces.flat.len();
    if let Some(uv) = &mesh.uv {
        ensure!(uv.len() == corners, "{at}: uv has ({}, 2), expected ({corners}, 2)", uv.len());
    }
    let mut fine = None;
    let (mut weights, mut morphs, mut normals, mut sharp) = (Vec::new(), Vec::new(), None, Vec::new());
    if subdivided && mesh.subsurf > 0 {
        let mut creases: HashMap<[u32; 2], f64> = HashMap::new();
        creases.extend(mesh.crease.iter().copied()); // a pair given twice counts as its last one
        let creases: Vec<_> = creases.into_iter().collect();
        let o = SubdivOpts { creases: &creases, uv: mesh.uv.as_deref(), keep_corners: false, ..Default::default() };
        let s = subdivide(&mesh.verts, &mesh.faces, mesh.subsurf as usize, o).with_context(|| at.to_owned())?;
        weights = mesh.weights.par_iter().map(|(_, w)| s.apply(w, true)).collect::<Result<_>>()?;
        morphs = mesh.morphs.par_iter().map(|(_, d)| s.apply(d, false)).collect::<Result<_>>()?;
        normals = mesh.normals.as_ref().map(|n| s.apply(n, true)).transpose()?;
        sharp = s.map_edges(&mesh.sharp).with_context(|| at.to_owned())?;
        fine = Some(s);
    }
    let (verts, faces, uv) = match &fine {
        Some(s) => (&s.verts[..], &s.faces, s.uv.as_deref()),
        None => (&mesh.verts[..], &mesh.faces, mesh.uv.as_deref()),
    };
    let normals = if fine.is_some() { normals.as_deref() } else { mesh.normals.as_deref() };
    let sharp = if fine.is_some() { &sharp } else { &mesh.sharp };
    let weight = |c: usize| if fine.is_some() { &weights[c] } else { &mesh.weights[c].1 };
    let moved = |m: usize| if fine.is_some() { &morphs[m] } else { &mesh.morphs[m].1 };
    let mat_of = |f: usize| {
        let f = fine.as_ref().map_or(f, |s| s.face_parent[f] as usize);
        mesh.face_mat.as_ref().map_or(0, |m| m[f] as usize)
    };
    let cn = corner_normals(verts, faces, mesh.smooth, sharp, normals);

    // one vertex for every different (vertex, uv, normal), in that order
    let cell = |v: f64, k: f64| (v * k).round_ties_even() as i64;
    let key = |c: usize| {
        let uv = uv.map_or(DVec2::ZERO, |uv| uv[c]);
        let n = if normals.is_some() { DVec3::ZERO } else { cn[c] };
        ([cell(uv.x, 1e5), cell(uv.y, 1e5)], [cell(n.x, 1e4), cell(n.y, 1e4), cell(n.z, 1e4)])
    };
    let mut start = vec![0u32; verts.len() + 1];
    faces.flat.iter().for_each(|&v| start[v as usize + 1] += 1);
    (0..verts.len()).for_each(|v| start[v + 1] += start[v]);
    let mut slots = vec![(Default::default(), 0u32); faces.flat.len()];
    let mut fill = start.clone();
    for (c, &v) in faces.flat.iter().enumerate() {
        slots[fill[v as usize] as usize] = (key(c), c as u32);
        fill[v as usize] += 1;
    }
    let mut new = vec![0u32; faces.flat.len()];
    let mut source: Vec<u32> = Vec::with_capacity(verts.len());
    for v in 0..verts.len() {
        let mine = &mut slots[start[v] as usize..start[v + 1] as usize];
        mine.sort_unstable();
        for (i, (k, c)) in mine.iter().enumerate() {
            if i == 0 || mine[i - 1].0 != *k {
                source.push(v as u32);
                out.normal.push(cn[*c as usize]);
                out.uv.push(uv.map_or(DVec2::ZERO, |uv| uv[*c as usize]));
            }
            new[*c as usize] = source.len() as u32 - 1;
        }
    }
    out.pos = source.iter().map(|&v| verts[v as usize]).collect();

    let names: Vec<u32> = mesh
        .weights
        .iter()
        .map(|(n, _)| Ok(find(bones, n, || format!("{at}: weights"))? as u32))
        .collect::<Result<_>>()?;
    let mut lost = 0;
    for (&v, p) in source.iter().zip(&out.pos) {
        let (c, mut w) = top4(names.len(), |c| weight(c)[v as usize]);
        let mut b: [u32; 4] = std::array::from_fn(|i| if w[i] > 0.0 { names[c[i]] } else { 0 });
        if w[0] <= 0.0 {
            b[0] = segments.nearest(*p).unwrap_or(0);
            w[0] = 1.0;
            lost += 1;
        }
        out.bones.push(b);
        out.weights.push(w);
    }
    if lost > 0 {
        let n = source.len();
        out.warnings.push(format!("{at}: {lost} of {n} vertices had no weights; attached to the nearest bone"));
    }

    let (tris, of) = triangulate(verts, faces);
    out.tris = tris.iter().map(|t| t.map(|c| new[c as usize])).collect();
    let flat = |t: &&[u32; 3]| {
        let p = t.map(|v| out.pos[v as usize]);
        (p[1] - p[0]).cross(p[2] - p[0]).length() < 1e-12
    };
    let flat = out.tris.iter().filter(flat).count();
    if flat > 0 {
        out.warnings.push(format!("{at}: {flat} degenerate (zero-area) triangles"));
    }
    let given: Vec<u32> =
        mesh.mats.iter().map(|m| Ok(find(mats, m, || format!("{at}: materials"))? as u32)).collect::<Result<_>>()?;
    let given = if given.is_empty() { vec![0] } else { given };
    out.mat = of.iter().map(|&f| given[mat_of(f as usize).min(given.len() - 1)]).collect();

    for (m, (name, _)) in mesh.morphs.iter().enumerate() {
        let d = moved(m);
        let moves = source.iter().enumerate().filter(|(_, v)| d[**v as usize].abs().max_element() > 1e-7);
        out.morphs.push((name.clone(), moves.map(|(i, &v)| (i as u32, d[v as usize])).collect()));
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ the assembler
fn panel_rank(p: Panel) -> u8 {
    match p {
        Panel::Eye => 0,
        Panel::Brow => 1,
        Panel::Mouth => 2,
        Panel::Other => 3,
    }
}

/// The parts as one model.
pub fn assemble(parts: &[Part], o: &Options) -> Result<Assembled> {
    let inv = 1.0 / o.scale;
    let all: Vec<&Bone> = parts.iter().flat_map(|p| &p.bones).collect();
    let bones = order_bones(&all)?;
    let index: Index = bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
    let mats: Vec<_> = parts.iter().flat_map(|p| &p.materials).collect();
    let mat_index: Index = mats.iter().enumerate().map(|(i, m)| (m.name.as_str(), i)).collect();
    let mut warnings = Vec::new();

    let segments = Segments::new(&bones, &index);
    let meshes: Vec<(String, &Mesh)> =
        parts.iter().flat_map(|p| p.meshes.iter().map(move |m| (format!("{}/{}", p.name, m.name), m))).collect();
    let flats: Vec<Flat> = meshes
        .par_iter()
        .map(|(at, m)| flatten(at, m, o.subdivide, &index, &mat_index, &segments))
        .collect::<Result<_>>()?;
    ensure!(!mats.is_empty() || flats.iter().all(|f| f.tris.is_empty()), "meshes have faces but no part declared a material");

    let n: usize = flats.iter().map(|f| f.pos.len()).sum();
    let mut v = pmx::Vertices {
        pos: Vec::with_capacity(n),
        normal: Vec::with_capacity(n),
        uv: Vec::with_capacity(n),
        kind: Vec::with_capacity(n),
        bones: Vec::with_capacity(n),
        weights: Vec::with_capacity(n),
        edge_scale: vec![1.0; n],
        ..Default::default()
    };
    // triangles by material, else in the order they came
    let mut counts = vec![0usize; mats.len()];
    flats.iter().flat_map(|f| &f.mat).for_each(|&m| counts[m as usize] += 1);
    let mut next: Vec<usize> = counts.iter().scan(0, |at, c| Some(std::mem::replace(at, *at + c))).collect();
    let mut faces = vec![0u32; 3 * counts.iter().sum::<usize>()];

    // morphs as the parts declare them, then the ones only a mesh knows
    let mut declared: Vec<(&str, Option<&Morph>)> = Vec::new();
    let mut morph_at: Index = HashMap::new();
    for m in parts.iter().flat_map(|p| &p.morphs) {
        morph_at.entry(&m.name).or_insert_with(|| {
            declared.push((&m.name, Some(m)));
            declared.len() - 1
        });
    }
    let mut moves: Vec<Vec<(u32, [f32; 3])>> = vec![Vec::new(); declared.len()];
    let mut base = 0u32;
    for f in &flats {
        v.pos.extend(f.pos.iter().map(|p| out3(swap(*p) * inv)));
        v.normal.extend(f.normal.iter().map(|n| out3(swap(*n))));
        v.uv.extend(f.uv.iter().map(|uv| [uv.x as f32, (1.0 - uv.y) as f32]));
        for (b, w) in f.bones.iter().zip(&f.weights) {
            let mut b = b.map(|b| b as i32);
            let mut w = w.map(|w| w as f32);
            let kind = match f64::from(w[1]) > 0.0 {
                false => {
                    w = [1.0, 0.0, 0.0, 0.0];
                    pmx::Kind::Bdef1
                }
                true if w[2] <= 0.0 => {
                    w[1] = 1.0 - w[0];
                    pmx::Kind::Bdef2
                }
                true => pmx::Kind::Bdef4,
            };
            b[kind.bones()..].fill(-1);
            v.kind.push(kind);
            v.bones.push(b);
            v.weights.push(w);
        }
        for (&[a, b, c], &m) in f.tris.iter().zip(&f.mat) {
            let at = &mut next[m as usize];
            faces[3 * *at..3 * *at + 3].copy_from_slice(&[a + base, c + base, b + base]);
            *at += 1;
        }
        for (name, by) in &f.morphs {
            let m = *morph_at.entry(name).or_insert_with(|| {
                declared.push((name, None));
                declared.len() - 1
            });
            moves.resize_with(declared.len(), Vec::new);
            moves[m].extend(by.iter().map(|(i, d)| (i + base, out3(swap(*d) * inv))));
        }
        base += f.pos.len() as u32;
        warnings.extend(f.warnings.iter().cloned());
    }

    let mut textures: Vec<String> = Vec::new();
    let mut texture = |f: &str| {
        if f.is_empty() {
            return -1;
        }
        textures.iter().position(|t| t == f).unwrap_or_else(|| {
            textures.push(f.to_owned());
            textures.len() - 1
        }) as i32
    };
    let f3 = |v: [f64; 3]| v.map(|x| x as f32);
    let f4 = |v: [f64; 4]| v.map(|x| x as f32);
    let materials = mats
        .iter()
        .zip(&counts)
        .map(|(m, count)| pmx::Material {
            name: m.name.clone(),
            name_en: m.name_en.clone(),
            diffuse: f4(m.diffuse),
            specular: f3(m.specular),
            shininess: m.shininess as f32,
            ambient: f3(m.ambient),
            double_sided: m.double_sided,
            ground_shadow: m.drop_shadow,
            self_shadow_map: m.self_shadow_map,
            self_shadow: m.self_shadow,
            edge: m.edge,
            edge_color: f4(m.edge_color),
            edge_size: m.edge_size as f32,
            texture: texture(&m.texture),
            sphere_texture: texture(&m.sphere),
            sphere_mode: match m.sphere_mode {
                SphereMode::Mul if !m.sphere.is_empty() => 1,
                SphereMode::Add if !m.sphere.is_empty() => 2,
                _ => 0,
            },
            toon: texture(&m.toon),
            memo: m.comment.clone(),
            index_count: 3 * count,
            ..Default::default()
        })
        .collect();
    let unused: Vec<&str> = mats.iter().zip(&counts).filter(|(_, c)| **c == 0).map(|(m, _)| m.name.as_str()).collect();
    if !unused.is_empty() {
        warnings.push(format!("materials without faces: {}", unused[..unused.len().min(6)].join(", ")));
    }

    let mut order: Vec<usize> = (0..declared.len()).collect();
    order.sort_by_key(|&i| panel_rank(declared[i].1.map_or(Panel::Other, |m| m.panel)));
    let mut morphs = Vec::with_capacity(order.len());
    for i in order {
        let (name, decl) = declared[i];
        if moves[i].is_empty() {
            warnings.push(format!("morph '{name}' has no offsets (declared but no mesh moves)"));
            continue;
        }
        morphs.push(pmx::Morph {
            name: name.to_owned(),
            name_en: decl.map_or_else(String::new, |m| m.name_en.clone()),
            panel: match decl.map_or(Panel::Other, |m| m.panel) {
                Panel::Brow => 1,
                Panel::Eye => 2,
                Panel::Mouth => 3,
                Panel::Other => 4,
            },
            offsets: pmx::Offsets::Vertex(std::mem::take(&mut moves[i])),
        });
    }

    let mut body_index: Index = HashMap::new();
    let mut bodies = Vec::new();
    for b in parts.iter().flat_map(|p| &p.bodies) {
        body_index.insert(&b.name, bodies.len());
        let (shape, size) = match b.shape {
            Shape::Sphere { radius } => (0, DVec3::new(radius, 0.0, 0.0)),
            Shape::Box { half } => (1, swap(half)),
            Shape::Capsule { radius, height } => (2, DVec3::new(radius, height, 0.0)),
        };
        bodies.push(pmx::Body {
            name: b.name.clone(),
            name_en: String::new(),
            bone: if b.bone.is_empty() { -1 } else { find(&index, &b.bone, || format!("rigid body '{}'", b.name))? },
            group: b.group,
            mask: !b.no_collide,
            shape,
            size: out3(size * inv),
            pos: out3(swap(b.location) * inv),
            rot: out3(pmx_euler(b.rotation)),
            mass: b.mass as f32,
            linear_damping: b.damping[0] as f32,
            angular_damping: b.damping[1] as f32,
            restitution: b.bounce as f32,
            friction: b.friction as f32,
            mode: match b.mode {
                Mode::Static => 0,
                Mode::Dynamic => 1,
                Mode::DynamicBone => 2,
            },
        });
    }
    let joints: Vec<pmx::Joint> = parts
        .iter()
        .flat_map(|p| &p.joints)
        .map(|j| {
            let body = |n: &str| find(&body_index, n, || format!("joint '{}'", j.name));
            Ok(pmx::Joint {
                name: j.name.clone(),
                name_en: String::new(),
                kind: 0,
                body_a: body(&j.a)?,
                body_b: body(&j.b)?,
                pos: out3(swap(j.location) * inv),
                rot: out3(pmx_euler(j.rotation)),
                move_lo: out3(swap(j.move_lo) * inv),
                move_hi: out3(swap(j.move_hi) * inv),
                rot_lo: out3(-swap(j.rot_hi)),
                rot_hi: out3(-swap(j.rot_lo)),
                spring_move: out3(swap(j.spring_move)),
                spring_rot: out3(swap(j.spring_rot)),
            })
        })
        .collect::<Result<_>>()?;

    let frames = frames(parts, &bones, &index, morphs.len(), &mut warnings);
    let layers = Layers::collect(parts)?;
    for f in &layers.folds {
        ensure!(morphs.iter().any(|m| m.name == f.morph), "fold '{}': no such morph in the model", f.morph);
        for (what, bone) in [("bone", &f.driver.bone), ("ref", &f.driver.on)] {
            ensure!(index.contains_key(bone.as_str()), "fold '{}': driver {what} '{bone}' is not a bone of the model", f.morph);
        }
    }
    let stats = Stats {
        vertices: n,
        triangles: faces.len() / 3,
        bones: bones.len(),
        materials: mats.len(),
        morphs: morphs.len(),
        bodies: bodies.len(),
        joints: joints.len(),
        textures: textures.len(),
        dynamic_bodies: bodies.iter().filter(|b| b.mode != 0).count(),
        meshes: flats.iter().filter(|f| !f.pos.is_empty()).count(),
    };
    let model = pmx::Model {
        name: o.name.to_owned(),
        name_en: if o.name_en.is_empty() { o.name } else { o.name_en }.to_owned(),
        comment: o.comment.to_owned(),
        comment_en: o.comment.to_owned(),
        vertices: v,
        faces,
        textures: textures.iter().map(|f| format!("{TEX_DIR}\\{f}")).collect(),
        materials,
        bones: bones.iter().map(|b| convert_bone(b, &index, inv)).collect::<Result<_>>()?,
        morphs,
        frames,
        bodies,
        joints,
        ..Default::default()
    };
    Ok(Assembled { pmx: model, textures, stats, warnings, layers })
}

/// The display frames: the root bone's and the morphs', the parts' own (one of a name for all of them, a bone in the first
/// that names it), and one for what is left.
fn frames(parts: &[Part], bones: &[&Bone], index: &Index, morphs: usize, warnings: &mut Vec<String>) -> Vec<pmx::Frame> {
    let special = |name: &str, name_en: &str, items| pmx::Frame { name: name.into(), name_en: name_en.into(), special: true, items };
    let root = index.get(ROOT).map(|&i| pmx::Item::Bone(i as i32));
    let mut out = vec![
        special("Root", "Root", root.into_iter().collect()),
        special("表情", "Exp", (0..morphs as i32).map(pmx::Item::Morph).collect()),
    ];
    let mut merged: Vec<(&str, Vec<&String>)> = Vec::new();
    for (name, members) in parts.iter().flat_map(|p| &p.frames) {
        match merged.iter_mut().find(|m| m.0 == name) {
            Some(m) => m.1.extend(members),
            None => merged.push((name, members.iter().collect())),
        }
    }
    let mut framed = HashSet::from([ROOT]);
    for (name, members) in merged {
        let mut items = Vec::new();
        for b in members {
            match index.get(b.as_str()) {
                None => warnings.push(format!("display frame '{name}': unknown bone '{b}'")),
                Some(&i) if framed.insert(b) => items.push(pmx::Item::Bone(i as i32)),
                Some(_) => {}
            }
        }
        if !items.is_empty() {
            out.push(pmx::Frame { name: name.into(), name_en: name.into(), special: false, items });
        }
    }
    let rest: Vec<_> = (bones.iter().enumerate())
        .filter(|(_, b)| b.visible && !framed.contains(b.name.as_str()))
        .map(|(i, _)| pmx::Item::Bone(i as i32))
        .collect();
    if !rest.is_empty() {
        out.push(pmx::Frame { name: "その他".into(), name_en: "Other".into(), special: false, items: rest });
    }
    out
}
