//! Rays from the cut's camera against what a render shows: to a subject's points (is one hidden, and by what), and in the
//! six directions of the axes (is the camera inside a closed mesh).
//!
//! A ray may stop at the evaluated triangles of every geometry object in the view layer that neither renders nor the
//! camera skip. One tree a mesh, made from its rest mesh once. An object whose mesh never changes is met in its own space
//! (the rays carried in, so a moving one costs no more); those that stand still are found through a tree of their boxes.
//! One whose mesh changes is evaluated only on the frames a ray gets as far as its box, and its tree is refitted there.
//! Its box comes without evaluating it: an armature's from the bones' boxes of the vertices each one moves, shape keys'
//! from how far they carry a vertex. An object whose mesh the scene does not give cannot stop a ray: `left_out` names it.
//!
//! The triangle test is Blender's (watertight, 32-bit), so grazing rays hit and miss as there.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use glam::{DMat4, DVec3};
use mk_ctx::keys::shape_keys;
use mk_scene::{Curve, Object, ObjectId, Request, Scene, Then, Val};
use rayon::prelude::*;

use super::space::{active_cameras, extent, mesh_boxes};

/// The six directions a camera inside a closed mesh meets it in.
const SIX: [DVec3; 6] = [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y, DVec3::Z, DVec3::NEG_Z];
/// Frames whose evaluated meshes are held at once.
const RUN: usize = 96;
const LEAF: usize = 4;
const NOTHING: u32 = u32::MAX;

// ------------------------------------------------------------------------------------------------ boxes and trees
type Box3 = [DVec3; 2];

const EMPTY: Box3 = [DVec3::INFINITY, DVec3::NEG_INFINITY];

fn join(a: &mut Box3, b: &Box3) {
    a[0] = a[0].min(b[0]);
    a[1] = a[1].max(b[1]);
}

/// Where a ray enters a box (0 from inside), if it meets it ahead.
#[inline]
fn enter(o: DVec3, inv: DVec3, b: &Box3) -> Option<f64> {
    let p = (b[0] - o) * inv;
    let q = (b[1] - o) * inv;
    // 0 times infinity (the ray in a slab's plane) is NaN, which min and max pass over.
    let (t0, t1) = (p.min(q), p.max(q));
    let near = t0.x.max(t0.y).max(t0.z).max(0.0);
    let far = t1.x.min(t1.y).min(t1.z);
    (near <= far).then_some(near)
}

fn carried(b: &Box3, m: &DMat4) -> Box3 {
    let mut out = EMPTY;
    for c in 0..8 {
        let p = m.transform_point3(DVec3::from_array(std::array::from_fn(|k| b[c >> k & 1][k])));
        join(&mut out, &[p, p]);
    }
    out
}

fn wide([lo, hi]: [[f32; 3]; 2]) -> Box3 {
    [DVec3::from_array(lo.map(f64::from)), DVec3::from_array(hi.map(f64::from))]
}

#[derive(Clone, Copy)]
struct Node {
    b: Box3,
    /// A leaf: `count > 0`, its things `first .. first + count`; else its children `first` and `first + 1`.
    first: u32,
    count: u32,
}

/// A tree over boxes: the nodes, and the things in the leaves' order.
struct Tree {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Tree {
    fn new(boxes: &[Box3]) -> Tree {
        let mut order: Vec<u32> = (0..boxes.len() as u32).collect();
        let centre: Vec<DVec3> = boxes.iter().map(|b| b[0] + b[1]).collect();
        let mut nodes = vec![Node { b: EMPTY, first: 0, count: 0 }];
        let mut stack = vec![(0usize, 0usize, boxes.len())];
        while let Some((node, s, e)) = stack.pop() {
            let (mut b, mut c) = (EMPTY, EMPTY);
            for &t in &order[s..e] {
                join(&mut b, &boxes[t as usize]);
                let m = centre[t as usize];
                join(&mut c, &[m, m]);
            }
            if e - s <= LEAF {
                nodes[node] = Node { b, first: s as u32, count: (e - s) as u32 };
                continue;
            }
            let ext = c[1] - c[0];
            let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
            let mid = (s + e) / 2;
            order[s..e].select_nth_unstable_by(mid - s, |&a, &b| centre[a as usize][axis].total_cmp(&centre[b as usize][axis]));
            let first = nodes.len();
            nodes.extend([Node { b: EMPTY, first: 0, count: 0 }; 2]);
            nodes[node] = Node { b, first: first as u32, count: 0 };
            stack.push((first, s, mid));
            stack.push((first + 1, mid, e));
        }
        Tree { nodes, order }
    }
}

/// Meets the leaves of a tree a ray gets to, the nearer first; `leaf` answers the least distance so far.
#[inline]
fn walk(nodes: &[Node], o: DVec3, inv: DVec3, mut best: f64, mut leaf: impl FnMut(std::ops::Range<usize>, f64) -> f64) {
    let mut stack = [(0u32, 0.0f64); 64];
    let Some(t) = enter(o, inv, &nodes[0].b) else { return };
    stack[0].1 = t;
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let (n, t) = stack[top];
        if t > best {
            continue;
        }
        let node = &nodes[n as usize];
        if node.count > 0 {
            best = leaf(node.first as usize..(node.first + node.count) as usize, best);
            continue;
        }
        let far = |k: u32| enter(o, inv, &nodes[k as usize].b).filter(|&t| t <= best);
        match (far(node.first), far(node.first + 1)) {
            (Some(a), Some(b)) => {
                let (near, away) = if a <= b { ((node.first, a), (node.first + 1, b)) } else { ((node.first + 1, b), (node.first, a)) };
                stack[top] = away;
                stack[top + 1] = near;
                top += 2;
            }
            (Some(a), None) => {
                stack[top] = (node.first, a);
                top += 1;
            }
            (None, Some(b)) => {
                stack[top] = (node.first + 1, b);
                top += 1;
            }
            _ => {}
        }
    }
}

/// A mesh's triangles in the leaves' order of its tree, which any pose of its vertices refits.
struct MeshTree {
    tree: Tree,
    tris: Vec<[u32; 3]>,
}

/// Room for a grazing hit the 32-bit test counts and a box's own bounds would not.
fn padded(b: Box3) -> Box3 {
    let pad = (b[1] - b[0]) * 1e-6 + b[0].abs().max(b[1].abs()) * 1e-6 + DVec3::splat(1e-9);
    [b[0] - pad, b[1] + pad]
}

fn tri_box(p: &[[f32; 3]], t: &[u32; 3]) -> Box3 {
    wide(extent(&t.map(|v| p[v as usize])))
}

impl MeshTree {
    fn new(points: &[[f32; 3]], tris: &[[u32; 3]]) -> MeshTree {
        let boxes: Vec<Box3> = tris.iter().map(|t| tri_box(points, t)).collect();
        let mut tree = Tree::new(&boxes);
        tree.nodes.iter_mut().for_each(|n| n.b = padded(n.b));
        let tris = tree.order.iter().map(|&t| tris[t as usize]).collect();
        MeshTree { tree, tris }
    }

    /// The nodes with the boxes of `points`.
    fn refit(&self, points: &[[f32; 3]], nodes: &mut Vec<Node>) {
        nodes.clear();
        nodes.extend_from_slice(&self.tree.nodes);
        for i in (0..nodes.len()).rev() {
            let n = nodes[i];
            let mut b = EMPTY;
            if n.count > 0 || i == 0 && nodes.len() == 1 {
                for t in &self.tris[n.first as usize..(n.first + n.count) as usize] {
                    join(&mut b, &tri_box(points, t));
                }
                b = padded(b);
            } else {
                join(&mut b, &nodes[n.first as usize].b);
                join(&mut b, &nodes[n.first as usize + 1].b);
            }
            nodes[i].b = b;
        }
    }

    /// The nearest crossing strictly within `limit` of the origin along unit direction `d`: its distance and the
    /// triangle's normal.
    fn cast(&self, nodes: &[Node], points: &[[f32; 3]], o: DVec3, d: DVec3, limit: f64) -> Option<(f64, DVec3)> {
        let sheared = Sheared::new(o, d);
        let mut hit: Option<u32> = None;
        let mut best = limit;
        walk(nodes, o, DVec3::ONE / d, limit, |r, _| {
            for t in r {
                if let Some(x) = sheared.meets(self.tris[t].map(|v| points[v as usize]))
                    && (x < best || (x == best && hit.is_some_and(|h| self.tree.order[t] < self.tree.order[h as usize])))
                {
                    best = x;
                    hit = Some(t as u32);
                }
            }
            best
        });
        hit.map(|t| {
            let [a, b, c] = self.tris[t as usize].map(|v| DVec3::from_array(points[v as usize].map(f64::from)));
            (best, (b - a).cross(c - a).normalize_or_zero())
        })
    }
}

/// A ray in the frame the watertight test shears along it (Woop, Benthin and Wald 2013), in 32 bits.
struct Sheared {
    o: [f32; 3],
    k: [usize; 3],
    s: [f32; 3],
}

impl Sheared {
    fn new(o: DVec3, d: DVec3) -> Sheared {
        let d = d.to_array().map(|x| x as f32);
        let n = (d[0] * d[0] + (d[1] * d[1] + d[2] * d[2])).sqrt();
        let d = d.map(|x| x / n);
        let a = d.map(f32::abs);
        let z = if a[0] >= a[1] && a[0] >= a[2] { 0 } else if a[1] >= a[2] { 1 } else { 2 };
        let (mut x, mut y) = ((z + 1) % 3, (z + 2) % 3);
        if d[z] < 0.0 {
            std::mem::swap(&mut x, &mut y);
        }
        Sheared { o: o.to_array().map(|x| x as f32), k: [x, y, z], s: [d[x] / d[z], d[y] / d[z], 1.0 / d[z]] }
    }

    #[inline]
    fn meets(&self, t: [[f32; 3]; 3]) -> Option<f64> {
        let ([kx, ky, kz], [sx, sy, sz], o) = (self.k, self.s, self.o);
        let [a, b, c] = t.map(|p| [p[0] - o[0], p[1] - o[1], p[2] - o[2]]);
        let (ax, ay) = (a[kx] - sx * a[kz], a[ky] - sy * a[kz]);
        let (bx, by) = (b[kx] - sx * b[kz], b[ky] - sy * b[kz]);
        let (cx, cy) = (c[kx] - sx * c[kz], c[ky] - sy * c[kz]);
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
            return None;
        }
        let det = u + v + w;
        if det == 0.0 {
            return None;
        }
        let dist = (u * sz * a[kz] + v * sz * b[kz] + w * sz * c[kz]) / det;
        (dist >= 0.0).then_some(dist as f64)
    }
}

// ------------------------------------------------------------------------------------------------ the objects
enum Kind {
    /// Nothing deforms it.
    Mesh,
    /// Shape keys alone.
    Keys,
    /// One armature through vertex groups, maybe with shape keys.
    Armature(ObjectId, Bound),
    /// Any other modifiers.
    Other,
    Curve,
}

/// What each bone of an armature moves of a mesh: enough to bound it without evaluating it.
struct Bound {
    bones: Vec<String>,
    /// The inverse of each bone's rest matrix.
    rest: Vec<DMat4>,
    /// Each weight's vertex and bone.
    weights: Vec<(u32, u32)>,
    /// The vertices no bone moves.
    free: Vec<u32>,
}

/// A geometry object a ray may stop at.
struct Body {
    ob: ObjectId,
    name: String,
    kind: Kind,
    points: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    /// How far each shape key moves each vertex at value 1.
    keys: Vec<(String, Vec<f32>)>,
    tree: OnceLock<MeshTree>,
}

fn is(m: &mk_scene::Modifier, key: &str) -> bool {
    m.props.0.get(key).and_then(Val::as_bool) == Some(true)
}

impl Body {
    fn read(sc: &mut Scene, ob: ObjectId) -> Result<Body> {
        let o = &sc[ob];
        let name = o.name.clone();
        let body = |kind, points, tris| Body { ob, name: name.clone(), kind, points, tris, keys: vec![], tree: OnceLock::new() };
        if o.kind == "CURVE" {
            return Ok(body(Kind::Curve, vec![], vec![]));
        }
        if o.kind != "MESH" {
            return Err(anyhow!("a {} object (no mesh)", o.kind.to_lowercase()));
        }
        let g = sc.geometry(ob)?;
        let o = &sc[ob];
        let keyed = shape_keys(sc, ob);
        let through = match &o.modifiers[..] {
            [m] if m.kind == "ARMATURE"
                && is(m, "use_vertex_groups")
                && !is(m, "use_bone_envelopes")
                && !is(m, "use_multi_modifier")
                && !is(m, "use_deform_preserve_volume")
                && m.props.0.get("vertex_group").and_then(Val::as_str).is_none_or(str::is_empty) =>
            {
                m.props.0.get("object").and_then(Val::as_id).and_then(|i| sc.find::<Object>(&i.name)).filter(|&a| sc[a].kind == "ARMATURE")
            }
            _ => None,
        };
        let kind = match (o.modifiers.is_empty(), through) {
            (true, _) if keyed.is_none() => Kind::Mesh,
            (true, _) => Kind::Keys,
            (_, Some(arm)) => {
                let bones = &sc[sc.armature_of(arm)?].bones;
                let at: HashMap<&str, usize> = bones.iter().enumerate().filter(|(_, b)| b.use_deform).map(|(i, b)| (b.name.as_str(), i)).collect();
                let group: Vec<Option<usize>> = g.vertex_groups.iter().map(|n| at.get(n.as_str()).copied()).collect();
                let mut col = vec![u32::MAX; g.vertex_groups.len()];
                let mut b = Bound { bones: vec![], rest: vec![], weights: Vec::with_capacity(g.deform_groups.len()), free: vec![] };
                for v in 0..g.positions.len() {
                    let before = b.weights.len();
                    let run = g.deform_offsets.get(v).zip(g.deform_offsets.get(v + 1)).map_or(0..0, |(&a, &b)| a as usize..b as usize);
                    for e in run {
                        let k = g.deform_groups[e] as usize;
                        let Some(&Some(bone)) = group.get(k).filter(|_| g.deform_weights[e] > 0.0) else { continue };
                        if col[k] == u32::MAX {
                            col[k] = b.bones.len() as u32;
                            b.bones.push(bones[bone].name.clone());
                            b.rest.push(super::need::dmat(&bones[bone].matrix_local).inverse());
                        }
                        b.weights.push((v as u32, col[k]));
                    }
                    if b.weights.len() == before {
                        b.free.push(v as u32);
                    }
                }
                Kind::Armature(arm, b)
            }
            _ => Kind::Other,
        };
        if !matches!(kind, Kind::Mesh) {
            sc.mesh(ob, None)?; // the evaluator may refuse it
        }
        let mut out = body(kind, g.positions.clone(), g.triangle_verts().collect());
        if let Some(k) = keyed {
            let shape = |n: &str| g.shape_keys.iter().find(|s| s.0 == n).map(|s| &s.1);
            for b in &sc[k].blocks {
                let Some(rel) = b.relative_key.as_deref().filter(|r| *r != b.name) else { continue };
                if let (Some(p), Some(q)) = (shape(&b.name), shape(rel)) {
                    let far = p.iter().zip(q).map(|(p, q)| {
                        let d: [f32; 3] = std::array::from_fn(|k| p[k] - q[k]);
                        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                    });
                    out.keys.push((b.name.clone(), far.collect()));
                }
            }
        }
        Ok(out)
    }

    fn tree(&self) -> &MeshTree {
        self.tree.get_or_init(|| MeshTree::new(&self.points, &self.tris))
    }

    /// How far the shape keys carry each vertex at most over the frames; empty when they carry none.
    fn reach(&self, names: &[String], values: &[f32]) -> Vec<f64> {
        let mut out = Vec::new();
        for (k, n) in names.iter().enumerate() {
            let top = values.iter().skip(k).step_by(names.len()).fold(0.0f32, |a, v| a.max(v.abs())) as f64;
            let Some((_, far)) = self.keys.iter().find(|d| d.0 == *n).filter(|_| top > 0.0) else { continue };
            out.resize(self.points.len(), 0.0);
            out.iter_mut().zip(far).for_each(|(o, &f)| *o += top * f as f64);
        }
        out
    }

    fn point(&self, v: u32) -> DVec3 {
        DVec3::from_array(self.points[v as usize].map(f64::from))
    }

    fn widened(&self, vs: impl Iterator<Item = u32>, reach: &[f64]) -> Box3 {
        let mut b = EMPTY;
        for v in vs {
            let (p, r) = (self.point(v), DVec3::splat(reach.get(v as usize).copied().unwrap_or(0.0)));
            join(&mut b, &[p - r, p + r]);
        }
        b
    }
}

/// An object whose mesh is the same on every frame of a view.
struct Fixed {
    body: usize,
    /// Its mesh when shape keys hold it away from the rest one.
    own: Option<(Vec<[f32; 3]>, Vec<Node>)>,
    /// The world to its own space: one, or one a frame when it moves.
    inverse: Vec<DMat4>,
    boxes: Vec<Box3>,
}

/// One whose mesh changes.
struct Changing {
    body: usize,
    inverse: Vec<DMat4>,
    boxes: Vec<Box3>,
    /// Each bone's box on each frame, and the unmoved vertices'.
    parts: Vec<Box3>,
    width: usize,
    curve: Option<Curve>,
}

/// What the rays of some frames may meet.
struct View {
    frames: Vec<i64>,
    cameras: Vec<Option<(String, DVec3)>>,
    fixed: Vec<Fixed>,
    /// A tree of the boxes of those that stand still, and which they are; the others by themselves.
    still: Option<(Tree, Vec<u32>)>,
    moving: Vec<u32>,
    changing: Vec<Changing>,
    left_out: Vec<String>,
}

/// The rays of a run of checks: the meshes and views are kept from one check to the next.
#[derive(Default)]
pub struct Rays {
    bodies: Option<(Vec<Arc<Body>>, Vec<String>)>,
    views: Vec<Arc<View>>,
}

/// What one frame's rays met.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub camera: Option<String>,
    pub points: usize,
    pub blocked: usize,
    /// How many points each object hides.
    pub by: Vec<(String, usize)>,
    /// The closed mesh the camera is inside.
    pub inside: Option<String>,
}

#[derive(Clone, Copy)]
struct Ray {
    d: DVec3,
    /// How far it goes.
    limit: f64,
    best: f64,
    normal: DVec3,
    /// What it met: a fixed object, or `fixed.len()` more for a changing one.
    who: u32,
}

/// Every ray of a frame, its last six in the directions of the axes.
struct Shot {
    o: DVec3,
    rays: Vec<Ray>,
}

impl Shot {
    fn take(&mut self, r: usize, hit: Option<(f64, DVec3)>, who: u32) {
        let ray = &mut self.rays[r];
        if let Some((t, n)) = hit
            && t < ray.best
        {
            (ray.best, ray.normal, ray.who) = (t, n, who);
        }
    }

    fn six(&self) -> usize {
        self.rays.len() - 6
    }

    /// The six rays all meet back faces of one object.
    fn inside(&self) -> Option<u32> {
        let six = &self.rays[self.six()..];
        let who = six[0].who;
        (who != NOTHING && six.iter().all(|r| r.who == who && r.normal.dot(r.d) > 0.0)).then_some(who)
    }
}

/// A ray against a mesh in its object's space: the world's distance and normal (outward also when the object mirrors).
fn cast_in(t: &MeshTree, nodes: &[Node], points: &[[f32; 3]], inv: &DMat4, o: DVec3, d: DVec3, limit: f64) -> Option<(f64, DVec3)> {
    let (o, d) = (inv.transform_point3(o), inv.transform_vector3(d));
    let s = d.length();
    let (x, n) = t.cast(nodes, points, o, d / s, limit * s)?;
    let n = glam::DMat3::from_mat4(*inv).transpose() * n;
    Some((x / s, n.normalize_or_zero()))
}

impl Changing {
    /// Whether a ray gets as far as its box on frame `f`, and one of its parts'.
    fn reached(&self, f: usize, o: DVec3, r: &Ray) -> bool {
        let near = r.limit.min(r.best);
        let inv = DVec3::ONE / r.d;
        let meets = |b: &Box3| enter(o, inv, b).is_some_and(|t| t <= near);
        meets(&self.boxes[f]) && (self.width == 0 || self.parts[f * self.width..][..self.width].iter().any(meets))
    }
}

impl Rays {
    pub fn new() -> Rays {
        Rays::default()
    }

    fn bodies(&mut self, sc: &mut Scene) -> &(Vec<Arc<Body>>, Vec<String>) {
        if self.bodies.is_none() {
            let (mut bodies, mut out) = (Vec::new(), Vec::new());
            for o in sc.scene_objects() {
                let ob = sc.object(o);
                let geometry = matches!(ob.kind.as_str(), "MESH" | "CURVE" | "SURFACE" | "FONT" | "META");
                if !geometry || ob.hide_render || ob.hide_viewport || ob.props.0.get("visible_camera") == Some(&Val::Bool(false)) {
                    continue;
                }
                let name = ob.name.clone();
                match Body::read(sc, o) {
                    Ok(b) => bodies.push(Arc::new(b)),
                    Err(_) => out.push(name),
                }
            }
            self.bodies = Some((bodies, out));
        }
        self.bodies.as_ref().expect("made above")
    }

    fn view(&mut self, sc: &mut Scene, frames: &[i64]) -> Result<Arc<View>> {
        if let Some(v) = self.views.iter().find(|v| v.frames == frames) {
            return Ok(v.clone());
        }
        self.bodies(sc);
        let bodies = self.bodies.as_ref().expect("read above");
        let v = Arc::new(View::read(sc, bodies, frames)?);
        self.views.push(v.clone());
        Ok(v)
    }

    /// A row a frame: the rays to its points, and whether its camera is inside something. `ignore`: objects no ray stops at.
    pub fn rows(&mut self, sc: &mut Scene, frames: &[i64], points: &[Vec<DVec3>], ignore: &HashSet<String>) -> Result<Vec<Row>> {
        let v = self.view(sc, frames)?;
        let bodies = &self.bodies.as_ref().expect("the view read them").0;
        let skip: Vec<bool> = bodies.iter().map(|b| ignore.contains(&b.name)).collect();
        let mut shots: Vec<Shot> = v.cameras.par_iter().zip(points).enumerate().map(|(f, (cam, points))| {
            let o = cam.as_ref().map_or(DVec3::NAN, |c| c.1);
            let ray = |d, limit| Ray { d, limit, best: f64::INFINITY, normal: DVec3::ZERO, who: NOTHING };
            let mut rays = Vec::with_capacity(points.len() + 6);
            for p in points {
                let (d, far) = (*p - o, (*p - o).length());
                if far >= 1e-6 {
                    rays.push(ray(d / far, far));
                }
            }
            rays.extend(SIX.map(|d| ray(d, f64::INFINITY)));
            let mut shot = Shot { o, rays };
            if cam.is_some() {
                v.fixed_hits(bodies, &skip, f, &mut shot);
            }
            shot
        }).collect();
        v.changing_hits(sc, bodies, &skip, &mut shots)?;
        let base = v.fixed.len() as u32;
        let name = |who: u32| {
            let body = if who < base { v.fixed[who as usize].body } else { v.changing[(who - base) as usize].body };
            bodies[body].name.clone()
        };
        Ok(shots.iter().zip(points).zip(&v.cameras).map(|((s, p), cam)| {
            let mut by: Vec<(String, usize)> = Vec::new();
            for r in s.rays[..s.six()].iter().filter(|r| r.who != NOTHING) {
                let n = name(r.who);
                match by.iter_mut().find(|b| b.0 == n) {
                    Some(b) => b.1 += 1,
                    None => by.push((n, 1)),
                }
            }
            Row {
                camera: cam.as_ref().map(|c| c.0.clone()),
                points: p.len(),
                blocked: by.iter().map(|b| b.1).sum(),
                by,
                inside: s.inside().map(name),
            }
        }).collect())
    }

    /// The objects whose meshes the scene does not give.
    pub fn left_out(&self) -> impl Iterator<Item = &str> {
        self.bodies.iter().flat_map(|b| &b.1).chain(self.views.iter().flat_map(|v| &v.left_out)).map(String::as_str)
    }
}

impl View {
    fn read(sc: &mut Scene, (bodies, _): &(Vec<Arc<Body>>, Vec<String>), frames: &[i64]) -> Result<View> {
        let at: Vec<f64> = frames.iter().map(|&f| f as f64).collect();
        let cams = active_cameras(sc, &at);
        let mut req = Request::new();
        for b in bodies {
            req.world(b.ob);
            if !b.keys.is_empty() {
                req.shapes(b.ob, None);
            }
            if let Kind::Armature(arm, bound) = &b.kind {
                req.world(*arm);
                if !bound.bones.is_empty() {
                    req.bones(*arm, &bound.bones, true, false, false);
                }
            }
        }
        for c in cams.iter().flatten() {
            req.world(*c);
        }
        let got = sc.sample(&req, &at, Then::Back)?;
        let mut cameras = Vec::with_capacity(cams.len());
        for (f, c) in cams.iter().enumerate() {
            cameras.push(match c {
                None => None,
                Some(c) => {
                    let p = got.matrix_world(*c)?[f].translation();
                    Some((sc[*c].name.clone(), DVec3::from_array(p.to_f64())))
                }
            });
        }
        let ids: Vec<ObjectId> = bodies.iter().filter(|b| matches!(b.kind, Kind::Curve)).map(|b| b.ob).collect();
        let mut curves = sc.curves(&ids, &at)?.into_iter();
        let (mut fixed, mut changing, mut left_out) = (Vec::new(), Vec::new(), Vec::new());
        for (i, b) in bodies.iter().enumerate() {
            let world: Vec<DMat4> = got.matrix_world(b.ob)?.iter().map(|m| DMat4::from(*m)).collect();
            let still = world.windows(2).all(|w| w[0] == w[1]);
            let once = &world[..if still { world.len().min(1) } else { world.len() }];
            let inverse = || once.iter().map(DMat4::inverse).collect::<Vec<_>>();
            let every = || world.iter().map(DMat4::inverse).collect::<Vec<_>>();
            let shapes = if b.keys.is_empty() { None } else { Some(got.shapes(b.ob)?) };
            let change = |boxes| Changing { body: i, inverse: every(), boxes, parts: vec![], width: 0, curve: None };
            let of_boxes = |boxes: Vec<[[f32; 3]; 2]>| boxes.iter().zip(&world).map(|(&b, m)| carried(&wide(b), m)).collect::<Vec<_>>();
            match &b.kind {
                Kind::Curve => match curves.next().expect("one a curve").and_then(|c| Ok((c.bounds().map_err(|e| format!("{e:#}"))?, c))) {
                    Ok((boxes, c)) => changing.push(Changing { curve: Some(c), ..change(of_boxes(boxes)) }),
                    Err(_) => left_out.push(b.name.clone()),
                },
                _ if b.tris.is_empty() => {}
                Kind::Keys if shapes.is_some_and(|s| s.value.chunks_exact(s.names.len()).any(|v| v != &s.value[..s.names.len()])) => {
                    let s = shapes.expect("it has some");
                    let own = b.widened(0..b.points.len() as u32, &b.reach(&s.names, &s.value));
                    changing.push(change(world.iter().map(|m| carried(&own, m)).collect()));
                }
                Kind::Mesh | Kind::Keys => {
                    let own = match b.kind {
                        Kind::Keys => {
                            let p = sc.mesh(b.ob, at.first().copied())?.vertices;
                            let mut nodes = Vec::new();
                            b.tree().refit(&p, &mut nodes);
                            Some((p, nodes))
                        }
                        _ => None,
                    };
                    let local = wide(extent(own.as_ref().map_or(&b.points, |o| &o.0)));
                    fixed.push(Fixed { body: i, own, inverse: inverse(), boxes: once.iter().map(|m| padded(carried(&local, m))).collect() });
                }
                Kind::Armature(arm, bound) => {
                    let place: Vec<DMat4> = got.matrix_world(*arm)?.iter().map(|m| DMat4::from(*m)).collect();
                    let reach = shapes.map_or(vec![], |s| b.reach(&s.names, &s.value));
                    let names = if bound.bones.is_empty() { None } else { Some(got.bones(*arm)?) };
                    let cols: Vec<usize> = match names {
                        Some(n) => bound.bones.iter().map(|b| n.index(b)).collect::<Result<_>>()?,
                        None => vec![],
                    };
                    let pose = |f: usize, j: usize| {
                        let n = names.expect("a bone's column is a bone's");
                        DMat4::from(n.matrix[f * n.names.len() + cols[j]])
                    };
                    match b.bone_boxes(bound, &world, &place, pose, &reach) {
                        Some((boxes, parts)) => changing.push(Changing { width: parts.len() / boxes.len().max(1), parts, ..change(boxes) }),
                        None => {
                            let boxes = mesh_boxes(sc, b.ob, &at)?;
                            changing.push(change(of_boxes(boxes)));
                        }
                    }
                }
                Kind::Other => {
                    let boxes = mesh_boxes(sc, b.ob, &at)?;
                    changing.push(change(of_boxes(boxes)));
                }
            }
        }
        let still: Vec<u32> = (0..fixed.len() as u32).filter(|&i| fixed[i as usize].boxes.len() == 1).collect();
        let moving = (0..fixed.len() as u32).filter(|&i| fixed[i as usize].boxes.len() > 1).collect();
        let tree = (!still.is_empty()).then(|| Tree::new(&still.iter().map(|&i| fixed[i as usize].boxes[0]).collect::<Vec<_>>()));
        Ok(View { frames: frames.to_vec(), cameras, fixed, still: tree.map(|t| (t, still)), moving, changing, left_out })
    }

    /// A frame's rays against the objects whose meshes never change.
    fn fixed_hits(&self, bodies: &[Arc<Body>], skip: &[bool], f: usize, shot: &mut Shot) {
        let o = shot.o;
        for r in 0..shot.rays.len() {
            let (d, limit) = (shot.rays[r].d, shot.rays[r].limit);
            let inv = DVec3::ONE / d;
            let mut meet = |i: u32, best: f64| -> f64 {
                let x = &self.fixed[i as usize];
                let k = if x.boxes.len() == 1 { 0 } else { f };
                if skip[x.body] || enter(o, inv, &x.boxes[k]).is_none_or(|t| t > best) {
                    return best;
                }
                let b = &bodies[x.body];
                let t = b.tree();
                let (points, nodes) = x.own.as_ref().map_or((&b.points, &t.tree.nodes), |o| (&o.0, &o.1));
                shot.take(r, cast_in(t, nodes, points, &x.inverse[k], o, d, best), i);
                best.min(shot.rays[r].best)
            };
            let mut best = limit;
            if let Some((tree, which)) = &self.still {
                walk(&tree.nodes, o, inv, best, |run, mut near| {
                    for k in run {
                        near = meet(which[tree.order[k] as usize], near);
                    }
                    best = near;
                    near
                });
            }
            for &i in &self.moving {
                best = meet(i, best);
            }
        }
    }

    /// The rays against those that change, each evaluated only where a ray gets to it.
    fn changing_hits(&self, sc: &mut Scene, bodies: &[Arc<Body>], skip: &[bool], shots: &mut [Shot]) -> Result<()> {
        // The points' rays first, and the six where a fixed mesh holds the camera, which a nearer one may undo.
        let undone: Vec<bool> = shots.iter().map(|s| s.inside().is_some()).collect();
        for (j, c) in self.changing.iter().enumerate().filter(|(_, c)| !skip[c.body]) {
            let asks = asked(shots, |f, s| {
                let n = if undone[f] { s.rays.len() } else { s.six() };
                (0..n).filter(|&r| c.reached(f, s.o, &s.rays[r])).collect()
            });
            self.cast(sc, bodies, j, asks, shots)?;
        }
        // Then the six of the other frames: only a mesh all of them reach holds the camera.
        let mut did = vec![vec![false; shots.len()]; self.changing.len()];
        for (j, c) in self.changing.iter().enumerate().filter(|(_, c)| !skip[c.body]) {
            let asks = asked(shots, |f, s| {
                let six = s.six()..s.rays.len();
                if !undone[f] && six.clone().all(|r| c.reached(f, s.o, &s.rays[r])) { six.collect() } else { vec![] }
            });
            asks.iter().for_each(|a| did[j][a.0] = true);
            self.cast(sc, bodies, j, asks, shots)?;
        }
        let held: Vec<bool> = shots.iter().zip(&undone).map(|(s, u)| !u && s.inside().is_some()).collect();
        if held.contains(&true) {
            for (j, c) in self.changing.iter().enumerate().filter(|(_, c)| !skip[c.body]) {
                let asks = asked(shots, |f, s| {
                    if held[f] && !did[j][f] { (s.six()..s.rays.len()).filter(|&r| c.reached(f, s.o, &s.rays[r])).collect() } else { vec![] }
                });
                self.cast(sc, bodies, j, asks, shots)?;
            }
        }
        Ok(())
    }

    /// Changing object `j`'s mesh on each frame asked against that frame's rays.
    fn cast(&self, sc: &mut Scene, bodies: &[Arc<Body>], j: usize, asks: Vec<(usize, Vec<usize>)>, shots: &mut [Shot]) -> Result<()> {
        let c = &self.changing[j];
        let b = &bodies[c.body];
        let who = (self.fixed.len() + j) as u32;
        type Hits = Vec<(usize, Option<(f64, DVec3)>)>;
        let meet = |f: usize, rays: &[usize], t: &MeshTree, nodes: &[Node], points: &[[f32; 3]], shots: &[Shot]| -> Hits {
            let s = &shots[f];
            rays.iter().map(|&r| {
                let ray = &s.rays[r];
                (r, cast_in(t, nodes, points, &c.inverse[f], s.o, ray.d, ray.limit.min(ray.best)))
            }).collect()
        };
        let mut found: Vec<Hits> = Vec::with_capacity(asks.len());
        if let Some(curve) = &c.curve {
            let seen: &[Shot] = shots;
            found = asks.par_iter().map(|(f, rays)| {
                let (points, tris) = curve.mesh(*f)?;
                let t = MeshTree::new(&points, &tris);
                Ok(meet(*f, rays, &t, &t.tree.nodes, &points, seen))
            }).collect::<Result<_>>()?;
        } else {
            let mut req = Request::new();
            req.mesh(b.ob);
            for run in asks.chunks(RUN) {
                let frames: Vec<f64> = run.iter().map(|a| self.frames[a.0] as f64).collect();
                let got = sc.read_at(&req, &frames)?;
                let (tree, seen): (_, &[Shot]) = (b.tree(), shots);
                found.par_extend(run.par_iter().zip(got.mesh(b.ob)?).map_init(Vec::new, |nodes, ((f, rays), points)| {
                    tree.refit(points, nodes);
                    meet(*f, rays, tree, nodes, points, seen)
                }));
            }
        }
        for ((f, _), hits) in asks.iter().zip(found) {
            for (r, hit) in hits {
                shots[*f].take(r, hit, who);
            }
        }
        Ok(())
    }
}

/// The rays of each frame that ask for an object, the frames without one left out.
fn asked(shots: &[Shot], which: impl Fn(usize, &Shot) -> Vec<usize> + Sync) -> Vec<(usize, Vec<usize>)> {
    let all: Vec<Vec<usize>> = shots.par_iter().enumerate().map(|(f, s)| if s.o.is_nan() { vec![] } else { which(f, s) }).collect();
    all.into_iter().enumerate().filter(|a| !a.1.is_empty()).collect()
}

impl Body {
    /// The world box of the posed mesh on every frame, and its parts' (one a bone, one of the vertices none moves): a vertex
    /// lands among its bones' rest-to-posed matrices applied to it. `None` when the object does not keep its place in the
    /// armature.
    fn bone_boxes(
        &self, bound: &Bound, world: &[DMat4], place: &[DMat4], pose: impl Fn(usize, usize) -> DMat4 + Sync, reach: &[f64],
    ) -> Option<(Vec<Box3>, Vec<Box3>)> {
        let k: Vec<DMat4> = world.iter().zip(place).map(|(w, a)| a.inverse() * *w).collect();
        let k0 = *k.first()?;
        if !k.iter().all(|m| m.abs_diff_eq(k0, 1e-6)) {
            return None;
        }
        let grow = [k0.x_axis, k0.y_axis, k0.z_axis].iter().map(|c| c.truncate().length_squared()).sum::<f64>().sqrt();
        let mut local = vec![EMPTY; bound.bones.len()];
        for &(v, b) in &bound.weights {
            let p = (bound.rest[b as usize] * k0).transform_point3(self.point(v));
            let r = DVec3::splat(reach.get(v as usize).copied().unwrap_or(0.0) * grow);
            join(&mut local[b as usize], &[p - r, p + r]);
        }
        let free = (!bound.free.is_empty()).then(|| self.widened(bound.free.iter().copied(), reach));
        let width = local.len() + free.is_some() as usize;
        let mut parts = vec![EMPTY; width * world.len()];
        let boxes = parts.par_chunks_mut(width.max(1)).enumerate().map(|(f, row)| {
            for (j, b) in local.iter().enumerate() {
                row[j] = padded(carried(b, &(place[f] * pose(f, j))));
            }
            if let Some(b) = &free {
                row[local.len()] = padded(carried(b, &world[f]));
            }
            let mut all = EMPTY;
            row.iter().for_each(|b| join(&mut all, b));
            all
        }).collect();
        Some((boxes, parts))
    }
}
