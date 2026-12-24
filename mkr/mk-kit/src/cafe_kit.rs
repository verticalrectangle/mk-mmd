//! The café and bedroom props' geometry and card (`props/cafe_kit.py`): sweeps, lathes and boxes put into one polygon
//! mesh with materials, shading and UVs a face. Their colours and materials are `mk_mat::kit::Kit` ([`crate::Kit::mats`]);
//! `K.to_obj(base, bm, mats)` is [`crate::Kit::poly_object`] under the name [`crate::Kit::of`]`(base)`.
//!
//! Grade B: vertices and faces in the Python's order, but the uv sphere's.

use std::sync::{Arc, RwLock};
use std::f64::consts::TAU;
use std::ops::Range;

use anyhow::Result;
use glam::{DMat4, DQuat, DVec2, DVec3};
use mk_base::np::py_round;
use mk_base::table::Table;
use mk_geo::Poly;
use mk_geo::poly::{create_cube, create_uvsphere};
use mk_scene::Val;
use serde_json::{Value, json};

use crate::kit::{Card, Kit};

// ------------------------------------------------------------------------------------------------ curves
/// A uniform Catmull-Rom curve through `pts`, `n` samples a span.
pub fn catmull(pts: &[DVec3], n: usize, closed: bool) -> Vec<DVec3> {
    let m = pts.len();
    let spans = if closed { m } else { m - 1 };
    let mut out = Vec::with_capacity(spans * n + 1);
    for i in 0..spans {
        let p0 = if closed || i > 0 { pts[(i + m - 1) % m] } else { pts[0] * 2.0 - pts[1] };
        let (p1, p2) = (pts[i], pts[(i + 1) % m]);
        let p3 = if closed || i + 2 < m { pts[(i + 2) % m] } else { pts[m - 1] * 2.0 - pts[m - 2] };
        out.extend((0..n).map(|k| {
            let t = k as f64 / n as f64;
            let (t2, t3) = (t * t, t * t * t);
            0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t3)
        }));
    }
    if !closed {
        out.push(pts[m - 1]);
    }
    out
}

pub fn path_length(pts: &[DVec3]) -> f64 {
    pts.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// A horizontal circle, closed: `n` points without the first repeated.
pub fn circle_pts(r: f64, n: usize, z: f64, c: [f64; 2], a0: f64) -> Vec<DVec3> {
    (0..n).map(|i| {
        let a = a0 + TAU * i as f64 / n as f64;
        DVec3::new(c[0] + r * a.cos(), c[1] + r * a.sin(), z)
    }).collect()
}

fn perp(t: DVec3) -> DVec3 {
    let a = if t.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    (a - t * a.dot(t)).normalize()
}

// ------------------------------------------------------------------------------------------------ tube sweep
/// A radius along a path: one, one a point, or by the share of the points passed (0..1).
#[derive(Clone, Copy)]
pub enum Radius<'a> {
    One(f64),
    Each(&'a [f64]),
    Of(&'a dyn Fn(f64) -> f64),
}
impl From<f64> for Radius<'_> {
    fn from(r: f64) -> Self {
        Radius::One(r)
    }
}
impl<'a> From<&'a [f64]> for Radius<'a> {
    fn from(r: &'a [f64]) -> Self {
        Radius::Each(r)
    }
}

/// How a tube ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    /// A flat disc with vertices of its own, so the rim stays crisp.
    Flat,
    Round,
    None,
}

/// What [`bm_tube`] takes beside the path and the radius.
#[derive(Clone, Copy, Debug)]
pub struct Tube {
    pub sides: usize,
    pub mat: u16,
    pub cap: [Cap; 2],
    /// A ring: no caps.
    pub closed: bool,
    /// The ellipse's factors along the frame's normal (`up` made perpendicular to the path) and across.
    pub profile: [f64; 2],
    pub up: DVec3,
    pub smooth: bool,
    /// u: metres along the path, v: metres around it.
    pub uv: bool,
    pub phase: f64,
}
impl Default for Tube {
    fn default() -> Self {
        Tube {
            sides: 12, mat: 0, cap: [Cap::Flat; 2], closed: false, profile: [1.0; 2], up: DVec3::Z, smooth: true, uv: true, phase: 0.0,
        }
    }
}

/// Sweeps an elliptical circle along a dense, smooth polyline, its frames turning as little as they can. The rings, each
/// the first of its `sides` vertices.
pub fn bm_tube<'a>(bm: &mut Poly, pts: &[DVec3], radius: impl Into<Radius<'a>>, o: Tube) -> Vec<Range<u32>> {
    let share = |i: usize| i as f64 / pts.len().saturating_sub(1).max(1) as f64;
    let mut rad: Vec<f64> = match radius.into() {
        Radius::One(r) => vec![r; pts.len()],
        Radius::Each(r) => r.to_vec(),
        Radius::Of(f) => (0..pts.len()).map(|i| f(share(i))).collect(),
    };
    let mut pts = pts.to_vec();
    let cap = if o.closed { [Cap::None; 2] } else { o.cap };
    // round caps: the path goes on with shrinking rings
    const ROLL: [f64; 3] = [30.0, 60.0, 80.0];
    if pts.len() > 1 {
        let last = pts.len() - 1;
        let (start, t0, r0) = (pts[0], (pts[0] - pts[1]).normalize_or_zero(), rad[0]);
        let (end, t1, r1) = (pts[last], (pts[last] - pts[last - 1]).normalize_or_zero(), rad[last]);
        if cap[0] == Cap::Round {
            for f in ROLL.map(f64::to_radians) {
                pts.insert(0, start + t0 * r0 * f.sin());
                rad.insert(0, r0 * f.cos());
            }
        }
        if cap[1] == Cap::Round {
            for f in ROLL.map(f64::to_radians) {
                pts.push(end + t1 * r1 * f.sin());
                rad.push(r1 * f.cos());
            }
        }
    }
    let n = pts.len();
    let turn = |i: usize| match o.closed {
        true => pts[(i + 1) % n] - pts[(i + n - 1) % n],
        false => pts[(i + 1).min(n - 1)] - pts[i.saturating_sub(1)],
    };
    let along: Vec<DVec3> = (0..n).map(|i| turn(i).normalize_or_zero()).collect();
    let square = |v: DVec3, t: DVec3, least: f64| {
        let p = v - t * v.dot(t);
        if p.length() > least { p.normalize() } else { perp(t) }
    };
    let mut normals = vec![square(o.up, along[0], 1e-6)];
    for t in &along[1..] {
        normals.push(square(normals[normals.len() - 1], *t, 1e-8));
    }
    if o.closed {
        // what is left of the twist is spread, so the ring closes without a seam
        let (n0, t0) = (normals[0], along[0]);
        let last = normals[n - 1];
        let e = (last - t0 * last.dot(t0)).normalize_or_zero();
        let left = e.cross(n0).dot(t0).atan2(e.dot(n0));
        for (i, (v, t)) in normals.iter_mut().zip(&along).enumerate() {
            *v = DQuat::from_axis_angle(*t, left * i as f64 / n as f64) * *v;
        }
    }

    let [a, b] = o.profile;
    let sides = o.sides as u32;
    let mut rings: Vec<Range<u32>> = Vec::with_capacity(n);
    for i in 0..n {
        let (u, v) = (normals[i], along[i].cross(normals[i]));
        let first = bm.v.len() as u32;
        bm.v.extend((0..sides).map(|j| {
            let (s, c) = (o.phase + TAU * j as f64 / sides as f64).sin_cos();
            pts[i] + u * (c * rad[i] * a) + v * (s * rad[i] * b)
        }));
        rings.push(first..first + sides);
    }
    let mut s = Vec::with_capacity(n + 1);
    s.push(0.0);
    for w in pts.windows(2) {
        s.push(s[s.len() - 1] + w[0].distance(w[1]));
    }
    s.push(s[n - 1] + pts[0].distance(pts[n - 1]));
    let girth = |i: usize| TAU * rad[i] * 0.5 * (a + b);
    for i in 0..if o.closed { n } else { n - 1 } {
        let i2 = (i + 1) % n;
        let (r, q) = (rings[i].start, rings[i2].start);
        for j in 0..sides {
            let j2 = (j + 1) % sides;
            let f = bm.face(&[r + j, r + j2, q + j2, q + j], o.mat, o.smooth);
            if o.uv {
                let (v0, v1) = (j as f64 / sides as f64, (j + 1) as f64 / sides as f64);
                bm.uv_mut(f).copy_from_slice(&[
                    DVec2::new(s[i], v0 * girth(i)), DVec2::new(s[i], v1 * girth(i)),
                    DVec2::new(s[i + 1], v1 * girth(i2)), DVec2::new(s[i + 1], v0 * girth(i2)),
                ]);
            }
        }
    }
    for (end, ring, kind) in [(false, &rings[0], cap[0]), (true, &rings[n - 1], cap[1])] {
        if kind == Cap::None {
            continue;
        }
        let first = bm.v.len() as u32;
        bm.v.extend_from_within(ring.start as usize..ring.end as usize);
        let corners: Vec<u32> = if end { (first..first + sides).collect() } else { (first..first + sides).rev().collect() };
        let f = bm.face(&corners, o.mat, false);
        if o.uv {
            let own = &bm.v[first as usize..];
            let c = own.iter().sum::<DVec3>() / sides as f64;
            let r = own.iter().map(|p| p.distance(c)).fold(0.0, f64::max);
            let r = if r > 0.0 { r } else { 1e-6 };
            let uv: Vec<DVec2> = corners.iter().map(|&i| {
                let d = bm.v[i as usize] - c;
                DVec2::new(0.5 + 0.5 * d.x / r, 0.5 + 0.5 * d.y / r)
            }).collect();
            bm.uv_mut(f).copy_from_slice(&uv);
        }
    }
    rings
}

// ------------------------------------------------------------------------------------------------ lathe
/// What [`bm_lathe`] takes beside the profile.
#[derive(Clone, Copy, Debug)]
pub struct Lathe<'a> {
    pub segs: usize,
    pub mat: u16,
    pub smooth: bool,
    pub phase: f64,
    pub center: DVec3,
    /// u: the share of a turn, v: metres along the profile.
    pub uv: bool,
    /// (the first profile point, its material): from each on.
    pub mat_ranges: &'a [(usize, u16)],
}
impl Default for Lathe<'_> {
    fn default() -> Self {
        Lathe { segs: 48, mat: 0, smooth: true, phase: 0.0, center: DVec3::ZERO, uv: true, mat_ranges: &[] }
    }
}

/// Revolves a profile [(r, z)] about Z: walked bottom to top it faces out; over the lip and down the inside makes a
/// vessel. r = 0 is one vertex; a point given twice is a hard crease. The rings, as [`bm_tube`]'s.
pub fn bm_lathe(bm: &mut Poly, prof: &[DVec2], o: Lathe) -> Vec<Range<u32>> {
    let n = o.segs as u32;
    let rings: Vec<Range<u32>> = prof.iter().map(|p| {
        let first = bm.v.len() as u32;
        if p.x.abs() < 1e-9 {
            bm.v.push(o.center + DVec3::new(0.0, 0.0, p.y));
        } else {
            bm.v.extend((0..n).map(|j| {
                let (s, c) = (o.phase + TAU * j as f64 / n as f64).sin_cos();
                o.center + DVec3::new(p.x * c, p.x * s, p.y)
            }));
        }
        first..bm.v.len() as u32
    }).collect();
    let mut v = Vec::with_capacity(prof.len());
    v.push(0.0);
    for w in prof.windows(2) {
        v.push(v[v.len() - 1] + w[0].distance(w[1]));
    }
    for i in 0..prof.len() - 1 {
        let (p, q) = (prof[i], prof[i + 1]);
        if (p.x - q.x).abs() < 1e-9 && (p.y - q.y).abs() < 1e-9 {
            continue;
        }
        let mat = o.mat_ranges.iter().rfind(|r| i >= r.0).map_or(o.mat, |r| r.1);
        let (a, b) = (rings[i].start, rings[i + 1].start);
        let u = |x: f64| x / n as f64;
        for j in 0..n {
            let (j2, x) = ((j + 1) % n, j as f64);
            let (corners, uv): (&[u32], &[DVec2]) = match (rings[i].len(), rings[i + 1].len()) {
                (1, 1) => continue,
                (1, _) => (&[a, b + j2, b + j], &[DVec2::new(u(x + 0.5), v[i]), DVec2::new(u(x + 1.0), v[i + 1]), DVec2::new(u(x), v[i + 1])]),
                (_, 1) => (&[a + j, a + j2, b], &[DVec2::new(u(x), v[i]), DVec2::new(u(x + 1.0), v[i]), DVec2::new(u(x + 0.5), v[i + 1])]),
                _ => (&[a + j, a + j2, b + j2, b + j], &[
                    DVec2::new(u(x), v[i]), DVec2::new(u(x + 1.0), v[i]), DVec2::new(u(x + 1.0), v[i + 1]), DVec2::new(u(x), v[i + 1]),
                ]),
            };
            let f = bm.face(corners, mat, o.smooth);
            if o.uv {
                bm.uv_mut(f).copy_from_slice(uv);
            }
        }
    }
    rings
}

// ------------------------------------------------------------------------------------------------ the rest
/// One quad, counter-clockwise from the side it faces.
pub fn bm_quad(bm: &mut Poly, p: [DVec3; 4], mat: u16, smooth: bool, uvs: Option<[[f64; 2]; 4]>) -> usize {
    let first = bm.v.len() as u32;
    bm.v.extend(p);
    let f = bm.face(&[first, first + 1, first + 2, first + 3], mat, smooth);
    if let Some(uv) = uvs {
        bm.uv_mut(f).copy_from_slice(&uv.map(DVec2::from));
    }
    f
}

/// Moves some of the vertices.
pub fn bm_transform(bm: &mut Poly, verts: Range<u32>, m: DMat4) {
    bm.v[verts.start as usize..verts.end as usize].iter_mut().for_each(|p| *p = m.transform_point3(*p));
}

/// Copies all of `src` in, moved by `m`, its materials numbered from `mat_offset`; its vertices there.
pub fn bm_append(dst: &mut Poly, src: &Poly, m: Option<DMat4>, mat_offset: u16) -> Range<u32> {
    let (v, f) = (dst.v.len() as u32, dst.mat.len());
    dst.append(src);
    let new = v..dst.v.len() as u32;
    if let Some(m) = m {
        bm_transform(dst, new.clone(), m);
    }
    dst.mat[f..].iter_mut().for_each(|x| *x += mat_offset);
    new
}

/// A sphere with its poles on Z, smooth.
pub fn bm_uv_sphere(bm: &mut Poly, r: f64, loc: DVec3, seg: usize, rings: usize, mat: u16, scale: DVec3) -> Range<u32> {
    let s = create_uvsphere(seg, rings, r).scale(scale).translate(loc).with_mat(mat).shaded(true);
    bm_append(bm, &s, None, 0)
}

/// A box about `loc`, turned by `rot_z` radians about its middle.
pub fn bm_box(bm: &mut Poly, size: DVec3, loc: DVec3, mat: u16, rot_z: f64, smooth: bool) -> Range<u32> {
    let b = create_cube(1.0).scale(size).transform(glam::DMat3::from_rotation_z(rot_z), loc).with_mat(mat).shaded(smooth);
    bm_append(bm, &b, None, 0)
}

// ------------------------------------------------------------------------------------------------ colours, card
/// [`crate::Kit::mats`]
pub(crate) fn mats(k: &Kit, slots: &Table) -> Result<mk_mat::kit::Kit> {
    let given = slots.tab().iter().filter_map(|(n, v)| Some((n.clone(), v.as_str()?.to_owned()))).collect();
    let mut m = mk_mat::kit::Kit::new(&k.name, k.name_of(k.root), given, k.clock.rate())?;
    m.frame = k.clock.frame as f64;
    m.props = Arc::new(RwLock::new(k.sc[k.root].custom.0.iter().filter_map(|(n, v)| Some((n.as_str().to_owned(), v.as_f64()?))).collect()));
    Ok(m)
}

/// The size (x, y, z in metres) of the prop's meshes and curves in the root's frame, without its colliders.
pub fn size(k: &mut Kit) -> [f64; 3] {
    // what was moved or turned since the last update counts where it stands now
    k.sc.update().unwrap_or_else(|e| panic!("{e:#}"));
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for o in k.sc.made::<mk_scene::Object>() {
        let x = &k.sc[o];
        let shape = matches!(x.kind.as_str(), "MESH" | "CURVE");
        if !shape || x.custom.0.get("mk_collider").and_then(Val::as_bool) == Some(true) || !under_root(k, o) {
            continue;
        }
        let m = k.in_root(o);
        let [a, b] = k.bounds(o);
        for i in 0..8 {
            let c = DVec3::new(if i & 1 == 0 { a.x } else { b.x }, if i & 2 == 0 { a.y } else { b.y }, if i & 4 == 0 { a.z } else { b.z });
            let p = m.transform_point3(c);
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    if lo.x > hi.x { [0.0; 3] } else { (hi - lo).to_array().map(|v| py_round(v, 4)) }
}

fn under_root(k: &Kit, mut o: crate::Obj) -> bool {
    while let Some(p) = k.sc.parent(o) {
        if p == k.root {
            return true;
        }
        o = p;
    }
    false
}

/// What [`card`] says beside the size and the colours.
pub struct Said {
    pub usage: Value,
    pub colliders: Value,
    pub origin: &'static str,
    pub front: &'static str,
    pub size: Option<[f64; 3]>,
}
impl Default for Said {
    fn default() -> Self {
        Said { usage: json!({}), colliders: json!([]), origin: "floor_center", front: "-Y", size: None }
    }
}

/// The card of a prop: its size, the palette slots its colours came from, what is `said`, and `extra`'s keys.
pub fn card(k: &mut Kit, m: &mk_mat::kit::Kit, said: Said, extra: Value) -> Card {
    let size = said.size.unwrap_or_else(|| size(k));
    let mut c = json!({
        "size": size, "origin": said.origin, "front": said.front, "slots": m.colors.resolved(), "use": said.usage,
        "colliders": said.colliders,
    });
    if let (Value::Object(c), Value::Object(e)) = (&mut c, extra) {
        c.extend(e);
    }
    c
}
