//! Placement: where a prop's footprint lands on a surface.
//!
//! - [`Surface`]: a flat face props can stand or hang on, with a right-handed frame (u, v, n) in the world: a horizontal
//!   floor (a rest plane of a prop or a set's floor; n up, rectangle or disc), a vertical wall (n points into the room, u to
//!   the right as seen from the room, v up) or a 1-D edge (u along a segment). Surface coordinates (u, v) are metres from
//!   its centre.
//! - [`Footprint`]: a prop's local bounds, its `front` axis and flags. On a floor its plan rectangle is what lands on the
//!   surface and the bounds' lowest point rests on it; on a wall its width and height land on the surface, the prop faces
//!   out of the wall with its back (the bounds' +Y side) on the wall's plane (a prop whose card origin is a wall origin has
//!   its ORIGIN on the plane instead).
//! - [`Prism`]: what an already placed prop occupies: an oriented plan rectangle and a height interval, one per height LAYER
//!   of the prop (a chair is wide at the seat and only a backrest above it), so a mug can stand under a lamp's shade. A new
//!   prop is blocked by another when a layer's plan rectangle comes closer than `clear` while their heights overlap (resting
//!   on top of something is not overlapping); a `flat` prop (a rug) never blocks, and an `avoid` entry blocks whatever the
//!   heights.
//! - [`Rule`]: what the project asked for.
//!
//! Everything is deterministic: candidates come in a fixed order and random choices use numpy's seeded stream. An error says
//! what could not be satisfied, in metres and millimetres, and which prop is in the way.
//!
//! Yaw is a turn about +Z (radians here, degrees at the rule's level) of the prop's own frame: yaw 0 leaves its local -Y axis
//! (the usual front) pointing along the surface's -v direction, +90 degrees turns it toward +u. Yaws in a rule are relative
//! to the surface's frame, so a prop placed on a rotated desk follows it. Grade A for the choices, B for the poses.

use crate::nums::{Table, floats, have, square, vec3};
use anyhow::{Result, anyhow, bail};
use glam::{DMat2, DMat4, DVec2, DVec3};
use mk_base::np::{linspace, py_mod, py_round, searchsorted_right};
use mk_base::pyjson::Repr;
use mk_base::rng::Rng;
use serde_json::{Value, json};
use std::f64::consts::PI;

/// |n.z| at or above this: a floor-like surface; below: a wall (which must be vertical).
const HORIZONTAL: f64 = 0.7;
/// Height overlap (m) that still counts as one thing resting on the other.
const FLAT_EPS: f64 = 2.0e-3;
const TOL: f64 = 1.0e-9;
/// Degrees between the bearings a near rule tries.
const RING_STEP: f64 = 15.0;

// ========================================================================================================== rectangles

/// An angle (rad) in (-pi, pi].
pub fn wrap(a: f64) -> f64 {
    PI - py_mod(PI - a, 2.0 * PI)
}

/// The plan direction a local -Y axis points along after turning by `yaw`.
pub fn heading(yaw: f64) -> DVec2 {
    DVec2::new(yaw.sin(), -yaw.cos())
}

/// The local axis a person faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Front {
    #[default]
    BackY,
    Y,
    BackX,
    X,
}

impl Front {
    pub fn read(name: &str) -> Result<Front> {
        Ok(match name {
            "-Y" => Front::BackY,
            "+Y" => Front::Y,
            "-X" => Front::BackX,
            "+X" => Front::X,
            _ => bail!("front {} is not one of ['+X', '+Y', '-X', '-Y']", name.repr()),
        })
    }
}

/// The yaw that turns the prop's front axis toward the plan direction `to`.
pub fn yaw_for(to: DVec2, front: Front) -> f64 {
    let own = match front {
        Front::BackY => f64::atan2(-1.0, 0.0),
        Front::Y => f64::atan2(1.0, 0.0),
        Front::BackX => PI,
        Front::X => 0.0,
    };
    wrap(to.y.atan2(to.x) - own)
}

/// An oriented rectangle in a plane: its centre, half sizes along its own axes, its turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub centre: DVec2,
    pub half: DVec2,
    pub yaw: f64,
}

impl Rect {
    fn axes(&self) -> [DVec2; 2] {
        let (s, c) = self.yaw.sin_cos();
        [DVec2::new(c, s), DVec2::new(-s, c)]
    }

    fn corners(&self) -> [DVec2; 4] {
        let [x, y] = self.axes();
        let (x, y) = (x * self.half.x, y * self.half.y);
        let c = self.centre;
        [c - x - y, c + x - y, c + x + y, c - x + y]
    }
}

fn point_segment(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.dot(ab).max(1e-300)).clamp(0.0, 1.0);
    (p - (a + t * ab)).length()
}

fn range(p: impl IntoIterator<Item = f64>) -> (f64, f64) {
    p.into_iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)))
}

/// The signed distance between two rectangles: the gap when they are apart (0 touching), minus the depth of the overlap
/// (the shortest move that separates them) when they intersect.
pub fn gap(a: &Rect, b: &Rect) -> f64 {
    let (ca, cb) = (a.corners(), b.corners());
    let mut depth = f64::INFINITY;
    for axis in a.axes().into_iter().chain(b.axes()) {
        let ((a0, a1), (b0, b1)) = (range(ca.map(|c| c.dot(axis))), range(cb.map(|c| c.dot(axis))));
        depth = depth.min(a1 - b0).min(b1 - a0);
    }
    if depth > 0.0 {
        return -depth;
    }
    let mut best = f64::INFINITY;
    for (p, q) in [(&ca, &cb), (&cb, &ca)] {
        for i in 0..4 {
            for p in p {
                best = best.min(point_segment(*p, q[i], q[(i + 1) % 4]));
            }
        }
    }
    best
}

/// The signed distance from the rectangle to a point (inside: minus the depth to the nearest side).
pub fn gap_to_point(rect: &Rect, p: DVec2) -> f64 {
    let [x, y] = rect.axes();
    let d = p - rect.centre;
    let (dx, dy) = (d.dot(x).abs() - rect.half.x, d.dot(y).abs() - rect.half.y);
    if dx <= 0.0 && dy <= 0.0 { dx.max(dy) } else { dx.max(0.0).hypot(dy.max(0.0)) }
}

/// What a placed prop occupies: its plan rectangle and height interval in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct Prism {
    pub name: String,
    pub rect: Rect,
    pub z0: f64,
    pub z1: f64,
    pub flat: bool,
}

impl Prism {
    /// Do the two share heights (one resting on the other does not count), neither being flat?
    fn meets(&self, o: &Prism) -> bool {
        !(self.flat || o.flat) && self.z1.min(o.z1) - self.z0.max(o.z0) > FLAT_EPS
    }
}

/// A slice of a prop's heights and its plan box there, in the prop's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub z0: f64,
    pub z1: f64,
    pub lo: DVec2,
    pub hi: DVec2,
}

/// The matrix's columns' lengths and its turn about Z when it stands upright.
fn upright(world: &DMat4) -> (DVec3, Option<f64>) {
    let (x, y, z) = (world.x_axis, world.y_axis, world.z_axis);
    let size = DVec3::new(x.truncate().length(), y.truncate().length(), z.truncate().length());
    let tilt = x.z.abs() + y.z.abs() + z.x.abs() + z.y.abs();
    (size, (tilt < 1e-6 * size.x.max(1.0)).then(|| x.y.atan2(x.x)))
}

/// The prism of a prop with local bounds lo..hi and world matrix `world`. A turn about Z is exact; a tilted prop gets the
/// axis-aligned hull of its bounds.
pub fn prism_of(name: &str, lo: DVec3, hi: DVec3, world: &DMat4, flat: bool) -> Prism {
    let (size, yaw) = upright(world);
    let corners = corners(lo, hi).map(|c| world.transform_point3(c));
    let (z0, z1) = range(corners.map(|c| c.z));
    let rect = match yaw {
        Some(yaw) => {
            let mid = (lo + hi) / 2.0;
            let c = world.x_axis * mid.x + world.y_axis * mid.y + world.w_axis;
            Rect { centre: c.truncate().truncate(), half: ((hi - lo) / 2.0 * size).truncate(), yaw }
        }
        None => {
            let ((x0, x1), (y0, y1)) = (range(corners.map(|c| c.x)), range(corners.map(|c| c.y)));
            let (a, b) = (DVec2::new(x0, y0), DVec2::new(x1, y1));
            Rect { centre: (a + b) / 2.0, half: (b - a) / 2.0, yaw: 0.0 }
        }
    };
    Prism { name: name.to_owned(), rect, z0, z1, flat }
}

fn corners(lo: DVec3, hi: DVec3) -> [DVec3; 8] {
    std::array::from_fn(|i| {
        let pick = |bit: usize, a: f64, b: f64| if i >> bit & 1 == 1 { b } else { a };
        DVec3::new(pick(2, lo.x, hi.x), pick(1, lo.y, hi.y), pick(0, lo.z, hi.z))
    })
}

/// The prisms of a placed prop: one per height layer when it stands upright, else the single prism of its bounds.
pub fn prisms_of(name: &str, lo: DVec3, hi: DVec3, world: &DMat4, flat: bool, layers: &[Layer]) -> Vec<Prism> {
    let (size, Some(yaw)) = upright(world) else { return vec![prism_of(name, lo, hi, world, flat)] };
    if layers.is_empty() {
        return vec![prism_of(name, lo, hi, world, flat)];
    }
    let turn = DMat2::from_cols(world.x_axis.truncate().truncate(), world.y_axis.truncate().truncate());
    let at = world.w_axis;
    layers
        .iter()
        .map(|l| Prism {
            name: name.to_owned(),
            rect: Rect {
                centre: at.truncate().truncate() + turn * ((l.lo + l.hi) / 2.0),
                half: (l.hi - l.lo) / 2.0 * size.truncate(),
                yaw,
            },
            z0: at.z + l.z0 * size.z,
            z1: at.z + l.z1 * size.z,
            flat,
        })
        .collect()
}

/// How a prop's heights are cut: slices of about `step` metres, at most `most`, neighbours whose boxes differ by less than
/// `merge` joined.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub step: f64,
    pub most: usize,
    pub merge: f64,
}

impl Default for Cut {
    fn default() -> Self {
        Cut { step: 0.05, most: 10, merge: 0.005 }
    }
}

fn slices(z: (f64, f64), cut: &Cut) -> Vec<f64> {
    let n = ((z.1 - z.0) / cut.step).ceil().clamp(1.0, cut.most as f64) as usize;
    linspace(z.0, z.1, n + 1)
}

type Plan = (DVec2, DVec2);
const EMPTY: Plan = (DVec2::INFINITY, DVec2::NEG_INFINITY);

fn grow(b: &mut Plan, p: DVec2) {
    *b = (b.0.min(p), b.1.max(p));
}

/// Layers from each slice's plan box (an empty slice is skipped); the last layer reaches the top.
fn joined(edges: &[f64], boxes: &[Plan], merge: f64) -> Vec<Layer> {
    let mut out: Vec<Layer> = Vec::new();
    for (i, &(lo, hi)) in boxes.iter().enumerate().filter(|(_, b)| b.0.x <= b.1.x) {
        let near = |a: DVec2, b: DVec2| (a - b).abs().max_element() < merge;
        match out.last_mut() {
            Some(l) if near(l.lo, lo) && near(l.hi, hi) => {
                *l = Layer { z0: l.z0, z1: edges[i + 1], lo: l.lo.min(lo), hi: l.hi.max(hi) };
            }
            _ => out.push(Layer { z0: edges[i], z1: edges[i + 1], lo, hi }),
        }
    }
    if let Some(l) = out.last_mut() {
        l.z1 = edges[edges.len() - 1];
    }
    out
}

/// Height layers of a point cloud in a prop's frame: the z range is cut into slices and every slice gets the plan bounding
/// box of its points. Surfaces are better given as triangles ([`layers_of_triangles`]).
pub fn layers_of_points(points: &[DVec3], cut: &Cut) -> Vec<Layer> {
    layers_of_triangles(&[], points, cut)
}

/// Height layers of triangles and loose points, exact: every slice gets the plan bounding box of the parts of the triangles
/// inside it (each triangle clipped to the slice: its corners in it and where its edges cross the slice's top and bottom)
/// and of the points in it. No sampling, so a face many metres across costs what a small one does.
pub fn layers_of_triangles(tris: &[[DVec3; 3]], points: &[DVec3], cut: &Cut) -> Vec<Layer> {
    if tris.is_empty() && points.is_empty() {
        return Vec::new();
    }
    let edges = slices(range(tris.iter().flatten().chain(points).map(|p| p.z)), cut);
    let n = edges.len() - 1;
    let mut boxes = vec![EMPTY; n];
    for p in points {
        let i = searchsorted_right(&edges, p.z).saturating_sub(1).min(n - 1);
        grow(&mut boxes[i], p.truncate());
    }
    for t in tris {
        let (lo, hi) = range(t.map(|p| p.z));
        let mut plan = EMPTY;
        t.iter().for_each(|p| grow(&mut plan, p.truncate()));
        // the slices the triangle reaches into, their edges included
        for i in edges[1..].partition_point(|e| *e < lo)..n.min(edges.partition_point(|e| *e <= hi)) {
            if boxes[i].0.cmple(plan.0).all() && plan.1.cmple(boxes[i].1).all() {
                continue; // no part of it can widen the box: so it is for nearly every triangle of a dense mesh
            }
            let (za, zb) = (edges[i], edges[i + 1]);
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                if za <= a.z && a.z <= zb {
                    grow(&mut boxes[i], a.truncate());
                }
                let dz = b.z - a.z;
                if dz == 0.0 {
                    continue; // a level edge crosses no plane: its corners are counted above
                }
                for zp in [za, zb] {
                    let s = (zp - a.z) / dz;
                    if (0.0..=1.0).contains(&s) {
                        grow(&mut boxes[i], a.truncate() + s * (b.truncate() - a.truncate()));
                    }
                }
            }
        }
    }
    joined(&edges, &boxes, cut.merge)
}

// ============================================================================================================ surfaces

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Half extents along u and v.
    Rect(DVec2),
    Disc(f64),
    /// Half the length.
    Edge(f64),
}

/// A face props land on: its centre and its frame in the world.
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub name: String,
    pub wall: bool,
    pub origin: DVec3,
    pub u: DVec3,
    pub v: DVec3,
    pub n: DVec3,
    pub shape: Shape,
}

impl Surface {
    /// The turn of its u axis about Z.
    pub fn angle(&self) -> f64 {
        self.u.y.atan2(self.u.x)
    }

    fn edge(&self) -> bool {
        matches!(self.shape, Shape::Edge(_))
    }

    /// The largest half extent.
    fn half(&self) -> f64 {
        match self.shape {
            Shape::Rect(h) => h.max_element(),
            Shape::Disc(r) | Shape::Edge(r) => r,
        }
    }
}

fn unit(v: DVec3) -> Result<DVec3> {
    let n = v.length();
    if n < 1e-12 {
        bail!("a direction of zero length");
    }
    Ok(v / n)
}

/// A surface from a card entry and its owner's world matrix: a `use.rest` plane ({center, normal, size [w, d] | radius, u?})
/// or edge ({type: edge, a, b, normal}), or a `use.surface` panel ({center, normal, up, size [w, h]}). `bounds` are the
/// owner's, used for a plane without size.
pub fn surface_from_entry(name: &str, entry: &Table, world: &DMat4, bounds: Option<(DVec3, DVec3)>) -> Result<Surface> {
    let turn = |v: DVec3| {
        let col = |c: glam::DVec4| c.truncate() / c.truncate().length().max(1e-12);
        col(world.x_axis) * v.x + col(world.y_axis) * v.y + col(world.z_axis) * v.z
    };
    let get = |k: &str, d: DVec3| entry.get(k).map_or(Ok(d), vec3).map_err(|e| anyhow!("{name}: {k} = {e}"));
    let pt = |p: DVec3| world.transform_point3(p);
    let made = |wall, origin, u, v, n, shape| Ok(Surface { name: name.to_owned(), wall, origin, u, v, n, shape });
    let n = unit(turn(get("normal", DVec3::Z)?))?;
    if entry.get("type").is_some_and(|t| t == "edge") {
        let end = |k: &str| have(entry, k).ok_or_else(|| anyhow!("{name}: an edge needs `a` and `b`")).and_then(vec3).map(pt);
        let (a, b) = (end("a")?, end("b")?);
        if (b - a).length() < 1e-9 {
            bail!("{name}: an edge of zero length");
        }
        let u = unit(b - a)?;
        return made(false, (a + b) / 2.0, u, unit(n.cross(u))?, n, Shape::Edge((b - a).length() / 2.0));
    }
    let center = pt(get("center", DVec3::ZERO)?);
    let size = match have(entry, "size") {
        None => None,
        Some(v) => match floats(v)?[..] {
            [w, h, ..] => Some(DVec2::new(w, h) / 2.0),
            _ => bail!("{name}: size = {}: [w, h]", v.repr()),
        },
    };
    if n.z.abs() >= HORIZONTAL {
        if n.z < 0.0 {
            bail!("{name}: faces down (a ceiling): props stand on floors and hang on walls");
        }
        if n.z < 0.999 {
            let deg = n.z.min(1.0).acos().to_degrees();
            bail!("{name}: tilted by {deg:.0} deg: placement needs a horizontal plane or a vertical wall");
        }
        let u = unit(square(turn(get("u", DVec3::X)?), n))?;
        let v = n.cross(u);
        if let Some(r) = have(entry, "radius") {
            return made(false, center, u, v, n, Shape::Disc(crate::nums::float(r)?));
        }
        if let Some(half) = size {
            return made(false, center, u, v, n, Shape::Rect(half));
        }
        let Some((lo, hi)) = bounds else {
            bail!("{name}: the plane has neither a `size` nor a `radius` (give one in the card or card_extra)");
        };
        let c = pt((lo + hi) / 2.0).with_z(center.z);
        return made(false, c, u, v, n, Shape::Rect((hi - lo).truncate() / 2.0));
    }
    if n.z.abs() > 0.05 {
        let deg = n.z.abs().asin().to_degrees();
        bail!("{name}: tilted by {deg:.0} deg from vertical: placement needs a horizontal plane or a vertical wall");
    }
    let n = unit(DVec3::new(n.x, n.y, 0.0))?;
    let half = size.ok_or_else(|| anyhow!("{name}: a wall needs a `size` [w, h]"))?;
    made(true, center, DVec3::Z.cross(n), DVec3::Z, n, Shape::Rect(half))
}

// ========================================================================================================== footprints

/// A prop's local bounds and how it stands.
#[derive(Clone, Debug, PartialEq)]
pub struct Footprint {
    pub name: String,
    pub lo: DVec3,
    pub hi: DVec3,
    pub front: Front,
    /// Others may overlap it: a rug.
    pub flat: bool,
    /// Its origin lies on the wall's plane when hung.
    pub wall_origin: bool,
    /// None: the whole bounds.
    pub layers: Vec<Layer>,
}

/// The local bounds a card's `size` implies when nothing was measured: `floor_center` (the centre of the footprint, bottom
/// at z = 0; the default), `center` (centred on the origin) or `wall_*` (hung on a wall: centred across, the body in front
/// of the wall's plane, i.e. toward -Y).
pub fn bounds_from_size(size: DVec3, origin: &str) -> (DVec3, DVec3) {
    let h = size / 2.0;
    if origin.starts_with("wall") {
        (DVec3::new(-h.x, -size.y, -h.z), DVec3::new(h.x, 0.0, h.z))
    } else if origin == "center" {
        (-h, h)
    } else {
        (DVec3::new(-h.x, -h.y, 0.0), DVec3::new(h.x, h.y, size.z))
    }
}

/// A footprint put on a surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    /// The prop's origin and turn in the world.
    pub origin: DVec3,
    pub yaw: f64,
    pub prism: Prism,
    /// The footprint's corners and centre in the surface's (u, v).
    pub corners: [DVec2; 4],
    pub uv: DVec2,
    /// The prism of each height layer (what blocks others).
    pub layers: Vec<Prism>,
}

/// The pose of `fp` with its footprint centred at `at` (u, v) on `surface`, turned by the world yaw `yaw`; on a wall the yaw
/// is ignored and the prop faces out of it.
pub fn pose_on(surface: &Surface, fp: &Footprint, at: DVec2, yaw: f64) -> Pose {
    let (lo, hi) = (fp.lo, fp.hi);
    let (mid, half) = ((lo + hi).truncate() / 2.0, (hi - lo).truncate() / 2.0);
    let Surface { origin: o, u, v, n, .. } = *surface;
    let yaw = if surface.wall { yaw_for(n.truncate(), fp.front) } else { yaw };
    let (s, c) = yaw.sin_cos();
    let turn = DMat2::from_cols(DVec2::new(c, s), DVec2::new(-s, c));
    let (origin, rect, corners, z);
    if surface.wall {
        // the origin on the plane at the surface's centre, the box measured there, then slid to its place
        let box_at = self::corners(lo, hi).map(|p| (turn * p.truncate()).extend(p.z));
        let ((u0, u1), (v0, v1)) = (range(box_at.map(|p| p.dot(u))), range(box_at.map(|p| p.dot(v))));
        let back = if fp.wall_origin { 0.0 } else { -range(box_at.map(|p| p.dot(n))).0 };
        let shift = (at.x - (u0 + u1) / 2.0) * u + (at.y - (v0 + v1) / 2.0) * v + back * n;
        origin = o + shift;
        rect = Rect { centre: origin.truncate() + turn * mid, half, yaw };
        let h = DVec2::new(u1 - u0, v1 - v0) / 2.0;
        corners = [at - h, at + DVec2::new(h.x, -h.y), at + h, at + DVec2::new(-h.x, h.y)];
        z = (origin.z + lo.z, origin.z + hi.z);
    } else {
        let centre = (o + u * at.x + v * at.y).truncate();
        origin = (centre - turn * mid).extend(o.z - lo.z);
        rect = Rect { centre, half, yaw };
        corners = rect.corners().map(|p| {
            let d = p - o.truncate();
            DVec2::new(d.dot(u.truncate()), d.dot(v.truncate()))
        });
        z = (o.z, o.z + hi.z - lo.z);
    }
    let prism = |rect: Rect, z: (f64, f64)| Prism { name: fp.name.clone(), rect, z0: z.0, z1: z.1, flat: fp.flat };
    let whole = [Layer { z0: lo.z, z1: hi.z, lo: lo.truncate(), hi: hi.truncate() }];
    let layers = if fp.layers.is_empty() { &whole[..] } else { &fp.layers };
    let layers = layers
        .iter()
        .map(|l| {
            let centre = origin.truncate() + turn * ((l.lo + l.hi) / 2.0);
            prism(Rect { centre, half: (l.hi - l.lo) / 2.0, yaw }, (origin.z + l.z0, origin.z + l.z1))
        })
        .collect();
    Pose { origin, yaw, prism: prism(rect, z), corners, uv: at, layers }
}

/// How far inside each side of the surface the footprint is (m; negative = sticking out).
fn side_margins(surface: &Surface, pose: &Pose) -> Vec<(&'static str, f64)> {
    let c = &pose.corners;
    match surface.shape {
        Shape::Disc(r) => vec![("round", r - range(c.map(DVec2::length)).1)],
        Shape::Edge(half) => {
            let mut out = vec![("along", half - pose.uv.x.abs())];
            if pose.uv.y.abs() > 1e-9 {
                out.push(("across", -pose.uv.y.abs()));
            }
            out
        }
        Shape::Rect(half) => {
            let ((x0, x1), (y0, y1)) = (range(c.map(|c| c.x)), range(c.map(|c| c.y)));
            vec![("front", y0 + half.y), ("back", half.y - y1), ("left", x0 + half.x), ("right", half.x - x1)]
        }
    }
}

/// The smallest margin and its side, the first of equal ones.
fn worst_margin(surface: &Surface, pose: &Pose) -> (&'static str, f64) {
    side_margins(surface, pose).into_iter().reduce(|a, b| if b.1 < a.1 { b } else { a }).unwrap()
}

/// The smallest margin between the footprint and the surface's boundary (m; negative = sticking out).
pub fn edge_margin(surface: &Surface, pose: &Pose) -> f64 {
    worst_margin(surface, pose).1
}

// =============================================================================================================== rules

/// Put the prop `distance` (m between footprints, negative = overlapping that much) from a prop's plan footprint or a point.
#[derive(Clone, Debug, PartialEq)]
pub struct Near {
    pub target: Target,
    pub distance: f64,
    /// Degrees: where around it, measured from the target's front (0 = in front of it, +90 toward its left).
    pub bearing: f64,
    pub target_name: String,
    pub target_yaw: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Rect(Rect),
    Point(DVec2),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Spot {
    Center,
    /// (u, v).
    At(DVec2),
    Near(Near),
    /// Anywhere with the footprint's centre inside the (u, v) rectangle (seeded).
    Region(DVec2, DVec2),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Facing {
    /// Degrees, relative to the surface.
    Yaw(f64),
    /// A world plan point.
    Point(DVec2),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub at: Spot,
    /// None: as the surface stands. On a wall only None.
    pub facing: Option<Facing>,
    /// Surface edges to push against: "front" "back" "left" "right" ("bottom" "top" on a wall).
    pub align: Vec<String>,
    /// The gap (m) to other props and to the surface's edge.
    pub clear: f64,
    /// Props to keep clear of whatever their heights.
    pub avoid: Vec<String>,
    /// The prop that owns the surface: it never blocks what stands on it.
    pub host: String,
    pub seed: i64,
    /// Random candidates tried for a region.
    pub samples: usize,
}

impl Default for Rule {
    fn default() -> Self {
        Rule {
            at: Spot::Center,
            facing: None,
            align: Vec::new(),
            clear: 0.02,
            avoid: Vec::new(),
            host: String::new(),
            seed: 0,
            samples: 400,
        }
    }
}

/// How near a placed prop is to the edge and to the nearest prop (m).
#[derive(Clone, Debug, PartialEq)]
pub struct Clearance {
    pub edge: f64,
    pub prop: Option<(String, f64)>,
}

/// A solved placement and what it came to.
#[derive(Clone, Debug)]
pub struct Placement {
    pub name: String,
    pub pose: Pose,
    pub surface: String,
    pub clearance: Clearance,
    pub tries: usize,
}

impl Placement {
    /// The digest a stage reports: the origin's place in the world, yaw, (u, v), clearances in mm.
    pub fn report(&self) -> Value {
        let round = |v: &[f64]| v.iter().map(|x| py_round(*x, 4)).collect::<Vec<_>>();
        let mm = |m: f64| py_round(m * 1000.0, 1);
        let edge = Some(self.clearance.edge).filter(|e| e.is_finite()).map(mm);
        let near = self.clearance.prop.as_ref().map(|(name, m)| json!({"name": name, "mm": mm(*m)}));
        json!({"on": self.surface, "position": round(&self.pose.origin.to_array()),
               "yaw_deg": py_round(self.pose.yaw.to_degrees(), 2), "uv": round(&self.pose.uv.to_array()),
               "clearance_mm": {"edge": edge, "prop": near}})
    }
}

/// The world yaw for a footprint centred at `at` under `rule`.
fn yaw_of(surface: &Surface, fp: &Footprint, rule: &Rule, at: DVec2) -> Result<f64> {
    if surface.wall {
        return Ok(yaw_for(surface.n.truncate(), fp.front));
    }
    match rule.facing {
        Some(Facing::Point(p)) => {
            let d = p - (surface.origin + surface.u * at.x + surface.v * at.y).truncate();
            if d.length() < 1e-6 {
                let (x, y) = (py_round(p.x, 3).repr(), py_round(p.y, 3).repr());
                bail!("{}: cannot face ({x}, {y}), it is where the prop stands", fp.name);
            }
            Ok(yaw_for(d, fp.front))
        }
        Some(Facing::Yaw(deg)) => Ok(wrap(surface.angle() + deg.to_radians())),
        None => Ok(wrap(surface.angle())),
    }
}

/// The margin (m) the footprint must keep inside the surface: `clear`, none along an edge.
fn need(surface: &Surface, rule: &Rule) -> f64 {
    if surface.edge() { 0.0 } else { rule.clear }
}

fn side(name: &str) -> Option<DVec2> {
    Some(match name {
        "front" | "bottom" => DVec2::NEG_Y,
        "back" | "top" => DVec2::Y,
        "left" => DVec2::NEG_X,
        "right" => DVec2::X,
        _ => return None,
    })
}

/// The footprint pushed against the surface's edges the rule names, `clear` inside them: the coordinate along an aligned
/// axis is replaced, the other one kept.
fn align(surface: &Surface, fp: &Footprint, rule: &Rule, mut at: DVec2) -> Result<DVec2> {
    if rule.align.is_empty() {
        return Ok(at);
    }
    let mut axes: [Option<(&str, DVec2)>; 2] = [None, None];
    for name in &rule.align {
        let Some(d) = side(name) else {
            let have = "['back', 'bottom', 'front', 'left', 'right', 'top']";
            bail!("{}: align {} is not one of {have}", fp.name, name.repr());
        };
        let axis = &mut axes[(d.x == 0.0) as usize];
        if let Some((other, _)) = axis {
            bail!("{}: align {} and {} both claim the same axis", fp.name, name.repr(), other.repr());
        }
        *axis = Some((name, d));
    }
    if surface.edge() {
        bail!("{}: align: the edge {} has no sides", fp.name, surface.name.repr());
    }
    if matches!(surface.shape, Shape::Disc(_)) && axes.iter().flatten().count() > 1 {
        bail!("{}: align: a round surface can be aligned to one side only", fp.name);
    }
    let inside = |at: DVec2| -> Result<bool> {
        let pose = pose_on(surface, fp, at, yaw_of(surface, fp, rule, at)?);
        Ok(edge_margin(surface, &pose) >= need(surface, rule) - TOL)
    };
    for (_, d) in axes.into_iter().flatten() {
        let base = DVec2::new(if d.x != 0.0 { 0.0 } else { at.x }, if d.y != 0.0 { 0.0 } else { at.y });
        at = base; // when the footprint does not fit even here the checks that follow say why
        if !inside(base)? {
            continue;
        }
        let size = fp.hi - fp.lo;
        let (mut lo, mut hi) = (0.0, 2.0 * surface.half() + 1.0 + size.x.max(size.y));
        for _ in 0..80 {
            let mid = (lo + hi) / 2.0;
            if inside(base + d * mid)? { lo = mid } else { hi = mid }
        }
        at = base + d * lo;
    }
    Ok(at)
}

/// Why a pose does not do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Edge,
    Overlap,
    Close,
}

struct Problem {
    kind: Kind,
    who: String,
    text: String,
}

/// What is wrong with a pose (sticking out past an edge, blocked by other props) and its clearance. `exempt` names props
/// that may be overlapped (a near target whose gap the rule controls) unless `avoid` lists them.
fn problems(
    surface: &Surface,
    pose: &Pose,
    others: &[Prism],
    rule: &Rule,
    exempt: &[&str],
) -> (Vec<Problem>, Clearance) {
    let mut out = Vec::new();
    let (worst, margin) = worst_margin(surface, pose);
    let clear = format!("(clear {:.0} mm)", rule.clear * 1000.0);
    if margin < need(surface, rule) - TOL {
        let short = (need(surface, rule) - margin) * 1000.0;
        let name = surface.name.repr();
        let text = match surface.shape {
            Shape::Disc(_) => format!("sticks out of the round {name} by {short:.0} mm {clear}"),
            Shape::Edge(_) if worst == "across" => format!("is off the edge {name}"),
            Shape::Edge(_) => format!("sticks out past the end of the edge {name}"),
            Shape::Rect(_) => {
                let side = match worst {
                    "front" if surface.wall => "bottom",
                    "back" if surface.wall => "top",
                    side => side,
                };
                format!("is {short:.0} mm too close to the {side} edge of {name} {clear}")
            }
        };
        out.push(Problem { kind: Kind::Edge, who: worst.to_owned(), text });
    }
    let mine = if pose.layers.is_empty() { std::slice::from_ref(&pose.prism) } else { &pose.layers };
    let mut hits: Vec<(&str, f64)> = Vec::new();
    let mut nearest: Option<(&str, f64)> = None;
    for o in others {
        let forced = rule.avoid.contains(&o.name);
        if exempt.contains(&o.name.as_str()) && !forced {
            continue;
        }
        for n in mine.iter().filter(|n| forced || n.meets(o)) {
            let bound = (n.rect.centre - o.rect.centre).length() - n.rect.half.length() - o.rect.half.length();
            if bound >= rule.clear.max(nearest.map_or(f64::INFINITY, |n| n.1)) + 1e-9 {
                continue; // too far apart to block or to be the nearest
            }
            let g = gap(&n.rect, &o.rect);
            if nearest.is_none_or(|n| g < n.1) {
                nearest = Some((&o.name, g));
            }
            if g < rule.clear - TOL {
                match hits.iter_mut().find(|h| h.0 == o.name) {
                    Some(h) => h.1 = h.1.min(g),
                    None => hits.push((&o.name, g)),
                }
            }
        }
    }
    for (name, g) in hits {
        let (kind, text) = if g < 0.0 {
            (Kind::Overlap, format!("overlaps {} by {:.0} mm {clear}", name.repr(), -g * 1000.0))
        } else {
            (Kind::Close, format!("is only {:.0} mm from {} {clear}", g * 1000.0, name.repr()))
        };
        out.push(Problem { kind, who: name.to_owned(), text });
    }
    (out, Clearance { edge: margin, prop: nearest.map(|(n, g)| (n.to_owned(), g)) })
}

/// Candidate centres around the near target at the asked distance, nearest the asked bearing first.
fn ring<'a>(
    near: &'a Near,
    rule: &'a Rule,
    surface: &'a Surface,
    fp: &'a Footprint,
    rng: &mut Rng,
) -> impl Iterator<Item = Result<DVec2>> + 'a {
    let mut turns = vec![0.0];
    for k in 1..(180.0 / RING_STEP) as i64 {
        let d = k as f64 * RING_STEP;
        turns.extend(if rng.random() < 0.5 { [d, -d] } else { [-d, d] });
    }
    turns.push(180.0);
    let (centre, own) = match near.target {
        Target::Rect(r) => (r.centre, r.half.max_element()),
        Target::Point(p) => (p, 0.0),
    };
    let size = fp.hi - fp.lo;
    let far = 1.0 + 2.0 * (near.distance.abs() + size.x.max(size.y) + own);
    turns.into_iter().filter_map(move |turn| {
        let d = heading((near.bearing + turn).to_radians() + near.target_yaw);
        let at = |r: f64| -> Result<(f64, DVec2)> {
            let c = centre + d * r - surface.origin.truncate();
            let at = DVec2::new(c.dot(surface.u.truncate()), c.dot(surface.v.truncate()));
            let rect = pose_on(surface, fp, at, yaw_of(surface, fp, rule, at)?).prism.rect;
            let gap = match &near.target {
                Target::Rect(t) => gap(&rect, t),
                Target::Point(p) => gap_to_point(&rect, *p),
            };
            Ok((gap, at))
        };
        let solve = || -> Result<Option<DVec2>> {
            let (mut lo, mut hi) = (0.0, far);
            if at(hi)?.0 < near.distance {
                return Ok(None);
            }
            for _ in 0..60 {
                let mid = (lo + hi) / 2.0;
                if at(mid)?.0 >= near.distance { hi = mid } else { lo = mid }
            }
            at(hi).map(|a| Some(a.1))
        };
        solve().transpose()
    })
}

/// How often candidates failed for each reason, in the order the reasons came up.
#[derive(Default)]
struct Reasons(Vec<(Kind, String, usize)>);

impl Reasons {
    fn add(&mut self, p: &Problem) {
        match self.0.iter_mut().find(|r| r.0 == p.kind && r.1 == p.who) {
            Some(r) => r.2 += 1,
            None => self.0.push((p.kind, p.who.clone(), 1)),
        }
    }

    /// The commonest reasons, as text.
    fn why(&self) -> String {
        let mut top: Vec<_> = self.0.iter().collect();
        top.sort_by_key(|r| std::cmp::Reverse(r.2));
        let say = |r: &&(Kind, String, usize)| match r.0 {
            Kind::Edge => format!("{} edge x{}", r.1, r.2),
            Kind::Overlap => format!("overlap {} x{}", r.1.repr(), r.2),
            Kind::Close => format!("close {} x{}", r.1.repr(), r.2),
        };
        top.iter().take(4).map(say).collect::<Vec<_>>().join("; ")
    }
}

/// One rule solved for the footprint on `surface` among the prisms `others`; an error says why not (the numbers, and the
/// props in the way).
pub fn place(surface: &Surface, fp: &Footprint, others: &[Prism], rule: &Rule, name: Option<&str>) -> Result<Placement> {
    let mut rng = Rng::new(rule.seed);
    let mut exempt: Vec<&str> = Vec::new();
    if let Spot::Near(n) = &rule.at {
        exempt.push(&n.target_name);
    }
    exempt.push(&rule.host);
    exempt.retain(|n| !n.is_empty());
    if surface.wall && rule.facing.is_some_and(|f| f != Facing::Yaw(0.0)) {
        bail!("{}: a prop on a wall faces out of it: drop `facing` and `yaw`", fp.name);
    }
    let spots: Box<dyn Iterator<Item = Result<DVec2>>> = match &rule.at {
        Spot::Near(near) => Box::new(ring(near, rule, surface, fp, &mut rng)),
        Spot::Region(lo, hi) => {
            Box::new((0..rule.samples).map(move |_| Ok(DVec2::new(rng.uniform(lo.x, hi.x), rng.uniform(lo.y, hi.y)))))
        }
        Spot::Center => Box::new(std::iter::once(Ok(DVec2::ZERO))),
        Spot::At(at) => Box::new(std::iter::once(Ok(*at))),
    };
    let (mut tries, mut reasons) = (0, Reasons::default());
    let mut best: Option<(DVec2, Vec<Problem>)> = None;
    for at in spots {
        tries += 1;
        let mut at = at?;
        if surface.edge() {
            at.y = 0.0;
        }
        let at = align(surface, fp, rule, at)?;
        let pose = pose_on(surface, fp, at, yaw_of(surface, fp, rule, at)?);
        let (wrong, clearance) = problems(surface, &pose, others, rule, &exempt);
        if wrong.is_empty() {
            let name = name.unwrap_or(&fp.name).to_owned();
            return Ok(Placement { name, pose, surface: surface.name.clone(), clearance, tries });
        }
        wrong.iter().for_each(|p| reasons.add(p));
        if best.as_ref().is_none_or(|b| wrong.len() < b.1.len()) {
            best = Some((at, wrong));
        }
    }
    let size = fp.hi - fp.lo;
    let head =
        format!("{}: no place on {} for its {:.3} x {:.3} m footprint", fp.name, surface.name.repr(), size.x, size.y);
    let Some((at, wrong)) = best else {
        bail!("{head}: nothing to try (the ring around the near target is empty or the region has no samples)");
    };
    let said = wrong.into_iter().map(|p| p.text).collect::<Vec<_>>().join("; ");
    if tries == 1 {
        bail!("{head} at u = {:.3}, v = {:.3}: {said}", at.x, at.y);
    }
    let why = reasons.why();
    bail!("{head}: {tries} candidates tried ({why}). Closest u = {:.3}, v = {:.3}: {said}", at.x, at.y)
}

// ============================================================================================================= scatter

/// How a crowd is scattered: the footprints' centres uniform in `region` (default: the whole surface), their yaws uniform in
/// `yaw` (deg, relative to the surface; ignored on a wall), clear of the others and of each other.
#[derive(Clone, Debug)]
pub struct Scatter<'a> {
    pub region: Option<(DVec2, DVec2)>,
    pub min_dist: f64,
    pub yaw: (f64, f64),
    pub clear: f64,
    pub avoid: Vec<String>,
    pub seed: i64,
    pub tries: usize,
    /// One per footprint; None: the footprints' own.
    pub names: Option<&'a [String]>,
    /// The prop that owns the surface: excepted.
    pub host: &'a str,
}

impl Default for Scatter<'_> {
    fn default() -> Self {
        Scatter {
            region: None,
            min_dist: 0.0,
            yaw: (0.0, 0.0),
            clear: 0.02,
            avoid: Vec::new(),
            seed: 0,
            tries: 300,
            names: None,
            host: "",
        }
    }
}

/// The footprints placed at random on `surface`, one after the other, clear of `others` and of each other. An error when an
/// item finds no spot.
pub fn scatter(surface: &Surface, fps: &[Footprint], others: &[Prism], how: &Scatter) -> Result<Vec<Placement>> {
    let mut rng = Rng::new(how.seed);
    let half = match surface.shape {
        Shape::Rect(h) => h,
        Shape::Disc(r) => DVec2::splat(r),
        Shape::Edge(h) => DVec2::new(h, 0.0),
    };
    let (mut lo, mut hi) = how.region.unwrap_or((-half, half));
    if surface.edge() {
        (lo.y, hi.y) = (0.0, 0.0);
    }
    let rule = Rule { clear: how.clear, avoid: how.avoid.clone(), ..Default::default() };
    let exempt: &[&str] = if how.host.is_empty() { &[] } else { &[how.host] };
    let mut out: Vec<Placement> = Vec::with_capacity(fps.len());
    let mut others = others.to_vec();
    for (i, fp) in fps.iter().enumerate() {
        let label = how.names.map_or(&fp.name, |n| &n[i]);
        let mut placed = None;
        let mut reasons = Reasons::default();
        for tries in 1..=how.tries {
            let at = DVec2::new(rng.uniform(lo.x, hi.x), rng.uniform(lo.y, hi.y));
            let deg = if how.yaw.1 > how.yaw.0 { rng.uniform(how.yaw.0, how.yaw.1) } else { how.yaw.0 };
            let mut pose = pose_on(surface, fp, at, wrap(surface.angle() + deg.to_radians()));
            let (mut wrong, clearance) = problems(surface, &pose, &others, &rule, exempt);
            for m in &out {
                let g = gap(&pose.prism.rect, &m.pose.prism.rect);
                if g < how.min_dist - TOL && !wrong.iter().any(|p| p.who == m.name) {
                    wrong.push(Problem { kind: Kind::Close, who: m.name.clone(), text: String::new() });
                }
            }
            if let Some(first) = wrong.first() {
                reasons.add(first);
                continue;
            }
            for p in pose.layers.iter_mut().chain([&mut pose.prism]) {
                p.name.clone_from(label);
            }
            placed = Some(Placement { name: label.clone(), pose, surface: surface.name.clone(), clearance, tries });
            break;
        }
        let Some(placed) = placed else {
            let (why, size) = (reasons.why(), fp.hi - fp.lo);
            bail!(
                "scatter: placed {} of {}; {label} ({:.3} x {:.3} m) found no spot in {} tries on {} ({why})",
                out.len(),
                fps.len(),
                size.x,
                size.y,
                how.tries,
                surface.name.repr()
            );
        };
        others.extend(placed.pose.layers.iter().cloned());
        out.push(placed);
    }
    Ok(out)
}
