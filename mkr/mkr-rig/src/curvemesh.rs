//! The mesh Blender makes of a curve object with a round bevel (its evaluated `to_mesh()`), on one frame, from the
//! frame's control points: what the bake stores of a by-frame curve (vertex positions, vertex normals, triangles,
//! in the curve object's space). Built once from the curve's static settings ([`Tube::new`]), evaluated per frame
//! without allocation ([`Tube::eval`] with a [`Work`] per thread).
//!
//! What Blender 4.2 does, as its numbers show (`tests/blender/curvemesh_cases.py`):
//!
//! - **Evaluated points.** A poly spline's points are its control points. A NURBS spline of `n` points and order
//!   `k = min(order_u, n)` is sampled at `resolution_u · (n − 1)` parameters spread evenly over its whole range, both
//!   ends included (`resolution_u · n`, the end left out, when cyclic), on the knots `0, 1, 2, ...` (endpoint: `k`
//!   zeros, then `1, 2, ...`, then `k` times the last; cyclic: the first `k − 1` points repeated after the last).
//!   A Bezier spline gives `resolution_u` points a segment at even steps of its cubic and its last point (a closed one
//!   starts at its last); a segment between two `VECTOR` handles gives its first point alone.
//!   Positions, radii and tilts all take the rational weights `N_i w_i / Σ N_j w_j`. The curve's own `resolution_u`
//!   and `render_resolution_u` play no part (the bake's depsgraph is the viewport's).
//! - **Merged points.** An evaluated point within 8.34e-7 of the one kept before it in every coordinate is dropped
//!   (its ring with it; the point kept is the later one, with its radius): the mesh of such a frame has fewer
//!   vertices. A spline of 2 points or more all merged into one (poly, NURBS, cyclic or not) is ONE ring of the
//!   bevel there without faces or caps, in its spline's place: vertex `j` at `c + depth · radius · (cos a, sin a, 0)`,
//!   `a = 2π (j + 1) / (4 + 2r)`, the tilt and twist left out; its normals are the vertices' positions made unit
//!   (Blender's normal of a vertex in no face). A spline of one point makes nothing.
//! - **Tangents.** Inside, the bisector `normalize(normalize(p_i − p_{i−1}) + normalize(p_{i+1} − p_i))`; at the
//!   ends of an open spline the last segment's direction, but for NURBS that of the control polygon's first and last
//!   legs (`P_1 − P_0`, `P_{n−1} − P_{n−2}`).
//! - **Minimum twist.** The first frame has `u = normalize(Z × t)` (`(−1, 0, 0)` for a vertical `t`), `v = t × u`;
//!   each next one is the last turned by the smallest rotation taking its tangent to the next. Closed: started from
//!   the first point, the loop's twist `φ` (the angle the last frame comes back turned to the first) is spread as
//!   point `i` turned by `ψ + φ (m − 2 − i) / m`, `ψ` the angle of the last point's own first frame (`u =
//!   normalize(Z × t)`) to the transported one. Z-up: every point's frame is that first frame of its own tangent.
//! - **Shown up to a share** (`bevel_factor_end` by the spline's length): the tube ends in a ring on the merged centre
//!   line at that share of its length; its frame, tilt and all, is turned the same share of the way from that of the point
//!   before it to that of the point after it, whose radius it has. At 0 there is nothing.
//! - **Rings.** `bevel_resolution r` gives `4 + 2r` vertices a ring, vertex `j` at `c + depth · radius · (cos a u +
//!   sin a v)`, `a = 2π (j + 1) / (4 + 2r) + tilt`.
//! - **Order.** The caps first, splines last to first, each its end cap then its start cap (a copy of its last and
//!   first ring), then every spline's rings in order. Faces: the caps' triangles, then per ring `k` and vertex `j`
//!   the quad `(r_k j, r_{k+1} j, r_{k+1} j−1, r_k j−1)` (a closed spline's last ring to its first), a quad's
//!   triangles `(a, b, c)` and `(a, c, d)`.
//! - **Caps** (open splines, `use_fill_caps`): a sweep over the ring projected on the plane of its normal `n`
//!   (Newell's): the axis `(−n_z s_y, n_z s_x, n_x s_y − n_y s_x)` with `s = (n_y, −n_x, 0) / |n_xy|` (`(0, 1, 0)` for
//!   a vertical `n`); the vertices from its highest down, one triangle a vertex after the second: the two chains'
//!   last vertices and the one just left, `(+ chain, − chain, left)` for an end cap, `(−, +, left)` for a start cap
//!   (the chains go from the highest vertex up and down the ring's numbering; the lowest is taken by the chain that
//!   did not move last). The triangles change with the cap's direction: they are computed every frame.
//! - **Normals.** Blender's vertex normals: per vertex the sum of its faces' normals (Newell's) times the face's
//!   angle at the vertex, normalised (zero stays zero).
//!
//! Where ours differs (cases and the bench; docs/native_build.md): positions within 2e-6 (Blender's float32 NURBS),
//! normals within 1e-4 on the cases: Blender's own normals carry its float32 Newell sums, whose noise grows with the
//! distance from the origin over the size of a face (5e-4 on a 1.8 mm ring 10 m out; 1e-3 on a thin thread's caps),
//! and a residual 1e-5 to 1e-4 on twisted quads that no angle weighting we tried removes. A cap's triangles follow
//! the order of its vertices' heights: two vertices at the same height within float32 noise may go either way.
//!
//! Not implemented, an `Err` naming it: text and surface curves, 2D curves, a bevel object or
//! profile, a taper, an extrude, an offset, fill modes but FULL, tangent twist, twist smoothing, a bevel start
//! factor, an end factor by anything but the spline's length or of a closed spline, flat shading, NURBS Bezier knots, a closed NURBS spline with endpoint knots, an open NURBS spline of
//! fewer than 2 evaluated points, splines of different material indices, a bevel depth of 0 or less (a wire).

use std::f64::consts::TAU;

use anyhow::{Result, anyhow, bail, ensure};

use glam::{DMat3, DQuat, Vec3};

use crate::math::DVec3;
use crate::scene::{BezierPoint, CurveData, Generic};

/// Consecutive evaluated points closer than this in every coordinate are one.
pub const MERGE: f64 = 8.34e-7;
/// Blender's largest NURBS order.
const MAX_ORDER: usize = 6;

/// One NURBS sample: the first wrapped control point it weighs and its `order` basis values.
#[derive(Debug, Clone)]
struct Sample {
    first: usize,
    basis: [f64; MAX_ORDER],
}

/// One Bezier sample: the segment's first and last point, the cubic's weights, its radius and tilt.
#[derive(Debug, Clone)]
struct BezierSample {
    ends: [usize; 2],
    weights: [f64; 4],
    radius: f64,
    tilt: f64,
}

#[derive(Debug, Clone)]
struct SplineDef {
    /// Its first control point in the frame's list, and how many.
    first: usize,
    count: usize,
    cyclic: bool,
    /// NURBS: order and samples (wrapped control indices: `i % count`).
    nurbs: Option<(usize, Vec<Sample>)>,
    /// Bezier: its control points are three a point (left handle, point, right handle).
    bezier: Option<Vec<BezierSample>>,
    radius: Vec<f64>,
    tilt: Vec<f64>,
    /// Evaluated points before merging, and where they start in [`Work`].
    evaluated: usize,
    at: usize,
}

/// A curve object's mesh, frame by frame.
#[derive(Debug, Clone)]
pub struct Tube {
    splines: Vec<SplineDef>,
    ring: usize,
    /// `cos`, `sin` of each ring vertex's angle.
    angles: Vec<(f64, f64)>,
    caps: bool,
    z_up: bool,
    material: u32,
    points: usize,
    evaluated: usize,
    max_vertices: usize,
    max_triangles: usize,
    end: f64,
    by_length: bool,
}

/// Scratch for [`Tube::eval`], one per thread ([`Tube::work`]).
#[derive(Debug, Clone)]
pub struct Work {
    centre: Vec<DVec3>,
    radius: Vec<f64>,
    tilt: Vec<f64>,
    tangent: Vec<DVec3>,
    u: Vec<DVec3>,
    v: Vec<DVec3>,
    /// Rings kept per spline.
    kept: Vec<usize>,
    normal: Vec<DVec3>,
    cap: Sweep,
    /// Where the rings of collapsed splines (no faces) start.
    loose: Vec<usize>,
    /// The share of a spline's length that shows (`bevel_factor_end`).
    end: f64,
}

impl Work {
    /// `bevel_factor_end` on the frame, where it is animated ([`Tube::can_end`]).
    pub fn set_end(&mut self, end: f64) {
        self.end = end;
    }
}

/// How much of the output buffers a frame filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub vertices: usize,
    pub triangles: usize,
    /// How many of the triangles are the caps' (they come first).
    pub cap_triangles: usize,
    /// Caps whose sweep met two vertices at the same height within float32 rounding: Blender's rounding orders them,
    /// so its triangles there may be another (as valid) triangulation of the same flat cap than ours.
    pub ties: usize,
}

fn unsupported(curve: &CurveData, what: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("curve '{}': {what} is not implemented", curve.name)
}

impl Tube {
    pub fn new(curve: &CurveData) -> Result<Tube> {
        let c = curve;
        ensure!(c.kind == "Curve", "curve '{}': a {} is not implemented (curves only)", c.name, c.kind);
        let dims = c.str("dimensions")?;
        if dims != "3D" {
            return Err(unsupported(c, format_args!("dimensions {dims}")));
        }
        let mode = c.str("bevel_mode")?;
        if mode != "ROUND" {
            return Err(unsupported(c, format_args!("bevel_mode {mode}")));
        }
        for key in ["bevel_object", "taper_object"] {
            if !c.get(key)?.is_null() {
                return Err(unsupported(c, key));
            }
        }
        for (key, want) in [("extrude", 0.0), ("offset", 0.0), ("twist_smooth", 0.0), ("bevel_factor_start", 0.0)]
        {
            let v = c.f64(key)?;
            if v != want {
                return Err(unsupported(c, format_args!("{key} {v}")));
            }
        }
        let fill = c.str("fill_mode")?;
        if fill != "FULL" {
            return Err(unsupported(c, format_args!("fill_mode {fill}")));
        }
        let z_up = match c.str("twist_mode")? {
            "MINIMUM" => false,
            "Z_UP" => true,
            t => return Err(unsupported(c, format_args!("twist_mode {t}"))),
        };
        let res = c.i64("bevel_resolution")?;
        ensure!(res >= 0, "curve '{}': bevel_resolution {res}", c.name);
        let ring = 4 + 2 * res as usize;
        let angles = (0..ring).map(|j| (TAU * (j + 1) as f64 / ring as f64).sin_cos()).map(|(s, c)| (c, s)).collect();
        let caps = c.bool("use_fill_caps")?;

        let end = c.f64("bevel_factor_end")?;
        let by_length = c.str("bevel_factor_mapping_end")? == "SPLINE" && c.splines.iter().all(|s| s.bool("use_cyclic_u").is_ok_and(|c| !c));
        if end != 1.0 && !by_length {
            return Err(unsupported(c, format_args!("bevel_factor_end {end}, but by the length of open splines (SPLINE)")));
        }

        let mut splines = Vec::with_capacity(c.splines.len());
        let (mut points, mut evaluated) = (0, 0);
        let mut material = None;
        for (si, s) in c.splines.iter().enumerate() {
            let what = |w: &str| unsupported(c, format_args!("spline {si}: {w}"));
            let nurbs = match s.kind.as_str() {
                "POLY" | "BEZIER" => false,
                "NURBS" => true,
                k => return Err(what(&format!("type {k}"))),
            };
            if !s.bool("use_smooth")? {
                return Err(what("flat shading (use_smooth off)"));
            }
            let m = s.i64("material_index")? as u32;
            if *material.get_or_insert(m) != m {
                return Err(unsupported(c, "splines of different material indices"));
            }
            let bezier = s.kind == "BEZIER";
            let count = if bezier { 3 * s.bezier_points.len() } else { s.points.len() };
            let cyclic = s.bool("use_cyclic_u")?;
            let mut def = SplineDef {
                first: points,
                count,
                cyclic,
                nurbs: None,
                bezier: None,
                radius: if bezier { s.bezier_points.iter().map(|p| p.radius).collect() } else { s.points.iter().map(|p| p.radius).collect() },
                tilt: s.points.iter().map(|p| p.tilt).collect(),
                evaluated: count,
                at: evaluated,
            };
            if bezier {
                for key in ["tilt_interpolation", "radius_interpolation"] {
                    let how = s.str(key)?;
                    if how != "LINEAR" {
                        return Err(what(&format!("{key} {how}")));
                    }
                }
                let samples = bezier_samples(&s.bezier_points, cyclic, s.i64("resolution_u")?.max(1) as usize);
                def.evaluated = samples.len();
                def.bezier = Some(samples);
            }
            if nurbs && count >= 2 {
                if s.bool("use_bezier_u")? {
                    return Err(what("NURBS Bezier knots (use_bezier_u)"));
                }
                let order = (s.i64("order_u")? as usize).min(count);
                ensure!((2..=MAX_ORDER).contains(&order), "curve '{}': spline {si}: order {order}", c.name);
                let endpoint = s.bool("use_endpoint_u")?;
                if cyclic && endpoint && order > 2 {
                    return Err(what("a closed NURBS spline with endpoint knots"));
                }
                let resolution = s.i64("resolution_u")?.max(1) as usize;
                let samples = nurbs_samples(count, order, endpoint && !cyclic, cyclic, resolution);
                if samples.len() < 2 {
                    return Err(what(&format!("{} evaluated points (resolution_u {resolution})", samples.len())));
                }
                def.evaluated = samples.len();
                def.nurbs = Some((order, samples));
            }
            points += count;
            evaluated += def.evaluated;
            splines.push(def);
        }
        let mut max_vertices = 0;
        let mut max_triangles = 0;
        for s in &splines {
            if s.evaluated < 2 {
                continue;
            }
            let rings = s.evaluated;
            let quads = if s.cyclic { rings } else { rings - 1 };
            max_vertices += rings * ring;
            max_triangles += 2 * quads * ring;
            if caps && !s.cyclic {
                max_vertices += 2 * ring;
                max_triangles += 2 * (ring - 2);
            }
        }
        if caps && splines.iter().filter(|s| !s.cyclic && s.evaluated >= 2).count() > 1 {
            return Err(unsupported(c, "fill caps on several open splines (Blender fills them together)"));
        }
        Ok(Tube {
            splines,
            ring,
            angles,
            caps,
            z_up,
            material: material.unwrap_or(0),
            points,
            evaluated,
            max_vertices,
            max_triangles,
            end,
            by_length,
        })
    }

    /// The control points a frame gives ([`crate::frame::Frame`]'s `curves` entry), spline after spline.
    pub fn points(&self) -> usize {
        self.points
    }
    /// The most vertices a frame can have (fewer when points merge): the length the output buffers need.
    pub fn max_vertices(&self) -> usize {
        self.max_vertices
    }
    pub fn max_triangles(&self) -> usize {
        self.max_triangles
    }
    /// The material index of every triangle.
    pub fn material(&self) -> u32 {
        self.material
    }
    /// Blender's saved bounds of the evaluated curve object (`Object.bound_box`, so `dimensions` too): `(min, max)` of
    /// its control points (`points` as [`Tube::eval`] takes them, after keys and hooks, `w` left out), each widened
    /// by its own `radius` on every axis. The bevel and the evaluated mesh play no part (Blender 4.2's numbers).
    pub fn bounds(&self, points: &[[f64; 4]]) -> Result<([f64; 3], [f64; 3])> {
        ensure!(points.len() == self.points, "{} control points given, the curve has {}", points.len(), self.points);
        ensure!(self.points > 0, "a curve without points has no bounds");
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for s in &self.splines {
            // a Bezier spline counts by its points, its handles left out
            let step = if s.bezier.is_some() { 3 } else { 1 };
            for (p, r) in points[s.first..s.first + s.count].iter().skip(step / 2).step_by(step).zip(&s.radius) {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a] - r);
                    hi[a] = hi[a].max(p[a] + r);
                }
            }
        }
        Ok((lo, hi))
    }
    /// `Some` when [`Work::set_end`] may show less than the whole: open splines, the share by the spline's length.
    pub fn can_end(&self) -> Option<()> {
        self.by_length.then_some(())
    }
    /// Vertices a ring.
    pub fn ring(&self) -> usize {
        self.ring
    }

    pub fn work(&self) -> Work {
        let n = self.evaluated;
        Work {
            centre: vec![DVec3::ZERO; n],
            radius: vec![0.0; n],
            tilt: vec![0.0; n],
            tangent: vec![DVec3::ZERO; n],
            u: vec![DVec3::ZERO; n],
            v: vec![DVec3::ZERO; n],
            kept: vec![0; self.splines.len()],
            loose: Vec::with_capacity(self.splines.len()),
            end: self.end,
            normal: vec![DVec3::ZERO; self.max_vertices],
            cap: Sweep {
                x: Vec::with_capacity(self.ring),
                y: Vec::with_capacity(self.ring),
                order: Vec::with_capacity(self.ring),
                rank: vec![0; self.ring],
                lines: vec![[0; LINE]; self.ring],
                len: Vec::with_capacity(self.ring),
            },
        }
    }

    /// The mesh on a frame: `points` the control points `(x, y, z, w)` in the object's space, spline after spline;
    /// `bevel_depth` the curve's on the frame. Fills the first `Shape::vertices` positions and normals (object
    /// space, Blender's axes) and the first `Shape::triangles` triangles (vertex indices).
    pub fn eval(&self, points: &[[f64; 4]], bevel_depth: f64, work: &mut Work, positions: &mut [[f32; 3]],
        normals: &mut [[f32; 3]], triangles: &mut [[u32; 3]]) -> Result<Shape> {
        ensure!(normals.len() >= self.max_vertices && triangles.len() >= self.max_triangles,
            "output buffers shorter than max_vertices / max_triangles");
        self.build(points, bevel_depth, work, positions, Some((normals, triangles)))
    }

    /// The vertex positions alone of [`Tube::eval`]'s mesh (no normals, no triangles: a box of the mesh); how many.
    pub fn positions(&self, points: &[[f64; 4]], bevel_depth: f64, work: &mut Work, positions: &mut [[f32; 3]])
        -> Result<usize> {
        Ok(self.build(points, bevel_depth, work, positions, None)?.vertices)
    }

    fn build(&self, points: &[[f64; 4]], bevel_depth: f64, work: &mut Work, positions: &mut [[f32; 3]],
        mut faces: Option<(&mut [[f32; 3]], &mut [[u32; 3]])>) -> Result<Shape> {
        ensure!(points.len() == self.points, "{} control points given, the curve has {}", points.len(), self.points);
        ensure!(work.centre.len() == self.evaluated && work.normal.len() == self.max_vertices, "a Work of another curve");
        ensure!(positions.len() >= self.max_vertices, "output buffers shorter than max_vertices / max_triangles");
        if !(bevel_depth > 0.0) {
            bail!("bevel_depth {bevel_depth}: a wire without faces is not implemented");
        }
        // Evaluated points, merged, with their frames.
        for (si, s) in self.splines.iter().enumerate() {
            let m = self.spline_frames(s, points, work);
            work.kept[si] = if work.end >= 1.0 { m } else { cut(work, s.at, m) };
        }
        // Where each block goes.
        let n = self.ring;
        let mut cap_vertices = 0;
        for (si, s) in self.splines.iter().enumerate() {
            if self.caps && !s.cyclic && work.kept[si] >= 2 {
                cap_vertices += 2 * n;
            }
        }
        let mut vbase = cap_vertices;
        // The caps' triangles come first: count them to place the rings' after.
        let cap_triangles = cap_vertices / n * (n - 2);
        let mut qtri = cap_triangles;
        if faces.is_some() {
            work.normal.fill(DVec3::ZERO);
        }
        work.loose.clear();
        for (si, s) in self.splines.iter().enumerate() {
            let m = work.kept[si];
            if m == 1 && s.evaluated >= 2 {
                // Every point fell together: one ring there without faces, in the plane of z, the tilt left out.
                let c = work.centre[s.at];
                let r = bevel_depth * work.radius[s.at];
                for (j, &(ca, sa)) in self.angles.iter().enumerate() {
                    let p = c + r * DVec3::new(ca, sa, 0.0);
                    positions[vbase + j] = [p.x as f32, p.y as f32, p.z as f32];
                }
                work.loose.push(vbase);
                vbase += n;
                continue;
            }
            if m < 2 {
                continue;
            }
            for k in 0..m {
                let c = work.centre[s.at + k];
                let r = bevel_depth * work.radius[s.at + k];
                let (ts, tc) = work.tilt[s.at + k].sin_cos();
                let (u, v) = (work.u[s.at + k], work.v[s.at + k]);
                for (j, &(ca, sa)) in self.angles.iter().enumerate() {
                    let (cos, sin) = (ca * tc - sa * ts, sa * tc + ca * ts);
                    let p = c + r * (cos * u + sin * v);
                    positions[vbase + k * n + j] = [p.x as f32, p.y as f32, p.z as f32];
                }
            }
            if let Some((_, triangles)) = faces.as_mut() {
                let quads = if s.cyclic { m } else { m - 1 };
                for k in 0..quads {
                    let (r0, r1) = (vbase + k * n, vbase + (k + 1) % m * n);
                    for j in 0..n {
                        let jp = (j + n - 1) % n;
                        let quad = [r0 + j, r1 + j, r1 + jp, r0 + jp];
                        let q = quad.map(|i| vec3(positions[i]));
                        let [a, b, c, d] = quad.map(|i| i as u32);
                        // Blender splits a quad on its other diagonal when the first gives two triangles facing apart.
                        let d13 = q[2] - q[0];
                        let flip = (q[1] - q[0]).cross(d13).dot((q[3] - q[0]).cross(d13)) > 0.0;
                        (triangles[qtri], triangles[qtri + 1]) =
                            if flip { ([a, b, d], [b, c, d]) } else { ([a, b, c], [a, c, d]) };
                        qtri += 2;
                        face_normal(&quad, positions, &mut work.normal);
                    }
                }
            }
            vbase += m * n;
        }
        // The caps, splines last to first: the end cap, then the start cap.
        let (mut tri, mut ties) = (0, 0);
        let mut cbase = 0;
        let mut tube_base = vbase;
        for (si, s) in self.splines.iter().enumerate().rev() {
            let m = work.kept[si];
            tube_base -= match m {
                0 => 0,
                1 if s.evaluated >= 2 => n,
                1 => 0,
                _ => m * n,
            };
            if m < 2 || !self.caps || s.cyclic {
                continue;
            }
            // The end cap is swept across its own tangent, the start cap across its spline's second point's turned
            // back (it faces the other way).
            for (ring, axis) in [(m - 1, work.tangent[s.at + m - 1]), (0, -work.tangent[s.at + 1])] {
                positions.copy_within(tube_base + ring * n..tube_base + (ring + 1) * n, cbase);
                if let Some((_, triangles)) = faces.as_mut() {
                    let first = tri;
                    let tied;
                    (tri, tied) = fill_cap(&positions[cbase..cbase + n], cbase, axis, &mut work.cap, triangles, tri);
                    ties += tied as usize;
                    for t in &triangles[first..tri] {
                        face_normal(&t.map(|i| i as usize), positions, &mut work.normal);
                    }
                }
                cbase += n;
            }
        }
        let Some((normals, _)) = faces else {
            return Ok(Shape { vertices: vbase, triangles: 0, cap_triangles: 0, ties: 0 });
        };
        debug_assert_eq!(tri, cap_triangles);
        let shape = Shape { vertices: vbase, triangles: qtri, cap_triangles, ties };
        for (o, a) in normals[..shape.vertices].iter_mut().zip(work.normal.iter()) {
            let n = a.normalize_or_zero();
            *o = [n.x as f32, n.y as f32, n.z as f32];
        }
        // A vertex in no face: Blender's normal of it is its position made unit (float32).
        for &b in &work.loose {
            for (o, p) in normals[b..b + n].iter_mut().zip(&positions[b..b + n]) {
                *o = Vec3::from_array(*p).normalize_or_zero().to_array();
            }
        }
        Ok(shape)
    }

    /// One spline's evaluated points (merged), radii, tilts and frames into `work` from `s.at`: how many it kept.
    fn spline_frames(&self, s: &SplineDef, points: &[[f64; 4]], work: &mut Work) -> usize {
        let ctrl = &points[s.first..s.first + s.count];
        let at = s.at;
        let mut m = 0;
        let mut push = |work: &mut Work, p: DVec3, r: f64, t: f64| {
            if m > 0 {
                let d = (p - work.centre[at + m - 1]).abs();
                if d.x < MERGE && d.y < MERGE && d.z < MERGE {
                    m -= 1;
                }
            }
            work.centre[at + m] = p;
            work.radius[at + m] = r;
            work.tilt[at + m] = t;
            m += 1;
        };
        match &s.nurbs {
            None if let Some(samples) = &s.bezier => {
                let p = |i: usize| DVec3::new(ctrl[i][0], ctrl[i][1], ctrl[i][2]);
                for sm in samples {
                    let [a, b] = sm.ends.map(|i| 3 * i + 1);
                    let [wa, wh, wg, wb] = sm.weights;
                    push(work, wa * p(a) + wh * p(a + 1) + wg * p(b - 1) + wb * p(b), sm.radius, sm.tilt);
                }
            }
            None => {
                for (i, p) in ctrl.iter().enumerate() {
                    push(work, DVec3::new(p[0], p[1], p[2]), s.radius[i], s.tilt[i]);
                }
            }
            Some((order, samples)) => {
                for sm in samples {
                    let (mut p, mut r, mut t, mut w) = (DVec3::ZERO, 0.0, 0.0, 0.0);
                    for (b, &nb) in sm.basis[..*order].iter().enumerate() {
                        let i = (sm.first + b) % s.count;
                        let q = ctrl[i];
                        let nw = nb * q[3];
                        p += nw * DVec3::new(q[0], q[1], q[2]);
                        r += nw * s.radius[i];
                        t += nw * s.tilt[i];
                        w += nw;
                    }
                    push(work, p / w, r / w, t / w);
                }
            }
        }
        if m < 2 {
            return m;
        }
        let c = &work.centre[at..at + m];
        let tan = &mut work.tangent[at..at + m];
        for i in 0..m {
            let (prev, next) = match (i, s.cyclic) {
                (0, false) => (None, Some(c[1] - c[0])),
                (_, false) if i == m - 1 => (Some(c[i] - c[i - 1]), None),
                _ => (Some(c[i] - c[(i + m - 1) % m]), Some(c[(i + 1) % m] - c[i])),
            };
            tan[i] = match (prev, next) {
                (Some(a), Some(b)) => (a.normalize_or_zero() + b.normalize_or_zero()).normalize_or_zero(),
                (a, b) => a.or(b).unwrap().normalize_or_zero(),
            };
        }
        if s.nurbs.is_some() && !s.cyclic {
            let leg = |a: usize, b: usize| {
                DVec3::new(ctrl[b][0] - ctrl[a][0], ctrl[b][1] - ctrl[a][1], ctrl[b][2] - ctrl[a][2]).normalize_or_zero()
            };
            tan[0] = leg(0, 1);
            tan[m - 1] = leg(s.count - 2, s.count - 1);
        }
        if s.bezier.is_some() && !s.cyclic {
            // the ends look along their handles
            let leg = |a: usize, b: usize| {
                DVec3::new(ctrl[b][0] - ctrl[a][0], ctrl[b][1] - ctrl[a][1], ctrl[b][2] - ctrl[a][2]).normalize_or_zero()
            };
            tan[0] = leg(1, 2);
            tan[m - 1] = leg(s.count - 3, s.count - 2);
        }
        let (u, v) = (&mut work.u[at..at + m], &mut work.v[at..at + m]);
        if self.z_up {
            for i in 0..m {
                (u[i], v[i]) = first_frame(tan[i]);
            }
            return m;
        }
        (u[0], v[0]) = first_frame(tan[0]);
        for i in 1..m {
            let (a, b) = (tan[i - 1], tan[i]);
            u[i] = turn(a, b, u[i - 1]);
            v[i] = turn(a, b, v[i - 1]);
        }
        if s.cyclic {
            let angle = |x: DVec3, u: DVec3, v: DVec3| x.dot(v).atan2(x.dot(u));
            let psi = angle(first_frame(tan[m - 1]).0, u[m - 1], v[m - 1]);
            let phi = angle(turn(tan[m - 1], tan[0], u[m - 1]), u[0], v[0]);
            for i in 0..m {
                let a = psi + phi * (m as f64 - 2.0 - i as f64) / m as f64;
                let (sa, ca) = a.sin_cos();
                (u[i], v[i]) = (ca * u[i] + sa * v[i], ca * v[i] - sa * u[i]);
            }
        }
        m
    }
}

/// Ends the spline whose `m` kept points start at `at` at the share `work.end` of its length; how many are left.
fn cut(work: &mut Work, at: usize, m: usize) -> usize {
    if m < 2 {
        return m;
    }
    let step = |w: &Work, i: usize| (w.centre[at + i + 1] - w.centre[at + i]).length();
    let mut left = work.end * (0..m - 1).map(|i| step(work, i)).sum::<f64>();
    if left <= 0.0 {
        return 0;
    }
    for i in 0..m - 1 {
        let long = step(work, i);
        if left <= long {
            let (a, b, t) = (at + i, at + i + 1, left / long);
            work.centre[b] = work.centre[a].lerp(work.centre[b], t);
            // the same share of the turn from the one frame to the other, their tilts in them; the radius is the far one's
            let frame = |i: usize| {
                let (s, c) = work.tilt[i].sin_cos();
                let (u, v) = (work.u[i], work.v[i]);
                DQuat::from_mat3(&DMat3::from_cols(c * u + s * v, c * v - s * u, work.tangent[i])).normalize()
            };
            let to = DMat3::from_quat(frame(a).slerp(frame(b), t));
            (work.u[b], work.v[b], work.tangent[b]) = (to.x_axis, to.y_axis, to.z_axis);
            work.tilt[b] = 0.0;
            return i + 2;
        }
        left -= long;
    }
    m
}

/// The points a Bezier spline is drawn through: `resolution` a segment, and an open one's last point.
fn bezier_samples(points: &[BezierPoint], cyclic: bool, resolution: usize) -> Vec<BezierSample> {
    let n = points.len();
    let at = |i: usize| BezierSample { ends: [i, i], weights: [1.0, 0.0, 0.0, 0.0], radius: points[i].radius, tilt: points[i].tilt };
    let mut out = Vec::with_capacity(n * resolution + 1);
    let mut segment = |i: usize| {
        let (a, b) = (&points[i], &points[(i + 1) % n]);
        if a.handle_right_type == "VECTOR" && b.handle_left_type == "VECTOR" {
            out.push(at(i));
            return;
        }
        for k in 0..resolution {
            let t = k as f64 / resolution as f64;
            let r = 1.0 - t;
            out.push(BezierSample {
                ends: [i, (i + 1) % n], weights: [r * r * r, 3.0 * r * r * t, 3.0 * r * t * t, t * t * t],
                radius: a.radius * r + b.radius * t, tilt: a.tilt * r + b.tilt * t,
            });
        }
    };
    if cyclic {
        std::iter::once(n - 1).chain(0..n - 1).for_each(segment);
    } else {
        (0..n.saturating_sub(1)).for_each(&mut segment);
        out.extend(n.checked_sub(1).map(at));
    }
    out
}

/// The first frame of a tangent: `u = normalize(Z × t)`, `v = t × u`.
fn first_frame(t: DVec3) -> (DVec3, DVec3) {
    let h = DVec3::new(-t.y, t.x, 0.0);
    let u = if h.length_squared() > 1e-24 { h.normalize() } else { DVec3::new(-1.0, 0.0, 0.0) };
    (u, t.cross(u))
}

/// `x` turned by the smallest rotation taking unit `a` to unit `b` (none when they are parallel or one is zero).
fn turn(a: DVec3, b: DVec3, x: DVec3) -> DVec3 {
    let axis = a.cross(b);
    let s = axis.length();
    if s < 1e-12 {
        return x;
    }
    let k = axis / s;
    let c = a.dot(b);
    // Rodrigues with sin = s, cos = c (unit a, b).
    x * c + k.cross(x) * s + k * k.dot(x) * (1.0 - c)
}

/// The samples of a NURBS spline: per evaluated point, the first control point (wrapped) and the basis values.
fn nurbs_samples(n: usize, order: usize, endpoint: bool, cyclic: bool, resolution: usize) -> Vec<Sample> {
    let wrapped = if cyclic { n + order - 1 } else { n };
    let knots: Vec<f64> = (0..wrapped + order)
        .map(|i| {
            if endpoint {
                (i as f64 - (order - 1) as f64).clamp(0.0, (n - order + 1) as f64)
            } else {
                i as f64
            }
        })
        .collect();
    let (start, end) = (knots[order - 1], knots[if cyclic { order - 1 + n } else { n }]);
    let count = if cyclic { resolution * n } else { resolution * (n - 1) };
    // Blender steps the parameter in float32, adding the step to the last (the last open sample lands a little past
    // the end and takes the last span's polynomial there).
    let step = (end - start) as f32 / (if cyclic { count } else { count.max(2) - 1 }) as f32;
    let mut u = start as f32;
    (0..count)
        .map(|_| {
            let at = u as f64;
            u += step;
            // The span: knots[span] <= u < knots[span + 1], within the valid range.
            let mut span = order - 1;
            while span + 1 < wrapped && knots[span + 1] <= at {
                span += 1;
            }
            let mut basis = [0.0; MAX_ORDER];
            basis_funs(&knots, span, at, order, &mut basis);
            Sample { first: span + 1 - order, basis }
        })
        .collect()
}

/// The `order` non-zero B-spline basis values at `u` in `span` (The NURBS Book, A2.2).
fn basis_funs(knots: &[f64], span: usize, u: f64, order: usize, n: &mut [f64; MAX_ORDER]) {
    let mut left = [0.0; MAX_ORDER];
    let mut right = [0.0; MAX_ORDER];
    n[0] = 1.0;
    for j in 1..order {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let d = right[r + 1] + left[j - r];
            let t = if d != 0.0 { n[r] / d } else { 0.0 };
            n[r] = saved + right[r + 1] * t;
            saved = left[j - r] * t;
        }
        n[j] = saved;
    }
}

fn vec3(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// The plane a cap is swept in, across `n`: its `x` and `y` axes.
fn plane_axes(n: DVec3) -> (DVec3, DVec3) {
    let f = n.x * n.x + n.y * n.y;
    if f > f32::EPSILON as f64 {
        let d = 1.0 / f.sqrt();
        let x = DVec3::new(n.y * d, -n.x * d, 0.0);
        (x, DVec3::new(-n.z * x.y, n.z * x.x, n.x * x.y - n.y * x.x))
    } else {
        (DVec3::new(if n.z < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0), DVec3::Y)
    }
}

/// Edges a vertex of a cap's sweep may hold at once.
const LINE: usize = 8;

/// Scratch of a cap's sweep.
#[derive(Debug, Clone, Default)]
struct Sweep {
    x: Vec<f64>,
    y: Vec<f64>,
    order: Vec<usize>,
    rank: Vec<usize>,
    /// Per vertex the lower ends of the edges it starts, and how many.
    lines: Vec<[usize; LINE]>,
    len: Vec<usize>,
}

impl Sweep {
    /// The edge a-b, from the upper end; an edge already there is taken out instead (the two cancel).
    fn edge(&mut self, a: usize, b: usize) {
        let (up, lo) = if self.rank[a] < self.rank[b] { (a, b) } else { (b, a) };
        let line = &mut self.lines[up][..self.len[up]];
        if let Some(i) = line.iter().position(|&v| v == lo) {
            line.copy_within(i + 1.., i);
            self.len[up] -= 1;
        } else {
            assert!(self.len[up] < LINE, "a cap's sweep with more than {LINE} edges at a vertex");
            self.lines[up][self.len[up]] = lo;
            self.len[up] += 1;
        }
    }
}

/// A cap's triangles (`ring` its vertices, numbered from `base`), Blender's sweep across `normal` (see the module's
/// doc), into `out` from `t`: returns the next triangle. The ring is projected in float32.
fn fill_cap(ring: &[[f32; 3]], base: usize, normal: DVec3, w: &mut Sweep, out: &mut [[u32; 3]], mut t: usize)
    -> (usize, bool) {
    let n = ring.len();
    let (ax, ay) = plane_axes(normal.normalize_or_zero());
    let (ax, ay) = (ax.as_vec3(), ay.as_vec3());
    w.x.clear();
    w.y.clear();
    for &[px, py, pz] in ring {
        w.x.push(((px * ax.x + py * ax.y) + pz * ax.z) as f64);
        w.y.push(((px * ay.x + py * ay.y) + pz * ay.z) as f64);
    }
    w.order.clear();
    w.order.extend(0..n);
    let (x, y) = (&w.x, &w.y);
    w.order.sort_by(|&a, &b| y[b].total_cmp(&y[a]).then(x[a].total_cmp(&x[b])).then(a.cmp(&b)));
    // Heights Blender's float32 cannot tell apart (a few units in the last place of the coordinates).
    let scale = ring.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    let tied = w.order.windows(2).any(|p| (y[p[0]] - y[p[1]]).abs() <= 1e-6 * scale);
    w.rank.resize(n, 0);
    for (k, &v) in w.order.iter().enumerate() {
        w.rank[v] = k;
    }
    w.len.clear();
    w.len.resize(n, 0);
    w.lines.resize(n, [0; LINE]);
    for j in 0..n {
        w.edge(j, (j + 1) % n);
    }
    for k in 0..n {
        let s = w.order[k];
        while w.len[s] >= 2 {
            let (x, y) = (&w.x, &w.y);
            let slope = |v: usize| {
                let (dx, dy) = (x[v] - x[s], y[s] - y[v]);
                if dy == 0.0 { if dx > 0.0 { f64::INFINITY } else { f64::NEG_INFINITY } } else { dx / dy }
            };
            let len = w.len[s];
            w.lines[s][..len].sort_by(|&a, &b| slope(b).total_cmp(&slope(a)));
            let (a, b) = (w.lines[s][0], w.lines[s][1]);
            out[t] = [b, a, s].map(|i| (base + i) as u32);
            t += 1;
            w.lines[s].copy_within(2..len, 0);
            w.len[s] -= 2;
            w.edge(a, b);
        }
    }
    (t, tied)
}

/// One face's part of Blender's vertex normals, in float32 as Blender computes it: its normal (Newell's sums at the
/// vertices' own coordinates, from the edge closing the face on) times the angle at each corner, the angle as
/// Blender's polynomial approximation of `acos` (within 2e-5 rad of it).
fn face_normal(idx: &[usize], pos: &[[f32; 3]], acc: &mut [DVec3]) {
    let k = idx.len();
    let p = |i: usize| Vec3::from_array(pos[idx[i]]);
    let mut nor = Vec3::ZERO;
    for i in 0..k {
        let (a, b) = (p((i + k - 1) % k), p(i));
        nor += Vec3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    let nor = nor.normalize_or_zero();
    for i in 0..k {
        let a = (p((i + k - 1) % k) - p(i)).normalize_or_zero();
        let b = (p((i + 1) % k) - p(i)).normalize_or_zero();
        acc[idx[i]] += (nor * acos_approx(a.dot(b))).as_dvec3();
    }
}

/// Blender's `acos` of a corner's cosine for vertex normals: a cubic in `|x|` times `sqrt(1 − |x|)`.
fn acos_approx(x: f32) -> f32 {
    let m = x.abs().min(1.0);
    let a = (1.0 - m).sqrt() * (std::f32::consts::FRAC_PI_2 + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}
