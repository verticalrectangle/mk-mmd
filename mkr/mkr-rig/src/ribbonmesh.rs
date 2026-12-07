//! The mesh of a ribbon's surface on one frame: what Blender's `mk_ribbon_<name>` geometry node tree
//! (mkmmd/blender/build/ribbon_nodes.py `tree`) makes of the ribbon's centre line for a frame's (Grow, Tail, Thick),
//! as the bake stores a by-frame mesh (positions, vertex normals, triangles with their material slot; the profile's
//! unit position `mk_pv` per vertex). Built once from the centre line and the tree's constants ([`Ribbon::new`]),
//! evaluated per frame without allocation ([`Ribbon::eval`] with a [`Work`] per thread).
//!
//! The tree, node by node, and what Blender 4.2 does at each, as its numbers show (`tests/blender/ribbonmesh_cases.py`;
//! all of it in 32-bit floats, in the order written):
//!
//! - **Mesh to Curve.** The centre line (an edge-only chain `i → i + 1`) is one poly spline of its vertices in order,
//!   the point attributes with them. A spline's lengths: `acc_0 = 0`, `acc_{i+1} = acc_i + sqrt((dx·dx + dy·dy) +
//!   dz·dz)`; its length `acc_{n−1}` (Spline Length, Spline Parameter's Length).
//! - **A point at arc length `x`** (Trim and Resample): the segment `j` the last with `acc_j <= x` (the last segment
//!   past the end), `t = min((x − acc_j) · (1 / (acc_{j+1} − acc_j)), 1)`, every value `(1 − t)·a + t·b`.
//! - **Trim Curve** (FACTOR, `[Tail, Grow]` clamped to [0, 1]): `x = L · factor`; the start point, the points with
//!   `x_start < acc_i < x_end`, the end point (one point when `x_end <= x_start`).
//! - **Resample Curve** (COUNT `ceil(L / spacing) + 1` on the trimmed curve's length): point `i` at `x = i · (L / (n
//!   − 1))` (the last point's `x` may pass `L` by a step: `t` stops at 1).
//! - **Subdivide Curve**: segment `i` gets the cut count of its first point (`CAP_CUTS` where `min(s, L − s) − radius ·
//!   cap < near`, `near` the tree's stored `1.5 · spacing`, `s` the point's arc length on the resampled curve, `radius
//!   = (mk_w · Thick) · half`, else
//!   0); cut `k` of `c` at `t = (k + 1) · (1 / (c + 1))`.
//! - **Frames** (the curve's Normal and Tangent, minimum twist): tangents `normalize(p_1 − p_0)`, `normalize(p_{n−1}
//!   − p_{n−2})` at the ends, inside `normalize(normalize(p_i − p_{i−1}) + normalize(p_{i+1} − p_i))` (Blender's bits);
//!   the first normal `normalize(t_0 × Z)` (`(1, 0, 0)` for a vertical `t_0`), each next the last turned (`v cos + (a ×
//!   v) sin + a (a·v)(1 − cos)`) about `a = normalize(t_{i−1} × t_i)` by the angle between the tangents, `2 asin(|t_{i−1}
//!   − t_i| / 2)` (`π − 2 asin(|t_{i−1} + t_i| / 2)` past a right angle; an `acos` of the dot product loses 3e-4 rad on
//!   the nearly straight steps of a subdivided segment); parallel tangents keep the normal. Within 1.2e-7 of Blender's
//!   per step, 5.4e-7 over a 40-point chain: its rotation's last bits are not ours.
//! - **Set Curve Tilt**: `atan2((N × mk_f) · T, N · mk_f)`; the tilted normal is `N` turned about `T` by it.
//! - **Set Curve Radius**: `radius · dome`, `x = min(s / max(radius · cap, 1e-6), 1)`, `dome = sqrt(max(1 − (1 −
//!   x)², 0))`, `s` the distance along the subdivided curve to its nearer end.
//! - **Curve to Mesh** with the profile (a circle of `R` points: point `j` at angle `j · (2π / R)`, `(cos, sin, 0)`,
//!   stored as `mk_pv`, then x scaled by Aspect): ring `i`, vertex `j` at `p + ((N'·r)·x + (B·r)·y) + (T·r)·z`, `N'`
//!   the tilted normal, `B = normalize(T × N')`, `r` the radius; vertex index `i·R + j`; faces per segment `i` and
//!   profile point `j`: `(iR + j, iR + j', (i+1)R + j', (i+1)R + j)`, `j' = (j + 1) mod R`; no caps.
//! - **Triangles** (`loop_triangles`): a quad `(0, 1, 2), (0, 2, 3)`, or `(0, 1, 3), (1, 2, 3)` when its two halves
//!   face apart (`((p1 − p0) × (p2 − p0)) · ((p2 − p0) × (p3 − p0)) < 0`).
//! - **Materials** (a toothpaste's stripes, `materials > 1`): a face's `mk_pv` is the mean of its corners'; its band
//!   `floor(fract(atan2(y, x) / 2π + 0.5 / M) · M)`; the slot is the band (Compare EQUAL within 0.25 of 1 .. M − 1),
//!   else 0.
//! - **Normals** (shaded smooth: per vertex): per vertex the sum of its faces' normals (Newell's, float32) times the
//!   face's angle there (Blender's polynomial `acos`), normalised.
//! - **Switch**: no mesh unless `Grow − Tail > 1e-6`.
//!
//! Where ours differs (the cases): trim, resample, subdivide, tangents and lengths are Blender's bits; the normals'
//! last bits (above) move the surface's vertices by up to 3e-8 (92 % of them bit-equal); vertex normals within 3e-5,
//! up to 4e-4 on rings a fraction of a millimetre apart (Blender's float32 Newell sums are noise there); counts,
//! triangles and material slots are Blender's.
//!
//! Not implemented, an `Err`: a centre line of fewer than two points or with a segment of zero length, a frame whose
//! trimmed curve resamples to fewer than two points, a profile of fewer than 3 points.

use anyhow::{Result, bail, ensure};

type V3 = [f32; 3];

/// The tree's constants (ribbon_nodes.py: `tree(name, style, half, aspect, spacing, mats, cap)`, `RESOLUTION[style]`,
/// `CAP_CUTS`), the values its nodes store (the assembler reads them off the tree's graph).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Profile points (`RESOLUTION[style]`).
    pub resolution: usize,
    /// Half width (m).
    pub half: f64,
    /// The profile's x scale (thickness over width).
    pub aspect: f64,
    /// The resample distance (m).
    pub spacing: f64,
    /// The distance from an end under which a segment is cut (the tree's `1.5 · spacing`, stored on its own).
    pub near: f64,
    /// The rounded ends' length in radii.
    pub cap: f64,
    /// Points added to each segment near an end.
    pub cap_cuts: u32,
    /// Materials (a toothpaste's stripes: more than one).
    pub materials: usize,
}

/// A curve point and the attributes the tree reads: `f` the side the flat faces (`mk_f`), `w` the width scale
/// (`mk_w`); `s` the arc length the materials read (`mk_s`), carried along like `w` (0 unless [`Ribbon::set_s`]).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Point {
    pub p: V3,
    pub f: V3,
    pub w: f32,
    pub s: f32,
}

/// How much of the output buffers a frame filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Shape {
    pub vertices: usize,
    pub triangles: usize,
}

/// A ribbon's surface, frame by frame.
#[derive(Debug, Clone)]
pub struct Ribbon {
    centre: Vec<Point>,
    acc: Vec<f32>,
    /// The profile's unit circle (`mk_pv`) and its points scaled to Aspect.
    unit: Vec<V3>,
    profile: Vec<V3>,
    spacing: f32,
    near: f32,
    half: f32,
    cap: f32,
    cap_cuts: u32,
    materials: usize,
    max_points: usize,
}

/// Scratch for [`Ribbon::eval`], one per thread ([`Ribbon::work`]).
#[derive(Debug, Clone, Default)]
pub struct Work {
    trimmed: Vec<Point>,
    resampled: Vec<Point>,
    fine: Vec<Point>,
    acc: Vec<f32>,
    cuts: Vec<u32>,
    frames: Vec<Frame>,
    faces: Vec<[u32; 4]>,
    normal_sums: Vec<V3>,
}

/// A curve point's frame: tangent, (tilted) normal, radius.
#[derive(Debug, Clone, Copy, Default)]
pub struct Frame {
    pub tangent: V3,
    pub normal: V3,
    pub radius: f32,
}

impl Ribbon {
    /// The surface of the centre line `positions` with its point attributes `mk_f`, `mk_w` (the ribbon object's own
    /// mesh, object space).
    pub fn new(settings: &Settings, positions: &[V3], mk_f: &[V3], mk_w: &[f32]) -> Result<Ribbon> {
        let n = positions.len();
        ensure!(mk_f.len() == n && mk_w.len() == n, "ribbon centre line: {n} points but {} mk_f, {} mk_w", mk_f.len(),
            mk_w.len());
        ensure!(n >= 2, "ribbon centre line of {n} points: not implemented");
        ensure!(settings.resolution >= 3, "ribbon profile of {} points: not implemented", settings.resolution);
        ensure!(settings.materials >= 1, "ribbon with no material");
        let centre: Vec<Point> = (0..n).map(|i| Point { p: positions[i], f: mk_f[i], w: mk_w[i], s: 0.0 }).collect();
        let mut acc = Vec::with_capacity(n);
        lengths(&centre, &mut acc);
        if let Some(i) = acc.windows(2).position(|w| w[1] <= w[0]) {
            bail!("ribbon centre line: segment {i} of zero length: not implemented");
        }
        let (unit, profile) = profile(settings.resolution, settings.aspect as f32);
        let spacing = settings.spacing as f32;
        ensure!(spacing > 0.0, "ribbon spacing {spacing}");
        let length = *acc.last().unwrap();
        // the most points a frame's curve can have: the whole line resampled (one more for rounding), every segment cut
        let resampled = (length / spacing).ceil() as usize + 2;
        let max_points = resampled + (resampled - 1) * settings.cap_cuts as usize;
        Ok(Ribbon {
            centre,
            acc,
            unit,
            profile,
            spacing,
            near: settings.near as f32,
            half: settings.half as f32,
            cap: settings.cap as f32,
            cap_cuts: settings.cap_cuts,
            materials: settings.materials,
            max_points,
        })
    }

    /// The most vertices a frame can have: the length the output buffers need.
    pub fn max_vertices(&self) -> usize {
        self.max_points * self.unit.len()
    }
    pub fn max_triangles(&self) -> usize {
        2 * (self.max_points - 1) * self.unit.len()
    }
    /// Profile points (vertices a ring).
    pub fn ring(&self) -> usize {
        self.unit.len()
    }
    /// The `mk_pv` attribute of vertex `v` (its profile point's unit position).
    pub fn pv(&self, v: usize) -> V3 {
        self.unit[v % self.unit.len()]
    }
    /// The centre line's `mk_s` (a value a point), carried through the tree like `mk_w` ([`Ribbon::vertex_s`]).
    pub fn set_s(&mut self, mk_s: &[f32]) -> Result<()> {
        ensure!(mk_s.len() == self.centre.len(), "ribbon centre line: {} points but {} mk_s", self.centre.len(), mk_s.len());
        for (q, &s) in self.centre.iter_mut().zip(mk_s) {
            q.s = s;
        }
        Ok(())
    }

    /// Each vertex's `mk_s` on the frame [`Ribbon::eval`] last made with `work` (a ring's vertices its point's).
    pub fn vertex_s(&self, work: &Work, out: &mut [f32]) {
        let r = self.unit.len();
        for (ring, q) in out.chunks_exact_mut(r).zip(&work.fine) {
            ring.fill(q.s);
        }
    }


    pub fn work(&self) -> Work {
        let m = self.max_points;
        Work {
            trimmed: Vec::with_capacity(self.centre.len()),
            resampled: Vec::with_capacity(m),
            fine: Vec::with_capacity(m),
            acc: Vec::with_capacity(m),
            cuts: Vec::with_capacity(m),
            frames: Vec::with_capacity(m),
            faces: Vec::with_capacity(m * self.unit.len()),
            normal_sums: Vec::with_capacity(m * self.unit.len()),
        }
    }

    /// The mesh on a frame of the tree's inputs (Grow, Tail, Thick): fills the first `Shape::vertices` positions and
    /// normals (object space) and the first `Shape::triangles` triangles (vertex indices) and their material slots.
    pub fn eval(&self, grow: f32, tail: f32, thick: f32, work: &mut Work, positions: &mut [V3], normals: &mut [V3],
        triangles: &mut [[u32; 3]], materials: &mut [u32]) -> Result<Shape> {
        ensure!(positions.len() >= self.max_vertices() && normals.len() >= self.max_vertices()
            && triangles.len() >= self.max_triangles() && materials.len() >= self.max_triangles(),
            "output buffers shorter than max_vertices / max_triangles");
        if !(grow - tail > 1e-6) {
            return Ok(Shape::default());
        }
        let w = work;
        trim(&self.centre, &self.acc, tail, grow, &mut w.trimmed);
        lengths(&w.trimmed, &mut w.acc);
        let count = ((*w.acc.last().unwrap() / self.spacing).ceil() + 1.0) as usize;
        ensure!(count >= 2, "ribbon: a trimmed curve resampled to {count} point(s): not implemented");
        ensure!(count <= self.max_points, "ribbon: {count} points over the bound {}", self.max_points);
        resample(&w.trimmed, &w.acc, count, &mut w.resampled);
        // the cuts near either end, on the resampled curve
        lengths(&w.resampled, &mut w.acc);
        let length = *w.acc.last().unwrap();
        w.cuts.clear();
        for (q, &s) in w.resampled.iter().zip(&w.acc) {
            let radius = q.w * thick * self.half;
            let d = s.min(length - s);
            w.cuts.push(if d - radius * self.cap < self.near { self.cap_cuts } else { 0 });
        }
        subdivide(&w.resampled, &w.cuts, &mut w.fine);
        let pts = &w.fine;
        ensure!(pts.len() <= self.max_points, "ribbon: {} points over the bound {}", pts.len(), self.max_points);
        frames(pts, &mut w.frames);
        // tilt onto mk_f, then the radius rounded over the caps
        lengths(pts, &mut w.acc);
        let length = *w.acc.last().unwrap();
        for ((q, fr), &s) in pts.iter().zip(w.frames.iter_mut()).zip(&w.acc) {
            fr.normal = tilted(fr, q.f);
            let radius = q.w * thick * self.half;
            let d = s.min(length - s);
            let x = (d / (radius * self.cap).max(1e-6)).min(1.0);
            let one = 1.0 - x;
            let dome = (1.0 - one * one).max(0.0).sqrt();
            fr.radius = radius * dome;
        }
        let nv = pts.len() * self.profile.len();
        sweep(pts, &w.frames, &self.profile, positions);
        faces(pts.len(), self.profile.len(), &mut w.faces);
        split(&w.faces, positions, triangles);
        for (f, quad) in w.faces.iter().enumerate() {
            let m = self.material(quad);
            materials[2 * f] = m;
            materials[2 * f + 1] = m;
        }
        vertex_normals(&w.faces, &positions[..nv], &mut w.normal_sums, &mut normals[..nv]);
        Ok(Shape { vertices: nv, triangles: 2 * w.faces.len() })
    }

    /// A face's material slot: its stripe by the angle of its mean `mk_pv`.
    fn material(&self, quad: &[u32; 4]) -> u32 {
        let m = self.materials;
        if m == 1 {
            return 0;
        }
        let mut s = [0.0f32; 3];
        for &v in quad {
            s = add(s, self.pv(v as usize));
        }
        let c = scale(s, 1.0 / 4.0);
        let turn = c[1].atan2(c[0]) / std::f32::consts::TAU + 0.5 / m as f32;
        let band = ((turn - turn.floor()) * m as f32).floor();
        (1..m).find(|&i| (band - i as f32).abs() <= 0.25).unwrap_or(0) as u32
    }
}

/// `acc_i`: the arc length at each point.
pub fn lengths(pts: &[Point], acc: &mut Vec<f32>) {
    acc.clear();
    let mut s = 0.0f32;
    acc.push(s);
    for w in pts.windows(2) {
        s += norm(sub(w[1].p, w[0].p));
        acc.push(s);
    }
}

/// The point at arc length `x` of a curve with lengths `acc` (see the module's doc).
pub fn at_length(pts: &[Point], acc: &[f32], x: f32) -> Point {
    let last = pts.len() - 2;
    let j = acc.partition_point(|&a| a <= x).saturating_sub(1).min(last);
    let t = ((x - acc[j]) * (1.0 / (acc[j + 1] - acc[j]))).min(1.0);
    lerp(&pts[j], &pts[j + 1], t)
}

/// Trim Curve (FACTOR) from `start` to `end` (clamped to [0, 1]).
pub fn trim(pts: &[Point], acc: &[f32], start: f32, end: f32, out: &mut Vec<Point>) {
    out.clear();
    let length = *acc.last().unwrap();
    let (xs, xe) = (length * start.clamp(0.0, 1.0), length * end.clamp(0.0, 1.0));
    out.push(at_length(pts, acc, xs));
    if xe <= xs {
        return;
    }
    out.extend(pts.iter().zip(acc).filter(|&(_, &a)| xs < a && a < xe).map(|(q, _)| *q));
    out.push(at_length(pts, acc, xe));
}

/// Resample Curve (COUNT `count`, at least 2).
pub fn resample(pts: &[Point], acc: &[f32], count: usize, out: &mut Vec<Point>) {
    out.clear();
    let step = *acc.last().unwrap() / (count - 1) as f32;
    out.extend((0..count).map(|i| at_length(pts, acc, i as f32 * step)));
}

/// Subdivide Curve: `cuts[i]` points added to segment `i`.
pub fn subdivide(pts: &[Point], cuts: &[u32], out: &mut Vec<Point>) {
    out.clear();
    for (i, w) in pts.windows(2).enumerate() {
        out.push(w[0]);
        let c = cuts[i];
        for k in 0..c {
            let t = (k + 1) as f32 * (1.0 / (c + 1) as f32);
            out.push(lerp(&w[0], &w[1], t));
        }
    }
    out.push(*pts.last().unwrap());
}

/// The curve's tangents and minimum-twist normals (radius left 0).
pub fn frames(pts: &[Point], out: &mut Vec<Frame>) {
    out.clear();
    let n = pts.len();
    for i in 0..n {
        let tangent = if i == 0 {
            normalize(sub(pts[1].p, pts[0].p))
        } else if i == n - 1 {
            normalize(sub(pts[i].p, pts[i - 1].p))
        } else {
            normalize(add(normalize(sub(pts[i].p, pts[i - 1].p)), normalize(sub(pts[i + 1].p, pts[i].p))))
        };
        let normal = match out.last() {
            None if tangent[0] == 0.0 && tangent[1] == 0.0 => [1.0, 0.0, 0.0],
            None => normalize([tangent[1], -tangent[0], 0.0]),
            Some(prev) => transport(prev.normal, prev.tangent, tangent),
        };
        out.push(Frame { tangent, normal, radius: 0.0 });
    }
}

/// The normal of `frame` turned about its tangent onto the plane of `want` (Set Curve Tilt's
/// `atan2((N × want) · T, N · want)`).
pub fn tilted(frame: &Frame, want: V3) -> V3 {
    let (n, t) = (frame.normal, frame.tangent);
    rotate(n, t, tilt(n, t, want))
}

/// The tilt angle taking normal `n` about tangent `t` onto the plane of `want`.
pub fn tilt(n: V3, t: V3, want: V3) -> f32 {
    dot(cross(n, want), t).atan2(dot(n, want))
}

/// `n` turned about the tangent `t` by the angle `tilt` (a curve point's tilt).
pub fn turn(n: V3, t: V3, tilt: f32) -> V3 {
    rotate(n, t, tilt)
}

/// The profile circle of `resolution` points: the unit positions (`mk_pv`) and those with x scaled by `aspect`.
pub fn profile(resolution: usize, aspect: f32) -> (Vec<V3>, Vec<V3>) {
    let step = std::f32::consts::TAU / resolution as f32;
    let unit: Vec<V3> = (0..resolution).map(|j| {
        let a = j as f32 * step;
        [a.cos(), a.sin(), 0.0]
    }).collect();
    let scaled = unit.iter().map(|u| [u[0] * aspect, u[1], u[2]]).collect();
    (unit, scaled)
}

/// Curve to Mesh's vertices: per point `i` (its frame's tangent, normal and radius) a ring of the profile's points.
pub fn sweep(pts: &[Point], frames: &[Frame], profile: &[V3], positions: &mut [V3]) {
    let r = profile.len();
    for (i, (q, fr)) in pts.iter().zip(frames).enumerate() {
        let (t, n) = (fr.tangent, fr.normal);
        let b = normalize(cross(t, n));
        let (nr, br, tr) = (scale(n, fr.radius), scale(b, fr.radius), scale(t, fr.radius));
        for (j, pr) in profile.iter().enumerate() {
            let o = add(add(scale(nr, pr[0]), scale(br, pr[1])), scale(tr, pr[2]));
            positions[i * r + j] = add(q.p, o);
        }
    }
}

/// Curve to Mesh's faces of an open curve of `points` swept by a closed profile of `ring` points.
pub fn faces(points: usize, ring: usize, out: &mut Vec<[u32; 4]>) {
    out.clear();
    for i in 0..points.saturating_sub(1) {
        let (a, b) = ((i * ring) as u32, ((i + 1) * ring) as u32);
        for j in 0..ring as u32 {
            let k = (j + 1) % ring as u32;
            out.push([a + j, a + k, b + k, b + j]);
        }
    }
}

/// Blender's triangles of the quads (`loop_triangles`), two a quad in order.
pub fn split(faces: &[[u32; 4]], positions: &[V3], out: &mut [[u32; 3]]) {
    for (f, quad) in faces.iter().enumerate() {
        let p = quad.map(|v| positions[v as usize]);
        let (e1, e2, e3) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0]));
        if dot(cross(e1, e2), cross(e2, e3)) < 0.0 {
            out[2 * f] = [quad[0], quad[1], quad[3]];
            out[2 * f + 1] = [quad[1], quad[2], quad[3]];
        } else {
            out[2 * f] = [quad[0], quad[1], quad[2]];
            out[2 * f + 1] = [quad[0], quad[2], quad[3]];
        }
    }
}

/// `n` (normal to `a`) turned by the smallest rotation taking tangent `a` to `b`.
fn transport(n: V3, a: V3, b: V3) -> V3 {
    let axis = cross(a, b);
    let len = norm(axis);
    if len == 0.0 {
        return n;
    }
    let angle = if dot(a, b) >= 0.0 {
        2.0 * (norm(sub(a, b)) / 2.0).min(1.0).asin()
    } else {
        std::f32::consts::PI - 2.0 * (norm(add(a, b)) / 2.0).min(1.0).asin()
    };
    rotate(n, scale(axis, 1.0 / len), angle)
}

/// `v` turned about the unit `axis` by `angle` (right hand).
fn rotate(v: V3, axis: V3, angle: f32) -> V3 {
    let (s, c) = angle.sin_cos();
    let cr = cross(axis, v);
    let d = dot(axis, v) * (1.0 - c);
    [0, 1, 2].map(|k| v[k] * c + cr[k] * s + axis[k] * d)
}

/// Blender's vertex normals of the quads `faces` (see the module's doc); `sums` scratch.
pub fn vertex_normals(faces: &[[u32; 4]], pos: &[V3], sums: &mut Vec<V3>, out: &mut [V3]) {
    sums.clear();
    sums.resize(pos.len(), [0.0; 3]);
    for quad in faces {
        let p = quad.map(|v| pos[v as usize]);
        let mut nor = [0.0f32; 3];
        for i in 0..4 {
            let (a, b) = (p[(i + 3) % 4], p[i]);
            nor = add(nor, [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]);
        }
        let nor = normalize(nor);
        for i in 0..4 {
            let ea = normalize(sub(p[(i + 3) % 4], p[i]));
            let eb = normalize(sub(p[(i + 1) % 4], p[i]));
            let s = &mut sums[quad[i] as usize];
            *s = add(*s, scale(nor, acos_approx(dot(ea, eb))));
        }
    }
    for (o, s) in out.iter_mut().zip(sums.iter()) {
        *o = normalize(*s);
    }
}

/// Blender's `acos` of a corner's cosine for vertex normals: a cubic in `|x|` times `sqrt(1 − |x|)`.
fn acos_approx(x: f32) -> f32 {
    let m = x.abs().min(1.0);
    let a = (1.0 - m).sqrt() * (1.570_796_3 + m * (-0.213_300_99 + m * (0.077_980_48 + m * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

fn lerp(a: &Point, b: &Point, t: f32) -> Point {
    let u = 1.0 - t;
    let mix = |x: f32, y: f32| u * x + t * y;
    Point {
        p: [0, 1, 2].map(|k| mix(a.p[k], b.p[k])),
        f: [0, 1, 2].map(|k| mix(a.f[k], b.f[k])),
        w: mix(a.w, b.w),
        s: mix(a.s, b.s),
    }
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn norm(a: V3) -> f32 {
    dot(a, a).sqrt()
}
/// `a / |a|` (zero stays zero).
#[inline]
fn normalize(a: V3) -> V3 {
    let n = norm(a);
    if n > 0.0 { [a[0] / n, a[1] / n, a[2] / n] } else { [0.0; 3] }
}
