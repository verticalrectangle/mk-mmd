//! Geometry toolkit for the model's part builders: a polygon mesh ([`Geo`]), rotations, curves, surfaces and mesh analysis.
//!
//! Grade B against the Python's `model/geo.py` for positions and uv, grade A for topology and numbering.
//!
//! Conventions
//! - Model space: metres, Z up, the character faces -Y, its left is +X, feet at z = 0, centred on x = 0.
//! - Faces (tris, quads or ngons) are wound counter-clockwise seen from OUTSIDE.
//! - UVs are per face corner, in face order; v points UP. Since they are per corner a seam never needs duplicated vertices:
//!   closed surfaces store their own u = 1 (or v = 1) corner values.
//! - `face_mat` indexes the material list of the mesh the faces end up in.
//! - Euler angles are Blender 'XYZ': R = Rz(rz) Ry(ry) Rx(rx). A *frame* is a matrix whose COLUMNS are the orthonormal
//!   right-handed axes (x, y, z).
//! - A path is a polyline in space, a profile one in a local plane; both are CCW unless stated otherwise.
//!
//! Vertex layouts (builders rely on them to attach weights and morphs per ring)
//! - loft / sweep / tube / ribbon / surface / plane / cylinder: vertex (ring r, column j) has index r * nv + j. Fan-cap centre
//!   vertices are appended after the ring vertices: the start cap's first, then the end's. Side quads come first (ring-major,
//!   column-minor), then the start cap, then the end cap.
//! - revolve / uv_sphere / capsule: one block per profile point, bottom to top; a block holds one vertex per angular sample
//!   (`segments` for a full turn, `segments + 1` for a partial one); a profile point with r ~ 0 is a single pole vertex.
//! - box / quad_sphere: welded lattice vertices in raster order (x slowest); faces ordered +X, -X, +Y, -Y, +Z, -Z.
//!
//! UV layouts (all un-mirrored seen from outside)
//! - loft / sweep / tube: u around the ring (0..1), v along (by ring index for loft, by arc length for the others); caps are
//!   projected on their plane. ribbon: u across 0..1 (+B side = 1), v along.
//! - revolve and its kin: u = angle fraction from +X (counter-clockwise), v = arc-length fraction of the profile.
//! - box: the unfolded cross (middle row -X -Y +X +Y, +Z above and -Z below the -Y face), cells in true proportion.
//! - plane / disc: planar, 0..1.

use crate::mesh::Cells;
use crate::num::{Point, linspace};
use crate::shell::{Per, Rings, Scale};
use anyhow::{Result, bail, ensure};
use glam::{DMat3, DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

const TINY: f64 = 1e-12;

// ------------------------------------------------------------------------------------------------ faces
/// Polygons of any size, one after another in one list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Faces {
    /// The vertices of every corner, face after face.
    pub flat: Vec<u32>,
    /// Where each face ends in `flat`.
    pub ends: Vec<u32>,
}

impl Faces {
    pub fn with_capacity(faces: usize, corners: usize) -> Faces {
        Faces { flat: Vec::with_capacity(corners), ends: Vec::with_capacity(faces) }
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The corners of face i, as places in `flat` (and in the uv).
    pub fn span(&self, i: usize) -> std::ops::Range<usize> {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        start..self.ends[i] as usize
    }

    pub fn push(&mut self, face: impl IntoIterator<Item = u32>) {
        self.flat.extend(face);
        self.ends.push(self.flat.len() as u32);
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u32]> + Clone {
        (0..self.len()).map(|i| &self[i])
    }

    /// Every directed edge a -> b of every face, corner after corner.
    pub fn directed_edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.iter().flat_map(|f| (0..f.len()).map(move |i| (f[i], f[(i + 1) % f.len()])))
    }

    /// `corners` with each face's own turned round.
    fn reversed<T: Clone>(&self, corners: &[T]) -> Vec<T> {
        let mut out = corners.to_vec();
        for i in 0..self.len() {
            out[self.span(i)].reverse();
        }
        out
    }
}

impl std::ops::Index<usize> for Faces {
    type Output = [u32];
    fn index(&self, i: usize) -> &[u32] {
        &self.flat[self.span(i)]
    }
}

impl<const N: usize> FromIterator<[u32; N]> for Faces {
    fn from_iter<I: IntoIterator<Item = [u32; N]>>(faces: I) -> Faces {
        let mut out = Faces::default();
        faces.into_iter().for_each(|f| out.push(f));
        out
    }
}

// ------------------------------------------------------------------------------------------------ math
/// Normalised; a zero-length vector (<= 1e-12) stays zero instead of becoming NaN.
pub fn unit(v: DVec3) -> DVec3 {
    let n = v.length();
    if n > TINY { v / n } else { DVec3::ZERO }
}

/// Rotation about +X by `a` radians (right-handed).
pub fn rot_x(a: f64) -> DMat3 {
    let (s, c) = a.sin_cos();
    DMat3::from_cols_array(&[1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c])
}

/// Rotation about +Y by `a` radians (right-handed).
pub fn rot_y(a: f64) -> DMat3 {
    let (s, c) = a.sin_cos();
    DMat3::from_cols_array(&[c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c])
}

/// Rotation about +Z by `a` radians (right-handed).
pub fn rot_z(a: f64) -> DMat3 {
    let (s, c) = a.sin_cos();
    DMat3::from_cols_array(&[c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0])
}

/// Rotation about an arbitrary axis (Rodrigues' formula, right-handed), `angle` in radians. A zero axis is an error.
pub fn rot_axis(axis: DVec3, angle: f64) -> Result<DMat3> {
    ensure!(axis.length() > TINY, "rot_axis: zero-length axis");
    Ok(about(unit(axis), angle))
}

/// [`rot_axis`] for a unit axis.
fn about(k: DVec3, angle: f64) -> DMat3 {
    let (s, c) = angle.sin_cos();
    let (x, y, z, t) = (k.x, k.y, k.z, 1.0 - c);
    DMat3::from_cols_array(&[
        c + x * x * t, y * x * t + z * s, z * x * t - y * s,
        x * y * t - z * s, c + y * y * t, z * y * t + x * s,
        x * z * t + y * s, y * z * t - x * s, c + z * z * t,
    ])
}

/// Some unit vector perpendicular to the unit vector `a` (built from the world axis least aligned with it).
fn perp(a: DVec3) -> DVec3 {
    let m = a.abs();
    let e = if m.x <= m.y && m.x <= m.z { DVec3::X } else if m.y <= m.z { DVec3::Y } else { DVec3::Z };
    unit(a.cross(e))
}

/// Shortest rotation taking the direction `a` onto the direction `b` (a zero vector gives the identity). Antiparallel ones
/// give a half turn about an arbitrary axis perpendicular to `a` (accurate for nearly antiparallel input too).
pub fn rot_between(a: DVec3, b: DVec3) -> DMat3 {
    let (a, b) = (unit(a), unit(b));
    if a == DVec3::ZERO || b == DVec3::ZERO {
        return DMat3::IDENTITY;
    }
    let (c, v) = (a.dot(b), a.cross(b));
    let s = v.length();
    if c < 0.0 && s < 1e-3 {
        // half turn a -> -a (exact), then the tiny remaining rotation -a -> b
        return rot_between(-a, b) * about(perp(a), PI);
    }
    if s == 0.0 { DMat3::IDENTITY } else { about(unit(v / s), s.atan2(c)) }
}

/// Unit vector perpendicular to `a` from the first of the axes that is not too aligned with it.
fn world_perp(a: DVec3, order: [DVec3; 3]) -> DVec3 {
    let near = |e: DVec3| e - e.dot(a) * a;
    order.into_iter().map(near).find(|w| w.length() > 0.5).map_or_else(|| perp(a), unit)
}

/// Orthonormal right-handed frame whose COLUMNS are the axes (x, y, z).
///
/// z, x, y: up to three axis directions (need not be unit; zero vectors are ignored), at least one is required. up: roll hint
/// (world Z almost everywhere), only used when a single axis is given.
///
/// Priority when several axes are given: z, then x, then y: the first is kept exactly, the second is orthogonalised against it
/// (ignored when parallel to it), the third is the cross product (a third given axis is ignored).
/// With a single axis the roll is chosen with the `up` hint:
/// - z given: x = up x z (horizontal), y = z x x (up-ish): "look-at", z forward, y up
/// - x given: y = up x x (horizontal), z = x x y (up-ish): z-up frames, x along a bone
/// - y given: x = y x up (horizontal), z = x x y (up-ish)
///
/// When the given axis is parallel to `up` (or `up` is zero) the horizontal axis falls back to a world axis (X for z / y given,
/// Y for x given), so the frame of z = (0, 0, 1) is the identity and nothing is ever NaN.
pub fn frame_from(z: Option<DVec3>, x: Option<DVec3>, y: Option<DVec3>, up: DVec3) -> Result<DMat3> {
    let given = [('z', z), ('x', x), ('y', y)].map(|(name, v)| (name, v.map_or(DVec3::ZERO, unit)));
    let mut given = given.into_iter().filter(|(_, v)| *v != DVec3::ZERO);
    let Some((first, a)) = given.next() else {
        bail!("frame_from needs at least one non-zero axis (x, y or z)");
    };
    let second = given.map(|(name, v)| (name, v - v.dot(a) * a)).find(|(_, w)| w.length() > 1e-6);
    let (x, y, z) = match (first, second.map(|(name, w)| (name, unit(w)))) {
        ('z', Some(('x', b))) => (b, a.cross(b), a),
        ('z', Some((_, b))) => (b.cross(a), b, a),
        (_, Some((_, b))) => (a, b, a.cross(b)), // x, then y
        (first, None) => {
            let h = unit(up).cross(a);
            let flat = (h.length() >= 1e-6).then(|| unit(h));
            let xyz = [DVec3::X, DVec3::Y, DVec3::Z];
            match first {
                'z' => {
                    let x = flat.unwrap_or_else(|| world_perp(a, xyz));
                    (x, a.cross(x), a)
                }
                'x' => {
                    let y = flat.unwrap_or_else(|| world_perp(a, [DVec3::Y, DVec3::X, DVec3::Z]));
                    (a, y, a.cross(y))
                }
                _ => {
                    let x = flat.map_or_else(|| world_perp(a, xyz), |h| -h);
                    (x, a, x.cross(a))
                }
            }
        }
    };
    Ok(DMat3::from_cols(x, y, z))
}

/// Rotation of a Blender 'XYZ' Euler triple (radians): R = Rz(rz) Ry(ry) Rx(rx).
pub fn matrix_xyz(e: DVec3) -> DMat3 {
    rot_z(e.z) * rot_y(e.y) * rot_x(e.x)
}

/// Blender 'XYZ' Euler angles (rx, ry, rz) of a rotation, so that `matrix_xyz(euler_xyz(r)) == r`.
///
/// ry lies in [-pi/2, pi/2]; rx and rz in [-pi, pi]. At gimbal lock (|ry| = pi/2) rz is set to 0 and rx takes the whole remaining
/// angle. Close to gimbal lock the two angles are re-solved from the well-conditioned entries, so the round trip stays accurate
/// to about 1e-15.
pub fn euler_xyz(r: DMat3) -> DVec3 {
    let (cx, cy_, cz) = (r.x_axis, r.y_axis, r.z_axis);
    let sb = -cx.z;
    let cy = cx.x.hypot(cx.y);
    let mut e = DVec3::new(cy_.z.atan2(cz.z), sb.atan2(cy), cx.y.atan2(cx.x));
    if cy < 1e-2 {
        let wrap = |a: f64| (a + PI).rem_euclid(TAU) - PI;
        let s = if sb >= 0.0 { 1.0 } else { -1.0 };
        let eta = cy * cy / (1.0 + sb.abs()); // 1 - |sin ry|, without cancellation
        let (a0, c0) = (e.x, e.z);
        let (sz, (sa, ca)) = (c0.sin(), a0.sin_cos());
        let phi = (-cz.y - s * eta * sz * ca).atan2(cy_.y + s * eta * sz * sa); // = rx - s * rz
        let delta = wrap(phi - (a0 - s * c0));
        let lock = cy < 1e-15;
        e.x = wrap(if lock { phi } else { a0 + 0.5 * delta });
        e.z = wrap(if lock { 0.0 } else { c0 - 0.5 * s * delta });
    }
    e + 0.0 // no negative zeros
}

/// A local axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

/// Euler XYZ angles (radians) of a rotation whose local `axis` points along `direction` (need not be unit). up: roll hint, see
/// [`frame_from`].
pub fn euler_for_axis(direction: DVec3, axis: Axis, up: DVec3) -> Result<DVec3> {
    let d = |a: Axis| (a == axis).then_some(direction);
    Ok(euler_xyz(frame_from(d(Axis::Z), d(Axis::X), d(Axis::Y), up)?))
}

/// Euler XYZ angles (radians) of the frame `frame_from(z, x, y, up)` (see there for the axis priority and the roll rule).
pub fn euler_from_axes(x: Option<DVec3>, y: Option<DVec3>, z: Option<DVec3>, up: DVec3) -> Result<DVec3> {
    Ok(euler_xyz(frame_from(z, x, y, up)?))
}

/// Where a rigid body's capsule lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    pub location: DVec3,
    /// XYZ Euler (radians) of the rotation taking the capsule's height axis (+Z) onto the segment.
    pub rotation: DVec3,
    pub radius: f64,
    /// The straight section between the hemisphere centres.
    pub height: f64,
}

/// The capsule spanning two points. inclusive false: a and b ARE the hemisphere centres, height = |b - a|; true: a and b are the
/// extreme tips, height = max(|b - a| - 2 radius, 0). A zero-length segment is not turned.
pub fn capsule_between(a: DVec3, b: DVec3, radius: f64, inclusive: bool) -> Capsule {
    let d = b - a;
    let length = d.length();
    Capsule {
        location: (a + b) * 0.5,
        rotation: if length > TINY { euler_for_axis(d, Axis::Z, DVec3::Z).unwrap_or_default() } else { DVec3::ZERO },
        radius,
        height: if inclusive { (length - 2.0 * radius).max(0.0) } else { length },
    }
}

/// p' = R (p * scale) + t: scale, then rotate, then translate.
pub fn transform_points(p: &mut [DVec3], r: DMat3, t: DVec3, scale: DVec3) {
    for p in p {
        *p = r * (*p * scale) + t;
    }
}

// ------------------------------------------------------------------------------------------------ curves
/// Cumulative arc length along a polyline: first entry 0, last = total length.
pub fn arclength<P: Point>(path: &[P]) -> Vec<f64> {
    let mut s = Vec::with_capacity(path.len());
    let mut sum = 0.0;
    s.push(0.0);
    for w in path.windows(2) {
        sum += (w[1] - w[0]).len();
        s.push(sum);
    }
    s
}

/// The arc length up to every point as a share of the whole; None when the path has no length.
fn arc_share<P: Point>(path: &[P], closed: bool) -> Option<Vec<f64>> {
    let mut s = arclength(path);
    if closed {
        s.push(s[s.len() - 1] + (path[0] - path[path.len() - 1]).len());
    }
    let total = s[s.len() - 1];
    (total > 0.0).then(|| {
        s.iter_mut().for_each(|x| *x /= total);
        s
    })
}

/// Cumulative arc-length fraction along a polyline from 0 to 1 (one more entry when closed); even steps without length.
fn arc_fraction<P: Point>(path: &[P], closed: bool) -> Vec<f64> {
    arc_share(path, closed).unwrap_or_else(|| linspace(0.0, 1.0, path.len() + closed as usize).collect())
}

/// A path looked up by how far along it one is. closed: from the last point back to the first (do not repeat it), round and round.
#[derive(Clone, Debug)]
pub struct Track<P> {
    pub p: Vec<P>,
    /// How far along each point is; for a closed path the whole length last.
    pub s: Vec<f64>,
    pub closed: bool,
}

impl<P: Point> Track<P> {
    /// Points that repeat the one before are left out: every piece has a direction.
    pub fn new(points: &[P], closed: bool) -> Result<Track<P>> {
        let mut p: Vec<P> = Vec::with_capacity(points.len());
        for &x in points {
            if p.last().is_none_or(|&l| (x - l).len() > 0.0) {
                p.push(x);
            }
        }
        if closed && p.len() > 1 && (p[0] - p[p.len() - 1]).len() == 0.0 {
            p.pop();
        }
        ensure!(p.len() >= 2, "a path needs at least two different points");
        let mut s = arclength(&p);
        if closed {
            s.push(s[p.len() - 1] + (p[0] - p[p.len() - 1]).len());
        }
        Ok(Track { p, s, closed })
    }

    pub fn length(&self) -> f64 {
        self.s[self.s.len() - 1]
    }

    /// The piece `s` lies on and how far along the path it is. An open path is held to its ends.
    fn piece(&self, s: f64) -> (usize, f64) {
        let s = if self.closed { s.rem_euclid(self.length()) } else { s.clamp(0.0, self.length()) };
        (self.s.partition_point(|&x| x <= s).saturating_sub(1).min(self.s.len() - 2), s)
    }

    /// The point and the unit direction of travel `s` along.
    pub fn at(&self, s: f64) -> (P, P) {
        let (i, s) = self.piece(s);
        let (a, b) = (self.p[i], self.p[(i + 1) % self.p.len()]);
        let len = self.s[i + 1] - self.s[i];
        (a + (b - a) * ((s - self.s[i]) / len), (b - a) / len)
    }
}

/// Resample a polyline to n equally spaced points (by arc length). closed: the last point joins the first (do not repeat it).
/// Open paths keep both end points; closed ones return n points around the loop starting at the first (the end is not
/// repeated). A path of zero total length returns its first point n times.
pub fn resample<P: Point>(path: &[P], n: usize, closed: bool) -> Result<Vec<P>> {
    ensure!(n >= 1, "n must be >= 1");
    let at = |i: usize| path[i % path.len()];
    let mut s = arclength(path);
    if closed {
        s.push(s[s.len() - 1] + (at(path.len()) - at(path.len() - 1)).len());
    }
    let total = s[s.len() - 1];
    if s.len() < 2 || total <= 0.0 {
        return Ok(vec![path[0]; n]);
    }
    let pick = |t: f64| {
        let i = s.partition_point(|&x| x <= t).saturating_sub(1).min(s.len() - 2);
        let seg = s[i + 1] - s[i];
        at(i) + (at(i + 1) - at(i)) * if seg > 0.0 { (t - s[i]) / seg } else { 0.0 }
    };
    Ok(if closed {
        let step = total / n as f64;
        (0..n).map(|i| pick(i as f64 * step)).collect()
    } else {
        linspace(0.0, total, n).map(pick).collect()
    })
}

/// Catmull-Rom spline through `points`, evaluated with the Barry-Goldman pyramid; it passes exactly through all of them.
///
/// samples_per_segment: samples per control-point interval (8 is usual). closed: join the last point back to the first (needs 3
/// points, otherwise ignored; do not repeat the first point). alpha: 0.5 = centripetal (usual: no cusps or self-loops on uneven
/// spacing), 0 uniform, 1 chordal.
/// Open gives (k - 1) * samples + 1 points (end points included), closed k * samples (the first point is not repeated). The end
/// tangents of an open spline come from mirrored phantom points; coincident neighbours are handled.
pub fn catmull_rom<P: Point>(points: &[P], samples_per_segment: usize, closed: bool, alpha: f64) -> Vec<P> {
    let (k, sps) = (points.len(), samples_per_segment.max(1));
    if k < 2 {
        return points.to_vec();
    }
    let closed = closed && k >= 3;
    let at = |i: isize| -> P {
        let n = k as isize;
        if closed {
            points[i.rem_euclid(n) as usize]
        } else if i < 0 {
            points[0] * 2.0 - points[1]
        } else if i >= n {
            points[k - 1] * 2.0 - points[k - 2]
        } else {
            points[i as usize]
        }
    };
    let interval = |a: P, b: P| {
        let d = (b - a).len();
        (if alpha == 0.5 { d.sqrt() } else { d.powf(alpha) }).max(1e-12)
    };
    let segments = if closed { k } else { k - 1 };
    let mut out = Vec::with_capacity(segments * sps + 1);
    for i in 0..segments as isize {
        let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        let (d01, d12, d23) = (interval(p0, p1), interval(p1, p2), interval(p2, p3));
        let t2 = d01 + d12;
        out.push(p1); // exact interpolation at the knots
        out.extend((1..sps).map(|j| {
            let u = j as f64 / sps as f64;
            let t = d01 + u * d12; // t0 = 0, t1 = d01, t2 = d01 + d12, t3 = t2 + d23
            let a1 = p0 + (p1 - p0) * (t / d01);
            let a2 = p1 + (p2 - p1) * u;
            let a3 = p2 + (p3 - p2) * ((t - t2) / d23);
            let b1 = a1 + (a2 - a1) * (t / t2);
            let b2 = a2 + (a3 - a2) * ((t - d01) / (t2 + d23 - d01));
            b1 + (b2 - b1) * u
        }));
    }
    if !closed {
        out.push(points[k - 1]);
    }
    out
}

/// Cubic Bezier curve from p0 to p3: n samples (16 is usual), evenly spaced in the parameter, both ends included.
pub fn bezier<P: Point>(p0: P, p1: P, p2: P, p3: P, n: usize) -> Vec<P> {
    linspace(0.0, 1.0, n)
        .map(|t| {
            let m = 1.0 - t;
            p0 * (m * m * m) + p1 * (3.0 * m * m * t) + p2 * (3.0 * m * t * t) + p3 * (t * t * t)
        })
        .collect()
}

/// Unit vector perpendicular to the unit tangent `t`, closest to `up` (then X, Y, Z as fallbacks).
fn first_normal(t: DVec3, up: DVec3) -> DVec3 {
    [up, DVec3::X, DVec3::Y, DVec3::Z]
        .into_iter()
        .map(|c| unit(c) - unit(c).dot(t) * t)
        .find(|w| w.length() > 1e-6)
        .map_or_else(|| perp(t), |w| w / w.length())
}

/// One double-reflection step (Wang et al. 2008): carry the normal `r` from x0 (tangent t0) to x1 (tangent t1).
fn transport(x0: DVec3, x1: DVec3, t0: DVec3, t1: DVec3, r: DVec3) -> DVec3 {
    let v1 = x1 - x0;
    let c1 = v1.dot(v1);
    if c1 < 1e-30 {
        return r;
    }
    let rl = r - (2.0 / c1) * v1.dot(r) * v1;
    let tl = t0 - (2.0 / c1) * v1.dot(t0) * v1;
    let v2 = t1 - tl;
    let c2 = v2.dot(v2);
    if c2 < 1e-30 { rl } else { rl - (2.0 / c2) * v2.dot(rl) * v2 }
}

/// A frame of a path: unit tangent, normal, and binormal b = t x n ((n, b, t) is right-handed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub t: DVec3,
    pub n: DVec3,
    pub b: DVec3,
}

/// Rotation-minimising frames along a polyline, by the double-reflection method.
///
/// up: hint for the FIRST normal (None: world Z): it is `up` projected perpendicular to the tangent; when the tangent is parallel
/// to it world X is used (then Y, Z). closed: the path is a loop (do not repeat the first point): tangents wrap and the twist
/// the transport gathers is spread evenly along the loop so that the frames meet.
/// Tangents are central differences, one-sided at open ends; coincident points inherit the nearest valid tangent. Frames never
/// flip on straight paths, helices or sharp bends.
pub fn rmf_frames(path: &[DVec3], up: Option<DVec3>, closed: bool) -> Result<Vec<Frame>> {
    let k = path.len();
    ensure!(k >= 2, "rmf_frames: path must be (k >= 2, 3)");
    ensure!(!closed || k >= 3, "rmf_frames: a closed path needs at least 3 points");
    let mut out: Vec<Frame> = (0..k)
        .map(|i| {
            let d = if closed {
                path[(i + 1) % k] - path[(i + k - 1) % k]
            } else {
                path[(i + 1).min(k - 1)] - path[i.saturating_sub(1)]
            };
            Frame { t: unit(d), n: DVec3::ZERO, b: DVec3::ZERO }
        })
        .collect();
    // a zero tangent takes the last valid one before it, or the first of all
    let mut last = out.iter().map(|f| f.t).find(|t| *t != DVec3::ZERO).unwrap_or(DVec3::Z);
    for f in &mut out {
        if f.t == DVec3::ZERO {
            f.t = last;
        }
        last = f.t;
    }
    out[0].n = first_normal(out[0].t, up.unwrap_or(DVec3::Z));
    for i in 0..k - 1 {
        out[i + 1].n = transport(path[i], path[i + 1], out[i].t, out[i + 1].t, out[i].n);
    }
    if closed {
        let (first, end) = (out[0], out[k - 1]);
        let r_end = transport(path[k - 1], path[0], end.t, first.t, end.n);
        let phi = first.t.dot(r_end.cross(first.n)).atan2(r_end.dot(first.n));
        if phi != 0.0
            && let Some(share) = arc_share_scaled(path, phi)
        {
            for (f, a) in out.iter_mut().zip(share) {
                f.n = f.n * a.cos() + f.t.cross(f.n) * a.sin();
            }
        }
    }
    for f in &mut out {
        f.n = unit(f.n - f.n.dot(f.t) * f.t);
        f.b = f.t.cross(f.n);
    }
    Ok(out)
}

/// `phi` times the arc length up to every point of a loop, over the loop's length.
fn arc_share_scaled(path: &[DVec3], phi: f64) -> Option<Vec<f64>> {
    let s = arclength(path);
    let total = s[s.len() - 1] + (path[0] - path[path.len() - 1]).length();
    (total > 0.0).then(|| s.iter().map(|x| phi * x / total).collect())
}

/// CCW circle profile for [`sweep`]: `sides` points (16 is usual); start: angle (radians) of the first point, measured from the
/// profile's x axis (= the frame normal).
pub fn circle_profile(sides: usize, radius: f64, start: f64) -> Vec<DVec2> {
    around(sides, start).map(|(c, s)| DVec2::new(c, s) * radius).collect()
}

fn around(n: usize, start: f64) -> impl Iterator<Item = (f64, f64)> + Clone {
    (0..n).map(move |j| {
        let a = start + TAU * j as f64 / n as f64;
        (a.cos(), a.sin())
    })
}

/// The profile counter-clockwise (the orientation [`sweep`] needs for outward normals): reversed when its area was negative.
pub fn ccw(mut profile: Vec<DVec2>) -> Vec<DVec2> {
    if crate::shell::polygon_area(&profile) < 0.0 {
        profile.reverse();
    }
    profile
}

// ------------------------------------------------------------------------------------------------ Geo container
/// A polygon mesh. Use [`check`] to validate it, [`Geo::to_mesh`] to make a [`PartMesh`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geo {
    pub verts: Vec<DVec3>,
    pub faces: Faces,
    /// Per face corner (v up).
    pub uv: Option<Vec<DVec2>>,
    pub face_mat: Option<Vec<u32>>,
}

impl Geo {
    pub fn new(verts: Vec<DVec3>, faces: Faces) -> Geo {
        Geo { verts, faces, uv: None, face_mat: None }
    }

    pub fn n_verts(&self) -> usize {
        self.verts.len()
    }

    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// Total number of face corners = number of entries a uv must have.
    pub fn n_corners(&self) -> usize {
        self.faces.flat.len()
    }

    /// p' = R (p * scale) + t (scale in the local axes, applied first). The winding (and the UV corner order with it) is flipped
    /// when the transform mirrors, so the faces keep pointing outward.
    pub fn transformed(mut self, r: DMat3, t: DVec3, scale: DVec3) -> Geo {
        transform_points(&mut self.verts, r, t, scale);
        if (r * DMat3::from_diagonal(scale)).determinant() < 0.0 { self.flipped() } else { self }
    }

    pub fn translated(mut self, t: DVec3) -> Geo {
        self.verts.iter_mut().for_each(|p| *p += t);
        self
    }

    /// Every face reversed: outward becomes inward. Each corner keeps its UV value.
    pub fn flipped(mut self) -> Geo {
        self.uv = self.uv.map(|uv| self.faces.reversed(&uv));
        self.faces.flat = self.faces.reversed(&self.faces.flat);
        self
    }

    /// Mirrored across x = 0 with the winding fixed so faces still point outward; every corner keeps its UV value (the mirror
    /// image shares the texture layout, mirrored on the model).
    pub fn mirrored_x(mut self) -> Geo {
        self.verts.iter_mut().for_each(|p| p.x = -p.x);
        self.flipped()
    }

    /// Unit vertex normals (see [`vertex_normals`]).
    pub fn normals(&self, weight: Weight) -> Vec<DVec3> {
        vertex_normals(&self.verts, &self.faces, weight)
    }

    /// All faces in material slot `index`.
    pub fn with_material(mut self, index: u32) -> Geo {
        self.face_mat = Some(vec![index; self.n_faces()]);
        self
    }

    /// uv' = uv * scale + offset (place a primitive's UV island in an atlas). No-op without UVs.
    pub fn uv_scaled(mut self, scale: DVec2, offset: DVec2) -> Geo {
        self.uv.iter_mut().flatten().for_each(|p| *p = *p * scale + offset);
        self
    }

    /// Lowest and highest corner of the vertices; zeros for an empty mesh.
    pub fn bbox(&self) -> (DVec3, DVec3) {
        if self.verts.is_empty() {
            return (DVec3::ZERO, DVec3::ZERO);
        }
        self.verts.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
    }

    /// The mesh part of a model made of these faces, with `mats` for materials; the rest is set on the result (see
    /// [`PartMesh::validate`]). `face_mat` is dropped when there is at most one material (= all faces in the first).
    pub fn to_mesh(self, name: impl Into<String>, mats: Vec<String>) -> Result<PartMesh> {
        let out = PartMesh {
            name: name.into(),
            verts: self.verts,
            faces: self.faces,
            uv: self.uv,
            face_mat: self.face_mat.filter(|_| mats.len() > 1),
            mats,
            ..Default::default()
        };
        out.validate()?;
        Ok(out)
    }
}

/// One mesh of a model: what the part builders hand to the assembler (`model/part.py`'s `Mesh`).
#[derive(Clone, Debug, PartialEq)]
pub struct PartMesh {
    /// Object name, e.g. "face", "hair_bangs".
    pub name: String,
    /// Model space.
    pub verts: Vec<DVec3>,
    /// Tris and quads; ngons are triangulated by the assembler.
    pub faces: Faces,
    /// Per face corner, in face order.
    pub uv: Option<Vec<DVec2>>,
    /// Index into `mats` per face; None = all the first.
    pub face_mat: Option<Vec<u32>>,
    /// Material names used by this mesh.
    pub mats: Vec<String>,
    /// Bone name and a weight per vertex; normalised and capped at 4 bones by the assembler.
    pub weights: Vec<(String, Vec<f64>)>,
    /// Morph name and an offset per vertex (m); the same name across meshes = one morph.
    pub morphs: Vec<(String, Vec<DVec3>)>,
    /// Custom vertex normals (anime face shading), None = computed.
    pub normals: Option<Vec<DVec3>>,
    pub sharp: Vec<[u32; 2]>,
    /// Catmull-Clark levels applied by the assembler before export.
    pub subsurf: u32,
    /// Subdivision creases: a vertex pair and its weight 0..1. A pair given twice counts as its last one.
    pub crease: Vec<([u32; 2], f64)>,
    pub smooth: bool,
}

impl Default for PartMesh {
    fn default() -> Self {
        PartMesh {
            name: String::new(), verts: Vec::new(), faces: Faces::default(), uv: None, face_mat: None, mats: Vec::new(),
            weights: Vec::new(), morphs: Vec::new(), normals: None, sharp: Vec::new(), subsurf: 0, crease: Vec::new(),
            smooth: true,
        }
    }
}

impl PartMesh {
    /// An error for lists that do not fit the mesh (uv, weights, morphs, normals, materials).
    pub fn validate(&self) -> Result<()> {
        let (name, n) = (&self.name, self.verts.len());
        if let Some(uv) = &self.uv {
            let c = self.faces.flat.len();
            ensure!(uv.len() == c, "to_mesh({name}): uv has {} rows, faces have {c} corners", uv.len());
        }
        if let Some(m) = &self.face_mat {
            let nf = self.faces.len();
            ensure!(m.len() == nf, "to_mesh({name}): face_mat length {} != {nf} faces", m.len());
            let k = self.mats.len();
            ensure!(m.iter().all(|&i| (i as usize) < k), "to_mesh({name}): face_mat indexes outside the {k} materials");
        }
        for (b, w) in &self.weights {
            ensure!(w.len() == n, "to_mesh({name}): weights['{b}'] must be ({n},), got ({},)", w.len());
        }
        for (k, m) in &self.morphs {
            ensure!(m.len() == n, "to_mesh({name}): morph '{k}' must be ({n}, 3), got ({}, 3)", m.len());
        }
        if let Some(m) = &self.normals {
            ensure!(m.len() == n, "to_mesh({name}): normals must be ({n}, 3), got ({}, 3)", m.len());
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------ analysis
/// How much a face counts in a vertex normal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weight {
    /// By its interior angle at the vertex, so the result does not depend on how a surface is tessellated.
    #[default]
    Angle,
    Area,
    Uniform,
}

/// Newell's vector of a face (length = 2 * area), or None for a degenerate one.
fn newell(verts: &[DVec3], f: &[u32]) -> (DVec3, bool) {
    let p = |i: usize| verts[f[i % f.len()] as usize];
    let n = f.len();
    let cen = (0..n).map(p).sum::<DVec3>() / n as f64;
    let (mut raw, mut l2) = (DVec3::ZERO, 0.0f64);
    for i in 0..n {
        raw += (p(i) - cen).cross(p(i + 1) - cen);
        l2 = l2.max((p(i + 1) - p(i)).length_squared());
    }
    (raw, raw.length() > 1e-9 * l2.max(1e-300))
}

/// Smooth per-vertex normals. Quads and ngons use Newell's method; degenerate faces are ignored. A vertex without a valid face
/// gets (0, 0, 0).
pub fn vertex_normals(verts: &[DVec3], faces: &Faces, weight: Weight) -> Vec<DVec3> {
    let mut out = vec![DVec3::ZERO; verts.len()];
    for f in faces.iter() {
        let (raw, valid) = newell(verts, f);
        if !valid {
            continue;
        }
        let ln = raw.length();
        let nh = raw / ln;
        let k = f.len();
        for i in 0..k {
            let c = verts[f[i] as usize];
            let w = match weight {
                Weight::Angle => {
                    let (e1, e2) = (verts[f[(i + 1) % k] as usize] - c, verts[f[(i + k - 1) % k] as usize] - c);
                    e1.cross(e2).length().atan2(e1.dot(e2))
                }
                Weight::Area => 0.5 * ln,
                Weight::Uniform => 1.0,
            };
            out[f[i] as usize] += w * nh;
        }
    }
    out.iter_mut().for_each(|n| *n = unit(*n));
    out
}

/// Unit face normals (Newell's method); degenerate faces give (0, 0, 0).
pub fn face_normals(verts: &[DVec3], faces: &Faces) -> Vec<DVec3> {
    let normal = |f| {
        let (raw, valid) = newell(verts, f);
        if valid { raw / raw.length() } else { DVec3::ZERO }
    };
    faces.iter().map(normal).collect()
}

/// Face areas: half the length of the Newell vector (the area of the best-fit projection for non-planar polygons).
pub fn face_areas(verts: &[DVec3], faces: &Faces) -> Vec<f64> {
    faces.iter().map(|f| 0.5 * newell(verts, f).0.length()).collect()
}

/// The mean of each face's corner positions.
pub fn face_centers(verts: &[DVec3], faces: &Faces) -> Vec<DVec3> {
    faces.iter().map(|f| f.iter().map(|&i| verts[i as usize]).sum::<DVec3>() / f.len() as f64).collect()
}

/// Mean of all face corners.
fn corner_mean(verts: &[DVec3], faces: &Faces) -> DVec3 {
    faces.flat.iter().map(|&i| verts[i as usize]).sum::<DVec3>() / faces.flat.len() as f64
}

/// Six times the signed volume between a face (fan-triangulated) and the point `o`.
fn cone6(verts: &[DVec3], f: &[u32], o: DVec3) -> f64 {
    let p = |i: usize| verts[f[i] as usize] - o;
    (1..f.len().saturating_sub(1)).map(|i| p(0).dot(p(i).cross(p(i + 1)))).sum()
}

/// Signed volume enclosed by the faces: positive for closed meshes whose faces point outward, negative for inside-out ones. Only
/// meaningful for closed meshes (for an open surface it is the flux through it relative to the vertex centroid).
pub fn signed_volume(verts: &[DVec3], faces: &Faces) -> f64 {
    if faces.is_empty() {
        return 0.0;
    }
    let o = corner_mean(verts, faces);
    faces.iter().map(|f| cone6(verts, f, o)).sum::<f64>() / 6.0
}

/// An undirected edge (low, high), how many face corners use it, and how many of those from low to high.
#[derive(Clone, Copy, Debug)]
struct EdgeUse {
    edge: [u32; 2],
    count: u32,
    forward: u32,
}

/// Unique undirected edges with their usage, sorted (edges of a repeated vertex are skipped).
fn edge_uses(faces: &Faces) -> Vec<EdgeUse> {
    let mut all: Vec<u64> = faces
        .directed_edges()
        .filter(|(a, b)| a != b)
        .map(|(a, b)| ((a.min(b) as u64) << 33) | ((a.max(b) as u64) << 1) | (a < b) as u64)
        .collect();
    all.sort_unstable();
    all.chunk_by(|a, b| a >> 1 == b >> 1)
        .map(|c| EdgeUse {
            edge: [(c[0] >> 33) as u32, (c[0] >> 1) as u32],
            count: c.len() as u32,
            forward: c.iter().map(|x| (x & 1) as u32).sum(),
        })
        .collect()
}

/// Unique undirected edges, sorted, as (low, high) (edges of a repeated vertex are skipped).
pub fn edges(faces: &Faces) -> Vec<[u32; 2]> {
    edge_uses(faces).iter().map(|e| e.edge).collect()
}

/// Sorted (low, high) of the edges used by exactly one face (the open border of a surface; empty for a closed mesh).
pub fn boundary_edges(faces: &Faces) -> Vec<[u32; 2]> {
    edge_uses(faces).iter().filter(|e| e.count == 1).map(|e| e.edge).collect()
}

/// True when the mesh has no border: it has faces and no edge is used by a single one. Non-manifold edges (3+ faces) and winding
/// consistency are reported by [`check`], not here.
pub fn is_closed(faces: &Faces) -> bool {
    let e = edge_uses(faces);
    !e.is_empty() && e.iter().all(|e| e.count != 1)
}

/// The neighbours of each of `n` vertices through edges, in rising order (none for unused vertices).
pub fn adjacency(faces: &Faces, n: usize) -> Vec<Vec<u32>> {
    let mut adj = vec![Vec::new(); n];
    for [i, j] in edges(faces) {
        adj[i as usize].push(j);
        adj[j as usize].push(i);
    }
    adj.iter_mut().for_each(|a| a.sort_unstable());
    adj
}

/// Union-find whose root is the smallest member.
struct Groups(Vec<u32>);

impl Groups {
    fn new(n: usize) -> Groups {
        Groups((0..n as u32).collect())
    }

    fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            self.0[i as usize] = self.0[self.0[i as usize] as usize];
            i = self.0[i as usize];
        }
        i
    }

    fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
    }
}

/// Connected components of the vertices through shared faces: the label of each of `n` vertices (the smallest vertex index of its
/// component); vertices used by no face form their own component.
pub fn components(faces: &Faces, n: usize) -> Vec<u32> {
    let mut g = Groups::new(n);
    for f in faces.iter() {
        f[1..].iter().for_each(|&i| g.join(f[0], i));
    }
    (0..n as u32).map(|i| g.find(i)).collect()
}

/// Laplacian relaxation: each free vertex moves `lam` (0.5 is usual) of the way to the mean of its edge neighbours, repeated
/// `iterations` times (neighbours are taken from the previous pass). pin: vertices that never move; keep_boundary: vertices on
/// border edges never move. Plain Laplacian smoothing shrinks closed shapes.
pub fn smooth(verts: &mut [DVec3], faces: &Faces, iterations: usize, lam: f64, pin: &[u32], keep_boundary: bool) {
    let e = edge_uses(faces);
    if e.is_empty() {
        return;
    }
    let mut degree = vec![0.0; verts.len()];
    e.iter().flat_map(|e| e.edge).for_each(|i| degree[i as usize] += 1.0);
    pin.iter().for_each(|&i| degree[i as usize] = 0.0);
    if keep_boundary {
        e.iter().filter(|e| e.count == 1).flat_map(|e| e.edge).for_each(|i| degree[i as usize] = 0.0);
    }
    let mut sum = vec![DVec3::ZERO; verts.len()];
    for _ in 0..iterations {
        sum.fill(DVec3::ZERO);
        for e in &e {
            let [i, j] = e.edge.map(|i| i as usize);
            sum[i] += verts[j];
            sum[j] += verts[i];
        }
        for ((p, s), &d) in verts.iter_mut().zip(&sum).zip(&degree) {
            if d > 0.0 {
                *p += lam * (*s / d - *p);
            }
        }
    }
}

/// What [`check`] finds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Check {
    pub n_verts: usize,
    pub n_faces: usize,
    /// Face corners whose vertex index is out of range (the volume and the unused vertices are None then).
    pub bad_indices: usize,
    /// Faces with a repeated vertex or (near) zero area.
    pub n_degenerate: usize,
    /// Edges used by one face (0 for a closed surface).
    pub boundary_edges: usize,
    /// Edges used by 3 or more faces.
    pub non_manifold_edges: usize,
    /// Edges shared by two faces that traverse it in the same direction (mixed winding).
    pub inconsistent_edges: usize,
    /// Positive for outward-facing closed meshes.
    pub signed_volume: Option<f64>,
    /// Vertices that no face uses.
    pub unused_verts: Option<usize>,
    /// The uv is None, or finite with an entry per corner.
    pub uv_ok: bool,
    /// face_mat is None or has one entry per face.
    pub mat_ok: bool,
}

/// Diagnose a [`Geo`].
pub fn check(g: &Geo) -> Check {
    let (n, nf) = (g.verts.len(), g.faces.len());
    let mut out = Check {
        n_verts: n,
        n_faces: nf,
        signed_volume: Some(0.0),
        unused_verts: Some(n),
        uv_ok: g.uv.as_ref().is_none_or(|uv| uv.len() == g.n_corners() && uv.iter().all(|p| p.is_finite())),
        mat_ok: g.face_mat.as_ref().is_none_or(|m| m.len() == nf),
        ..Default::default()
    };
    if nf == 0 {
        return out;
    }
    out.bad_indices = g.faces.flat.iter().filter(|&&i| i as usize >= n).count();
    for e in edge_uses(&g.faces) {
        out.boundary_edges += (e.count == 1) as usize;
        out.non_manifold_edges += (e.count > 2) as usize;
        out.inconsistent_edges += (e.count == 2 && e.forward != 1) as usize;
    }
    let sound = out.bad_indices == 0;
    out.n_degenerate = g.faces.iter().filter(|f| repeats(f) || (sound && !newell(&g.verts, f).1)).count();
    if !sound {
        (out.signed_volume, out.unused_verts) = (None, None);
        return out;
    }
    let mut used = vec![false; n];
    g.faces.flat.iter().for_each(|&i| used[i as usize] = true);
    out.unused_verts = Some(used.iter().filter(|u| !**u).count());
    out.signed_volume = Some(signed_volume(&g.verts, &g.faces));
    out
}

/// Whether a face uses a vertex twice.
fn repeats(f: &[u32]) -> bool {
    (1..f.len()).any(|i| f[..i].contains(&f[i]))
}

// ------------------------------------------------------------------------------------------------ topology
/// Newell's sum of a polygon about its middle, and that middle.
fn polygon_normal(p: &[DVec3]) -> (DVec3, DVec3) {
    let c = p.iter().sum::<DVec3>() / p.len() as f64;
    ((0..p.len()).map(|i| (p[i] - c).cross(p[(i + 1) % p.len()] - c)).sum(), c)
}

/// UVs for the points of a (roughly planar) polygon: projected on its best-fit plane, centred at (0.5, 0.5) and scaled to fit.
/// The fallback normal is for a polygon without area.
fn planar_uv(p: &[DVec3], fallback: DVec3) -> Vec<DVec2> {
    let (n, c) = polygon_normal(p);
    let n = [n, fallback].into_iter().map(unit).find(|n| *n != DVec3::ZERO).unwrap_or(DVec3::Z);
    let f = frame_from(Some(n), None, None, DVec3::Z).expect("a unit normal");
    let xy: Vec<DVec2> = p.iter().map(|&q| DVec2::new((q - c).dot(f.x_axis), (q - c).dot(f.y_axis))).collect();
    let ext = xy.iter().fold(0.0f64, |m, q| m.max(q.abs().max_element()));
    if ext < 1e-15 {
        return vec![DVec2::splat(0.5); p.len()];
    }
    xy.iter().map(|&q| 0.5 + 0.5 * q / ext).collect()
}

/// Ear-clip a (possibly concave) polygon given by its points in order, in its best-fit plane. Index triples in polygon order,
/// each wound like the polygon; the best-shaped ear goes first.
fn ear_clip(p3: &[DVec3]) -> Vec<[usize; 3]> {
    let m = p3.len();
    let (n, c) = polygon_normal(p3);
    if n.length() < 1e-18 {
        return (1..m - 1).map(|i| [0, i, i + 1]).collect();
    }
    let f = frame_from(Some(n), None, None, DVec3::Z).expect("a normal with length");
    let q: Vec<DVec2> = p3.iter().map(|&p| DVec2::new((p - c).dot(f.x_axis), (p - c).dot(f.y_axis))).collect();
    let ext = q.iter().fold(1e-300f64, |m, q| m.max(q.abs().max_element()));
    let (eps, ceps) = (1e-12 * ext * ext, (1e-9 * ext) * (1e-9 * ext));
    // > 0: a convex corner
    let turn = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - b);
    // strictly convex (no reflex or collinear corner): no ear can be blocked
    let convex = (0..m).all(|i| turn(q[(i + m - 1) % m], q[i], q[(i + 1) % m]) > eps);
    let mut idx: Vec<usize> = (0..m).collect();
    let mut tris = Vec::with_capacity(m - 2);
    while idx.len() > 3 {
        let k = idx.len();
        let (mut best, mut loose, mut widest) = ((-1.0, None), None, (f64::NEG_INFINITY, 0));
        for i in 0..k {
            let [a, b, c] = [idx[(i + k - 1) % k], idx[i], idx[(i + 1) % k]].map(|i| q[i]);
            let w = turn(a, b, c);
            if w > widest.0 {
                widest = (w, i);
            }
            if w > -eps && loose.is_none() {
                loose = Some(i);
            }
            if w <= eps {
                continue;
            }
            let shape = 4.0 * 3f64.sqrt() * 0.5 * w
                / ((b - a).length_squared() + (c - b).length_squared() + (c - a).length_squared()).max(1e-300);
            if shape <= best.0 {
                continue;
            }
            // blocked by a vertex inside or ON the border of the ear (a diagonal through another vertex would leave a
            // degenerate sliver behind), unless it duplicates one of the ear's corners
            let blocks = |p: DVec2| {
                (b - a).perp_dot(p - a) >= -eps
                    && (c - b).perp_dot(p - b) >= -eps
                    && (a - c).perp_dot(p - c) >= -eps
                    && [a, b, c].iter().all(|&e| (p - e).length_squared() > ceps)
            };
            if convex || !idx.iter().any(|&j| blocks(q[j])) {
                best = (shape, Some(i));
            }
        }
        let i = best.1.or(loose).unwrap_or(widest.1);
        tris.push([idx[(i + k - 1) % k], idx[i], idx[(i + 1) % k]]);
        idx.remove(i);
    }
    tris.push([idx[0], idx[1], idx[2]]);
    tris
}

/// How [`triangulate`] cuts faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cut {
    /// Quads along the diagonal that keeps both triangles valid and is the shorter one; polygons with 5+ corners are ear-clipped
    /// in their best-fit plane (handles concave outlines and collinear vertices).
    #[default]
    Ear,
    /// A fan from each face's first corner: right for convex faces.
    Fan,
}

/// Triangulate faces; UV corners, face_mat and vertices are carried over. only_ngons: keep tris and quads untouched. The face
/// order is preserved (a face's triangles stay together, in order).
pub fn triangulate(g: &Geo, method: Cut, only_ngons: bool) -> Geo {
    let mut faces = Faces::with_capacity(2 * g.n_faces(), 6 * g.n_faces());
    let mut uv = g.uv.as_ref().map(|_| Vec::with_capacity(6 * g.n_faces()));
    let mut face_mat = g.face_mat.as_ref().map(|_| Vec::with_capacity(2 * g.n_faces()));
    for i in 0..g.n_faces() {
        let at = g.faces.span(i);
        let f = &g.faces[i];
        let p = |k: usize| g.verts[f[k] as usize];
        let mut put = |corners: &[usize]| {
            faces.push(corners.iter().map(|&k| f[k]));
            if let (Some(out), Some(uv)) = (&mut uv, &g.uv) {
                out.extend(corners.iter().map(|&k| uv[at.start + k]));
            }
            if let (Some(out), Some(m)) = (&mut face_mat, &g.face_mat) {
                out.push(m[i]);
            }
        };
        match f.len() {
            0..3 => {}
            3 => put(&[0, 1, 2]),
            4 if only_ngons => put(&[0, 1, 2, 3]),
            4 => {
                let (a, b, c, d) = (p(0), p(1), p(2), p(3));
                let n = (c - a).cross(d - b);
                let ac = (b - a).cross(c - a).dot(n) > 0.0 && (c - a).cross(d - a).dot(n) > 0.0;
                let bd = (b - a).cross(d - a).dot(n) > 0.0 && (c - b).cross(d - b).dot(n) > 0.0;
                let shorter = (d - b).length() < (c - a).length() * (1.0 - 1e-9);
                if method == Cut::Ear && bd && (!ac || shorter) {
                    put(&[0, 1, 3]);
                    put(&[1, 2, 3]);
                } else {
                    put(&[0, 1, 2]);
                    put(&[0, 2, 3]);
                }
            }
            k if method == Cut::Fan => (1..k - 1).for_each(|j| put(&[0, j, j + 1])),
            k => ear_clip(&(0..k).map(p).collect::<Vec<_>>()).iter().for_each(|t| put(t)),
        }
    }
    Geo { verts: g.verts.clone(), faces, uv, face_mat }
}

/// Concatenate into one. UVs: when only some have them the others contribute (0, 0) corners; face_mat: None counts as material 0
/// when any other has it.
pub fn merge(geos: impl IntoIterator<Item = Geo>) -> Geo {
    let mut geos = geos.into_iter();
    let Some(mut out) = geos.next() else { return Geo::default() };
    for g in geos {
        if g.uv.is_some() || out.uv.is_some() {
            let (a, b) = (out.n_corners(), g.n_corners());
            let uv = out.uv.get_or_insert_with(|| vec![DVec2::ZERO; a]);
            uv.extend(g.uv.unwrap_or_else(|| vec![DVec2::ZERO; b]));
        }
        if g.face_mat.is_some() || out.face_mat.is_some() {
            let (a, b) = (out.n_faces(), g.faces.len());
            let m = out.face_mat.get_or_insert_with(|| vec![0; a]);
            m.extend(g.face_mat.unwrap_or_else(|| vec![0; b]));
        }
        append(&mut out.faces, &g.faces, out.verts.len() as u32);
        out.verts.extend(g.verts);
    }
    out
}

fn append(to: &mut Faces, from: &Faces, off: u32) {
    let corners = to.flat.len() as u32;
    to.flat.extend(from.flat.iter().map(|i| i + off));
    to.ends.extend(from.ends.iter().map(|e| e + corners));
}

/// Concatenate meshes into one called `name`: indices offset; a mesh without uv contributes zeros while another has them.
/// `mats` = the unique material names in order of first use, face_mat follows (None when only one material remains; a mesh without
/// materials next to ones that have some is an error). weights and morphs are the union of the names, zero where a mesh lacks
/// them. normals: when any mesh has custom ones the others get angle-weighted vertex normals. The meshes must agree on `subsurf`.
pub fn merge_meshes(meshes: &[PartMesh], name: &str) -> Result<PartMesh> {
    ensure!(!meshes.is_empty(), "merge_meshes needs at least one mesh");
    let mut levels: Vec<u32> = meshes.iter().map(|m| m.subsurf).collect();
    levels.sort_unstable();
    levels.dedup();
    ensure!(levels.len() == 1, "merge_meshes({name}): meshes disagree on subsurf: {levels:?}");
    let total: usize = meshes.iter().map(|m| m.verts.len()).sum();
    let mut out = PartMesh {
        name: name.to_string(), subsurf: levels[0], smooth: meshes.iter().all(|m| m.smooth), ..Default::default()
    };
    for nm in meshes.iter().flat_map(|m| &m.mats) {
        if !out.mats.contains(nm) {
            out.mats.push(nm.clone());
        }
    }
    let (has_uv, has_normals) = (meshes.iter().any(|m| m.uv.is_some()), meshes.iter().any(|m| m.normals.is_some()));
    let (mut uv, mut normals, mut face_mat) = (Vec::new(), Vec::new(), Vec::new());
    for m in meshes {
        let off = out.verts.len();
        out.verts.extend_from_slice(&m.verts);
        append(&mut out.faces, &m.faces, off as u32);
        if has_uv {
            match &m.uv {
                Some(own) => uv.extend_from_slice(own),
                None => uv.resize(uv.len() + m.faces.flat.len(), DVec2::ZERO),
            }
        }
        if !out.mats.is_empty() {
            ensure!(!m.mats.is_empty(), "merge_meshes({name}): mesh '{}' has no materials but others do", m.name);
            let to: Vec<u32> =
                m.mats.iter().map(|nm| out.mats.iter().position(|x| x == nm).unwrap_or(0) as u32).collect();
            match &m.face_mat {
                Some(own) => face_mat.extend(own.iter().map(|&i| to[i as usize])),
                None => face_mat.resize(face_mat.len() + m.faces.len(), to[0]),
            }
        }
        for (b, w) in &m.weights {
            place(&mut out.weights, b, w, off, total);
        }
        for (k, d) in &m.morphs {
            place(&mut out.morphs, k, d, off, total);
        }
        if has_normals {
            match &m.normals {
                Some(own) => normals.extend_from_slice(own),
                None => normals.extend(vertex_normals(&m.verts, &m.faces, Weight::Angle)),
            }
        }
        out.sharp.extend(m.sharp.iter().map(|e| e.map(|i| i + off as u32)));
        out.crease.extend(m.crease.iter().map(|&(e, w)| (e.map(|i| i + off as u32), w)));
    }
    out.uv = has_uv.then_some(uv);
    out.normals = has_normals.then_some(normals);
    out.face_mat = (out.mats.len() > 1).then_some(face_mat);
    Ok(out)
}

/// `part` at `off` in the list called `name`, which is `total` zeros where nothing was put.
fn place<T: Copy + Default>(lists: &mut Vec<(String, Vec<T>)>, name: &str, part: &[T], off: usize, total: usize) {
    let at = lists.iter().position(|(n, _)| n == name).unwrap_or_else(|| {
        lists.push((name.to_string(), vec![T::default(); total]));
        lists.len() - 1
    });
    lists[at].1[off..off + part.len()].copy_from_slice(part);
}

/// Remove repeated vertices from a polygon given as (vertex, corner) pairs: consecutive repeats are dropped, a polygon that
/// touches itself is split at the repeated vertex; pieces with < 3 vertices vanish.
fn simplify_polygon(face: Vec<(u32, usize)>) -> Vec<Vec<(u32, usize)>> {
    let mut out = Vec::new();
    let mut stack = vec![face];
    while let Some(mut f) = stack.pop() {
        while f.len() >= 2 {
            let k = f.len();
            match (0..k).find(|&i| f[i].0 == f[(i + 1) % k].0) {
                Some(i) => f.remove((i + 1) % k),
                None => break,
            };
        }
        if f.len() < 3 {
            continue;
        }
        let twice = (1..f.len()).find_map(|i| f[..i].iter().position(|x| x.0 == f[i].0).map(|j| (j, i)));
        match twice {
            Some((j, i)) => {
                stack.push([&f[..j], &f[i..]].concat());
                stack.push(f[j..i].to_vec());
            }
            None => out.push(f),
        }
    }
    out
}

/// Merge coincident vertices: the new [`Geo`] and, for every old vertex, the new one.
///
/// Vertices are binned into cubic cells of size `tol` (1e-6 is usual); vertices in the same cell merge, and vertices in adjacent
/// cells merge when the first ones of the cells are within `tol` (so a seam never survives because it straddles a cell border).
/// New vertices keep the order of their first member and sit at the members' mean (exactly the shared position when members are
/// identical). Consecutive repeated vertices are dropped (a quad can become a triangle), self-touching faces are split, faces
/// left with fewer than 3 vertices are removed; UV corners of surviving corners and face_mat are carried over. Vertices that no
/// face uses are kept (merged like any other).
pub fn weld(g: &Geo, tol: f64) -> Result<(Geo, Vec<u32>)> {
    ensure!(tol > 0.0, "weld: tol must be > 0");
    let mut seen = Cells::with_capacity(g.verts.len());
    let mut cells: Vec<([i64; 3], u32)> = Vec::new(); // a cell and its first vertex, in order of first vertices
    let mut remap: Vec<u32> = Vec::with_capacity(g.verts.len());
    for (i, p) in g.verts.iter().enumerate() {
        let key = (*p / tol).to_array().map(|x| x.round_ties_even() as i64);
        let at = seen.find_or_add(key, cells.len() as u32);
        if at as usize == cells.len() {
            cells.push((key, i as u32));
        }
        remap.push(at);
    }
    let mut groups = Groups::new(cells.len());
    for (i, &([x, y, z], first)) in cells.iter().enumerate() {
        // half of the 26 neighbours: every pair of cells once
        for d in 14..27i64 {
            let near = [x + d / 9 - 1, y + d / 3 % 3 - 1, z + d % 3 - 1];
            if let Some(j) = seen.find(near)
                && (g.verts[first as usize] - g.verts[cells[j as usize].1 as usize]).length() <= tol
            {
                groups.join(i as u32, j);
            }
        }
    }
    // number the groups in the order of their first vertices
    let mut number = vec![u32::MAX; cells.len()];
    let mut anchor = Vec::with_capacity(cells.len());
    for i in 0..cells.len() as u32 {
        let r = groups.find(i) as usize;
        if number[r] == u32::MAX {
            number[r] = anchor.len() as u32;
            anchor.push(g.verts[cells[r].1 as usize]);
        }
        number[i as usize] = number[r];
    }
    let mut sum = vec![(DVec3::ZERO, 0.0); anchor.len()];
    for (to, &p) in remap.iter_mut().zip(&g.verts) {
        *to = number[*to as usize];
        let s = &mut sum[*to as usize];
        *s = (s.0 + (p - anchor[*to as usize]), s.1 + 1.0);
    }
    let verts = anchor.iter().zip(&sum).map(|(&a, s)| a + s.0 / s.1).collect();
    let flat: Vec<u32> = g.faces.flat.iter().map(|&i| remap[i as usize]).collect();
    let all = Faces { flat, ends: g.faces.ends.clone() };
    if !all.iter().any(repeats) {
        return Ok((Geo { verts, faces: all, uv: g.uv.clone(), face_mat: g.face_mat.clone() }, remap));
    }
    let mut faces = Faces::with_capacity(all.len(), all.flat.len());
    let (mut corner, mut src) = (Vec::with_capacity(all.flat.len()), Vec::with_capacity(all.len()));
    for i in 0..all.len() {
        if !repeats(&all[i]) {
            faces.push(all[i].iter().copied());
            corner.extend(all.span(i));
            src.push(i);
            continue;
        }
        for piece in simplify_polygon(all[i].iter().copied().zip(all.span(i)).collect()) {
            faces.push(piece.iter().map(|x| x.0));
            corner.extend(piece.iter().map(|x| x.1));
            src.push(i);
        }
    }
    let uv = g.uv.as_ref().map(|uv| corner.iter().map(|&c| uv[c]).collect());
    let face_mat = g.face_mat.as_ref().map(|m| src.iter().map(|&i| m[i]).collect());
    Ok((Geo { verts, faces, uv, face_mat }, remap))
}

/// Only the faces `which` (kept in that order), with the vertices compacted; and the old index of every kept vertex, in rising
/// order (pick per-vertex data with it). UV corners and face_mat follow the faces.
pub fn subset(g: &Geo, which: &[usize]) -> (Geo, Vec<u32>) {
    let mut to = vec![u32::MAX; g.verts.len()];
    which.iter().flat_map(|&i| &g.faces[i]).for_each(|&i| to[i as usize] = 0);
    let keep: Vec<u32> = (0..to.len() as u32).filter(|&i| to[i as usize] == 0).collect();
    keep.iter().enumerate().for_each(|(new, &old)| to[old as usize] = new as u32);
    let mut faces = Faces::with_capacity(which.len(), 4 * which.len());
    which.iter().for_each(|&i| faces.push(g.faces[i].iter().map(|&i| to[i as usize])));
    let out = Geo {
        verts: keep.iter().map(|&i| g.verts[i as usize]).collect(),
        faces,
        uv: g.uv.as_ref().map(|uv| which.iter().flat_map(|&i| &uv[g.faces.span(i)]).copied().collect()),
        face_mat: g.face_mat.as_ref().map(|m| which.iter().map(|&i| m[i]).collect()),
    };
    (out, keep)
}

/// Make closed shells face outward: every connected component that has no border edges and a negative signed volume has its faces
/// (and UV corners) reversed; open components and correctly oriented shells are left as they are.
pub fn ensure_outward(mut g: Geo) -> Geo {
    if g.faces.is_empty() {
        return g;
    }
    let lab = components(&g.faces, g.verts.len());
    let o = corner_mean(&g.verts, &g.faces);
    let mut vol = vec![0.0; g.verts.len()];
    for f in g.faces.iter() {
        vol[lab[f[0] as usize] as usize] += cone6(&g.verts, f, o);
    }
    for [i, _] in boundary_edges(&g.faces) {
        vol[lab[i as usize] as usize] = f64::INFINITY; // open: never turned
    }
    for i in 0..g.faces.len() {
        if vol[lab[g.faces[i][0] as usize] as usize] < 0.0 {
            let at = g.faces.span(i);
            g.faces.flat[at.clone()].reverse();
            if let Some(uv) = &mut g.uv {
                uv[at].reverse();
            }
        }
    }
    g
}

/// Remove pairs of faces that cover the same vertices with opposite winding (internal faces).
fn drop_cancelling_faces(g: Geo) -> Geo {
    // a face from its smallest vertex on
    let canon = |f: &[u32]| {
        let m = f.iter().enumerate().min_by_key(|x| x.1).map_or(0, |x| x.0);
        [&f[m..], &f[..m]].concat()
    };
    let mut pending: HashMap<Vec<u32>, Vec<usize>> = HashMap::with_capacity(g.faces.len());
    let mut keep = vec![true; g.faces.len()];
    for (i, f) in g.faces.iter().enumerate() {
        let back: Vec<u32> = f.iter().rev().copied().collect();
        match pending.get_mut(&canon(&back)).and_then(Vec::pop) {
            Some(j) => (keep[i], keep[j]) = (false, false),
            None => pending.entry(canon(f)).or_default().push(i),
        }
    }
    if keep.iter().all(|k| *k) {
        return g;
    }
    let mut faces = Faces::default();
    let (mut uv, mut face_mat) = (g.uv.is_some().then(Vec::new), g.face_mat.is_some().then(Vec::new));
    for i in (0..keep.len()).filter(|&i| keep[i]) {
        faces.push(g.faces[i].iter().copied());
        if let (Some(to), Some(from)) = (&mut uv, &g.uv) {
            to.extend_from_slice(&from[g.faces.span(i)]);
        }
        if let (Some(to), Some(from)) = (&mut face_mat, &g.face_mat) {
            to.push(from[i]);
        }
    }
    Geo { verts: g.verts, faces, uv, face_mat }
}

/// `g` plus its mirror image across x = 0, welded along the seam (its vertices come first, then the mirrored ones that did not
/// merge). Meant for half shapes that are open at x = 0 (their border vertices on the plane). A face that lies in the plane and so
/// cancels with its own mirror (same vertices, opposite winding) is removed. UV corners are mirrored as they are.
pub fn mirror_x(g: &Geo, weld_tol: f64) -> Result<Geo> {
    let both = merge([g.clone(), g.clone().mirrored_x()]);
    Ok(drop_cancelling_faces(weld(&both, weld_tol)?.0))
}

// ------------------------------------------------------------------------------------------------ surfaces
/// What closes the end of a tube.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    /// A centre vertex and triangles.
    Fan,
    /// One polygon.
    Ngon,
}

/// A texture coordinate across or along a loft.
#[derive(Clone, Copy, Debug, Default)]
pub enum Param<'a> {
    /// Even steps by index.
    #[default]
    Index,
    /// The arc-length fraction (u: per ring, v: of the ring centroids' path; for a sweep: of the profile and of the path).
    Arc,
    /// One value per column (u) or per row (v).
    Each(&'a [f64]),
    /// Row after row, a value for every column.
    Table(&'a [f64]),
}

/// What [`loft`] takes beside the rings.
#[derive(Clone, Copy, Debug)]
pub struct LoftOpts<'a> {
    /// Ring points wrap (the last connects to the first); false gives an open strip.
    pub closed: bool,
    /// The caps face away from the tube (the start cap against the travel direction, the end cap along it).
    pub cap_start: Option<Cap>,
    pub cap_end: Option<Cap>,
    pub uv: bool,
    /// Across the ring: one value per point, and one more when closed (the seam has its own 0 and 1 corners).
    pub u: Param<'a>,
    /// Along the rings: one value per ring, and one more when looped.
    pub v: Param<'a>,
    /// Reverse every face (inside-out).
    pub flip: bool,
    /// Also connect the last ring to the first (torus-like; no caps then).
    pub looped: bool,
}

impl Default for LoftOpts<'_> {
    fn default() -> Self {
        LoftOpts {
            closed: true, cap_start: None, cap_end: None, uv: true, u: Param::Index, v: Param::Index, flip: false,
            looped: false,
        }
    }
}

fn mean(p: &[DVec3]) -> DVec3 {
    p.iter().sum::<DVec3>() / p.len() as f64
}

/// The corner UVs of a loft before they are dealt to the faces: `rows` x `cols` (one more than the points where it wraps).
fn uv_table(r3: &Rings, o: &LoftOpts) -> Result<(Vec<DVec2>, usize)> {
    let (nr, nv) = (r3.count(), r3.m);
    let (rows, cols) = (nr + o.looped as usize, nv + o.closed as usize);
    let mut out = vec![DVec2::ZERO; rows * cols];
    match o.u {
        Param::Index => out.iter_mut().zip(linspace(0.0, 1.0, cols).cycle_rows(rows)).for_each(|(p, u)| p.x = u),
        Param::Arc => {
            for (r, row) in out.chunks_exact_mut(cols).enumerate() {
                row.iter_mut().zip(arc_fraction(r3.ring(r % nr), o.closed)).for_each(|(p, u)| p.x = u);
            }
        }
        Param::Each(u) if u.len() == cols => {
            out.chunks_exact_mut(cols).for_each(|row| row.iter_mut().zip(u).for_each(|(p, &u)| p.x = u));
        }
        Param::Table(u) if u.len() == rows * cols => out.iter_mut().zip(u).for_each(|(p, &u)| p.x = u),
        Param::Each(u) | Param::Table(u) => {
            bail!("u must have shape ({cols},) or ({rows}, {cols}), got ({},)", u.len())
        }
    }
    let mut along = |v: &mut dyn Iterator<Item = f64>| {
        out.chunks_exact_mut(cols).zip(v).for_each(|(row, v)| row.iter_mut().for_each(|p| p.y = v));
    };
    match o.v {
        Param::Index => along(&mut linspace(0.0, 1.0, rows)),
        Param::Arc => {
            let path: Vec<DVec3> = (0..nr).map(|r| mean(r3.ring(r))).collect();
            along(&mut arc_fraction(&path, o.looped).into_iter());
        }
        Param::Each(v) if v.len() == rows => along(&mut v.iter().copied()),
        Param::Table(v) if v.len() == rows * cols => out.iter_mut().zip(v).for_each(|(p, &v)| p.y = v),
        Param::Each(v) | Param::Table(v) => {
            bail!("v must have shape ({rows},) or ({rows}, {cols}), got ({},)", v.len())
        }
    }
    Ok((out, cols))
}

/// The same values again for every row.
trait CycleRows: Iterator<Item = f64> + Clone {
    fn cycle_rows(self, rows: usize) -> impl Iterator<Item = f64> {
        (0..rows).flat_map(move |_| self.clone())
    }
}

impl<I: Iterator<Item = f64> + Clone> CycleRows for I {}

/// Skin a stack of rings with quads.
///
/// rings: ordered along the travel direction; the points of each ring run counter-clockwise AROUND the travel direction
/// (right-hand rule), which makes the quad normals point outward.
/// Vertex (ring r, point j) is at r * nv + j, side quads first (ring-major), then the start cap, then the end cap; fan centres are
/// appended after the ring vertices (start first). Caps get a planar projection of their ring.
pub fn loft(rings: impl Into<Rings>, o: LoftOpts) -> Result<Geo> {
    let r3 = rings.into();
    let (nr, nv) = (r3.count(), r3.m);
    ensure!(!o.looped || (o.cap_start.is_none() && o.cap_end.is_none()), "a looped loft has no ends to cap");
    let least = if o.looped { 3 } else { 2 };
    ensure!(nr >= least, "loft needs at least {least} rings, got {nr}");
    let least = if o.closed { 3 } else { 2 };
    ensure!(nv >= least, "loft needs at least {least} points per ring, got {nv}");
    let (nrq, ncq) = (nr - 1 + o.looped as usize, nv - 1 + o.closed as usize);
    let caps = [(o.cap_start, 0), (o.cap_end, nr - 1)];
    let mut faces = Faces::with_capacity(nrq * ncq + 2 * nv, 4 * nrq * ncq + 6 * nv);
    let id = |r: usize, c: usize| ((r % nr) * nv + c % nv) as u32;
    for r in 0..nrq {
        for c in 0..ncq {
            faces.push([id(r, c), id(r, c + 1), id(r + 1, c + 1), id(r + 1, c)]);
        }
    }
    let mut uv = Vec::new();
    if o.uv {
        let (table, cols) = uv_table(&r3, &o)?;
        uv.reserve(4 * nrq * ncq + 6 * nv);
        for r in 0..nrq {
            for i in r * cols..r * cols + ncq {
                uv.extend([table[i], table[i + 1], table[i + cols + 1], table[i + cols]]);
            }
        }
    }
    let mut tips = Vec::new();
    for (cap, ring) in caps {
        let Some(cap) = cap else { continue };
        let forward = ring != 0;
        let turn = |j: usize| if forward { j % nv } else { nv - 1 - j % nv };
        let middle = mean(r3.ring(ring));
        let beside = mean(r3.ring(if forward { ring - 1 } else { ring + 1 }));
        let flat = if o.uv {
            // fallback normal: pointing away from the tube
            planar_uv(&(0..nv).map(|j| r3.ring(ring)[turn(j)]).collect::<Vec<_>>(), middle - beside)
        } else {
            Vec::new()
        };
        match cap {
            Cap::Ngon => {
                faces.push((0..nv).map(|j| id(ring, turn(j))));
                uv.extend(flat);
            }
            Cap::Fan => {
                let tip = (nr * nv + tips.len()) as u32;
                tips.push(middle);
                for j in 0..nv {
                    faces.push([tip, id(ring, turn(j)), id(ring, turn(j + 1))]);
                    if o.uv {
                        uv.extend([DVec2::splat(0.5), flat[j], flat[(j + 1) % nv]]);
                    }
                }
            }
        }
    }
    let mut verts = r3.p;
    verts.extend(tips);
    let g = Geo { verts, faces, uv: o.uv.then_some(uv), face_mat: None };
    Ok(if o.flip { g.flipped() } else { g })
}

fn check_len(got: usize, k: usize, name: &str, pairs: bool) -> Result<()> {
    let more = if pairs { format!(" or ({k}, 2)") } else { String::new() };
    ensure!(got == k, "{name} must be a scalar, ({k},){more}, got shape ({got},)");
    Ok(())
}

/// What [`sweep`] takes beside the profile and the path.
#[derive(Clone, Copy, Debug)]
pub struct SweepOpts<'a> {
    /// Size of the profile at each path point (x along N, y along B).
    pub scale: Scale<'a>,
    /// Radians: roll of the (scaled) profile about the tangent; one value is the same roll everywhere.
    pub twist: Per<'a>,
    /// Hint for the first normal (see [`rmf_frames`]; None: world Z).
    pub up: Option<DVec3>,
    /// The profile is a closed loop (else an open strip).
    pub closed_profile: bool,
    /// The path is a loop (rings wrap, no caps).
    pub closed_path: bool,
    pub cap_start: Option<Cap>,
    pub cap_end: Option<Cap>,
    pub uv: bool,
    pub u: Param<'a>,
    pub v: Param<'a>,
}

impl Default for SweepOpts<'_> {
    fn default() -> Self {
        SweepOpts {
            scale: Scale::One(1.0), twist: Per::One(0.0), up: None, closed_profile: true, closed_path: false, cap_start: None,
            cap_end: None, uv: true, u: Param::Arc, v: Param::Arc,
        }
    }
}

/// Sweep a 2D profile along a path with rotation-minimising frames.
///
/// profile: points in the (N, B) plane of each frame; counter-clockwise in that plane == counter-clockwise around the tangent,
/// which gives outward normals (see [`ccw`], [`circle_profile`]).
/// Vertex (path point r, profile point j) = r * m + j.
pub fn sweep(profile: &[DVec2], path: &[DVec3], o: SweepOpts) -> Result<Geo> {
    let k = path.len();
    let frames = rmf_frames(path, o.up, o.closed_path)?;
    match o.scale {
        Scale::One(_) => {}
        Scale::Each(s) => check_len(s.len(), k, "scale", true)?,
        Scale::Both(s) => check_len(s.len(), k, "scale", true)?,
    }
    if let Per::Each(t) = o.twist {
        check_len(t.len(), k, "twist", false)?;
    }
    let mut p = Vec::with_capacity(k * profile.len() + 2);
    for (i, f) in frames.iter().enumerate() {
        let sc = match o.scale {
            Scale::One(s) => DVec2::splat(s),
            Scale::Each(s) => DVec2::splat(s[i]),
            Scale::Both(s) => s[i],
        };
        let (s, c) = o.twist.at(i).sin_cos();
        p.extend(profile.iter().map(|&q| {
            let q = q * sc;
            path[i] + (c * q.x - s * q.y) * f.n + (s * q.x + c * q.y) * f.b
        }));
    }
    let across = if let Param::Arc = o.u { arc_fraction(profile, o.closed_profile) } else { Vec::new() };
    let along = if let Param::Arc = o.v { arc_share(path, o.closed_path) } else { None };
    loft(Rings { p, m: profile.len() }, LoftOpts {
        closed: o.closed_profile,
        cap_start: o.cap_start,
        cap_end: o.cap_end,
        uv: o.uv,
        u: if let Param::Arc = o.u { Param::Each(&across) } else { o.u },
        v: if let Param::Arc = o.v { along.as_deref().map_or(Param::Index, Param::Each) } else { o.v },
        flip: false,
        looped: o.closed_path,
    })
}

/// What [`tube`] takes beside the path and the radius.
#[derive(Clone, Copy, Debug)]
pub struct TubeOpts {
    /// Points per ring (the first lies along the frame normal).
    pub sides: usize,
    pub cap_start: Option<Cap>,
    pub cap_end: Option<Cap>,
    /// The path is a loop (torus-like, no caps).
    pub closed_path: bool,
    pub up: Option<DVec3>,
    pub uv: bool,
}

impl Default for TubeOpts {
    fn default() -> Self {
        TubeOpts { sides: 8, cap_start: None, cap_end: None, closed_path: false, up: None, uv: true }
    }
}

/// Round tube along a path: [`sweep`] of a circle; the radius may be elliptical (x along N, y along B).
/// Vertex (path point r, side j) = r * sides + j. A radius of exactly 0 (pointed tip) collapses that ring to a point: its quads
/// become triangles in disguise (a fan cap there would be degenerate); [`weld`] turns it into a real tip.
pub fn tube(path: &[DVec3], radius: Scale, o: TubeOpts) -> Result<Geo> {
    sweep(&circle_profile(o.sides, 1.0, 0.0), path, SweepOpts {
        scale: radius, up: o.up, closed_path: o.closed_path, cap_start: o.cap_start, cap_end: o.cap_end, uv: o.uv,
        ..Default::default()
    })
}

/// What [`ribbon`] takes beside the path and the width.
#[derive(Clone, Copy, Debug)]
pub struct RibbonOpts {
    /// The front face's normal starts as this, made perpendicular to the path (None: world Z; for a vertical strip pass a
    /// horizontal one, e.g. (0, -1, 0) to face the viewer).
    pub up: Option<DVec3>,
    /// 0: an open strip with 2 vertices per path point (column 0 at -B, column 1 at +B). > 0: a closed thin slab centred on the
    /// strip with 4 per path point (front -B, front +B, back +B, back -B) and end faces for open paths.
    pub thickness: f64,
    pub uv: bool,
    /// Joins the last point to the first (a loop, no end faces).
    pub closed_path: bool,
}

impl Default for RibbonOpts {
    fn default() -> Self {
        RibbonOpts { up: None, thickness: 0.0, uv: true, closed_path: false }
    }
}

/// Flat strip along a path; width: the full width, measured along B = T x N. UV: u across 0 -> 1 along +B (so the front reads
/// un-mirrored with the path pointing up), v along by arc length. A slab's back face UVs run the other way so both sides read
/// un-mirrored, its edge faces take the border column.
pub fn ribbon<'a>(path: &[DVec3], width: impl Into<Per<'a>>, o: RibbonOpts) -> Result<Geo> {
    let (k, width) = (path.len(), width.into());
    let frames = rmf_frames(path, o.up, o.closed_path)?;
    if let Per::Each(w) = width {
        check_len(w.len(), k, "width", false)?;
    }
    let along = arc_share(path, o.closed_path);
    let v = along.as_deref().map_or(Param::Index, Param::Each);
    let half = |i: usize| 0.5 * width.at(i) * frames[i].b;
    if o.thickness <= 0.0 {
        let rings = Rings::from_fn(k, 2, |i, j| if j == 0 { path[i] - half(i) } else { path[i] + half(i) });
        let strip = LoftOpts { closed: false, uv: o.uv, u: Param::Each(&[0.0, 1.0]), v, looped: o.closed_path, ..Default::default() };
        return loft(rings, strip);
    }
    let t2 = 0.5 * o.thickness;
    let rings = Rings::from_fn(k, 4, |i, j| {
        let p = if j < 2 { path[i] + t2 * frames[i].n } else { path[i] - t2 * frames[i].n };
        if j == 0 || j == 3 { p - half(i) } else { p + half(i) }
    });
    let cap = (!o.closed_path).then_some(Cap::Ngon);
    let mut g = loft(rings, LoftOpts { cap_start: cap, cap_end: cap, uv: o.uv, v, looped: o.closed_path, ..Default::default() })?;
    if let Some(uv) = &mut g.uv {
        let nrq = k - 1 + o.closed_path as usize;
        let even: Vec<f64>;
        let vv = match &along {
            Some(v) => v,
            None => {
                even = linspace(0.0, 1.0, nrq + 1).collect();
                &even
            }
        };
        for r in 0..nrq {
            for (c, (ua, ub)) in [(0.0, 1.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)].into_iter().enumerate() {
                let (a, b) = (vv[r], vv[r + 1]);
                uv[(r * 4 + c) * 4..][..4]
                    .copy_from_slice(&[(ua, a), (ub, a), (ub, b), (ua, b)].map(DVec2::from));
            }
        }
    }
    Ok(g)
}

/// What [`revolve`] takes beside the profile.
#[derive(Clone, Copy, Debug)]
pub struct RevolveOpts {
    /// Angular subdivisions of the whole `angle`.
    pub segments: usize,
    /// Sweep in radians starting on +X and turning counter-clockwise; 2 pi (or more) closes the surface (wraps), anything less
    /// leaves it open; a negative angle turns clockwise (faces are re-wound so normals still follow the rule).
    pub angle: f64,
    pub uv: bool,
    pub flip: bool,
}

impl Default for RevolveOpts {
    fn default() -> Self {
        RevolveOpts { segments: 16, angle: TAU, uv: true, flip: false }
    }
}

/// Surface of revolution about the Z axis.
///
/// profile: points (r, z) listed bottom to top, r >= 0; with r > 0 and z increasing the normals point outward (use flip, or list
/// the profile top to bottom, for the other side). Points with r ~ 0 collapse to one pole vertex and the adjacent band becomes a
/// triangle fan. uv: u = angle fraction (own seam corner for a full turn; for a clockwise sweep 1 - fraction, so the texture is
/// never mirrored seen from outside), v = arc-length fraction of the profile; pole triangles take the mean u of their base.
pub fn revolve(profile: &[DVec2], o: RevolveOpts) -> Result<Geo> {
    let m = profile.len();
    ensure!(m >= 2, "profile must be (m >= 2, 2) of (r, z)");
    let full = o.angle.abs() >= TAU - 1e-9;
    ensure!(o.segments >= if full { 3 } else { 1 }, "revolve needs segments >= 3 (full turn) or >= 1 (partial)");
    let rmax = profile.iter().fold(0.0f64, |m, p| m.max(p.x.abs()));
    ensure!(rmax > 0.0, "revolve: every profile point lies on the axis");
    let span = if full { TAU.copysign(if o.angle > 0.0 { 1.0 } else { -1.0 }) } else { o.angle };
    let (seg, ncol) = (o.segments, o.segments + !full as usize);
    let turn: Vec<(f64, f64)> = (0..ncol)
        .map(|j| {
            let t = span * j as f64 / seg as f64;
            (t.cos(), t.sin())
        })
        .collect();
    let pole = |i: usize| profile[i].x.abs() <= (1e-9 * rmax).max(1e-12);
    let u = |j: usize| {
        let u = j as f64 / seg as f64;
        if span < 0.0 { 1.0 - u } else { u }
    };
    let vv = arc_fraction(profile, false);
    let mut verts = Vec::with_capacity(m * ncol);
    let mut faces = Faces::with_capacity((m - 1) * seg, 4 * (m - 1) * seg);
    let mut uv = Vec::with_capacity(if o.uv { 4 * (m - 1) * seg } else { 0 });
    let mut below = 0u32;
    for (i, p) in profile.iter().enumerate() {
        let own = verts.len() as u32;
        if pole(i) {
            verts.push(DVec3::new(0.0, 0.0, p.y));
        } else {
            verts.extend(turn.iter().map(|&(c, s)| DVec3::new(p.x * c, p.x * s, p.y)));
        }
        if i > 0 && !(pole(i - 1) && pole(i)) {
            let (v0, v1) = (vv[i - 1], vv[i]);
            for j in 0..seg {
                let (a, b) = (j as u32, ((j + 1) % ncol) as u32);
                let (ua, ub) = (u(j), u(j + 1));
                let um = 0.5 * (ua + ub);
                if pole(i - 1) {
                    faces.push([below, own + b, own + a]);
                } else if pole(i) {
                    faces.push([below + a, below + b, own]);
                } else {
                    faces.push([below + a, below + b, own + b, own + a]);
                }
                if o.uv {
                    let corners = [(ua, v0), (ub, v0), (ub, v1), (ua, v1)].map(DVec2::from);
                    if pole(i - 1) {
                        uv.extend([DVec2::new(um, v0), corners[2], corners[3]]);
                    } else if pole(i) {
                        uv.extend([corners[0], corners[1], DVec2::new(um, v1)]);
                    } else {
                        uv.extend(corners);
                    }
                }
            }
        }
        below = own;
    }
    let g = Geo { verts, uv: (o.uv && !faces.is_empty()).then_some(uv), faces, face_mat: None };
    Ok(if o.flip != (span < 0.0) { g.flipped() } else { g })
}

/// Latitude/longitude sphere with poles on Z: radius the semi-axes (a negative entry mirrors; the faces stay outward), segments
/// meridians (16 is usual), rings latitude bands (8). 2 + (rings - 1) * segments vertices (vertex 0 = bottom pole, last = top
/// pole), triangles at the poles and quads elsewhere. UV: equirectangular, u = azimuth from +X, v = latitude fraction.
pub fn uv_sphere(radius: DVec3, center: DVec3, segments: usize, rings: usize) -> Result<Geo> {
    ensure!(rings >= 2, "uv_sphere needs rings >= 2");
    let profile: Vec<DVec2> = linspace(0.0, PI, rings + 1).map(|p| DVec2::new(p.sin(), -p.cos())).collect();
    Ok(revolve(&profile, RevolveOpts { segments, ..Default::default() })?.transformed(DMat3::IDENTITY, center, radius))
}

/// The welded surface lattice of a box.
struct Lattice {
    /// Lattice coordinates of the vertices in raster order.
    at: Vec<[u32; 3]>,
    quads: Vec<[u32; 4]>,
    /// The unfolded box (columns -X -Y +X +Y in the middle row, +Z above and -Z below the -Y face) with cells in proportion to
    /// the sizes, scaled uniformly into the unit square and centred.
    uv: Vec<DVec2>,
}

/// The surface of a box split into `counts` cells per axis; faces +X -X +Y -Y +Z -Z.
fn cube_surface(counts: [usize; 3], sizes: DVec3) -> Lattice {
    let [nx, ny, nz] = counts.map(|c| c + 1);
    let mut index = vec![0u32; nx * ny * nz];
    let mut at = Vec::new();
    for a in 0..nx {
        for b in 0..ny {
            for c in 0..nz {
                if a == 0 || a + 1 == nx || b == 0 || b + 1 == ny || c == 0 || c + 1 == nz {
                    index[(a * ny + b) * nz + c] = at.len() as u32;
                    at.push([a as u32, b as u32, c as u32]);
                }
            }
        }
    }
    let (sx, sy, sz) = (sizes.x, sizes.y, sizes.z);
    let (col_w, col_l) = ([sy, sx, sy, sx], [0.0, sy, sy + sx, 2.0 * sy + sx]);
    let (row_h, row_b) = ([sy, sz, sy], [0.0, sy, sy + sz]);
    let (w, h) = (2.0 * (sx + sy), sz + 2.0 * sy);
    let sc = 1.0 / w.max(h);
    let (u0, v0) = (0.5 * (1.0 - w * sc), 0.5 * (1.0 - h * sc));
    // normal axis, its end, grid axes (u, v) with u x v = outward, the net's s axis and sign, its t axis and sign, column, row
    let spec = [
        (0, true, 1, 2, 1, true, 2, true, 2, 1),
        (0, false, 2, 1, 1, false, 2, true, 0, 1),
        (1, true, 2, 0, 0, false, 2, true, 3, 1),
        (1, false, 0, 2, 0, true, 2, true, 1, 1),
        (2, true, 0, 1, 0, true, 1, true, 1, 2),
        (2, false, 1, 0, 0, true, 1, false, 1, 0),
    ];
    let (mut quads, mut uv) = (Vec::new(), Vec::new());
    for (na, end, ua, va, sa, ss, ta, ts, col, row) in spec {
        for i in 0..counts[ua] {
            for j in 0..counts[va] {
                quads.push([(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].map(|(i, j)| {
                    let mut p = [0; 3];
                    (p[na], p[ua], p[va]) = (if end { counts[na] } else { 0 }, i, j);
                    let part = |a: usize, up: bool| {
                        let s = p[a] as f64 / counts[a] as f64;
                        if up { s } else { 1.0 - s }
                    };
                    uv.push(DVec2::new(
                        u0 + sc * (col_l[col] + part(sa, ss) * col_w[col]),
                        v0 + sc * (row_b[row] + part(ta, ts) * row_h[row]),
                    ));
                    index[(p[0] * ny + p[1]) * nz + p[2]]
                }));
            }
        }
    }
    Lattice { at, quads, uv }
}

/// Equirectangular per-corner UVs of a face's unit directions: u = azimuth from +X / 2 pi, v = 0.5 + latitude / pi. The face is
/// unwrapped around its own mean azimuth so one that straddles the seam gets continuous (slightly < 0 or > 1) values; a corner
/// on a pole takes the face's azimuth.
fn spherical_uv(d: [DVec3; 4]) -> [DVec2; 4] {
    let azimuth = d.map(|p| (p.x.hypot(p.y) > 1e-9).then(|| p.y.atan2(p.x)));
    let (s, c) = azimuth.iter().flatten().fold((0.0, 0.0), |(s, c), a| (s + a.sin(), c + a.cos()));
    let middle = s.atan2(c);
    std::array::from_fn(|i| {
        let off = azimuth[i].map_or(0.0, |a| (a - middle + PI).rem_euclid(TAU) - PI);
        DVec2::new((middle / TAU).rem_euclid(1.0) + off / TAU, 0.5 + d[i].z.clamp(-1.0, 1.0).asin() / PI)
    })
}

/// The texture layout of a [`quad_sphere`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SphereUv {
    /// Equirectangular from the direction; every face is unwrapped around its own azimuth so no face smears across the seam; an
    /// even n puts a vertex exactly on each pole and makes the seam a cell edge.
    #[default]
    Spherical,
    /// The cube's net (see [`cuboid`]).
    Cross,
    None,
}

/// Cube-sphere: a cube with n x n quads per side pushed onto a sphere (near equal-area mapping). radius: the semi-axes (a
/// negative entry mirrors). 6 n^2 quads and 6 n^2 + 2 welded vertices (valence 3 only at the 8 cube corners): ideal for
/// Catmull-Clark subdivision.
pub fn quad_sphere(radius: DVec3, center: DVec3, n: usize, uv: SphereUv) -> Result<Geo> {
    ensure!(n >= 1, "quad_sphere needs n >= 1");
    let l = cube_surface([n; 3], DVec3::ONE);
    let dirs: Vec<DVec3> = l
        .at
        .iter()
        .map(|&p| {
            let q = DVec3::from_array(p.map(|i| i as f64 / n as f64 * 2.0 - 1.0));
            let s = q * q;
            let f = |a: f64, b: f64| (1.0 - a / 2.0 - b / 2.0 + a * b / 3.0).sqrt();
            unit(q * DVec3::new(f(s.y, s.z), f(s.z, s.x), f(s.x, s.y)))
        })
        .collect();
    let coords = match uv {
        SphereUv::Spherical => Some(l.quads.iter().flat_map(|f| spherical_uv(f.map(|i| dirs[i as usize]))).collect()),
        SphereUv::Cross => Some(l.uv),
        SphereUv::None => None,
    };
    let verts = dirs.iter().map(|&d| d * radius + center).collect();
    let g = Geo { verts, faces: l.quads.into_iter().collect(), uv: coords, face_mat: None };
    Ok(if radius.x * radius.y * radius.z < 0.0 { g.flipped() } else { g })
}

/// Axis-aligned box (the Python's `box`): size the full extents, all > 0; segments cells per axis. Closed, welded vertices (raster
/// order, x slowest), all quads, faces ordered +X, -X, +Y, -Y, +Z, -Z. UV: the box unfolded as a cross in true proportion
/// (uniform texel density); every face reads un-mirrored seen from outside with +Z up (the top and bottom faces have +Y / -Y up).
pub fn cuboid(size: DVec3, center: DVec3, segments: [usize; 3], uv: bool) -> Result<Geo> {
    ensure!(size.min_element() > 0.0, "box size must be > 0");
    ensure!(segments.iter().all(|&s| s >= 1), "box segments must be >= 1");
    let l = cube_surface(segments, size);
    let seg = DVec3::from_array(segments.map(|s| s as f64));
    let at = |p: &[u32; 3]| (DVec3::from_array(p.map(f64::from)) / seg - 0.5) * size + center;
    Ok(Geo { verts: l.at.iter().map(at).collect(), faces: l.quads.into_iter().collect(), uv: uv.then_some(l.uv), face_mat: None })
}

/// Cylinder along Z from -height/2 to +height/2 about `center`: radius (rx, ry), sides points per ring (16 is usual), rings bands
/// along the height. Vertex (ring r from the bottom, side j) = r * sides + j (fan centres appended: bottom first). UV: u around, v
/// along the height, caps planar.
pub fn cylinder(
    radius: DVec2, height: f64, sides: usize, rings: usize, cap_top: Option<Cap>, cap_bottom: Option<Cap>, center: DVec3,
) -> Result<Geo> {
    let ring: Vec<DVec2> = around(sides, 0.0).map(|(c, s)| DVec2::new(radius.x * c, radius.y * s)).collect();
    let zs: Vec<f64> = linspace(-0.5, 0.5, rings + 1).map(|z| z * height).collect();
    let stack = Rings::from_fn(rings + 1, sides, |i, j| ring[j].extend(zs[i]));
    let o = LoftOpts { cap_start: cap_bottom, cap_end: cap_top, ..Default::default() };
    Ok(loft(stack, o)?.translated(center))
}

/// Cone along Z: base ring at -height/2, apex at +height/2 about `center`; rings: bands up the slope; cap: add a base fan (the
/// apex and the cap centre are pole vertices).
pub fn cone(radius: f64, height: f64, sides: usize, rings: usize, cap: bool, center: DVec3) -> Result<Geo> {
    let mut profile = Vec::with_capacity(rings + 2);
    if cap {
        profile.push(DVec2::new(0.0, -0.5 * height));
    }
    profile.extend(linspace(0.0, 1.0, rings + 1).map(|t| DVec2::new(radius * (1.0 - t), (t - 0.5) * height)));
    Ok(revolve(&profile, RevolveOpts { segments: sides, ..Default::default() })?.translated(center))
}

/// Capsule along Z: a cylinder of straight length `height` (between the hemisphere centres; 0 gives a sphere) closed by two
/// hemispheres of `rings` latitude bands (4 is usual). UV: u around, v by profile arc length (bottom 0 -> top 1).
pub fn capsule(radius: f64, height: f64, sides: usize, rings: usize, center: DVec3) -> Result<Geo> {
    ensure!(rings >= 1, "capsule needs rings >= 1");
    let half = |from: f64, to: f64, z: f64| {
        linspace(from, to, rings + 1).map(move |a| DVec2::new(radius * a.cos(), z + radius * a.sin()))
    };
    let mut profile: Vec<DVec2> = half(-FRAC_PI_2, 0.0, -0.5 * height).collect();
    profile.extend(half(0.0, FRAC_PI_2, 0.5 * height).skip(if height > TINY { 0 } else { 1 }));
    Ok(revolve(&profile, RevolveOpts { segments: sides, ..Default::default() })?.translated(center))
}

/// Flat disc facing `normal` (counter-clockwise seen from its tip; the first vertex lies along the x axis of the normal's frame).
/// rings: 0 = one n-gon with `sides` vertices; >= 1 = a centre vertex (index 0) with a triangle fan and, for rings >= 2, quad
/// bands. UV: planar, the disc fills the inscribed circle of the unit square.
pub fn disc(radius: f64, sides: usize, center: DVec3, normal: DVec3, rings: usize) -> Result<Geo> {
    let normal = unit(normal);
    ensure!(normal != DVec3::ZERO, "disc: zero normal");
    ensure!(sides >= 3, "disc needs sides >= 3");
    let f = frame_from(Some(normal), None, None, DVec3::Z)?;
    let ring = || around(sides, 0.0);
    let dir = |(c, s): (f64, f64)| c * f.x_axis + s * f.y_axis;
    let n = sides as u32;
    if rings == 0 {
        let mut faces = Faces::default();
        faces.push(0..n);
        return Ok(Geo {
            verts: ring().map(|a| center + radius * dir(a)).collect(),
            faces,
            uv: Some(ring().map(|(c, s)| 0.5 + 0.5 * DVec2::new(c, s)).collect()),
            face_mat: None,
        });
    }
    let (mut verts, mut spots) = (vec![center], vec![DVec2::splat(0.5)]);
    for k in 1..=rings {
        let (r, rho) = (radius * k as f64 / rings as f64, k as f64 / rings as f64);
        verts.extend(ring().map(|a| center + r * dir(a)));
        spots.extend(ring().map(|(c, s)| 0.5 + 0.5 * rho * DVec2::new(c, s)));
    }
    let mut faces: Faces = (0..n).map(|j| [0, 1 + j, 1 + (j + 1) % n]).collect();
    for a in (0..rings as u32 - 1).map(|k| 1 + k * n) {
        (0..n).for_each(|j| faces.push([a + j, a + n + j, a + n + (j + 1) % n, a + (j + 1) % n]));
    }
    let uv = faces.flat.iter().map(|&i| spots[i as usize]).collect();
    Ok(Geo { verts, faces, uv: Some(uv), face_mat: None })
}

/// Flat grid facing `normal`: size the extent along local x and y, segments cells per direction, up the in-plane direction of
/// local y (projected perpendicular to the normal; local x = y x normal). Vertex (row, col) = row * (nx + 1) + col, rows running
/// along local y. UV 0..1.
pub fn plane(size: DVec2, segments: [usize; 2], center: DVec3, normal: DVec3, up: DVec3) -> Result<Geo> {
    let normal = unit(normal);
    ensure!(normal != DVec3::ZERO, "plane: zero normal");
    let f = frame_from(Some(normal), None, Some(up), DVec3::Z)?;
    let [nx, ny] = segments;
    let steps = |n: usize, s: f64| linspace(0.0, 1.0, n + 1).map(|t| (t - 0.5) * s).collect::<Vec<_>>();
    let (xs, ys) = (steps(nx, size.x), steps(ny, size.y));
    let grid = Rings::from_fn(ny + 1, nx + 1, |i, j| center + xs[j] * f.x_axis + ys[i] * f.y_axis);
    loft(grid, LoftOpts { closed: false, ..Default::default() })
}

/// Parametric patch P(u, v) tessellated with nu x nv quads; u and v run over 0..1. closed_u, closed_v: wrap that direction
/// (cylinder / torus): the end value 1 is then not sampled. The quad normals follow dP/du x dP/dv; UV = (u, v) with their own
/// closing corner values on seams; vertex (row, col) = row * cols + col, a row for each v.
pub fn surface(
    mut f: impl FnMut(f64, f64) -> DVec3, nu: usize, nv: usize, closed_u: bool, closed_v: bool, uv: bool,
) -> Result<Geo> {
    ensure!(nu >= 1 && nv >= 1, "surface needs nu >= 1 and nv >= 1");
    let grid = Rings::from_fn(nv + !closed_v as usize, nu + !closed_u as usize, |i, j| {
        f(j as f64 / nu as f64, i as f64 / nv as f64)
    });
    loft(grid, LoftOpts { closed: closed_u, looped: closed_v, uv, ..Default::default() })
}
