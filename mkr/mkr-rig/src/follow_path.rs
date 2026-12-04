//! A curve's path and the Follow Path constraint, as Blender 4.2 computes them (found from its numbers:
//! `tests/blender/follow_path_cases.py`).
//!
//! # The path ([`Path::new`])
//!
//! Blender follows the first spline of a curve object (a second spline changes nothing), tessellated as it draws it:
//!
//! - `POLY`: its points.
//! - `BEZIER`: `resolution_u` points per segment at `t = i / resolution_u` of the cubic (an open spline's last point
//!   after them); a segment from a `VECTOR` right handle to a `VECTOR` left handle is straight: its start point only.
//!   A cyclic spline's path starts at its last point (the segment from the last point to the first).
//! - `NURBS` of order `k` (kept within the points' count `n`): `resolution_u` points per segment (`n - 1` segments, `n`
//!   when cyclic) at equal steps of the knot parameter over the domain `[knot[k - 1], knot[count]]` (the end excluded
//!   when cyclic), the rational curve of the points' weights. Open: uniform knots `i`; `use_endpoint_u` `k` equal knots
//!   at each end; `use_bezier_u` `max(0, ⌊(i - k + 1)/(k - 1)⌋)`; both `⌊(i - 1)/(k - 1)⌋`. Cyclic, over the points and
//!   their first `k - 1` again: uniform; `use_bezier_u` `⌊(i - 2)/(k - 1)⌋`, with `use_endpoint_u` too
//!   `⌊(i - 1)/(k - 1)⌋`; `use_endpoint_u` alone: the open endpoint curve through the points and the first again.
//!   Bezier knots Blender cannot make (cyclic: `n` not a multiple of `k - 1`, or `n == k`; open: `n == k > 2`
//!   without `use_endpoint_u`) make no path: [`Path::new`] gives `None` and the constraint leaves its owner as it is.
//!
//! Each tessellated point holds a tilt and a radius: a poly spline's own; a Bezier spline's interpolated between its
//! points by `tilt_interpolation` / `radius_interpolation` (`LINEAR`; `EASE` `3t² - 2t³`; `CARDINAL` the cardinal
//! spline of tension 0.71 and `BSPLINE` the uniform cubic B-spline, both over the four nearest points, the end points
//! repeated past the ends of an open spline), its last point and a straight segment's start point their own; a NURBS
//! spline's by the same rational basis as its position. A point on its predecessor is dropped.
//!
//! A direction at each tessellated point: the bisector of the unit vectors of the segments before and after it; at the
//! ends of an open spline the control polygon's end (`P1 - P0`; a Bezier point's right handle from its point, the last
//! point from its left handle). A frame at each (its Y the direction): `MINIMUM` twist starts with the frame whose X is
//! `Y × Z` (world X when the direction is vertical) and carries it by the smallest rotation from each direction to the
//! next; a cyclic one starts that frame at the last point, goes once round, and takes the twist `θ` it comes back with
//! off in equal steps by point (point `k`'s frame turned about its Y by `-θ (k + 2) / n`). `Z_UP`: each point's frame
//! is the first kind. Then each frame turns about its Y by the point's tilt.
//!
//! At a factor `f` (0 to 1 along the length of the tessellated polyline, the closing segment of a cyclic one in it):
//! the position and the radius linearly between the two points of the segment it falls in, the frame by slerp. Before 0
//! and after 1 an open path goes on along its first / last segment at the same speed, with the frame and the radius of
//! its end; a cyclic path wraps.
//!
//! # The constraint ([`follow_path`])
//!
//! The factor: `offset_factor` (0 to 1) with `use_fixed_location`, else `(eval_time - offset) / path_duration` with
//! the curve's (keyed) `eval_time` and `path_duration`, clamped to 0..1 by its `use_path_clamp` on an open path (a
//! cyclic one wraps). The owner's world matrix becomes `curve_world · T(position) · R · S · owner`: `R` the frame with
//! the owner's `forward_axis` along the direction (its negative for `TRACK_NEGATIVE_*`) and its `up_axis` along the
//! frame's Z when `use_curve_follow` (else none), `S` the radius when `use_curve_radius`; without it each axis of the
//! result is scaled back to the length of the owner's own. A forward and an up axis on the same letter leave the owner
//! as it is. The influence blend is the caller's (`conspace::blend`).
//!
//! The cases show these change nothing: the curve's `use_path`, `use_path_follow`, `use_stretch`, `use_deform_bounds`,
//! `use_radius`, bevel, `path_duration` and `use_path_clamp` with a fixed location; the constraint's `offset` with a
//! fixed location; a second spline.
//!
//! `Err` (not implemented): `twist_mode` `TANGENT`; `twist_smooth` other than 0; a 2D curve; a curve without splines;
//! a spline of fewer than two points; a spline turning straight back on itself at a tessellated point; a zero-length
//! end direction (a Bezier end handle on its point) or closing segment.
//!
//! Where Blender is not continuous: where a `MINIMUM` frame's first direction passes the vertical (its X jumps to
//! world X); where a turn of the tessellated polyline passes 180 degrees (the bisector flips); where a NURBS spline's
//! Bezier knots become impossible (the path goes). The cases stay off these.
//!
//! Where ours differs from Blender: Blender computes in 32-bit floats, we in 64. Over the 1664 evaluations of
//! `tests/data/follow_path`, 1649 agree within 2e-5 and all within 7.8e-5: a frame carried over many small turns
//! (resolution 12) or between nearly equal directions (an order 2 NURBS spline: tessellated points on straight lines)
//! drifts by up to 7.7e-5 in Blender's 32-bit rotations; a position far along a long path or past its ends by up to
//! 3.2e-5 (its arc length in 32 bits).

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4};
use anyhow::{bail, Result};

/// A spline's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplineType {
    Poly,
    Bezier,
    Nurbs,
}

impl SplineType {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "POLY" => Self::Poly,
            "BEZIER" => Self::Bezier,
            "NURBS" => Self::Nurbs,
            _ => bail!("follow_path: spline type {name} not implemented"),
        })
    }
}

/// A Bezier spline's `tilt_interpolation` / `radius_interpolation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    Cardinal,
    BSpline,
    Ease,
}

impl Interpolation {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "LINEAR" => Self::Linear,
            "CARDINAL" => Self::Cardinal,
            "BSPLINE" => Self::BSpline,
            "EASE" => Self::Ease,
            _ => bail!("follow_path: interpolation {name} not implemented"),
        })
    }
}

/// The curve's `twist_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwistMode {
    Minimum,
    ZUp,
}

impl TwistMode {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "MINIMUM" => Self::Minimum,
            "Z_UP" => Self::ZUp,
            _ => bail!("follow_path: twist_mode {name} not implemented"),
        })
    }
}

/// A Bezier point's `handle_left_type` / `handle_right_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleType {
    Free,
    Aligned,
    Vector,
    Auto,
    AutoClamped,
}

impl HandleType {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "FREE" => Self::Free,
            "ALIGNED" => Self::Aligned,
            "VECTOR" => Self::Vector,
            "AUTO" => Self::Auto,
            "AUTO_CLAMPED" => Self::AutoClamped,
            _ => bail!("follow_path: handle type {name} not implemented"),
        })
    }
}

/// A control point in the curve object's space. A poly or NURBS point's `co` and `w` (its weight; 1 for poly); a
/// Bezier point's `co`, handles and their types (`w` unused; the handle types of other points unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlPoint {
    pub co: DVec3,
    pub w: f64,
    pub handle_left: DVec3,
    pub handle_right: DVec3,
    pub handle_left_type: HandleType,
    pub handle_right_type: HandleType,
    pub tilt: f64,
    pub radius: f64,
}

/// A spline by its RNA settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Spline {
    pub kind: SplineType,
    pub points: Vec<ControlPoint>,
    pub use_cyclic_u: bool,
    pub resolution_u: u32,
    pub order_u: u32,
    pub use_endpoint_u: bool,
    pub use_bezier_u: bool,
    pub tilt_interpolation: Interpolation,
    pub radius_interpolation: Interpolation,
}

/// The curve data's settings the path reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveSettings {
    pub twist_mode: TwistMode,
    pub twist_smooth: f64,
    /// `dimensions == "3D"`.
    pub is_3d: bool,
}

/// A curve's path in the curve object's space.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// The tessellated points in path order.
    pub points: Vec<DVec3>,
    /// Each point's frame (Y the direction, the tilt in it).
    pub frames: Vec<DQuat>,
    pub radii: Vec<f64>,
    pub cyclic: bool,
    /// Arc length at each point (and at the closing point of a cyclic path).
    cum: Vec<f64>,
}

/// Where a factor falls on a path: the position, the frame and the radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathPoint {
    pub position: DVec3,
    pub frame: DQuat,
    pub radius: f64,
}

struct Tess {
    points: Vec<DVec3>,
    tilts: Vec<f64>,
    radii: Vec<f64>,
    /// Directions at the open ends (the control polygon's).
    ends: Option<(DVec3, DVec3)>,
}

fn unit(v: DVec3, what: &str) -> Result<DVec3> {
    let l = v.length();
    if l <= 1e-12 {
        bail!("follow_path: zero-length {what} not implemented");
    }
    Ok(v / l)
}

fn interp4(kind: Interpolation, p: [f64; 4], t: f64) -> f64 {
    let (t2, t3) = (t * t, t * t * t);
    let w = match kind {
        Interpolation::Linear => [0.0, 1.0 - t, t, 0.0],
        Interpolation::Ease => {
            let e = 3.0 * t2 - 2.0 * t3;
            [0.0, 1.0 - e, e, 0.0]
        }
        Interpolation::Cardinal => {
            let fc = 0.71;
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        Interpolation::BSpline => [
            -t3 / 6.0 + t2 / 2.0 - t / 2.0 + 1.0 / 6.0,
            t3 / 2.0 - t2 + 2.0 / 3.0,
            -t3 / 2.0 + t2 / 2.0 + t / 2.0 + 1.0 / 6.0,
            t3 / 6.0,
        ],
    };
    w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3] * p[3]
}

fn bezier_tess(s: &Spline) -> Result<Tess> {
    let pts = &s.points;
    let n = pts.len();
    let res = s.resolution_u as usize;
    let cyc = s.use_cyclic_u;
    let segs = if cyc { n } else { n - 1 };
    let mut t = Tess { points: vec![], tilts: vec![], radii: vec![], ends: None };
    let mut start = 0;
    let tilts: Vec<f64> = pts.iter().map(|p| p.tilt).collect();
    let radii: Vec<f64> = pts.iter().map(|p| p.radius).collect();
    let near = |v: &[f64], i: usize| -> [f64; 4] {
        let g = |k: isize| -> f64 {
            if cyc {
                v[k.rem_euclid(n as isize) as usize]
            } else {
                v[k.clamp(0, n as isize - 1) as usize]
            }
        };
        let i = i as isize;
        [g(i - 1), g(i), g(i + 1), g(i + 2)]
    };
    for i in 0..segs {
        let (a, b) = (&pts[i], &pts[(i + 1) % n]);
        let q = [a.co, a.handle_right, b.handle_left, b.co];
        let (ti, ri) = (near(&tilts, i), near(&radii, i));
        if i == n - 1 {
            start = t.points.len();
        }
        // A segment between two vector handles is a straight line: its start point only, with its own tilt and radius.
        if a.handle_right_type == HandleType::Vector && b.handle_left_type == HandleType::Vector {
            t.points.push(a.co);
            t.tilts.push(a.tilt);
            t.radii.push(a.radius);
            continue;
        }
        for k in 0..res {
            let u = k as f64 / res as f64;
            let v = 1.0 - u;
            let w = [v * v * v, 3.0 * v * v * u, 3.0 * v * u * u, u * u * u];
            t.points.push(q[0] * w[0] + q[1] * w[1] + q[2] * w[2] + q[3] * w[3]);
            t.tilts.push(interp4(s.tilt_interpolation, ti, u));
            t.radii.push(interp4(s.radius_interpolation, ri, u));
        }
    }
    if cyc {
        // The path starts at the last point.
        t.points.rotate_left(start);
        t.tilts.rotate_left(start);
        t.radii.rotate_left(start);
    } else {
        let last = &pts[n - 1];
        t.points.push(last.co);
        t.tilts.push(last.tilt);
        t.radii.push(last.radius);
        t.ends = Some((pts[0].handle_right - pts[0].co, last.co - last.handle_left));
    }
    Ok(t)
}

/// Endpoint knots for `count` points of order `k`: `k` zeros, `1, 2, …`, `k` equal last knots.
fn endpoint_knots(count: usize, k: usize) -> Vec<f64> {
    let m = count + k;
    (0..m).map(|i| i.saturating_sub(k - 1).min(m - 2 * k + 1) as f64).collect()
}

/// The basis functions of order `k` at `u` (Cox–de Boor; at the domain's end, its last non-empty span).
fn basis(kn: &[f64], k: usize, count: usize, u: f64) -> Vec<f64> {
    let span = if u >= kn[count] {
        (0..count).rev().find(|&i| kn[i] < kn[i + 1])
    } else {
        (0..kn.len() - 1).find(|&i| kn[i] <= u && u < kn[i + 1])
    };
    let mut n = vec![0.0; kn.len() - 1];
    if let Some(i) = span {
        n[i] = 1.0;
    }
    for o in 2..=k {
        for i in 0..kn.len() - o {
            let d1 = kn[i + o - 1] - kn[i];
            let d2 = kn[i + o] - kn[i + 1];
            let a = if d1 > 0.0 { (u - kn[i]) / d1 * n[i] } else { 0.0 };
            let b = if d2 > 0.0 { (kn[i + o] - u) / d2 * n[i + 1] } else { 0.0 };
            n[i] = a + b;
        }
    }
    n.truncate(count);
    n
}

fn nurbs_tess(s: &Spline) -> Result<Option<Tess>> {
    let n = s.points.len();
    let cyc = s.use_cyclic_u;
    // Blender keeps the order within the points' count.
    let k = (s.order_u as usize).min(n);
    if k < 2 {
        bail!("follow_path: NURBS order {} not implemented", s.order_u);
    }
    // Bezier knots Blender cannot make: it makes no path (the constraint does nothing).
    if s.use_bezier_u && if cyc { n % (k - 1) != 0 || n == k } else { n == k && k > 2 && !s.use_endpoint_u } {
        return Ok(None);
    }
    let d = k as isize - 1;
    // The points the basis runs over (indices into the spline's) and their knots.
    let group =
        |count: usize, shift: isize| (0..(count + k) as isize).map(|i| (i - shift).div_euclid(d) as f64).collect();
    let (idx, kn): (Vec<usize>, Vec<f64>) = if cyc && s.use_bezier_u {
        let count = n + k - 1;
        ((0..count).collect(), group(count, if s.use_endpoint_u { 1 } else { 2 }))
    } else if cyc && s.use_endpoint_u {
        // An open endpoint curve through the points and the first point again.
        ((0..=n).collect(), endpoint_knots(n + 1, k))
    } else if cyc {
        let count = n + k - 1;
        ((0..count).collect(), (0..count + k).map(|i| i as f64).collect())
    } else if s.use_bezier_u && s.use_endpoint_u {
        ((0..n).collect(), group(n, 1))
    } else if s.use_bezier_u {
        ((0..n).collect(), (0..(n + k) as isize).map(|i| (i - d).div_euclid(d).max(0) as f64).collect())
    } else if s.use_endpoint_u {
        ((0..n).collect(), endpoint_knots(n, k))
    } else {
        ((0..n).collect(), (0..n + k).map(|i| i as f64).collect())
    };
    let pts: Vec<&ControlPoint> = idx.iter().map(|&i| &s.points[i % n]).collect();
    let count = pts.len();
    let (u0, u1) = (kn[k - 1], kn[count]);
    let total = s.resolution_u as usize * if cyc { n } else { n - 1 };
    let mut t = Tess { points: vec![], tilts: vec![], radii: vec![], ends: None };
    for j in 0..total {
        let u = u0 + (u1 - u0) * j as f64 / if cyc { total } else { total - 1 } as f64;
        let b = basis(&kn, k, count, u);
        let (mut sum, mut p, mut tilt, mut rad) = (0.0, DVec3::ZERO, 0.0, 0.0);
        for (bi, cp) in b.iter().zip(&pts) {
            let bw = bi * cp.w;
            sum += bw;
            p += cp.co * bw;
            tilt += cp.tilt * bw;
            rad += cp.radius * bw;
        }
        t.points.push(p / sum);
        t.tilts.push(tilt / sum);
        t.radii.push(rad / sum);
    }
    if !cyc {
        t.ends = Some((s.points[1].co - s.points[0].co, s.points[n - 1].co - s.points[n - 2].co));
    }
    Ok(Some(t))
}

fn poly_tess(s: &Spline) -> Tess {
    let n = s.points.len();
    Tess {
        points: s.points.iter().map(|p| p.co).collect(),
        tilts: s.points.iter().map(|p| p.tilt).collect(),
        radii: s.points.iter().map(|p| p.radius).collect(),
        ends: (!s.use_cyclic_u).then(|| (s.points[1].co - s.points[0].co, s.points[n - 1].co - s.points[n - 2].co)),
    }
}

/// The frame whose Y is `dir` and whose X is `dir × Z` (world X when `dir` is vertical).
fn z_up(dir: DVec3) -> DQuat {
    let c = dir.cross(DVec3::Z);
    let x = if c.length_squared() > 1e-24 { c.normalize() } else { DVec3::X };
    DQuat::from_mat3(&DMat3::from_cols(x, dir, x.cross(dir))).normalize()
}

impl Path {
    /// The path of a curve's splines (it follows the first), in the curve object's space; `None` where Blender makes
    /// none (a NURBS spline whose Bezier knots it cannot make), and the constraint leaves its owner as it is.
    pub fn new(splines: &[Spline], curve: &CurveSettings) -> Result<Option<Path>> {
        if !curve.is_3d {
            bail!("follow_path: a 2D curve not implemented");
        }
        if curve.twist_smooth != 0.0 {
            bail!("follow_path: twist_smooth {} not implemented", curve.twist_smooth);
        }
        let Some(s) = splines.first() else { bail!("follow_path: a curve without splines not implemented") };
        if s.points.len() < 2 {
            bail!("follow_path: a spline of {} points not implemented", s.points.len());
        }
        let mut t = match s.kind {
            SplineType::Poly => poly_tess(s),
            SplineType::Bezier => bezier_tess(s)?,
            SplineType::Nurbs => match nurbs_tess(s)? {
                Some(t) => t,
                None => return Ok(None),
            },
        };
        let cyc = s.use_cyclic_u;
        // A point on its predecessor is dropped.
        let mut keep = 0;
        for i in 0..t.points.len() {
            if i == 0 || t.points[i] != t.points[keep - 1] {
                t.points[keep] = t.points[i];
                t.tilts[keep] = t.tilts[i];
                t.radii[keep] = t.radii[i];
                keep += 1;
            }
        }
        t.points.truncate(keep);
        t.tilts.truncate(keep);
        t.radii.truncate(keep);
        let p = &t.points;
        let n = p.len();
        // Directions.
        let seg = |i: usize| unit(p[(i + 1) % n] - p[i], "segment");
        let mut dirs = Vec::with_capacity(n);
        for i in 0..n {
            let d = match (t.ends, i) {
                (Some((a, _)), 0) => unit(a, "end direction")?,
                (Some((_, b)), i) if i == n - 1 => unit(b, "end direction")?,
                _ => {
                    let sum = seg((i + n - 1) % n)? + seg(i)?;
                    if sum.length() <= 1e-6 {
                        bail!("follow_path: a spline turning straight back on itself not implemented");
                    }
                    sum.normalize()
                }
            };
            dirs.push(d);
        }
        // Frames.
        let mut frames: Vec<DQuat> = match curve.twist_mode {
            TwistMode::ZUp => dirs.iter().map(|&d| z_up(d)).collect(),
            TwistMode::Minimum if !cyc => {
                let mut f = vec![z_up(dirs[0])];
                for i in 1..n {
                    let q = (DQuat::from_rotation_arc(dirs[i - 1], dirs[i]) * f[i - 1]).normalize();
                    f.push(q);
                }
                f
            }
            TwistMode::Minimum => {
                let start = z_up(dirs[n - 1]);
                let mut chain = Vec::with_capacity(n);
                let mut q = start;
                for i in 0..n {
                    q = (DQuat::from_rotation_arc(dirs[(i + n - 1) % n], dirs[i]) * q).normalize();
                    chain.push(q);
                }
                let back = start.inverse() * chain[n - 1];
                let twist = 2.0 * back.y.atan2(back.w);
                let twist = (twist + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
                chain
                    .iter()
                    .enumerate()
                    .map(|(k, c)| (*c * DQuat::from_rotation_y(-twist * (k + 2) as f64 / n as f64)).normalize())
                    .collect()
            }
        };
        for (f, &tilt) in frames.iter_mut().zip(&t.tilts) {
            *f = (*f * DQuat::from_rotation_y(tilt)).normalize();
        }
        let mut cum = vec![0.0];
        for i in 0..if cyc { n } else { n - 1 } {
            let l = (p[(i + 1) % n] - p[i]).length();
            if l <= 1e-12 {
                bail!("follow_path: a zero-length segment (repeated points) not implemented");
            }
            cum.push(cum[i] + l);
        }
        Ok(Some(Path { points: t.points, frames, radii: t.radii, cyclic: cyc, cum }))
    }

    /// The path's length (the tessellated polyline's).
    pub fn length(&self) -> f64 {
        *self.cum.last().unwrap()
    }

    /// The position, frame and radius at factor `f` (a cyclic path wraps; an open one goes on along its ends).
    pub fn at(&self, f: f64) -> PathPoint {
        let n = self.points.len();
        let total = self.length();
        let f = if self.cyclic { f.rem_euclid(1.0) } else { f };
        if !self.cyclic && f < 0.0 {
            let d = (self.points[1] - self.points[0]).normalize();
            return PathPoint {
                position: self.points[0] + d * (f * total),
                frame: self.frames[0],
                radius: self.radii[0],
            };
        }
        if !self.cyclic && f > 1.0 {
            let d = (self.points[n - 1] - self.points[n - 2]).normalize();
            return PathPoint {
                position: self.points[n - 1] + d * ((f - 1.0) * total),
                frame: self.frames[n - 1],
                radius: self.radii[n - 1],
            };
        }
        let s = f * total;
        let segs = self.cum.len() - 1;
        let j = self.cum[1..segs].partition_point(|&c| c <= s);
        let t = ((s - self.cum[j]) / (self.cum[j + 1] - self.cum[j])).clamp(0.0, 1.0);
        let k = (j + 1) % n;
        PathPoint {
            position: self.points[j].lerp(self.points[k], t),
            frame: self.frames[j].slerp(self.frames[k], t),
            radius: self.radii[j] + (self.radii[k] - self.radii[j]) * t,
        }
    }
}

/// The constraint's `forward_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardAxis {
    X,
    Y,
    Z,
    NegX,
    NegY,
    NegZ,
}

impl ForwardAxis {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "FORWARD_X" => Self::X,
            "FORWARD_Y" => Self::Y,
            "FORWARD_Z" => Self::Z,
            "TRACK_NEGATIVE_X" => Self::NegX,
            "TRACK_NEGATIVE_Y" => Self::NegY,
            "TRACK_NEGATIVE_Z" => Self::NegZ,
            _ => bail!("follow_path: forward_axis {name} not implemented"),
        })
    }

    fn axis(self) -> (usize, f64) {
        match self {
            Self::X => (0, 1.0),
            Self::Y => (1, 1.0),
            Self::Z => (2, 1.0),
            Self::NegX => (0, -1.0),
            Self::NegY => (1, -1.0),
            Self::NegZ => (2, -1.0),
        }
    }
}

/// The constraint's `up_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpAxis {
    X,
    Y,
    Z,
}

impl UpAxis {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "UP_X" => Self::X,
            "UP_Y" => Self::Y,
            "UP_Z" => Self::Z,
            _ => bail!("follow_path: up_axis {name} not implemented"),
        })
    }
}

/// The Follow Path constraint's settings by their RNA names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowPath {
    pub use_fixed_location: bool,
    pub offset_factor: f64,
    pub offset: f64,
    pub use_curve_follow: bool,
    pub forward_axis: ForwardAxis,
    pub up_axis: UpAxis,
    pub use_curve_radius: bool,
}

/// The curve's time on the frame: its `eval_time` (its keys' value), `path_duration` and `use_path_clamp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathTime {
    pub eval_time: f64,
    pub path_duration: f64,
    pub use_path_clamp: bool,
}

/// The factor along the path the constraint reads (`use_path_clamp` clamps an open path's only).
pub fn factor(con: &FollowPath, time: &PathTime, path: &Path) -> f64 {
    if con.use_fixed_location {
        return con.offset_factor.clamp(0.0, 1.0);
    }
    let f = (time.eval_time - con.offset) / time.path_duration;
    if time.use_path_clamp && !path.cyclic {
        f.clamp(0.0, 1.0)
    } else {
        f
    }
}

/// The owner's world matrix after the constraint (influence 1), from its world matrix before it and the curve
/// object's world matrix (a curve without a path, [`Path::new`]'s `None`, leaves the owner as it is).
pub fn follow_path(
    owner: &DMat4,
    curve_world: &DMat4,
    path: Option<&Path>,
    con: &FollowPath,
    time: &PathTime,
) -> DMat4 {
    let (fwd, sign) = con.forward_axis.axis();
    let up = con.up_axis as usize;
    let Some(path) = path.filter(|_| fwd != up) else {
        return *owner;
    };
    let p = path.at(factor(con, time, path));
    let mut rot = DMat3::IDENTITY;
    if con.use_curve_follow {
        let f = DMat3::from_quat(p.frame);
        let mut cols = [DVec3::ZERO; 3];
        cols[fwd] = f.y_axis * sign;
        cols[up] = f.z_axis;
        let other = 3 - fwd - up;
        cols[other] = if (fwd + 1) % 3 == up { cols[fwd].cross(cols[up]) } else { cols[up].cross(cols[fwd]) };
        rot = DMat3::from_cols(cols[0], cols[1], cols[2]);
    }
    if con.use_curve_radius {
        rot *= p.radius;
    }
    let h = DMat4::from_cols(
        rot.x_axis.extend(0.0),
        rot.y_axis.extend(0.0),
        rot.z_axis.extend(0.0),
        DVec4::new(p.position.x, p.position.y, p.position.z, 1.0),
    );
    let mut m = *curve_world * h * *owner;
    if !con.use_curve_radius {
        let scale = [owner.x_axis, owner.y_axis, owner.z_axis].map(|c| c.truncate().length());
        for (c, s) in [&mut m.x_axis, &mut m.y_axis, &mut m.z_axis].into_iter().zip(scale) {
            let v = c.truncate();
            *c = (v * (s / v.length())).extend(0.0);
        }
    }
    m
}
