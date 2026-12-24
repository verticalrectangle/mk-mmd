//! Shell toolkit: geometry for props. The rules and a worked example are in docs/modelling.md.
//!
//! Topology is grade A against the Python's `core/shell.py` (vertex and face order included: materials, creases and keys
//! index into them), positions grade B.
//!
//! Forms (what to model with):
//! - [`loft`] / [`station`] / [`pt`]: a body from a few cross-sections along an axis: sections are control polygons of named
//!   points, interpolated smoothly between stations, mirrored, with column / ring creases, end caps and open-top regions.
//!   Meant to be subdivided (a cage).
//! - [`sweep`] / [`tube`] / [`ribbon`]: a profile along a path (rubber strips, trims, piping, handles)
//! - [`lathe`] / [`skin`]: surfaces of revolution, matching sections skinned together
//! - [`rounded_box`]: small parts with real fillets (never a hard-edged cuboid)
//! - [`extrude_profile`]: a side profile pulled across x with rounded rims
//! - [`arch_cutter`]: the solid a wheel arch is cut with (a flared cylinder), for [`crate::boolean`]
//! - [`cage`] with [`rounded_panel`], [`rounded_frame`]: quad cages from rings and outlines
//!
//! 2D tools: [`fillet`] (rounded polyline corners), [`arc`], [`rrect`] (rounded rectangle section), [`ellipse`].

use crate::mesh::{EPS, Mesh};
use crate::num::{Point, argmin, interp1, linspace, round_to, sign, unique_rounded, unit_or};
use anyhow::{Result, bail, ensure};
use glam::{DMat3, DVec2, DVec3};
use std::borrow::Cow;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// An animated or separately posed piece: its mesh in its own frame, the frame's origin in the prop's frame, and the base
/// rotation of the frame (Blender XYZ euler, degrees).
#[derive(Clone, Debug)]
pub struct Part {
    pub mesh: Mesh,
    pub origin: DVec3,
    pub rot: DVec3,
}

/// How a Boolean cut is made: `Exact` is robust, `Fast` skips the clean-up of coplanar faces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    #[default]
    Exact,
    Fast,
}

/// A cage the builder turns into a smooth object: a Subdivision Surface of `levels` over the creased `mesh`, Boolean
/// DIFFERENCE by every mesh of `cutters` (their cut faces take the material role `cutter_role`), then a Bevel
/// `bevel = (width m, segments)` on the edges the cuts leave hard.
#[derive(Clone, Debug)]
pub struct Shell {
    pub mesh: Mesh,
    pub levels: u32,
    pub bevel: Option<(f64, u32)>,
    pub cutters: Vec<Mesh>,
    pub cutter_role: Option<Cow<'static, str>>,
    pub solver: Solver,
}

/// A [`Shell`]: what a part module returns for a cage that is to be subdivided (`levels` is 2 almost everywhere). Chain
/// [`Shell::bevel`], [`Shell::cut`] and [`Shell::solver`] for the rest.
pub fn smooth(mesh: Mesh, levels: u32) -> Shell {
    Shell { mesh, levels, bevel: None, cutters: Vec::new(), cutter_role: None, solver: Solver::Exact }
}

impl Shell {
    pub fn bevel(mut self, width: f64, segments: u32) -> Shell {
        self.bevel = Some((width, segments));
        self
    }

    /// Cut by `cutters`; the cut faces take the material role `role` (None: each cutter's own materials).
    pub fn cut(mut self, cutters: Vec<Mesh>, role: Option<&'static str>) -> Shell {
        (self.cutters, self.cutter_role) = (cutters, role.map(Cow::Borrowed));
        self
    }

    pub fn solver(mut self, solver: Solver) -> Shell {
        self.solver = solver;
        self
    }
}

/// A number for all of a list, or one for each of its entries.
#[derive(Clone, Copy, Debug)]
pub enum Per<'a> {
    One(f64),
    Each(&'a [f64]),
}

impl Per<'_> {
    #[inline]
    pub fn at(&self, i: usize) -> f64 {
        match self {
            Per::One(x) => *x,
            Per::Each(x) => x[i],
        }
    }

    fn check(&self, n: usize, what: &str) {
        if let Per::Each(x) = self {
            assert_eq!(x.len(), n, "{what}: one value, or one for each");
        }
    }
}

impl From<f64> for Per<'_> {
    fn from(x: f64) -> Self {
        Per::One(x)
    }
}

impl<'a> From<&'a [f64]> for Per<'a> {
    fn from(x: &'a [f64]) -> Self {
        Per::Each(x)
    }
}

impl<'a> From<&'a Vec<f64>> for Per<'a> {
    fn from(x: &'a Vec<f64>) -> Self {
        Per::Each(x)
    }
}

impl<'a, const N: usize> From<&'a [f64; N]> for Per<'a> {
    fn from(x: &'a [f64; N]) -> Self {
        Per::Each(x)
    }
}

/// Rings of points: `p` holds them one after another, `m` points each.
#[derive(Clone, Debug, PartialEq)]
pub struct Rings {
    pub p: Vec<DVec3>,
    pub m: usize,
}

impl Rings {
    /// `ns` rings of `m` points, point j of ring i from `f(i, j)`.
    pub fn from_fn(ns: usize, m: usize, mut f: impl FnMut(usize, usize) -> DVec3) -> Rings {
        let mut p = Vec::with_capacity(ns * m);
        for i in 0..ns {
            p.extend((0..m).map(|j| f(i, j)));
        }
        Rings { p, m }
    }

    pub fn count(&self) -> usize {
        self.p.len() / self.m
    }

    pub fn ring(&self, i: usize) -> &[DVec3] {
        &self.p[i * self.m..(i + 1) * self.m]
    }

    pub fn ring_mut(&mut self, i: usize) -> &mut [DVec3] {
        &mut self.p[i * self.m..(i + 1) * self.m]
    }

    /// Another ring at the end; the first one sets how many points a ring has.
    pub fn push(&mut self, ring: impl IntoIterator<Item = DVec3>) {
        let before = self.p.len();
        self.p.extend(ring);
        let n = self.p.len() - before;
        if before == 0 {
            self.m = n;
        }
        assert_eq!(n, self.m, "every ring has the same number of points");
    }
}

impl<R: AsRef<[DVec3]>> FromIterator<R> for Rings {
    fn from_iter<I: IntoIterator<Item = R>>(rings: I) -> Rings {
        let mut out = Rings { p: Vec::new(), m: 0 };
        for r in rings {
            out.push(r.as_ref().iter().copied());
        }
        out
    }
}

impl From<Vec<Vec<DVec3>>> for Rings {
    fn from(rings: Vec<Vec<DVec3>>) -> Rings {
        rings.iter().collect()
    }
}

fn mean(p: &[DVec3]) -> DVec3 {
    p.iter().sum::<DVec3>() / p.len() as f64
}

// =====================================================================================================================
// rotations and placing
// =====================================================================================================================
/// Rotation for Blender's XYZ euler (degrees): R = Rz Ry Rx.
pub fn rot_matrix(rx: f64, ry: f64, rz: f64) -> DMat3 {
    let ((sa, ca), (sb, cb), (sc, cc)) = (rx.to_radians().sin_cos(), ry.to_radians().sin_cos(), rz.to_radians().sin_cos());
    let x = DMat3::from_cols_array(&[1.0, 0.0, 0.0, 0.0, ca, sa, 0.0, -sa, ca]);
    let y = DMat3::from_cols_array(&[cb, 0.0, -sb, 0.0, 1.0, 0.0, sb, 0.0, cb]);
    let z = DMat3::from_cols_array(&[cc, sc, 0.0, -sc, cc, 0.0, 0.0, 0.0, 1.0]);
    z * y * x
}

/// The matrix K with K v = a x v.
fn cross_matrix(a: DVec3) -> DMat3 {
    DMat3::from_cols_array(&[0.0, a.z, -a.y, -a.z, 0.0, a.x, a.y, -a.x, 0.0])
}

/// Rotation about an axis by `deg` degrees (Rodrigues).
pub fn axis_angle(axis: impl Into<DVec3>, deg: f64) -> DMat3 {
    let a = axis.into();
    let k = cross_matrix(a / a.length());
    let t = deg.to_radians();
    DMat3::IDENTITY + t.sin() * k + (1.0 - t.cos()) * (k * k)
}

/// Put a mesh modelled in its own frame (x right, y up, z out of the surface it sits on) onto a surface: its z along
/// `normal`, its y toward `up` (made perpendicular; +z almost everywhere), its origin at `origin`.
pub fn place(mesh: Mesh, origin: impl Into<DVec3>, normal: impl Into<DVec3>, up: impl Into<DVec3>) -> Mesh {
    let (n, up) = (normal.into(), up.into());
    let n = n / n.length();
    let mut u = up - n * up.dot(n);
    if u.length() < 1e-6 {
        u = if n.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
        u -= n * u.dot(n);
    }
    u /= u.length();
    mesh.apply(DMat3::from_cols(u.cross(n), u, n), origin.into())
}

/// Shortest rotation taking the direction of `a` onto the direction of `b`.
pub fn rotation_between(a: impl Into<DVec3>, b: impl Into<DVec3>) -> DMat3 {
    let (a, b) = (a.into(), b.into());
    let (a, b) = (a / a.length(), b / b.length());
    let (v, c) = (a.cross(b), a.dot(b));
    if c < -1.0 + 1e-12 {
        // opposite: any perpendicular axis
        return axis_angle(a.cross(if a.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }), 180.0);
    }
    let k = cross_matrix(v);
    DMat3::IDENTITY + k + (k * k) * (1.0 / (1.0 + c))
}

// =====================================================================================================================
// 2D tools
// =====================================================================================================================
/// n + 1 points on a circle (centre c, radius r) from angle a0 to a1 (radians), both ends included.
pub fn arc(c: impl Into<DVec2>, r: f64, a0: f64, a1: f64, n: usize) -> Vec<DVec2> {
    let c = c.into();
    linspace(a0, a1, n + 1).map(|t| DVec2::new(c.x + r * t.cos(), c.y + r * t.sin())).collect()
}

/// Round the corners of a polyline: `radius` is one value or one per point (0 keeps a corner sharp). Every rounded corner
/// becomes an arc of n segments (n + 1 points; 4 is usual). The tangent length is limited to half of each neighbouring
/// edge, so close corners shrink instead of crossing. Returns the new polyline.
pub fn fillet<'a>(pts: &[DVec2], radius: impl Into<Per<'a>>, n: usize, closed: bool) -> Vec<DVec2> {
    let (np, radius) = (pts.len(), radius.into());
    radius.check(np, "fillet");
    let mut out = Vec::with_capacity(np * (n + 1));
    for (i, &p) in pts.iter().enumerate() {
        let r = if !closed && (i == 0 || i + 1 == np) { 0.0 } else { radius.at(i) };
        let (d0, d1) = (p - pts[(i + np - 1) % np], pts[(i + 1) % np] - p);
        let (l0, l1) = (d0.length(), d1.length());
        if r <= 0.0 || l0 < EPS || l1 < EPS {
            out.push(p);
            continue;
        }
        let (d0, d1) = (d0 / l0, d1 / l1);
        let cross = d0.x * d1.y - d0.y * d1.x;
        let phi = cross.abs().atan2(d0.dot(d1)); // deflection angle
        if phi < 1e-6 {
            out.push(p);
            continue;
        }
        // the arc may use at most half of each adjoining edge; a neighbour that is filleted too keeps its half
        let half = (phi / 2.0).tan();
        let t = (r * half)
            .min(if closed || i > 1 { 0.5 * l0 } else { l0 })
            .min(if closed || i + 2 < np { 0.5 * l1 } else { l1 });
        let r_eff = t / half;
        let s = if cross > 0.0 { 1.0 } else { -1.0 }; // left turn: the centre is on the left
        let start = p - d0 * t;
        let centre = start + DVec2::new(-d0.y, d0.x) * s * r_eff;
        let a_s = (start.y - centre.y).atan2(start.x - centre.x);
        out.extend((0..=n).map(|k| {
            let ang = a_s + phi * s * k as f64 / n as f64;
            DVec2::new(centre.x + r_eff * ang.cos(), centre.y + r_eff * ang.sin())
        }));
    }
    out
}

/// Rounded rectangle section (CCW), w x h centred, corner radius r with n segments per corner (3 is usual).
pub fn rrect(w: f64, h: f64, r: f64, n: usize) -> Vec<DVec2> {
    let r = r.min(w / 2.0 - 1e-9).min(h / 2.0 - 1e-9);
    let (x, y) = (w / 2.0 - r, h / 2.0 - r);
    let corners = [(x, y, 0.0), (-x, y, FRAC_PI_2), (-x, -y, PI), (x, -y, 1.5 * PI)];
    corners.iter().flat_map(|&(cx, cy, a0)| arc((cx, cy), r, a0, a0 + FRAC_PI_2, n)).collect()
}

/// Ellipse (CCW) with the half axes a and b, n points (24 is usual).
pub fn ellipse(a: f64, b: f64, n: usize) -> Vec<DVec2> {
    circle(n, 0.0).map(|(c, s)| DVec2::new(a * c, b * s)).collect()
}

/// Cosine and sine of n angles evenly round the circle from `phase`.
fn circle(n: usize, phase: f64) -> impl ExactSizeIterator<Item = (f64, f64)> {
    (0..n).map(move |i| {
        let t = phase + TAU * i as f64 / n as f64;
        (t.cos(), t.sin())
    })
}

/// Signed area of a closed polygon (positive: counter-clockwise).
pub fn polygon_area(p: &[DVec2]) -> f64 {
    let n = p.len();
    0.5 * (0..n).map(|i| p[i].x * p[(i + 1) % n].y - p[(i + 1) % n].x * p[i].y).sum::<f64>()
}

/// For a closed CCW polygon: per vertex the vector that moves it one unit to the inside along both edges (the mitre).
/// Collinear vertices get the edge normal.
pub fn mitre_offsets(p: &[DVec2]) -> Vec<DVec2> {
    let n = p.len();
    // left of the travel direction = inside for CCW
    let normal = |i: usize| {
        let e = p[(i + 1) % n] - p[i];
        let e = e / e.length().max(EPS);
        DVec2::new(-e.y, e.x)
    };
    let mut prev = normal(n - 1);
    (0..n)
        .map(|i| {
            let own = normal(i);
            let m = (prev + own) / (1.0 + prev.dot(own)).max(1e-6);
            prev = own;
            m
        })
        .collect()
}

// =====================================================================================================================
// primitives
// =====================================================================================================================
/// Grid lines of one axis of a rounded box with half extent h: the corner strips follow tan so that the projected corner
/// arc has equal angles, the flat middle is split every `div` metres (0 = not at all).
fn axis_coords(h: f64, r: f64, k: usize, div: f64) -> Vec<f64> {
    let mut x = Vec::with_capacity(2 * k + 2);
    for i in 0..=k {
        let pos = h - r + r * (i as f64 * FRAC_PI_4 / k as f64).tan();
        x.extend([-pos, pos]);
    }
    if div != 0.0 && h - r > 1e-9 {
        let cnt = (2.0 * (h - r) / div).ceil().max(1.0) as usize;
        x.extend(linspace(-(h - r), h - r, cnt + 1).skip(1).take(cnt - 1));
    }
    unique_rounded(x, 1e12)
}

/// What [`rounded_box`] takes beside the size.
#[derive(Clone, Copy, Debug)]
pub struct BoxOpts<'a> {
    pub center: DVec3,
    /// Radius of every edge.
    pub r: f64,
    /// Half the segments of a corner arc.
    pub k: usize,
    /// Splits the flat faces into cells of about that size (for later displacement); 0 = not at all.
    pub div: f64,
    pub mat: u16,
    /// Which sides to build (x = -X, X = +X, y/Y, z/Z), so a box can sit against a wall without its back.
    pub faces: &'a str,
}

impl Default for BoxOpts<'_> {
    fn default() -> Self {
        BoxOpts { center: DVec3::ZERO, r: 0.01, k: 1, div: 0.0, mat: 0, faces: "xXyYzZ" }
    }
}

/// Box with every edge rounded (radius r, 2k segments per corner arc).
pub fn rounded_box(size: impl Into<DVec3>, o: BoxOpts) -> Mesh {
    let h = size.into() / 2.0;
    let r = o.r.min(h.min_element() * 0.999);
    let coords = [0, 1, 2].map(|a| axis_coords(h[a], r, o.k, o.div));
    let (lo, hi) = (DVec3::splat(r) - h, h - r);
    let (mut v, mut q) = (Vec::new(), Vec::new());
    for a in 0..3 {
        for (sign, ch) in [(-1.0, b"xyz"[a]), (1.0, b"XYZ"[a])] {
            if !o.faces.as_bytes().contains(&ch) {
                continue;
            }
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            let off = v.len() as u32;
            for &u in &coords[b] {
                for &w in &coords[c] {
                    let mut p = DVec3::ZERO;
                    (p[a], p[b], p[c]) = (sign * h[a], u, w);
                    let ctr = p.clamp(lo, hi);
                    let d = p - ctr;
                    v.push(ctr + r * d / d.length().max(EPS) + o.center);
                }
            }
            lattice(&mut q, off, coords[b].len(), coords[c].len(), sign < 0.0);
        }
    }
    Mesh::quads(v, q, o.mat).weld(1e-9)
}

/// The quads of a grid of nu x nv points numbered from `off`, the second index running fastest.
fn lattice(q: &mut Vec<[u32; 4]>, off: u32, nu: usize, nv: usize, flip: bool) {
    q.reserve((nu - 1) * (nv - 1));
    let s = nv as u32;
    for i in 0..nu as u32 - 1 {
        for j in 0..s - 1 {
            let a = off + i * s + j;
            q.push(if flip { [a + 1, a + s + 1, a + s, a] } else { [a, a + s, a + s + 1, a + 1] });
        }
    }
}

/// Flat patch from `origin` spanned by vectors u and v (normal = u x v), nu x nv cells. uv in 0..1.
pub fn grid(
    origin: impl Into<DVec3>, u: impl Into<DVec3>, v: impl Into<DVec3>, nu: usize, nv: usize, uv: bool, mat: u16,
) -> Mesh {
    let (origin, u, v) = (origin.into(), u.into(), v.into());
    let st = || linspace(0.0, 1.0, nu + 1).flat_map(|s| linspace(0.0, 1.0, nv + 1).map(move |t| DVec2::new(s, t)));
    let mut q = Vec::new();
    lattice(&mut q, 0, nu + 1, nv + 1, false);
    let mut m = Mesh::quads(st().map(|p| origin + p.x * u + p.y * v).collect(), q, mat);
    m.uv = uv.then(|| st().collect());
    m
}

/// One flat rectangle (w, h) centred at `center` facing `normal`, its top edge toward `up`; uv 0..1 with (0, 0) at the
/// bottom left as seen from the front.
pub fn quad_in_plane(
    center: impl Into<DVec3>, normal: impl Into<DVec3>, up: impl Into<DVec3>, size: (f64, f64), mat: u16, uv: bool,
) -> Mesh {
    let (n, up) = (normal.into(), up.into());
    let n = n / n.length();
    let up = up - n * up.dot(n);
    let up = up / up.length();
    let right = up.cross(n); // a viewer in front sees this to the right
    let (w, h) = size;
    grid(center.into() - right * w / 2.0 - up * h / 2.0, right * w, up * h, 1, 1, uv, mat)
}

/// What [`lathe`] takes beside the profile.
#[derive(Clone, Copy, Debug)]
pub struct LatheOpts {
    /// Points around.
    pub seg: usize,
    pub mat: u16,
    /// Adds flat discs when the first / last point is off the axis.
    pub closed_ends: bool,
    /// Angle of the first point of every ring (radians).
    pub phase: f64,
}

impl Default for LatheOpts {
    fn default() -> Self {
        LatheOpts { seg: 32, mat: 0, closed_ends: false, phase: 0.0 }
    }
}

/// Surface of revolution about +Z. profile: points (r, z), walked so the outside is on the right (bottom -> top along an
/// outer wall gives outward normals). A point with r = 0 becomes one apex vertex; two identical consecutive points make a
/// crease (the rings are not shared across them).
pub fn lathe(profile: &[DVec2], o: LatheOpts) -> Mesh {
    let seg = o.seg as u32;
    let around: Vec<(f64, f64)> = circle(o.seg, o.phase).collect();
    let (first, last) = (profile[0], profile[profile.len() - 1]);
    let start = (o.closed_ends && first.x > EPS).then(|| DVec2::new(0.0, first.y));
    let end = (o.closed_ends && last.x > EPS).then(|| DVec2::new(0.0, last.y));
    let (mut v, mut q, mut t) = (Vec::with_capacity(profile.len() * o.seg), Vec::new(), Vec::new());
    let mut before: Option<(DVec2, u32, bool)> = None; // the ring before: its point, its first vertex, an apex?
    for p in start.into_iter().chain(profile.iter().copied()).chain(end) {
        let (b, apex) = (v.len() as u32, p.x < EPS);
        if apex {
            v.push(DVec3::new(0.0, 0.0, p.y));
        } else {
            v.extend(around.iter().map(|&(c, s)| DVec3::new(p.x * c, p.x * s, p.y)));
        }
        if let Some((pp, a, was_apex)) = before
            && pp != p
        {
            let ring = (0..seg).map(|j| (j, if j + 1 == seg { 0 } else { j + 1 }));
            match (was_apex, apex) {
                (true, true) => {}
                (true, false) => t.extend(ring.map(|(j, j2)| [a, b + j2, b + j])),
                (false, true) => t.extend(ring.map(|(j, j2)| [a + j, a + j2, b])),
                (false, false) => q.extend(ring.map(|(j, j2)| [a + j, a + j2, b + j2, b + j])),
            }
        }
        before = Some((p, b, apex));
    }
    Mesh::new(v, q, t, o.mat)
}

/// Section frames along a path: per point u = B x T and v = B with B the `up` direction made perpendicular to the tangent T
/// (rotation minimising when `up` is parallel to the path).
pub fn frames(path: &[DVec3], up: DVec3, closed: bool) -> Vec<(DVec3, DVec3)> {
    let n = path.len();
    let tangent = |i: usize| unit_or(difference(path, i, closed), EPS);
    let t0 = tangent(0);
    let mut last = up;
    if (up - t0 * up.dot(t0)).length() < 1e-6 {
        // the path starts along `up`: any perpendicular will do
        last = if t0.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    }
    (0..n)
        .map(|i| {
            let t = tangent(i);
            let mut b = up - t * up.dot(t);
            if b.length() < 1e-6 {
                b = last - t * last.dot(t); // parallel to `up` here: carry the previous frame on
            }
            last = unit_or(b, EPS);
            (last.cross(t), last)
        })
        .collect()
}

/// From the point before to the point after; one-sided at the ends of an open path.
fn difference<P: Point>(p: &[P], i: usize, closed: bool) -> P {
    let n = p.len();
    if closed {
        p[(i + 1) % n] - p[(i + n - 1) % n]
    } else {
        p[(i + 1).min(n - 1)] - p[i.saturating_sub(1)]
    }
}

/// Skin matching sections. Each section must run counter-clockwise seen from the end it faces (looking back along the
/// loft), i.e. with the loft direction as its right-hand normal. closed: sections are rings. Caps (start, end) are fans
/// around the section centroid (star-shaped sections only). uv: u along the sections, v around them.
pub fn skin(sections: impl Into<Rings>, caps: [bool; 2], closed: bool, mat: u16, uv: bool) -> Mesh {
    let s = sections.into();
    let (ns, m) = (s.count(), s.m);
    let across = if closed { m } else { m - 1 };
    let mut q = Vec::with_capacity((ns - 1) * across);
    for i in 0..ns - 1 {
        let (a, b) = ((i * m) as u32, ((i + 1) * m) as u32);
        q.extend((0..across).map(|j| {
            let (j, j2) = (j as u32, ((j + 1) % m) as u32);
            [a + j, a + j2, b + j2, b + j]
        }));
    }
    let mut t = Vec::new();
    let mut v = s.p;
    for (which, flag) in [(0, caps[0]), (ns - 1, caps[1])] {
        if !(closed && flag) {
            continue;
        }
        let (c, a) = (v.len() as u32, (which * m) as u32);
        v.push(mean(&v[which * m..(which + 1) * m]));
        t.extend((0..m).map(|j| {
            let (j, j2) = (a + j as u32, a + ((j + 1) % m) as u32);
            if which == 0 { [j2, j, c] } else { [j, j2, c] }
        }));
    }
    let map = uv.then(|| {
        let mut uv = Vec::with_capacity(v.len());
        uv.extend(linspace(0.0, 1.0, ns).flat_map(|a| linspace(0.0, 1.0, m).map(move |b| DVec2::new(a, b))));
        uv.resize(v.len(), DVec2::ZERO);
        uv
    });
    let mut out = Mesh::new(v, q, t, mat);
    out.uv = map;
    out
}

/// How a section grows along a sweep: one factor for the whole path, one per path point, or one per path point and
/// direction (su, sv).
#[derive(Clone, Copy, Debug)]
pub enum Scale<'a> {
    One(f64),
    Each(&'a [f64]),
    Both(&'a [DVec2]),
}

/// What [`sweep`] takes beside the path and the section.
#[derive(Clone, Copy, Debug)]
pub struct SweepOpts<'a> {
    pub scale: Scale<'a>,
    pub up: DVec3,
    pub caps: [bool; 2],
    /// The path is a ring (no caps).
    pub closed: bool,
    pub mat: u16,
    pub uv: bool,
}

impl Default for SweepOpts<'_> {
    fn default() -> Self {
        SweepOpts { scale: Scale::One(1.0), up: DVec3::Z, caps: [true; 2], closed: false, mat: 0, uv: false }
    }
}

/// A 2D `section` of (u, v) points (counter-clockwise seen along +T) swept along `path`: point = path + u * U + v * V with
/// V = the up vector made perpendicular to the path and U = V x T.
pub fn sweep(path: &[DVec3], section: &[DVec2], o: SweepOpts) -> Mesh {
    let n = path.len();
    match o.scale {
        Scale::Each(s) => assert_eq!(s.len(), n, "sweep: one scale for each path point"),
        Scale::Both(s) => assert_eq!(s.len(), n, "sweep: one scale for each path point"),
        Scale::One(_) => {}
    }
    let mut p = Vec::with_capacity((n + 1) * section.len() + 2);
    for (i, (u, b)) in frames(path, o.up, o.closed).into_iter().enumerate() {
        let sc = match o.scale {
            Scale::One(s) => DVec2::splat(s),
            Scale::Each(s) => DVec2::splat(s[i]),
            Scale::Both(s) => s[i],
        };
        p.extend(section.iter().map(|s| path[i] + s.x * sc.x * u + s.y * sc.y * b));
    }
    if o.closed {
        p.extend_from_within(..section.len()); // ring path: connect the last section to the first
    }
    skin(Rings { p, m: section.len() }, if o.closed { [false; 2] } else { o.caps }, true, o.mat, o.uv)
}

/// What [`tube`] takes beside the path and the radius.
#[derive(Clone, Copy, Debug)]
pub struct TubeOpts {
    pub sides: usize,
    pub caps: [bool; 2],
    pub closed: bool,
    pub mat: u16,
    pub up: DVec3,
    /// v / u of an elliptical tube.
    pub aspect: f64,
}

impl Default for TubeOpts {
    fn default() -> Self {
        TubeOpts { sides: 12, caps: [true; 2], closed: false, mat: 0, up: DVec3::Z, aspect: 1.0 }
    }
}

/// Round (or elliptical) tube along a path; radius one value or per point.
pub fn tube<'a>(path: &[DVec3], radius: impl Into<Per<'a>>, o: TubeOpts) -> Mesh {
    let sec: Vec<DVec2> = circle(o.sides, 0.0).map(|(c, s)| DVec2::new(c, s * o.aspect)).collect();
    let scale = match radius.into() {
        Per::One(r) => Scale::One(r),
        Per::Each(r) => Scale::Each(r),
    };
    sweep(path, &sec, SweepOpts { scale, up: o.up, caps: o.caps, closed: o.closed, mat: o.mat, uv: false })
}

/// A coordinate plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plane {
    Xy,
    Yz,
    Xz,
}

/// Ring path (n points; 48 is usual) of radius r around `center` in a coordinate plane.
pub fn torus_path(r: f64, n: usize, plane: Plane, center: impl Into<DVec3>) -> Vec<DVec3> {
    let c = center.into();
    circle(n, 0.0)
        .map(|(a, b)| match plane {
            Plane::Xy => DVec3::new(c.x + r * a, c.y + r * b, c.z),
            Plane::Yz => DVec3::new(c.x, c.y + r * a, c.z + r * b),
            Plane::Xz => DVec3::new(c.x + r * a, c.y, c.z + r * b),
        })
        .collect()
}

/// What [`ribbon`] takes beside the path, the width and the normal.
#[derive(Clone, Copy, Debug, Default)]
pub struct RibbonOpts {
    /// How far the strip floats above the path.
    pub lift: f64,
    /// > 0: a thin solid (closed with side walls).
    pub thick: f64,
    pub mat: u16,
    pub closed: bool,
}

/// A flat strip of `width` along a path lying on a surface: the strip's face looks along `normal` (a slice of one vector,
/// or one per point).
pub fn ribbon(path: &[DVec3], width: f64, normal: &[DVec3], o: RibbonOpts) -> Mesh {
    let n = path.len();
    assert!(normal.len() == 1 || normal.len() == n, "ribbon: one normal, or one for each path point");
    let nrm = |i: usize| {
        let v = normal[if normal.len() == 1 { 0 } else { i }];
        v / v.length()
    };
    if o.thick > 0.0 {
        let w = width / 2.0;
        let sec = [(-w, 0.0), (w, 0.0), (w, o.thick), (-w, o.thick)].map(DVec2::from);
        let lifted: Vec<DVec3> = path.iter().enumerate().map(|(i, &p)| p + nrm(i) * o.lift).collect();
        let out = sweep(&lifted, &sec, SweepOpts { up: nrm(0), closed: o.closed, mat: o.mat, ..Default::default() });
        return if out.volume() >= 0.0 { out } else { out.flip() };
    }
    let mut v = vec![DVec3::ZERO; 2 * n];
    for i in 0..n {
        let across = unit_or(nrm(i).cross(unit_or(difference(path, i, o.closed), EPS)), EPS);
        let c = path[i] + nrm(i) * o.lift;
        (v[i], v[n + i]) = (c - across * width / 2.0, c + across * width / 2.0);
    }
    let m = n as u32;
    let q = (0..if o.closed { m } else { m - 1 }).map(|i| [i, m + i, m + (i + 1) % m, (i + 1) % m]).collect();
    let out = Mesh::quads(v, q, o.mat);
    // the winding depends on the path's turn: make the face normals look along the normal
    if out.q.first().is_some_and(|f| out.quad_vector(f).dot(nrm(0)) < 0.0) { out.flip() } else { out }
}

// =====================================================================================================================
// profile extrusion: the body panels
// =====================================================================================================================
/// Common y stations of two y-monotone chains (y never decreases; each chain is a function z(y) except that both may start
/// and end with a vertical edge), plus the `extra` y values: (y, z of the bottom, z of the top).
fn stations(bottom: &[DVec2], top: &[DVec2], extra: &[f64]) -> Result<Vec<(f64, f64, f64)>> {
    let split = |c: &[DVec2]| -> Result<(Vec<f64>, Vec<f64>)> {
        ensure!(c.windows(2).all(|w| w[1].x - w[0].x >= -1e-12), "a profile chain must not go backwards in y");
        Ok(c.iter().map(|p| (p.x, p.y)).unzip())
    };
    let ((by, bz), (ty, tz)) = (split(bottom)?, split(top)?);
    // ties (a vertical step): an exact hit takes the later point, so vertical edges are only legal at the two ends, where
    // the first / last y value is the one that is shared
    let ys = unique_rounded([&by, &ty, extra].concat(), 1e9);
    Ok(ys.into_iter().map(|y| (y, interp1(y, &by, &bz), interp1(y, &ty, &tz))).collect())
}

/// What [`extrude_profile`] takes beside the chains and the two sides.
#[derive(Clone, Copy, Debug)]
pub struct ExtrudeOpts {
    /// Radius of the rounded rim on the x0 / x1 side (0 = a sharp edge).
    pub r0: f64,
    pub r1: f64,
    /// Segments per quarter of the two rims.
    pub k0: usize,
    pub k1: usize,
    /// (front, back): the two vertical end edges stay sharp so a neighbouring panel butts against them.
    pub flush: [bool; 2],
    /// Whether the -X / +X side faces are built (a side that is hidden inside another panel can skip its cap).
    pub caps: [bool; 2],
    pub mat: u16,
    /// The rounding fades in over this many metres next to a flush end (stations are added there).
    pub taper: f64,
}

impl Default for ExtrudeOpts {
    fn default() -> Self {
        ExtrudeOpts { r0: 0.0, r1: 0.0, k0: 2, k1: 2, flush: [true; 2], caps: [true; 2], mat: 0, taper: 0.012 }
    }
}

/// Pull a side profile across x with rounded rims.
///
/// bottom, top: chains of (y, z), y increasing, running from the same first y to the same last y; the region between them is
/// the section. Look at it from +X (y to the right, z up). x0 < x1 are the two flat sides (the -X and +X caps).
///
/// The rim is the section of a quarter circle: ring j sits at x1 - r (1 - cos a) with the profile moved inside by
/// r (1 - sin a); the flat top/bottom faces then bridge from the +X rim to the -X rim.
/// Returns a mesh (closed when both caps are built).
pub fn extrude_profile(bottom: &[DVec2], top: &[DVec2], x0: f64, x1: f64, o: ExtrudeOpts) -> Result<Mesh> {
    let y_lo = bottom[0].x.min(top[0].x);
    let y_hi = bottom[bottom.len() - 1].x.max(top[top.len() - 1].x);
    let mut extra = Vec::with_capacity(2);
    extra.extend(o.flush[0].then_some(y_lo + o.taper));
    extra.extend(o.flush[1].then_some(y_hi - o.taper));
    let st = stations(bottom, top, &extra)?;
    let ns = st.len();
    // the polygon: the bottom forward, the top back; where the chains meet at an end they share one vertex
    let meet = |s: (f64, f64, f64)| (s.2 - s.1).abs() < 1e-7;
    let (front, back) = (meet(st[0]), meet(st[ns - 1]));
    let mut p: Vec<DVec2> = st.iter().map(|s| DVec2::new(s.0, s.1)).collect();
    p.extend(st[front as usize..ns - back as usize].iter().rev().map(|s| DVec2::new(s.0, s.2)));
    let n = p.len();
    let idxt = |i: usize| {
        if i == 0 && front {
            0
        } else if i == ns - 1 && back {
            ns - 1
        } else {
            2 * ns - 1 - i - back as usize
        }
    };
    ensure!(polygon_area(&p) >= 0.0, "profile must run bottom chain left to right, then top chain right to left");
    let mitre = mitre_offsets(&p);
    // the vertices of a flush end edge stay sharp
    let mut wgt = vec![1.0; n];
    for (flush, i) in [(o.flush[0], 0), (o.flush[1], ns - 1)] {
        if flush {
            (wgt[i], wgt[idxt(i)]) = (0.0, 0.0);
        }
    }
    let mut v = Vec::with_capacity(n * (o.k0 + o.k1 + 2));
    let mut ring = |x: f64, r: f64, a: f64, sign: f64| {
        for i in 0..n {
            let rr = r * wgt[i];
            let at = p[i] + mitre[i] * (rr * (1.0 - a.sin())); // inset of the profile
            v.push(DVec3::new(x - sign * (rr * (1.0 - a.cos())), at.x, at.y));
        }
    };
    let steps = |r: f64, k: usize| if r > 0.0 { k } else { 0 };
    let (n1, n0) = (steps(o.r1, o.k1), steps(o.r0, o.k0));
    for j in 0..=n1 {
        ring(x1, o.r1, FRAC_PI_2 * j as f64 / n1.max(1) as f64, 1.0);
    }
    for j in (0..=n0).rev() {
        ring(x0, o.r0, FRAC_PI_2 * j as f64 / n0.max(1) as f64, -1.0);
    }
    let (nr, w) = (n1 + n0 + 2, n as u32);
    let mut q = Vec::with_capacity((nr - 1) * n + 2 * ns);
    for a in (0..nr as u32 - 1).map(|t| t * w) {
        q.extend((0..w).map(|j| [a + j, a + w + j, a + w + (j + 1) % w, a + (j + 1) % w]));
    }
    for (which, flag, face_up) in [(0, o.caps[1], true), (nr - 1, o.caps[0], false)] {
        if flag {
            q.extend((0..ns - 1).map(|i| {
                let f = [i, i + 1, idxt(i + 1), idxt(i)].map(|k| (which * n + k) as u32);
                if face_up { f } else { [f[3], f[2], f[1], f[0]] }
            }));
        }
    }
    Ok(Mesh::quads(v, q, o.mat).weld(1e-8))
}

// =====================================================================================================================
// lofted shells: control polygons along an axis
// =====================================================================================================================
/// One control point of a section.
#[derive(Clone, Debug)]
pub struct Pt {
    pub name: Cow<'static, str>,
    pub x: f64,
    pub z: f64,
    /// Offset along the loft axis (a raked or chevron face: the point lies at the station's y + y).
    pub y: f64,
    /// Weight (0..1) of the edges that run along the loft through the point (a character line stays sharp where it is 1).
    pub crease: f64,
}

/// One control point of a half section: lateral x (>= 0), height z. Chain [`Pt::y`] and [`Pt::crease`] for the rest.
pub fn pt(name: impl Into<Cow<'static, str>>, x: f64, z: f64) -> Pt {
    Pt { name: name.into(), x, z, y: 0.0, crease: 0.0 }
}

impl Pt {
    pub fn y(mut self, y: f64) -> Pt {
        self.y = y;
        self
    }

    pub fn crease(mut self, crease: f64) -> Pt {
        self.crease = crease;
        self
    }
}

/// n control points `name0`, `name1`, ... on the circle of radius r about (cx, cz) from angle a0 to a1 (degrees, 0 = +x,
/// 90 = +z): a rounded corner of a section.
#[allow(clippy::too_many_arguments)]
pub fn arc_points(name: &str, cx: f64, cz: f64, r: f64, a0: f64, a1: f64, n: usize, y: f64, crease: f64) -> Vec<Pt> {
    linspace(a0, a1, n)
        .enumerate()
        .map(|(k, a)| {
            let t = a.to_radians();
            Pt { name: format!("{name}{k}").into(), x: cx + r * t.cos(), z: cz + r * t.sin(), y, crease }
        })
        .collect()
}

/// The crease of the edges that run around the section at a station.
#[derive(Clone, Debug, Default)]
pub enum RingCrease {
    #[default]
    None,
    All(f64),
    /// Weight, first and last point name: the part between two named points (both sides).
    Between(f64, Cow<'static, str>, Cow<'static, str>),
}

/// A section at a position along the loft axis.
#[derive(Clone, Debug)]
pub struct Station {
    pub y: f64,
    pub pts: Vec<Pt>,
    pub hard: bool,
    pub ring: RingCrease,
}

/// A section at position y along the loft axis. `pts` is the half section (see [`loft`]). Chain [`Station::hard`],
/// [`Station::ring`] or [`Station::ring_between`] for the rest.
pub fn station(y: f64, pts: Vec<Pt>) -> Station {
    Station { y, pts, hard: false, ring: RingCrease::None }
}

impl Station {
    /// Break the smooth interpolation here (the surface is only continuous, a sharp turn along the axis: put a ring crease on
    /// it).
    pub fn hard(mut self) -> Station {
        self.hard = true;
        self
    }

    /// Crease the whole ring at this station.
    pub fn ring(mut self, w: f64) -> Station {
        self.ring = RingCrease::All(w);
        self
    }

    /// Crease the part of the ring between two named points (both sides).
    pub fn ring_between(
        mut self, w: f64, first: impl Into<Cow<'static, str>>, last: impl Into<Cow<'static, str>>,
    ) -> Station {
        self.ring = RingCrease::Between(w, first.into(), last.into());
        self
    }
}

/// Monotone cubic Hermite interpolation (Fritsch-Carlson: no overshoot between stations) of `y` given at `x`: evaluated at
/// each of `xq`.
pub fn pchip(x: &[f64], y: &[f64], xq: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert_eq!(n, y.len(), "pchip: a value for every position");
    if n == 1 {
        return vec![y[0]; xq.len()];
    }
    let d = pchip_slopes(x, y);
    xq.iter().map(|&q| pchip_at(x, y, &d, q)).collect()
}

fn pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h = |i: usize| x[i + 1] - x[i];
    let delta = |i: usize| (y[i + 1] - y[i]) / h(i);
    if n == 2 {
        return vec![delta(0); 2];
    }
    let end = |h0: f64, h1: f64, d0: f64, d1: f64| {
        let d = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        let d = if sign(d) != sign(d0) { 0.0 } else { d };
        if sign(d0) != sign(d1) && d.abs() > 3.0 * d0.abs() { 3.0 * d0 } else { d }
    };
    let mut out = Vec::with_capacity(n);
    out.push(end(h(0), h(1), delta(0), delta(1)));
    for i in 1..n - 1 {
        let (w1, w2) = (2.0 * h(i) + h(i - 1), h(i) + 2.0 * h(i - 1));
        let (a, b) = (delta(i - 1), delta(i));
        out.push(if a * b > 0.0 { (w1 + w2) / (w1 / a + w2 / b) } else { 0.0 });
    }
    out.push(end(h(n - 2), h(n - 3), delta(n - 2), delta(n - 3)));
    out
}

#[inline]
fn pchip_at(x: &[f64], y: &[f64], d: &[f64], q: f64) -> f64 {
    let i = x.partition_point(|&k| k <= q).saturating_sub(1).min(x.len() - 2);
    let h = x[i + 1] - x[i];
    let t = (q - x[i]) / h;
    let s = 1.0 - t;
    (1.0 + 2.0 * t) * (s * s) * y[i]
        + t * (s * s) * h * d[i]
        + t * t * (3.0 - 2.0 * t) * y[i + 1]
        + t * t * (t - 1.0) * h * d[i + 1]
}

/// The widest gap between two sample rows: a number, or a function of the position.
#[derive(Clone, Copy)]
pub enum Spacing<'a> {
    Every(f64),
    By(&'a dyn Fn(f64) -> f64),
}

impl From<f64> for Spacing<'_> {
    fn from(x: f64) -> Self {
        Spacing::Every(x)
    }
}

/// The sample positions of a loft: every key station plus extra ones so no gap is wider than `spacing`.
pub fn sample_stations(ys: &[f64], spacing: Spacing) -> Vec<f64> {
    let mut out = vec![ys[0]];
    for w in ys.windows(2) {
        let (a, b) = (w[0], w[1]);
        let sp = match spacing {
            Spacing::Every(s) => s,
            Spacing::By(f) => f(0.5 * (a + b)),
        };
        let n = ((b - a) / sp - 1e-9).ceil().max(1.0) as usize;
        out.extend((1..=n).map(|i| a + (b - a) * i as f64 / n as f64));
    }
    out
}

/// A lofted cage (`mesh`) and the maps to address it. Rows are the sample positions `ys`, columns go around the section (`c`
/// of them: the half section's points, then its mirror image without the two centre points). Vertex (r, c) has index
/// r * C + c; body quad (r, c) has the same index in the quads and spans rows r, r + 1 and columns c, c + 1 (mod C).
#[derive(Clone, Debug)]
pub struct Loft {
    pub mesh: Mesh,
    pub ys: Vec<f64>,
    /// The half section's point names, in order.
    pub names: Vec<Cow<'static, str>>,
    pub mirror: bool,
    /// Columns.
    pub c: usize,
}

/// Two named points of a section, in either order: what lies between them (None: all).
pub type Cols<'a> = Option<(&'a str, &'a str)>;

impl Loft {
    // ---- addressing
    /// Rows.
    pub fn r(&self) -> usize {
        self.ys.len()
    }

    /// The vertex at row r, column c.
    pub fn grid(&self, r: usize, c: usize) -> u32 {
        (r * self.c + c) as u32
    }

    /// The index of the named point a column belongs to.
    pub fn order(&self, c: usize) -> usize {
        if c < self.names.len() { c } else { 2 * self.names.len() - 2 - c }
    }

    /// +1 on the +x half, -1 on the mirrored half and 0 for the centre-line points (shared by both halves).
    pub fn side(&self, c: usize) -> i32 {
        let k = self.names.len();
        match c {
            _ if !self.mirror => 1,
            _ if c == 0 || c == k - 1 => 0,
            _ if c < k => 1,
            _ => -1,
        }
    }

    fn index(&self, name: &str) -> usize {
        index_of(&self.names, name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// The row nearest to position y.
    pub fn row(&self, y: f64) -> usize {
        argmin(self.ys.iter().map(|&s| (s - y).abs()))
    }

    /// Row indices between positions y = (y0, y1) inclusive (None: all rows).
    pub fn rows(&self, y: Option<(f64, f64)>) -> std::ops::Range<usize> {
        match y {
            None => 0..self.r(),
            Some((a, b)) => {
                let first = self.ys.partition_point(|&s| s < a - 1e-9);
                first..self.ys.partition_point(|&s| s <= b + 1e-9).max(first)
            }
        }
    }

    /// Whether column c is a point between the named points `cols` on the given side. The centre-line points belong to both.
    fn picks(&self, cols: Cols, side: Option<i32>) -> impl Fn(usize) -> bool + '_ {
        let (a, b) = cols.map_or((0, self.names.len() - 1), |(a, b)| (self.index(a), self.index(b)));
        let (k0, k1) = (a.min(b), a.max(b));
        move |c| {
            (k0..=k1).contains(&self.order(c))
                && (!self.mirror || side.is_none_or(|s| self.side(c) == s || self.side(c) == 0))
        }
    }

    /// Column indices of the points from the named point cols.0 to cols.1 (inclusive; None: all) on the given side (+1, -1;
    /// None: both halves). The centre-line points belong to both sides.
    pub fn cols(&self, cols: Cols, side: Option<i32>) -> Vec<usize> {
        (0..self.c).filter(|&c| self.picks(cols, side)(c)).collect()
    }

    /// The column of a named point on the +x (side = +1) or -x side.
    pub fn col(&self, name: &str, side: i32) -> usize {
        let picks = self.picks(Some((name, name)), Some(side));
        (0..self.c).find(|&c| picks(c)).expect("a named point has a column on each side")
    }

    /// Vertex index of a named point at the row nearest y.
    pub fn vid(&self, y: f64, name: &str, side: i32) -> u32 {
        self.grid(self.row(y), self.col(name, side))
    }

    /// The control point of column c at position y: linear between the two nearest sample rows.
    fn at(&self, y: f64, c: usize) -> DVec3 {
        let i = self.ys.partition_point(|&s| s <= y).saturating_sub(1).min(self.r() - 2);
        let t = (y - self.ys[i]) / (self.ys[i + 1] - self.ys[i]);
        self.mesh.v[self.grid(i, c) as usize] * (1.0 - t) + self.mesh.v[self.grid(i + 1, c) as usize] * t
    }

    /// The control ring at position y.
    pub fn ring(&self, y: f64) -> Vec<DVec3> {
        (0..self.c).map(|c| self.at(y, c)).collect()
    }

    /// A named control point at position y.
    pub fn point(&self, name: &str, y: f64, side: i32) -> DVec3 {
        self.at(y, self.col(name, side))
    }

    /// Where the control ring at position y first crosses the height z going from the first named point of `cols` to the last
    /// (None: bottom centre to top centre) along the +x half (side +1) or the -x half (side -1): (x, y) of the crossing,
    /// x signed, or None when it does not cross.
    pub fn x_at(&self, y: f64, z: f64, side: i32, cols: Cols) -> Option<(f64, f64)> {
        let mut cs = self.cols(cols, Some(side));
        cs.sort_by_key(|&c| self.order(c));
        cs.windows(2).find_map(|w| {
            let (p, q) = (self.at(y, w[0]), self.at(y, w[1]));
            ((p.z - z) * (q.z - z) <= 0.0 && p.z != q.z).then(|| {
                let u = p + (q - p) * ((z - p.z) / (q.z - p.z));
                (u.x, u.y)
            })
        })
    }

    // ---- editing the cage after the loft
    /// Material `mat` for the body quads between positions y = (y0, y1) (None: all) whose two columns both lie between the
    /// named points `cols` (None: all) on the given side (None: both). Subdivision keeps it: the fine faces inherit.
    pub fn assign(&mut self, mat: u16, y: Option<(f64, f64)>, cols: Cols, side: Option<i32>) -> &mut Loft {
        let faces = self.spans(cols, side);
        let rows = self.rows(y);
        for r in rows.start..rows.end.min(self.r() - 1) {
            for &c in &faces {
                self.mesh.qm[r * self.c + c] = mat;
            }
        }
        self
    }

    /// Columns c that are picked together with the next one.
    fn spans(&self, cols: Cols, side: Option<i32>) -> Vec<usize> {
        let picks = self.picks(cols, side);
        (0..self.c).filter(|&c| picks(c) && picks((c + 1) % self.c)).collect()
    }

    /// Crease the edges that run around the section at position y, between the named points `cols` (None: all).
    pub fn crease_ring(&mut self, y: f64, w: f64, cols: Cols, side: Option<i32>) -> &mut Loft {
        let r = self.row(y);
        let pairs: Vec<_> =
            self.spans(cols, side).into_iter().map(|c| [self.grid(r, c), self.grid(r, (c + 1) % self.c)]).collect();
        self.mesh.crease(pairs, w);
        self
    }

    /// Crease the edges that run along the loft through a named point between positions y = (y0, y1).
    pub fn crease_col(&mut self, name: &str, w: f64, y: Option<(f64, f64)>, side: Option<i32>) -> &mut Loft {
        let rows = self.rows(y);
        let mut pairs = Vec::new();
        for c in self.cols(Some((name, name)), side) {
            pairs.extend((rows.start..rows.end.max(1) - 1).map(|r| [self.grid(r, c), self.grid(r + 1, c)]));
        }
        self.mesh.crease(pairs, w);
        self
    }
}

fn index_of(names: &[Cow<'static, str>], name: &str) -> Result<usize> {
    match names.iter().position(|n| n == name) {
        Some(k) => Ok(k),
        None => bail!("'{name}' is not a point of the section"),
    }
}

/// Faces closing the ring of vertices `ring` that looks along the unit vector `axis`: `rings` shrunken copies of the ring
/// toward its centre (a flat disc of quads: no single pinched pole on a big flat face), then a fan to the centre, which is
/// pushed out along `axis` by `bulge` (a dome; the rings follow a parabola). The faces look along `axis`.
fn cap(m: &mut Mesh, first: u32, count: usize, axis: DVec3, rings: usize, bulge: f64, mat: u16) {
    let edge: Vec<DVec3> = m.v[first as usize..first as usize + count].to_vec();
    let c = mean(&edge);
    let n = count as u32;
    let (q0, t0) = (m.q.len(), m.t.len());
    let mut prev = first;
    for k in 1..=rings {
        let t = 1.0 - k as f64 / (rings as f64 + 1.0);
        let ids = m.v.len() as u32;
        m.v.extend(edge.iter().map(|&p| c + (p - c) * t + axis * (bulge * (1.0 - t * t))));
        m.q.extend((0..n).map(|j| [prev + j, prev + (j + 1) % n, ids + (j + 1) % n, ids + j]));
        prev = ids;
    }
    let tip = m.v.len() as u32;
    m.v.push(c + axis * bulge);
    m.t.extend((0..n).map(|j| [prev + j, prev + (j + 1) % n, tip]));
    let p = |i: u32| m.v[i as usize];
    let look: DVec3 = m.t[t0..].iter().map(|f| (p(f[1]) - p(f[0])).cross(p(f[2]) - p(f[0]))).sum::<DVec3>()
        + m.q[q0..].iter().map(|f| (p(f[1]) - p(f[0])).cross(p(f[3]) - p(f[0]))).sum::<DVec3>();
    if look.dot(axis) < 0.0 {
        m.q[q0..].iter_mut().for_each(|f| f.reverse());
        m.t[t0..].iter_mut().for_each(|f| f.reverse());
    }
    m.qm.resize(m.q.len(), mat);
    m.tm.resize(m.t.len(), mat);
}

/// A panel gap across a loft.
#[derive(Clone, Debug)]
pub struct Gap {
    pub y: f64,
    pub width: f64,
    pub depth: f64,
    /// First and last point name of the half section (None: the whole ring).
    pub cols: Option<(Cow<'static, str>, Cow<'static, str>)>,
    pub mat: u16,
}

/// A panel gap across a loft at position y: a groove `width` wide and `depth` deep (a V: two creased rows either side of one
/// row that is pushed in along the section's normal), over the points `cols` = (first name, last name) of the half section
/// (None: the whole ring). The faces between the creased rows get material `mat` (the dark of the gap). The usual groove is
/// 0.006 wide and 0.003 deep.
pub fn gap(y: f64, width: f64, depth: f64, cols: Option<(&'static str, &'static str)>, mat: u16) -> Gap {
    Gap { y, width, depth, cols: cols.map(|(a, b)| (a.into(), b.into())), mat }
}

/// True when the closed polygon crosses itself: two edges that are not neighbours intersect properly. A body whose section
/// does that is not a solid (a Boolean on it returns nothing).
pub fn section_crosses_itself(p: &[DVec2]) -> bool {
    let n = p.len();
    // orientation of r about the line a -> b
    let side = |a: DVec2, b: DVec2, r: DVec2| (b.x - a.x) * (r.y - a.y) - (b.y - a.y) * (r.x - a.x);
    let tol = 1e-12;
    (0..n).any(|i| {
        let (ai, bi) = (p[i], p[(i + 1) % n]);
        (i + 2..n).any(|j| {
            let (aj, bj) = (p[j], p[(j + 1) % n]);
            j - i != n - 1
                && side(ai, bi, aj) * side(ai, bi, bj) < -tol
                && side(aj, bj, ai) * side(aj, bj, bi) < -tol
        })
    })
}

/// What [`loft`] takes beside the stations.
#[derive(Clone)]
pub struct LoftOpts<'a> {
    /// Positions between stations are sampled every so many metres at most; every station is a row.
    pub spacing: Spacing<'a>,
    /// true builds the -x half as a mirror image (the centre points are shared); false takes the points as the whole cyclic
    /// ring (no centre-line rule).
    pub mirror: bool,
    /// Close the first / last ring (`cap_rings` shrunken rings of quads and a fan to a centre point pushed out by
    /// cap_bulge), or leave it open.
    pub caps: [bool; 2],
    pub cap_bulge: [f64; 2],
    pub cap_rings: usize,
    /// Grooves across the loft.
    pub gaps: Vec<Gap>,
    /// u = the share of the ring's length (from the first point) and v = the share of the loft's length.
    pub uv: bool,
    pub mat: u16,
}

impl Default for LoftOpts<'_> {
    fn default() -> Self {
        LoftOpts {
            spacing: Spacing::Every(0.06), mirror: true, caps: [true; 2], cap_bulge: [0.0; 2], cap_rings: 2,
            gaps: Vec::new(), uv: false, mat: 0,
        }
    }
}

/// Loft a body from sections along y (the loft axis; rotate the result for another axis).
///
/// stations: with strictly increasing y. A station's points are a HALF cross-section, the control polygon of the points
/// `pt(name, x, z)` from the underside on the centre line (x = 0) around the +x side to the top on the centre line (x = 0);
/// every station has the same names in the same order.
/// The control polygons are interpolated along y with monotone cubics (no overshoot), so a few stations describe a long
/// smooth shape; at a `hard` station the shape only continues (a sharp turn), and its ring is usually creased.
/// The result is a cage: subdivide it and the polygon rounds off into a smooth surface; creases keep edges sharp (point
/// creases along the body, ring creases around it).
/// Open-top regions (a cockpit): let the top points of the stations in that range run down a lip, the inner wall and across
/// a floor instead of over the top: the section is then a U, and the hard stations at its ends turn the top surface into
/// the opening's front and back walls.
pub fn loft(st: &[Station], o: LoftOpts) -> Result<Loft> {
    ensure!(st.len() >= 2, "loft needs at least two stations");
    let k = st[0].pts.len();
    for s in st {
        ensure!(
            s.pts.len() == k && s.pts.iter().zip(&st[0].pts).all(|(a, b)| a.name == b.name),
            "station y={:?}: the point names differ from the first station's",
            s.y
        );
    }
    let y: Vec<f64> = st.iter().map(|s| s.y).collect();
    ensure!(y.windows(2).all(|w| w[1] > w[0]), "stations must be given in strictly increasing y");
    if o.mirror {
        ensure!(
            st.iter().all(|s| s.pts[0].x.abs() <= 1e-9 && s.pts[k - 1].x.abs() <= 1e-9),
            "a half section starts and ends on the centre line (x = 0)"
        );
        ensure!(k >= 3, "a half section needs at least three points");
    }
    let names: Vec<Cow<'static, str>> = st[0].pts.iter().map(|p| p.name.clone()).collect();
    let mut keys = y.clone();
    keys.extend(o.gaps.iter().flat_map(|g| [g.y - 0.5 * g.width, g.y, g.y + 0.5 * g.width]));
    let ys = sample_stations(&unique_rounded(keys, 1e9), o.spacing);
    let rows = ys.len();
    let last = st.len() - 1;
    let hard: Vec<usize> = (0..=last).filter(|&i| i == 0 || i == last || st[i].hard).collect();

    // one value per row and point: smooth from hard station to hard station
    let interp = |f: fn(&Pt) -> f64| {
        let mut out = vec![0.0; rows * k];
        for w in hard.windows(2) {
            let x = &y[w[0]..=w[1]];
            let from = if w[0] == 0 { 0 } else { ys.partition_point(|&s| s < x[0] - 1e-12) };
            let to = if w[1] == last { rows } else { ys.partition_point(|&s| s <= x[x.len() - 1] + 1e-12) };
            for j in 0..k {
                let col: Vec<f64> = st[w[0]..=w[1]].iter().map(|s| f(&s.pts[j])).collect();
                let d = pchip_slopes(x, &col);
                for r in from..to {
                    out[r * k + j] = pchip_at(x, &col, &d, ys[r]);
                }
            }
        }
        out
    };
    let (mut px, mut pz, pdy, pcr) = (interp(|p| p.x), interp(|p| p.z), interp(|p| p.y), interp(|p| p.crease));
    let span = |a: &str, b: &str| -> Result<(usize, usize)> {
        let (a, b) = (index_of(&names, a)?, index_of(&names, b)?);
        Ok((a.min(b), a.max(b)))
    };
    let section = |px: &[f64], pz: &[f64], r: usize| -> Vec<DVec2> {
        (r * k..(r + 1) * k).map(|i| DVec2::new(px[i], pz[i])).collect()
    };
    let mut gap_rows = Vec::with_capacity(o.gaps.len());
    for g in &o.gaps {
        // the groove: the middle row is pushed in along the normal
        let r = near_row(&ys, g.y);
        let (k0, k1) = g.cols.as_ref().map_or(Ok((0, k - 1)), |(a, b)| span(a, b))?;
        let p = section(&px, &pz, r);
        for j in k0..=k1 {
            let n = match j {
                0 if o.mirror => DVec2::NEG_Y,
                _ if o.mirror && j == k - 1 => DVec2::Y,
                _ => {
                    let t = difference(&p, j, false);
                    DVec2::new(t.y, -t.x) / t.length().max(EPS)
                }
            };
            px[r * k + j] -= g.depth * n.x;
            pz[r * k + j] -= g.depth * n.y;
        }
        gap_rows.push((r, k0, k1, g.mat));
    }
    for (r, y) in ys.iter().enumerate() {
        // every section must be a simple polygon, or the body is no solid
        if section_crosses_itself(&section(&px, &pz, r)) {
            bail!("the section at y = {y:.3} crosses itself (a floor below the underside, a wall through a wall?)");
        }
    }

    let c = if o.mirror { 2 * k - 2 } else { k };
    let mut out = Loft { mesh: Mesh::default(), ys, names, mirror: o.mirror, c };
    let mut v = Vec::with_capacity(rows * c + 2 * (o.cap_rings * c + 1));
    for r in 0..rows {
        v.extend((0..c).map(|col| {
            let i = r * k + out.order(col);
            DVec3::new(if col < k { px[i] } else { -px[i] }, out.ys[r] + pdy[i], pz[i])
        }));
    }
    let mut q = Vec::with_capacity((rows - 1) * c);
    let mut away = 0.0;
    for r in 0..rows - 1 {
        let ctr = mean(&v[r * c..(r + 1) * c]);
        for col in 0..c {
            let f = [(r, col), (r, (col + 1) % c), (r + 1, (col + 1) % c), (r + 1, col)].map(|(r, c)| out.grid(r, c));
            away += outwardness(&v, f, ctr);
            q.push(f);
        }
    }
    // orientation: the body quads face away from the axis (the section's centre) on the whole
    if away < 0.0 {
        q.iter_mut().for_each(|f| f.reverse());
    }
    let map = o.uv.then(|| {
        let (y0, y1) = (out.ys[0], out.ys[rows - 1]);
        let mut uv = Vec::with_capacity(v.len());
        for (r, ring) in v.chunks_exact(c).enumerate() {
            let len = |j: usize| (ring[(j + 1) % c] - ring[j]).length();
            let total = (0..c).map(len).sum::<f64>().max(EPS);
            let mut s = 0.0;
            for j in 0..c {
                uv.push(DVec2::new(s / total, (out.ys[r] - y0) / (y1 - y0)));
                s += len(j);
            }
        }
        uv
    });
    out.mesh = Mesh::quads(v, q, o.mat);
    out.mesh.uv = map;
    // end caps (outward along y)
    for (end, dir) in [(0, -1.0), (1, 1.0)] {
        if o.caps[end] {
            let ring = out.grid(if end == 0 { 0 } else { rows - 1 }, 0);
            cap(&mut out.mesh, ring, c, DVec3::new(0.0, dir, 0.0), o.cap_rings, o.cap_bulge[end], o.mat);
            if let Some(uv) = &mut out.mesh.uv {
                uv.resize(out.mesh.v.len(), DVec2::new(0.5, end as f64));
            }
        }
    }

    // creases: along the body (per point, averaged over the two rows of an edge), around it (per station and gap rim)
    let mut pairs = Vec::new();
    for col in 0..c {
        let j = out.order(col);
        for r in 0..rows - 1 {
            let w = 0.5 * (pcr[r * k + j] + pcr[(r + 1) * k + j]);
            if w > 1e-4 {
                pairs.push(([out.grid(r, col), out.grid(r + 1, col)], w));
            }
        }
    }
    let within = |col: usize, k0: usize, k1: usize| {
        (k0..=k1).contains(&out.order(col)) && (k0..=k1).contains(&out.order((col + 1) % c))
    };
    let mut ring_edges = |r: usize, k0: usize, k1: usize, w: f64| {
        for col in 0..c {
            if within(col, k0, k1) && (o.mirror || col + 1 < c || (k0 == 0 && k1 == k - 1)) {
                pairs.push(([out.grid(r, col), out.grid(r, (col + 1) % c)], w));
            }
        }
    };
    for s in st {
        match &s.ring {
            RingCrease::None => {}
            RingCrease::All(w) if *w == 0.0 => {}
            RingCrease::All(w) => ring_edges(near_row(&out.ys, s.y), 0, k - 1, *w),
            RingCrease::Between(w, a, b) => {
                let (a, b) = (index_of(&out.names, a)?, index_of(&out.names, b)?);
                ring_edges(near_row(&out.ys, s.y), a.min(b), a.max(b), *w);
            }
        }
    }
    let mut dark = Vec::new();
    for &(r, k0, k1, mat) in &gap_rows {
        ring_edges(r - 1, k0, k1, 1.0);
        ring_edges(r + 1, k0, k1, 1.0);
        dark.extend([r - 1, r].iter().flat_map(|r| (0..c).filter(|&col| within(col, k0, k1)).map(move |col| (r * c + col, mat))));
    }
    for (face, mat) in dark {
        out.mesh.qm[face] = mat;
    }
    out.mesh.crease_each(pairs);
    Ok(out)
}

fn near_row(ys: &[f64], y: f64) -> usize {
    argmin(ys.iter().map(|&s| (s - y).abs()))
}

/// How much a quad looks away from `ctr`: twice its area vector on the way from there to its middle.
#[inline]
fn outwardness(v: &[DVec3], f: [u32; 4], ctr: DVec3) -> f64 {
    let [a, b, c, d] = f.map(|i| v[i as usize]);
    (c - a).cross(d - b).dot((a + b + c + d) / 4.0 - ctr)
}

// =====================================================================================================================
// cutters
// =====================================================================================================================
/// What [`arch_cutter`] takes beside the centre, the radius and the two ends.
#[derive(Clone, Copy, Debug)]
pub struct ArchOpts {
    /// How far the outer end flares out, along a quarter-round over the last `lip` metres.
    pub flare: f64,
    pub lip: f64,
    pub seg: usize,
    pub lip_n: usize,
    pub mat: u16,
}

impl Default for ArchOpts {
    fn default() -> Self {
        ArchOpts { flare: 0.025, lip: 0.03, seg: 64, lip_n: 4, mat: 0 }
    }
}

/// The solid a round wheel arch is cut with: a cylinder about the X axis through (y, z) = `center`, of `radius`, from x0
/// (inside the body) to x1 (outside it), whose outer end flares out. Subtract it from a closed body (a Boolean) and the arch
/// gets a rounded rim. x1 < x0 makes the cutter on the -x side. Closed, outward normals.
pub fn arch_cutter(center: (f64, f64), radius: f64, x0: f64, x1: f64, o: ArchOpts) -> Mesh {
    let sgn = if x1 < x0 { -1.0 } else { 1.0 }; // built on the +x side, mirrored for the -x side
    let (a, b) = (sgn * x0, sgn * x1);
    let mut profile = vec![DVec2::new(0.0, a), DVec2::new(radius, a)];
    if o.flare > 0.0 {
        profile.extend(linspace(0.0, 0.5 * PI, o.lip_n + 1).map(|u| {
            DVec2::new(radius + o.flare * (1.0 - u.cos()), b - o.lip * (1.0 - u.sin()))
        }));
    } else {
        profile.push(DVec2::new(radius, b));
    }
    profile.push(DVec2::new(0.0, b));
    let m = lathe(&profile, LatheOpts { seg: o.seg, mat: o.mat, ..Default::default() })
        .rot(0.0, 90.0, 0.0)
        .moved((0.0, center.0, center.1));
    if sgn < 0.0 { m.mirrored_x() } else { m }
}

// =====================================================================================================================
// cages from rings, outlines and panels
// =====================================================================================================================
/// What [`cage`] takes beside the rings.
#[derive(Clone, Copy, Debug)]
pub struct CageOpts<'a> {
    /// The rings are sections (the last point joins the first); false: strips across.
    pub closed: bool,
    /// The last ring joins the first (a torus).
    pub looped: bool,
    /// Close the first / last ring of a closed tube: shrunken rings of quads and a fan to a centre pushed out by cap_bulge.
    pub caps: [bool; 2],
    /// Which way the caps look (None: away from the neighbouring ring).
    pub cap_axes: [Option<DVec3>; 2],
    pub cap_bulge: [f64; 2],
    pub cap_rings: usize,
    /// Weights 0..1 of the edges that run from ring to ring through point j.
    pub crease_cols: Option<Per<'a>>,
    /// Weights of the edges that run round ring i.
    pub crease_rings: Option<Per<'a>>,
    /// Reverse the faces (None: outward for a closed tube or a torus, as the winding of the points gives for an open strip).
    pub flip: Option<bool>,
    /// u along the ring, v ring to ring.
    pub uv: bool,
    pub mat: u16,
}

impl Default for CageOpts<'_> {
    fn default() -> Self {
        CageOpts {
            closed: true, looped: false, caps: [false; 2], cap_axes: [None; 2], cap_bulge: [0.0; 2], cap_rings: 2,
            crease_cols: None, crease_rings: None, flip: None, uv: false, mat: 0,
        }
    }
}

/// A quad cage from a grid of points: ring i runs through m points and the rings follow one another. Unlike [`loft`] the
/// rings may lie anywhere (a dash along x, a surround along y, a pleated seat).
/// Faces face outward: automatically for a closed tube or a torus, as the winding of the points gives for an open strip
/// (quad normal = along the ring x from ring to ring; flip = true reverses).
pub fn cage(rings: impl Into<Rings>, o: CageOpts) -> Mesh {
    let g = rings.into();
    let (ns, m) = (g.count(), g.m);
    let (across, along) = (if o.closed { m } else { m - 1 }, if o.looped { ns } else { ns - 1 });
    let id = |i: usize, j: usize| ((i % ns) * m + j % m) as u32;
    let mut q = Vec::with_capacity(along * across + 2 * o.cap_rings * m);
    for i in 0..along {
        q.extend((0..across).map(|j| [id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)]));
    }
    let ends = [0, ns - 1].map(|i| mean(g.ring(i)));
    let beside = if ns > 1 { [1, ns - 2].map(|i| mean(g.ring(i))) } else { ends };
    let mut out = Mesh::quads(g.p, q, o.mat);
    let flip = o.flip.unwrap_or_else(|| {
        if o.looped {
            out.volume() < 0.0
        } else if o.closed {
            let mut away = 0.0;
            for (i, faces) in out.q.chunks_exact(across).enumerate() {
                let ctr = mean(&out.v[i * m..(i + 1) * m]);
                away += faces.iter().map(|&f| outwardness(&out.v, f, ctr)).sum::<f64>();
            }
            away < 0.0
        } else {
            false
        }
    });
    if flip {
        out.q.iter_mut().for_each(|f| f.reverse());
    }
    if o.uv {
        let across = || linspace(0.0, 1.0, m);
        out.uv = Some(linspace(0.0, 1.0, ns).flat_map(|v| across().map(move |u| DVec2::new(u, v))).collect());
    }
    for end in 0..2 {
        if o.closed && !o.looped && o.caps[end] {
            let axis = o.cap_axes[end].unwrap_or_else(|| unit_or(ends[end] - beside[end], EPS));
            let ring = id(if end == 0 { 0 } else { ns - 1 }, 0);
            cap(&mut out, ring, m, axis, o.cap_rings, o.cap_bulge[end], o.mat);
            if let Some(uv) = &mut out.uv {
                uv.resize(out.v.len(), DVec2::new(0.5, end as f64));
            }
        }
    }
    let mut pairs = Vec::new();
    if let Some(w) = o.crease_cols {
        w.check(m, "crease_cols");
        for j in (0..m).filter(|&j| w.at(j) > 1e-4) {
            pairs.extend((0..along).map(|i| ([id(i, j), id(i + 1, j)], w.at(j))));
        }
    }
    if let Some(w) = o.crease_rings {
        w.check(ns, "crease_rings");
        for i in (0..ns).filter(|&i| w.at(i) > 1e-4) {
            pairs.extend((0..across).map(|j| ([id(i, j), id(i, j + 1)], w.at(i))));
        }
    }
    out.crease_each(pairs);
    out
}

/// Closed CCW outline of |x / a|^p + |y / b|^p = 1 with a = w / 2, b = h / 2: p = 2 is an ellipse, 3-4 the rounded square of a
/// switch cap or a horn pad, large p a rectangle. 48 points are usual.
pub fn superellipse(w: f64, h: f64, p: f64, n: usize) -> Vec<DVec2> {
    let f = |size: f64, x: f64| 0.5 * size * sign(x) * x.abs().powf(2.0 / p);
    circle(n, 0.0).map(|(c, s)| DVec2::new(f(w, c), f(h, s))).collect()
}

/// Closed CCW outline of a w x h rectangle whose short ends are half circles (n segments per quarter; 8 is usual).
pub fn stadium(w: f64, h: f64, n: usize) -> Vec<DVec2> {
    rrect(w, h, 0.5 * w.min(h), n)
}

/// n points evenly spaced by arc length on the closed polygon p.
pub fn resample_loop<P: Point>(p: &[P], n: usize) -> Vec<P> {
    let ring: Vec<P> = p.iter().chain(p.first()).copied().collect();
    let mut s = Vec::with_capacity(ring.len());
    s.push(0.0);
    for w in ring.windows(2) {
        s.push(s[s.len() - 1] + (w[1] - w[0]).len());
    }
    let step = s[s.len() - 1] / n as f64;
    if step == 0.0 {
        return vec![p[0]; n];
    }
    let mut j = 0;
    (0..n)
        .map(|i| {
            let x = i as f64 * step;
            while j + 2 < s.len() && s[j + 1] <= x {
                j += 1;
            }
            (ring[j + 1] - ring[j]) / (s[j + 1] - s[j]) * (x - s[j]) + ring[j]
        })
        .collect()
}

/// The outline, turned counter-clockwise when it is not.
fn ccw(p: &[DVec2]) -> Cow<'_, [DVec2]> {
    if polygon_area(p) < 0.0 { p.iter().rev().copied().collect() } else { Cow::Borrowed(p) }
}

/// Rings for a closed CCW outline: one ring per (d, h) of `profile`, the outline moved d inward (negative: outward; mitred,
/// so walls stay parallel to the outline) at height h.
pub fn offset_rings(outline: &[DVec2], profile: &[(f64, f64)]) -> Rings {
    let p = ccw(outline);
    let m = mitre_offsets(&p);
    Rings::from_fn(profile.len(), p.len(), |i, j| (p[j] + profile[i].0 * m[j]).extend(profile[i].1))
}

/// Quarter-round of radius r in n steps from vertical to horizontal as (inward d, height drop) pairs, excluding the start: a
/// convex rim rolled over.
fn roll(r: f64, n: usize) -> impl Iterator<Item = (f64, f64)> {
    linspace(0.0, FRAC_PI_2, n + 1).skip(1).map(move |t| (r * (1.0 - t.cos()), r * (1.0 - t.sin())))
}

/// What [`rounded_panel`] takes beside the outline and the thickness.
#[derive(Clone, Copy, Debug)]
pub struct PanelOpts {
    /// Radius of the top edge (keep it below the outline's own corner radii).
    pub r_edge: f64,
    /// Segments of a rolled edge.
    pub n: usize,
    /// How far the face is domed up at the centre.
    pub dome: f64,
    /// Shrunken rings of the two faces.
    pub rings: usize,
    /// Maps the outline's bounding box onto 0..1 (a grain along x: make the outline longer along x).
    pub uv: bool,
    pub mat: u16,
    /// > 0 rolls the back edge over too (a pane seen from both sides).
    pub r_back: f64,
}

impl Default for PanelOpts {
    fn default() -> Self {
        PanelOpts { r_edge: 0.003, n: 3, dome: 0.0, rings: 2, uv: false, mat: 0, r_back: 0.0 }
    }
}

/// A plate with a rolled rim, its back at z = 0 and its face at z = thickness. Closed, outward normals.
pub fn rounded_panel(outline: &[DVec2], thickness: f64, o: PanelOpts) -> Mesh {
    let r = o.r_edge.min(thickness);
    let rb = if o.r_back > 0.0 { o.r_back.min(thickness - r) } else { 0.0 };
    let mut prof: Vec<(f64, f64)> = Vec::with_capacity(2 * o.n + 2);
    if rb > 0.0 {
        // the back edge: a quarter round from the base (inset rb) up to the wall
        prof.extend(linspace(0.0, FRAC_PI_2, o.n + 1).take(o.n).map(|t| (rb * (1.0 - t.sin()), rb * (1.0 - t.cos()))));
    }
    prof.extend([(0.0, rb), (0.0, thickness - r)]);
    prof.extend(roll(r, o.n).map(|(d, dh)| (d, thickness - dh)));
    let mut before: Option<(f64, f64)> = None; // every point is measured against the one given before it, kept or not
    prof.retain(|&q| {
        let keep = before.is_none_or(|b| (q.0 - b.0).abs() + (q.1 - b.1).abs() > 1e-9);
        before = Some(q);
        keep
    });
    let mut m = cage(offset_rings(outline, &prof), CageOpts {
        caps: [true; 2], cap_axes: [Some(DVec3::NEG_Z), Some(DVec3::Z)], cap_bulge: [0.0, o.dome], cap_rings: o.rings,
        mat: o.mat, ..Default::default()
    });
    if o.uv {
        let (lo, hi) = bounds(outline);
        m.uv = Some(m.v.iter().map(|p| (p.truncate() - lo) / (hi - lo).max(DVec2::splat(EPS))).collect());
    }
    m
}

fn bounds(p: &[DVec2]) -> (DVec2, DVec2) {
    p.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &q| (lo.min(q), hi.max(q)))
}

/// What [`rounded_frame`] takes beside the outlines and the height.
#[derive(Clone, Copy, Debug)]
pub struct FrameOpts {
    /// Radius of the outer and the inner top edge.
    pub r_out: f64,
    pub r_in: f64,
    pub n: usize,
    /// None: a through opening; d: the opening is a pocket whose floor lies d below the top face (a closed lid on the back).
    pub floor: Option<f64>,
    pub mat: u16,
    /// Leans the outer wall in by that much at the top (a moulded bezel is never a straight wall).
    pub draft: f64,
}

impl Default for FrameOpts {
    fn default() -> Self {
        FrameOpts { r_out: 0.003, r_in: 0.002, n: 3, floor: None, mat: 0, draft: 0.0 }
    }
}

/// A frame (bezel, grille surround, vent): the closed 2D outlines `outer` and `inner` (inside it) pulled up to `height` from
/// z = 0 with both top edges rolled over. Closed, outward normals. The outlines are resampled to the same point count when
/// they differ.
pub fn rounded_frame(outer: &[DVec2], inner: &[DVec2], height: f64, o: FrameOpts) -> Mesh {
    let (mut a, mut b) = (ccw(outer), ccw(inner));
    if a.len() != b.len() {
        let m = a.len().max(b.len());
        (a, b) = (resample_loop(&a, m).into(), resample_loop(&b, m).into());
    }
    let (ro, ri) = (o.r_out.min(height), o.r_in.min(height));
    let mut wall = vec![(0.0, 0.0), (o.draft, height - ro)];
    wall.extend(roll(ro, o.n).map(|(d, dh)| (o.draft + d, height - dh)));
    let mut hole: Vec<(f64, f64)> = linspace(0.0, FRAC_PI_2, o.n + 1)
        .map(|t| (-ri + ri * t.sin(), height - ri + ri * t.cos()))
        .collect();
    hole.push((0.0, o.floor.map_or(0.0, |d| (height - d).max(0.0))));
    let mut rings = offset_rings(&a, &wall);
    rings.p.extend(offset_rings(&b, &hole).p);
    let base = CageOpts { mat: o.mat, ..Default::default() };
    cage(rings, match o.floor {
        None => CageOpts { looped: true, ..base },
        Some(_) => CageOpts { caps: [true; 2], cap_axes: [Some(DVec3::NEG_Z), Some(DVec3::Z)], ..base },
    })
}

/// `x` rounded to `decimals` as numpy does it.
pub fn round(x: f64, decimals: i32) -> f64 {
    round_to(x, 10f64.powi(decimals))
}
