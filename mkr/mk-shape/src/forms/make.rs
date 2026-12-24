//! The forms themselves.

use super::{Anchor, Form, Spots, upright};
use anyhow::{Result, bail, ensure};
use glam::{DVec2, DVec3};
use mk_geo::geo::{Cap, Faces, SweepOpts, arclength, ccw, cuboid, rmf_frames};
use mk_geo::{
    BoxOpts, CageOpts, LatheOpts, LoftOpts, PanelOpts, Per, Poly, Rings, Scale, Station, cage, fillet, lathe as turn, polygon_area,
    rounded_box, rounded_panel, stadium,
};
use std::f64::consts::{PI, TAU};

/// How finely round things are made: the most a chord may leave the arc, and the bounds on its pieces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fine {
    /// Metres.
    pub off: f64,
    pub least: usize,
    pub most: usize,
}

impl Default for Fine {
    fn default() -> Self {
        Fine { off: 0.0001, least: 16, most: 96 }
    }
}

impl Fine {
    /// Pieces of a full circle of radius r (a multiple of 4).
    pub fn round(&self, r: f64) -> usize {
        let a = (1.0 - self.off / r.max(self.off * 2.0)).acos();
        ((PI / a).ceil() as usize).clamp(self.least, self.most).next_multiple_of(4)
    }
}

fn need(x: f64, what: &str) -> Result<()> {
    ensure!(x.is_finite() && x > 0.0, "{what} must be more than 0, not {x}");
    Ok(())
}

/// The bottom and the top on the upright axis through (x, y), as wide as given.
fn upright_spots(low: DVec3, high: DVec3, r_low: f64, r_high: f64) -> Spots {
    let end = |at, out, size| Anchor { size, ..Anchor::new(at, out) };
    Spots {
        ends: vec![end(low, DVec3::NEG_Z, r_low), end(high, DVec3::Z, r_high)],
        middle: Some(Anchor::new((low + high) / 2.0, DVec3::X)),
        out: None,
    }
}

/// Where a form of that height has its middle: `at`, or standing on the ground.
fn seat(at: Option<DVec3>, height: f64) -> DVec3 {
    at.unwrap_or(DVec3::new(0.0, 0.0, height / 2.0))
}

/// A box of that size, its edges rounded by `round`. at: its middle (None: standing on z = 0).
pub fn block(size: DVec3, round: f64, at: Option<DVec3>) -> Result<Form> {
    for (k, name) in ["x", "y", "z"].iter().enumerate() {
        need(size[k], &format!("the size of a box in {name}"))?;
    }
    let most = size.min_element() / 2.0;
    ensure!(round >= 0.0 && round <= most, "round {round} is more than half the box's thinnest side: at most {most}");
    let at = seat(at, size.z);
    let mesh = if round > 0.0 {
        let k = (Fine::default().round(round) / 8).clamp(1, 4);
        Poly::from_mesh(&rounded_box(size, BoxOpts { center: at, r: round, k, ..Default::default() }))
    } else {
        let g = cuboid(size, at, [1; 3], true)?;
        let mut p = Poly::new(g.verts, g.faces);
        p.uv = g.uv;
        p
    };
    let half = DVec3::Z * size.z / 2.0;
    let r = size.x.min(size.y) / 2.0;
    Ok(Form::new(mesh).with_spots(upright_spots(at - half, at + half, r, r)))
}

/// A cylinder, or a cone frustum when the top's radius is another; its rims rounded by `round`. at: its middle.
pub fn cylinder(radius: f64, height: f64, top: Option<f64>, round: f64, at: Option<DVec3>, fine: Fine) -> Result<Form> {
    need(radius, "the radius of a cylinder")?;
    need(height, "the height of a cylinder")?;
    let r2 = top.unwrap_or(radius);
    ensure!(r2 >= 0.0, "the top radius must not be negative: {r2}");
    let most = (height / 2.0).min(radius);
    ensure!(round >= 0.0 && round <= most, "round {round} is more than the cylinder can take: at most {most}");
    let (at, h) = (seat(at, height), height / 2.0);
    let mut p = vec![DVec2::new(0.0, -h), DVec2::new(radius, -h), DVec2::new(r2, h)];
    if r2 > 0.0 {
        p.push(DVec2::new(0.0, h));
    }
    let spots = upright_spots(at - DVec3::Z * h, at + DVec3::Z * h, radius, r2);
    Ok(Form::new(spin(&p, round, fine.round(radius.max(r2)), at)).with_spots(spots))
}

/// A profile of (r, z) turned round the z axis, its corners off the axis rounded.
fn spin(p: &[DVec2], round: f64, seg: usize, at: DVec3) -> Poly {
    let p = if round > 0.0 { fillet(p, round, (seg / 8).clamp(2, 8), false) } else { p.to_vec() };
    let m = turn(&p, LatheOpts { seg, ..Default::default() }).moved(at);
    let m = if m.volume() < 0.0 { m.flip() } else { m };
    Poly::from_mesh(&m)
}

/// A ball, or an egg with three radii. at: its middle.
pub fn ball(radius: DVec3, at: Option<DVec3>, fine: Fine) -> Result<Form> {
    need(radius.min_element(), "the radius of a ball")?;
    let at = at.unwrap_or(DVec3::Z * radius.z);
    let seg = fine.round(radius.max_element());
    let half: Vec<DVec2> = (0..=seg / 2)
        .map(|i| {
            let a = PI * i as f64 / (seg / 2) as f64;
            DVec2::new(if i == 0 || i == seg / 2 { 0.0 } else { a.sin() }, -a.cos())
        })
        .collect();
    let mesh = spin(&half, 0.0, seg, DVec3::ZERO).transform(glam::DMat3::from_diagonal(radius), at);
    let up = DVec3::Z * radius.z;
    Ok(Form::new(mesh).with_spots(upright_spots(at - up, at + up, 0.0, 0.0)))
}

/// What a lathe takes beside its profile.
#[derive(Clone, Copy, Debug)]
pub struct Turned {
    /// > 0: a vessel: the profile is its outside, from the bottom's middle to the rim, and it is that thick.
    pub wall: f64,
    /// Radius of its corners.
    pub round: f64,
    pub fine: Fine,
}

impl Default for Turned {
    fn default() -> Self {
        Turned { wall: 0.0, round: 0.0, fine: Fine::default() }
    }
}

/// A profile of (radius, height) points turned round the z axis, from the bottom up. A profile whose ends lie off the axis is
/// closed with flat discs, so the form is a solid; with `wall` it is a vessel open at the top.
pub fn lathe(profile: &[DVec2], o: Turned) -> Result<Form> {
    ensure!(profile.len() >= 2, "a lathe needs at least two points");
    if let Some(p) = profile.iter().find(|p| p.x < 0.0) {
        bail!("a lathe's radius must not be negative: ({}, {})", p.x, p.y);
    }
    let wide = profile.iter().map(|p| p.x).fold(0.0, f64::max);
    need(wide, "the widest radius of a lathe")?;
    let mut p = profile.to_vec();
    if p[0].x > 0.0 {
        p.insert(0, DVec2::new(0.0, p[0].y));
    }
    let (low, rim) = (p[0], p[p.len() - 1]);
    if o.wall > 0.0 {
        ensure!(rim.x > o.wall, "the wall ({}) is thicker than the rim is wide ({})", o.wall, rim.x);
        // the inside: the same line moved left of the way by the wall
        let normal = |i: usize| {
            let e = (p[i + 1] - p[i]).normalize_or_zero();
            DVec2::new(-e.y, e.x)
        };
        let n = p.len();
        let inner: Vec<DVec2> = (0..n)
            .map(|i| {
                let (a, b) = (normal(i.saturating_sub(1)), normal(i.min(n - 2)));
                let q = p[i] + (a + b) / (1.0 + a.dot(b)).max(0.2) * o.wall;
                DVec2::new(if i == 0 { 0.0 } else { q.x.max(0.0) }, q.y)
            })
            .collect();
        for w in inner.windows(2).zip(p.windows(2)) {
            let ((a, b), (c, d)) = ((w.0[0], w.0[1]), (w.1[0], w.1[1]));
            if (b - a).dot(d - c) < 0.0 {
                bail!("the wall ({}) is thicker than the profile bends at ({:.4}, {:.4})", o.wall, d.x, d.y);
            }
        }
        p.extend(inner.into_iter().rev());
    } else if rim.x > 0.0 {
        p.push(DVec2::new(0.0, rim.y));
    }
    let spots = upright_spots(DVec3::Z * low.y, DVec3::Z * rim.y, profile[0].x, rim.x);
    Ok(Form::new(spin(&p, o.round, o.fine.round(wide), DVec3::ZERO)).with_spots(spots))
}

/// What a sweep takes beside its path and its section.
#[derive(Clone, Copy, Debug)]
pub struct Swept<'a> {
    /// How the section grows: one factor, one for each point of the path, or two.
    pub scale: Scale<'a>,
    /// Degrees the section turns about the path: one value, or one for each point.
    pub twist: Per<'a>,
    /// What the section's second axis looks to at the start (None: up).
    pub up: Option<DVec3>,
    /// The path is a ring.
    pub closed: bool,
    pub caps: [bool; 2],
}

impl Default for Swept<'_> {
    fn default() -> Self {
        Swept { scale: Scale::One(1.0), twist: Per::One(0.0), up: None, closed: false, caps: [true; 2] }
    }
}

/// A closed section of (across, up) points moved along a path.
pub fn sweep(path: &[DVec3], section: &[DVec2], o: Swept) -> Result<Form> {
    ensure!(path.len() >= 2, "a path needs at least two points");
    ensure!(section.len() >= 3, "a section needs at least three points");
    ensure!(polygon_area(section).abs() > 0.0, "the section has no area");
    let twist: Vec<f64> = (0..path.len()).map(|i| o.twist.at(i).to_radians()).collect();
    // the section's first axis lies across the path, its second up: the frames' normal is the across one
    let up = o.up.unwrap_or(DVec3::Z);
    let t = (path[1] - path[0]).normalize_or_zero();
    let across = up.cross(t).try_normalize().unwrap_or_else(|| upright(t).cross(t));
    let cap = |c: bool| (c && !o.closed).then_some(Cap::Ngon);
    let g = mk_geo::geo::sweep(&ccw(section.to_vec()), path, SweepOpts {
        scale: o.scale, twist: Per::Each(&twist), up: Some(across), closed_path: o.closed, cap_start: cap(o.caps[0]),
        cap_end: cap(o.caps[1]), ..Default::default()
    })?;
    let mut mesh = Poly::new(g.verts, g.faces).shaded(true);
    mesh.uv = g.uv;
    if (o.closed || o.caps == [true; 2]) && mesh.volume() < 0.0 {
        mesh.reverse_faces();
    }
    let size = section.iter().map(|p| p.length()).fold(0.0, f64::max);
    let at = |i: usize| match o.scale {
        Scale::One(s) => s,
        Scale::Each(s) => s[i],
        Scale::Both(s) => s[i].max_element(),
    };
    Ok(Form::new(mesh).with_spots(path_spots(path, o.closed, up, size * at(0), size * at(path.len() - 1))?))
}

/// The ends and the middle of a path, and which way it bows.
fn path_spots(path: &[DVec3], closed: bool, up: DVec3, first: f64, last: f64) -> Result<Spots> {
    let f = rmf_frames(path, Some(up), closed)?;
    let (n, s) = (path.len(), arclength(path));
    let half = s[n - 1] / 2.0;
    let i = s.partition_point(|x| *x <= half).clamp(1, n - 1);
    let part = (half - s[i - 1]) / (s[i] - s[i - 1]).max(1e-300);
    let middle = path[i - 1].lerp(path[i], part);
    let chord = (path[0] + path[n - 1]) / 2.0;
    let bow = middle - chord;
    let out = (!closed && bow.length() > 1e-3 * s[n - 1]).then(|| bow.normalize());
    let end = |at, out, size| Anchor { size, ..Anchor::new(at, out) };
    Ok(Spots {
        ends: if closed { Vec::new() } else { vec![end(path[0], -f[0].t, first), end(path[n - 1], f[n - 1].t, last)] },
        middle: Some(Anchor::new(middle, out.unwrap_or(f[i - 1].n))),
        out,
    })
}

/// A round bar along a path: one radius, or one for each of its points.
pub fn tube(path: &[DVec3], radius: Per, closed: bool, fine: Fine) -> Result<Form> {
    let widest = (0..path.len()).map(|i| radius.at(i)).fold(0.0, f64::max);
    need(widest, "the radius of a tube")?;
    let section = circle(1.0, (fine.round(widest) / 2).max(8));
    let scale = match radius {
        Per::One(r) => Scale::One(r),
        Per::Each(r) => Scale::Each(r),
    };
    sweep(path, &section, Swept { scale, closed, ..Default::default() })
}

/// A body through sections along y, rounded off: a cage of the sections' control points, subdivided `levels` times (0: the cage
/// itself).
pub fn loft(stations: &[Station], o: LoftOpts, levels: usize) -> Result<Form> {
    let l = mk_geo::loft(stations, o)?;
    let m = mk_geo::subdiv::subsurf(&l.mesh, levels)?;
    Ok(Form::new(Poly::from_mesh(&m)))
}

/// A cage of rings of points (each closed), capped, subdivided `levels` times.
pub fn skin(rings: Rings, caps: [bool; 2], levels: usize) -> Result<Form> {
    ensure!(rings.count() >= 2 && rings.m >= 3, "a skin needs two rings of three points at least");
    let m = cage(rings, CageOpts { caps, ..Default::default() });
    Ok(Form::new(Poly::from_mesh(&mk_geo::subdiv::subsurf(&m, levels)?)))
}

/// A plate of that outline (x, y), lying on z = 0, its face `dome` higher in the middle; its upper rim rounded by `round`, the
/// lower by `back`.
pub fn panel(outline: &[DVec2], thick: f64, round: f64, back: f64, dome: f64) -> Result<Form> {
    ensure!(outline.len() >= 3, "an outline needs at least three points");
    need(thick, "the thickness of a panel")?;
    ensure!(round >= 0.0 && back >= 0.0 && round + back <= thick, "the two rims ({round} and {back}) are more than the panel is thick ({thick})");
    let n = Fine::default().round(round.max(back).max(1e-4)) / 4;
    let m = rounded_panel(outline, thick, PanelOpts {
        r_edge: round.max(1e-6), n: n.clamp(1, 6), dome, uv: true, r_back: back, ..Default::default()
    });
    let c = outline.iter().sum::<DVec2>() / outline.len() as f64;
    let r = outline.iter().map(|p| p.distance(c)).fold(f64::INFINITY, f64::min);
    let at = c.extend(0.0);
    Ok(Form::new(Poly::from_mesh(&m)).with_spots(upright_spots(at, at + DVec3::Z * (thick + dome), r, r)))
}

/// Outlines pulled up to `height` from z = 0: the first is the outside, the others are holes in it (letters, gaskets).
pub fn extrude(outlines: &[Vec<DVec2>], height: f64) -> Result<Form> {
    need(height, "the height of an extrusion")?;
    let Some(outer) = outlines.first() else { bail!("an extrusion needs an outline") };
    let prism = |o: &[DVec2], z0: f64, z1: f64| -> Result<Poly> {
        ensure!(o.len() >= 3, "an outline needs at least three points");
        let (o, n) = (ccw(o.to_vec()), o.len() as u32);
        let v = o.iter().map(|p| p.extend(z0)).chain(o.iter().map(|p| p.extend(z1))).collect();
        let mut f = Faces::default();
        f.push((0..n).rev());
        f.push(n..2 * n);
        (0..n).for_each(|i| f.push([i, (i + 1) % n, n + (i + 1) % n, n + i]));
        Ok(Poly::new(v, f))
    };
    let mut body = prism(outer, 0.0, height)?;
    for h in &outlines[1..] {
        body = mk_geo::boolean::combine(&body, &prism(h, -height, 2.0 * height)?, mk_geo::boolean::Op::Cut, None)?;
    }
    Ok(Form::new(body))
}

/// A sheet over a grid of points (rows of equal length), `thick` deep behind it (0: a surface without a back).
pub fn sheet(points: &Rings, thick: f64) -> Result<Form> {
    let (rows, cols) = (points.count(), points.m);
    ensure!(rows >= 2 && cols >= 2, "a sheet needs two rows of two points at least");
    let m = cage(points.clone(), CageOpts { closed: false, uv: true, ..Default::default() });
    let mut p = Poly::from_mesh(&m);
    if thick > 0.0 {
        let n = m.vertex_normals();
        let count = m.v.len() as u32;
        let uv = m.uv.clone().unwrap_or_default();
        p.v.extend(m.v.iter().zip(&n).map(|(&v, &n)| v - n * thick));
        let map = p.uv.get_or_insert_default();
        for f in &m.q {
            p.faces.push(f.iter().rev().map(|i| i + count));
            map.extend(f.iter().rev().map(|&i| uv[i as usize]));
        }
        // the rim, once round
        let id = |r: usize, c: usize| (r * cols + c) as u32;
        let rim: Vec<u32> = (0..cols - 1)
            .map(|c| id(0, c))
            .chain((0..rows - 1).map(|r| id(r, cols - 1)))
            .chain((1..cols).rev().map(|c| id(rows - 1, c)))
            .chain((1..rows).rev().map(|r| id(r, 0)))
            .collect();
        for k in 0..rim.len() {
            let (a, b) = (rim[k], rim[(k + 1) % rim.len()]);
            p.faces.push([b, a, a + count, b + count]);
            map.extend([b, a, a, b].map(|i| uv[i as usize]));
        }
        p.mat.resize(p.faces.len(), 0);
        p.smooth.resize(p.faces.len(), true);
    }
    Ok(Form::new(p))
}

/// Anything: vertices and faces of any size, counter-clockwise seen from outside.
pub fn mesh(v: Vec<DVec3>, faces: Faces, uv: Option<Vec<DVec2>>) -> Result<Form> {
    for (i, f) in faces.iter().enumerate() {
        ensure!(f.len() >= 3, "face {i} has {} corners, it needs 3", f.len());
        if let Some(k) = f.iter().find(|&&k| k as usize >= v.len()) {
            bail!("face {i} uses vertex {k}, there are {}", v.len());
        }
    }
    let n = faces.flat.len();
    ensure!(uv.as_ref().is_none_or(|uv| uv.len() == n), "uv has {} rows, the faces have {n} corners", uv.map_or(0, |u| u.len()));
    let mut p = Poly::new(v, faces).shaded(true);
    p.uv = uv;
    Ok(Form::new(p))
}

/// What a formula is below 0 inside the box lo..hi: a function of a point, less than 0 inside, more outside. cell: how fine
/// (None: a ninetieth of the box). What runs out of the box is closed along its sides.
pub fn field(f: &(dyn Fn(DVec3) -> f64 + Sync), lo: DVec3, hi: DVec3, cell: Option<f64>) -> Result<Form> {
    let cell = cell.unwrap_or((hi - lo).max_element() / 90.0);
    let p = mk_geo::field::contour(f, lo, hi, cell, None)?;
    ensure!(!p.faces.is_empty(), "field: the function is nowhere below 0 in the box {lo} to {hi}: nothing is inside");
    Ok(Form::new(p))
}

// ---- sections and paths
/// A circle of n points, counter-clockwise.
pub fn circle(r: f64, n: usize) -> Vec<DVec2> {
    (0..n).map(|i| DVec2::from_angle(TAU * i as f64 / n as f64) * r).collect()
}

/// A flat bar's section with round ends: w wide, h high.
pub fn oval(w: f64, h: f64) -> Vec<DVec2> {
    stadium(w, h, (Fine::default().round(w.min(h) / 2.0) / 4).max(2))
}

/// An arc from a to b that bows out by `bulge` towards `to` (None: +x, or +y for one along x), n points.
pub fn arc(a: DVec3, b: DVec3, bulge: f64, to: Option<DVec3>, n: usize) -> Result<Vec<DVec3>> {
    let (mid, half) = ((a + b) / 2.0, (b - a).length() / 2.0);
    ensure!(half > 0.0, "an arc needs two different ends");
    let along = (b - a) / (2.0 * half);
    let square = |d: DVec3| d - along * d.dot(along);
    let to = to.map(square).or_else(|| [DVec3::X, DVec3::Y].map(square).into_iter().find(|d| d.length() > 0.5));
    let Some(out) = to.and_then(DVec3::try_normalize) else { bail!("the arc cannot bow along its own ends") };
    let n = n.max(3);
    if bulge.abs() < 1e-9 * half {
        return Ok((0..n).map(|i| a.lerp(b, i as f64 / (n - 1) as f64)).collect());
    }
    // a bow higher than half its ends' distance is stretched, not bent back under them
    let (high, stretch) = if bulge.abs() <= half { (bulge.abs(), 1.0) } else { (half, bulge.abs() / half) };
    let r = (half * half + high * high) / (2.0 * high);
    let open = (half / r).clamp(-1.0, 1.0).asin();
    Ok((0..n)
        .map(|i| {
            let t = open * (2.0 * i as f64 / (n - 1) as f64 - 1.0);
            mid + along * (r * t.sin()) + out * ((r * t.cos() - (r - high)) * stretch * bulge.signum())
        })
        .collect())
}
