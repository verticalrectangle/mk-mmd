//! Forms: what a shape file's names stand for. A [`Form`] is a named tree of solids and surfaces, each with the place it stands in,
//! its anchors and its materials.
//!
//! - `make`: the forms (box, cylinder, ball, lathe, sweep, loft, panel, sheet, tube, extrude, mesh).
//! - `ops`: what is made of forms (union, cut, intersect, round, subdivide, mirror, array, scatter, bend, twist, warp ...).
//! - `relate`: what puts them in their places (attach, rest, align, between, inside, touch, along) and measures them (gap).
//! - `join`: the fillet where one form meets another.
//!
//! Metres, Z up. Forms are values: an operation gives a new one, meshes are shared until they change. A form that is made without
//! a place is centred in x and y and stands on z = 0. An error says what does not hold and by how much.

mod join;
mod make;
mod ops;
mod relate;

pub use join::{Seam, collar, seams};
pub use make::*;
pub use ops::*;
pub use relate::*;

use anyhow::{Result, bail};
use glam::{DMat3, DQuat, DVec3};
use mk_geo::{Poly, Solid};
use std::sync::{Arc, OnceLock};

/// Where a form stands in its parent: turned, then moved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub turn: DQuat,
    pub at: DVec3,
}

impl Default for Place {
    fn default() -> Self {
        Place { turn: DQuat::IDENTITY, at: DVec3::ZERO }
    }
}

impl Place {
    pub fn at(at: DVec3) -> Place {
        Place { at, ..Default::default() }
    }

    pub fn point(&self, p: DVec3) -> DVec3 {
        self.turn * p + self.at
    }

    pub fn dir(&self, d: DVec3) -> DVec3 {
        self.turn * d
    }

    /// This place inside `outer`.
    pub fn within(&self, outer: &Place) -> Place {
        Place { turn: (outer.turn * self.turn).normalize(), at: outer.point(self.at) }
    }

    pub fn inverse(&self) -> Place {
        let turn = self.turn.inverse();
        Place { turn, at: -(turn * self.at) }
    }
}

/// A spot of a form that something else can be put to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub at: DVec3,
    /// Away from the form.
    pub out: DVec3,
    /// Square to `out`: what counts as upright there.
    pub up: DVec3,
    /// Half the width of what ends here (0: a point of a surface).
    pub size: f64,
}

impl Anchor {
    pub fn new(at: DVec3, out: DVec3) -> Anchor {
        let out = out.normalize_or(DVec3::Z);
        Anchor { at, out, up: upright(out), size: 0.0 }
    }

    fn placed(&self, p: &Place) -> Anchor {
        Anchor { at: p.point(self.at), out: p.dir(self.out), up: p.dir(self.up), size: self.size }
    }

    /// Its axes: right, up, out.
    fn frame(&self) -> DMat3 {
        DMat3::from_cols(self.up.cross(self.out), self.up, self.out)
    }
}

/// The direction square to `out` nearest to world up (to +y when `out` points up or down).
fn upright(out: DVec3) -> DVec3 {
    let along = |e: DVec3| e - out * e.dot(out);
    let z = along(DVec3::Z);
    if z.length() > 1e-3 { z.normalize() } else { along(DVec3::Y).normalize() }
}

/// The anchors a form was made with, in its own frame.
#[derive(Clone, Debug, Default)]
pub struct Spots {
    /// Where it ends: of a sweep its two ends, of a lathe the bottom and the top.
    pub ends: Vec<Anchor>,
    pub middle: Option<Anchor>,
    /// The way it bows out (a handle's away from its ends).
    pub out: Option<DVec3>,
}

/// What was made to hold between two forms, for the report.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// The name of the other form.
    pub to: String,
    /// Where they meet, in this form's own frame.
    pub at: Vec<DVec3>,
    pub sink: f64,
    pub blend: f64,
}

/// A form with everything that belongs to it.
#[derive(Clone, Default)]
pub struct Form {
    /// The name it was given in the file ("" until then).
    pub name: String,
    /// From its own frame to its parent's.
    pub place: Place,
    /// Its own faces, in its own frame; none for a group. The material of a face is a number of the file's own list.
    pub mesh: Arc<Poly>,
    /// What belongs to it, in its frame.
    pub parts: Vec<Form>,
    pub spots: Spots,
    pub joints: Vec<Joint>,
    /// All of it in one, worked out when first asked for, once for all copies: who changes a mesh or the parts gives the
    /// form a new one.
    whole: Arc<OnceLock<Arc<Whole>>>,
}

/// A form and its parts as one mesh, in the form's own frame.
pub struct Whole {
    pub poly: Poly,
    pub solid: Solid,
    /// Which form each face belongs to: a path of part numbers (empty: the form itself), by the face it begins at.
    pub of: Vec<(usize, Vec<usize>)>,
}

impl std::fmt::Debug for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Form({:?}, {} faces, {} parts, at {})", self.name, self.mesh.faces.len(), self.parts.len(), self.place.at)
    }
}

impl Form {
    pub fn new(mesh: Poly) -> Form {
        Form { mesh: Arc::new(mesh), ..Default::default() }
    }

    fn with_spots(mut self, spots: Spots) -> Form {
        self.spots = spots;
        self
    }

    /// Several forms as one; each keeps its name.
    pub fn group(parts: Vec<Form>) -> Form {
        Form { parts, ..Default::default() }
    }

    pub fn named(mut self, name: impl Into<String>) -> Form {
        self.name = name.into();
        self
    }

    /// The part of that name, at any depth ("body" or "door/handle"), where it stands in this form's parent.
    pub fn part(&self, name: &str) -> Option<Form> {
        let (first, rest) = name.split_once('/').map_or((name, None), |(a, b)| (a, Some(b)));
        let find = |f: &Form| -> Option<Form> {
            f.parts.iter().find(|p| p.name == first).cloned().or_else(|| f.parts.iter().find_map(|p| p.part(first)))
        };
        let mut found = find(self)?;
        if let Some(rest) = rest {
            found = found.part(rest)?;
        }
        found.place = found.place.within(&self.place);
        Some(found)
    }

    // ---- places
    pub fn moved(mut self, by: DVec3) -> Form {
        self.place.at += by;
        self
    }

    /// Turned about a point of its parent.
    pub fn turned(mut self, turn: DQuat, about: DVec3) -> Form {
        self.place = Place { turn: (turn * self.place.turn).normalize(), at: turn * (self.place.at - about) + about };
        self
    }

    /// Turned about x, then y, then z (degrees), about a point of its parent.
    pub fn rotated(self, x: f64, y: f64, z: f64, about: DVec3) -> Form {
        self.turned(DQuat::from_mat3(&mk_geo::rot_matrix(x, y, z)), about)
    }

    // ---- its shape
    /// All of it as one mesh in its own frame.
    pub fn whole(&self) -> &Whole {
        self.whole.get_or_init(|| {
            let (mut poly, mut of) = (Poly::default(), Vec::new());
            self.collect(&Place::default(), &mut Vec::new(), true, &mut poly, &mut of);
            let solid = Solid::from_poly(&poly);
            Arc::new(Whole { poly, solid, of })
        })
    }

    fn collect(&self, place: &Place, path: &mut Vec<usize>, top: bool, out: &mut Poly, of: &mut Vec<(usize, Vec<usize>)>) {
        let here = if top { *place } else { self.place.within(place) };
        if !self.mesh.faces.is_empty() {
            of.push((out.faces.len(), path.clone()));
            let start = out.v.len();
            out.append(&self.mesh);
            out.v[start..].iter_mut().for_each(|p| *p = here.point(*p));
        }
        for (i, p) in self.parts.iter().enumerate() {
            path.push(i);
            p.collect(&here, path, false, out, of);
            path.pop();
        }
    }

    /// All of it as one mesh where it stands in its parent.
    pub fn poly(&self) -> Poly {
        let mut p = self.whole().poly.clone();
        p.v.iter_mut().for_each(|v| *v = self.place.point(*v));
        p
    }

    pub fn is_empty(&self) -> bool {
        self.mesh.faces.is_empty() && self.parts.iter().all(Form::is_empty)
    }

    /// The name it is called by in a message.
    pub fn label(&self) -> &str {
        if self.name.is_empty() { "the form" } else { &self.name }
    }

    /// Lowest and highest corner where it stands.
    pub fn bounds(&self) -> Result<(DVec3, DVec3)> {
        let w = &self.whole().poly;
        if w.faces.is_empty() {
            bail!("{} is empty", self.label());
        }
        Ok(w.faces.flat.iter().map(|&i| self.place.point(w.v[i as usize])).fold(
            (DVec3::INFINITY, DVec3::NEG_INFINITY),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        ))
    }

    pub fn size(&self) -> Result<DVec3> {
        self.bounds().map(|(lo, hi)| hi - lo)
    }

    /// Middle of its box.
    pub fn centre(&self) -> Result<DVec3> {
        self.bounds().map(|(lo, hi)| (lo + hi) / 2.0)
    }

    /// Signed distance of a point to its surface: positive outside.
    pub fn distance(&self, p: DVec3) -> f64 {
        self.whole().solid.distance(self.place.inverse().point(p))
    }

    // ---- anchors, where it stands
    /// Its two ends: of a sweep the path's, of a lathe or a cylinder the bottom and the top; of anything else the lowest and the
    /// highest place.
    pub fn ends(&self) -> Result<Vec<Anchor>> {
        if !self.spots.ends.is_empty() {
            return Ok(self.spots.ends.iter().map(|a| a.placed(&self.place)).collect());
        }
        if let [one] = &self.parts[..]
            && self.mesh.faces.is_empty()
        {
            return Ok(one.ends()?.iter().map(|a| a.placed(&self.place)).collect());
        }
        Ok(vec![self.face(DVec3::NEG_Z)?, self.face(DVec3::Z)?])
    }

    pub fn middle(&self) -> Result<Anchor> {
        match self.spots.middle {
            Some(a) => Ok(a.placed(&self.place)),
            None => Ok(Anchor::new(self.centre()?, self.out()?)),
        }
    }

    /// The way it bows out (+x when it does not).
    pub fn out(&self) -> Result<DVec3> {
        Ok(self.place.dir(self.spots.out.unwrap_or(DVec3::X)))
    }

    /// The middle of what it has farthest in a direction: its top (0, 0, 1), its left side (-1, 0, 0) ...
    pub fn face(&self, dir: DVec3) -> Result<Anchor> {
        let w = &self.whole().poly;
        let d = self.place.inverse().dir(dir.normalize_or(DVec3::Z));
        let far = w.faces.flat.iter().map(|&i| w.v[i as usize].dot(d)).fold(f64::NEG_INFINITY, f64::max);
        if !far.is_finite() {
            bail!("{} is empty", self.label());
        }
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for p in w.faces.flat.iter().map(|&i| w.v[i as usize]).filter(|p| far - p.dot(d) < 1e-5) {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        let mut a = Anchor::new(self.place.point((lo + hi) / 2.0), dir);
        a.size = (hi - lo).length() / 2.0;
        Ok(a)
    }

    pub fn top(&self) -> Result<Anchor> {
        self.face(DVec3::Z)
    }

    pub fn bottom(&self) -> Result<Anchor> {
        self.face(DVec3::NEG_Z)
    }

    /// The outermost spot of its surface at `angle` degrees round its own upright axis (0: +x, 90: +y), at `height` metres above
    /// its lowest place (None: half way up).
    pub fn side(&self, angle: f64, height: Option<f64>) -> Result<Anchor> {
        let w = self.whole();
        let Some((lo, hi)) = w.poly.bounds() else { bail!("{} is empty", self.label()) };
        let tall = hi.z - lo.z;
        let h = height.unwrap_or(tall / 2.0);
        if !(0.0..=tall).contains(&h) {
            bail!("{}.side: the height {h} lies outside it: it is {tall:.4} m tall", self.label());
        }
        let (s, c) = angle.to_radians().sin_cos();
        let (d, mid) = (DVec3::new(c, s, 0.0), (lo + hi) / 2.0);
        let reach = (hi - lo).length() + 1.0;
        let axis = DVec3::new(mid.x, mid.y, lo.z + h);
        let Some(hit) = w.solid.probe.ray(axis + d * reach, -d) else {
            bail!("{}.side: nothing of it at {angle} degrees, {h:.4} m up", self.label());
        };
        let n = w.solid.nearest(hit.point).map_or(hit.normal, |n| n.normal);
        let mut a = Anchor::new(hit.point, if n.dot(d) > 0.0 { n } else { hit.normal });
        a.up = upright(a.out);
        Ok(a.placed(&self.place))
    }

    /// The spot of its surface nearest to a point.
    pub fn nearest(&self, p: DVec3) -> Result<Anchor> {
        match self.whole().solid.nearest(self.place.inverse().point(p)) {
            Some(n) => Ok(Anchor::new(n.point, n.normal).placed(&self.place)),
            None => bail!("{} is empty", self.label()),
        }
    }

    // ---- materials
    /// All its faces in material `mat` of the file's list.
    pub fn painted(mut self, mat: u16) -> Form {
        if !self.mesh.faces.is_empty() {
            Arc::make_mut(&mut self.mesh).mat.fill(mat);
        }
        self.parts = self.parts.into_iter().map(|p| p.painted(mat)).collect();
        self.whole = Arc::default();
        self
    }

    /// The faces for which `pick(centre, normal)` holds (where the form stands) in material `mat`.
    pub fn painted_where(mut self, mat: u16, pick: &mut dyn FnMut(DVec3, DVec3) -> bool) -> Form {
        self.paint_in(&Place::default(), mat, pick);
        self
    }

    fn paint_in(&mut self, outer: &Place, mat: u16, pick: &mut dyn FnMut(DVec3, DVec3) -> bool) {
        let here = self.place.within(outer);
        let picked: Vec<usize> =
            (0..self.mesh.faces.len()).filter(|&i| pick(here.point(self.mesh.centre(i)), here.dir(self.mesh.normal(i)))).collect();
        if !picked.is_empty() {
            let m = Arc::make_mut(&mut self.mesh);
            picked.into_iter().for_each(|i| m.mat[i] = mat);
        }
        self.parts.iter_mut().for_each(|p| p.paint_in(&here, mat, pick));
        self.whole = Arc::default();
    }

    /// Shaded smooth but for edges sharper than `angle` degrees: what a finished form is stored with.
    pub fn finished(&self, angle: f64) -> Poly {
        let mut p = self.whole().poly.clone().shaded(true);
        p.sharp = mk_geo::bevel::hard_edges(&p, angle.to_radians()).into_iter().collect();
        p
    }
}

/// Millimetres in a message.
fn mm(x: f64) -> String {
    format!("{:.2} mm", x * 1000.0)
}
