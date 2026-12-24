//! What Blender does to a mesh when it is stored and shown: its edges, its loop triangles, its corner normals (computed, or
//! custom ones kept in 16 bits), its material slots; and the drawable arrays a static capture holds. Everything a prop needs to be
//! written without Blender.
//!
//! Grade A for the topology, B for the normals. Learned from the arrays of stored meshes, never from Blender's source. The sums
//! are in 32-bit floats where Blender's rounding shows.

use crate::mesh::Mesh;
use crate::poly::{Poly, fill, number_edges};
use glam::{DVec2, DVec3, Vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

const NONE: u32 = u32::MAX;

/// What a corner's normal follows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Domain {
    /// All faces smooth and no edge sharp: one normal per vertex.
    #[default]
    Point,
    /// All faces flat: one per face.
    Face,
    Corner,
}

/// A mesh as Blender stores and shows it.
#[derive(Clone, Debug, Default)]
pub struct Stored {
    pub positions: Vec<Vec3>,
    /// (low, high) vertex.
    pub edges: Vec<[u32; 2]>,
    pub corner_verts: Vec<u32>,
    pub corner_edges: Vec<u32>,
    /// Face f's corners are `face_offsets[f] .. face_offsets[f + 1]`.
    pub face_offsets: Vec<u32>,
    /// The loop triangles as corners, and each one's face.
    pub triangles: Vec<[u32; 3]>,
    pub triangle_faces: Vec<u32>,
    /// Slot of every face.
    pub material_index: Vec<u16>,
    /// The materials (roles) the slots stand for, when the mesh came with roles.
    pub materials: Vec<u16>,
    pub smooth: Vec<bool>,
    pub sharp_edges: Vec<bool>,
    pub domain: Domain,
    pub corner_normals: Vec<Vec3>,
    /// The custom normals as they are kept, per corner: two steps of its fan's space.
    pub custom: Option<Vec<[i16; 2]>>,
    pub uv: Option<Vec<[f32; 2]>>,
    pub colour: Option<Vec<[f32; 4]>>,
}

/// A [`Mesh`] stored as a part's mesh object: smooth, its area-weighted vertex normals as custom normals, a slot for every
/// material its faces use (in rising order).
pub fn finish(mesh: &Mesh) -> Stored {
    let normals = mesh.vertex_normals();
    from_mesh(mesh, Some(&normals))
}

/// The materials a mesh's faces use, in rising order: its slots.
pub fn roles(mesh: &Mesh) -> Vec<u16> {
    let faces = || mesh.qm.iter().chain(&mesh.tm);
    let mut seen = vec![false; faces().max().map_or(0, |&m| m as usize + 1)];
    faces().for_each(|&m| seen[m as usize] = true);
    (0..seen.len() as u16).filter(|&m| seen[m as usize]).collect()
}

/// Custom normals: one a vertex, or one a corner of the faces.
#[derive(Clone, Copy)]
enum Given<'a> {
    Vertices(&'a [DVec3]),
    Corners(&'a [DVec3]),
}

/// A [`Mesh`] stored smooth, with a slot for every material its faces use; custom normals per vertex, or none.
pub fn from_mesh(mesh: &Mesh, normals: Option<&[DVec3]>) -> Stored {
    slotted(mesh, Poly::from_mesh(mesh), normals.map(Given::Vertices))
}

/// The same with a normal of its own for every corner of the faces, quads first: an edge across which they part is a sharp one.
pub fn with_corner_normals(mesh: &Mesh, normals: &[DVec3]) -> Stored {
    let mut poly = Poly::from_mesh(mesh);
    let unit: Vec<Vec3> = normals.iter().map(|n| n.normalize_or_zero().as_vec3()).collect();
    let mut seen: HashMap<[u32; 2], [usize; 2]> = HashMap::with_capacity(normals.len());
    let mut first = 0;
    for f in poly.faces.iter() {
        for i in 0..f.len() {
            let j = (i + 1) % f.len();
            let (a, b) = if f[i] < f[j] { (i, j) } else { (j, i) };
            let here = [first + a, first + b];
            let other = *seen.entry([f[a], f[b]]).or_insert(here);
            if (0..2).any(|k| unit[here[k]].dot(unit[other[k]]) < 1.0 - 1e-4) {
                poly.sharp.insert([f[a], f[b]]);
            }
        }
        first += f.len();
    }
    slotted(mesh, poly, Some(Given::Corners(normals)))
}

fn slotted(mesh: &Mesh, mut poly: Poly, normals: Option<Given>) -> Stored {
    let used = roles(mesh);
    let mut slot = vec![0u16; used.last().map_or(0, |&m| m as usize + 1)];
    used.iter().enumerate().for_each(|(i, &m)| slot[m as usize] = i as u16);
    poly.mat.iter_mut().for_each(|m| *m = slot[*m as usize]);
    // Blender numbers the edges of a big mesh made from arrays in eight tables, by their lower vertex
    let tables = if poly.faces.len() < 1000 { 1 } else { 8 };
    Stored { materials: used, ..stored(poly, normals, tables) }
}

/// A [`Poly`] stored as it is (`bm.to_mesh`): flat and smooth faces, sharp edges. normals: custom ones per vertex.
pub fn store(poly: &Poly, normals: Option<&[DVec3]>) -> Stored {
    stored(poly.clone(), normals.map(Given::Vertices), 1)
}

fn stored(poly: Poly, normals: Option<Given>, tables: u32) -> Stored {
    let positions: Vec<Vec3> = poly.v.iter().map(|p| p.as_vec3()).collect();
    let corner_verts = poly.faces.flat;
    let mut face_offsets = Vec::with_capacity(poly.faces.ends.len() + 1);
    face_offsets.push(0);
    face_offsets.extend_from_slice(&poly.faces.ends);
    let (edges, corner_edges) = number_edges(&corner_verts, &poly.faces.ends, tables, positions.len());
    let sharp_edges: Vec<bool> = if poly.sharp.is_empty() {
        vec![false; edges.len()]
    } else {
        edges.iter().map(|e| poly.sharp.contains(e)).collect()
    };
    let (triangles, triangle_faces) = triangulate(&positions, &corner_verts, &face_offsets);
    let mut out = Stored {
        positions, edges, corner_verts, corner_edges, face_offsets, triangles, triangle_faces,
        material_index: poly.mat, materials: Vec::new(), smooth: poly.smooth, sharp_edges,
        domain: Domain::Point, corner_normals: Vec::new(), custom: None, uv: poly.uv.as_deref().map(uv32), colour: poly.colour,
    };
    out.shade(normals);
    out
}

/// A UV map as it is stored.
pub fn uv32(uv: &[DVec2]) -> Vec<[f32; 2]> {
    uv.iter().map(|p| [p.x as f32, p.y as f32]).collect()
}

/// The loop triangles: a quad along its first diagonal, or the other when that folds it; an n-gon as [`fill`] does.
fn triangulate(p: &[Vec3], cv: &[u32], offsets: &[u32]) -> (Vec<[u32; 3]>, Vec<u32>) {
    let total = cv.len() - 2 * (offsets.len() - 1).min(cv.len() / 2);
    let (mut tris, mut faces) = (Vec::with_capacity(total), Vec::with_capacity(total));
    for (f, w) in offsets.windows(2).enumerate() {
        let (a, n) = (w[0], w[1] - w[0]);
        let at = |k: u32| p[cv[(a + k) as usize] as usize];
        match n {
            0..3 => {}
            3 => tris.push([a, a + 1, a + 2]),
            4 => {
                let o = at(0);
                let (b, c, d) = (at(1) - o, at(2) - o, at(3) - o);
                let folds = b.cross(c).dot(c.cross(d)) < 0.0;
                tris.extend(if folds { [[a, a + 1, a + 3], [a + 1, a + 2, a + 3]] } else { [[a, a + 1, a + 2], [a, a + 2, a + 3]] });
            }
            _ => {
                let ring: Vec<DVec3> = (0..n).map(|k| at(k).as_dvec3()).collect();
                tris.extend(fill(&ring).into_iter().map(|t| t.map(|k| a + k)));
            }
        }
        faces.resize(tris.len(), f as u32);
    }
    (tris, faces)
}

/// The polynomial Blender takes for `acos` wherever normals are concerned (within 4.5e-5 rad); the last bits of a small `x` go.
fn acos_approx(x: f32) -> f32 {
    let f = 1.0 - (1.0 - x.abs().min(1.0));
    let a = (1.0 - f).sqrt() * (std::f32::consts::FRAC_PI_2 + f * (-0.213_300_99 + f * (0.077_980_48 + f * -0.021_640_95)));
    if x < 0.0 { PI - a } else { a }
}

/// A fan's own frame for custom normals: `lnor` its normal, `ra` the mean angle from it to the fan's edges, `r` the edge it is
/// measured from flattened square to it, `span` the turn from there to the other border (a whole one when the fan is closed). In
/// 32-bit floats throughout, like the order of its sums: the stored normals are Blender's to the last bit that way.
struct Space {
    lnor: Vec3,
    ra: f32,
    r: Vec3,
    o: Vec3,
    span: f32,
}

/// `v` over its length, nothing for nothing: a division, not a product with the inverse (the last bit).
fn unit(v: Vec3) -> Vec3 {
    let n = v.dot(v).sqrt();
    if n > 1e-35 { v / n } else { Vec3::ZERO }
}

impl Space {
    /// The space of a fan with the normal `lnor` at `at`, whose edges end in `ends`: the first is the one it is measured from (an
    /// open fan's last border, the edge that leaves a closed one's lowest corner), the last of an open fan its other border. A
    /// normal within the threshold of [`Space::encode`] is turned onto the first. A border without length leaves `r` nothing:
    /// the fan's normals then only shrink. A fan whose faces cancel (`lnor` nothing) has only `r`.
    fn new(lnor: Vec3, at: Vec3, ends: &[Vec3], closed: bool) -> Space {
        let first = unit(ends[0] - at);
        let last = if closed { first } else { unit(ends[ends.len() - 1] - at) };
        let ra = ends.iter().map(|&e| acos_approx(unit(e - at).dot(lnor))).sum::<f32>() / ends.len() as f32;
        let flat = |e: Vec3| unit(e - lnor * e.dot(lnor));
        let r = flat(first);
        let o = unit(lnor.cross(r));
        let mut span = TAU;
        if !closed {
            let other = flat(last);
            let d = r.dot(other);
            if d < 1.0 - 1e-6 {
                let a = acos_approx(d);
                span = if o.dot(other) < 0.0 { TAU - a } else { a };
            }
        }
        Space { lnor, ra, r, o, span }
    }

    /// Whether a border runs along the normal, so that it gives no direction to turn from.
    fn lost(lnor: Vec3, at: Vec3, ends: &[Vec3], closed: bool) -> bool {
        let stands = |e: Vec3| unit(e - at).dot(lnor).abs() >= 1.0 - 1e-4;
        stands(ends[0]) || (!closed && stands(ends[ends.len() - 1]))
    }

    /// The two steps the normal `n` is kept as.
    fn encode(&self, n: Vec3) -> [i16; 2] {
        // a share of the angle `most`, or of what a whole turn leaves beyond it
        let step = |a: f32, most: f32| {
            let share = if a > most { -(TAU - a) / (TAU - most) } else { a / most };
            (share * 32767.0).round() as i16
        };
        let cos = n.dot(self.lnor);
        let alpha = step(acos_approx(cos), self.ra);
        let flat = unit(n - self.lnor * cos);
        let cos = flat.dot(self.r);
        if cos >= 1.0 - 1e-4 {
            return [alpha, 0];
        }
        let b = acos_approx(cos);
        [alpha, step(if flat.dot(self.o) < 0.0 { TAU - b } else { b }, self.span)]
    }

    fn decode(&self, ab: [i16; 2]) -> Vec3 {
        if ab == [0, 0] {
            return self.lnor;
        }
        let angle = |step: i16, most: f32| {
            let share = step as f32 / 32767.0;
            if share >= 0.0 { (share * most) as f64 } else { std::f64::consts::TAU + (share * (TAU - most)) as f64 }
        };
        let turn = |a: f64| {
            let (sin, cos) = a.sin_cos();
            (sin as f32, cos as f32)
        };
        let ((sa, ca), (sb, cb)) = (turn(angle(ab[0], self.ra)), turn(angle(ab[1], self.span)));
        self.lnor * ca + self.r * (sa * cb) + self.o * (sa * sb)
    }
}

impl Stored {
    pub fn n_faces(&self) -> usize {
        self.face_offsets.len() - 1
    }

    /// Face i's area vector (twice its area long): Newell's sum in 32-bit floats from the last corner.
    fn face_vector(&self, i: usize) -> Vec3 {
        let ring = &self.corner_verts[self.face_offsets[i] as usize..self.face_offsets[i + 1] as usize];
        let mut n = Vec3::ZERO;
        let mut u = self.positions[ring[ring.len() - 1] as usize];
        for &c in ring {
            let v = self.positions[c as usize];
            n.x += (u.y - v.y) * (u.z + v.z);
            n.y += (u.z - v.z) * (u.x + v.x);
            n.z += (u.x - v.x) * (u.y + v.y);
            u = v;
        }
        n
    }

    /// Face normals: the area vectors times one over their length in 32 bits (its rounding tells which faces of a plane share
    /// drawable vertices). As in Blender a face without area gets the direction of the sum's rounding, and looks up when the sum
    /// is nothing at all.
    pub fn face_normals(&self) -> Vec<DVec3> {
        (0..self.n_faces())
            .map(|i| {
                let n = self.face_vector(i);
                let square = n.x * n.x + n.y * n.y + n.z * n.z;
                if square > 1e-35 { (n * (1.0 / square.sqrt())).as_dvec3() } else { DVec3::Z }
            })
            .collect()
    }

    /// The normal of a fan whose faces cancel when they count by their angles: they count by area. Not Blender's, which has none
    /// there: a sliver of no width whose rounding happens to look the other way would darken the large faces beside it.
    fn by_area(&self, faces: impl Iterator<Item = u32>) -> Vec3 {
        unit(faces.map(|f| self.face_vector(f as usize)).sum())
    }

    /// Work out the corner normals.
    fn shade(&mut self, custom: Option<Given>) {
        let (nl, nf) = (self.corner_verts.len(), self.n_faces());
        let faces = self.face_normals();
        let mut face_of = vec![0u32; nl];
        let (mut next, mut prev) = (vec![0u32; nl], vec![0u32; nl]);
        for (f, w) in self.face_offsets.windows(2).enumerate() {
            for c in w[0]..w[1] {
                face_of[c as usize] = f as u32;
                next[c as usize] = if c + 1 == w[1] { w[0] } else { c + 1 };
                prev[c as usize] = if c == w[0] { w[1] - 1 } else { c - 1 };
            }
        }
        let flat = self.smooth.iter().filter(|s| !**s).count();
        self.domain = match () {
            _ if custom.is_some() => Domain::Corner,
            _ if flat == nf => Domain::Face,
            _ if flat == 0 && !self.sharp_edges.contains(&true) => Domain::Point,
            _ => Domain::Corner,
        };
        if self.domain == Domain::Face {
            self.corner_normals = face_of.iter().map(|&f| faces[f as usize].as_vec3()).collect();
            return;
        }
        // a corner's share of its vertex: its face's normal by its angle
        let p = &self.positions;
        let cv = &self.corner_verts;
        let share = |c: usize| {
            let at = p[cv[c] as usize];
            let (a, b) = (unit(p[cv[prev[c] as usize] as usize] - at), unit(p[cv[next[c] as usize] as usize] - at));
            faces[face_of[c] as usize].as_vec3() * acos_approx(a.dot(b))
        };
        if self.domain == Domain::Point {
            let mut sum = vec![Vec3::ZERO; p.len()];
            (0..nl).for_each(|c| sum[cv[c] as usize] += share(c));
            let mut unit: Vec<Vec3> = sum.iter().map(|&s| unit(s)).collect();
            if unit.contains(&Vec3::ZERO) {
                let mut own: HashMap<u32, Vec<u32>> = HashMap::new();
                for (c, &v) in cv.iter().enumerate().filter(|c| unit[*c.1 as usize] == Vec3::ZERO) {
                    own.entry(v).or_default().push(face_of[c]);
                }
                own.into_iter().for_each(|(v, f)| unit[v as usize] = self.by_area(f.into_iter()));
            }
            self.corner_normals = cv.iter().map(|&v| unit[v as usize]).collect();
            return;
        }
        // the two corners an edge starts from, when it joins two smooth faces wound alike and is not sharp
        let mut users = vec![[NONE; 2]; self.edges.len()];
        let mut count = vec![0u8; self.edges.len()];
        for (c, &e) in self.corner_edges.iter().enumerate() {
            let k = &mut count[e as usize];
            if *k < 2 {
                users[e as usize][*k as usize] = c as u32;
            }
            *k = k.saturating_add(1);
        }
        let joins = |e: u32| {
            let [a, b] = users[e as usize];
            count[e as usize] == 2
                && !self.sharp_edges[e as usize]
                && self.smooth[face_of[a as usize] as usize]
                && self.smooth[face_of[b as usize] as usize]
                && cv[a as usize] != cv[b as usize]
        };
        let across = |c: usize, e: u32| {
            let [a, b] = users[e as usize];
            if a as usize == c { b } else { a }
        };
        let mut done = vec![false; nl];
        let mut out = vec![Vec3::ZERO; nl];
        let mut kept = custom.map(|_| vec![[0i16; 2]; nl]);
        // every vertex's shares summed in the order of its corners: what a fan falls back on whose faces cancel to the last bit
        // in its own order
        let mut by_corner: Option<Vec<Vec3>> = None;
        let (mut fan, mut ends) = (Vec::new(), Vec::new());
        for first in 0..nl {
            if done[first] {
                continue;
            }
            // to the corner whose outgoing edge is the fan's border (or all the way round), then from there over the incoming edges:
            // the order of the sums
            let mut start = first;
            let closed = loop {
                let e = self.corner_edges[start];
                if !joins(e) {
                    break false;
                }
                start = next[across(start, e) as usize] as usize;
                if start == first {
                    break true;
                }
            };
            fan.clear();
            ends.clear();
            ends.push(p[cv[next[start] as usize] as usize]);
            let mut c = start;
            loop {
                fan.push(c);
                done[c] = true;
                let e = self.corner_edges[prev[c] as usize]; // the edge that comes into the corner
                if !joins(e) {
                    ends.push(p[cv[prev[c] as usize] as usize]);
                    break;
                }
                c = across(prev[c] as usize, e) as usize;
                if c == start {
                    break;
                }
                ends.push(p[cv[next[c] as usize] as usize]);
            }
            if !self.smooth[face_of[first] as usize] && custom.is_none() {
                fan.iter().for_each(|&c| out[c] = faces[face_of[c] as usize].as_vec3());
                continue;
            }
            let mut lnor = match fan[..] {
                [c] => faces[face_of[c] as usize].as_vec3(),
                _ => unit(fan.iter().fold(Vec3::ZERO, |s, &c| s + share(c))),
            };
            if lnor == Vec3::ZERO {
                let sums = by_corner.get_or_insert_with(|| {
                    let mut sums = vec![Vec3::ZERO; p.len()];
                    (0..nl).for_each(|c| sums[cv[c] as usize] += share(c));
                    sums
                });
                lnor = unit(sums[cv[first] as usize]);
            }
            let mut n = if lnor == Vec3::ZERO && custom.is_none() { self.by_area(fan.iter().map(|&c| face_of[c])) } else { lnor };
            if let (Some(custom), Some(kept)) = (custom, &mut kept) {
                let own = match custom {
                    Given::Vertices(n) => n[cv[first] as usize],
                    Given::Corners(n) => n[first],
                }.normalize_or_zero().as_vec3();
                let at = p[cv[first] as usize];
                if Space::lost(lnor, at, &ends, closed) {
                    // without a space to keep it in the normal is lost, and as in Blender the corner has none, even where the one given
                    // is the fan's own: its neighbours decide the shading there (the fan's own may stand square to the one asked for)
                    n = Vec3::ZERO;
                } else if own != Vec3::ZERO && (own - lnor).abs().max_element() > 1e-4 {
                    // one as good as the fan's own is kept as that
                    let space = Space::new(lnor, at, &ends, closed);
                    let ab = space.encode(own);
                    fan.iter().for_each(|&c| kept[c] = ab);
                    n = space.decode(ab);
                }
            }
            fan.iter().for_each(|&c| out[c] = n);
        }
        self.corner_normals = out;
        self.custom = kept;
    }

    /// Lowest and highest corner; zeros without vertices.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if self.positions.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        self.positions.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
    }

    /// The box Generated coordinates are measured in (location, half size): the mesh's own; an axis without extent counts as 1.
    pub fn texture_space(&self) -> (Vec3, Vec3) {
        let (lo, hi) = self.bounds();
        let half = (hi - lo) / 2.0;
        let some = |x: f32| if x < 1e-5 { 1.0 } else { x };
        ((lo + hi) / 2.0, Vec3::new(some(half.x), some(half.y), some(half.z)))
    }

    /// The mesh as drawable arrays: corners of one vertex that agree in everything are one. `columns`: what else a material
    /// reads (uv maps, colours, attributes, tangents), `slots`: how many material slots the object has.
    pub fn capture(&self, columns: &[Column], slots: usize) -> Captured {
        let (nl, nv) = (self.corner_verts.len(), self.positions.len());
        // -0.0 is 0.0
        let bits = |x: f32| (x + 0.0).to_bits();
        let face_of: Vec<u32> = match self.domain {
            Domain::Face => {
                let mut of = Vec::with_capacity(nl);
                self.face_offsets.windows(2).enumerate().for_each(|(f, w)| of.resize(w[1] as usize, f as u32));
                of
            }
            _ => Vec::new(),
        };
        let same = |a: usize, b: usize| {
            let normals = match self.domain {
                Domain::Point => true,
                Domain::Face => face_of[a] == face_of[b],
                Domain::Corner => {
                    let (m, n) = (self.corner_normals[a], self.corner_normals[b]);
                    bits(m.x) == bits(n.x) && bits(m.y) == bits(n.y) && bits(m.z) == bits(n.z)
                }
            };
            normals
                && columns.iter().all(|c| {
                    let (x, y) = (&c.data[a * c.comp..(a + 1) * c.comp], &c.data[b * c.comp..(b + 1) * c.comp]);
                    x.iter().zip(y).all(|(x, y)| bits(*x) == bits(*y))
                })
        };
        // every vertex's drawable ones as a list in the order of their first corners
        let (mut head, mut next) = (vec![NONE; nv], Vec::<u32>::with_capacity(nl));
        let mut firsts: Vec<u32> = Vec::with_capacity(nl);
        let mut corner = vec![0u32; nl];
        for c in 0..nl {
            let v = self.corner_verts[c] as usize;
            let (mut at, mut last) = (head[v], NONE);
            while at != NONE && !same(firsts[at as usize] as usize, c) {
                (last, at) = (at, next[at as usize]);
            }
            if at == NONE {
                at = firsts.len() as u32;
                firsts.push(c as u32);
                next.push(NONE);
                if last == NONE { head[v] = at } else { next[last as usize] = at }
            }
            corner[c] = at;
        }
        // numbered vertex after vertex
        let mut number = vec![0u32; firsts.len()];
        let (mut src, mut first) = (Vec::with_capacity(firsts.len()), Vec::with_capacity(firsts.len()));
        for v in 0..nv {
            let mut at = head[v];
            while at != NONE {
                number[at as usize] = src.len() as u32;
                src.push(v as u32);
                first.push(firsts[at as usize]);
                at = next[at as usize];
            }
        }
        corner.iter_mut().for_each(|c| *c = number[*c as usize]);

        let slot_of = |t: usize| (self.material_index[self.triangle_faces[t] as usize] as usize).min(slots.max(1) - 1);
        let mut counts = vec![0u32; slots.max(1) + 1];
        (0..self.triangles.len()).for_each(|t| counts[slot_of(t) + 1] += 1);
        (1..counts.len()).for_each(|s| counts[s] += counts[s - 1]);
        let ranges = (0..slots.max(1)).filter(|&s| counts[s + 1] > counts[s]);
        let slots_out = ranges.map(|s| [s as u32, counts[s], counts[s + 1] - counts[s]]).collect();
        let mut tri_loops = vec![[0u32; 3]; self.triangles.len()];
        for (t, tri) in self.triangles.iter().enumerate() {
            let at = &mut counts[slot_of(t)];
            tri_loops[*at as usize] = *tri;
            *at += 1;
        }
        let y_up = |v: Vec3| [v.x, v.z, -v.y];
        let (loc, size) = self.texture_space();
        let (loc, size) = (loc.as_dvec3(), size.as_dvec3());
        let generated = |v: u32| (((self.positions[v as usize].as_dvec3() - loc) / size) * 0.5 + 0.5).as_vec3().to_array();
        let normal = |c: u32| {
            let n = self.corner_normals[c as usize].as_dvec3();
            y_up((n / n.length().max(1e-12)).as_vec3())
        };
        Captured {
            positions: src.iter().map(|&v| y_up(self.positions[v as usize])).collect(),
            normals: first.iter().map(|&c| normal(c)).collect(),
            generated: src.iter().map(|&v| generated(v)).collect(),
            columns: columns
                .iter()
                .map(|c| first.iter().flat_map(|&f| &c.data[f as usize * c.comp..(f as usize + 1) * c.comp]).copied().collect())
                .collect(),
            triangles: tri_loops.iter().map(|t| t.map(|c| corner[c as usize])).collect(),
            slots: slots_out,
            src,
            corner,
            tri_loops,
        }
    }

    /// The uv map as a column for [`Stored::capture`].
    pub fn uv_column(&self) -> Option<Column> {
        self.uv.as_ref().map(|uv| Column { comp: 2, data: uv.iter().flatten().copied().collect() })
    }
}

/// Values per corner, `comp` each.
#[derive(Clone, Debug)]
pub struct Column {
    pub comp: usize,
    pub data: Vec<f32>,
}

/// A mesh as a static capture (`lit.bin`) holds it: Y up, (x, y, z) -> (x, z, -y).
#[derive(Clone, Debug)]
pub struct Captured {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub generated: Vec<[f32; 3]>,
    /// One for each column asked for.
    pub columns: Vec<Vec<f32>>,
    /// Grouped by slot.
    pub triangles: Vec<[u32; 3]>,
    /// Slot, first triangle, count.
    pub slots: Vec<[u32; 3]>,
    /// The mesh's vertex of each drawable one.
    pub src: Vec<u32>,
    /// The drawable vertex of each corner.
    pub corner: Vec<u32>,
    /// The corners of `triangles`.
    pub tri_loops: Vec<[u32; 3]>,
}
