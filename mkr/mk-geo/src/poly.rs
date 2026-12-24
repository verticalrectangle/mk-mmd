//! A mesh of polygons of any size with everything its faces carry: what builders that worked in bmesh model with. The
//! primitives and operators have the names and arguments of `bmesh.ops`.
//!
//! The primitives' vertices and faces are in Blender's order (grade A), except the uv sphere's, whose order there is an accident
//! of its weld. The operators are grade C against Blender's: the same surface, an order of their own.

use crate::geo::Faces;
use crate::mesh::Mesh;
use glam::{DMat3, DVec2, DVec3};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

/// Polygons with a material, a shading and corner data each. Edges are not kept: they are the faces' own; only which of them are
/// sharp is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Poly {
    pub v: Vec<DVec3>,
    pub faces: Faces,
    pub mat: Vec<u16>,
    /// Shaded smooth, per face.
    pub smooth: Vec<bool>,
    /// Per face corner.
    pub uv: Option<Vec<DVec2>>,
    /// A colour per face corner.
    pub colour: Option<Vec<[f32; 4]>>,
    /// Edges marked sharp, (low, high).
    pub sharp: HashSet<[u32; 2]>,
    /// Edges a subdivision keeps sharp, with their weights 0..1 (what the operators do not carry on).
    pub creases: Vec<([u32; 2], f64)>,
}

/// An edge as its key: (low, high).
#[inline]
pub fn edge_key(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

impl Poly {
    /// Flat faces of material 0.
    pub fn new(v: Vec<DVec3>, faces: Faces) -> Poly {
        let n = faces.len();
        Poly { v, faces, mat: vec![0; n], smooth: vec![false; n], ..Default::default() }
    }

    /// The quads, then the triangles of a [`Mesh`], shaded smooth.
    pub fn from_mesh(m: &Mesh) -> Poly {
        let mut faces = Faces::with_capacity(m.nfaces(), 4 * m.q.len() + 3 * m.t.len());
        m.q.iter().for_each(|f| faces.push(*f));
        m.t.iter().for_each(|f| faces.push(*f));
        let uv = m.uv.as_ref().map(|uv| faces.flat.iter().map(|&i| uv[i as usize]).collect());
        Poly {
            v: m.v.clone(), mat: [&m.qm[..], &m.tm[..]].concat(), smooth: vec![true; faces.len()], faces, uv,
            creases: m.creases.clone(),
            ..Default::default()
        }
    }

    /// Its triangles and quads as a [`Mesh`]; bigger faces are triangulated as Blender does. Corner data is left behind.
    pub fn to_mesh(&self) -> Mesh {
        let mut m = Mesh { v: self.v.clone(), ..Default::default() };
        for (i, f) in self.faces.iter().enumerate() {
            match *f {
                [a, b, c, d] => {
                    m.q.push([a, b, c, d]);
                    m.qm.push(self.mat[i]);
                }
                [a, b, c] => {
                    m.t.push([a, b, c]);
                    m.tm.push(self.mat[i]);
                }
                _ => {
                    let p: Vec<DVec3> = f.iter().map(|&i| self.v[i as usize]).collect();
                    for t in fill(&p) {
                        m.t.push(t.map(|k| f[k as usize]));
                        m.tm.push(self.mat[i]);
                    }
                }
            }
        }
        m
    }

    // ---- building
    /// A vertex; its number.
    pub fn vert(&mut self, p: impl Into<DVec3>) -> u32 {
        self.v.push(p.into());
        self.v.len() as u32 - 1
    }

    /// A face; its number. Corner data is filled in with zeros when the mesh has any.
    pub fn face(&mut self, corners: &[u32], mat: u16, smooth: bool) -> usize {
        self.faces.push(corners.iter().copied());
        self.mat.push(mat);
        self.smooth.push(smooth);
        let n = self.faces.flat.len();
        if let Some(uv) = &mut self.uv {
            uv.resize(n, DVec2::ZERO);
        }
        if let Some(c) = &mut self.colour {
            c.resize(n, [0.0; 4]);
        }
        self.faces.len() - 1
    }

    /// The corners' uv of face i, to be set (the mesh gets a uv map when it has none).
    pub fn uv_mut(&mut self, i: usize) -> &mut [DVec2] {
        let n = self.faces.flat.len();
        &mut self.uv.get_or_insert_with(|| vec![DVec2::ZERO; n])[self.faces.span(i)]
    }

    /// The corners' colours of face i, to be set (the mesh gets a colour attribute when it has none).
    pub fn colour_mut(&mut self, i: usize) -> &mut [[f32; 4]] {
        let n = self.faces.flat.len();
        &mut self.colour.get_or_insert_with(|| vec![[0.0; 4]; n])[self.faces.span(i)]
    }

    /// All of `other` after what is here.
    pub fn append(&mut self, other: &Poly) {
        let (off, corners) = (self.v.len() as u32, self.faces.flat.len());
        self.v.extend_from_slice(&other.v);
        other.faces.iter().for_each(|f| self.faces.push(f.iter().map(|i| i + off)));
        self.mat.extend_from_slice(&other.mat);
        self.smooth.extend_from_slice(&other.smooth);
        self.sharp.extend(other.sharp.iter().map(|e| e.map(|i| i + off)));
        self.creases.extend(other.creases.iter().map(|&(e, w)| (e.map(|i| i + off), w)));
        fn join<T: Copy>(a: &mut Option<Vec<T>>, b: &Option<Vec<T>>, at: usize, more: usize, zero: T) {
            if a.is_some() || b.is_some() {
                let a = a.get_or_insert_with(|| vec![zero; at]);
                match b {
                    Some(b) => a.extend_from_slice(b),
                    None => a.resize(at + more, zero),
                }
            }
        }
        let more = other.faces.flat.len();
        join(&mut self.uv, &other.uv, corners, more, DVec2::ZERO);
        join(&mut self.colour, &other.colour, corners, more, [0.0; 4]);
    }

    /// Every face in material `mat`.
    pub fn with_mat(mut self, mat: u16) -> Poly {
        self.mat.fill(mat);
        self
    }

    /// Every face shaded smooth (or flat).
    pub fn shaded(mut self, smooth: bool) -> Poly {
        self.smooth.fill(smooth);
        self
    }

    // ---- transforms (as `bmesh.ops.transform`: a mirroring one turns the faces inside out)
    pub fn transform(mut self, r: DMat3, t: impl Into<DVec3>) -> Poly {
        let t = t.into();
        self.v.iter_mut().for_each(|p| *p = r * *p + t);
        self
    }

    pub fn translate(self, t: impl Into<DVec3>) -> Poly {
        self.transform(DMat3::IDENTITY, t)
    }

    pub fn scale(self, s: impl Into<DVec3>) -> Poly {
        self.transform(DMat3::from_diagonal(s.into()), DVec3::ZERO)
    }

    // ---- measures
    /// Newell's vector of face i: twice its area, along its normal.
    pub fn face_vector(&self, i: usize) -> DVec3 {
        let f = &self.faces[i];
        let p = |k: usize| self.v[f[k % f.len()] as usize] - self.v[f[0] as usize];
        (1..f.len() - 1).map(|k| p(k).cross(p(k + 1))).sum()
    }

    /// Unit normal of face i (zero for one without area).
    pub fn normal(&self, i: usize) -> DVec3 {
        self.face_vector(i).normalize_or_zero()
    }

    /// The mean of face i's corners (`calc_center_median`).
    pub fn centre(&self, i: usize) -> DVec3 {
        let f = &self.faces[i];
        f.iter().map(|&k| self.v[k as usize]).sum::<DVec3>() / f.len() as f64
    }

    /// Its edges, numbered in the order Blender makes them, with the faces beside them.
    pub fn edges(&self) -> Edges {
        let (ends, of) = number_edges(&self.faces.flat, &self.faces.ends, 1, self.v.len());
        let mut faces = vec![[u32::MAX; 2]; ends.len()];
        let mut count = vec![0u32; ends.len()];
        for i in 0..self.faces.len() {
            for &e in &of[self.faces.span(i)] {
                let k = &mut count[e as usize];
                if *k < 2 {
                    faces[e as usize][*k as usize] = i as u32;
                }
                *k += 1;
            }
        }
        Edges { ends, of, faces, count }
    }

    /// Its faces as triangles, and the face each comes from.
    pub fn triangles(&self) -> (Vec<[u32; 3]>, Vec<u32>) {
        triangles(&self.faces, &self.v)
    }

    /// Every edge has two faces that run along it opposite ways: no hole, no face turned round.
    pub fn is_closed(&self) -> bool {
        let e = self.edges();
        let mut turn = vec![0i32; e.ends.len()];
        for (c, (a, b)) in self.faces.directed_edges().enumerate() {
            turn[e.of[c] as usize] += if a < b { 1 } else { -1 };
        }
        !turn.is_empty() && turn.iter().all(|t| *t == 0) && e.count.iter().all(|n| *n == 2)
    }

    /// Signed volume (positive: the faces look outward). Only of a closed mesh.
    pub fn volume(&self) -> f64 {
        crate::geo::signed_volume(&self.v, &self.faces)
    }

    /// Lowest and highest corner of what the faces use; None without faces.
    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        let used = self.faces.flat.iter().map(|&i| self.v[i as usize]);
        (!self.faces.is_empty()).then(|| {
            used.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(p), hi.max(p)))
        })
    }

    // ---- operators
    /// Without the faces `gone`; their vertices stay (`bmesh.ops.delete` with FACES_ONLY). The rest keep their order: the new number
    /// of each old face, None for one that went.
    pub fn delete_faces(&mut self, gone: &[u32]) -> Vec<Option<u32>> {
        let mut to = vec![Some(0); self.faces.len()];
        gone.iter().for_each(|&i| to[i as usize] = None);
        to.iter_mut().flatten().enumerate().for_each(|(k, n)| *n = k as u32);
        self.retain_faces(|i| to[i].is_some());
        to
    }

    /// Only the faces `keep` says yes to; vertices stay.
    pub fn retain_faces(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let mut out = Poly { v: std::mem::take(&mut self.v), ..Default::default() };
        out.sharp = std::mem::take(&mut self.sharp);
        out.uv = self.uv.is_some().then(Vec::new);
        out.colour = self.colour.is_some().then(Vec::new);
        for i in (0..self.faces.len()).filter(|&i| keep(i)) {
            let at = self.faces.span(i);
            out.faces.push(self.faces[i].iter().copied());
            out.mat.push(self.mat[i]);
            out.smooth.push(self.smooth[i]);
            if let (Some(to), Some(from)) = (&mut out.uv, &self.uv) {
                to.extend_from_slice(&from[at.clone()]);
            }
            if let (Some(to), Some(from)) = (&mut out.colour, &self.colour) {
                to.extend_from_slice(&from[at]);
            }
        }
        *self = out;
    }

    /// Without the vertices no face uses; the others keep their order.
    pub fn compact(&mut self) {
        let mut to = vec![u32::MAX; self.v.len()];
        self.faces.flat.iter().for_each(|&i| to[i as usize] = 0);
        let mut n = 0u32;
        for i in 0..self.v.len() {
            if to[i] == 0 {
                to[i] = n;
                self.v[n as usize] = self.v[i];
                n += 1;
            }
        }
        self.v.truncate(n as usize);
        self.faces.flat.iter_mut().for_each(|i| *i = to[*i as usize]);
        let old = std::mem::take(&mut self.sharp);
        self.sharp = old.into_iter().map(|e| e.map(|i| to[i as usize])).filter(|e| e[1] != u32::MAX && e[0] != u32::MAX).collect();
    }

    /// Turn face i round. As in Blender its first corner stays the first: where an n-gon starts decides how it is cut into triangles.
    pub fn reverse_face(&mut self, i: usize) {
        let at = self.faces.span(i);
        self.faces.flat[at.clone()][1..].reverse();
        if let Some(uv) = &mut self.uv {
            uv[at.clone()][1..].reverse();
        }
        if let Some(c) = &mut self.colour {
            c[at][1..].reverse();
        }
    }

    /// Every face turned round.
    pub fn reverse_faces(&mut self) {
        (0..self.faces.len()).for_each(|i| self.reverse_face(i));
    }

    /// Turn the faces so that every connected shell is wound one way and looks outward (`recalc_face_normals`): the face
    /// farthest from the shell's middle says which way that is.
    pub fn recalc_face_normals(&mut self) {
        let n = self.faces.len();
        let near = self.edges();
        // whether face i runs along edge e from its lower vertex to its higher
        let forward = |p: &Poly, i: usize, e: u32| {
            p.faces.span(i).any(|c| near.of[c] == e && p.faces.flat[c] == near.ends[e as usize][0])
        };
        let mut done = vec![false; n];
        for first in 0..n {
            if done[first] {
                continue;
            }
            done[first] = true;
            let mut shell = vec![(first, false)];
            let mut at = 0;
            while at < shell.len() {
                let (i, turned) = shell[at];
                at += 1;
                for &e in &near.of[self.faces.span(i)] {
                    let Some([a, b]) = near.pair(e) else { continue };
                    let j = if a as usize == i { b } else { a } as usize;
                    if j == i || done[j] {
                        continue;
                    }
                    done[j] = true;
                    let alike = forward(self, i, e) != forward(self, j, e);
                    shell.push((j, turned == alike));
                }
            }
            let (mut middle, mut area) = (DVec3::ZERO, 0.0);
            for &(i, _) in &shell {
                let a = self.face_vector(i).length();
                middle += self.centre(i) * a;
                area += a;
            }
            middle /= if area > 0.0 { area } else { 1.0 };
            let far = |i: usize| (self.centre(i) - middle).length_squared();
            let (i, turned) = shell.iter().copied().fold(shell[0], |best, x| if far(x.0) > far(best.0) { x } else { best });
            let inward = self.normal(i).dot(self.centre(i) - middle) < 0.0;
            for (j, t) in shell {
                if t != (turned != inward) {
                    self.reverse_face(j);
                }
            }
        }
    }

    /// Cut `faces` along the plane through `co` with normal `no`: a vertex nearer than `dist` lies on it.
    /// The faces' data is carried over the cut; the half behind the plane keeps the face's place, the one before it goes to the
    /// end. The old number of every face there is now.
    pub fn bisect(&mut self, faces: &[u32], co: impl Into<DVec3>, no: impl Into<DVec3>, dist: f64) -> Vec<u32> {
        let (co, no) = (co.into(), no.into().normalize());
        let side = |p: DVec3| {
            let d = (p - co).dot(no);
            if d.abs() <= dist { 0 } else if d > 0.0 { 1 } else { -1 }
        };
        let mut made: HashMap<[u32; 2], u32> = HashMap::new();
        let mut cut = vec![false; self.faces.len()];
        faces.iter().for_each(|&i| cut[i as usize] = true);
        let mut old: Vec<u32> = Vec::with_capacity(cut.len() + faces.len());
        // new vertices on the edges that cross; every face beside such an edge gets them
        for (i, _) in cut.iter().enumerate().filter(|x| *x.1) {
            let f = self.faces[i].to_vec();
            for k in 0..f.len() {
                let (a, b) = (f[k], f[(k + 1) % f.len()]);
                let (pa, pb) = (self.v[a as usize], self.v[b as usize]);
                if side(pa) * side(pb) < 0 && !made.contains_key(&edge_key(a, b)) {
                    let (da, db) = ((pa - co).dot(no), (pb - co).dot(no));
                    self.v.push(pa + (pb - pa) * (da / (da - db)));
                    made.insert(edge_key(a, b), self.v.len() as u32 - 1);
                }
            }
        }
        let mut out = Poly { v: std::mem::take(&mut self.v), ..Default::default() };
        out.uv = self.uv.is_some().then(Vec::new);
        out.colour = self.colour.is_some().then(Vec::new);
        let mut later: Vec<(usize, Vec<Corner>)> = Vec::new();
        for i in 0..self.faces.len() {
            let ring = self.ring_with(i, &made);
            let sides: Vec<i32> = ring.iter().map(|c| side(out.v[c.v as usize])).collect();
            let crosses = cut[i] && sides.contains(&1) && sides.contains(&-1);
            if !crosses {
                out.push_ring(self, i, &ring);
                old.push(i as u32);
                continue;
            }
            // chords: from each point on the plane to the next along it, where the way there lies inside the face
            let along = no.cross(self.normal_of(&ring, &out.v)).normalize_or_zero();
            let flat: Vec<(f64, f64)> = ring
                .iter()
                .zip(&sides)
                .map(|(c, side)| {
                    let p = out.v[c.v as usize] - co;
                    (p.dot(along), if *side == 0 { 0.0 } else { p.dot(no) })
                })
                .collect();
            let n = ring.len();
            let mut on: Vec<usize> = (0..n).filter(|&k| sides[k] == 0).collect();
            on.sort_by(|&a, &b| flat[a].0.total_cmp(&flat[b].0));
            let mut pieces = vec![(0..n).collect::<Vec<usize>>()];
            for pair in on.windows(2) {
                let (a, b) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
                let middle = (flat[a].0 + flat[b].0) / 2.0;
                // a side of the face already, or outside it: an even number of its edges in front of the middle
                let ahead = (0..n).filter(|&k| {
                    let ((s, h), (t, i)) = (flat[k], flat[(k + 1) % n]);
                    (s <= middle) != (t <= middle) && h + (i - h) * (middle - s) / (t - s) > 0.0
                });
                if b == a + 1 || b == a + n - 1 || ahead.count() % 2 == 0 {
                    continue;
                }
                let Some(at) = pieces.iter().position(|p| p.contains(&a) && p.contains(&b)) else { continue };
                let p = pieces.swap_remove(at);
                let (Some(a), Some(b)) = (p.iter().position(|x| *x == a), p.iter().position(|x| *x == b)) else { continue };
                let (a, b) = (a.min(b), a.max(b));
                pieces.push(p[a..=b].to_vec());
                pieces.push([&p[b..], &p[..=a]].concat());
            }
            for piece in pieces {
                let corners: Vec<Corner> = piece.iter().map(|&k| ring[k]).collect();
                if piece.iter().any(|&k| sides[k] < 0) {
                    out.push_ring(self, i, &corners);
                    old.push(i as u32);
                } else {
                    later.push((i, corners));
                }
            }
        }
        for (i, corners) in later {
            out.push_ring(self, i, &corners);
            old.push(i as u32);
        }
        out.sharp = std::mem::take(&mut self.sharp);
        for ([a, b], m) in made {
            if out.sharp.remove(&[a, b]) {
                out.sharp.extend([edge_key(a, m), edge_key(b, m)]);
            }
        }
        *self = out;
        old
    }

    fn normal_of(&self, ring: &[Corner], v: &[DVec3]) -> DVec3 {
        let p = |k: usize| v[ring[k].v as usize] - v[ring[0].v as usize];
        (1..ring.len() - 1).map(|k| p(k).cross(p(k + 1))).sum()
    }

    /// The corners of face i with the new vertices `made` on its edges, their data mixed from the ends'.
    fn ring_with(&self, i: usize, made: &HashMap<[u32; 2], u32>) -> Vec<Corner> {
        let (f, at) = (&self.faces[i], self.faces.span(i).start);
        let mut out = Vec::with_capacity(f.len() + 2);
        for k in 0..f.len() {
            let next = (k + 1) % f.len();
            out.push(Corner { v: f[k], from: [at + k, at + k], part: 0.0 });
            if let Some(&m) = made.get(&edge_key(f[k], f[next])) {
                out.push(Corner { v: m, from: [at + k, at + next], part: f64::NAN });
            }
        }
        out
    }

    /// The face `corners` made from `from`'s face i.
    fn push_ring(&mut self, from: &Poly, i: usize, corners: &[Corner]) {
        self.faces.push(corners.iter().map(|c| c.v));
        self.mat.push(from.mat[i]);
        self.smooth.push(from.smooth[i]);
        let part = |me: &Poly, c: &Corner| {
            if !c.part.is_nan() {
                return c.part;
            }
            // a point on an edge: how far along it lies
            let [a, b] = c.from.map(|k| me.v[from.faces.flat[k] as usize]);
            ((me.v[c.v as usize] - a).length() / (b - a).length()).clamp(0.0, 1.0)
        };
        let parts: Vec<f64> = corners.iter().map(|c| part(self, c)).collect();
        if let (Some(to), Some(own)) = (&mut self.uv, &from.uv) {
            to.extend(corners.iter().zip(&parts).map(|(c, &t)| own[c.from[0]].lerp(own[c.from[1]], t)));
        }
        if let (Some(to), Some(own)) = (&mut self.colour, &from.colour) {
            to.extend(corners.iter().zip(&parts).map(|(c, &t)| {
                let (a, b) = (own[c.from[0]], own[c.from[1]]);
                std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t as f32)
            }));
        }
    }
}

/// A corner of a new face: its vertex, and the two corners of the old faces its data lies between.
#[derive(Clone, Copy)]
struct Corner {
    v: u32,
    from: [usize; 2],
    /// How far from the first to the second (NaN: as the vertex lies).
    part: f64,
}

/// The edges of a [`Poly`].
pub struct Edges {
    /// (low, high) vertex of each.
    pub ends: Vec<[u32; 2]>,
    /// The edge that leaves each face corner.
    pub of: Vec<u32>,
    /// The first two faces at each, in rising order.
    faces: Vec<[u32; 2]>,
    /// How many faces each has.
    count: Vec<u32>,
}

impl Edges {
    /// The two faces of an edge that has exactly two.
    pub fn pair(&self, e: u32) -> Option<[u32; 2]> {
        (self.count[e as usize] == 2).then(|| self.faces[e as usize])
    }
}

/// The edges of faces (their corners, and where each ends) in the order Blender makes them: face after face, the edge that closes
/// it first; and the edge that leaves every corner. tables: Blender numbers a big mesh made from arrays in eight tables, by the
/// edges' lower vertex.
pub(crate) fn number_edges(cv: &[u32], ends: &[u32], tables: u32, nv: usize) -> (Vec<[u32; 2]>, Vec<u32>) {
    const NONE: u32 = u32::MAX;
    // the edges from each vertex to higher ones, as a list through `next`
    let mut head = vec![NONE; nv];
    let mut next: Vec<u32> = Vec::with_capacity(cv.len() / 2 + 1);
    let mut edges: Vec<[u32; 2]> = Vec::with_capacity(cv.len() / 2 + 1);
    let mut ce = vec![0u32; cv.len()];
    let mut a = 0;
    for &b in ends {
        let b = b as usize;
        let mut c = b - 1;
        for to in a..b {
            let e = edge_key(cv[c], cv[to]);
            let mut at = head[e[0] as usize];
            while at != NONE && edges[at as usize][1] != e[1] {
                at = next[at as usize];
            }
            if at == NONE {
                at = edges.len() as u32;
                next.push(head[e[0] as usize]);
                head[e[0] as usize] = at;
                edges.push(e);
            }
            ce[c] = at;
            c = to;
        }
        a = b;
    }
    if tables > 1 {
        let mut start = vec![0u32; tables as usize + 1];
        edges.iter().for_each(|e| start[(e[0] % tables) as usize + 1] += 1);
        (0..tables as usize).for_each(|t| start[t + 1] += start[t]);
        let mut place = vec![0u32; edges.len()];
        let mut sorted = vec![[0; 2]; edges.len()];
        for (e, to) in edges.iter().zip(&mut place) {
            let at = &mut start[(e[0] % tables) as usize];
            *to = *at;
            sorted[*at as usize] = *e;
            *at += 1;
        }
        edges = sorted;
        ce.iter_mut().for_each(|e| *e = place[*e as usize]);
    }
    (edges, ce)
}

// ------------------------------------------------------------------------------------------------ primitives
/// `create_cube`: a cube of edge length `size`.
pub fn create_cube(size: f64) -> Poly {
    let h = size / 2.0;
    let v = (0..8).map(|i| DVec3::new((i >> 2 & 1) as f64, (i >> 1 & 1) as f64, (i & 1) as f64) * size - h).collect();
    let faces = [[0, 1, 3, 2], [2, 3, 7, 6], [6, 7, 5, 4], [4, 5, 1, 0], [2, 6, 4, 0], [7, 3, 1, 5]];
    Poly::new(v, faces.into_iter().collect())
}

/// `create_cone`: a cone or a cylinder along Z about the origin, from radius1 at -depth / 2 to radius2 at +depth / 2 (0: a tip).
/// The first vertex lies on +Y and they run clockwise seen from +Z. cap_ends: an n-gon at each end.
pub fn create_cone(segments: usize, radius1: f64, radius2: f64, depth: f64, cap_ends: bool) -> Poly {
    let n = segments as u32;
    let ring = |i: usize, r: f64, z: f64| {
        let a = TAU * i as f64 / segments as f64;
        DVec3::new(r * a.sin(), r * a.cos(), z)
    };
    let h = depth / 2.0;
    let mut v = Vec::with_capacity(2 * segments + 1);
    let mut faces = Faces::with_capacity(segments + 2, 6 * segments);
    let tip = radius2 == 0.0;
    if tip {
        v.extend((0..segments).map(|i| ring(i, radius1, -h)));
        v.push(DVec3::new(0.0, 0.0, h));
    } else {
        v.extend((0..segments).flat_map(|i| [ring(i, radius1, -h), ring(i, radius2, h)]));
    }
    for i in 0..n {
        // Blender makes room for a cap before the last two sides
        if cap_ends && i == n - 2 {
            if tip {
                faces.push(0..n);
            } else {
                faces.push((0..n).map(|k| 2 * ((n + 1 - k) % n) + 1));
            }
        }
        let j = (i + 1) % n;
        if tip {
            faces.push([i, n, j]);
        } else {
            faces.push([2 * i, 2 * i + 1, 2 * j + 1, 2 * j]);
        }
    }
    if cap_ends && !tip {
        faces.push((0..n).map(|k| 2 * k));
    }
    Poly::new(v, faces)
}

/// `create_circle` with an n-gon in it: counter-clockwise seen from +Z, the first vertex on +Y.
pub fn create_circle(segments: usize, radius: f64) -> Poly {
    let v = (0..segments).map(|i| {
        let a = TAU * i as f64 / segments as f64;
        DVec3::new(-radius * a.sin(), radius * a.cos(), 0.0)
    });
    let mut faces = Faces::default();
    faces.push(0..segments as u32);
    Poly::new(v.collect(), faces)
}

/// `create_uvsphere`: u_segments meridians and v_segments bands from pole to pole, the first meridian towards +Y and on
/// clockwise seen from +Z. Vertices: meridian after meridian from the top down, then the top and the bottom pole; faces:
/// meridian after meridian from the bottom triangle over the quads (top down) to the top triangle.
pub fn create_uvsphere(u_segments: usize, v_segments: usize, radius: f64) -> Poly {
    let (u, bands) = (u_segments as u32, v_segments as u32);
    let inner = bands - 1;
    let mut v = Vec::with_capacity(u_segments * (v_segments - 1) + 2);
    for i in 0..u_segments {
        let a = TAU * i as f64 / u_segments as f64;
        v.extend((1..v_segments).map(|j| {
            let p = PI * j as f64 / v_segments as f64;
            radius * DVec3::new(p.sin() * a.sin(), p.sin() * a.cos(), p.cos())
        }));
    }
    let (top, bottom) = (u * inner, u * inner + 1);
    v.extend([DVec3::new(0.0, 0.0, radius), DVec3::new(0.0, 0.0, -radius)]);
    let mut faces = Faces::with_capacity((u * bands) as usize, (4 * u * bands) as usize);
    for i in 0..u {
        let (a, b) = (i * inner, (i + 1) % u * inner);
        faces.push([bottom, a + inner - 1, b + inner - 1]);
        (0..inner - 1).for_each(|j| faces.push([a + j + 1, a + j, b + j, b + j + 1]));
        faces.push([a, top, b]);
    }
    Poly::new(v, faces)
}

/// `create_icosphere`: an icosahedron whose triangles are split subdivisions - 1 times, pushed onto the sphere.
pub fn create_icosphere(subdivisions: usize, radius: f64) -> Poly {
    let mut v = vec![DVec3::NEG_Z];
    let (r, z) = (2.0 / 5f64.sqrt(), 1.0 / 5f64.sqrt());
    let ring = |k: usize, half: f64| {
        let a = TAU * (k as f64 + half) / 5.0;
        (r * a.cos(), r * a.sin())
    };
    for k in [4.5, 3.5, 2.5, 1.5, 0.5] {
        let (x, y) = ring(0, k);
        v.push(DVec3::new(x, y, -z));
    }
    for k in [4.0, 3.0, 2.0, 1.0, 0.0] {
        let (x, y) = ring(0, k);
        v.push(DVec3::new(x, y, z));
    }
    v.push(DVec3::Z);
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 1, 2], [1, 0, 5], [0, 2, 3], [0, 3, 4], [0, 4, 5], [1, 5, 10], [2, 1, 6], [3, 2, 7], [4, 3, 8], [5, 4, 9],
        [1, 10, 6], [2, 6, 7], [3, 7, 8], [4, 8, 9], [5, 9, 10], [6, 10, 11], [7, 6, 11], [8, 7, 11], [9, 8, 11], [10, 9, 11],
    ];
    for _ in 1..subdivisions {
        let mut middle: HashMap<[u32; 2], u32> = HashMap::new();
        let mut next = Vec::with_capacity(4 * faces.len());
        for &[a, b, c] in &faces {
            let [ab, bc, ca] = [[a, b], [b, c], [c, a]].map(|[p, q]| {
                *middle.entry(edge_key(p, q)).or_insert_with(|| {
                    v.push(((v[p as usize] + v[q as usize]) / 2.0).normalize());
                    v.len() as u32 - 1
                })
            });
            next.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        }
        faces = next;
    }
    v.iter_mut().for_each(|p| *p *= radius);
    Poly::new(v, faces.into_iter().collect())
}

/// A torus about Z: `radius` to the middle of the tube, `tube` its own; `seg` rings (48 is usual) of `ring` points (12). Point j of
/// ring i has index i * ring + j.
pub fn torus(radius: f64, tube: f64, seg: usize, ring: usize) -> Poly {
    let mut v = Vec::with_capacity(seg * ring);
    for i in 0..seg {
        let (s, c) = (TAU * i as f64 / seg as f64).sin_cos();
        v.extend((0..ring).map(|j| {
            let (t, u) = (TAU * j as f64 / ring as f64).sin_cos();
            let r = radius + tube * u;
            DVec3::new(r * c, r * s, tube * t)
        }));
    }
    let id = |i: usize, j: usize| ((i % seg) * ring + j % ring) as u32;
    let cells = (0..seg).flat_map(|i| (0..ring).map(move |j| [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]));
    Poly::new(v, cells.collect())
}

// ------------------------------------------------------------------------------------------------ filling a face
/// Faces as triangles, and the face each comes from: a quad along its first diagonal, or the other when that folds it.
pub(crate) fn triangles(faces: &Faces, v: &[DVec3]) -> (Vec<[u32; 3]>, Vec<u32>) {
    let (mut tris, mut of) = (Vec::with_capacity(2 * faces.len()), Vec::with_capacity(2 * faces.len()));
    for (i, f) in faces.iter().enumerate() {
        match *f {
            [a, b, c] => tris.push([a, b, c]),
            [a, b, c, d] => {
                let [pa, pb, pc, pd] = [a, b, c, d].map(|i| v[i as usize]);
                let folds = (pb - pa).cross(pc - pa).dot((pc - pa).cross(pd - pa)) < 0.0;
                tris.extend(if folds { [[a, b, d], [b, c, d]] } else { [[a, b, c], [a, c, d]] });
            }
            _ => {
                let ring: Vec<DVec3> = f.iter().map(|&i| v[i as usize]).collect();
                tris.extend(fill(&ring).into_iter().map(|t| t.map(|k| f[k as usize])));
            }
        }
        of.resize(tris.len(), i as u32);
    }
    (tris, of)
}

/// The triangles Blender shows a face of more than four corners as, in its own order: ears are cut off one after another, each
/// two corners on from the last.
pub fn fill(p: &[DVec3]) -> Vec<[u32; 3]> {
    let n = p.len();
    let o = p[0];
    let normal: DVec3 = (1..n - 1).map(|k| (p[k] - o).cross(p[k + 1] - o)).sum();
    // seen along the axis the face looks along most
    let m = normal.abs();
    let flat: Vec<DVec2> = p
        .iter()
        .map(|q| {
            let q = *q - o;
            if m.z >= m.x && m.z >= m.y {
                DVec2::new(q.x, q.y) * DVec2::new(normal.z.signum(), 1.0)
            } else if m.y >= m.x {
                DVec2::new(q.z, q.x) * DVec2::new(normal.y.signum(), 1.0)
            } else {
                DVec2::new(q.y, q.z) * DVec2::new(normal.x.signum(), 1.0)
            }
        })
        .collect();
    let turn = |a: usize, b: usize, c: usize| (flat[b] - flat[a]).perp_dot(flat[c] - flat[b]);
    let mut ring: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    let mut at = 0;
    while ring.len() > 3 {
        let k = ring.len();
        let corner = |i: usize| (ring[(i + k - 1) % k], ring[i % k], ring[(i + 1) % k]);
        let ear = |i: &usize| {
            let (a, b, c) = corner(*i);
            turn(a, b, c) > 0.0
                && !ring.iter().any(|&q| {
                    q != a && q != b && q != c && turn(a, b, q) >= 0.0 && turn(b, c, q) >= 0.0 && turn(c, a, q) >= 0.0
                })
        };
        let order = || (at..at + k).map(|i| i % k);
        let i = order().find(ear).or_else(|| order().find(|&i| {
            let (a, b, c) = corner(i);
            turn(a, b, c) >= 0.0
        }));
        let i = i.unwrap_or(at % k);
        let (a, b, c) = corner(i);
        out.push([a as u32, b as u32, c as u32]);
        ring.remove(i);
        at = (i + 1) % ring.len(); // the vertex after the next: the next one now stands at i
    }
    out.push([ring[0] as u32, ring[1] as u32, ring[2] as u32]);
    out
}
