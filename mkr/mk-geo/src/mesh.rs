//! The mesh every prop and part is made of. Topology (the order of vertices and faces) is grade A against the Python's
//! `core/shell.py`, positions grade B.
//!
//! Winding is counter-clockwise seen from outside (normals outward) for every primitive. Smooth shading uses
//! [`Mesh::vertex_normals`] (area weighted, so a big flat panel stays flat next to a small bevel).

use crate::shell::rot_matrix;
use glam::{DMat3, DVec2, DVec3};
use std::borrow::Borrow;
use std::collections::BTreeMap;

pub const EPS: f64 = 1e-9;

/// Vertices, quads, triangles, a material index per face, optional uv per vertex, optional edge creases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub v: Vec<DVec3>,
    pub q: Vec<[u32; 4]>,
    pub t: Vec<[u32; 3]>,
    /// Material of each quad.
    pub qm: Vec<u16>,
    /// Material of each triangle.
    pub tm: Vec<u16>,
    pub uv: Option<Vec<DVec2>>,
    /// Edges a Subdivision Surface keeps sharp: the vertex pair (low, high) and the weight 0..1.
    pub creases: Vec<([u32; 2], f64)>,
}

impl Mesh {
    /// Vertices, quads and triangles, all of one material.
    pub fn new(v: Vec<DVec3>, q: Vec<[u32; 4]>, t: Vec<[u32; 3]>, mat: u16) -> Mesh {
        let (qm, tm) = (vec![mat; q.len()], vec![mat; t.len()]);
        Mesh { v, q, t, qm, tm, uv: None, creases: Vec::new() }
    }

    /// Vertices and quads of one material.
    pub fn quads(v: Vec<DVec3>, q: Vec<[u32; 4]>, mat: u16) -> Mesh {
        Mesh::new(v, q, Vec::new(), mat)
    }

    /// Vertices and triangles of one material.
    pub fn tris(v: Vec<DVec3>, t: Vec<[u32; 3]>, mat: u16) -> Mesh {
        Mesh::new(v, Vec::new(), t, mat)
    }

    pub fn with_uv(mut self, uv: Vec<DVec2>) -> Mesh {
        self.uv = Some(uv);
        self
    }

    /// The same mesh with every face in material `mat`.
    pub fn with_mat(mut self, mat: u16) -> Mesh {
        self.qm.fill(mat);
        self.tm.fill(mat);
        self
    }

    // ---- bookkeeping
    pub fn nfaces(&self) -> usize {
        self.q.len() + self.t.len()
    }

    /// No faces (it may still hold vertices).
    pub fn is_empty(&self) -> bool {
        self.nfaces() == 0
    }

    /// Lowest and highest corner. Panics on a mesh without vertices.
    pub fn bbox(&self) -> (DVec3, DVec3) {
        assert!(!self.v.is_empty(), "bbox of a mesh without vertices");
        self.v.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
    }

    pub fn size(&self) -> DVec3 {
        let (lo, hi) = self.bbox();
        hi - lo
    }

    // ---- transforms (they take the mesh and hand it back; clone it first to keep the original)
    /// x' = R x + t. A reflecting R (det < 0) flips the winding back to outward.
    pub fn apply(mut self, r: DMat3, t: DVec3) -> Mesh {
        for p in &mut self.v {
            *p = r * *p + t;
        }
        if r.determinant() < 0.0 { self.flip() } else { self }
    }

    pub fn moved(mut self, t: impl Into<DVec3>) -> Mesh {
        let t = t.into();
        for p in &mut self.v {
            *p += t;
        }
        self
    }

    /// Scaled about the origin, per axis; a mirroring scale keeps the faces outward.
    pub fn scaled(self, s: impl Into<DVec3>) -> Mesh {
        self.apply(DMat3::from_diagonal(s.into()), DVec3::ZERO)
    }

    /// Every vertex through `f`; the winding stays as it is.
    pub fn map(mut self, f: impl FnMut(DVec3) -> DVec3) -> Mesh {
        let mut f = f;
        for p in &mut self.v {
            *p = f(*p);
        }
        self
    }

    /// Rotate by Euler X then Y then Z (degrees, intrinsic order of Blender's XYZ euler) about the origin.
    pub fn rot(self, rx: f64, ry: f64, rz: f64) -> Mesh {
        self.apply(rot_matrix(rx, ry, rz), DVec3::ZERO)
    }

    /// [`Mesh::rot`] about a point.
    pub fn rot_about(self, rx: f64, ry: f64, rz: f64, about: impl Into<DVec3>) -> Mesh {
        let (r, c) = (rot_matrix(rx, ry, rz), about.into());
        self.apply(r, c - r * c)
    }

    pub fn mirrored_x(self) -> Mesh {
        self.scaled(DVec3::new(-1.0, 1.0, 1.0))
    }

    pub fn mirrored_y(self) -> Mesh {
        self.scaled(DVec3::new(1.0, -1.0, 1.0))
    }

    /// Every face wound the other way.
    pub fn flip(mut self) -> Mesh {
        self.q.iter_mut().for_each(|f| f.reverse());
        self.t.iter_mut().for_each(|f| f.reverse());
        self
    }

    /// All faces as triangles: the triangles, then every quad split along its first diagonal.
    pub fn triangles(&self) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(self.t.len() + 2 * self.q.len());
        out.extend_from_slice(&self.t);
        out.extend(self.q.iter().map(|q| [q[0], q[1], q[2]]));
        out.extend(self.q.iter().map(|q| [q[0], q[2], q[3]]));
        out
    }

    // ---- creases
    /// Mark edges (vertex pairs) as creases of weight `w` (0..1; the largest wins).
    pub fn crease(&mut self, pairs: impl IntoIterator<Item = [u32; 2]>, w: f64) -> &mut Mesh {
        self.crease_each(pairs.into_iter().map(|e| (e, w)))
    }

    /// [`Mesh::crease`] with a weight of its own for every edge.
    pub fn crease_each(&mut self, pairs: impl IntoIterator<Item = ([u32; 2], f64)>) -> &mut Mesh {
        let before = self.creases.len();
        self.creases.extend(pairs);
        if self.creases.len() == before {
            return self;
        }
        for (e, _) in &mut self.creases {
            e.sort_unstable();
        }
        self.creases.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        self.creases.dedup_by_key(|c| c.0);
        for (_, w) in &mut self.creases {
            *w = w.clamp(0.0, 1.0);
        }
        self
    }

    pub fn crease_dict(&self) -> BTreeMap<[u32; 2], f64> {
        self.creases.iter().copied().collect()
    }

    /// Every edge of the quads and triangles once, as (low, high) pairs in rising order.
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let mut e = self.directed_edges();
        e.iter_mut().for_each(|e| e.sort_unstable());
        e.sort_unstable();
        e.dedup();
        e
    }

    /// Crease every edge (of the quads and triangles) whose two end points satisfy `f(a, b)`.
    pub fn crease_where(&mut self, mut f: impl FnMut(DVec3, DVec3) -> bool, w: f64) -> &mut Mesh {
        let mut e = self.edges();
        e.retain(|e| f(self.v[e[0] as usize], self.v[e[1] as usize]));
        self.crease(e, w)
    }

    // ---- topology clean-up
    /// Merge coincident vertices (on a lattice of `tol`; the first of each stays); a quad that collapses to a triangle
    /// becomes one, a collapsed face is dropped. The usual tolerance is 1e-7.
    pub fn weld(mut self, tol: f64) -> Mesh {
        if self.v.is_empty() {
            return self;
        }
        let mut seen = Cells::with_capacity(self.v.len());
        let mut remap = vec![0u32; self.v.len()];
        let mut kept = 0usize;
        for i in 0..self.v.len() {
            let k = self.v[i] / tol;
            let key = [k.x, k.y, k.z].map(|x| x.round_ties_even() as i64);
            let at = seen.find_or_add(key, kept as u32);
            remap[i] = at;
            if at as usize == kept {
                self.v[kept] = self.v[i];
                if let Some(uv) = &mut self.uv {
                    uv[kept] = uv[i];
                }
                kept += 1;
            }
        }
        self.v.truncate(kept);
        if let Some(uv) = &mut self.uv {
            uv.truncate(kept);
        }
        let to = |i: u32| remap[i as usize];
        let good = |t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
        let (mut t, mut tm) = (Vec::with_capacity(self.t.len()), Vec::with_capacity(self.t.len()));
        for (f, &m) in self.t.iter().zip(&self.tm) {
            let f = f.map(to);
            if good(&f) {
                t.push(f);
                tm.push(m);
            }
        }
        let mut n = 0;
        for i in 0..self.q.len() {
            let [a, b, c, d] = self.q[i].map(to);
            let f = match [a == b, b == c, c == d, d == a] {
                [false, false, false, false] => {
                    if a != c && b != d {
                        self.q[n] = [a, b, c, d];
                        self.qm[n] = self.qm[i];
                        n += 1;
                    }
                    continue;
                }
                [true, false, false, false] => [b, c, d],
                [false, true, false, false] => [a, c, d],
                [false, false, true, false] => [a, b, d],
                [false, false, false, true] => [a, b, c],
                _ => continue,
            };
            if good(&f) {
                t.push(f);
                tm.push(self.qm[i]);
            }
        }
        self.q.truncate(n);
        self.qm.truncate(n);
        (self.t, self.tm) = (t, tm);
        let creases = std::mem::take(&mut self.creases);
        self.crease_each(creases.into_iter().map(|(e, w)| (e.map(to), w)).filter(|(e, _)| e[0] != e[1]));
        self
    }

    /// Only the faces `keep(quad?, index)` says yes to; vertices stay (see [`Mesh::compact`]).
    pub fn retain_faces(&mut self, mut keep: impl FnMut(bool, usize) -> bool) -> &mut Mesh {
        fn filter<F: Copy>(f: &mut Vec<F>, m: &mut Vec<u16>, mut keep: impl FnMut(usize) -> bool) {
            let mut n = 0;
            for i in 0..f.len() {
                if keep(i) {
                    f[n] = f[i];
                    m[n] = m[i];
                    n += 1;
                }
            }
            f.truncate(n);
            m.truncate(n);
        }
        filter(&mut self.q, &mut self.qm, |i| keep(true, i));
        filter(&mut self.t, &mut self.tm, |i| keep(false, i));
        self
    }

    /// Without the vertices no face uses; the others keep their order.
    pub fn compact(mut self) -> Mesh {
        let mut to = vec![u32::MAX; self.v.len()];
        self.q.iter().flatten().chain(self.t.iter().flatten()).for_each(|&i| to[i as usize] = 0);
        let mut n = 0;
        for i in 0..self.v.len() {
            if to[i] == 0 {
                to[i] = n as u32;
                self.v[n] = self.v[i];
                if let Some(uv) = &mut self.uv {
                    uv[n] = uv[i];
                }
                n += 1;
            }
        }
        self.v.truncate(n);
        if let Some(uv) = &mut self.uv {
            uv.truncate(n);
        }
        self.q.iter_mut().flatten().chain(self.t.iter_mut().flatten()).for_each(|i| *i = to[*i as usize]);
        self.creases.retain(|(e, _)| e.iter().all(|&i| to[i as usize] != u32::MAX));
        self.creases.iter_mut().for_each(|(e, _)| *e = e.map(|i| to[i as usize]));
        self
    }

    // ---- normals and measures
    /// Area vector (length = area, direction = outward normal) of a quad.
    #[inline]
    pub fn quad_vector(&self, f: &[u32; 4]) -> DVec3 {
        let [a, b, c, d] = f.map(|i| self.v[i as usize]);
        0.5 * (c - a).cross(d - b)
    }

    /// Area vector of a triangle.
    #[inline]
    pub fn tri_vector(&self, f: &[u32; 3]) -> DVec3 {
        let [a, b, c] = f.map(|i| self.v[i as usize]);
        0.5 * (b - a).cross(c - a)
    }

    /// Area vectors (length = area, direction = outward normal) of the quads and of the triangles.
    pub fn face_vectors(&self) -> (Vec<DVec3>, Vec<DVec3>) {
        (self.q.iter().map(|f| self.quad_vector(f)).collect(), self.t.iter().map(|f| self.tri_vector(f)).collect())
    }

    /// Area-weighted vertex normals (unit), for custom split normals: smooth where faces share vertices.
    pub fn vertex_normals(&self) -> Vec<DVec3> {
        let mut out = vec![DVec3::ZERO; self.v.len()];
        for f in &self.q {
            let n = self.quad_vector(f);
            f.iter().for_each(|&i| out[i as usize] += n);
        }
        // the triangles are summed apart, then added: where a vertex's faces cancel, the order of the sums decides the direction
        let mut apart = if self.q.is_empty() || self.t.is_empty() { Vec::new() } else { vec![DVec3::ZERO; self.v.len()] };
        let sums = if apart.is_empty() { &mut out } else { &mut apart };
        for f in &self.t {
            let n = self.tri_vector(f);
            f.iter().for_each(|&i| sums[i as usize] += n);
        }
        out.iter_mut().zip(&apart).for_each(|(n, t)| *n += *t);
        for n in &mut out {
            let ln = n.length();
            *n = if ln > EPS { *n / ln } else { DVec3::Z };
        }
        out
    }

    /// Signed volume (positive when the faces point outward): the divergence theorem over a triangulation.
    pub fn volume(&self) -> f64 {
        let p = |i: u32| self.v[i as usize];
        let quads: f64 = self.q.iter().map(|&[a, b, c, d]| p(a).dot(p(b).cross(p(c))) + p(a).dot(p(c).cross(p(d)))).sum();
        let tris: f64 = self.t.iter().map(|&[a, b, c]| p(a).dot(p(b).cross(p(c)))).sum();
        (quads + tris) / 6.0
    }

    pub fn area(&self) -> f64 {
        self.q.iter().map(|f| self.quad_vector(f).length()).sum::<f64>()
            + self.t.iter().map(|f| self.tri_vector(f).length()).sum::<f64>()
    }

    /// Every directed edge a -> b of every face (consistent winding: each appears once per direction on a closed surface).
    pub fn directed_edges(&self) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(4 * self.q.len() + 3 * self.t.len());
        out.extend(self.q.iter().flat_map(|&[a, b, c, d]| [[a, b], [b, c], [c, d], [d, a]]));
        out.extend(self.t.iter().flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]]));
        out
    }

    /// True when every edge is shared by exactly two faces and traversed once in each direction (a closed, consistently
    /// wound surface).
    pub fn is_closed(&self) -> bool {
        // where the edges that leave a vertex go, vertex after vertex
        let mut start = vec![0u32; self.v.len() + 1];
        self.q.iter().flatten().chain(self.t.iter().flatten()).for_each(|&i| start[i as usize + 1] += 1);
        for i in 0..self.v.len() {
            start[i + 1] += start[i];
        }
        let edges = || {
            let quads = self.q.iter().flat_map(|&[a, b, c, d]| [[a, b], [b, c], [c, d], [d, a]]);
            quads.chain(self.t.iter().flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]]))
        };
        let mut to = vec![0u32; start[self.v.len()] as usize];
        let mut at = start.clone();
        for [a, b] in edges() {
            to[at[a as usize] as usize] = b;
            at[a as usize] += 1;
        }
        let from = |a: u32| &to[start[a as usize] as usize..start[a as usize + 1] as usize];
        let once = |a: u32, b: u32| from(a).iter().filter(|&&x| x == b).count() == 1;
        !to.is_empty() && edges().all(|[a, b]| once(a, b) && once(b, a))
    }

    #[inline]
    fn centre<const N: usize>(&self, f: &[u32; N]) -> DVec3 {
        f.iter().map(|&i| self.v[i as usize]).sum::<DVec3>() / N as f64
    }

    /// Mean corner of every quad and every triangle.
    pub fn face_centres(&self) -> (Vec<DVec3>, Vec<DVec3>) {
        (self.q.iter().map(|f| self.centre(f)).collect(), self.t.iter().map(|f| self.centre(f)).collect())
    }

    /// Set the material of the faces for which `f(centre, unit normal)` is true.
    pub fn assign(&mut self, mat: u16, mut f: impl FnMut(DVec3, DVec3) -> bool) -> &mut Mesh {
        let unit = |n: DVec3| if n.length() > EPS { n / n.length() } else { n };
        for i in 0..self.q.len() {
            if f(self.centre(&self.q[i]), unit(self.quad_vector(&self.q[i]))) {
                self.qm[i] = mat;
            }
        }
        for i in 0..self.t.len() {
            if f(self.centre(&self.t[i]), unit(self.tri_vector(&self.t[i]))) {
                self.tm[i] = mat;
            }
        }
        self
    }
}

/// One mesh from many (material indices, uv and creases are kept; meshes without uv get zeros when others have it).
pub fn merge<M: Borrow<Mesh>>(meshes: impl IntoIterator<Item = M>) -> Mesh {
    let mut parts: Vec<M> = meshes.into_iter().collect();
    parts.retain(|m| !m.borrow().is_empty());
    let total = |f: fn(&Mesh) -> usize| parts.iter().map(|m| f(m.borrow())).sum::<usize>();
    let mut out = Mesh {
        v: Vec::with_capacity(total(|m| m.v.len())),
        q: Vec::with_capacity(total(|m| m.q.len())),
        t: Vec::with_capacity(total(|m| m.t.len())),
        qm: Vec::with_capacity(total(|m| m.q.len())),
        tm: Vec::with_capacity(total(|m| m.t.len())),
        uv: parts.iter().any(|m| m.borrow().uv.is_some()).then(|| Vec::with_capacity(total(|m| m.v.len()))),
        creases: Vec::with_capacity(total(|m| m.creases.len())),
    };
    for m in &parts {
        let m = m.borrow();
        let off = out.v.len() as u32;
        out.v.extend_from_slice(&m.v);
        out.q.extend(m.q.iter().map(|f| f.map(|i| i + off)));
        out.t.extend(m.t.iter().map(|f| f.map(|i| i + off)));
        out.qm.extend_from_slice(&m.qm);
        out.tm.extend_from_slice(&m.tm);
        out.creases.extend(m.creases.iter().map(|&(e, w)| (e.map(|i| i + off), w)));
        if let Some(uv) = &mut out.uv {
            match &m.uv {
                Some(own) => uv.extend_from_slice(own),
                None => uv.resize(out.v.len(), DVec2::ZERO),
            }
        }
    }
    out
}

/// An open-addressing table from a lattice cell to the number of the vertex that was there first.
pub(crate) struct Cells {
    slots: Vec<([i64; 3], u32)>,
    mask: usize,
}

impl Cells {
    pub(crate) fn with_capacity(n: usize) -> Cells {
        let size = (2 * n).next_power_of_two().max(8);
        Cells { slots: vec![([0; 3], u32::MAX); size], mask: size - 1 }
    }

    /// Where `key` is, or the empty slot it would take.
    #[inline]
    fn slot(&self, key: [i64; 3]) -> usize {
        let mut h = 0u64;
        for k in key {
            h = (h.rotate_left(26) ^ k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        let mut at = (h ^ (h >> 32)) as usize & self.mask;
        while self.slots[at].1 != u32::MAX && self.slots[at].0 != key {
            at = (at + 1) & self.mask;
        }
        at
    }

    /// The number stored for `key`.
    #[inline]
    pub(crate) fn find(&self, key: [i64; 3]) -> Option<u32> {
        let v = self.slots[self.slot(key)].1;
        (v != u32::MAX).then_some(v)
    }

    /// The number stored for `key`; `new` is stored (and returned) when the cell is empty.
    #[inline]
    pub(crate) fn find_or_add(&mut self, key: [i64; 3], new: u32) -> u32 {
        let at = self.slot(key);
        let slot = &mut self.slots[at];
        if slot.1 == u32::MAX {
            *slot = (key, new);
        }
        slot.1
    }
}
