//! The pieces the body's skin is joined from (`body_geom.Shell`), and what both the hand and the skin ask of a mesh.

use crate::geom::unit;
use anyhow::{Result, bail, ensure};
use glam::{DVec2, DVec3, dvec2, dvec3};
use mk_geo::geo::Faces;
use std::collections::HashMap;

/// A rectangle of the skin's texture: u0, v0, u1, v1 (v up).
#[derive(Clone, Copy, Debug)]
pub struct Tile(pub [f64; 4]);

impl Tile {
    pub fn place(self, uv: DVec2) -> DVec2 {
        let [u0, v0, u1, v1] = self.0;
        dvec2(u0 + (u1 - u0) * uv.x, v0 + (v1 - v0) * uv.y)
    }
}

/// The hand's tiles, in `hand::PARTS`' order; the skin fills the top half.
pub const TILES: [Tile; 6] = [
    Tile([0.00, 0.00, 0.50, 0.25]),
    Tile([0.00, 0.25, 0.20, 0.50]),
    Tile([0.20, 0.25, 0.40, 0.50]),
    Tile([0.40, 0.25, 0.60, 0.50]),
    Tile([0.60, 0.25, 0.80, 0.50]),
    Tile([0.80, 0.25, 1.00, 0.50]),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The artist's skin without its hands.
    Donor,
    /// The strip from the forearm's cut to the ring the hand is welded to.
    Wrist,
    Hand,
    /// A digit's nail plate.
    Nail(usize),
}

#[derive(Clone, Debug)]
pub struct Shell {
    pub kind: Kind,
    pub verts: Vec<DVec3>,
    pub faces: Faces,
    /// Per face corner.
    pub uv: Vec<DVec2>,
    /// Vertices that are another shell's: here, that shell's place in the list, there. They are not stored again.
    pub ext: Vec<(u32, usize, u32)>,
    pub material: u32,
}

/// A skin given by its faces: positions and texture coordinates.
#[derive(Clone, Copy)]
pub struct Skin<'a> {
    pub verts: &'a [DVec3],
    pub faces: &'a Faces,
    pub uv: &'a [DVec2],
}

/// Every face turned round, and its corners' values with it.
pub fn turned(faces: &Faces, uv: &[DVec2]) -> (Faces, Vec<DVec2>) {
    let (mut faces, mut uv) = (faces.clone(), uv.to_vec());
    for i in 0..faces.len() {
        let span = faces.span(i);
        faces.flat[span.clone()].reverse();
        uv[span].reverse();
    }
    (faces, uv)
}

impl Shell {
    pub fn surface(&self) -> Skin<'_> {
        Skin { verts: &self.verts, faces: &self.faces, uv: &self.uv }
    }

    /// The shell mirrored in x = 0; its UVs stay, so both sides share their tile. `there` renames what it is welded to.
    pub fn mirrored(&self, there: impl Fn(usize, u32) -> (usize, u32)) -> Shell {
        let (faces, uv) = turned(&self.faces, &self.uv);
        let ext = self.ext.iter().map(|&(i, shell, j)| (i, there(shell, j))).map(|(i, (s, j))| (i, s, j)).collect();
        let verts = self.verts.iter().map(|v| dvec3(-v.x, v.y, v.z)).collect();
        Shell { kind: self.kind, verts, faces, uv, ext, material: self.material }
    }
}

/// Where the hand is welded: the ring at the forearm's end.
#[derive(Clone, Debug)]
pub struct Wrist {
    /// The wrist's place in the list of shells, and the ring's vertices there.
    pub shell: usize,
    pub ids: Vec<u32>,
    pub ring: Vec<DVec3>,
    pub center: DVec3,
    /// Across the arm: towards the ring's first point, and a quarter turn on.
    pub ef: DVec3,
    pub eb: DVec3,
}

impl Wrist {
    /// Angle round the forearm, 0 at the ring's first point and growing along it, 0..TAU.
    pub fn angle(&self, p: DVec3) -> f64 {
        let q = p - self.center;
        q.dot(self.eb).atan2(q.dot(self.ef)).rem_euclid(std::f64::consts::TAU)
    }
}

/// The joined skin.
pub struct Joined {
    pub verts: Vec<DVec3>,
    pub faces: Faces,
    pub uv: Vec<DVec2>,
    pub face_mat: Vec<u32>,
    /// Every shell's vertices in the joined mesh.
    pub at: Vec<Vec<u32>>,
    /// Which of them the shell stores itself.
    pub own: Vec<Vec<bool>>,
}

/// Joins shells; one is welded only to shells before it.
pub fn join(shells: &[Shell]) -> Joined {
    let mut out = Joined {
        verts: Vec::with_capacity(shells.iter().map(|s| s.verts.len()).sum()),
        faces: Faces::with_capacity(shells.iter().map(|s| s.faces.len()).sum(), shells.iter().map(|s| s.uv.len()).sum()),
        uv: Vec::with_capacity(shells.iter().map(|s| s.uv.len()).sum()),
        face_mat: Vec::new(),
        at: Vec::with_capacity(shells.len()),
        own: Vec::with_capacity(shells.len()),
    };
    for s in shells {
        let (mut at, mut own) = (vec![0; s.verts.len()], vec![true; s.verts.len()]);
        for &(i, shell, j) in &s.ext {
            own[i as usize] = false;
            at[i as usize] = out.at[shell][j as usize];
        }
        for (i, v) in s.verts.iter().enumerate().filter(|(i, _)| own[*i]) {
            at[i] = out.verts.len() as u32;
            out.verts.push(*v);
        }
        for f in s.faces.iter() {
            out.faces.push(f.iter().map(|&v| at[v as usize]));
        }
        out.uv.extend_from_slice(&s.uv);
        out.face_mat.resize(out.faces.len(), s.material);
        out.at.push(at);
        out.own.push(own);
    }
    out
}

/// The triangles of a face, fanned from its first corner.
pub fn fan(f: &[u32]) -> impl Iterator<Item = [u32; 3]> + '_ {
    (1..f.len() - 1).map(|i| [f[0], f[i], f[i + 1]])
}

/// Smooth normals, every fanned triangle by its area.
pub fn vertex_normals(verts: &[DVec3], faces: &Faces) -> Vec<DVec3> {
    let mut out = vec![DVec3::ZERO; verts.len()];
    for t in faces.iter().flat_map(fan) {
        let [a, b, c] = t.map(|v| verts[v as usize]);
        let n = (b - a).cross(c - a);
        t.iter().for_each(|&v| out[v as usize] += n);
    }
    out.iter_mut().for_each(|n| *n = unit(*n));
    out
}

/// The vertices of a mesh's one open boundary, in order round it along the faces' own edges.
pub fn open_loop(faces: &Faces) -> Result<Vec<u32>> {
    let mut open: HashMap<(u32, u32), i32> = HashMap::with_capacity(faces.flat.len());
    for (a, b) in faces.directed_edges() {
        *open.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
    }
    let mut next: HashMap<u32, u32> = HashMap::new();
    for ((lo, hi), n) in open.into_iter().filter(|e| e.1 != 0) {
        let (a, b) = if n > 0 { (lo, hi) } else { (hi, lo) };
        ensure!(next.insert(a, b).is_none(), "the mesh's open boundary is not a simple loop");
    }
    let Some(&start) = next.keys().min() else { bail!("the mesh is closed: it needs one open boundary, its seam") };
    let mut out = vec![start];
    loop {
        match next.get(&out[out.len() - 1]) {
            Some(&v) if v == start => break,
            Some(&v) if out.len() < next.len() => out.push(v),
            _ => bail!("the mesh's open boundary is not a simple loop"),
        }
    }
    ensure!(out.len() == next.len(), "the mesh has more than one open boundary: it may only be open at its seam");
    Ok(out)
}

/// Where a ray meets a triangle.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f64,
    pub tri: usize,
    /// The triangle's corners' shares of the point.
    pub at: [f64; 3],
}

/// The nearest triangle on the ray `from + t dir`; `slack` widens the triangles by that share and keeps the ray's start clear.
pub fn raycast(from: DVec3, dir: DVec3, verts: &[DVec3], tris: &[[u32; 3]], slack: f64) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    for (tri, t) in tris.iter().enumerate() {
        let [a, b, c] = t.map(|v| verts[v as usize]);
        let (e1, e2) = (b - a, c - a);
        let p = dir.cross(e2);
        let det = e1.dot(p);
        if det.abs() <= 1e-14 {
            continue;
        }
        let s = from - a;
        let u = s.dot(p) / det;
        if u < -slack || u > 1.0 + slack {
            continue;
        }
        let q = s.cross(e1);
        let v = dir.dot(q) / det;
        let t = e2.dot(q) / det;
        if v >= -slack && u + v <= 1.0 + slack && t > slack && best.is_none_or(|b| t < b.t) {
            best = Some(Hit { t, tri, at: [1.0 - u - v, u, v] });
        }
    }
    best
}

pub fn hit_first(from: DVec3, dir: DVec3, verts: &[DVec3], tris: &[[u32; 3]]) -> Option<Hit> {
    raycast(from, dir, verts, tris, 0.0)
}
