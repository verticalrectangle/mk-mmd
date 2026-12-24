//! The exact search (`clip`): the least depth inside a perspective view, the least distance inside a
//! fisheye's cone, of objects given as boxes in their own frames, their triangles read only when their boxes come
//! nearer than what was found. Each function is the numpy one of the same name for one item, in numpy's order of
//! arithmetic (the module's doc).

use super::{Cone, TOL, View, nmax, nmin};
use crate::math::{DMat4, DVec3};
use anyhow::{Result, bail};
use std::cmp::Ordering;

/// A box's corners, from lo (0) to hi (1) on each axis: corner i is ((i & 1), (i >> 1) & 1, (i >> 2) & 1).
pub const CORNERS: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

/// A box's faces, two triangles each, as corner indices.
pub const BOX_TRIS: [[usize; 3]; 12] = [
    [0, 2, 6],
    [0, 6, 4],
    [1, 3, 7],
    [1, 7, 5],
    [0, 1, 5],
    [0, 5, 4],
    [2, 3, 7],
    [2, 7, 6],
    [0, 1, 3],
    [0, 3, 2],
    [4, 5, 7],
    [4, 7, 6],
];

/// The affine part of a 4x4 matrix by rows, for the two ways numpy takes points through one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Affine {
    r: [[f64; 3]; 3],
    t: [f64; 3],
}

impl Affine {
    pub(crate) fn of(m: &DMat4) -> Affine {
        let c = [m.x_axis, m.y_axis, m.z_axis, m.w_axis];
        Affine {
            r: [[c[0].x, c[1].x, c[2].x], [c[0].y, c[1].y, c[2].y], [c[0].z, c[1].z, c[2].z]],
            t: [c[3].x, c[3].y, c[3].z],
        }
    }

    /// `V @ R.T + t` (a vertex to the camera's axes): OpenBLAS's fused multiply-adds along the row, then the
    /// translation.
    #[inline(always)]
    pub(crate) fn vertex(&self, v: DVec3) -> [f64; 3] {
        let r = &self.r;
        [
            v.z.mul_add(r[0][2], v.y.mul_add(r[0][1], v.x * r[0][0])) + self.t[0],
            v.z.mul_add(r[1][2], v.y.mul_add(r[1][1], v.x * r[1][0])) + self.t[1],
            v.z.mul_add(r[2][2], v.y.mul_add(r[2][1], v.x * r[2][0])) + self.t[2],
        ]
    }

    /// `einsum("kij,kcj->kci", M[:, :3, :3], C) + M[:, None, :3, 3]` (a box's corner): numpy sums the three products
    /// as (p0 + p2) + p1.
    #[inline(always)]
    pub(crate) fn corner(&self, c: [f64; 3]) -> [f64; 3] {
        let r = &self.r;
        let row = |i: usize| ((r[i][0] * c[0] + r[i][2] * c[2]) + r[i][1] * c[1]) + self.t[i];
        [row(0), row(1), row(2)]
    }

    /// A box's eight corners through it (`lo + CORNERS * (hi - lo)`, then `corner`).
    #[inline(always)]
    pub(crate) fn box_corners(&self, lo: DVec3, hi: DVec3) -> [[f64; 3]; 8] {
        let (lo, d) = ([lo.x, lo.y, lo.z], [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z]);
        // loops, not closures, all through the search: a closure is compiled without the caller's processor features
        let mut out = [[0.0; 3]; 8];
        for (o, f) in out.iter_mut().zip(&CORNERS) {
            *o = self.corner([lo[0] + f[0] * d[0], lo[1] + f[1] * d[1], lo[2] + f[2] * d[2]]);
        }
        out
    }
}

#[inline(always)]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// numpy's `np.cross`.
#[inline(always)]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// `(a * b).sum(-1)` of three.
#[inline(always)]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// `np.linalg.norm` of three.
#[inline(always)]
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// The order numpy's `argsort(kind="stable")` gives: ascending, ties in index order, NaN last.
fn sort_key(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).unwrap(),
        (a, b) => a.cmp(&b),
    }
}

/// The places in `v` of what is not over `best`, the least first, of two equal the first (`pairs` a buffer).
fn nearer(v: &[f64], best: f64, pairs: &mut Vec<(f64, u32)>, out: &mut Vec<u32>) {
    pairs.clear();
    for (i, &x) in v.iter().enumerate() {
        if x < best || x == best && best < f64::INFINITY {
            pairs.push((x, i as u32));
        }
    }
    pairs.sort_unstable_by(|a, b| sort_key(a.0, b.0).then(a.1.cmp(&b.1)));
    out.clear();
    out.extend(pairs.iter().map(|p| p.1));
}

/// The least depth inside `view` of a triangle (its corners in the camera's axes), inf where none of it is inside:
/// the least depth of the triangle clipped to the view is at a corner of the clipped polygon, which is a corner of the
/// triangle inside the view, a point where an edge crosses a side inside the other sides, or a point where an edge of
/// the view passes through the triangle (only a triangle that crosses a side is clipped).
pub fn tri_depth(t: &[[f64; 3]; 3], view: &View) -> f64 {
    tri_depth_sided(t, &[view.sides(t[0]), view.sides(t[1]), view.sides(t[2])], view)
}

/// `tri_depth` with the corners' sides (`View::sides`) given.
#[inline(always)]
fn tri_depth_sided(t: &[[f64; 3]; 3], s: &[[f64; 4]; 3], view: &View) -> f64 {
    let mut best = f64::INFINITY;
    let mut all_in = true;
    let mut any_in = [false; 4];
    for c in 0..3 {
        let mut corner_in = true;
        for j in 0..4 {
            let inside = s[c][j] >= -TOL;
            corner_in &= inside;
            any_in[j] |= inside;
        }
        best = nmin(best, if corner_in { -t[c][2] } else { f64::INFINITY });
        all_in &= corner_in;
    }
    if all_in || !(any_in[0] && any_in[1] && any_in[2] && any_in[3]) {
        return best;
    }
    let mut d = f64::INFINITY;
    for e in 0..3 {
        let (a, b, sa, sb) = (t[e], t[(e + 1) % 3], s[e], s[(e + 1) % 3]);
        let ab = sub(b, a);
        for j in 0..4 {
            if sa[j] * sb[j] < 0.0 {
                let w = sa[j] / (sa[j] - sb[j]);
                let p = [a[0] + w * ab[0], a[1] + w * ab[1], a[2] + w * ab[2]];
                let ps = view.sides(p);
                if ps[0] >= -TOL && ps[1] >= -TOL && ps[2] >= -TOL && ps[3] >= -TOL {
                    d = nmin(d, -p[2]);
                }
            }
        }
    }
    // Moller-Trumbore from the camera, along each edge of the view.
    let (e1, e2, tv) = (sub(t[1], t[0]), sub(t[2], t[0]), [-t[0][0], -t[0][1], -t[0][2]]);
    let qv = cross(tv, e1);
    let sq = dot(e2, qv);
    let mut hit = f64::INFINITY;
    for r in view.rays() {
        let pv = cross(r, e2);
        let det = dot(e1, pv);
        let live = det.abs() > 1e-15;
        let inv = 1.0 / if live { det } else { 1.0 };
        let u = dot(tv, pv) * inv;
        let v = dot(r, qv) * inv;
        let s = sq * inv;
        let on = live && u >= -TOL && v >= -TOL && u + v <= 1.0 + TOL && s > 0.0;
        hit = nmin(hit, if on { s } else { f64::INFINITY });
    }
    nmin(best, nmin(d, hit))
}

#[inline(always)]
fn box_depth_at(lo: DVec3, hi: DVec3, a: &Affine, o: DVec3, view: &View) -> f64 {
    let c = a.box_corners(lo, hi);
    let mut s = [[0.0; 4]; 8];
    for (s, c) in s.iter_mut().zip(&c) {
        *s = view.sides(*c);
    }
    let mut d = f64::INFINITY;
    for [i, j, k] in BOX_TRIS {
        d = nmin(d, tri_depth_sided(&[c[i], c[j], c[k]], &[s[i], s[j], s[k]], view));
    }
    let inside = o.x >= lo.x - TOL
        && o.x <= hi.x + TOL
        && o.y >= lo.y - TOL
        && o.y <= hi.y + TOL
        && o.z >= lo.z - TOL
        && o.z <= hi.z + TOL;
    if inside { 0.0 } else { d }
}

/// The least depth inside `view` of the box [lo, hi] (in its own frame; `m` that frame to the camera's axes): 0 with
/// the camera inside the box (so it starts at the nearest), inf where the box is outside the view.
pub fn box_depth(lo: DVec3, hi: DVec3, m: &DMat4, view: &View) -> f64 {
    box_depth_at(lo, hi, &Affine::of(m), m.inverse().w_axis.truncate(), view)
}

#[inline(always)]
fn corner_bound_at(lo: DVec3, hi: DVec3, a: &Affine, view: &View) -> f64 {
    let c = a.box_corners(lo, hi);
    let mut out = [true; 4];
    let mut z = f64::NEG_INFINITY;
    for (n, p) in c.iter().enumerate() {
        let s = view.sides(*p);
        for j in 0..4 {
            out[j] &= s[j] < -TOL;
        }
        z = if n == 0 { p[2] } else { nmax(z, p[2]) };
    }
    if out[0] || out[1] || out[2] || out[3] { f64::INFINITY } else { nmax(-z, 0.0) }
}

/// A lower bound of the depth inside `view` of the box [lo, hi] (`m` as in `box_depth`): inf for a box wholly outside
/// one side, else the depth of its nearest corner (0 behind the camera). A box's least depth is at a corner, so
/// nothing of it inside the view is nearer.
pub fn corner_bounds(lo: DVec3, hi: DVec3, m: &DMat4, view: &View) -> f64 {
    corner_bound_at(lo, hi, &Affine::of(m), view)
}

/// Triangle indices grouped in chunks of at most `size` nearby ones: their `centres` split at the median of their
/// longest extent until each part is small enough. The chunks in `clip.chunks`' order, as ranges of
/// `idx`, the triangles of one in no order.
pub fn chunks(centres: &[[f64; 3]], size: usize, idx: &mut Vec<u32>, out: &mut Vec<(u32, u32)>) {
    idx.clear();
    idx.extend(0..centres.len() as u32);
    out.clear();
    let mut todo = vec![(0usize, centres.len())];
    while let Some((s, e)) = todo.pop() {
        if e - s <= size {
            if e > s {
                out.push((s as u32, e as u32));
            }
            continue;
        }
        let part = &mut idx[s..e];
        let (mut lo, mut hi) = (centres[part[0] as usize], centres[part[0] as usize]);
        for &i in &part[1..] {
            let c = centres[i as usize];
            for a in 0..3 {
                lo[a] = nmin(lo[a], c[a]);
                hi[a] = nmax(hi[a], c[a]);
            }
        }
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let mut ax = 0;
        for a in 1..3 {
            if ext[a] > ext[ax] || (ext[a].is_nan() && !ext[ax].is_nan()) {
                ax = a;
            }
        }
        let half = (e - s) / 2;
        part.select_nth_unstable_by(half, |&a, &b| sort_key(centres[a as usize][ax], centres[b as usize][ax]).then(a.cmp(&b)));
        let mid = s + half;
        todo.push((s, mid));
        todo.push((mid, e));
    }
}

/// An object's triangles in chunks of nearby ones (`clip.Piece`), made from the vertices it is first seen
/// with; [`Piece::boxes`] the chunks' boxes for its vertices on any frame, so a deforming object keeps its chunks while
/// it moves.
#[derive(Clone, Debug)]
pub struct Piece {
    /// Its triangles (indices into its vertices).
    pub tris: Vec<[u32; 3]>,
    /// Chunk c's triangles are `order[start[c]..start[c + 1]]`.
    pub order: Vec<u32>,
    pub start: Vec<u32>,
    /// Chunk c's vertices (`np.unique` of its triangles') are `at[vstart[c]..vstart[c + 1]]`.
    pub at: Vec<u32>,
    pub vstart: Vec<u32>,
    /// How many vertices it was made over (its vertices on any frame are as many).
    pub verts: usize,
}

impl Piece {
    /// The piece of triangles `tris` over vertices `verts` in chunks of at most `size`; an `Err` for a triangle that
    /// names a vertex past `verts`.
    pub fn new(verts: &[DVec3], tris: &[[u32; 3]], size: usize) -> Result<Piece> {
        let n = verts.len();
        if let Some(t) = tris.iter().find(|t| t.iter().any(|&v| v as usize >= n)) {
            bail!("clip: a triangle {t:?} names a vertex past the {n} given");
        }
        let centres: Vec<[f64; 3]> = tris
            .iter()
            .map(|t| {
                let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
                [((a.x + b.x) + c.x) / 3.0, ((a.y + b.y) + c.y) / 3.0, ((a.z + b.z) + c.z) / 3.0]
            })
            .collect();
        let (mut idx, mut parts) = (Vec::new(), Vec::new());
        chunks(&centres, size, &mut idx, &mut parts);
        Ok(Piece::of(tris, n, &idx, &parts))
    }

    /// The piece of triangles that lie next to one another as they come (a cable's, ring after ring), without looking where
    /// they are: it holds for any `verts` vertices.
    pub fn in_order(verts: usize, tris: &[[u32; 3]], size: usize) -> Result<Piece> {
        if tris.as_flattened().iter().any(|&v| v as usize >= verts) {
            bail!("clip: a triangle names a vertex past the {verts} given");
        }
        let idx: Vec<u32> = (0..tris.len() as u32).collect();
        let parts: Vec<(u32, u32)> = (0..idx.len()).step_by(size).map(|s| (s as u32, (s + size).min(idx.len()) as u32)).collect();
        Ok(Piece::of(tris, verts, &idx, &parts))
    }

    fn of(tris: &[[u32; 3]], n: usize, idx: &[u32], parts: &[(u32, u32)]) -> Piece {
        let mut order = Vec::with_capacity(tris.len());
        let mut start = vec![0u32];
        let (mut at, mut vstart) = (Vec::new(), vec![0u32]);
        let mut seen = Vec::new();
        for &(s, e) in parts {
            let c = &idx[s as usize..e as usize];
            order.extend_from_slice(c);
            start.push(order.len() as u32);
            seen.clear();
            seen.extend(c.iter().flat_map(|&t| tris[t as usize]));
            seen.sort_unstable();
            seen.dedup();
            at.extend_from_slice(&seen);
            vstart.push(at.len() as u32);
        }
        Piece { tris: tris.to_vec(), order, start, at, vstart, verts: n }
    }

    /// How many chunks.
    pub fn len(&self) -> usize {
        self.start.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The chunks' boxes (lo, hi) for vertex positions `verts`, into `out`; an `Err` for other than as many vertices as
    /// it was made over.
    pub fn boxes(&self, verts: &[DVec3], out: &mut Vec<[DVec3; 2]>) -> Result<()> {
        if verts.len() != self.verts {
            bail!("clip: a piece made over {} vertices is given {}", self.verts, verts.len());
        }
        out.clear();
        for c in 0..self.len() {
            let vs = self.chunk_verts(c);
            let (mut lo, mut hi) = (verts[vs[0] as usize], verts[vs[0] as usize]);
            for &v in &vs[1..] {
                let p = verts[v as usize];
                lo = lo.min(p);
                hi = hi.max(p);
            }
            out.push([lo, hi]);
        }
        Ok(())
    }

    /// Chunk c's triangles.
    #[inline]
    pub fn chunk(&self, c: usize) -> &[u32] {
        &self.order[self.start[c] as usize..self.start[c + 1] as usize]
    }

    /// Chunk c's vertices.
    #[inline]
    pub fn chunk_verts(&self, c: usize) -> &[u32] {
        &self.at[self.vstart[c] as usize..self.vstart[c + 1] as usize]
    }
}

/// An object as the search takes it: its box [lo, hi] in its own frame, `m` that frame to the camera's axes.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub lo: DVec3,
    pub hi: DVec3,
    pub m: DMat4,
}

/// An object's triangles when the search wants them: its piece, its vertices (its own frame) and its chunks' boxes for
/// them (`Piece::boxes`).
pub struct Mesh<'a> {
    pub piece: &'a Piece,
    pub verts: &'a [DVec3],
    pub boxes: &'a [[DVec3; 2]],
}

/// The objects' triangles on demand (`least_depth_of`'s `pieces`): `get(i)` is object i's `Mesh`, None for an object
/// that only has its box (taken as solid). Asked only for objects whose box comes nearer than what was found.
pub trait Pieces {
    fn get(&mut self, i: usize) -> Result<Option<Mesh<'_>>>;
}

/// The search's buffers, kept between calls so a search allocates nothing once warm.
#[derive(Default)]
pub struct Scratch {
    b0: Vec<f64>,
    order: Vec<u32>,
    b1: Vec<f64>,
    order1: Vec<u32>,
    /// An object's vertices in the camera's axes and their sides, made chunk by chunk as the chunks are taken (a
    /// vertex comes out the same each time it is made: the triangles' corners are numpy's `V[F] @ R.T + t`).
    at: Vec<[f64; 3]>,
    sides: Vec<[f64; 4]>,
    pairs: Vec<(f64, u32)>,
}

/// Which search: a perspective view's depths or a fisheye's distances.
trait Sight {
    /// Whether `tri` reads the corners' sides.
    const SIDES: bool;
    fn bound(&self, lo: DVec3, hi: DVec3, a: &Affine) -> f64;
    fn solid(&self, i: usize, b0: f64, item: &Item, a: &Affine) -> f64;
    /// A lower bound of what a box holds, closer than `bound` (`eye`: the camera in the box's frame).
    fn reach(&self, lo: DVec3, hi: DVec3, eye: DVec3, a: &Affine) -> f64;
    fn sides(&self, p: [f64; 3]) -> [f64; 4];
    fn tri(&self, t: &[[f64; 3]; 3], s: &[[f64; 4]; 3]) -> f64;
}

impl Sight for View {
    const SIDES: bool = true;
    #[inline(always)]
    fn bound(&self, lo: DVec3, hi: DVec3, a: &Affine) -> f64 {
        corner_bound_at(lo, hi, a, self)
    }
    #[inline(always)]
    fn solid(&self, _: usize, _: f64, item: &Item, a: &Affine) -> f64 {
        box_depth_at(item.lo, item.hi, a, item.m.inverse().w_axis.truncate(), self)
    }
    #[inline(always)]
    fn reach(&self, lo: DVec3, hi: DVec3, eye: DVec3, a: &Affine) -> f64 {
        // what of the box is in the view, less the rounding of a triangle's own depth
        box_depth_at(lo, hi, a, eye, self) * (1.0 - 1e-9) - 1e-9
    }
    #[inline(always)]
    fn sides(&self, p: [f64; 3]) -> [f64; 4] {
        View::sides(self, p)
    }
    #[inline(always)]
    fn tri(&self, t: &[[f64; 3]; 3], s: &[[f64; 4]; 3]) -> f64 {
        tri_depth_sided(t, s, self)
    }
}

impl Sight for Cone {
    const SIDES: bool = false;
    #[inline(always)]
    fn bound(&self, lo: DVec3, hi: DVec3, a: &Affine) -> f64 {
        sphere_bound_at(lo, hi, a, self)
    }
    #[inline(always)]
    fn solid(&self, _: usize, b0: f64, _: &Item, _: &Affine) -> f64 {
        b0
    }
    fn reach(&self, _: DVec3, _: DVec3, _: DVec3, _: &Affine) -> f64 {
        0.0
    }
    fn sides(&self, _: [f64; 3]) -> [f64; 4] {
        [0.0; 4]
    }
    #[inline(always)]
    fn tri(&self, t: &[[f64; 3]; 3], _: &[[f64; 4]; 3]) -> f64 {
        tri_distance(t, self)
    }
}

/// A triangle that was the nearest before: the object's place among the items, its place in the object's piece.
pub type Seed = Option<(usize, u32)>;

/// Whether what cannot be nearer than `x` need not be looked at; `first`: of two as near it is the one to name.
#[inline(always)]
fn past(x: f64, best: f64, first: bool) -> bool {
    x > best || x == best && !first
}

/// Of two objects as near as each other the one whose box is nearer is named, then the earlier one, whatever `seed` was
/// tried first: the seed hangs on which thread did the frame before.
///
/// [`least_of`]'s body, inlined into a version with fused multiply-adds as instructions and one without.
#[inline(always)]
fn search<S: Sight>(items: &[Item], pieces: &mut dyn Pieces, sight: &S, sc: &mut Scratch, seed: Seed) -> Result<(f64, Seed, Option<usize>)> {
    let Scratch { b0, order, b1, order1, at: vat, sides: vsides, pairs } = sc;
    b0.clear();
    b0.reserve(items.len());
    for it in items {
        b0.push(sight.bound(it.lo, it.hi, &Affine::of(&it.m)));
    }
    let (mut best, mut at, mut tri) = (f64::INFINITY, None, None);
    // what was the nearest is as near as it is now: most of the rest is then seen to be farther without being read
    if let Some((i, t)) = seed
        && b0[i] < best
        && let Some(mesh) = pieces.get(i)?
        && let Some(&t3) = mesh.piece.tris.get(t as usize)
    {
        let a = Affine::of(&items[i].m);
        let p = t3.map(|v| a.vertex(mesh.verts[v as usize]));
        let d = sight.tri(&p, &p.map(|p| sight.sides(p)));
        if d < best {
            (best, at, tri) = (d, Some(i), Some((i, t)));
        }
    }
    nearer(b0, best, pairs, order);
    for &i in order.iter() {
        let i = i as usize;
        let mut first = at.is_some_and(|k: usize| (b0[i], i) < (b0[k], k));
        if past(b0[i], best, first) {
            break;
        }
        let item = &items[i];
        let a = Affine::of(&item.m);
        let Some(mesh) = pieces.get(i)? else {
            let d = sight.solid(i, b0[i], item, &a);
            if !past(d, best, first) {
                (best, at, tri) = (d, Some(i), None);
            }
            continue;
        };
        if mesh.boxes.len() != mesh.piece.len() || mesh.verts.len() != mesh.piece.verts {
            bail!(
                "clip: object {i}'s piece of {} chunks over {} vertices is given {} boxes and {} vertices",
                mesh.piece.len(),
                mesh.piece.verts,
                mesh.boxes.len(),
                mesh.verts.len()
            );
        }
        if vat.len() < mesh.verts.len() {
            vat.resize(mesh.verts.len(), [0.0; 3]);
        }
        if S::SIDES && vsides.len() < mesh.verts.len() {
            vsides.resize(mesh.verts.len(), [0.0; 4]);
        }
        b1.clear();
        b1.reserve(mesh.boxes.len());
        for [lo, hi] in mesh.boxes {
            b1.push(sight.bound(*lo, *hi, &a));
        }
        nearer(b1, best, pairs, order1);
        let eye = item.m.inverse().w_axis.truncate();
        for &c in order1.iter() {
            let c = c as usize;
            if past(b1[c], best, first) {
                break;
            }
            let [lo, hi] = mesh.boxes[c];
            if past(sight.reach(lo, hi, eye, &a), best, first) {
                continue;
            }
            for &v in mesh.piece.chunk_verts(c) {
                let p = a.vertex(mesh.verts[v as usize]);
                vat[v as usize] = p;
                if S::SIDES {
                    vsides[v as usize] = sight.sides(p);
                }
            }
            for &t in mesh.piece.chunk(c) {
                let [p, q, r] = mesh.piece.tris[t as usize].map(|v| v as usize);
                let s = if S::SIDES { [vsides[p], vsides[q], vsides[r]] } else { [[0.0; 4]; 3] };
                let d = sight.tri(&[vat[p], vat[q], vat[r]], &s);
                if !past(d, best, first) {
                    (best, at, tri, first) = (d, Some(i), Some((i, t)), false);
                }
            }
        }
    }
    Ok((best, tri, at))
}

/// # Safety
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn search_fused<S: Sight>(items: &[Item], pieces: &mut dyn Pieces, sight: &S, sc: &mut Scratch, seed: Seed) -> Result<(f64, Seed, Option<usize>)> {
    search(items, pieces, sight, sc, seed)
}

fn least_of<S: Sight>(items: &[Item], pieces: &mut dyn Pieces, sight: &S, sc: &mut Scratch, seed: Seed) -> Result<(f64, Seed, Option<usize>)> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: just asked of the processor
        return unsafe { search_fused(items, pieces, sight, sc, seed) };
    }
    search(items, pieces, sight, sc, seed)
}

/// The least depth (m) of the geometry of `items` inside `view`, inf when there is none, the triangle it is the depth of
/// (none: a box) and its object. Objects and their chunks are taken nearest corner first until none left can be nearer;
/// the depth is the least over every triangle (a box for an object without a piece) of every object. `seed`: a triangle
/// that is likely near, tried first.
pub fn least_depth_of(items: &[Item], pieces: &mut dyn Pieces, view: &View, sc: &mut Scratch, seed: Seed) -> Result<(f64, Seed, Option<usize>)> {
    least_of(items, pieces, view, sc, seed)
}

/// Whether a sphere (centre `c` in the camera's axes, radius `rho`) reaches into `cone`: one round the camera always
/// does; else its centre's angle off the axis less its angular radius is within the cone.
fn reaches(c: [f64; 3], rho: f64, cone: &Cone) -> bool {
    let d = norm(c);
    if cone.half >= std::f64::consts::PI || d <= rho {
        return true;
    }
    let dd = nmax(d, 1e-300);
    let off = nmin(nmax(-c[2] / dd, -1.0), 1.0).acos();
    let spread = nmin(nmax(rho / dd, 0.0), 1.0).asin();
    off - spread <= cone.half
}

#[inline(always)]
fn sphere_bound_at(lo: DVec3, hi: DVec3, a: &Affine, cone: &Cone) -> f64 {
    let p = a.box_corners(lo, hi);
    let mut s = p[0];
    for q in &p[1..] {
        s = [s[0] + q[0], s[1] + q[1], s[2] + q[2]];
    }
    let c = [s[0] / 8.0, s[1] / 8.0, s[2] / 8.0];
    let mut rho = norm(sub(p[0], c));
    for q in &p[1..] {
        rho = nmax(rho, norm(sub(*q, c)));
    }
    if reaches(c, rho, cone) { nmax(norm(c) - rho, 0.0) } else { f64::INFINITY }
}

/// A lower bound of the distance from the camera of what of the box [lo, hi] (`m` as in `box_depth`) lies inside
/// `cone`: inf for a box whose bounding sphere (round its corners' mean) stays outside the cone, else the distance to
/// that sphere (0 with the camera inside it).
pub fn sphere_bounds(lo: DVec3, hi: DVec3, m: &DMat4, cone: &Cone) -> f64 {
    sphere_bound_at(lo, hi, &Affine::of(m), cone)
}

/// Distance from the origin to the segment a-b.
fn segment(a: [f64; 3], b: [f64; 3]) -> f64 {
    let e = sub(b, a);
    let t = nmin(nmax(-dot(a, e) / nmax(dot(e, e), 1e-300), 0.0), 1.0);
    norm([a[0] + t * e[0], a[1] + t * e[1], a[2] + t * e[2]])
}

/// The distance from the camera of a triangle (its corners in the camera's axes) that may reach into `cone` (its
/// bounding sphere round its corners' mean does; inf for the others): its nearest point, never farther than its
/// nearest point inside the cone.
pub fn tri_distance(t: &[[f64; 3]; 3], cone: &Cone) -> f64 {
    let [a, b, c] = *t;
    let m = [((a[0] + b[0]) + c[0]) / 3.0, ((a[1] + b[1]) + c[1]) / 3.0, ((a[2] + b[2]) + c[2]) / 3.0];
    let rho = nmax(nmax(norm(sub(a, m)), norm(sub(b, m))), norm(sub(c, m)));
    if !reaches(m, rho, cone) {
        return f64::INFINITY;
    }
    let n = cross(sub(b, a), sub(c, a));
    let nn = dot(n, n);
    let flat = nn > 1e-24;
    let an = dot(a, n);
    let k = an / if flat { nn } else { 1.0 };
    let q = [n[0] * k, n[1] * k, n[2] * k];
    let mut inside = flat;
    for (p0, p1) in [(a, b), (b, c), (c, a)] {
        inside &= dot(cross(sub(p1, p0), sub(q, p0)), n) >= 0.0;
    }
    let plane = if inside { an.abs() / (if flat { nn } else { 1.0 }).sqrt() } else { f64::INFINITY };
    nmin(nmin(nmin(plane, segment(a, b)), segment(b, c)), segment(c, a))
}

/// `least_depth_of` for a fisheye: the least distance (m) from the camera of the geometry of `items` that may lie
/// inside `cone`, inf when there is none, and whose. An object that only has its box counts with its bounding sphere's
/// distance.
pub fn least_distance_of(items: &[Item], pieces: &mut dyn Pieces, cone: &Cone, sc: &mut Scratch, seed: Seed) -> Result<(f64, Seed, Option<usize>)> {
    least_of(items, pieces, cone, sc, seed)
}
