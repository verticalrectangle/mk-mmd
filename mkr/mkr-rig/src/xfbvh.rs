//! `mathutils.bvhtree.BVHTree` (`FromPolygons`) and `mathutils.kdtree.KDTree` with Blender's answers, bit for bit:
//! the same tree, the same 32-bit arithmetic, so the same hit, the same index on ties, the same location, normal and
//! distance. Everything here was learned from Blender 4.2's numbers (recorded seeded cases, the native build's
//! `tests/data/scn_xf_bvh*.json`), not from its source.
//!
//! The BVH (`Bvh`):
//! - a polygon of more than three corners is cut by ear clipping in its plane (`fill`); a leaf is a triangle, in
//!   polygon order; the index answered is the polygon's; its normal is the polygon's (a triangle: `(v0 - v1) x
//!   (v1 - v2)`; more corners: Newell's sum from (last, first)), normalised as `n * (1 / sqrt(x² + y² + z²))`;
//! - a leaf's box is its triangle's, widened by `max(epsilon, FLT_EPSILON)` (in 32 bits: the widening rounds away
//!   where the coordinate is large); the tree is an implicit 4-ary heap of `max(1, (n + 1) / 3)` branches (branch b's
//!   children are 4b + 1 .. 4b + 4; one past the last branch they are leaf slots; the last branch holds what is left
//!   over); each branch splits its leaves along the longest extent of its box (`x > y ? (x > z ? x : z) : (y > z ?
//!   y : z)`) by the leaf boxes' upper bound, with a median-of-three quickselect per child boundary (`nth_element`);
//! - `ray_cast`: the direction normalised as above; the watertight test in 32 bits (`ray_triangle`); the children
//!   visited forward when the direction is positive along the branch's axis, backward otherwise; a box is skipped
//!   when it does not reach nearer than the best hit (`box_enter`, where a far slab of 0 · ∞ = NaN fails it); the
//!   first hit at the least distance wins;
//! - `find_nearest`: the closest point of a triangle by its regions (`closest_on_triangle`), the distance `sqrt` of
//!   the squared distance; the children forward when the point is at or below the first child's box along the
//!   branch's axis, backward otherwise; a box (or leaf) visited only when its squared distance is below the best;
//!   the first at the least distance wins; `find_nearest_range`: every triangle within, in tree order.
//!
//! The KD tree (`Kd`): the median of each range (`n / 2`) by a right-pivot quickselect along x, y, z in turn;
//! `find_n` walks it with an explicit stack (the near side pushed last), keeping the n nearest (a later one of
//! equal distance after the earlier); `find_range` collects in stack order and sorts stably by distance.

use anyhow::{Result, ensure};
use rayon::prelude::*;

pub type V3 = [f32; 3];

const FLT_EPSILON: f32 = 1.192_092_9e-7;
pub const FLT_MAX: f32 = f32::MAX;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn madd(a: V3, b: V3, t: f32) -> V3 {
    [a[0] + b[0] * t, a[1] + b[1] * t, a[2] + b[2] * t]
}

/// `normalize_v3`: `n * (1 / sqrt(n · n))`, zero when the squared length is at most 1e-35.
pub fn normalized(n: V3) -> V3 {
    let s = dot(n, n);
    if s <= 1.0e-35 {
        return [0.0; 3];
    }
    let k = 1.0 / s.sqrt();
    [n[0] * k, n[1] * k, n[2] * k]
}

fn tri_normal(a: V3, b: V3, c: V3) -> V3 {
    let n1 = sub(a, b);
    let n2 = sub(b, c);
    normalized([n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]])
}

fn newell(p: &[V3]) -> V3 {
    let mut n = [0.0f32; 3];
    let mut pr = p[p.len() - 1];
    for &cu in p {
        n[0] += (pr[1] - cu[1]) * (pr[2] + cu[2]);
        n[1] += (pr[2] - cu[2]) * (pr[0] + cu[0]);
        n[2] += (pr[0] - cu[0]) * (pr[1] + cu[1]);
        pr = cu;
    }
    normalized(n)
}

/// A polygon's triangles (corner indices into `p`) as Blender cuts them: ears clipped in the polygon's plane, an ear
/// a convex tip with no reflex corner inside (edges included), the search starting at corner 0 going forward and,
/// after each cut, turning round and starting two corners on from the cut tip (every quad, 333 of 360 random
/// non-planar star-shaped 5- to 8-gons; a planar polygon's hits do not depend on the cut).
fn fill(p: &[[f64; 3]], out: &mut Vec<[usize; 3]>) {
    let m = p.len();
    let mut n = [0.0f64; 3];
    for i in 0..m {
        let (a, b) = (p[i], p[(i + 1) % m]);
        n[0] += a[1] * b[2] - a[2] * b[1];
        n[1] += a[2] * b[0] - a[0] * b[2];
        n[2] += a[0] * b[1] - a[1] * b[0];
    }
    let ln = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if ln == 0.0 {
        for i in 1..m - 1 {
            out.push([0, i, i + 1]);
        }
        return;
    }
    let n = [n[0] / ln, n[1] / ln, n[2] / ln];
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let cr = |x: [f64; 3], y: [f64; 3]| [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
    let mut u = cr(n, a);
    let lu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    u = [u[0] / lu, u[1] / lu, u[2] / lu];
    let v = cr(n, u);
    let xy: Vec<[f64; 2]> = p
        .iter()
        .map(|q| [q[0] * u[0] + q[1] * u[1] + q[2] * u[2], q[0] * v[0] + q[1] * v[1] + q[2] * v[2]])
        .collect();
    let area = |i: usize, j: usize, k: usize| {
        let (a, b, c) = (xy[i], xy[j], xy[k]);
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut idx: Vec<usize> = (0..m).collect();
    let ear = |idx: &[usize], t: usize| {
        let m = idx.len();
        let (a, b, c) = (idx[(t + m - 1) % m], idx[t], idx[(t + 1) % m]);
        if area(a, b, c) <= 0.0 {
            return false;
        }
        for q in 0..m {
            let j = idx[q];
            if j == a || j == b || j == c || area(idx[(q + m - 1) % m], j, idx[(q + 1) % m]) > 0.0 {
                continue;
            }
            if area(a, b, j) >= 0.0 && area(b, c, j) >= 0.0 && area(c, a, j) >= 0.0 {
                return false;
            }
        }
        true
    };
    let (mut start, mut step) = (0usize, 1isize);
    while idx.len() > 3 {
        let m = idx.len();
        let t = (0..m)
            .map(|k| ((start as isize + step * k as isize).rem_euclid(m as isize)) as usize)
            .find(|&i| ear(&idx, i))
            .unwrap_or(start);
        out.push([idx[(t + m - 1) % m], idx[t], idx[(t + 1) % m]]);
        idx.remove(t);
        step = -step;
        start = (t + 1) % idx.len();
    }
    out.push([idx[0], idx[1], idx[2]]);
}

#[derive(Clone, Copy, Debug)]
struct Node {
    lo: V3,
    hi: V3,
    axis: u8,
    count: u8,
    /// `>= 0`: a branch; `< 0`: leaf (triangle) `-k - 1`.
    kids: [i32; 4],
}

/// What a query answers (Blender's `(location, normal, index, distance)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub location: V3,
    pub normal: V3,
    pub index: u32,
    pub distance: f32,
}

pub struct Bvh {
    tris: Vec<[V3; 3]>,
    lo: Vec<V3>,
    hi: Vec<V3>,
    own: Vec<u32>,
    normal: Vec<V3>,
    nodes: Vec<Node>,
}

fn median3(a: f32, b: f32, c: f32) -> f32 {
    if a < b {
        if b < c {
            b
        } else if a < c {
            c
        } else {
            a
        }
    } else if a < c {
        a
    } else if b < c {
        c
    } else {
        b
    }
}

/// `nth_element(first, nth, last)` by `key`: median-of-three quickselect with an unguarded partition while more than
/// three are left, then an insertion sort.
fn nth_element(arr: &mut [u32], key: impl Fn(u32) -> f32, mut first: usize, nth: usize, mut last: usize) {
    while last - first > 3 {
        let piv = median3(key(arr[first]), key(arr[first + (last - first) / 2]), key(arr[last - 1]));
        let (mut i, mut j) = (first, last);
        let cut = loop {
            while key(arr[i]) < piv {
                i += 1;
            }
            j -= 1;
            while piv < key(arr[j]) {
                j -= 1;
            }
            if i >= j {
                break i;
            }
            arr.swap(i, j);
            i += 1;
        };
        if cut <= nth {
            first = cut;
        } else {
            last = cut;
        }
    }
    for i in first + 1..last {
        let v = arr[i];
        let mut j = i;
        while j > first && key(v) < key(arr[j - 1]) {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = v;
    }
}

impl Bvh {
    /// `BVHTree.FromPolygons(vertices, polygons, all_triangles, epsilon)`: polygon f's corners are
    /// `corners[offsets[f] .. offsets[f + 1]]`; `offsets` None: every three corners a triangle.
    pub fn from_polygons(vertices: &[V3], offsets: Option<&[u32]>, corners: &[u32], epsilon: f32) -> Result<Bvh> {
        let nv = vertices.len();
        ensure!(corners.iter().all(|&c| (c as usize) < nv), "a polygon's vertex out of range");
        let mut tris = Vec::with_capacity(corners.len());
        let mut own = Vec::with_capacity(corners.len());
        let mut normal = Vec::new();
        let v = |i: u32| vertices[i as usize];
        match offsets {
            None => {
                ensure!(corners.len() % 3 == 0, "triangles: {} corners", corners.len());
                for (f, t) in corners.chunks_exact(3).enumerate() {
                    let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
                    tris.push([a, b, c]);
                    own.push(f as u32);
                    normal.push(tri_normal(a, b, c));
                }
            }
            Some(off) => {
                let nf = off.len().saturating_sub(1);
                ensure!(off.is_empty() || off[nf] as usize <= corners.len(), "offsets past the corners");
                let mut cut = Vec::new();
                let mut p64 = Vec::new();
                for f in 0..nf {
                    let c = &corners[off[f] as usize..off[f + 1] as usize];
                    ensure!(c.len() >= 3, "polygon {f} has {} corners", c.len());
                    if c.len() == 3 {
                        let (a, b, cc) = (v(c[0]), v(c[1]), v(c[2]));
                        tris.push([a, b, cc]);
                        own.push(f as u32);
                        normal.push(tri_normal(a, b, cc));
                        continue;
                    }
                    let p: Vec<V3> = c.iter().map(|&i| v(i)).collect();
                    normal.push(newell(&p));
                    p64.clear();
                    p64.extend(p.iter().map(|q| [q[0] as f64, q[1] as f64, q[2] as f64]));
                    cut.clear();
                    fill(&p64, &mut cut);
                    for t in &cut {
                        tris.push([p[t[0]], p[t[1]], p[t[2]]]);
                        own.push(f as u32);
                    }
                }
            }
        }
        Ok(Bvh::build(tris, own, normal, epsilon))
    }

    fn build(tris: Vec<[V3; 3]>, own: Vec<u32>, normal: Vec<V3>, epsilon: f32) -> Bvh {
        let eps = epsilon.max(FLT_EPSILON);
        let n = tris.len();
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        for t in &tris {
            let mut l = t[0];
            let mut h = t[0];
            for p in &t[1..] {
                for a in 0..3 {
                    if p[a] < l[a] {
                        l[a] = p[a];
                    }
                    if p[a] > h[a] {
                        h[a] = p[a];
                    }
                }
            }
            lo.push([l[0] - eps, l[1] - eps, l[2] - eps]);
            hi.push([h[0] + eps, h[1] + eps, h[2] + eps]);
        }
        let mut t = Bvh { tris, lo, hi, own, normal, nodes: Vec::new() };
        if n == 0 {
            return t;
        }
        let nb = ((n + 1) / 3).max(1);
        // leaves under each branch (the last branch short of its empty slots)
        let empty = 3 * nb + 1 - n;
        let mut cnt = vec![0usize; nb];
        for b in (0..nb).rev() {
            let mut s = 0;
            for c in 4 * b + 1..4 * b + 5 {
                s += if c < nb { cnt[c] } else { 1 };
            }
            if b == nb - 1 {
                s -= empty;
            }
            cnt[b] = s;
        }
        let mut arr: Vec<u32> = (0..n as u32).collect();
        let mut start = vec![0usize; nb];
        let mut nodes = vec![Node { lo: [0.0; 3], hi: [0.0; 3], axis: 0, count: 0, kids: [i32::MIN; 4] }; nb];
        for b in 0..nb {
            let (s, e) = (start[b], start[b] + cnt[b]);
            let (mut l, mut h) = ([FLT_MAX; 3], [-FLT_MAX; 3]);
            for &k in &arr[s..e] {
                for a in 0..3 {
                    if t.lo[k as usize][a] < l[a] {
                        l[a] = t.lo[k as usize][a];
                    }
                    if t.hi[k as usize][a] > h[a] {
                        h[a] = t.hi[k as usize][a];
                    }
                }
            }
            let ext = [h[0] - l[0], h[1] - l[1], h[2] - l[2]];
            let axis = if ext[0] > ext[1] {
                if ext[0] > ext[2] { 0 } else { 2 }
            } else if ext[1] > ext[2] {
                1
            } else {
                2
            };
            let mut bounds = vec![s];
            let mut slots = Vec::new();
            for c in 4 * b + 1..4 * b + 5 {
                let last = *bounds.last().unwrap();
                if last >= e {
                    break;
                }
                bounds.push(last + if c < nb { cnt[c] } else { 1 });
                slots.push(c);
            }
            let hi = &t.hi;
            for i in 0..bounds.len().saturating_sub(2) {
                nth_element(&mut arr, |k| hi[k as usize][axis], bounds[i], bounds[i + 1], e);
            }
            let node = &mut nodes[b];
            node.lo = l;
            node.hi = h;
            node.axis = axis as u8;
            node.count = slots.len() as u8;
            for (i, &c) in slots.iter().enumerate() {
                if c < nb {
                    start[c] = bounds[i];
                    node.kids[i] = c as i32;
                } else {
                    node.kids[i] = -(arr[bounds[i]] as i32) - 1;
                }
            }
        }
        t.nodes = nodes;
        t
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    fn kid_box(&self, k: i32) -> (V3, V3) {
        if k >= 0 {
            let n = &self.nodes[k as usize];
            (n.lo, n.hi)
        } else {
            let i = (-k - 1) as usize;
            (self.lo[i], self.hi[i])
        }
    }

    /// `ray_cast(origin, direction, distance)` (`distance` FLT_MAX: none); None for a miss.
    pub fn ray_cast(&self, origin: V3, direction: V3, distance: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let d = normalized(direction);
        if d == [0.0; 3] {
            return None;
        }
        let (x, y, z) = (d[0].abs(), d[1].abs(), d[2].abs());
        let kz = if x > y {
            if x > z { 0 } else { 2 }
        } else if y > z {
            1
        } else {
            2
        };
        let mut kx = (kz + 1) % 3;
        let mut ky = (kx + 1) % 3;
        if d[kz] < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        let sz = 1.0 / d[kz];
        let pre = Pre { kx, ky, kz, sx: d[kx] * sz, sy: d[ky] * sz, sz };
        let idot = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut q = RayQ { o: origin, d, idot, pre, best: distance, hit: u32::MAX };
        self.ray_node(0, &mut q);
        if q.hit == u32::MAX {
            return None;
        }
        let poly = self.own[q.hit as usize];
        Some(Hit { location: madd(origin, d, q.best), normal: self.normal[poly as usize], index: poly, distance: q.best })
    }

    fn ray_node(&self, b: usize, q: &mut RayQ) {
        let node = self.nodes[b];
        if box_enter(q.o, q.idot, node.lo, node.hi, q.best) >= q.best {
            return;
        }
        let fwd = q.d[node.axis as usize] > 0.0;
        for j in 0..node.count as usize {
            let k = node.kids[if fwd { j } else { node.count as usize - 1 - j }];
            if k >= 0 {
                self.ray_node(k as usize, q);
            } else {
                let i = (-k - 1) as usize;
                if box_enter(q.o, q.idot, self.lo[i], self.hi[i], q.best) >= q.best {
                    continue;
                }
                if let Some(t) = ray_triangle(q.o, &q.pre, &self.tris[i]) {
                    if t >= 0.0 && t < q.best {
                        q.best = t;
                        q.hit = i as u32;
                    }
                }
            }
        }
    }

    /// `find_nearest(point, distance)` (`distance` FLT_MAX: none).
    pub fn find_nearest(&self, point: V3, distance: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut q = NearQ { p: point, best: distance * distance, hit: u32::MAX, at: [0.0; 3] };
        if box_d2(point, self.nodes[0].lo, self.nodes[0].hi) < q.best {
            self.near_node(0, &mut q);
        }
        if q.hit == u32::MAX {
            return None;
        }
        let poly = self.own[q.hit as usize];
        Some(Hit { location: q.at, normal: self.normal[poly as usize], index: poly, distance: q.best.sqrt() })
    }

    fn near_node(&self, b: usize, q: &mut NearQ) {
        let node = self.nodes[b];
        let ax = node.axis as usize;
        let fwd = q.p[ax] <= self.kid_box(node.kids[0]).1[ax];
        for j in 0..node.count as usize {
            let k = node.kids[if fwd { j } else { node.count as usize - 1 - j }];
            let (lo, hi) = self.kid_box(k);
            if !(box_d2(q.p, lo, hi) < q.best) {
                continue;
            }
            if k >= 0 {
                self.near_node(k as usize, q);
            } else {
                let i = (-k - 1) as usize;
                let c = closest_on_triangle(q.p, &self.tris[i]);
                let e = sub(c, q.p);
                let d2 = dot(e, e);
                if d2 < q.best {
                    q.best = d2;
                    q.hit = i as u32;
                    q.at = c;
                }
            }
        }
    }

    /// `find_nearest_range(point, distance)`: every triangle within, in tree order.
    pub fn find_nearest_range(&self, point: V3, distance: f32, out: &mut Vec<Hit>) {
        if self.nodes.is_empty() {
            return;
        }
        let r2 = distance * distance;
        if box_d2(point, self.nodes[0].lo, self.nodes[0].hi) < r2 {
            self.range_node(0, point, r2, out);
        }
    }

    fn range_node(&self, b: usize, p: V3, r2: f32, out: &mut Vec<Hit>) {
        let node = self.nodes[b];
        for &k in &node.kids[..node.count as usize] {
            let (lo, hi) = self.kid_box(k);
            if !(box_d2(p, lo, hi) < r2) {
                continue;
            }
            if k >= 0 {
                self.range_node(k as usize, p, r2, out);
            } else {
                let i = (-k - 1) as usize;
                let c = closest_on_triangle(p, &self.tris[i]);
                let e = sub(c, p);
                let d2 = dot(e, e);
                if d2 < r2 {
                    let poly = self.own[i];
                    out.push(Hit { location: c, normal: self.normal[poly as usize], index: poly, distance: d2.sqrt() });
                }
            }
        }
    }

    pub fn ray_cast_many(&self, origins: &[V3], directions: &[V3], distance: &[f32]) -> Vec<Option<Hit>> {
        (0..origins.len())
            .into_par_iter()
            .with_min_len(64)
            .map(|i| self.ray_cast(origins[i], directions[i], distance[if distance.len() == 1 { 0 } else { i }]))
            .collect()
    }

    pub fn find_nearest_many(&self, points: &[V3], distance: &[f32]) -> Vec<Option<Hit>> {
        (0..points.len())
            .into_par_iter()
            .with_min_len(64)
            .map(|i| self.find_nearest(points[i], distance[if distance.len() == 1 { 0 } else { i }]))
            .collect()
    }
}

struct Pre {
    kx: usize,
    ky: usize,
    kz: usize,
    sx: f32,
    sy: f32,
    sz: f32,
}

struct RayQ {
    o: V3,
    d: V3,
    idot: V3,
    pre: Pre,
    best: f32,
    hit: u32,
}

struct NearQ {
    p: V3,
    best: f32,
    hit: u32,
    at: V3,
}

/// Where the ray enters the box, FLT_MAX for a miss (a far slab of NaN, from 0 · ∞, is a miss; a near one is not).
fn box_enter(o: V3, idot: V3, lo: V3, hi: V3, best: f32) -> f32 {
    let mut t1 = [0.0f32; 3];
    let mut t2 = [0.0f32; 3];
    for a in 0..3 {
        let (n, f) = if idot[a] < 0.0 { (hi[a], lo[a]) } else { (lo[a], hi[a]) };
        t1[a] = (n - o[a]) * idot[a];
        t2[a] = (f - o[a]) * idot[a];
    }
    let [t1x, t1y, t1z] = t1;
    let [t2x, t2y, t2z] = t2;
    if t1x > t2y || t2x < t1y || t1x > t2z || t2x < t1z || t1y > t2z || t2y < t1z {
        return FLT_MAX;
    }
    if !(t2x >= 0.0 && t2y >= 0.0 && t2z >= 0.0) {
        return FLT_MAX;
    }
    if t1x > best || t1y > best || t1z > best {
        return FLT_MAX;
    }
    let m = if t1x > t1y { t1x } else { t1y };
    if m > t1z { m } else { t1z }
}

/// The squared distance from `p` to the box.
fn box_d2(p: V3, lo: V3, hi: V3) -> f32 {
    let mut e = [0.0f32; 3];
    for a in 0..3 {
        let c = if p[a] > lo[a] { p[a] } else { lo[a] };
        let c = if c < hi[a] { c } else { hi[a] };
        e[a] = p[a] - c;
    }
    dot(e, e)
}

/// The watertight ray-triangle test (edge functions in a frame sheared along the ray) in 32 bits, as Blender's
/// numbers give it: `t = (u·az + v·bz + w·cz)·sz · (1/det)`.
fn ray_triangle(o: V3, p: &Pre, t: &[V3; 3]) -> Option<f32> {
    let (kx, ky, kz) = (p.kx, p.ky, p.kz);
    let a = sub(t[0], o);
    let b = sub(t[1], o);
    let c = sub(t[2], o);
    let (ax, ay) = (a[kx] - p.sx * a[kz], a[ky] - p.sy * a[kz]);
    let (bx, by) = (b[kx] - p.sx * b[kz], b[ky] - p.sy * b[kz]);
    let (cx, cy) = (c[kx] - p.sx * c[kz], c[ky] - p.sy * c[kz]);
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let tt = (u * a[kz] + v * b[kz] + w * c[kz]) * p.sz;
    if tt != 0.0 && tt.is_sign_negative() != det.is_sign_negative() {
        return None;
    }
    Some(tt * (1.0 / det))
}

/// The point of triangle `t` nearest `p`, by its regions, in 32 bits.
fn closest_on_triangle(p: V3, t: &[V3; 3]) -> V3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return madd(a, ab, d1 / (d1 - d3));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return madd(a, ac, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return madd(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]
}

// KD tree ---------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct KdNode {
    /// The point's slot (insertion order).
    slot: u32,
    axis: u8,
    left: u32,
    right: u32,
}

const NONE: u32 = u32::MAX;

pub struct Kd {
    co: Vec<V3>,
    nodes: Vec<KdNode>,
    root: u32,
}

impl Kd {
    /// `KDTree(n)`, `insert` in order (`co[i]` is slot i), `balance()`.
    pub fn new(co: Vec<V3>) -> Kd {
        let mut ids: Vec<u32> = (0..co.len() as u32).collect();
        let mut nodes = Vec::with_capacity(co.len());
        let root = Self::balance(&co, &mut ids, 0, &mut nodes);
        Kd { co, nodes, root }
    }

    fn balance(co: &[V3], ids: &mut [u32], axis: usize, nodes: &mut Vec<KdNode>) -> u32 {
        let n = ids.len();
        if n == 0 {
            return NONE;
        }
        let med = n / 2;
        if n > 1 {
            let key = |k: u32| co[k as usize][axis];
            let (mut left, mut right) = (0usize, n - 1);
            while right > left {
                let c = key(ids[right]);
                let mut i = left as isize - 1;
                let mut j = right;
                loop {
                    i += 1;
                    while key(ids[i as usize]) < c {
                        i += 1;
                    }
                    j -= 1;
                    while key(ids[j]) > c && j > left {
                        j -= 1;
                    }
                    if i as usize >= j {
                        break;
                    }
                    ids.swap(i as usize, j);
                }
                let i = i as usize;
                ids.swap(i, right);
                if i >= med {
                    right = i.saturating_sub(1);
                    if i == 0 {
                        break;
                    }
                }
                if i <= med {
                    left = i + 1;
                }
            }
        }
        let me = nodes.len() as u32;
        nodes.push(KdNode { slot: ids[med], axis: axis as u8, left: NONE, right: NONE });
        let nx = (axis + 1) % 3;
        let (l, r) = ids.split_at_mut(med);
        let left = Self::balance(co, l, nx, nodes);
        let right = Self::balance(co, &mut r[1..], nx, nodes);
        nodes[me as usize].left = left;
        nodes[me as usize].right = right;
        me
    }

    fn d2(&self, slot: u32, q: V3) -> f32 {
        let e = sub(self.co[slot as usize], q);
        dot(e, e)
    }

    /// `find_n(co, n)` (`find` is `n` = 1): `(slot, squared distance)` nearest first.
    pub fn find_n(&self, q: V3, n: usize, out: &mut Vec<(u32, f32)>) {
        out.clear();
        if self.root == NONE || n == 0 {
            return;
        }
        let add = |out: &mut Vec<(u32, f32)>, slot: u32, d: f32| {
            let mut k = if out.len() < n {
                out.push((slot, d));
                out.len() - 1
            } else if d < out[n - 1].1 {
                n - 1
            } else {
                return;
            };
            while k > 0 && d < out[k - 1].1 {
                out[k] = out[k - 1];
                k -= 1;
            }
            out[k] = (slot, d);
        };
        let root = self.nodes[self.root as usize];
        add(out, root.slot, self.d2(root.slot, q));
        let mut st: Vec<u32> = Vec::with_capacity(64);
        let ra = root.axis as usize;
        let (first, second) = if q[ra] < self.co[root.slot as usize][ra] { (root.right, root.left) } else { (root.left, root.right) };
        for c in [first, second] {
            if c != NONE {
                st.push(c);
            }
        }
        while let Some(k) = st.pop() {
            let nd = self.nodes[k as usize];
            let a = nd.axis as usize;
            let cd = self.co[nd.slot as usize][a] - q[a];
            let full = out.len() >= n;
            if cd < 0.0 {
                let cd = -cd * cd;
                if !full || -cd < out[n - 1].1 {
                    add(out, nd.slot, self.d2(nd.slot, q));
                    if nd.left != NONE {
                        st.push(nd.left);
                    }
                }
                if nd.right != NONE {
                    st.push(nd.right);
                }
            } else {
                let cd = cd * cd;
                if !full || cd < out[n - 1].1 {
                    add(out, nd.slot, self.d2(nd.slot, q));
                    if nd.right != NONE {
                        st.push(nd.right);
                    }
                }
                if nd.left != NONE {
                    st.push(nd.left);
                }
            }
        }
    }

    /// `find_range(co, radius)`: `(slot, squared distance)` within, nearest first (equal ones in walk order).
    pub fn find_range(&self, q: V3, radius: f32, out: &mut Vec<(u32, f32)>) {
        out.clear();
        if self.root == NONE {
            return;
        }
        let r2 = radius * radius;
        let mut st = vec![self.root];
        while let Some(k) = st.pop() {
            let nd = self.nodes[k as usize];
            let a = nd.axis as usize;
            let p = self.co[nd.slot as usize];
            if q[a] + radius < p[a] {
                if nd.left != NONE {
                    st.push(nd.left);
                }
            } else if q[a] - radius > p[a] {
                if nd.right != NONE {
                    st.push(nd.right);
                }
            } else {
                let d = self.d2(nd.slot, q);
                if d <= r2 {
                    out.push((nd.slot, d));
                }
                if nd.left != NONE {
                    st.push(nd.left);
                }
                if nd.right != NONE {
                    st.push(nd.right);
                }
            }
        }
        out.sort_by(|a, b| a.1.total_cmp(&b.1));
    }

    pub fn len(&self) -> usize {
        self.co.len()
    }

    pub fn is_empty(&self) -> bool {
        self.co.is_empty()
    }
}

// C ABI --------------------------------------------------------------------------------------------------------------

#[cfg(feature = "cabi")]
mod c {
    use super::*;
    use crate::cabi::{guard, slice};

    fn v3(p: &[f64]) -> V3 {
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }

    unsafe fn out<'a, T>(ptr: *mut T, len: usize, what: &str) -> Result<&'a mut [T]> {
        if len == 0 {
            return Ok(&mut []);
        }
        ensure!(!ptr.is_null() && ptr.is_aligned(), "{what}: a null or misaligned pointer");
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    fn write(hits: &[Option<Hit>], loc: &mut [f64], nor: &mut [f64], idx: &mut [i64], dis: &mut [f64]) {
        for (q, h) in hits.iter().enumerate() {
            match h {
                Some(h) => {
                    for a in 0..3 {
                        loc[3 * q + a] = h.location[a] as f64;
                        nor[3 * q + a] = h.normal[a] as f64;
                    }
                    idx[q] = h.index as i64;
                    dis[q] = h.distance as f64;
                }
                None => {
                    for a in 0..3 {
                        loc[3 * q + a] = f64::NAN;
                        nor[3 * q + a] = f64::NAN;
                    }
                    idx[q] = -1;
                    dis[q] = f64::NAN;
                }
            }
        }
    }

    /// A tree from `vertices` `[V, 3]`, polygons (`offsets` `[P + 1]` into `corners`; null: every three corners a
    /// triangle) and `epsilon`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xbvh_new(
        vertices: *const f64,
        n_vertices: usize,
        offsets: *const u32,
        n_offsets: usize,
        corners: *const u32,
        n_corners: usize,
        epsilon: f64,
        out_tree: *mut *mut Bvh,
    ) -> i32 {
        guard(|| {
            ensure!(!out_tree.is_null(), "xbvh_new: a null out pointer");
            let v = unsafe { slice(vertices, 3 * n_vertices, "xbvh_new: vertices")? };
            let v: Vec<V3> = v.chunks_exact(3).map(v3).collect();
            let off = if offsets.is_null() { None } else { Some(unsafe { slice(offsets, n_offsets, "xbvh_new: offsets")? }) };
            let c = unsafe { slice(corners, n_corners, "xbvh_new: corners")? };
            let t = Bvh::from_polygons(&v, off, c, epsilon as f32)?;
            unsafe { *out_tree = Box::into_raw(Box::new(t)) };
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xbvh_free(tree: *mut Bvh) {
        if !tree.is_null() {
            drop(unsafe { Box::from_raw(tree) });
        }
    }

    /// Per query (`n`): a ray (`directions` non-null) or a nearest point; `distance` `[n_distance]` (1: for all),
    /// as Python's floats (f32::MAX for none). Out: `location`, `normal` `[n, 3]`, `index` `[n]` (-1: none; then the
    /// rest NaN), `hit_distance` `[n]`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xbvh_query(
        tree: *const Bvh,
        points: *const f64,
        directions: *const f64,
        distance: *const f64,
        n_distance: usize,
        n: usize,
        location: *mut f64,
        normal: *mut f64,
        index: *mut i64,
        hit_distance: *mut f64,
    ) -> i32 {
        guard(|| {
            ensure!(!tree.is_null(), "xbvh_query: a null tree");
            let t = unsafe { &*tree };
            ensure!(n_distance == 1 || n_distance == n, "xbvh_query: {n_distance} distances for {n} queries");
            let p: Vec<V3> = unsafe { slice(points, 3 * n, "xbvh_query: points")? }.chunks_exact(3).map(v3).collect();
            let d: Vec<f32> = unsafe { slice(distance, n_distance, "xbvh_query: distance")? }.iter().map(|&x| x as f32).collect();
            let hits = if directions.is_null() {
                t.find_nearest_many(&p, &d)
            } else {
                let r: Vec<V3> = unsafe { slice(directions, 3 * n, "xbvh_query: directions")? }.chunks_exact(3).map(v3).collect();
                t.ray_cast_many(&p, &r, &d)
            };
            let (loc, nor, idx, dis) = unsafe {
                (
                    out(location, 3 * n, "xbvh_query: location")?,
                    out(normal, 3 * n, "xbvh_query: normal")?,
                    out(index, n, "xbvh_query: index")?,
                    out(hit_distance, n, "xbvh_query: distance")?,
                )
            };
            write(&hits, loc, nor, idx, dis);
            Ok(())
        })
    }

    /// `find_nearest_range(point, distance)`: writes up to `capacity` hits, `*count` the number found (call again
    /// with a larger capacity when it is more).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xbvh_range(
        tree: *const Bvh,
        point: *const f64,
        distance: f64,
        capacity: usize,
        location: *mut f64,
        normal: *mut f64,
        index: *mut i64,
        hit_distance: *mut f64,
        count: *mut usize,
    ) -> i32 {
        guard(|| {
            ensure!(!tree.is_null() && !count.is_null(), "xbvh_range: a null pointer");
            let t = unsafe { &*tree };
            let p = v3(unsafe { slice(point, 3, "xbvh_range: point")? });
            let mut hits = Vec::new();
            t.find_nearest_range(p, distance as f32, &mut hits);
            unsafe { *count = hits.len() };
            if hits.len() <= capacity {
                let m = hits.len();
                let (loc, nor, idx, dis) = unsafe {
                    (
                        out(location, 3 * m, "xbvh_range: location")?,
                        out(normal, 3 * m, "xbvh_range: normal")?,
                        out(index, m, "xbvh_range: index")?,
                        out(hit_distance, m, "xbvh_range: distance")?,
                    )
                };
                let h: Vec<Option<Hit>> = hits.into_iter().map(Some).collect();
                write(&h, loc, nor, idx, dis);
            }
            Ok(())
        })
    }

    /// A balanced KD tree of `points` `[n, 3]` (slot i is point i).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xkd_new(points: *const f64, n: usize, out_tree: *mut *mut Kd) -> i32 {
        guard(|| {
            ensure!(!out_tree.is_null(), "xkd_new: a null out pointer");
            let p: Vec<V3> = unsafe { slice(points, 3 * n, "xkd_new: points")? }.chunks_exact(3).map(v3).collect();
            unsafe { *out_tree = Box::into_raw(Box::new(Kd::new(p))) };
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xkd_free(tree: *mut Kd) {
        if !tree.is_null() {
            drop(unsafe { Box::from_raw(tree) });
        }
    }

    /// `find_n(q, k)` for each of `n_queries` points: `slot` `[n_queries, k]` (-1 past the found), `distance` (the
    /// distance, NaN past the found).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xkd_find_n(
        tree: *const Kd,
        points: *const f64,
        n_queries: usize,
        k: usize,
        slot: *mut i64,
        distance: *mut f64,
    ) -> i32 {
        guard(|| {
            ensure!(!tree.is_null(), "xkd_find_n: a null tree");
            let t = unsafe { &*tree };
            let p: Vec<V3> = unsafe { slice(points, 3 * n_queries, "xkd_find_n: points")? }.chunks_exact(3).map(v3).collect();
            let s = unsafe { out(slot, n_queries * k, "xkd_find_n: slot")? };
            let d = unsafe { out(distance, n_queries * k, "xkd_find_n: distance")? };
            if k == 0 {
                return Ok(());
            }
            s.par_chunks_mut(k).zip(d.par_chunks_mut(k)).enumerate().with_min_len(64).for_each(|(q, (s, d))| {
                let mut found = Vec::with_capacity(k);
                t.find_n(p[q], k, &mut found);
                for j in 0..k {
                    match found.get(j) {
                        Some(&(sl, d2)) => {
                            s[j] = sl as i64;
                            d[j] = d2.sqrt() as f64;
                        }
                        None => {
                            s[j] = -1;
                            d[j] = f64::NAN;
                        }
                    }
                }
            });
            Ok(())
        })
    }

    /// `find_range(q, radius)`: up to `capacity` `(slot, distance)`, `*count` the number found.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn mkr_rig_xkd_range(
        tree: *const Kd,
        point: *const f64,
        radius: f64,
        capacity: usize,
        slot: *mut i64,
        distance: *mut f64,
        count: *mut usize,
    ) -> i32 {
        guard(|| {
            ensure!(!tree.is_null() && !count.is_null(), "xkd_range: a null pointer");
            let t = unsafe { &*tree };
            let p = v3(unsafe { slice(point, 3, "xkd_range: point")? });
            let mut found = Vec::new();
            t.find_range(p, radius as f32, &mut found);
            unsafe { *count = found.len() };
            if found.len() <= capacity {
                let s = unsafe { out(slot, found.len(), "xkd_range: slot")? };
                let d = unsafe { out(distance, found.len(), "xkd_range: distance")? };
                for (j, &(sl, d2)) in found.iter().enumerate() {
                    s[j] = sl as i64;
                    d[j] = d2.sqrt() as f64;
                }
            }
            Ok(())
        })
    }
}
