//! Ray casts against a triangle mesh: put parts exactly on a smooth (subdivided) surface.
//!
//! The Python has two of these: one that tries every triangle, and Blender's tree. This is the first one's arithmetic
//! (grade B) behind a tree, so a ray costs about a microsecond on a body of a million triangles.

use crate::mesh::{EPS, Mesh};
use glam::DVec3;

/// Most triangles a leaf of the tree holds.
pub(crate) const LEAF: usize = 4;

pub(crate) struct Tri {
    pub a: DVec3,
    pub e1: DVec3,
    pub e2: DVec3,
    /// Its place in the mesh: of equally near triangles the first counts.
    pub index: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct Node {
    pub lo: DVec3,
    pub hi: DVec3,
    /// How far on in the list the right half's node is (0 in a leaf).
    pub right: u32,
}

/// What a ray met.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Distance from the origin.
    pub t: f64,
    pub point: DVec3,
    /// Unit normal, facing the origin.
    pub normal: DVec3,
    /// The triangle, as an index into the triangles the probe was made from.
    pub face: u32,
}

/// Ray casts against a triangle mesh:
/// `let p = Probe::from_mesh(&mesh); let hit = p.ray(origin, direction);`
pub struct Probe {
    pub(crate) tris: Vec<Tri>,
    /// The tree, depth first: a node over n > LEAF triangles is followed by its left half (n / 2 triangles) and its right.
    pub(crate) nodes: Vec<Node>,
}

/// Nodes of the tree over n triangles.
fn tree_size(n: usize) -> usize {
    if n <= LEAF { 1 } else { 1 + tree_size(n / 2) + tree_size(n - n / 2) }
}

fn build(tris: &mut [Tri], nodes: &mut [Node]) {
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    let (mut clo, mut chi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for t in tris.iter() {
        let (b, c) = (t.a + t.e1, t.a + t.e2);
        lo = lo.min(t.a).min(b).min(c);
        hi = hi.max(t.a).max(b).max(c);
        let mid = 3.0 * t.a + t.e1 + t.e2;
        (clo, chi) = (clo.min(mid), chi.max(mid));
    }
    // a hair of room, so rounding never puts a hit outside its box
    let room = DVec3::splat(1e-12 + 1e-12 * lo.abs().max(hi.abs()).max_element());
    nodes[0] = Node { lo: lo - room, hi: hi + room, right: 0 };
    if tris.len() <= LEAF {
        return;
    }
    let size = chi - clo;
    let axis = if size.x >= size.y && size.x >= size.z { 0 } else if size.y >= size.z { 1 } else { 2 };
    let half = tris.len() / 2;
    let mid = |t: &Tri| 3.0 * t.a[axis] + t.e1[axis] + t.e2[axis];
    tris.select_nth_unstable_by(half, |a, b| mid(a).total_cmp(&mid(b)));
    let big = tris.len() > 4096;
    let (left, right) = tris.split_at_mut(half);
    let left_nodes = tree_size(half);
    nodes[0].right = 1 + left_nodes as u32;
    let (nl, nr) = nodes[1..].split_at_mut(left_nodes);
    if big {
        rayon::join(|| build(left, nl), || build(right, nr));
    } else {
        build(left, nl);
        build(right, nr);
    }
}

impl Probe {
    pub fn new(v: &[DVec3], t: &[[u32; 3]]) -> Probe {
        let mut tris: Vec<Tri> = t
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let [a, b, c] = f.map(|i| v[i as usize]);
                Tri { a, e1: b - a, e2: c - a, index: i as u32 }
            })
            .collect();
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            nodes = vec![Node { lo: DVec3::ZERO, hi: DVec3::ZERO, right: 0 }; tree_size(tris.len())];
            build(&mut tris, &mut nodes);
        }
        Probe { tris, nodes }
    }

    pub fn from_mesh(mesh: &Mesh) -> Probe {
        Probe::new(&mesh.v, &mesh.triangles())
    }

    /// Nearest hit of the ray origin + t * direction (t > 0, both faces count).
    pub fn ray(&self, origin: impl Into<DVec3>, direction: impl Into<DVec3>) -> Option<Hit> {
        let (o, d) = (origin.into(), direction.into());
        let d = d / d.length();
        if self.tris.is_empty() {
            return None;
        }
        let mut best: Option<(f64, usize)> = None;
        // (node, its first triangle, its count, where the ray enters it)
        let mut stack = Vec::with_capacity(64);
        if let Some(t) = enter(&self.nodes[0], o, d) {
            stack.push((0usize, 0usize, self.tris.len(), t));
        }
        while let Some((node, first, count, near)) = stack.pop() {
            if best.is_some_and(|(t, _)| near > t) {
                continue;
            }
            if count <= LEAF {
                for k in first..first + count {
                    if let Some(t) = meet(&self.tris[k], o, d)
                        && best.is_none_or(|(b, at)| t < b || (t == b && self.tris[k].index < self.tris[at].index))
                    {
                        best = Some((t, k));
                    }
                }
                continue;
            }
            let half = count / 2;
            let (l, r) = (node + 1, node + self.nodes[node].right as usize);
            let left = enter(&self.nodes[l], o, d).map(|t| (l, first, half, t));
            let right = enter(&self.nodes[r], o, d).map(|t| (r, first + half, count - half, t));
            match (left, right) {
                (Some(a), Some(b)) if a.3 <= b.3 => stack.extend([b, a]),
                (a, b) => stack.extend(a.into_iter().chain(b)),
            }
        }
        best.map(|(t, k)| {
            let tri = &self.tris[k];
            let n = tri.e1.cross(tri.e2);
            let n = n / n.length().max(EPS);
            Hit { t, point: o + d * t, normal: if n.dot(d) < 0.0 { n } else { -n }, face: tri.index }
        })
    }

    /// The triangles whose box may touch the box lo..hi, added to `out`.
    pub(crate) fn overlapping(&self, lo: DVec3, hi: DVec3, out: &mut Vec<u32>) {
        if self.tris.is_empty() {
            return;
        }
        let mut stack = vec![(0usize, 0usize, self.tris.len())];
        while let Some((node, first, count)) = stack.pop() {
            let n = &self.nodes[node];
            if n.lo.cmpgt(hi).any() || n.hi.cmplt(lo).any() {
                continue;
            }
            if count <= LEAF {
                out.extend(self.tris[first..first + count].iter().map(|t| t.index));
            } else {
                let half = count / 2;
                stack.push((node + 1, first, half));
                stack.push((node + n.right as usize, first + half, count - half));
            }
        }
    }

    /// z of the top-most surface at (x, y) (a ray dropped from z0; 10 is usual), or None.
    pub fn height(&self, x: f64, y: f64, z0: f64) -> Option<f64> {
        self.ray((x, y, z0), (0.0, 0.0, -1.0)).map(|h| h.point.z)
    }
}

/// Where a ray enters a box (0 from inside), or None when it misses.
#[inline]
fn enter(b: &Node, o: DVec3, d: DVec3) -> Option<f64> {
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for a in 0..3 {
        if d[a] == 0.0 {
            if o[a] < b.lo[a] || o[a] > b.hi[a] {
                return None;
            }
            continue;
        }
        let (s, t) = ((b.lo[a] - o[a]) / d[a], (b.hi[a] - o[a]) / d[a]);
        near = near.max(s.min(t));
        far = far.min(s.max(t));
    }
    (near <= far).then_some(near)
}

#[inline]
fn meet(tri: &Tri, o: DVec3, d: DVec3) -> Option<f64> {
    let p = d.cross(tri.e2);
    let det = tri.e1.dot(p);
    if det.abs() <= 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - tri.a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = q.dot(d) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = tri.e2.dot(q) * inv;
    (t > 1e-9).then_some(t)
}
