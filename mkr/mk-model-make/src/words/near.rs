//! The nearest point of a surface.
//!
//! `s = surface(verts, tris)`, `q, tri, bary, d2 = s.closest(points)`: for every point the nearest one on the triangles, its
//! triangle (the first of equally near ones), the weights of the corners there, and the squared distance.
//! `q, bary, d2 = on_triangles(points, a, b, c)`: the same for each point and its own triangle.

use super::*;
use rayon::prelude::*;
use std::sync::Arc;

pub const WORDS: &[Word] = &[("surface", surface), ("on_triangles", on_triangles)];
pub const KIND: &str = "surface";
pub const MEMBERS: &[&str] = &["closest"];

/// From this many points on, on all cores.
const MANY: usize = 128;
const LEAF: usize = 4;

#[derive(Clone, Copy)]
pub struct Near {
    pub q: DVec3,
    pub bary: [f64; 3],
    pub d2: f64,
}

/// The nearest point of a triangle: the foot of the plumb line where it falls inside, else the nearest of the three edges.
/// `dot` adds up as the numpy it stands for does ([`lanes`], or one after the other): which of two triangles that share an
/// edge is the nearer hangs on the last bit.
pub fn on_triangle(p: DVec3, [a, b, c]: [DVec3; 3], dot: impl Fn(DVec3, DVec3) -> f64) -> Near {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d00, d01, d11, d20, d21) = (dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac));
    let den = d00 * d11 - d01 * d01;
    let good = den > 1e-15 * d00 * d11;
    let safe = if good { den } else { 1.0 };
    let v = (d11 * d20 - d01 * d21) / safe;
    let w = (d00 * d21 - d01 * d20) / safe;
    let mut bary = [1.0 - v - w, v, w];
    if !(good && bary.iter().all(|b| *b >= 0.0)) {
        let edge = |from: DVec3, e: DVec3| {
            let l2 = dot(e, e);
            let t = (dot(p - from, e) / if l2 > 0.0 { l2 } else { 1.0 }).clamp(0.0, 1.0);
            let r = p - from - t * e;
            (t, dot(r, r))
        };
        let (t1, f1) = edge(a, ab);
        let (t2, f2) = edge(a, ac);
        let (t3, f3) = edge(b, c - b);
        bary = if f1 <= f2 && f1 <= f3 {
            [1.0 - t1, t1, 0.0]
        } else if f2 <= f3 {
            [1.0 - t2, 0.0, t2]
        } else {
            [0.0, 1.0 - t3, t3]
        };
    }
    let q = bary[0] * a + bary[1] * b + bary[2] * c;
    let r = p - q;
    Near { q, bary, d2: dot(r, r) }
}

/// In the order numpy's `einsum("ij,ij->i", a, b)` adds up: two numbers at a time.
pub fn lanes(a: DVec3, b: DVec3) -> f64 {
    a.x * b.x + a.z * b.z + a.y * b.y
}

struct Node {
    lo: DVec3,
    hi: DVec3,
    /// Of a leaf its first triangle, else its second half; the first half follows it.
    at: u32,
    /// Triangles of a leaf; 0 for a fork.
    n: u32,
}

/// Triangles in boxes in boxes.
pub struct Surface {
    corners: Vec<[DVec3; 3]>,
    order: Vec<u32>,
    /// The corners in that order, with the box round each triangle.
    boxed: Vec<([DVec3; 2], [DVec3; 3])>,
    nodes: Vec<Node>,
}

impl Surface {
    pub fn new(corners: Vec<[DVec3; 3]>) -> Surface {
        let mut s = Surface { order: (0..corners.len() as u32).collect(), nodes: Vec::new(), boxed: Vec::new(), corners };
        if !s.order.is_empty() {
            s.split(0, s.order.len());
        }
        s.boxed = s.order.iter().map(|i| s.corners[*i as usize]).map(|t| ([t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2])], t)).collect();
        s
    }

    fn split(&mut self, from: usize, to: usize) {
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for &i in &self.order[from..to] {
            for p in self.corners[i as usize] {
                (lo, hi) = (lo.min(p), hi.max(p));
            }
        }
        let me = self.nodes.len();
        self.nodes.push(Node { lo, hi, at: from as u32, n: (to - from) as u32 });
        if to - from <= LEAF {
            return;
        }
        let size = hi - lo;
        let axis = if size.x >= size.y && size.x >= size.z { 0 } else if size.y >= size.z { 1 } else { 2 };
        let half = (to - from) / 2;
        let corners = &self.corners;
        let middle = |i: &u32| corners[*i as usize].iter().map(|p| p[axis]).sum::<f64>();
        self.order[from..to].select_nth_unstable_by(half, |a, b| middle(a).total_cmp(&middle(b)));
        self.split(from, from + half);
        self.nodes[me].at = self.nodes.len() as u32;
        self.nodes[me].n = 0;
        self.split(from + half, to);
    }

    /// `dot` as for [`on_triangle`]; `before(i, best)`: of two equally near triangles the first goes before the second.
    /// `guess`: any triangle, best one that is near.
    pub fn closest(&self, p: DVec3, guess: u32, dot: impl Fn(DVec3, DVec3) -> f64 + Copy, mut before: impl FnMut(u32, u32) -> bool) -> (u32, Near) {
        let far = |lo: DVec3, hi: DVec3| (lo - p).max(p - hi).max(DVec3::ZERO).length_squared();
        let mut best = (guess, on_triangle(p, self.corners[guess as usize], dot));
        // equally near ones are all looked at, and what rounding may make so
        let reach = |d2: f64| d2 + 4e-15 * d2.sqrt() + 1e-29;
        let mut limit = reach(best.1.d2);
        let mut open = [(0u32, 0.0f64); 64];
        let mut left = 1;
        while left > 0 {
            left -= 1;
            let (at, d) = open[left];
            if d > limit {
                continue;
            }
            let n = &self.nodes[at as usize];
            if n.n > 0 {
                let run = n.at as usize..(n.at + n.n) as usize;
                for (&i, ([lo, hi], t)) in self.order[run.clone()].iter().zip(&self.boxed[run]) {
                    if far(*lo, *hi) > limit || i == best.0 {
                        continue;
                    }
                    let near = on_triangle(p, *t, dot);
                    if near.d2 < best.1.d2 || (near.d2 == best.1.d2 && before(i, best.0)) {
                        best = (i, near);
                        limit = reach(near.d2);
                    }
                }
            } else {
                let two = [at + 1, n.at].map(|i| (i, far(self.nodes[i as usize].lo, self.nodes[i as usize].hi)));
                let [a, b] = if two[0].1 <= two[1].1 { [two[1], two[0]] } else { two };
                open[left] = a;
                open[left + 1] = b;
                left += 2;
            }
        }
        best
    }

    /// `one(point, guess)` for every point; what is nearest to one is a good guess for the next.
    pub fn all(&self, p: &[DVec3], one: impl Fn(DVec3, u32) -> (u32, Near) + Sync) -> Vec<(u32, Near)> {
        let run = |p: &[DVec3]| {
            let mut guess = 0;
            p.iter().map(|p| { let near = one(*p, guess); guess = near.0; near }).collect::<Vec<_>>()
        };
        if p.len() > MANY { p.par_chunks(MANY).flat_map_iter(run).collect() } else { run(p) }
    }
}

fn surface(c: &Call) -> Res<Value> {
    c.only(&["verts", "tris"])?;
    let verts = points(c, 0, "verts")?;
    let tris = triangles(c, 1, "tris", verts.len())?;
    if tris.is_empty() {
        return Err(value_error("a surface has triangles"));
    }
    let s = Surface::new(tris.iter().map(|t| t.map(|v| verts[v as usize])).collect());
    Ok(Handle::new(KIND, new_id(), Arc::new(s)).into())
}

pub fn method(of: &Handle, name: &str, c: &Call) -> Res<Option<Value>> {
    if name != "closest" {
        return Ok(None);
    }
    c.only(&["points"])?;
    let s = of.of::<Surface>().ok_or_else(|| wrong("a surface is needed"))?;
    let p = points(c, 0, "points")?;
    let near = s.all(&p, |p, guess| s.closest(p, guess, DVec3::dot, |i, best| i < best));
    Ok(Some(Value::tuple(vec![
        of_rows(near.iter().map(|n| n.1.q.to_array()).collect()),
        of_ints(near.iter().map(|n| n.0 as i64).collect()),
        of_rows(near.iter().map(|n| n.1.bary).collect()),
        of_floats(near.iter().map(|n| n.1.d2).collect()),
    ])))
}

fn on_triangles(c: &Call) -> Res<Value> {
    c.only(&["points", "a", "b", "c"])?;
    let [p, a, b, d] = [points(c, 0, "points")?, points(c, 1, "a")?, points(c, 2, "b")?, points(c, 3, "c")?];
    if a.len() != p.len() || b.len() != p.len() || d.len() != p.len() {
        return Err(value_error("a triangle a point is needed"));
    }
    let near: Vec<Near> = (0..p.len()).into_par_iter().with_min_len(4096).map(|i| on_triangle(p[i], [a[i], b[i], d[i]], lanes)).collect();
    Ok(Value::tuple(vec![
        of_rows(near.iter().map(|n| n.q.to_array()).collect()),
        of_rows(near.iter().map(|n| n.bary).collect()),
        of_floats(near.iter().map(|n| n.d2).collect()),
    ]))
}
