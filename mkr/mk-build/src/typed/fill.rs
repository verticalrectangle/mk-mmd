//! Closed outlines filled: what lies inside an odd number of them, in triangles. Every point of an outline is a corner, and
//! so is every crossing of two edges.
//!
//! The triangles are a constrained Delaunay triangulation, its tests exact: the points go onto a grid of whole numbers fine
//! enough to be under the last bit of a 32-bit coordinate.

use glam::DVec2;
use std::collections::HashMap;

/// A filled shape.
#[derive(Clone, Debug, Default)]
pub struct Filled {
    /// The outlines' points in their order, each place once, then the crossings.
    pub points: Vec<DVec2>,
    /// Counter-clockwise.
    pub tris: Vec<[u32; 3]>,
    /// The edges with the shape on one side only: on their left.
    pub rim: Vec<[u32; 2]>,
}

impl Filled {
    /// The rim as lines of corners, the shape on their left; the closed ones first of the two answers. A line that is not
    /// closed runs between corners where more than two edges of the rim meet.
    pub fn lines(&self) -> [Vec<Vec<u32>>; 2] {
        let n = self.points.len();
        let mut next = vec![NONE; n];
        let mut ends = vec![0u8; n];
        for (i, e) in self.rim.iter().enumerate() {
            next[e[0] as usize] = i as u32;
            e.iter().for_each(|&v| ends[v as usize] = ends[v as usize].saturating_add(1));
        }
        let mut done = vec![false; self.rim.len()];
        let walk = |first: usize, done: &mut [bool]| {
            let mut line = vec![self.rim[first][0]];
            let mut i = first;
            loop {
                done[i] = true;
                let v = self.rim[i][1];
                if v == line[0] && ends[v as usize] == 2 {
                    return (line, true);
                }
                line.push(v);
                if ends[v as usize] != 2 {
                    return (line, false);
                }
                i = next[v as usize] as usize;
            }
        };
        let mut out = [Vec::new(), Vec::new()];
        for i in (0..self.rim.len()).filter(|&i| ends[self.rim[i][0] as usize] != 2) {
            out[1].push(walk(i, &mut done).0);
        }
        let mut firsts: Vec<usize> = (0..self.rim.len()).collect();
        firsts.sort_by_key(|&i| self.rim[i][0]);
        for i in firsts {
            if !done[i] {
                out[0].push(walk(i, &mut done).0);
            }
        }
        out
    }
}

type P = [i64; 2];
const NONE: u32 = u32::MAX;
/// Bits of a coordinate: the in-circle test of a point far outside then still fits 128.
const BITS: i32 = 26;

fn cross(a: P, b: P, c: P) -> i128 {
    let [[x1, y1], [x2, y2]] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1]].map(i128::from));
    x1 * y2 - y1 * x2
}

/// `d` lies inside the circle through the counter-clockwise a, b, c.
fn in_circle(a: P, b: P, c: P, d: P) -> bool {
    let [a, b, c] = [a, b, c].map(|p| {
        let (x, y) = ((p[0] - d[0]) as i128, (p[1] - d[1]) as i128);
        [x, y, x * x + y * y]
    });
    let minor = |p: [i128; 3], q: [i128; 3]| p[0] * q[1] - p[1] * q[0];
    a[2] * minor(b, c) + b[2] * minor(c, a) + c[2] * minor(a, b) > 0
}

/// The points on the grid and the edges between them, each with how many outlines run along it.
struct Edges {
    at: Vec<P>,
    find: HashMap<P, u32>,
    real: Vec<DVec2>,
    origin: DVec2,
    unit: f64,
}

impl Edges {
    fn put(&mut self, p: DVec2) -> u32 {
        let q = ((p - self.origin) / self.unit).round();
        let q = [q.x as i64, q.y as i64];
        *self.find.entry(q).or_insert_with(|| {
            self.at.push(q);
            self.real.push(p);
            self.real.len() as u32 - 1
        })
    }

    /// Cuts the edges where they cross or run through a point until none does.
    fn cut(&mut self, mut edges: Vec<[u32; 2]>) -> Vec<[u32; 2]> {
        loop {
            let span = |e: &[u32; 2], k: usize| {
                let (a, b) = (self.at[e[0] as usize][k], self.at[e[1] as usize][k]);
                (a.min(b), a.max(b))
            };
            edges.sort_by_key(|e| span(e, 0).0);
            let boxes: Vec<[(i64, i64); 2]> = edges.iter().map(|e| [span(e, 0), span(e, 1)]).collect();
            let mut cuts: Vec<(u32, u32)> = Vec::new();
            let mut open: Vec<u32> = Vec::new();
            for (i, b) in boxes.iter().enumerate() {
                open.retain(|&j| boxes[j as usize][0].1 >= b[0].0);
                for &j in &open {
                    let c = boxes[j as usize][1];
                    if c.0 <= b[1].1 && b[1].0 <= c.1 {
                        self.meet(edges[i], edges[j as usize], |k, p| cuts.push(([i as u32, j][k], p)));
                    }
                }
                open.push(i as u32);
            }
            if cuts.is_empty() {
                return edges;
            }
            cuts.sort_unstable();
            cuts.dedup();
            let mut out = Vec::with_capacity(edges.len() + cuts.len());
            let mut rest = &cuts[..];
            for (i, &[a, b]) in edges.iter().enumerate() {
                let n = rest.iter().take_while(|c| c.0 == i as u32).count();
                let (mine, after) = rest.split_at(n);
                rest = after;
                let o = self.at[a as usize];
                let mut through: Vec<u32> = mine.iter().map(|c| c.1).collect();
                through.sort_by_key(|&p| {
                    let [x, y] = self.at[p as usize];
                    (x - o[0]).pow(2) + (y - o[1]).pow(2)
                });
                let mut from = a;
                for p in through.into_iter().chain([b]) {
                    if p != from {
                        out.push([from, p]);
                    }
                    from = p;
                }
            }
            edges = out;
        }
    }

    /// Where two edges meet other than end to end: the edge's number (0, 1) and the point that cuts it.
    fn meet(&mut self, e: [u32; 2], f: [u32; 2], mut cut: impl FnMut(usize, u32)) {
        let p = |i: u32| self.at[i as usize];
        let (a, b, c, d) = (p(e[0]), p(e[1]), p(f[0]), p(f[1]));
        let (s1, s2) = (cross(a, b, c), cross(a, b, d));
        let (s3, s4) = (cross(c, d, a), cross(c, d, b));
        let within = |q: P, a: P, b: P| (0..2).all(|k| q[k] >= a[k].min(b[k]) && q[k] <= a[k].max(b[k]));
        let mut touched = false;
        for (k, s, q, v, [a, b]) in [(0, s1, c, f[0], [a, b]), (0, s2, d, f[1], [a, b]), (1, s3, a, e[0], [c, d]), (1, s4, b, e[1], [c, d])] {
            if s == 0 && within(q, a, b) {
                touched = true;
                if q != a && q != b {
                    cut(k, v);
                }
            }
        }
        if touched || (s1 > 0) == (s2 > 0) || (s3 > 0) == (s4 > 0) || s1 == 0 || s2 == 0 || s3 == 0 || s4 == 0 {
            return;
        }
        let t = s3 as f64 / (s3 - s4) as f64;
        let (ra, rb) = (self.real[e[0] as usize], self.real[e[1] as usize]);
        let v = self.put(ra + (rb - ra) * t);
        for (k, g) in [e, f].iter().enumerate() {
            if !g.contains(&v) {
                cut(k, v);
            }
        }
    }
}

/// A triangulation: each triangle's corners, and the triangle over the edge opposite each.
struct Mesh {
    at: Vec<P>,
    tris: Vec<[u32; 3]>,
    over: Vec<[u32; 3]>,
    /// A triangle at each point.
    of: Vec<u32>,
    last: u32,
    todo: Vec<u32>,
}

impl Mesh {
    fn p(&self, i: u32) -> P {
        self.at[i as usize]
    }

    fn side(&self, t: u32, to: u32) -> usize {
        self.over[t as usize].iter().position(|&x| x == to).expect("neighbours know each other")
    }

    fn turn(&mut self, t: u32, corner: usize) {
        self.tris[t as usize].rotate_left(corner);
        self.over[t as usize].rotate_left(corner);
    }

    fn set(&mut self, t: u32, v: [u32; 3], over: [u32; 3]) {
        self.tris[t as usize] = v;
        self.over[t as usize] = over;
        v.iter().for_each(|&v| self.of[v as usize] = t);
    }

    fn rename(&mut self, t: u32, from: u32, to: u32) {
        if t != NONE {
            let k = self.side(t, from);
            self.over[t as usize][k] = to;
        }
    }

    /// Turns the edge opposite corner 0 of `t`, which becomes the edge from that corner to the one across.
    fn flip(&mut self, t: u32) {
        let u = self.over[t as usize][0];
        let k = self.side(u, t);
        self.turn(u, k);
        let ([a, b, c], [d, ..]) = (self.tris[t as usize], self.tris[u as usize]);
        let ([_, ca, ab], [_, bd, dc]) = (self.over[t as usize], self.over[u as usize]);
        // u = d, c, b: opposite c lies b-d, opposite b lies d-c
        self.set(t, [a, b, d], [bd, u, ab]);
        self.set(u, [a, d, c], [dc, ca, t]);
        self.rename(bd, u, t);
        self.rename(ca, t, u);
    }

    fn locate(&self, p: P) -> (u32, Option<usize>) {
        let mut t = self.last;
        'walk: loop {
            let v = self.tris[t as usize].map(|i| self.p(i));
            let mut on = None;
            for k in 0..3 {
                let s = cross(v[(k + 1) % 3], v[(k + 2) % 3], p);
                if s < 0 {
                    t = self.over[t as usize][k];
                    continue 'walk;
                }
                if s == 0 {
                    on = Some(k);
                }
            }
            return (t, on);
        }
    }

    fn insert(&mut self, p: u32) {
        let (t, on) = self.locate(self.p(p));
        let n = self.tris.len() as u32;
        match on {
            None => {
                let ([a, b, c], [oa, ob, oc]) = (self.tris[t as usize], self.over[t as usize]);
                self.tris.extend([[0; 3]; 2]);
                self.over.extend([[NONE; 3]; 2]);
                self.set(t, [p, b, c], [oa, n, n + 1]);
                self.set(n, [p, c, a], [ob, n + 1, t]);
                self.set(n + 1, [p, a, b], [oc, t, n]);
                self.rename(ob, t, n);
                self.rename(oc, t, n + 1);
                self.todo.extend([t, n, n + 1]);
            }
            Some(k) => {
                // on an edge: both its triangles are halved
                self.turn(t, k);
                let u = self.over[t as usize][0];
                let k = self.side(u, t);
                self.turn(u, k);
                let ([a, b, c], [_, oca, oab]) = (self.tris[t as usize], self.over[t as usize]);
                let ([d, ..], [_, obd, odc]) = (self.tris[u as usize], self.over[u as usize]);
                self.tris.extend([[0; 3]; 2]);
                self.over.extend([[NONE; 3]; 2]);
                self.set(t, [p, a, b], [oab, u, n]);
                self.set(n, [p, c, a], [oca, t, n + 1]);
                self.set(n + 1, [p, d, c], [odc, n, u]);
                self.set(u, [p, b, d], [obd, n + 1, t]);
                self.rename(oca, t, n);
                self.rename(odc, u, n + 1);
                self.todo.extend([t, n, n + 1, u]);
            }
        }
        while let Some(t) = self.todo.pop() {
            let u = self.over[t as usize][0];
            if u == NONE {
                continue;
            }
            let [_, b, c] = self.tris[t as usize];
            let d = self.tris[u as usize].into_iter().find(|v| *v != b && *v != c).expect("a triangle has three corners");
            let [a, b, c] = self.tris[t as usize].map(|v| self.p(v));
            if in_circle(a, b, c, self.p(d)) {
                self.flip(t);
                self.todo.extend([t, u]);
            }
        }
        self.last = self.of[p as usize];
    }

    /// The triangle with the edge a, b, turned so that its corner 0 is opposite it.
    fn edge(&mut self, a: u32, b: u32) -> Option<u32> {
        let first = self.of[a as usize];
        let mut t = first;
        loop {
            let k = self.tris[t as usize].iter().position(|&v| v == a).expect("a triangle at the point");
            if self.tris[t as usize][(k + 1) % 3] == b {
                self.turn(t, (k + 2) % 3);
                return Some(t);
            }
            t = self.over[t as usize][(k + 1) % 3];
            if t == first || t == NONE {
                return None;
            }
        }
    }

    /// Makes a, b an edge: the edges across it are turned away. No point lies on it.
    fn force(&mut self, a: u32, b: u32) {
        let (pa, pb) = (self.p(a), self.p(b));
        // the edges it crosses, from a on
        let mut across: std::collections::VecDeque<[u32; 2]> = Default::default();
        let mut t = self.of[a as usize];
        loop {
            let k = self.tris[t as usize].iter().position(|&v| v == a).expect("a triangle at the point");
            self.turn(t, k);
            let [_, r, l] = self.tris[t as usize];
            if cross(pa, pb, self.p(r)) < 0 && cross(pa, pb, self.p(l)) > 0 {
                break;
            }
            t = self.over[t as usize][1];
        }
        loop {
            let [_, r, l] = self.tris[t as usize];
            across.push_back([r, l]);
            let u = self.over[t as usize][0];
            let k = self.side(u, t);
            self.turn(u, k);
            let d = self.tris[u as usize][0];
            if d == b {
                break;
            }
            let gone = if cross(pa, pb, self.p(d)) > 0 { l } else { r };
            let k = self.tris[u as usize].iter().position(|&v| v == gone).expect("its own corner");
            self.turn(u, k);
            t = u;
        }
        while let Some([r, l]) = across.pop_front() {
            let t = self.edge(r, l).expect("an edge not turned yet");
            let u = self.over[t as usize][0];
            let apex = self.tris[t as usize][0];
            let far = self.tris[u as usize].into_iter().find(|v| *v != r && *v != l).expect("three corners");
            let (p, q) = (self.p(apex), self.p(far));
            if cross(p, q, self.p(r)) == 0 || cross(p, q, self.p(l)) == 0 || (cross(p, q, self.p(r)) > 0) == (cross(p, q, self.p(l)) > 0) {
                across.push_back([r, l]);
                continue;
            }
            self.flip(t);
            let side = |v: u32, p: P| if v == a || v == b { 0 } else { cross(pa, pb, p).signum() };
            if side(apex, p) * side(far, q) < 0 {
                across.push_back(if side(apex, p) < 0 { [apex, far] } else { [far, apex] });
            }
        }
    }
}

/// What lies inside an odd number of the closed outlines.
pub fn fill<'a>(outlines: impl IntoIterator<Item = &'a [DVec2]> + Clone) -> Filled {
    let all = outlines.clone().into_iter().flatten().copied();
    let (lo, hi) = all.fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), p: DVec2| (lo.min(p), hi.max(p)));
    let size = (hi - lo).max_element();
    if !(size > 0.0) {
        return Filled::default();
    }
    let unit = 2f64.powi(size.log2().ceil() as i32 + 1 - BITS);
    let mut g = Edges { at: Vec::new(), find: HashMap::new(), real: Vec::new(), origin: 0.5 * (lo + hi), unit };
    let mut edges: Vec<[u32; 2]> = Vec::new();
    for o in outlines {
        let ids: Vec<u32> = o.iter().map(|&p| g.put(p)).collect();
        edges.extend(ids.iter().zip(ids.iter().cycle().skip(1)).map(|(&a, &b)| [a, b]).filter(|e| e[0] != e[1]));
    }
    let mut edges = g.cut(edges);
    // an edge two outlines share has the same on both sides
    edges.iter_mut().for_each(|e| e.sort_unstable());
    edges.sort_unstable();
    let edges: Vec<[u32; 2]> = edges.chunk_by(|a, b| a == b).filter(|same| same.len() % 2 == 1).map(|same| same[0]).collect();

    let n = g.real.len() as u32;
    let far = 1i64 << (BITS + 2);
    let mut m = Mesh { of: vec![0; n as usize + 3], at: g.at, tris: vec![[n, n + 1, n + 2]], over: vec![[NONE; 3]], last: 0, todo: Vec::new() };
    m.at.extend([[-far, -far], [far, -far], [0, far]]);
    (0..n).for_each(|p| m.insert(p));
    for &[a, b] in &edges {
        if m.edge(a, b).is_none() {
            m.force(a, b);
        }
    }
    let walls: std::collections::HashSet<[u32; 2]> = edges.iter().copied().collect();
    let is_wall = |a: u32, b: u32| walls.contains(&[a.min(b), a.max(b)]);
    let mut inside = vec![None; m.tris.len()];
    let start = m.of[n as usize];
    inside[start as usize] = Some(false);
    let mut todo = vec![start];
    let mut out = Filled { points: g.real, ..Default::default() };
    while let Some(t) = todo.pop() {
        let (v, over) = (m.tris[t as usize], m.over[t as usize]);
        let here = inside[t as usize].expect("only triangles whose side is known wait");
        if here {
            out.tris.push(v);
        }
        for k in 0..3 {
            let (a, b) = (v[(k + 1) % 3], v[(k + 2) % 3]);
            let w = is_wall(a, b);
            if w && here {
                out.rim.push([a, b]);
            }
            let u = over[k];
            if u != NONE && inside[u as usize].is_none() {
                inside[u as usize] = Some(here != w);
                todo.push(u);
            }
        }
    }
    out.tris.sort_unstable();
    out.rim.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(f: &Filled) -> f64 {
        f.tris.iter().map(|t| {
            let [a, b, c] = t.map(|i| f.points[i as usize]);
            0.5 * (b - a).perp_dot(c - a)
        }).sum()
    }

    fn square(at: f64, side: f64) -> Vec<DVec2> {
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| DVec2::new(at + side * x, at + side * y)).to_vec()
    }

    #[test]
    fn a_hole_stays_open_and_what_two_outlines_share_does() {
        let [big, hole, over] = [square(0.0, 1.0), square(0.25, 0.5), square(0.5, 1.0)];
        let f = fill([&big[..], &hole[..]]);
        assert!((area(&f) - 0.75).abs() < 1e-9 && f.points.len() == 8 && f.rim.len() == 8, "{f:?}");
        let f = fill([&big[..], &over[..]]);
        assert!((area(&f) - 1.5).abs() < 1e-7 && f.points.len() == 10, "{f:?}");
    }

    #[test]
    fn a_wavy_ring_keeps_every_point_of_its_rim() {
        let ring = |r: f64, n: usize| -> Vec<DVec2> {
            (0..n).map(|i| {
                let a = i as f64 / n as f64 * std::f64::consts::TAU;
                (r + 0.1 * r * (a * 9.0).sin()) * DVec2::from_angle(a)
            }).collect()
        };
        let (a, b) = (ring(1.0, 501), ring(0.6, 333));
        let f = fill([&a[..], &b[..]]);
        let of = |p: &[DVec2]| 0.5 * p.iter().zip(p.iter().cycle().skip(1)).map(|(a, b)| a.perp_dot(*b)).sum::<f64>();
        assert_eq!((f.points.len(), f.tris.len(), f.rim.len()), (834, 834, 834));
        assert!((area(&f) - (of(&a) - of(&b))).abs() < 1e-6);
    }
}
