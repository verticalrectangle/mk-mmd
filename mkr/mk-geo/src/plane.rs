//! Flat polygons: overlapping ones cut into triangles that each know which of them cover it ([`arrange`]), and a polygon
//! with holes as triangles of its own corners ([`tessellate`]). Points are put on a fine grid of whole numbers, so every
//! question of side is answered exactly and points in a row or on one circle do no harm.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, ensure};
use glam::DVec2;

/// Steps of the grid within which two points are one.
const NEAR: f64 = 8.0;
/// The farthest a point may lie, in steps: [`inside_circle`] stays within 128 bits with the corners of [`Net::new`].
const REACH: f64 = (1 << 26) as f64;
const FAR: i64 = 1 << 29;

type P = [i64; 2];

/// Twice the signed area of a, b, c.
fn side(a: P, b: P, c: P) -> i128 {
    let d = |p: P, i: usize| (p[i] - a[i]) as i128;
    d(b, 0) * d(c, 1) - d(b, 1) * d(c, 0)
}
/// p strictly inside the circle through a, b, c (counter-clockwise).
fn inside_circle([a, b, c]: [P; 3], p: P) -> bool {
    let [a, b, c] = [a, b, c].map(|q| {
        let (x, y) = ((q[0] - p[0]) as i128, (q[1] - p[1]) as i128);
        (x, y, x * x + y * y)
    });
    a.0 * (b.1 * c.2 - b.2 * c.1) - a.1 * (b.0 * c.2 - b.2 * c.0) + a.2 * (b.0 * c.1 - b.1 * c.0) > 0
}
/// The insides of a-b and c-d cross in one point.
fn cross(a: P, b: P, c: P, d: P) -> bool {
    let apart = |i: usize| a[i].max(b[i]) < c[i].min(d[i]) || c[i].max(d[i]) < a[i].min(b[i]);
    let across = |x: i128, y: i128| (x > 0 && y < 0) || (x < 0 && y > 0);
    !apart(0) && !apart(1) && across(side(a, b, c), side(a, b, d)) && across(side(c, d, a), side(c, d, b))
}

/// Triangles by the directed edges they have on their left.
struct Net {
    p: Vec<P>,
    t: Vec<[u32; 3]>,
    of: HashMap<[u32; 2], u32>,
}
impl Net {
    /// The points' Delaunay triangles, within three corners far away: the last three points.
    fn new(mut p: Vec<P>) -> Net {
        let n = p.len() as u32;
        p.extend([[-FAR, -FAR], [FAR, -FAR], [0, FAR]]);
        let mut net = Net { p, t: Vec::new(), of: HashMap::new() };
        net.put(None, [n, n + 1, n + 2]);
        let mut last = 0;
        for i in 0..n {
            last = net.insert(i, last);
        }
        net
    }
    fn put(&mut self, at: Option<u32>, t: [u32; 3]) -> u32 {
        let i = at.unwrap_or_else(|| {
            self.t.push(t);
            self.t.len() as u32 - 1
        });
        self.t[i as usize] = t;
        for k in 0..3 {
            self.of.insert([t[k], t[(k + 1) % 3]], i);
        }
        i
    }
    fn at(&self, i: u32) -> P {
        self.p[i as usize]
    }
    /// Puts point `i` in; `near`: a triangle to look from. One of the new triangles.
    fn insert(&mut self, i: u32, near: u32) -> u32 {
        let p = self.at(i);
        let mut home = near;
        // walk to the triangle it lies in
        while let Some(next) = {
            let t = self.t[home as usize];
            (0..3).find_map(|k| {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                (side(self.at(a), self.at(b), p) < 0).then(|| self.of[&[b, a]])
            })
        } {
            home = next;
        }
        // the triangles whose circle it breaks, and the edges round them
        let (mut bad, mut seen, mut rim) = (vec![home], HashSet::from([home]), Vec::new());
        let mut at = 0;
        while at < bad.len() {
            let t = self.t[bad[at] as usize];
            at += 1;
            for k in 0..3 {
                let e = [t[k], t[(k + 1) % 3]];
                match self.of.get(&[e[1], e[0]]) {
                    Some(o) if seen.contains(o) => {}
                    Some(&o) if inside_circle(self.t[o as usize].map(|q| self.at(q)), p) => {
                        seen.insert(o);
                        bad.push(o);
                    }
                    _ => rim.push(e),
                }
            }
        }
        // an edge met before its other side was found to be broken too is none of the rim
        rim.retain(|e| self.of.get(&[e[1], e[0]]).is_none_or(|o| !seen.contains(o)));
        for b in &bad {
            let t = self.t[*b as usize];
            for k in 0..3 {
                self.of.remove(&[t[k], t[(k + 1) % 3]]);
            }
        }
        let mut free = bad.into_iter();
        rim.into_iter().fold(home, |_, [a, b]| {
            let at = free.next();
            self.put(at, [a, b, i])
        })
    }
    /// Turns edges round until a-b is one.
    fn need(&mut self, a: u32, b: u32) {
        if self.of.contains_key(&[a, b]) || self.of.contains_key(&[b, a]) {
            return;
        }
        let (pa, pb) = (self.at(a), self.at(b));
        let mut wrong: std::collections::VecDeque<[u32; 2]> =
            self.of.keys().filter(|e| e[0] < e[1] && cross(pa, pb, self.at(e[0]), self.at(e[1]))).copied().collect();
        wrong.make_contiguous().sort_unstable();
        while let Some([c, d]) = wrong.pop_front() {
            let (l, r) = (self.of[&[c, d]], self.of[&[d, c]]);
            let tip = |t: u32| self.t[t as usize].into_iter().find(|v| *v != c && *v != d).expect("a triangle has three corners");
            let (e, f) = (tip(l), tip(r));
            // only a quad without a dent has its other diagonal inside
            if !cross(self.at(c), self.at(d), self.at(e), self.at(f)) {
                wrong.push_back([c, d]);
                continue;
            }
            self.of.remove(&[c, d]);
            self.of.remove(&[d, c]);
            self.put(Some(l), [f, d, e]);
            self.put(Some(r), [e, c, f]);
            if cross(pa, pb, self.at(e), self.at(f)) {
                wrong.push_back([e, f]);
            }
        }
    }
}

/// Points on the grid, and the segments between them.
struct Lines {
    p: Vec<P>,
    s: Vec<[u32; 2]>,
}
impl Lines {
    fn point(&mut self, q: DVec2) -> u32 {
        let close = |p: &P| DVec2::new(p[0] as f64, p[1] as f64).distance_squared(q) <= NEAR * NEAR;
        self.p.iter().position(close).unwrap_or_else(|| {
            self.p.push([q.x.round() as i64, q.y.round() as i64]);
            self.p.len() - 1
        }) as u32
    }
    /// Cuts every segment at the points that lie on it and where it crosses another, until none does. (Each round bends the
    /// pieces by less than a step; two or three do. The bound is for crossings closer to their ends than a point is wide.)
    fn settle(&mut self) {
        let of = |p: P| DVec2::new(p[0] as f64, p[1] as f64);
        for _ in 0..32 {
            let mut cuts: Vec<Vec<u32>> = vec![Vec::new(); self.s.len()];
            for (cut, &[a, b]) in cuts.iter_mut().zip(&self.s) {
                let (pa, pb) = (of(self.p[a as usize]), of(self.p[b as usize]));
                let (d, long) = (pb - pa, pa.distance(pb));
                let (lo, hi) = (pa.min(pb) - NEAR, pa.max(pb) + NEAR);
                cut.extend((0..self.p.len() as u32).filter(|&i| i != a && i != b).filter(|&i| {
                    let q = of(self.p[i as usize]);
                    let along = (q - pa).dot(d);
                    q.cmpge(lo).all() && q.cmple(hi).all() && along > 0.0 && along < long * long && (d.perp_dot(q - pa) / long).abs() <= NEAR
                }));
            }
            if cuts.iter().all(Vec::is_empty) {
                for i in 0..self.s.len() {
                    for j in 0..i {
                        let [[a, b], [c, d]] = [self.s[i], self.s[j]].map(|s| s.map(|k| self.p[k as usize]));
                        if cross(a, b, c, d) {
                            let (x, y) = (side(c, d, a) as f64, side(c, d, b) as f64);
                            let at = self.point(of(a).lerp(of(b), x / (x - y)));
                            cuts[i].push(at);
                            cuts[j].push(at);
                        }
                    }
                }
            }
            if cuts.iter().all(Vec::is_empty) {
                return;
            }
            let mut s = Vec::with_capacity(self.s.len() * 2);
            for (cut, &[a, b]) in cuts.iter_mut().zip(&self.s) {
                let from = of(self.p[a as usize]);
                cut.sort_by(|i, j| from.distance_squared(of(self.p[*i as usize])).total_cmp(&from.distance_squared(of(self.p[*j as usize]))));
                cut.push(b);
                cut.dedup();
                let mut at = a;
                for &next in cut.iter() {
                    s.push([at.min(next), at.max(next)]);
                    at = next;
                }
            }
            s.retain(|e| e[0] != e[1]);
            s.sort_unstable();
            s.dedup();
            self.s = s;
        }
    }
}

/// Is q inside the ring?
fn covers(ring: &[DVec2], q: DVec2) -> bool {
    let mut turns = 0;
    for (i, a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        let left = (b - *a).perp_dot(q - *a);
        if a.y <= q.y && b.y > q.y && left > 0.0 {
            turns += 1;
        } else if a.y > q.y && b.y <= q.y && left < 0.0 {
            turns -= 1;
        }
    }
    turns != 0
}

/// Overlapping polygons as triangles that do not: the points, the triangles (counter-clockwise), and for each triangle the
/// polygons that cover it, by place. Points nearer than `eps` become one.
pub fn arrange(polygons: &[Vec<DVec2>], eps: f64) -> Result<(Vec<DVec2>, Vec<[u32; 3]>, Vec<Vec<u32>>)> {
    let (all, _) = arranged(polygons, eps)?;
    Ok(all)
}

type Arranged = (Vec<DVec2>, Vec<[u32; 3]>, Vec<Vec<u32>>);
/// [`arrange`], and which point each corner became.
fn arranged(polygons: &[Vec<DVec2>], eps: f64) -> Result<(Arranged, Vec<u32>)> {
    let corners = polygons.iter().flatten();
    let (lo, hi) = corners.clone().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    if corners.clone().next().is_none() {
        return Ok(Default::default());
    }
    let (mid, step) = ((lo + hi) / 2.0, eps / NEAR);
    ensure!(((hi - lo).max_element() / step) < REACH, "polygons {} wide cannot be told apart to {eps}", (hi - lo).max_element());
    let mut lines = Lines { p: Vec::new(), s: Vec::new() };
    let became: Vec<u32> = corners.map(|p| lines.point((*p - mid) / step)).collect();
    let mut from = 0;
    for ring in polygons {
        let ids = &became[from..from + ring.len()];
        from += ring.len();
        lines.s.extend((0..ids.len()).map(|i| [ids[i], ids[(i + 1) % ids.len()]]).filter(|e| e[0] != e[1]));
    }
    lines.settle();
    let n = lines.p.len() as u32;
    let mut net = Net::new(lines.p);
    for [a, b] in lines.s {
        net.need(a, b);
    }
    // the points as they were given, where they were
    let mut v: Vec<DVec2> = net.p[..n as usize].iter().map(|p| mid + DVec2::new(p[0] as f64, p[1] as f64) * step).collect();
    for (p, i) in polygons.iter().flatten().rev().zip(became.iter().rev()) {
        v[*i as usize] = *p;
    }
    let boxes: Vec<[DVec2; 2]> = polygons.iter().map(|r| r.iter().fold([DVec2::INFINITY, DVec2::NEG_INFINITY], |[a, b], p| [a.min(*p), b.max(*p)])).collect();
    let (mut t, mut over) = (Vec::new(), Vec::new());
    for tri in net.t.into_iter().filter(|t| t.iter().all(|i| *i < n)) {
        let q = tri.iter().map(|i| v[*i as usize]).sum::<DVec2>() / 3.0;
        let its: Vec<u32> = (0..polygons.len()).filter(|&i| q.cmpge(boxes[i][0]).all() && q.cmple(boxes[i][1]).all() && covers(&polygons[i], q)).map(|i| i as u32).collect();
        if !its.is_empty() {
            t.push(tri);
            over.push(its);
        }
    }
    Ok(((v, t, over), became))
}

/// A polygon (the first ring) with holes (the others) as triangles of its corners, counted through all rings in their order.
pub fn tessellate(rings: &[Vec<DVec2>]) -> Result<Vec<[u32; 3]>> {
    let (lo, hi) = rings.iter().flatten().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
    let ((v, t, over), became) = arranged(rings, (hi - lo).max_element().max(f64::MIN_POSITIVE) * 1e-6)?;
    let mut corner = vec![None; v.len()];
    for (i, at) in became.iter().enumerate().rev() {
        corner[*at as usize] = Some(i as u32);
    }
    ensure!(corner.iter().all(Option::is_some), "the rings of a polygon cross");
    Ok(t.into_iter().zip(over).filter(|(_, o)| o[..] == [0]).map(|(t, _)| t.map(|i| corner[i as usize].expect("checked above"))).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle(c: DVec2, r: f64, n: usize) -> Vec<DVec2> {
        (0..n).map(|i| c + DVec2::from_angle(i as f64 / n as f64 * std::f64::consts::TAU) * r).collect()
    }
    fn area(p: &[DVec2]) -> f64 {
        (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() / 2.0
    }
    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<DVec2> {
        vec![DVec2::new(x0, y0), DVec2::new(x1, y0), DVec2::new(x1, y1), DVec2::new(x0, y1)]
    }

    /// Shapes that touch, share an edge, cross and lie in each other: every one keeps its area, and no triangle is turned.
    #[test]
    fn overlapping_shapes_keep_their_areas() {
        let shapes = [
            rect(0.0, 0.0, 10.0, 8.0), rect(10.0, 0.0, 14.0, 8.0), circle(DVec2::new(9.0, 4.0), 3.0, 40), circle(DVec2::new(9.0, 4.0), 1.0, 24),
            rect(2.0, 3.99, 13.0, 4.01), rect(0.0, 2.0, 5.0, 8.0),
        ];
        let (v, t, over) = arrange(&shapes, 1e-5).unwrap();
        let size = |t: &[u32; 3]| area(&t.map(|i| v[i as usize]));
        assert!(t.iter().all(|t| size(t) > 0.0));
        for (i, s) in shapes.iter().enumerate() {
            let got: f64 = t.iter().zip(&over).filter(|(_, o)| o.contains(&(i as u32))).map(|(t, _)| size(t)).sum();
            assert!((got - area(s)).abs() < 1e-3, "shape {i}: {got} of {}", area(s));
        }
    }

    #[test]
    fn a_plate_with_holes_is_filled_and_its_holes_are_not() {
        let rings = [rect(0.0, 0.0, 0.06, 0.1), circle(DVec2::new(0.03, 0.03), 0.02, 72), rect(0.01, 0.06, 0.05, 0.09)];
        let t = tessellate(&rings).unwrap();
        let v: Vec<DVec2> = rings.concat();
        let got: f64 = t.iter().map(|t| area(&t.map(|i| v[i as usize]))).sum();
        assert!((got - (area(&rings[0]) - area(&rings[1]) - area(&rings[2]))).abs() < 1e-12);
        assert_eq!(t.len(), v.len() + 2);
    }
}
