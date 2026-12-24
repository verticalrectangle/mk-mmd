//! Distances to a closed surface: how far a point is outside or inside, where the nearest point lies, how far apart two solids
//! are or how deep one stands in the other.

use crate::poly::Poly;
use crate::probe::{LEAF, Probe};
use glam::DVec3;
use std::collections::HashMap;

/// The nearest point of a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Near {
    /// Distance: positive outside, negative inside.
    pub d: f64,
    pub point: DVec3,
    /// Unit normal of the surface there (of an edge or a corner: the mean of its faces').
    pub normal: DVec3,
    pub face: u32,
}

/// Two solids beside each other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    /// How far apart they are; negative: how deep one stands in the other.
    pub d: f64,
    /// Where: a point of the first and one of the second.
    pub a: DVec3,
    pub b: DVec3,
}

/// A surface that can be asked for distances. A closed one wound outward tells inside from outside.
pub struct Solid {
    pub v: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    pub probe: Probe,
    face_normal: Vec<DVec3>,
    /// Sum of the two faces' normals, for the edges ab, bc, ca of each triangle.
    edge_normal: Vec<[DVec3; 3]>,
    vertex_normal: Vec<DVec3>,
}

/// Which part of a triangle is nearest.
#[derive(Clone, Copy)]
enum Part {
    Face,
    Edge(usize),
    Corner(usize),
}

impl Solid {
    pub fn new(v: Vec<DVec3>, tris: Vec<[u32; 3]>) -> Solid {
        let probe = Probe::new(&v, &tris);
        let at = |i: u32| v[i as usize];
        let face_normal: Vec<DVec3> =
            tris.iter().map(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).normalize_or_zero()).collect();
        let mut vertex_normal = vec![DVec3::ZERO; v.len()];
        let mut edges: HashMap<[u32; 2], DVec3> = HashMap::with_capacity(tris.len() * 2);
        for (t, n) in tris.iter().zip(&face_normal) {
            for k in 0..3 {
                let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                *edges.entry([a.min(b), a.max(b)]).or_default() += *n;
                let angle = (at(b) - at(a)).normalize_or_zero().dot((at(c) - at(a)).normalize_or_zero()).clamp(-1.0, 1.0).acos();
                vertex_normal[a as usize] += *n * angle;
            }
        }
        let edge_normal =
            tris.iter().map(|t| [0, 1, 2].map(|k| edges[&[t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3])]])).collect();
        Solid { v, tris, probe, face_normal, edge_normal, vertex_normal }
    }

    pub fn from_poly(p: &Poly) -> Solid {
        Solid::new(p.v.clone(), p.triangles().0)
    }

    /// The nearest point of the surface to `p`.
    pub fn nearest(&self, p: DVec3) -> Option<Near> {
        self.nearest_within(p, f64::INFINITY)
    }

    /// The nearest point no farther than `reach`.
    pub fn nearest_within(&self, p: DVec3, reach: f64) -> Option<Near> {
        let (nodes, tris) = (&self.probe.nodes, &self.probe.tris);
        if tris.is_empty() {
            return None;
        }
        let away = |i: usize| {
            let n = &nodes[i];
            (p.clamp(n.lo, n.hi) - p).length_squared()
        };
        let mut best = (reach * reach, None);
        // halved at every step: 64 deep is more than there can be triangles for
        let mut stack = [(0usize, 0usize, 0usize, 0f64); 64];
        stack[0] = (0, 0, tris.len(), away(0));
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let (node, first, count, d) = stack[top];
            if d > best.0 {
                continue;
            }
            if count <= LEAF {
                for t in &tris[first..first + count] {
                    let (q, part) = nearest_on(p, t.a, t.a + t.e1, t.a + t.e2);
                    let d = (q - p).length_squared();
                    if d < best.0 || (best.1.is_none() && d <= best.0) {
                        best = (d, Some((q, part, t.index)));
                    }
                }
                continue;
            }
            let half = count / 2;
            let (l, r) = (node + 1, node + nodes[node].right as usize);
            let (left, right) = ((l, first, half, away(l)), (r, first + half, count - half, away(r)));
            [stack[top], stack[top + 1]] = if left.3 <= right.3 { [right, left] } else { [left, right] };
            top += 2;
        }
        let (q, part, t) = best.1?;
        let f = t as usize;
        let n = match part {
            Part::Face => self.face_normal[f],
            Part::Edge(k) => self.edge_normal[f][k],
            Part::Corner(k) => self.vertex_normal[self.tris[f][k] as usize],
        };
        let d = best.0.sqrt();
        let inside = (p - q).dot(n) < 0.0;
        Some(Near { d: if inside { -d } else { d }, point: q, normal: n.normalize_or(self.face_normal[f]), face: t })
    }

    /// Signed distance: positive outside, negative inside; infinite when there is no surface.
    pub fn distance(&self, p: DVec3) -> f64 {
        self.nearest(p).map_or(f64::INFINITY, |n| n.d)
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        self.v.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), &p| (lo.min(p), hi.max(p)))
    }

    /// How far another solid is from this one, or how deep they stand in each other (the deepest corner of either).
    pub fn gap(&self, other: &Solid) -> Option<Gap> {
        let mut deepest: Option<Gap> = None;
        let mut near: Vec<Gap> = Vec::new();
        for (from, to, turned) in [(self, other, false), (other, self, true)] {
            let (lo, hi) = to.bounds();
            let mut used = vec![false; from.v.len()];
            from.tris.iter().flatten().for_each(|&i| used[i as usize] = true);
            let mut best = f64::INFINITY;
            for (i, &p) in from.v.iter().enumerate() {
                // outside the other's box and farther than the nearest so far: no news
                let away = (p.clamp(lo, hi) - p).length();
                if !used[i] || (away > 0.0 && (away >= best || deepest.is_some())) {
                    continue;
                }
                let Some(n) = to.nearest(p) else { return None };
                let g = Gap { d: n.d, a: if turned { n.point } else { p }, b: if turned { p } else { n.point } };
                if n.d < 0.0 {
                    if deepest.is_none_or(|x| n.d < x.d) {
                        deepest = Some(g);
                    }
                } else if n.d < best {
                    best = n.d;
                    near.push(g);
                }
            }
        }
        if deepest.is_some() {
            return deepest;
        }
        near.sort_by(|a, b| a.d.total_cmp(&b.d));
        near.truncate(6);
        // from the nearest corners on to where two edges pass each other: each point's nearest on the other, in turn
        for g in &mut near {
            for _ in 0..40 {
                let (Some(b), before) = (other.nearest(g.a), g.d) else { break };
                let Some(a) = self.nearest(b.point) else { break };
                if a.d < 0.0 || b.d < 0.0 {
                    return Some(Gap { d: 0.0, a: a.point, b: b.point });
                }
                *g = Gap { d: (a.point - b.point).length(), a: a.point, b: b.point };
                if before - g.d < 1e-12 {
                    break;
                }
            }
        }
        near.into_iter().min_by(|a, b| a.d.total_cmp(&b.d))
    }
}

/// The nearest point of a triangle, and which part of it.
fn nearest_on(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, Part) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, Part::Corner(0));
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, Part::Corner(1));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (a + ab * (d1 / (d1 - d3)), Part::Edge(0));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, Part::Corner(2));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (a + ac * (d2 / (d2 - d6)), Part::Edge(2));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), Part::Edge(1));
    }
    let n = 1.0 / (va + vb + vc);
    (a + ab * (vb * n) + ac * (vc * n), Part::Face)
}
