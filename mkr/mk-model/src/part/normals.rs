//! The custom normals of an imported mesh of triangles, as Blender keeps and answers them.
//!
//! The corners round a vertex joined across smooth edges are a fan. A fan has a space: `lnor` (the sum of its faces'
//! normals by corner angle, normalised), `ra` the mean angle from `lnor` to its edges, `r` an edge flattened square to
//! `lnor`, `o = lnor × r` and `span`, the turn from `r` to the fan's other border (a whole turn when it is closed). An
//! open fan's `r` is the border its last corner's face leaves by, and its span is taken with the polynomial `acos` too. A
//! custom normal is two 16-bit steps of it: its angle from `lnor` in units of `ra`, its turn from `r` in units of `span`.
//! `mkr_rig::meshcache` tells the same numbers from the other side; its 32-bit steps are kept here because the rounding
//! of a tiny triangle shows.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{DVec3, Vec3};
use rayon::prelude::*;

use super::mesh::Users;

#[inline]
fn v3(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

/// The polynomial Blender takes for `acos` where normals are concerned (within 4.5e-5 rad); the last bits of a small `x` go.
#[allow(clippy::excessive_precision)]
fn acos_approx32(x: f32) -> f32 {
    let f = 1.0 - (1.0 - x.abs().min(1.0));
    let a = (1.0 - f).sqrt() * (FRAC_PI_2 + f * (-0.213_300_989 + f * (0.077_980_478 + f * -0.021_640_95)));
    if x < 0.0 { std::f32::consts::PI - a } else { a }
}

#[inline]
fn dot32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `v` over its length in 32-bit steps, zero for one that has none.
#[inline]
pub fn unit32(v: [f32; 3]) -> [f32; 3] {
    let l = dot32(v, v);
    if l <= 1e-35 {
        return [0.0; 3];
    }
    let l = l.sqrt();
    v.map(|x| x / l)
}

/// What `n` corners that each ask for the direction `v` ask for together: their mean, in 32-bit steps.
fn mean(v: [f32; 3], n: usize) -> [f32; 3] {
    let l = v3(v).length() as f32;
    if l <= 0.0 {
        return [0.0; 3];
    }
    let v = v.map(|x| x * (1.0 / l));
    let mut sum = [0.0f32; 3];
    for _ in 0..n {
        for k in 0..3 {
            sum[k] += v[k];
        }
    }
    sum.map(|x| x * (1.0 / n as f32))
}

/// Newell's sum in 32-bit floats from the last corner, normalised; a triangle of no area looks up.
pub fn face_normals(p: &[[f32; 3]], cv: &[u32]) -> Vec<[f32; 3]> {
    cv.par_chunks_exact(3)
        .map(|t| {
            let mut n = [0.0f32; 3];
            let mut u = p[t[2] as usize];
            for &c in t {
                let v = p[c as usize];
                n[0] += (u[1] - v[1]) * (u[2] + v[2]);
                n[1] += (u[2] - v[2]) * (u[0] + v[0]);
                n[2] += (u[0] - v[0]) * (u[1] + v[1]);
                u = v;
            }
            let l = dot32(n, n);
            // the rounding of a flat triangle's sum is a direction like any other: two of them may cancel in a fan
            if l <= 1e-35 {
                return [0.0, 0.0, 1.0];
            }
            let k = 1.0 / l.sqrt();
            n.map(|x| x * k)
        })
        .collect()
}

#[inline]
fn next(c: usize) -> usize {
    if c % 3 == 2 { c - 2 } else { c + 1 }
}

#[inline]
fn prev(c: usize) -> usize {
    if c % 3 == 0 { c + 2 } else { c - 1 }
}

pub struct Fans {
    /// Each corner's fan, numbered by the rank of its least corner.
    pub of_corner: Vec<u32>,
    pub smooth_edges: Vec<bool>,
    /// Fan f's corners, ascending: `corners[offsets[f] .. offsets[f + 1]]`.
    pub offsets: Vec<u32>,
    pub corners: Vec<u32>,
    pub vertex: Vec<u32>,
    /// The far ends of the edges `r` and the span's end come from (one vertex in a closed fan).
    reference: Vec<u32>,
    other: Vec<u32>,
}

/// A fan's own frame: `lnor` its normal, `ra` the mean angle from it to the fan's edges, `r` the edge it is measured from
/// flattened square to it, `span` the turn from there to the other border (a whole one when the fan is closed).
#[derive(Clone, Copy, Default)]
pub struct Space {
    lnor: Vec3,
    ra: f32,
    r: Vec3,
    o: Vec3,
    span: f32,
    /// A border runs along the normal and gives no direction to turn from: any other normal asked for is none.
    stands: bool,
}

/// The normal of the vertex the corners `corners` share: their faces' normals by the corners' angles.
fn normal_at(p: &[[f32; 3]], cv: &[u32], faces: &[[f32; 3]], corners: impl Iterator<Item = u32>) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    for c in corners {
        let c = c as usize;
        let at = p[cv[c] as usize];
        let [a, b] = [prev(c), next(c)].map(|w| {
            let q = p[cv[w] as usize];
            unit32([q[0] - at[0], q[1] - at[1], q[2] - at[2]])
        });
        let w = acos_approx32(dot32(a, b));
        let n = faces[c / 3];
        for k in 0..3 {
            sum[k] += n[k] * w;
        }
    }
    unit32(sum)
}

/// The normals over all their faces of the vertices `wanted`.
fn whole(p: &[[f32; 3]], cv: &[u32], faces: &[[f32; 3]], wanted: impl Fn(u32) -> bool) -> HashMap<u32, [f32; 3]> {
    let mut round: Vec<(u32, u32)> = cv.iter().zip(0..).filter(|(v, _)| wanted(**v)).map(|(&v, c)| (v, c)).collect();
    round.sort_unstable();
    round.chunk_by(|a, b| a.0 == b.0).map(|g| (g[0].0, normal_at(p, cv, faces, g.iter().map(|x| x.1)))).collect()
}

/// A vertex whose file gives it no normal asks for its own, over all its faces.
pub fn fill(custom: &mut [[f32; 3]], p: &[[f32; 3]], cv: &[u32], faces: &[[f32; 3]]) {
    if custom.contains(&[0.0; 3]) {
        for (v, n) in whole(p, cv, faces, |v| custom[v as usize] == [0.0; 3]) {
            custom[v as usize] = n;
        }
    }
}

impl Fans {
    pub fn new(nv: usize, cv: &[u32], users: &[Users], sharp: &[bool]) -> Fans {
        debug_assert!(cv.iter().all(|&v| (v as usize) < nv));
        let smooth_edges: Vec<bool> = users
            .par_iter()
            .zip(sharp)
            .map(|(u, &s)| u.count == 2 && !s && cv[u.first as usize] == cv[next(u.second as usize)])
            .collect();
        let nl = cv.len();
        // The corner across the smooth edge a corner is entered by, and across the one it is left by.
        const NONE: u32 = u32::MAX;
        let (mut on, mut back) = (vec![NONE; nl], vec![NONE; nl]);
        for (u, _) in users.iter().zip(&smooth_edges).filter(|(_, s)| **s) {
            for (a, b) in [(u.first, u.second), (u.second, u.first)] {
                let entered = next(a as usize);
                on[entered] = b;
                back[b as usize] = entered as u32;
            }
        }
        // A closed fan goes from its least corner, an open one from the corner that is left by a border.
        let mut of_corner = vec![NONE; nl];
        let mut corners = Vec::with_capacity(nl);
        let mut offsets = Vec::with_capacity(nv + nv / 8 + 1);
        let (mut reference, mut other) = (Vec::with_capacity(nv + nv / 8), Vec::with_capacity(nv + nv / 8));
        let mut vertex = Vec::with_capacity(nv + nv / 8);
        offsets.push(0);
        for least in 0..nl as u32 {
            if of_corner[least as usize] != NONE {
                continue;
            }
            let mut start = least;
            while back[start as usize] != NONE {
                start = back[start as usize];
                if start == least {
                    break;
                }
            }
            let closed = back[start as usize] != NONE;
            let fan = vertex.len() as u32;
            let mut c = start;
            let last = loop {
                of_corner[c as usize] = fan;
                corners.push(c);
                let n = on[c as usize];
                if n == NONE || n == start {
                    break c;
                }
                c = n;
            };
            let first = cv[next(start as usize)];
            vertex.push(cv[start as usize]);
            reference.push(first);
            other.push(if closed { first } else { cv[prev(last as usize)] });
            offsets.push(corners.len() as u32);
        }
        Fans {
            of_corner,
            smooth_edges,
            offsets,
            corners,
            vertex,
            reference,
            other,
        }
    }

    pub fn len(&self) -> usize {
        self.vertex.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vertex.is_empty()
    }

    /// Every fan's space on the positions `p` with the faces' normals `faces`.
    pub fn spaces(&self, p: &[[f32; 3]], cv: &[u32], faces: &[[f32; 3]]) -> Vec<Space> {
        let mut own: Vec<[f32; 3]> = (0..self.len()).into_par_iter().map(|f| self.normal(f, p, cv, faces)).collect();
        // a fan whose faces cancel takes the normal of its whole vertex
        if own.contains(&[0.0; 3]) {
            let lost: HashSet<u32> = own.iter().zip(&self.vertex).filter(|(n, _)| **n == [0.0; 3]).map(|(_, &v)| v).collect();
            let whole = whole(p, cv, faces, |v| lost.contains(&v));
            for (n, v) in own.iter_mut().zip(&self.vertex).filter(|(n, _)| **n == [0.0; 3]) {
                *n = whole[v];
            }
        }
        own.par_iter().enumerate().map(|(f, &n)| self.space(f, n, p, cv)).collect()
    }

    fn corners_of(&self, f: usize) -> &[u32] {
        &self.corners[self.offsets[f] as usize..self.offsets[f + 1] as usize]
    }

    /// Fan `f`'s own normal.
    fn normal(&self, f: usize, p: &[[f32; 3]], cv: &[u32], faces: &[[f32; 3]]) -> [f32; 3] {
        match self.corners_of(f) {
            // a corner alone needs no angle, which a triangle of no area may not have
            [c] => faces[*c as usize / 3],
            corners => normal_at(p, cv, faces, corners.iter().copied()),
        }
    }

    fn space(&self, f: usize, own: [f32; 3], p: &[[f32; 3]], cv: &[u32]) -> Space {
        let v = self.vertex[f] as usize;
        let at = p[v];
        let corners = self.corners_of(f);
        let dir = |w: u32| {
            let q = p[w as usize];
            unit32([q[0] - at[0], q[1] - at[1], q[2] - at[2]])
        };
        let own = Vec3::from(own);
        let to = |w: u32| Vec3::from(dir(w));
        let (rv, ov) = (self.reference[f], self.other[f]);
        let (first, last) = (to(rv), to(ov));
        let stands = |e: Vec3| e.dot(own).abs() >= 1.0 - 1e-4;
        // faces that cancel may leave no normal at all: the rest is worked out around none
        if stands(first) || stands(last) {
            return Space { lnor: own, stands: true, ..Space::default() };
        }
        // each edge once: a corner's next one, and an open fan's other border
        let mut ra: f32 = corners.iter().map(|&c| acos_approx32(to(cv[next(c as usize)]).dot(own))).sum();
        let mut n = corners.len();
        if rv != ov {
            ra += acos_approx32(last.dot(own));
            n += 1;
        }
        let ra = ra / n as f32;
        let flat = |e: Vec3| unit(e - own * e.dot(own));
        let r = flat(first);
        let o = unit(own.cross(r));
        let mut span = TAU;
        if rv != ov {
            let other = flat(last);
            let d = r.dot(other);
            if d < 1.0 - 1e-4 {
                let a = acos_approx32(d);
                span = if o.dot(other) < 0.0 { TAU - a } else { a };
            }
        }
        Space { lnor: own, ra, r, o, span, stands: false }
    }

    /// The two steps each fan keeps of its vertex's normal in `custom` (none: the fan's own).
    pub fn store(&self, spaces: &[Space], custom: &[[f32; 3]]) -> Vec<[i16; 2]> {
        spaces
            .par_iter()
            .zip(&self.vertex)
            .enumerate()
            .map(|(f, (s, &v))| {
                // in 32-bit floats: the acos of a dot product one step short of 1 is 3.5e-4, so every rounding shows
                let n = Vec3::from(mean(custom[v as usize], (self.offsets[f + 1] - self.offsets[f]) as usize));
                if n == Vec3::ZERO || (n - s.lnor).abs().max_element() <= 1e-4 {
                    return [0, 0];
                }
                if s.stands {
                    return [i16::MAX, 0];
                }
                // a share of the angle `most`, or of what a whole turn leaves beyond it
                let step = |a: f32, most: f32| {
                    let share = if a > most { -(TAU - a) / (TAU - most) } else { a / most };
                    (share * 32767.0).round() as i16
                };
                let cos = n.dot(s.lnor);
                let alpha = step(acos_approx32(cos), s.ra);
                let flat = unit(n - s.lnor * cos);
                let cos = flat.dot(s.r);
                if cos >= 1.0 - 1e-4 {
                    return [alpha, 0];
                }
                let b = acos_approx32(cos);
                [alpha, step(if flat.dot(s.o) < 0.0 { TAU - b } else { b }, s.span)]
            })
            .collect()
    }

    /// Each corner's normal in the spaces `spaces` of any shape.
    pub fn corner_normals(&self, spaces: &[Space], stored: &[[i16; 2]]) -> Vec<[f32; 3]> {
        let fans: Vec<[f32; 3]> = spaces.par_iter().zip(stored).map(|(s, &ab)| decode(s, ab)).collect();
        self.of_corner.par_iter().map(|&f| fans[f as usize]).collect()
    }
}

fn decode(s: &Space, ab: [i16; 2]) -> [f32; 3] {
    if ab == [0, 0] {
        return s.lnor.to_array();
    }
    if s.stands {
        return [0.0; 3];
    }
    let angle = |step: i16, most: f32| {
        let share = step as f32 / 32767.0;
        if share >= 0.0 { (share * most) as f64 } else { std::f64::consts::TAU + (share * (TAU - most)) as f64 }
    };
    let turn = |a: f64| {
        let (sin, cos) = a.sin_cos();
        (sin as f32, cos as f32)
    };
    let ((sa, ca), (sb, cb)) = (turn(angle(ab[0], s.ra)), turn(angle(ab[1], s.span)));
    (s.lnor * ca + s.r * (sa * cb) + s.o * (sa * sb)).to_array()
}

/// `v` over its length, nothing for nothing: a division, not a product with the inverse (the last bit).
fn unit(v: Vec3) -> Vec3 {
    let n = v.dot(v).sqrt();
    if n > 1e-35 { v / n } else { Vec3::ZERO }
}

/// Two shapes of the mesh, each vertex moved by a tenth of its shortest edge (`mesh_dump.probes`: numpy's stream of seed
/// 0), with their corner normals.
pub fn probes(fans: &Fans, p: &[[f32; 3]], edges: &[[u32; 2]], cv: &[u32], stored: &[[i16; 2]]) -> Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)> {
    let mut short = vec![f64::INFINITY; p.len()];
    for e in edges {
        let l = (v3(p[e[0] as usize]) - v3(p[e[1] as usize])).length();
        for &v in e {
            short[v as usize] = short[v as usize].min(l);
        }
    }
    let mut rng = mk_base::rng::Rng::new(0i32);
    let shapes: Vec<Vec<[f32; 3]>> = (0..2)
        .map(|_| {
            p.iter()
                .zip(&short)
                .map(|(q, &s)| {
                    let s = if s.is_finite() { 0.1 * s } else { 0.0 };
                    q.map(|x| (x as f64 + rng.standard_normal() * s) as f32)
                })
                .collect()
        })
        .collect();
    shapes
        .into_par_iter()
        .map(|q| {
            let faces = face_normals(&q, cv);
            let n = fans.corner_normals(&fans.spaces(&q, cv, &faces), stored);
            (q, n)
        })
        .collect()
}
