//! A surface cut by a plane.
//!
//! `segs = plane_cut(verts, tris, origin, normal)`: the pieces (n, 2, 3) where a plane cuts the triangles.
//! `r = ring_radii(from, along, rays, far, low, high)`: in the plane, the pieces from `from` (n, 2) along `along` (n, 2) as
//! unit rays (m, 2) from the origin meet them: how far the nearest crossing is (`far`: the farthest) of those between `low`
//! and `high`; nan where there is none.
//! `convex_hull(p)`: the corners (h, 2) of the hull round points (n, 2), counter-clockwise; places nearer than 1e-9 are one.

use super::*;
use std::f64::consts::{PI, TAU};
use std::ops::Range;

pub const WORDS: &[Word] = &[("plane_cut", plane_cut), ("ring_radii", ring_radii), ("convex_hull", convex_hull)];

fn plane_cut(c: &Call) -> Res<Value> {
    c.only(&["verts", "tris", "origin", "normal"])?;
    let (verts, tris) = (array(c, 0, "verts")?, array(c, 1, "tris")?);
    if verts.shape().last() != Some(&3) || tris.shape().last() != Some(&3) {
        return Err(value_error("verts and tris: rows of 3 are needed"));
    }
    let (o, n) = (point(c, 2, "origin")?, point(c, 3, "normal")?);
    let segs = verts.read(|v: &[f64]| {
        let v = v.as_chunks::<3>().0;
        // as numpy's `(v - o) @ n` rounds: which side a vertex on the plane is on hangs on the last bit
        let d: Vec<f64> = v.iter().map(|v| DVec3::from(*v) - o).map(|p| p.z.mul_add(n.z, p.x.mul_add(n.x, p.y * n.y))).collect();
        tris.read(|t: &[i64]| {
            let mut segs = Vec::new();
            for t in t.as_chunks::<3>().0 {
                let t = t.map(|v| v as usize);
                let up = [d[t[0]] > 0.0, d[t[1]] > 0.0, d[t[2]] > 0.0];
                let count = up[0] as u8 + up[1] as u8 + up[2] as u8;
                if count == 0 || count == 3 {
                    continue;
                }
                // the corner that is alone on its side
                let k = up.iter().position(|u| *u == (count == 1)).expect("one is");
                let i = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
                let [p0, p1, p2] = i.map(|i| DVec3::from(v[i]));
                let [d0, d1, d2] = i.map(|i| d[i]);
                segs.push((p0 + (p1 - p0) * (d0 / (d0 - d1))).to_array());
                segs.push((p0 + (p2 - p0) * (d0 / (d0 - d2))).to_array());
            }
            segs
        })
    });
    let count = segs.len() / 2;
    Ok(Array::floats(segs.into_flattened(), &[count, 2, 3]).value())
}

fn ring_radii(c: &Call) -> Res<Value> {
    c.only(&["from", "along", "rays", "far", "low", "high"])?;
    let (from, along, rays) = (rows::<2>(c, 0, "from")?, rows::<2>(c, 1, "along")?, rows::<2>(c, 2, "rays")?);
    let (far, low, high) = (flag(c, 3, "far")?, c.number(4, "low", 0.0)?, c.number(5, "high", f64::INFINITY)?);
    let pieces: Vec<_> = from.iter().zip(&along).map(|(a, e)| (*a, *e, a[0] * e[1] - a[1] * e[0])).collect();
    // rays that go round once, from the first on, are found by their angle: a piece meets those between its ends
    let angle = |p: &[f64; 2]| p[1].atan2(p[0]);
    let start = rays.first().map_or(0.0, angle);
    let turned = |a: f64| (a - start).rem_euclid(TAU);
    let turns: Vec<f64> = rays.iter().map(|d| turned(angle(d))).collect();
    let round = turns.is_sorted() && low >= 0.0;
    let none = if far { f64::NEG_INFINITY } else { f64::INFINITY };
    let mut r = vec![none; rays.len()];
    for (a, e, cross) in &pieces {
        let mut meet = |rays_: Range<usize>| {
            for (r, d) in r[rays_.clone()].iter_mut().zip(&rays[rays_]) {
                let den = d[0] * e[1] - d[1] * e[0];
                if den.abs() <= 1e-14 {
                    continue;
                }
                let t = cross / den;
                let s = (a[0] * d[1] - a[1] * d[0]) / den;
                if s >= -1e-9 && s <= 1.0 + 1e-9 && t >= low && t <= high {
                    *r = if far { r.max(t) } else { r.min(t) };
                }
            }
        };
        let long = e[0] * e[0] + e[1] * e[1];
        if !round || cross.abs() <= 1e-6 * long {
            meet(0..rays.len()); // it goes through the middle, or straight away from it
            continue;
        }
        let (from, to) = (turned(angle(a)), turned(angle(&[a[0] + e[0], a[1] + e[1]])));
        let wide = (to - from + PI).rem_euclid(TAU) - PI;
        // a piece counts as a hair longer than it is
        let more = 1e-9 * long / cross.abs() + 1e-9;
        let (from, to) = (from + wide.min(0.0) - more, from + wide.max(0.0) + more);
        for turn in [-TAU, 0.0, TAU] {
            let at = |x: f64| turns.partition_point(|t| *t < x);
            meet(at(from + turn)..at((to + turn).next_up()));
        }
    }
    let r = r.into_iter().map(|r| if r.is_finite() { r } else { f64::NAN });
    Ok(of_floats(r.collect()))
}

fn convex_hull(c: &Call) -> Res<Value> {
    c.only(&["p"])?;
    let mut p = rows::<2>(c, 0, "p")?;
    p.iter_mut().flatten().for_each(|x| *x = (*x * 1e9).round_ties_even() / 1e9);
    p.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return Ok(of_rows(p));
    }
    let left = |o: &[f64; 2], a: &[f64; 2], b: &[f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]) > 0.0;
    let chain = |p: &mut dyn Iterator<Item = &[f64; 2]>| {
        let mut out: Vec<[f64; 2]> = Vec::new();
        for q in p {
            while out.len() >= 2 && !left(&out[out.len() - 2], &out[out.len() - 1], q) {
                out.pop();
            }
            out.push(*q);
        }
        out.pop();
        out
    };
    let mut hull = chain(&mut p.iter());
    hull.extend(chain(&mut p.iter().rev()));
    Ok(of_rows(hull))
}
