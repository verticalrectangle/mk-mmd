//! `clearance`: how near things that fly past a character come to it: their boxes in the world against the character's own
//! collision bodies, exact.

use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use mk_base::pyjson::Repr;
use mkr_solve::geom::{Kind, Shape, Shapes};
use rayon::prelude::*;
use serde_json::json;

use super::context::{Context, Table, list};
use super::need::{Need, posed_shapes};
use super::{Compute, Run};
use crate::common::matches;

type Box3 = [DVec3; 2];

fn to_box(p: DVec3, b: &Box3) -> f64 {
    (p - p.clamp(b[0], b[1])).length()
}

/// The least distance between the segments a and b (Ericson, Real-Time Collision Detection 5.1.9), points as segments of
/// no length among them.
fn segments([p1, q1]: [DVec3; 2], [p2, q2]: [DVec3; 2]) -> f64 {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    let (long1, long2) = (a > 1e-18, e > 1e-18);
    let (s, t) = match (long1, long2) {
        (false, false) => (0.0, 0.0),
        (false, true) => (0.0, (f / e).clamp(0.0, 1.0)),
        (true, false) => ((-d1.dot(r) / a).clamp(0.0, 1.0), 0.0),
        (true, true) => {
            let (b, c) = (d1.dot(d2), d1.dot(r));
            let den = a * e - b * b;
            let s = if den > 1e-12 * a * e { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.0 };
            let t = (b * s + f) / e;
            let kept = t.clamp(0.0, 1.0);
            (if kept != t { ((b * kept - c) / a).clamp(0.0, 1.0) } else { s }, kept)
        }
    };
    (p1 + d1 * s - p2 - d2 * t).length()
}

/// The least distance from a segment to a box: convex along the segment, so a search in thirds finds it.
fn segment_to_box(a: DVec3, b: DVec3, x: &Box3) -> f64 {
    let at = |t: f64| to_box(a + t * (b - a), x);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let (t1, t2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if at(t1) <= at(t2) { hi = t2 } else { lo = t1 }
    }
    at((lo + hi) / 2.0)
}

fn corner(k: usize, half: DVec3) -> DVec3 {
    let sign = |b: usize| if k >> b & 1 == 0 { -1.0 } else { 1.0 };
    DVec3::new(sign(2), sign(1), sign(0)) * half
}

fn edges() -> impl Iterator<Item = (usize, usize)> + Clone {
    (0..8).flat_map(|i| [1, 2, 4].map(move |b| (i, i | b))).filter(|(i, j)| i != j)
}

/// The least distance between a turned box (centre, axes, half sizes) and an upright one, 0 where they overlap: from a
/// corner of one to the other or between an edge of each, unless no axis parts them.
fn box_to_box(c: DVec3, r: &DMat3, half: DVec3, x: &Box3) -> f64 {
    let (mid, own) = ((x[0] + x[1]) / 2.0, (x[1] - x[0]) / 2.0);
    let upright = [DVec3::X, DVec3::Y, DVec3::Z];
    let turned = [r.x_axis, r.y_axis, r.z_axis];
    let crossed = upright.iter().flat_map(|u| turned.iter().map(|t| u.cross(*t)));
    let apart = upright.iter().chain(&turned).copied().chain(crossed).any(|n| {
        let l = n.length();
        if l <= 1e-9 {
            return false; // parallel edges
        }
        let n = n / l;
        let reach = own.dot(n.abs()) + (r.transpose() * n).abs().dot(half);
        (c - mid).dot(n).abs() > reach + 1e-12
    });
    if !apart {
        return 0.0;
    }
    let v: [DVec3; 8] = std::array::from_fn(|k| c + *r * corner(k, half));
    let u: [DVec3; 8] = std::array::from_fn(|k| mid + corner(k, own));
    let mut d = v.iter().map(|p| to_box(*p, x)).fold(f64::INFINITY, f64::min);
    let inv = r.transpose();
    for p in &u {
        d = d.min(to_box(inv * (*p - c), &[-half, half]));
    }
    // An edge pair is no nearer than the boxes' bounds are.
    let (mut lo, mut hi) = (v[0], v[0]);
    v.iter().for_each(|p| (lo, hi) = (lo.min(*p), hi.max(*p)));
    if (lo - x[1]).max(x[0] - hi).max(DVec3::ZERO).length() < d {
        for (i, j) in edges() {
            for (k, l) in edges() {
                d = d.min(segments([v[i], v[j]], [u[k], u[l]]));
            }
        }
    }
    d
}

/// The gap from an upright box to a body: to its core, less its radius. Where the cores overlap it is minus the radius.
fn gap(s: &Shape, x: &Box3) -> Result<f64> {
    let (c, b) = (DVec3::from_array(s.c), DVec3::from_array(s.b));
    Ok(match s.kind {
        Kind::Sphere => to_box(c, x) - s.r,
        Kind::Capsule => segment_to_box(c, b, x) - s.r,
        Kind::Box => {
            let half = (DVec3::from_array(s.half) - s.rnd).max(DVec3::ZERO);
            box_to_box(c, &DMat3::from_cols_array(&s.m).transpose(), half, x) - s.rnd
        }
        Kind::Cylinder => bail!("clearance: a cylinder is a scene collider, never a model's body"),
    })
}

pub fn clearance<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, rig) = ctx.cast(args)?;
    let Some(rig) = rig else { bail!("clearance: needs the model's rig.json (cast with rig/asset, or rig = path)") };
    let patterns = list(args, "objects");
    if patterns.is_empty() {
        bail!("clearance: give `objects` (names or fnmatch patterns of the things that fly past)");
    }
    patterns.iter().for_each(|p| need.boxes(p));
    let mut shapes = Shapes::default();
    shapes.add_model(&rig.rig.bodies, &arm, &Default::default());
    shapes.finish();
    need.bones(&arm, shapes.sources.iter().map(|s| s.2.as_str()));
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let boxes: Vec<_> = data.boxes().iter().filter(|b| patterns.iter().any(|p| matches(&b.0, p))).collect();
        if boxes.is_empty() {
            bail!("clearance: no object matches {}", patterns.repr());
        }
        if shapes.items.is_empty() {
            bail!("clearance: {arm} has no collision bodies with a bone in its rig.json");
        }
        let riders = data.riders(&shapes.sources, run.rows)?;
        // Each frame's least gap: (gap, object, body), and how many objects have geometry there.
        let each: Vec<(Option<(f64, usize, usize)>, usize)> = run.rows.par_iter().enumerate().map(|(k, &row)| {
            let live: Vec<usize> = (0..boxes.len()).filter(|&j| {
                let [lo, hi] = boxes[j].1[row];
                (hi - lo).max_element() > 0.0
            }).collect();
            if live.is_empty() {
                return Ok((None, 0));
            }
            let world = posed_shapes(&shapes, &riders, k, row);
            let mut best = (f64::INFINITY, 0, 0);
            for &j in &live {
                for (s, shape) in world.iter().enumerate() {
                    let g = gap(shape, &boxes[j].1[row])?;
                    if g < best.0 {
                        best = (g, j, s);
                    }
                }
            }
            Ok((Some(best), live.len()))
        }).collect::<Result<_>>()?;
        let mut least: Option<(f64, usize, usize, i64)> = None;
        for ((b, _), &f) in each.iter().zip(run.frames) {
            if let Some((g, j, s)) = *b
                && least.is_none_or(|l| g < l.0)
            {
                least = Some((g, j, s, f));
            }
        }
        let Some((g, j, s, f)) = least else {
            bail!("clearance: none of {} object(s) has geometry on the frames checked", boxes.len());
        };
        let body = shapes.labels[s].model.and_then(|m| rig.rig.bodies[m].bone.as_deref()).unwrap_or("");
        let mut d = Table::new();
        d.insert("object".into(), json!(boxes[j].0));
        d.insert("at_frame".into(), json!(f));
        d.insert("body".into(), json!(format!("body:{body}")));
        d.insert("objects".into(), json!(boxes.len()));
        d.insert("object_frames".into(), json!(each.iter().map(|e| e.1).sum::<usize>()));
        Ok((mk_base::np::py_round(g, 4), d))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gap of a turned box is the one a dense sampling of both surfaces finds, and a crossing of edges is seen.
    #[test]
    fn turned_box_gap() {
        let r = DMat3::from_rotation_z(0.6) * DMat3::from_rotation_x(0.4);
        let (c, half) = (DVec3::new(0.9, 0.2, 0.8), DVec3::new(0.3, 0.2, 0.25));
        let x = [DVec3::new(-0.4, -0.3, -0.2), DVec3::new(0.3, 0.4, 0.2)];
        let mut least = f64::INFINITY;
        let n = 60;
        let at = |i: usize| i as f64 / n as f64 * 2.0 - 1.0;
        for a in 0..3 {
            for s in [-1.0, 1.0] {
                for i in 0..=n {
                    for j in 0..=n {
                        let mut p = [0.0; 3];
                        (p[a], p[(a + 1) % 3], p[(a + 2) % 3]) = (s, at(i), at(j));
                        least = least.min(to_box(c + r * (DVec3::from_array(p) * half), &x));
                    }
                }
            }
        }
        let d = box_to_box(c, &r, half, &x);
        assert!(d <= least + 1e-12 && least - d < 5e-3, "{d} {least}");
        assert_eq!(box_to_box(DVec3::ZERO, &r, half, &x), 0.0);
    }
}
