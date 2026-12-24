//! What the other parts need to know of the finished skin (`body_pmx_fit.py`): the region every vertex belongs to, points on
//! its surface, cuts of it, and the static colliders that hug it.

use crate::geom::unit;
use crate::shell::raycast;
use anyhow::{Result, anyhow};
use glam::{DMat3, DQuat, DVec3, dvec3};
use mk_base::bonemap;
use mk_base::np::linspace;
use mk_model_core::body::{Cut, REGIONS};
use mk_model_core::part::{RigidBody, Shape};
use mk_model_core::skeleton::{Landmarks, mirror};
use rayon::prelude::*;
use std::f64::consts::FRAC_PI_2;

pub const TORSO: usize = 0;
const NECK: usize = 1;
const SHOULDER: usize = 3;
const ARM: usize = 4;
const HAND: usize = 5;
const LEG: usize = 6;

/// The region of a standard bone, by its semantic name without the side.
fn region_of(stem: &str) -> Option<usize> {
    let bare = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    Some(match stem {
        "center" | "groove" | "waist" | "lower_body" | "upper_body" | "upper_body2" | "upper_body3" | "waist_cancel" => TORSO,
        "neck" => NECK,
        "head" | "eyes" | "eye" | "eye_l" | "eye_r" => 2,
        "shoulder" | "shoulder_p" | "shoulder_c" => SHOULDER,
        "leg" | "knee" | "ankle" | "toe" | "leg_d" | "knee_d" | "ankle_d" | "toe_ex" => LEG,
        "elbow" | "arm" => ARM,
        "wrist" => HAND,
        _ if matches!(bare, "arm_twist" | "wrist_twist") => ARM,
        _ if matches!(bare, "thumb" | "index" | "middle" | "ring" | "little") => HAND,
        _ => return None,
    })
}

/// The region of every bone that belongs to one: standard bones by their semantic name, others by what they say.
fn bone_regions(names: &[&str]) -> Vec<Option<usize>> {
    let map = bonemap::build_map(names.iter().map(|n| (*n, *n)));
    let known = |n: &str| map.iter().filter(|(_, b)| b == n).filter_map(|(s, _)| region_of(s.split('.').next().unwrap())).next_back();
    let said = |n: &str| {
        let n = bonemap::norm(n);
        let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
        if has(&["足", "つま先"]) {
            Some(LEG)
        } else if has(&["指"]) {
            Some(HAND)
        } else if has(&["捩", "腕", "ひじ"]) {
            Some(ARM)
        } else {
            None
        }
    };
    names.iter().map(|n| known(n).or_else(|| said(n))).collect()
}

/// The skin's regions: each vertex's weight on them, and which owns every triangle.
pub struct Regions {
    shares: Vec<[f64; 7]>,
    pub tris: Vec<u8>,
}

fn largest(w: &[f64; 7]) -> usize {
    crate::geom::argmax(*w).unwrap()
}

impl Regions {
    pub fn new(weights: &[(String, Vec<f64>)], verts: usize, tris: &[[u32; 3]]) -> Regions {
        let names: Vec<&str> = weights.iter().map(|w| w.0.as_str()).collect();
        let mut shares = vec![[0.0; 7]; verts];
        for (region, (_, w)) in bone_regions(&names).into_iter().zip(weights) {
            if let Some(r) = region {
                shares.iter_mut().zip(w).for_each(|(s, w)| s[r] += w);
            }
        }
        let owner = |t: &[u32; 3]| {
            let [a, b, c] = t.map(|v| &shares[v as usize]);
            largest(&std::array::from_fn(|r| a[r] + b[r] + c[r])) as u8
        };
        Regions { tris: tris.iter().map(owner).collect(), shares }
    }

    /// The region that owns a vertex.
    fn owner(&self, v: usize) -> Option<usize> {
        let w = &self.shares[v];
        (w.iter().sum::<f64>() > 0.5).then(|| largest(w))
    }

    /// Every region's vertices.
    pub fn verts(&self) -> [Vec<u32>; 7] {
        let mut out: [Vec<u32>; 7] = std::array::from_fn(|_| Vec::new());
        for v in 0..self.shares.len() {
            if let Some(r) = self.owner(v) {
                out[r].push(v as u32);
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------ surface queries
/// The first surface a ray meets, and the way out of it there.
fn hit(verts: &[DVec3], tris: &[[u32; 3]], normals: &[DVec3], from: DVec3, dir: DVec3) -> Option<(DVec3, DVec3)> {
    let h = raycast(from, dir, verts, tris, 1e-9)?;
    let n = tris[h.tri].iter().zip(h.at).map(|(&v, w)| normals[v as usize] * w).sum();
    Some((from + dir * h.t, unit(n)))
}

/// Where a plane cuts the triangles: `height` is each vertex's distance from it.
pub fn cut(verts: &[DVec3], tris: impl Iterator<Item = [u32; 3]>, height: impl Fn(DVec3) -> f64, mut each: impl FnMut(DVec3, DVec3)) {
    for t in tris {
        let p = t.map(|v| verts[v as usize]);
        let d = p.map(&height);
        let across = |i: usize, j: usize| (d[i] * d[j] < 0.0).then(|| p[i] + (p[j] - p[i]) * (d[i] / (d[i] - d[j])));
        let [a, b, c] = [across(0, 1), across(1, 2), across(2, 0)];
        for (x, y) in [(a, b), (b, c), (c, a)] {
            if let (Some(x), Some(y)) = (x, y) {
                each(x, y);
            }
        }
    }
}

/// The torso's cuts between two heights (its own triangles only, no arms).
pub fn torso_profile(verts: &[DVec3], tris: &[[u32; 3]], regions: &Regions, z0: f64, z1: f64) -> Vec<Cut> {
    let torso: Vec<[u32; 3]> = tris.iter().zip(&regions.tris).filter(|(_, r)| **r as usize == TORSO).map(|(t, _)| *t).collect();
    let row = |z: f64| {
        let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        cut(verts, torso.iter().copied(), |p| p.z - z, |a, b| {
            lo = lo.min(a).min(b);
            hi = hi.max(a).max(b);
        });
        (lo.x <= hi.x).then_some(Cut { z, half_width: 0.5 * (hi.x - lo.x), front: lo.y, back: hi.y })
    };
    linspace(z0, z1, 24).into_par_iter().filter_map(row).collect()
}

/// The points the hair, a tail and the garments ask for, on the skin itself: `tail_root` on the lower back with its left and
/// right, `bust_front`; and the way out of the skin at the tail's root.
pub fn extra_landmarks(verts: &[DVec3], tris: &[[u32; 3]], normals: &[DVec3], land: &Landmarks) -> Result<(Landmarks, DVec3)> {
    const TAIL_BELOW: f64 = 0.040;
    const TAIL_SIDE: f64 = 0.022;
    const BUST_ABOVE: f64 = 0.058;
    let back = |x: f64, z: f64| hit(verts, tris, normals, dvec3(x, 0.6, z), dvec3(0.0, -1.0, 0.0));
    let z = land["lower_body"].z - TAIL_BELOW;
    let (root, normal) =
        back(0.0, z).ok_or_else(|| anyhow!("no skin behind the body at z = {z:.3}: cannot place the tail root"))?;
    let mut out = Landmarks::from([("tail_root".to_owned(), root)]);
    for (side, x) in [("L", TAIL_SIDE), ("R", -TAIL_SIDE)] {
        out.insert(format!("tail_root.{side}"), back(x, z).map_or(root + dvec3(x, 0.0, 0.0), |h| h.0));
    }
    let z = land["upper_body2"].z + BUST_ABOVE;
    let front = [-0.05, -0.035, -0.02, 0.0, 0.02, 0.035, 0.05]
        .into_par_iter()
        .flat_map_iter(|x| [-0.02, 0.0, 0.02].map(|dz| dvec3(x, -0.6, z + dz)))
        .filter_map(|from| hit(verts, tris, normals, from, DVec3::Y).map(|h| h.0.y))
        .reduce(|| f64::INFINITY, f64::min);
    out.insert("bust_front".into(), dvec3(0.0, if front.is_finite() { front } else { -0.1 }, z));
    Ok((out, if normal.y < 0.0 { -normal } else { normal }))
}

// ------------------------------------------------------------------------------------------------ colliders
/// `numpy.quantile` (linear between neighbours).
fn quantile(mut v: Vec<f64>, q: f64) -> f64 {
    let at = q * (v.len() - 1) as f64;
    let i = at.floor() as usize;
    let (_, lo, above) = v.select_nth_unstable_by(i, f64::total_cmp);
    let lo = *lo;
    let hi = above.iter().copied().fold(f64::INFINITY, f64::min);
    if hi.is_finite() { lo + (hi - lo) * (at - i as f64) } else { lo }
}

fn mean(p: &[DVec3]) -> DVec3 {
    p.iter().sum::<DVec3>() / p.len() as f64
}

/// A point's distance from the segment a-b, and where along it (0..1) the nearest point lies.
pub fn off_segment(p: DVec3, a: DVec3, b: DVec3) -> (f64, f64) {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (p.distance(a + t * ab), t)
}

/// XYZ Euler angles of a rotation, as Blender has them (R = Rz Ry Rx).
fn euler_xyz(r: DMat3) -> DVec3 {
    let sy = -r.x_axis.z;
    if sy.abs() < 0.99999 {
        dvec3(r.y_axis.z.atan2(r.z_axis.z), sy.asin(), r.x_axis.y.atan2(r.x_axis.x))
    } else {
        dvec3((-r.z_axis.y).atan2(r.y_axis.y), FRAC_PI_2.copysign(sy), 0.0)
    }
}

/// A capsule whose round ends reach from `a` to `b`.
fn capsule(name: &str, bone: &str, (a, b, radius): (DVec3, DVec3, f64)) -> RigidBody {
    let height = (b.distance(a) - 2.0 * radius).max(0.004);
    let up = unit(b - a);
    // the smallest turn from +Z
    let turn = if up.cross(DVec3::Z).length() < 1e-9 {
        if up.z > 0.0 { DMat3::IDENTITY } else { DMat3::from_diagonal(dvec3(1.0, -1.0, -1.0)) }
    } else {
        DMat3::from_quat(DQuat::from_rotation_arc(DVec3::Z, up))
    };
    RigidBody::new(name, bone, Shape::Capsule { radius, height }, 0.5 * (a + b), euler_xyz(turn))
}

/// The box in the frame `axes` round points: their quantiles, and a little more.
fn box_fit(name: &str, bone: &str, p: &[DVec3], axes: DMat3) -> RigidBody {
    const Q: f64 = 0.98;
    const PAD: f64 = 0.0015;
    let mut span = [(0.0, 0.0); 3];
    for (c, span) in span.iter_mut().enumerate() {
        let along = || p.iter().map(|p| p.dot(axes.col(c))).collect::<Vec<_>>();
        *span = (quantile(along(), 1.0 - Q), quantile(along(), Q));
    }
    let of = |f: fn((f64, f64)) -> f64| DVec3::from_array(span.map(f));
    let half = of(|(lo, hi)| 0.5 * (hi - lo) + PAD);
    RigidBody::new(name, bone, Shape::Box { half }, axes * of(|(lo, hi)| 0.5 * (lo + hi)), euler_xyz(axes))
}

/// The radius of the capsule along a-b that holds the quantile `q` of the points beside it, its ends left out (joints blend
/// into the next bone there).
fn radius_round(p: &[DVec3], a: DVec3, b: DVec3, q: f64) -> f64 {
    const TRIM: f64 = 0.05;
    let near = 0.5 * b.distance(a) + 0.1;
    let off = p.iter().map(|p| off_segment(*p, a, b));
    let beside: Vec<f64> = off.clone().filter(|(d, t)| *t >= TRIM && *t <= 1.0 - TRIM && *d < near).map(|o| o.0).collect();
    quantile(if beside.len() < 8 { off.map(|o| o.0).collect() } else { beside }, q)
}

/// The capsule that follows the flesh of a limb's segment: a bone's straight line misses the calf's bulge, so the axis runs
/// through the middles of the points near both ends.
fn flesh_capsule(p: &[DVec3], a: DVec3, b: DVec3) -> (DVec3, DVec3, f64) {
    const Q: f64 = 0.9;
    let near = 0.5 * b.distance(a) + 0.1;
    let beside: Vec<(DVec3, f64)> = p.iter().map(|p| (*p, off_segment(*p, a, b))).filter(|(_, o)| o.0 < near).map(|(p, o)| (p, o.1)).collect();
    let part = |lo: f64, hi: f64| beside.iter().filter(|(_, t)| *t >= lo && *t <= hi).map(|b| b.0).collect::<Vec<_>>();
    let (first, last) = (part(0.10, 0.30), part(0.70, 0.90));
    if first.len() < 4 || last.len() < 4 {
        return (a, b, radius_round(p, a, b, Q));
    }
    let (c0, c1) = (mean(&first), mean(&last));
    let step = (c1 - c0) / 0.6;
    let (a2, b2) = (c0 - step * 0.2, c1 + step * 0.2);
    let off: Vec<f64> = beside.iter().map(|(p, _)| off_segment(*p, a2, b2)).filter(|(_, t)| *t >= 0.05 && *t <= 0.95).map(|o| o.0).collect();
    (a2, b2, if off.len() >= 8 { quantile(off, Q) } else { radius_round(p, a, b, Q) })
}

/// The axis of the flesh of a-b at its two ends: the line through the middles of the first and last third's sections. A box's
/// middle, unlike the points' mean, does not drift to where a mesh happens to have more vertices.
fn flesh_axis(p: &[DVec3], a: DVec3, b: DVec3) -> (DVec3, DVec3) {
    let ab = b - a;
    let e = ab / ab.length().max(1e-12);
    let along: Vec<f64> = p.iter().map(|p| (*p - a).dot(ab) / ab.length_squared().max(1e-12)).collect();
    if p.len() < 12 {
        return (a, b);
    }
    let (t0, t1) = (quantile(along.clone(), 0.03), quantile(along.clone(), 0.97));
    let span = (t1 - t0).max(1e-6);
    let u = e.cross(if e.y.abs() < 0.9 { DVec3::Y } else { DVec3::X }).normalize();
    let v = e.cross(u);
    let middle = |of: &dyn Fn(f64) -> bool| {
        let mine: Vec<(DVec3, f64)> = p.iter().zip(&along).filter(|(_, t)| of(**t)).map(|(p, t)| (*p - a, *t)).collect();
        let at = mine.iter().map(|m| m.1).sum::<f64>() / mine.len() as f64;
        let box_middle = |w: DVec3| {
            let (lo, hi) = mine.iter().map(|m| m.0.dot(w)).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(x), h.max(x)));
            0.5 * (lo + hi)
        };
        (mine.len() >= 3).then(|| (a + ab * at + u * box_middle(u) + v * box_middle(v), at))
    };
    let (Some((c0, m0)), Some((c1, m1))) = (middle(&|t| t <= t0 + 0.35 * span), middle(&|t| t >= t1 - 0.35 * span)) else { return (a, b) };
    if m1 - m0 < 0.2 * span {
        return (a, b);
    }
    let step = (c1 - c0) / (m1 - m0);
    (c0 - step * m0, c0 + step * (1.0 - m0))
}

/// Splits a row of radii into `pieces` runs so that the air over them is least when each takes its largest: the runs' starts
/// and the end.
fn split_row(radii: &[f64], pieces: usize) -> Vec<usize> {
    let n = radii.len();
    let pieces = pieces.min(n);
    let mut cost = vec![vec![f64::INFINITY; n + 1]; n];
    for (i, cost) in cost.iter_mut().enumerate() {
        let mut top = f64::NEG_INFINITY;
        for j in i + 1..=n {
            top = top.max(radii[j - 1]);
            cost[j] = radii[i..j].iter().map(|r| top - r).sum();
        }
    }
    let mut best = vec![f64::INFINITY; n + 1];
    best[0] = 0.0;
    let mut from = vec![vec![0; n + 1]; pieces + 1];
    for (k, from) in from.iter_mut().enumerate().skip(1) {
        let mut next = vec![f64::INFINITY; n + 1];
        for j in k..=n {
            for i in k - 1..j {
                if best[i] + cost[i][j] < next[j] {
                    (next[j], from[j]) = (best[i] + cost[i][j], i);
                }
            }
        }
        best = next;
    }
    let mut cuts = vec![n];
    for from in from[1..].iter().rev() {
        cuts.push(from[cuts[cuts.len() - 1]]);
    }
    cuts.reverse();
    cuts
}

/// `N` capsules for a segment that tapers (calf, shin, ankle), from a's end on: the skin's radius about the flesh's axis is
/// measured in slabs, the slabs cut into runs that leave the least air, and every point still not well inside gets its best
/// capsule widened to take it.
fn tapered<const N: usize>(p: &[DVec3], a: DVec3, b: DVec3) -> [(DVec3, DVec3, f64); N] {
    const BINS: usize = 30;
    const MARGIN: f64 = 0.0015;
    const INSIDE: f64 = 0.002;
    // the knee cap and the ankle are the neighbours'
    const FIT: (f64, f64) = (0.12, 0.92);
    let near = 0.5 * b.distance(a) + 0.1;
    let beside = |p: &&DVec3| {
        let (d, t) = off_segment(**p, a, b);
        d < near && t >= FIT.0 && t <= FIT.1
    };
    let p: Vec<DVec3> = p.iter().filter(beside).copied().collect();
    let ab = b - a;
    let (c0, c1) = flesh_axis(&p, a + ab * FIT.0, a + ab * FIT.1);
    let length = c1.distance(c0);
    let e = (c1 - c0) / length.max(1e-12);
    let round: Vec<(f64, f64)> = p.iter().map(|p| *p - c0).map(|q| (q.dot(e) / length, (q - q.dot(e) * e).length())).collect();
    let edges = linspace(0.0, 1.0, BINS + 1);
    // a window of three slabs smooths the row
    let slab = |k: usize| {
        let (lo, hi) = (edges[k.saturating_sub(1)], edges[(k + 2).min(BINS)]);
        let r: Vec<f64> = round.iter().filter(|(s, _)| *s >= lo && *s <= hi).map(|r| r.1).collect();
        (r.len() >= 4).then(|| (k as f64, quantile(r, 0.95)))
    };
    let (at, known): (Vec<f64>, Vec<f64>) = (0..BINS).filter_map(slab).unzip();
    let radii = mk_base::np::interp(&(0..BINS).map(|k| k as f64).collect::<Vec<_>>(), &at, &known);
    let cuts = split_row(&radii, N);
    let mut out: [(DVec3, DVec3, f64); N] = std::array::from_fn(|i| {
        let (i0, i1) = (cuts[i], cuts[i + 1]);
        let along = |k: usize| c0 + (c1 - c0) * edges[k];
        (along(i0), along(i1), radii[i0..i1].iter().copied().fold(f64::NEG_INFINITY, f64::max) + MARGIN)
    });
    // the first reaches up to the joint
    out[0].0 = c0 + (c1 - c0) * (-FIT.0 / (FIT.1 - FIT.0));
    for _ in 0..3 {
        let mut wider = [0.0f64; N];
        for p in &p {
            let depth = out.map(|(a, b, r)| r - off_segment(*p, a, b).0);
            let best = crate::geom::argmax(depth).unwrap();
            wider[best] = wider[best].max(INSIDE - depth[best]);
        }
        if wider == [0.0; N] {
            break;
        }
        out.iter_mut().zip(wider).for_each(|(c, w)| c.2 += w);
    }
    // these are the round ends' centres; a capsule is given from tip to tip
    out.map(|(a, b, r)| (a - e * r, b + e * r, r))
}

/// The static colliders of the skin. The left side's are fitted to the left's vertices and the mirrored right's, and mirrored
/// back. The chest is two boxes, `col_upper_body2` round the bust and `col_collar` above it between the shoulders' roots:
/// one box round both stands 3 to 5 cm in front of the collarbones, where a lock of hair lies and a strap runs.
pub fn fit_bodies(verts: &[DVec3], regions: &Regions, land: &Landmarks, head: (DVec3, f64), bones: &[&str]) -> Vec<RigidBody> {
    /// Of the chest's height: the bust's box below it, the collarbones' above.
    const CHEST_SPLIT: f64 = 0.6;
    let mut own: [Vec<DVec3>; 7] = std::array::from_fn(|_| Vec::new());
    for (v, p) in verts.iter().enumerate() {
        if let Some(r) = regions.owner(v) {
            own[r].push(*p);
        }
    }
    let mut out: Vec<RigidBody> = Vec::with_capacity(32);
    out.push(RigidBody::new("col_head", "頭", Shape::Sphere { radius: head.1 }, head.0, DVec3::ZERO));
    let (neck, skull) = (land["neck"], land["head"]);
    let radius = if own[NECK].len() > 8 { radius_round(&own[NECK], neck, skull, 0.9) } else { 0.027 };
    out.push(capsule("col_neck", "首", (neck - DVec3::Z * 0.004, skull + DVec3::Z * 0.012, radius)));

    // ---- the torso, between the bones' heights
    let torso = &own[TORSO];
    let (belly, chest, top) = (land["upper_body"].z + 0.004, land["upper_body2"].z + 0.004, neck.z + 0.002);
    let split = chest + CHEST_SPLIT * (top - chest);
    let floor = torso.iter().map(|p| p.z).fold(f64::INFINITY, f64::min) + 0.012;
    let inner = 0.5 * (land["shoulder.L"].x.abs() + land["shoulder.R"].x.abs()) + 0.006;
    for (name, bone, z0, z1, wide) in [
        ("col_lower_body", "下半身", floor, belly, f64::INFINITY),
        ("col_upper_body", "上半身", belly, chest, f64::INFINITY),
        ("col_upper_body2", "上半身2", chest, split, f64::INFINITY),
        ("col_collar", "上半身2", split, top, inner),
    ] {
        let p: Vec<DVec3> = torso.iter().filter(|p| p.z >= z0 && p.z <= z1 && p.x.abs() <= wide).copied().collect();
        if p.len() >= 12 {
            out.push(box_fit(name, bone, &p, DMat3::IDENTITY));
        }
    }

    // ---- the limbs
    let left_of = |r: usize| -> Vec<DVec3> {
        let side = |s: f64| own[r].iter().filter(move |p| p.x * s > 0.0);
        side(1.0).copied().chain(side(-1.0).map(|p| mirror(*p))).collect()
    };
    let at = |n: &str| {
        let (l, r) = (land[&format!("{n}.L")], land[&format!("{n}.R")]);
        dvec3(0.5 * (l.x.abs() + r.x.abs()), l.y, l.z)
    };
    // a heel belongs to the foot, not to the shin: every point to the segment it is nearest to
    let nearest = |p: &[DVec3], chain: &[DVec3], segment: usize| -> Vec<DVec3> {
        let of = |p: &DVec3| crate::geom::argmax(chain.windows(2).map(|w| -off_segment(*p, w[0], w[1]).0)).unwrap();
        p.iter().filter(|p| of(p) == segment).copied().collect()
    };
    let mut left: Vec<RigidBody> = Vec::with_capacity(12);
    let [shoulder, arm, elbow, wrist] = ["shoulder", "arm", "elbow", "wrist"].map(at);
    let p = left_of(SHOULDER);
    let radius = if p.len() > 8 { radius_round(&p, shoulder, arm, 0.85) } else { 0.034 };
    let [a, b] = shoulder_line(land);
    left.push(capsule("col_shoulder_L", "左肩", (a, b, radius)));
    let p = left_of(ARM);
    let chain = [arm, elbow, wrist];
    left.push(capsule("col_arm_L", "左腕", flesh_capsule(&nearest(&p, &chain, 0), arm, elbow)));
    left.push(capsule("col_forearm_L", "左ひじ", flesh_capsule(&nearest(&p, &chain, 1), elbow, wrist)));

    // the palm, in the hand's frame
    let middle = at("middle1");
    let along = unit(middle - wrist);
    let across = unit(at("little1") - at("index1"));
    let palm = -unit(along.cross(across));
    let side = unit(palm.cross(along));
    let side = if side.dot(across) < 0.0 { -side } else { side };
    let reach = middle.distance(wrist) + 0.004;
    let p: Vec<DVec3> = left_of(HAND).into_iter().filter(|p| (-0.01..=reach).contains(&(*p - wrist).dot(along))).collect();
    if p.len() >= 12 {
        left.push(box_fit("col_hand_L", "左手首", &p, DMat3::from_cols(along, side, -palm)));
    }

    let p = left_of(LEG);
    let [hip, knee, ankle, toe] = ["leg", "knee", "ankle", "toe"].map(at);
    let chain = [hip, knee, ankle, toe];
    left.push(capsule("col_thigh_L", "左足", flesh_capsule(&nearest(&p, &chain, 0), hip, knee)));
    const LOWER_LEG: [&str; 5] = ["col_calf_L", "col_shin_L", "col_shin_mid_L", "col_shin_low_L", "col_ankle_L"];
    for (name, c) in LOWER_LEG.into_iter().zip(tapered::<5>(&nearest(&p, &chain, 1), knee, ankle)) {
        left.push(capsule(name, "左ひざ", c));
    }
    let foot: Vec<DVec3> = p.into_iter().filter(|p| p.z < ankle.z - 0.012).collect();
    if foot.len() >= 12 {
        left.push(box_fit("col_foot_L", "左足首", &foot, DMat3::IDENTITY));
    }
    for b in left {
        let right = RigidBody {
            name: b.name.trim_end_matches('L').to_owned() + "R",
            bone: b.bone.replace('左', "右"),
            location: mirror(b.location),
            rotation: dvec3(b.rotation.x, -b.rotation.y, -b.rotation.z),
            ..b.clone()
        };
        out.extend([b, right]);
    }
    out.retain(|b| bones.contains(&b.bone.as_str()));
    // they touch nothing of their own group
    out.iter_mut().for_each(|b| b.no_collide = 1);
    out
}

/// The left shoulder's collider, from end to end.
pub fn shoulder_line(land: &Landmarks) -> [DVec3; 2] {
    [("shoulder", 0.012), ("arm", 0.004)].map(|(n, up)| {
        let (l, r) = (land[&format!("{n}.L")], land[&format!("{n}.R")]);
        dvec3(0.5 * (l.x.abs() + r.x.abs()), l.y, l.z + up)
    })
}

const _: () = assert!(REGIONS.len() == 7);
