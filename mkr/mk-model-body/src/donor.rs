//! `[body] source = "mesh"` (`body_donor.py`): the skin is an artist's whole body fitted to the character's skeleton.
//!
//! The fit takes the asset's space to hers; `k` is her neck seam's height over the donor's neck cut, `leg_extra` left out.
//! - torso: a warp by height. The donor's hip joints, shoulder joints and neck cut go to the heights of her leg and arm
//!   joints and her seam; each height is scaled across and front to back by `k`, except where joints pin it: x at the hip and
//!   shoulder joints, both at the neck, onto her seam's ellipse.
//! - limbs: each segment turned and stretched from the donor's joints onto hers, `k` across it; the foot keeps its flat
//!   stance, turned about the vertical onto her foot's line, sized to her foot, its sole on her shoe's inner floor.
//! - every vertex takes them by its share of each region; a limb's segments hand over by smooth steps across their joints.
//!
//! Then the breasts grow by `bust` and `bust_tip`, the neck's ring is laid onto the seam, and each forearm is cut at the
//! asset's edge loop nearest before the hand's seam: a strip joins that loop to a ring of the hand's size sampled from the
//! fitted forearm, and the hand is welded to the ring.
//!
//! The asset, an .npz: `verts`, `face_flat`, `face_sizes` (open only at the neck), `uv` (per corner, the atlas's top half),
//! `joint_names`, `joints` (left side), `neck_z`, `waist_z`, `bust_z`, `regions`, `membership` (each vertex's share of the
//! torso, the arms and the legs), `wrist_loops`, `mirror` (every vertex's twin), `plain_uv` (a texel no mark reaches).

use crate::geom::{Chain, Ends, Pchip, across, argmax, smoothstep, unit};
use crate::hand::{self, SEAM, names};
use crate::look;
use crate::shape::{Shape, arm_path, leg_path, neck_seam};
use crate::shell::{Kind, Shell, Wrist, fan, join, open_loop, vertex_normals};
use crate::skin::{self, Regions, cut, off_segment};
use crate::tex::{self, Claws, Mark};
use crate::weights::{self as w, Weights};
use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DVec2, DVec3, dvec3};
use mk_base::np::{argsort, interp1, linspace, median, rint, unwrap};
use mk_base::npz::parse_npz;
use mk_base::table::{Table, number, truthy};
use mk_geo::geo::Faces;
use mk_model_core::body::{BodyInfo, Look, Seam};
use mk_model_core::part::{Mesh, Part, RigidBody, Shape as Solid, Texture};
use mk_model_core::skeleton::{self, Opts, mirror};
use mk_model_core::spec::{Source, Spec};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use toml::Value;

const REGIONS: [&str; 5] = ["torso", "arm.L", "arm.R", "leg.L", "leg.R"];
/// The torso's height map is straight up to this far (donor m) below the shoulder joints.
const LEAD: f64 = 0.07;
/// Half widths of the segments' hand-overs (donor m).
const HALF_ELBOW: f64 = 0.03;
const HALF_KNEE: f64 = 0.05;
const HALF_ANKLE: f64 = 0.03;
/// The skin under the neck's ring follows it onto the seam, fading over this height.
const NECK_EASE: f64 = 0.012;
/// The forearm is cut at an edge loop at least this far before the hand's seam.
const GAP: f64 = 0.004;
/// The forearm's section at the seam is the skin this near the arm's centre line.
const REACH: f64 = 0.06;
/// A limb's share of a vertex, for the weights, rises from 0 to 1 between these memberships: the fit wants the long hand-over
/// over the shoulder, skinning a short one.
const SHARE: (f64, f64) = (0.10, 0.55);

// ---------------------------------------------------------------------------------------------------- the asset
/// The donor's joints, on the left.
#[derive(Clone, Copy, Debug)]
struct Joints {
    shoulder: DVec3,
    elbow: DVec3,
    wrist: DVec3,
    hip: DVec3,
    knee: DVec3,
    ankle: DVec3,
    /// The front of the toes at the floor, and the heel's back.
    toe_end: DVec3,
    heel: DVec3,
}

struct Asset {
    verts: Vec<DVec3>,
    faces: Faces,
    uv: Vec<DVec2>,
    joints: Joints,
    neck_z: f64,
    waist_z: f64,
    bust_z: f64,
    member: Vec<[f64; 5]>,
    loops: Vec<Vec<u32>>,
    twin: Vec<u32>,
    plain_uv: DVec2,
    /// The neck cut's vertices in order.
    neck: Vec<u32>,
}

impl Asset {
    fn load(path: &Source) -> Result<Asset> {
        let bytes = path.read()?.ok_or_else(|| anyhow!("[body] mesh: {path} does not exist"))?;
        let file = parse_npz(&bytes).with_context(|| format!("body mesh {path}"))?;
        let get = |k: &str| file.get(k).ok_or_else(|| anyhow!("body mesh {path}: missing {k}"));
        let one = |k: &str| -> Result<f64> { get(k)?.f64()?.first().copied().ok_or_else(|| anyhow!("body mesh {path}: {k} is empty")) };
        let (known, at) = (names(get("joint_names")?)?, get("joints")?.rows::<3>()?);
        let joint = |n: &str| -> Result<DVec3> {
            let i = known.iter().position(|k| k == n).ok_or_else(|| anyhow!("body mesh {path}: joints missing: {n}"))?;
            Ok(DVec3::from_array(at[i]))
        };
        let joints = Joints {
            shoulder: joint("shoulder")?, elbow: joint("elbow")?, wrist: joint("wrist")?, hip: joint("hip")?, knee: joint("knee")?,
            ankle: joint("ankle")?, toe_end: joint("toe_end")?, heel: joint("heel")?,
        };
        let verts: Vec<DVec3> = get("verts")?.rows::<3>()?.into_iter().map(DVec3::from_array).collect();
        ensure!(names(get("regions")?)? == REGIONS, "body mesh {path}: regions must be {}", REGIONS.join(", "));
        let member = get("membership")?.rows::<5>()?;
        ensure!(
            member.len() == verts.len() && member.iter().all(|m| (m.iter().sum::<f64>() - 1.0).abs() < 1e-4),
            "body mesh {path}: membership must be (verts, 5), every row summing to one"
        );
        let (neck_z, waist_z, bust_z) = (one("neck_z")?, one("waist_z")?, one("bust_z")?);
        ensure!(
            [joints.hip.z, waist_z, bust_z, joints.shoulder.z, neck_z].windows(2).all(|w| w[0] < w[1]),
            "body mesh {path}: hip joint, waist, bust, shoulder joint and neck cut must rise in that order"
        );
        let faces = hand::faces(get("face_flat")?, get("face_sizes")?)?;
        let neck = open_loop(&faces)?;
        ensure!(
            neck.iter().all(|&v| (verts[v as usize].z - neck_z).abs() <= 1e-6),
            "body mesh {path}: its one open boundary must be the neck cut at neck_z"
        );
        let ids = |k: &str| -> Result<Vec<u32>> { Ok(get(k)?.i64()?.into_iter().map(|v| v as u32).collect()) };
        let across = *get("wrist_loops")?.shape.last().unwrap_or(&1);
        Ok(Asset {
            uv: get("uv")?.rows::<2>()?.into_iter().map(DVec2::from_array).collect(),
            loops: ids("wrist_loops")?.chunks(across).map(<[u32]>::to_vec).collect(),
            twin: ids("mirror")?,
            plain_uv: DVec2::from_array(get("plain_uv")?.rows::<2>()?[0]),
            verts, faces, joints, neck_z, waist_z, bust_z, member, neck,
        })
    }
}

// ---------------------------------------------------------------------------------------------------- the fit
/// `[body]`'s shape keys.
struct Fit {
    /// The limbs' girths over the donor's, at equal steps along each segment.
    upper_arm: Vec<f64>,
    thigh: Vec<f64>,
    shin: Vec<f64>,
    /// The torso's flesh outside the hip joints, over the donor's.
    hips: f64,
    bust: f64,
    bust_tip: f64,
    /// `[proportions] leg_extra`.
    leg_extra: f64,
}

impl Fit {
    fn read(spec: &Spec) -> Result<Fit> {
        let body = spec.table("body");
        let t = Table::new(&body, "[body]");
        // one number is the girth at the segment's start, easing to the donor's at its end
        let girths = |k: &str| match body.get(k) {
            Some(Value::Array(_)) => t.floats(k),
            _ => Ok(vec![t.f64(k, 1.0)?, 1.0]),
        };
        Ok(Fit {
            upper_arm: girths("upper_arm")?,
            thigh: girths("thigh")?,
            shin: girths("shin")?,
            hips: t.f64("hips", 1.0)?,
            bust: t.f64("bust", 0.0)?,
            bust_tip: t.f64("bust_tip", 0.0)?,
            leg_extra: spec.get("proportions.leg_extra").map_or(Ok(0.0), |v| number(v, "[proportions] leg_extra"))?,
        })
    }
}

/// The least rotation taking direction a onto direction b.
fn turn(a: DVec3, b: DVec3) -> DMat3 {
    let (a, b) = (unit(a), unit(b));
    let (v, c) = (a.cross(b), a.dot(b));
    let k = DMat3::from_cols(dvec3(0.0, v.z, -v.y), dvec3(-v.z, 0.0, v.x), dvec3(v.y, -v.x, 0.0));
    if v.length() < 1e-12 { DMat3::IDENTITY } else { DMat3::IDENTITY + k + k * k * (1.0 / (1.0 + c)) }
}

/// A limb's segment carried from the donor's bone onto hers.
struct Segment {
    from: DVec3,
    dir: DVec3,
    length: f64,
    to: DVec3,
    turn: DMat3,
    stretch: f64,
    across: f64,
    /// Girths and where along the segment they are.
    girth: (Vec<f64>, Vec<f64>),
}

impl Segment {
    fn new([a, b]: [DVec3; 2], [to, end]: [DVec3; 2], across: f64, girth: &[f64]) -> Segment {
        let length = b.distance(a);
        Segment {
            from: a, dir: unit(b - a), length, to, turn: turn(b - a, end - to), stretch: end.distance(to) / length, across,
            girth: (linspace(0.0, 1.0, girth.len()), girth.to_vec()),
        }
    }

    fn at(&self, p: DVec3) -> DVec3 {
        let q = p - self.from;
        let t = q.dot(self.dir);
        let g = self.across * interp1(t / self.length, &self.girth.0, &self.girth.1);
        self.to + self.turn * (g * (q - t * self.dir) + self.stretch * t * self.dir)
    }
}

/// The share of the segment after a joint: a smooth step over the plane that halves the angle between the two.
struct HandOver {
    joint: DVec3,
    normal: DVec3,
    half: f64,
}

impl HandOver {
    fn new(a: DVec3, joint: DVec3, c: DVec3, half: f64) -> HandOver {
        HandOver { joint, normal: unit(unit(joint - a) + unit(c - joint)), half }
    }

    fn at(&self, p: DVec3) -> f64 {
        smoothstep((p - self.joint).dot(self.normal) / (2.0 * self.half) + 0.5)
    }
}

/// One side's arm and leg.
struct Limbs {
    upper: Segment,
    fore: Segment,
    elbow: HandOver,
    thigh: Segment,
    shin: Segment,
    knee: HandOver,
    /// The foot as it stands.
    foot: (DMat3, DVec3, DVec3),
    ankle: HandOver,
}

impl Limbs {
    fn new(asset: &Asset, shape: &Shape, fit: &Fit, k: f64, right: bool) -> Limbs {
        let j = asset.joints;
        let m = |p: DVec3| if right { mirror(p) } else { p };
        let h = |n: &str| shape.on(n, if right { 'R' } else { 'L' });
        let (toe_end, heel, ankle) = (m(j.toe_end), m(j.heel), m(j.ankle));
        // the foot: turned about the vertical onto her foot's line, sized along and across it, its sole on the inner floor
        let level = |v: DVec3| dvec3(v.x, v.y, 0.0);
        let along = unit(level(toe_end - heel));
        let side = dvec3(-along.y, along.x, 0.0);
        let mine = asset.verts.iter().zip(&asset.member).filter(|(v, s)| s[3 + right as usize] > 0.5 && v.z < ankle.z - 0.01);
        let none = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
        let (lo, hi, sole) = mine.fold(none, |(lo, hi, z), (v, _)| (lo.min(v.dot(side)), hi.max(v.dot(side)), z.min(v.z)));
        let outer = |v: DVec3, by: f64| DMat3::from_cols(v * v.x, v * v.y, v * v.z) * by;
        let size = outer(along, shape.foot.length / level(toe_end - heel).length())
            + outer(side, shape.foot.width / (hi - lo))
            + outer(DVec3::Z, (h("ankle").z - shape.foot.inner_floor_z) / (ankle.z - sole));
        let stand = turn(along, level(h("toe_end") - h("ankle"))) * size;
        let segment = |a: DVec3, b: DVec3, to: [&str; 2], girth: &[f64]| Segment::new([m(a), m(b)], to.map(h), k, girth);
        Limbs {
            upper: segment(j.shoulder, j.elbow, ["arm", "elbow"], &fit.upper_arm),
            fore: segment(j.elbow, j.wrist, ["elbow", "wrist"], &[1.0, 1.0]),
            elbow: HandOver::new(m(j.shoulder), m(j.elbow), m(j.wrist), HALF_ELBOW),
            thigh: segment(j.hip, j.knee, ["leg", "knee"], &fit.thigh),
            shin: segment(j.knee, j.ankle, ["knee", "ankle"], &fit.shin),
            knee: HandOver::new(m(j.hip), m(j.knee), ankle, HALF_KNEE),
            foot: (stand, ankle, h("ankle")),
            ankle: HandOver::new(m(j.knee), ankle, ankle + along, HALF_ANKLE),
        }
    }

    fn arm(&self, p: DVec3) -> DVec3 {
        let w = self.elbow.at(p);
        (1.0 - w) * self.upper.at(p) + w * self.fore.at(p)
    }

    fn leg(&self, p: DVec3) -> DVec3 {
        let (w1, w2) = (self.knee.at(p), self.ankle.at(p));
        let (stand, from, to) = self.foot;
        let foot = to + stand * (p - from);
        (1.0 - w1) * self.thigh.at(p) + w1 * ((1.0 - w2) * self.shin.at(p) + w2 * foot)
    }
}

/// The asset's vertices in her space.
fn fitted(asset: &Asset, shape: &Shape, neck: &Seam, fit: &Fit) -> Vec<DVec3> {
    let j = asset.joints;
    let ring = asset.neck.iter().map(|&v| asset.verts[v as usize]);
    let (lo, hi) = ring.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let (half, middle) = (0.5 * (hi - lo), 0.5 * (lo.y + hi.y));
    let k = (neck.z - fit.leg_extra) / asset.neck_z;
    let (leg, arm) = (shape.at("leg.L"), shape.at("arm.L"));
    // heights: straight from the hip joints to LEAD below the shoulder joints, a monotone bend from there to the neck
    let slope = (arm.z - leg.z) / (j.shoulder.z - j.hip.z);
    let low = [j.hip.z, 0.5 * (j.hip.z + j.shoulder.z - LEAD), j.shoulder.z - LEAD];
    let height = Pchip::new(
        low.into_iter().chain([j.shoulder.z, asset.neck_z]).collect(),
        low.map(|z| leg.z + (z - j.hip.z) * slope).into_iter().chain([arm.z, neck.z]).collect(),
    );
    let zs = vec![j.hip.z, asset.waist_z, asset.bust_z, j.shoulder.z, asset.neck_z];
    let wide = Pchip::new(zs.clone(), vec![leg.x / j.hip.x, k, k, arm.x / j.shoulder.x, neck.rx / half.x]);
    let deep = Pchip::new(zs, vec![k, k, k, k, neck.ry / half.y]);
    let axis = |z: f64| j.hip.y + (z - j.hip.z) * (middle - j.hip.y) / (asset.neck_z - j.hip.z);
    let her_axis = |z: f64| leg.y + (z - leg.z) * (neck.center.y - leg.y) / (neck.z - leg.z);
    let torso = |p: DVec3| {
        let mut x = p.x;
        let hip = j.hip.x.abs();
        if fit.hips != 1.0 && x.abs() > hip {
            let f = fit.hips + (1.0 - fit.hips) * smoothstep((p.z - j.hip.z) / (asset.waist_z - j.hip.z));
            x = x.signum() * (hip + f * (x.abs() - hip));
        }
        let z = height.at_or_on(p.z);
        dvec3(wide.at(p.z) * x, her_axis(z) + deep.at(p.z) * (p.y - axis(p.z)), z)
    };
    let limbs = [false, true].map(|right| Limbs::new(asset, shape, fit, k, right));
    let place = |(p, m): (&DVec3, &[f64; 5])| {
        let mut out = if m[0] != 0.0 { m[0] * torso(*p) } else { DVec3::ZERO };
        for (side, l) in limbs.iter().enumerate() {
            if m[1 + side] != 0.0 {
                out += m[1 + side] * l.arm(*p);
            }
            if m[3 + side] != 0.0 {
                out += m[3 + side] * l.leg(*p);
            }
        }
        out
    };
    asset.verts.par_iter().zip(&asset.member).with_min_len(512).map(place).collect()
}

/// An ellipse on her front: how far it reaches in towards the middle, out, up and down.
struct Bump {
    side: f64,
    front: DVec3,
    reach: [f64; 4],
}

impl Bump {
    /// 1 at the centre, flat there, easing to nothing at the ellipse's edge without a crease; on her front only.
    fn at(&self, p: DVec3, torso: f64) -> f64 {
        let [inward, outward, up, down] = self.reach;
        let (dx, dz) = (self.side * (p.x - self.front.x), p.z - self.front.z);
        let s = (dx / if dx > 0.0 { outward } else { inward }).powi(2) + (dz / if dz > 0.0 { up } else { down }).powi(2);
        let s = s.min(1.0);
        (1.0 - 3.0 * s * s + 2.0 * s * s * s) * smoothstep((self.front.y + 0.07 - p.y) / 0.03) * torso
    }
}

/// The breasts grown `bust` metres forward and their tips `bust_tip` more; gives each vertex's share of the growth. The whole
/// front of the donor's breast moves forward as it is, keeping its round shape; where the two meet they combine by a smooth
/// max. A negative tip takes the fullest part back: a flatter curve.
fn grow_bust(verts: &mut [DVec3], asset: &Asset, fit: &Fit) -> Vec<f64> {
    const REACH: [f64; 4] = [0.060, 0.090, 0.120, 0.075];
    const TIP_REACH: [f64; 4] = [0.035, 0.045, 0.045, 0.033];
    // the growth's centre: this far outward of the breast's front and below it
    const OUTWARD: f64 = 0.006;
    const BELOW: f64 = 0.004;
    // the outer side leans outward this much a metre forward
    const TILT: f64 = 0.30;
    if fit.bust == 0.0 && fit.bust_tip == 0.0 {
        return vec![0.0; verts.len()];
    }
    let fronts = [1.0, -1.0].map(|side| {
        let near = |(i, p): &(usize, &DVec3)| asset.member[*i][0] > 0.5 && (p.z - asset.bust_z).abs() < 0.03 && side * p.x > 0.01;
        let front = asset.verts.iter().enumerate().filter(near).min_by(|a, b| a.1.y.total_cmp(&b.1.y));
        (side, front.map_or(0, |f| f.0))
    });
    let way = |p: DVec3| {
        let side = if p.x == 0.0 { 0.0 } else { p.x.signum() } * smoothstep((p.x.abs() - 0.01) / 0.06);
        unit(dvec3(TILT * side, -1.0, 0.0))
    };
    let grow = fronts.map(|(side, v)| Bump { side, front: verts[v] + dvec3(side * OUTWARD, 0.0, -BELOW), reach: REACH });
    let mut grown = vec![0.0; verts.len()];
    for ((p, m), g) in verts.iter_mut().zip(&asset.member).zip(&mut grown) {
        let [a, b] = [&grow[0], &grow[1]].map(|b| b.at(*p, m[0]).powi(4));
        *g = (a + b).sqrt().sqrt().min(1.0);
        *p += fit.bust * *g * way(*p);
    }
    if fit.bust_tip != 0.0 {
        let tips = fronts.map(|(side, v)| Bump { side, front: verts[v], reach: TIP_REACH });
        for (p, m) in verts.iter_mut().zip(&asset.member) {
            *p += fit.bust_tip * tips[0].at(*p, m[0]).max(tips[1].at(*p, m[0])) * way(*p);
        }
    }
    if fit.bust == 0.0 {
        grown.fill(0.0);
    }
    grown
}

/// The neck's ring laid onto the seam, each point at its own angle round it, and the neck below moved with it.
fn onto_seam(verts: &mut [DVec3], ring: &[u32], neck: &Seam) {
    let angle = |p: DVec3| ((p.x - neck.center.x) / neck.rx).atan2(-(p.y - neck.center.y) / neck.ry);
    let at: Vec<f64> = ring.iter().map(|&v| angle(verts[v as usize])).collect();
    let target: Vec<DVec3> =
        at.iter().map(|a| dvec3(neck.center.x + neck.rx * a.sin(), neck.center.y - neck.ry * a.cos(), neck.z)).collect();
    let order = argsort(&at);
    let (first, last) = (order[0], order[order.len() - 1]);
    let round: Vec<(f64, usize)> =
        [(at[last] - TAU, last)].into_iter().chain(order.iter().map(|&i| (at[i], i))).chain([(at[first] + TAU, first)]).collect();
    let knots: Vec<f64> = round.iter().map(|r| r.0).collect();
    let moves = [0, 1, 2].map(|c| round.iter().map(|&(_, i)| target[i][c] - verts[ring[i] as usize][c]).collect::<Vec<_>>());
    for p in verts.iter_mut().filter(|p| p.z > neck.z - NECK_EASE && neck.rho(**p) < 1.6) {
        let fade = 1.0 - smoothstep((neck.z - p.z) / NECK_EASE);
        let a = angle(*p);
        *p += fade * DVec3::from_array([0, 1, 2].map(|c| interp1(a, &knots, &moves[c])));
    }
    for (&v, t) in ring.iter().zip(target) {
        verts[v as usize] = t;
    }
}

// ---------------------------------------------------------------------------------------------------- the forearm's end
/// Her left arm's centre line.
struct Arm {
    path: Chain,
    upper: f64,
    fore: f64,
}

/// The distance from a centre line to the skin around it in some directions, on the section across it.
fn radii(verts: &[DVec3], tris: &[[u32; 3]], center: DVec3, [t, ef, eb]: [DVec3; 3], angles: &[f64]) -> Result<Vec<f64>> {
    let flat = |p: DVec3| DVec2::new((p - center).dot(ef), (p - center).dot(eb));
    let mut segments: Vec<[DVec2; 2]> = Vec::new();
    // no face is as long as this: the ones farther off cannot cross the section near the line
    let near = |v: u32| verts[v as usize].distance_squared(center) < (2.0 * REACH) * (2.0 * REACH);
    let beside = tris.iter().copied().filter(|t| t.iter().any(|&v| near(v)));
    cut(verts, beside, |p| (p - center).dot(t), |a, b| {
        let (a, b) = (flat(a), flat(b));
        if a.length() < REACH && b.length() < REACH {
            segments.push([a, b]);
        }
    });
    let toward = |angle: &f64| {
        let u = DVec2::new(angle.cos(), angle.sin());
        let mut best = f64::INFINITY;
        for [a, b] in &segments {
            let e = *b - *a;
            let den = u.perp_dot(e);
            if den.abs() > 1e-12 {
                let (r, q) = (a.perp_dot(e) / den, a.perp_dot(u) / den);
                if (-1e-9..=1.0 + 1e-9).contains(&q) && r > 0.0 {
                    best = best.min(r);
                }
            }
        }
        best
    };
    let out: Vec<f64> = angles.iter().map(toward).collect();
    ensure!(out.iter().all(|r| r.is_finite()), "the body mesh's forearm has no closed section at the hand's seam");
    Ok(out)
}

/// The faces around every vertex.
struct Around {
    start: Vec<u32>,
    faces: Vec<u32>,
}

impl Around {
    fn new(faces: &Faces, verts: usize) -> Around {
        let mut start = vec![0; verts + 1];
        faces.flat.iter().for_each(|&v| start[v as usize + 1] += 1);
        for i in 0..verts {
            start[i + 1] += start[i];
        }
        let mut next = start.clone();
        let mut out = vec![0; faces.flat.len()];
        for (i, f) in faces.iter().enumerate() {
            for &v in f {
                out[next[v as usize] as usize] = i as u32;
                next[v as usize] += 1;
            }
        }
        Around { start, faces: out }
    }

    fn at(&self, v: u32) -> &[u32] {
        &self.faces[self.start[v as usize] as usize..self.start[v as usize + 1] as usize]
    }
}

/// The faces reached from the face `seed` without crossing an edge of the closed loop `wall`.
fn beyond(faces: &Faces, around: &Around, wall: &[u32], seed: u32) -> Vec<bool> {
    let walled = |a: u32, b: u32| (0..wall.len()).any(|i| matches!((wall[i], wall[(i + 1) % wall.len()]), (x, y) if (x, y) == (a, b) || (y, x) == (a, b)));
    let mut seen = vec![false; faces.len()];
    seen[seed as usize] = true;
    let mut todo = vec![seed];
    while let Some(i) = todo.pop() {
        let f = &faces[i as usize];
        for (k, &a) in f.iter().enumerate() {
            let b = f[(k + 1) % f.len()];
            for &g in around.at(a) {
                let other = &faces[g as usize];
                let shares = !seen[g as usize]
                    && (0..other.len()).any(|j| {
                        let e = (other[j], other[(j + 1) % other.len()]);
                        e == (a, b) || e == (b, a)
                    });
                if shares && !walled(a, b) {
                    seen[g as usize] = true;
                    todo.push(g);
                }
            }
        }
    }
    seen
}

/// Triangles between two loops round one axis, points of the second counted on from the first's: both are walked once round,
/// each step taking the loop whose next point comes first. They face outwards when the second lies further along the axis.
fn zipper(first: &[f64], second: &[f64]) -> Vec<[u32; 3]> {
    let (n, m) = (first.len(), second.len());
    let mut b = unwrap(second);
    let a = unwrap(first);
    let near = |a: f64| -(a - b[0] - TAU * rint((a - b[0]) / TAU)).abs();
    let i0 = argmax(a.iter().map(|a| near(*a))).unwrap();
    let mut a = unwrap(&(0..n).map(|i| a[(i + i0) % n]).collect::<Vec<_>>());
    let whole = TAU * rint((a[0] - b[0]) / TAU);
    a.iter_mut().for_each(|a| *a -= whole);
    a.push(a[0] + TAU);
    b.push(b[0] + TAU);
    let (one, other) = (|i: usize| ((i + i0) % n) as u32, |j: usize| (n + j % m) as u32);
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::with_capacity(n + m);
    while i < n || j < m {
        if j == m || (i < n && a[i + 1] < b[j + 1]) {
            out.push([one(i), one(i + 1), other(j)]);
            i += 1;
        } else {
            out.push([one(i), other(j + 1), other(j)]);
            j += 1;
        }
    }
    out
}

/// The shells' places in the list.
const DONOR: usize = 0;
const WRIST: usize = 1;
const HAND: usize = 2;

/// The asset with its hands cut off, the ring her left hand is welded to, and the strip between the two.
struct Cut {
    donor: Shell,
    member: Vec<[f64; 5]>,
    twin: Vec<u32>,
    /// The kept vertices, as the asset has them.
    used: Vec<u32>,
    strip: Shell,
    wrist: Wrist,
}

fn cut_hands(asset: &Asset, verts: &[DVec3], arm: &Arm, points: usize) -> Result<Cut> {
    let seam = arm.upper + arm.fore + SEAM;
    let along = |v: u32| arm.path.nearest(verts[v as usize], Ends::Held);
    let last = asset
        .loops
        .iter()
        .map(|l| (l.iter().map(|&v| along(v)).fold(f64::NEG_INFINITY, f64::max), l))
        .filter(|(s, _)| *s < seam - GAP)
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    let (_, wall) = last.ok_or_else(|| anyhow!("the body mesh's forearm loops all lie past the hand's seam: the arm is too short for them"))?;

    // ---- the ring, sampled from the skin at the seam: its first point faces forward
    let center = arm.path.point(seam);
    let t = unit(arm.path.tangent(seam));
    let ef = across(-DVec3::Y, t);
    let eb = t.cross(ef);
    let tris: Vec<[u32; 3]> = asset.faces.iter().flat_map(fan).collect();
    let angles: Vec<f64> = (0..points).map(|k| TAU * k as f64 / points as f64).collect();
    let ring: Vec<DVec3> = radii(verts, &tris, center, [t, ef, eb], &angles)?
        .into_iter()
        .zip(&angles)
        .map(|(r, a)| center + r * (a.cos() * ef + a.sin() * eb))
        .collect();

    // ---- the faces past the cut, and their mirror twins
    let around = Around::new(&asset.faces, verts.len());
    let tip = argmax(asset.member.iter().enumerate().map(|(v, m)| if m[1] > 0.5 { along(v as u32) } else { f64::NEG_INFINITY })).unwrap() as u32;
    let mut gone = beyond(&asset.faces, &around, wall, around.at(tip)[0]);
    for i in (0..gone.len()).filter(|&i| gone[i]).collect::<Vec<_>>() {
        let mut other: Vec<u32> = asset.faces[i].iter().map(|&v| asset.twin[v as usize]).collect();
        other.sort_unstable();
        let same = |g: &&u32| {
            let mut f = asset.faces[**g as usize].to_vec();
            f.sort_unstable();
            f == other
        };
        let g = around.at(other[0]).iter().find(same).ok_or_else(|| anyhow!("the body mesh is not symmetric where the forearms are cut"))?;
        gone[*g as usize] = true;
    }
    let mut place = vec![u32::MAX; verts.len()];
    let kept = || (0..gone.len()).filter(|&i| !gone[i]);
    kept().for_each(|i| asset.faces[i].iter().for_each(|&v| place[v as usize] = 0));
    let used: Vec<u32> = (0..verts.len() as u32).filter(|&v| place[v as usize] == 0).collect();
    used.iter().enumerate().for_each(|(i, &v)| place[v as usize] = i as u32);
    let twin: Vec<u32> = used.iter().map(|&v| place[asset.twin[v as usize] as usize]).collect();
    ensure!(!twin.contains(&u32::MAX), "the body mesh is not symmetric where the forearms are cut");
    let mut faces = Faces::with_capacity(asset.faces.len(), asset.faces.flat.len());
    let mut uv = Vec::with_capacity(asset.uv.len());
    for i in kept() {
        faces.push(asset.faces[i].iter().map(|&v| place[v as usize]));
        uv.extend_from_slice(&asset.uv[asset.faces.span(i)]);
    }
    let donor = Shell { kind: Kind::Donor, verts: used.iter().map(|&v| verts[v as usize]).collect(), faces, uv, ext: vec![], material: 0 };

    // ---- the strip from the cut to the ring
    let edge: Vec<DVec3> = wall.iter().map(|&v| verts[v as usize]).collect();
    let angle = |p: &DVec3| (*p - center).dot(eb).atan2((*p - center).dot(ef));
    let faces: Faces = zipper(&edge.iter().map(angle).collect::<Vec<_>>(), &ring.iter().map(angle).collect::<Vec<_>>()).into_iter().collect();
    let first = edge.len() as u32;
    let strip = Shell {
        kind: Kind::Wrist,
        uv: vec![asset.plain_uv; faces.flat.len()],
        faces,
        verts: edge.into_iter().chain(ring.iter().copied()).collect(),
        ext: wall.iter().enumerate().map(|(i, &v)| (i as u32, DONOR, place[v as usize])).collect(),
        material: 0,
    };
    let wrist = Wrist { shell: WRIST, ids: (first..first + points as u32).collect(), ring, center, ef, eb };
    let member = used.iter().map(|&v| asset.member[v as usize]).collect();
    Ok(Cut { donor, member, twin, used, strip, wrist })
}

// ---------------------------------------------------------------------------------------------------- weights
/// Arclength along a limb, negative (along its first segment) before its start.
fn signed(path: &Chain, p: DVec3) -> f64 {
    let s = path.nearest(p, Ends::Held);
    if s <= 1e-9 { (p - path.points[0]).dot(path.start()).min(0.0) } else { s }
}

/// The donor skin's weights: the torso's share by the spine's rules, each arm's and leg's along her limbs (their roots blend
/// into the shoulder girdle and the lower body); the shares are the memberships sharpened by [`SHARE`].
fn donor_weights(out: &mut Weights, shape: &Shape, verts: &[DVec3], member: &[[f64; 5]], at: &[u32], arm: &Arm) {
    let shares: Vec<[f64; 5]> = member
        .iter()
        .map(|m| {
            let mut m = [0.0, m[1], m[2], m[3], m[4]].map(|m| smoothstep((m - SHARE.0) / (SHARE.1 - SHARE.0)));
            m[0] = (1.0 - m[1..].iter().sum::<f64>()).clamp(0.0, 1.0);
            let sum: f64 = m.iter().sum();
            m.map(|m| m / sum)
        })
        .collect();
    fn rows<const N: usize>(shares: &[[f64; 5]], at: &[u32], region: usize, of: impl Fn(usize) -> [f64; N] + Sync) -> Vec<(u32, [f64; N])> {
        let mine = |v: usize| (shares[v][region] > 0.0).then(|| (at[v], of(v).map(|w| w * shares[v][region])));
        (0..at.len()).into_par_iter().with_min_len(512).filter_map(mine).collect()
    }
    let spine = w::Spine::new(shape);
    out.add(&w::spine_bones(), &rows(&shares, at, 0, |v| spine.at(verts[v].z, verts[v].x)));
    let leg = leg_path(shape);
    let [knee, ankle] = ["knee.L", "ankle.L"].map(|n| leg.nearest(shape.at(n), Ends::Held));
    for right in [false, true] {
        let side = right as usize;
        let on_left = |v: usize| if right { mirror(verts[v]) } else { verts[v] };
        let joint = shape.on("arm", if right { 'R' } else { 'L' });
        let of = |v: usize| w::arm_at(signed(&arm.path, on_left(v)), verts[v], joint, arm.upper, arm.fore);
        out.add(&w::arm_bones(right), &rows(&shares, at, 1 + side, of));
        out.add(&w::leg_bones(right), &rows(&shares, at, 3 + side, |v| w::leg_at(signed(&leg, on_left(v)), knee, ankle)));
    }
}

// ---------------------------------------------------------------------------------------------------- texture
/// The skin nearest the plane through `center` across `axis` that lies furthest along `way`.
fn skin_point(verts: &[DVec3], mine: impl Fn(usize) -> bool, center: DVec3, axis: DVec3, way: DVec3, mut slab: f64) -> Result<DVec3> {
    for _ in 0..4 {
        let near: Vec<DVec3> =
            verts.iter().enumerate().filter(|(v, p)| ((**p - center).dot(axis)).abs() < slab && mine(*v)).map(|(_, p)| *p).collect();
        if near.len() >= 3 {
            return Ok(near[argmax(near.iter().map(|p| p.dot(way))).unwrap()]);
        }
        slab *= 2.0;
    }
    bail!("the body mesh has no skin where a texture mark goes")
}

/// Knee caps and the backs of the knees, heels, the tops of the feet at the ball, toe tips, ankle bones, the points and the
/// insides of the elbows.
fn marks(shape: &Shape, verts: &[DVec3], member: &[[f64; 5]], look: &Look) -> Result<Vec<Mark>> {
    const SLAB: f64 = 0.008;
    let mut out = Vec::with_capacity(18);
    for (side, name) in ['L', 'R'].into_iter().enumerate() {
        let p = |n: &str| shape.on(n, name);
        let outward = DVec3::X * if side == 0 { 1.0 } else { -1.0 };
        let (forward, back) = (-DVec3::Y, DVec3::Y);
        let leg = |v: usize| member[v][3 + side] > 0.5;
        let arm = |v: usize| member[v][1 + side] > 0.5;
        let heel = p("ankle").z - 0.02;
        let shin = unit(p("ankle") - p("knee"));
        let foot = unit(p("toe") - p("ankle"));
        let toes = unit(p("toe_end") - p("toe"));
        let upper = unit(p("elbow") - p("arm"));
        let fore = unit(p("wrist") - p("elbow"));
        let mut add = |at: Result<DVec3>, axis, along, across, strength, colour| -> Result<()> {
            out.push(Mark { at: at?, axis, along, across, strength, colour });
            Ok(())
        };
        let (knee, blush) = (look.blush_knee, look.blush);
        add(skin_point(verts, leg, p("knee"), shin, forward, SLAB), shin, 0.040, 0.050, 1.25, knee)?;
        add(skin_point(verts, leg, p("knee"), shin, back, SLAB), shin, 0.020, 0.028, 0.55, knee)?;
        let low = |v: usize| leg(v) && verts[v].z < heel;
        add(skin_point(verts, low, p("ankle"), DVec3::X, back, 0.03), foot, 0.030, 0.040, 0.85, knee)?;
        add(skin_point(verts, leg, p("toe"), foot, DVec3::Z, SLAB), foot, 0.030, 0.050, 0.55, knee)?;
        add(skin_point(verts, leg, p("toe") + 0.03 * toes, toes, forward, 0.02), toes, 0.045, 0.060, 0.80, blush)?;
        for way in [outward, -outward] {
            add(skin_point(verts, leg, p("ankle"), shin, way, SLAB), shin, 0.018, 0.020, 0.55, knee)?;
        }
        add(skin_point(verts, arm, p("elbow"), fore, back, SLAB), fore, 0.011, 0.030, 1.00, knee)?;
        add(skin_point(verts, arm, p("elbow") - 0.02 * upper, upper, -DVec3::Z, SLAB), upper, 0.020, 0.034, 0.30, blush)?;
    }
    Ok(out)
}

/// `[body] claws`: their colour, and how far the fingertips are drawn out.
fn claws(spec: &Spec) -> Result<(Option<Claws>, f64)> {
    let tab = spec.table("body.claws");
    if !spec.get("body.claws").is_some_and(truthy) {
        return Ok((None, 0.0));
    }
    let t = Table::new(&tab, "[body.claws]");
    let colour = tex::hex(t.str("color", "#412543")?)?;
    Ok((Some(Claws { colour, start: t.f64("start", 0.30)?, full: t.f64("full", 0.92)? }), t.f64("point", 0.0)?))
}

// ---------------------------------------------------------------------------------------------------- the part
pub fn build(spec: &Spec) -> Result<(Part, BodyInfo)> {
    let body = spec.table("body");
    let path = Table::new(&body, "[body]").str("mesh", "")?;
    ensure!(!path.is_empty(), r#"[body] source = "mesh" needs `mesh`, the body asset (e.g. "base:girl/body.npz")"#);
    let shape = Shape::resolve(spec)?;
    let asset = Asset::load(&spec.source(path)?)?;
    let neck = neck_seam(&shape);
    let look = look::read(spec)?;
    let nails = look::nails(spec, &look)?;
    let (claws, claw_point) = claws(spec)?;

    // ---- the fitted skin, cut at the wrists
    let fit = Fit::read(spec)?;
    let mut verts = fitted(&asset, &shape, &neck, &fit);
    let grown = grow_bust(&mut verts, &asset, &fit);
    onto_seam(&mut verts, &asset.neck, &neck);
    let (path, upper, fore) = arm_path(&shape);
    let arm = Arm { path, upper, fore };
    let Cut { donor, member, twin, used, strip, wrist } = cut_hands(&asset, &verts, &arm, shape.placed.seam.len())?;

    // ---- the wrists and the hands: donor, then the left side's shells, then the right's in the same order
    let (hand, info, plates) = hand::shells(&shape.placed, &shape.hand, &wrist, nails.is_some(), claw_point)?;
    let mut shells = vec![donor, strip, hand];
    shells.extend(plates);
    let left = shells.len() - 1;
    for i in 1..=left {
        let right = shells[i].mirrored(|shell, v| if shell == DONOR { (DONOR, twin[v as usize]) } else { (shell + left, v) });
        shells.push(right);
    }
    let joined = join(&shells);
    let n = joined.verts.len();

    // ---- skeleton and weights
    let opts = spec.table("body.skeleton");
    let bones = skeleton::standard_bones(&shape.land, &Opts::read(&Table::new(&opts, "[body.skeleton]"))?)?;
    let mut weights = Weights::new(n);
    donor_weights(&mut weights, &shape, &shells[DONOR].verts, &member, &joined.at[DONOR], &arm);
    for (i, s) in shells.iter().enumerate().skip(1) {
        let right = i > left;
        let own = (0..s.verts.len()).filter(|&v| joined.own[i][v]);
        let at = |v: usize| joined.at[i][v];
        match s.kind {
            Kind::Donor => {}
            Kind::Wrist => {
                // the strip's own points are the ring, all at the hand's seam
                let seam = arm.upper + arm.fore + SEAM;
                let joint = shape.on("arm", if right { 'R' } else { 'L' });
                let row = |v| (at(v), w::arm_at(seam, s.verts[v], joint, arm.upper, arm.fore));
                weights.add(&w::arm_bones(right), &own.map(row).collect::<Vec<_>>());
            }
            Kind::Hand => {
                let row = |v: usize| (at(v), w::hand_at(info.along[v], &info.weights[v], arm.upper, arm.fore));
                weights.add(&w::hand_bones(right), &own.map(row).collect::<Vec<_>>());
            }
            Kind::Nail(d) => weights.add(&w::nail_bone(right, d), &own.map(|v| (at(v), [1.0])).collect::<Vec<_>>()),
        }
    }
    let deform = |name: &str| bones.iter().any(|b| b.name == name && b.deform);
    weights.columns.retain(|c| deform(&c.0));
    weights.normalise().map_err(|n| anyhow!("{n} body vertices without weights"))?;
    let follow: Vec<(u32, f64)> = used
        .iter()
        .zip(&joined.at[DONOR])
        .map(|(&v, &at)| (at, (3.0 * grown[v as usize]).clamp(0.0, 1.0)))
        .filter(|f| f.1 > 0.0)
        .collect();
    if !follow.is_empty() {
        weights.follow_chest(&follow);
    }
    let weights = weights.capped();

    // ---- materials and the skin's texture
    let marks = marks(&shape, &shells[DONOR].verts, &member, &look)?;
    let claws = claws.map(|c| (c, shells[HAND].surface(), shape.at("wrist.L")));
    let image = tex::atlas(&look, &info, &shells[DONOR].surface(), &marks, &neck, claws);
    let textures = vec![
        Texture { file: "body_skin.png".into(), image },
        Texture { file: "body_skin_toon.png".into(), image: tex::toon_ramp(&look)? },
    ];
    let materials = look::materials(&look, nails, &textures[0].file, &textures[1].file);

    // ---- normals: on the neck by the seam level and radial, as the head's ring
    let mut normals = vertex_normals(&joined.verts, &joined.faces);
    for (n, p) in normals.iter_mut().zip(&joined.verts) {
        if (p.z - neck.z).abs() < 0.0055 && neck.rho(*p) < 1.6 {
            *n = unit(neck.out(*p));
        }
    }

    // ---- colliders and what the other parts ask
    let tris: Vec<[u32; 3]> = joined.faces.iter().flat_map(fan).collect();
    let regions = Regions::new(&weights, n, &tris);
    let names: Vec<&str> = bones.iter().map(|b| b.name.as_str()).collect();
    let skull = (shape.at("head") + dvec3(0.0, -0.0103, 0.1007), 0.094);
    let mut bodies = skin::fit_bodies(&joined.verts, &regions, &shape.land, skull, &names);
    shoulder_tops(&mut bodies, &joined.verts, &shape);
    let (extra, tail_normal) = skin::extra_landmarks(&joined.verts, &tris, &normals, &shape.land)?;
    let torso = skin::torso_profile(&joined.verts, &tris, &regions, shape.at("lower_body").z - 0.02, shape.at("neck").z);
    let mut landmarks = shape.land.clone();
    landmarks.extend(extra);
    let info = BodyInfo {
        landmarks, tail_normal, neck, look, texture: textures[0].file.clone(), toon: textures[1].file.clone(), torso,
        regions: regions.verts(), hand: shape.placed.frame, foot: shape.foot,
    };
    let mesh = Mesh {
        name: "body".into(), verts: joined.verts, faces: joined.faces, uv: Some(joined.uv), face_mat: Some(joined.face_mat),
        mats: materials.iter().map(|m| m.name.clone()).collect(), weights, normals: Some(normals), ..Default::default()
    };
    let frames = skeleton::standard_frames(&bones);
    let part = Part {
        name: "body".into(), meshes: vec![mesh], materials, bones, bodies, frames, textures, notes: shape.notes, ..Default::default()
    };
    Ok((part, info))
}

/// The shoulders' colliders as wide as the shoulder's top: from the bone line up to the skin over it, where hair and straps
/// rest. The shoulder's bones own a stretch of upper chest and back, so the fitted ball stood 4 cm above the skin and hair
/// hanging behind the neck sat inside it. Never wider than fitted.
fn shoulder_tops(bodies: &mut [RigidBody], verts: &[DVec3], shape: &Shape) {
    let [a, b] = skin::shoulder_line(&shape.land);
    let straight_up = (PI / 6.0).cos();
    let over: Vec<f64> = verts
        .iter()
        .filter(|p| p.x != 0.0)
        .map(|p| dvec3(p.x.abs(), p.y, p.z))
        .filter_map(|p| {
            let (d, t) = off_segment(p, a, b);
            (t > 0.0 && t < 1.0 && (p - (a + t * (b - a))).z > straight_up * d).then_some(d)
        })
        .collect();
    if over.len() < 4 {
        return;
    }
    let top = median(&over);
    for body in bodies.iter_mut().filter(|b| b.name.starts_with("col_shoulder_")) {
        if let Solid::Capsule { radius, .. } = body.shape {
            let radius = radius.min(top);
            body.shape = Solid::Capsule { radius, height: (b.distance(a) - 2.0 * radius).max(0.004) };
        }
    }
}
