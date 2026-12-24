//! Grip style `pinch`: a thin object between the pads of thumb and index.
//!
//! A card, a strap, a coin's edge, a key, a pick, held at its edge: the two pads touch opposite faces and face each
//! other, the contacts overlap in the object's mid-plane, the middle, ring and little fingers curl (more and more) and
//! stay clear of the object and of the index and thumb. The held part is a slab |z| <= width / 2, -edge <= x <= depth -
//! edge, |y| <= length / 2 in the object's frame (origin midway between the two pad contacts, z from the index pad toward
//! the thumb pad, x from the hand toward the held part, y = z cross x). No skin of the hand is inside the slab. The
//! hand's pose relative to the frame is free around a design start, with a soft prior that the heading from the wrist to
//! the pinch stays near +x. Given the arm ([`Arm`]) the wrist also stays where the arm reaches it with a straight-ish
//! wrist and a forearm clear of the `avoid` points (a pick over a guitar's strings: the forearm over the body's edge);
//! given `stop` no skin of the hand passes the plane x = stop (the strings under a pick the fingers point down), or y =
//! stop with `stop_axis` y (the strings under a pick the thumb lies across); given `palm` the heel of the hand rests over
//! a patch (a bridge).
//!
//! The unknowns are 13 finger parameters, then the frame's translation (mm) and rotation vector (rad) from the start.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{float, g, sorted};
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{M3, Num, V3};
use super::hand::{BONES, Hand, INDEX, LITTLE, MIDDLE, Posed, RING, THUMB, Work, bone, perp, unit};
use super::lsq::{Limits, Problem, Scale, Sink, trf};
use super::shared::{Arm, CLASH_PAIRS, Clash, angles, keep_over, least, mm, soft_least, soft_touch, wrist};
use super::spec::{Fields, count, floats, limits, number, repr, unknown, vec3};
use super::{Answer, best, turned_start};

const N: usize = 19;
const TAU: f64 = 0.0004;
// index slightly flexed, thumb opposed (palmar and radial abduction, rolled so the pad turns toward the index, light MCP
// and IP flexion), middle / ring / little curled more and more (curl 1 = CURL); bounds keep out hyperextension and fists
const PRIOR: [f64; 13] = [32., 40., 20., 0., 1., 1., 1., 0., 45., 20., -60., 20., 20.];
const SCALE: [f64; N] = [
    12., 15., 10., 5., 0.3, 0.3, 0.3, 5., 12., 12., 30., 10., 10., 1., 1., 1., 0.05, 0.05, 0.05,
];
pub const LO: [f64; N] = [
    0., 0., 0., -12., 0.3, 0.3, 0.3, -12., 0., -20., -110., 0., 0., -80., -80., -80., -1.5, -1.5, -1.5,
];
pub const HI: [f64; N] = [
    70., 90., 45., 12., 1.6, 1.6, 1.6, 12., 80., 45., 50., 45., 60., 80., 80., 80., 1.5, 1.5, 1.5,
];
/// Middle, ring, little at curl 1: mcp, pip, dip.
const CURL: [[f64; 3]; 3] = [[45., 62., 32.], [55., 72., 38.], [65., 82., 42.]];
const PRIOR_W: f64 = 0.75;
const WIDTH: (f64, f64) = (0.0005, 0.040); // supported object thickness (m)
const TILT: f64 = 25.0; // the index pad faces this far toward the thumb side (deg)
const FACE: f64 = 25.0; // deg: a pad's normal within this of the squeeze axis ...
const FACE_SCALE: f64 = 0.08; // ... and this much cosine past it is one residual unit
const CLEAR: f64 = 0.010; // middle / ring / little skin stays this far from the object (m)
const STEP: f64 = 15.0; // each outer finger is curled this much (deg) more than the last
const NFEV: [usize; 3] = [400, 600, 300]; // evaluations: reach, grip, polish
const ARM_FREE: f64 = 20.0; // deg: the wrist's free bend against the forearm, then per residual unit
const ARM_SIGMA: f64 = 8.0;
const STOP_SCALE: f64 = 0.002; // m of skin past the `stop` plane per residual unit
const PALM_REACH: f64 = 0.5; // the heel of the hand: the palm's skin within this share of its length ...
const PALM_LIFT: f64 = 0.012; // m: ... rests at most this far above a `palm` patch, by default ...
const PALM_W: f64 = 0.6; // ... with this weight against the pinch's own terms

/// A patch the heel of the hand rests over.
struct Patch {
    center: DVec3,
    normal: DVec3,
    axes: [DVec3; 2],
    size: [f64; 2],
    lift: f64,
    heel: Vec<u32>,
}

struct Pinch<'a> {
    hd: &'a Hand,
    w: f64,
    heading: f64,
    clear: f64,
    arm: Option<Arm>,
    /// (the plane's place, along x or y)
    stop: Option<(f64, usize)>,
    palm: Option<Patch>,
    pads: [Vec<u32>; 2],
    /// The pads' normals at rest: index, thumb.
    dirs: [DVec3; 2],
    clash: Clash,
    centre: DVec3,
    half: DVec3,
    others: Vec<u32>,
    own: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Pads on their faces, facing each other (skin may pass through the slab), the arm.
    Reach,
    /// Nothing of the hand inside the slab or past the stop, no finger inside another, the outer fingers clear.
    Grip,
    /// The gaps on the pads' measured surfaces, sharper.
    Polish,
}

/// The frame a start begins with.
type Start = (DMat3, DVec3);

struct At<'a, 'b> {
    pin: &'a Pinch<'b>,
    start: Start,
    stage: Stage,
}

fn degrees<S: Num>(x: &[S]) -> [S; 21] {
    let mut d = [S::c(0.0); 21];
    d[..4].copy_from_slice(&x[..4]);
    for k in 0..3 {
        (0..3).for_each(|j| d[4 + 4 * k + j] = x[4 + k] * CURL[k][j]);
        d[7 + 4 * k] = if k == 0 { x[7] } else { S::c(-3.0 * k as f64) };
    }
    d[16..].copy_from_slice(&x[8..13]);
    d
}

impl<'a> Pinch<'a> {
    /// Origin between the pads' centres, z from the index pad toward the thumb pad, x the heading from the wrist to the
    /// pinch made square to z.
    fn start_frame(&self, deg: &[f64; 21]) -> Start {
        let hd = self.hd;
        let p = hd.pose::<f64>(deg, None);
        let mean = |idx: &[u32]| {
            idx.iter().map(|&i| hd.vert(&p, i as usize).v()).sum::<DVec3>() / idx.len() as f64
        };
        let (ci, ct) = (mean(&self.pads[0]), mean(&self.pads[1]));
        let z = unit(ct - ci);
        let o = 0.5 * (ci + ct);
        let mut x = perp(unit(o - hd.h[0]), z);
        if x.length() < 1e-3 {
            x = perp(hd.ventral, z); // heading along the squeeze axis: any x will do
        }
        let x = unit(x);
        (DMat3::from_cols(x, z.cross(x), z), o)
    }

    fn box_sdf(&self, l: DVec3) -> f64 {
        let q = (l - self.centre).abs() - self.half;
        q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
    }

    #[inline(always)]
    fn box_at<S: Num>(&self, l: &V3<S>) -> S {
        box_sdf(&l.plus(-self.centre), self.half)
    }

    fn state<S: Num>(&self, x: &[S], start: &Start, stage: Stage, ws: &mut Work) -> (Posed<S>, M3<S>, V3<S>) {
        let (r, p) = turned_start(start, &x[13..19]);
        let posed = self.hd.pose(&degrees(x), Some((&r, &p)));
        self.hd.skin(&posed, ws);
        if stage != Stage::Reach {
            let n = self.hd.v.len();
            let (px, py, pz, g) = (&ws.x[..n], &ws.y[..n], &ws.z[..n], &mut ws.gap[..n]);
            for i in 0..n {
                g[i] = self.box_sdf(DVec3::new(px[i], py[i], pz[i]));
            }
        }
        (posed, r, p)
    }

    /// Pad `k` against its face: the smooth gap, and the contact's place.
    fn contact<S: Num>(&self, k: usize, p: &Posed<S>, tau: f64, ws: &mut Work) -> (S, V3<S>) {
        let idx = &self.pads[k];
        let sg = if k == 0 { -1.0 } else { 1.0 };
        for (s, &i) in ws.set.iter_mut().zip(idx) {
            *s = sg * ws.z[i as usize] - 0.5 * self.w;
        }
        soft_touch(&ws.set[..idx.len()], tau, 0.001, |j| {
            let q = self.hd.vert(p, idx[j] as usize);
            (q.z * sg - 0.5 * self.w, q)
        })
    }

    /// How squarely pad `k` faces its face (a cosine).
    fn facing<S: Num>(&self, k: usize, p: &Posed<S>) -> S {
        let b = bone([INDEX, THUMB][k], 2);
        p.m[b].mulc(self.dirs[k]).z * [1.0, -1.0][k]
    }

    fn heading<S: Num>(&self, p: &Posed<S>) -> S {
        (-p.t[0].x * p.t[0].norm().recip()).acos_deg()
    }

    /// Reach, grip, polish from the prior pose (seed 0) or a perturbed pose and frame.
    fn seed(&self, k: u64, nfev: &[usize; 3]) -> (f64, (Vec<f64>, Start)) {
        let mut ws = self.hd.work();
        let mut rng = Rng::new(k);
        let f0: [f64; 13] = std::array::from_fn(|i| {
            let v = PRIOR[i] + if k > 0 { rng.normal(0.0, 0.5) * SCALE[i] } else { 0.0 };
            v.clamp(LO[i] + 1e-6, HI[i] - 1e-6)
        });
        let mut start = self.start_frame(&degrees(&f0));
        if k > 0 {
            super::jolt(&mut start, &mut rng, 0.3, 0.004);
        }
        let mut z = f0.to_vec();
        z.resize(N, 0.0);
        let mut cost = f64::INFINITY;
        for ((stage, max_nfev), ftol) in
            [Stage::Reach, Stage::Grip, Stage::Polish].into_iter().zip(*nfev).zip([1e-6, 1e-6, 1e-5])
        {
            let l = Limits { lo: &LO, hi: &HI, scale: Scale::Fixed(&SCALE), max_nfev, ftol, xtol: 1e-12 };
            let r = trf::<20>(&At { pin: self, start, stage }, &z, &mut ws, l);
            (z, cost) = (r.x, r.cost);
        }
        (cost, (z, start))
    }

    fn report(&self, x: &[f64], p: &Posed<f64>, ws: &mut Work) -> Map<String, Value> {
        let low = |idx: &[u32], ws: &Work| idx.iter().map(|&i| ws.gap[i as usize]).fold(f64::INFINITY, f64::min);
        let at: [DVec3; 2] = std::array::from_fn(|k| self.contact(k, p, 0.0001, ws).1.v());
        let gaps: [f64; 2] = std::array::from_fn(|k| mm(low(&self.pads[k], ws), 2));
        let mut con = Map::new();
        for (k, name) in ["index", "thumb"].into_iter().enumerate() {
            let face = self.facing(k, p).clamp(-1.0, 1.0).acos().to_degrees();
            con.insert(
                name.into(),
                json!({"gap_mm": gaps[k], "x_mm": mm(at[k].x, 2), "y_mm": mm(at[k].y, 2),
                       "facing_deg": py_round(face, 1)}),
            );
        }
        let mut m = Map::new();
        m.insert("contacts".into(), con.into());
        m.insert("width_mm".into(), json!(mm(self.w, 2)));
        m.insert("pad_offset_mm".into(), json!(mm((at[0] - at[1]).truncate().length(), 2)));
        m.insert("squeeze_mm".into(), json!(py_round(gaps[0] + gaps[1], 2)));
        m.insert("heading_deg".into(), json!(py_round(self.heading(p), 1)));
        m.insert("penetration_mm".into(), json!(mm((-least(&ws.gap)).max(0.0), 3)));
        m.insert("finger_clash_mm".into(), json!(mm(self.clash.deepest(p, ws), 2)));
        m.insert("outer_fingers_clear_mm".into(), json!(mm(low(&self.others, ws), 1)));
        m.insert("angles_deg".into(), angles(&degrees(x)));
        if let Some((stop, axis)) = self.stop {
            let most = [&ws.x, &ws.y][axis][..self.own].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            m.insert("stop_clear_mm".into(), json!(mm(stop - most, 1)));
        }
        if let Some(arm) = &self.arm {
            let (w, dir) = wrist(self.hd, p);
            arm.report(w.v(), dir.v(), &mut m);
        }
        if let Some(pm) = &self.palm {
            let h = pm.heel.iter().map(|&i| (ws.p(i as usize) - pm.center).dot(pm.normal));
            m.insert("palm_mm".into(), json!(mm(h.fold(f64::INFINITY, f64::min), 1)));
        }
        m
    }
}

/// The signed distance of a point to a box about the origin.
#[inline(always)]
pub fn box_sdf<S: Num>(l: &V3<S>, half: DVec3) -> S {
    let q = [l.x.abs() - half.x, l.y.abs() - half.y, l.z.abs() - half.z];
    let k = if q[0].v() >= q[1].v() && q[0].v() >= q[2].v() {
        0
    } else if q[1].v() >= q[2].v() {
        1
    } else {
        2
    };
    if q[k].v() <= 0.0 {
        return q[k];
    }
    (q[0].hinge().sq() + q[1].hinge().sq() + q[2].hinge().sq()).sqrt()
}

impl Problem for At<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let pin = self.pin;
        let hd = pin.hd;
        let tau = if self.stage == Stage::Polish { 0.0001 } else { TAU };
        let (p, _, _) = pin.state(x, &self.start, self.stage, ws);
        let mut at = [V3::c(DVec3::ZERO); 2];
        for k in 0..2 {
            let mut gap;
            (gap, at[k]) = pin.contact(k, &p, tau, ws);
            if self.stage == Stage::Polish {
                let idx = &pin.pads[k];
                for (s, &i) in ws.set.iter_mut().zip(idx) {
                    *s = ws.gap[i as usize];
                }
                gap = soft_least(&ws.set[..idx.len()], tau, |j| pin.box_at(&hd.vert(&p, idx[j] as usize)));
            }
            out.push((gap - 0.0003) * (1.0 / 0.0006));
        }
        let (sum, dif) = (at[0] + at[1], at[0] - at[1]);
        out.all(&[sum.x * (0.5 / 0.0004), sum.y * (0.5 / 0.0004), dif.x * 1e3, dif.y * 1e3]);
        let face = FACE.to_radians().cos();
        for k in 0..2 {
            out.push((-pin.facing(k, &p) + face).hinge() * (1.0 / FACE_SCALE));
        }
        out.push((pin.heading(&p) - pin.heading).hinge() * 0.1);
        let d = degrees(x);
        let total: [S; 4] = std::array::from_fn(|f| d[4 * f] + d[4 * f + 1] + d[4 * f + 2]);
        for f in 0..3 {
            out.push((total[f] - total[f + 1] + STEP).hinge() * (1.0 / 15.0));
        }
        for i in 0..13 {
            out.push((x[i] - PRIOR[i]) * (PRIOR_W / SCALE[i]));
        }
        if let Some(arm) = &pin.arm {
            let (w, dir) = wrist(hd, &p);
            arm.residuals(&w, &dir, out);
        }
        if let Some(pm) = &pin.palm {
            for (s, &i) in ws.set.iter_mut().zip(&pm.heel) {
                let i = i as usize;
                *s = (DVec3::new(ws.x[i], ws.y[i], ws.z[i]) - pm.center).dot(pm.normal);
            }
            let (low, q) = soft_touch(&ws.set[..pm.heel.len()], TAU, 0.002, |j| {
                let q = hd.vert(&p, pm.heel[j] as usize).plus(-pm.center);
                (q.dotc(pm.normal), q)
            });
            out.push((low - pm.lift).hinge() * (PALM_W / 0.004));
            out.push((-low).hinge() * (PALM_W / 0.002));
            for (a, s) in pm.axes.iter().zip(pm.size) {
                out.push((q.dotc(*a).abs() - 0.5 * s).hinge() * (PALM_W / 0.008));
            }
        }
        if self.stage == Stage::Reach {
            return;
        }
        let gap = |i: usize| pin.box_at(&hd.vert(&p, i));
        for i in 0..hd.v.len() {
            if ws.gap[i] < 0.0002 {
                out.push((-gap(i) + 0.0002) * (1.0 / 0.0002));
            }
        }
        pin.clash.residuals(hd, &p, ws, 0.0004, out);
        keep_over(&ws.gap, &pin.others, pin.clear, 0.003, out, gap);
        if let Some((stop, axis)) = pin.stop {
            for i in 0..pin.own {
                if [&ws.x, &ws.y][axis][i] > stop {
                    let q = hd.vert(&p, i);
                    out.push(([q.x, q.y][axis] - stop) * (1.0 / STOP_SCALE));
                }
            }
        }
    }
}

/// (width, depth, length) in metres from the prop.
fn size(prop: &Value, edge: f64) -> Result<(f64, f64, f64)> {
    let empty = Map::new();
    let prop = prop.as_object().unwrap_or(&empty);
    let get = |key: &str, default: Option<f64>| match (prop.field(key), default) {
        (None, Some(d)) => Ok(d),
        (None, None) => bail!("a pinch prop needs '{key}' (the object's thickness between the pads, m)"),
        (Some(v), _) => {
            let n = number(v).map_err(|_| anyhow!("pinch prop '{key}' must be a number, got {}", repr(v)))?;
            ensure!(n.is_finite(), "pinch prop '{key}' must be finite, got {}", float(n));
            Ok(n)
        }
    };
    let (w, depth, length) = (get("width", None)?, get("depth", Some(0.15))?, get("length", Some(0.16))?);
    ensure!(
        WIDTH.0 <= w && w <= WIDTH.1,
        "pinch width {:.2} mm is outside the supported {}-{} mm",
        w * 1e3,
        g(WIDTH.0 * 1e3),
        g(WIDTH.1 * 1e3)
    );
    ensure!(
        depth > edge && length > 0.0,
        "pinch depth must exceed the edge inset ({} mm) and length must be positive",
        g(edge * 1e3)
    );
    Ok((w, depth, length))
}

/// The pinch.
///
/// prop     {"width": m, the object's thickness between the pads (0.5-40 mm), "depth": the held extent along the frame's
///          +x (default 0.15), "length": along its y, centred (0.16)}
/// edge     how far inside the object's edge the pads touch it (m, default 4 mm)
/// seeds    starts (8)
/// heading  (deg, 25: how far the direction from wrist to pinch strays from +x), clear (m, 10 mm: the middle, ring and
///          little fingers off the object), nfev (reach, grip, polish), stop and stop_axis ("x" or "y"), arm, palm
///          ({center, normal, axes: two unit vectors in the plane, size: [m, m], lift})
pub fn solve(hd: &Hand, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let known = ["heading", "clear", "nfev", "stop", "stop_axis", "arm", "palm", "edge", "seeds", "workers"];
    let bad = unknown(params, &known);
    ensure!(
        bad.is_empty(),
        "unknown pinch tuning {} (have heading, clear, nfev, stop, stop_axis, arm, palm)",
        sorted(bad)
    );
    let axis = match params.get("stop_axis") {
        None => 0,
        Some(v) => match v.as_str() {
            Some("x") => 0,
            Some("y") => 1,
            _ => bail!("pinch stop_axis must be \"x\" or \"y\", got {}", repr(v)),
        },
    };
    let edge = params.get("edge").map_or(Ok(0.004), number)?;
    ensure!(
        edge.is_finite() && edge >= 0.0,
        "pinch edge must be a non-negative number of metres, got {}",
        float(edge)
    );
    let seeds = params.get("seeds").map_or(Ok(8), count)?;
    ensure!(seeds >= 1, "pinch needs at least one seed");
    let (w, depth, length) = size(prop, edge)?;
    let nfev = limits(params.get("nfev"), NFEV)?;
    let arm = params.field("arm").map(|a| Arm::new(a, ARM_FREE, ARM_SIGMA)).transpose()?;
    let stop = match params.field("stop") {
        None => None,
        Some(v) => {
            let s = number(v)?;
            ensure!(s.is_finite(), "pinch stop must be a finite x (m), got {}", repr(v));
            Some((s, axis))
        }
    };
    let pads = [
        hd.surface(bone(INDEX, 2), hd.ventral, 0.0, 1.0)?,
        hd.surface(bone(THUMB, 2), hd.pad_t, 0.0, 1.0)?,
    ];
    ensure!(
        pads.iter().all(|p| p.len() >= 3),
        "the hand model has too little skin on the index or thumb pad for a pinch"
    );
    let palm = match params.field("palm") {
        None => None,
        Some(v) => {
            let m = v.as_object().ok_or_else(|| anyhow!("pinch palm is {{center, normal, axes, size, lift}}"))?;
            let get = |k: &str| m.get(k).ok_or_else(|| super::spec::Refusal("KeyError", format!("'{k}'")));
            let (axes, size) = (floats(get("axes")?)?, floats(get("size")?)?);
            ensure!(axes.len() == 6 && size.len() == 2, "pinch palm: axes are two 3-vectors, size two lengths (m)");
            let side: Vec<f64> = hd.v.iter().map(|v| (*v - hd.palm_c).dot(hd.across)).collect();
            let (lo, hi) = side.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
            // the palm's skin by the wrist, on the little finger's side
            let heel = hd.pick(|i| {
                hd.dom[i] == 0
                    && (hd.v[i] - hd.h[0]).dot(hd.along) < PALM_REACH * hd.palm_length
                    && side[i] > 0.25 * (hi - lo)
            });
            ensure!(heel.len() >= 3, "the hand model has too little skin at the heel of its palm for a `palm` rest");
            Some(Patch {
                center: vec3(get("center")?)?,
                normal: vec3(get("normal")?)?,
                axes: [DVec3::from_slice(&axes[..3]), DVec3::from_slice(&axes[3..])],
                size: [size[0], size[1]],
                lift: m.get("lift").map_or(Ok(PALM_LIFT), number)?,
                heel,
            })
        }
    };
    let (sn, cs) = TILT.to_radians().sin_cos();
    let pin = Pinch {
        hd,
        w,
        heading: params.get("heading").map_or(Ok(25.0), number)?,
        clear: params.get("clear").map_or(Ok(CLEAR), number)?,
        arm,
        stop,
        palm,
        pads,
        dirs: [unit(cs * hd.ventral + sn * hd.radial), hd.pad_t],
        clash: Clash::new(hd, &CLASH_PAIRS),
        centre: DVec3::new(0.5 * depth - edge, 0.0, 0.0),
        half: DVec3::new(0.5 * depth, 0.5 * length, 0.5 * w),
        others: hd.pick(|i| [MIDDLE, RING, LITTLE].iter().any(|&f| (bone(f, 0)..bone(f, 3)).contains(&hd.dom[i]))),
        own: hd.dom.partition_point(|&d| d < BONES),
    };
    let runs: Vec<_> = (0..seeds as u64).into_par_iter().map(|k| pin.seed(k, &nfev)).collect();
    let (cost, (z, start)) = best(runs);
    let mut ws = hd.work();
    let (p, r, o) = pin.state::<f64>(&z, &start, Stage::Polish, &mut ws);
    let report = pin.report(&z, &p, &mut ws);
    Ok(Answer::new(hd.rotations(&degrees(&z)), r.v(), o.v(), report, cost, seeds, Some(&z)))
}
