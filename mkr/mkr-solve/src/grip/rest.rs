//! Grip style `rest`: a relaxed hand on a plane.
//!
//! A hand left to itself on a table, a lap or a page: palm down (face "palm") or on its back (face "back"). Palm down,
//! the heel of the palm and the finger pads touch the plane and the palm arches between them; the wrist is a little
//! extended, the fingers curl gently, the thumb lies beside the index with its pad on the plane. On its back the dorsal
//! palm, the backs of the proximal and middle phalanges and the thumb rest on the plane, the fingertips curl up and
//! away. Each contact region is a smooth minimum of its skin's heights pulled to the gap above the plane, the hand's own
//! skin stays above it, no finger is inside another, and the joints stay near relaxed priors (weak: the contacts win).
//!
//! The unknowns are the 21 joint angles (deg), the palm centre's height over the plane (mm), the pitch (wrist extension:
//! + raises the fingers palm down, dips them on the back) and the roll (+ raises the thumb side), deg. The hand's yaw and
//! its place on the plane are free, so the grip frame is built from the solved hand. The static skin the model keeps near
//! the wrist (a sleeve cuff) follows the forearm: it is neither held off the plane nor counted as penetration.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{Num, V3};
use super::hand::{BONES, DOF, FOUR, Hand, Posed, THUMB, Work, bone, perp, unit};
use super::lsq::{Limits, Problem, Scale, Sink, trf};
use super::shared::{CLASH_PAIRS, Clash, angles, least, mm, soft_least};
use super::spec::{Fields, count, floats, number, repr, unknown};
use super::{Answer, best};

const N: usize = 24;
/// Priors, their widths and the bounds.
struct Face {
    prior: [f64; N],
    sigma: [f64; N],
    lo: [f64; N],
    hi: [f64; N],
}
// palm down: the relaxed curl, a slight fan, the thumb beside the index, the wrist extended about 8
const PALM: Face = Face {
    prior: [
        12., 18., 6., 3., 14., 21., 8., 0., 17., 24., 10., -3., 20., 28., 12., -8., 8., 4., 0., 10., 8., 20., 8., 0.,
    ],
    sigma: [
        12., 14., 10., 6., 12., 14., 10., 6., 12., 14., 10., 6., 12., 14., 10., 6., 15., 12., 20., 14., 14., 1e3, 8.,
        10.,
    ],
    lo: [
        -15., 0., 0., -15., -15., 0., 0., -15., -15., 0., 0., -15., -15., 0., 0., -15., -30., -25., -40., -10., -15.,
        0., -35., -45.,
    ],
    hi: [
        65., 85., 60., 15., 65., 85., 60., 15., 65., 85., 60., 15., 65., 85., 60., 15., 50., 30., 50., 50., 60., 150.,
        35., 45.,
    ],
};
// on its back the fingers lie nearly straight (MCP slightly extended: the arch of the knuckles holds them above the
// plane otherwise), the fingertips a little curled up, the thumb swung out and rolled
const BACK: Face = Face {
    prior: [
        -5., 15., 12., 3., -5., 15., 12., 0., -5., 15., 12., -3., -5., 15., 12., -8., -10., 4., 10., 0., 0., 20., 6.,
        0.,
    ],
    sigma: [
        10., 12., 10., 6., 10., 12., 10., 6., 10., 12., 10., 6., 10., 12., 10., 6., 15., 12., 20., 14., 14., 1e3, 8.,
        10.,
    ],
    lo: [
        -30., 0., 0., -20., -30., 0., 0., -20., -30., 0., 0., -20., -30., 0., 0., -20., -45., -25., -40., -15., -15.,
        0., -35., -45.,
    ],
    hi: [
        65., 85., 60., 20., 65., 85., 60., 20., 65., 85., 60., 20., 65., 85., 60., 20., 50., 30., 50., 50., 60., 150.,
        35., 45.,
    ],
};
/// (the soft minima's width m, the margin kept m, ftol, evaluations): the early stages see a blurred landscape, so every
/// start reaches the same basin; the last one is sharp.
const STAGES: [(f64, f64, f64, usize); 3] =
    [(0.002, 0.001, 1e-3, 100), (0.0006, 0.0004, 1e-4, 100), (0.00015, 0.00005, 1e-7, 150)];
const STARTS: [(f64, f64); 6] = [(0., 0.), (0., -9.), (0., 9.), (5., -4.), (5., 4.), (-5., 0.)]; // pitch, roll offsets
const GAP: f64 = 0.3; // mm: the gap each region is pulled to
const TUNING: [&str; 5] = ["angles", "pitch", "roll", "gap_mm", "nfev"];
const REGIONS: [&str; 6] = ["palm_heel", "index", "middle", "ring", "little", "thumb"];

struct Rest<'a> {
    hd: &'a Hand,
    palm: bool,
    prior: [f64; N],
    sigma: [f64; N],
    face: &'static Face,
    gap: f64,
    regions: [Vec<u32>; 6],
    /// How many vertices are the hand's own (they come first); the rest is the cuff.
    own: usize,
    clash: Clash,
}

struct Stage<'a, 'b> {
    rest: &'a Rest<'b>,
    tau: f64,
    margin: f64,
}

impl<'a> Rest<'a> {
    /// The plane's normal (out of it, toward the hand) in the hand's frame.
    fn normal<S: Num>(&self, pitch: S, roll: S) -> V3<S> {
        let hd = self.hd;
        let (sa, ca) = (pitch * 1f64.to_radians()).sin_cos();
        let (sb, cb) = (roll * 1f64.to_radians()).sin_cos();
        let (d, k) = if self.palm { (hd.dorsal, 1.0) } else { (hd.ventral, -1.0) };
        let v = V3::c(d).scale(ca) + V3::c(hd.along * k).scale(sa);
        (v.scale(cb) + V3::c(hd.radial).scale(sb)).unit()
    }

    /// The hand posed, its skin's heights over the plane in `ws.gap`, and the plane's normal.
    fn state<S: Num>(&self, x: &[S; N], ws: &mut Work) -> (Posed<S>, V3<S>) {
        let p = self.hd.pose(x[..21].try_into().unwrap(), None);
        self.hd.skin(&p, ws);
        let n = self.normal(x[22], x[23]);
        let (nv, k) = (n.v(), x[21].v() * 1e-3 - self.hd.palm_c.dot(n.v()));
        let len = self.hd.v.len();
        let (px, py, pz, g) = (&ws.x[..len], &ws.y[..len], &ws.z[..len], &mut ws.gap[..len]);
        for i in 0..len {
            g[i] = px[i] * nv.x + py[i] * nv.y + pz[i] * nv.z + k;
        }
        (p, n)
    }

    fn start(&self, seed: usize, ws: &mut Work) -> [f64; N] {
        let mut x = self.prior;
        let (dp, dr) = STARTS[seed % STARTS.len()];
        x[22] += dp;
        x[23] += dr;
        if seed >= STARTS.len() {
            let mut rng = Rng::new(seed as u64);
            (0..21).for_each(|i| x[i] += rng.normal(0.0, 0.35) * self.sigma[i]);
        }
        let inside = |v: f64, i: usize| v.clamp(self.face.lo[i] + 1e-6, self.face.hi[i] - 1e-6);
        (0..N).for_each(|i| x[i] = inside(x[i], i));
        // lowered until its lowest vertex touches
        self.state(&x, ws);
        x[21] = inside(x[21] - least(&ws.gap[..self.own]) * 1e3, 21);
        x
    }

    fn solve_seed(&self, seed: usize, nfev: &[usize; 3]) -> (f64, [f64; N]) {
        let mut ws = self.hd.work();
        let mut x = self.start(seed, &mut ws);
        let mut cost = f64::INFINITY;
        for ((tau, margin, ftol, _), max_nfev) in STAGES.into_iter().zip(*nfev) {
            let l = Limits { lo: &self.face.lo, hi: &self.face.hi, scale: Scale::Jac, max_nfev, ftol, xtol: 1e-9 };
            let r = trf::<24>(&Stage { rest: self, tau, margin }, &x, &mut ws, l);
            (x, cost) = (r.x.try_into().unwrap(), r.cost);
        }
        (cost, x)
    }
}

impl Problem for Stage<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let r = self.rest;
        let x: &[S; N] = x.try_into().unwrap();
        let (p, n) = r.state(x, ws);
        let height = |i: usize| (r.hd.vert(&p, i).plus(-r.hd.palm_c)).dot(&n) + x[21] * 1e-3;
        for idx in &r.regions {
            for (s, &i) in ws.set.iter_mut().zip(idx) {
                *s = ws.gap[i as usize];
            }
            let g = soft_least(&ws.set[..idx.len()], self.tau, |k| height(idx[k] as usize));
            out.push((g - r.gap * 1e-3) * (1.0 / 0.0003));
        }
        for i in 0..r.own {
            if ws.gap[i] < self.margin {
                out.push((-height(i) + self.margin) * (1.0 / 0.0001));
            }
        }
        r.clash.residuals(r.hd, &p, ws, 0.0004, out);
        for i in 0..N {
            out.push((x[i] - r.prior[i]) * (0.5 / r.sigma[i]));
        }
    }
}

/// The resting hand.
///
/// prop     {"surface": "plane"}
/// face     "palm": palm down, palm heel and finger pads on the plane; "back": the back of the hand down
/// seeds    starts (pitch and roll offsets, then random fingers too), 6
/// angles {joint: deg}: replaces a joint's relaxed prior; pitch, roll (deg, tolerance): the prior on the wrist extension
/// and the roll; gap_mm: the gap the contacts are pulled to; nfev: the evaluation limits of the three stages
///
/// The grip frame: origin on the plane directly below the palm centre, z the plane's normal toward the hand, x the
/// hand's heading (wrist to fingers) projected onto the plane, y = z cross x.
pub fn solve(hd: &Hand, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let surface = prop.as_object().and_then(|m| m.get("surface")).unwrap_or(&Value::Null);
    ensure!(surface.as_str() == Some("plane"), "rest needs prop['surface'] == 'plane', got {}", repr(surface));
    let face = params.get("face").cloned().unwrap_or(json!("palm"));
    let palm = match face.as_str() {
        Some("palm") => true,
        Some("back") => false,
        _ => bail!("face must be 'palm' or 'back', got {}", repr(&face)),
    };
    let seeds = params.get("seeds").map_or(Ok(6), count)?;
    ensure!(seeds >= 1, "seeds must be at least 1, got {}", repr(&params["seeds"]));
    let mut known = TUNING.to_vec();
    known.extend(["face", "seeds", "workers"]);
    let bad = unknown(params, &known);
    ensure!(bad.is_empty(), "unknown rest tuning {} (have {})", bad.join(", "), TUNING.join(", "));
    let f = if palm { &PALM } else { &BACK };
    let (mut prior, mut sigma) = (f.prior, f.sigma);
    if let Some(v) = params.field("angles") {
        let m = v
            .as_object()
            .ok_or_else(|| anyhow!("angles must be a {{joint name: degrees}} mapping, got {}", repr(v)))?;
        for (k, v) in m {
            let i = DOF
                .iter()
                .position(|d| d == k)
                .ok_or_else(|| anyhow!("angles: unknown joint '{k}' (have {})", DOF.join(", ")))?;
            prior[i] = number(v)?;
        }
    }
    for (i, k) in [(22, "pitch"), (23, "roll")] {
        if let Some(v) = params.field(k) {
            match floats(v) {
                Ok(a) if a.len() == 2 => (prior[i], sigma[i]) = (a[0], a[1]),
                _ => bail!("{k} must be (degrees, tolerance), got {}", repr(v)),
            }
            ensure!(sigma[i] > 0.0, "{k}: the tolerance must be positive");
        }
    }
    let gap = params.field("gap_mm").map_or(Ok(GAP), number)?;
    let nfev = params.field("nfev").map(floats).transpose()?.unwrap_or(STAGES.map(|s| s.3 as f64).to_vec());
    ensure!(
        gap >= 0.0 && nfev.len() == STAGES.len() && nfev.iter().all(|n| *n >= 1.0),
        "gap_mm must be >= 0 and nfev {} positive iteration caps",
        STAGES.len()
    );
    let nfev: [usize; 3] = std::array::from_fn(|i| nfev[i] as usize);

    let down = if palm { hd.ventral } else { hd.dorsal }; // the side of the hand that lies on the plane
    let reach = if palm { 0.45 } else { 0.9 } * hd.palm_length;
    let mut regions: [Vec<u32>; 6] = Default::default();
    regions[0] = hd.pick(|i| {
        hd.dom[i] == 0 && (hd.v[i] - hd.h[0]).dot(hd.along) < reach && (hd.v[i] - hd.palm_c).dot(down) > 0.0
    });
    for k in 0..FOUR.len() {
        regions[1 + k] = if palm {
            hd.surface(bone(k + 1, 2), hd.ventral, 0.0, 1.0)?
        } else {
            let mut v = hd.surface(bone(k + 1, 0), hd.dorsal, 0.0, 1.0)?;
            v.extend(hd.surface(bone(k + 1, 1), hd.dorsal, 0.0, 1.0)?);
            v
        };
    }
    regions[5] = if palm {
        hd.surface(bone(THUMB, 2), hd.pad_t, 0.0, 1.0)?
    } else {
        hd.of(&[bone(THUMB, 1), bone(THUMB, 2)])
    };
    let face = if palm { "palm" } else { "back" };
    for (k, r) in REGIONS.iter().zip(&regions) {
        ensure!(
            !r.is_empty(),
            "no skin found for the {k} contact of a {face} rest: is the hand model skinned the usual way?"
        );
    }
    let own = hd.dom.partition_point(|&d| d < BONES);
    let rest = Rest { hd, palm, prior, sigma, face: f, gap, regions, own, clash: Clash::new(hd, &CLASH_PAIRS) };
    let runs: Vec<_> = (0..seeds as usize).into_par_iter().map(|s| rest.solve_seed(s, &nfev)).collect();
    let (cost, x) = best(runs);
    let mut ws = hd.work();
    let (p, n) = rest.state(&x, &mut ws);
    let n: DVec3 = n.v();
    let ex = unit(perp(hd.along, n));
    let r = DMat3::from_cols(ex, n.cross(ex), n);
    let contacts: Map<String, Value> = REGIONS
        .iter()
        .zip(&rest.regions)
        .map(|(k, idx)| {
            let g = idx.iter().map(|&i| ws.gap[i as usize]).fold(f64::INFINITY, f64::min);
            (k.to_string(), json!({"gap_mm": mm(g, 2)}))
        })
        .collect();
    let under = |z: &[f64]| if z.is_empty() { 0.0 } else { (-least(z)).max(0.0) };
    let mut m = Map::new();
    m.insert("contacts".into(), contacts.into());
    m.insert("face".into(), json!(face));
    m.insert("palm_height_mm".into(), json!(py_round(x[21], 1)));
    m.insert("wrist_height_mm".into(), json!(py_round((hd.h[0] - hd.palm_c).dot(n) * 1e3 + x[21], 1)));
    m.insert("pitch_deg".into(), json!(py_round(x[22], 1)));
    m.insert("roll_deg".into(), json!(py_round(x[23], 1)));
    m.insert("penetration_mm".into(), json!(mm(under(&ws.gap[..own]), 3)));
    m.insert("cuff_penetration_mm".into(), json!(mm(under(&ws.gap[own..]), 1)));
    m.insert("finger_clash_mm".into(), json!(mm(rest.clash.deepest(&p, &ws), 2)));
    m.insert("angles_deg".into(), angles(&x));
    let deg = x[..21].try_into().unwrap();
    Ok(Answer::new(hd.rotations(deg), r, hd.palm_c - x[21] * 1e-3 * n, m, cost, seeds, Some(&x)))
}
