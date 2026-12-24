//! Grip style `wheel`: the power grip on a ring.
//!
//! A hand holding a ring (a torus: steering wheel, ring handle, hoop): the palm lies on the tube, the four fingers wrap
//! round it with all three phalanges on its surface, the thumb comes round the other way: its pad rests on the tube on
//! the side opposite to the one the fingers wrap toward, pointing along the tube toward the index side. Every phalanx's
//! palmar surface, the palm and the thumb pad touch the tube (smooth minima), no hand vertex (palm and cuff included) is
//! inside it, no finger inside another, and the joints stay near typical power-grip postures inside their bounds.
//!
//! GRIP FRAME: the torus has its ring centre at (-R, 0, 0), axis +z and tube radius r. The origin is on the tube's
//! centreline at the ring angle of the palm centre (which has y = 0), x radially outward, y along the ring
//! (counter-clockwise seen from +z), z the ring's axis. "Section angle": around the centreline in the (x, z) plane, from
//! +x toward +z. Unknowns: the 21 joint angles, and the hand's placement relative to a design (palm centre on the
//! approach side of the tube, the palm facing its centre, the fingers along the wrap, the knuckle line along the ring):
//! the palm centre's distance from the centreline and a rotation about the hand's own three axes. (Sliding the hand
//! round the ring is a symmetry, removed by keeping the palm centre at y = 0; swinging it round the tube is nearly one,
//! so the palm centre stays on the approach side.)
//! Start: the palm on the tube, every finger closed from its base outwards until each phalanx touches it, the thumb from
//! a few starts (a short least squares on its five joints); then least squares on everything.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::{linspace, py_mod, py_round};
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{M3, Num, V3, rotvec};
use super::hand::{DOF, FOUR, Hand, INDEX, MIDDLE, Posed, Skin, THUMB, Work, bone};
use super::lsq::{Limits, Problem, Scale, Sink, Solved, dogbox, shaken};
use super::shared::{ArmSpec, CLASH_PAIRS, Clash, angles, least, mm, soft_least, soft_place, wrist};
use super::spec::{Fields, floats, number, repr, unknown};
use super::{Answer, best};

const N: usize = 25;
// a cylinder grasp (index and middle MCP/PIP/DIP about 50-60/70-90/30-40, ring and little a little more flexed, the
// thumb abducted 30-40 with 10-30 of MCP and IP flexion). The priors are weak: the contacts decide, they pick among the
// ways of touching; the bounds keep out hooks and hyperextension
const PRIOR: [f64; 21] = [
    52., 78., 32., 0., 55., 82., 34., 0., 60., 85., 38., 0., 65., 88., 40., 0., 35., 25., -10., 20., 20.,
];
// ... then the placement: the palm centre's distance from the centreline beyond the design (mm), the hand's roll, pitch
// (+ tips the fingers toward the back of the hand) and yaw (+ toward the little finger), deg; the same for either hand
const SIGMA: [f64; N] = [
    14., 16., 12., 5., 14., 16., 12., 5., 14., 16., 12., 5., 14., 16., 12., 5., 15., 25., 35., 15., 15., 6., 15., 15.,
    20.,
];
const LO: [f64; N] = [
    0., 5., -5., -12., 0., 5., -5., -12., 0., 5., -5., -12., 0., 5., -5., -12., 0., -30., -90., -5., -5., -8., -35.,
    -40., -40.,
];
const HI: [f64; N] = [
    92., 105., 75., 12., 92., 105., 75., 12., 92., 105., 75., 12., 92., 105., 75., 12., 70., 80., 50., 50., 60., 25.,
    35., 40., 40.,
];
const PLACE: [&str; 4] = ["dist", "roll", "pitch", "yaw"];
const G0: f64 = 0.0003; // touching: the smallest gap of a contact surface sits this far outside (m)
const SECTION: (f64, f64) = (25.0, 150.0); // the thumb's contact lies this many degrees behind the palm, against the wrap
const TANGENT: (f64, f64) = (15.0, 90.0); // ... and this many mm from the palm centre along the tube toward the index
const ALIGN: f64 = 0.7; // the thumb lies within acos(this) = 45 degrees of the tube's direction
/// Thumb: palmar, radial, roll, mcp, ip.
const THUMB_STARTS: [[f64; 5]; 8] = [
    [23., 50., -30., 15., 15.],
    [45., 40., -40., 15., 15.],
    [45., 70., 0., 15., 15.],
    [65., 40., -40., 15., 15.],
    [30., 70., 0., 15., 15.],
    [20., 20., 0., 15., 15.],
    [35., 55., -20., 20., 20.],
    [50., 25., -30., 10., 10.],
];
const PITCHES: [f64; 8] = [0., -10., -20., -5., -15., -25., -8., -18.]; // seeds' start pitch (deg), the fingers' tilt
const NFEV: [usize; 2] = [60, 20]; // least-squares iterations: reach (loose), polish (tight)
const SETTLE_NFEV: usize = 100; // ... and the winner's walk on
const SPACING: f64 = 0.002; // m: the skin is searched on one vertex per cell this big
// the arm: the wrist's bend against the forearm of the best allowed elbow is free this far, then per residual unit (deg).
// Without it a hand whose proportions grip best tilted (short fingers, a long palm) tilts, and the wrist takes the tilt
const WRIST_FREE: f64 = 15.0;
const WRIST_SIGMA: f64 = 5.0;
const LOOSE: f64 = 0.0004;
const TIGHT: f64 = 0.00015;

pub struct Wheel<'a> {
    hd: &'a Hand,
    ring: f64,
    tube: f64,
    theta: f64,
    wrap: f64,
    prior: [f64; N],
    section: (f64, f64),
    tangent: (f64, f64),
    arm: Option<ArmSpec>,
    /// The hand's axes (along, across, ventral), exactly square.
    axes: DMat3,
    /// The palmar skin of the 12 phalanges (finger by finger), the palm, the thumb's pad.
    sets: Vec<Vec<u32>>,
    thumb_all: Vec<u32>,
    clash: Clash,
    clash_thumb: Clash,
}

const PALM: usize = 12;
const PAD: usize = 13;

impl<'a> Wheel<'a> {
    fn new(hd: &'a Hand, a: Args) -> Result<Self> {
        let mut sets = Vec::new();
        for f in 0..4 {
            for j in 0..3 {
                sets.push(hd.surface(bone(f + 1, j), hd.ventral, 0.0, 1.0)?);
            }
        }
        sets.push(hd.pick(|i| hd.dom[i] == 0 && (hd.v[i] - hd.palm_c).dot(hd.ventral) > 0.006));
        sets.push(hd.surface(bone(THUMB, 2), hd.pad_t, 0.20, 0.92)?);
        ensure!(
            sets.iter().all(|s| !s.is_empty()),
            "the hand model lacks palmar skin on a phalanx, on the palm or on the thumb pad"
        );
        let mut prior = [0.0; N];
        prior[..21].copy_from_slice(&a.prior);
        Ok(Wheel {
            hd,
            ring: a.radius,
            tube: a.tube,
            theta: a.approach.to_radians(),
            wrap: a.wrap,
            prior,
            section: a.section,
            tangent: (a.tangent.0 * 1e-3, a.tangent.1 * 1e-3),
            arm: a.arm,
            axes: DMat3::from_cols(hd.along, hd.chir * hd.ventral.cross(hd.along), hd.ventral),
            sets,
            thumb_all: hd.surface(bone(THUMB, 2), hd.pad_t, 0.0, 1.0)?,
            clash: Clash::new(hd, &CLASH_PAIRS),
            clash_thumb: Clash::new(hd, &[(THUMB, INDEX), (THUMB, MIDDLE)]),
        })
    }

    /// The grip frame's axes and origin in the hand's frame for a placement.
    fn frame<S: Num>(&self, pl: &[S]) -> (M3<S>, V3<S>) {
        let (sn, cs) = self.theta.sin_cos();
        let u = DVec3::new(cs, 0.0, sn); // from the tube's centreline to the palm centre
        let (vg, ag) = (-u, self.wrap * DVec3::new(-sn, 0.0, cs)); // the palm's normal, the fingers' direction
        let mine = DMat3::from_cols(ag, self.hd.chir * vg.cross(ag), vg); // the hand's axes in the grip frame
        let rad = 1f64.to_radians();
        let turn = rotvec(&V3::new(pl[1] * rad, pl[2] * rad, pl[3] * rad));
        // R = axes (mine turn)^T
        let r = M3::c(&self.axes).mul(&M3::c(&mine).mul(&turn).transpose());
        let d = pl[0] * 1e-3 + (self.tube + 0.012);
        let p = V3::c(self.hd.palm_c) - r.mulc(u).scale(d);
        (r, p)
    }

    #[inline(always)]
    fn gap(&self, p: DVec3) -> f64 {
        let a = ((p.x + self.ring).powi(2) + p.y * p.y).sqrt() - self.ring;
        (a * a + p.z * p.z).sqrt() - self.tube
    }

    #[inline(always)]
    fn gap_at<S: Num>(&self, q: &V3<S>) -> S {
        let a = ((q.x + self.ring).sq() + q.y.sq()).sqrt() - self.ring;
        (a.sq() + q.z.sq()).at_least(1e-24).sqrt() - self.tube
    }

    /// The hand posed at `x` in the grip frame, its skin's distances to the tube in `ws.gap`.
    fn state<S: Num>(&self, x: &[S; N], ws: &mut Work) -> Posed<S> {
        let (r, p) = self.frame(&x[21..]);
        let posed = self.hd.pose(x[..21].try_into().unwrap(), Some((&r, &p)));
        self.hd.skin(&posed, ws);
        let n = self.hd.v.len();
        let (px, py, pz, g) = (&ws.x[..n], &ws.y[..n], &ws.z[..n], &mut ws.gap[..n]);
        for i in 0..n {
            g[i] = self.gap(DVec3::new(px[i], py[i], pz[i]));
        }
        posed
    }

    fn load(ws: &mut Work, idx: &[u32]) {
        for (s, &i) in ws.set.iter_mut().zip(idx) {
            *s = ws.gap[i as usize];
        }
    }

    fn touching<S: Num>(&self, set: usize, p: &Posed<S>, tau: f64, ws: &mut Work) -> S {
        let idx = &self.sets[set];
        Self::load(ws, idx);
        soft_least(&ws.set[..idx.len()], tau, |k| self.gap_at(&self.hd.vert(p, idx[k] as usize)))
    }

    /// Where a set of skin touches: its vertices near the smallest gap, weighted.
    fn place<S: Num>(&self, idx: &[u32], p: &Posed<S>, ws: &mut Work) -> V3<S> {
        Self::load(ws, idx);
        soft_place(&ws.set[..idx.len()], 0.0008, |k| {
            let q = self.hd.vert(p, idx[k] as usize);
            (self.gap_at(&q), q)
        })
    }

    /// (section angle in deg, ring angle in rad) of a point.
    fn section<S: Num>(&self, c: &V3<S>) -> (S, S) {
        let x = c.x + self.ring;
        let ring = (x.sq() + c.y.sq()).sqrt();
        (c.z.atan2(ring - self.ring) * 1f64.to_degrees(), c.y.atan2(x))
    }

    /// Where the thumb pad meets the tube: degrees behind the palm centre against the wrap, the offset along the tube
    /// toward the index side (m), the cosine between the thumb and the tube's direction that way.
    fn thumb_slot<S: Num>(&self, p: &Posed<S>, ws: &mut Work) -> [S; 3] {
        let (sec, ring) = self.section(&self.place(&self.sets[PAD], p, ws));
        let behind = -(py_mod(sec.v() - self.theta.to_degrees() + 180.0, 360.0) - 180.0) * self.wrap;
        let toward = -self.hd.chir * self.wrap;
        let b = bone(THUMB, 2);
        let thumb = p.m[b].mulc(self.hd.bone_dir[b]);
        let (sn, cs) = ring.sin_cos();
        [sec.chain(behind, -self.wrap), ring * (toward * self.ring), (thumb.y * cs - thumb.x * sn) * toward]
    }

    fn slot_terms<S: Num>(&self, p: &Posed<S>, ws: &mut Work, out: &mut impl Sink<S>) {
        let [behind, tang, cos] = self.thumb_slot(p, ws);
        out.push((-behind + self.section.0).hinge() * 0.1);
        out.push((behind - self.section.1).hinge() * 0.1);
        out.push((-tang + self.tangent.0).hinge() * (1.0 / 0.008));
        out.push((tang - self.tangent.1).hinge() * (1.0 / 0.008));
        out.push((-cos + ALIGN).hinge() * (1.0 / 0.2));
    }

    /// No hand vertex inside the tube.
    fn walls<S: Num>(&self, p: &Posed<S>, ws: &Work, out: &mut impl Sink<S>) {
        for i in 0..self.hd.v.len() {
            if ws.gap[i] < G0 {
                out.push((-self.gap_at(&self.hd.vert(p, i)) + G0) * (1.0 / 0.0001));
            }
        }
    }

    /// Degrees the wrist bends against the forearm of the best allowed elbow: None without an arm, 90 when no elbow is
    /// allowed.
    fn wrist_bend<S: Num>(&self, p: &Posed<S>) -> Option<S> {
        let (w, dir) = wrist(self.hd, p);
        self.arm.as_ref().map(|a| a.least_bend(&w, &dir).unwrap_or(S::c(90.0)))
    }

    // ---- starts
    /// The palm centre's distance (mm beyond the design) at which the palm just touches.
    fn palm_touch(&self, deg: &[f64; 21], pl: &[f64; 4], ws: &mut Work) -> f64 {
        let (mut lo, mut hi) = (-25.0, 70.0);
        for _ in 0..28 {
            let mid = 0.5 * (lo + hi);
            let near = self.nearest(deg, &[mid, pl[1], pl[2], pl[3]], &self.sets[PALM], ws);
            if near > G0 { hi = mid } else { lo = mid }
        }
        0.5 * (lo + hi)
    }

    /// The least gap of the vertices `idx`.
    fn nearest(&self, deg: &[f64; 21], pl: &[f64; 4], idx: &[u32], ws: &mut Work) -> f64 {
        let (r, p) = self.frame::<f64>(pl);
        let posed = self.hd.pose(deg, Some((&r, &p)));
        for (s, &i) in ws.set.iter_mut().zip(idx) {
            *s = self.gap(self.hd.vert(&posed, i as usize).v());
        }
        least(&ws.set[..idx.len()])
    }

    /// Every finger from its base outwards: open the joint, then close it until its phalanx touches the tube (a joint
    /// that never touches goes to its limit).
    fn close_fingers(&self, deg: &mut [f64; 21], pl: &[f64; 4], ws: &mut Work) {
        for f in 0..4 {
            deg[4 * f..4 * f + 3].copy_from_slice(&LO[4 * f..4 * f + 3]);
            deg[4 * f + 3] = 0.0;
            for j in 0..3 {
                let (k, idx) = (4 * f + j, &self.sets[3 * f + j]);
                let mut near = |a: f64, deg: &mut [f64; 21]| {
                    deg[k] = a;
                    self.nearest(deg, pl, idx, ws)
                };
                let (mut open, mut shut) = (None, None);
                for a in linspace(LO[k], HI[k], 19) {
                    if near(a, deg) <= G0 {
                        shut = Some(a);
                        break;
                    }
                    open = Some(a);
                }
                deg[k] = match (open, shut) {
                    (_, None) => HI[k],
                    (None, _) => LO[k],
                    (Some(mut lo), Some(mut hi)) => {
                        for _ in 0..14 {
                            let mid = 0.5 * (lo + hi);
                            if near(mid, deg) > G0 { lo = mid } else { hi = mid }
                        }
                        hi
                    }
                };
            }
        }
    }

    /// One start: the design placement (seed 0) or a perturbed one, then close the fingers, place the thumb, refine.
    fn grip_seed(&self, seed: u64, nfev: &[usize; 2]) -> (f64, [f64; N]) {
        let mut ws = self.hd.work();
        let mut pl = [0.0; 4];
        if seed > 0 {
            let mut rng = Rng::new(seed);
            for (p, s) in pl[1..].iter_mut().zip([3.0, 3.0, 6.0]) {
                *p = rng.normal(0.0, s);
            }
            pl[2] += PITCHES[seed as usize % PITCHES.len()];
        }
        let mut deg: [f64; 21] = self.prior[..21].try_into().unwrap();
        pl[0] = self.palm_touch(&deg, &pl, &mut ws);
        (0..4).for_each(|i| pl[i] = pl[i].clamp(LO[21 + i], HI[21 + i]));
        self.close_fingers(&mut deg, &pl, &mut ws);
        let mut x = [0.0; N];
        x[..21].copy_from_slice(&deg);
        x[21..].copy_from_slice(&pl);
        let thumbs: Vec<(f64, Vec<f64>)> = (0..4)
            .map(|k| {
                let z = THUMB_STARTS[(k + 3 * seed as usize) % THUMB_STARTS.len()];
                let z: [f64; 5] = std::array::from_fn(|i| z[i].clamp(LO[16 + i], HI[16 + i]));
                let l = Limits {
                    lo: &LO[16..21],
                    hi: &HI[16..21],
                    scale: Scale::Fixed(&SIGMA[16..21]),
                    max_nfev: 40,
                    ftol: 1e-8,
                    xtol: 1e-8,
                };
                let r = dogbox::<8>(&Thumb(self, &x), &z, &mut ws, l);
                (r.cost, r.x)
            })
            .collect();
        x[16..21].copy_from_slice(&best(thumbs).1);
        for (max_nfev, tau) in [(nfev[0], LOOSE), (nfev[1], TIGHT)] {
            let l = Limits { lo: &LO, hi: &HI, scale: Scale::Fixed(&SIGMA), max_nfev, ftol: 1e-8, xtol: 1e-10 };
            x = dogbox::<28>(&All(self, tau), &x, &mut ws, l).x.try_into().unwrap();
        }
        (All(self, TIGHT).cost(&x, &mut ws), x)
    }

    fn report(&self, x: &[f64; N], p: &Posed<f64>, ws: &mut Work) -> Map<String, Value> {
        let hd = self.hd;
        let gap = |idx: &[u32], ws: &Work| idx.iter().map(|&i| ws.gap[i as usize]).fold(f64::INFINITY, f64::min);
        let psi = py_mod(self.theta.to_degrees(), 360.0);
        let mut contacts = Map::new();
        for f in 0..4 {
            let g: [f64; 3] = std::array::from_fn(|j| gap(&self.sets[3 * f + j], ws));
            let tip = py_mod(self.section(&self.place(&self.sets[3 * f + 2], p, ws)).0, 360.0);
            contacts.insert(
                FOUR[f].into(),
                json!({"gap_mm": mm(least(&g), 2), "prox_mm": mm(g[0], 2), "mid_mm": mm(g[1], 2),
                       "dist_mm": mm(g[2], 2),
                       "wrapped_deg": py_round(py_mod((tip - psi) * self.wrap, 360.0), 0)}),
            );
        }
        let [behind, tang, cos] = self.thumb_slot(p, ws);
        let sec = py_mod(self.section(&self.place(&self.sets[PAD], p, ws)).0, 360.0);
        contacts.insert(
            "thumb".into(),
            json!({"gap_mm": mm(gap(&self.thumb_all, ws), 2), "section_deg": py_round(sec, 1),
                   "behind_palm_deg": py_round(behind, 1), "tangent_mm": mm(tang, 1), "along_tube": py_round(cos, 2)}),
        );
        contacts.insert("palm".into(), json!({"gap_mm": mm(gap(&self.sets[PALM], ws), 2)}));
        let c = p.t[0].v() + p.m[0].v() * (hd.palm_c - hd.h[0]);
        let place: Map<String, Value> =
            PLACE.iter().zip(&x[21..]).map(|(k, v)| (k.to_string(), json!(py_round(*v, 1)))).collect();
        let mut m = Map::new();
        m.insert("contacts".into(), contacts.into());
        m.insert("palm_centre_mm".into(), json!(mm(self.gap(c) + self.tube, 1)));
        m.insert("penetration_mm".into(), json!(mm((-least(&ws.gap)).max(0.0), 3)));
        m.insert("finger_clash_mm".into(), json!(mm(self.clash.deepest(p, ws), 2)));
        m.insert("angles_deg".into(), angles(x));
        m.insert("placement".into(), place.into());
        m.insert("wrist_bend_deg".into(), json!(self.wrist_bend(p).map(|b| py_round(b, 1))));
        m
    }
}

/// Everything, its soft minima `tau` sharp (m).
struct All<'a, 'b>(&'a Wheel<'b>, f64);

impl Problem for All<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let w = self.0;
        let p = w.state(x.try_into().unwrap(), ws);
        for k in 0..w.sets.len() {
            out.push((w.touching(k, &p, self.1, ws) - G0) * (1.0 / 0.0005));
        }
        w.slot_terms(&p, ws, out);
        for i in 0..N {
            out.push((x[i] - w.prior[i]) * (0.5 / SIGMA[i]));
        }
        w.walls(&p, ws, out);
        w.clash.residuals(w.hd, &p, ws, 0.0003, out);
        if let Some(b) = w.wrist_bend(&p) {
            out.push((b - WRIST_FREE).hinge() * (1.0 / WRIST_SIGMA));
        }
    }
}

/// The thumb alone (its five joints), the rest of the hand held.
struct Thumb<'a, 'b>(&'a Wheel<'b>, &'a [f64; N]);

impl Problem for Thumb<'_, '_> {
    fn residuals<S: Num>(&self, z: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let w = self.0;
        let x = std::array::from_fn(|i| if (16..21).contains(&i) { z[i - 16] } else { S::c(self.1[i]) });
        let p = w.state(&x, ws);
        out.push((w.touching(PAD, &p, LOOSE, ws) - G0) * (1.0 / 0.0005));
        w.slot_terms(&p, ws, out);
        for i in 16..21 {
            out.push((x[i] - w.prior[i]) * (0.5 / SIGMA[i]));
        }
        w.walls(&p, ws, out);
        w.clash_thumb.residuals(w.hd, &p, ws, 0.0003, out);
    }
}

struct Args {
    radius: f64,
    tube: f64,
    approach: f64,
    wrap: f64,
    prior: [f64; 21],
    section: (f64, f64),
    tangent: (f64, f64),
    arm: Option<ArmSpec>,
}

fn pair(v: Option<&Value>, key: &str, default: (f64, f64)) -> Result<(f64, f64)> {
    let Some(v) = v else { return Ok(default) };
    match floats(v) {
        Ok(a) if a.len() == 2 && a[0] <= a[1] => Ok((a[0], a[1])),
        _ => bail!("{key} is a (min, max) pair, got {}", repr(v)),
    }
}

fn arm(v: &Value) -> Result<ArmSpec> {
    let read = || -> Result<_> {
        let m = v.as_object().ok_or_else(|| anyhow!(""))?;
        let get = |k: &str| m.get(k).ok_or_else(|| anyhow!(""));
        Ok((
            number(get("a")?)?,
            number(get("b")?)?,
            [floats(get("shoulder")?)?, floats(get("up")?)?, floats(get("out")?)?],
        ))
    };
    let Ok((a, b, v)) = read() else {
        bail!("arm is {{shoulder: [x, y, z], a: m, b: m, up: [x, y, z], out: [x, y, z]}} in the prop frame")
    };
    ensure!(
        a > 0.0 && b > 0.0 && v.iter().all(|v| v.len() == 3),
        "arm: a and b are positive lengths, shoulder / up / out 3-vectors"
    );
    let [s, up, out] = v.map(|v| DVec3::from_slice(&v));
    Ok(ArmSpec::free(s, a, b, up, out))
}

/// The wheel grip.
///
/// prop      {"radius": m (the ring's), "tube": m (the tube's)}. Meant for tubes of 8-25 mm and rings of 60-500 mm; a
///           tube too big to close the fingers round gets the wrap the hand manages (the report's gaps say how far the
///           last phalanges are).
/// approach  degrees, where the palm is seen from the tube's centreline in the section plane: 0 = +x (outer side), 90 =
///           +z (default), 180 = -x (inner side), 270 = -z
/// wrap      +1 / -1: the fingers go round the tube through increasing / decreasing section angle
/// seeds     starts (default 8), the lowest cost wins
/// prior {joint: deg}, thumb_section (min, max) degrees the thumb's contact lies behind the palm, thumb_tangent (min,
/// max) mm it lies along the tube toward the index side, nfev (reach, polish), arm {shoulder, a, b, up, out}: the wrist's
/// bend against the forearm of the best allowed elbow stays within 15 degrees where the contacts allow
pub fn solve(skin: &Skin, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let Some(prop) = prop.as_object() else {
        bail!("a wheel prop is a dict with 'radius' (ring radius, m) and 'tube' (tube radius, m)")
    };
    let read = || -> Result<_> {
        let get = |k: &str| prop.get(k).ok_or_else(|| anyhow!(""));
        Ok((
            number(get("radius")?)?,
            number(get("tube")?)?,
            params.get("approach").map_or(Ok(90.0), number)?,
            params.get("wrap").map_or(Ok(1.0), number)?,
        ))
    };
    let Ok((radius, tube, approach, wrap)) = read() else {
        bail!(
            "a wheel prop needs numeric 'radius' (ring radius, m) and 'tube' (tube radius, m); approach is degrees, \
             wrap is +1 or -1"
        )
    };
    let f = mk_base::pyjson::float;
    ensure!(
        radius.is_finite() && tube.is_finite() && 0.0 < tube && tube < radius,
        "a wheel needs 0 < tube < radius (m), got radius={}, tube={}",
        f(radius),
        f(tube)
    );
    ensure!(
        approach.is_finite(),
        "approach must be a finite angle in degrees, got {}",
        repr(params.get("approach").unwrap_or(&Value::Null))
    );
    ensure!(
        wrap.abs() == 1.0,
        "wrap must be +1 or -1, got {}",
        repr(params.get("wrap").unwrap_or(&Value::Null))
    );
    let seeds = match params.get("seeds") {
        None => 8.0,
        Some(v) => match v.is_number().then(|| number(v)) {
            Some(Ok(n)) if n >= 1.0 && n.fract() == 0.0 => n,
            _ => bail!("seeds must be a positive integer, got {}", repr(v)),
        },
    };
    let mut prior = PRIOR;
    if let Some(v) = params.field("prior") {
        let m = v.as_object().ok_or_else(|| anyhow!("prior is a {{joint: degrees}} dict"))?;
        for (k, v) in m {
            let i = DOF
                .iter()
                .position(|d| d == k)
                .ok_or_else(|| anyhow!("unknown joint '{k}' in prior (have {})", DOF.join(", ")))?;
            prior[i] = number(v)?;
        }
    }
    let section = pair(params.get("thumb_section"), "thumb_section", SECTION)?;
    let tangent = pair(params.get("thumb_tangent"), "thumb_tangent", TANGENT)?;
    let arm = params.field("arm").map(arm).transpose()?;
    let nfev = match params.get("nfev").map(floats) {
        None => NFEV,
        Some(Ok(a)) if a.len() == 2 && a.iter().all(|n| *n >= 1.0) => [a[0] as usize, a[1] as usize],
        _ => bail!("nfev is a pair of positive iteration limits (reach, polish)"),
    };
    let known =
        ["approach", "wrap", "seeds", "workers", "prior", "thumb_section", "thumb_tangent", "arm", "nfev"];
    let more = unknown(params, &known);
    ensure!(more.is_empty(), "unknown wheel parameters: {}", more.join(", "));

    let hd = Hand::new(&skin.thinned(SPACING))?;
    let w = Wheel::new(&hd, Args { radius, tube, approach, wrap, prior, section, tangent, arm })?;
    let runs: Vec<_> = (0..seeds as u64).into_par_iter().map(|s| w.grip_seed(s, &nfev)).collect();
    let (cost, x) = best(runs);
    // the few iterations a start is given leave it short of the bottom: the winner walks on
    let l = Limits { lo: &LO, hi: &HI, scale: Scale::Fixed(&SIGMA), max_nfev: SETTLE_NFEV, ftol: 1e-6, xtol: 1e-10 };
    let end = shaken::<28>(&All(&w, TIGHT), Solved { x: x.to_vec(), cost }, &hd, &SIGMA, 0.0005, l);
    let (cost, x): (f64, [f64; N]) = (end.cost, end.x.try_into().unwrap());
    let mut ws = hd.work();
    let p = w.state(&x, &mut ws);
    let report = w.report(&x, &p, &mut ws);
    let (r, o) = w.frame::<f64>(&x[21..]);
    Ok(Answer::new(hd.rotations(x[..21].try_into().unwrap()), r.v(), o.v(), report, cost, seeds as i64, None))
}
