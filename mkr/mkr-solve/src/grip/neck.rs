//! Grip style `neck`: a fretting hand on a guitar-like neck.
//!
//! The hand wraps the neck from below: the thumb pad on the back of the neck, the pressing fingers ARCHED onto the board
//! with their pads on the strings they play (each just behind the wire it plays), the other fingers hovering just above
//! the strings, relaxed. Everything is in the NECK FRAME (`core/fretting.py` makes the prop): origin on the board's
//! centre line under the position fret's wire, x toward the nut, z out of the board (its surface is z = 0), y = z cross x
//! (toward the low E side). The neck's solid is the part below z = 0, a lower half superellipse whose width and depth vary
//! linearly along x; the skin of the hand stays out of it.
//!
//! prop (metres)
//!     targets   [{finger, point [x, y, z], x [lo, hi], radius, string, fret}]: the fingers with a place on the strings:
//!               the fingertip's contact point (on the pressed string, or just over a string it hovers over), the range
//!               along x it may sit in, and the place's string and fret
//!     section   {x [xa, xb], width [wa, wb], depth [da, db], p}
//!     slots     (optional) x of the four fingers' frets at the position (index .. little, null past the neck): a free
//!               finger hovers over its own, and the thumb's place reaches to the index and middle fingers'
//!     position  (optional) the position fret (a reference at another position is a shift)
//!
//! Unknowns: the 21 joint angles and the frame's translation (mm) and rotation vector (rad) from a start: a design start
//! whose axes follow the hand's anatomy, or a reference. Each target finger's fingertip has its lowest skin on its
//! string's height and the centre of that skin ON the string, inside the range behind the wire, touching with the pad,
//! the distal phalanx steep onto the board; the thumb pad on the neck's back behind the position's index and middle
//! fingers; no skin inside the neck, the middle and proximal phalanges above the strings, the hovering fingers' pads over
//! the board and their own fret; no finger inside another; joint priors of a relaxed arched hand. The knuckles stay at
//! most KNUCKLE_Z out of the board: contacts alone are also met by a hand that stands in front of it, its fingers curling
//! back onto the strings, which reads from the front as a claw over the fretboard. Given the arm the wrist stays within
//! its reach and its bend within ARM_FREE degrees (a fretting wrist is flexed: the free bend is wide).
//!
//! A REFERENCE (`ref`: the solved shape the hand comes from) makes consecutive shapes one movement: the solve also starts
//! from it, and it becomes the prior: the joints of the fingers that keep their place and of the thumb within REF_TIGHT of
//! their sigmas of the reference's, the other fingers' with the full sigmas, the palm centre within REF_MM and the hand's
//! turn within REF_RAD of the reference's relative to the board (SHIFT_* after a shift, where the arm turns the hand). So
//! between two notes only the fingers that play them move.
//!
//! Each start first lets the pads reach their targets with the neck seen softly (a reach that ignored it left the hand
//! inside the neck, and the full problem then pushed it out to the front of the board), then solves everything and
//! polishes it (a reference start skips the reach). The best start misses the fewest GATES, then costs least; while even
//! that one misses a gate, twice as many design starts are run again, RETRY times at most.

use anyhow::{Result, anyhow, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{float, sorted};
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{M3, Num, V3};
use super::hand::{BONES, DOF, FOUR, Hand, Posed, THUMB, Work, bone, turned};
use super::lsq::{Limits, Problem, Scale, Sink, Solved, shaken, trf};
use super::shared::{Arm, CLASH_PAIRS, Clash, angles, least, mm, quat_of, rows, soft_touch, wrist};
use super::spec::{Fields, count, floats, limits, number, repr, unknown, vec3};
use super::{Answer, jolt, pinch, turned_start};

const N: usize = 27;
// a pressing finger (arched: PIP bent past a right angle, DIP almost straight), one hovering over the strings (relaxed,
// curled toward them), the thumb (palmar abduction, radial abduction, roll, mcp, ip)
const PRESS: [f64; 4] = [42., 72., 26., 0.];
const HOVER: [f64; 4] = [38., 62., 24., 0.];
const PRIOR_THUMB: [f64; 5] = [30., 8., -10., 14., 8.];
const SCALE: [f64; N] = [
    14., 16., 12., 6., 14., 16., 12., 6., 14., 16., 12., 6., 14., 16., 12., 6., 14., 12., 25., 12., 12., 8., 8., 8.,
    0.15, 0.15, 0.15,
];
const LO_FINGER: [f64; 4] = [0., 5., -5., -12.];
const HI_FINGER: [f64; 4] = [92., 105., 75., 12.];
const PLACE_MM: f64 = 70.0; // the frame's translation (mm) and rotation (rad) bounds around the start
const PLACE_RAD: f64 = 1.3;
const START_ROLL: f64 = 75.0; // deg the design start's hand is turned about the neck: under it, pointing out
const PRIOR_W: f64 = 0.75;
const TOL_Y: f64 = 0.001; // a fingertip's contact may be this far (m) across from its string ...
const TOL_X: f64 = 0.0015; // ... and this far along the neck from its target ...
const TOL_CROWD: f64 = 0.005; // ... or this far beside a finger on the same fret of the next string (they stagger)
const PAD_SCALE: f64 = 0.0005; // m past those per residual unit
const PAD_TOUCH: f64 = 0.0008; // m: the pad's lowest skin at most this above the fingertip's (the pad touches)
const STEEP: f64 = 38.0; // deg: the distal phalanx within this of straight into the board ...
const STEEP_SCALE: f64 = 0.06; // ... then per residual unit of the cosine
const THUMB_FACE: f64 = 40.0;
const THUMB_X: (f64, f64) = (-0.012, 0.014); // the thumb pad's place along x about the index and middle slots' midpoint
const THUMB_Y: f64 = 0.010; // ... and across (about the board's centre line)
const CLEAR_PRESS: f64 = 0.004; // m above the strings: proximal and middle phalanges of pressing fingers ...
const CLEAR_HOVER: f64 = 0.007; // ... hovering fingers
const HOVER_MAX: f64 = 0.012; // m: a hovering finger's pad at most this far above the board ...
const HOVER_IN: f64 = 0.006; // ... and this far inside its edges (it hovers over the strings)
const HOVER_STEEP: f64 = 55.0; // ... its distal phalanx within this of straight into the board (deg)
const HOME_TOL: f64 = 0.006; // m: ... and over its own fret within this, then per residual unit
const HOME_SCALE: f64 = 0.006;
const KNUCKLE_Z: f64 = 0.012; // m: the knuckles at most this far out of the board
const KNUCKLE_SCALE: f64 = 0.003;
const ARM_FREE: f64 = 35.0; // deg: the wrist's free bend against the forearm, then per residual unit
const ARM_SIGMA: f64 = 8.0;
const REACH_PEN: f64 = 0.003; // m of skin inside the neck per residual unit while the pads reach
const REF_MM: [f64; 3] = [0.006, 0.004, 0.004]; // the palm centre from the reference's (m along, across, out of the board)
const REF_RAD: f64 = 0.07;
const SHIFT_MM: f64 = 0.012;
const SHIFT_RAD: f64 = 0.20;
const REF_TIGHT: f64 = 0.4;
// the gates: across is past the string's radius
const GATE_GAP: f64 = 3.0;
const GATE_ACROSS: f64 = 1.5;
const GATE_ALONG: f64 = 1.0;
const GATE_IN: f64 = 1.0; // penetration_mm and finger_clash_mm
const RETRY: u64 = 3; // rounds of twice the starts again, while the best one misses a gate
const NFEV: [usize; 3] = [350, 500, 250]; // reach, grip, polish
const SPREAD: f64 = 0.0012; // m: the skin within about this of the lowest is where a finger touches

/// (string, fret), each as far as it is named.
type Place = (Option<i64>, Option<i64>);

struct Target {
    point: DVec3,
    x: (f64, f64),
    radius: f64,
    place: Place,
    tol_x: f64,
}

type Start = (DMat3, DVec3);

struct Reference {
    start: Start,
    deg: [f64; 21],
    palm: DVec3,
    mm: [f64; 3],
    rad: f64,
}

struct Neck<'a> {
    hd: &'a Hand,
    /// By finger, index to little: what it presses, or None: it hovers.
    targets: [Option<Target>; 4],
    x: (f64, f64),
    width: (f64, f64),
    depth: (f64, f64),
    p: f64,
    pad: [Vec<u32>; 4],
    tip: [Vec<u32>; 4],
    pad_t: Vec<u32>,
    own: usize,
    low_press: Vec<u32>,
    hover_all: Vec<u32>,
    clash: Clash,
    lo: [f64; N],
    hi: [f64; N],
    design: [f64; 21],
    prior: [f64; 21],
    sigma: [f64; 21],
    home: [Option<f64>; 4],
    thumb: (f64, f64),
    arm: Option<Arm>,
    reference: Option<Reference>,
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Reach,
    Grip,
    Polish,
}

struct At<'a, 'b> {
    neck: &'a Neck<'b>,
    start: Start,
    stage: Stage,
}

struct Run {
    /// None: the reference's start.
    seed: Option<u64>,
    cost: f64,
    z: Vec<f64>,
    start: Start,
    missed: Vec<String>,
}

fn place(string: Option<&Value>, fret: Option<&Value>) -> Result<Place> {
    let int = |v: Option<&Value>| v.filter(|v| !v.is_null()).map(count).transpose();
    Ok((int(string)?, int(fret)?))
}

fn key<'a>(m: &'a Map<String, Value>, k: &str) -> Result<&'a Value> {
    m.get(k).ok_or_else(|| super::spec::Refusal("KeyError", format!("'{k}'")).into())
}

fn two(v: &Value) -> Result<(f64, f64)> {
    let a = floats(v)?;
    ensure!(a.len() == 2, "expected two numbers, got {}", repr(v));
    Ok((a[0], a[1]))
}

impl<'a> Neck<'a> {
    fn new(hd: &'a Hand, prop: &Map<String, Value>, params: &Map<String, Value>) -> Result<Self> {
        let list = prop["targets"].as_array().ok_or_else(|| anyhow!("neck targets are a list"))?;
        let mut targets: [Option<Target>; 4] = Default::default();
        for t in list {
            let t = t.as_object().ok_or_else(|| anyhow!("a neck target is a table"))?;
            let f = key(t, "finger")?;
            let i = FOUR.iter().position(|n| Some(*n) == f.as_str()).ok_or_else(|| {
                anyhow!("neck target finger {} must be one of ('index', 'middle', 'ring', 'little')", repr(f))
            })?;
            targets[i] = Some(Target {
                point: vec3(key(t, "point")?)?,
                x: two(key(t, "x")?)?,
                radius: t.get("radius").map_or(Ok(0.0006), number)?,
                place: place(t.get("string"), t.get("fret"))?,
                tol_x: TOL_X,
            });
        }
        // two fingers on one fret of neighbouring strings sit side by side: they stagger along it
        let places: [Option<Place>; 4] = std::array::from_fn(|i| targets[i].as_ref().map(|t| t.place));
        for (i, t) in targets.iter_mut().enumerate() {
            if let Some(Target { place: (Some(s), k), tol_x, .. }) = t {
                let beside = |p: &Option<Place>| matches!(p, Some((Some(u), l)) if l == k && (u - *s).abs() == 1);
                if places.iter().enumerate().any(|(j, p)| j != i && beside(p)) {
                    *tol_x = TOL_CROWD;
                }
            }
        }
        let sec = prop["section"].as_object().ok_or_else(|| anyhow!("a neck section is a table"))?;
        let (x, width, depth) = (two(key(sec, "x")?)?, two(key(sec, "width")?)?, two(key(sec, "depth")?)?);
        let p = sec.get("p").map_or(Ok(2.6), number)?;
        let mut pad: [Vec<u32>; 4] = Default::default();
        for f in 0..4 {
            pad[f] = hd.surface(bone(f + 1, 2), hd.ventral, 0.0, 1.0)?;
        }
        let pad_t = hd.surface(bone(THUMB, 2), hd.pad_t, 0.0, 1.0)?;
        ensure!(
            pad.iter().chain([&pad_t]).all(|p| p.len() >= 3),
            "the hand model has too little palmar skin on a finger or thumb pad for a neck grip"
        );
        let over = |press: bool, joints: usize| {
            hd.pick(|i| {
                (0..4).any(|f| {
                    targets[f].is_some() == press && (bone(f + 1, 0)..bone(f + 1, joints)).contains(&hd.dom[i])
                })
            })
        };
        let (low_press, hover_all) = (over(true, 2), over(false, 3));
        let of = |finger: &[f64; 4], thumb: &[f64], mm: f64, rad: f64| -> [f64; N] {
            std::array::from_fn(|i| match i {
                0..16 => finger[i % 4],
                16..21 => thumb[i - 16],
                21..24 => mm,
                _ => rad,
            })
        };
        let lo = of(&LO_FINGER, &pinch::LO[8..13], -PLACE_MM, -PLACE_RAD);
        let hi = of(&HI_FINGER, &pinch::HI[8..13], PLACE_MM, PLACE_RAD);
        let design: [f64; 21] = std::array::from_fn(|i| {
            if i >= 16 {
                PRIOR_THUMB[i - 16]
            } else if targets[i / 4].is_some() {
                PRESS[i % 4]
            } else {
                HOVER[i % 4]
            }
        });
        let mut slots = [None; 4];
        if let Some(v) = prop.field("slots") {
            let a = v.as_array().filter(|a| a.len() == 4).ok_or_else(|| {
                anyhow!("neck slots are the x of the four fingers' frets (index .. little), got {}", repr(v))
            })?;
            for (s, v) in slots.iter_mut().zip(a) {
                *s = if v.is_null() { None } else { Some(number(v)?) };
            }
        }
        let home = std::array::from_fn(|f| slots[f].filter(|_| targets[f].is_none()));
        let xh = match slots[0] {
            None => {
                // the thumb behind the target fingers ...
                let xs: Vec<f64> = targets.iter().flatten().map(|t| t.point.x).collect();
                xs.iter().sum::<f64>() / xs.len() as f64
            }
            // ... or behind the position's index and middle: the same place for every shape there
            Some(a) => 0.5 * (a + slots[1].unwrap_or(a)),
        };
        let mut n = Neck {
            hd,
            targets,
            x,
            width,
            depth,
            p,
            pad,
            tip: std::array::from_fn(|f| hd.of(&[bone(f + 1, 2)])),
            pad_t,
            own: hd.dom.partition_point(|&d| d < BONES),
            low_press,
            hover_all,
            clash: Clash::new(hd, &CLASH_PAIRS),
            lo,
            hi,
            design,
            prior: design,
            sigma: SCALE[..21].try_into().unwrap(),
            home,
            thumb: (xh + THUMB_X.0, xh + THUMB_X.1),
            arm: params.field("arm").map(|a| Arm::new(a, ARM_FREE, ARM_SIGMA)).transpose()?,
            reference: None,
        };
        if let Some(r) = params.field("ref") {
            n.refer(r, prop.field("position").map(count).transpose()?).map_err(|e| {
                anyhow!("neck ref is {{angles, target_in_wrist, targets, position}} of a solved neck grip ({e})")
            })?;
        }
        Ok(n)
    }

    /// Takes the reference shape: its frame and joints in this hand, and the priors about it.
    fn refer(&mut self, v: &Value, position: Option<i64>) -> Result<()> {
        let hd = self.hd;
        let m = v.as_object().ok_or_else(|| anyhow!("not a table"))?;
        let t = floats(key(m, "target_in_wrist")?)?;
        ensure!(t.len() == 16, "target_in_wrist is 4x4");
        let ang = key(m, "angles")?;
        let deg = match ang.as_object() {
            Some(a) => DOF.iter().map(|k| number(key(a, k)?)).collect::<Result<Vec<_>>>()?,
            None => floats(ang)?,
        };
        ensure!(deg.len() == 21, "angles are the 21 joints'");
        let bw = hd.rest_rot[0];
        let r = bw * rows(&[t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]]);
        let p = hd.h[0] + bw * DVec3::new(t[3], t[7], t[11]);
        let deg: [f64; 21] = std::array::from_fn(|i| deg[i].clamp(self.lo[i] + 1e-6, self.hi[i] - 1e-6));
        let same = position.is_some() && position == m.field("position").map(count).transpose()?;
        let theirs = m.field("targets").and_then(|t| t.as_object());
        for f in 0..4 {
            let their = match theirs.and_then(|t| t.get(FOUR[f])) {
                None => None,
                Some(v) => Some(place(v.get(0), v.get(1))?),
            };
            if self.targets[f].as_ref().map(|t| t.place) == their {
                // free in both, or on the same string and fret
                self.sigma[4 * f..4 * f + 4].iter_mut().for_each(|s| *s *= REF_TIGHT);
            }
        }
        self.sigma[16..].iter_mut().for_each(|s| *s *= REF_TIGHT);
        self.prior = deg;
        self.reference = Some(Reference {
            start: (r, p),
            deg,
            palm: r.transpose() * (hd.palm_c - p),
            mm: if same { REF_MM } else { [SHIFT_MM; 3] },
            rad: if same { REF_RAD } else { SHIFT_RAD },
        });
        Ok(())
    }

    /// The hand's anatomy against the neck: the thumb side toward the nut, the fingers across, then the hand turned about
    /// the neck by [`START_ROLL`] so that it comes from behind and below the board pointing out of it; the origin places
    /// the pressing fingers' pads on their targets on average.
    fn start_frame(&self, deg: &[f64; 21]) -> Start {
        let hd = self.hd;
        let y = -hd.chir * hd.along; // fingers across the neck, the palm toward its back
        let z = -hd.ventral;
        let r = DMat3::from_cols(y.cross(z), y, z) * turned(DVec3::X, hd.chir * START_ROLL);
        let p = hd.pose::<f64>(deg, None);
        let (mut off, mut n) = (DVec3::ZERO, 0.0);
        for (t, pad) in self.targets.iter().zip(&self.pad) {
            if let Some(t) = t {
                let c = pad.iter().map(|&i| hd.vert(&p, i as usize).v()).sum::<DVec3>() / pad.len() as f64;
                off += r * t.point - c;
                n += 1.0;
            }
        }
        (r, -off / n)
    }

    // ---- the neck's solid
    #[inline(always)]
    fn section<S: Num>(&self, x: S) -> (S, S) {
        let t = ((x - self.x.0) * (1.0 / (self.x.1 - self.x.0))).clip(0.0, 1.0);
        (
            t * (self.width.1 - self.width.0) + self.width.0,
            t * (self.depth.1 - self.depth.0) + self.depth.0,
        )
    }

    /// The signed distance to the neck and the board above it: over the board the distance to its top face, inside the
    /// section the nearer of the top face and the (ray-scaled) distance to the back, outside it the ray-scaled distance
    /// along the line from the section's centre.
    fn sdf<S: Num>(&self, l: &V3<S>) -> S {
        let (w, d) = self.section(l.x);
        let (y, z) = (l.y, l.z);
        if z.v() > 0.0 {
            let a = y.abs() - w * 0.5;
            return if a.v() <= 0.0 { z } else { (a.sq() + z.sq()).sqrt() };
        }
        let pow = |v: S, p: f64| {
            let x = v.v().max(1e-12);
            let r = x.powf(p);
            v.chain(r, p * r / x)
        };
        let s = pow(
            pow(y.abs() * 2.0 * w.recip(), self.p) + pow(z.abs() * d.recip(), self.p),
            1.0 / self.p,
        );
        let ray = (-s + 1.0) * (y.sq() + z.sq()).at_least(1e-24).sqrt() * s.at_least(1e-9).recip();
        if s.v() < 1.0 && z.v().abs() < ray.v() { -(z.abs()) } else { -ray }
    }

    /// Whether a point's distance to the neck may be under 0.2 mm: a cheap look before the powers.
    #[inline(always)]
    fn near(&self, l: DVec3) -> bool {
        let (w, d) = self.section::<f64>(l.x);
        if l.z > 0.0 {
            return l.z < 0.0002 && l.y.abs() - 0.5 * w < 0.0002;
        }
        let m = (2.0 * l.y.abs() / w).max(-l.z / d);
        m <= 1.0 || (1.0 - 1.0 / m) * (l.y * l.y + l.z * l.z).sqrt() < 0.0002
    }

    fn state<S: Num>(&self, x: &[S], start: &Start, ws: &mut Work) -> (Posed<S>, M3<S>, V3<S>) {
        let (r, p) = turned_start(start, &x[21..27]);
        let posed = self.hd.pose(x[..21].try_into().unwrap(), Some((&r, &p)));
        self.hd.skin(&posed, ws);
        (posed, r, p)
    }

    /// A pad on a string: (the smooth height of its lowest skin, where it touches).
    fn low<S: Num>(&self, idx: &[u32], p: &Posed<S>, tau: f64, ws: &mut Work) -> (S, V3<S>) {
        for (s, &i) in ws.set.iter_mut().zip(idx) {
            *s = ws.z[i as usize];
        }
        soft_touch(&ws.set[..idx.len()], tau, SPREAD, |k| {
            let q = self.hd.vert(p, idx[k] as usize);
            (q.z, q)
        })
    }

    /// The thumb's pad on the neck's back.
    fn behind<S: Num>(&self, p: &Posed<S>, tau: f64, ws: &mut Work) -> (S, V3<S>) {
        let idx = &self.pad_t;
        for (k, &i) in idx.iter().enumerate() {
            ws.set[k] = self.sdf(&V3::<f64>::c(ws.p(i as usize)));
        }
        soft_touch(&ws.set[..idx.len()], tau, SPREAD, |k| {
            let q = self.hd.vert(p, idx[k] as usize);
            (self.sdf(&q), q)
        })
    }

    /// The z of finger `f`'s distal phalanx's direction.
    fn steep<S: Num>(&self, f: usize, p: &Posed<S>) -> S {
        let b = bone(f + 1, 2);
        p.m[b].mulc(self.hd.bone_dir[b]).z
    }

    fn thumb_z<S: Num>(&self, p: &Posed<S>) -> S {
        p.m[bone(THUMB, 2)].mulc(self.hd.pad_t).z
    }

    /// The palm centre in the neck's frame.
    fn palm<S: Num>(&self, p: &Posed<S>) -> V3<S> {
        p.m[0].mulc(self.hd.palm_c - self.hd.h[0]) + p.t[0]
    }

    /// About the hand's turn from the reference's (a rotation vector for small turns).
    fn turn<S: Num>(&self, r: &Reference, axes: &M3<S>) -> [S; 3] {
        let q = quat_of(&M3::c(&r.start.0.transpose()).mul(axes));
        let k = if q[0].v() >= 0.0 { 2.0 } else { -2.0 };
        [q[1] * k, q[2] * k, q[3] * k]
    }

    // ---- solving
    fn seed(&self, seed: Option<u64>, nfev: &[usize; 3]) -> Run {
        let mut ws = self.hd.work();
        let all = [(Stage::Reach, nfev[0], 1e-6), (Stage::Grip, nfev[1], 1e-6), (Stage::Polish, nfev[2], 1e-5)];
        let (deg, start, stages) = match (seed, &self.reference) {
            (Some(k), _) => {
                let mut rng = Rng::new(k);
                let deg: [f64; 21] = std::array::from_fn(|i| {
                    let v = self.design[i] + if k > 0 { rng.normal(0.0, 0.5) * SCALE[i] } else { 0.0 };
                    v.clamp(self.lo[i] + 1e-6, self.hi[i] - 1e-6)
                });
                let mut start = self.start_frame(&deg);
                if k > 0 {
                    jolt(&mut start, &mut rng, 0.25, 0.005);
                }
                (deg, start, &all[..])
            }
            (None, Some(r)) => (r.deg, r.start, &all[1..]),
            (None, None) => unreachable!("a reference start without a reference"),
        };
        let mut z = deg.to_vec();
        z.resize(N, 0.0);
        let mut cost = f64::INFINITY;
        for &(stage, max_nfev, ftol) in stages {
            let l = Limits { lo: &self.lo, hi: &self.hi, scale: Scale::Fixed(&SCALE), max_nfev, ftol, xtol: 1e-12 };
            let r = trf::<28>(&At { neck: self, start, stage }, &z, &mut ws, l);
            (z, cost) = (r.x, r.cost);
        }
        let missed = self.misses(&self.report(&z, &start, &mut ws));
        Run { seed, cost, z, start, missed }
    }

    /// The gates a solution's report misses (and a wrist bent past [`ARM_FREE`]), as short texts.
    fn misses(&self, rep: &Map<String, Value>) -> Vec<String> {
        let mut out = Vec::new();
        let num = |v: &Value| v.as_f64().unwrap_or(0.0);
        for (f, t) in self.targets.iter().enumerate() {
            let Some(t) = t else { continue };
            let c = &rep["contacts"][FOUR[f]];
            for (k, most) in
                [("gap_mm", GATE_GAP), ("across_mm", GATE_ACROSS + t.radius * 1e3), ("along_mm", GATE_ALONG)]
            {
                if num(&c[k]).abs() > most {
                    out.push(format!("{} {k} {}", FOUR[f], float(num(&c[k]))));
                }
            }
        }
        let gap = num(&rep["contacts"]["thumb"]["gap_mm"]);
        if gap > GATE_GAP {
            out.push(format!("thumb gap_mm {}", float(gap)));
        }
        for k in ["penetration_mm", "finger_clash_mm"] {
            if num(&rep[k]) > GATE_IN {
                out.push(format!("{k} {}", float(num(&rep[k]))));
            }
        }
        if let Some(b) = rep.get("wrist_bend_deg").map(num).filter(|b| *b > ARM_FREE) {
            out.push(format!("wrist_bend_deg {}", float(b)));
        }
        out
    }

    fn report(&self, x: &[f64], start: &Start, ws: &mut Work) -> Map<String, Value> {
        let hd = self.hd;
        let (p, r, _) = self.state::<f64>(x, start, ws);
        let lowest = |idx: &[u32], ws: &Work| idx.iter().map(|&i| ws.z[i as usize]).fold(f64::INFINITY, f64::min);
        let distal = |f: usize| py_round((-self.steep(f, &p)).acos_deg(), 1);
        let (mut con, mut hovering) = (Map::new(), Map::new());
        for f in 0..4 {
            match &self.targets[f] {
                Some(t) => {
                    let c = self.low(&self.tip[f], &p, 0.0001, ws).1;
                    let (tip, pad) = (lowest(&self.tip[f], ws), lowest(&self.pad[f], ws));
                    con.insert(
                        FOUR[f].into(),
                        json!({"gap_mm": mm(tip - t.point.z, 2), "across_mm": mm(c.y - t.point.y, 2),
                               "dx_mm": mm(c.x - t.point.x, 2),
                               "along_mm": mm((t.x.0 - c.x).max(c.x - t.x.1).max(0.0), 2),
                               "pad_mm": mm(pad - tip, 2), "distal_deg": distal(f)}),
                    );
                }
                None => {
                    let c = self.low(&self.pad[f], &p, 0.0001, ws).1;
                    hovering.insert(
                        FOUR[f].into(),
                        json!({"gap_mm": mm(lowest(&self.pad[f], ws), 1), "x_mm": mm(c.x, 1), "y_mm": mm(c.y, 1),
                               "distal_deg": distal(f)}),
                    );
                }
            }
        }
        let ct = self.behind(&p, 0.0001, ws).1;
        con.insert(
            "thumb".into(),
            json!({"gap_mm": mm(least(&ws.set[..self.pad_t.len()]), 2), "x_mm": mm(ct.x, 1), "y_mm": mm(ct.y, 1),
                   "facing_deg": py_round(self.thumb_z(&p).acos_deg(), 1)}),
        );
        let inside =
            (0..self.own).map(|i| self.sdf(&V3::<f64>::c(ws.p(i)))).fold(f64::INFINITY, f64::min);
        let over = self.hover_all.iter().filter(|&&i| self.over(ws.p(i as usize))).map(|&i| ws.z[i as usize]);
        let over = over.fold(f64::INFINITY, f64::min);
        let (w, dir) = wrist(hd, &p);
        let knuckles = (1..5).map(|f| p.t[bone(f, 0)].z).fold(f64::NEG_INFINITY, f64::max);
        let pressing: Vec<&str> = (0..4).filter(|&f| self.targets[f].is_some()).map(|f| FOUR[f]).collect();
        let mut m = Map::new();
        m.insert("contacts".into(), con.into());
        m.insert("penetration_mm".into(), json!(mm((-inside).max(0.0), 3)));
        m.insert("finger_clash_mm".into(), json!(mm(self.clash.deepest(&p, ws), 2)));
        m.insert("hovering_clear_mm".into(), json!(over.is_finite().then(|| mm(over, 1))));
        m.insert("hovering".into(), hovering.into());
        m.insert("knuckles_mm".into(), json!(mm(knuckles, 1)));
        m.insert("wrist_in_N_mm".into(), json!(w.v().to_array().map(|v| mm(v, 1))));
        m.insert("pressing".into(), json!(pressing));
        m.insert("angles_deg".into(), angles(x));
        if let Some(arm) = &self.arm {
            arm.report(w.v(), dir.v(), &mut m);
        }
        if let Some(rf) = &self.reference {
            let d = self.palm(&p).v() - rf.palm; // how far the hand moved from the reference
            let turn = DVec3::from_array(self.turn(rf, &r)).length().to_degrees();
            m.insert(
                "from_ref".into(),
                json!({"palm_mm": d.to_array().map(|v| mm(v, 1)), "turn_deg": py_round(turn, 1)}),
            );
        }
        m
    }

    /// Whether a point is over the board (the strings).
    #[inline(always)]
    fn over(&self, l: DVec3) -> bool {
        l.y.abs() < 0.5 * self.section::<f64>(l.x).0 + 0.006
    }
}

impl Problem for At<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let n = self.neck;
        let hd = n.hd;
        let tau = if self.stage == Stage::Polish { 0.0001 } else { 0.0004 };
        let cos = |deg: f64| deg.to_radians().cos();
        let (p, axes, _) = n.state(x, &self.start, ws);
        for f in 0..4 {
            let Some(t) = &n.targets[f] else { continue };
            let (low, c) = n.low(&n.tip[f], &p, tau, ws); // the fingertip's lowest skin ...
            let pad = n.low(&n.pad[f], &p, tau, ws).0;
            out.push((low - (t.point.z - 0.0004)) * (1.0 / 0.0005));
            out.push(((c.y - t.point.y).abs() - TOL_Y).hinge() * (1.0 / PAD_SCALE)); // ... on the string ...
            out.push(((c.x - t.point.x).abs() - t.tol_x).hinge() * (1.0 / PAD_SCALE)); // ... where it is pressed ...
            out.push(((-c.x + t.x.0).hinge() + (c.x - t.x.1).hinge()) * (1.0 / PAD_SCALE)); // ... behind its wire ...
            out.push((pad - low - PAD_TOUCH).hinge() * (1.0 / 0.0005)); // ... with the pad
            out.push((n.steep(f, &p) + cos(STEEP)).hinge() * (1.0 / STEEP_SCALE)); // the phalanx points onto the board
        }
        let (gap, c) = n.behind(&p, tau, ws);
        out.push((gap - 0.0003) * (1.0 / 0.0006));
        out.push((-c.x + n.thumb.0).hinge() * (1.0 / 0.004));
        out.push((c.x - n.thumb.1).hinge() * (1.0 / 0.004));
        out.push((c.y.abs() - THUMB_Y).hinge() * (1.0 / 0.004));
        out.push((-n.thumb_z(&p) + cos(THUMB_FACE)).hinge() * (1.0 / 0.15));
        for i in 0..21 {
            out.push((x[i] - n.prior[i]) * (PRIOR_W / n.sigma[i]));
        }
        for f in 1..5 {
            out.push((p.t[bone(f, 0)].z - KNUCKLE_Z).hinge() * (1.0 / KNUCKLE_SCALE));
        }
        if let Some(r) = &n.reference {
            let d = n.palm(&p).plus(-r.palm);
            out.all(&[d.x * (1.0 / r.mm[0]), d.y * (1.0 / r.mm[1]), d.z * (1.0 / r.mm[2])]);
            out.all(&n.turn(r, &axes).map(|t| t * (1.0 / r.rad)));
        }
        if let Some(arm) = &n.arm {
            let (w, dir) = wrist(hd, &p);
            arm.residuals(&w, &dir, out);
        }
        let scale = 1.0 / if self.stage == Stage::Reach { REACH_PEN } else { 0.0002 };
        for i in 0..n.own {
            if n.near(ws.p(i)) && n.sdf(&V3::<f64>::c(ws.p(i))) < 0.0002 {
                out.push((-n.sdf(&hd.vert(&p, i)) + 0.0002) * scale);
            }
        }
        if self.stage == Stage::Reach {
            return;
        }
        n.clash.residuals(hd, &p, ws, 0.0004, out);
        for (idx, clear, size) in [(&n.low_press, CLEAR_PRESS, 0.002), (&n.hover_all, CLEAR_HOVER, 0.003)] {
            for &i in idx {
                let i = i as usize;
                if ws.z[i] < clear && n.over(ws.p(i)) {
                    out.push((-hd.vert(&p, i).z + clear) * (1.0 / size));
                }
            }
        }
        for f in 0..4 {
            if n.targets[f].is_some() {
                continue;
            }
            let (low, c) = n.low(&n.pad[f], &p, tau, ws); // hovering just over the strings
            let half = n.section(c.x).0 * 0.5 - HOVER_IN;
            out.push((low - HOVER_MAX).hinge() * (1.0 / 0.003));
            out.push((c.y.abs() - half).hinge() * (1.0 / 0.003));
            out.push((n.steep(f, &p) + cos(HOVER_STEEP)).hinge() * (1.0 / 0.12)); // curled toward them
            if let Some(h) = n.home[f] {
                out.push(((c.x - h).abs() - HOME_TOL).hinge() * (1.0 / HOME_SCALE)); // over its fret
            }
        }
    }
}

/// The fretting hand. seeds: design starts (6; a reference adds its own); nfev (reach, grip, polish), arm, ref ({angles:
/// {joint: deg} (its report's angles_deg), target_in_wrist, targets: {finger: [string, fret]}, position}).
///
/// The report's contacts per pressing finger: gap_mm (the fingertip's lowest skin against the pressed string's height; 0
/// touching, + above), across_mm (the centre of that skin from the string), dx_mm (from the target along the neck, +
/// toward the nut), along_mm (outside its range behind the wire), pad_mm (the pad's lowest skin above the fingertip's),
/// distal_deg (the distal phalanx from straight into the board); hovering per free finger; knuckles_mm (the highest
/// knuckle out of the board); start (the winning start: "ref" or a seed), starts (how many ran), misses (the gates the
/// winner misses); from_ref (how far the hand moved from the reference).
pub fn solve(hd: &Hand, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let bad = unknown(params, &["nfev", "arm", "ref", "seeds", "workers"]);
    ensure!(bad.is_empty(), "unknown neck tuning {} (have nfev, arm, ref)", sorted(bad));
    let seeds = params.get("seeds").map_or(Ok(6), count)?;
    ensure!(seeds >= 1, "neck needs at least one seed");
    let full = |v: Option<&Value>| match v {
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
        _ => false,
    };
    let prop = prop.as_object().filter(|m| full(m.get("targets")) && full(m.get("section"))).ok_or_else(|| {
        anyhow!("a neck prop is a dict with `targets` (pressing fingers) and `section` (the neck's solid)")
    })?;
    let nfev = limits(params.get("nfev"), NFEV)?;
    let neck = Neck::new(hd, prop, params)?;
    let n = seeds as u64;
    let mut starts: Vec<Option<u64>> = (0..n).map(Some).collect();
    if neck.reference.is_some() {
        starts.insert(0, None);
    }
    let run = |starts: Vec<Option<u64>>| -> Vec<Run> {
        starts.into_par_iter().map(|s| neck.seed(s, &nfev)).collect()
    };
    let win = |runs: &[Run]| {
        let rank = |r: &Run| (r.missed.len(), r.cost);
        (1..runs.len()).fold(0, |a, b| if rank(&runs[b]) < rank(&runs[a]) { b } else { a })
    };
    let mut runs = run(starts);
    let mut passed = !runs[win(&runs)].missed.is_empty(); // a hand hard to place gets a round more once it is placed
    for k in 0..RETRY {
        let missed = !runs[win(&runs)].missed.is_empty();
        if !missed && !std::mem::take(&mut passed) {
            break;
        }
        let from = n * (1 + 2 * k);
        runs.extend(run((from..from + 2 * n).map(Some).collect()));
    }
    let count = runs.len();
    let mut r = runs.swap_remove(win(&runs));
    let l = Limits {
        lo: &neck.lo,
        hi: &neck.hi,
        scale: Scale::Fixed(&SCALE),
        max_nfev: nfev[2],
        ftol: 1e-5,
        xtol: 1e-12,
    };
    let at = At { neck: &neck, start: r.start, stage: Stage::Polish };
    let end = shaken::<28>(&at, Solved { x: r.z.clone(), cost: r.cost }, hd, &SCALE, 0.004, l);
    let missed = neck.misses(&neck.report(&end.x, &r.start, &mut hd.work()));
    if missed.len() <= r.missed.len() {
        r = Run { z: end.x, cost: end.cost, missed, ..r };
    }
    let mut ws = hd.work();
    let mut report = neck.report(&r.z, &r.start, &mut ws);
    report.insert("start".into(), r.seed.map_or(json!("ref"), |k| json!(k)));
    report.insert("starts".into(), json!(count));
    report.insert("misses".into(), json!(r.missed));
    let (axes, p) = turned_start::<f64>(&r.start, &r.z[21..27]);
    let deg = r.z[..21].try_into().unwrap();
    Ok(Answer::new(hd.rotations(deg), axes.v(), p.v(), report, r.cost, seeds, Some(&r.z)))
}
