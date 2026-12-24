//! Grip style `pluck`: a bass player's plucking hand (fingerstyle).
//!
//! One STATION of the hand: the string it plays and where its thumb rests (`anchor`): on the pickup cover's top when the
//! lowest string rings, on the lowest string when a higher one does. The hand hangs over the strings with its palm toward
//! the face, the index and middle fingers curled down onto the played string with their pads turned toward the lower
//! strings (the way a rest stroke pulls the string), the thumb pad on its anchor, its distal phalanx pointing toward the
//! nut, the ring and little fingers curled clear of the strings. Everything is in the STATION FRAME (`core/strum.py`
//! builds the prop): origin on the played string's axis in the middle of the plucking zone, x across the strings from the
//! lowest to the highest, y along them toward the nut, z out of the face.
//!
//! prop (metres)
//!     strings   [{a, b, radius}]: every string's axis (two points) and radius, the lowest first
//!     string    the played string's index in `strings`
//!     zone      [y0, y1]: where along the strings the pads touch them (and the thumb rests on the lowest string)
//!     anchor    {type: "plane", center, normal, size: [x, y]}: a patch the thumb pad rests on, or {type: "string",
//!               string}
//!     face      {point, normal}: the surface under the strings; blocks [{center, axes (3x3 columns), size}]: parts
//!               standing on it (the pickup covers). No skin goes into either.
//!
//! A rest stroke is one swing of a finger from HOVER (its fingertip HOVER_U toward the higher strings from the played
//! string and HOVER_GAP over it, ready) through the CROSS (the fingertip on top of the string, straight over its axis:
//! where the string is let go) to REST (the pad against the next lower string's side toward the played one, or toward the
//! thumb when the lowest string rings). The fingertip's place across the string is that of its skin nearest the string:
//! what the `strum` check measures, so the report's `travel` times the stroke exactly.
//!
//! Unknowns: the thumb's five joints, the ring and little fingers' curls, the index and middle fingers' joints at the
//! crossing, and the frame's translation (mm) and rotation vector (rad) from a design start. Then, with the hand held,
//! each finger's hover and rest are solved on its own three joints. The answer's bones are the station's hand with both
//! fingers hovering; `poses` the plucking fingers' joints per pose.

use anyhow::{Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::{linspace, py_round};
use mk_base::pyjson::sorted;
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{M3, Num, V3};
use super::hand::{BONES, FOUR, Hand, INDEX, LITTLE, MIDDLE, Posed, RING, Skin, THUMB, Work, bone, quat_to_mat, unit};
use super::lsq::{Limits, Problem, Scale, Sink, Solved, shaken, trf};
use super::pinch::{self, box_sdf};
use super::shared::{Arm, CLASH_PAIRS, Clash, angles, mm, rows, soft_least, soft_touch, wrist};
use super::spec::{Fields, count, floats, limits, number, unknown, vec3};
use super::{Answer, best, jolt, turned_start};

const N: usize = 21;
const PLUCKERS: [usize; 2] = [INDEX, MIDDLE];
const POSES: [&str; 3] = ["hover", "cross", "rest"];
// the thumb (palmar abduction, radial abduction, roll, mcp, ip), the ring and little curls (1 = CURL), a plucking finger
// at the crossing (curled down onto the string: mcp, pip, dip, spread), twice
const PRIOR: [f64; 15] = [25., 35., -20., 10., 5., 0.9, 0.9, 38., 45., 18., 0., 38., 45., 18., 0.];
const SCALE: [f64; N] = [
    15., 15., 30., 12., 12., 0.3, 0.3, 18., 20., 14., 6., 18., 20., 14., 6., 8., 8., 8., 0.15, 0.15, 0.15,
];
const LO_PLUCK: [f64; 4] = [-10., 0., -5., -12.];
const HI_PLUCK: [f64; 4] = [90., 100., 70., 12.];
const LO_CURL: f64 = 0.4;
const HI_CURL: f64 = 1.5;
/// Ring, little at curl 1: mcp, pip, dip.
const CURL: [[f64; 3]; 2] = [[55., 72., 38.], [65., 82., 42.]];
const PRIOR_W: f64 = 0.6;
const PLACE_MM: f64 = 80.0; // the frame's translation (mm) and rotation (rad) bounds around the start
const PLACE_RAD: f64 = 1.4;
const PAD_FACE: f64 = 0.3; // a plucking pad faces the lower strings: its normal at least this much against x
const PAD_WELL: f64 = 0.8; // ... and looks right from here on: what chooses among starts that cost alike
const HOVER_U: (f64, f64) = (0.006, 0.010); // m: a hovering fingertip's place across from the played string ...
const HOVER_GAP: (f64, f64) = (0.003, 0.006); // m: ... and its height over the string's surface
const CLEAR: f64 = 0.0015; // m: the plucking fingers' proximal and middle phalanges off the strings
const RING_CLEAR: f64 = 0.004; // m: the ring and little fingers' skin off the strings and the face
const TOUCH_GAP: f64 = 0.0002; // m: a fingertip touching a string keeps this far off its surface
const SIDE: f64 = 0.6; // a pad against a string's side: its contact at least this share of the way across
const THUMB_ALONG: f64 = 0.6; // the thumb's distal phalanx points toward the nut: at least this much along y
const THUMB_REST: f64 = 0.0008; // m: a pad resting against the thumb stays this far off it
const PASS: f64 = 0.004; // m: a rest stroke's fingertip ends at least this far past the played string's surface
const DIP: f64 = 0.004; // m: no skin of a plucking finger goes deeper than this below the played string's axis
const SHARP: f64 = 0.0002; // m: the fingertip's place is the mean of its skin within about this of the nearest
const SPREAD: f64 = 0.0012;
const ARM_FREE: f64 = 25.0; // deg: the wrist's free bend against the forearm, then per residual unit
const ARM_SIGMA: f64 = 8.0;
const NFEV: [usize; 3] = [60, 150, 80]; // the station's reach, grip, polish
const SETTLE_NFEV: usize = 300; // the winner's look around
const SUB_NFEV: usize = 200; // each finger pose
/// What a finger's pose is started from beside its usual start: mcp, pip, dip (deg).
const SUB_STARTS: [[f64; 3]; 4] = [[0., 0., 0.], [-12., 12., 0.], [12., -12., 0.], [-8., 8., 15.]];
const SPACING: f64 = 0.002; // m: the skin is solved on one vertex per cell this big
const CURVE: usize = 21; // blend weights at which a stroke segment's fingertip place is measured

/// A string in the station's frame: its axis, its radius, and the directions across it (toward the higher strings) and
/// out of the face.
struct StringAt {
    a: DVec3,
    e: DVec3,
    r: f64,
    ux: DVec3,
    uz: DVec3,
}

impl StringAt {
    /// The offset from its axis, square to it.
    #[inline(always)]
    fn offset<S: Num>(&self, p: &V3<S>) -> V3<S> {
        p.plus(-self.a).perpc(self.e)
    }
    #[inline(always)]
    fn gap<S: Num>(&self, p: &V3<S>) -> S {
        self.offset(p).norm() - self.r
    }
}

enum Anchor {
    Plane { center: DVec3, normal: DVec3, half: [f64; 2] },
    On(usize),
}

struct Block {
    center: DVec3,
    axes: DMat3,
    half: DVec3,
}

struct Pluck<'a> {
    hd: &'a Hand,
    strings: &'a [StringAt],
    k: usize,
    zone: (f64, f64),
    anchor: &'a Anchor,
    face: (DVec3, DVec3),
    blocks: &'a [Block],
    arm: Option<&'a Arm>,
    tip: [Vec<u32>; 2],
    pad: [Vec<u32>; 2],
    pad_t: Vec<u32>,
    own: usize,
    /// The skin of the two plucking fingers, and of their first two phalanges.
    finger: [Vec<u32>; 2],
    low: [Vec<u32>; 2],
    curled: Vec<u32>,
    clash: Clash,
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Reach,
    Grip,
    Polish,
}

type Start = (DMat3, DVec3);

const LO: [f64; N] = bounds(&pinch::LO, LO_CURL, &LO_PLUCK, -1.0);
const HI: [f64; N] = bounds(&pinch::HI, HI_CURL, &HI_PLUCK, 1.0);

const fn bounds(thumb: &[f64; 19], curl: f64, pluck: &[f64; 4], sign: f64) -> [f64; N] {
    let mut o = [curl; N];
    let mut i = 0;
    while i < N {
        if i < 5 {
            o[i] = thumb[8 + i];
        } else if i >= 18 {
            o[i] = sign * PLACE_RAD;
        } else if i >= 15 {
            o[i] = sign * PLACE_MM;
        } else if i >= 7 {
            o[i] = pluck[(i - 7) % 4];
        }
        i += 1;
    }
    o
}

fn degrees<S: Num>(x: &[S]) -> [S; 21] {
    let mut d = [S::c(0.0); 21];
    d[..8].copy_from_slice(&x[7..15]);
    for k in 0..2 {
        (0..3).for_each(|j| d[8 + 4 * k + j] = x[5 + k] * CURL[k][j]);
        d[11 + 4 * k] = S::c(-3.0 * (k + 1) as f64);
    }
    d[16..].copy_from_slice(&x[..5]);
    d
}

/// The station's problem as the prop gives it.
struct Site {
    strings: Vec<StringAt>,
    k: usize,
    zone: (f64, f64),
    anchor: Anchor,
    face: (DVec3, DVec3),
    blocks: Vec<Block>,
    arm: Option<Arm>,
}

impl Site {
    fn new(prop: &Map<String, Value>, params: &Map<String, Value>) -> Result<Site> {
        let table = |v: &'_ Value, what: &str| v.as_object().cloned().ok_or_else(|| anyhow!("pluck: {what} is a table"));
        fn get<'m>(m: &'m Map<String, Value>, k: &str) -> Result<&'m Value> {
            m.get(k).ok_or_else(|| super::spec::Refusal("KeyError", format!("'{k}'")).into())
        }
        let list = |v: Option<&Value>| v.and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut strings = Vec::new();
        for s in list(prop.get("strings")) {
            let s = table(&s, "a string")?;
            let (a, b) = (vec3(get(&s, "a")?)?, vec3(get(&s, "b")?)?);
            let e = unit(b - a);
            let ux = unit(DVec3::X - e.x * e);
            let uz = ux.cross(e);
            let r = s.get("radius").map_or(Ok(0.0006), number)?;
            strings.push(StringAt { a, e, r, ux, uz: if uz.z < 0.0 { -uz } else { uz } });
        }
        let k = count(&prop["string"])?;
        ensure!(
            k >= 0 && (k as usize) < strings.len(),
            "pluck: string {k} is not one of the {} strings",
            strings.len()
        );
        let zone = floats(&prop["zone"])?;
        ensure!(zone.len() == 2, "pluck: zone is [y0, y1]");
        let a = table(&prop["anchor"], "the anchor")?;
        let anchor = match a.get("type").and_then(|t| t.as_str()) {
            Some("plane") => {
                let size = floats(get(&a, "size")?)?;
                ensure!(size.len() == 2, "pluck: the anchor's size is [x, y]");
                Anchor::Plane {
                    center: vec3(get(&a, "center")?)?,
                    normal: unit(vec3(get(&a, "normal")?)?),
                    half: [size[0] / 2.0, size[1] / 2.0],
                }
            }
            Some("string") => {
                let k = count(get(&a, "string")?)?;
                ensure!(k >= 0 && (k as usize) < strings.len(), "pluck: the anchor's string {k} is not one of them");
                Anchor::On(k as usize)
            }
            _ => bail!("pluck anchor: {{type: plane, center, normal, size}} or {{type: string, string}}"),
        };
        let face = table(&prop["face"], "the face")?;
        let mut blocks = Vec::new();
        for b in list(prop.get("blocks")) {
            let b = table(&b, "a block")?;
            let axes = match b.get("axes") {
                None => DMat3::IDENTITY,
                Some(v) => {
                    let a = floats(v)?;
                    ensure!(a.len() == 9, "pluck: a block's axes are 3x3");
                    rows(&a)
                }
            };
            blocks.push(Block { center: vec3(get(&b, "center")?)?, axes, half: vec3(get(&b, "size")?)? / 2.0 });
        }
        Ok(Site {
            strings,
            k: k as usize,
            zone: (zone[0].min(zone[1]), zone[0].max(zone[1])),
            anchor,
            face: (vec3(get(&face, "point")?)?, unit(vec3(get(&face, "normal")?)?)),
            blocks,
            arm: params.field("arm").map(|a| Arm::new(a, ARM_FREE, ARM_SIGMA)).transpose()?,
        })
    }

    fn on<'a>(&'a self, hd: &'a Hand) -> Result<Pluck<'a>> {
        let mut pad: [Vec<u32>; 2] = Default::default();
        for (p, f) in pad.iter_mut().zip(PLUCKERS) {
            *p = hd.surface(bone(f, 2), hd.ventral, 0.25, 1.0)?;
        }
        let tip = PLUCKERS.map(|f| hd.of(&[bone(f, 2)]));
        let pad_t = hd.surface(bone(THUMB, 2), hd.pad_t, 0.0, 1.0)?;
        ensure!(
            pad.iter().chain(&tip).chain([&pad_t]).all(|s| s.len() >= 3),
            "the hand model has too little skin on the index, middle or thumb pad for a pluck"
        );
        let skin = |f: usize, n: usize| hd.pick(|i| (bone(f, 0)..bone(f, n)).contains(&hd.dom[i]));
        let mut curled = skin(RING, 3);
        curled.extend(skin(LITTLE, 3));
        Ok(Pluck {
            hd,
            strings: &self.strings,
            k: self.k,
            zone: self.zone,
            anchor: &self.anchor,
            face: self.face,
            blocks: &self.blocks,
            arm: self.arm.as_ref(),
            tip,
            pad,
            pad_t,
            own: hd.dom.partition_point(|&d| d < BONES),
            finger: PLUCKERS.map(|f| skin(f, 3)),
            low: PLUCKERS.map(|f| skin(f, 2)),
            curled,
            clash: Clash::new(hd, &CLASH_PAIRS),
        })
    }
}

/// (values of `g` over the skin `idx`) into `ws.set`.
#[inline(always)]
fn fill(ws: &mut Work, idx: &[u32], g: impl Fn(DVec3) -> f64) {
    for (k, &i) in idx.iter().enumerate() {
        ws.set[k] = g(ws.p(i as usize));
    }
}

impl<'a> Pluck<'a> {
    /// The fingers along +x, the palm toward the face, the plucking pads' mean just over the played string in the middle
    /// of the zone.
    fn start_frame(&self, deg: &[f64; 21]) -> Start {
        let hd = self.hd;
        let (x, z) = (hd.along, -hd.ventral);
        let r = DMat3::from_cols(x, z.cross(x), z);
        let p = hd.pose::<f64>(deg, None);
        let mean = |i: &Vec<u32>| i.iter().map(|&i| hd.vert(&p, i as usize).v()).sum::<DVec3>() / i.len() as f64;
        let m = 0.5 * (mean(&self.pad[0]) + mean(&self.pad[1]));
        let at = DVec3::new(0.0, 0.5 * (self.zone.0 + self.zone.1), self.strings[self.k].r + 0.006);
        (r, m - r * at)
    }

    fn pose<S: Num>(&self, deg: &[S; 21], frame: (&M3<S>, &V3<S>), ws: &mut Work) -> Posed<S> {
        let p = self.hd.pose(deg, Some(frame));
        self.hd.skin(&p, ws);
        p
    }

    /// The distance to the face and the blocks on it, + in front of them.
    fn body<S: Num>(&self, q: &V3<S>) -> S {
        let mut d = q.plus(-self.face.0).dotc(self.face.1);
        for b in self.blocks {
            let s = box_sdf(&M3::<S>::c(&b.axes).tmulv(&q.plus(-b.center)), b.half);
            if s.v() < d.v() {
                d = s;
            }
        }
        d
    }

    /// `limit` less the gap to every string, where that is over 0, over `size`: for the skin `idx`.
    fn off_strings<S: Num>(
        &self,
        idx: impl Iterator<Item = usize>,
        limit: f64,
        size: f64,
        p: &Posed<S>,
        ws: &Work,
        out: &mut impl Sink<S>,
    ) {
        for i in idx {
            let q = ws.p(i);
            for s in self.strings {
                let v = q - s.a;
                let far = v - s.e * v.dot(s.e);
                if far.length_squared() < (limit + s.r).max(0.0).powi(2) {
                    out.push((-s.gap(&self.hd.vert(p, i)) + limit) * (1.0 / size));
                }
            }
        }
    }

    fn off_body<S: Num>(
        &self,
        idx: impl Iterator<Item = usize>,
        limit: f64,
        size: f64,
        p: &Posed<S>,
        ws: &Work,
        out: &mut impl Sink<S>,
    ) {
        for i in idx {
            if self.body(&V3::<f64>::c(ws.p(i))) < limit {
                out.push((-self.body(&self.hd.vert(p, i)) + limit) * (1.0 / size));
            }
        }
    }

    /// No skin of a plucking finger deeper than [`DIP`].
    fn dips<S: Num>(&self, f: usize, p: &Posed<S>, ws: &Work, out: &mut impl Sink<S>) {
        for &i in &self.finger[f] {
            let i = i as usize;
            if ws.z[i] < -DIP {
                out.push((-self.hd.vert(p, i).z - DIP) * (1.0 / 0.001));
            }
        }
    }

    /// The x (across the played string) of finger `f`'s pad normal.
    fn facing<S: Num>(&self, f: usize, p: &Posed<S>) -> S {
        p.m[bone(PLUCKERS[f], 2)].mulc(self.hd.ventral).dotc(self.strings[self.k].ux)
    }

    /// (the smooth gap of the skin `idx` to string `k`, the skin's place nearest it).
    fn touch<S: Num>(&self, idx: &[u32], k: usize, tau: f64, spread: f64, p: &Posed<S>, ws: &mut Work) -> (S, V3<S>) {
        let s = &self.strings[k];
        fill(ws, idx, |q| s.gap(&V3::<f64>::c(q)));
        soft_touch(&ws.set[..idx.len()], tau, spread, |j| {
            let q = self.hd.vert(p, idx[j] as usize);
            (s.gap(&q), q)
        })
    }

    fn in_zone<S: Num>(&self, y: S) -> S {
        ((-y + self.zone.0).hinge() + (y - self.zone.1).hinge()) * (1.0 / 0.003)
    }

    /// The thumb pad on its anchor: its gap, its place on the patch or in the zone, on top of the string, facing it,
    /// pointing toward the nut.
    fn anchored<S: Num>(&self, p: &Posed<S>, tau: f64, ws: &mut Work, out: &mut impl Sink<S>) {
        let hd = self.hd;
        let b = bone(THUMB, 2);
        let pad = p.m[b].mulc(hd.pad_t);
        let along = (-p.m[b].mulc(hd.bone_dir[b]).y + THUMB_ALONG).hinge() * (1.0 / 0.1);
        let half = 45f64.to_radians().cos();
        match self.anchor {
            Anchor::Plane { center, normal, half: size } => {
                fill(ws, &self.pad_t, |q| (q - center).dot(*normal));
                let (low, q) = soft_touch(&ws.set[..self.pad_t.len()], tau, SPREAD, |j| {
                    let q = hd.vert(p, self.pad_t[j] as usize).plus(-*center);
                    (q.dotc(*normal), q)
                });
                out.push((low - 0.0003) * (1.0 / 0.0006));
                out.push((q.x.abs() - size[0]).hinge() * (1.0 / 0.002));
                out.push((q.y.abs() - size[1]).hinge() * (1.0 / 0.002));
                out.push((pad.dotc(*normal) + half).hinge() * (1.0 / 0.15));
            }
            Anchor::On(k) => {
                let s = &self.strings[*k];
                let (low, q) = self.touch(&self.pad_t, *k, tau, SPREAD, p, ws);
                let off = s.offset(&q);
                out.push((low - 0.0003) * (1.0 / 0.0006));
                out.push((off.dotc(s.ux).abs() - off.dotc(s.uz) * 0.5).hinge() * (1.0 / 0.002));
                out.push(self.in_zone(q.y));
                out.push((pad.dotc(s.uz) + half).hinge() * (1.0 / 0.15));
            }
        }
        out.push(along);
    }

    // ---- the station
    fn seed(&self, k: u64, nfev: &[usize; 3]) -> (f64, (Vec<f64>, Start)) {
        let mut ws = self.hd.work();
        let mut rng = Rng::new(k);
        let mut z: Vec<f64> = (0..N)
            .map(|i| if i >= 15 { 0.0 } else { PRIOR[i] + if k > 0 { rng.normal(0.0, 0.5) * SCALE[i] } else { 0.0 } })
            .enumerate()
            .map(|(i, v)| v.clamp(LO[i] + 1e-6, HI[i] - 1e-6))
            .collect();
        let mut start = self.start_frame(&degrees(&z));
        if k > 0 {
            jolt(&mut start, &mut rng, 0.25, 0.006);
        }
        let mut cost = f64::INFINITY;
        for ((stage, max_nfev), ftol) in
            [Stage::Reach, Stage::Grip, Stage::Polish].into_iter().zip(*nfev).zip([1e-6, 1e-6, 1e-5])
        {
            let l = Limits { lo: &LO, hi: &HI, scale: Scale::Fixed(&SCALE), max_nfev, ftol, xtol: 1e-12 };
            let r = trf::<24>(&At { pluck: self, start, stage }, &z, &mut ws, l);
            (z, cost) = (r.x, r.cost);
        }
        (cost, (z, start))
    }

    // ---- one finger's other poses, the rest of the hand held
    /// The smooth distance of the skin `idx` to the thumb's last two phalanges (capsules of their skin's radii).
    fn thumb_gap<S: Num>(&self, idx: &[u32], tau: f64, p: &Posed<S>, ws: &mut Work) -> S {
        let hd = self.hd;
        fn off<S: Num>(hd: &Hand, p: &Posed<S>, b: usize, q: &V3<S>) -> S {
            let ab = p.m[b].mulc(hd.tails[b] - hd.h[b]);
            let q = *q - p.t[b];
            let t = (q.dot(&ab) * ab.dot(&ab).recip()).clip(0.0, 1.0);
            (q - ab.scale(t)).norm() - hd.radius[b]
        }
        let pv = Posed::<f64> { m: p.m.map(|m| M3::c(&m.v())), t: p.t.map(|t| V3::c(t.v())) };
        let bones = [bone(THUMB, 1), bone(THUMB, 2)];
        fill(ws, idx, |q| {
            let q = V3::c(q);
            off(hd, &pv, bones[0], &q).min(off(hd, &pv, bones[1], &q))
        });
        soft_least(&ws.set[..idx.len()], tau, |j| {
            let q = hd.vert(p, idx[j] as usize);
            let (a, b) = (off(hd, p, bones[0], &q), off(hd, p, bones[1], &q));
            if b.v() < a.v() { b } else { a }
        })
    }

    fn finger_pose(&self, deg: &[f64; 21], f: usize, rest: bool, frame: &Start, from: [f64; 3], ws: &mut Work) -> [f64; 3] {
        let l = Limits {
            lo: &LO_PLUCK[..3],
            hi: &HI_PLUCK[..3],
            scale: Scale::Fixed(&SCALE[7..10]),
            max_nfev: SUB_NFEV,
            ftol: 1e-8,
            xtol: 1e-12,
        };
        // a stroke ends in more than one place (stretched past the string, or curled against it): the best of a few starts
        let runs = SUB_STARTS.map(|d| {
            let x: [f64; 3] = std::array::from_fn(|i| (from[i] + d[i]).clamp(LO_PLUCK[i] + 1e-6, HI_PLUCK[i] - 1e-6));
            let r = trf::<4>(&Finger { pluck: self, deg, f, rest, frame }, &x, ws, l);
            (r.cost, r.x)
        });
        best(runs.into()).1.try_into().unwrap()
    }

    /// (each plucking finger's joints by pose, the hand's joints with both fingers hovering): the crossing from the
    /// station's solve, each finger's hover beside the other's crossing, then each rest beside the other's hover.
    fn poses(&self, z: &[f64], frame: &Start) -> ([[[f64; 3]; 3]; 2], [f64; 21]) {
        let mut ws = self.hd.work();
        let mut base = degrees(z);
        let mut out = [[[0.0; 3]; 3]; 2];
        for f in 0..2 {
            let cross: [f64; 3] = base[4 * f..4 * f + 3].try_into().unwrap();
            out[f][1] = cross;
        }
        for f in 0..2 {
            let c = out[f][1];
            out[f][0] = self.finger_pose(&base, f, false, frame, [c[0] - 10.0, c[1] - 10.0, c[2]], &mut ws);
            base[4 * f..4 * f + 3].copy_from_slice(&out[f][0]);
        }
        for f in 0..2 {
            let c = out[f][1];
            out[f][2] = self.finger_pose(&base, f, true, frame, [c[0] + 12.0, c[1] + 8.0, c[2]], &mut ws);
        }
        (out, base)
    }

    fn nearest(&self, idx: &[u32], k: usize, ws: &Work) -> (f64, usize) {
        idx.iter().fold((f64::INFINITY, 0), |b, &i| {
            let g = self.strings[k].gap(&V3::<f64>::c(ws.p(i as usize)));
            if g < b.0 { (g, i as usize) } else { b }
        })
    }

    /// Numbers measured on the solved station, every pose: hard minima over the skin.
    fn report(&self, z: &[f64], frame: &Start, joints: &[[[f64; 3]; 3]; 2], base: &[f64; 21]) -> Map<String, Value> {
        let mut ws = self.hd.work();
        let (r, o) = (M3::<f64>::c(&frame.0), V3::c(frame.1));
        let all: Vec<u32> = (0..self.own as u32).collect();
        let k = self.k;
        let strings = 0..self.strings.len();
        let body = |idx: &[u32], ws: &Work| {
            idx.iter().map(|&i| self.body(&V3::<f64>::c(ws.p(i as usize)))).fold(f64::INFINITY, f64::min)
        };
        let gaps = |idx: &[u32], ws: &Work| {
            strings.clone().map(|k| self.nearest(idx, k, ws).0).fold(f64::INFINITY, f64::min)
        };
        let (mut deep, mut clash) = (0.0f64, 0.0f64);
        let (mut rows, mut travel) = (Map::new(), Map::new());
        let mut cross_gap = [0.0; 2];
        for f in 0..2 {
            let (mut row, mut go) = (Map::new(), Map::new());
            for (n, pose) in POSES.into_iter().enumerate() {
                let mut d = *base;
                d[4 * f..4 * f + 3].copy_from_slice(&joints[f][n]);
                let p = self.pose(&d, (&r, &o), &mut ws);
                deep = deep.max(-gaps(&all, &ws)).max(-body(&all, &ws));
                clash = clash.max(self.clash.deepest(&p, &ws));
                let (gap, j) = self.nearest(&self.tip[f], k, &ws); // the fingertip's skin nearest the string
                let s = &self.strings[k];
                let u = s.offset(&V3::<f64>::c(ws.p(j))).dotc(s.ux);
                go.insert(pose.into(), json!(py_round(u, 5)));
                if n == 1 {
                    cross_gap[f] = mm(gap, 2);
                }
                let mut m = Map::new();
                m.insert("u_mm".into(), json!(mm(u, 1)));
                m.insert("gap_mm".into(), json!(mm(gap, 2)));
                m.insert("facing".into(), json!(py_round(self.facing(f, &p), 2)));
                if n == 2 {
                    let g = if k > 0 {
                        self.nearest(&self.pad[f], k - 1, &ws).0
                    } else {
                        self.thumb_gap(&self.pad[f], 0.0001, &p, &mut ws)
                    };
                    m.insert("rest_gap_mm".into(), json!(mm(g, 2)));
                }
                row.insert(pose.into(), m.into());
            }
            rows.insert(FOUR[f].into(), row.into());
            travel.insert(FOUR[f].into(), go.into());
        }
        let p = self.pose(&degrees(z), (&r, &o), &mut ws);
        let thumb = match self.anchor {
            Anchor::Plane { center, normal, .. } => {
                let g = self.pad_t.iter().map(|&i| (ws.p(i as usize) - center).dot(*normal));
                json!({"gap_mm": mm(g.fold(f64::INFINITY, f64::min), 2), "on": "plane"})
            }
            Anchor::On(k) => json!({"gap_mm": mm(self.nearest(&self.pad_t, *k, &ws).0, 2), "on": "string"}),
        };
        let con = json!({"thumb": thumb, "index": {"gap_mm": cross_gap[0]}, "middle": {"gap_mm": cross_gap[1]}});
        let (w, dir) = wrist(self.hd, &p);
        let mut m = Map::new();
        m.insert("contacts".into(), con);
        m.insert("penetration_mm".into(), json!(mm(deep, 3)));
        m.insert("finger_clash_mm".into(), json!(mm(clash, 2)));
        m.insert("poses".into(), rows.into());
        m.insert("travel".into(), travel.into());
        m.insert("curled_clear_mm".into(), json!(mm(gaps(&self.curled, &ws).min(body(&self.curled, &ws)), 1)));
        m.insert("wrist_mm".into(), json!(w.v().to_array().map(|v| mm(v, 1))));
        m.insert("angles_deg".into(), angles(&degrees(z)));
        if let Some(arm) = self.arm {
            arm.report(w.v(), dir.v(), &mut m);
        }
        m
    }

    /// {finger: {"hover": [u ...], "cross": [u ...]}}: the fingertip's place across the played string (its skin nearest
    /// the string, m) at [`CURVE`] blend weights from each pose to the next, the finger's bones turned by the slerp of
    /// their local rotations, as perform blends them.
    fn curves(&self, frame: &Start, joints: &[[[f64; 3]; 3]; 2], base: &[f64; 21]) -> Value {
        let hd = self.hd;
        let mut ws = hd.work();
        let (r, o) = (M3::<f64>::c(&frame.0), V3::c(frame.1));
        let q0 = hd.rotations(base);
        let local = |f: usize, n: usize| -> [[f64; 4]; 3] {
            let mut d = *base;
            d[4 * f..4 * f + 3].copy_from_slice(&joints[f][n]);
            let q = hd.rotations(&d);
            std::array::from_fn(|j| {
                let b = bone(PLUCKERS[f], j);
                let q = super::hand::mat_to_quat(&(hd.rest_rot[b].transpose() * q[b] * hd.rest_rot[b]));
                if q[0] < 0.0 { q.map(|c| -c) } else { q }
            })
        };
        let mut out = Map::new();
        for f in 0..2 {
            let mut m = Map::new();
            for a in 0..2 {
                let (qa, qb) = (local(f, a), local(f, a + 1));
                let us: Vec<f64> = linspace(0.0, 1.0, CURVE)
                    .into_iter()
                    .map(|w| {
                        let mut q = q0;
                        for j in 0..3 {
                            let b = bone(PLUCKERS[f], j);
                            let at = quat_to_mat(slerp(qa[j], qb[j], w));
                            q[b] = hd.rest_rot[b] * at * hd.rest_rot[b].transpose();
                        }
                        let p = hd.pose_by(&q, (&r, &o));
                        hd.skin(&p, &mut ws);
                        let (_, j) = self.nearest(&self.tip[f], self.k, &ws);
                        let s = &self.strings[self.k];
                        py_round(s.offset(&V3::<f64>::c(ws.p(j))).dotc(s.ux), 6)
                    })
                    .collect();
                m.insert(POSES[a].into(), json!(us));
            }
            out.insert(FOUR[f].into(), m.into());
        }
        out.into()
    }
}

/// The shortest-path spherical blend of unit quaternions.
fn slerp(a: [f64; 4], b: [f64; 4], w: f64) -> [f64; 4] {
    let mut d: f64 = (0..4).map(|i| a[i] * b[i]).sum();
    let sg = if d < 0.0 { -1.0 } else { 1.0 };
    d *= sg;
    let (p, q) = if d > 0.9995 {
        (1.0 - w, w)
    } else {
        let th = d.acos();
        (((1.0 - w) * th).sin() / th.sin(), (w * th).sin() / th.sin())
    };
    let o: [f64; 4] = std::array::from_fn(|i| p * a[i] + q * sg * b[i]);
    let n = if d > 0.9995 { o.iter().map(|v| v * v).sum::<f64>().sqrt() } else { 1.0 };
    o.map(|v| v / n)
}

struct At<'a, 'b> {
    pluck: &'a Pluck<'b>,
    start: Start,
    stage: Stage,
}

impl Problem for At<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let k = self.pluck;
        let tau = if self.stage == Stage::Polish { 0.0001 } else { 0.0004 };
        let (r, o) = turned_start(&self.start, &x[15..21]);
        let p = k.pose(&degrees(x), (&r, &o), ws);
        k.anchored(&p, tau, ws, out);
        let s = &k.strings[k.k];
        for f in 0..2 {
            // the fingertip on top of the played string, in the zone, its pad turned toward the lower strings
            let (low, q) = k.touch(&k.tip[f], k.k, tau, SHARP, &p, ws);
            out.push((low - TOUCH_GAP) * (1.0 / 0.0004));
            out.push(s.offset(&q).dotc(s.ux) * (1.0 / 0.0005));
            out.push(k.in_zone(q.y));
            out.push((k.facing(f, &p) + PAD_FACE).hinge() * (1.0 / 0.1));
        }
        for i in 0..15 {
            out.push((x[i] - PRIOR[i]) * (PRIOR_W / SCALE[i]));
        }
        if let Some(arm) = k.arm {
            let (w, dir) = wrist(k.hd, &p);
            arm.residuals(&w, &dir, out);
        }
        if self.stage == Stage::Reach {
            return;
        }
        let of = |v: &'_ Vec<u32>| v.clone().into_iter().map(|i| i as usize);
        k.off_strings(0..k.own, 0.0002, 0.0003, &p, ws, out);
        k.off_body(0..k.own, 0.0003, 0.0003, &p, ws, out);
        k.clash.residuals(k.hd, &p, ws, 0.0004, out);
        k.off_strings(of(&k.curled), RING_CLEAR, 0.002, &p, ws, out);
        k.off_body(of(&k.curled), RING_CLEAR, 0.002, &p, ws, out);
        for f in 0..2 {
            k.off_strings(of(&k.low[f]), CLEAR, 0.001, &p, ws, out);
            k.dips(f, &p, ws, out);
        }
    }
}

/// One finger's hover or rest: its three joints, the hand held.
struct Finger<'a, 'b> {
    pluck: &'a Pluck<'b>,
    deg: &'a [f64; 21],
    f: usize,
    rest: bool,
    frame: &'a Start,
}

impl Problem for Finger<'_, '_> {
    fn residuals<S: Num>(&self, v: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        const TAU: f64 = 0.0002;
        let (k, f) = (self.pluck, self.f);
        let mut d = self.deg.map(S::c);
        d[4 * f..4 * f + 3].copy_from_slice(v);
        let p = k.pose(&d, (&M3::c(&self.frame.0), &V3::c(self.frame.1)), ws);
        let s = &k.strings[k.k];
        out.push((k.facing(f, &p) + PAD_FACE).hinge() * (1.0 / 0.1));
        k.dips(f, &p, ws, out);
        let (low, q) = k.touch(&k.tip[f], k.k, TAU, SHARP, &p, ws);
        let u = s.offset(&q).dotc(s.ux);
        let mine = || k.finger[f].iter().map(|&i| i as usize);
        if !self.rest {
            out.push((-low + HOVER_GAP.0).hinge() * (1.0 / 0.0005));
            out.push((low - HOVER_GAP.1).hinge() * (1.0 / 0.0005));
            out.push((-u + HOVER_U.0).hinge() * (1.0 / 0.001));
            out.push((u - HOVER_U.1).hinge() * (1.0 / 0.001));
            k.off_strings(mine(), HOVER_GAP.0, 0.0005, &p, ws, out);
        } else {
            out.push((u + s.r + PASS).hinge() * (1.0 / 0.0005));
            k.off_strings(mine(), 0.0, 0.0003, &p, ws, out);
            if k.k > 0 {
                // against the next lower string's side toward the played one
                let s = &k.strings[k.k - 1];
                let (low, q) = k.touch(&k.pad[f], k.k - 1, TAU, SHARP, &p, ws);
                let off = s.offset(&q);
                out.push((low - TOUCH_GAP) * (1.0 / 0.0004));
                out.push((off.norm() * SIDE - off.dotc(s.ux)).hinge() * (1.0 / 0.001));
            } else {
                // the lowest string: toward the thumb, in the strings' plane
                let h = s.offset(&q).dotc(s.uz);
                out.push((k.thumb_gap(&k.pad[f], TAU, &p, ws) - THUMB_REST).hinge() * (0.25 / 0.002));
                out.push((h.abs() - 0.004).hinge() * (1.0 / 0.001));
            }
        }
        k.off_body(mine(), 0.0003, 0.0003, &p, ws, out);
        k.clash.residuals(k.hd, &p, ws, 0.0004, out);
        for i in 0..3 {
            out.push((v[i] - PRIOR[7 + i]) * (0.3 / SCALE[7 + i]));
        }
    }
}

/// A solved station and its fingers' poses.
struct Station {
    cost: f64,
    z: Vec<f64>,
    start: Start,
    frame: Start,
    joints: [[[f64; 3]; 3]; 2],
    base: [f64; 21],
    report: Map<String, Value>,
}

/// The plucking hand's station. seeds: half the starts (6); nfev (reach, grip, polish); arm.
///
/// The report's contacts: the thumb's pad over the anchor, index and middle the fingertip over the string at the
/// crossing; penetration_mm the deepest skin in a string, the face or a block over every pose; poses {finger: {hover,
/// cross, rest: {u_mm (the fingertip across the played string, + toward the higher ones), gap_mm, facing (the pad's
/// normal along x), rest_gap_mm}}}; travel {finger: {pose: u (m)}} (what times a stroke); curves; curled_clear_mm (ring
/// and little); wrist_mm.
pub fn solve(skin: &Skin, prop: &Value, params: &Map<String, Value>) -> Result<Answer> {
    let bad = unknown(params, &["nfev", "arm", "seeds", "workers"]);
    ensure!(bad.is_empty(), "unknown pluck tuning {} (have nfev, arm)", sorted(bad));
    let seeds = params.get("seeds").map_or(Ok(6), count)?;
    ensure!(seeds >= 1, "pluck needs at least one seed");
    let need = ["strings", "string", "zone", "anchor", "face"];
    let prop = prop.as_object().filter(|m| need.iter().all(|k| m.field(k).is_some())).ok_or_else(|| {
        anyhow!("a pluck prop is a dict with {} (and blocks): strum.pluck_prop", need.join(", "))
    })?;
    let nfev = limits(params.get("nfev"), NFEV)?;
    let site = Site::new(prop, params)?;
    let full = Hand::new(skin)?;
    let hd = Hand::new(&skin.thinned(SPACING))?;
    let prob = site.on(&hd)?;
    let whole = site.on(&full)?; // measured on the whole skin, as the `strum` check measures the fingertip
    // what a station is worth to the eye, beside its cost: pads that face the way they pull, no skin in a string on the
    // way through the stroke. Both sit in the residuals' free ranges or between their poses, so equal costs hide them
    let worth = |cost: f64, z: Vec<f64>, start: Start| {
        let (r, p) = turned_start::<f64>(&start, &z[15..21]);
        let frame = (r.v(), p.v());
        let (joints, base) = prob.poses(&z, &frame);
        let report = whole.report(&z, &frame, &joints, &base);
        let turned: f64 = (0..2)
            .map(|f| report["poses"][FOUR[f]]["cross"]["facing"].as_f64().unwrap_or(0.0))
            .map(|v| (v + PAD_WELL).max(0.0))
            .sum();
        let inside = report["penetration_mm"].as_f64().unwrap_or(0.0);
        let rank = cost + turned + 0.5 * inside;
        (rank, Station { cost, z, start, frame, joints, base, report })
    };
    let runs: Vec<_> = (0..2 * seeds as u64)
        .into_par_iter()
        .map(|k| {
            let (cost, (z, start)) = prob.seed(k, &nfev);
            worth(cost, z, start)
        })
        .collect();
    let (rank, won) = best(runs);
    let l = Limits {
        lo: &LO,
        hi: &HI,
        scale: Scale::Fixed(&SCALE),
        max_nfev: SETTLE_NFEV,
        ftol: 1e-5,
        xtol: 1e-12,
    };
    let at = At { pluck: &prob, start: won.start, stage: Stage::Polish };
    let end = shaken::<24>(&at, Solved { x: won.z.clone(), cost: won.cost }, &hd, &SCALE, 0.01, l);
    let (_, won) = best(vec![(rank, won), worth(end.cost, end.x, at.start)]);
    let Station { cost, z, frame, joints, base, mut report, .. } = won;
    report.insert("curves".into(), whole.curves(&frame, &joints, &base));
    let mut a = Answer::new(hd.rotations(&base), frame.0, frame.1, report, cost, seeds, Some(&z));
    for f in 0..2 {
        for (n, pose) in POSES.into_iter().enumerate() {
            let mut d = base;
            d[4 * f..4 * f + 3].copy_from_slice(&joints[f][n]);
            let q = hd.local_quats(&hd.rotations(&d));
            let mine = |name: &str| (0..3).any(|j| hd.names[bone(PLUCKERS[f], j)] == name);
            a.poses.push((format!("{}.{pose}", FOUR[f]), q.into_iter().filter(|q| mine(&q.0)).collect()));
        }
    }
    Ok(a)
}
