//! Mosh-pit moves: the routines of a mosh pit in the moves library. Like the gag moves ([`crate::gags`]) they are played by
//! `compile` as it plays the others, and [`plan`] gives one entry's keys:
//! - `pound`: a mallet (`prop`: `use.grip` `hold`, its handle, and `use.anchor` `face`, the middle of its striking face and
//!   the way it faces) in both fists, raised overhead and swung down on each hit, the face meeting `target` on the hit
//!   ([`strike`] solves where along the handle the fists hold it and how far it points down); the body leans into the blow and
//!   the knees give after it while the face stays on the target;
//! - `headbang`: deep nods of the upper body and the head down on each hit and up between, `depth` a share of a full one; the
//!   hands free or on the hips (`hands = "hips"`);
//! - `pogo`: a straight-up jump taking off on each hit, as high as a body thrown up flies in the time to the next one, both
//!   fists up;
//! - `wotagei`: a penlight in each fist (`props = {L, R}`) waved in a routine on the beats (`routine`): `arcs` (both lights
//!   swept overhead from side to side, a side a beat), `eights` (each light drawing a figure eight, mirrored, one every two
//!   beats), `punch` (the fists punching up and forward in turns on every hit, or on the eighths) or `circle` (both arms
//!   circling in front, a turn every two beats, half a turn apart);
//! - `whistle`: a hand up by the head pulls a whistle's cord down on each hit and lets it up between;
//! - `bass_face`: a face on each hit (`style`: a `scowl` or a `pout`) with a short nod.
//!
//! Everything is in the character's frame (x its left, y behind it, z up, metres from its root). The hands ride the chest,
//! which leans about the waist and drops with the crouch, so a place that must meet the world (the mallet's face on the
//! target) is written where the chest carries it there ([`carried`]). Positions grade B (1e-9 m), choices and times grade A.

use crate::gags::{
    self, Air, Ask, Bone, Fists, Got, Grip, Grips, Held, Hold, Holding, Rel, Row, Seq, Turn, increasing, nexts,
    side_name, side_sign, turned,
};
use crate::moves::{self, HELD, Hands, Marks, Move, Prop, Resolved, Shape, Written};
use crate::nums::{Table, unit_or, vec3, vec3_at};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::{self, py_round};
use mk_base::pyjson::{Repr, g};
use serde_json::Value;
use std::collections::BTreeMap;
use std::f64::consts::PI;

type V = [f64; 3];

const GRAVITY: f64 = 9.81;

// ------------------------------------------------------------------------------------------------ the tables
/// place: (direction from the arm joint for the left hand, x mirrored for the right; share of the reach)
pub const OUT: &[(&str, V, f64)] = &[
    ("cord", [0.42, -0.30, 1.0], 0.93),         // the whistle's cord gripped up beside the head ...
    ("cord_pull", [0.55, -0.42, 0.72], 0.80),   // ... and pulled down
    ("wota_side", [0.55, -0.60, 0.60], 0.92),   // arcs: up and out to the hand's own side, in front ...
    ("wota_top", [0.0, -0.55, 0.85], 0.93),     // ... up in front of the head ...
    ("wota_over", [-0.50, -0.75, 0.45], 0.92),  // ... and over to the other side
    ("wota_eight", [0.25, -0.75, 0.55], 0.85),  // eights: the middle of the figure, in front of the shoulder
    ("wota_punch", [-0.05, -0.85, 0.50], 0.96), // punch: thrown up and forward ...
    ("wota_pull", [0.35, -0.85, 0.05], 0.62),   // ... and pulled back in by the shoulder
    ("wota_ring_top", [0.15, -0.60, 0.78], 0.93), // circle: its top, its outer side, its bottom and its inner side
    ("wota_ring_out", [0.80, -0.50, 0.25], 0.90),
    ("wota_ring_low", [0.35, -0.70, -0.45], 0.86),
    ("wota_ring_in", [-0.30, -0.90, 0.15], 0.78),
];
/// A fist round a handle: where it points out of the thumb side, for the left hand, chosen so the hand continues its forearm
/// within about 40 degrees and the forearm turns no further than it comfortably does, on any body, the palm toward it.
pub const AIM: &[(&str, V)] = &[
    ("cord", [-0.27, 0.49, 0.83]),
    ("cord_pull", [-0.27, 0.49, 0.83]),
    ("wota_side", [-0.28, 0.11, 0.95]),
    ("wota_top", [-0.56, 0.44, 0.70]),
    ("wota_over", [-0.17, 0.32, 0.93]),
    ("wota_eight", [-0.33, 0.19, 0.92]),
    ("wota_punch", [-0.20, 0.14, 0.97]),
    ("wota_pull", [0.02, -0.05, 1.0]),
    ("wota_ring_top", [-0.40, 0.30, 0.86]),
    ("wota_ring_out", [-0.20, 0.10, 0.97]),
    ("wota_ring_low", [0.10, -0.50, 0.86]),
    ("wota_ring_in", [-0.20, 0.20, 0.96]),
];
pub const POLES: &[(&str, V)] = &[];
pub const SHAPES: &[(&str, &str)] = &[];
pub const BOX: &[(&str, f64, f64)] = &[];
pub const STRAIGHT: &[(&str, f64)] = &[];
pub const PLACES: &[&str] = &[
    "cord",
    "cord_pull",
    "wota_side",
    "wota_top",
    "wota_over",
    "wota_eight",
    "wota_punch",
    "wota_pull",
    "wota_ring_top",
    "wota_ring_out",
    "wota_ring_low",
    "wota_ring_in",
];
/// A circle's places, a quarter of a turn apart.
const RING: [&str; 4] = ["wota_ring_top", "wota_ring_out", "wota_ring_low", "wota_ring_in"];
/// routine: the places each hand plays, and whether the two hands mirror each other while they do.
const ROUTINES: &[(&str, &[&str], bool)] = &[
    ("arcs", &["wota_side", "wota_top", "wota_over"], false),
    ("eights", &["wota_eight"], true),
    ("punch", &["wota_punch", "wota_pull"], false),
    ("circle", &RING, false),
];
/// m: the figure eight's half width and half height.
const EIGHT: (f64, f64) = (0.09, 0.06);
/// bass_face: the morphs of each face and their values on the hit.
const STYLES: &[(&str, &[(&str, f64)])] = &[
    ("scowl", &[("angry", 0.9), ("jito", 0.8), ("mouth_down", 0.7)]),
    ("pout", &[("u", 0.55), ("jito", 0.7), ("troubled", 0.4)]),
];
/// s: the face's attack, hold and release; the share it keeps between close hits; the nod (degrees), when it is deepest after
/// the hit and back (s).
const ACCENT_ATTACK: f64 = 0.05;
const ACCENT_HOLD: f64 = 0.1;
const ACCENT_RELEASE: f64 = 0.22;
const ACCENT_LOW: f64 = 0.55;
const ACCENT_NOD: f64 = 9.0;
const ACCENT_NOD_AT: f64 = 0.06;
const ACCENT_NOD_BACK: f64 = 0.24;
/// Degrees (the body's lean, the head's nod) down on the hit, and up between, at depth 1; the share of the gap it is up at;
/// the deepest depth.
const BANG_DOWN: [f64; 2] = [20.0, 34.0];
const BANG_UP: [f64; 2] = [-3.0, -8.0];
const BANG_UP_AT: f64 = 0.55;
const BANG_MOST: f64 = 2.0;
/// s in the air at most, on the ground at least, a hop's least flight, m at most; m the knees give, the legs tuck, the fists
/// dip; keys per parabola.
const POGO_FLIGHT: f64 = 0.42;
const POGO_GROUND: f64 = 0.13;
const POGO_LEAST: f64 = 0.16;
const POGO_HEIGHT: f64 = 0.2;
const POGO_KNEES: f64 = 0.06;
const POGO_TUCK: f64 = 0.1;
const POGO_DIP: f64 = 0.05;
const POGO_STEPS: usize = 8;
/// m between the two fists on the handle (side by side; the move's hand toward the head).
const SPREAD: f64 = 0.11;
/// m: the lower fist this far in from the end of the grip span.
const END: f64 = 0.03;
/// The lower fist at the blow, in the frame the hands ride: degrees above ahead from the middle of the arm joints and
/// distance (share of `reach`): low before the belly.
const BLOW: (f64, f64) = (-42.0, 0.90);
/// Degrees the handle points down from level at the blow in that frame (negative: up, the body's lean bringing it down
/// level): least, most, preferred; a fist round a handle pointing further along the forearm would bend the wrist past what it
/// can.
const TILT: [f64; 3] = [-40.0, -12.0, -26.0];
/// The lower fist at the top of the wind-up (degrees above ahead, share of reach), the handle's angle from ahead there (past
/// upright: the head up and behind the player's).
const TOP: [f64; 3] = [15.0, 0.80, 125.0];
/// Degrees the body leans into the blow: least, most, preferred; and the hips drop (m), lower targets taking more of both.
const LEAN: [f64; 3] = [5.0, 45.0, 30.0];
const BRACE: [f64; 3] = [0.0, 0.12, 0.0];
/// m: the lower fist at least this far ahead of the waist at the blow (off the thighs).
const CLEAR: f64 = 0.11;
/// m: a blow lands the face this close to its target by the lean, brace, tilt and grip.
const NEAR: f64 = 0.015;
/// Degrees the body leans back at the top of the wind-up.
const LEAN_TOP: f64 = -6.0;
/// m the knees give after the blow, deepest as the face is held on the target, and back up this long after the blow (s) when
/// no other comes before.
const GIVE: f64 = 0.045;
const GIVE_BACK: f64 = 0.30;
/// s the face stays on the target after the blow.
const REST: f64 = 0.07;
/// s the down-swing takes from the top (less for a lower wind-up).
const SWING: f64 = 0.24;
/// s from one blow's hold to the next blow that raise it all the way, and the least share of the way it goes up.
const FULL: f64 = 0.85;
const LEAST: f64 = 0.3;
/// s the raise takes at most (it then waits at the top).
const RAISE: f64 = 0.6;
/// Degrees the handle turns between two keys of the swing, at most.
const STEP: f64 = 30.0;
/// The waist below the chest, a share of `reach`, for a member without `waist`.
const WAIST: f64 = 0.22;

const MOSH: Move = Move { hand: Hands::Mosh, hits: true, ..Move::NONE };

pub const MOVES: &[(&str, Move)] = &[
    ("pound", Move { prop: Prop::Need, keys: &["prop", "target"], face: &[("serious", 0.5)], ..MOSH }),
    ("headbang", Move { keys: &["depth", "hands"], ..MOSH }),
    ("pogo", Move { both: true, face: &[("cheerful", 0.5), ("mouth_smile", 0.4)], ..MOSH }),
    (
        "wotagei",
        Move { both: true, keys: &["props", "routine"], face: &[("cheerful", 0.5), ("smile_eyes", 0.3)], ..MOSH },
    ),
    (
        "whistle",
        Move {
            mirror: true,
            body: [-4.0, 0.0, 0.0, 5.0, 0.0, 0.0],
            face: &[("cheerful", 0.5), ("smile_eyes", 0.4)],
            ..MOSH
        },
    ),
    ("bass_face", Move { keys: &["style"], ..MOSH }),
];
/// The entry keys only mosh moves read.
pub const KEYS: &[&str] = &["target", "depth", "hands", "props", "routine", "style"];

/// [`moves::BODY`]'s number of the upper body's lean and of the head's nod.
const LEANS: usize = 0;
const NODS: usize = 5;

/// The mosh place `name` (one of [`PLACES`]) for a hand as written. The places with a fist round a handle ([`AIM`]) are aimed
/// when they are resolved; their direction and palm only say the hand's way before it is.
pub fn place(name: &str, right: bool, marks: &Marks) -> Written {
    let s = side_sign(right);
    let (_, d, share) = OUT.iter().find(|o| o.0 == name).unwrap_or_else(|| panic!("no mosh place {name}"));
    let d = unit_or(DVec3::from(*d));
    Written {
        at: marks.arm[right as usize] + share * marks.reach * DVec3::new(s * d.x, d.y, d.z),
        dir: DVec3::new(0.0, -0.3, 1.0),
        palm: DVec3::new(-s, 0.0, 0.0),
        shape: if name.starts_with("cord") { "curled" } else { "fist" },
    }
}

// --------------------------------------------------------------------------------------- the frame of a lean
/// The point the upper body leans about: the landmark `waist`, else `WAIST` of the reach below the chest.
pub fn waist(marks: &Marks) -> DVec3 {
    marks.waist.unwrap_or_else(|| marks.chest - DVec3::new(0.0, 0.0, WAIST * marks.reach))
}

fn about_x(v: DVec3, deg: f64) -> DVec3 {
    let (s, c) = deg.to_radians().sin_cos();
    DVec3::new(v.x, c * v.y - s * v.z, s * v.y + c * v.z)
}

/// Where a hand riding the chest must be written (the character's frame at rest) for the chest to carry it to `point` when
/// the upper body leans `lean` degrees forward about the waist and the hips drop `crouch` metres.
pub fn carried(point: DVec3, marks: &Marks, lean: f64, crouch: f64) -> DVec3 {
    let w = waist(marks);
    w + about_x(point + DVec3::new(0.0, 0.0, crouch) - w, -lean)
}

/// Where the chest carries a point written at `point` (the inverse of [`carried`]).
pub fn lifted(point: DVec3, marks: &Marks, lean: f64, crouch: f64) -> DVec3 {
    let w = waist(marks);
    w + about_x(point - w, lean) - DVec3::new(0.0, 0.0, crouch)
}

// ------------------------------------------------------------------------------------------------- the clock
fn r4(x: f64) -> f64 {
    py_round(x, 4)
}

fn r3(x: f64) -> f64 {
    py_round(x, 3)
}

/// [t, f(u)] at `n` + 1 times from a to b (u from 0 to 1): a shape perform's eased keys follow closely.
fn curve(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> impl Iterator<Item = [f64; 2]> {
    let n = n as f64;
    (0..=n as usize).map(move |k| [r4(a + (b - a) * k as f64 / n), py_round(f(k as f64 / n), 5)])
}

/// Each hit with the time to the next one, or to `t1` after the last.
fn gaps(hs: &[f64], t1: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
    nexts(hs, t1).map(|(h, next)| (h, next - h))
}

/// The entry's own hits, or the beats inside it and halfway between them (and to the end): its eighths.
fn eighths(ask: &Ask) -> Result<Vec<f64>> {
    let hs = ask.times()?;
    if ask.entry.contains_key("hits") {
        return Ok(hs);
    }
    let mut out = Vec::with_capacity(2 * hs.len());
    for (b, nb) in nexts(&hs, ask.t1) {
        out.push(b);
        if nb - b > 0.2 {
            out.push(0.5 * (b + nb));
        }
    }
    Ok(out)
}

/// The keys in time order, those within a millisecond of the one before merged (the later one kept).
fn dedupe(mut keys: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    keys.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(keys.len());
    for k in keys {
        match out.last_mut() {
            Some(last) if k[0] - last[0] < 1e-3 => *last = k,
            _ => out.push(k),
        }
    }
    out
}

// --------------------------------------------------------------------------------------------------- holding
/// (point, dir) of a mallet's striking face (`use.anchor` `face`), scaled.
fn face(prop: &str, geom: &Table) -> Result<(DVec3, DVec3)> {
    let (a, k) = gags::anchor(prop, geom, "face", "anchor")?;
    if !a.contains_key("point") {
        bail!("prop {}: its use.anchor `face` needs a point (and dir, the way the face faces)", prop.repr());
    }
    Ok((vec3_at(a, "point")? * k, gags::facing(prop, a, "dir", [1.0, 0.0, 0.0])?))
}

/// The hand with its fist (`hole`: [`gags::fist`]'s) round a handle along `m` (toward its business end, out of the thumb side)
/// at the point `x`: the hand continues its forearm as far as the fist allows, the elbow turned to keep the arm's twists in
/// range (from `pole` when it does).
fn clasp(right: bool, marks: &Marks, x: DVec3, m: DVec3, hole: DVec3, pole: Option<DVec3>) -> (DVec3, moves::Arm) {
    let m = unit_or(m);
    let hold = |at, pole| moves::arm_for(right, marks, at, &|f| moves::aimed(right, f, m), pole, HELD, None, [None; 2]);
    let (mut at, mut pole) = (x, pole);
    for _ in 0..8 {
        let arm = hold(at, pole);
        pole = arm.pole;
        let miss = x - (at + moves::off(hole, arm.dir, arm.palm, right));
        at += miss;
        if miss.length() < 1e-5 {
            break;
        }
    }
    (at, hold(at, pole))
}

/// The plane a two-hand swing stays in.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    /// The middle of the arm joints.
    pub c: DVec3,
    /// The level way from it to the target (straight ahead without one) and the way square to it on the level (its left).
    pub h: DVec3,
    pub n: DVec3,
}

impl Plane {
    fn new(marks: &Marks, target: Option<DVec3>) -> Plane {
        let c = 0.5 * (marks.arm[0] + marks.arm[1]);
        let level = target.map(|t| (t - c) * DVec3::new(1.0, 1.0, 0.0)).filter(|g| g.length() > 0.05);
        let h = level.map_or(DVec3::NEG_Y, unit_or);
        Plane { c, h, n: unit_or(DVec3::Z.cross(h)) }
    }

    /// (degrees above ahead, distance in the plane, distance to the left of it) of a point about the middle.
    fn polar(&self, x: DVec3) -> [f64; 3] {
        let r = x - self.c;
        let a = r.dot(self.h);
        [r.z.atan2(a).to_degrees(), a.hypot(r.z), r.dot(self.n)]
    }

    fn at(&self, deg: f64, rho: f64, side: f64) -> DVec3 {
        let (s, c) = deg.to_radians().sin_cos();
        self.c + rho * (c * self.h + s * DVec3::Z) + side * self.n
    }

    /// The way along the plane `deg` degrees above ahead: a handle's way from the fists to the head.
    fn handle(&self, deg: f64) -> DVec3 {
        let (s, c) = deg.to_radians().sin_cos();
        unit_or(c * self.h + s * DVec3::Z)
    }
}

/// The blow of a mallet held in both fists.
#[derive(Clone, Debug)]
pub struct Strike {
    /// Degrees the body leans into it, metres the hips drop, degrees the handle points down from level in the frame the hands
    /// ride (negative: up).
    pub lean: f64,
    pub brace: f64,
    pub tilt: f64,
    /// Metres from the business end of the grip span where the fist nearer the handle's end and the move's hand hold it.
    pub low: f64,
    pub up: f64,
    /// Where the face meets in that frame ([`carried`]) and the way it faces there.
    pub target: DVec3,
    pub face: DVec3,
    /// The mallet's pose there and the handle's way.
    pub rot: DMat3,
    pub origin: DVec3,
    pub m: DVec3,
    pub plane: Plane,
    /// The face's point and way on the mallet.
    pub point: DVec3,
    pub dir: DVec3,
    pub hold: Hold,
}

/// The blow that meets `target` (the character's frame at rest; None: wherever the preferred blow brings the face). The fists
/// are side by side, the lower one at `BLOW` in the frame the hands ride, and the face meets the target by the lean and the
/// brace of the body, the tilt of the handle and where along it the fists hold it: the nearest the preferred of each that
/// brings the face within `NEAR` of it with the lower fist off the thighs, the grip at `low` when a first blow set it. The
/// face's own way is turned down onto it, square to the handle in the swing plane.
pub fn strike(prop: &str, geom: &Table, marks: &Marks, target: Option<DVec3>, low: Option<f64>) -> Result<Strike> {
    let hold = gags::hold_of(prop, geom)?;
    let (fp, fd) = face(prop, geom)?;
    let span = hold.length;
    if span < SPREAD + END + 0.02 {
        bail!("prop {}: its grip span ({span:.2} m) is too short for two fists", prop.repr());
    }
    let plane = Plane::new(marks, target);
    let x = plane.at(BLOW.0, BLOW.1 * marks.reach, 0.0);
    let lows = low.map_or_else(|| np::arange(span - END, SPREAD - 1e-9, -0.01), |l| vec![l]);
    let pose = |tilt: f64| {
        let m = plane.handle(-tilt);
        let (s, c) = tilt.to_radians().sin_cos();
        let to = -unit_or(s * plane.h + c * DVec3::Z);
        (m, to, turned(hold.axis, fd, m, to))
    };
    // where the face is with the lower fist at x, the handle tilted so, for each grip
    let faces = |tilt: f64| {
        let r = pose(tilt).2;
        let hold = &hold;
        lows.iter().map(move |s| x + r * (fp - hold.at(*s)))
    };
    let ([l0, l1, lp], [b0, b1, bp], [a0, a1, ap]) = (LEAN, BRACE, TILT);
    let (mut lean, mut brace, mut tilt, mut k) = (lp, bp, ap, 0);
    if let Some(t) = target {
        let w0 = waist(marks);
        let tilts = np::arange(a0, a1 + 1e-9, 1.0);
        let all: Vec<DVec3> = tilts.iter().flat_map(|t| faces(*t)).collect();
        let braces = np::arange(b0, b1 + 1e-9, 0.01);
        let sq = |v: f64| v * v;
        let mut best = f64::INFINITY;
        for le in np::arange(l0, l1 + 1e-9, 1.0) {
            for &br in &braces {
                if (lifted(x, marks, le, br) - w0).dot(plane.h) < CLEAR {
                    continue; // the fists would come down on the thighs
                }
                let body = sq((le - lp) / 10.0) + sq(br / 0.04);
                if body >= best {
                    continue;
                }
                let goal = carried(t, marks, le, br);
                for (i, f) in all.iter().enumerate() {
                    let (ti, j) = (tilts[i / lows.len()], i % lows.len());
                    let miss = (*f - goal).length();
                    if miss > NEAR {
                        continue;
                    }
                    let cost = body + sq((ti - ap) / 6.0) + sq((lows[0] - lows[j]) / 0.15) + sq(miss / NEAR);
                    if cost < best {
                        best = cost;
                        (lean, brace, tilt, k) = (le, br, ti, j);
                    }
                }
            }
        }
        if best == f64::INFINITY {
            let near = lifted(faces(ap).next().unwrap(), marks, lp, bp);
            let list = |v: DVec3| Value::from(v.to_array().map(|x| py_round(x, 2)).to_vec()).repr();
            bail!(
                "its target {} is out of reach of the mallet in her hands (her own frame: x her left, y behind her, z up): \
                 put it about {}",
                list(t),
                list(near)
            );
        }
    }
    let (m, face, rot) = pose(tilt);
    let low = lows[k];
    let origin = x - rot * hold.at(low);
    let target = target.map_or_else(|| origin + rot * fp, |t| carried(t, marks, lean, brace));
    let up = low - SPREAD;
    Ok(Strike { lean, brace, tilt, low, up, target, face, rot, origin, m, plane, point: fp, dir: fd, hold })
}

/// Whether the place `name` is one of a pound's: both fists on one handle, so a trip between two of them is keyed by the move
/// itself (a key put halfway would take one fist off it).
pub fn rigid(name: &str) -> bool {
    name.starts_with("pound") && name.contains('@')
}

/// The places of a pound of `prop` with the move's hand toward the head: the share of the way up of each key of the swing (0
/// the blow, 1 the top of the wind-up), named `pound<k>@<prop><tag>`, and `pound_give@<prop><tag>`: the blow held on the
/// target while the knees give (the mallet higher in the frame the hands ride, so the face stays down; a place of its own, its
/// hands turned for the arms that hold them). The first blow sets the grip (the mallet is held one way, so a later pound of it
/// holds it where the first did); every other key is the swing's: the lower fist on the arc about the middle of the arm joints
/// from the blow's to the top's, the handle turning in the plane at most `STEP` degrees a key, the mallet in the move's hand
/// ([`gags::fit`]) and the other fist closed round it at its grip ([`clasp`]), each elbow from the one the key before has, so
/// the arms swing round with the mallet.
fn pound_places(
    prop: &str,
    geom: &Table,
    right: bool,
    marks: &Marks,
    target: Option<DVec3>,
    (held, fists): (&mut Holding, &mut Fists),
    tag: &str,
) -> Result<(Vec<f64>, [BTreeMap<String, Resolved>; 2], Strike)> {
    let st = strike(prop, geom, marks, target, held.low)?;
    let (hold, plane) = (&st.hold, st.plane);
    let grip = held.grip.get_or_insert_with(|| Grip::new(fists, marks, hold, st.up));
    let low = Grip::new(fists, marks, hold, st.low);
    let turn = held.rel.map_or(Turn::Roll(st.dir, st.face), Turn::Set);
    let blow = gags::fit(right, marks, st.target, st.point, st.m, grip, turn, None);
    let rel = *held.rel.get_or_insert_with(|| {
        held.low = Some(st.low); // the first blow sets how it sits in the fists
        blow.rel()
    });
    let [a0, r0, s0] = plane.polar(blow.origin + blow.rot * low.at);
    let m0 = blow.rot * hold.axis;
    let p0 = m0.z.atan2(m0.dot(plane.h)).to_degrees();
    let (a1, r1, p1) = (TOP[0], TOP[1] * marks.reach, TOP[2]);
    let steps = ((p1 - p0).abs() / STEP).ceil().max(1.0);
    let us: Vec<f64> = (0..=steps as usize).map(|k| k as f64 / steps).collect();
    let mut out: [BTreeMap<String, Resolved>; 2] = Default::default();
    let mut other_pole = None;
    let mut both = |name: String, h: &Held| {
        let (at, arm) =
            clasp(!right, marks, h.origin + h.rot * low.at, h.rot * hold.axis, low.fist.hole, other_pole);
        other_pole = arm.pole;
        let shape = Shape::Own(low.fist.shape.clone());
        out[!right as usize].insert(name.clone(), gags::resolved(at, arm.dir, arm.palm, arm.fore, arm.pole, shape));
        out[right as usize].insert(name, h.resolved(Shape::Own(grip.fist.shape.clone())));
    };
    let set = Turn::Set(rel);
    let above = st.target + DVec3::new(0.0, 0.0, GIVE);
    both(format!("pound_give@{prop}{tag}"), &gags::fit(right, marks, above, st.point, st.m, grip, set, blow.pole));
    let mut at = blow;
    for (k, u) in us.iter().enumerate() {
        if k > 0 {
            let x = plane.at(a0 + (a1 - a0) * u, r0 + (r1 - r0) * u, s0 * (1.0 - u));
            at = gags::fit(right, marks, x, low.at, plane.handle(p0 + (p1 - p0) * u), grip, set, at.pole);
        }
        both(format!("pound{k}@{prop}{tag}"), &at);
    }
    Ok((us, out, st))
}

/// A stick held in a fist by the middle of its grip span: the fist closed round it, its axis out of the thumb side (as every
/// aimed place has it) and its `front` toward the knuckles.
fn stick(fists: &mut Fists, right: bool, marks: &Marks, hold: &Hold, front: DVec3) -> (Grip, Rel) {
    let grip = Grip::new(fists, marks, hold, 0.5 * hold.length);
    let s = side_sign(right);
    let r = turned(hold.axis, front, DVec3::new(0.0, 0.0, -s), DVec3::X);
    let hole = grip.fist.hole * DVec3::new(1.0, 1.0, s); // in the hand's frame
    let off = hole - r * grip.at;
    (grip, (r, off))
}

// ------------------------------------------------------------------------------------------------- the moves
fn check_keys(e: &Table, m: &Move) -> Result<()> {
    if let Some(k) = KEYS.iter().find(|k| e.contains_key(**k) && !m.keys.contains(k)) {
        let users: Vec<&str> = MOVES.iter().filter(|v| v.1.keys.contains(k)).map(|v| v.0).collect();
        bail!("`{k}` is for {}", users.join(", "));
    }
    Ok(())
}

/// The value of an entry's key that names one of a few things, with what it reads as when it is none of them.
fn choice<'a>(e: &'a Table, key: &str, default: &'a str) -> (&'a str, String) {
    match e.get(key) {
        None => (default, default.repr()),
        Some(v) => (v.as_str().unwrap_or(""), v.repr()),
    }
}

/// The keys of a mosh entry; its body curves run from 0 back to 0.
pub fn plan(ask: Ask, held: &mut Grips) -> Result<Got> {
    let Ask { entry: e, t0, t1, right: hand, marks, .. } = ask;
    let name = e.get("name").and_then(Value::as_str).unwrap_or("");
    let (at, off) = (hand as usize, !hand as usize);
    let mut out = Got::default();
    check_keys(e, ask.def)?;
    let still = |t: f64, name: &str| (t, name.to_string(), DVec3::ZERO);
    match name {
        "pound" => {
            ask.need(&[hand, !hand])?;
            let Some(prop) = e.get("prop") else {
                bail!("needs `prop`, the [[prop]] mallet it swings (use.grip `hold`, use.anchor `face`)");
            };
            let (prop, geom) = ask.prop(prop, "prop")?;
            let target = match crate::nums::have(e, "target") {
                None => None,
                Some(v) if v.as_array().is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number)) => Some(vec3(v)?),
                Some(_) => bail!("target is [x, y, z], where the mallet's face meets (the member's own frame)"),
            };
            let hs = ask.times()?;
            let (h, fists) = held.wield(prop, hand)?;
            // a mallet pounding other targets: places of their own
            let key = target.map(|t| t.to_array().map(r4));
            let k = h.pounds.iter().position(|p| *p == key).unwrap_or_else(|| {
                h.pounds.push(key);
                h.pounds.len() - 1
            });
            let tag = if k == 0 { String::new() } else { format!("#{k}") };
            let (us, places, st) = pound_places(prop, geom, hand, marks, target, (h, fists), &tag)?;
            (h.right, h.bone) = (Some(hand), Some(Bone::Wrist));
            out.places = places;
            let (crouch, lean, seq) = pound_clock(t0, t1, &hs, &us, &format!("@{prop}{tag}"), st.lean, st.brace)?;
            out.legs.crouch = crouch;
            out.body.push((LEANS, lean));
            out.plays = [seq.clone(), seq];
        }
        "headbang" => {
            let depth = e.get("depth").map_or(Some(1.0), Value::as_f64).filter(|d| 0.0 < *d && *d <= BANG_MOST);
            let Some(depth) = depth else {
                bail!("depth is a share of a full headbang, more than 0 and at most {}", g(BANG_MOST));
            };
            let (hands, said) = choice(e, "hands", "free");
            if hands != "free" && hands != "hips" {
                bail!("hands = {said}: \"free\" (they hang and swing with her) or \"hips\"");
            }
            let hs = ask.times()?;
            let first = hs[0] - t0;
            if first < 0.1 {
                bail!(
                    "its first nod comes {first:.2} s after it starts: start it before the hit (the head comes up first)"
                );
            }
            let mut curves = [vec![[r4(t0), 0.0]], vec![[r4(t0), 0.0]]];
            let mut key = |t: f64, to: [f64; 2]| {
                curves.iter_mut().zip(to).for_each(|(c, v)| c.push([r4(t), r3(v * depth)]));
            };
            if first > 0.2 {
                // the head comes up before the first nod: its wind-up
                let gap = if hs.len() > 1 { hs[1] - hs[0] } else { 0.6 };
                key((t0 + 0.08).max(hs[0] - 0.5 * first.min(gap)), BANG_UP);
            }
            for (hit, gap) in gaps(&hs, t1) {
                key(hit, BANG_DOWN);
                let u = hit + BANG_UP_AT * gap;
                if u < t1 - 0.06 {
                    key(u, BANG_UP);
                }
            }
            key(t1, [0.0; 2]);
            let [lean, nod] = curves;
            out.body = vec![(LEANS, lean), (NODS, nod)];
            if hands == "hips" {
                ask.free().for_each(|r| out.plays[r as usize] = vec![still(t0, "hip")]);
            }
        }
        "pogo" => {
            let hs = ask.times()?;
            let (mut rise, mut crouch, mut lands) = (Vec::new(), Vec::new(), Vec::new());
            let mut ground = t0; // when the feet were last put down (or stood still)
            for (hit, gap) in gaps(&hs, t1) {
                let t = POGO_FLIGHT.min(gap - POGO_GROUND);
                if t < POGO_LEAST || hit < ground - 1e-6 {
                    continue; // no time to fly before the next one
                }
                let height = POGO_HEIGHT.min(GRAVITY * t * t / 8.0);
                let push = (hit - ground).min(0.25);
                if push > 0.06 {
                    // the knees bend and push off into it
                    let depth = POGO_KNEES * (height / 0.1).min(1.0);
                    crouch.extend(curve(|u| depth * (PI * u).sin(), hit - push, hit, 6));
                }
                rise.extend(curve(|u| 4.0 * height * u * (1.0 - u), hit, hit + t, POGO_STEPS));
                out.legs.air.push(Air {
                    from: r4(hit + 0.01),
                    to: r4(hit + t - 0.01),
                    tuck: POGO_TUCK,
                    back: 0.03,
                    rise: r3((0.35 * t).min(0.09)),
                    extend: r3((0.35 * t).min(0.1)),
                    point: 20.0,
                });
                ground = hit + t;
                lands.push((hit, ground));
            }
            let Some(&(first, _)) = lands.first() else {
                bail!("its hits come too close for a jump (at least {} s apart)", g(POGO_LEAST + POGO_GROUND));
            };
            if t1 - ground > 0.08 {
                // the last landing: the knees give and come back
                let back = (t1 - ground).min(0.25);
                crouch.extend(curve(|u| POGO_KNEES * (PI * u).sin(), ground, ground + back, 6));
            }
            (out.legs.rise, out.legs.crouch) = (dedupe(rise), dedupe(crouch));
            let mut seq = Seq::new();
            if first - t0 > 0.05 {
                seq.push(still(t0, "pump_up"));
            }
            for (a, b) in lands {
                // up on the take-off, dipping on the landing
                seq.push(still(a, "pump_up"));
                seq.push((b, "pump_up".into(), DVec3::new(0.0, 0.0, -POGO_DIP)));
            }
            let seq = increasing(seq);
            ask.free().for_each(|r| out.plays[r as usize] = seq.clone());
        }
        "wotagei" => {
            ask.need(&[false, true])?;
            let ps = e.get("props").and_then(Value::as_object).filter(|p| p.len() == 2);
            let Some((l, r)) = ps.and_then(|p| Some((p.get("L")?, p.get("R")?))) else {
                bail!("needs `props = {{L = \"<prop>\", R = \"<prop>\"}}`: the penlight in each fist");
            };
            if l == r {
                bail!("props: one prop ({}) cannot be in both fists", l.repr());
            }
            let (routine, said) = choice(e, "routine", "arcs");
            let Some((_, places, _)) = ROUTINES.iter().find(|r| r.0 == routine) else {
                let have: Vec<&str> = ROUTINES.iter().map(|r| r.0).collect();
                bail!("routine = {said}: one of {}", have.join(", "));
            };
            let hs = if routine == "punch" { eighths(&ask)? } else { ask.times()? };
            for (right, prop) in [(false, l), (true, r)] {
                let (prop, geom) = ask.prop(prop, &format!("props.{}", side_name(right)))?;
                let hold = gags::hold_of(prop, geom)?;
                let (h, fists) = held.wield(prop, right)?;
                if h.rel.is_none() {
                    // the light up out of the thumb's side, its front (-Y) out
                    let (grip, rel) = stick(fists, right, marks, &hold, DVec3::NEG_Y);
                    (h.grip, h.rel) = (Some(grip), Some(rel));
                }
                (h.right, h.bone) = (Some(right), Some(Bone::Wrist));
                let shape = &h.grip.as_ref().ok_or_else(|| anyhow!("prop {} has no grip", prop.repr()))?.fist.shape;
                for place in *places {
                    let got = moves::resolve(place, right, marks, ask.clear, None)?;
                    let got = Resolved { shape: Some(Shape::Own(shape.clone())), ..got };
                    out.places[right as usize].insert(format!("{place}@{prop}"), got);
                }
                out.plays[right as usize] = wota_seq(routine, right, &hs, t0, t1, prop);
            }
        }
        "whistle" => {
            ask.need(&[hand])?;
            let hs = ask.times()?;
            let mut seq = Seq::new();
            if hs[0] - t0 > 0.05 {
                seq.push(still(t0, "cord")); // its wind-up, unless it starts on a hit
            }
            for (hit, gap) in gaps(&hs, t1) {
                seq.extend([still(hit, "cord_pull"), still(hit + 0.5 * gap, "cord")]);
            }
            out.plays[at] = increasing(seq);
            if !ask.mic[off] {
                out.plays[off] = vec![still(t0, "hip")];
            }
        }
        "bass_face" => {
            let (style, said) = choice(e, "style", "scowl");
            let Some((_, morphs)) = STYLES.iter().find(|s| s.0 == style) else {
                bail!("style = {said}: one of {}", STYLES.iter().map(|s| s.0).collect::<Vec<_>>().join(", "));
            };
            let hs = ask.times()?;
            out.curves = morphs.iter().map(|(m, v)| (m.to_string(), accents(&hs, t1, *v))).collect();
            let mut nod = vec![[r4(t0), 0.0]];
            for (hit, gap) in gaps(&hs, t1) {
                let back = ACCENT_NOD_BACK.min(gap);
                nod.push([r4(hit - 0.04), 0.0]);
                nod.push([r4(hit + ACCENT_NOD_AT.min(0.5 * back)), ACCENT_NOD]);
                nod.push([r4(hit + back), 0.0]);
            }
            nod.push([r4(t1), 0.0]);
            out.body.push((NODS, dedupe(nod)));
            if morphs.iter().any(|m| gags::MOUTH_MORPHS.contains(&m.0)) {
                out.mouth.push((t0, t1));
            }
        }
        _ => bail!("no mosh move {}", name.repr()),
    }
    Ok(out)
}

/// The keys of a face on each hit: up to `v` just before it, held, and back down, or only down to a share of it when the next
/// hit comes before that.
fn accents(hs: &[f64], t1: f64, v: f64) -> Vec<[f64; 2]> {
    let (a, hold, rel) = (ACCENT_ATTACK, ACCENT_HOLD, ACCENT_RELEASE);
    let mut keys: Vec<[f64; 2]> = Vec::new();
    for (i, (hit, gap)) in gaps(hs, t1).enumerate() {
        if keys.last().is_none_or(|k| k[1] == 0.0) {
            keys.push([r4(hit - a), 0.0]);
        }
        keys.push([r4(hit + 0.02), r3(v)]);
        let last = i + 1 == hs.len();
        if last || gap >= hold + rel + a {
            let down = if last { hold + rel } else { (hold + rel).min(gap) };
            keys.push([r4(hit + hold.min(0.5 * gap)), r3(v)]);
            keys.push([r4(hit + down), 0.0]);
        } else {
            keys.push([r4(hit + 0.5 * gap), r3(ACCENT_LOW * v)]);
        }
    }
    dedupe(keys)
}

type Keys = Vec<[f64; 2]>;

/// The crouch keys, the lean keys and the hands' plays of a pound: from the top of its wind-up on t0 down on each hit (an
/// accelerating swing), the body leaning `lean_hit` degrees into the blow and the hips dropping `brace` metres, held on the
/// target while the knees give, then up again as far as the time to the next blow allows, waiting at the top until its
/// down-swing; the lean and the brace follow the share of the way up. `us` are the places' shares of the way up, `of` what
/// their names end with.
fn pound_clock(
    t0: f64,
    t1: f64,
    hs: &[f64],
    us: &[f64],
    of: &str,
    lean_hit: f64,
    brace: f64,
) -> Result<(Keys, Keys, Seq)> {
    let n = us.len() - 1;
    let play = |t: f64, k: usize| (t, format!("pound{k}{of}"), DVec3::ZERO);
    // the step nearest the share u of the way up, rounded up
    let step = |u: f64| ((u * n as f64 - 1e-6).ceil() as usize).min(n);
    // the lean and the hips' drop at the share u of the way up
    let lean_at = |u: f64| r3(lean_hit + (LEAN_TOP - lean_hit) * u);
    let drop_at = |u: f64| r4(brace * (1.0 - u));
    let first = hs[0] - t0;
    if first < 0.15 {
        bail!("its first blow comes {first:.2} s after it starts: start it before the hit (its wind-up)");
    }
    let mut top = step(1.0); // it starts at the top: its wind-up
    let mut seq = vec![play(t0, top)];
    let (mut lean, mut crouch) = (vec![[r4(t0), 0.0]], vec![[r4(t0), 0.0]]);
    lean.push([r4((t0 + 0.12).min(0.5 * (t0 + hs[0]))), lean_at(1.0)]);
    let mut prev_end = t0; // the hands are at the top from its start
    for (i, &hit) in hs.iter().enumerate() {
        let u = us[top];
        let start = (hit - SWING * u.sqrt()).max(prev_end + 0.02);
        if start > prev_end + 0.05 {
            seq.push(play(start, top)); // waits at the top
        }
        lean.push([r4(start), lean_at(u)]);
        crouch.push([r4(start), drop_at(u)]);
        let mut last = start;
        for k in (1..top).rev() {
            // down, faster and faster (keys too close in a short swing left out, the blow's always kept)
            let t = start + (hit - start) * (1.0 - us[k] / u).sqrt();
            if t - last >= 0.02 && hit - t >= 0.02 {
                seq.push(play(t, k));
                last = t;
            }
        }
        seq.push(play(hit, 0));
        lean.push([r4(hit), r3(lean_hit)]);
        crouch.push([r4(hit), r4(brace)]);
        let hold_at = hit + REST;
        let next = hs.get(i + 1).copied();
        let mut rise = f64::INFINITY;
        if let Some(next) = next {
            top = step(((next - hold_at) / FULL).min(1.0).max(LEAST));
            rise = RAISE.min(next - SWING * us[top].sqrt() - hold_at);
            if rise < 0.08 {
                bail!(
                    "its hits at {} and {} s come too close for a blow each (at least {:.2} s apart)",
                    g(hit),
                    g(next),
                    REST + 0.08 + SWING * us[1].sqrt()
                );
            }
        } else if t1 - hit < REST + 0.03 {
            break; // it ends on the blow: the face rests on the target to its end
        }
        if rise > REST + 0.05 {
            // the knees give: the hands come up as much, the face stays down
            crouch.push([r4(hold_at), r4(brace + GIVE)]);
            seq.push((hold_at, format!("pound_give{of}"), DVec3::ZERO));
        } else {
            seq.push(play(hold_at, 0));
        }
        lean.push([r4(hold_at), r3(lean_hit)]);
        if next.is_none() {
            if t1 - hit > GIVE_BACK + 0.05 {
                crouch.push([r4(hit + GIVE_BACK), r4(brace)]);
            }
            break;
        }
        seq.extend((1..=top).map(|k| play(hold_at + rise * us[k] / us[top], k))); // back up
        prev_end = hold_at + rise;
        lean.push([r4(prev_end), lean_at(us[top])]);
        crouch.push([r4(prev_end), drop_at(us[top])]);
    }
    lean.push([r4(t1), 0.0]);
    crouch.push([r4(t1), 0.0]);
    Ok((dedupe(crouch), dedupe(lean), increasing(seq)))
}

/// The plays of a hand in a wotagei routine on the hits.
fn wota_seq(routine: &str, right: bool, hs: &[f64], t0: f64, t1: f64, prop: &str) -> Seq {
    let mut seq = Seq::new();
    let mut play = |t: f64, place: &str, off: DVec3| seq.push((t, format!("{place}@{prop}"), off));
    let o = DVec3::ZERO;
    match routine {
        "arcs" => {
            // a side a beat, the top halfway: both lights to the left first
            let side = |left: bool| if left != right { "wota_side" } else { "wota_over" };
            play(t0, side(true), o);
            for (i, (hit, gap)) in gaps(hs, t1).enumerate() {
                play(hit, side(i % 2 == 0), o);
                play(hit + 0.5 * gap, "wota_top", o);
            }
        }
        "eights" => {
            // half an eight a beat, through its middle on the beat
            play(t0, "wota_eight", o);
            for (i, (hit, gap)) in gaps(hs, t1).enumerate() {
                for j in 0..4 {
                    let ph = PI * (i as f64 + 0.25 * j as f64);
                    let x = r4(side_sign(right) * EIGHT.0 * ph.sin());
                    let off = DVec3::new(x, 0.0, r4(EIGHT.1 * (2.0 * ph).sin()));
                    play(hit + 0.25 * j as f64 * gap, "wota_eight", off);
                }
            }
        }
        "punch" => {
            // in turns, the left first
            play(t0, "wota_pull", o);
            for (i, hit) in hs.iter().enumerate() {
                play(*hit, if (i % 2 == 0) != right { "wota_punch" } else { "wota_pull" }, o);
            }
        }
        _ => {
            // a turn every two beats, the right half a turn behind
            let k0 = 2 * right as usize;
            play(t0, RING[k0], o);
            for (i, (hit, gap)) in gaps(hs, t1).enumerate() {
                for j in 0..2 {
                    play(hit + 0.5 * j as f64 * gap, RING[(k0 + 2 * i + j) % 4], o);
                }
            }
        }
    }
    increasing(seq)
}

/// The hands a mosh entry plays (the hand checks hold its hands at these places; `mic` the hands that stay at the mic).
pub fn rows(e: &Table, mic: [bool; 2]) -> Vec<Row> {
    let hand = gags::is_right(e);
    let row = |right: bool, places: &[&str], mirrored: bool| -> Row {
        (right, places.iter().map(|p| p.to_string()).collect(), mirrored)
    };
    let free = |place: &str, mirrored: bool| {
        [false, true].iter().filter(|r| !mic[**r as usize]).map(|r| row(*r, &[place], mirrored)).collect()
    };
    match e.get("name").and_then(Value::as_str).unwrap_or("") {
        "pound" => vec![row(hand, &["pound"], false), row(!hand, &["pound"], false)],
        // each hand on its own hip, kept off the body as it is there: not a mirror image
        "headbang" if e.get("hands").is_some_and(|h| h == "hips") => free("hip", false),
        "pogo" => free("pump_up", true),
        "wotagei" => {
            let routine = e.get("routine").and_then(Value::as_str).unwrap_or("arcs");
            let r = ROUTINES.iter().find(|r| r.0 == routine).unwrap_or(&ROUTINES[0]);
            [false, true].map(|right| row(right, r.1, r.2)).to_vec()
        }
        "whistle" => {
            let mut out = vec![row(hand, &["cord", "cord_pull"], false)];
            if !mic[!hand as usize] {
                out.push(row(!hand, &["hip"], false));
            }
            out
        }
        _ => Vec::new(),
    }
}
