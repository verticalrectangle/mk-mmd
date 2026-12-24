//! Gag moves: the cartoon routines of a kids' show in the moves library. Their hand places, finger shapes, poles and aims
//! stand beside the library's own tables ([`crate::moves`]), and `compile` plays them as it plays the others (their hands
//! travel, rest, stay natural and keep off the body the same way):
//! - `yawn`: a big stretch, both fists up high and then the arms opening out wide, the mouth opening slowly and closing (the
//!   eyes shut). With `prop` (a pillow: `use.anchor` `hug`, the middle of its back, and `use.rest` `hold_L` / `hold_R`, its
//!   two ends) it is hugged to the chest instead, a palm on each end;
//! - `chomp`: a held prop (`use.grip` `hold`, `use.bite` `bite1`, `bite2` ...) brought to the mouth and bitten on each hit:
//!   bite k's point at the lips on the k-th hit of every chomp with that prop, the mouth wide open as it comes and shut on the
//!   hit, chewing after; the prop's property `bite<k>` is set to that clip second, so its bite mark carves in then;
//! - `brush`: a held toothbrush (`use.anchor` `brush`: the middle of the bristles' tips and the way they face) on the teeth,
//!   scrubbing side to side on the beats;
//! - `run_in_place`: the knees coming up in turn on each beat and halfway between (a walk of stride 0), the fists pumping
//!   opposite them;
//! - `wag`: a scolding finger wagging out on the beats and in between, the other hand on the hip;
//! - `bounce`: the knees pump on the hits, the fists dip with them, and on each accent (default: the downbeats) both fists
//!   punch up with a little jump;
//! - `chores`: mimed loops: `sweep`, `stir` or `water`.
//!
//! A held prop rides the fist of the hand that holds it, the grip's middle in the fist's hole ([`fist`]) and its axis (toward
//! the business end) out of the fist's thumb side. Where along the span the fist closes depends on the move; one grip per
//! prop: the first move that holds it sets how it sits in the fist, and every place of it is solved with that grip ([`fit`]).
//! A hugged prop rides the chest instead.
//!
//! Everything is in the character's frame (x its left, y behind it, z up, metres from its root), the places written for the
//! left hand and mirrored for the right. Positions grade B (1e-9 m), choices and times grade A.

use crate::fingers::{self, INDEX, LITTLE, MIDDLE, RING};
use crate::moves::{self, Clear, HELD, Hands, Marks, Move, Prop, Resolved, Shape, Twitch, Written};
use crate::nums::{Table, float, float_or, full, square, unit_or, vec3_at};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use serde_json::{Value, json};
use std::collections::BTreeMap;

type V = [f64; 3];

// ------------------------------------------------------------------------------------------------ the tables
/// place: (direction from the arm joint for the left hand, x mirrored for the right; share of the reach)
pub const OUT: &[(&str, V, f64)] = &[
    ("stretch", [0.28, 0.12, 1.0], 0.97),     // the yawn's stretch: the fists up high, a little out and back
    ("stretch_out", [1.0, 0.12, 0.38], 0.96), // ... then the arms open out wide, a little up and back
    ("pump_up", [0.16, -0.22, 1.0], 0.92),    // a fist punched up on an accent
    ("water", [0.45, -0.6, -0.7], 0.92),      // a watering can held out in front at the side, at the waist
    ("water_tilt", [0.45, -0.6, -0.7], 0.92),
];
/// A mimed fist round a handle: where the handle points out of its thumb side, for the left hand: the ways a fist holds one
/// there with the hand continuing its forearm and the arm's twists in range.
pub const AIM: &[(&str, V)] = &[
    ("water", [0.1, -0.2, 0.97]),       // a watering can's handle, held out low ...
    ("water_tilt", [0.1, -0.75, 0.65]), // ... the fist tipped forward 40 degrees: the spout dips
    ("stir", [0.0, 0.17, 0.98]),        // a spoon, its bowl down in the other hand's bowl
    ("sweep_hi", [0.3, 0.17, 0.94]),    // a broom handle, both thumbs up it: down to its head at the low hand's
    ("sweep_lo", [-0.3, 0.17, 0.94]),   // side (the high hand's place mirrors with the hand that holds high)
];
/// Places that hold the elbow their own way: its pole from the arm joint, (out, behind, below).
pub const POLES: &[(&str, V)] = &[
    ("pump_back", [0.25, 0.5, 0.15]), // a fist swung back by the hip: the elbow back
    ("club", [0.4, 0.05, 0.35]),      // fists before the chest: the elbows down at the sides
    ("pump_fwd", [0.35, 0.05, 0.35]),
    ("wag_out", [0.15, -0.3, 0.45]), // a finger raised by the face: the elbow under it, so the forearm stands upright
    ("wag_in", [0.15, -0.3, 0.45]),
];
/// Finger shapes of the gag places.
pub const SHAPES: &[(&str, &str)] = &[
    // a palm spread on a soft pillow, the fingers curving round it
    (
        "pillow",
        r#"{"index": [10, 12, 8], "middle": [10, 12, 8], "ring": [12, 14, 8], "little": [14, 16, 10], "thumb": [10, 10, 5], "spread": 10}"#,
    ),
    // cupped under a bowl
    (
        "bowl",
        r#"{"index": [30, 30, 20], "middle": [30, 30, 20], "ring": [32, 32, 20], "little": [34, 34, 22], "thumb": [20, 15, 10], "spread": -4}"#,
    ),
];
/// How far along the hand a shape reaches and half how thick it is.
pub const BOX: &[(&str, f64, f64)] = &[("pillow", 1.0, 0.012), ("bowl", 0.85, 0.02)];
pub const STRAIGHT: &[(&str, f64)] = &[];
/// The curl (degrees per joint) a held fist starts from, scaled within a range to close round the handle ([`fist`]).
const FIST: [f64; 3] = [35.0, 50.0, 35.0];
const FIST_SCALE: (f64, f64) = (0.25, 2.2);
/// The thumb's curl round a handle.
const FIST_THUMB: [f64; 3] = [20.0, 25.0, 20.0];
/// A held place keeps its wrist this share of `reach` from the shoulder.
const GRIP_REACH: f64 = 0.88;
/// The halvings that look for the furthest grip still in that reach.
const GRIP_ROUNDS: usize = 6;
/// m: the fist stays this far from the last bite's point (the teeth).
const BITE_ROOM: f64 = 0.07;
/// m: a bite's point this far behind the lips (between the teeth), and the bristles' tips (on the teeth).
const LIP_INSET: f64 = 0.008;
const BRUSH_INSET: f64 = 0.002;
/// m: the lips are where the face first comes this close from the front.
const LIP_MARGIN: f64 = 0.003;
/// A chomp's prop from the mouth toward the fist, and a toothbrush from the teeth (left hand; x mirrored).
const CHOMP_DIR: V = [0.5, -0.55, -0.55];
const BRUSH_DIR: V = [0.7, -0.55, -0.35];
/// A toothbrush is held this share of `reach` from the bristles (down its handle).
const BRUSH_GRIP: f64 = 0.72;
/// Degrees a chomp's prop tips down about the fist before a bite and after.
const READY_TILT: f64 = 20.0;
/// m: a hugged pillow's back this far off the body, its top this far below the mouth (under the chin).
const HUG_GAP: f64 = 0.012;
const HUG_DROP: f64 = 0.06;
/// m: the palm's skin from the wrist bone's axis, toward the palm.
const PALM: f64 = 0.012;
/// run_in_place: the feet rise this share of `reach`; the hips dip (m); the body leans (degrees).
const RUN_LIFT: f64 = 0.5;
const RUN_DIP: f64 = 0.02;
const RUN_LEAN: f64 = 7.0;
/// The knees' pump (m, s), the fists' dip with it (m), how long the fists stay up after an accent (s).
const BOUNCE_DEPTH: f64 = 0.045;
const BOUNCE_ATTACK: f64 = 0.05;
const BOUNCE_DECAY: f64 = 0.18;
const BOUNCE_DIP: f64 = 0.035;
const BOUNCE_UP: f64 = 0.3;
/// An accent's hop: m, s, the knees giving on the landing (m), the legs' tuck in the air (m), and the least time from a
/// landing to the next take-off (s).
const JUMP_HEIGHT: f64 = 0.07;
const JUMP_FLIGHT: f64 = 0.3;
const JUMP_LAND: f64 = 0.04;
const JUMP_TUCK: f64 = 0.07;
const JUMP_BACK: f64 = 0.03;
const JUMP_AGAIN: f64 = 0.25;
/// s: the least time between two bites (the mouth opens and shuts).
const CHOMP_GAP: f64 = 0.25;
/// m: a toothbrush's scrub each way from the middle of the teeth.
const SCRUB: f64 = 0.02;
/// m: how far the high and the low fist sweep each way.
const SWEEP_HI: f64 = 0.025;
const SWEEP_LO: f64 = 0.06;
/// m: the radius of a stirring fist's circle.
const STIR: f64 = 0.04;
const CHORES: [&str; 3] = ["sweep", "stir", "water"];
/// The vowels lip sync keys: a move that has them has the mouth.
pub const MOUTH_MORPHS: [&str; 5] = ["a", "i", "u", "e", "o"];

const GAG: Move = Move { hand: Hands::Gag, ..Move::NONE };

pub const MOVES: &[(&str, Move)] = &[
    ("yawn", Move { both: true, prop: Prop::May, mirror: true, body: [-9.0, 0.0, 0.0, 12.0, 0.0, 0.0], ..GAG }),
    (
        "chomp",
        Move {
            prop: Prop::Need,
            hits: true,
            body: [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            face: &[("smile_eyes", 0.5)],
            ..GAG
        },
    ),
    (
        "brush",
        Move {
            prop: Prop::Need,
            hits: true,
            body: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            face: &[("i", 0.7), ("smile_eyes", 0.3)],
            ..GAG
        },
    ),
    (
        "run_in_place",
        Move {
            both: true,
            hits: true,
            body: [RUN_LEAN, 0.0, 0.0, 0.0, 0.0, 0.0],
            face: &[("cheerful", 0.4), ("mouth_smile", 0.4)],
            ..GAG
        },
    ),
    (
        "wag",
        Move {
            hits: true,
            mirror: true,
            body: [4.0, 0.0, 0.0, 7.0, 0.0, 0.0],
            face: &[("jito", 0.6), ("mouth_down", 0.5), ("angry", 0.25)],
            ..GAG
        },
    ),
    (
        "wink_point",
        Move {
            hand: Hands::Places(&[("point", 0.0)]),
            mirror: true,
            wink: true,
            body: [7.0, 0.0, 0.0, 9.0, 0.0, 0.0],
            twitch: Some(Twitch { deg: 7.0, axis: [1.0, 0.0, 0.0], dur: 0.3 }),
            face: &[("mouth_smile", 0.7)],
            ..Move::NONE
        },
    ),
    (
        "bounce",
        Move {
            both: true,
            hits: true,
            accents: true,
            body: [4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            face: &[("cheerful", 0.5), ("mouth_smile", 0.5)],
            ..GAG
        },
    ),
    (
        "chores",
        Move { hits: true, chore: true, body: [8.0, 0.0, 0.0, 0.0, 0.0, 0.0], face: &[("calm", 0.3)], ..GAG },
    ),
];

pub const PLACES: &[&str] = &[
    "stretch",
    "stretch_out",
    "pump_up",
    "club",
    "pump_fwd",
    "pump_back",
    "wag_out",
    "wag_in",
    "sweep_hi",
    "sweep_lo",
    "stir",
    "bowl",
    "water",
    "water_tilt",
];

/// The gag place `name` (one of [`PLACES`]) for a hand as written, in the character's frame.
pub fn place(name: &str, right: bool, marks: &Marks) -> Written {
    let s = side_sign(right);
    let v = DVec3::new;
    let reach = marks.reach;
    let out = || {
        let (_, d, share) = OUT.iter().find(|o| o.0 == name).expect("an outstretched place");
        let d = unit_or(DVec3::from(*d));
        marks.arm[right as usize] + share * reach * v(s * d.x, d.y, d.z)
    };
    let by = |x, y, z| marks.chest + reach * v(x, y, z);
    let (into, lens) = (v(-s, 0.0, 0.0), v(0.0, -1.0, 0.0));
    let (at, dir, palm, shape) = match name {
        "stretch" => (out(), v(s * 0.12, 0.25, 1.0), lens, "fist"),
        "stretch_out" => (out(), v(s, 0.15, 0.3), v(0.0, -1.0, 0.3), "open"),
        "pump_up" => (out(), v(s * 0.08, -0.12, 1.0), lens, "fist"),
        "club" => (by(s * 0.30, -0.62, 0.22), v(-s * 0.35, -0.75, 0.55), into, "fist"),
        "pump_fwd" => (by(s * 0.20, -0.58, 0.18), v(-s * 0.4, -0.7, 0.6), into, "fist"),
        "pump_back" => (by(s * 0.50, 0.32, -0.33), v(s * 0.05, -0.45, -0.89), into, "fist"),
        // beside the face, the forearm upright under it: the index up, tipped out and in, the palm to the lens
        "wag_out" => (marks.eye + reach * v(s * 0.40, -0.30, -0.30), v(s * 0.42, 0.0, 0.91), lens, "point"),
        "wag_in" => (marks.eye + reach * v(s * 0.40, -0.30, -0.30), v(-s * 0.42, 0.0, 0.91), lens, "point"),
        "sweep_hi" => (by(-s * 0.06, -0.40, 0.12), v(0.0, -0.5, -0.8), into, "curled"),
        "sweep_lo" => (by(s * 0.18, -0.46, -0.24), v(0.0, -0.6, -0.8), into, "curled"),
        "stir" => (by(s * 0.06, -0.50, -0.05), v(-s * 0.3, -0.8, -0.4), into, "curled"),
        "bowl" => (by(s * 0.12, -0.42, -0.22), v(-s * 0.5, -0.85, 0.0), DVec3::Z, "bowl"),
        "water" => (out(), v(s * 0.2, -0.6, -0.75), into, "curled"),
        "water_tilt" => (out(), v(s * 0.2, -0.75, -0.6), into, "curled"),
        _ => panic!("no gag place {name}"),
    };
    Written { at, dir, palm, shape }
}

pub(crate) fn side_sign(right: bool) -> f64 {
    if right { -1.0 } else { 1.0 }
}

pub(crate) fn side_name(right: bool) -> &'static str {
    if right { "R" } else { "L" }
}

// ---------------------------------------------------------------------------------------------- a held fist
/// A fist closed round a handle.
#[derive(Clone, Debug)]
pub struct Fist {
    /// The finger table.
    pub shape: Value,
    /// The handle's axis in the left hand's own frame (x along the hand, y its palm, z its little finger's side).
    pub hole: DVec3,
}

/// The fists closed so far, by their handle's radius to a tenth of a millimetre: one hand's.
#[derive(Clone, Debug, Default)]
pub struct Fists(Vec<(f64, Fist)>);

impl Fists {
    fn of(&mut self, marks: &Marks, radius: f64) -> Fist {
        let key = np::py_round(radius, 4);
        if let Some(f) = self.0.iter().find(|f| f.0 == key) {
            return f.1.clone();
        }
        let f = fist(marks, radius);
        self.0.push((key, f.clone()));
        f
    }
}

/// The member's left hand closed round a handle `radius` m thick: the curl of `FIST` scaled until the middle finger's inner
/// skin lies on the handle, the circle its joints and tip curl round fitted in their plane; the hole's centre at the middle of
/// the four fingers' spread.
pub fn fist(marks: &Marks, radius: f64) -> Fist {
    let hand = &marks.fingers;
    let mid = &hand.points[MIDDLE];
    let long: f64 = mid.windows(2).map(|p| (p[1] - p[0]).length()).sum();
    let skin = hand.radii[MIDDLE].filter(|r| *r != 0.0).unwrap_or(fingers::RADIUS * long);
    let palm = unit_or(hand.palm);
    let mut best = (f64::INFINITY, 0.0, DVec3::ZERO);
    for k in np::linspace(FIST_SCALE.0, FIST_SCALE.1, 40) {
        let (centre, r) = moves::circle_through(&fingers::posed(mid, palm, &FIST.map(|a| (a * k).min(110.0))));
        let err = ((r - skin) - radius).abs();
        if err < best.0 {
            best = (err, k, centre);
        }
    }
    let (_, k, centre) = best;
    let curl = FIST.map(|a| np::py_round((a * k).min(110.0), 1));
    let four = [INDEX, MIDDLE, RING, LITTLE];
    let bases: Vec<f64> = four.iter().filter_map(|f| hand.points[*f].first()).map(|p| p.z).collect();
    Fist {
        shape: json!({"index": curl, "middle": curl, "ring": curl, "little": curl, "thumb": FIST_THUMB}),
        hole: DVec3::new(centre.x, centre.y, bases.iter().sum::<f64>() / bases.len() as f64),
    }
}

// --------------------------------------------------------------------------------------------- prop geometry
fn point(t: &Table, key: &str, k: f64, prop: &str) -> Result<DVec3> {
    Ok(vec3_at(t, key).map_err(|e| anyhow!("prop {}: {e}", prop.repr()))? * k)
}

fn scale_of(geom: &Table) -> Result<f64> {
    float_or(geom, "scale", 1.0)
}

/// The rows of a card's `use.<kind>`.
fn uses<'a>(geom: &'a Table, kind: &str) -> impl Iterator<Item = &'a Table> {
    let rows = full(geom, "use").and_then(|u| u.get(kind)).and_then(Value::as_array);
    rows.into_iter().flatten().filter_map(Value::as_object)
}

/// The grip span of a held prop, scaled to it.
#[derive(Clone, Debug)]
pub struct Hold {
    pub centre: DVec3,
    /// Unit, toward the business end (a carrot's tip, a toothbrush's head, a can's spout).
    pub axis: DVec3,
    pub length: f64,
    pub radius: f64,
    /// The radius at the business end.
    pub radius_tip: Option<f64>,
    /// (m from the business end, radius).
    pub profile: Vec<[f64; 2]>,
}

/// The grip span a card's `use.grip` `hold` (type "hold") gives.
pub fn hold_of(prop: &str, geom: &Table) -> Result<Hold> {
    let k = scale_of(geom)?;
    let is = |g: &&Table, key: &str, or: bool| g.get(key).map_or(or, |v| v == "hold");
    let Some(grip) = uses(geom, "grip").find(|g| is(g, "name", false) && is(g, "type", true)) else {
        bail!(
            "prop {} has no use.grip `hold` (type \"hold\": center, axis, length, radius) for a fist",
            prop.repr()
        );
    };
    if !grip.contains_key("center") || !grip.contains_key("axis") {
        bail!("prop {}: its use.grip `hold` needs a center and an axis", prop.repr());
    }
    let mut profile = Vec::new();
    for row in full(grip, "profile").and_then(Value::as_array).into_iter().flatten() {
        match row.as_array().map(Vec::as_slice) {
            Some([s, r]) => profile.push([float(s)? * k, float(r)? * k]),
            _ => bail!("prop {}: its use.grip `hold` profile is [[s, r], ...]", prop.repr()),
        }
    }
    profile.sort_by(by_rows);
    Ok(Hold {
        centre: point(grip, "center", k, prop)?,
        axis: unit_or(point(grip, "axis", 1.0, prop)?),
        length: float_or(grip, "length", 0.0)? * k,
        radius: float_or(grip, "radius", 0.015)? * k,
        radius_tip: crate::nums::have(grip, "radius_tip").map(float).transpose()?.map(|r| r * k),
        profile,
    })
}

fn by_rows(a: &[f64; 2], b: &[f64; 2]) -> std::cmp::Ordering {
    a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]))
}

impl Hold {
    /// The handle's radius `s` m from the business end.
    pub fn radius_at(&self, s: f64) -> f64 {
        if !self.profile.is_empty() {
            let (ss, rr): (Vec<f64>, Vec<f64>) = self.profile.iter().map(|p| (p[0], p[1])).unzip();
            return np::interp1(s, &ss, &rr);
        }
        match self.radius_tip {
            Some(tip) if self.length > 1e-6 => tip + (s / self.length).clamp(0.0, 1.0) * (self.radius - tip),
            _ => self.radius,
        }
    }

    /// The point `s` m along the span from its business end, in the prop's frame.
    pub fn at(&self, s: f64) -> DVec3 {
        self.centre + self.axis * (0.5 * self.length - s)
    }
}

/// A named row of a card's `use.<kind>` and the prop's scale.
pub(crate) fn anchor<'a>(prop: &str, geom: &'a Table, name: &str, kind: &str) -> Result<(&'a Table, f64)> {
    match uses(geom, kind).find(|a| a.get("name").is_some_and(|n| n == name)) {
        Some(a) => Ok((a, scale_of(geom)?)),
        None => bail!("prop {} has no use.{kind} `{name}`", prop.repr()),
    }
}

/// The way a row says it faces, a unit vector.
pub(crate) fn facing(prop: &str, row: &Table, key: &str, default: V) -> Result<DVec3> {
    Ok(unit_or(if row.contains_key(key) { point(row, key, 1.0, prop)? } else { default.into() }))
}

/// A prop's bites in order (where the k-th is bitten, the property it sets), scaled.
pub fn bites_of(prop: &str, geom: &Table) -> Result<Vec<(DVec3, String)>> {
    let k = scale_of(geom)?;
    let mut out = Vec::new();
    for b in uses(geom, "bite") {
        let name = b.get("name").and_then(Value::as_str).unwrap_or("");
        let Some(n) = name.strip_prefix("bite").and_then(|n| n.parse::<usize>().ok()) else { continue };
        if b.contains_key("point") {
            let key = b.get("prop").map_or(name.to_string(), |p| p.as_str().map_or_else(|| p.repr(), str::to_string));
            out.push((n, point(b, "point", k, prop)?, key));
        }
    }
    if out.is_empty() {
        bail!("prop {} has no use.bite points (bite1, bite2 ...) to chomp", prop.repr());
    }
    out.sort_by_key(|b| b.0);
    if out.iter().enumerate().any(|(i, b)| b.0 != i + 1) {
        bail!("prop {}: its use.bite points are not bite1, bite2 ... in a row", prop.repr());
    }
    Ok(out.into_iter().map(|(_, p, key)| (p, key)).collect())
}

/// The rotation whose columns are the unit `a`, `b` made square to it, and their cross: a hand's frame from its direction
/// and its palm.
pub(crate) fn frame(a: DVec3, b: DVec3) -> DMat3 {
    let a = unit_or(a);
    let b = unit_or(square(b, a));
    DMat3::from_cols(a, b, a.cross(b))
}

/// The rotation that turns the prop's own `a` onto `a_to` and its `b` as near onto `b_to` as square to it.
pub fn turned(a: DVec3, b: DVec3, a_to: DVec3, b_to: DVec3) -> DMat3 {
    frame(a_to, b_to) * frame(a, b).transpose()
}

// --------------------------------------------------------------------------------------------------- holding
/// Where the lips are: the first point coming in from 15 cm in front of the mouth landmark that is within `LIP_MARGIN` of the
/// face (`clear`), else the mouth landmark itself (no body to measure).
pub fn lips(marks: &Marks, clear: Option<&Clear>) -> DVec3 {
    let Some(clear) = clear else { return marks.mouth };
    let path = moves::line(marks.mouth, DVec3::NEG_Y);
    path(moves::sweep(&path, |w| [w], clear, LIP_MARGIN, 0.15, 0.002))
}

/// A fist closed on a grip span.
#[derive(Clone, Debug)]
pub struct Grip {
    pub fist: Fist,
    /// The point of the prop's axis it holds and the axis, in the prop's frame.
    pub at: DVec3,
    pub axis: DVec3,
}

impl Grip {
    /// The fist closed on the span `s` m from its business end.
    pub(crate) fn new(fists: &mut Fists, marks: &Marks, hold: &Hold, s: f64) -> Grip {
        Grip { fist: fists.of(marks, hold.radius_at(s)), at: hold.at(s), axis: hold.axis }
    }
}

/// How a prop sits in the hand that holds it: its rotation and origin in the hand's frame.
pub type Rel = (DMat3, DVec3);

/// A held place.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub at: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
    /// The prop's.
    pub rot: DMat3,
    pub origin: DVec3,
    pub fore: DVec3,
    pub pole: Option<DVec3>,
}

impl Held {
    /// How the prop sits in the hand's frame.
    pub(crate) fn rel(&self) -> Rel {
        let h = frame(self.dir, self.palm).transpose();
        (h * self.rot, h * (self.origin - self.at))
    }

    pub(crate) fn resolved(&self, shape: Shape) -> Resolved {
        resolved(self.at, self.dir, self.palm, self.fore, self.pole, shape)
    }
}

/// A solved held place as a place made natural.
pub(crate) fn resolved(at: DVec3, dir: DVec3, palm: DVec3, fore: DVec3, pole: Option<DVec3>, shape: Shape) -> Resolved {
    Resolved {
        at,
        dir: unit_or(dir),
        palm: unit_or(palm),
        shape: Some(shape),
        moved: 0.0,
        bend: moves::bend(dir, fore),
        pole,
    }
}

/// How a prop is turned about its axis.
#[derive(Clone, Copy, Debug)]
pub enum Turn {
    /// Its own vector, the way it should face: the hand continues its forearm as far as the fist allows.
    Roll(DVec3, DVec3),
    /// It sits in the fist as a first hold set it.
    Set(Rel),
}

/// The hand holding a prop so that its point `part` (prop frame) is at `target` (character frame), the grip's axis along `m`
/// out of the fist's thumb side. Each round solves the arm's elbow afresh from `pole` (a point: the elbow of the place before,
/// so a swing keyed place by place keeps its elbow) while that keeps its twists in range, else from the pose stage's own; the
/// wrist is moved until the part is on its target.
#[allow(clippy::too_many_arguments)]
pub fn fit(
    right: bool,
    marks: &Marks,
    target: DVec3,
    part: DVec3,
    m: DVec3,
    grip: &Grip,
    turn: Turn,
    pole: Option<DVec3>,
) -> Held {
    let m = unit_or(m);
    let own = match turn {
        Turn::Roll(own, to) => Some(turned(grip.axis, own, m, to)),
        Turn::Set(_) => None,
    };
    let mut at = target - own.map_or_else(|| m * (part - grip.at).length(), |r| r * (part - grip.at));
    let pose = |at: DVec3, d: DVec3, p: DVec3| match (turn, own) {
        (Turn::Set((rot, off)), _) => {
            let h = frame(d, p);
            (h * rot, at + h * off)
        }
        (_, own) => {
            let r = own.unwrap_or(DMat3::IDENTITY);
            (r, at + moves::off(grip.fist.hole, d, p, right) - r * grip.at)
        }
    };
    let mut start = pole;
    let mut arm;
    let mut rounds = 0;
    loop {
        arm = moves::arm_for(right, marks, at, &|f| moves::aimed(right, f, m), start, HELD, None, [None; 2]);
        start = start.and(arm.pole);
        let (rot, origin) = pose(at, arm.dir, arm.palm);
        let miss = target - (origin + rot * part);
        at += miss;
        rounds += 1;
        if rounds == 8 || miss.length() < 1e-5 {
            break;
        }
    }
    let (rot, origin) = pose(at, arm.dir, arm.palm);
    let fore = moves::forearm(right, marks, at, arm.pole);
    Held { at, dir: arm.dir, palm: arm.palm, rot, origin, fore, pole: arm.pole }
}

/// The unit `m` turned `deg` degrees up toward +z about the horizontal square to it (negative: down).
fn tilted(m: DVec3, deg: f64) -> DVec3 {
    let up = square(DVec3::Z, m);
    if up.length() < 1e-6 {
        return m;
    }
    let (s, c) = deg.to_radians().sin_cos();
    unit_or(m * c + unit_or(up) * s)
}

/// What carries a held prop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bone {
    Wrist,
    Chest,
}

/// A held prop: how it is held, set by the first move that holds it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Holding {
    pub right: Option<bool>,
    pub bone: Option<Bone>,
    pub grip: Option<Grip>,
    pub rel: Option<Rel>,
    /// A hugged prop's rotation and origin in the character's frame.
    pub pose: Option<Rel>,
    /// Where a mallet's lower fist holds it, and the targets it pounds.
    pub low: Option<f64>,
    pub pounds: Vec<Option<[f64; 3]>>,
}

/// The props a member's gag and mosh moves hold.
#[derive(Clone, Debug, Default)]
pub struct Grips {
    held: Vec<(String, Holding)>,
    fists: Fists,
}

impl Grips {
    pub(crate) fn of(&mut self, prop: &str) -> (&mut Holding, &mut Fists) {
        let at = self.held.iter().position(|h| h.0 == prop).unwrap_or_else(|| {
            self.held.push((prop.to_string(), Holding::default()));
            self.held.len() - 1
        });
        (&mut self.held[at].1, &mut self.fists)
    }

    /// The prop taken in a hand: refused when another move has it elsewhere.
    pub(crate) fn wield(&mut self, prop: &str, right: bool) -> Result<(&mut Holding, &mut Fists)> {
        let (h, fists) = self.of(prop);
        if h.right.is_some_and(|r| r != right) || h.bone == Some(Bone::Chest) {
            let place = h.right.map_or("to the chest".into(), |r| format!("in the {} hand", side_name(r)));
            bail!("prop {} is held {place} by another move", prop.repr());
        }
        Ok((h, fists))
    }
}

/// The places of a chomp of `prop`: `bite<k>@<prop>` (bite k's point between the lips) and `ready<k>@<prop>` (the prop tipped
/// down about the fist from there: before the bite and while chewing) for each bite number in `ks`. The prop lies along
/// `CHOMP_DIR` from the mouth to the fist, its front (-Y) to the lens; the fist holds the grip span as far from the business
/// end as still brings the first bite to the lips with the wrist in reach, and `BITE_ROOM` past the deepest of the prop's
/// `total` bites (every chomp's), else as near the business end as that room allows.
#[allow(clippy::too_many_arguments)]
fn chomp_places(
    prop: &str,
    geom: &Table,
    right: bool,
    marks: &Marks,
    clear: Option<&Clear>,
    ks: &[usize],
    (held, fists): (&mut Holding, &mut Fists),
    total: usize,
) -> Result<BTreeMap<String, Resolved>> {
    let s = side_sign(right);
    let hold = hold_of(prop, geom)?;
    let pts = bites_of(prop, geom)?;
    let total = total.max(ks.iter().copied().max().unwrap_or(0));
    if total > pts.len() {
        bail!("prop {} has {} bites (use.bite) and is chomped {total} times", prop.repr(), pts.len());
    }
    let lip = lips(marks, clear) + DVec3::new(0.0, LIP_INSET, 0.0);
    let m = -unit_or(DVec3::new(s * CHOMP_DIR[0], CHOMP_DIR[1], CHOMP_DIR[2])); // from the fist to the mouth
    let front = Turn::Roll(DVec3::NEG_Y, DVec3::NEG_Y); // its front to the lens
    if held.grip.is_none() {
        let along = |p: DVec3| (p - hold.centre).dot(hold.axis);
        let deepest = pts[..total].iter().map(|p| along(p.0)).fold(f64::INFINITY, f64::min);
        // the nearest the bites allow
        let mut lo = (0.5 * hold.length - deepest + BITE_ROOM).max(0.0).min(hold.length);
        if along(hold.at(lo)) > deepest - BITE_ROOM + 1e-6 {
            bail!("prop {}: its grip span leaves no room for a fist {} m from its bites", prop.repr(), g(BITE_ROOM));
        }
        let mut reaches = |sv: f64| {
            let grip = Grip::new(fists, marks, &hold, sv);
            let w = fit(right, marks, lip, pts[0].0, m, &grip, front, None).at;
            (w - marks.arm[right as usize]).length() <= GRIP_REACH * marks.reach
        };
        let mut hi = hold.length;
        if reaches(hi) {
            lo = hi; // held at the far end of the span, still in reach
        } else if reaches(lo) {
            for _ in 0..GRIP_ROUNDS {
                let mid = 0.5 * (lo + hi);
                if reaches(mid) { lo = mid } else { hi = mid }
            }
        }
        held.grip = Some(Grip::new(fists, marks, &hold, lo));
    }
    let grip = held.grip.as_ref().unwrap();
    let shape = || Shape::Own(grip.fist.shape.clone());
    let mut order = ks.to_vec();
    order.sort_unstable();
    order.dedup();
    let mut out = BTreeMap::new();
    for b in order {
        let part = pts[b - 1].0;
        let bite = fit(right, marks, lip, part, m, grip, held.rel.map_or(front, Turn::Set), None);
        let rel = *held.rel.get_or_insert_with(|| bite.rel()); // the first hold sets how it sits in the fist
        out.insert(format!("bite{b}@{prop}"), bite.resolved(shape()));
        // tipped down about the fist: away from the mouth
        let hole = bite.at + moves::off(grip.fist.hole, bite.dir, bite.palm, right);
        let tip = tilted(m, -READY_TILT);
        let ready = fit(right, marks, hole + tip * (lip - hole).length(), part, tip, grip, Turn::Set(rel), None);
        out.insert(format!("ready{b}@{prop}"), ready.resolved(shape()));
    }
    Ok(out)
}

/// The place `brush@<prop>` of a held toothbrush: its bristles' middle on the teeth, facing them, the brush along `BRUSH_DIR`
/// from the teeth to the fist, the fist on the grip span where it is nearest `BRUSH_GRIP` of the reach from the bristles (a
/// giant toothbrush is held down its handle, its hand clear of the face).
fn brush_place(
    prop: &str,
    geom: &Table,
    right: bool,
    marks: &Marks,
    clear: Option<&Clear>,
    (held, fists): (&mut Holding, &mut Fists),
) -> Result<Resolved> {
    let hold = hold_of(prop, geom)?;
    let (a, k) = anchor(prop, geom, "brush", "anchor")?;
    let (part, face) = (point(a, "point", k, prop)?, facing(prop, a, "dir", [0.0, -1.0, 0.0])?);
    let target = lips(marks, clear) + DVec3::new(0.0, BRUSH_INSET, 0.0);
    let m = -unit_or(DVec3::new(side_sign(right) * BRUSH_DIR[0], BRUSH_DIR[1], BRUSH_DIR[2]));
    let grip = held.grip.get_or_insert_with(|| {
        let want = BRUSH_GRIP * marks.reach;
        let off = |s: f64| ((part - hold.at(s)).length() - want).abs();
        let span = np::linspace(0.0, hold.length, ((hold.length / 0.005) as usize).max(1) + 1);
        let s = span.into_iter().reduce(|a, b| if off(b) < off(a) { b } else { a }).unwrap();
        Grip::new(fists, marks, &hold, s)
    });
    let turn = held.rel.map_or(Turn::Roll(face, DVec3::Y), Turn::Set);
    let got = fit(right, marks, target, part, m, grip, turn, None);
    held.rel.get_or_insert_with(|| got.rel());
    Ok(got.resolved(Shape::Own(grip.fist.shape.clone())))
}

/// (rotation, origin) of a hugged prop (a pillow): upright, its front (`use.anchor` `hug`'s dir) ahead, the middle of its back
/// (`hug`'s point) on the body's midline, its top `HUG_DROP` under the mouth and its back `HUG_GAP` off the body and clothes
/// (`clear`; without one, a fifth of the reach in front of the chest).
pub fn hug_pose(prop: &str, geom: &Table, marks: &Marks, clear: Option<&Clear>) -> Result<Rel> {
    let (a, k) = anchor(prop, geom, "hug", "anchor")?;
    let (hug, front) = (point(a, "point", k, prop)?, facing(prop, a, "dir", [0.0, -1.0, 0.0])?);
    let r = turned(front, DVec3::Z, DVec3::NEG_Y, DVec3::Z);
    let bounds = full(geom, "bounds").and_then(Value::as_object);
    let Some(b) = bounds.filter(|b| b.contains_key("min") && b.contains_key("max")) else {
        bail!("prop {}: a hugged prop needs its card's bounds (min, max)", prop.repr());
    };
    let (lo, hi) = (point(b, "min", k, prop)?, point(b, "max", k, prop)?);
    let pick = |i: usize, bit: usize| if i >> bit & 1 == 0 { lo } else { hi };
    let corner = |i| r * DVec3::new(pick(i, 0).x, pick(i, 1).y, pick(i, 2).z);
    let top = (0..8).map(|i| corner(i).z).fold(f64::NEG_INFINITY, f64::max) - (r * hug).z; // above the hug point
    let mut at = DVec3::new(0.0, marks.chest.y - 0.2 * marks.reach, marks.mouth.z - HUG_DROP - top);
    if let Some(clear) = clear {
        // its back's plane about the hug point comes in from the front onto the body
        let mut back = Vec::with_capacity(35);
        for x in np::linspace(lo.x, hi.x, 7) {
            for z in np::linspace(lo.z, hi.z, 5) {
                back.push(r * DVec3::new(x * 0.9 - hug.x, 0.0, z * 0.9 - hug.z));
            }
        }
        let path = moves::line(DVec3::new(0.0, marks.chest.y + 0.05, at.z), DVec3::NEG_Y);
        let points = |w: DVec3| back.iter().map(|b| w + b).collect::<Vec<_>>();
        at = path(moves::sweep(&path, points, clear, HUG_GAP, 0.45, 0.01));
    }
    Ok((r, at - r * hug))
}

/// The place `pillow@<prop>` of a hand hugging a pillow to the chest ([`hug_pose`]): the palm on its own end (`use.rest`
/// `hold_L` / `hold_R`: a plane on the end, its normal out), the fingers forward along it and a little down.
fn pillow_place(prop: &str, geom: &Table, right: bool, marks: &Marks, (r, origin): Rel) -> Result<Resolved> {
    let (a, k) = anchor(prop, geom, &format!("hold_{}", side_name(right)), "rest")?;
    let c = origin + r * point(a, "center", k, prop)?;
    let n = unit_or(r * facing(prop, a, "normal", [side_sign(right), 0.0, 0.0])?);
    let d0 = unit_or(square(DVec3::new(0.0, -1.0, -0.3), n));
    let w = c + n * PALM - 0.45 * marks.hand * d0;
    let hand = |f| moves::natural(d0, -n, f, HELD);
    let arm = moves::arm_for(right, marks, w, &hand, None, HELD, Some(d0), [None; 2]);
    Ok(resolved(w, arm.dir, arm.palm, arm.fore, arm.pole, Shape::Named("pillow")))
}

// ------------------------------------------------------------------------------------------------- the clock
fn seconds(v: &Value) -> Option<Vec<f64>> {
    let mut out = v.as_array()?.iter().map(|h| h.as_f64()).collect::<Option<Vec<f64>>>()?;
    out.sort_by(f64::total_cmp);
    Some(out)
}

fn inside(beats: &[f64], t0: f64, t1: f64) -> Vec<f64> {
    beats.iter().copied().filter(|b| t0 - 1e-6 <= *b && *b < t1 - 1e-6).collect()
}

/// The clip seconds a gag plays on: the entry's own `hits` (checked to fall inside it) or the beats inside it.
pub(crate) fn times(e: &Table, t0: f64, t1: f64, beats: &[f64]) -> Result<Vec<f64>> {
    let Some(hits) = e.get("hits") else {
        let bs = inside(beats, t0, t1);
        if bs.is_empty() {
            bail!(
                "no beat between {} and {} s (the member's timeline gives the beats, or give hits)",
                g(t0),
                g(t1)
            );
        }
        return Ok(bs);
    };
    if hits.is_object() {
        bail!("hits = {{lane = ...}} is read off the [audio] hits file by the build: give clip seconds here");
    }
    let Some(hs) = seconds(hits).filter(|h| !h.is_empty()) else { bail!("hits is a list of clip seconds") };
    if hs[0] < t0 - 1e-6 || hs[hs.len() - 1] >= t1 - 1e-6 {
        bail!("its hits must fall inside it ({} .. {} s)", g(t0), g(t1));
    }
    Ok(hs)
}

/// Each time with the next one, `t1` after the last.
pub(crate) fn nexts(ts: &[f64], t1: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
    ts.iter().enumerate().map(move |(i, t)| (*t, ts.get(i + 1).copied().unwrap_or(t1)))
}

/// Each time with the one halfway to the next, or to `t1` after the last.
fn halves(ts: &[f64], t1: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
    nexts(ts, t1).map(|(b, nb)| (b, 0.5 * (b + nb)))
}

/// A hand's plays: when it is at which place, moved by how much.
pub type Seq = Vec<(f64, String, DVec3)>;

/// The keys in time order, those closer than 0.02 s to the one before left out (the hand is there already).
pub(crate) fn increasing(mut seq: Seq) -> Seq {
    seq.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut last = f64::NEG_INFINITY;
    seq.retain(|k| {
        let keep = !(k.0 - last < 0.02);
        if keep {
            last = k.0;
        }
        keep
    });
    seq
}

/// The clip second of each of a prop's bites, in time order: the hits of every chomp entry, numbered on across them.
pub type Bites = BTreeMap<String, Vec<f64>>;

pub fn bite_numbers(entries: &[Value], beats: &[f64]) -> Bites {
    let mut out = Bites::new();
    for e in entries.iter().filter_map(Value::as_object).filter(|e| e.get("name").is_some_and(|n| n == "chomp")) {
        let (Some(prop), Ok(t0), Ok(dur)) =
            (e.get("prop").and_then(Value::as_str), float_or(e, "t", 0.0), float_or(e, "dur", 1.0))
        else {
            continue;
        };
        // compile reports the hits it cannot play on the entry itself
        if let Ok(hs) = times(e, t0, t0 + dur, beats) {
            out.entry(prop.to_string()).or_default().extend(hs);
        }
    }
    out.values_mut().for_each(|v| v.sort_by(f64::total_cmp));
    out
}

// ------------------------------------------------------------------------------------------------- the moves
/// A gag or mosh entry to play.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    pub entry: &'a Table,
    /// Its move.
    pub def: &'a Move,
    pub t0: f64,
    pub t1: f64,
    pub beats: &'a [f64],
    pub downbeats: &'a [f64],
    /// The hand that plays it.
    pub right: bool,
    /// The member's hands at the mic.
    pub mic: [bool; 2],
    pub marks: &'a Marks,
    /// The cards of the props it may hold: `{"use", "bounds", "scale"}` by name.
    pub props: &'a Table,
    pub clear: Option<&'a Clear<'a>>,
    pub bites: &'a Bites,
}

impl<'a> Ask<'a> {
    /// Refuses hands that hold the mic.
    pub(crate) fn need(&self, sides: &[bool]) -> Result<()> {
        match sides.iter().find(|s| self.mic[**s as usize]) {
            Some(s) => bail!("needs the {} hand, and it holds the mic", side_name(*s)),
            None => Ok(()),
        }
    }

    /// The hands that do not hold the mic.
    pub(crate) fn free(&self) -> impl Iterator<Item = bool> {
        let mic = self.mic;
        [false, true].into_iter().filter(move |s| !mic[*s as usize])
    }

    pub(crate) fn times(&self) -> Result<Vec<f64>> {
        times(self.entry, self.t0, self.t1, self.beats)
    }

    /// The card of the prop an entry names.
    pub(crate) fn prop(&self, name: &'a Value, what: &str) -> Result<(&'a str, &'a Table)> {
        let known = name.as_str().and_then(|n| self.props.get(n).and_then(Value::as_object).map(|t| (n, t)));
        known.ok_or_else(|| {
            let mut have: Vec<&str> = self.props.keys().map(String::as_str).collect();
            have.sort_unstable();
            let have = if have.is_empty() { "none".to_string() } else { have.join(", ") };
            anyhow!("{what} = {}: no such prop ([[prop]] names: {have})", name.repr())
        })
    }
}

/// What a move's legs do: the keys of perform's own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Legs {
    pub bounce: Vec<f64>,
    pub rise: Vec<[f64; 2]>,
    pub crouch: Vec<[f64; 2]>,
    /// The spans the legs tuck in.
    pub air: Vec<Air>,
    pub walk: Option<Walk>,
}

/// A span in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    pub from: f64,
    pub to: f64,
    pub tuck: f64,
    pub back: f64,
    pub rise: f64,
    pub extend: f64,
    pub point: f64,
}

/// Steps on the spot, the left foot first.
#[derive(Clone, Debug, PartialEq)]
pub struct Walk {
    pub steps: Vec<f64>,
    pub lift: f64,
}

/// One entry's keys.
#[derive(Clone, Debug, Default)]
pub struct Got {
    /// Left, right.
    pub plays: [Seq; 2],
    /// The places that depend on a prop, solved.
    pub places: [BTreeMap<String, Resolved>; 2],
    pub legs: Legs,
    /// Timed faces.
    pub curves: Vec<(String, Vec<[f64; 2]>)>,
    /// The spans it has the mouth: lip sync gives way there.
    pub mouth: Vec<(f64, f64)>,
    /// The props' root properties to set.
    pub values: Vec<(String, Table)>,
    /// Curves of its own of the body's keys, numbered as [`moves::BODY`] has them.
    pub body: Vec<(usize, Vec<[f64; 2]>)>,
}

const STILL: DVec3 = DVec3::ZERO;

/// The keys of a gag entry.
pub fn plan(ask: Ask, held: &mut Grips) -> Result<Got> {
    let Ask { entry: e, def: m, t0, t1, right: hand, marks, clear, .. } = ask;
    let name = e.get("name").and_then(Value::as_str).unwrap_or("");
    let other = !hand;
    let (at, off) = (hand as usize, other as usize);
    let dur = t1 - t0;
    let r4 = |x| np::py_round(x, 4);
    let mut out = Got::default();
    let prop = match crate::nums::have(e, "prop") {
        Some(p) => {
            if m.prop == Prop::No {
                let holds: Vec<&str> = MOVES.iter().filter(|v| v.1.prop != Prop::No).map(|v| v.0).collect();
                bail!("`prop` is for a move that holds one ({})", holds.join(", "));
            }
            Some(ask.prop(p, "prop")?)
        }
        None if m.prop == Prop::Need => bail!("needs `prop`, the [[prop]] it holds"),
        None => None,
    };
    if e.contains_key("chore") && !m.chore {
        bail!("`chore` is for `chores`");
    }
    let chore = e.get("chore").map_or(Some("sweep"), Value::as_str).filter(|c| CHORES.contains(c));
    if m.chore && chore.is_none() {
        bail!("chore = {}: one of {}", e["chore"].repr(), CHORES.join(", "));
    }
    if e.contains_key("accents") && !m.accents {
        bail!("`accents` is for `bounce`");
    }
    let still = |t: f64, name: &str| (t, name.to_string(), STILL);
    // its wind-up, unless it starts on a beat
    let lead = |bs: &[f64], name: &str| if bs[0] - t0 > 0.05 { vec![still(t0, name)] } else { Vec::new() };
    match (name, prop) {
        ("yawn", _) => {
            if let Some((prop, geom)) = prop {
                ask.need(&[false, true])?;
                let (h, _) = held.of(prop);
                if h.bone == Some(Bone::Wrist) {
                    bail!("prop {} is held in a hand by another move: a hugged prop rides the chest", prop.repr());
                }
                if h.pose.is_none() {
                    h.pose = Some(hug_pose(prop, geom, marks, clear)?);
                }
                for right in [false, true] {
                    let place = pillow_place(prop, geom, right, marks, h.pose.unwrap())?;
                    out.places[right as usize].insert(format!("pillow@{prop}"), place);
                    out.plays[right as usize] = vec![still(t0, &format!("pillow@{prop}"))];
                }
                h.bone = Some(Bone::Chest);
            } else {
                for right in ask.free() {
                    out.plays[right as usize] = vec![still(t0, "stretch"), still(t0 + 0.55 * dur, "stretch_out")];
                }
            }
            let curve = |k: &[[f64; 2]]| k.iter().map(|[u, v]| [t0 + u * dur, *v]).collect::<Vec<_>>();
            out.curves = vec![
                ("a".into(), curve(&[[0.0, 0.0], [0.35, 1.0], [0.7, 0.95], [0.9, 0.0]])),
                ("o".into(), curve(&[[0.0, 0.0], [0.4, 0.35], [0.7, 0.3], [0.9, 0.0]])),
                ("calm".into(), curve(&[[0.1, 0.0], [0.3, 0.9], [0.8, 0.9], [0.95, 0.0]])),
            ];
            out.mouth.push((t0, t1));
        }
        ("chomp", Some((prop, geom))) => {
            ask.need(&[hand])?;
            let hs = ask.times()?;
            if hs.windows(2).any(|w| w[1] - w[0] < CHOMP_GAP - 1e-6) {
                bail!(
                    "its hits are bites: at least {} s apart (the mouth opens and shuts on each)",
                    g(CHOMP_GAP)
                );
            }
            let order = ask.bites.get(prop).unwrap_or(&hs);
            let number = |h: &f64| {
                let k = order.iter().position(|o| o == h);
                k.map(|k| k + 1).ok_or_else(|| anyhow!("{} is not in list", h.repr()))
            };
            let ks: Vec<usize> = hs.iter().map(number).collect::<Result<_>>()?;
            let (h, fists) = held.wield(prop, hand)?;
            out.places[at] = chomp_places(prop, geom, hand, marks, clear, &ks, (h, fists), order.len())?;
            (h.right, h.bone) = (Some(hand), Some(Bone::Wrist));
            let names = bites_of(prop, geom)?;
            let ready = |k: usize| format!("ready{k}@{prop}");
            let mut seq = vec![(t0, ready(ks[0]), STILL)];
            let mut a = Vec::new();
            let mut values = Table::new();
            for (i, (hit, next)) in nexts(&hs, t1).enumerate() {
                let k = ks[i];
                seq.push(((hit - 0.2).max(t0 + 0.02), ready(k), STILL));
                seq.push((hit, format!("bite{k}@{prop}"), STILL));
                if next - hit > 0.35 {
                    seq.push((hit + 0.16, ready(*ks.get(i + 1).unwrap_or(&k)), STILL));
                }
                a.extend([[hit - 0.22, 0.0], [hit - 0.04, 1.0], [hit + 0.02, 0.0]]); // wide open, shut on the hit
                let chew = [(0.14, 0.3), (0.26, 0.05), (0.38, 0.25), (0.5, 0.0)];
                a.extend(chew.iter().filter(|c| hit + c.0 < next - 0.24).map(|c| [hit + c.0, c.1]));
                values.insert(names[k - 1].1.clone(), r4(hit).into());
            }
            out.values.push((prop.to_string(), values));
            out.plays[at] = increasing(seq);
            out.curves.push(("a".into(), a));
            out.mouth.push((t0, t1));
        }
        ("brush", Some((prop, geom))) => {
            ask.need(&[hand])?;
            let bs = ask.times()?;
            let (h, fists) = held.wield(prop, hand)?;
            let place = format!("brush@{prop}");
            out.places[at].insert(place.clone(), brush_place(prop, geom, hand, marks, clear, (h, fists))?);
            (h.right, h.bone) = (Some(hand), Some(Bone::Wrist));
            let mut seq = lead(&bs, &place);
            for (b, half) in halves(&bs, t1) {
                seq.push((b, place.clone(), DVec3::new(SCRUB, 0.0, 0.0)));
                seq.push((half, place.clone(), DVec3::new(-SCRUB, 0.0, 0.0)));
            }
            out.plays[at] = increasing(seq);
            out.mouth.push((t0, t1));
        }
        ("run_in_place", _) => {
            let bs = ask.times()?;
            let mut knees = Vec::new();
            for (b, half) in halves(&bs, t1) {
                knees.push(b);
                if half - b > 0.12 {
                    knees.push(half);
                }
            }
            let gap = if knees.len() > 1 {
                np::median(&knees.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>())
            } else {
                0.4
            };
            knees.retain(|k| *k <= t1 - 0.45 * gap + 1e-9);
            if knees.len() > 1 {
                knees.truncate(knees.len() & !1); // an even count: each run starts on the left knee
            }
            let steps = knees.iter().map(|k| r4(k + 0.45 * gap)).collect();
            out.legs.walk = Some(Walk { steps, lift: np::py_round(RUN_LIFT * marks.reach, 3) });
            for right in ask.free() {
                // the left knee up on the even ones: its arm back, the other's forward
                let place = |i: usize| if (i % 2 == 1) == right { "pump_back" } else { "pump_fwd" };
                let seq = knees.iter().enumerate().map(|(i, k)| still(*k, place(i))).collect();
                out.plays[right as usize] = increasing(seq);
            }
        }
        ("wag", _) => {
            ask.need(&[hand])?;
            let bs = ask.times()?;
            let mut seq = lead(&bs, "wag_in");
            for (b, half) in halves(&bs, t1) {
                seq.extend([still(b, "wag_out"), still(half, "wag_in")]);
            }
            out.plays[at] = increasing(seq);
            if !ask.mic[off] {
                out.plays[off] = vec![still(t0, "hip")];
            }
        }
        ("bounce", _) => {
            let hs = ask.times()?;
            let acc = match e.get("accents") {
                Some(Value::Object(_)) => {
                    bail!("accents = {{lane = ...}} is read off the [audio] hits file by the build: give clip seconds")
                }
                Some(ac) => {
                    let acc = seconds(ac).ok_or_else(|| anyhow!("accents is a list of clip seconds"))?;
                    if acc.first().is_some_and(|a| *a < t0 - 1e-6) || acc.last().is_some_and(|a| *a >= t1 - 1e-6) {
                        bail!("its accents must fall inside it ({} .. {} s)", g(t0), g(t1));
                    }
                    acc
                }
                None => inside(ask.downbeats, t0, t1),
            };
            let accents: Vec<f64> = acc.iter().map(|a| r4(*a)).collect();
            let mut events: Vec<f64> = hs.iter().map(|h| r4(*h)).chain(accents.iter().copied()).collect();
            events.sort_by(f64::total_cmp);
            events.dedup();
            for right in ask.free() {
                let mut seq = lead(&events, "club");
                for (ev, next) in nexts(&events, t1) {
                    let gap = next - ev;
                    if accents.contains(&ev) {
                        seq.push(still(ev, "pump_up"));
                        if gap > 2.0 * BOUNCE_UP {
                            seq.push(still(ev + BOUNCE_UP, "pump_up"));
                            seq.push(still(ev + (BOUNCE_UP + 0.25).min(0.5 * (gap + BOUNCE_UP)), "club"));
                        }
                    } else {
                        seq.push((ev, "club".into(), DVec3::new(0.0, 0.0, -BOUNCE_DIP)));
                        seq.push(still(ev + 0.5 * gap, "club"));
                    }
                }
                out.plays[right as usize] = increasing(seq);
            }
            let legs = &mut out.legs;
            legs.bounce = hs.iter().map(|h| r4(*h)).collect();
            let t = JUMP_FLIGHT;
            let mut last = f64::NEG_INFINITY;
            for a in acc {
                if a - last < t + JUMP_AGAIN {
                    continue; // still in the air from the last one, or just landed
                }
                last = a;
                legs.rise.extend([[r4(a), 0.0], [r4(a + 0.5 * t), JUMP_HEIGHT], [r4(a + t), 0.0]]);
                legs.crouch.extend([[r4(a + t - 0.02), 0.0], [r4(a + t + 0.06), JUMP_LAND], [r4(a + t + 0.24), 0.0]]);
                legs.air.push(Air {
                    from: r4(a + 0.01),
                    to: r4(a + t - 0.01),
                    tuck: JUMP_TUCK,
                    back: JUMP_BACK,
                    rise: 0.09,
                    extend: 0.1,
                    point: 15.0,
                });
            }
        }
        ("chores", _) => {
            let bs = ask.times()?;
            match chore {
                Some("sweep") => {
                    ask.need(&[hand, other])?;
                    let lo = side_sign(other); // the low hand's side: the broom's head sweeps out to it
                    let (mut high, mut low) = (lead(&bs, "sweep_hi"), lead(&bs, "sweep_lo"));
                    for (b, half) in halves(&bs, t1) {
                        for (t, s) in [(b, 1.0), (half, -1.0)] {
                            high.push((t, "sweep_hi".into(), DVec3::new(s * lo * SWEEP_HI, 0.0, 0.0)));
                            low.push((t, "sweep_lo".into(), DVec3::new(s * lo * SWEEP_LO, s * -0.01, 0.0)));
                        }
                    }
                    (out.plays[at], out.plays[off]) = (increasing(high), increasing(low));
                }
                Some("stir") => {
                    ask.need(&[hand, other])?;
                    let mut seq = lead(&bs, "stir");
                    for (b, nb) in nexts(&bs, t1) {
                        for (j, (x, y)) in [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)].into_iter().enumerate() {
                            let t = b + 0.25 * j as f64 * (nb - b);
                            seq.push((t, "stir".into(), DVec3::new(STIR * x, STIR * y, 0.0)));
                        }
                    }
                    (out.plays[at], out.plays[off]) = (increasing(seq), vec![still(t0, "bowl")]);
                }
                _ => {
                    ask.need(&[hand])?;
                    let mut seq = lead(&bs, "water");
                    for (b, half) in halves(&bs, t1) {
                        seq.extend([still(b, "water_tilt"), still(half, "water")]);
                    }
                    out.plays[at] = increasing(seq);
                }
            }
        }
        _ => bail!("no gag {}", name.repr()),
    }
    Ok(out)
}

/// The perform keys of every gag move of a member at once: `bounce` {beats, depth, attack, decay} (the knees pump on every
/// bounce's hits), `rise`, `crouch` [[t, m], ...] (the jumps, the landings), `air` [span] (the legs tuck), `walk` {steps, ...}
/// (every run's steps), `mouth` [[t0, t1], ...] (merged), only what some move asks for.
pub fn legs(got: &[Legs], mouths: &[(f64, f64)]) -> Table {
    let r4 = |x| np::py_round(x, 4);
    let mut out = Table::new();
    let mut put = |key: &str, v: Value| out.insert(key.to_string(), v);
    let mut beats: Vec<f64> = got.iter().flat_map(|l| l.bounce.iter().copied()).collect();
    beats.sort_by(f64::total_cmp);
    beats.dedup();
    if !beats.is_empty() {
        let v = json!({"beats": beats, "depth": BOUNCE_DEPTH, "attack": BOUNCE_ATTACK, "decay": BOUNCE_DECAY});
        put("bounce", v);
    }
    let keys = |of: fn(&Legs) -> &Vec<[f64; 2]>| {
        let mut keys: Vec<[f64; 2]> = got.iter().flat_map(|l| of(l).iter().copied()).collect();
        keys.sort_by(by_rows);
        keys
    };
    for (key, keys) in [("rise", keys(|l| &l.rise)), ("crouch", keys(|l| &l.crouch))] {
        if !keys.is_empty() {
            put(key, json!(keys));
        }
    }
    let mut air: Vec<&Air> = got.iter().flat_map(|l| &l.air).collect();
    air.sort_by(|a, b| a.from.total_cmp(&b.from));
    if !air.is_empty() {
        let span = |a: &&Air| {
            json!({"from": a.from, "to": a.to, "tuck": a.tuck, "back": a.back, "rise": a.rise, "extend": a.extend,
                   "point": a.point})
        };
        put("air", air.iter().map(span).collect());
    }
    let walks: Vec<&Walk> = got.iter().filter_map(|l| l.walk.as_ref()).collect();
    if let Some(first) = walks.first() {
        let mut steps: Vec<f64> = walks.iter().flat_map(|w| w.steps.iter().copied()).collect();
        steps.sort_by(f64::total_cmp);
        let v = json!({"steps": steps, "stride": 0.0, "lift": first.lift, "dip": RUN_DIP, "slide": 1.0, "roll": 0.15,
                       "first": "L"});
        put("walk", v);
    }
    let mut spans: Vec<[f64; 2]> = mouths.iter().map(|m| [m.0, m.1]).collect();
    spans.sort_by(by_rows);
    let mut merged: Vec<[f64; 2]> = Vec::new();
    for [a, b] in spans {
        match merged.last_mut() {
            Some(last) if a <= last[1] + 1e-6 => last[1] = last[1].max(b),
            _ => merged.push([a, b]),
        }
    }
    if !merged.is_empty() {
        put("mouth", merged.iter().map(|m| json!(m.map(r4))).collect());
    }
    out
}

/// {prop: {"bone": "wrist", "side", "rel": [rotation, offset]} | {"bone": "chest", "pose": [rotation, origin]}} of the props
/// the moves hold: a held one in the frame of the hand that holds it (columns its direction, its palm and their cross: the
/// wrist bone's axes as the pose stage sets them), a hugged one in the character's frame, riding the chest from the settled
/// pose.
pub fn attachments(grips: &Grips) -> Table {
    let pair = |(r, at): Rel| {
        let rows = r.transpose().to_cols_array_2d().map(|r| r.map(|x| np::round(x, 6)));
        json!([rows, at.to_array().map(|x| np::round(x, 5))])
    };
    let mut out = Table::new();
    for (prop, h) in &grips.held {
        let v = match (h.bone, h.pose, h.rel, h.right) {
            (Some(Bone::Chest), Some(pose), ..) => json!({"bone": "chest", "pose": pair(pose)}),
            (Some(Bone::Wrist), _, Some(rel), Some(right)) => {
                json!({"bone": "wrist", "side": side_name(right), "rel": pair(rel)})
            }
            _ => continue,
        };
        out.insert(prop.clone(), v);
    }
    out
}

/// A hand an entry plays: whether it is the right one, its places, and whether the two hands mirror each other in them.
pub type Row = (bool, Vec<String>, bool);

pub(crate) fn is_right(e: &Table) -> bool {
    e.get("hand").is_none_or(|h| h != "L")
}

/// The hands a gag entry plays (the hand checks hold its hands at these places; `mic` the hands that stay at the mic).
pub fn rows(e: &Table, mic: [bool; 2]) -> Vec<Row> {
    let name = e.get("name").and_then(Value::as_str).unwrap_or("");
    let hand = is_right(e);
    let prop = crate::nums::have(e, "prop").map(|p| p.as_str().map_or_else(|| p.repr(), str::to_string));
    let held = |kind: &str| vec![format!("{kind}@{}", prop.as_deref().unwrap_or("None"))];
    let both = |places: &[&'static str], mirrored: bool| {
        [false, true].map(|r| (r, places.iter().map(|p| p.to_string()).collect::<Vec<_>>(), mirrored)).to_vec()
    };
    let one = |right: bool, places: &[&str]| (right, places.iter().map(|p| p.to_string()).collect(), false);
    let mut out: Vec<Row> = match name {
        "yawn" if prop.is_some() => return [false, true].map(|r| (r, held("pillow"), true)).to_vec(),
        "chomp" => return vec![(hand, held("chomp"), false)],
        "brush" => return vec![(hand, held("brush"), false)],
        "yawn" => both(&["stretch", "stretch_out"], true),
        "run_in_place" => both(&["pump_fwd", "pump_back"], false),
        "bounce" => both(&["club", "pump_up"], true),
        "wag" => vec![one(hand, &["wag_out", "wag_in"]), one(!hand, &["hip"])],
        "chores" => match e.get("chore").map_or(Some("sweep"), Value::as_str) {
            Some("sweep") => vec![one(hand, &["sweep_hi"]), one(!hand, &["sweep_lo"])],
            Some("stir") => vec![one(hand, &["stir"]), one(!hand, &["bowl"])],
            Some("water") => vec![one(hand, &["water", "water_tilt"])],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    out.retain(|r| !mic[r.0 as usize]);
    out
}
