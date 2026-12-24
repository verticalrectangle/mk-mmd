//! Moves: `[[move.<cast>]]` entries place named moves of a small library on the clock, and [`compile`] turns them into what
//! the pose and perform stages already read: hand keys (places in the character's frame, directions, finger shapes),
//! upper-body lean and tilt keys, head twitches and keyed expressions. A move is keys like any other, so a project can still
//! key anything by hand beside them.
//!
//! Hand places are built from the member's landmarks ([`Marks`]) in its own frame (x its left, y behind it, z up, metres from
//! its root), so one library fits any body: a place near the body is an offset from a landmark, one with the arm out a
//! direction from the arm joint and a share of its reach, so it is never out of reach. A gesture (a ring to peek through, a
//! finger heart, half of a two-hand heart, a butterfly's wing) is placed by where the member's own hand, posed in its shape,
//! has the part that must read ([`gesture`]). The keys of a place seen through (the ring) are marked `sight`: the pose stage
//! carries the hand with the head while it holds it there.
//!
//! Every place is made natural before it is keyed ([`resolve`]):
//! - the wrist: the elbow an arm IK gives fixes the forearm, and a hand that would bend more than [`HELD`] degrees from it is
//!   turned toward it; a place for a fist round a held thing is aimed instead: the hand continues the forearm as far as a grip
//!   on a handle pointing that way allows; two hands that meet in one shape keep the orientation written for them;
//! - the twist: where that elbow would leave the forearm or the upper arm turned past what an arm turns, the elbow is turned
//!   round the shoulder-wrist line the least way to where it does not ([`arm_for`]), and the key carries that elbow's pole;
//! - the skin: given the build's distance to what a hand must stay off, the hand comes in from outside and stops where it
//!   first comes within its margin: an arm held out swings in round the shoulder, a hand by the body comes in straight; a
//!   touching place ends on the surface, any other one where it was asked unless that is too close to the body. A place on a
//!   skirt measures to the skirt too, simulated or not, so it rests on the cloth, not under it.
//!
//! A hand that has played its move goes back to its rest place. A rest for two (the hands clasped, or together on the skirt)
//! has a lone place for a hand there alone. A hand travels at a human pace and reaches each move's first place on the move's
//! time, so it sets off before it; a move that leaves the hand too little time to get there is refused. A reaction (`flung`)
//! is the other way round: the hand leaves where it is on the move's time and is thrown there. A hand that rests at the mic
//! keeps its grip in every move.
//!
//! A `free` move lets its hand go for the span: the arm IK eases off and back on, and between the arm follows whatever else
//! drives it. Given where a motion strip has the hand over the span ([`Strip`]), the hand's goal follows it there, so nothing
//! moves where the IK lets go and takes over. Grade A for places' choices and times, B for the rest.

pub mod body;
mod library;
mod plan;
pub mod tables;

pub use library::{MOVES, find};
pub use plan::{Compiled, HandKey, PlaceReport, Stage, Strip, Twitching, compile, ik_keys, join_legs};

use crate::fingers::{self as fg, INDEX, LITTLE, MIDDLE, Posed, THUMB};
use crate::nums::{Table, float, have, rotation, square, svd, turned, unit_or, vec3, vec3_at};
use crate::pose_math::armreach::{self, Reach};
use crate::pose_math::armtwist::{self, ArmPose, Reader, RestArm, basis};
use anyhow::{Result, bail};
use glam::{DMat3, DVec3};
use library::{Way, aim, hand_box_of, out, pole_of, straight};
use mk_base::np::{linspace, py_round, rint};
use mk_base::pyjson::Repr;
use serde_json::Value;
use std::sync::{Arc, LazyLock, Mutex};

/// Whether a place aims a fist round a handle (a mic, a hammer, a broom).
pub fn aims(place: &str) -> bool {
    aim(place).is_some()
}

/// Whether a place is on the body.
pub fn touches(place: &str) -> bool {
    library::touch(place).is_some()
}

/// Degrees: the most a hand bends away from its forearm (the `wrist_bend` check's rule) ...
pub const WRIST: f64 = 60.0;
/// ... and the most a place bends it as planned: the IK poses the arm a few degrees off.
pub const HELD: f64 = WRIST - 4.0;
/// m: how far out a hand by the body starts its approach to it, and its step (the contact is then found by halving).
const FAR: f64 = 0.3;
const STEP: f64 = 0.01;
/// Degrees: how far up and away an arm held out starts its swing in to its place, and its step.
const SWING: f64 = 70.0;
const SWING_STEP: f64 = 2.0;
/// m: the room a place that does not touch keeps from the body and clothes, and a touching one.
const MARGIN: f64 = 0.012;
const TOUCH_MARGIN: f64 = 0.003;
/// Degrees: a place keeps its arm's twists this far inside the human range.
const TWIST_MARGIN: f64 = 10.0;
/// m: the pole of an elbow turned round the shoulder-wrist line: this far beyond it from that line.
const POLE_OFF: f64 = 0.3;
/// A turned elbow is at most this share of the reach above the shoulder (or as high as its own) ...
const ELBOW_RISE: f64 = 0.12;
/// ... and outside the torso: half its width and depth at the chest, shares of the arm joint's distance from the middle.
const TORSO: (f64, f64) = (0.8, 1.3);
/// Degrees: two keys' elbow poles further apart than this round the shoulder pass a key halfway round it.
const POLE_TURN: f64 = 60.0;
/// m: the arm (arm joint to wrist) the places' own poles are written for.
const REACH: f64 = 0.37;
/// Degrees: a key halfway through a trip keeps the arm's twists less than this from the keys about it, so the forearm turns
/// between them the short way.
const TWIST_STEP: f64 = 120.0;
/// A trip whose straight line passes closer to the shoulder than this share of its nearer end's distance from it passes a
/// key halfway round the shoulder.
const SHOULDER_ROOM: f64 = 0.6;
/// Half the hand's width, a share of its length.
const WIDTH: f64 = 0.21;
/// The ring's hole this far (m) in front of the pupil; the fanned fingers this many degrees from upright (- in toward the
/// brow).
const PEEK: (f64, f64) = (0.065, -15.0);
/// A seen-through place is moved back onto its line this often, to this (m).
const SIGHT_ROUNDS: usize = 6;
const SIGHT_TOL: f64 = 2e-4;
/// The finger heart's crossing from the mouth (out, behind, up; m), its tips this many degrees from upright (in).
const HEART: (DVec3, f64) = (DVec3::new(0.11, -0.12, 0.03), -20.0);
/// The two-hand heart's top from the chest: behind and up, shares of the reach.
const PUSH: (f64, f64) = (-0.48, 0.59);
/// The butterfly's hooked thumbs before the collarbone: behind the chest, a share of the reach; each thumb's tip this far
/// (m) past the midline; the degrees the wings lean out, forward, and fold forward on the beats; the right hand this far (m)
/// in front of the left.
const BUTTERFLY: (f64, f64, f64, f64, f64, f64) = (-0.35, 0.012, 35.0, 15.0, 30.0, 0.05);

/// The distance (m) from points in the character's frame to what a hand stays off: the smallest.
pub type Clear<'a> = dyn Fn(&[DVec3]) -> f64 + Sync + 'a;

/// A member's landmarks in its own frame at rest.
#[derive(Debug)]
pub struct Marks {
    /// The arm joints, left and right.
    pub arm: [DVec3; 2],
    pub chest: DVec3,
    pub mouth: DVec3,
    pub eye: DVec3,
    pub waist: Option<DVec3>,
    /// From the arm joint to the wrist; the arm's two lengths; from the wrist to the middle fingertip.
    pub reach: f64,
    pub upper: f64,
    pub fore: f64,
    pub hand: f64,
    /// Half the distance between the eyes.
    pub eye_dx: f64,
    /// The left eye's visible pupil (its own mesh, in front of and beside the eye bone).
    pub pupil: Option<DVec3>,
    /// The left arm at rest, the right arm mirrored onto it and the two averaged.
    pub arm_rest: RestArm,
    /// The left hand at rest in its own frame: x the way its wrist bone points, y its palm's normal square to x, z = x cross
    /// y (its little finger's side), metres from the wrist joint; a typical hand when the member's was not read.
    pub fingers: fg::Hand,
    /// The hand posed in the shapes asked for so far.
    posed: Mutex<Vec<(&'static str, Arc<Posed>)>>,
}

impl Clone for Marks {
    fn clone(&self) -> Self {
        Marks { fingers: self.fingers.clone(), posed: Mutex::default(), ..*self }
    }
}

const MARKS: [&str; 9] = ["arm.L", "arm.R", "chest", "mouth", "eye", "reach", "upper", "fore", "hand"];

impl Marks {
    /// The landmarks from a table of their names, as the build records them.
    pub fn read(t: &Table) -> Result<Marks> {
        let missing: Vec<&str> = MARKS.into_iter().filter(|k| !t.contains_key(*k)).collect();
        if !missing.is_empty() {
            bail!("landmarks missing: {}", missing.repr());
        }
        let hand = float(&t["hand"])?;
        let arm_rest = match have(t, "arm_rest").and_then(Value::as_object) {
            None => armtwist::REST,
            Some(r) => RestArm {
                upper: vec3_at(r, "upper")?,
                fore: vec3_at(r, "fore")?,
                dir: vec3_at(r, "dir")?,
                palm: vec3_at(r, "palm")?,
            },
        };
        let fingers = match crate::nums::full(t, "fingers").and_then(Value::as_object) {
            Some(f) => {
                let hand = fg::read_hand(f)?;
                fg::Hand { palm: unit_or(hand.palm), ..hand }
            }
            None => typical_hand(hand),
        };
        Ok(Marks {
            arm: [vec3_at(t, "arm.L")?, vec3_at(t, "arm.R")?],
            chest: vec3_at(t, "chest")?,
            mouth: vec3_at(t, "mouth")?,
            eye: vec3_at(t, "eye")?,
            waist: have(t, "waist").map(vec3).transpose()?,
            reach: float(&t["reach"])?,
            upper: float(&t["upper"])?,
            fore: float(&t["fore"])?,
            hand,
            eye_dx: t.get("eye_dx").map_or(Ok(0.2 * hand), float)?,
            pupil: have(t, "pupil").map(vec3).transpose()?,
            arm_rest,
            fingers,
            posed: Mutex::default(),
        })
    }

    /// The left hand posed in a named shape, in its own frame.
    fn posed(&self, shape: &'static str) -> Arc<Posed> {
        let mut known = self.posed.lock().unwrap();
        if let Some((_, p)) = known.iter().find(|p| p.0 == shape) {
            return p.clone();
        }
        let p = fg::pose(&self.fingers, shape_spec(shape), false).expect("the library's shapes are whole");
        known.push((shape, Arc::new(p)));
        known[known.len() - 1].1.clone()
    }

    fn arm_of(&self, right: bool) -> DVec3 {
        self.arm[right as usize]
    }

    fn elbow(&self, right: bool, wrist: DVec3, pole: DVec3) -> DVec3 {
        Reach { shoulder: self.arm_of(right), wrist, upper: self.upper, fore: self.fore }.pole_elbow(pole)
    }
}

/// A typical left hand `long` metres from the wrist to the middle fingertip.
fn typical_hand(long: f64) -> fg::Hand {
    let points = fg::HAND.map(|f| f.map(|p| DVec3::from_array(p) * long).to_vec());
    let n = unit_or(points[INDEX][0].cross(points[LITTLE][0]));
    fg::Hand { points, palm: if n.y > 0.0 { n } else { -n }, ..Default::default() }
}

/// A finger shape a key carries.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// One of the library's, by name.
    Named(&'static str),
    /// A finger table of a place's own.
    Own(Value),
}

impl Shape {
    /// What the pose stage reads: a preset's name or a finger table.
    pub fn spec(&self) -> &Value {
        match self {
            Shape::Named(name) => shape_spec(name),
            Shape::Own(v) => v,
        }
    }
}

/// The finger table of a library shape.
fn shape_spec(name: &str) -> &'static Value {
    static SPECS: LazyLock<Vec<(&'static str, Value)>> = LazyLock::new(|| {
        library::shapes().map(|(n, text)| (n, serde_json::from_str(text).expect("a finger table"))).collect()
    });
    &SPECS.iter().find(|s| s.0 == name).unwrap_or_else(|| panic!("no finger shape {name}")).1
}

/// A hand place as written: where the wrist goes, the way the fingers point, the way the palm faces, the finger shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Written {
    pub at: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
    pub shape: &'static str,
}

/// A place made natural.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub at: DVec3,
    pub dir: DVec3,
    pub palm: DVec3,
    /// None on a strip: the fingers are the strip's.
    pub shape: Option<Shape>,
    /// m the approach kept it out by.
    pub moved: f64,
    /// Its wrist's degrees from the forearm.
    pub bend: f64,
    /// The point the elbow's pole goes to, None for the pose stage's own.
    pub pole: Option<DVec3>,
}

/// The left hand's written vector for the hand asked for.
fn mirrored(right: bool, v: [f64; 3]) -> DVec3 {
    DVec3::new(if right { -v[0] } else { v[0] }, v[1], v[2])
}

/// A place with the arm out: its direction from the arm joint and its share of the reach.
fn held_out(name: &str, right: bool, marks: &Marks) -> DVec3 {
    let (d, share) = out(name).unwrap_or_else(|| panic!("no place out {name}"));
    marks.arm_of(right) + share * marks.reach * mirrored(right, unit_or(DVec3::from_array(d)).to_array())
}

/// A named hand place as written.
pub fn place(name: &str, right: bool, marks: &Marks) -> Result<Written> {
    if gesture_shape(name).is_some() {
        return Ok(gesture(name, right, marks));
    }
    if let Some(p) = library::PLACES.iter().find(|p| p.name == name) {
        let off = mirrored(right, p.off);
        let at = match p.from {
            Way::Out => held_out(name, right, marks),
            Way::Chest => marks.chest + off,
            Way::ChestReach => marks.chest + marks.reach * off,
            Way::Mouth => marks.mouth + off,
            Way::Eye => marks.eye + off,
        };
        return Ok(Written { at, dir: mirrored(right, p.dir), palm: mirrored(right, p.palm), shape: p.shape });
    }
    if let Some(p) = library::foreign(name, right, marks) {
        return Ok(p);
    }
    bail!("no hand place {} (have {})", name.repr(), library::place_names().join(", "))
}

/// The shape of a place made from the posed hand.
fn gesture_shape(name: &str) -> Option<&'static str> {
    Some(match name {
        "peek" => "ring",
        "heart" => "heart",
        "heart_push" => "heart2",
        "butterfly" | "butterfly_shut" => "wings",
        _ => return None,
    })
}

/// Two hands that meet in one shape: kept as written.
fn shaped(name: &str) -> bool {
    ["heart_push", "butterfly", "butterfly_shut"].contains(&name)
}

/// Places on a skirt even where the sim moves it: they end on it.
fn on_cloth(name: &str) -> bool {
    ["skirt", "behind", "behind_one"].contains(&name)
}

/// Places seen through: their part on the line from the lens to the pupil.
fn is_sighted(name: &str) -> bool {
    name == "peek"
}

/// The unit normal of the plane nearest the points, on the side of `toward`.
fn plane(points: &[DVec3], toward: DVec3) -> DVec3 {
    let n = svd(&centred(points).1).v[2];
    if n.dot(toward) > 0.0 { n } else { -n }
}

fn centred(points: &[DVec3]) -> (DVec3, Vec<DVec3>) {
    let c = points.iter().sum::<DVec3>() / points.len() as f64;
    (c, points.iter().map(|p| *p - c).collect())
}

/// The rotation that turns the hand's own direction `a` onto `to_a`, and `b` as near onto `to_b` as square to it.
fn onto(a: DVec3, b: DVec3, to_a: DVec3, to_b: DVec3) -> DMat3 {
    basis(to_a, to_b) * basis(a, b).transpose()
}

/// Where a point of the left hand's own frame is from the wrist of a hand pointing along `d`, its palm toward `p` (the right
/// hand is the left's mirror image: its z, the little finger's side, is turned over).
pub fn off(point: DVec3, d: DVec3, p: DVec3, right: bool) -> DVec3 {
    point.x * d + point.y * p + if right { -1.0 } else { 1.0 } * point.z * d.cross(p)
}

/// (where, the way it faces, the way its tips point) of a finger heart: the middle of the closest points of the thumb's and
/// the index's last segments, ending where their skin does; the normal of their plane on the thumb's side; the way halfway
/// between the two.
fn crossing(po: &Posed) -> (DVec3, DVec3, DVec3) {
    let last = |f: usize| po.points[f][po.points[f].len() - 2];
    let (t, i) = (last(THUMB), last(INDEX));
    let (dt, di) = (po.tips[THUMB] - t, po.tips[INDEX] - i);
    let u = linspace(0.0, 1.0, 41);
    let mut best = (f64::INFINITY, t, i);
    for &a in &u {
        for &b in &u {
            let (p, q) = (t + a * dt, i + b * di);
            let d = (p - q).length();
            if d < best.0 {
                best = (d, p, q);
            }
        }
    }
    let face = unit_or(dt.cross(di));
    let face = if face.dot(best.1 - best.2) > 0.0 { face } else { -face };
    (0.5 * (best.1 + best.2), face, unit_or(unit_or(dt) + unit_or(di)))
}

/// A gesture, from where the member's own hand has the part of it that must read in its shape (the left hand's, mirrored for
/// the right):
/// - `peek`: the ring of the thumb and index, its opening to the lens with the thumb toward the face (the side a forearm
///   coming in from the side can turn to), its hole in front of the hand's own pupil, the fanned fingers up;
/// - `heart` (the finger heart): the crossing of the thumb and index by the cheek, its tips up and its face (the thumb's side)
///   to the lens;
/// - `heart_push` (half of a two-hand heart): the line from the thumb's tip to the index's upright and on the body's midline
///   (each tip half a finger's radius off it: the two hands' tips touch), the half heart's face (its little finger's side) to
///   the lens;
/// - `butterfly`, crossed at the wrists: the hand on the other side, its back to the lens, the fingers leaning out, the
///   thumb's tip hooked past the midline before the collarbone; `butterfly_shut` is the same hand turned forward about the
///   thumbs (the wings folded).
pub fn gesture(name: &str, right: bool, marks: &Marks) -> Written {
    let shape = gesture_shape(name).expect("a gesture");
    let po = marks.posed(shape);
    let radial = DVec3::NEG_Z; // the left hand's thumb side, in its own frame
    let (index, thumb) = (&po.points[INDEX], &po.points[THUMB]);
    let (tip, low) = (po.tips[INDEX], po.tips[THUMB]);
    let tilted = |deg: f64| {
        let (sin, cos) = deg.to_radians().sin_cos();
        DVec3::new(sin, 0.0, cos)
    };
    let (part, r, at);
    match name {
        "peek" => {
            let ring = [index[0], index[1], index[2], tip, low, thumb[2], thumb[1]];
            part = hole(&po);
            r = onto(plane(&ring, radial), DVec3::X, DVec3::Y, tilted(PEEK.1));
            at = pupil_at(right, marks) - DVec3::new(0.0, PEEK.0, 0.0);
        }
        "heart" => {
            let (cross, face, up) = crossing(&po);
            part = cross;
            r = onto(up, face, tilted(HEART.1), DVec3::Y);
            at = marks.mouth + mirrored(right, HEART.0.to_array());
        }
        "heart_push" => {
            let mut half = index[..index.len() - 1].to_vec();
            half.extend([tip, low]);
            half.extend(thumb[1..thumb.len() - 1].iter().rev());
            part = tip;
            r = onto(tip - low, plane(&half, -radial), DVec3::Z, DVec3::NEG_Y);
            let md = &marks.fingers.points[MIDDLE];
            let long: f64 = md.windows(2).map(|s| (s[1] - s[0]).length()).sum();
            let thick = marks.fingers.radii[INDEX].filter(|r| *r != 0.0).unwrap_or(fg::RADIUS * long);
            at = DVec3::new(
                if right { -0.5 } else { 0.5 } * thick,
                marks.chest.y + PUSH.0 * marks.reach,
                marks.chest.z + PUSH.1 * marks.reach,
            );
        }
        _ => {
            let (behind, hook, wing, lean, shut, crossed) = BUTTERFLY;
            part = low;
            let mut turn = rotation(DVec3::X, lean.to_radians()) * onto(DVec3::X, DVec3::Y, tilted(-wing), DVec3::Y);
            if name == "butterfly_shut" {
                let hinge = unit_or(turn * (part - thumb[0])); // folded forward about the thumb
                let shut = if hinge.x > 0.0 { shut } else { -shut };
                turn = rotation(hinge, shut.to_radians()) * turn;
            }
            r = turn;
            let s = if right { -1.0 } else { 1.0 };
            at = DVec3::new(
                s * hook,
                marks.chest.y + behind * marks.reach + s * 0.5 * crossed,
                0.5 * (marks.arm[0] + marks.arm[1]).z,
            );
        }
    }
    let (d, p) = (mirrored(right, r.x_axis.to_array()), mirrored(right, r.y_axis.to_array()));
    Written { at: at - off(part, d, p, right), dir: d, palm: p, shape }
}

/// The middle of the hole of a ring hand in the left hand's own frame: the centre of the circle through the index's curl and
/// the thumb's pad, fitted in their plane (not the joints' mean, which the knuckles pull out of the hole).
fn hole(po: &Posed) -> DVec3 {
    let (i, t) = (&po.points[INDEX], &po.points[THUMB]);
    circle_through(&[i[1], i[2], po.tips[INDEX], po.tips[THUMB], t[2], t[1]]).0
}

/// The centre and radius of the circle nearest the points, fitted in their plane.
pub fn circle_through(points: &[DVec3]) -> (DVec3, f64) {
    let (c, p) = centred(points);
    let v = svd(&p).v;
    // on the points' own axes the fit's equations fall apart
    let (mut sxx, mut syy, mut sxr, mut syr, mut sr) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for q in &p {
        let (x, y) = (q.dot(v[0]), q.dot(v[1]));
        let r = x * x + y * y;
        (sxx, syy, sxr, syr, sr) = (sxx + x * x, syy + y * y, sxr + x * r, syr + y * r, sr + r);
    }
    let (x, y) = (0.5 * sxr / sxx, 0.5 * syr / syy);
    (c + x * v[0] + y * v[1], (x * x + y * y + sr / p.len() as f64).max(0.0).sqrt())
}

/// Where the part of a place seen through is in the character's frame for a hand with its wrist at `point`.
fn sighted(name: &str, right: bool, marks: &Marks, point: DVec3, d: DVec3, palm: DVec3) -> DVec3 {
    point + off(hole(&marks.posed(gesture_shape(name).expect("a gesture"))), d, palm, right)
}

/// Where the visible pupil of the hand's eye is in the character's frame at rest: the eye's own mesh, else the eye bone.
pub fn pupil_at(right: bool, marks: &Marks) -> DVec3 {
    match marks.pupil {
        Some(p) => mirrored(right, p.to_array()),
        None => marks.eye + mirrored(right, [marks.eye_dx, 0.0, 0.0]),
    }
}

/// The point of an elbow's pole (out, behind, below) from the arm joint, written for an arm of [`REACH`] and scaled to the
/// member's; None: the pose stage's own pole, unscaled.
pub fn pole_point(right: bool, marks: &Marks, own: Option<[f64; 3]>) -> DVec3 {
    let k = if own.is_some() { marks.reach / REACH } else { 1.0 };
    let o = own.unwrap_or(armreach::POLE);
    marks.arm_of(right) + k * mirrored(right, [o[0], o[1], -o[2]])
}

/// Where an arm IK puts the elbow of a hand for its wrist, with its pole at the point `pole` (None: the pose stage's own).
pub fn elbow(right: bool, marks: &Marks, wrist: DVec3, pole: Option<DVec3>) -> DVec3 {
    marks.elbow(right, wrist, pole.unwrap_or_else(|| pole_point(right, marks, None)))
}

/// The forearm's direction (elbow -> wrist, unit) an arm IK gives a hand.
pub fn forearm(right: bool, marks: &Marks, wrist: DVec3, pole: Option<DVec3>) -> DVec3 {
    unit_or(wrist - elbow(right, marks, wrist, pole))
}

/// The point the elbow's pole goes to at a place that holds the elbow its own way.
pub fn elbow_pole(name: &str, right: bool, marks: &Marks) -> Option<DVec3> {
    pole_of(name).map(|o| pole_point(right, marks, Some(o)))
}

/// (forearm, upper arm, elevation) degrees of the arm an IK gives a hand: its two twists (+ supination, external rotation)
/// and how far its upper arm is raised.
pub fn twisted(right: bool, marks: &Marks, wrist: DVec3, d: DVec3, p: DVec3, pole: Option<DVec3>) -> [f64; 3] {
    let pole = pole.unwrap_or_else(|| pole_point(right, marks, None));
    let elbow = marks.elbow(right, wrist, pole);
    twists_of(&Reader::new(&marks.arm_rest, right), marks.arm_of(right), elbow, wrist, d, p, pole)
}

fn twists_of(rest: &Reader, shoulder: DVec3, elbow: DVec3, wrist: DVec3, dir: DVec3, palm: DVec3, pole: DVec3) -> [f64; 3] {
    let (a, b) = rest.twists(&ArmPose { shoulder, elbow, wrist, dir, palm, pole: Some(pole) });
    [a, b, armtwist::elevation(elbow - shoulder, armtwist::DOWN)]
}

/// Degrees an arm's twists lie outside the human range narrowed by `margin`, summed.
pub fn overtwist(tw: &[f64; 3], margin: f64) -> f64 {
    armtwist::excess(tw[0], armtwist::FOREARM, margin) + armtwist::excess(tw[1], armtwist::upper_limits(tw[2]), margin)
}

/// A hand's orientation, its forearm and its elbow's pole at a wrist.
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub dir: DVec3,
    pub palm: DVec3,
    pub fore: DVec3,
    /// None: the pose stage's own.
    pub pole: Option<DVec3>,
}

/// The hand with its wrist at `wrist`: `hand(f)` is the (dir, palm) it takes on the forearm f, with its elbow's pole at `pole`
/// when the arm's twists then stay well inside the human range, else with the elbow turned round the shoulder-wrist line to
/// where they do, the least way from where `pole` puts it, rather than the forearm twisting past what it can. Among such
/// elbows one whose forearm the hand `written` (its direction as the place has it) bends no more than `limit` from is
/// preferred, so a gesture still reads; the elbow rises at most to about the shoulder's height, or as high as the wrist for a
/// hand above that, stays on its own side of the body's middle and out of the torso. With `toward` (forearm, upper arm
/// degrees) the elbow whose twists come nearest those is preferred before all but the range, the given pole included. When no
/// elbow keeps the twists in range the closest one wins.
#[allow(clippy::too_many_arguments)]
pub fn arm_for(
    right: bool,
    marks: &Marks,
    wrist: DVec3,
    hand: &dyn Fn(DVec3) -> (DVec3, DVec3),
    pole: Option<DVec3>,
    limit: f64,
    written: Option<DVec3>,
    toward: [Option<f64>; 2],
) -> Arm {
    let (s, chest) = (marks.arm_of(right), marks.chest);
    let p0 = pole.unwrap_or_else(|| pole_point(right, marks, None));
    let e0 = marks.elbow(right, wrist, p0);
    let rest = Reader::new(&marks.arm_rest, right);
    let v0 = unit_or(square(p0 - s, unit_or(wrist - s)));
    let judge = |elbow: DVec3, pole: DVec3, v: DVec3| {
        let fore = unit_or(wrist - elbow);
        let (dir, palm) = hand(fore);
        let tw = twists_of(&rest, s, elbow, wrist, dir, palm, pole);
        let over = (bend(written.unwrap_or(dir), fore) - limit).max(0.0);
        let near: f64 = toward.iter().zip(&tw).filter_map(|(t, w)| t.map(|t| (w - t).abs())).sum();
        let out = overtwist(&tw, TWIST_MARGIN) + if written.is_none() { 10.0 * over } else { 0.0 };
        let turn = v.dot(v0).clamp(-1.0, 1.0).acos().to_degrees();
        ([py_round(out, 1), rint(near / 10.0), (over / 5.0).ceil(), turn], dir, palm, fore)
    };
    let (key, dir, palm, fore) = judge(e0, p0, v0);
    let mut best = (key, Arm { dir, palm, fore, pole });
    if key[0] <= 0.0 && toward == [None, None] {
        return best.1;
    }
    let wide = s.x.abs();
    let top = (s.z + ELBOW_RISE * marks.reach).max(wrist.z).max(e0.z);
    let reach = Reach { shoulder: s, wrist, upper: marks.upper, fore: marks.fore };
    for (e, v) in reach.circle(armreach::ELBOW_STEP, DVec3::Z, DVec3::X) {
        let (x, y) = (e.x / (TORSO.0 * wide), (e.y - chest.y) / (TORSO.1 * wide));
        if e.z > top + 1e-9 || e.x * s.x < 0.0 || x * x + y * y < 1.0 {
            continue; // above the shoulder, past the body's middle, in the torso
        }
        let pole = e + POLE_OFF * v;
        let (key, dir, palm, fore) = judge(e, pole, v);
        if key < best.0 {
            best = (key, Arm { dir, palm, fore, pole: Some(pole) });
        }
    }
    best.1
}

/// Degrees between a hand's direction and its forearm's.
pub fn bend(d: DVec3, f: DVec3) -> f64 {
    unit_or(d).dot(unit_or(f)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// (dir, palm): the hand turned toward its forearm `f` as a whole until it bends at most `limit` degrees from it.
pub fn natural(d: DVec3, p: DVec3, f: DVec3, limit: f64) -> (DVec3, DVec3) {
    let d = unit_or(d);
    let p = unit_or(square(p, d));
    let th = bend(d, f);
    if th <= limit {
        return (d, p);
    }
    let mut axis = d.cross(unit_or(f));
    if axis.length() < 1e-9 {
        axis = d.cross(p); // straight back along the forearm: turn it about the palm's side
    }
    let (axis, by) = (unit_or(axis), (th - limit).to_radians());
    (unit_or(turned(d, axis, by)), unit_or(turned(p, axis, by)))
}

/// (dir, palm) of a fist round a handle pointing along `aim` (a mic's grille's way) whose hand continues the forearm `f` as far
/// as the grip allows: the handle crosses the palm on the thumb's side.
pub fn aimed(right: bool, f: DVec3, aim: DVec3) -> (DVec3, DVec3) {
    let m = unit_or(aim);
    let mut d = square(f, m);
    if d.length() < 0.15 {
        d = m.cross(if m.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }); // along the forearm: the way it can
    }
    let d = unit_or(d);
    (d, if right { 1.0 } else { -1.0 } * unit_or(m.cross(d)))
}

/// Points of the hand relative to its wrist: a box along `d` as far as the shape reaches, across the palm and through it.
fn hand_box(d: DVec3, p: DVec3, long: f64, shape: &str) -> [DVec3; 18] {
    let (reach, half) = hand_box_of(shape).unwrap_or((0.75, 0.022));
    let (d, p) = (unit_or(d), unit_or(p));
    let r = unit_or(d.cross(p));
    std::array::from_fn(|i| {
        let (t, a, b) = ([0.25, 0.6, 1.0][i / 6], [-1.0, 0.0, 1.0][i / 2 % 3], [-1.0, 1.0][i % 2]);
        t * reach * long * d + a * WIDTH * long * r + b * half * p
    })
}

/// The approach's parameter where the hand stops: the hand (`hand(wrist)`: its points with its wrist there, as it turns on the
/// way) comes in along `path(s)` (s = 0 is the place asked for) from s = `far` and stops where the distance from its points to
/// the body first falls to `margin`: 0 when it never does on the way, `far` when it touches even there. Coming from outside,
/// it never ends inside the body.
pub fn sweep<P: AsRef<[DVec3]>>(
    path: impl Fn(f64) -> DVec3,
    hand: impl Fn(DVec3) -> P,
    clear: &Clear,
    margin: f64,
    far: f64,
    step: f64,
) -> f64 {
    let touches = |s: f64| clear(hand(path(s)).as_ref()) <= margin;
    if touches(far) {
        return far;
    }
    let mut s = far;
    while s > 0.0 {
        let next = (s - step).max(0.0);
        if touches(next) {
            let (mut lo, mut hi) = (next, s);
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if touches(mid) { lo = mid } else { hi = mid }
            }
            return hi;
        }
        s = next;
    }
    0.0
}

/// A straight approach to `point` from along `approach` (s in metres).
pub fn line(point: DVec3, approach: DVec3) -> impl Fn(f64) -> DVec3 {
    let a = unit_or(approach);
    move |s| point + a * s
}

/// An approach to `point` swinging the whole arm about `shoulder` from the side `out` (s in radians): the hand stays as far
/// from the shoulder as at the place, so it stays in reach.
fn swing(point: DVec3, shoulder: DVec3, out: DVec3) -> impl Fn(f64) -> DVec3 {
    let v = point - shoulder;
    let mut axis = v.cross(unit_or(out));
    if axis.length() < 1e-9 {
        axis = v.cross(DVec3::NEG_Y);
    }
    let axis = unit_or(axis);
    move |s| shoulder + turned(v, axis, s)
}

/// The place `name` made natural (see the module). A place on a skirt is kept off `cloth` instead of `clear` when it is
/// given: the body and clothes with the skirt the sim moves. A place seen through is moved back square to the line of sight,
/// after the wrist was turned toward its forearm and the approach kept it out, until its part is on the line from the lens to
/// the pupil with the body upright.
pub fn resolve(
    name: &str,
    right: bool,
    marks: &Marks,
    clear: Option<&Clear>,
    cloth: Option<&Clear>,
) -> Result<Resolved> {
    let w = place(name, right, marks)?;
    let clear = if on_cloth(name) { cloth.or(clear) } else { clear };
    let limit = straight(name).unwrap_or(HELD);
    let handle = aim(name).map(|a| mirrored(right, a));
    let hand = |f: DVec3| match handle {
        Some(a) => aimed(right, f, a),
        None if shaped(name) => {
            let d = unit_or(w.dir);
            (d, unit_or(square(w.palm, d)))
        }
        None => natural(w.dir, w.palm, f, limit),
    };
    let written = handle.is_none().then_some(w.dir);
    let own = elbow_pole(name, right, marks);
    let Arm { mut dir, mut palm, mut fore, pole } =
        arm_for(right, marks, w.at, &hand, own, limit, written, [None, None]);
    let (mut at, mut moved) = (w.at, 0.0);
    if let Some(clear) = clear {
        let out = DVec3::new(at.x, at.y - marks.chest.y, 0.0);
        let out = if out.length() > 0.03 { out } else { DVec3::NEG_Y };
        // on its way in the elbow's pole is the one at the place
        let posed = |wrist: DVec3| {
            let (d, p) = hand(forearm(right, marks, wrist, pole));
            hand_box(d, p, marks.hand, w.shape).map(|q| wrist + q)
        };
        let straight_in = |way: DVec3, margin: f64| {
            let path = line(w.at, way);
            let k = sweep(&path, posed, clear, margin, FAR, STEP);
            (k, path(k))
        };
        let (k, to) = if let Some(way) = library::touch(name) {
            straight_in(mirrored(right, way), TOUCH_MARGIN)
        } else if library::out(name).is_some() {
            // the arm out: it swings up and away round the shoulder
            let path = swing(at, marks.arm_of(right), out);
            let margin = if on_cloth(name) { TOUCH_MARGIN } else { MARGIN };
            let k = sweep(&path, posed, clear, margin, SWING.to_radians(), SWING_STEP.to_radians());
            (k, path(k))
        } else if gesture_shape(name).is_some() {
            straight_in(DVec3::NEG_Y, MARGIN) // from the front: the gesture stays on its line of sight
        } else {
            straight_in(out, MARGIN)
        };
        if k != 0.0 {
            moved = (to - at).length();
            at = to;
            fore = forearm(right, marks, at, pole); // the elbow it came in with (its twists a few degrees off)
            (dir, palm) = hand(fore);
        }
    }
    if is_sighted(name) {
        let goal = pupil_at(right, marks);
        for _ in 0..SIGHT_ROUNDS {
            let miss = (goal - sighted(name, right, marks, at, dir, palm)) * DVec3::new(1.0, 0.0, 1.0);
            if miss.length() < SIGHT_TOL {
                break;
            }
            at += miss;
            fore = forearm(right, marks, at, pole);
            (dir, palm) = hand(fore);
        }
    }
    Ok(Resolved { at, dir, palm, shape: Some(Shape::Named(w.shape)), moved, bend: bend(dir, fore), pole })
}

// =========================================================================================================== the moves

/// How a move plays its hands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hands {
    None,
    /// (place, share of the move's time).
    Places(&'static [(&'static str, f64)]),
    /// `place` + `on` on each beat inside it (every n-th of them), or on the entry's `hits`; `off_place` (default `place`) +
    /// `off` halfway to the next; offsets in the character's frame; a move with an off place of its own starts there: its
    /// wind-up.
    Beats { place: &'static str, on: [f64; 3], off_place: Option<&'static str>, off: [f64; 3], every: usize },
    /// The hand is let go to whatever else drives the arm for the move's span.
    Free,
    Gag,
    Mosh,
}

/// Whether a move holds a prop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prop {
    No,
    May,
    Need,
}

/// A head's flick on a move's start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twitch {
    pub deg: f64,
    pub axis: [f64; 3],
    pub dur: f64,
}

/// A move of the library.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub hand: Hands,
    /// Both hands play it; the mic hand too; it needs both free.
    pub both: bool,
    pub mic_ok: bool,
    pub two_hands: bool,
    /// A reaction: the hand is thrown there from where it is on the move's time.
    pub react: bool,
    /// The turns, tilts and the twitch are written for the left hand, and go the other way for the right one.
    pub mirror: bool,
    /// The eye on the other side from the hand winks.
    pub wink: bool,
    /// It reads `hits`, `accents`, `chore`, a prop.
    pub hits: bool,
    pub accents: bool,
    pub chore: bool,
    pub prop: Prop,
    /// Degrees held over the move, in [`BODY`]'s order.
    pub body: [f64; 6],
    pub twitch: Option<Twitch>,
    /// (semantic morph, value) held over it.
    pub face: &'static [(&'static str, f64)],
    /// The entry keys only it (and its like) reads.
    pub keys: &'static [&'static str],
}

impl Move {
    pub const NONE: Move = Move {
        hand: Hands::None,
        both: false,
        mic_ok: false,
        two_hands: false,
        react: false,
        mirror: false,
        wink: false,
        hits: false,
        accents: false,
        chore: false,
        prop: Prop::No,
        body: [0.0; 6],
        twitch: None,
        face: &[],
        keys: &[],
    };
}

/// The perform keys a move holds, degrees.
pub const BODY: [&str; 6] = ["lean", "tilt", "turn", "head_tilt", "head_turn", "head_nod"];
/// Those that a mirrored move turns the other way.
const MIRRORED: [bool; 6] = [false, true, true, true, true, false];
