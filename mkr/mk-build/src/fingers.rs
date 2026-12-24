//! Finger shapes: how far each finger's first three joints bend toward the palm, as a preset name or a table; how far
//! the fingers fan apart; and a thumb solved per hand where a shape needs it to touch something.
//!
//! [`curls`] gives every finger's three bends in degrees; [`spreads`] the degrees each finger's base joint turns away from
//! the middle finger in the plane of the palm (the thumb away from the index). [`joints`] turns a shape into the rotation
//! of every joint of a hand from its rest bones (each finger curled about its own flexion axis, its first segment x the
//! palm normal, its base first turned about the palm normal by its spread), what the pose stage keys, and [`pose`] into
//! where its joints and tips go: the moves library places a gesture by where the posed hand's fingertips are.
//!
//! A thumb can be solved instead of curled by angles ([`Thumb`]). Curled about the flexion axis of the other fingers, a
//! thumb only swings out of the palm's plane: it can neither fold across the palm nor turn its pad to a fingertip, and
//! every model holds its thumb at rest its own way, so one table of angles cannot make it touch anything on every model.
//! Grade B.

use crate::nums::{Table, float, rotation, solve, square, turned, unit, unknown_keys};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use serde_json::Value;

/// The fingers' names; everything per finger is in this order.
pub const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "little"];
pub const THUMB: usize = 0;
pub const INDEX: usize = 1;
pub const MIDDLE: usize = 2;
pub const RING: usize = 3;
pub const LITTLE: usize = 4;

/// The share of `spread` each finger fans out.
pub const SPREAD: [f64; 5] = [0.8, 1.0, 0.0, 0.6, 1.2];

/// A thumb solved per hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thumb {
    /// Folded over the curled middle finger, as a fist holds it ([`tuck_thumb`]).
    Tuck,
    /// Its tip meets the index's tip, closing a ring of the two.
    Ring,
    /// Its last segment lies across the index's last one, the two tips just past each other: the finger heart.
    Cross,
}

pub const THUMBS: [(&str, Thumb); 3] = [("tuck", Thumb::Tuck), ("ring", Thumb::Ring), ("cross", Thumb::Cross)];

type Curl = [f64; 3];

/// Preset, the fingers' bend per joint, the thumb's, a solved thumb.
const PRESETS: [(&str, Curl, Curl, Option<Thumb>); 5] = [
    ("flat", [0.0; 3], [0.0; 3], None),
    ("relaxed", [14.0, 22.0, 14.0], [8.0, 10.0, 8.0], None),
    ("curled", [35.0, 50.0, 35.0], [14.0, 18.0, 14.0], None),
    ("fist", [80.0, 95.0, 65.0], [25.0, 35.0, 40.0], None),
    ("point", [80.0, 95.0, 65.0], [0.0; 3], Some(Thumb::Tuck)),
];

/// The tucked thumb's tip rests this share of the middle finger's length from its bones ...
const TUCK_GAP: f64 = 0.22;
/// ... the rest of it stays this share away from the middle and index fingers' bones ...
const TUCK_CLEAR: f64 = 0.18;
/// ... all to within this share; the least turned of those thumbs wins ...
const TUCK_SLACK: f64 = 0.04;
/// ... its tip at most this share of the index-middle knuckle spacing short of their midline.
const TUCK_ACROSS: f64 = 0.25;
/// An opposed thumb's five angles (deg), the least and the most: the base swung out of the palm's plane and away from the
/// index in it and rolled about its length, its middle and last joints bent toward its pad; and what each degree costs
/// (the base turns the most).
const OPPOSE_LO: [f64; 5] = [-15.0, -40.0, -40.0, -10.0, -20.0];
const OPPOSE_HI: [f64; 5] = [70.0, 45.0, 50.0, 70.0, 85.0];
const OPPOSE_COST: [f64; 5] = [1.0, 1.0, 1.0, 0.6, 0.4];
/// The share of the middle finger's length the thumb's other joints keep from the fingers' bones.
const OPPOSE_CLEAR: f64 = 0.14;
/// A finger's skin radius as a share of the middle finger's length (without the skin's own).
pub const RADIUS: f64 = 0.05;
/// The crossing: this share along the thumb's last segment and along the index's last one, at this angle.
const CROSS_AT: (f64, f64) = (0.55, 0.45);
const CROSS_DEG: f64 = 75.0;
/// The ring: the cosine between the thumb's and the index's last segments (round, not a beak).
const RING_DOT: f64 = -0.3;

/// A typical left hand at rest, in its own frame: x the way the wrist bone points (where a hand's `dir` points it), y its
/// palm normal (where `palm` faces it) square to x, z = x cross y; shares of the wrist-to-middle-fingertip length. The
/// moves library falls back on it for a member whose fingers it cannot read.
pub const HAND: [[[f64; 3]; 4]; 5] = [
    [[0.156, 0.095, -0.147], [0.277, 0.108, -0.208], [0.396, 0.116, -0.201], [0.628, 0.151, -0.173]],
    [[0.451, 0.025, -0.118], [0.6, 0.031, -0.115], [0.708, 0.034, -0.112], [0.922, 0.056, -0.103]],
    [[0.462, -0.011, 0.006], [0.633, 0.003, 0.008], [0.765, 0.018, 0.008], [1.0, 0.025, 0.011]],
    [[0.449, -0.003, 0.121], [0.602, 0.019, 0.121], [0.717, 0.037, 0.118], [0.932, 0.067, 0.119]],
    [[0.413, 0.023, 0.228], [0.517, 0.021, 0.227], [0.618, 0.03, 0.227], [0.82, 0.046, 0.224]],
];

/// A hand at rest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hand {
    /// Each finger's joint heads, then its tip bone; empty for a finger the hand lacks.
    pub points: [Vec<DVec3>; 5],
    /// Out of the palm, the way the fingers curl.
    pub palm: DVec3,
    /// Where each finger's skin ends ([`finger_end`]).
    pub tips: [Option<DVec3>; 5],
    /// The skin's radius about each finger's last segment.
    pub radii: [Option<f64>; 5],
}

impl Hand {
    /// Where the finger's skin ends at rest, else its chain's last point.
    fn tip(&self, f: usize) -> DVec3 {
        self.tips[f].unwrap_or_else(|| self.points[f][self.points[f].len() - 1])
    }
}

/// The joints' rotations of each finger, each relative to the joint before it; None for a finger left out.
pub type Joints = [Option<Vec<DMat3>>; 5];

/// The solved thumb a shape asks for, None for a thumb curled by angles.
pub fn thumb_mode(spec: &Value) -> Option<Thumb> {
    match spec {
        Value::String(s) => PRESETS.iter().find(|p| p.0 == s)?.3,
        Value::Object(t) => named_thumb(t.get("thumb")?),
        _ => None,
    }
}

fn named_thumb(v: &Value) -> Option<Thumb> {
    THUMBS.iter().find(|(n, _)| v == n).map(|t| t.1)
}

/// Degrees of the first three joints of every finger. `spec` is a preset name ("point" leaves the index straight) or a
/// table {finger: [a, b, c], spread} where a finger left out, or a joint left off the end of its list, stays straight. A
/// solved thumb is straight here: [`joints`] solves it per hand.
pub fn curls(spec: &Value) -> Result<[Curl; 5]> {
    let table = match spec {
        Value::String(s) => {
            let Some((_, fingers, thumb, _)) = PRESETS.iter().find(|p| p.0 == s) else {
                let have = sorted(PRESETS.iter().map(|p| p.0));
                bail!("finger preset {} (have {have}, or a table {{finger: [a, b, c]}})", s.repr());
            };
            let index = if s == "point" { [0.0; 3] } else { *fingers };
            return Ok([*thumb, index, *fingers, *fingers, *fingers]);
        }
        Value::Object(t) => t,
        _ => bail!("fingers: a preset name or a table {{finger: [a, b, c]}}, got {}", spec.repr()),
    };
    let mut bad = unknown_keys(table, &FINGERS);
    bad.retain(|k| *k != "spread");
    if !bad.is_empty() {
        bail!("fingers {}: unknown (have {} and spread)", bad.repr(), FINGERS.to_vec().repr());
    }
    let mut out = [[0.0; 3]; 5];
    for (f, name) in FINGERS.iter().enumerate() {
        let Some(v) = table.get(*name) else { continue };
        if f == THUMB && named_thumb(v).is_some() {
            continue;
        }
        let list = v.as_array().map_or(std::slice::from_ref(v), Vec::as_slice);
        if list.len() > 3 || !list.iter().all(Value::is_number) {
            let or = if f == THUMB { " or one of tuck, ring, cross" } else { "" };
            bail!("fingers.{name}: give up to three angles in degrees{or}, got {}", v.repr());
        }
        for (slot, a) in out[f].iter_mut().zip(list) {
            *slot = float(a)?;
        }
    }
    Ok(out)
}

/// Degrees each finger's base joint turns away from the middle finger in the plane of the palm (the thumb away from the
/// index): a table's `spread` (the index's; the others fan by [`SPREAD`]'s shares, the middle finger stays) or {finger:
/// deg}; nothing for a preset name or a table without it. Negative closes the fingers together.
pub fn spreads(spec: &Value) -> Result<[f64; 5]> {
    match spec.as_object().and_then(|t| t.get("spread")) {
        None | Some(Value::Null) => Ok([0.0; 5]),
        Some(Value::Object(t)) => {
            if !unknown_keys(t, &FINGERS).is_empty() || !t.values().all(Value::is_number) {
                let have = FINGERS.to_vec().repr();
                bail!("fingers.spread: degrees, or {{finger: degrees}} for {have}, got {}", spec["spread"].repr());
            }
            Ok(FINGERS.map(|f| t.get(f).and_then(Value::as_f64).unwrap_or(0.0)))
        }
        Some(v) => {
            let deg = v
                .as_f64()
                .ok_or_else(|| anyhow!("fingers.spread: degrees, or {{finger: degrees}}, got {}", v.repr()))?;
            Ok(SPREAD.map(|s| deg * s))
        }
    }
}

fn rot(axis: DVec3, deg: f64) -> DMat3 {
    rotation(axis, deg.to_radians())
}

/// The posed points and frames of a finger's chain: its rest points (heads, then the tip) with each joint turned by its
/// rotation relative to the joint before it (a bone's pose relative to its parent's, in the rest frame of the points).
pub fn chain(points: &[DVec3], rotations: &[DMat3]) -> (Vec<DVec3>, Vec<DMat3>) {
    let (mut d, mut at) = (DMat3::IDENTITY, points[0]);
    let mut out = Vec::with_capacity(points.len());
    out.push(at);
    let frames = rotations
        .iter()
        .zip(points.windows(2))
        .map(|(r, seg)| {
            d *= *r;
            at += d * (seg[1] - seg[0]);
            out.push(at);
            d
        })
        .collect();
    (out, frames)
}

/// The joints' rotations of a finger curled by `angles` (deg per joint, toward the palm) about its flexion axis, its base
/// first turned by `spread` (deg) about the palm normal away from the base point `reference` (the middle finger's; the
/// index's for the thumb).
pub fn curled(points: &[DVec3], palm: DVec3, angles: &[f64], reference: Option<DVec3>, spread: f64) -> Vec<DMat3> {
    let d = unit(points[1] - points[0]);
    let axis = unit(d.cross(palm));
    let mut base = DMat3::IDENTITY;
    if let Some(reference) = reference.filter(|_| spread != 0.0) {
        let away = square(points[0] - reference, palm);
        if away.length() > 1e-9 {
            let spin = d.cross(unit(away));
            if spin.length() > 1e-9 {
                base = rot(unit(spin), spread);
            }
        }
    }
    let n = angles.len().min(points.len() - 1);
    (0..n).map(|i| if i == 0 { base * rot(axis, angles[0]) } else { rot(axis, angles[i]) }).collect()
}

/// The point where a finger's skin ends along its last segment and the skin's radius about that segment, from its rest
/// chain (its joints' heads, then its tip bone's) and the rest positions of the skin its last bone moves most; None with
/// too little skin. A model's tip bone may stand well past the fingertip or short of it.
pub fn finger_end(points: &[DVec3], skin: &[DVec3]) -> Option<(DVec3, f64)> {
    if skin.len() < 4 {
        return None;
    }
    let [.., a, b] = *points else { return None };
    let d = unit(b - a);
    let far = skin.iter().map(|p| (*p - a).dot(d)).fold(f64::NEG_INFINITY, f64::max);
    let off: Vec<f64> = skin.iter().map(|p| (*p - a - (*p - a).dot(d) * d).length()).collect();
    Some((a + d * far, np::median(&off)))
}

/// The rotation of each joint (relative to the joint before it, in the frame of the hand's points) that gives the hand
/// (`right` or left) the shape `spec`. An error when a solved thumb lacks the chains it is solved against.
pub fn joints(hand: &Hand, spec: &Value, right: bool) -> Result<Joints> {
    let (mut angles, mut spread) = (curls(spec)?, spreads(spec)?);
    let mode = thumb_mode(spec);
    let there = |f: usize, n: usize| hand.points[f].len() >= n.max(2);
    let palm = unit(hand.palm);
    if mode == Some(Thumb::Tuck) && there(THUMB, 3) && there(INDEX, 3) && there(MIDDLE, 3) {
        let p = &hand.points;
        (spread[THUMB], angles[THUMB]) =
            tuck_thumb(&p[THUMB], &p[INDEX], &p[MIDDLE], palm, &angles[INDEX], &angles[MIDDLE])?;
    }
    let solved = matches!(mode, Some(Thumb::Ring | Thumb::Cross));
    let mut out = Joints::default();
    for f in 0..5 {
        if !there(f, 2) || (f == THUMB && solved) {
            continue;
        }
        let by = if f == THUMB { INDEX } else { MIDDLE };
        let reference = (f != MIDDLE && there(by, 2)).then(|| hand.points[by][0]);
        out[f] = Some(curled(&hand.points[f], palm, &angles[f], reference, spread[f]));
    }
    if let Some(mode) = mode.filter(|_| solved && there(THUMB, 2)) {
        let (Some(index), Some(middle), true) = (&out[INDEX], &out[MIDDLE], there(THUMB, 3) && there(INDEX, 4)) else {
            let name = if mode == Thumb::Ring { "ring" } else { "cross" };
            bail!(
                "fingers: a {name} thumb needs the hand's thumb (3 or more bones), index (3 bones and its tip) and \
                 middle finger"
            );
        };
        out[THUMB] = Some(oppose_thumb(hand, right, index, middle, mode).1);
    }
    Ok(out)
}

/// Where a posed hand's joints and tips are.
#[derive(Clone, Debug, Default)]
pub struct Posed {
    /// Each finger's joints, then its tip bone; empty for a finger left out.
    pub points: [Vec<DVec3>; 5],
    /// Where the fingers' skin ends.
    pub tips: [DVec3; 5],
}

/// Where the joints and tips go when the hand at rest takes the shape `spec` ([`joints`]).
pub fn pose(hand: &Hand, spec: &Value, right: bool) -> Result<Posed> {
    let mut out = Posed::default();
    for (f, rots) in joints(hand, spec, right)?.iter().enumerate() {
        let Some(rots) = rots else { continue };
        let p = &hand.points[f];
        let (pts, frames) = chain(p, rots);
        out.tips[f] = pts[pts.len() - 2] + frames[frames.len() - 1] * (hand.tip(f) - p[p.len() - 2]);
        out.points[f] = pts;
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------------ the tuck

/// The points of a finger's chain (its joints' heads, then its tip) with its joints curled by `angles` (deg) about the
/// finger's flexion axis.
pub fn posed(points: &[DVec3], palm: DVec3, angles: &[f64]) -> Vec<DVec3> {
    let axis = unit(unit(points[1] - points[0]).cross(palm));
    let (mut at, mut total) = (points[0], 0.0);
    let mut out = vec![at];
    for (seg, a) in points.windows(2).zip(angles) {
        total += a; // one axis: the curls add up
        at += turned(seg[1] - seg[0], axis, f64::to_radians(total));
        out.push(at);
    }
    out
}

/// The distance of `x` to the segment a-b.
fn seg_dist(x: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let t = ((x - a).dot(ab) / ab.dot(ab).max(1e-12)).clamp(0.0, 1.0);
    (x - (a + t * ab)).length()
}

fn length(points: &[DVec3]) -> f64 {
    points.windows(2).map(|s| (s[1] - s[0]).length()).sum()
}

/// (spread, the three bends), degrees, that fold the thumb over the curled middle finger, from the rest points (heads,
/// then tip) of the thumb, index and middle fingers and the rest palm normal. A grid search: the thumb's tip [`TUCK_GAP`]
/// of the middle finger's length from its middle and end segments and across it (else it stands up beside the index),
/// every other point of it at least [`TUCK_CLEAR`] away from both fingers' bones; then the least turning, the base joint
/// costing most.
pub fn tuck_thumb(
    th: &[DVec3],
    ix: &[DVec3],
    md: &[DVec3],
    palm: DVec3,
    index_curls: &Curl,
    middle_curls: &Curl,
) -> Result<(f64, Curl)> {
    if md.len() < 4 {
        bail!("fingers: a tucked thumb needs the middle finger's three bones and its tip");
    }
    let hand = length(md);
    let (m, x) = (posed(md, palm, middle_curls), posed(ix, palm, index_curls));
    let bones: Vec<(DVec3, DVec3)> = m.windows(2).chain(x.windows(2)).map(|s| (s[0], s[1])).collect();
    let d = unit(th[1] - th[0]);
    let spin = unit(d.cross(unit(square(th[0] - ix[0], palm))));
    let axis = unit(d.cross(palm));
    let near = |p: DVec3| bones.iter().fold(f64::INFINITY, |n, b| n.min(seg_dist(p, b.0, b.1)));
    let side = square(md[0] - ix[0], palm); // index -> middle, in the palm
    let (side_unit, short, middle) = (unit(side), TUCK_ACROSS * side.length(), 0.5 * (ix[0] + md[0]));
    // a segment turned by the curls so far and the spread; the point it ends at, and how near it comes on the way
    let n = th.len() - 1;
    let go = |i: usize, at: DVec3, curl: f64, spread: f64| {
        let v = turned(turned(th[i + 1] - th[i], axis, curl.to_radians()), spin, spread.to_radians());
        let end = at + v;
        let half = near(0.5 * (at + end));
        (end, if i + 1 < n { half.min(near(end)) } else { half })
    };
    let mut found: Option<(f64, (f64, Curl))> = None; // within the slack: the least effort
    let mut best = (f64::INFINITY, (0.0, [0.0; 3])); // else the least miss
    for s in (0..21).map(|i| -80.0 + 5.0 * i as f64) {
        for a in (0..7).map(|i| -20.0 + 10.0 * i as f64) {
            let (p1, near1) = go(0, th[0], a, s);
            for b in (0..10).map(|i| 10.0 * i as f64) {
                let (p2, near2) = if n > 1 { go(1, p1, a + b, s) } else { (p1, f64::INFINITY) };
                for c in (0..10).map(|i| 10.0 * i as f64) {
                    let (tip, near3) = if n > 2 { go(2, p2, a + b + c, s) } else { (p2, f64::INFINITY) };
                    let gap = seg_dist(tip, m[1], m[2]).min(seg_dist(tip, m[2], m[3]));
                    let miss = (gap - TUCK_GAP * hand).abs()
                        + (TUCK_CLEAR * hand - near1.min(near2).min(near3)).max(0.0);
                    let across = (tip - middle).dot(side_unit) + short;
                    let effort = 2.0 * (s.abs() + a.abs()) + 0.3 * (b + c);
                    let at = (s, [a, b, c]);
                    if miss <= TUCK_SLACK * hand && across >= 0.0 && found.is_none_or(|f| effort < f.0) {
                        found = Some((effort, at));
                    }
                    let off = miss - across.min(0.0);
                    if off < best.0 {
                        best = (off, at);
                    }
                }
            }
        }
    }
    Ok(found.unwrap_or(best).1)
}

// --------------------------------------------------------------------------------------------------------- opposition

/// The hand's thumb side: from its little finger's base (the middle finger's without one) to its index's, in the plane of
/// the palm.
fn radial(hand: &Hand, palm: DVec3) -> DVec3 {
    let other = if hand.points[LITTLE].len() >= 2 { LITTLE } else { MIDDLE };
    unit(square(hand.points[INDEX][0] - hand.points[other][0], palm))
}

/// The axes an opposed thumb turns about: + swings it out of the palm's plane toward the palm side, + away from the index
/// in that plane, + rolls it the same way on either hand, + bends it toward its pad.
#[derive(Clone, Copy, Debug)]
pub struct ThumbAxes {
    pub palmar: DVec3,
    pub radial: DVec3,
    pub roll: DVec3,
    pub flex: DVec3,
}

/// The thumb's axes, from the hand at rest: its way is its second joint to its tip, its pad the side it bends toward at
/// its last joint (ulnar and toward the palm when the rest chain is straight).
pub fn thumb_axes(hand: &Hand, right: bool) -> ThumbAxes {
    let t = &hand.points[THUMB];
    let palm = unit(hand.palm);
    let radial = radial(hand, palm);
    let n = t.len();
    let d = unit(t[n - 1] - t[if n > 3 { 1 } else { 0 }]);
    let mut bend = square(unit(t[n - 1] - t[n - 2]) - unit(t[n - 2] - t[n - 3]), d);
    if bend.length() < 0.02 {
        bend = square(palm - radial, d);
    }
    ThumbAxes {
        palmar: unit(d.cross(palm)),
        radial: unit(d.cross(radial)),
        roll: if right { d } else { -d },
        flex: unit(d.cross(unit(bend))),
    }
}

/// The joints' rotations of an opposed thumb of `n` joints: its base turned by its palmar and radial swings and its roll,
/// its other joints bent toward its pad, `angles` (deg) in that order.
pub fn opposed(axes: &ThumbAxes, angles: &[f64; 5], n: usize) -> Vec<DMat3> {
    let base = rot(axes.palmar, angles[0]) * rot(axes.radial, angles[1]) * rot(axes.roll, angles[2]);
    std::iter::once(base).chain(angles[3..].iter().take(n - 1).map(|a| rot(axes.flex, *a))).collect()
}

/// The residuals an opposed thumb is solved by: what it misses by, what it comes too near, what it turns.
type Residuals = [f64; 13];

fn dot(a: &Residuals, b: &Residuals) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn clip(x: [f64; 5]) -> [f64; 5] {
    std::array::from_fn(|j| x[j].clamp(OPPOSE_LO[j], OPPOSE_HI[j]))
}

/// The angles in their range that bring the residuals nearest zero from `x0` (Levenberg-Marquardt, the slopes by central
/// differences), and the sum of the squared residuals.
fn least_squares(res: impl Fn(&[f64; 5]) -> Residuals, x0: [f64; 5]) -> ([f64; 5], f64) {
    let mut x = clip(x0);
    let mut r = res(&x);
    let (mut cost, mut lam) = (dot(&r, &r), 1e-2);
    for _ in 0..60 {
        let slopes: [Residuals; 5] = std::array::from_fn(|j| {
            let (mut hi, mut lo) = (x, x);
            hi[j] += 0.25;
            lo[j] -= 0.25;
            let (hi, lo) = (clip(hi), clip(lo));
            let (a, b, w) = (res(&hi), res(&lo), (hi[j] - lo[j]).max(1e-9));
            std::array::from_fn(|k| (a[k] - b[k]) / w)
        });
        let a: [[f64; 5]; 5] = std::array::from_fn(|i| std::array::from_fn(|j| dot(&slopes[i], &slopes[j])));
        let g: [f64; 5] = std::array::from_fn(|j| dot(&slopes[j], &r));
        let mut step = None;
        for _ in 0..10 {
            let mut damped = a;
            for (j, row) in damped.iter_mut().enumerate() {
                row[j] += lam * (a[j][j] + 1e-6);
            }
            let by = solve(damped, g);
            let next = clip(std::array::from_fn(|j| x[j] - by[j]));
            let rn = res(&next);
            let c = dot(&rn, &rn);
            if c < cost - 1e-12 {
                step = Some((0..5).map(|j| (next[j] - x[j]).abs()).fold(0.0, f64::max));
                (x, r, cost, lam) = (next, rn, c, lam / 3.0);
                break;
            }
            lam *= 4.0;
        }
        if step.is_none_or(|s| s < 1e-3) {
            break;
        }
    }
    (x, cost)
}

/// The five angles (deg, [`opposed`]'s order) and the joints' rotations of the thumb that meets its index as `mode` says,
/// the index and middle finger posed by their joints: solved from a few starts for the least squares of what it misses by
/// (in hundredths of the middle finger's length), how far its other joints come nearer to the index and middle fingers
/// than [`OPPOSE_CLEAR`], and its turning. The fingers end where their skin does and touch skin on skin (the hand's
/// `radii`; else [`RADIUS`] of the middle finger's length).
///
/// A ring: the two fingertips meet, the last segments at [`RING_DOT`]. A cross: the thumb's last segment lies on the
/// index's last one, on its thumb's side, at [`CROSS_AT`] along each, crossing at [`CROSS_DEG`] in the plane square to the
/// index's side.
pub fn oppose_thumb(
    hand: &Hand,
    right: bool,
    index_joints: &[DMat3],
    middle_joints: &[DMat3],
    mode: Thumb,
) -> ([f64; 5], Vec<DMat3>) {
    let palm = unit(hand.palm);
    let (t, ix, md) = (&hand.points[THUMB], &hand.points[INDEX], &hand.points[MIDDLE]);
    let long = length(md);
    let per = 0.01 * long;
    let touch: f64 =
        [THUMB, INDEX].iter().map(|&f| hand.radii[f].filter(|r| *r != 0.0).unwrap_or(RADIUS * long)).sum();
    let axes = thumb_axes(hand, right);
    let ((i, fi), (m, _)) = (chain(ix, index_joints), chain(md, middle_joints));
    let (i_last, f_last) = (i[i.len() - 2], fi[fi.len() - 1]);
    let i_tip = i_last + f_last * (hand.tip(INDEX) - ix[ix.len() - 2]);
    let t_tip = hand.tip(THUMB) - t[t.len() - 2]; // from its last joint, at rest
    let n = t.len() - 1;
    let i_dir = unit(i_tip - i_last);
    let mut lateral = f_last * unit(unit(ix[1] - ix[0]).cross(palm)); // the index's flexion axis as it is posed ...
    if lateral.dot(radial(hand, palm)) <= 0.0 {
        lateral = -lateral; // ... toward the thumb's side
    }
    let bones = [(i[0], i[1]), (i[1], i[2]), (m[0], m[1])];
    let clear = OPPOSE_CLEAR * long;
    let cross_cos = CROSS_DEG.to_radians().cos();
    let res = |x: &[f64; 5]| -> Residuals {
        let base = rot(axes.palmar, x[0]) * rot(axes.radial, x[1]) * rot(axes.roll, x[2]);
        // the chain by hand: the base, then as many bends as the thumb has joints
        let (mut d, mut at) = (base, t[0]);
        let mut p = [at; 3];
        for k in 0..n - 1 {
            at += d * (t[k + 1] - t[k]);
            if k < 2 {
                p[k + 1] = at;
            }
            d *= rot(axes.flex, *x.get(3 + k).unwrap_or(&0.0));
        }
        if n == 2 {
            p[2] = at + d * (t[2] - t[1]);
        }
        let tip = at + d * t_tip;
        let t_dir = unit(tip - at);
        let mut out = [0.0; 13];
        let miss = match mode {
            Thumb::Cross => {
                let want = i_last + CROSS_AT.1 * (i_tip - i_last) + touch * lateral;
                out[3] = 10.0 * t_dir.dot(lateral);
                out[4] = 10.0 * (t_dir.dot(i_dir) - cross_cos);
                at + CROSS_AT.0 * (tip - at) - want
            }
            _ => {
                out[3] = 10.0 * (t_dir.dot(i_dir) - RING_DOT);
                tip - i_tip
            }
        };
        out[..3].copy_from_slice(&(miss / per).to_array());
        for (k, q) in [p[1], 0.5 * (p[0] + p[1]), 0.5 * (p[1] + p[2])].into_iter().enumerate() {
            let gap = bones.iter().fold(f64::INFINITY, |g, b| g.min(seg_dist(q, b.0, b.1)));
            out[5 + k] = (clear - gap).max(0.0) / per;
        }
        for k in 0..5 {
            out[8 + k] = OPPOSE_COST[k] * x[k] / 20.0;
        }
        out
    };
    let starts =
        [[0.0; 5], [30.0, 0.0, 20.0, 20.0, 20.0], [20.0, -20.0, 30.0, 30.0, 40.0], [45.0, 15.0, 10.0, 10.0, 30.0]];
    let mut best = ([0.0; 5], f64::INFINITY);
    for start in starts {
        let got = least_squares(res, start);
        if got.1 < best.1 - 1e-9 {
            best = got;
        }
    }
    (best.0, opposed(&axes, &best.0, n))
}

/// A hand read from JSON data: {"points": {finger: [[x, y, z], ...]}, "palm", "tips", "radii"}.
pub fn read_hand(t: &Table) -> Result<Hand> {
    let mut out = Hand { palm: crate::nums::vec3_at(t, "palm")?, ..Default::default() };
    let part = |key: &str| t.get(key).and_then(Value::as_object);
    for (f, name) in FINGERS.iter().enumerate() {
        if let Some(v) = part("points").and_then(|p| p.get(*name)).and_then(Value::as_array) {
            out.points[f] = v.iter().map(crate::nums::vec3).collect::<Result<_>>()?;
        }
        out.tips[f] = part("tips").and_then(|p| p.get(*name)).map(crate::nums::vec3).transpose()?;
        out.radii[f] = part("radii").and_then(|p| p.get(*name)).map(float).transpose()?;
    }
    Ok(out)
}
