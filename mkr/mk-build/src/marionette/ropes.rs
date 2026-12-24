//! What a marionette set free, and tails alone, draw from where the member ended up on every frame:
//! - the threads while it sits on them: from their anchors to where they meet it, gathered by its fist (anchor, the scissors'
//!   cut point, the fist, the body), each blended from its own line into the gathered one as the fist sweeps it in;
//! - the scissors: lying where they lie, taken into the hand (their grip where the fingers are, their blades along them), their
//!   blades opening as they come up and shut ON the snip, let go and falling;
//! - after the snip: the pieces left on the falling control and the tails left on the member, both ropes ([`super::tails`]), the
//!   tails held in the fist until it lets go; over a haul, the tails gathered to the hand's point, the head's and the back's run
//!   down behind the member, then let go as it falls;
//! - for a member with no control: six tails tied to it, settled on the first frame of each span it is shown in.
//!
//! The ropes run on the member's motion as it was before it was stepped (each held pose's span filled in from it to the next)
//! and are drawn held on its steps, so they move with it on twos without the jolts of its steps. Points grade B (1e-9 m where
//! the ropes' own chaos allows), choices grade A.

use super::free::{APPROACH, CUT_ABOVE, Moments, Phase, SHOWN_AFTER_SNIP, gathered, moments, phases, scissors_hold, snapped, tail_runs};
use super::tails::{self, Air, Pinned, Push, Run, arc, resample};
use super::PARTS;
use super::threads::Thread;
use super::{GRAVITY, Part, Plan, Side, held, sag};
use crate::maths::{along_points, arclen};
use crate::nums::nearest_rotation;
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::xf::{Matrix3, Matrix4, Quaternion, Vector3};
use rayon::prelude::*;
use serde::Serialize;
use std::ops::{Add, Mul, Range};

/// m: the bundle runs through the fist this far into the palm from the middle finger's root.
const FIST_IN: f64 = 0.022;
/// m from the wrist along the hand and out from its palm: where it holds the scissors' loops.
const GRIP: [f64; 2] = [0.06, 0.03];
/// A rope's particles.
pub const PARTICLES: usize = 40;
/// m behind the head's middle a thread runs round the back of it (the hair's thickness).
const SKULL: f64 = 0.105;
/// m: the gathered threads run up together this far from the cut before they part.
const BUNDLE_UP: f64 = 0.65;
/// m each side of the cut the parted ends spring apart on the snip.
const PART_GAP: f64 = 0.015;
/// m from the cut point over the fist: the open blades hold the bundle within the first, the fist alone beyond the second (on
/// their way up they never pull it aside).
const BLADES_AT: [f64; 2] = [0.06, 0.15];
/// s a cut piece takes to whip up through its eye.
const WHIP: f64 = 0.12;

// ----------------------------------------------------------------------------------------------------- the steps
/// The number of the frame each of `n` frames' picture is held from: its step's inside a stepped window, its own outside.
/// `first` is the first frame, `windows` each window's steps with the frame it ends on.
pub fn held_from(first: i64, n: usize, windows: &[(&[i64], i64)]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let end = first + n as i64;
    for (steps, to) in windows {
        for (k, &a) in steps.iter().enumerate().filter(|s| (first..end).contains(s.1)) {
            let b = steps.get(k + 1).copied().unwrap_or(*to);
            (a..b.min(end)).for_each(|f| idx[(f - first) as usize] = (a - first) as usize);
        }
    }
    idx
}

/// Values sampled on frames held on steps, each held span filled in evenly from its step to the next: the motion as it was
/// before it was stepped.
pub fn unstepped<T: Copy + Add<Output = T> + Mul<f64, Output = T>>(x: &[T], idx: &[usize]) -> Vec<T> {
    let mut out = x.to_vec();
    let own: Vec<usize> = (0..idx.len()).filter(|i| idx[*i] == *i).collect();
    for w in own.windows(2) {
        for i in w[0] + 1..w[1] {
            let u = (i - w[0]) as f64 / (w[1] - w[0]) as f64;
            out[i] = x[w[0]] * (1.0 - u) + x[w[1]] * u;
        }
    }
    out
}

/// [`unstepped`] of rotations: the nearest rotations to the blends.
pub fn unstepped_turns(r: &[DMat3], idx: &[usize]) -> Vec<DMat3> {
    unstepped(r, idx).iter().map(|m| nearest_rotation(*m).unwrap_or(*m)).collect()
}

// ------------------------------------------------------------------------------------------------------- the member
/// Where a hand's bones are on every frame.
#[derive(Clone, Debug, Default)]
pub struct HandBones {
    pub wrist: Vec<DVec3>,
    pub index: Vec<DVec3>,
    pub middle: Vec<DVec3>,
    pub little: Vec<DVec3>,
    /// Whether (index root - wrist) x (little root - wrist) points into the palm (down at rest), or out of it.
    pub palm_in: bool,
}

/// Where the member is on every frame, after it was stepped.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    /// Where the threads' anchors on the control are, and where they meet the member.
    pub anchors: Vec<[DVec3; 6]>,
    pub ends: Vec<[DVec3; 6]>,
    pub hands: [HandBones; 2],
    pub head: Vec<DVec3>,
    pub neck: Vec<DVec3>,
    pub chest: Vec<DVec3>,
    pub hips: Vec<DVec3>,
    /// The body's axes: x its left, y its back, z up.
    pub axes: Vec<DMat3>,
    /// Where a hand gathers the tails for a haul.
    pub grab: Vec<DVec3>,
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

/// (along the hand, into its palm) on a frame.
fn hand_axes(h: &HandBones, i: usize) -> (DVec3, DVec3) {
    let w = h.wrist[i];
    let along = unit(h.middle[i] - w);
    let palm = unit((h.index[i] - w).cross(h.little[i] - w)) * if h.palm_in { 1.0 } else { -1.0 };
    (along, unit(palm - palm.dot(along) * along))
}

// ---------------------------------------------------------------------------------------------------- the scissors
/// The scissors as they stand: their matrix where they lie, the inverse of the frame they are keyed in, and in their own frame
/// where a hand holds them and where they cut.
#[derive(Clone, Copy, Debug)]
pub struct Scissors {
    pub lies: Matrix4,
    pub to_parent: Matrix4,
    pub hold: Vector3,
    pub cut: Vector3,
}

/// The scissors' keys, one a frame, how far their blades are open, and where they cut in the world.
#[derive(Clone, Debug, Default)]
pub struct ScissorsKeys {
    pub loc: Vec<Vector3>,
    /// As they come from the turns: which of a turn's two signs is the keying's to choose.
    pub rot: Vec<Quaternion>,
    pub open: Vec<f64>,
    pub cut: Vec<DVec3>,
    /// Frames they are in the hand.
    pub held: usize,
}

fn wide(m: Matrix3) -> DMat3 {
    DMat3::from(m)
}

/// The scissors on every frame: lying where they lie, in the hand, let go and falling (then lying where they land), their
/// blades opening as they come up and shut ON the snip. `floor`: its height.
fn scissors(ts: &[f64], p: &Plan, m: &Moments, idx: &[usize], seen: &Seen, s: &Scissors, floor: f64) -> ScissorsKeys {
    let n = ts.len();
    let hold = scissors_hold(ts, p, m);
    let hand = &seen.hands[hold.side as usize];
    let grip = DVec3::from(s.hold);
    // the blades along the fingers, the face the card's grip has its palm on (-y) the hand's
    let (turns, places): (Vec<DMat3>, Vec<DVec3>) = (0..n)
        .map(|i| {
            let (along, palm) = hand_axes(hand, i);
            let r = DMat3::from_cols((-palm).cross(along), -palm, along);
            (r, hand.wrist[i] + GRIP[0] * along + GRIP[1] * palm - r * grip)
        })
        .unzip();
    let r0 = s.lies.to_3x3().normalized();
    let (mut rot, mut loc) = (vec![wide(r0); n], vec![DVec3::from(s.lies.translation()); n]);
    let p0 = loc[0];
    let held = &hold.held;
    for i in (0..n).filter(|i| held[*i]) {
        (rot[i], loc[i]) = (turns[i], places[i]);
    }
    for i0 in (0..n).filter(|i| held[*i] && (*i == 0 || !held[i - 1])) {
        // into the hand over three frames
        for (k, w) in [(i0, 0.33), (i0 + 1, 0.67)] {
            if k < n && held[k] {
                let (a, b) = (r0.to_quaternion(), Matrix3::from(turns[k]).to_quaternion());
                rot[k] = wide(a.slerp(b, w).unwrap_or(b).to_matrix());
                loc[k] = p0 * (1.0 - w) + places[k] * w;
            }
        }
    }
    for (from, to) in &hold.falling {
        // let go: they fall, turning, and lie where they land
        let ks = np::searchsorted(ts, *from)..np::searchsorted(ts, *to);
        if ks.is_empty() || ks.start < 2 {
            continue;
        }
        let a = ks.start - 1;
        let b = a.saturating_sub(5);
        let v0 = (places[a] - places[b]) / (ts[a] - ts[b]).max(1e-6);
        let axis = Vector3::from([0.3, 1.0, 0.2]).normalized();
        let mut landed: Option<(DVec3, DMat3)> = None;
        for k in ks {
            let tau = ts[k] - ts[a];
            (loc[k], rot[k]) = landed.unwrap_or_else(|| {
                let at = places[a] + tau * v0 + 0.5 * tau * tau * DVec3::new(0.0, 0.0, -GRAVITY);
                (at, wide(Matrix3::rotation(5.0 * tau, axis)) * turns[a])
            });
            if landed.is_none() && loc[k].z < floor + 0.004 {
                loc[k].z = floor + 0.004;
                landed = Some((loc[k], rot[k]));
            }
        }
    }
    // in the hand they are where it is drawn on every frame (the arms move between the steps); let go, on the member's steps
    // from the first that begins after it
    let mut out = ScissorsKeys { held: held.iter().filter(|h| **h).count(), ..Default::default() };
    for i in 0..n {
        let k = if !held[i] && !held[idx[i]] { idx[i] } else { i };
        out.cut.push(loc[k] + rot[k] * DVec3::from(s.cut));
        let mut w = Matrix3::from(rot[k]).to_4x4();
        w.set_translation(loc[k].into());
        let w = s.to_parent * w;
        out.loc.push(w.translation());
        out.rot.push(w.to_quaternion());
        out.open.push(if held[idx[i]] { hold.open[idx[i]] } else { 0.0 });
    }
    out
}

// --------------------------------------------------------------------------------------------- the threads' ways
/// A thread from its tie `b` down behind the member to `g`: round the back of the head (the head's), behind the neck, down
/// the back, behind the seat, then on to `g`.
fn route_back(seen: &Seen, i: usize, b: DVec3, g: DVec3, part: Part) -> Vec<DVec3> {
    let (back, up) = (seen.axes[i].y_axis, seen.axes[i].z_axis);
    let head = seen.head[i] + up * 0.09;
    let mut way = vec![b];
    if part == Part::Head {
        way.extend([head + back * SKULL + up * 0.04, head + back * SKULL - up * 0.06]);
    }
    way.extend([
        seen.neck[i] + back * 0.085,
        seen.chest[i] + back * 0.13,
        seen.hips[i] + back * 0.15 - up * 0.08,
        g,
    ]);
    way
}

/// A thread of a haul from the member to the hand.
fn hauled(seen: &Seen, i: usize, j: usize, grab: DVec3) -> Vec<DVec3> {
    match PARTS[j] {
        part @ (Part::Head | Part::Back) => route_back(seen, i, seen.ends[i][j], grab, part),
        _ => vec![seen.ends[i][j], grab],
    }
}

/// (anchor and the bundle's top, the fist down to the member) of thread j gathered into the fist on frame i, the cut point `x`
/// between them: from its anchor to the top of the bundle (`BUNDLE_UP` over the cut, toward the control: the six run up
/// together, then part to their sticks), the cut point, the fist, then (the back's) over the top of the head, down behind it
/// and behind the neck (never round the face), and down to where it meets the member.
fn gathered_path(seen: &Seen, i: usize, j: usize, x: DVec3, fist: DVec3) -> ([DVec3; 2], Vec<DVec3>) {
    let a = &seen.anchors[i];
    let up = unit(a.iter().sum::<DVec3>() / 6.0 - x);
    let mut lower = vec![fist];
    if PARTS[j] == Part::Back {
        let (back, upw) = (seen.axes[i].y_axis, seen.axes[i].z_axis);
        let head = seen.head[i] + upw * 0.09;
        lower.extend([head + upw * 0.1 + back * 0.03, head + back * SKULL + upw * 0.02, seen.neck[i] + back * 0.085]);
    }
    lower.push(seen.ends[i][j]);
    ([a[j], x + BUNDLE_UP * up], lower)
}

/// Thread j a share `w` gathered: its waypoints each moved from the point of its own line nearest the fist (where the fist
/// catches it) to their places: at 0 the thread's line, at 1 gathered.
fn gathering(seen: &Seen, i: usize, j: usize, x: DVec3, fist: DVec3, w: f64) -> Vec<DVec3> {
    let ([a, top], lower) = gathered_path(seen, i, j, x, fist);
    let b = lower[lower.len() - 1];
    let ab = b - a;
    let caught = a + ((fist - a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0) * ab;
    let inner = [top, x].into_iter().chain(lower[..lower.len() - 1].iter().copied());
    let mut way = vec![a];
    way.extend(inner.map(|p| caught + w * (p - caught)));
    way.push(b);
    way
}

/// A cut piece on the control (its anchor first, as it was at the cut; the anchor since `moved`) `tau` s after the cut: under
/// tension it whips up through its eye and out above it (the thread a distance s along it from the eye lies s - D(tau) along
/// its old line, or straight up above the eye once that is negative).
fn whip(piece: &[DVec3], moved: DVec3, tau: f64) -> Vec<DVec3> {
    let p: Vec<DVec3> = piece.iter().map(|p| *p + moved).collect();
    let s = arclen(&p);
    let long = s[s.len() - 1];
    let gone = (long + 0.6) * (tau.max(0.0) / WHIP).powf(1.6);
    let at = |x: f64| if x < 0.0 { p[0] + DVec3::new(0.0, 0.0, -x) } else { along_points(&s, &p, x) };
    np::linspace(0.0, long, 24).into_iter().map(|x| at(x - gone)).collect()
}

// ------------------------------------------------------------------------------------------------------- the ropes
/// What the ropes move in.
pub struct Weather<'a> {
    pub air: Air,
    /// A scale of the world's gravity a frame.
    pub gravity: Vec<f64>,
    pub drag: f64,
    /// The member's body on a frame, the ropes kept off it.
    pub push: &'a Push<'a>,
}

impl<'a> Weather<'a> {
    /// The weather of a member's tails: gravity from `tails.gravity` (a scale or keys), else `sim`, the member's own keys, else 1.
    pub fn new(ts: &[f64], p: &Plan, sim: Option<&super::Over>, air: Air, push: &'a Push<'a>) -> Weather<'a> {
        let own = p.tails.as_ref();
        let gravity = match own.and_then(|t| t.gravity.as_ref()).or(sim) {
            None => vec![1.0; ts.len()],
            Some(super::Over::Fixed(g)) => vec![*g; ts.len()],
            Some(super::Over::Keys(keys)) => {
                let mut keys = keys.clone();
                keys.sort_by(|a, b| np::order(a[0], b[0]).then(np::order(a[1], b[1])));
                let (t, v): (Vec<f64>, Vec<f64>) = keys.iter().map(|k| (k[0], k[1])).unzip();
                np::interp(ts, &t, &v)
            }
        };
        Weather { air, gravity, drag: own.map_or(tails::DRAG, |t| t.drag), push }
    }
}

/// Six ropes over some frames: `PARTICLES` points a rope a frame, run on the un-stepped inputs.
struct Ropes {
    points: Vec<DVec3>,
    on: Range<usize>,
}

impl Ropes {
    #[allow(clippy::too_many_arguments)]
    fn run(
        ts: &[f64],
        on: Range<usize>,
        ties: &[[DVec3; 6]],
        lengths: &[f64],
        init: &[Option<Vec<DVec3>>],
        pins: &[Pinned],
        by: &Weather,
        settle: f64,
    ) -> Ropes {
        let from = on.start;
        let push = |i: usize, x: &mut [DVec3], out: &[bool]| (by.push)(from + i, x, out);
        let pins: Vec<Pinned> =
            pins.iter().map(|p| Pinned { thread: p.thread, s: p.s, at: &p.at[on.clone()], on: &p.on[on.clone()] }).collect();
        let run = Run {
            gravity: &by.gravity[on.clone()],
            air: Some(&by.air),
            pins: &pins,
            push: Some(&push),
            n: PARTICLES,
            drag: by.drag,
            settle,
            ..Run::default()
        };
        let points = tails::simulate(&ts[on.clone()], ties[on.clone()].as_flattened(), lengths, init, &run);
        Ropes { points, on }
    }

    /// Rope j on frame i as it is drawn: held on the member's steps (a step before the ropes holds from their first frame).
    fn at(&self, idx: &[usize], i: usize, j: usize) -> &[DVec3] {
        let k = idx[i].clamp(self.on.start, self.on.end - 1) - self.on.start;
        &self.points[(k * 6 + j) * PARTICLES..][..PARTICLES]
    }

    /// The longest any rope is stretched as drawn from frame `from` on.
    fn stretch(&self, idx: &[usize], lengths: &[f64], from: usize) -> Option<f64> {
        let most = |i: usize| (0..6).map(move |j| arc(self.at(idx, i, j)) / lengths[j].max(1e-9) - 1.0);
        let most = (from.max(self.on.start)..self.on.end).flat_map(most).reduce(f64::max);
        most.map(|m| np::py_round(m * 100.0, 2))
    }
}

/// A run of tails, in numbers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TailReport {
    /// Clip seconds of the snip, or of the haul's catch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snip: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub haul: Option<f64>,
    /// The first and the last frame, from 0.
    pub frames: [usize; 2],
    pub lengths_m: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stretch_pct_max: Option<f64>,
}

fn r3(x: f64) -> f64 {
    np::py_round(x, 3)
}

/// Six tails on a member with no control.
#[derive(Clone, Debug)]
pub struct Tails {
    /// `points` a frame each.
    pub threads: [Vec<DVec3>; 6],
    pub length: f64,
    /// Each run's first and last frame, from 0.
    pub runs: Vec<[usize; 2]>,
    pub stretch_pct_max: f64,
}

/// Six tails, `tails.length` long (without it half the member's height, `settled`: the frame it is measured on), run over each
/// span the member is `on` in, each settled on its first frame.
pub fn tails_alone(ts: &[f64], p: &Plan, idx: &[usize], ends: &[[DVec3; 6]], on: &[bool], settled: usize, by: &Weather, points: usize) -> Tails {
    let e = &ends[settled.min(ts.len() - 1)];
    let height = (e[0].z - 0.5 * (e[4].z + e[5].z)) / 0.72; // the crown over the knees: 72 %
    let own = p.tails.as_ref();
    let length = own.and_then(|t| t.length).unwrap_or_else(|| r3(0.5 * height));
    let settle = own.map_or(1.5, |t| t.settle);
    let ties = unstepped_rows(ends, idx);
    let mut spans: Vec<Range<usize>> = Vec::new();
    for i in (0..ts.len()).filter(|i| on[*i]) {
        match spans.last_mut() {
            Some(s) if s.end == i => s.end += 1,
            _ => spans.push(i..i + 1),
        }
    }
    let none = vec![None; 6];
    let ropes: Vec<Ropes> = spans
        .par_iter()
        .filter(|s| s.len() > 1)
        .map(|s| Ropes::run(ts, s.clone(), &ties, &[length; 6], &none, &[], by, settle))
        .collect();
    let threads = std::array::from_fn(|j| {
        let mut out: Vec<DVec3> = ties.iter().flat_map(|t| std::iter::repeat_n(t[j], points)).collect();
        for r in &ropes {
            for i in r.on.clone() {
                out[i * points..(i + 1) * points].copy_from_slice(&resample(r.at(idx, i, j), points));
            }
        }
        out
    });
    let most = ropes.iter().filter_map(|r| r.stretch(idx, &[length; 6], 0)).fold(f64::NEG_INFINITY, f64::max);
    Tails { threads, length, runs: ropes.iter().map(|r| [r.on.start, r.on.end - 1]).collect(), stretch_pct_max: most }
}

fn unstepped_rows(x: &[[DVec3; 6]], idx: &[usize]) -> Vec<[DVec3; 6]> {
    let cols: [Vec<DVec3>; 6] =
        std::array::from_fn(|j| unstepped(&x.iter().map(|r| r[j]).collect::<Vec<_>>(), idx));
    (0..x.len()).map(|i| std::array::from_fn(|j| cols[j][i])).collect()
}

/// The threads of a marionette set free.
#[derive(Clone, Debug)]
pub struct Freed {
    /// The whole threads, the pieces on the member and where each is cut.
    pub threads: [Thread; 6],
    pub lengths_m: [f64; 6],
    pub tails: Vec<TailReport>,
    pub scissors: Option<ScissorsKeys>,
}

/// The threads of a marionette set free, the scissors and where the threads are cut, on every frame.
#[allow(clippy::too_many_arguments)]
pub fn set_free(
    ts: &[f64],
    p: &Plan,
    idx: &[usize],
    seen: &Seen,
    tool: Option<&Scissors>,
    floor: f64,
    by: &Weather,
    points: usize,
) -> Freed {
    let p = &snapped(p, ts);
    let n = ts.len();
    let m = moments(p);
    let ph = phases(ts, &m);
    let gw = gathered(ts, p, &m, true);
    let swept = gathered(ts, p, &m, false); // the fist's sweep: the other wrist's waits for its hand
    let side = p.world.gather.as_ref().map_or(Side::L, |g| g.side);
    let hand = &seen.hands[side as usize];
    let fist: Vec<DVec3> = (0..n).map(|i| hand.middle[i] + FIST_IN * hand_axes(hand, i).1).collect();
    let keys = tool.map(|s| scissors(ts, p, &m, idx, seen, s, floor));
    let hold = scissors_hold(ts, p, &m);
    let cuts: Vec<DVec3> = (0..n)
        .map(|i| {
            let x = fist[i] + CUT_ABOVE * seen.axes[i].z_axis;
            match &keys {
                // between the blades once they are open and at the bundle (on their way up it stays in the fist)
                Some(k) if hold.held[i] && hold.open[i] > 0.25 => {
                    let near = (BLADES_AT[1] - (k.cut[i] - x).length()) / (BLADES_AT[1] - BLADES_AT[0]);
                    x + near.clamp(0.0, 1.0) * (k.cut[i] - x)
                }
                _ => x,
            }
        })
        .collect();
    let mut lengths_m = [0.0; 6];
    let mut threads: [Thread; 6] = std::array::from_fn(|j| {
        let holds = held(ts, p, PARTS[j]);
        let holds: Vec<bool> = (0..n).map(|i| holds[i] > 0.5 && ph[i].0 == Phase::Seated).collect();
        // its own length: its span with the control at home, before the fist comes to it
        let span = |i: usize| (seen.anchors[i][j] - seen.ends[i][j]).length();
        let held = || (0..n).filter(|i| holds[*i]);
        let home = held().filter(|i| ts[*i] - ph[*i].1 > 0.25 && swept[j][*i] < 1e-6).map(span).reduce(f64::min);
        let length = home.or_else(|| held().map(span).reduce(f64::max)).unwrap_or(1.0);
        lengths_m[j] = r3(length);
        let mut th = Thread {
            main: seen.ends.iter().flat_map(|e| std::iter::repeat_n(e[j], points)).collect(),
            low: Vec::new(),
            show_main: holds.clone(),
            show_low: vec![false; n],
            snip: seen.ends.iter().map(|e| e[j]).collect(),
            ..Thread::default()
        };
        th.low = th.main.clone();
        for i in held() {
            let main = &mut th.main[i * points..(i + 1) * points];
            if gw[j][i] > 1e-4 {
                // gathered into the fist
                main.copy_from_slice(&resample(&gathering(seen, i, j, cuts[i], fist[i], gw[j][i]), points));
            } else {
                // one the fist has come to while its hand is still on its way up runs straight from the control
                let length = if swept[j][i] > 1e-4 { 0.0 } else { length };
                let side = seen.axes[i].x_axis * super::threads::SIDE[j];
                sag(seen.anchors[i][j], seen.ends[i][j], length, side, main);
            }
            th.snip[i] = cuts[i];
        }
        th
    });
    // the ropes' own inputs, as they were before the member was stepped
    let ties = unstepped_rows(&seen.ends, idx);
    let mut reports = Vec::new();
    let runs = tail_runs(&m);
    let last = ts[n - 1];
    // after each snip: the pieces on the falling control and the tails, held in the fist until it lets go
    let fists = unstepped(&fist, idx);
    for (s, let_go) in m.snip.iter().copied().zip(m.let_go.iter().copied()) {
        let Some(run) = runs.iter().find(|r| r.snip && r.from == s).filter(|_| s > ts[0] && s < last) else { continue };
        let on = np::searchsorted(ts, s - 1e-9)..np::searchsorted(ts, run.to).min(n);
        if on.len() < 3 {
            continue;
        }
        let a = on.start - 1;
        let up = seen.axes[a].z_axis;
        let (mut low, mut high) = (Vec::with_capacity(6), Vec::with_capacity(6));
        for j in 0..6 {
            let (upper, mut lower) = gathered_path(seen, a, j, cuts[a], fist[a]);
            lower.reverse(); // the member .. the fist, below the cut
            lower.push(cuts[a] - PART_GAP * up);
            low.push(lower);
            high.push([upper[0], upper[1], cuts[a] + PART_GAP * up]); // the anchor .. over the cut
        }
        let lengths: Vec<f64> = low.iter().map(|p| arc(p)).collect();
        let holding: Vec<bool> = ts.iter().map(|t| *t < let_go).collect();
        let pin = |j: usize| Pinned { thread: j, s: arc(&low[j][..low[j].len() - 1]), at: &fists, on: &holding };
        let pins: Vec<Pinned> = (0..6).map(pin).collect();
        let init: Vec<Option<Vec<DVec3>>> = low.iter().cloned().map(Some).collect();
        let ropes = Ropes::run(ts, on.clone(), &ties, &lengths, &init, &pins, by, 0.0);
        for (j, th) in threads.iter_mut().enumerate() {
            for i in on.clone() {
                // the piece on the control whips up through its eye
                let moved = seen.anchors[i][j] - seen.anchors[a][j];
                let own = i * points..(i + 1) * points;
                th.main[own.clone()].copy_from_slice(&resample(&whip(&high[j], moved, ts[idx[i]] - s), points));
                th.show_main[i] = ts[i] < s + SHOWN_AFTER_SNIP;
                th.tail(i, own, ropes.at(idx, i, j), points);
                th.show_low[i] = true;
            }
        }
        reports.push(TailReport {
            snip: Some(r3(s)),
            haul: None,
            frames: [on.start, on.end - 1],
            stretch_pct_max: ropes.stretch(idx, &lengths, 0),
            lengths_m: lengths.iter().map(|l| r3(*l)).collect(),
        });
    }
    // over each haul: the tails from before the catch, gathered at the hand, let go as the member falls into its seat
    let grab = unstepped(&seen.grab, idx);
    let hauls = runs.iter().filter(|r| !r.snip);
    for ((h, to), run) in m.haul.iter().copied().zip(m.to.iter().copied()).zip(hauls) {
        if run.to <= ts[0].max(0.0) || h >= last {
            continue;
        }
        let on = np::searchsorted(ts, run.from)..np::searchsorted(ts, run.to - 1e-9).min(n);
        let catch = np::searchsorted(ts, h - 1e-9).min(n - 1);
        if on.len() < 3 {
            continue;
        }
        let lengths: Vec<f64> = (0..6).map(|j| arc(&hauled(seen, catch, j, grab[catch]))).collect();
        let init: Vec<Option<Vec<DVec3>>> =
            (0..6).map(|j| Some(hauled(seen, on.start, j, grab[on.start]))).collect();
        let holding: Vec<bool> = ts.iter().map(|t| *t >= h - APPROACH && *t < to).collect();
        let pins: Vec<Pinned> =
            (0..6).map(|j| Pinned { thread: j, s: lengths[j], at: &grab, on: &holding }).collect();
        let ropes = Ropes::run(ts, on.clone(), &ties, &lengths, &init, &pins, by, 0.5);
        for (j, th) in threads.iter_mut().enumerate() {
            for i in on.clone() {
                th.tail(i, i * points..(i + 1) * points, ropes.at(idx, i, j), points);
                th.show_low[i] = ts[i] >= h;
            }
        }
        reports.push(TailReport {
            snip: None,
            haul: Some(r3(h)),
            frames: [on.start, on.end - 1],
            stretch_pct_max: ropes.stretch(idx, &lengths, np::searchsorted(ts, h)),
            lengths_m: lengths.iter().map(|l| r3(*l)).collect(),
        });
    }
    // the curves are keyed evenly along each line as it now stands: a corner between two points is cut once more
    for th in &mut threads {
        let lines = th.main.par_chunks_exact_mut(points).chain(th.low.par_chunks_exact_mut(points));
        lines.for_each(|line| line.copy_from_slice(&resample(line, points)));
    }
    Freed { threads, lengths_m, tails: reports, scissors: keys }
}

impl Thread {
    /// The piece on the member on frame i is a rope; it is cut where the rope ends.
    fn tail(&mut self, i: usize, own: Range<usize>, rope: &[DVec3], points: usize) {
        self.low[own].copy_from_slice(&resample(rope, points));
        self.snip[i] = rope[rope.len() - 1];
    }
}
