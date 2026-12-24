//! What a build keys of a marionette from where the scene has things: the bars over the member, the guitar the hand bar
//! turns, a hand let go, the hand bar that follows the picking hand, and every thread's points on every frame from where its
//! anchor on the bars and its end on the member are.
//!
//! Each thread's own length is its span when it takes hold: straight while it is pulled, sagging when the member comes
//! closer, dangling under the cross as it falls in, parted at a cut (the piece on the cross yanked up out of sight, the piece
//! on the member falling limp and off onto the floor). In the world (the member lies, floats, falls) a thread's length is the
//! shortest span it has while it pulls; it shakes when it snaps taut, the back thread goes round under the nape and the head
//! while the member lies on its back, and a cut piece hangs from the member.
//!
//! Points in world metres, 64 bits: grade B (1e-9 m). Keys of the bars and the hands: the same bits as Blender's own maths
//! ([`mk_base::xf`]).

use super::world::{self, Hand, Rig, regimes, taut};
use super::{
    ATTACH, Cross, Cut, PARTS, Part, Plan, SLIDE, TWANG, YANK, bar_raise, cut_lower, cut_upper, dangle, held, held_thread, point_at,
    sag_points, slack_curve, slack_drawn, step, twang,
};
use crate::perform::lowpass;
use crate::pose_math::armtwist::{self, basis, palm_down};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np;
use mk_base::xf::{Euler, Matrix3, Matrix4, Quaternion, Vector3};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::PI;

/// Which side of the member each thread sags and shakes to (x of its own frame).
pub(super) const SIDE: [f64; 6] = [1.0, 1.0, 1.0, -1.0, 1.0, -1.0];
/// Where each thread meets the member: a bone and an offset from its head (the member's frame, m); the back's is from the
/// middle of the shoulders.
pub const ENDS: [(&str, [f64; 3]); 6] = [
    ("head", [0.0, 0.0, 0.175]),
    ("upper_body2", [0.0, 0.075, -0.045]),
    ("wrist.L", [0.0, 0.0, 0.02]),
    ("wrist.R", [0.0, 0.0, 0.02]),
    ("knee.L", [0.0, -0.045, 0.0]),
    ("knee.R", [0.0, -0.045, 0.0]),
];
/// s ahead of a raised hand its end of the hand bar goes up.
const RAISE_LEAD: f64 = 0.1;
/// m of hair under the back of the head when the member lies on it.
const SKULL_HAIR: f64 = 0.012;
/// The back thread's way round a member that lies on its back: m behind and up from the neck's base, the base of the skull
/// and the crown (where the head thread is tied): under the nape, behind the skull, over the top of the head.
const WRAP: [(usize, f64, f64); 4] = [(0, 0.07, 0.0), (1, 0.13, 0.06), (2, 0.06, -0.03), (2, 0.0, 0.015)];

// ------------------------------------------------------------------------------------------------- her measures
/// Where each thread meets the member at the settled pose, in its frame: `at(bone)` is a bone's head there, `crown` the head
/// thread's own offset.
pub fn ends(at: impl Fn(&str) -> Vector3, crown: Option<[f64; 3]>) -> [Vector3; 6] {
    std::array::from_fn(|i| {
        let (bone, off) = ENDS[i];
        match PARTS[i] {
            Part::Back => (at("arm.L") + at("arm.R")) / 2.0 + Vector3::from(off),
            Part::Head => at(bone) + Vector3::from(crown.unwrap_or(off)),
            _ => at(bone) + Vector3::from(off),
        }
    })
}

/// A skinned mesh's vertices and weights: vertex v's groups are `start[v]..start[v + 1]`.
pub struct Skin<'a> {
    /// In the member's frame.
    pub points: &'a [DVec3],
    pub start: &'a [u32],
    pub group: &'a [u32],
    pub weight: &'a [f32],
    /// What each group is.
    pub kind: &'a [Carried],
}

/// What a vertex group moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carried {
    /// No bone: it says nothing of who carries a vertex.
    Nothing,
    /// An arm, or a chain the sim moves (hair, ears, a skirt).
    Loose,
    Body,
    /// The head and what hangs on it.
    Head,
}

/// The member's outline seen from its side at the settled pose, y and z of its frame: the skin its head, torso and legs carry
/// (each vertex goes with its heaviest group, the first of equals), the back of the head a hair's thickness further out (it
/// lies on its hair). Empty when there is no such skin.
pub fn outline(skins: &[Skin]) -> Vec<DVec2> {
    let mut pts = Vec::new();
    for s in skins {
        for (v, p) in s.points.iter().enumerate() {
            let own = s.start[v] as usize..s.start[v + 1] as usize;
            let mut best: Option<(f32, Carried)> = None;
            for (g, w) in s.group[own.clone()].iter().zip(&s.weight[own]) {
                let kind = s.kind[*g as usize];
                if kind != Carried::Nothing && best.is_none_or(|b| *w > b.0) {
                    best = Some((*w, kind));
                }
            }
            match best {
                Some((_, Carried::Body)) => pts.push(DVec2::new(p.y, p.z)),
                Some((_, Carried::Head)) => pts.push(DVec2::new(p.y + SKULL_HAIR, p.z)),
                _ => (),
            }
        }
    }
    world::hull2d(&pts)
}

// ------------------------------------------------------------------------------------------------------ the bars
/// Keys of an object: a place and a turn a frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Moves {
    pub loc: Vec<Vector3>,
    pub rot: Vec<Quaternion>,
}

/// The frame things are keyed in: the member's rest frame `f`, the inverse of the prop root's matrix `to_prop`, and the turn
/// from the one to the other (the prop root's rotation inverted, times the frame's).
#[derive(Clone, Copy, Debug)]
pub struct Frames {
    pub f: Matrix4,
    pub to_prop: Matrix4,
    pub turn: Quaternion,
}

impl Frames {
    fn place(&self, p: Vector3) -> Vector3 {
        self.to_prop * (self.f * p)
    }

    /// A moving thing's keys from its places and turns in the member's frame.
    pub fn moves(&self, pos: &[DVec3], rot: &[DMat3]) -> Moves {
        Moves {
            loc: pos.iter().map(|p| self.place((*p).into())).collect(),
            rot: rot.iter().map(|r| self.turn * Matrix3::from(*r).to_quaternion()).collect(),
        }
    }
}

fn about(axis: [f64; 3], angle: f64) -> Quaternion {
    Quaternion::from_axis_angle(axis.into(), angle)
}

const X: [f64; 3] = [1.0, 0.0, 0.0];
const Y: [f64; 3] = [0.0, 1.0, 0.0];
const Z: [f64; 3] = [0.0, 0.0, 1.0];

/// The cross bar's and the leg bar's keys in the prop root's frame: at home (member's frame) plus the plan's move, turned by
/// its turn, tilt and rock (the leg bar: half the turn, then its roll).
pub fn bar_keys(cross: &Cross, home: Vector3, leg_home: Vector3, by: &Frames) -> [Moves; 2] {
    let at = |home: Vector3, pos: &[DVec3]| pos.iter().map(|p| by.place(home + Vector3::from(*p))).collect();
    let n = cross.turn.len();
    let turned = |i: usize| about(Z, cross.turn[i]) * about(Y, cross.tilt[i]) * about(X, cross.rock[i]);
    let leg = |i: usize| about(Z, 0.5 * cross.turn[i]) * about(Y, -cross.leg_roll[i]);
    [
        Moves { loc: at(home, &cross.pos), rot: (0..n).map(|i| by.turn * turned(i)).collect() },
        Moves { loc: at(leg_home, &cross.leg_pos), rot: (0..n).map(|i| by.turn * leg(i)).collect() },
    ]
}

/// A member that lies, flies or falls moves by its root: a body point q goes to F (pos + R q), so the root's world matrix is
/// F T(pos) R `base` (`base`: the settled root in the member's frame). The keys of its location and its Euler angles, each near
/// the one before (`first`: where it has settled), in its parent's frame (`to_parent`).
pub fn root_keys(
    root: &world::Moving,
    f: &Matrix4,
    base: &Matrix4,
    to_parent: &Matrix4,
    first: Euler,
) -> (Vec<Vector3>, Vec<Euler>) {
    let mut last = first;
    let one = |(p, r): (&DVec3, &DMat3)| {
        let mut x = Matrix3::from(*r).to_4x4();
        x.set_translation((*p).into());
        let (loc, rot, _) = (*to_parent * *f * x * *base).decompose();
        last = rot.to_euler(first.order, Some(last));
        (loc, last)
    };
    root.pos.iter().zip(&root.rot).map(one).unzip()
}

/// The guitar's keys turned by `angle` a frame about its face normal through `pivot` (its own frame), on top of its keys.
pub fn guitar_keys(keys: &Moves, normal: Vector3, angle: &[f64], pivot: Vector3, scale: Vector3) -> Moves {
    let one = |i: usize| {
        let (qb, qn) = (keys.rot[i].normalized(), Quaternion::from_axis_angle(normal, angle[i]));
        let v = Matrix3::diagonal(scale) * (pivot - qn * pivot);
        (keys.loc[i] + qb.to_matrix() * v, qb * qn)
    };
    let (loc, rot) = (0..angle.len()).map(one).unzip();
    Moves { loc, rot }
}

/// 1 when a turn of the guitar about its face normal lifts its neck in a world where it is turned by `rot`, else -1.
pub fn neck_up(rot: &Matrix3, normal: Vector3) -> f64 {
    let up = Vector3::from(Z);
    if (*rot * (Quaternion::from_axis_angle(normal, 0.1) * up))[2] - (*rot * up)[2] > 0.0 { 1.0 } else { -1.0 }
}

// ----------------------------------------------------------------------------------------------------- the hands
/// A hand let go: when, where it hangs (from where it let go, in the frame its goal's keys are in), and from when to when it
/// goes back to its own keys.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub t: f64,
    pub hang: DVec3,
    pub back: Option<(f64, f64)>,
}

/// A hand whose thread is cut or let go drops off what it played and swings on its arm into its hang, turning with the arm as
/// it swings about the `shoulder` (so the forearm is not wrung). `loc` and `rot` are its goal's keys.
pub fn hang_hand(ts: &[f64], loc: &[DVec3], rot: &[Quaternion], shoulder: DVec3, d: &Drop) -> (Vec<DVec3>, Vec<Quaternion>) {
    let i0 = np::searchsorted(ts, d.t).min(ts.len() - 1);
    let start = loc[i0];
    let path = super::hang_path(ts, d.t, start, shoulder, start + d.hang, super::SWING);
    let (r0, q0) = (Vector3::from(start - shoulder), rot[i0].normalized());
    let one = |i: usize| {
        let mut w = step(ts[i], d.t);
        if let Some((a, b)) = d.back {
            w *= 1.0 - crate::maths::smoothstep((ts[i] - a) / (b - a));
        }
        let q = rot[i].normalized();
        let swung = || r0.rotation_difference(Vector3::from(path[i] - shoulder)) * q0;
        let q = if w > 0.0 { q.slerp(swung(), w).unwrap_or(q) } else { q };
        (loc[i] + w * (path[i] - loc[i]), q)
    };
    (0..ts.len()).map(one).unzip()
}

/// The hand bar's turns: its end over the picking hand goes up and down with the hand's strokes while that thread holds,
/// about the other hand's eye so that thread keeps its pull. `up` is the picking goal's height a frame, `lever` metres along x
/// from that eye to the picking hand's.
pub fn strokes(ts: &[f64], p: &Plan, right: bool, up: &[f64], lever: f64) -> Vec<f64> {
    let part = if right { Part::WristR } else { Part::WristL };
    let mut slow = up.to_vec();
    lowpass(&mut slow, 30.0); // the strokes, not where the hand rests
    let (hold, slack) = (held(ts, p, part), slack_curve(ts, p, part));
    let turn = |i: usize| {
        let by = (up[i] - slow[i]) * (hold[i] * (1.0 - slack[i])) / lever.abs();
        by.clamp(-0.3, 0.3).asin() * if lever < 0.0 { -1.0 } else { 1.0 }
    };
    (0..ts.len()).map(turn).collect()
}

/// The hand bar's keys for its turns: about `pivot` (its own frame), from its place `at`.
pub fn hand_bar_keys(angle: &[f64], at: Vector3, pivot: Vector3) -> Moves {
    let rot: Vec<Quaternion> = angle.iter().map(|a| about(Y, -a)).collect();
    Moves { loc: rot.iter().map(|q| (at + pivot) - *q * pivot).collect(), rot }
}

/// The hand bar up by the mean of its ends' rises and rolled by their difference, on top of its keys; `x`: how far out its
/// ends are.
pub fn raise_bar(keys: &Moves, loc: &[DVec3], rise: &[[f64; 2]], x: f64) -> (Vec<DVec3>, Vec<Quaternion>) {
    let one = |(i, [l, r]): (usize, &[f64; 2])| {
        let roll = ((r - l) / (2.0 * x)).clamp(-0.9, 0.9).asin();
        (loc[i] + DVec3::new(0.0, 0.0, 0.5 * (l + r)), keys.rot[i] * about(Y, roll))
    };
    rise.iter().enumerate().map(one).unzip()
}

/// What an arm IK's goal and pole are keyed in.
pub struct Goal {
    /// The wrist, the index finger's and the little finger's root, and the wrist bone's rest turn, in the armature.
    pub wrist: Vector3,
    pub index: Vector3,
    pub little: Vector3,
    pub rest: Matrix3,
    /// The wrist bone's length.
    pub length: f64,
    /// The inverses of the frames the goal and the pole are in.
    pub to_goal: Matrix4,
    pub to_pole: Matrix4,
}

/// A hand's keys: its goal, and its elbow's pole.
#[derive(Clone, Debug, Default)]
pub struct HandKeys {
    pub goal: Moves,
    pub pole: Vec<Vector3>,
}

/// The arm IK's keys of a hand where the world plan has it: `f` the member's rest frame, `turn` its rotation.
pub fn hand_keys(h: &Hand, g: &Goal, f: &Matrix4, turn: &Matrix3) -> HandKeys {
    let wide = |v: Vector3| DVec3::from(v);
    let n = (g.index - g.wrist).cross(g.little - g.wrist).normalized();
    let n = palm_down(wide(n), DVec3::Z); // palms down at rest, in the member's own frame
    let n = g.rest.normalized().inverted_safe() * Vector3::from(n);
    let rest = Matrix3::from(basis(DVec3::Y, wide(n))).transposed();
    let mut out = HandKeys::default();
    for i in 0..h.wrist.len() {
        let (d, p) = (*turn * Vector3::from(h.dir[i]), *turn * Vector3::from(h.palm[i]));
        let mut m = (Matrix3::from(basis(wide(d), wide(p))) * rest).to_4x4();
        m.set_translation(*f * Vector3::from(h.wrist[i]));
        let m = g.to_goal * (m * Matrix4::from_translation([0.0, g.length, 0.0].into()));
        out.goal.loc.push(m.translation());
        out.goal.rot.push(m.to_quaternion());
        out.pole.push(g.to_pole * (*f * Vector3::from(h.pole[i])));
    }
    out
}

/// What a hand of the world plan does, in numbers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct HandReport {
    pub reach_mm: [f64; 2],
    /// Degrees.
    pub forearm_twist: [f64; 2],
    pub arm_twist: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shrug_deg: Option<f64>,
}

/// A hand's reach from its shoulder and its arm's twists over the plan (every third frame's).
pub fn hand_report(h: &Hand, right: bool, rig: &Rig, root: &[DMat3]) -> HandReport {
    let rest = armtwist::RestArm { upper: rig.rest.upper, fore: rig.rest.fore, dir: rig.rest.dir, palm: rig.rest.palm };
    let reader = armtwist::Reader::new(&rest, right);
    let from = |i: usize| h.shoulder.get(i).copied().unwrap_or(rig.shoulders[right as usize]);
    let span = |x: &mut dyn Iterator<Item = f64>| x.fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)]);
    let short = |x: [f64; 2]| x.map(|x| np::py_round(x, 1));
    let reach = span(&mut (0..h.body.len()).map(|i| (h.body[i] - from(i)).length()));
    let twist = |i: usize| {
        let back = root[i].transpose();
        reader.twists(&armtwist::ArmPose {
            shoulder: from(i),
            elbow: h.elbow[i],
            wrist: h.body[i],
            dir: back * h.dir[i],
            palm: back * h.palm[i],
            pole: None,
        })
    };
    let tw: Vec<(f64, f64)> = (0..h.body.len()).step_by(3).map(twist).collect();
    let most = h.shrug.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    HandReport {
        reach_mm: short(reach.map(|x| x * 1000.0)),
        forearm_twist: short(span(&mut tw.iter().map(|t| t.0))),
        arm_twist: short(span(&mut tw.iter().map(|t| t.1))),
        shrug_deg: (!h.shrug.is_empty()).then(|| np::py_round(most.to_degrees(), 1)),
    }
}

// --------------------------------------------------------------------------------------------------- the threads
/// How threads are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Drawing {
    /// Points a thread.
    pub points: usize,
    /// m
    pub radius: f64,
}

/// One thread over the frames: `points` a frame each of the thread and of the piece a cut leaves on the member, when each is
/// seen, and where it is, or would be, cut.
#[derive(Clone, Debug, Default)]
pub struct Thread {
    pub main: Vec<DVec3>,
    pub low: Vec<DVec3>,
    pub show_main: Vec<bool>,
    pub show_low: Vec<bool>,
    pub snip: Vec<DVec3>,
    pub report: Report,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Report {
    pub length_m: f64,
    /// Clip seconds.
    pub cut: Option<f64>,
    /// How often it snaps taut (in the world).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snaps: Option<usize>,
}

impl Thread {
    fn new(frames: usize, points: usize) -> Thread {
        let p = vec![DVec3::ZERO; frames * points];
        Thread {
            main: p.clone(),
            low: p,
            show_main: vec![false; frames],
            show_low: vec![false; frames],
            snip: vec![DVec3::ZERO; frames],
            report: Report::default(),
        }
    }

    fn said(&mut self, length: f64, cut: f64, snaps: Option<usize>) {
        let r = |x| np::py_round(x, 3);
        self.report = Report { length_m: r(length), cut: cut.is_finite().then(|| r(cut)), snaps };
    }
}

fn cut_of(p: &Plan, part: Part) -> Option<&Cut> {
    p.cuts.iter().find(|c| c.threads.contains(&part))
}

/// The frame a thread takes hold on.
fn holds_from(ts: &[f64], p: &Plan) -> usize {
    np::searchsorted(ts, p.from).min(ts.len() - 1)
}

/// `to` moved by `share(u)` along `side`, u from 0 to 1 along the thread.
fn shake(to: &mut [DVec3], side: DVec3, share: impl Fn(f64) -> f64) {
    let last = (to.len() - 1) as f64;
    to.iter_mut().enumerate().for_each(|(k, p)| *p += share(k as f64 / last) * side);
}

/// The six threads of a member on a control, on every frame. `a` and `b` are where the threads' anchors on the bars and their
/// ends on the member are, `turn` the member's frame's rotation, `floor` its height. Also how far each end of the hand bar goes
/// up with a raised hand (none when neither does): the anchors in `a` go with it.
pub fn drawn(
    ts: &[f64],
    p: &Plan,
    a: &mut [[DVec3; 6]],
    b: &[[DVec3; 6]],
    turn: &DMat3,
    floor: f64,
    d: Drawing,
) -> ([Thread; 6], Option<Vec<[f64; 2]>>) {
    let on = holds_from(ts, p);
    let lengths: [f64; 6] = std::array::from_fn(|j| (a[on][j] - b[on][j]).length());
    let hands = |v: &[[DVec3; 6]]| v.iter().map(|r| [r[2], r[3]]).collect::<Vec<_>>();
    let rise = bar_raise(ts, p, &hands(a), &hands(b), [lengths[2], lengths[3]], RAISE_LEAD, super::BAR_CAP);
    let rise = Some(rise).filter(|r| r.iter().flatten().any(|x| *x > 1e-4));
    for (a, r) in a.iter_mut().zip(rise.iter().flatten()) {
        a[2].z += r[0];
        a[3].z += r[1];
    }
    let a = &*a;
    let all: Vec<Thread> =
        (0..6).into_par_iter().map(|j| on_control(ts, p, j, a, b, lengths[j], turn, floor, d)).collect();
    (all.try_into().unwrap_or_else(|_| unreachable!()), rise)
}

#[allow(clippy::too_many_arguments)]
fn on_control(
    ts: &[f64],
    p: &Plan,
    j: usize,
    a: &[[DVec3; 6]],
    b: &[[DVec3; 6]],
    length: f64,
    turn: &DMat3,
    floor: f64,
    d: Drawing,
) -> Thread {
    let part = PARTS[j];
    let n = d.points;
    let (tc, at) = (p.cut_time(part), cut_of(p, part).map_or(0.5, |c| c.at));
    let (side, drape) = (*turn * DVec3::new(SIDE[j], 0.0, 0.0), *turn * part.drape());
    let mut th = Thread::new(ts.len(), n);
    let gone = slack_drawn(ts, p, part); // let go from above: paid out past the member, in a curve
    let let_go: Vec<_> = p.slack.iter().filter_map(|e| e.up_of(part).map(|up| (e, up))).collect();
    let give = let_go.iter().map(|e| e.0.give).reduce(f64::max).unwrap_or(0.0);
    let curl = let_go.iter().map(|e| e.0.curl).reduce(f64::max).unwrap_or(0.0);
    let falls = p.from - p.drop;
    let mut parted: Option<DVec3> = None;
    let mut slid: Option<DVec3> = None;
    let mut spare = vec![DVec3::ZERO; n];
    for (i, &t) in ts.iter().enumerate() {
        let (a, b) = (a[i][j], b[i][j]);
        let own = i * n..(i + 1) * n;
        th.low[own.clone()].fill(b);
        if t < p.from {
            let main = &mut th.main[own.clone()];
            dangle(a, length, (t - falls).max(0.0), side, main);
            th.show_main[i] = t >= falls;
            if t >= falls && t >= p.from - ATTACH {
                // its end lands on the member
                let s = crate::maths::smoothstep((t - p.from + ATTACH) / ATTACH);
                let e = (1.0 - s) * (a + DVec3::new(0.0, 0.0, -length)) + s * b;
                super::sag(a, e, length * 1.03, side, &mut spare);
                main.iter_mut().zip(&spare).for_each(|(m, s1)| *m = (1.0 - s) * *m + s * *s1);
            }
        } else if t < tc {
            let main = &mut th.main[own.clone()];
            held_thread(a, b, length, gone[i], give, curl, side, main);
            // taut at first, and drawn tight again: it shakes
            let by = twang(t - p.from, TWANG) + let_go.iter().map(|e| twang(t - e.1, TWANG)).sum::<f64>();
            shake(main, side, |u| by * (PI * u).sin());
            th.show_main[i] = true;
        } else {
            let c = *parted.get_or_insert_with(|| {
                if i > 0 { point_at(&th.main[own.start - n..own.start], at) } else { point_at(&sag_points(a, b, length, n, side), at) }
            });
            let tau = t - tc;
            cut_upper(a, c, tau, side, &mut th.main[own.clone()]);
            th.show_main[i] = tau < YANK + 0.08;
            if tau >= SLIDE {
                slid.get_or_insert(b);
            }
            cut_lower(b, c, tau, drape, floor, slid, d.radius, &mut th.low[own.clone()]);
            th.show_low[i] = true;
        }
        th.snip[i] = parted.unwrap_or_else(|| point_at(&th.main[own], at));
    }
    th.said(length, tc, None);
    th
}

/// Where a member in the world is on every frame.
pub struct Her<'a> {
    /// Its body's axes: x its left, y its back, z up.
    pub axes: &'a [DMat3],
    pub neck: &'a [DVec3],
    pub head: &'a [DVec3],
    /// Where a hand takes the head thread to pull it.
    pub grab: &'a [DVec3],
    /// The middle of the ground it lands on, and its radius.
    pub land: Option<(&'a [DVec3], f64)>,
}

/// How fast points move at the times `ts`.
fn speeds(p: &[DVec3], ts: &[f64]) -> Vec<DVec3> {
    let along = |k: usize| np::gradient_at(&p.iter().map(|p| p[k]).collect::<Vec<_>>(), ts);
    let (x, y, z) = (along(0), along(1), along(2));
    (0..p.len()).map(|i| DVec3::new(x[i], y[i], z[i])).collect()
}

/// Points evenly along a polyline.
fn resample(p: &[DVec3], out: &mut [DVec3]) {
    let s = crate::maths::arclen(p);
    let us = np::linspace(0.0, s[s.len() - 1], out.len());
    out.iter_mut().zip(us).for_each(|(o, u)| *o = crate::maths::along_points(&s, p, u));
}

/// A thread from `b` (on the back) to `a` that wraps round under the nape, the back of the head and over the crown of a member
/// that lies on its back (`w` 0..1 how far the straight line would go through it): `b`, the wrap points, then free to `a`,
/// sagging as a thread of the length does over what is left of it.
fn wrapped(a: DVec3, b: DVec3, length: f64, side: DVec3, axes: &DMat3, at: [DVec3; 3], w: f64, out: &mut [DVec3]) {
    let mut way = vec![b];
    way.extend(WRAP.iter().enumerate().map(|(k, (i, back, up))| {
        let u = (k + 1) as f64 / (WRAP.len() + 1) as f64;
        (1.0 - w) * (b + (a - b) * u) + w * (at[*i] + axes.y_axis * *back + axes.z_axis * *up)
    }));
    let used: f64 = way.windows(2).map(|p| (p[1] - p[0]).length()).sum();
    let free = sag_points(way[way.len() - 1], a, (length - used).max(1e-3), out.len(), side);
    way.extend(free);
    resample(&way, out);
}

/// The six threads of a marionette in the world on every frame, from where their anchors `a` are and where they are `tied`: straight whenever they pull the member, sagging only when the
/// control comes down to it, the head thread streaming between it and the falling control and lying slack over the ground it
/// lands on, taken by a hand at the grab point and pulled, every thread whole again from the knot.
pub fn drawn_world(
    ts: &[f64],
    p: &Plan,
    a: &[[DVec3; 6]],
    tied: &[[DVec3; 6]],
    turn: &DMat3,
    cross: &Cross,
    her: &Her,
    d: Drawing,
) -> [Thread; 6] {
    let (now, times) = regimes(ts, p);
    let pulls = taut(ts, p, cross);
    let one = |j: usize| {
        let part = PARTS[j];
        let n = d.points;
        let head = part == Part::Head;
        let (av, bv): (Vec<DVec3>, Vec<DVec3>) = a.iter().zip(tied).map(|(a, b)| (a[j], b[j])).unzip();
        let span: Vec<f64> = av.iter().zip(&bv).map(|(a, b)| (*a - *b).length()).collect();
        let hold: Vec<bool> = world::held(ts, p, part).iter().map(|h| *h > 0.5).collect();
        let shortest = (0..ts.len()).filter(|i| pulls[*i] && hold[*i]).map(|i| span[i]).reduce(f64::min);
        let length = shortest.unwrap_or(span[holds_from(ts, p)]);
        let at = cut_of(p, part).map_or(0.5, |c| c.at);
        let side = *turn * DVec3::new(SIDE[j], 0.0, 0.0);
        let behind = *turn * DVec3::Y;
        let still = ts.len() < 2;
        let rate = if still { vec![0.0; ts.len()] } else { np::gradient_at(&span, ts) };
        let speed = if still { vec![DVec3::ZERO; ts.len()] } else { speeds(&bv, ts) };
        // it snaps taut: a shake (how hard: how fast the slack was taken up)
        let slack = |i: usize| span[i] < length - 0.015;
        let snaps: Vec<(f64, f64)> = (1..ts.len())
            .filter(|i| slack(i - 1) && !slack(*i) && hold[*i])
            .map(|i| (ts[i], (rate[i].abs() * 0.012).min(0.02)))
            .collect();
        let mut th = Thread::new(ts.len(), n);
        let mut parted: Option<(DVec3, f64)> = None;
        for (i, &t) in ts.iter().enumerate() {
            let (a, b) = (av[i], bv[i]);
            let own = i * n..(i + 1) * n;
            th.low[own.clone()].fill(b);
            if hold[i] {
                parted = None;
                let main = &mut th.main[own.clone()];
                let axes = &her.axes[i];
                if head && now.yanked[i] && !now.carry[i] {
                    resample(&[a, her.grab[i], b], main); // a hand pulls it at the grab
                } else if part == Part::Back && axes.y_axis.dot(a - b) < 0.0 {
                    let way = (a - b) / (a - b).length().max(1e-9);
                    let w = (-axes.y_axis.dot(way) / 0.25).clamp(0.0, 1.0);
                    wrapped(a, b, length, side, axes, [her.neck[i], her.head[i], tied[i][0]], w, main);
                } else {
                    // landed, it has paid out round the stirrer: slack
                    let paid = if now.landed[i] && head { length.max(1.12 * span[i]) } else { length };
                    super::sag(a, b, paid, side, main);
                }
                if now.fall[i] && head {
                    // streaming in the air between the member and the control
                    let tau = t - times.rel;
                    let (x, y) = (0.04 * length * (9.0 * tau + 0.7).sin(), 0.02 * length * (14.0 * tau).sin());
                    shake(main, side, |u| x * (PI * u).sin());
                    shake(main, behind, |u| y * (PI * u).sin().powi(2));
                }
                if let Some((middle, r)) = her.land.filter(|_| now.landed[i]) {
                    // slack on the ground, not through it
                    let r = r + d.radius + 0.002;
                    for q in main.iter_mut() {
                        let out = *q - middle[i];
                        if out.length() < r {
                            *q = middle[i] + out / out.length() * r;
                        }
                    }
                }
                let by: f64 = snaps.iter().map(|(s, amp)| twang(t - s, [*amp, TWANG[1], TWANG[2]])).sum();
                shake(main, side, |u| by * (PI * u).sin());
                th.show_main[i] = true;
            } else {
                let (c, since) = *parted.get_or_insert_with(|| {
                    let from = if i > 0 { th.main[own.start - n..own.start].to_vec() } else { sag_points(a, b, length, n, side) };
                    (point_at(&from, at), t)
                });
                let tau = t - since;
                cut_upper(a, c, tau, side, &mut th.main[own.clone()]);
                th.show_main[i] = tau < YANK + 0.08;
                let hang = DVec3::NEG_Z - 0.12 * speed[i] / speed[i].length().max(1.0);
                // tied to the member: it hangs from it
                cut_lower(b, c, tau, hang, -1e9, None, d.radius, &mut th.low[own.clone()]);
                th.show_low[i] = true;
            }
            th.snip[i] = match parted {
                _ if head && now.yanked[i] => her.grab[i],
                Some((c, _)) => c,
                None => point_at(&th.main[own], at),
            };
        }
        th.said(length, p.cut_time(part), Some(snaps.len()));
        th
    };
    let all: Vec<Thread> = (0..6).into_par_iter().map(one).collect();
    all.try_into().unwrap_or_else(|_| unreachable!())
}
