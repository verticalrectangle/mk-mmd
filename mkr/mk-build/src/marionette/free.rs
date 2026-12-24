//! A marionette set free (docs/design.md: Marionette, set free): the keys `seat`, `gather`, `scissors`, `snip`, `ascend`,
//! `haul` and `crossed` with the knot and the clip's `loop`.
//!
//! She sits in her seat on her threads (her hips on its point, her thighs over its front, her shins hanging), the control
//! over her head, alive under it (its own keys move her chest and head as the standing puppet's do). Her fist gathers the
//! six threads into one bundle over her head (`gather`), her other hand takes the scissors from where they lie and brings
//! them to it (`scissors`); on the `snip` the blades shut, every thread is cut just above her fist, the control is dropped
//! and falls past her with the upper pieces, and the pieces left on her are her tails, held in her fist a moment, then let
//! go with the scissors. Weightless she floats up out of her seat (`ascend`): her hips first, her legs trailing, her arms
//! opening, her head steady, faster and faster, then (unseen) easing to a hover where she turns slowly. A hand comes up
//! under her with the ends of her tails (`haul`): ON its time it shuts and pulls, they snap taut, she jolts down, her limbs
//! flung up, and she settles facing the lens; she is hauled down, in tugs ON their times (she drops with each, late, and
//! swings after it), between them at an even speed, her arms crossed (`crossed`). Let go, she falls into her seat (a
//! ballistic arc from how the haul left her) and lands ON the knot, which ties every thread on her again as the control
//! swings in over her head. With `loop` every moment plays `loop` s earlier (and later) too, so the pre-roll replays the
//! clip's end and its last frame goes on into its first.
//!
//! Frames as [`super::world`]'s: her LEVEL frame (her rest frame), her BODY frame (her root as it moves). The plan is what
//! [`super::world::world_plan`] returns and [`Free`]: the phases, the moments, how far each thread is gathered into her
//! fist, the scissors' hold and blades, the hand's point and the tails' runs, for the build to draw the threads.

use super::arm::{Hands, two_bone, unit};
use super::world::{Aims, Bar, Hand, Moving, Played, REGIME, Regimes, Rig, clear_torso, flatten, frame_at, rot_axis, to_level, window};
use super::*;
use glam::DMat3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(into = "u8")]
pub enum Phase {
    Seated,
    Free,
    Haul,
    Fall,
}

impl From<Phase> for u8 {
    fn from(p: Phase) -> u8 {
        p as u8
    }
}

/// Her hands after their keys: a little late, a little past (nothing arrives at once).
const HANDS: Spring = (0.22, 0.55);
/// Her legs flung up at a jolt: quick, and quickly back.
const FLING: Spring = (0.2, 0.4);
/// Her knees come together after a let-go (the seat's `close`), and part again (s).
const CLOSE: [f64; 2] = [0.15, 0.4];
/// Her hips after the hand's pulls: late, a swing past and back.
const HAUL_SPRING: Spring = (0.55, 0.28);
/// Her sideways swing under a hauling hand (a long pendulum).
const SWAY: Spring = (1.6, 0.18);
/// The control swinging in at a knot: its swing dies in this many s, with this period.
const SWING_IN: [f64; 2] = [0.09, 0.36];
/// Where it swings in from (m, her frame: her right, behind, below: slack).
const SWING_FROM: DVec3 = DVec3::new(-0.22, 0.25, -0.28);
/// Landing in her seat, the hips go into it and bounce: depth (m), decay, period (s).
const BOUNCE: [f64; 3] = [0.035, 0.1, 0.26];
/// The bundle is cut this far above her fist (m): just over it, the scissors' hand beside and a little above the fist, both
/// hands in plain view.
pub const CUT_ABOVE: f64 = 0.08;
/// The hand comes up under her with her tails' ends this long before a haul's catch (s, unseen).
pub(super) const APPROACH: f64 = 1.2;
/// Slack in her tails the hand takes up just before the catch (m).
const SLACK: f64 = 0.12;
/// The dropped control tumbles (degrees a second).
const DROP_SPIN: f64 = 200.0;
/// The leg bar's hand recoils at the snip, up out of the picture (m/s, her frame).
const LEG_TOSS: DVec3 = DVec3::new(0.0, 0.2, 9.0);
/// The leg bar over her knees' threads, above the picture (m from her crown, her frame).
const LEG_HOME: DVec3 = DVec3::new(0.0, -0.45, 0.5);
/// The control, whipped up at the snip, is still drawn this long (s): it is out of the picture by then.
pub(super) const SHOWN_AFTER_SNIP: f64 = 0.6;
/// A snip's tails are drawn this long after it (s): her take is over by then, she is out of the picture.
const TAILS_SHOWN: f64 = 1.8;
/// From her wrist to the middle of her fist (m): the bundle runs through it.
const HAND_TO_FIST: f64 = 0.07;
/// The bundle is held as high as her arm reaches with its elbow still bent: this share of it.
const FIST_REACH: f64 = 0.9;
/// From her wrist to the scissors' cut point as she holds them, along her forearm (m).
const SCISSORS_REACH: f64 = 0.135;
/// Of `scissors.dur`: her other hand is up beside her head with the scissors (its `Raise` key at 0.7, a little late); its
/// own thread joins the bundle from then.
const SCISSORS_UP: f64 = 0.8;
/// Degrees off the lens a hovering turn has her when a haul's hand catches her tails.
const CATCH_TURN: f64 = 70.0;
/// Degrees a shoulder rises as its hand goes up over it (an arm raised high lifts it).
const SHRUG: f64 = 14.0;
/// Her body rolls as she rises (degrees, - her left side up), from the rise's start.
const ROLL: [[f64; 2]; 5] = [[0.0, 0.0], [0.5, -3.0], [1.3, -8.0], [2.6, -4.0], [4.0, 0.0]];
/// Her legs hanging free, left and right: the way from each hip to its ankle (her frame: the feet a little behind, so the
/// knees bend forward) and the share of the leg's length it spans (soft knees, the left one more).
const TRAIL: [(DVec3, f64); 2] = [(DVec3::new(0.03, 0.25, -1.0), 0.92), (DVec3::new(-0.02, 0.12, -1.0), 0.95)];
/// The rise's soft Y: each wrist from its shoulder in her arm's reach (out, forward -, up; 0.9 of it: the elbows bent 40 to
/// 50 degrees), her fist's hand (first) the higher,
const OPEN: [[f64; 3]; 2] = [[0.45, -0.15, 0.80], [0.62, -0.20, 0.62]];
/// and drifting a little lower as she floats on.
const EASED: [[f64; 3]; 2] = [[0.52, -0.10, 0.74], [0.68, -0.15, 0.55]];

/// Values eased from key to key (a smoothstep between neighbours), held outside them.
fn keys_track<const K: usize>(ts: &[f64], mut keys: Vec<(f64, [f64; K])>) -> Vec<[f64; K]> {
    keys.sort_by(|a, b| np::order(a.0, b.0));
    let last = keys.len() - 1;
    ts.iter()
        .map(|&t| {
            let i = keys.partition_point(|k| k.0 <= t);
            if i == 0 || last == 0 || t <= keys[0].0 {
                return keys[0].1;
            }
            if i > last || t >= keys[last].0 {
                return keys[last].1;
            }
            let ((a, u), (b, v)) = (&keys[i - 1], &keys[i]);
            let w = smoothstep((t - a) / (b - a).max(1e-6));
            std::array::from_fn(|k| u[k] * (1.0 - w) + v[k] * w)
        })
        .collect()
}

/// The free keys' moments in order of time, with their replays `loop` s earlier and later (the pre-roll replays the end;
/// the end is followed by the start).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Moments {
    pub knot: Vec<f64>,
    pub snip: Vec<f64>,
    /// her hand opening after the snip
    #[serde(rename = "let")]
    pub let_go: Vec<f64>,
    pub haul: Vec<f64>,
    /// the haul's let-go
    pub to: Vec<f64>,
    pub gather: Vec<f64>,
    pub scissors: Vec<f64>,
}

pub fn moments(p: &Plan) -> Moments {
    let w = &p.world;
    let rep = |t: Option<f64>| match (t, w.loop_s.filter(|l| *l != 0.0)) {
        (None, _) => Vec::new(),
        (Some(t), None) => vec![t],
        (Some(t), Some(l)) => vec![t - l, t, t + l],
    };
    Moments {
        knot: rep(w.knot.as_ref().map(|k| k.t)),
        snip: rep(w.snip.as_ref().map(|s| s.t)),
        let_go: rep(w.snip.as_ref().map(|s| s.t + s.let_go)),
        haul: rep(w.haul.as_ref().map(|h| h.t)),
        to: rep(w.haul.as_ref().map(|h| h.to)),
        gather: rep(w.gather.as_ref().map(|g| g.t)),
        scissors: rep(w.scissors.as_ref().map(|s| s.t)),
    }
}

/// On each frame what she does and the moment it began (minus infinity before any: at her place): seated from a knot, free
/// from a snip, hauled from a haul's catch, falling from its let-go.
pub fn phases(ts: &[f64], m: &Moments) -> Vec<(Phase, f64)> {
    let of = |ts: &[f64], p: Phase| ts.iter().map(|&t| (t, p)).collect::<Vec<_>>();
    let mut marks = of(&m.knot, Phase::Seated);
    marks.extend(of(&m.snip, Phase::Free));
    marks.extend(of(&m.haul, Phase::Haul));
    marks.extend(of(&m.to, Phase::Fall));
    marks.sort_by(|a, b| np::order(a.0, b.0).then(a.1.cmp(&b.1)));
    let mark = |t: &f64| match marks.partition_point(|k| k.0 <= *t) {
        0 => (Phase::Seated, f64::NEG_INFINITY),
        i => (marks[i - 1].1, marks[i - 1].0),
    };
    ts.iter().map(mark).collect()
}

/// Her ankles' goals in her body frame sitting upright: each thigh forward from its hip joint (turned `knees` degrees toward
/// her left, 8 degrees down), the shin hanging from the knee, the foot on the floor if it reaches it (then the shin slants
/// forward).
pub fn seated_ankles(rig: &Rig, floor: f64, h_seat: DVec3, knees: f64) -> [DVec3; 2] {
    let floor = floor - (h_seat.z - rig.pivot.z); // the floor in her body frame
    let ((sk, ck), (sd, cd)) = (knees.to_radians().sin_cos(), 8f64.to_radians().sin_cos());
    let d = DVec3::new(sk * cd, -ck * cd, -sd);
    SIDES.map(|s| {
        let leg = &rig.legs[s as usize];
        let k = rig.hips[s as usize] + leg.thigh * d;
        let mut a = k + leg.shin * unit(DVec3::new(0.0, 0.10, -1.0));
        let low = floor + rig.ankles[s as usize].z;
        if a.z < low {
            a.z = low;
            a.y = k.y - (leg.shin * leg.shin - (k.z - a.z) * (k.z - a.z)).max(0.0).sqrt();
        }
        a
    })
}

/// The joint of her arm (her frame) with its shoulder raised `a` rad: turned up about the root of her shoulder bone, about
/// her front-to-back axis.
pub fn shoulder(rig: &Rig, side: Side, a: f64) -> DVec3 {
    let c = rig.clavicles[side as usize];
    c + DMat3::from_rotation_y(-side.sign() * a) * (rig.shoulders[side as usize] - c)
}

/// Where her fist holds the gathered threads (her crown + `at`: over her head, in front of her ears), lowered a centimetre
/// at a time until the fist reaches it and her scissors reach the cut point over it, each arm with its elbow still bent (its
/// shoulder raised); that cut point; and the other arm's elbow out at its side and up, so that arm comes over the top of her
/// head, not across her face. All in her body frame.
pub fn bundle_point(rig: &Rig, at: DVec3, fist: Side, scissors: Side) -> (DVec3, DVec3, DVec3) {
    let raised = |s: Side| shoulder(rig, s, SHRUG.to_radians());
    let reach = |s: Side| rig.arms[s as usize].upper + rig.arms[s as usize].fore;
    let elbow = rig.shoulders[scissors as usize]
        + rig.arms[scissors as usize].upper * unit(DVec3::new(scissors.sign() * 0.8, -0.35, 0.5));
    let mut b = rig.crown + at;
    let cut = DVec3::Z * CUT_ABOVE;
    for _ in 0..40 {
        if (b - raised(fist)).length() <= FIST_REACH * reach(fist) + HAND_TO_FIST
            && (b + cut - raised(scissors)).length() <= FIST_REACH * reach(scissors) + SCISSORS_REACH
        {
            break;
        }
        b.z -= 0.01;
    }
    (b, b + cut, elbow)
}

/// `target` and whole turns, nearest to `a`.
fn nearest(a: f64, target: f64) -> f64 {
    target + 2.0 * PI * np::rint((a - target) / (2.0 * PI))
}

fn windows(wins: &[[f64; 2]], clip: Option<f64>) -> Vec<[f64; 2]> {
    let shifts = clip.filter(|l| *l != 0.0).map_or(vec![0.0], |l| vec![0.0, -l, l]);
    wins.iter().flat_map(|w| shifts.iter().map(move |s| [w[0] + s, w[1] + s])).collect()
}

/// How far her hips rise over her seat before she hovers (m): where the haul catches her (planned back from the seat: the
/// fall into it, the haul's pulls), else the ascend's `stop` (3 m).
pub fn hover_height(w: &World) -> f64 {
    let Some(h) = &w.haul else { return w.ascend.as_ref().and_then(|a| a.stop).filter(|s| *s != 0.0).unwrap_or(3.0) };
    let let_go = h.fall * h.speed + 0.5 * GRAVITY * h.fall * h.fall;
    let_go + h.jolt + h.speed * (h.to - h.t - 0.15).max(0.0) + h.drop * h.tugs.len() as f64
}

/// When her tails are run and drawn: from each snip, and from before each catch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TailRun {
    /// the pieces a snip left on her (else a haul's)
    pub snip: bool,
    pub from: f64,
    pub to: f64,
}

/// From each snip for [`TAILS_SHOWN`] s (to the hand coming up with their ends before a catch, or a knot, if sooner); from
/// before each catch (the hand bringing their ends up under her, unseen) to the knot after its let-go.
pub fn tail_runs(m: &Moments) -> Vec<TailRun> {
    let snips = m.snip.iter().map(|&s| {
        let catch = m.haul.iter().filter(|h| **h > s).map(|h| h - APPROACH - 0.3);
        let knot = m.knot.iter().filter(|k| **k > s).copied();
        TailRun { snip: true, from: s, to: catch.chain(knot).fold(s + TAILS_SHOWN, f64::min) }
    });
    let hauls = m.haul.iter().zip(&m.to).map(|(h, to)| {
        let knot = m.knot.iter().find(|k| *k > to);
        TailRun { snip: false, from: h - APPROACH - 0.3, to: knot.copied().unwrap_or(to + 1.0) }
    });
    snips.chain(hauls).collect()
}

/// The hauling hand's pull from where it caught her, `tau` s after the catch: the jolt ON the catch, then hand over hand: an
/// even pull at `speed` and a tug ON each of `tugs` (set off early, so she drops on it), the hands taking turns a little to
/// each side.
fn haul_pull(tau: f64, h: &Haul) -> DVec3 {
    let mut z = -h.jolt * smoothstep((tau + 0.02) / 0.09);
    z -= h.speed * (tau - 0.15).max(0.0) * smoothstep((tau - 0.15) / 0.5);
    let mut x = 0.0;
    for (k, tug) in h.tugs.iter().enumerate() {
        let u = tau - (tug - h.t);
        let pulled = smoothstep((u + 0.10) / 0.14);
        z -= h.drop * pulled;
        x += 0.05 * if k % 2 == 0 { 1.0 } else { -1.0 } * (pulled - smoothstep((u - 0.3) / 0.5));
    }
    DVec3::new(x, 0.0, z)
}

/// The scissors in her hand from her taking them (part way through `scissors.dur`) until she drops them (`snip.drop` after
/// the snip, out at her side), their blades opening as she brings them up and shut ON the snip; dropped, they fall for 1.2
/// s, then lie where they lay (her rise has taken her out of the picture).
#[derive(Clone, Debug, Serialize)]
pub struct ScissorsHold {
    pub side: Side,
    pub prop: Option<String>,
    pub held: Vec<bool>,
    /// 0..1
    pub open: Vec<f64>,
    /// from her dropping them, until they lie
    pub falling: Vec<(f64, f64)>,
}

fn sides(w: &World) -> (Side, Side) {
    let fist = w.gather.as_ref().map_or(Side::L, |g| g.side);
    (fist, w.scissors.as_ref().map_or(fist.other(), |s| s.side))
}

pub fn scissors_hold(ts: &[f64], p: &Plan, m: &Moments) -> ScissorsHold {
    let w = &p.world;
    let mut out = ScissorsHold {
        side: sides(w).1,
        prop: w.scissors.as_ref().map(|s| s.prop.clone()),
        held: vec![false; ts.len()],
        open: vec![0.0; ts.len()],
        falling: Vec::new(),
    };
    let (Some(sc), Some(sn)) = (&w.scissors, &w.snip) else { return out };
    for &t in &m.scissors {
        let Some(&snip) = m.snip.iter().find(|s| **s > t) else { continue };
        for (i, &at) in ts.iter().enumerate() {
            out.held[i] |= at >= t + 0.42 * sc.dur && at < snip + sn.drop;
            if at < snip {
                out.open[i] = out.open[i].max(smoothstep((at - (t + 0.55 * sc.dur)) / (0.4 * sc.dur)));
            }
        }
        out.falling.push((snip + sn.drop, snip + sn.drop + 1.2));
    }
    out
}

/// How far each thread is gathered into her fist (0..1), for each of [`PARTS`]: from the gather's start her fist sweeps them
/// in (her own wrist's first, the other hand's last), until the snip cuts them. The other hand's thread waits (`wait`) for
/// that hand to come up beside her head with the scissors: it joins the bundle from the side, never from the table across
/// her face. Without `wait`: the sweep alone, each thread taken when her fist comes to it.
pub fn gathered(ts: &[f64], p: &Plan, m: &Moments, wait: bool) -> [Vec<f64>; 6] {
    let w = &p.world;
    let mut out: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; ts.len()]);
    let Some(g) = &w.gather else { return out };
    let last = Part::wrist(g.side.other());
    let order = [Part::wrist(g.side), Part::KneeL, Part::KneeR, Part::Back, Part::Head, last];
    for &t in &m.gather {
        let prev = m.snip.iter().copied().filter(|s| *s <= t).fold(f64::NEG_INFINITY, f64::max);
        let end = m.snip.iter().copied().find(|s| *s > t).unwrap_or(f64::INFINITY);
        let up = w.scissors.as_ref().filter(|_| wait).and_then(|sc| {
            let near = m.scissors.iter().filter(|s| prev < **s && **s < end);
            near.map(|s| s + SCISSORS_UP * sc.dur).reduce(f64::min)
        });
        for (k, part) in order.into_iter().enumerate() {
            let mut a = t + g.dur * (0.3 + 0.12 * k as f64);
            if part == last {
                a = a.max(up.unwrap_or(a));
            }
            for (o, &at) in out[part as usize].iter_mut().zip(ts).filter(|(_, at)| **at < end) {
                *o = o.max(smoothstep((at - a) / (0.18 * g.dur)));
            }
        }
    }
    out
}

/// What a marionette set free does besides ([`Played::free`]).
#[derive(Clone, Debug)]
pub struct Free {
    pub phase: Vec<Phase>,
    /// s since the phase began
    pub since: Vec<f64>,
    pub moments: Moments,
    /// how far each of [`PARTS`]' threads is gathered into her fist
    pub gathered: [Vec<f64>; 6],
    pub scissors: ScissorsHold,
    /// where the hauling hand holds her tails, on the frames `pinned`
    pub grab: Vec<DVec3>,
    pub pinned: Vec<bool>,
    pub runs: Vec<TailRun>,
    /// how far she sits (1) or hangs free (0)
    pub seated: Vec<f64>,
    pub h_seat: DVec3,
    /// her fist's hand
    pub side: Side,
    /// m her hips rise over her seat before she hovers
    pub hover_m: f64,
    /// how fast she comes into her seat (m/s), by the clip second she lands on
    pub landings_mps: Vec<(f64, f64)>,
}

/// The plan with its `loop` a whole number of the frames `ts` are on, so the replay of the end lands on the end's frames.
pub fn snapped(p: &Plan, ts: &[f64]) -> Plan {
    let mut p = p.clone();
    if let Some(l) = p.world.loop_s.as_mut().filter(|_| ts.len() > 1) {
        let fps = 1.0 / (ts[1] - ts[0]);
        *l = np::rint(*l * fps) / fps;
    }
    p
}

/// How far she sits (1) or hangs free (0): her legs come up and trail as she rises, reach for the seat over the last 0.35 s
/// of a fall into it.
fn seated_weight(t: f64, (phase, since): (Phase, f64), m: &Moments) -> f64 {
    let mut w = match phase {
        Phase::Seated => 1.0,
        Phase::Free if since < 0.9 => 1.0 - smoothstep(since / 0.6),
        _ => 0.0,
    };
    if phase == Phase::Fall {
        for k in m.knot.iter().filter(|k| t >= **k - 0.35 && t < **k) {
            w = smoothstep((t - (k - 0.35)) / 0.33);
        }
    }
    w
}

/// How far her knees are drawn together (the seat's `close`): from each let-go of a haul as she falls into her seat and
/// lands ON the knot, until `part` s after the knot (0 parts them on the knot's own frame, a landing on a cut).
fn closed_weight(t: f64, m: &Moments, part: f64) -> f64 {
    let out = CLOSE[1].min(part);
    m.to.iter().fold(0.0, |w: f64, to| {
        let Some(knot) = m.knot.iter().find(|k| *k > to) else { return w };
        let end = knot + part;
        let gone = if out > 0.0 { smoothstep((t - end) / out) } else { step(t, end - 1e-6) };
        w.max(smoothstep((t - to) / CLOSE[0]) * (1.0 - gone))
    })
}

/// The plan from the table (its `world`: seat, gather, scissors, snip, ascend, haul, crossed, knot, loop), the cross's own
/// plan (its sway, turns and `raise` move the control and, through [`body_plan`], her chest and head while she sits on her
/// threads), her measures and where the seat and the scissors are.
pub fn free_plan(ts: &[f64], p: &Plan, cross: &Cross, rig: &Rig, aims: &Aims) -> Played {
    let n = ts.len();
    let p = &snapped(p, ts); // the replay lands on the end's frames
    let w = &p.world;
    let lag = p.lag;
    let seat = aims.seat.expect("a marionette set free has a seat");
    let own_seat = w.seat.as_ref().expect("a marionette set free has a seat");
    let hipmid = 0.5 * (rig.hips[0] + rig.hips[1]);
    let yaw_seat = seat.facing.x.atan2(-seat.facing.y);
    let ry = DMat3::from_rotation_z(yaw_seat);
    let h_seat = seat.hip + ry * (rig.pivot - hipmid);
    let m = moments(p);
    let ph = phases(ts, &m);
    let since = each(n, |i| ts[i] - ph[i].1);
    let (haul, asc, snip) = (w.haul.as_ref(), w.ascend.as_ref(), w.snip.as_ref());
    let z_hover = hover_height(w);
    let yaw_face = haul.map_or(yaw_seat, |h| yaw_seat + h.face.to_radians());
    let g_rel = haul.map_or(DVec3::ZERO, |h| DMat3::from_rotation_z(yaw_face) * DVec3::from(h.at));
    // ---- her hips, attitude and turn, phase by phase in time order (each from where the one before left her)
    let mut h = vec![DVec3::ZERO; n];
    let (mut theta, mut roll, mut yaw) = (vec![0.0; n], vec![0.0; n], vec![yaw_seat; n]);
    let mut g = vec![DVec3::ZERO; n];
    let mut pinned = vec![false; n];
    let mut landings_mps = Vec::new();
    let mut prev: Option<DVec3> = None;
    let (mut prev_v, mut prev_yaw) = (DVec3::ZERO, yaw_seat);
    let nod = |t: f64, keys: &Eased| keys.at(t).to_radians();
    let mut a = 0;
    while a < n {
        let (phase, mark) = ph[a];
        let b = a + ph[a..].iter().take_while(|x| x.1 == mark).count();
        match phase {
            Phase::Seated => {
                let v = if prev.is_some() { -prev_v.z } else { 0.0 };
                let depth = BOUNCE[0].min(0.005 * v.max(0.0));
                if depth > 0.0 {
                    landings_mps.push((mark, np::py_round(v, 2))); // she lands: into the seat and a bounce
                }
                for i in a..b {
                    h[i] = h_seat;
                    if depth > 0.0 {
                        let t = since[i].max(0.0);
                        h[i].z -= depth / 0.57 * (-t / BOUNCE[1]).exp() * (2.0 * PI * t / BOUNCE[2]).sin();
                    }
                    yaw[i] = nearest(prev_yaw, yaw_seat);
                }
            }
            Phase::Free => {
                h[a..b].fill(h_seat);
                yaw[a..b].fill(prev_yaw);
                if let (Some(asc), Some(snip)) = (asc, snip) {
                    let acc = asc.height / ((asc.by - asc.t).max(0.2) * (asc.by - asc.t).max(0.2));
                    let t1 = (z_hover.max(0.05) / (2.0 * acc)).sqrt();
                    let (lean, sides) = (Eased::new(&[[0.0, 0.0], [0.35, -12.0], [1.0, -4.0], [2.2, 0.0]]), Eased::new(&ROLL));
                    let from = nearest(prev_yaw, yaw_seat);
                    let mut rate = asc.turn.to_radians();
                    if let Some(catch) = m.haul.iter().find(|h| **h > mark) {
                        // turning so the catch finds her CATCH_TURN off the lens
                        let hovers = catch - (mark + (asc.t - snip.t) + 2.0 * t1);
                        if hovers > 1.0 {
                            let need = yaw_face - CATCH_TURN.to_radians() - from;
                            let turns = np::rint((rate * hovers - need) / (2.0 * PI));
                            rate = (need + 2.0 * PI * turns) / hovers;
                        }
                    }
                    for i in a..b {
                        let u = (since[i] - (asc.t - snip.t)).max(0.0);
                        let left = 2.0 * t1 - u;
                        let z = if u <= t1 {
                            acc * u * u
                        } else if left >= 0.0 {
                            z_hover - acc * left * left
                        } else {
                            z_hover
                        };
                        let hov = u - 2.0 * t1;
                        h[i].z += z + 0.03 * (2.0 * PI * hov / 3.2).sin() * smoothstep(hov / 1.5);
                        theta[i] = nod(u, &lean);
                        roll[i] = nod(u, &sides);
                        yaw[i] = from + rate * hov.max(0.0) * smoothstep(hov);
                    }
                }
            }
            Phase::Haul => {
                let haul = haul.expect("a haul's phase has a haul");
                let entry = prev.unwrap_or(h_seat + DVec3::Z * z_hover);
                let pull: Vec<DVec3> = since[a..b].iter().map(|t| haul_pull(*t, haul)).collect();
                let sway = follow(&ts[a..b], &pull.iter().map(|p| p.x).collect::<Vec<_>>(), SWAY, lag);
                let down = follow(&ts[a..b], &pull.iter().map(|p| p.z).collect::<Vec<_>>(), HAUL_SPRING, lag);
                let lean = Eased::new(&[[0.0, 0.0], [0.08, -6.0], [0.5, 5.0], [0.9, 4.0]]);
                // on round the way she turns, to face the lens
                let to = nearest(prev_yaw + 0.6, yaw_face);
                for i in a..b {
                    let k = i - a;
                    h[i] = entry + DVec3::new(sway[k], 0.0, down[k]);
                    g[i] = entry + g_rel + pull[k];
                    pinned[i] = true;
                    yaw[i] = prev_yaw + (to - prev_yaw) * smoothstep(since[i] / 0.9);
                    theta[i] = nod(since[i], &lean);
                }
            }
            Phase::Fall => {
                // into her seat, landing ON the next knot; from her last frame before it, at its speed
                let long = haul.map_or(0.5, |h| h.fall);
                let h0 = prev.unwrap_or(h_seat + DVec3::Z * 2.0);
                let te = ts[a.saturating_sub(1)];
                let span = mark + long - te;
                let acc = 2.0 * (h_seat - h0 - prev_v * span) / (span * span);
                let lean = Eased::new(&[[0.0, 4.0], [0.3, -5.0], [long, -3.0]]);
                let to = nearest(prev_yaw, yaw_seat);
                for i in a..b {
                    let u = ts[i] - te;
                    h[i] = h0 + u * prev_v + 0.5 * u * u * acc;
                    yaw[i] = prev_yaw + (to - prev_yaw) * smoothstep(since[i] / long);
                    theta[i] = nod(since[i], &lean);
                }
            }
        }
        prev = Some(h[b - 1]);
        prev_v = if b - a > 1 { (h[b - 1] - h[b - 2]) / (ts[b - 1] - ts[b - 2]).max(1e-6) } else { DVec3::ZERO };
        prev_yaw = yaw[b - 1];
        a = b;
    }
    for &th in &m.haul {
        // the hand comes up under her with the ends of her tails before each catch (unseen), the slack taken up just before
        let i0 = np::searchsorted(ts, th);
        if i0 >= n {
            continue;
        }
        let from = h[i0] + g_rel;
        for i in (0..n).filter(|&i| ts[i] >= th - APPROACH && ts[i] < th) {
            let u = (ts[i] - (th - APPROACH)) / APPROACH;
            let up = smoothstep(u / 0.8);
            let rise = -0.9 * (1.0 - up) + SLACK * up * (1.0 - smoothstep((ts[i] - th + 0.06) / 0.06));
            g[i] = from + DVec3::Z * rise;
            pinned[i] = true;
        }
    }
    let rot = each(n, |i| {
        DMat3::from_rotation_z(yaw[i]) * DMat3::from_rotation_x(theta[i]) * DMat3::from_rotation_y(roll[i])
    });
    let root = Moving { pos: each(n, |i| h[i] - rot[i] * rig.pivot), rot };
    // ---- her body: the control's channels while she sits on her threads (no snap: the threads are on her from a swing-in,
    //      the same at the clip's end and in its replay), and what each phase does to her
    let holds = PARTS.map(|part| held(ts, p, part));
    let seated = |i: usize| ph[i].0 == Phase::Seated;
    let held_any =
        each(n, |i| if seated(i) { holds.iter().fold(0.0, |m: f64, h| m.max(h[i])) } else { 0.0 });
    let raise = Eased::new(&p.raise);
    let lift = each(n, |i| {
        p.hops.iter().fold(raise.at(ts[i]), |l, (t, h)| l + h * pulse(ts[i], t - HOP[0] - 0.06, HOP))
    });
    let ctl = Cross {
        lift,
        sway: cross.sway.clone(),
        tilt: cross.tilt.clone(),
        rock: cross.rock.clone(),
        turn: cross.turn.clone(),
        knee: [vec![0.0; n], vec![0.0; n]],
        ..Default::default()
    };
    let from_ever = Plan { from: -1e9, ..p.clone() };
    let mut body = body_plan(ts, &from_ever, &ctl, &rig.legs, Some(&vec![0.0; n]));
    let on = follow(ts, &held_any, REGIME, lag);
    for x in [
        &mut body.lean,
        &mut body.tilt,
        &mut body.turn,
        &mut body.head_tilt,
        &mut body.head_nod,
        &mut body.head_turn,
    ] {
        x.iter_mut().zip(&on).for_each(|(x, on)| *x *= on.clamp(0.0, 1.0));
    }
    let kick = |x: &mut [f64], deg: f64, t0: f64, beat: [f64; 3], spring: Spring| {
        let after = follow(ts, &each(n, |i| pulse(ts[i], t0, beat)), spring, lag);
        x.iter_mut().zip(after).for_each(|(x, a)| *x += deg.to_radians() * a);
    };
    for &k in &m.knot {
        // she lands: her chest and head give and come back
        kick(&mut body.lean, 7.0, k, [0.05, 0.05, 0.35], GIVE);
        kick(&mut body.head_nod, 13.0, k + 0.02, [0.06, 0.04, 0.3], DROP);
    }
    for &th in &m.haul {
        // the jolt flings her head back
        kick(&mut body.head_nod, -15.0, th, [0.05, 0.03, 0.4], DROP);
        kick(&mut body.lean, -7.0, th, [0.05, 0.03, 0.35], GIVE);
    }
    let crossed = windows(&w.crossed, w.loop_s);
    for [from, to] in &crossed {
        // sulking: chin down, her head on one side
        for i in 0..n {
            let w = window(ts[i], *from, *to, 0.4);
            body.lean[i] += 4f64.to_radians() * w;
            body.head_nod[i] += 6f64.to_radians() * w;
            body.head_tilt[i] += 5f64.to_radians() * w;
        }
    }
    for x in [&mut body.rise, &mut body.side, &mut body.behind, &mut body.dip, &mut body.cut_dip, &mut body.guitar] {
        x.fill(0.0);
    }
    // ---- her legs: sitting, hanging free with soft knees, flung up for a moment at the jolt, reaching for the seat as she
    //      falls into it; the seat's `close` draws her knees together from a let-go until they part after the knot
    let sits = seated_ankles(rig, seat.floor, h_seat, own_seat.knees);
    let seated_w = each(n, |i| seated_weight(ts[i], (ph[i].0, since[i]), &m));
    let closed = each(n, |i| own_seat.close * closed_weight(ts[i], &m, own_seat.part));
    // jerked down by her threads: her legs fly up, back
    let flung = each(n, |i| {
        m.haul.iter().fold(DVec3::ZERO, |f, th| f + pulse(ts[i], *th, [0.04, 0.02, 0.16]) * DVec3::new(0.0, -0.08, 0.10))
    });
    let flung = follow_points(ts, &flung, FLING, lag);
    for s in SIDES {
        let k = s as usize;
        let ank = rig.ankles[k];
        let length = rig.legs[k].thigh + rig.legs[k].shin;
        let (way, share) = TRAIL[k];
        let trails = rig.hips[k] + share * length * unit(way) - ank;
        // each knee toward the other (x is her left): a seated knee goes as the ankle under it, a hanging leg turns about
        // its hip, so its ankle goes the farther
        let reach = share * length / rig.legs[k].thigh;
        for i in 0..n {
            let sit = seated_w[i];
            let mut f = (sits[k] - ank) * sit + (trails + flung[i]) * (1.0 - sit);
            f.x -= s.sign() * closed[i] * (sit + (1.0 - sit) * reach);
            body.feet[k][i] = f;
            body.point[k][i] = 0.25 * sit + 0.65 * (1.0 - sit);
            body.knee[k][i] = 0.0;
        }
    }
    // ---- the control, her hands, the threads gathered into her fist, the scissors
    let (cross_at, leg_at) = control(ts, p, &ctl, rig, h_seat, ry, &ph, &m, seat.floor);
    let hands = hands(ts, p, rig, &root, h_seat, ry, &m, &crossed, aims.scissors);
    let grab = each(n, |i| if pinned[i] { g[i] } else { to_level(&root, i, rig.crown) });
    let free = Free {
        phase: ph.iter().map(|p| p.0).collect(),
        since,
        gathered: gathered(ts, p, &m, true),
        scissors: scissors_hold(ts, p, &m),
        grab: g,
        pinned,
        runs: tail_runs(&m),
        seated: seated_w,
        h_seat,
        side: sides(w).0,
        hover_m: np::py_round(z_hover, 2),
        landings_mps,
        moments: m,
    };
    Played {
        root,
        body,
        hands: Some(hands),
        cross: cross_at,
        leg: leg_at,
        grab,
        rest: vec![DVec3::new(0.0, 0.0, -60.0); n],
        resting: vec![false; n],
        theta,
        aloft: each(n, |i| !seated(i) as u8 as f64),
        hips: h,
        regimes: Regimes { pond: each(n, seated), ..Default::default() },
        times: None,
        world: Default::default(),
        free: Some(free),
    }
}

/// The cross and the leg bar in her level frame: held over her head while she sits on her threads (`height` over her crown,
/// its own sway, lift and turns), swinging in at a knot (a pendulum from [`SWING_FROM`]: slack, then taut), let down a
/// little while her fist gathers the threads, dropped at the snip (the cross falling past her, tumbling, behind her and to
/// her right; the leg bar's hand recoiling up over her head), out of the picture [`SHOWN_AFTER_SNIP`] s later until the next
/// knot.
#[allow(clippy::too_many_arguments)]
fn control(
    ts: &[f64],
    p: &Plan,
    ctl: &Cross,
    rig: &Rig,
    h_seat: DVec3,
    ry: DMat3,
    ph: &[(Phase, f64)],
    m: &Moments,
    floor: f64,
) -> (Bar, Bar) {
    let n = ts.len();
    let w = &p.world;
    let crown = h_seat + ry * (rig.crown - rig.pivot);
    let home = crown + DVec3::Z * p.height - ry * rig.head_anchor;
    let gathers: Vec<(f64, f64)> = m
        .gather
        .iter()
        .map(|t| (*t, m.snip.iter().copied().find(|s| s > t).unwrap_or(f64::INFINITY)))
        .collect();
    let mut shown: Vec<bool> = ph.iter().map(|p| p.0 == Phase::Seated).collect();
    let (mut c, mut l) = (Moving::default(), Moving::default());
    for i in 0..n {
        let t = ts[i];
        let mut off = DVec3::new(ctl.sway[i], 0.0, ctl.lift[i]); // her frame
        if let Some(g) = &w.gather {
            for (from, _) in gathers.iter().filter(|g| t < g.1) {
                off.z -= 0.08 * smoothstep((t - from) / g.dur);
            }
        }
        for k in m.knot.iter().filter(|k| t >= **k) {
            let tau = t - k;
            off += (-tau / SWING_IN[0]).exp() * (2.0 * PI * tau / SWING_IN[1]).cos() * SWING_FROM;
        }
        c.pos.push(home + ry * off);
        c.rot.push(
            ry * DMat3::from_rotation_z(ctl.turn[i])
                * DMat3::from_rotation_y(ctl.tilt[i])
                * DMat3::from_rotation_x(ctl.rock[i]),
        );
        l.pos.push(crown + ry * (LEG_HOME + off * DVec3::new(0.6, 1.0, 1.0)));
        l.rot.push(ry);
    }
    for &s in &m.snip {
        // dropped
        let Some(sn) = &w.snip else { break };
        let i0 = frame_at(ts, s, 1, n - 1);
        let (from, to) = (np::searchsorted(ts, s), np::searchsorted(ts, s + SHOWN_AFTER_SNIP));
        let (p0, r0, l0) = (c.pos[i0 - 1], c.rot[i0 - 1], l.pos[i0 - 1]);
        let away = ry * DVec3::from(sn.away);
        for i in from..to {
            let tau = ts[i] - s;
            let fall = DVec3::Z * (0.5 * tau * tau * GRAVITY);
            c.pos[i] = p0 + tau * away - fall;
            c.rot[i] = rot_axis(DVec3::new(0.35, 1.0, 0.25), DROP_SPIN.to_radians() * tau) * r0;
            l.pos[i] = l0 + tau * (ry * LEG_TOSS) - fall;
            l.rot[i] = rot_axis(DVec3::new(1.0, 0.3, 0.2), 4.0 * tau) * ry;
            shown[i] = true;
        }
        for x in [&mut c, &mut l] {
            // what reaches the floor lies there
            if let Some(low) = (from..to).find(|&i| x.pos[i].z < floor + 0.012) {
                let at = DVec3::new(x.pos[low].x, x.pos[low].y, floor + 0.012);
                x.pos[low..to].fill(at);
                let flat = flatten(x.rot[low], DVec3::Z);
                x.rot[low..to].fill(flat);
            }
        }
    }
    (Bar { at: c, shown: shown.clone() }, Bar { at: l, shown })
}

/// Where a hand is, by name.
#[derive(Clone, Copy, PartialEq)]
enum Pose {
    Lap,
    /// at the bundle over her head
    Fist,
    /// up her side
    SideUp,
    /// at the scissors on the table
    Table,
    /// up beside her head with them
    Raise,
    /// up over her head, the blades at the bundle
    Snips,
    /// delight: up and out in a soft Y, her fist's hand higher, the elbows bent out and down, palms up
    Open,
    /// floating so, the arms drifting a little
    Eased,
    Float,
    Flung,
    Falling,
    /// forearms across her chest under her bust, the right one over, held a little out from her
    Crossed,
}

/// Her hands: keys of where each is through the moments, in her body frame: on her lap while she sits on her threads; her
/// fist up her side to the bundle over her head; her other hand to the scissors on the table, taking them, up her side and
/// over to the bundle with its cut point between the blades; after the snip's let-go both arms opening up and out in a soft
/// Y, elbows bent, palms up, the scissors carried out to her side and dropped there; flung up at the jolt and as she falls;
/// crossed over her chest in `crossed`. Eased from key to key and a little late, each hand going on along its forearm turned
/// as each pose asks, its shoulder raised as the hand goes up over it.
#[allow(clippy::too_many_arguments)]
fn hands(
    ts: &[f64],
    p: &Plan,
    rig: &Rig,
    root: &Moving,
    h_seat: DVec3,
    ry: DMat3,
    m: &Moments,
    crossed: &[[f64; 2]],
    grip: Option<DVec3>,
) -> [Hand; 2] {
    let w = &p.world;
    let (fist, blades) = sides(w);
    let (g, sc) = (w.gather.as_ref(), w.scissors.as_ref());
    let hipz = (rig.hips[0].z + rig.hips[1].z) / 2.0;
    let seat_pos = h_seat - ry * rig.pivot;
    let at = g.map_or(DVec3::new(0.14, -0.04, 0.14), |g| g.at.into());
    let (bundle, cut, elbow_s) = bundle_point(rig, at, fist, blades);
    // the wrist `d` m short of a point along the forearm the arm IK gives it (from her shoulder, raised, toward `pole`): her
    // hand goes on along its forearm, so her fist closes round the bundle or her scissors' cut point reaches the cut
    let aimed = |s: Side, to: DVec3, d: f64, pole: DVec3| {
        let arm = rig.arms[s as usize];
        let up = shoulder(rig, s, SHRUG.to_radians());
        let mut wrist = to - d * unit(to - up);
        for _ in 0..12 {
            wrist = to - d * unit(to - two_bone(up, wrist, pole, arm.upper, arm.fore));
        }
        wrist
    };
    // a wrist's target, its elbow's pole and degrees of supination, her body frame
    let pose = |side: Side, name: Pose| -> [f64; 7] {
        let sg = side.sign();
        let of = |x: f64, y: f64, z: f64| DVec3::new(sg * x, y, z);
        let s = rig.shoulders[side as usize];
        let r = rig.arms[side as usize].upper + rig.arms[side as usize].fore;
        let from = |[x, y, z]: [f64; 3]| s + r * of(x, y, z);
        let second = (side != fist) as usize;
        let (at, pole, turned) = match name {
            Pose::Lap => (of(0.11, -0.19, hipz + 0.10), from([1.0, 0.8, -0.7]), 0.0),
            Pose::Fist => {
                let pole = from([1.2, 0.3, -0.1]);
                (aimed(side, bundle, HAND_TO_FIST, pole), pole, 30.0)
            }
            Pose::SideUp => (from([0.75, -0.12, 0.35]), from([1.2, 0.4, -0.5]), 10.0),
            Pose::Table => {
                let at = grip.map_or(from([0.6, -0.5, -0.6]), |g| {
                    ry.transpose() * (g - seat_pos) + DVec3::new(0.0, 0.03, 0.07)
                });
                (at, from([1.0, 0.6, -0.5]), -10.0)
            }
            Pose::Raise => (from([0.55, 0.15, 0.6]), elbow_s + of(0.1, 0.1, 0.0), 20.0),
            Pose::Snips => {
                let pole = elbow_s + of(0.1, 0.1, 0.0);
                (aimed(side, cut, SCISSORS_REACH, pole), pole, 40.0)
            }
            Pose::Open => (from(OPEN[second]), from([1.1, 0.35, -0.3]), 70.0),
            Pose::Eased => (from(EASED[second]), from([1.1, 0.4, -0.4]), 60.0),
            Pose::Float => (from([0.62, -0.25, -0.55]), from([1.2, 0.5, -0.8]), 20.0),
            Pose::Flung => (from([0.55, -0.10, 0.80]), from([1.3, 0.0, -0.3]), 30.0),
            Pose::Falling => (from([0.62, -0.05, 0.70]), from([1.3, 0.1, -0.3]), 30.0),
            Pose::Crossed => {
                let z = s.z - 0.36 * r;
                let at = if side == Side::L { DVec3::new(-0.07, -0.20, z) } else { DVec3::new(0.07, -0.235, z + 0.03) };
                (at, from([1.0, 0.25, -0.9]), 75.0)
            }
        };
        [at.x, at.y, at.z, pole.x, pole.y, pole.z, turned]
    };
    let arms = Hands::new(&rig.rest);
    SIDES.map(|side| {
        let mut keys: Vec<(f64, Pose)> = Vec::new();
        for k in &m.knot {
            keys.extend([(k - 0.25, Pose::Falling), (k + 0.32, Pose::Lap)]);
        }
        if let Some(g) = g.filter(|_| side == fist) {
            for t in &m.gather {
                keys.extend([(*t, Pose::Lap), (t + 0.45 * g.dur, Pose::SideUp), (t + g.dur, Pose::Fist)]);
            }
        }
        if let Some(sc) = sc.filter(|_| side == blades) {
            for t in &m.scissors {
                keys.extend([
                    (*t, Pose::Lap),
                    (t + 0.3 * sc.dur, Pose::Table),
                    (t + 0.45 * sc.dur, Pose::Table),
                    (t + 0.7 * sc.dur, Pose::Raise),
                    (t + sc.dur, Pose::Snips),
                ]);
            }
        }
        for (t, let_go) in m.snip.iter().zip(&m.let_go) {
            let was = if g.is_some() && side == fist {
                Pose::Fist
            } else if sc.is_some() && side == blades {
                Pose::Snips
            } else {
                Pose::Lap
            };
            keys.extend([
                (*let_go, was),
                (let_go + 0.45, Pose::Open),
                (let_go + 1.1, Pose::Eased),
                (t + 3.0, Pose::Float),
            ]);
        }
        for (th, to) in m.haul.iter().zip(&m.to) {
            keys.extend([
                (th - 0.4, Pose::Float),
                (th + 0.08, Pose::Flung),
                (th + 0.22, Pose::Flung),
                (to + 0.15, Pose::Falling),
            ]);
        }
        for [a, b] in crossed {
            keys.extend([(a + 0.38, Pose::Crossed), (*b, Pose::Crossed)]);
        }
        if keys.is_empty() {
            keys.push((ts[0], Pose::Lap));
        }
        let track = keys_track(ts, keys.into_iter().map(|(t, name)| (t, pose(side, name))).collect());
        let late: [Vec<f64>; 7] = std::array::from_fn(|k| {
            follow(ts, &track.iter().map(|v| v[k]).collect::<Vec<_>>(), HANDS, p.lag)
        });
        let s = rig.shoulders[side as usize];
        let arm = rig.arms[side as usize];
        let reach = arm.upper + arm.fore;
        let mut out = Hand::default();
        for i in 0..ts.len() {
            let target = DVec3::new(late[0][i], late[1][i], late[2][i]);
            let pole = DVec3::new(late[3][i], late[4][i], late[5][i]);
            let shrug = SHRUG.to_radians() * smoothstep((target.z - s.z) / (0.7 * reach));
            let joint = shoulder(rig, side, shrug);
            let rel = target - joint;
            let far = rel.length().clamp(0.12, 0.97 * reach);
            let wrist = clear_torso(joint + unit(rel) * far, rig, side.sign());
            let elbow = two_bone(joint, wrist, pole, arm.upper, arm.fore);
            let (dir, palm) = arms.frame(side, joint, elbow, wrist, late[6][i]);
            out.wrist.push(to_level(root, i, wrist));
            out.dir.push(root.rot[i] * dir);
            out.palm.push(root.rot[i] * palm);
            out.pole.push(to_level(root, i, pole));
            out.body.push(wrist);
            out.elbow.push(elbow);
            out.shrug.push(shrug);
            out.shoulder.push(joint);
        }
        out
    })
}

