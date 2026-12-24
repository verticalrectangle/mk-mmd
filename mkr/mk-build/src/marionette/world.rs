//! Marionettes in the world (docs/design.md: Marionette): the keys of `[perform.<cast>] marionette` that move her root: she
//! lies on her back and floats on the water, is jerked up onto her feet, hops landing on given times, is flown flat and
//! swims, loses her threads one at a time, falls when the control is let go, lands on a point, is yanked away by her last
//! thread and is knotted on again. The parent module has the standing puppet, the cross's own channels and the threads.
//!
//! Frames. Her LEVEL frame is her root at rest (x her left, y behind her, z up, metres from where she stands, z the world's
//! vertical); her BODY frame is the root as it moves (the armature's axes). `lie` turns the body about her left axis through
//! her hips (+ head forward: 90 lies on her front, face down; -90 on her back, face up), and a body hung in the air swings
//! under the control as a pendulum, tilting with its swing. The plan gives the root as a rotation R and a translation per
//! frame (a body point q goes to pos + R q in the level frame), her hands as wrist points, directions, palms and elbow
//! poles in the level frame, and the control's bars as level-frame poses.
//!
//! The model. As the standing puppet's, every part gets where its threads (or the ground, or gravity) want it late, through
//! damped springs: her attitude follows the control's, her weight its lift, a hung body swings under it with the period of
//! its length, a hand after where its thread holds it, a free leg after gravity. What holds her decides what she does:
//! lying on the water she rests on her back on the surface (the outline of her body turned, [`lowest`]: the back of her
//! head, her shoulder blades and her seat on it), the surface bobbing (`float`); standing she is on her feet; lifted she
//! hangs; a body held flat whose knee threads are cut sinks at the hips until she hangs from her shoulders; a hand or a leg
//! whose thread is cut drops and swings under gravity. Let go (`release`) she falls with air's drag toward a terminal
//! speed, turning heels over head `tumble` degrees, steered onto the point she lands on (`land`), the control falling after
//! her on her head thread; yanked by that thread (`yank`) she hangs from where it is pulled; knotted on again (`knot`) she
//! hangs upright over her place, swinging to rest.

use super::arm::{Hands, unit};
use super::*;
use glam::{DMat3, DVec2};

pub use super::arm::{RestArm, two_bone};

/// Her attitude after the control's: late, a swing past (about a fifth) and back.
const LIE: Spring = (0.50, 0.45);
/// A body held flat whose knee threads are cut hangs from its shoulders: this share of the angle.
const HANG_SHARE: f64 = 0.3;
/// A hung body's swing under the control dies in about two swings.
const PEND_ZETA: f64 = 0.18;
/// Knotted on, her first swing dies sooner (gone in about four seconds).
const KNOT_ZETA: f64 = 0.35;
/// Lying on the water, the pad gives this share of how far she comes down past it.
const PRESS: f64 = 0.6;
/// The most her head gives into the pad as she lands on her back (rad; about 3 degrees).
const GIVE_MAX: f64 = 0.05;
/// A hand after where its thread (or gravity) holds it.
const HANDS: Spring = (0.42, 0.42);
/// A leg after gravity, swinging, when its thread is cut while she is in the air.
const FEET: Spring = (0.45, 0.30);
/// The head after the body when she comes down on her back on the water: a give into the pad.
const GIVE_HEAD: Spring = (0.30, 0.35);
/// The head's pivot to where it presses (m), for the head's give.
const NECK: f64 = 0.12;
/// The standing puppet's channels fade out (let go) and in (knotted on) so.
pub(super) const REGIME: Spring = (0.25, 1.0);
/// Lifted this far off the surface she starts to hang (m); fully 0.08 further.
const LIFT_OFF: f64 = 0.03;
/// The hands' treading circles while she falls: period (s), size (m).
const TREAD: [f64; 2] = [0.9, 0.05];
/// This long after the control is let go she falls straight (s); then she is steered to where she lands.
const FALL_WAIT: f64 = 0.8;
/// The yank reaches its speed in this (s).
const YANK_RAMP: f64 = 0.06;
/// Her body after her crown as it is pulled away (a snatch).
const YANKED: Spring = (0.15, 0.4);
/// This long after the yank its pull slows to a stop (s): she is out of the picture, then she is
const YANK_STOP: f64 = 0.5;
/// carried back to her place, unseen, arriving this long before the knot (s).
const CARRY: f64 = 0.45;
/// The leg bar is held this far behind her head's end over her legs when she lies face down (m).
const LEG_PRONE: f64 = 0.6;
/// Lying on her back, the leg bar is held this far on past her heels (m): the knee threads rise away from her body, never
/// across it seen from above.
const LEG_SUPINE: f64 = 0.15;
/// Where on the ground beside her (her right) the control lands after her (m, her frame).
const CLATTER_SPOT: DVec2 = DVec2::new(-0.25, 0.02);
/// Tipped this far back she is flat enough for her hands' lying pose (degrees).
const FLAT: f64 = 76.0;

/// Where her wrists are held while she lies on her back (`arms`), for her left: from the shoulder (x outward, y behind her,
/// z up her body), the elbow's pole from the shoulder, the forearm's twist (degrees). `Shoulders`: lifted by their threads
/// in front of her shoulders, the elbows down by her sides, the fingers toward her head and the palms open to her front (a
/// forearm lying flat toward her head would turn the upper arm past a human one).
fn lie_hands(arms: Arms) -> (DVec3, DVec3, f64) {
    match arms {
        Arms::Chest => (DVec3::new(-0.03, -0.13, -0.13), DVec3::new(0.40, 0.20, -0.30), 20.0),
        _ => (DVec3::new(0.07, -0.12, 0.03), DVec3::new(0.2, 0.25, -0.5), -55.0),
    }
}

// ----------------------------------------------------------------------------------------------------- small maths
/// Rotation by `a` rad about `axis` (any length).
pub(super) fn rot_axis(axis: DVec3, a: f64) -> DMat3 {
    DMat3::from_axis_angle(axis / axis.length().max(1e-12), a)
}

/// 0 -> 1 over `ease` s from `a`, back to 0 over the last `ease` s before `b`.
pub fn window(t: f64, a: f64, b: f64, ease: f64) -> f64 {
    smoothstep((t - a) / ease) * (1.0 - smoothstep((t - b + ease) / ease))
}

/// The convex hull of points, counter-clockwise.
pub fn hull2d(pts: &[DVec2]) -> Vec<DVec2> {
    let mut p: Vec<DVec2> = pts.iter().map(|p| DVec2::new(np::round(p.x, 5), np::round(p.y, 5))).collect();
    p.sort_by(|a, b| np::order(a.x, b.x).then(np::order(a.y, b.y)));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    fn half(seq: impl Iterator<Item = DVec2>) -> Vec<DVec2> {
        let mut h: Vec<DVec2> = Vec::new();
        for p in seq {
            while let [.., a, b] = h[..] {
                if (b - a).perp_dot(p - a) > 0.0 {
                    break;
                }
                h.pop();
            }
            h.push(p);
        }
        h.pop();
        h
    }
    let mut out = half(p.iter().copied());
    out.extend(half(p.iter().rev().copied()));
    out
}

/// How far below her hips (`pivot`, her frame) the lowest point of her outline is when she is turned `theta` rad about her
/// left axis: `hull` is her body's outline seen from her side (y, z; no arms, no hair): her soles standing, the back of her
/// head, her shoulder blades and her seat lying on her back.
pub fn lowest(theta: f64, hull: &[DVec2], pivot: DVec3) -> f64 {
    let (s, c) = theta.sin_cos();
    -hull.iter().map(|q| s * (q.x - pivot.y) + c * (q.y - pivot.z)).fold(f64::INFINITY, f64::min)
}

/// The water's surface under her (m): a slow bob `bob` m either way over `period` s, eased in and out over `ease` s at the
/// window's ends, and a quick dip on each of `dips` (back up with a small bounce).
pub fn float_curve(t: f64, f: Option<&Float>) -> f64 {
    let Some(f) = f else { return 0.0 };
    let bob = -f.bob * (2.0 * PI * (t - f.from) / f.period).sin() * window(t, f.from, f.to, f.ease);
    f.dips.iter().filter(|d| t >= **d).fold(bob, |z, d| {
        let tau = t - d;
        z - f.dip * 1.25 * (1.0 - (-tau / 0.04).exp()) * (-tau / 0.3).exp() * (2.0 * PI * tau / 0.8).cos()
    })
}

/// Her own lazy kicks lying on her back (m a knee is up, left and right): a knee comes up `height` and down in about half a
/// `period`, the legs in turn, each kick a little different in size and pace (`wander`, `seed`).
pub fn kick_lifts(ts: &[f64], k: Option<&Kicks>) -> [Vec<f64>; 2] {
    let mut out = [vec![0.0f64; ts.len()], vec![0.0f64; ts.len()]];
    let Some(k) = k else { return out };
    let mut rng = mk_base::rng::Rng::new(k.seed as u64);
    for (i, side) in [k.first, k.first.other()].into_iter().enumerate() {
        let lift = &mut out[side as usize];
        let mut t = k.from + 0.15 + i as f64 * 0.5 * k.period;
        while t < k.to {
            let size = k.height * (1.0 + k.wander * rng.uniform(-1.0, 1.0));
            let dur = 0.55 * k.period * (1.0 + 0.5 * k.wander * rng.uniform(-1.0, 1.0));
            for (l, s) in lift.iter_mut().zip(ts) {
                let up = (PI * ((s - t) / dur).clamp(0.0, 1.0)).sin();
                *l = l.max(size * up * up);
            }
            t += k.period * (1.0 + k.wander * rng.uniform(-0.5, 0.5));
        }
        lift.iter_mut().zip(ts).for_each(|(l, s)| *l *= window(*s, k.from, k.to, 0.4));
    }
    out
}

/// Metres a foot on the ground slides toward the hip when its knee rises `h` above the straight leg.
pub fn slide(h: f64, thigh: f64, shin: f64) -> f64 {
    let h = h.clamp(0.0, 0.95 * thigh.min(shin));
    thigh + shin - (thigh * thigh - h * h).sqrt() - (shin * shin - h * h).sqrt()
}

// -------------------------------------------------------------------------------------------------- what it is given
/// An arm's lengths (m).
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub upper: f64,
    pub fore: f64,
}

/// Her measures in her frame at the settled pose, left before right where there are two.
#[derive(Clone, Debug)]
pub struct Rig {
    /// her hips
    pub pivot: DVec3,
    /// where the head thread meets her
    pub crown: DVec3,
    /// where her back thread meets her
    pub hang: DVec3,
    /// her outline seen from her side ([`lowest`])
    pub hull: Vec<DVec2>,
    pub shoulders: [DVec3; 2],
    /// the roots of her shoulder bones
    pub clavicles: [DVec3; 2],
    /// the legs' joints
    pub hips: [DVec3; 2],
    /// the ankles' goals
    pub ankles: [DVec3; 2],
    pub arms: [Arm; 2],
    pub legs: [Leg; 2],
    pub rest: RestArm,
    /// the head thread's eye, in the cross's frame
    pub head_anchor: DVec3,
    pub leg_home: DVec3,
}

/// A target of `reach`, on every frame.
#[derive(Clone, Debug)]
pub enum ReachAim {
    /// in her level frame
    At(Vec<DVec3>),
    /// one flown on her: where it hangs on her at rest, and its offset from there; it goes where her body takes that point
    OnHer { on: Vec<DVec3>, rel: Vec<DVec3> },
}

/// The seat of a marionette set free, in her level frame.
#[derive(Clone, Copy, Debug)]
pub struct SeatAim {
    pub hip: DVec3,
    /// the way it faces
    pub facing: DVec3,
    /// the floor's height
    pub floor: f64,
}

/// Where the targets are, in her frame.
#[derive(Clone, Debug, Default)]
pub struct Aims {
    /// one for each `reach`
    pub reach: Vec<Option<ReachAim>>,
    /// the point she lands on, on every frame
    pub land: Vec<DVec3>,
    pub seat: Option<SeatAim>,
    /// where the scissors' grip lies
    pub scissors: Option<DVec3>,
}

// ------------------------------------------------------------------------------------------------------- what it plans
/// Rotations as rows of rows.
pub(crate) fn as_rows<S: serde::Serializer>(m: &[DMat3], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(m.iter().map(|m| m.transpose().to_cols_array_2d()))
}

/// A body's place and turn on every frame.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Moving {
    pub pos: Vec<DVec3>,
    #[serde(serialize_with = "as_rows")]
    pub rot: Vec<DMat3>,
}

/// A bar of the control on every frame: its origin, its turn, whether it is drawn.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Bar {
    #[serde(flatten)]
    pub at: Moving,
    pub shown: Vec<bool>,
}

/// A hand on every frame.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Hand {
    /// in her level frame, as `dir`, `palm` and `pole`
    pub wrist: Vec<DVec3>,
    pub dir: Vec<DVec3>,
    pub palm: Vec<DVec3>,
    /// the elbow's
    pub pole: Vec<DVec3>,
    /// the wrist and the elbow in her body frame
    pub body: Vec<DVec3>,
    pub elbow: Vec<DVec3>,
    /// how far its shoulder is raised (rad), and the arm's joint so raised (her frame); one set free only
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shrug: Vec<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shoulder: Vec<DVec3>,
}

/// What she does, frame by frame.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Regimes {
    /// at her place: held over it, lying or standing on it
    pub pond: Vec<bool>,
    pub fall: Vec<bool>,
    /// standing where she landed
    pub landed: Vec<bool>,
    /// hung from the pulled head thread
    pub yanked: Vec<bool>,
    /// carried back to her place unseen, to be knotted on
    pub carry: Vec<bool>,
}

/// Clip seconds; infinite where the plan has no such event.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Times {
    pub rel: f64,
    pub land: f64,
    pub yank: f64,
    pub knot: f64,
    pub carry: f64,
}

impl Times {
    fn rounded(&self) -> Times {
        let r = |t: f64| if t.is_finite() { np::py_round(t, 3) } else { t };
        Times { rel: r(self.rel), land: r(self.land), yank: r(self.yank), knot: r(self.knot), carry: r(self.carry) }
    }
}

/// What a world plan came to.
#[derive(Clone, Debug, Default, Serialize)]
pub struct WorldReport {
    pub lie_deg: [f64; 2],
    pub aloft_s: f64,
    pub height_mm: f64,
    /// To the millisecond; none where the plan has no such event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub times: Option<Times>,
}

/// Her root, her body's channels, her hands and the control in the world.
#[derive(Clone, Debug, Serialize)]
pub struct Played {
    pub root: Moving,
    /// what [`body_plan`] gives (rise 0: the root carries her)
    #[serde(flatten)]
    pub body: Body,
    /// none with `arms = "guitar"`: her hands stay on the guitar she wears
    #[serde(serialize_with = "hands_by_side")]
    pub hands: Option<[Hand; 2]>,
    pub cross: Bar,
    pub leg: Bar,
    /// where the head thread is taken on a yank
    pub grab: Vec<DVec3>,
    /// the surface under her, and whether she is at her place over it
    pub rest: Vec<DVec3>,
    pub resting: Vec<bool>,
    pub theta: Vec<f64>,
    pub aloft: Vec<f64>,
    pub hips: Vec<DVec3>,
    #[serde(skip)]
    pub regimes: Regimes,
    #[serde(skip)]
    pub times: Option<Times>,
    #[serde(skip)]
    pub world: WorldReport,
    /// what a marionette set free does besides
    #[serde(skip)]
    pub free: Option<super::free::Free>,
}

fn hands_by_side<S: serde::Serializer>(h: &Option<[Hand; 2]>, s: S) -> Result<S::Ok, S::Error> {
    match h {
        Some(h) => by_side(h, s),
        None => s.collect_map(std::iter::empty::<(&str, f64)>()),
    }
}

// ----------------------------------------------------------------------------------------------------------- the plan
/// What she does on each frame, and when it turns.
pub fn regimes(ts: &[f64], p: &Plan) -> (Regimes, Times) {
    let w = &p.world;
    let never = f64::INFINITY;
    let rel = w.release.as_ref().map_or(never, |e| e.t);
    let land = w.land.as_ref().map_or(never, |e| e.t);
    let yank = w.yank.as_ref().map_or(never, |e| e.t);
    let knot = w.knot.as_ref().map_or(never, |e| e.t);
    let carry = if knot < never {
        let from = if yank < never { yank + YANK_STOP + 0.25 } else { knot - CARRY - 0.6 };
        from.min(knot - CARRY - 0.05)
    } else {
        never
    };
    let on = |f: &dyn Fn(f64) -> bool| ts.iter().map(|&t| f(t)).collect();
    let r = Regimes {
        pond: on(&|t| t < rel || t >= knot),
        fall: on(&|t| t >= rel && t < land.min(knot)),
        landed: on(&|t| t >= land && t < yank.min(knot)),
        yanked: on(&|t| t >= yank && t < knot),
        carry: on(&|t| t >= carry && t < knot),
    };
    (r, Times { rel, land, yank, knot, carry })
}

/// [`super::held`], a thread knotted back on from the start of the carry (unseen): she hangs as she will once she is seen
/// again.
pub fn held(ts: &[f64], p: &Plan, part: Part) -> Vec<f64> {
    let mut h = super::held(ts, p, part);
    let (_, tm) = regimes(&[], p);
    if tm.knot < f64::INFINITY {
        h.iter_mut().zip(ts).filter(|(_, t)| **t >= tm.carry).for_each(|(h, _)| *h = 1.0);
    }
    h
}

/// Frames her threads pull her (she is at her place, held, the control not let down below her rest): the frames the
/// threads' lengths are taken from (the shortest span each has then: straight whenever it pulls).
pub fn taut(ts: &[f64], p: &Plan, cross: &Cross) -> Vec<bool> {
    let (r, _) = regimes(ts, p);
    each(ts.len(), |i| (r.pond[i] || r.carry[i]) && cross.lift[i] >= -0.005 && ts[i] >= p.from)
}

/// Where a point that moves is at time `t`.
fn at_time(ts: &[f64], t: f64, x: &[DVec3]) -> DVec3 {
    crate::maths::along_points(ts, x, t)
}

/// A light thing let go at `ts[0]` from `p0` with velocity `v0`, falling with air's drag toward `terminal` m/s, tied
/// `length` m from `anchor` (pulled after it while the thread is taut).
pub fn tethered(ts: &[f64], anchor: &[DVec3], p0: DVec3, v0: DVec3, length: f64, terminal: f64) -> Vec<DVec3> {
    let at = grid(ts);
    let n = at.len();
    let (mut j, last) = (0, ts.len() - 1);
    let a: Vec<DVec3> = at
        .iter()
        .map(|&t| {
            while j + 1 < last && ts[j + 1] <= t {
                j += 1;
            }
            if last == 0 || t >= ts[last] {
                return anchor[last];
            }
            (anchor[j + 1] - anchor[j]) / (ts[j + 1] - ts[j]) * (t - ts[j]) + anchor[j]
        })
        .collect();
    let speed = |i: usize| match i {
        _ if n < 2 => DVec3::ZERO,
        0 => (a[1] - a[0]) / GRID,
        i if i == n - 1 => (a[i] - a[i - 1]) / GRID,
        i => (a[i + 1] - a[i - 1]) / (2.0 * GRID),
    };
    let k = GRAVITY / terminal;
    let (mut p, mut v) = (p0, v0);
    let path: Vec<DVec3> = (0..n)
        .map(|i| {
            v += GRID * (DVec3::new(0.0, 0.0, -GRAVITY) - k * v);
            p += GRID * v;
            let d = p - a[i];
            let r = d.length();
            if r > length {
                // the thread is taut: it pulls the thing after her
                let nrm = d / r;
                p = a[i] + nrm * length;
                let away = (v - speed(i)).dot(nrm);
                if away > 0.0 {
                    v -= away * nrm;
                }
            }
            p
        })
        .collect();
    ts.iter().map(|&t| at_time(&at, t, &path)).collect()
}

/// The first frame at or after `t`, kept in `lo..=hi`.
pub(super) fn frame_at(ts: &[f64], t: f64, lo: usize, hi: usize) -> usize {
    np::searchsorted(ts, t).max(lo).min(hi)
}

/// Her root, her body's channels, her hands and the control in the world from the plan, the cross's own plan
/// ([`cross_plan`]), her measures and the targets of `reach` and `land` in her frame on every frame.
pub fn world_plan(ts: &[f64], p: &Plan, cross: &Cross, rig: &Rig, aims: &Aims) -> Played {
    let w = &p.world;
    if w.free {
        // seated, gathered, snipped, set free
        return super::free::free_plan(ts, p, cross, rig, aims);
    }
    let n = ts.len();
    let lag = p.lag;
    let never = f64::INFINITY;
    let (pivot, crown, hull) = (rig.pivot, rig.crown, &rig.hull[..]);
    let (rg, tm) = regimes(ts, p);
    let on = |b: bool| b as u8 as f64;
    let spring = |x: Vec<f64>, s: Spring| follow(ts, &x, s, lag);
    let pondw = spring(each(n, |i| on(rg.pond[i])), REGIME);
    let pondw = each(n, |i| pondw[i].clamp(0.0, 1.0));
    let (hd, bk) = (held(ts, p, Part::Head), held(ts, p, Part::Back));
    let hung = each(n, |i| hd[i].max(bk[i]) * on(rg.pond[i] || rg.carry[i]));
    let knees = SIDES.map(|s| held(ts, p, Part::knee(s)));
    let knees_held = each(n, |i| 0.5 * (knees[0][i] + knees[1][i]));
    // ---- how high her threads hold her over her surface: the control's lift (a thread pulls, it cannot push)
    let th_key: Vec<f64> = eased_keys(ts, &w.lie).into_iter().map(f64::to_radians).collect();
    let lift = each(n, |i| {
        let c = th_key[i].cos();
        hung[i] * (cross.lift[i].max(0.0) + p.hang * (c * c) * (2.0 * knees_held[i]).min(1.0))
    });
    let up = follow(ts, &lift, BODY, lag);
    let aloft = each(n, |i| smoothstep((up[i] - LIFT_OFF) / 0.08) * hung[i]);
    // ---- her attitude: the control's, late; a body held flat sinks at the hips when its knee threads go
    let mut tgt = each(n, |i| th_key[i] * (1.0 - aloft[i] * (1.0 - knees_held[i]) * (1.0 - HANG_SHARE)));
    let mut total = 0.0;
    if let Some(r) = &w.release {
        // falling she comes upright, turning `tumble` on the way
        total = r.tumble.to_radians();
        let end = if tm.land < never { tm.land } else { ts[n - 1] };
        let th0 = np::interp1(tm.rel, ts, &tgt);
        for i in 0..n {
            if ts[i] >= tm.rel && ts[i] < tm.knot {
                let e = smoothstep((ts[i] - tm.rel - 0.15) / (end - tm.rel - 0.5).max(0.3));
                tgt[i] = th0 * (1.0 - e) + total * e;
            }
            if ts[i] >= tm.knot {
                tgt[i] += total; // the turns she made are kept, let go below
            }
        }
    }
    let mut theta = spring(tgt, LIE);
    theta.iter_mut().zip(ts).filter(|(_, t)| **t >= tm.knot).for_each(|(th, _)| *th -= total);
    let sin = each(n, |i| theta[i].sin());
    let square = |x: f64| x * x;
    let upright = each(n, |i| square(theta[i].cos()));
    let supine = each(n, |i| square((-sin[i]).max(0.0)));
    // ---- at her place: she hangs from where her back thread meets her (`hang`), which follows the control late; the
    //      surface stops her (her back lying, her soles standing, her heels as she is pulled up); hung, she swings
    let surf = each(n, |i| float_curve(ts[i], w.float.as_ref()));
    let low = each(n, |i| lowest(theta[i], hull, pivot));
    let hops = landing_hops(ts, &p.landings);
    let l_eff = p.height + (crown.z - pivot.z).max(0.3);
    let t_pend = 2.0 * PI * (l_eff / GRAVITY).sqrt();
    let ctrl = each(n, |i| cross.pos[i].x);
    let swung = follow(ts, &ctrl, (t_pend, PEND_ZETA), lag);
    let mut pend = each(n, |i| DVec2::new(swung[i] * aloft[i], 0.0));
    if let Some(k) = &w.knot {
        // knotted on, she swings to rest; a looping clip swings so from `loop` s earlier too: its start goes on as its end
        let om = 2.0 * PI / t_pend;
        let amp = l_eff * k.swing.to_radians().tan();
        for t0 in [Some(tm.knot), k.loop_s.filter(|l| *l != 0.0).map(|l| tm.knot - l)].into_iter().flatten() {
            for (q, t) in pend.iter_mut().zip(ts).filter(|(_, t)| **t >= t0) {
                let tau = t - t0;
                q.y += amp * (-KNOT_ZETA * om * tau).exp() * (om * tau).cos();
            }
        }
    }
    let q = rig.hang - pivot; // her hang point, from her hips
    let lead = each(n, |i| {
        let over = surf[i] + lowest(th_key[i], hull, pivot) + lift[i];
        DVec3::new(pivot.x + pend[i].x, pivot.y + pend[i].y, over) + DMat3::from_rotation_x(th_key[i]) * q
    });
    let hung_at = follow_points(ts, &lead, BODY, lag);
    let mut h = each(n, |i| hung_at[i] - DMat3::from_rotation_x(theta[i]) * q);
    let mut dip = vec![0.0; n];
    for i in 0..n {
        let gap = h[i].z - (surf[i] + low[i]); // how far her lowest point is over the surface
        if gap < 0.0 {
            h[i].z = surf[i] + low[i] + PRESS * gap * (1.0 - upright[i]);
        }
        h[i].z += hops.rise[i] * upright[i];
        // standing, her knees take a landing; lying, the water
        dip[i] = (0.8 * (-gap).max(0.0) + hops.dip[i]) * upright[i];
    }
    let at_home = w.knot.as_ref().map(|_| (h.clone(), dip.clone()));
    // the swing's tilt (about y from x, about x from y)
    let swing = each(n, |i| {
        let d = pend[i] - DVec2::new(ctrl[i] * aloft[i], 0.0);
        DVec2::new(d.x.atan2(l_eff), d.y.atan2(l_eff))
    });
    // ---- let go: she falls, comes upright and lands on her point
    if let Some(r) = &w.release {
        let i0 = frame_at(ts, tm.rel, 1, n - 1);
        let dt = (ts[i0] - ts[i0 - 1]).max(1e-3);
        let (p0, v0) = (h[i0 - 1], (h[i0] - h[i0 - 1]) / dt);
        let k = r.terminal / GRAVITY;
        let vterm = DVec3::new(0.0, 0.0, -r.terminal);
        let mut fallen = each(n, |i| {
            let tau = (ts[i] - ts[i0 - 1]).max(0.0);
            p0 + vterm * tau + (v0 - vterm) * k * (1.0 - (-tau / k).exp())
        });
        if let Some(g) = &w.land {
            // she stands on the point (it may move: a ball bobs)
            let stands = |i: usize| aims.land[i] + DVec3::Z * pivot.z;
            let spot = at_time(ts, tm.land, &aims.land) + DVec3::Z * pivot.z;
            let ta = (tm.rel + FALL_WAIT).min(tm.land - g.approach - 0.3);
            let give = spring(each(n, |i| pulse(ts[i], tm.land, [0.05, 0.08, 0.45])), GIVE);
            for i in 0..n {
                let q = spot + DVec3::Z * ((tm.land - ts[i]).max(0.0) * g.speed);
                let w = smoothstep((ts[i] - ta) / (tm.land - g.approach - ta).max(0.2));
                fallen[i] = fallen[i] * (1.0 - w) + q * w;
                if rg.landed[i] {
                    h[i] = stands(i);
                    dip[i] = g.give * give[i];
                }
            }
        }
        (0..n).filter(|&i| rg.fall[i]).for_each(|i| h[i] = fallen[i]);
    }
    let rot = each(n, |i| {
        DMat3::from_rotation_y(-swing[i].x) * DMat3::from_rotation_x(theta[i] + swing[i].y)
    });
    let place = |h: &[DVec3]| each(n, |i| h[i] - rot[i] * pivot);
    let mut root = Moving { pos: place(&h), rot: rot.clone() };
    // ---- yanked by her head thread, from where the control lay beside her
    let mut grab = each(n, |i| root.pos[i] + rot[i] * crown);
    if let Some(y) = &w.yank {
        let (lying, _) = control(ts, p, cross, rig, &th_key, &h, &root, &rg, &tm, None);
        let k = np::searchsorted(ts, tm.yank).saturating_sub(1).min(n - 1); // where she stands as the hand takes it
        let cr0 = grab[k];
        let eye = lying.at.pos[k] + lying.at.rot[k] * rig.head_anchor;
        let g0 = eye + y.at * (cr0 - eye);
        let stop = YANK_STOP - YANK_RAMP * (1.0 - (-YANK_STOP / YANK_RAMP).exp());
        // the thread to her, taken up first
        let slack = 1.05 * (y.at * p.height).max((g0 - cr0).length());
        let mut pulled = Vec::with_capacity(n);
        for (g, t) in grab.iter_mut().zip(ts) {
            let tau = (t - tm.yank).max(0.0);
            let ramp = if tau > YANK_STOP {
                stop + 0.35 * (1.0 - (-(tau - YANK_STOP) / 0.35).exp())
            } else {
                tau - YANK_RAMP * (1.0 - (-tau / YANK_RAMP).exp())
            };
            let to = g0 + ramp * DVec3::from(y.v);
            let taken = ((to - cr0).length() - slack).max(0.0);
            pulled.push(cr0 + unit(to - cr0) * taken - (crown - pivot));
            *g = if *t < tm.yank { g0 } else { to };
        }
        let after = follow_points(ts, &pulled, YANKED, lag);
        (0..n).filter(|&i| rg.yanked[i]).for_each(|i| h[i] = after[i]);
    }
    // ---- carried back unseen and knotted on: she hangs over her place again
    let carried = |t: f64| smoothstep((t - tm.carry) / (tm.knot - CARRY - tm.carry).max(0.2));
    if let Some((home, home_dip)) = &at_home {
        for i in 0..n {
            if rg.carry[i] || ts[i] >= tm.knot {
                let w = carried(ts[i]);
                h[i] = h[i] * (1.0 - w) + home[i] * w;
            }
            if ts[i] >= tm.knot {
                dip[i] = home_dip[i];
            }
        }
    }
    root.pos = place(&h);
    let hand = w.yank.is_some().then_some(&grab[..]);
    let (cross_at, leg_at) = control(ts, p, cross, rig, &th_key, &h, &root, &rg, &tm, hand);
    // ---- her body: the standing puppet's channels where she stands at her place; lying, flying, falling they rest
    let stand = each(n, |i| upright[i] * (1.0 - aloft[i]) * on(rg.pond[i]));
    let mut body = body_plan(ts, p, cross, &rig.legs, Some(&stand));
    for x in [
        &mut body.lean,
        &mut body.tilt,
        &mut body.turn,
        &mut body.head_tilt,
        &mut body.head_nod,
        &mut body.head_turn,
        &mut body.guitar,
    ] {
        x.iter_mut().zip(&pondw).for_each(|(x, w)| *x *= w);
    }
    let droop = follow(ts, &hd, BODY, lag);
    let sunk = spring(each(n, |i| h[i].z), GIVE_HEAD);
    for i in 0..n {
        body.head_nod[i] -= HEAD_HELD.to_radians() * droop[i] * (1.0 - upright[i]) * pondw[i];
        // the head after her body: as she comes down on her back it presses only; coming down her head is not nodded on;
        // once her body stops on the pad it gives, chin up a little
        let drop = sunk[i] - h[i].z;
        body.head_nod[i] += (drop / NECK).clamp(-GIVE_MAX, 0.0) * supine[i] * (1.0 - aloft[i]) * pondw[i];
    }
    if w.land.is_some() {
        // landing: the chest goes forward with the knees, back
        let bow = spring(each(n, |i| pulse(ts[i], tm.land, [0.06, 0.1, 0.5])), GIVE);
        (0..n).for_each(|i| body.lean[i] += 9f64.to_radians() * bow[i]);
    }
    if w.yank.is_some() {
        // pulled up by the crown: her chin comes up
        let chin = spring(each(n, |i| pulse(ts[i], tm.yank, [0.06, 0.4, 0.5])), DROP);
        (0..n).for_each(|i| body.head_nod[i] -= 12f64.to_radians() * chin[i]);
    }
    body.rise.fill(0.0);
    for i in 0..n {
        body.dip[i] = dip[i] + body.cut_dip[i];
        body.side[i] *= stand[i];
        body.behind[i] *= stand[i];
    }
    // ---- her legs: the leg bar's knees standing, her own kicks lying, gravity when they are free, kicks swimming
    let kicks = kick_lifts(ts, w.kicks.as_ref());
    let sw = w.swim.as_ref();
    let swim_w = each(n, |i| sw.map_or(0.0, |s| window(ts[i], s.from, s.to, 0.3) * on(rg.pond[i])));
    let phase = each(n, |i| sw.map_or(0.0, |s| 2.0 * PI * (ts[i] - s.from) / s.period));
    // gravity, her frame
    let down = each(n, |i| {
        let (s, c) = (theta[i] + swing[i].y).sin_cos();
        DVec3::new(0.0, -s, -c)
    });
    for side in SIDES {
        let k = side as usize;
        let (leg, hip, ank) = (&rig.legs[k], rig.hips[k], rig.ankles[k]);
        let length = 0.97 * (ank - hip).length();
        let hangs = follow_points(ts, &each(n, |i| hip + length * down[i] - ank), FEET, lag);
        for i in 0..n {
            let mut f = body.feet[k][i] * (upright[i] * pondw[i]);
            // lying: the foot slides up
            f.z += slide(body.knee[k][i] * pondw[i] + kicks[k][i], leg.thigh, leg.shin) * supine[i];
            if let Some(s) = sw {
                // swimming: the legs flutter, in turn
                f.y += s.kick * (2.0 * phase[i] + if side == s.first { 0.0 } else { PI }).sin() * swim_w[i];
            }
            let free = (aloft[i] * (1.0 - knees[k][i]) * on(rg.pond[i])).max(on(rg.yanked[i]));
            body.feet[k][i] = f * (1.0 - free) + hangs[i] * free;
            body.point[k][i] = (body.point[k][i] * upright[i] * (1.0 - free)
                + 0.45 * supine[i] * (1.0 - free)
                + 0.6 * free
                + 0.25 * swim_w[i])
                * (1.0 - on(rg.fall[i]));
        }
    }
    let hands = (w.arms != Arms::Guitar).then(|| {
        let m = Moment {
            ts, p, rig, aims, theta: &theta, down: &down, root: &root, rg: &rg, tm: &tm, swim_w: &swim_w, phase: &phase,
        };
        SIDES.map(|s| m.hand(s))
    });
    // the surface she rests on (a collider the sim lays her hair and ears on), under her while she is at her place
    let height = |i: usize| h[i].z - low[i] - surf[i];
    let resting = each(n, |i| rg.pond[i] && height(i) < 0.6);
    let rest = each(n, |i| {
        if resting[i] { DVec3::new(pivot.x, pivot.y, surf[i]) } else { DVec3::new(0.0, 0.0, -60.0) }
    });
    let least = theta.iter().copied().fold(f64::INFINITY, f64::min);
    let most = (0..n).filter(|&i| rg.pond[i]).map(height).reduce(f64::max);
    let world = WorldReport {
        lie_deg: [least, largest(&theta)].map(|a| np::py_round(a.to_degrees(), 1)),
        aloft_s: if n > 1 { np::py_round(np::sum(&aloft) * (ts[1] - ts[0]), 2) } else { 0.0 },
        height_mm: most.map_or(0.0, |h| np::py_round(h * 1000.0, 1)),
        times: Some(tm.rounded()),
    };
    Played {
        root,
        body,
        hands,
        cross: cross_at,
        leg: leg_at,
        grab,
        rest,
        resting,
        theta,
        aloft,
        hips: h,
        regimes: rg,
        times: Some(tm),
        world,
        free: None,
    }
}

/// What a hand is made from.
struct Moment<'a> {
    ts: &'a [f64],
    p: &'a Plan,
    rig: &'a Rig,
    aims: &'a Aims,
    theta: &'a [f64],
    down: &'a [DVec3],
    root: &'a Moving,
    rg: &'a Regimes,
    tm: &'a Times,
    swim_w: &'a [f64],
    phase: &'a [f64],
}

/// Where the things that hold a hand want it, by how much each does.
#[derive(Clone, Copy, Default)]
struct Wanted {
    weight: f64,
    at: DVec3,
    pole: DVec3,
    turned: f64,
}

impl Wanted {
    fn add(&mut self, weight: f64, at: DVec3, pole: DVec3, turned: f64) {
        self.weight += weight;
        self.at += weight * at;
        self.pole += weight * pole;
        self.turned += weight * turned;
    }
}

/// `x` in her body's frame.
pub(super) fn to_body(root: &Moving, i: usize, x: DVec3) -> DVec3 {
    root.rot[i].transpose() * (x - root.pos[i])
}

/// A point of her body in her level frame.
pub(super) fn to_level(root: &Moving, i: usize, q: DVec3) -> DVec3 {
    root.pos[i] + root.rot[i] * q
}

impl Moment<'_> {
    /// Where her threads, the surface and gravity put a hand, late; the hand going on along its forearm, turned from the
    /// arm's own neutral as each pose asks, so neither the forearm nor the upper arm turns past a human one.
    fn hand(&self, side: Side) -> Hand {
        let Moment { ts, p, rig, rg, tm, .. } = *self;
        let (n, w, lag) = (ts.len(), &p.world, p.lag);
        let on = |b: bool| b as u8 as f64;
        let sg = side.sign();
        let of = |x: f64, y: f64, z: f64| DVec3::new(sg * x, y, z);
        let s = rig.shoulders[side as usize];
        let Arm { upper: a, fore: b } = rig.arms[side as usize];
        let reach = a + b;
        let held = held(ts, p, Part::wrist(side));
        let (lie_at, lie_pole, lie_turn) = lie_hands(w.arms);
        let flat = FLAT.to_radians().sin();
        let hang = s + reach * 0.93 * unit(of(0.10, -0.20, -1.0));
        let pole0 = s + of(0.45, 0.25, -0.30);
        // the hand bar carries her hands after a target
        let reaches: Vec<(Vec<DVec3>, Vec<f64>)> = w
            .reach
            .iter()
            .zip(&self.aims.reach)
            .filter_map(|(r, aim)| {
                let seen = match aim.as_ref()? {
                    ReachAim::At(at) => at.clone(),
                    // flown on her: it hangs where her body takes it
                    ReachAim::OnHer { on, rel } => each(n, |i| to_level(self.root, i, on[i]) + rel[i]),
                };
                let to = follow_points(ts, &seen, (0.5, 0.5), lag);
                let hold = |i: usize| held[i] * on(rg.pond[i] || rg.carry[i]);
                let mut much = each(n, |i| window(ts[i], r.from, r.to, r.ease) * hold(i));
                if side == Side::R {
                    much = delayed(ts, &much, 0.12); // the other hand a little behind
                }
                Some((to, much))
            })
            .collect();
        let (mut rel, mut poles, mut turned) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let t = ts[i];
            let sin = self.theta[i].sin();
            let prone = sin.max(0.0) * sin.max(0.0);
            // her hands hang as she is tipped onto her back and take the lying pose once she is flat
            let supine = smoothstep(((-sin).max(0.0) - flat) / (1.0 - flat));
            let upright = (1.0 - prone - supine).max(0.0);
            let hold = held[i] * on(rg.pond[i] || rg.carry[i]);
            let stay = hold * (1.0 - self.swim_w[i]);
            let mut want = Wanted::default();
            // standing or hung upright: her arms hang
            want.add(stay * upright, hang, pole0, 0.0);
            // lying on her back
            want.add(stay * supine, s + of(lie_at.x, lie_at.y, lie_at.z), s + of(lie_pole.x, lie_pole.y, lie_pole.z), lie_turn);
            // held flat face down: the threads take them ahead
            want.add(stay * prone, s + reach * 0.9 * unit(of(0.15, -0.35, 0.9)), s + of(0.45, -0.1, -0.2), -30.0);
            if let Some(sw) = &w.swim {
                // a dog paddle: forward high, down, back, up
                let (sn, cs) = (self.phase[i] + if side == sw.first { 0.0 } else { PI }).sin_cos();
                let at = s + of(0.12, -0.28 - sw.stroke / 3.0 * sn, 0.22 + sw.stroke / 2.0 * cs);
                want.add(self.swim_w[i] * hold, at, s + of(0.45, -0.05, -0.25), -60.0);
            }
            for (to, much) in &reaches {
                let d = to_body(self.root, i, to[i]) - s;
                let dist = d.length();
                let u = d / dist.max(1e-6);
                let across = unit(u.cross(DVec3::Z));
                let at = s + u * (dist - 0.05).clamp(0.15, 0.9 * reach) - across * sg * 0.06;
                want.add(much[i] * 1.5, at, s + of(0.45, 0.15, -0.35), -20.0);
            }
            // cut free: it hangs and swings
            let loose = (1.0 - hold) * on(rg.pond[i] || rg.yanked[i] || rg.carry[i]);
            want.add(loose, s + reach * 0.95 * unit(self.down[i] + of(0.12, -0.12, 0.0)), pole0, 0.0);
            if tm.rel < f64::INFINITY {
                // falling: treading the air, out at her sides
                let (sn, cs) = (2.0 * PI * (t - tm.rel) / TREAD[0] + if side == Side::L { 0.0 } else { 1.7 }).sin_cos();
                let at = s + of(0.30 + TREAD[1] * cs, -0.12, 0.02 + TREAD[1] * sn);
                want.add(on(rg.fall[i]), at, s + of(0.4, 0.2, -0.35), -40.0);
            }
            if tm.land < f64::INFINITY {
                // landing: arms out for her balance, then down
                let g = window(t, tm.land - 0.05, tm.land + 1.4, 0.5);
                let tau = t - tm.land;
                let wob = 0.05 * (2.0 * PI * 2.2 * tau).sin() * (-tau.max(0.0) / 0.6).exp();
                want.add(g * on(rg.landed[i]), s + of(0.40, -0.10, 0.02 + sg * wob), s + of(0.3, 0.3, -0.3), -45.0);
                want.add((1.0 - g) * on(rg.landed[i]), hang, pole0, 0.0);
            }
            // nothing asks: her arms hang
            want.add((1.0 - want.weight).max(0.0), hang, pole0, 0.0);
            let whole = want.weight.max(1e-9);
            // late and loose, about the shoulder: the hand swings on its arm, never through her
            rel.push(want.at / whole - s);
            poles.push(want.pole / whole);
            turned.push(want.turned / whole);
        }
        let way = follow_points(ts, &each(n, |i| unit(rel[i])), HANDS, lag);
        let far = each(n, |i| rel[i].length().clamp(0.12, 0.97 * reach));
        let far = follow(ts, &far, HANDS, lag);
        let turned = follow(ts, &turned, HANDS, lag);
        let hands = Hands::new(&rig.rest);
        let mut out = Hand::default();
        for i in 0..n {
            let wrist = clear_torso(s + unit(way[i]) * far[i].clamp(0.12, 0.97 * reach), rig, sg);
            let elbow = two_bone(s, wrist, poles[i], a, b);
            let (dir, palm) = hands.frame(side, s, elbow, wrist, turned[i]);
            out.wrist.push(to_level(self.root, i, wrist));
            out.dir.push(self.root.rot[i] * dir);
            out.palm.push(self.root.rot[i] * palm);
            out.pole.push(to_level(self.root, i, poles[i]));
            out.body.push(wrist);
            out.elbow.push(elbow);
        }
        out
    }
}

/// A wrist in her frame pushed out sideways from her torso (a box from her hips to her shoulders, as wide as her shoulders
/// less a hand, as deep as her chest).
pub(super) fn clear_torso(mut wrist: DVec3, rig: &Rig, sg: f64) -> DVec3 {
    let s = rig.shoulders[0];
    let half = s.x.abs() * 0.85;
    let between = wrist.z > rig.pivot.z - 0.05 && wrist.z < s.z;
    if between && (wrist.y - s.y).abs() < 0.12 && sg * wrist.x < half {
        wrist.x = sg * half;
    }
    wrist
}

/// The cross (its origin) and the leg bar in her frame: held over her as she stands (the standing puppet's layout), over her
/// head's end and her legs as she lies (`over` m on past her head, so the bars do not hang over her face seen from above),
/// let go after her on her head thread, landing beside her, dangling from a yank (`grab` the hand), back in hand when she is
/// knotted on.
#[allow(clippy::too_many_arguments)]
fn control(
    ts: &[f64],
    p: &Plan,
    cross: &Cross,
    rig: &Rig,
    th_key: &[f64],
    h: &[DVec3],
    root: &Moving,
    rg: &Regimes,
    tm: &Times,
    grab: Option<&[DVec3]>,
) -> (Bar, Bar) {
    let (n, w) = (ts.len(), &p.world);
    let (pivot, crown, a_head) = (rig.pivot, rig.crown, rig.head_anchor);
    let over = p.over.eased(ts);
    let mut c = Bar { shown: cross.shown.clone(), ..Default::default() };
    let mut l = Bar { shown: cross.shown.clone(), ..Default::default() };
    for i in 0..n {
        let sk = th_key[i].sin();
        // where her crown would be at the control's attitude
        let lead = DVec3::new(pivot.x, pivot.y, lowest(th_key[i], &rig.hull, pivot));
        let mut home = lead + DMat3::from_rotation_x(th_key[i]) * (crown - pivot) + DVec3::Z * p.height - a_head;
        home.y -= over[i] * sk; // on past her head's end as she lies
        let mut lh = rig.leg_home;
        lh.y += (LEG_PRONE - lh.y) * sk.max(0.0); // over her legs lying face down
        let sup = (-sk).max(0.0);
        // on her back: on past her heels (her crown's height standing is her length)
        lh.y = lh.y * (1.0 - sup) - (crown.z + LEG_SUPINE + over[i]) * sup;
        c.at.pos.push(home + cross.pos[i]);
        c.at.rot.push(
            DMat3::from_rotation_z(cross.turn[i])
                * DMat3::from_rotation_y(cross.tilt[i])
                * DMat3::from_rotation_x(cross.rock[i]),
        );
        l.at.pos.push(home + lh + cross.leg_pos[i]);
        l.at.rot.push(DMat3::from_rotation_z(0.5 * cross.turn[i]) * DMat3::from_rotation_y(-cross.leg_roll[i]));
    }
    let hand = w.knot.as_ref().map(|_| (c.at.clone(), l.at.clone()));
    if let Some(r) = &w.release {
        let i0 = frame_at(ts, tm.rel, 1, n - 1);
        let from = i0 - 1;
        let dt = (ts[i0] - ts[from]).max(1e-3);
        // her crown, where the head thread is tied
        let top = each(n - from, |j| to_level(root, from + j, crown));
        let start = c.at.pos[from] + a_head;
        let length = (start - top[0]).length();
        let v0 = (c.at.pos[i0] - c.at.pos[from]) / dt;
        let tl = &ts[from..];
        let mut fallen = tethered(tl, &top, start, v0, length, 0.6 * r.terminal);
        fallen.iter_mut().for_each(|p| *p -= a_head);
        let turn0 = c.at.rot[from];
        let spun = |t: f64, axis: DVec3, a: f64, m: DMat3| rot_axis(axis, a * t) * m;
        let mut rot: Vec<DMat3> = tl
            .iter()
            .map(|t| spun((t - tm.rel).max(0.0), DVec3::new(0.35, 1.0, 0.25), r.spin.to_radians(), turn0))
            .collect();
        if let Some(g) = &w.land {
            // she has landed: its turns slip off the stirrer and it clatters down on the ground beside her, `clatter` s on
            let clatter = g.clatter;
            let k = frame_at(tl, tm.land, 1, tl.len() - 1);
            let (pl, vl) = (fallen[k], (fallen[k] - fallen[k - 1]) / (tl[k] - tl[k - 1]).max(1e-3));
            let at = at_time(ts, tm.land, h) - DVec3::Z * pivot.z;
            let far = CLATTER_SPOT.length();
            let d = far.min(0.8 * g.radius);
            let down = g.radius - (g.radius * g.radius - d * d).sqrt();
            // its thickness on the ground
            let spot = at + (CLATTER_SPOT / far * d).extend(0.008 - down);
            // the arc that lands it there on time
            let acc = 2.0 * (spot - pl - vl * clatter) / (clatter * clatter);
            for (f, t) in fallen[k..].iter_mut().zip(&tl[k..]) {
                let s = t - tl[k];
                if s <= clatter {
                    *f = pl + vl * s + 0.5 * acc * s * s;
                    continue;
                }
                // two bounces, then it lies there
                let b = s - clatter;
                let hop = |b: f64, high: f64, long: f64| high * 4.0 * (b / long) * (1.0 - b / long);
                let up = if b < 0.18 {
                    hop(b, 0.05, 0.18)
                } else if b < 0.28 {
                    hop(b - 0.18, 0.02, 0.1)
                } else {
                    0.0
                };
                *f = spot + DVec3::Z * up;
            }
            let kk = np::searchsorted(tl, tl[k] + clatter);
            if kk < rot.len() {
                // flat on the ground, a wobble as it bounces
                let (a, flat) = (rot[kk], flatten(rot[kk], spot - (at - DVec3::Z * g.radius)));
                for (m, t) in rot[kk..].iter_mut().zip(&tl[kk..]) {
                    *m = slerp_m(a, flat, smoothstep((t - tl[kk]) / 0.12));
                }
            }
        }
        // the leg bar, on no thread, drops out of the picture
        let (l0, lr0) = (l.at.pos[from], l.at.rot[from]);
        let lv = (l.at.pos[i0] - l0) / dt;
        for i in from..n {
            if ts[i] >= tm.knot || rg.carry[i] {
                continue;
            }
            c.at.pos[i] = fallen[i - from];
            c.at.rot[i] = rot[i - from];
            let lt = ts[i] - ts[from];
            l.at.pos[i] = l0 + lt * lv - DVec3::Z * (0.5 * lt * lt * GRAVITY);
            l.at.rot[i] = spun(lt, DVec3::new(1.0, 0.3, 0.2), 4.0, lr0);
            l.shown[i] &= ts[i] < tm.rel + 1.2;
        }
    }
    if let (Some(grab), Some(y)) = (grab, &w.yank) {
        // the control dangles under the hand that pulls
        let k = np::searchsorted(ts, tm.yank).saturating_sub(1).min(n - 1);
        let drop = ((1.0 - y.at) * p.height).max((c.at.pos[k] + a_head - grab[(k + 1).min(n - 1)]).length());
        let hang = follow_points(ts, &each(n, |i| grab[i] - a_head - DVec3::Z * drop), (0.45, 0.3), p.lag);
        for i in (0..n).filter(|&i| rg.yanked[i] && !rg.carry[i]) {
            // it leaves the ground as its thread comes taut under the hand
            let w = smoothstep((hang[i].z - c.at.pos[i].z) / 0.15);
            c.at.pos[i] = c.at.pos[i] * (1.0 - w) + hang[i] * w;
        }
    }
    if let Some((held_c, held_l)) = hand {
        // back in hand: carried there unseen
        let from = c.at.pos[frame_at(ts, tm.carry, 0, n - 1)];
        for i in 0..n {
            if rg.carry[i] {
                let w = smoothstep((ts[i] - tm.carry) / (tm.knot - CARRY - tm.carry).max(0.2));
                c.at.pos[i] = from * (1.0 - w) + held_c.pos[i] * w;
                c.at.rot[i] = held_c.rot[i];
                l.at.pos[i] = held_l.pos[i];
                l.at.rot[i] = held_l.rot[i];
            }
            l.shown[i] |= rg.carry[i] || ts[i] >= tm.knot;
        }
    }
    (c, l)
}

/// The rotation nearest `m` whose bars lie flat on a ground of normal `up` (its z along it).
pub(super) fn flatten(m: DMat3, up: DVec3) -> DMat3 {
    let z = unit(up);
    let x = m.x_axis - m.x_axis.dot(z) * z;
    let x = if x.length() < 1e-6 { DVec3::Y.cross(z) } else { x };
    let x = x / x.length();
    DMat3::from_cols(x, z.cross(x), z)
}

/// The rotation a share `t` of the way from `a` to `b`.
fn slerp_m(a: DMat3, b: DMat3, t: f64) -> DMat3 {
    let d = b * a.transpose();
    let trace = d.x_axis.x + d.y_axis.y + d.z_axis.z;
    let ang = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    if ang < 1e-6 {
        return if t >= 1.0 { b } else { a };
    }
    let ax = DVec3::new(d.y_axis.z - d.z_axis.y, d.z_axis.x - d.x_axis.z, d.x_axis.y - d.y_axis.x);
    if ax.length() < 1e-9 {
        return if t >= 0.5 { b } else { a };
    }
    rot_axis(ax, ang * t) * a
}

