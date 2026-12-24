//! Walking and hopping, and the arms that swing with it. In the character's frame: x its left, y behind, so forward is -y.

use super::side;
use crate::nums::{Table, float, floats, full, have, smooth, turned, unknown_keys};
use crate::pose_math::armreach::Reach;
use anyhow::{Result, bail};
use glam::{DQuat, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use rayon::prelude::*;
use serde_json::Value;
use std::f64::consts::PI;

pub const WALK_KEYS: [&str; 14] = [
    "steps", "hops", "stride", "first", "lift", "dip", "slide", "roll", "hop", "arms", "cross", "sway", "twist", "list",
];
const HOP_KEYS: [&str; 4] = ["from", "to", "move", "height"];
const GRAVITY: f64 = 9.81;
/// s: the swing of a step from a stand (the first, or one after a pause).
const FIRST_SWING: f64 = 0.35;
/// s: a step longer than this after the last (or a landing) is from a stand.
const WALK_PAUSE: f64 = 1.2;
/// s: the arms' swing dies away over this once the feet have stopped.
const ARMS_SETTLE: f64 = 0.25;
/// The chest turns against the pelvis's twist by this share of it, and tilts against its list by that share (the shoulders
/// level the hips out).
const WALK_CHEST: (f64, f64) = (0.6, 0.5);

struct Hop {
    from: f64,
    to: f64,
    go: Option<DVec2>,
    height: Option<f64>,
}

fn hops_of(spec: &Table) -> Result<Vec<Hop>> {
    let mut out = Vec::new();
    let none = Table::new();
    for (i, h) in full(spec, "hops").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let h = h.as_object().unwrap_or(&none);
        if !h.contains_key("from") || !h.contains_key("to") || !unknown_keys(h, &HOP_KEYS).is_empty() {
            bail!("hops[{i}]: expected {{{}}} with from and to", HOP_KEYS.join(", "));
        }
        let (from, to) = (float(&h["from"])?, float(&h["to"])?);
        let go = match have(h, "move") {
            None => Some(None),
            Some(v) => match floats(v).unwrap_or_default()[..] {
                [x, y] => Some(Some(DVec2::new(x, y))),
                _ => None,
            },
        };
        let Some(go) = go.filter(|_| to > from) else {
            bail!("hops[{i}]: from before to, move [x, y] metres (its left, behind)");
        };
        out.push(Hop { from, to, go, height: have(h, "height").map(float).transpose()? });
    }
    out.sort_by(|a, b| a.from.total_cmp(&b.from));
    Ok(out)
}

/// What a walk does with a body at a moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Walking {
    /// The root's travel and its height off the ground (m).
    pub shift: DVec2,
    pub height: f64,
    /// m: the hips let down as a foot comes down, and their offset toward the left.
    pub dip: f64,
    pub sway: f64,
    /// 0..1: how much the arms are the walk's (0 without `arms`).
    pub swinging: f64,
    /// rad: the pelvis's turn toward the left and its roll about the axis behind her.
    pub twist: f64,
    pub list: f64,
    /// rad: the chest's own turn and tilt toward the left.
    pub chest_turn: f64,
    pub chest_tilt: f64,
}

/// One side of a walk at a moment: the foot's floor position relative to the root, its lift, and the hand's way forward of its
/// place (m; [`swing_arm`] turns it into the arm's swing).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub foot: DVec2,
    pub lift: f64,
    pub swing: f64,
}

#[derive(Clone, Debug)]
pub struct WalkPlan {
    pub body: Vec<Walking>,
    pub sides: [Option<Vec<Step>>; 2],
    /// The hops' flights.
    pub air: Vec<(f64, f64)>,
    pub steps: usize,
    pub hops: usize,
}

/// A foot's way from one place to the next; `arc`: a step's lift.
#[derive(Clone, Copy)]
struct Swing {
    t0: f64,
    t1: f64,
    from: DVec2,
    to: DVec2,
    arc: bool,
}

/// Walking, a step on each of `steps` (when each foot comes down, alternating from `first`), and hopping, both feet off the
/// ground over each of `hops` [{from, to, move, height}].
///
/// A step sets its foot down `stride` m ahead of the other foot, on its own side of the body (where `feet`, the ankles' floor
/// positions at rest relative to the root, put it) or, with `cross`, that share of the way in to the body's centre line (1: a
/// catwalk; up to 1.5: across it); the foot rolls off the ground `roll` of the step's time after the other foot came down,
/// swings through `lift` m high and comes down on the step; the body moves straight, at a steady pace, so that it is midway
/// between the feet each time one comes down, and the hips dip `dip` m as it does. A step long after the one before starts
/// from a stand, as the first does: the body waits where it stood, so a pose between two walks holds still. `sway` (m)
/// carries the hips over the foot that is down. A hop lifts the body off its feet on a parabola `height` m high (default:
/// what the flight's time gives under gravity; `hop` sets one height for every hop) and carries it `move` [x, y] (default: a
/// stride forward); the feet land a quarter stride either side of the body, the one that was ahead ahead. `slide` (0..1) puts
/// the walk on a treadmill: the body goes 1 - slide of the way, the feet down slide back under it (1: a running man).
///
/// `arms` (m) swings each hand forward of its place and back behind it while the feet move: furthest forward as the other
/// side's foot comes down, furthest back as its own does, at its place when a hop lands; it dies away once the feet stop.
/// The body walks too: the pelvis turns `twist` degrees about the upright so that the hip of the foot coming down is
/// forward, and lists `list` degrees so that the hip of the leg off the ground hangs lower; the chest turns and tilts
/// against it, so the shoulders go with the arms and the head stays level.
pub fn walk_plan(ts: &[f64], spec: &Table, feet: &[Option<DVec2>; 2]) -> Result<WalkPlan> {
    let bad = unknown_keys(spec, &WALK_KEYS);
    if !bad.is_empty() {
        bail!("unknown key(s) {} (known: {})", bad.repr(), WALK_KEYS.join(", "));
    }
    let num = |k: &str, d: f64| crate::nums::float_or(spec, k, d);
    let first = spec.get("first").map_or(Ok(0), |v| side(v, "walk first"))?;
    let (stride, lift, dip) = (num("stride", 0.55)?, num("lift", 0.07)?, num("dip", 0.015)?);
    let (slide, roll) = (num("slide", 0.0)?, num("roll", 0.15)?);
    let (cross, sway, arms) = (num("cross", 0.0)?, num("sway", 0.0)?, num("arms", 0.0)?);
    if stride < 0.0
        || lift < 0.0
        || dip < 0.0
        || !(0.0..=1.0).contains(&slide)
        || !(0.0..1.0).contains(&roll)
    {
        bail!("stride, lift and dip not negative, slide within 0..1, roll within 0..1");
    }
    if !(0.0..=1.5).contains(&cross) || sway < 0.0 {
        bail!("cross within 0..1.5 (1: the feet on the centre line), sway not negative");
    }
    let (twist, list) = (num("twist", 5.0)?.to_radians(), num("list", 2.5)?.to_radians());
    let all_high = num("hop", 0.0)?;
    let mut steps = full(spec, "steps").map_or(Ok(Vec::new()), floats)?;
    steps.sort_by(f64::total_cmp);
    if steps.windows(2).any(|s| s[1] - s[0] < 1e-6) {
        bail!("two steps at one time: each step is one foot coming down");
    }
    let hops = hops_of(spec)?;
    for h in &hops {
        if steps.iter().any(|t| h.from < *t && *t < h.to) {
            bail!("a step inside the hop {}..{} s: the feet are off the ground then", g(h.from), g(h.to));
        }
    }
    if let Some(h) = hops.windows(2).find(|h| h[1].from < h[0].to) {
        bail!("the hop at {} s starts before the hop before it lands ({} s)", g(h[1].from), g(h[0].to));
    }
    let sides: Vec<usize> = (0..2).filter(|&s| feet[s].is_some()).collect();
    let Some(&only) = sides.first() else { bail!("a walk needs a leg IK") };
    let rest = feet.map(|f| f.unwrap_or(DVec2::ZERO));
    let across = rest.map(|f| DVec2::new(f.x, 0.0));
    let mut at = rest;
    let mut body = DVec2::ZERO;
    let mut path: Vec<(f64, DVec2)> = Vec::new();
    let mut swings: [Vec<Swing>; 2] = Default::default();
    let mut stance: Vec<(f64, f64, usize)> = Vec::new(); // a foot carries the body while the other swings
    let mut events: Vec<(f64, Option<&Hop>)> = steps.iter().map(|t| (*t, None)).collect();
    events.extend(hops.iter().map(|h| (h.from, Some(h))));
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let fwd = |p: DVec2| -p.y;
    let (mut foot, mut last): (usize, Option<f64>) = (first, None);
    for (t, hop) in events {
        match hop {
            None => {
                if feet[foot].is_none() {
                    foot = only; // one leg only: it steps every time
                }
                let other = sides.iter().copied().find(|s| *s != foot).unwrap_or(foot);
                let since = last.filter(|last| t - last <= WALK_PAUSE); // None: from a stand
                let t0 = since.map_or(t - FIRST_SWING, |last| last + roll * (t - last));
                if since.is_none() {
                    path.push((t0, body)); // the body waits where it stood until the foot lifts
                }
                let ahead = sides.iter().map(|s| fwd(at[*s])).fold(f64::NEG_INFINITY, f64::max);
                // a stride past the foot ahead
                let to = DVec2::new(body.x, 0.0) + across[foot] * (1.0 - cross) + DVec2::new(0.0, -(ahead + stride));
                stance.push((since.unwrap_or(t0), t, other));
                swings[foot].push(Swing { t0, t1: t, from: at[foot], to, arc: true });
                at[foot] = to;
                body = DVec2::new(body.x, 0.5 * (at[foot].y + at[other].y)); // midway between the feet
                path.push((t, body));
                (last, foot) = (Some(t), other);
            }
            Some(h) => {
                path.push((h.from, body));
                body += h.go.unwrap_or(DVec2::new(0.0, -stride));
                let front = sides.iter().copied().fold(only, |f, s| if fwd(at[s]) > fwd(at[f]) { s } else { f });
                for &s in &sides {
                    let sign = if s == front || sides.len() == 1 { 1.0 } else { -1.0 };
                    let to = body + across[s] + DVec2::new(0.0, -0.25 * stride * sign);
                    swings[s].push(Swing { t0: h.from, t1: h.to, from: at[s], to, arc: false });
                    at[s] = to;
                }
                path.push((h.to, body));
                last = Some(h.to);
                foot = sides.iter().copied().find(|s| *s != front).unwrap_or(front); // the foot behind steps next
            }
        }
    }
    if twist < 0.0 || list < 0.0 {
        bail!("twist and list not negative (degrees)");
    }
    // the walks: swings less than two settles apart run on
    let mut spans: Vec<(f64, f64)> = swings.iter().flatten().map(|s| (s.t0, s.t1)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut runs: Vec<(f64, f64)> = Vec::new();
    for (t0, t1) in spans {
        match runs.last_mut() {
            Some(r) if t0 <= r.1 + 2.0 * ARMS_SETTLE => r.1 = r.1.max(t1),
            _ => runs.push((t0, t1)),
        }
    }
    // each hand is furthest forward as the other side's foot comes down, furthest back as its own does
    let mut lands: Vec<(f64, f64, Option<usize>)> = Vec::new();
    for (s, all) in swings.iter().enumerate() {
        lands.extend(all.iter().map(|w| (w.t1, w.t0, w.arc.then_some(s))));
    }
    lands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    lands.dedup();
    let hands: [Vec<(f64, f64)>; 2] = std::array::from_fn(|s| {
        let (mut out, mut last): (Vec<(f64, f64)>, Option<f64>) = (Vec::new(), None);
        for &(t1, t0, who) in &lands {
            match who.filter(|_| sides.len() > 1) {
                None => out.push((t1, 0.0)), // a hop's landing: the hands at their places
                Some(who) => {
                    if last.is_none_or(|last| t1 - last > WALK_PAUSE) {
                        out.push((t0, 0.0)); // a step from a stand: from its place
                    }
                    out.push((t1, if who != s { 1.0 } else { -1.0 }));
                }
            }
            last = Some(t1);
        }
        out
    });
    let wave = |s: usize, t: f64| {
        let pts = &hands[s];
        // (the last pair the time is in, its ends included)
        let k = pts.partition_point(|p| p.0 <= t);
        match (k.checked_sub(1).map(|k| pts[k]), pts.get(k)) {
            (Some(a), Some(b)) => a.1 + (b.1 - a.1) * smooth((t - a.0) / (b.0 - a.0).max(1e-9)),
            (Some(a), None) => a.1,
            (None, _) => 0.0,
        }
    };
    let lean = |s: usize| if across[s].x < 0.0 { -1.0 } else { 1.0 };
    let steps_at = |s: usize, t: f64, root: DVec2, moving: f64| {
        let k = swings[s].partition_point(|w| w.t0 <= t);
        let mut out = Step::default();
        let mut p = rest[s];
        if let Some(w) = k.checked_sub(1).map(|k| swings[s][k]) {
            p = w.from + (w.to - w.from) * smooth((t - w.t0) / (w.t1 - w.t0).max(1e-6));
        }
        for w in swings[s][..k].iter().rev().take(2).filter(|w| w.arc) {
            let u = (t - w.t0) / (w.t1 - w.t0).max(1e-6);
            if u > 0.0 && u < 1.0 {
                out.lift = out.lift.max(lift * (PI * u).sin());
            }
        }
        out.foot = p - root; // relative to the body, whatever the treadmill does
        out.swing = if arms > 0.0 { arms * moving * wave(s, t) } else { 0.0 };
        out
    };
    let left = feet[0].is_some();
    let (px, py): (Vec<f64>, Vec<f64>) = path.iter().map(|p| (p.1.x, p.1.y)).unzip();
    let pt: Vec<f64> = path.iter().map(|p| p.0).collect();
    let rows: Vec<(Walking, [Step; 2])> = ts
        .par_iter()
        .with_min_len(512)
        .map(|&t| {
            let mut b = Walking::default();
            let root =
                if pt.is_empty() { DVec2::ZERO } else { DVec2::new(np::interp1(t, &pt, &px), np::interp1(t, &pt, &py)) };
            b.shift = (1.0 - slide) * root;
            for h in hops.iter().filter(|h| h.from <= t && t <= h.to) {
                let long = h.to - h.from;
                let high = h.height.unwrap_or(if all_high != 0.0 { all_high } else { GRAVITY * long * long / 8.0 });
                let u = (t - h.from) / long;
                b.height = b.height.max(4.0 * high * u * (1.0 - u));
            }
            let near = steps.partition_point(|s| *s < t - 1.0)..steps.partition_point(|s| *s <= t + 1.0);
            for s in &steps[near] {
                b.dip = b.dip.max(dip * (-((t - s) / 0.08).powi(2)).exp());
            }
            let moving = runs.iter().fold(0.0f64, |m, (t0, t1)| {
                m.max(smooth((t - t0) / ARMS_SETTLE) * (1.0 - smooth((t - t1) / ARMS_SETTLE)))
            });
            let mut weight = 0.0; // 1 with all her weight on the left foot, -1 on the right
            let k = stance.partition_point(|s| s.0 < t);
            for (t0, t1, s) in stance[..k].iter().rev().take(2) {
                let u = (t - t0) / (t1 - t0).max(1e-6);
                if u > 0.0 && u < 1.0 {
                    weight = lean(*s) * (PI * u).sin();
                    break;
                }
            }
            b.sway = sway * weight; // over the foot that is down, out and back
            let weight = weight * moving;
            // 1 as the right foot comes down in front, -1 as the left does
            let gait = if left { moving * wave(0, t) } else { 0.0 };
            (b.twist, b.list) = (twist * gait, -list * weight);
            (b.chest_turn, b.chest_tilt) = (-WALK_CHEST.0 * twist * gait, WALK_CHEST.1 * list * weight);
            b.swinging = if arms > 0.0 { moving } else { 0.0 };
            (b, std::array::from_fn(|s| if feet[s].is_some() { steps_at(s, t, root, moving) } else { Step::default() }))
        })
        .collect();
    Ok(WalkPlan {
        body: rows.iter().map(|r| r.0).collect(),
        sides: std::array::from_fn(|s| feet[s].map(|_| rows.iter().map(|r| r.1[s]).collect())),
        air: hops.iter().map(|h| (h.from, h.to)).collect(),
        steps: steps.len(),
        hops: hops.len(),
    })
}

/// The elbow folds by this share of the arm's swing as the hand comes forward, and opens by that share of it as it goes back
/// ...
const SWING_FLEX: (f64, f64) = (0.9, 0.4);
/// ... but never straighter than this, degrees (or than the arm hangs) ...
const SWING_BEND: f64 = 8.0;
/// ... the fold this many seconds behind the swing (the forearm trails the upper arm), its two shares meeting over this many
/// degrees of swing about the hang (no kink as it passes).
const SWING_LOOSE: (f64, f64) = (0.06, 5.0);
/// A walking arm's elbow points behind her: the way to its pole from the shoulder (out, behind, below), so its fold lifts the
/// forearm forward instead of across her body ...
const SWING_ELBOW: (f64, f64, f64) = (0.4, 1.0, 0.6);
/// ... and it hangs this share of its length ahead of its place: the upper arm about upright, the forearm forward of it.
const SWING_AHEAD: f64 = 0.08;
/// The hand comes in toward the body's middle by this share of its way forward, and goes out by that share of its way back.
const SWING_IN: (f64, f64) = (0.15, 0.08);
/// s: the hand turns this long after the forearm (a loose wrist trails behind it).
const SWING_LAG: f64 = 0.05;
/// An arm swings fully when its wrist is this far under its shoulder, a share of the way between them, and not at all above
/// the first.
const SWING_HANGS: (f64, f64) = (0.5, 0.9);

/// An arm a walk swings: its joint, the lengths of its two parts, the character's unit axes in the frame of the points, and
/// whether it is the right one.
#[derive(Clone, Copy, Debug)]
pub struct Arm {
    pub shoulder: DVec3,
    pub upper: f64,
    pub fore: f64,
    pub forward: DVec3,
    pub left: DVec3,
    pub right_side: bool,
}

/// A swung arm at a moment: the wrist's place, the elbow's pole, and the turn of the hand's pose.
#[derive(Clone, Copy, Debug)]
pub struct Swung {
    pub wrist: DVec3,
    pub pole: DVec3,
    pub turn: DQuat,
}

/// A walking arm: the wrist's places swung like a pendulum from the arm's joint by [`walk_plan`]'s `swing` (metres the hand is
/// forward of its place), instead of slid. The hand goes round the shoulder by the angle that carries it that far forward;
/// the elbow folds as it comes forward and opens as it goes back, a moment after the swing, so the hand rises in front and
/// the forearm trails the upper arm; it comes in toward the body's middle in front and goes out behind; and an arm that does
/// not hang (a hand on a hip, raised) is left where its pose put it. While it is the walk's (`walking` 0..1) a hanging arm's
/// elbow points behind her whatever pole its pose gave it (the pose stage's holds the elbow out to the side, where the fold
/// would sweep the forearm across her body and back); the pole goes round the shoulder with the arm. The hand's turn is the
/// forearm's own from where it hung, [`SWING_LAG`] s ago, so the wrist stays as the pose has it and trails a little. `ts`
/// rises.
pub fn swing_arm(ts: &[f64], arm: &Arm, wrist: &[DVec3], pole: &[DVec3], swing: &[f64], walking: &[f64]) -> Vec<Swung> {
    let Arm { shoulder: s, upper, fore, forward: fwd, left, right_side } = *arm;
    let inner = if right_side { -1.0 } else { 1.0 };
    let up = fwd.cross(left);
    let hang = |i: usize| {
        let v = wrist[i] - s;
        let long = v.length().clamp((upper - fore).abs() + 1e-6, upper + fore - 1e-9);
        let hangs = smooth((-v.dot(up) / long - SWING_HANGS.0) / (SWING_HANGS.1 - SWING_HANGS.0));
        (v, long, hangs)
    };
    // the arm's angle about the shoulder, forward +
    let angle: Vec<f64> = (0..ts.len())
        .map(|i| {
            let (_, long, hangs) = hang(i);
            (swing[i] * hangs / long).clamp(-0.95, 0.95).asin()
        })
        .collect();
    let axis = fwd.cross(up); // turning about it by + carries down toward forward
    let loose = SWING_LOOSE.1.to_radians();
    let back = inner * SWING_ELBOW.0 * left - SWING_ELBOW.1 * fwd - SWING_ELBOW.2 * up;
    let back = back / back.length();
    let ahead = SWING_AHEAD.asin();
    let mut out: Vec<Swung> = (0..ts.len())
        .into_par_iter()
        .with_min_len(256)
        .map(|i| {
            let (v0, long, hangs) = hang(i);
            let w = swing[i] * hangs;
            let e0 = ((long * long - upper * upper - fore * fore) / (2.0 * upper * fore)).clamp(-1.0, 1.0).acos();
            let late = np::interp1(ts[i] - SWING_LOOSE.0, ts, &angle); // the fold follows the swing
            let soft = (late * late + loose * loose).sqrt() - loose;
            let e = e0 + 0.5 * (SWING_FLEX.0 + SWING_FLEX.1) * late + 0.5 * (SWING_FLEX.0 - SWING_FLEX.1) * soft;
            let e = e.max(e0.min(SWING_BEND.to_radians())).min(150f64.to_radians());
            let reach = (upper * upper + fore * fore + 2.0 * upper * fore * e.cos()).sqrt();
            let side = -inner * left * (SWING_IN.0 * w.max(0.0) - SWING_IN.1 * (-w).max(0.0));
            let far = (pole[i] - s).length(); // the walking arm's pole: behind her, as far off
            let k = hangs * walking[i].clamp(0.0, 1.0);
            let way = (1.0 - k) * (pole[i] - s) / far.max(1e-9) + k * back;
            let behind = far * way / way.length().max(1e-9);
            let th = angle[i] + k * ahead; // ... and the arm hangs a little ahead
            let at = s + turned(v0 / long, axis, th) * reach + side;
            let to = s + turned(behind, axis, th);
            // the forearm as it hung, and as it is now
            let elbow = |wrist: DVec3, pole: DVec3| Reach { shoulder: s, wrist, upper, fore }.pole_elbow(pole);
            let (hung, now) = (wrist[i] - elbow(wrist[i], pole[i]), at - elbow(at, to));
            let (a, b) = (turned(hung / hung.length(), axis, th), now / now.length());
            let x = a.cross(b); // the arm's swing, then what the elbow's fold adds
            let sx = x.length();
            let more =
                if sx > 1e-9 { DQuat::from_axis_angle(x / sx, sx.atan2(a.dot(b))) } else { DQuat::IDENTITY };
            Swung { wrist: at, pole: to, turn: more * DQuat::from_axis_angle(axis, th) }
        })
        .collect();
    for i in 1..out.len() {
        if out[i].turn.dot(out[i - 1].turn) < 0.0 {
            out[i].turn = -out[i].turn;
        }
    }
    let turns: Vec<DQuat> = out.iter().map(|s| s.turn).collect();
    for (o, t) in out.iter_mut().zip(ts) {
        let t = t - SWING_LAG;
        let k = np::searchsorted_right(ts, t);
        o.turn = match k {
            0 => turns[0],
            k if k == ts.len() => turns[k - 1],
            k => {
                let f = (t - ts[k - 1]) / (ts[k] - ts[k - 1]);
                turns[k - 1] + (turns[k] - turns[k - 1]) * f
            }
        }
        .normalize();
    }
    out
}
