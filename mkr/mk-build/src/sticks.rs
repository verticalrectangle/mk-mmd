//! A drummer's sticks from a list of hits: `[perform.<cast>] sticks` plays a drum kit prop hit for hit.
//!
//! Each hit of the list is given to a hand (the hats and the cymbal to the right, the snare to the left, a run of fast
//! snare hits to both in turn), and each hand's stick is carried from drum to drum so that its tip is ON the struck point
//! at the hit's time, lifted before it and coming off after it; the kick's hits lift and drop the right foot, and the
//! other foot lets the hat's pedal up while the kit's hat is open. A stick is held as a drummer holds one (a matched
//! grip): out of the fist between thumb and index, turned `aim` degrees from straight across the fingers toward the
//! fingers' way, so a stroke is the wrist bending the hand up and down about its own crosswise axis (which the arm rig
//! follows freely; a stick straight across the fist would need the forearm to roll, which its twist limit stops).
//!
//! Hits are (t, lane): lanes `snare`, `tom` (played on the snare), `hat`, `hat_open`, `cymbal` for the sticks and `kick`
//! for the foot; anything else (a hi-hat pedal's chick) is not played by a stick. All maths in the kit's frame (z up).
//! Grade A for the hits' hands, B for the paths.

pub mod fist;

use crate::nums::{Table, float, rotation, smooth, unknown_keys};
use anyhow::{Context, Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{self, Repr, g};
use serde_json::Value;
use std::f64::consts::PI;

pub const KEYS: [&str; 22] = [
    "prop", "hits", "from", "to", "loop", "hold", "lift", "rise", "ready", "up", "drop", "fill", "long", "prep", "foot",
    "kick", "hat", "inset", "aim", "fill_lift", "grips", "targets",
];
/// s: a fill's stroke thrown down onto its hit over at most this, and up off the hit before it as fast.
pub const FALL: f64 = 0.12;
/// s: the hat foot's way up before an open window and down onto its end.
pub const HAT_EASE: f64 = 0.08;
/// The kit card's grips for the left hand and the right.
pub const GRIPS: [&str; 2] = ["stick_L", "stick_R"];
/// s: the gap a full stroke's lift is measured against.
pub const BEAT: f64 = 0.44;
/// s: one hand's hits closer than this are one stroke (a flam, a double).
pub const MERGE: f64 = 0.06;

/// The point a lane's hit is struck on. An open hat is struck on its top cymbal, lifted off the bottom one.
pub fn target(lane: &str) -> Option<&'static str> {
    Some(match lane {
        "snare" | "tom" => "snare",
        "hat" => "hat",
        "hat_open" => "hat_open",
        "cymbal" => "cymbal",
        _ => return None,
    })
}

/// The numbers of a `sticks` table.
#[derive(Clone, Debug)]
pub struct Params {
    pub lift: f64,
    pub rise: f64,
    pub ready: f64,
    pub up: f64,
    pub drop: f64,
    pub fill: f64,
    pub long: f64,
    pub prep: f64,
    /// The right foot is on the kick's pedal (else the left).
    pub right_foot: bool,
    pub kick: f64,
    pub hat: f64,
    pub inset: f64,
    pub aim: f64,
    pub fill_lift: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            lift: 34.0,
            rise: 0.035,
            ready: 16.0,
            up: 58.0,
            drop: 6.0,
            fill: 0.2,
            long: 0.9,
            prep: 0.3,
            right_foot: true,
            kick: 0.045,
            hat: 0.025,
            inset: 0.012,
            aim: 50.0,
            fill_lift: 45.0,
        }
    }
}

pub fn params(spec: &Table) -> Result<Params> {
    let unknown = unknown_keys(spec, &KEYS);
    if !unknown.is_empty() {
        bail!("unknown keys {} (known: {})", unknown.repr(), KEYS.join(", "));
    }
    let mut p = Params::default();
    for (key, slot) in [
        ("lift", &mut p.lift),
        ("rise", &mut p.rise),
        ("ready", &mut p.ready),
        ("up", &mut p.up),
        ("drop", &mut p.drop),
        ("fill", &mut p.fill),
        ("long", &mut p.long),
        ("prep", &mut p.prep),
        ("kick", &mut p.kick),
        ("hat", &mut p.hat),
        ("inset", &mut p.inset),
        ("aim", &mut p.aim),
        ("fill_lift", &mut p.fill_lift),
    ] {
        if let Some(v) = spec.get(key) {
            *slot = float(v).map_err(|e| anyhow!("{key} = {e}"))?;
        }
    }
    p.right_foot = match spec.get("foot") {
        None => true,
        Some(v) if v == "R" => true,
        Some(v) if v == "L" => false,
        Some(v) => bail!("foot = {}: \"L\" or \"R\", the foot on the kick's pedal", v.repr()),
    };
    Ok(p)
}

/// (t, lane) in time order, from a hits file (a path: JSON with `hits` = [{t, lane}], as a measured drums file has) or a
/// table {lane: [t, ...]}. `base` is the folder a relative path is read from.
pub fn read_hits(source: &Value, base: Option<&std::path::Path>) -> Result<Vec<(f64, String)>> {
    let mut out = Vec::new();
    match source {
        Value::String(s) => {
            let path = mk_base::config::expand(s);
            let path = base.map_or(path.clone(), |b| b.join(&path));
            let data = pyjson::read(&path)?;
            let Some(rows) = data.get("hits").and_then(Value::as_array) else {
                bail!("hits = {}: the file has no `hits` list of {{t, lane}}", source.repr());
            };
            for r in rows {
                let bad = || format!("hits = {}: {} is not {{t, lane}}", source.repr(), r.repr());
                let lane = r.get("lane").and_then(Value::as_str).with_context(bad)?;
                out.push((float(r.get("t").with_context(bad)?)?, lane.to_owned()));
            }
        }
        Value::Object(lanes) => {
            for (lane, ts) in lanes {
                for t in crate::nums::floats(ts)? {
                    out.push((t, lane.clone()));
                }
            }
        }
        _ => bail!("hits = {}: a hits file (JSON with `hits` = [{{t, lane}}]) or {{lane = [t, ...]}}", source.repr()),
    }
    sort_hits(&mut out);
    Ok(out)
}

fn sort_hits(hits: &mut [(f64, String)]) {
    hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
}

/// (from, to) of the tables (clip seconds; default the whole clip).
pub fn windows<'a>(specs: impl IntoIterator<Item = &'a Table>) -> Result<Vec<(f64, f64)>> {
    specs
        .into_iter()
        .map(|sp| {
            let (a, b) = (crate::nums::float_or(sp, "from", -1e9)?, crate::nums::float_or(sp, "to", 1e9)?);
            if b <= a {
                bail!("from = {}, to = {}: `to` after `from`", g(a), g(b));
            }
            Ok((a, b))
        })
        .collect()
}

/// The hits and, for a looping clip `length` seconds long, the same hits `length` earlier (the pre-roll replays the
/// clip's end, so the pose on the last frame goes on into frame 0).
pub fn looped(hits: &[(f64, String)], length: Option<f64>) -> Vec<(f64, String)> {
    let mut out = hits.to_vec();
    if let Some(length) = length.filter(|l| *l != 0.0) {
        out.extend(hits.iter().map(|(t, lane)| (t - length, lane.clone())));
        sort_hits(&mut out);
    }
    out
}

/// A stick's strike: when, on which target.
pub type Strike = (f64, &'static str);

/// Which hits the hands and the foot play.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    pub left: Vec<Strike>,
    pub right: Vec<Strike>,
    pub kick: Vec<f64>,
    pub dropped: Vec<(f64, String)>,
    /// (first, last) hit of each fill.
    pub fills: Vec<(f64, f64)>,
}

/// The hits inside the windows given to the hands. The hats and the cymbal are the right hand's and the snare the left's;
/// a run of three or more snare hits each within `fill` s of the one before is a fill, played hand to hand from the
/// right, and a hat struck while the right hand is in the fill (or with the cymbal at the same moment) is dropped, as a
/// drummer lets the hat go for a fill or a crash.
pub fn assign(hits: &[(f64, String)], windows: &[(f64, f64)], fill: f64) -> Parts {
    let inside: Vec<&(f64, String)> =
        hits.iter().filter(|(t, _)| windows.iter().any(|(a, b)| a <= t && t <= b)).collect();
    let snares: Vec<f64> = inside.iter().filter(|h| target(&h.1) == Some("snare")).map(|h| h.0).collect();
    let fills: Vec<&[f64]> = snares.chunk_by(|a, b| b - a <= fill).filter(|run| run.len() >= 3).collect();
    let tick = |t: f64| np::py_round(t, 4).to_bits();
    let mut right_hand = std::collections::HashMap::new(); // a fill's hit -> the right hand's
    let mut busy = Vec::new();
    for run in &fills {
        for (k, &t) in run.iter().enumerate() {
            right_hand.insert(tick(t), k % 2 == 0);
        }
        busy.push((run[0] - 0.12, run[run.len() - 1] + 0.05));
    }
    let crashes: Vec<f64> = inside.iter().filter(|h| h.1 == "cymbal").map(|h| h.0).collect();
    let mut out = Parts { fills: fills.iter().map(|r| (r[0], r[r.len() - 1])).collect(), ..Default::default() };
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (t, lane) in inside {
        let t = *t;
        match target(lane) {
            None if lane == "kick" => out.kick.push(t),
            None => out.dropped.push((t, lane.clone())),
            Some("snare") if right_hand.get(&tick(t)) == Some(&true) => right.push((t, "snare")),
            Some("snare") => left.push((t, "snare")),
            Some("hat" | "hat_open")
                if busy.iter().any(|(a, b)| *a <= t && t <= *b) || crashes.iter().any(|c| (t - c).abs() < 0.03) =>
            {
                out.dropped.push((t, lane.clone()));
            }
            Some(on) => right.push((t, on)),
        }
    }
    for (from, to) in [(left, &mut out.left), (right, &mut out.right)] {
        for (t, on) in from {
            if to.last().is_some_and(|last: &Strike| t - last.0 < MERGE) {
                out.dropped.push((t, on.to_owned())); // closer than a stroke can be: the first
            } else {
                to.push((t, on));
            }
        }
    }
    out
}

/// A stroke between two hits, v = 0 .. 1: off the head after the first (quick), up to `peak` past the middle, and falling
/// faster and faster onto the next (a stick thrown down and let rebound).
fn stroke(v: f64, peak: f64) -> f64 {
    peak * (PI * v.clamp(0.0, 1.0).powf(1.6)).sin()
}

/// One hand's stick at a moment: `theta` radians up, on its way from strike `i0`'s station to strike `i1`'s by the share
/// `w`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lift {
    pub theta: f64,
    pub i0: usize,
    pub i1: usize,
    pub w: f64,
}

/// [`Lift`] per time for one hand: `strikes` the hand's in time order, `holds` (t0, t1) the stops (the stick up and still
/// from t0, ON it, until it comes down onto the next hit), `windows` the playing windows, `fills` the fills' runs: a
/// stroke onto a hit of a fill goes up `fill_lift` degrees at once off the hit before (or `prep` s before it after a long
/// gap), stays up and is thrown down onto it over its last [`FALL`] s, so the hand is up while the other one strikes; so
/// does a stroke off a fill's hit onto one within `long` s. Outside the windows the hand waits at its first or last
/// strike's station at the ready height.
pub fn lift_curve(
    times: &[f64],
    strikes: &[Strike],
    holds: &[(f64, f64)],
    windows: &[(f64, f64)],
    p: &Params,
    fills: &[(f64, f64)],
) -> Vec<Lift> {
    let ready = p.ready.to_radians();
    if strikes.is_empty() {
        return vec![Lift { theta: ready, i0: 0, i1: 0, w: 1.0 }; times.len()];
    }
    let (lift, up, flift) = (p.lift.to_radians(), p.up.to_radians(), p.fill_lift.to_radians());
    let last = strikes.len() - 1;
    let in_fill = |t: f64| fills.iter().any(|(f0, f1)| f0 - 1e-6 <= t && t <= f1 + 1e-6);
    let at = |x: f64| {
        let Some(k) = strikes.partition_point(|s| s.0 <= x).checked_sub(1) else {
            let u = (x - (strikes[0].0 - p.prep)) / p.prep; // before the first: a prep stroke from the ready height
            let theta = if u <= 0.0 { ready } else { (1.0 - u) * ready + stroke(u, lift * 0.75) };
            return Lift { theta, i0: 0, i1: 0, w: 1.0 };
        };
        if k == last {
            return Lift { theta: ready * smooth((x - strikes[k].0) / 0.25), i0: k, i1: k, w: 1.0 };
        }
        let (a, b) = (strikes[k].0, strikes[k + 1].0);
        let lay = |theta: f64, w: f64| Lift { theta, i0: k, i1: k + 1, w };
        if let Some(&(h0, h1)) = holds.iter().find(|(h0, _)| a < *h0 && *h0 < b) {
            let down = h1.max(h0 + 0.05).min(b - 0.12); // up ON the stop, still, then down onto the next hit
            return if x <= h0 {
                lay(up * smooth((x - a) / (h0 - a).max(1e-6)).powf(0.8), 0.0)
            } else if x <= down {
                lay(up, 0.0)
            } else {
                let v = (x - down) / (b - down).max(1e-6);
                lay(up * (1.0 - v * v), smooth((v - 0.1) / 0.6))
            };
        }
        let gap = b - a;
        let v = (x - a) / gap;
        if in_fill(b) || (gap <= p.long && in_fill(a)) {
            let f = (0.5 * gap).min(FALL);
            let go = if gap <= p.long { a } else { b - p.prep };
            let swing = |u: f64| (0.5 * PI * u.clamp(0.0, 1.0)).sin();
            let (rise, fall) = (swing((x - go) / f), swing((b - x) / f));
            return if gap <= p.long {
                lay(flift * rise * fall, smooth((v - 0.12) / 0.62))
            } else if x < go {
                lay(ready * smooth((x - a) / 0.25), smooth((x - a - 0.25) / (go - a - 0.25).max(1e-6)))
            } else {
                lay((ready + (flift - ready) * rise) * fall, 1.0)
            };
        }
        if gap <= p.long {
            lay(stroke(v, lift * (gap / BEAT).clamp(0.42, 1.25)), smooth((v - 0.12) / 0.62)) // from hit to hit
        } else if x < a + 0.25 {
            lay(ready * smooth((x - a) / 0.25), 0.0) // off, a wait at the ready height, a prep stroke down
        } else if x < b - p.prep {
            lay(ready, smooth((x - a - 0.25) / (gap - 0.25 - p.prep).max(1e-6)))
        } else {
            let u = (x - (b - p.prep)) / p.prep;
            lay((1.0 - u) * ready + stroke(u, lift * 0.75), 1.0)
        }
    };
    times
        .iter()
        .map(|&t| {
            let mut out = at(t);
            if !windows.iter().any(|(a, b)| t >= a - 0.6 && t <= b + 0.6) {
                out.theta = ready;
            }
            out
        })
        .collect()
}

/// The kick foot's lift (metres) per time: down ON each kick, coming up off the pedal after it, up highest just before
/// the next and dropping onto it; between kicks further apart than `long` s it rests a third of the way up and lifts for
/// the next over its last 0.25 s; still through the stops.
pub fn foot_lift(times: &[f64], kicks: &[f64], holds: &[(f64, f64)], height: f64, long: f64) -> Vec<f64> {
    let rest = height / 3.0;
    let mut ks = kicks.to_vec();
    ks.sort_by(f64::total_cmp);
    if ks.is_empty() {
        return vec![rest; times.len()];
    }
    times
        .iter()
        .map(|&x| {
            let k = ks.partition_point(|k| *k <= x);
            if k == 0 || k == ks.len() {
                let base = if k == 0 { ks[0] } else { ks[ks.len() - 1] };
                return rest * smooth((x - base).abs() / 0.25);
            }
            let (a, b) = (ks[k - 1], ks[k]);
            let gap = b - a;
            if gap <= long && !holds.iter().any(|(h0, _)| a < *h0 && *h0 < b) {
                height * (gap / BEAT).min(1.0) * (PI * ((x - a) / gap).powf(1.5)).sin()
            } else if x < b - 0.25 {
                rest * smooth((x - a) / 0.25)
            } else {
                let u = (x - (b - 0.25)) / 0.25;
                (1.0 - u) * rest + height * (PI * u.powf(1.5)).sin()
            }
        })
        .collect()
}

/// The hat foot's lift (metres) per time: `opens` (from, to) the windows the hat is open (the kit's `open`). The foot
/// comes up `height` over the `ease` s before each window opens (the pedal let up as the open hit lands), stays up
/// through it, and comes down over the `ease` s before its end, ON it (the foot closing the hat on the chick).
pub fn hat_lift(times: &[f64], opens: &[(f64, f64)], height: f64, ease: f64) -> Vec<f64> {
    times
        .iter()
        .map(|&t| {
            opens.iter().filter(|(_, b)| t < *b).fold(0.0, |out: f64, &(a, b)| {
                let e = ease.min(0.5 * (b - a)).max(1e-6);
                out.max(height * smooth((t - (a - e)) / e).min(1.0 - smooth((t - (b - e)) / e)))
            })
        })
        .collect()
}

fn turn(axis: DVec3, angle: f64) -> DMat3 {
    rotation(axis / axis.length().max(1e-12), angle)
}

fn flat(v: DVec3) -> DVec3 {
    let h = DVec3::new(v.x, v.y, 0.0);
    h / h.length().max(1e-9)
}

/// The unit axis the hand bends about at the wrist: its own crosswise axis, the stick's direction less its share along
/// the hand (`goal_rot`'s y, a bone's length), signed so that a turn by + about it lifts the tip. A stick lying along the
/// hand bends about the horizontal square to it.
pub fn bend_axis(grip: DVec3, tip: DVec3, goal_loc: DVec3, goal_rot: &DMat3) -> DVec3 {
    let a0 = (tip - grip) / (tip - grip).length();
    let y = goal_rot.y_axis / goal_rot.y_axis.length().max(1e-12);
    let mut k = a0 - a0.dot(y) * y;
    if k.length() < 0.2 {
        k = flat(a0).cross(DVec3::Z);
    }
    k /= k.length();
    if k.cross(tip - goal_loc).z >= 0.0 { k } else { -k }
}

/// Where a hand holds its stick to strike `target`: the grip's point and the turn about the vertical. The stick turns
/// from its rest heading to the heading from a point a stick's length behind the fist at rest (where the forearm swings
/// it from) to the target, and pitches `drop` radians further down than at rest about `axis` (the hand's bend,
/// [`bend_axis`]; None: the horizontal square to the stick); the fist stands where that stick's tip is ON the target. A
/// target at the rest tip keeps the rest heading.
pub fn station(grip: DVec3, tip: DVec3, target: DVec3, drop: f64, axis: Option<DVec3>) -> (DVec3, f64) {
    let length = (tip - grip).length();
    let a0 = (tip - grip) / length;
    let h0 = flat(a0);
    let k = axis.unwrap_or_else(|| h0.cross(DVec3::Z));
    let pivot = grip - length * h0;
    let d = flat(target - pivot);
    let yaw = (h0.x * d.y - h0.y * d.x).atan2(h0.dot(d));
    let hit = turn(DVec3::Z, yaw) * turn(k, -drop) * a0;
    (target - length * hit, yaw)
}

/// A hand's IK goal at a moment, in the kit's frame, and where its stick's tip is.
#[derive(Clone, Copy, Debug)]
pub struct Goal {
    pub loc: DVec3,
    pub rot: DMat3,
    pub tip: DVec3,
}

/// A stick as the pose's grip holds it at rest: its grip and tip, and the hand's goal (the wrist).
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub grip: DVec3,
    pub tip: DVec3,
    pub goal_loc: DVec3,
    pub goal_rot: DMat3,
}

/// The hand's goal per time. The fist moves from station to station ([`station`]) and the hand bends at the wrist by the
/// lift ([`lift_curve`]) about its own crosswise axis ([`bend_axis`]), the wrist rising `rise` m with a full lift: the
/// forearm stays where it is while the stick goes up. `targets` gives a target's point.
#[allow(clippy::too_many_arguments)]
pub fn goal_path(
    times: &[f64],
    strikes: &[Strike],
    holds: &[(f64, f64)],
    windows: &[(f64, f64)],
    held: &Held,
    targets: impl Fn(&str) -> Option<DVec3>,
    p: &Params,
    fills: &[(f64, f64)],
) -> Result<Vec<Goal>> {
    let k = bend_axis(held.grip, held.tip, held.goal_loc, &held.goal_rot);
    let drop = if strikes.is_empty() { 0.0 } else { p.drop.to_radians() };
    let mut known: Vec<(&str, (DVec3, f64))> = Vec::new();
    let mut stations = Vec::with_capacity(strikes.len());
    for (_, on) in strikes {
        let st = match known.iter().find(|(n, _)| n == on) {
            Some((_, st)) => *st,
            None => {
                let point = targets(on).ok_or_else(|| anyhow!("no target {}", on.repr()))?;
                let st = station(held.grip, held.tip, point, drop, Some(k));
                known.push((on, st));
                st
            }
        };
        stations.push(st);
    }
    if stations.is_empty() {
        stations.push((held.grip, 0.0));
    }
    let (rd, off, reach) = (turn(k, -drop), held.goal_loc - held.grip, held.tip - held.goal_loc);
    let base = rd * off;
    let lift = p.lift.to_radians();
    Ok(lift_curve(times, strikes, holds, windows, p, fills)
        .into_iter()
        .map(|l| {
            let ((ga, ya), (gb, yb)) = (stations[l.i0], stations[l.i1]);
            let rz = turn(DVec3::Z, (1.0 - l.w) * ya + l.w * yb);
            let rot = rz * turn(k, l.theta - drop);
            let loc = (1.0 - l.w) * ga + l.w * gb + rz * base + DVec3::new(0.0, 0.0, p.rise * l.theta / lift);
            Goal { loc, rot: rot * held.goal_rot, tip: loc + rot * reach }
        })
        .collect())
}
