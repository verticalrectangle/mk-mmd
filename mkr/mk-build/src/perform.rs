//! Performance curves: easing, followers, gaze and blink envelopes, breathing, sway and nods, the beat in a body
//! ([`groove`]), and in [`turn`], [`air`] and [`walk`] the whole body turning round, in the air and walking. Times are clip
//! seconds unless a name says frames.
//!
//! Reference numbers (people at rest, tracked in reference clips): a blink ~0.157 s; blinks every ~3-6 s when talking or
//! looking around, 5-20 s apart when concentrating; breathing ~16 / min; a head's nod ~0.5 deg; a torso's sway ~0.4 deg.
//! Grade A for the blinks and every seeded choice, B for the curves.

pub mod air;
pub mod tables;
pub mod turn;
pub mod walk;

use crate::maths::Eased;
use crate::nums::{Table, float, float_or, have, smooth};
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::rng::{PyRandom, Rng};
use serde_json::Value;
use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

pub const BLINK_S: f64 = 0.157;

/// A side's name, the left first.
pub const SIDES: [&str; 2] = ["L", "R"];

/// The side "L" or "R" names: 0 or 1.
pub(crate) fn side(v: &Value, at: &str) -> Result<usize> {
    SIDES.iter().position(|s| v == s).ok_or_else(|| anyhow!("{at}: \"L\" or \"R\", not {}", v.repr()))
}

/// A critically damped follow (two cascaded exponentials) of `x`, forward in time, `tau` frames behind; in place.
pub fn lowpass<V>(x: &mut [V], tau: f64)
where
    V: Copy + Add<Output = V> + Sub<Output = V> + Mul<f64, Output = V>,
{
    let Some(&first) = x.first().filter(|_| tau > 0.0) else { return };
    let a = 1.0 - (-1.0 / tau).exp();
    let (mut y, mut z) = (first, first); // the first value of either pass is the curve's own
    for v in x {
        y = y + (*v - y) * a;
        z = z + (y - z) * a;
        *v = z;
    }
}

/// 0 -> 1 -> 0: rises over `rise` s from `on`, holds until `hold`, falls over `fall` s.
pub fn envelope(t: f64, on: f64, hold: f64, rise: f64, fall: f64) -> f64 {
    smooth((t - on) / rise.max(1e-3)) * (1.0 - smooth((t - hold) / fall))
}

/// Keys as a list of curves: keys [[t, v], ...] are one curve, a list of such key lists several (a project's own `crouch`
/// and the one a move adds to it); none for no keys.
pub fn curves(keys: &Value) -> Result<Vec<Vec<[f64; 2]>>> {
    let list = keys.as_array().map_or(&[][..], Vec::as_slice);
    let several = |v: &Value| v.as_array().and_then(|a| a.first()).is_some_and(Value::is_array);
    let key = |k: &Value| match k.as_array().map(Vec::as_slice) {
        Some([t, v]) => Ok([float(t)?, float(v)?]),
        _ => Err(anyhow!("{}: a key is [t, value]", k.repr())),
    };
    let curve = |c: &[Value]| c.iter().map(key).collect::<Result<Vec<_>>>();
    match list.first() {
        None => Ok(Vec::new()),
        Some(first) if several(first) => list
            .iter()
            .filter_map(Value::as_array)
            .filter(|c| !c.is_empty())
            .map(|c| curve(c))
            .collect(),
        Some(_) => Ok(vec![curve(list)?]),
    }
}

/// The values over time of keys as a project writes them: eased from each stop to the next, held before the first key and
/// after the last; zeros without keys; several curves ([`curves`]) add up.
pub fn eased_keys(ts: &[f64], keys: &Value) -> Result<Vec<f64>> {
    let curves: Vec<Eased> = curves(keys)?.iter().map(|c| Eased::new(c)).collect();
    Ok(ts.iter().map(|&t| curves.iter().map(|c| c.at(t)).sum()).collect())
}

/// The lids' base lowering 0..1 over time: a number (the same all through), or keys [[t, v], ...] (heavy lids that sink in a
/// doze and open at a start).
pub fn lids_floor(ts: &[f64], lids: &Value) -> Result<Vec<f64>> {
    let said = lids.repr();
    let vals = match lids {
        Value::Number(n) => vec![[0.0, n.as_f64().unwrap_or(f64::NAN)]],
        _ => curves(lids)
            .ok()
            .and_then(|c| c.into_iter().next())
            .ok_or_else(|| anyhow!("{said}: a number 0..1, or keys [[t, value], ...]"))?,
    };
    if !vals.iter().all(|k| (0.0..=1.0).contains(&k[1])) {
        bail!("{said}: the lids' lowering is 0 (open) to 1 (shut), a number or keys [[t, value], ...]");
    }
    let curve = Eased::new(&vals);
    Ok(ts.iter().map(|t| curve.at(*t)).collect())
}

/// A look at something: rising over `rise` s from `on`, held until `hold`, back over `fall` s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub on: f64,
    pub hold: f64,
    pub rise: f64,
    pub fall: f64,
}

/// The weights of the looks per time, a row each; where they overlap they are scaled to add up to one.
pub fn look_weights(ts: &[f64], looks: &[Look]) -> Vec<Vec<f64>> {
    let mut w: Vec<Vec<f64>> =
        looks.iter().map(|l| ts.iter().map(|&t| envelope(t, l.on, l.hold, l.rise, l.fall)).collect()).collect();
    for i in 0..ts.len() {
        let total: f64 = w.iter().map(|w| w[i]).sum();
        if total > 1.0 {
            w.iter_mut().for_each(|w| w[i] /= total);
        }
    }
    w
}

/// How a member blinks by itself.
#[derive(Clone, Copy, Debug)]
pub struct Blinks {
    pub per_min: f64,
    pub seed: i64,
    pub min_gap: f64,
    /// The intervals' share of irregularity.
    pub jitter: f64,
    pub dur: f64,
}

impl Default for Blinks {
    fn default() -> Self {
        Blinks { per_min: 15.0, seed: 0, min_gap: 1.2, jitter: 0.45, dur: BLINK_S }
    }
}

/// The blinks (t, duration) between t0 and t1: `extra` ones at chosen moments (gaze shifts, startles), then natural ones, at
/// least `min_gap` s from any other, never inside an `avoid` interval.
pub fn blink_schedule(t0: f64, t1: f64, how: &Blinks, extra: &[(f64, f64)], avoid: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut rnd = PyRandom::new(how.seed);
    let mut out = extra.to_vec();
    let mean = 60.0 / how.per_min.max(1e-3);
    let mut t = t0 - rnd.uniform(0.0, mean);
    while t < t1 {
        t += mean * rnd.uniform(1.0 - how.jitter, 1.0 + how.jitter);
        let free = t >= t0
            && t <= t1
            && !out.iter().any(|b| (t - b.0).abs() < how.min_gap)
            && !avoid.iter().any(|(a, b)| *a <= t && t <= *b);
        if free {
            out.push((t, how.dur));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    out
}

/// The places of the rising times `ts` strictly between `lo` and `hi`.
fn between(ts: &[f64], lo: f64, hi: f64) -> std::ops::Range<usize> {
    let a = ts.partition_point(|t| *t <= lo);
    a..ts.partition_point(|t| *t < hi).max(a)
}

/// The lids' closure 0..1 at the rising times `ts` for a list of blinks (a fast close, a short hold, a slower open).
pub fn blink_curve(ts: &[f64], blinks: &[(f64, f64)]) -> Vec<f64> {
    let mut out = vec![0.0f64; ts.len()];
    for &(at, d) in blinks {
        for i in between(ts, at - 0.02 * d, at + 1.01 * d) {
            let u = (ts[i] - at) / d;
            let v = if !(-0.01..=1.0).contains(&u) {
                0.0
            } else if u < 0.4 {
                smooth(u / 0.4)
            } else if u < 0.55 {
                1.0
            } else {
                1.0 - smooth((u - 0.55) / 0.45)
            };
            out[i] = out[i].max(v);
        }
    }
    out
}

/// The chest's pitch (rad) for breathing.
pub fn breathing(t: f64, per_min: f64, deg: f64, phase: f64) -> f64 {
    deg.to_radians() * (2.0 * PI * t * per_min / 60.0 + phase).sin()
}

/// A slow swing (rad) of `deg` either way each `period` s of clip time: a body's sway, a rock from side to side (+ toward
/// the model's left), the same at whatever time a clip is cut.
pub fn sway(t: f64, period: f64, deg: f64, phase: f64) -> f64 {
    deg.to_radians() * (2.0 * PI * t / period + phase).sin()
}

/// A pulse on each beat (0..1 times the beat's `accent`): a quick rise ending on the beat, an exponential fall after it.
/// Overlapping pulses take the larger. `ts` rises.
pub fn beat_pulse(ts: &[f64], beats: &[f64], attack: f64, decay: f64, accent: Option<&[f64]>) -> Vec<f64> {
    let mut out = vec![0.0f64; ts.len()];
    for (k, &b) in beats.iter().enumerate() {
        let a = accent.map_or(1.0, |a| a[k]);
        for i in between(ts, b - attack - 1e-9, b + decay * 4.0 + 1e-9) {
            let u = ts[i] - b;
            if u > -attack && u < decay * 4.0 {
                out[i] = out[i].max(a * smooth((u + attack) / attack) * (-u.max(0.0) / decay).exp());
            }
        }
    }
    out
}

/// A finger's tap landing on each beat (0..1 times the beat's `accent`): the finger rises over the first 55 % of the `lift`
/// seconds before the beat and falls, faster and faster, onto it; it rests from the beat to the next rise. `ts` rises.
pub fn tap(ts: &[f64], beats: &[f64], lift: f64, accent: Option<&[f64]>) -> Vec<f64> {
    let mut out = vec![0.0f64; ts.len()];
    let up = 0.55 * lift;
    let down = lift - up;
    for (k, &b) in beats.iter().enumerate() {
        let a = accent.map_or(1.0, |a| a[k]);
        for i in between(ts, b - lift - 1e-9, b + 1e-9) {
            let u = ts[i] - (b - lift);
            if u > 0.0 && u < lift {
                let fall = (u - up) / down;
                out[i] = out[i].max(a * if u < up { smooth(u / up) } else { 1.0 - fall * fall });
            }
        }
    }
    out
}

/// A backward jolt (rad) at given times: a fast rise, an exponential settle.
pub fn startles(ts: &[f64], times: &[f64], deg: f64, tau: f64) -> Vec<f64> {
    let one = |t: f64, s: f64| (-(t - s).max(0.0) / tau).exp() * smooth((t - s) / 0.06 + 1.0);
    let deg = deg.to_radians();
    ts.iter().map(|&t| deg * times.iter().filter(|s| t >= **s - 0.06).map(|s| one(t, *s)).sum::<f64>()).collect()
}

/// A cartoon squash and stretch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Squash {
    pub depth: f64,
    pub stretch: f64,
    pub attack: f64,
    pub rebound: f64,
}

impl Default for Squash {
    fn default() -> Self {
        Squash { depth: 0.1, stretch: 0.05, attack: 0.04, rebound: 0.14 }
    }
}

/// The keys a `squash` table may have.
pub const SQUASH_KEYS: [&str; 10] =
    ["lane", "min_db", "every", "from", "to", "hits", "depth", "stretch", "attack", "rebound"];

/// A whole body squashed on each of `hits`: the scale of its height over `ts`, 1 at rest (the body keeps its volume: its
/// width and depth scale by 1 / sqrt of it). Over `attack` s it squashes to 1 - `depth` on the hit, then springs back up past
/// 1 to 1 + `stretch` `rebound` s after the hit and settles: a damped spring let go at rest at the squash. The hits' springs
/// add up where they overlap.
pub fn squash(ts: &[f64], hits: &[f64], how: &Squash) -> Result<Vec<f64>> {
    let Squash { depth, stretch, attack, rebound } = *how;
    if !(0.0 < depth && depth < 0.6) || !(0.0 < stretch && stretch < depth) || attack <= 0.0 || rebound <= 0.0 {
        bail!("depth within 0..0.6, stretch above 0 and under depth, attack and rebound above 0");
    }
    let w = PI / rebound;
    let tau = rebound / (depth / stretch).ln();
    let mut out = vec![0.0; ts.len()];
    for &h in hits {
        for i in between(ts, h - attack - 1e-9, h + 8.0 * tau + 1e-9) {
            let u = ts[i] - h;
            if u > -attack && u < 0.0 {
                out[i] -= depth * smooth((u + attack) / attack);
            } else if (0.0..8.0 * tau).contains(&u) {
                out[i] -= depth * (-u / tau).exp() * ((w * u).cos() + (w * u).sin() / (w * tau));
            }
        }
    }
    out.iter_mut().for_each(|o| *o += 1.0);
    Ok(out)
}

/// A slow random wander (m) for gaze targets over `n` frames: attention is never perfectly still.
pub fn drift(n: usize, seed: i64, tau: f64, scale: DVec3) -> Vec<DVec3> {
    let mut rng = Rng::new(seed);
    let mut out: Vec<DVec3> =
        (0..n).map(|_| DVec3::new(rng.standard_normal(), rng.standard_normal(), rng.standard_normal())).collect();
    lowpass(&mut out, tau);
    out.iter_mut().for_each(|p| *p *= scale);
    out
}

/// Degrees: head and neck together, the comfortable human range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadLimits {
    pub yaw: f64,
    pub up: f64,
    pub down: f64,
}

impl Default for HeadLimits {
    fn default() -> Self {
        HeadLimits { yaw: 75.0, up: 35.0, down: 45.0 }
    }
}

/// The angles (rad) that take the head's forward f (unit, square to its up u) to look along d: yaw about u (+ toward u x f,
/// the character's left) and elevation above the plane square to u.
pub fn yaw_elevation(f: DVec3, u: DVec3, d: DVec3) -> (f64, f64) {
    let d = d / (d.length() + 1e-12);
    let level = d - d.dot(u) * u;
    let yaw = if level.length() > 1e-9 { f.cross(level).dot(u).atan2(f.dot(level)) } else { 0.0 };
    (yaw, d.dot(u).clamp(-1.0, 1.0).asin())
}

/// Where the head should aim for a look along d: None when `share` of the turn from its forward f stays inside the head's
/// range, so the look is used as it is; otherwise the unit direction with yaw and elevation clipped so that it does. The
/// eyes take what is left, up to their own maximum.
pub fn clamp_look(f: DVec3, u: DVec3, d: DVec3, share: f64, limits: &HeadLimits) -> Option<DVec3> {
    if share <= 0.0 {
        return None;
    }
    let (yaw, elev) = yaw_elevation(f, u, d);
    let most = limits.yaw.to_radians() / share;
    let (lo, hi) = (-limits.down.to_radians() / share, limits.up.to_radians() / share);
    if yaw.abs() <= most && lo <= elev && elev <= hi {
        return None;
    }
    let ((sy, cy), (se, ce)) = (yaw.clamp(-most, most).sin_cos(), elev.clamp(lo, hi).sin_cos());
    let out = ce * (cy * f + sy * u.cross(f)) + se * u;
    Some(out / out.length())
}

// ============================================================================================================== groove

/// How a body stands in time with the music.
#[derive(Clone, Copy, Debug)]
pub struct Groove {
    /// The weight changes foot every this many beats.
    pub every: usize,
    /// m: the hips go this far toward the standing leg; let down this far onto a beat.
    pub shift: f64,
    pub dip: f64,
    /// The share of the dip on the beats the weight does not land on.
    pub light: f64,
    /// Degrees: the least bend of the straighter knee.
    pub soft: f64,
    pub roll: f64,
    pub yaw: f64,
    /// The share of what would keep her head where it was the chest leans back by.
    pub still: f64,
    pub heel: f64,
    pub lean: f64,
    pub nod: f64,
    /// How much each change of leg and each beat differs from the last.
    pub vary: f64,
    /// The first foot the weight goes to is the left.
    pub left_first: bool,
    pub seed: i64,
    pub ease: f64,
    pub downbeat_accent: f64,
    pub from: f64,
    pub to: f64,
}

impl Default for Groove {
    fn default() -> Self {
        Groove {
            every: 2,
            shift: 0.03,
            dip: 0.018,
            light: 0.6,
            soft: 8.0,
            roll: 4.0,
            yaw: 3.0,
            still: 0.8,
            heel: 7.0,
            lean: 1.0,
            nod: 1.5,
            vary: 0.25,
            left_first: true,
            seed: 1,
            ease: 0.4,
            downbeat_accent: 1.3,
            from: -1e9,
            to: 1e9,
        }
    }
}

/// The keys a `groove` table may have.
pub const GROOVE_KEYS: [&str; 20] = [
    "every", "shift", "dip", "light", "soft", "roll", "yaw", "still", "heel", "lean", "nod", "vary", "first", "seed",
    "ease", "downbeat_accent", "from", "to", "timeline", "beats",
];

impl Groove {
    /// A `groove` table's numbers (its keys are checked by the stage).
    pub fn read(t: &Table) -> Result<Groove> {
        let d = Groove::default();
        let n = |k: &str, d: f64| have(t, k).map_or(Ok(d), float).map_err(|e| anyhow!("groove {k} = {e}"));
        Ok(Groove {
            every: n("every", d.every as f64)?.max(1.0) as usize,
            shift: n("shift", d.shift)?,
            dip: n("dip", d.dip)?,
            light: n("light", d.light)?,
            soft: n("soft", d.soft)?,
            roll: n("roll", d.roll)?,
            yaw: n("yaw", d.yaw)?,
            still: n("still", d.still)?,
            heel: n("heel", d.heel)?,
            lean: n("lean", d.lean)?,
            nod: n("nod", d.nod)?,
            vary: n("vary", d.vary)?,
            left_first: have(t, "first").is_none_or(|v| v == "L"),
            seed: n("seed", d.seed as f64)? as i64,
            ease: n("ease", d.ease)?,
            downbeat_accent: n("downbeat_accent", d.downbeat_accent)?,
            from: n("from", d.from)?,
            to: n("to", d.to)?,
        })
    }
}

/// A change of the standing leg takes this share of the time to the next change, and no less / no more than these seconds:
/// a slow sway is a slow change of leg.
const XFER: (f64, f64, f64) = (0.45, 0.3, 0.9);
/// The weight's damping: under 1, so it runs a little past the leg and settles back.
const ZETA: f64 = 0.62;
/// s: the pelvis turns, the chest answers, the head follows: each a little later.
const LAGS: [f64; 3] = [0.03, 0.06, 0.11];
/// The knees give over this share of the time since the last beat (at most the second, s) and come back up over the rest of
/// the time to the next (at most the third).
const KNEE: (f64, f64, f64) = (0.42, 0.3, 0.42);
/// The hip goes this share further out over the standing leg as its knee gives.
const POP: f64 = 0.15;

/// A damped spring following a target that steps to a value at each of its times (0 before the first), read at the rising
/// times `ts` less `lag`.
fn spring(ts: &[f64], lag: f64, steps: &[(f64, f64)], omega: f64, zeta: f64) -> Vec<f64> {
    let h = 0.004;
    let (Some(first), Some(last)) = (ts.first(), ts.last()) else { return Vec::new() };
    let grid = np::arange(first - lag - 2.0, last - lag + h, h);
    let mut target = vec![0.0; grid.len()];
    for &(t, v) in steps {
        target[grid.partition_point(|g| *g < t)..].fill(v);
    }
    let (mut x, mut v) = (0.0, 0.0);
    for g in &mut target {
        v += h * (omega * omega * (*g - x) - 2.0 * zeta * omega * v); // stable at this step
        x += h * v;
        *g = x;
    }
    ts.iter().map(|t| np::interp1(t - lag, &grid, &target)).collect()
}

/// A slow wander in about -1..1: three sines of 5 to 11 s with random phases (posture never holds still).
fn wander(ts: &[f64], rng: &mut Rng) -> Vec<f64> {
    let waves: [(f64, f64); 3] = std::array::from_fn(|_| (rng.uniform(5.0, 11.0), rng.uniform(0.0, 2.0 * PI)));
    ts.iter().map(|t| waves.iter().map(|(p, a)| (2.0 * PI * t / p + a).sin()).sum::<f64>() / 3.0 * 1.6).collect()
}

/// The beat in the knees at the rising times `ts` less `lag`: `amps[k]` on beat k, where they are bent the most, and 0 where
/// the legs are as straight as they get, between two beats: a body let down onto each beat and coming back up the way a
/// weight on a spring does, a little faster down than up, with no corner in it; beats far apart leave her standing.
fn knee_wave(ts: &[f64], lag: f64, beats: &[f64], amps: &[f64]) -> Vec<f64> {
    let (share, fall_max, rise_max) = KNEE;
    let mut out = vec![0.0f64; ts.len()];
    for (k, (&b, &a)) in beats.iter().zip(amps).enumerate() {
        let fall = if k > 0 { (share * (b - beats[k - 1])).min(fall_max) } else { fall_max };
        let rise = beats.get(k + 1).map_or(rise_max, |n| ((1.0 - share) * (n - b)).min(rise_max));
        for i in between(ts, b + lag - fall - 1e-9, b + lag + rise + 1e-9) {
            let x = (ts[i] - lag) - b;
            if x > -fall && x < rise {
                let span = if x <= 0.0 { fall } else { rise };
                out[i] = out[i].max(a * (0.5 + 0.5 * (PI * x / span).cos()));
            }
        }
    }
    out
}

/// How far a leg's ankle is from its hip with its knee bent, and the bends (rad, 0 to 150 degrees): the reach falls as the
/// bend grows, from the rest pose it was modelled in, the knee a hinge about the skeleton's left axis (x). A leg modelled a
/// little knock-kneed or bent is at its longest as modelled: an IK knee only bends from there, so that, and not thigh +
/// shin, is what the leg reaches.
pub fn leg_reach(hip: DVec3, knee: DVec3, ankle: DVec3, steps: usize) -> (Vec<f64>, Vec<f64>) {
    let bends: Vec<f64> = np::linspace(0.0, 150.0, steps).iter().map(|d| d.to_radians()).collect();
    let shin = ankle - knee;
    let reach = |way: f64| -> Vec<f64> {
        let at = |b: &f64| {
            let (s, c) = (way * b.sin(), b.cos());
            (knee + DVec3::new(shin.x, c * shin.y - s * shin.z, s * shin.y + c * shin.z) - hip).length()
        };
        bends.iter().map(at).collect()
    };
    let (a, b) = (reach(1.0), reach(-1.0));
    let mut out = if b[steps / 10] < a[steps / 10] { b } else { a }; // the way that shortens the leg is the knee's
    for i in 1..steps {
        out[i] = out[i].min(out[i - 1]);
    }
    (bends, out)
}

/// What a groove does with a body at a moment. Angles in rad with the build's signs: roll + drops her left hip, yaw, turn and
/// tilt + toward her left, lean and nod + forward.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Grooving {
    /// Where the weight is: -1 all on her right foot, 1 all on her left.
    pub w: f64,
    /// m: the hips toward the standing leg, and let down.
    pub side: f64,
    pub dip: f64,
    pub roll: f64,
    pub yaw: f64,
    pub tilt: f64,
    pub turn: f64,
    pub lean: f64,
    pub nod: f64,
    pub head_tilt: f64,
    /// The left heel's lift and the right's.
    pub heel: [f64; 2],
    /// The least bend of the straighter knee.
    pub soft: f64,
    /// 0..1: how much of her is in it.
    pub win: f64,
}

/// A standing body in time with the music, as a person stands in it and not as a buoy bobs: ONE motion of the weight from one
/// foot to the other, with the beat in the knees, in place of a sway and a bounce laid over each other.
///
/// The weight changes foot every `every` beats (2: on 1 and 3; on the accented beats where `accent` marks any). It is a sprung
/// mass: it sets off before the beat, arrives on it, runs a little past the leg and settles, over a time that goes with the
/// sway's own, each change a little different in reach and timing. Everything else hangs on that one curve w, each part of
/// her a little later than the one below it:
///
/// ```text
/// side   the hips go toward the standing leg
/// roll   the pelvis tilts: the standing hip up, the free one dropped
/// yaw    and turns: the free hip comes forward
/// tilt   the chest leans back the other way, a share of what would keep her head where it was (a singer at a mic: her
///        hips move under a head that hardly does); `spine` is the height of her head over her hips
/// turn   the shoulders turn a little against the pelvis
/// head_tilt  the head rights itself, late
/// heel   the free foot's heel comes off the floor as the weight leaves it, and a little more each time the standing knee
///        gives
/// ```
///
/// On every beat the knees give: the hips are let down onto the beat and come back up before the next, in full on the beats
/// her weight lands on and a share of it on the others; the chest curls and the head nods after it. Under it all her posture
/// wanders slowly. `from`, `to` window it, eased. `ts` rises.
pub fn groove(ts: &[f64], beats: &[f64], accent: Option<&[f64]>, spine: f64, p: &Groove) -> Vec<Grooving> {
    let mut all: Vec<(f64, f64)> =
        beats.iter().enumerate().map(|(i, b)| (*b, accent.map_or(1.0, |a| a[i]))).collect();
    if accent.is_none() {
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
    } else {
        // the beats are sorted, their accents stay in the order given
        let mut sorted = beats.to_vec();
        sorted.sort_by(f64::total_cmp);
        all.iter_mut().zip(sorted).for_each(|(a, b)| a.0 = b);
    }
    all.retain(|(b, _)| *b >= p.from - 1e-6 && *b <= p.to + 1e-6);
    if all.is_empty() || ts.is_empty() {
        return vec![Grooving::default(); ts.len()];
    }
    let (beats, acc): (Vec<f64>, Vec<f64>) = all.into_iter().unzip();
    let ease = p.ease.max(1e-3);
    let mut rng = Rng::new([p.seed, 4099]);
    let every = p.every.max(1);
    // ---- the weight: a sprung change of leg, landing on every so many beats (the accented ones, where there are any)
    let mean = |o: usize| np::mean(&acc[o..].iter().step_by(every).copied().collect::<Vec<_>>());
    let first = (1..every.min(beats.len())).fold((0, mean(0)), |b, o| if mean(o) > b.1 { (o, mean(o)) } else { b }).0;
    let change: Vec<f64> = beats[first..].iter().step_by(every).copied().collect();
    let gaps: Vec<f64> = change.windows(2).map(|c| c[1] - c[0]).collect();
    let gap = if gaps.is_empty() { 1.0 } else { np::median(&gaps) };
    let xfer = (XFER.0 * gap).max(XFER.1).min(XFER.2).min(0.8 * gap);
    let omega = 3.2 / xfer; // at the leg about 0.9 xfer after it sets off
    let sign = if p.left_first { 1.0 } else { -1.0 };
    let reach: Vec<f64> = (0..change.len())
        .map(|k| if k % 2 == 0 { sign } else { -sign } * (1.0 + p.vary * rng.uniform(-0.3, 0.3)))
        .collect();
    let steps: Vec<(f64, f64)> = change
        .iter()
        .zip(reach)
        .map(|(t, v)| (t - 0.95 * xfer + p.vary * rng.uniform(-0.04, 0.04), v)) // on the leg by the beat
        .collect();
    let weight = |lag: f64| spring(ts, lag, &steps, omega, ZETA);
    let w = weight(0.0);
    let [w_pelvis, w_chest, w_head] = LAGS.map(weight);
    // ---- the beat in the knees: let down onto each beat and back up, deepest where the weight lands
    let amps: Vec<f64> = acc
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let lands = i >= first && (i - first) % every == 0;
            a * (1.0 + p.vary * rng.uniform(-0.4, 0.4)) * if lands { 1.0 } else { p.light }
        })
        .collect();
    let [k_hips, k_chest, k_head] = [0.0, 0.045, 0.10].map(|lag| knee_wave(ts, lag, &beats, &amps));
    let (drift_side, drift_turn) = (wander(ts, &mut rng), wander(ts, &mut rng));
    let spine = spine.max(0.1);
    let rad = f64::to_radians;
    (0..ts.len())
        .map(|i| {
            let win = smooth((ts[i] - p.from) / ease + 1.0) * smooth((p.to - ts[i]) / ease + 1.0);
            let pop = 1.0 + POP * k_hips[i].min(1.5); // the hip pushed out as the knee under it gives
            let heel = rad(p.heel) * (0.75 + 0.5 * k_hips[i].min(1.0));
            let turn = -0.4 * rad(p.yaw) * w_chest[i] + rad(3.2 * p.vary) * drift_turn[i];
            Grooving {
                w: w[i] * win,
                side: p.shift * (w[i] * pop + 0.3 * p.vary * drift_side[i]) * win, // her stance wanders a little
                dip: p.dip * k_hips[i] * win,
                roll: -rad(p.roll) * w_pelvis[i] * pop * win,
                yaw: rad(p.yaw) * w_pelvis[i] * win,
                tilt: -p.still * (p.shift * w_chest[i]).atan2(spine) * win,
                turn: turn * win,
                lean: rad(p.lean) * k_chest[i] * win,
                nod: rad(p.nod) * k_head[i] * win,
                head_tilt: 0.9 * p.still * (p.shift * w_head[i]).atan2(spine) * win,
                heel: [heel * smooth((-w[i] - 0.25) / 0.6) * win, heel * smooth((w[i] - 0.25) / 0.6) * win],
                soft: rad(p.soft) * win,
                win,
            }
        })
        .collect()
}

/// m: a body `rise` lifts more than this is off the ground.
const ALOFT: f64 = 0.02;

/// Where the body is off the ground: inside an `air` span (a table {from, to} or a list of them) or lifted by the `rise` keys.
pub fn aloft(ts: &[f64], air: Option<&Value>, rise: Option<&Value>) -> Result<Vec<bool>> {
    let mut spans = Vec::new();
    let list = match air {
        Some(Value::Array(a)) => &a[..],
        Some(one) => std::slice::from_ref(one),
        None => &[],
    };
    for sp in list.iter().filter_map(Value::as_object).filter(|s| s.contains_key("from") && s.contains_key("to")) {
        spans.push((float_or(sp, "from", 0.0)?, float_or(sp, "to", 0.0)?));
    }
    let lift = eased_keys(ts, rise.unwrap_or(&Value::Null))?;
    Ok(ts.iter().zip(lift).map(|(t, l)| l > ALOFT || spans.iter().any(|(a, b)| a <= t && t <= b)).collect())
}

/// A floor vector turned by `angle` rad, + toward the left (x left, y behind).
fn turned(angle: f64, v: DVec2) -> DVec2 {
    DVec2::from_angle(angle).rotate(v)
}
