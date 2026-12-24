//! A body in the air: its legs tucked and kicking (a jump, a blast, a float) and its turns about its hips. The character's
//! axes: x its left, y behind, z up.

use super::side;
use crate::nums::{Table, float, float_or, floats, have, int, smooth, unknown_keys};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, g};
use mk_base::rng::PyRandom;
use serde_json::{Value, json};
use std::f64::consts::PI;

const AIR_KEYS: [&str; 11] =
    ["from", "to", "tuck", "back", "first", "share", "lag", "rise", "extend", "point", "kicks"];
const KICKS_KEYS: [&str; 10] =
    ["knee", "hip", "foot", "period", "every", "wander", "seed", "ease", "beats", "timeline"];
/// Cycles: a kicking thigh swings ahead of its knee (a wave down the leg, not a piston) ...
const KICK_HIP_LEAD: f64 = 0.15;
/// ... and the foot points after the knee has straightened, trailing it.
const KICK_FOOT_LAG: f64 = 0.1;
/// Cycles per unit of `wander`: how far the legs drift from taking turns exactly.
const KICK_DRIFT: f64 = 0.2;
/// More, and a leg drifting from its turn could kick backward for a moment.
const WANDER_MAX: f64 = 0.6;
/// Degrees: the straightest a kicking knee gets: from a straight tuck the kicks bend it first.
const KICK_KNEE_MIN: f64 = 5.0;
/// (period in leg cycles, weight): the wander's slow sines.
const WOBBLE: [(f64, f64); 3] = [(1.618, 0.5), (2.718, 0.3), (4.236, 0.2)];

/// A leg as the kicks need it: its hip joint from the ankle's place at the base pose, its thigh's and shin's lengths.
#[derive(Clone, Copy, Debug)]
pub struct LegBones {
    pub hip: DVec3,
    pub thigh: f64,
    pub shin: f64,
}

/// A leg in the air per time: its ankle's offset (m) and the toes' pitch down (rad).
#[derive(Clone, Debug, Default)]
pub struct AirLeg {
    pub offset: Vec<DVec3>,
    pub pitch: Vec<f64>,
}

/// The legs of a body in the air: each span {from, to, tuck, back, first, share, lag, rise, extend, point, kicks} runs from
/// take-off to landing. Over `rise` s the feet come up toward the hips by `tuck` metres and back by `back`, the foot
/// `first` ahead and the other `lag` s later, by `share` of it; the toes point down by `point` degrees; over the last
/// `extend` s the legs reach down again, so the feet are back under the hips at the landing. `kicks` (true or a table:
/// [`air_kicks`]) kicks the tucked legs lazily while they hold; it needs `legs`. Gives the left leg, the right, and a report
/// per span that kicks; overlapping spans take the larger tuck and add their kicks.
pub fn air_plan(ts: &[f64], spans: &[Value], legs: Option<&[LegBones; 2]>) -> Result<([AirLeg; 2], Vec<Value>)> {
    let n = ts.len();
    let still = || AirLeg { offset: vec![DVec3::ZERO; n], pitch: vec![0.0; n] };
    let (mut out, mut kicked) = ([still(), still()], [still(), still()]);
    let mut reports = Vec::new();
    let none = Table::new();
    for (i, sp) in spans.iter().enumerate() {
        let at = format!("air {i}");
        let sp = sp.as_object().unwrap_or(&none);
        if !sp.contains_key("from") || !sp.contains_key("to") || !unknown_keys(sp, &AIR_KEYS).is_empty() {
            bail!("{at}: expected {{{}}} with from and to", AIR_KEYS.join(", "));
        }
        let num = |k: &str, d: f64| float_or(sp, k, d).map_err(|e| anyhow!("{at}: {e}"));
        let (t0, t1) = (num("from", 0.0)?, num("to", 0.0)?);
        let first = sp.get("first").map_or(Ok(0), |v| side(v, &format!("{at} first")))?;
        let (rise, extend) = (num("rise", 0.14)?, num("extend", 0.22)?);
        let (share, lag) = (num("share", 0.7)?, num("lag", 0.06)?);
        let (tuck, back, point) = (num("tuck", 0.24)?, num("back", 0.10)?, num("point", 30.0)?);
        if t1 <= t0 || rise <= 0.0 || extend <= 0.0 || lag < 0.0 || !(0.0..=1.0).contains(&share) {
            bail!("{at}: from before to, rise and extend positive, lag not negative, share within 0..1");
        }
        let mut tucked = [DVec3::ZERO; 2];
        for (s, leg) in out.iter_mut().enumerate() {
            let (k, late) = if s == first { (1.0, 0.0) } else { (share, lag) };
            tucked[s] = DVec3::new(0.0, back * k, tuck * k);
            for (i, t) in ts.iter().enumerate() {
                let down = 1.0 - smooth((t - (t1 - extend)) / extend);
                let e = smooth((t - t0 - late) / rise) * down * k;
                let (v, had) = (DVec3::new(0.0, back * e, tuck * e), leg.offset[i]);
                leg.offset[i] = DVec3::select(v.abs().cmpgt(had.abs()), v, had);
                leg.pitch[i] = leg.pitch[i].max(point.to_radians() * e);
            }
        }
        if let Some(kicks) = kicks_spec(sp.get("kicks"), &format!("{at} kicks"))? {
            let Some(legs) = legs else {
                bail!("{at} kicks: the legs (hip joints, thigh and shin lengths) are needed to kick");
            };
            let span = (t0 + rise + lag, t1 - extend);
            let (got, report) = air_kicks(ts, span, &kicks, legs, &tucked, first, &format!("{at} kicks"))?;
            for (sum, leg) in kicked.iter_mut().zip(got) {
                sum.offset.iter_mut().zip(leg.offset).for_each(|(a, b)| *a += b);
                sum.pitch.iter_mut().zip(leg.pitch).for_each(|(a, b)| *a += b);
            }
            reports.push(report);
        }
    }
    for (leg, kick) in out.iter_mut().zip(kicked) {
        leg.offset.iter_mut().zip(kick.offset).for_each(|(a, b)| *a += b);
        leg.pitch.iter_mut().zip(kick.pitch).for_each(|(a, b)| *a += b);
    }
    Ok((out, reports))
}

/// An air span's `kicks`: None when it is missing or false, the defaults for true, else the table, checked.
pub fn kicks_spec(v: Option<&Value>, at: &str) -> Result<Option<Table>> {
    match v {
        None | Some(Value::Null | Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => Ok(Some(Table::new())),
        Some(Value::Object(t)) if unknown_keys(t, &KICKS_KEYS).is_empty() => Ok(Some(t.clone())),
        Some(v) => bail!("{at}: true or {{{}}}, not {}", KICKS_KEYS.join(", "), v.repr()),
    }
}

/// Every `every`-th of `beats`, counted from the beat nearest the first downbeat (from the first beat without downbeats):
/// where a float's kicks land, on the strong beats of the bar.
pub fn kick_beats(beats: &[f64], downbeats: &[f64], every: i64) -> Result<Vec<f64>> {
    if every < 1 {
        bail!("kicks every {every} beats: a count of beats, 1 or more");
    }
    let mut bs = beats.to_vec();
    bs.sort_by(f64::total_cmp);
    let near = |d: f64| (0..bs.len()).fold(0, |b, i| if (bs[i] - d).abs() < (bs[b] - d).abs() { i } else { b });
    let from = downbeats.first().map_or(0, |d| if bs.is_empty() { 0 } else { near(*d) });
    Ok(bs.iter().enumerate().filter(|(i, _)| i.abs_diff(from) % every as usize == 0).map(|b| *b.1).collect())
}

/// (the thigh's angle forward of straight down, the knee's bend), radians, of a leg whose ankle is `forward` and `up` metres
/// from its hip joint, the knee bending backward; a point out of reach straightens it.
pub fn leg_angles(forward: f64, up: f64, thigh: f64, shin: f64) -> (f64, f64) {
    let d = forward.hypot(up).min(thigh + shin);
    let knee = ((d * d - thigh * thigh - shin * shin) / (2.0 * thigh * shin)).clamp(-1.0, 1.0).acos();
    (forward.atan2(-up) + (shin * knee.sin()).atan2(thigh + shin * knee.cos()), knee)
}

/// The ankle (forward, up) from the hip joint of a leg whose thigh is `phi` forward of straight down and whose knee is bent
/// `knee`: the inverse of [`leg_angles`].
pub fn leg_ankle(phi: f64, knee: f64, thigh: f64, shin: f64) -> (f64, f64) {
    let ((s, c), (sk, ck)) = (phi.sin_cos(), (phi - knee).sin_cos());
    (thigh * s + shin * sk, -thigh * c - shin * ck)
}

/// A slow irregular signal within -1..1: periods in units of `cycle` seconds.
fn wobble(t: f64, cycle: f64, phases: &[f64; 3]) -> f64 {
    WOBBLE.iter().zip(phases).map(|((r, c), p)| c * (2.0 * PI * t / (cycle * r) + p).sin()).sum()
}

/// An antiderivative of [`wobble`] over time.
fn wobble_area(t: f64, cycle: f64, phases: &[f64; 3]) -> f64 {
    let one = |((r, c), p): (&(f64, f64), &f64)| -c * cycle * r / (2.0 * PI) * (2.0 * PI * t / (cycle * r) + p).cos();
    WOBBLE.iter().zip(phases).map(one).sum()
}

/// Lazy kicks of legs floating in the air (treading water, dangling weightless) from t0 (both legs tucked) to t1 (they set off
/// to reach down for the landing). The legs take turns: each knee straightens and bends again by `knee` degrees either side
/// of its tucked bend, the thigh swinging `hip` degrees a little ahead of it and the foot pointing and flexing by `foot`
/// degrees a little after it, so each kick runs down the leg. A leg kicks every `period` s, the foot `first` first; with
/// `beats` its knee is straightest on every `every`-th of them at or after t0 instead. `wander` makes them irregular,
/// smoothly and seeded: each kick's size and, off the beats, its pace vary by up to that share, the legs drifting a little
/// from taking turns exactly. The kicks ease in over `ease` s and out. A knee never straightens past [`KICK_KNEE_MIN`]: from
/// a tuck too straight for its kick it bends further on average.
///
/// `tucked` are the ankles' air offsets while the legs hold; the bends are turned into ankle positions in each leg's side-on
/// plane, which the leg IK bends back into them. Gives the offsets and pitches on top of the air's, and a report.
#[allow(clippy::too_many_arguments)]
pub fn air_kicks(
    ts: &[f64],
    (t0, t1): (f64, f64),
    spec: &Table,
    legs: &[LegBones; 2],
    tucked: &[DVec3; 2],
    first: usize,
    at: &str,
) -> Result<([AirLeg; 2], Value)> {
    let num = |k: &str, d: f64| float_or(spec, k, d).map_err(|e| anyhow!("{at}: {e}"));
    let (knee, hip, foot) =
        (num("knee", 10.0)?.to_radians(), num("hip", 2.0)?.to_radians(), num("foot", 15.0)?.to_radians());
    let (period, wander, ease) = (num("period", 3.0)?, num("wander", 0.3)?, num("ease", 1.0)?);
    let every = spec.get("every").map_or(Ok(0), int)?;
    if knee.min(hip).min(foot) < 0.0
        || period <= 0.0
        || ease <= 0.0
        || every < 0
        || !(0.0..=WANDER_MAX).contains(&wander)
    {
        bail!(
            "{at}: knee, hip and foot not negative, period and ease positive, every a count of beats, wander within 0..{}",
            g(WANDER_MAX)
        );
    }
    let n = ts.len();
    let mut out = [0, 1].map(|_| AirLeg { offset: vec![DVec3::ZERO; n], pitch: vec![0.0; n] });
    let mut report = json!({"from": py_round(t0, 3), "to": py_round(t1, 3)});
    if t1 <= t0 {
        report["kicks"] = json!({"L": 0, "R": 0});
        return Ok((out, report));
    }
    let ease = ease.min(0.5 * (t1 - t0));
    let w: Vec<f64> =
        ts.iter().map(|t| smooth((t - t0) / ease) * (1.0 - smooth((t - (t1 - ease)) / ease))).collect();
    let mut rnd = PyRandom::new(spec.get("seed").map_or(Ok(0), int)?);
    let [pace, drifts, left, right]: [[f64; 3]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| rnd.uniform(0.0, 2.0 * PI)));
    // where the legs are in their turns, in half cycles, and how far the second leg drifts from its own
    let (turns, drift, cycle): (Vec<f64>, Vec<f64>, f64);
    if let Some(beats) = have(spec, "beats") {
        let mut lands = floats(beats).map_err(|_| anyhow!("{at}: beats = [t, ...], clip seconds, not {}", beats.repr()))?;
        lands.sort_by(f64::total_cmp);
        lands.dedup();
        let lands: Vec<f64> = lands.into_iter().filter(|t| *t >= t0 - 1e-9).step_by(every.max(1) as usize).collect();
        if lands.len() < 2 || lands[1] > t1 {
            bail!("{at}: fewer than two beats to kick on between {} and {} s", g(t0), g(t1));
        }
        let last = lands.len() - 1;
        let count: Vec<f64> = (0..=last).map(|i| i as f64).collect();
        turns = ts
            .iter()
            .map(|&t| {
                if t < lands[0] {
                    (t - lands[0]) / (lands[1] - lands[0])
                } else if t > lands[last] {
                    last as f64 + (t - lands[last]) / (lands[last] - lands[last - 1])
                } else {
                    np::interp1(t, &lands, &count)
                }
            })
            .collect();
        let gaps: Vec<f64> = lands.windows(2).map(|l| l[1] - l[0]).collect();
        cycle = 2.0 * np::mean(&gaps);
        drift = vec![0.0; n];
        report["on"] = "beats".into();
    } else if every != 0 {
        bail!("{at}: every {every} beats needs the beats (a timeline's, see kick_beats)");
    } else {
        cycle = period;
        let area = wobble_area(t0, period, &pace);
        turns = ts
            .iter()
            .map(|&t| -0.5 + 2.0 / period * (t - t0 + wander * (wobble_area(t, period, &pace) - area)))
            .collect();
        drift = ts.iter().map(|&t| 2.0 * PI * KICK_DRIFT * wander * wobble(t, period, &drifts)).collect();
        report["on"] = "period".into();
    }
    report["cycle_s"] = py_round(cycle, 3).into();
    for key in ["kicks", "landings", "tuck_knee_deg", "knee_deg", "foot_mm"] {
        report[key] = json!({});
    }
    let least = KICK_KNEE_MIN.to_radians();
    for (s, (leg, phases)) in out.iter_mut().zip([left, right]).enumerate() {
        let name = super::SIDES[s];
        let LegBones { hip: joint, thigh, shin } = legs[s];
        // the tucked ankle from the hip
        let (phi, bend) = leg_angles(joint.y - tucked[s].y, tucked[s].z - joint.z, thigh, shin);
        let (f0, u0) = leg_ankle(phi, bend, thigh, shin);
        let more = (knee * (1.0 + wander) + least - bend).max(0.0);
        let (mut landings, mut far, mut before) = (Vec::new(), 0.0f64, f64::INFINITY);
        let mut knees = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, &t) in ts.iter().enumerate() {
            let th = if s == first { PI * turns[i] } else { PI * (turns[i] - 1.0) + drift[i] };
            let amp = w[i] * (1.0 + wander * wobble(t, cycle, &phases));
            let dk = -knee * amp * th.cos() + w[i] * more;
            let dh = hip * amp * (th + 2.0 * PI * KICK_HIP_LEAD).cos();
            let dr = foot * amp * (th - 2.0 * PI * KICK_FOOT_LAG).cos();
            let (f1, u1) = leg_ankle(phi + dh, bend + dk, thigh, shin);
            leg.offset[i] = DVec3::new(0.0, f0 - f1, u1 - u0);
            leg.pitch[i] = dk - dh + dr; // the shin's turn back, and the foot's own on it
            far = far.max(leg.offset[i].length());
            let turn = (th / (2.0 * PI)).floor();
            if turn > before && w[i] >= 0.5 {
                landings.push(py_round(t, 2));
            }
            before = turn;
            if w[i] > 0.0 {
                knees = (knees.0.min(dk), knees.1.max(dk));
            }
        }
        let deg = |x: f64| py_round((bend + x).to_degrees(), 1);
        report["kicks"][name] = landings.len().into();
        report["landings"][name] = landings.into();
        report["tuck_knee_deg"][name] = deg(0.0).into();
        report["knee_deg"][name] =
            if knees.0.is_finite() { json!([deg(knees.0), deg(knees.1)]) } else { json!([deg(0.0), deg(0.0)]) };
        report["foot_mm"][name] = py_round(far * 1000.0, 1).into();
    }
    Ok((out, report))
}

/// The axes a body tumbles about: its left axis (heels over head), its forward axis and its long axis (turning over), each
/// as the turns before it left her.
pub const TUMBLE_AXES: [&str; 3] = ["flip", "cartwheel", "twist"];
const TUMBLE_KEYS: [&str; 4] = ["from", "to", "deg", "axis"];

/// Turns of the whole body in the air about its hips: each {from, to, deg, axis} turns it `deg` degrees over from..to, eased
/// in and out, about its left axis (`flip`; + head forward), its forward axis (`cartwheel`; + toward its left) or its long
/// axis (`twist`; + its front toward its left), the turns adding up and holding after. The three angles (rad) per time;
/// [`tumble_rotation`] composes them.
pub fn tumble_plan(ts: &[f64], tumbles: &[Value]) -> Result<Vec<[f64; 3]>> {
    let mut out = vec![[0.0; 3]; ts.len()];
    let mut end = [f64::NEG_INFINITY; 3];
    let start = |v: &&Value| v.get("from").and_then(Value::as_f64).unwrap_or(0.0);
    let mut order: Vec<&Value> = tumbles.iter().collect();
    order.sort_by(|a, b| start(a).total_cmp(&start(b)));
    let none = Table::new();
    for (i, tb) in order.into_iter().enumerate() {
        let tb = tb.as_object().unwrap_or(&none);
        if ["from", "to", "deg"].iter().any(|k| !tb.contains_key(*k)) || !unknown_keys(tb, &TUMBLE_KEYS).is_empty() {
            bail!("tumble {i}: expected {{{}}} with from, to and deg", TUMBLE_KEYS.join(", "));
        }
        let axis = match tb.get("axis") {
            None => 0,
            Some(v) => TUMBLE_AXES.iter().position(|a| v == a).ok_or_else(|| {
                anyhow!("tumble {i}: axis is \"flip\", \"cartwheel\" or \"twist\", not {}", v.repr())
            })?,
        };
        let (t0, t1) = (float(&tb["from"])?, float(&tb["to"])?);
        if t1 <= t0 {
            bail!("tumble {i}: from before to");
        }
        if t0 < end[axis] - 1e-6 {
            let (t0, end) = (g(t0), g(end[axis]));
            bail!("tumble {i} at {t0} s starts before the {} before it ends ({end} s)", TUMBLE_AXES[axis]);
        }
        end[axis] = t1;
        let deg = float(&tb["deg"])?.to_radians();
        for (o, t) in out.iter_mut().zip(ts) {
            o[axis] += deg * smooth((t - t0) / (t1 - t0));
        }
    }
    Ok(out)
}

/// The body's turn in its own rest frame from [`tumble_plan`]'s angles: the flip about its left axis, then the cartwheel about
/// its forward axis as the flip left it, then the twist about its long axis as both left it. Flipped onto her back (flip
/// -90), a cartwheel turns her flat about the vertical and a twist of 180 rolls her over onto her front.
pub fn tumble_rotation([flip, cartwheel, twist]: [f64; 3]) -> DMat3 {
    DMat3::from_rotation_x(flip) * DMat3::from_rotation_y(cartwheel) * DMat3::from_rotation_z(twist)
}
