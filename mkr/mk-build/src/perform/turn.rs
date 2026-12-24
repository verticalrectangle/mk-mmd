//! Turning round as a person does, not as a statue on a turntable: stepping round on the spot and spinning on a foot or in
//! the air. In the character's frame before its first turn: x its left, y behind.

use super::{side, turned};
use crate::maths::Eased;
use crate::nums::{Table, float, float_or, have, smooth, unknown_keys};
use anyhow::{Result, anyhow, bail};
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use serde_json::{Value, json};
use std::f64::consts::PI;

/// s: the chest turns this far ahead of the hips, and unwinds as they arrive ...
const TURN_LEAD: f64 = 0.05;
/// ... by at most about this much, degrees (the spine's twist).
const CHEST_MAX: f64 = 30.0;
/// m: a stepping foot's lift halfway through its step; how far the hips sink while the feet step (the knees give).
const TURN_LIFT: f64 = 0.045;
const TURN_DIP: f64 = 0.02;
/// The shares of a turn's span: the first foot's step, then the other's ...
const TURN_STEPS: [(f64, f64); 2] = [(0.0, 0.58), (0.42, 1.0)];
/// ... each rolling off and setting down, unmoved, over this share of its step: one foot is always down, and a foot down
/// never slides.
const ROLL: f64 = 0.15;
/// Degrees: a foot turns at most this far from the hips: farther, it swivels on its ankle.
const TWIST_MAX: f64 = 35.0;
const TURN_KEYS: [&str; 7] = ["t", "deg", "dur", "first", "lift", "dip", "move"];
const SPIN_KEYS: [&str; 11] =
    ["from", "to", "deg", "foot", "spot", "windup", "overshoot", "twist", "neck", "whip", "lift"];
/// Degrees: the most `twist` may be (a spine twists 60 at most) and `neck` (85).
const SPIN_TWIST_MAX: f64 = 50.0;
const SPIN_NECK_MAX: f64 = 80.0;
/// s: the hips trail the chest by this much (at most 8 % of the spin).
const SPIN_LAG: f64 = 0.12;
/// s, share of the spin: the wind-up and the settle back each take the shorter of these.
const SPIN_EASE: (f64, f64) = (0.45, 0.2);
/// The head's whip takes at most this share of the turn.
const SPIN_WHIP: f64 = 0.25;
/// Degrees: the head eases into the end of the neck's range, and onto a spot, over this much.
const SPIN_SOFT: f64 = 20.0;
/// s: a spin takes the head from the gaze over this much before it and gives it back after.
const SPIN_OWN: f64 = 0.25;
/// s: on the ground the other foot lifts off, and the heel, over this much as the hips go ...
const SPIN_LIFT: f64 = 0.15;
/// ... and they come down over the last this much, once the body has settled.
const SPIN_LAND: f64 = 0.2;
/// Degrees: on the ground the foot turned on rises onto its toes: the heel this far up.
const RELEVE: f64 = 20.0;
/// The other foot comes this share of the way in toward the one turned on.
const SPIN_TUCK: f64 = 0.5;
/// s: the eyes lead the head, as they lead a gaze.
const EYE_LEAD: f64 = 0.07;

/// The larger of a and b, eased over a band k wide where they meet (exact outside it, never below either).
fn soft_max(a: f64, b: f64, k: f64) -> f64 {
    let x = (k - (a - b).abs()).max(0.0);
    a.max(b) + x * x / (4.0 * k)
}

fn soft_min(a: f64, b: f64, k: f64) -> f64 {
    -soft_max(-a, -b, k)
}

/// A spin of a dancer, not of a figure on a turntable, relative to where she faced before it: angles about the vertical in
/// rad, + toward her left.
struct Spin {
    keys: Eased,
    lag: f64,
    twist: f64,
    neck: f64,
    sign: f64,
    /// Where the head holds, one after the other.
    spots: Vec<f64>,
    whip: f64,
    phases: Phases,
    spot: bool,
}

/// When a spin's parts are: the hips' wind-up, turn and settle, the head's whips, and where the feet start to come down.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Phases {
    pub windup: (f64, f64),
    pub turn: (f64, f64),
    pub settle: (f64, f64),
    pub whips: Vec<f64>,
    pub land: f64,
}

impl Spin {
    /// From `from` she winds up `windup` degrees the other way, turns `deg` and `overshoot` degrees past it, and settles back
    /// by `to` (earlier on the `ground`, so the feet come down on a body at rest), each eased; the chest leads and the hips
    /// trail it, so the spine twists with the speed, by `twist` degrees at most. With `spot` the head holds where she faced
    /// while the neck lets it, `neck` degrees at most, then whips round in `whip` s ahead of the chest, as far ahead as the
    /// neck lets it, onto the next spot (every full turn, then where she ends facing) and holds it as the chest comes round
    /// under it; without, it leads the chest by the speed.
    fn read(sp: &Table, ground: bool, at: &str) -> Result<Spin> {
        let (t0, t1) = span(sp, at)?;
        let n = |k: &str, d: f64| float_or(sp, k, d).map_err(|e| anyhow!("{at}: {e}"));
        let deg = n("deg", 0.0)?;
        let (windup, over) = (n("windup", 20.0)?, n("overshoot", 8.0)?);
        let (twist, neck, whip) = (n("twist", 35.0)?, n("neck", 70.0)?, n("whip", 0.3)?);
        let spot = match sp.get("spot") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(v) => bail!("{at}: spot is true or false, not {}", v.repr()),
        };
        let fits = |x: f64, most: f64| 0.0 < x && x <= most;
        if deg == 0.0
            || windup < 0.0
            || over < 0.0
            || whip <= 0.0
            || !fits(twist, SPIN_TWIST_MAX)
            || !fits(neck, SPIN_NECK_MAX)
        {
            bail!(
                "{at}: deg not 0, windup and overshoot not negative, whip positive, twist within 0..{} and neck within \
                 0..{} degrees",
                g(SPIN_TWIST_MAX),
                g(SPIN_NECK_MAX)
            );
        }
        let lag = SPIN_LAG.min(0.08 * (t1 - t0));
        let end = t1 - lag - if ground { SPIN_LAND } else { 0.0 }; // the chest has settled; the hips a lag later
        let ease = SPIN_EASE.0.min(SPIN_EASE.1 * (end - t0));
        let (up, back) = (if windup != 0.0 { ease } else { 0.0 }, if over != 0.0 { ease } else { 0.0 });
        let turning = end - t0 - up - back;
        if turning < 0.2 {
            let long = g(t1 - t0);
            bail!("{at}: {long} s is too short a spin (from before to, the turn itself 0.2 s at least)");
        }
        let round = deg.abs().to_radians();
        let mut keys = vec![[t0, 0.0]];
        if up != 0.0 {
            keys.push([t0 + up, -windup.to_radians()]);
        }
        keys.push([end - back, round + over.to_radians()]);
        if back != 0.0 {
            keys.push([end, round]);
        }
        let full = (round / (2.0 * PI) + 1e-9).floor() as usize;
        let mut spots: Vec<f64> = (0..=full).map(|k| 2.0 * PI * k as f64).collect();
        if round - spots[full] > 1e-6 {
            spots.push(round);
        }
        let mut out = Spin {
            keys: Eased::new(&keys),
            lag,
            twist: twist.to_radians(),
            neck: neck.to_radians(),
            sign: 1f64.copysign(deg),
            spots,
            whip: whip.min(SPIN_WHIP * turning),
            phases: Phases {
                windup: (t0 + lag, t0 + lag + up),
                turn: (t0 + lag + up, end + lag - back),
                settle: (end + lag - back, end + lag),
                whips: Vec::new(),
                land: t1 - SPIN_LAND,
            },
            spot,
        };
        if spot {
            let grid = np::arange(t0, t1, 0.002);
            let chest: Vec<f64> = grid.iter().map(|t| out.chest(*t)).collect();
            let mut after = t0;
            for k in 0..out.spots.len() - 1 {
                // the head whips as the neck runs out of turn
                let hold = (out.neck - 0.5 * SPIN_SOFT.to_radians()).min(0.5 * (out.spots[k + 1] - out.spots[k]));
                let past = (0..grid.len()).find(|&i| chest[i] - out.spots[k] >= hold && grid[i] >= after);
                let at = past.map_or(after.max(end - back - out.whip), |i| grid[i]);
                out.phases.whips.push(at);
                after = at + out.whip;
            }
        }
        Ok(out)
    }

    fn hips(&self, t: f64) -> f64 {
        self.keys.at(t - self.lag)
    }

    fn chest(&self, t: f64) -> f64 {
        let hips = self.hips(t);
        hips + self.twist * ((self.keys.at(t) - hips) / self.twist).tanh()
    }

    fn head(&self, t: f64) -> f64 {
        let chest = self.chest(t);
        if !self.spot {
            return chest + self.neck * (self.lag * self.keys.rate(t) / self.neck).tanh();
        }
        let soft = SPIN_SOFT.to_radians();
        // the spot, as far as the neck lets the head hold it
        let on = |s: f64| soft_min(soft_max(s, chest - self.neck, soft), chest + self.neck, soft);
        let mut out = on(self.spots[0]);
        for (k, tw) in self.phases.whips.iter().enumerate() {
            let w = smooth((t - tw) / self.whip);
            if w > 0.0 {
                out += w * (on(self.spots[k + 1]) - on(self.spots[k]));
            }
        }
        out
    }
}

/// A spin's (from, to), clip seconds, after checking its keys.
fn span(sp: &Table, at: &str) -> Result<(f64, f64)> {
    if ["from", "to", "deg"].iter().any(|k| !sp.contains_key(*k)) || !unknown_keys(sp, &SPIN_KEYS).is_empty() {
        bail!("{at}: expected {{{}}} with from, to and deg", SPIN_KEYS.join(", "));
    }
    Ok((float_or(sp, "from", 0.0)?, float_or(sp, "to", 0.0)?))
}

/// Seconds a brisk turn on the spot takes: 0.2 s and 0.11 s per 100 degrees (145 degrees: 0.36 s).
pub fn turn_dur(deg: f64) -> f64 {
    0.2 + 0.0011 * deg.abs()
}

/// One foot of a turning body: where its ankle is on the floor (relative to the point turned about, in the frame before the
/// first turn), its lift (m), its turn and its heel's lift about the toes (rad).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Foot {
    pub at: DVec2,
    pub lift: f64,
    pub yaw: f64,
    pub pitch: f64,
}

/// What turning does with a body at a moment.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Turning {
    /// The hips' turn (rad), and the point's travel (m).
    pub yaw: f64,
    pub shift: DVec2,
    /// The chest's lead on top of the turn (rad).
    pub chest: f64,
    /// m: how far the hips sink.
    pub dip: f64,
    /// The hips' shift (m; x its left, y behind).
    pub hips: DVec2,
    /// The head's and the eyes' turn from the hips (rad), and how much a spin has the head (0..1).
    pub look: f64,
    pub eye: f64,
    pub own: f64,
}

/// What the stage knows of a leg.
#[derive(Clone, Copy, Debug, Default)]
pub struct Leg {
    /// The ankle's floor position relative to the point the body turns about; None: that leg has no IK.
    pub foot: Option<DVec2>,
    /// The toe point's floor offset from the ankle, and the ankle's height over it.
    pub toe: Option<DVec3>,
    /// The hip joint from the ankle as she stands.
    pub hip: Option<DVec3>,
}

#[derive(Clone, Debug)]
pub struct TurnPlan {
    pub body: Vec<Turning>,
    pub feet: [Option<Vec<Foot>>; 2],
    /// The least distance between the ankles during the step turns, m (infinity with one foot).
    pub gap: f64,
    /// A report per spin.
    pub spins: Vec<Value>,
}

/// Where a foot stands in the body's frame and its turn.
#[derive(Clone, Copy)]
struct Stance {
    local: DVec2,
    yaw: f64,
}

/// Turning round (`turns`) and spinning (`spins`), one after the other in time order.
///
/// A turn {t, deg, dur, first, lift, dip, move}: from `t` the body turns `deg` degrees toward its left over `dur` seconds,
/// and travels `move` [x, y] metres meanwhile. The chest leads the hips and unwinds as they arrive; the foot `first` steps
/// over the first share of the span and the other foot over the second (by default the order that keeps the feet further
/// apart), each rolling off and setting down and lifted between, set down where the turned (and moved) stance puts it; a
/// foot never turns more than [`TWIST_MAX`] from the hips; the hips sink meanwhile.
///
/// A spin turns the hips, chest, head and eyes as [`spin_curves`] does. One all in the air (`aloft`, per time) turns about
/// the point turned about, the legs going round with the hips. One on the ground turns about the toe point of the foot
/// `foot` (default the side it turns toward): the weight goes over that foot as she winds up, the other foot stays down
/// until the hips set off and then lifts, drawn in under the hips, while the foot turned on rises onto its toes (the body
/// rising with it and the hips coming over them, sinking as far as that leg needs to stay no straighter than it stands), and
/// turns on them with the hips; both come down where the turned stance puts them, the body at rest. `ts` rises.
pub fn turn_plan(
    ts: &[f64],
    turns: &[Value],
    spins: &[Value],
    legs: &[Leg; 2],
    aloft: Option<&[bool]>,
) -> Result<TurnPlan> {
    let n = ts.len();
    let mut out = TurnPlan {
        body: vec![Turning::default(); n],
        feet: legs.map(|l| l.foot.map(|at| vec![Foot { at, ..Default::default() }; n])),
        gap: f64::INFINITY,
        spins: Vec::new(),
    };
    let mut state = legs.map(|l| l.foot.map(|local| Stance { local, yaw: 0.0 }));
    let (mut body, mut shift, mut end) = (0.0, DVec2::ZERO, f64::NEG_INFINITY);
    let start = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let mut events: Vec<(f64, bool, usize, &Value)> =
        turns.iter().enumerate().map(|(i, t)| (start(t, "t"), false, i, t)).collect();
    events.extend(spins.iter().enumerate().map(|(i, s)| (start(s, "from"), true, i, s)));
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let none = Table::new();
    for (_, spinning, i, v) in events {
        let table = v.as_object().unwrap_or(&none);
        let late = |at: &str, t0: f64, end: f64| {
            anyhow!("{at} at {} s starts before the turn before it ends ({} s)", g(t0), g(end))
        };
        if spinning {
            let at = format!("spin {i}");
            let (t0, t1) = span(table, &at)?;
            if t0 < end - 1e-6 {
                return Err(late(&at, t0, end));
            }
            end = t1;
            (body, shift) = spin(ts, table, &at, &mut state, (body, shift), &mut out, aloft, legs)?;
            continue;
        }
        let at = format!("turn {i}");
        if !table.contains_key("t") || !table.contains_key("deg") || !unknown_keys(table, &TURN_KEYS).is_empty() {
            bail!("{at}: expected {{{}}} with t and deg", TURN_KEYS.join(", "));
        }
        let num = |k: &str, d: f64| float_or(table, k, d).map_err(|e| anyhow!("{at}: {e}"));
        let (t0, deg) = (num("t", 0.0)?, num("deg", 0.0)?);
        let th = deg.to_radians();
        let dur = num("dur", turn_dur(deg))?;
        let (lift, dip) = (num("lift", TURN_LIFT)?, num("dip", TURN_DIP)?);
        let go = match table.get("move").map(|m| m.as_array().map(Vec::as_slice)) {
            None => Some(DVec2::ZERO),
            Some(Some([x, y])) => Some(DVec2::new(float(x)?, float(y)?)),
            Some(_) => None,
        };
        let Some(go) = go.filter(|_| dur > 0.0 && lift >= 0.0 && dip >= 0.0) else {
            bail!("{at}: dur must be positive, lift and dip not negative, move [x, y] metres");
        };
        if t0 < end - 1e-6 {
            return Err(late(&at, t0, end));
        }
        end = t0 + dur;
        let lead = TURN_LEAD.min(dur / 3.0);
        let from = ts.partition_point(|t| *t < t0);
        let chest_max = CHEST_MAX.to_radians();
        for (b, t) in out.body[from..].iter_mut().zip(&ts[from..]) {
            let w = smooth((t - t0 - lead) / (dur - lead));
            b.yaw = body + th * w;
            b.shift = shift + w * go;
            let ahead = th * (smooth((t - t0) / (dur - lead)) - w);
            b.chest = chest_max * (ahead / chest_max).tanh();
            b.dip += dip * (PI * ((t - t0) / dur).clamp(0.0, 1.0)).sin();
        }
        let most = TWIST_MAX.to_radians();
        // the feet from the turn's start on, with the foot `first` stepping first
        let steps = |first: usize| -> [Option<Vec<Foot>>; 2] {
            std::array::from_fn(|s| {
                let st = state[s]?;
                let (k0, k1) = TURN_STEPS[(s != first) as usize];
                let (s0, s1) = (t0 + k0 * dur, t0 + k1 * dur);
                let one = |(t, b): (&f64, &Turning)| {
                    let u = ((t - s0) / (s1 - s0)).clamp(0.0, 1.0);
                    let w = smooth((u - ROLL) / (1.0 - 2.0 * ROLL)); // its way, off the ground
                    let want = if *t < s0 { st.yaw } else { st.yaw + (body + th - st.yaw) * w };
                    Foot {
                        at: shift + w * go + turned(body + th * w, st.local),
                        lift: if w > 0.0 && w < 1.0 { lift * (PI * w).sin() } else { 0.0 },
                        yaw: want.clamp(b.yaw - most, b.yaw + most),
                        pitch: 0.0,
                    }
                };
                Some(ts[from..].iter().zip(&out.body[from..]).map(one).collect())
            })
        };
        let gap = |got: &[Option<Vec<Foot>>; 2]| match got {
            [Some(l), Some(r)] => l.iter().zip(r).map(|(l, r)| (l.at - r.at).length()).fold(f64::INFINITY, f64::min),
            _ => f64::INFINITY,
        };
        let got = match table.get("first") {
            Some(v) => steps(side(v, &format!("{at} first"))?),
            None => {
                let (l, r) = (steps(0), steps(1)); // the order that keeps the feet furthest apart
                if gap(&r) > gap(&l) { r } else { l }
            }
        };
        out.gap = out.gap.min(gap(&got));
        for (s, feet) in got.into_iter().enumerate() {
            if let (Some(feet), Some(all), Some(st)) = (feet, &mut out.feet[s], &mut state[s]) {
                for (f, to) in feet.into_iter().zip(&mut all[from..]) {
                    *to = Foot { pitch: to.pitch, ..f };
                }
                st.yaw = body + th;
            }
        }
        (body, shift) = (body + th, shift + go);
    }
    Ok(out)
}

/// [`turn_plan`]'s spin, from the body's turn and the point turned about (its feet in `state`): keys `out` from its start on
/// and gives the turn and the point after it.
#[allow(clippy::too_many_arguments)]
fn spin(
    ts: &[f64],
    sp: &Table,
    at: &str,
    state: &mut [Option<Stance>; 2],
    (body, shift): (f64, DVec2),
    out: &mut TurnPlan,
    aloft: Option<&[bool]>,
    legs: &[Leg; 2],
) -> Result<(f64, DVec2)> {
    let (t0, t1) = span(sp, at)?;
    let from = ts.partition_point(|t| *t < t0);
    let inside = from..ts.partition_point(|t| *t <= t1).max(from);
    let high = |all: &[bool]| (all[inside.clone()].iter().any(|a| *a), all[inside.clone()].iter().all(|a| *a));
    let (some, up) = aloft.map_or((false, false), high);
    let up = up && some;
    if some && !up {
        let (a, b) = (g(t0), g(t1));
        bail!("{at} ({a}-{b} s) is partly in the air: a spin turns all in the air or all on the ground");
    }
    let spin = Spin::read(sp, !up, at)?;
    let deg = float(&sp["deg"])?;
    let turn = deg.to_radians();
    let (mut twist, mut neck) = (0.0f64, 0.0f64);
    let mut hips = Vec::with_capacity(ts.len() - from);
    for (i, &t) in ts.iter().enumerate() {
        let (h, c, l) = (spin.hips(t), spin.chest(t), spin.head(t));
        (twist, neck) = (twist.max((c - h).abs()), neck.max((l - c).abs()));
        let b = &mut out.body[i];
        b.own = b.own.max(smooth((t - t0) / SPIN_OWN + 1.0) * (1.0 - smooth((t - t1) / SPIN_OWN)));
        if i >= from {
            hips.push(spin.sign * h);
            b.yaw = body + spin.sign * h;
            b.chest = spin.sign * (c - h);
            b.look = spin.sign * (l - h);
            b.eye = spin.sign * (spin.head(t + EYE_LEAD) - h);
        }
    }
    let round = |v: f64, n: usize| np::py_round(v, n);
    let whips: Vec<f64> = spin.phases.whips.iter().map(|t| round(*t, 3)).collect();
    let mut info = json!({"from": t0, "to": t1, "deg": deg, "air": up, "foot": null, "whips": whips,
                          "twist_deg": round(twist.to_degrees(), 1), "neck_deg": round(neck.to_degrees(), 1)});
    if up {
        // the legs go round with the hips
        if sp.contains_key("foot") {
            bail!("{at}: foot: she is in the air all through it, with no foot on the ground to turn on");
        }
        out.spins.push(info);
        for (feet, st) in out.feet.iter_mut().zip(state) {
            if let (Some(feet), Some(st)) = (feet, st) {
                for (f, h) in feet[from..].iter_mut().zip(&hips) {
                    *f = Foot { at: shift + turned(body + h, st.local), yaw: body + h, ..Default::default() };
                }
                st.yaw = body + turn;
            }
        }
        return Ok((body + turn, shift));
    }
    let sup = match have(sp, "foot") {
        Some(v) => side(v, &format!("{at} foot"))?,
        None => (turn <= 0.0) as usize,
    };
    let lift = float_or(sp, "lift", 0.1)?;
    let Some(stand) = state[sup].filter(|_| lift >= 0.0) else {
        let foot = super::SIDES[sup];
        bail!(
            "{at}: on the ground she turns on a foot, here {foot} (its leg IK), and lifts the other `lift` m, not negative"
        );
    };
    info["foot"] = super::SIDES[sup].into();
    out.spins.push(info);
    let (t_off, t_land) = (spin.phases.turn.0, spin.phases.land);
    let local = stand.local;
    let toe_off = legs[sup].toe.unwrap_or(DVec3::ZERO);
    let (tip, rise) = (toe_off.truncate(), toe_off.z);
    let toe = local + tip; // the point she turns on, in the body's frame ...
    let pivot = shift + turned(body, toe); // ... and on the floor: it never moves
    let long = tip.length(); // the toe point to the ankle
    let (heel, releve) = if long > 1e-9 { (-tip / long, RELEVE.to_radians()) } else { (DVec2::ZERO, 0.0) };
    let step = |t: f64| {
        let (rising, coming) = (smooth((t - t_off) / SPIN_LIFT), smooth((t - t_land) / SPIN_LAND));
        (rising, coming, releve * rising * (1.0 - coming)) // up on its toes
    };
    for (k, h) in hips.iter().enumerate() {
        let (i, t) = (from + k, ts[from + k]);
        let (rising, coming, pitch) = step(t);
        let root = pivot - turned(body + h, toe);
        let (sin, cos) = pitch.sin_cos();
        let back = long * cos - rise * sin; // the ankle behind the toe point, and over it
        let over = long * sin + rise * cos;
        let swivel = h * rising; // flat on the floor until the heel rises, then round
        if let Some(feet) = &mut out.feet[sup] {
            feet[i] = Foot {
                at: pivot + turned(body + swivel, back * heel),
                lift: over - rise,
                yaw: body + swivel,
                pitch,
            };
        }
        let b = &mut out.body[i];
        b.shift = root;
        b.dip -= over - rise; // the body rises with the heel
        let weight = smooth((t - t0) / (t_off - t0).max(1e-6)) * (1.0 - coming);
        b.hips += DVec2::new(toe.x * weight, toe.y * rising * (1.0 - coming)); // over the foot, then its toes
        if let Some(hip) = legs[sup].hip {
            // that leg no straighter than it stands: the hips sink
            let ankle = toe + turned(swivel - h, back * heel); // both in the body's frame
            let flat = (local + hip.truncate() + b.hips - ankle).length();
            b.dip += (hip.z - (hip.length_squared() - flat * flat).max(0.0).sqrt()).max(0.0);
        }
    }
    let other = 1 - sup;
    if let (Some(st), Some(feet)) = (state[other], &mut out.feet[other]) {
        let own = st.local;
        let tuck = own + DVec2::new(SPIN_TUCK * (local.x - own.x), toe.y); // in under the hips
        let planted = shift + turned(body, own);
        for (k, h) in hips.iter().enumerate() {
            let (i, t) = (from + k, ts[from + k]);
            let (u_off, u_on) = ((t - t_off) / SPIN_LIFT, (t - t_land) / SPIN_LAND);
            let way = |u: f64| smooth((u - ROLL) / (1.0 - 2.0 * ROLL)); // off the ground
            let (off, on) = (way(u_off), way(u_on));
            let root = pivot - turned(body + h, toe);
            let carried = root + turned(body + h, tuck + on * (own - tuck));
            feet[i] = Foot {
                at: planted + off * (carried - planted),
                lift: lift * smooth(u_off) * (1.0 - smooth(u_on)),
                yaw: body + off * h,
                pitch: 0.0,
            };
        }
    }
    for st in state.iter_mut().flatten() {
        st.yaw = body + turn;
    }
    Ok((body + turn, pivot - turned(body + turn, toe)))
}
