//! Keys pressed by a hand's fingers (docs/design.md: Hands, `presses`): a typist's or a player's fingertips going down
//! on the keys they rest on and back up, each ON the step that holds its moment, so a picture drawn a few times a second
//! still shows every press. The pose stage keys the fingers from [`finger_keys`]. Grade A.
//!
//! `presses = {down = [[finger, t, until], ...], depth = 0.008, deg, steps = {fps = 12, from = 0.0}}` on a hand table:
//! `finger` one of [`FINGERS`], `t` and `until` clip seconds (the finger goes down at `t` and comes back up at `until`);
//! `depth` metres a pressed fingertip goes toward the palm's side, straight (neither toward the wrist nor away:
//! [`press_curls`] solves the knuckle's and the middle joint's turns for it from the finger's own lengths, the last joint
//! following the middle one); `deg` instead gives the extra curl of the three joints outright ([a, b, c] for every
//! finger, or {finger: [a, b, c]}); the thumb, whose bend does not go toward the palm's side, takes [`DEG_THUMB`] unless
//! `deg` names it; `steps` the grid the presses land on (the `[[stepped]]` window's).

use crate::fingers::{FINGERS, THUMB, THUMBS, curls, thumb_mode};
use crate::nums::{Table, float, have, unknown_keys};
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::{Repr, g};
use mk_base::tween::pow;
use serde_json::Value;

const KEYS: [&str; 4] = ["down", "depth", "deg", "steps"];
/// Degrees a pressed thumb's joints curl further.
pub const DEG_THUMB: [f64; 3] = [8.0, 12.0, 10.0];
/// Metres: a key's travel and the hover above it.
pub const DEPTH: f64 = 0.008;
/// The last joint bends this share of the middle one's change (the tendons couple them).
const COUPLE: f64 = 0.67;
/// A finger's three bones (metres) when the hand gives none.
pub const LENGTHS: [f64; 3] = [0.045, 0.026, 0.022];
const FPS: f64 = 12.0;
const EPS: f64 = 1e-6;

/// One finger going down at `t` and up at `until` (clip seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Press {
    pub finger: usize,
    pub t: f64,
    pub until: f64,
}

/// A `presses` table read: the presses by time, the curls given outright, the depth, the grid of steps.
#[derive(Clone, Debug, PartialEq)]
pub struct Presses {
    pub down: Vec<Press>,
    pub deg: [Option<[f64; 3]>; 5],
    pub depth: f64,
    pub fps: f64,
    pub from: f64,
}

/// A hand's shape: every finger's three curls in degrees, and the spread of its table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub curls: [[f64; 3]; 5],
    pub spread: f64,
}

/// A number as Python takes one (true and false count).
fn number(v: &Value) -> Option<f64> {
    if v.is_number() || v.is_boolean() { float(v).ok() } else { None }
}

fn triple(v: &Value, at: &str) -> Result<[f64; 3]> {
    v.as_array()
        .and_then(|l| l.iter().map(number).collect::<Option<Vec<_>>>())
        .and_then(|l| l.try_into().ok())
        .ok_or_else(|| anyhow!("{at}: expected [a, b, c] degrees"))
}

/// The place of `name` in [`FINGERS`].
fn finger(name: &Value, at: &str) -> Result<usize> {
    let place = name.as_str().and_then(|n| FINGERS.iter().position(|f| *f == n));
    place.ok_or_else(|| anyhow!("{at}: unknown finger {} (known: {})", name.repr(), FINGERS.join(", ")))
}

/// Reads a `presses` table; `at` names it in an error.
pub fn normalize(spec: &Value, at: &str) -> Result<Presses> {
    let Value::Object(spec) = spec else { bail!("{at}: expected a table {{down, deg, steps}}") };
    if let Some(bad) = unknown_keys(spec, &KEYS).first() {
        bail!("{at}: unknown key {} (known: {})", bad.repr(), KEYS.join(", "));
    }
    let mut deg = [None; 5];
    deg[THUMB] = Some(DEG_THUMB);
    match have(spec, "deg") {
        None => {}
        Some(Value::Object(d)) => {
            for (name, v) in d {
                let f = finger(&Value::from(name.as_str()), &format!("{at}.deg"))?;
                deg[f] = Some(triple(v, &format!("{at}.deg.{name}"))?);
            }
        }
        Some(d) => deg = [Some(triple(d, &format!("{at}.deg"))?); 5],
    }
    let depth = spec.get("depth").map_or(Some(DEPTH), number).filter(|d| 0.0 < *d && *d < 0.05);
    let Some(depth) = depth else { bail!("{at}.depth: metres, above 0 and under 0.05") };
    let none = Table::new();
    let steps = match spec.get("steps").filter(|s| crate::nums::truthy(s)) {
        None => &none,
        Some(Value::Object(s)) if unknown_keys(s, &["fps", "from"]).is_empty() => s,
        Some(_) => bail!("{at}.steps: expected {{fps, from}}"),
    };
    let fps = steps.get("fps").map_or(Ok(FPS), float)?;
    let from = steps.get("from").map_or(Ok(0.0), float)?;
    if fps <= 0.0 {
        bail!("{at}.steps.fps: must be above 0");
    }
    let mut down = Vec::new();
    for (i, e) in have(spec, "down").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let Some([f, a, b]) = e.as_array().map(Vec::as_slice) else {
            bail!("{at}.down[{i}]: expected [finger, t, until]");
        };
        let finger = finger(f, &format!("{at}.down[{i}]"))?;
        let (t, until) = (float(a)?, float(b)?);
        if !(until > t) {
            bail!("{at}.down[{i}]: the release ({}) must come after the press ({})", g(until), g(t));
        }
        down.push(Press { finger, t, until });
    }
    down.sort_by(|a, b| a.t.total_cmp(&b.t).then_with(|| FINGERS[a.finger].cmp(FINGERS[b.finger])));
    Ok(Presses { down, deg, depth, fps, from })
}

/// The fingertip in the finger's own plane from its knuckle: x along the straight finger, y toward the palm's side.
fn tip(lengths: &[f64; 3], curls: [f64; 3]) -> (f64, f64) {
    let (mut x, mut y, mut th) = (0.0, 0.0, 0.0f64);
    for (l, d) in lengths.iter().zip(curls) {
        th += d.to_radians();
        x += l * th.cos();
        y += l * th.sin();
    }
    (x, y)
}

/// Degrees a finger's three joints turn, from its curls, to bring its tip `depth` metres toward the palm's side and no
/// nearer the wrist or further: the knuckle and the middle joint solved (Newton steps of at most 5 degrees on the
/// two-by-two Jacobian), the last joint following the middle one. A finger nearly straight cannot keep its reach exactly
/// (its middle joint runs out of bend to give back): it gets as near as its joints allow, a little short and a
/// millimetre back.
pub fn press_curls(curls: [f64; 3], lengths: &[f64; 3], depth: f64) -> [f64; 3] {
    let [a0, b0, c0] = curls;
    let (x0, y0) = tip(lengths, curls);
    let goal = (x0, y0 + depth);
    let (mut da, mut db) = (0.0f64, 0.0f64);
    for _ in 0..60 {
        let (x, y) = tip(lengths, [a0 + da, b0 + db, c0 + COUPLE * db]);
        let (rx, ry) = (goal.0 - x, goal.1 - y);
        if rx * rx + ry * ry < 1e-14 {
            break;
        }
        let h = 0.01;
        let (xa, ya) = tip(lengths, [a0 + da + h, b0 + db, c0 + COUPLE * db]);
        let (xb, yb) = tip(lengths, [a0 + da, b0 + db + h, c0 + COUPLE * (db + h)]);
        // the tip's change by each joint
        let (ja, jb) = (((xa - x) / h, (ya - y) / h), ((xb - x) / h, (yb - y) / h));
        let least = 1e-9;
        let m11 = pow(ja.0, 2.0) + pow(ja.1, 2.0) + least;
        let m22 = pow(jb.0, 2.0) + pow(jb.1, 2.0) + least;
        let m12 = ja.0 * jb.0 + ja.1 * jb.1;
        let g1 = ja.0 * rx + ja.1 * ry;
        let g2 = jb.0 * rx + jb.1 * ry;
        let det = m11 * m22 - m12 * m12;
        let (sa, sb) = ((m22 * g1 - m12 * g2) / det, (m11 * g2 - m12 * g1) / det);
        let f = (5.0 / sa.abs().max(sb.abs()).max(1e-12)).min(1.0);
        da += f * sa;
        db += f * sb;
    }
    [da, db, COUPLE * db]
}

/// The step that holds clip second `t` on the grid of `fps` steps a second from `from`.
pub fn step_of(t: f64, fps: f64, from: f64) -> i64 {
    ((t - from) * fps + EPS).floor() as i64
}

/// The steps each finger is down: from the step holding the press up to the step holding the release, where it is up
/// again. A press shorter than a step is held one step. A finger released and pressed again on the same step (or pressed
/// again before its release) lifts for the one step before the next press; with no step between the two presses to lift
/// in, it stays down through both.
pub fn spans(n: &Presses) -> [Vec<(i64, i64)>; 5] {
    let mut out: [Vec<(i64, i64)>; 5] = Default::default();
    for p in &n.down {
        let k0 = step_of(p.t, n.fps, n.from);
        let k1 = step_of(p.until, n.fps, n.from).max(k0 + 1);
        let cur = &mut out[p.finger];
        if let Some(last) = cur.last_mut().filter(|last| k0 <= last.1) {
            if k0 - 1 > last.0 {
                last.1 = k0 - 1;
            } else {
                last.1 = last.1.max(k1);
                continue;
            }
        }
        cur.push((k0, k1));
    }
    out
}

/// (clip second, shape) in time order: the hand's shape `base` (a preset or a table, [`curls`]) with the fingers down on
/// each step curled further, keyed ON the step each change lands on and, so that whatever eases between keys cannot
/// start early, the shape before the change again on the step before it. `lengths` are the hand's own finger bones. An
/// error for a base whose thumb is solved per hand: a pressed thumb needs its curls.
pub fn finger_keys(base: &Value, spec: &Value, at: &str, lengths: &[Option<[f64; 3]>; 5]) -> Result<Vec<(f64, Shape)>> {
    let n = normalize(spec, at)?;
    if let Some(mode) = thumb_mode(base) {
        let name = THUMBS.iter().find(|t| t.1 == mode).map_or("", |t| t.0);
        bail!("{at}: fingers: {at}: the hand's fingers solve the thumb ({}): give it curls", name.repr());
    }
    let rest = Shape {
        curls: curls(base).map_err(|e| anyhow!("{at}: fingers: {e}"))?,
        spread: base.as_object().and_then(|t| t.get("spread")).map_or(Ok(0.0), float)?,
    };
    let sp = spans(&n);
    let turn: [[f64; 3]; 5] = std::array::from_fn(|f| match n.deg[f] {
        _ if sp[f].is_empty() => [0.0; 3],
        Some(deg) => deg,
        None => press_curls(rest.curls[f], &lengths[f].unwrap_or(LENGTHS), n.depth),
    });
    let shape = |k: i64| {
        let mut s = rest;
        for f in 0..5 {
            if sp[f].iter().any(|&(k0, k1)| k0 <= k && k < k1) {
                for (c, t) in s.curls[f].iter_mut().zip(turn[f]) {
                    *c += t;
                }
            }
        }
        s
    };
    let mut steps: Vec<i64> = sp.iter().flatten().flat_map(|&(k0, k1)| [k0 - 1, k0, k1 - 1, k1]).collect();
    steps.sort_unstable();
    steps.dedup();
    Ok(steps.into_iter().map(|k| (n.from + k as f64 / n.fps, shape(k))).collect())
}

/// An error for a `presses` table the build cannot use, or for a key of the hand's `keys` that changes its fingers
/// between the first and the last of the presses' keys (from the step before the first press to the last release): the
/// presses curl the hand's own `fingers`, so a hand changes its shape (a pinch, a fist) only before or after them.
pub fn check_keys(base: &Value, spec: &Value, keys: &[Value], at: &str) -> Result<()> {
    let fk = finger_keys(base, spec, at, &[None; 5])?;
    let (Some((a, _)), Some((b, _))) = (fk.first(), fk.last()) else { return Ok(()) };
    for k in keys.iter().filter_map(Value::as_object) {
        if !k.get("fingers").is_some_and(crate::nums::truthy) {
            continue;
        }
        let t = float(crate::nums::need(k, "t")?)?;
        if a - EPS <= t && t <= b + EPS {
            bail!(
                "{at}: a key at {} s changes the fingers between the presses' first and last keys ({} to {} s): give the \
                 hand's shape before or after them",
                g(t),
                g(*a),
                g(*b)
            );
        }
    }
    Ok(())
}
