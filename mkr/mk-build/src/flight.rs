//! Flights: a prop flown relative to a target by a `[[flight]]` table, keyed by the build's `flight` stage (before perform,
//! so a gaze finds it) and its `wire` stage (after everything that moves the target). A flight is a list of moves on clip
//! seconds, each a place relative to the target in the target's frame (a cast member's: x her left, y behind her, z up; else
//! the world's axes):
//!
//! ```text
//! in      {t, from, to, dur = 0.7}       flies in from `from` (where it waits before) and is at `to` ON t
//! dart    {t, to, dur = 0.22}            a quick dash that is at `to` ON t, runs a little past it and settles back
//! glide   {t, to, dur = 1.0}             an eased glide that is at `to` ON t
//! circle  {t, dur = 1.6, turns = 1, radius = 0.4, height = 0, tilt = 20, dir = 1, to}   from t round the target `turns`
//!                                        times, on a circle `radius` out at `height` (its plane tipped `tilt` degrees, the
//!                                        side toward the audience, -y, lower), ending at `to` (default: where it began);
//!                                        `dir` 1 counter-clockwise seen from above
//! perch   {t, on = [0, 0, 0], dur = 0.5} lands on the target (`on` from its point) ON t and rides it, wings at rest, until
//!                                        the next move takes it off
//! hover   {t, darts = 0.05, every = 0.5, bob = 0.012}   from t on: the small darts and the bob of its hovering
//! ```
//!
//! Between moves it hovers where the last one left it: a quick small dart to another point within `darts` m of the spot about
//! every `every` s, and a bob. Every move but a perch follows the target late (a critically damped follow `lag` s behind: a
//! hand on a wire follows her, not every hop of her head); a perch rides it. The prop keeps `clear` m from the target except
//! perched, faces where it flies and, slow, the target (perched: where she faces); its back tips `show` degrees toward the
//! audience and it banks into its turns.
//!
//! The wire (a prop whose card has one): from `hand` (its far end, off stage) to the belly, a cubic from the hand's aim to
//! the belly's way down; its middle lags and overshoots as spring steel does (each point a damped spring toward that shape,
//! the ends held), and it never comes within `clear` of the target (nor within an `avoid` sphere's radius of its point).
//! Grade A for the moves and the hover's seeded places, B for the paths.

use crate::nums::{Table, smooth, unknown_keys};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use mk_base::rng::Rng;
use mk_base::xf::{Euler, EulerOrder, Matrix3};
use rayon::prelude::*;
use serde_json::{Map, Value};
use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

pub const KINDS: [&str; 6] = ["in", "dart", "glide", "circle", "perch", "hover"];
pub const KEYS: [&str; 12] =
    ["prop", "target", "moves", "hand", "lag", "clear", "show", "avoid", "start", "seed", "wire", "face"];
/// Points along a wire (its card may say otherwise).
pub const POINTS: usize = 32;
/// A dart's overshoot: 9.5 % past its place, back within a few frames.
const DART_ZETA: f64 = 0.6;
/// A hover dart: its time and damping.
const FLIT: (f64, f64) = (0.08, 0.55);
const GRAVITY: f64 = 9.81;
/// Where a flight without a place of its own starts.
const START: DVec3 = DVec3::new(0.3, -0.3, 0.0);

/// How a prop hovers from a moment on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hover {
    /// m: how far its small darts take it.
    pub darts: f64,
    /// s between them.
    pub every: f64,
    pub bob: f64,
}

impl Default for Hover {
    fn default() -> Self {
        Hover { darts: 0.05, every: 0.5, bob: 0.012 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    In { from: DVec3, to: DVec3 },
    Dart { to: DVec3 },
    Glide { to: DVec3 },
    /// `to` None: it ends where it began.
    Circle { turns: f64, radius: f64, height: f64, tilt: f64, ccw: bool, to: Option<DVec3> },
    Perch { on: DVec3 },
    Hover(Hover),
}

/// A move with the seconds it takes (t0..t1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    pub kind: Kind,
    pub t: f64,
    pub dur: f64,
    pub t0: f64,
    pub t1: f64,
    /// Its place in the table.
    pub index: usize,
}

impl Move {
    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::In { .. } => "in",
            Kind::Dart { .. } => "dart",
            Kind::Glide { .. } => "glide",
            Kind::Circle { .. } => "circle",
            Kind::Perch { .. } => "perch",
            Kind::Hover(_) => "hover",
        }
    }
}

/// The eye the prop keeps off the line from: a camera's object or a point.
#[derive(Clone, Debug, PartialEq)]
pub enum Eye {
    Object(String),
    Point(DVec3),
}

/// A checked `[[flight]]` table.
#[derive(Clone, Debug)]
pub struct Flight {
    pub prop: String,
    /// As written: the build resolves it.
    pub target: Value,
    /// What an error calls it.
    pub at: String,
    pub moves: Vec<Move>,
    /// The wire's far end: a world point per key's clip second.
    pub hand: Option<Vec<(f64, DVec3)>>,
    pub lag: f64,
    pub clear: f64,
    pub show: f64,
    /// A target and the metres the wire keeps from it.
    pub avoid: Vec<(Value, f64)>,
    pub start: Option<DVec3>,
    pub seed: i64,
    /// Spring steel: the wire's middle's own wobble (Hz) and damping ratio.
    pub freq: f64,
    pub damp: f64,
    /// Kept this far (m) off the line from an eye to the target.
    pub face: Option<(Eye, f64)>,
}

// ============================================================================================================ the table

fn shown(v: Option<&Value>) -> String {
    v.map_or_else(|| "None".to_owned(), Repr::repr)
}

fn num(v: Option<&Value>, what: &str, lo: f64, hi: f64) -> Result<f64> {
    let x = v
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| anyhow!("{what} = {}: a number", shown(v)))?;
    if !(lo <= x && x <= hi) {
        bail!("{what} = {}: from {} to {}", g(x), g(lo), g(hi));
    }
    Ok(x)
}

fn vec(v: &[Value], what: &str) -> Result<DVec3> {
    let n = |i: usize| num(v.get(i), what, f64::NEG_INFINITY, f64::INFINITY);
    Ok(DVec3::new(n(0)?, n(1)?, n(2)?))
}

fn vec_of(v: Option<&Value>, what: &str) -> Result<DVec3> {
    match v.and_then(Value::as_array).filter(|a| a.len() == 3) {
        Some(a) => vec(a, what),
        None => bail!("{what} = {}: [x, y, z] in metres", shown(v)),
    }
}

/// `hand`: a world point [x, y, z] or keys [[t, x, y, z], ...] in time order.
fn hand_keys(v: &Value, at: &str) -> Result<Vec<(f64, DVec3)>> {
    let what = format!("{at}.hand");
    let list = v.as_array().filter(|a| !a.is_empty());
    let Some(list) = list else { bail!("{what} = {}: a world point [x, y, z] or keys [[t, x, y, z], ...]", v.repr()) };
    if list.len() == 3 && !list.iter().any(Value::is_array) {
        return Ok(vec![(0.0, vec(list, &what)?)]);
    }
    let mut out: Vec<(f64, DVec3)> = Vec::new();
    for (i, k) in list.iter().enumerate() {
        let Some(k) = k.as_array().filter(|k| k.len() == 4) else {
            bail!("{what}[{i}] = {}: [t, x, y, z] (clip seconds, a world point)", k.repr());
        };
        let t = num(k.first(), &format!("{what}[{i}] t"), f64::NEG_INFINITY, f64::INFINITY)?;
        out.push((t, vec(&k[1..], &format!("{what}[{i}]"))?));
    }
    if out.windows(2).any(|k| k[1].0 <= k[0].0) {
        bail!("{what}: the keys' times must rise");
    }
    Ok(out)
}

/// The `[[flight]]` table `spec`, number `index` of the project's, checked, with its defaults.
pub fn normalize(spec: &Value, index: usize) -> Result<Flight> {
    let at = format!("flight {index}");
    let Some(spec) = spec.as_object() else { bail!("{at}: expected a table {{prop, target, moves, ...}}") };
    let unknown = unknown_keys(spec, &KEYS);
    if !unknown.is_empty() {
        bail!("{at}: unknown keys {} (known: {})", unknown.repr(), KEYS.join(", "));
    }
    let Some(prop) = spec.get("prop").and_then(Value::as_str).filter(|p| !p.is_empty()) else {
        bail!("{at}: prop = {}: the name of the [[prop]] it flies", shown(spec.get("prop")));
    };
    let at = format!("flight {index} ({prop})");
    let number = |t: &Table, key: &str, d: f64, what: &str, lo: f64, hi: f64| {
        t.get(key).map_or(Ok(d), |v| num(Some(v), &format!("{at}.{what}"), lo, hi))
    };
    let lag = number(spec, "lag", 0.3, "lag", 0.0, 5.0)?;
    let clear = number(spec, "clear", 0.15, "clear", 0.0, 5.0)?;
    let show = number(spec, "show", 30.0, "show", -80.0, 80.0)?;
    let there = |k: &str| crate::nums::have(spec, k);
    let hand = there("hand").map(|v| hand_keys(v, &at)).transpose()?;
    let start = there("start").map(|v| vec_of(Some(v), &format!("{at}.start"))).transpose()?;
    let seed = match spec.get("seed") {
        None => 1,
        Some(v) => v
            .as_i64()
            .filter(|s| *s >= 0)
            .ok_or_else(|| anyhow!("{at}.seed = {}: a whole number, 0 or more", v.repr()))?,
    };
    let empty = Map::new();
    let wire = match spec.get("wire") {
        None => &empty,
        Some(v) => v
            .as_object()
            .filter(|w| unknown_keys(w, &["freq", "damp"]).is_empty())
            .ok_or_else(|| anyhow!("{at}.wire = {}: a table of freq, damp", v.repr()))?,
    };
    let freq = number(wire, "freq", 2.4, "wire.freq", 0.2, 20.0)?;
    let damp = number(wire, "damp", 0.2, "wire.damp", 0.0, 2.0)?;
    let mut avoid = Vec::new();
    if let Some(v) = spec.get("avoid") {
        let bad = || anyhow!("{at}.avoid = {}: a list of {{at = <target>, radius = m}}", v.repr());
        for a in v.as_array().ok_or_else(bad)? {
            let a = a.as_object().filter(|a| unknown_keys(a, &["at", "radius"]).is_empty()).ok_or_else(bad)?;
            let to = a.get("at").ok_or_else(bad)?;
            avoid.push((to.clone(), number(a, "radius", 0.15, "avoid radius", 0.0, 10.0)?));
        }
    }
    let face = match there("face") {
        None => None,
        Some(v) => {
            let table = v.as_object().filter(|f| unknown_keys(f, &["from", "margin"]).is_empty());
            let from = table.and_then(|f| Some((f, f.get("from").filter(|v| v.is_string() || v.is_array())?)));
            let Some((table, from)) = from else {
                bail!("{at}.face = {}: {{from = <a camera's object name or [x, y, z]>, margin = m}}", v.repr());
            };
            let eye = match from.as_str() {
                Some(name) => Eye::Object(name.to_owned()),
                None => Eye::Point(vec_of(Some(from), &format!("{at}.face.from"))?),
            };
            Some((eye, number(table, "margin", 0.25, "face.margin", 0.0, 5.0)?))
        }
    };
    let Some(moves) = spec.get("moves").and_then(Value::as_array).filter(|m| !m.is_empty()) else {
        bail!("{at}.moves: a list of moves {{t, do, ...}} ({})", KINDS.join(", "));
    };
    let moves = read_moves(moves, &at, clear)?;
    let target = spec.get("target").cloned().unwrap_or(Value::Null);
    Ok(Flight { prop: prop.to_owned(), target, at, moves, hand, lag, clear, show, avoid, start, seed, freq, damp, face })
}

fn read_moves(moves: &[Value], at: &str, clear: f64) -> Result<Vec<Move>> {
    let mut out = Vec::new();
    for (index, mv) in moves.iter().enumerate() {
        let w = format!("{at}.moves[{index}]");
        let table = mv.as_object().and_then(|m| Some((m, m.get("do")?.as_str().filter(|d| KINDS.contains(d))?)));
        let Some((mv, kind)) = table else {
            bail!("{w}: a table {{t, do, ...}} with do one of {} (got {})", KINDS.join(", "), mv.repr());
        };
        let known: &[&str] = match kind {
            "in" => &["from", "to", "dur"],
            "dart" | "glide" => &["to", "dur"],
            "circle" => &["dur", "turns", "radius", "height", "tilt", "dir", "to"],
            "perch" => &["on", "dur"],
            _ => &["darts", "every", "bob"],
        };
        let mut unknown = unknown_keys(mv, known);
        unknown.retain(|k| !["t", "do"].contains(k));
        if !unknown.is_empty() {
            bail!("{w} ({kind}): unknown keys {} (known: t, do, {})", unknown.repr(), known.join(", "));
        }
        let t = num(mv.get("t"), &format!("{w}.t"), f64::NEG_INFINITY, f64::INFINITY)?;
        let n = |k: &str, d: f64, lo: f64, hi: f64| mv.get(k).map_or(Ok(d), |v| num(Some(v), &format!("{w}.{k}"), lo, hi));
        let point = |k: &str| match crate::nums::have(mv, k) {
            Some(v) => vec_of(Some(v), &format!("{w}.{k}")),
            None => bail!("{w} ({kind}): needs `{k}`"),
        };
        let inf = f64::INFINITY;
        let dur = |d: f64| n("dur", d, 0.02, inf);
        let (kind, dur) = match kind {
            "in" => (Kind::In { from: point("from")?, to: point("to")? }, dur(0.7)?),
            "dart" => (Kind::Dart { to: point("to")? }, dur(0.22)?),
            "glide" => (Kind::Glide { to: point("to")? }, dur(1.0)?),
            "perch" => {
                let on = mv.get("on").map_or(Ok(DVec3::ZERO), |v| vec_of(Some(v), &format!("{w}.on")))?;
                (Kind::Perch { on }, dur(0.5)?)
            }
            "circle" => {
                let ccw = match mv.get("dir").map(|v| (v, v.as_f64())) {
                    None | Some((_, Some(1.0))) => true,
                    Some((_, Some(-1.0))) => false,
                    Some((v, _)) => bail!("{w}.dir = {}: 1 (counter-clockwise seen from above) or -1", v.repr()),
                };
                let to = mv.get("to").filter(|v| *v != "start").map(|v| vec_of(Some(v), &format!("{w}.to"))).transpose()?;
                let dur = dur(1.6)?;
                let turns = n("turns", 1.0, 0.0, inf)?;
                let radius = n("radius", 0.4, 0.0, inf)?;
                let (height, tilt) = (n("height", 0.0, -inf, inf)?, n("tilt", 20.0, -inf, 89.0)?);
                if radius < clear + 0.02 {
                    bail!(
                        "{w}: radius {} m passes through the target (clear = {} m): make it {} or more",
                        g(radius),
                        g(clear),
                        g(clear + 0.02)
                    );
                }
                (Kind::Circle { turns, radius, height, tilt, ccw, to }, dur)
            }
            _ => {
                let d = Hover::default();
                let hover = Hover {
                    darts: n("darts", d.darts, 0.0, inf)?,
                    every: n("every", d.every, 0.05, inf)?,
                    bob: n("bob", d.bob, 0.0, inf)?,
                };
                (Kind::Hover(hover), 0.0)
            }
        };
        let (t0, t1) = if let Kind::Circle { .. } = kind { (t, t + dur) } else { (t - dur, t) };
        out.push(Move { kind, t, dur, t0, t1, index });
    }
    out.sort_by(|a, b| a.t0.total_cmp(&b.t0).then(a.index.cmp(&b.index)));
    let travel: Vec<&Move> = travels(&out).collect();
    for p in travel.windows(2) {
        let (a, b) = (p[0], p[1]);
        if b.t0 < a.t1 - 1e-9 {
            bail!(
                "{at}.moves[{}] ({} {} {} s) starts at {} s, before moves[{}] ({}) ends at {} s: one move at a time",
                b.index,
                b.name(),
                if let Kind::Circle { .. } = b.kind { "from" } else { "on" },
                g(b.t),
                g(b.t0),
                a.index,
                a.name(),
                g(a.t1)
            );
        }
    }
    Ok(out)
}

fn travels(moves: &[Move]) -> impl Iterator<Item = &Move> {
    moves.iter().filter(|m| !matches!(m.kind, Kind::Hover(_)))
}

// ============================================================================================= shapes of a move in time

pub fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    smooth((x - a) / (b - a))
}

pub fn smootherstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
}

/// A damped spring's step response that first reaches 1 at tau = dur (it starts still, runs past 1 and settles).
pub fn arrive(tau: f64, dur: f64, zeta: f64) -> f64 {
    let tau = tau.max(0.0);
    let w = (PI - zeta.acos()) / dur;
    let s = zeta * w / (1.0 - zeta * zeta).sqrt();
    1.0 - (-s * tau).exp() * ((w * tau).cos() + (s / w) * (w * tau).sin())
}

/// 0..1 over u in 0..1 at a speed that ramps up over the first `a` and down over the last `a` (a whirl round).
pub fn trapezoid(u: f64, a: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let k = 1.0 / (2.0 * a * (1.0 - a));
    if u < a {
        k * u * u
    } else if u > 1.0 - a {
        1.0 - k * (1.0 - u) * (1.0 - u)
    } else {
        (u - 0.5 * a) / (1.0 - a)
    }
}

/// 1 over t0..t1, easing to 0 over `ramp` s either side.
fn window(t: f64, t0: f64, t1: f64, ramp: f64) -> f64 {
    smoothstep(t0 - ramp, t0, t) * (1.0 - smoothstep(t1, t1 + ramp, t))
}

/// A travelling move with where it starts and ends.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub mv: Move,
    pub from: DVec3,
    pub to: DVec3,
}

impl Leg {
    fn at(&self, t: f64) -> DVec3 {
        let m = &self.mv;
        let glide = || self.from + (self.to - self.from) * smootherstep((t - m.t0) / m.dur);
        match m.kind {
            Kind::Dart { .. } => self.from + (self.to - self.from) * arrive(t - m.t0, m.dur, DART_ZETA),
            Kind::Perch { .. } => {
                let tau = (t - m.t1).max(0.0); // it lands: a small give and back
                let give = 0.008 * (-tau / 0.09).exp() * (PI * (tau / 0.18).min(1.0)).sin();
                glide() - DVec3::new(0.0, 0.0, give)
            }
            Kind::Circle { .. } if t < m.t0 => self.from,
            Kind::Circle { turns, radius, height, tilt, ccw, to } => {
                let (sin, cos) = tilt.to_radians().sin_cos();
                // the circle's plane (e1 along x, e2 back and up) and its normal, tipped toward -y
                let (e1, e2, n) = (DVec3::X, DVec3::new(0.0, cos, sin), DVec3::new(0.0, -sin, cos));
                let c = DVec3::new(0.0, 0.0, height);
                let polar = |p: DVec3| {
                    let d = p - c;
                    let (x, y) = (d.dot(e1), d.dot(e2));
                    (x.hypot(y), y.atan2(x), d.dot(n))
                };
                let ((r0, a0, h0), (r1, a1, h1)) = (polar(self.from), polar(to.unwrap_or(self.from)));
                let round = 2.0 * PI;
                let gap = np::py_mod(a1 - a0, round);
                let sweep = if ccw { round * turns + gap } else { -(round * turns + np::py_mod(round - gap, round)) };
                let u = ((t.clamp(m.t0, m.t1) - m.t0) / m.dur).clamp(0.0, 1.0);
                let (sin, cos) = (a0 + sweep * trapezoid(u, 0.2)).sin_cos();
                let w = smoothstep(0.0, 0.22, u) * (1.0 - smoothstep(0.78, 1.0, u));
                let r = (1.0 - w) * (r0 + (r1 - r0) * u) + w * radius;
                let h = (1.0 - w) * (h0 + (h1 - h0) * u);
                c + r * cos * e1 + r * sin * e2 + h * n
            }
            _ => glide(),
        }
    }
}

/// The hover's small darts: the times and the places of a seeded walk within `darts` of the spot.
fn flits(f: &Flight, lo: f64, hi: f64) -> Vec<(f64, DVec3)> {
    let mut rng = Rng::new(1000 + f.seed);
    let mut out = Vec::new();
    let mut t = lo + rng.random() * Hover::default().every;
    while t < hi {
        let p = hover_at(f, t);
        let mut n = || rng.standard_normal();
        let d = DVec3::new(n(), n() * 0.6, n() * 0.45);
        let d = d / d.length().max(1e-9);
        out.push((t, d * p.darts * (0.45 + 0.55 * rng.random())));
        t += p.every.max(0.05) * (0.6 + 0.8 * rng.random());
    }
    out
}

/// The hover in force at `t`.
fn hover_at(f: &Flight, t: f64) -> Hover {
    let on = f.moves.iter().rev().find_map(|m| match m.kind {
        Kind::Hover(h) if m.t <= t => Some(h),
        _ => None,
    });
    on.unwrap_or_default()
}

// ===================================================================================== the path relative to the target

/// A flight relative to its target, per time.
#[derive(Clone, Debug, Default)]
pub struct Path {
    /// The moves and the hover: offsets in the target's frame.
    pub offset: Vec<DVec3>,
    /// 0..1: riding the target itself.
    pub perch: Vec<f64>,
    /// 0..1: the wings at rest.
    pub rest: Vec<f64>,
    pub hover: Vec<f64>,
    pub legs: Vec<Leg>,
}

/// The flight relative to the target at the rising clip seconds `ts`.
pub fn path(f: &Flight, ts: &[f64]) -> Path {
    let start = f.start.unwrap_or_else(|| match travels(&f.moves).next().map(|m| m.kind) {
        Some(Kind::In { from, .. }) => from,
        Some(Kind::Dart { to } | Kind::Glide { to } | Kind::Circle { to: Some(to), .. }) => to,
        _ => START,
    });
    let mut legs: Vec<Leg> = Vec::new();
    for mv in travels(&f.moves) {
        let from = match mv.kind {
            Kind::In { from, .. } => from,
            _ => legs.last().map_or(start, |l| l.at(mv.t0)),
        };
        let mut leg = Leg { mv: *mv, from, to: from };
        leg.to = match mv.kind {
            Kind::In { to, .. } | Kind::Dart { to } | Kind::Glide { to } => to,
            Kind::Perch { on } => on,
            _ => leg.at(mv.t1),
        };
        legs.push(leg);
    }
    let (lo, hi) = (ts.first().copied().unwrap_or(0.0), ts.last().copied().unwrap_or(0.0));
    let walk = flits(f, lo, hi + 1.0);
    let phase = 2.0 * PI * (f.seed as f64 * 0.37 % 1.0);
    let rows: Vec<(DVec3, f64, f64, f64)> = ts
        .par_iter()
        .with_min_len(256)
        .map(|&t| {
            // the leg it is on: the last one begun (before an `in` comes, where it waits)
            let k = legs.partition_point(|l| l.mv.t0 <= t);
            let mut at = match k.checked_sub(1) {
                Some(k) => legs[k].at(t),
                None => start,
            };
            if let Some(next) = legs[k..].iter().rev().find(|l| matches!(l.mv.kind, Kind::In { .. })) {
                at = next.from;
            }
            let (mut perch, mut rest, mut busy) = (0.0f64, 0.0f64, 0.0f64);
            for (i, l) in legs.iter().enumerate() {
                let m = &l.mv;
                let settle = if let Kind::Dart { .. } = m.kind { 0.12 } else { 0.05 };
                busy = busy.max(window(t, m.t0, m.t1 + settle, 0.07));
                if let Kind::Perch { .. } = m.kind {
                    // until the next move takes it off (none: for good)
                    let off = |ramp: f64| legs.get(i + 1).map_or(1.0, |n| 1.0 - smoothstep(n.mv.t0, n.mv.t0 + ramp, t));
                    perch = perch.max(smoothstep(m.t0, m.t1, t) * off(0.15));
                    rest = rest.max(smoothstep(m.t1 - 0.03, m.t1 + 0.2, t) * off(0.06));
                }
            }
            let hover = (1.0 - busy) * (1.0 - smoothstep(0.0, 0.5, perch));
            // the walk's darts so far: those that settled long ago are at their places
            let done = walk.partition_point(|(tk, _)| *tk <= t);
            let old = walk[..done].partition_point(|(tk, _)| t - tk > 3.0);
            let mut prev = old.checked_sub(1).map_or(DVec3::ZERO, |k| walk[k].1);
            let mut j = prev;
            for &(tk, pk) in &walk[old..done] {
                j += (pk - prev) * arrive(t - tk, FLIT.0, FLIT.1);
                prev = pk;
            }
            let bob = hover_at(f, t).bob;
            j.z += bob * (2.0 * PI * 1.7 * t + phase).sin();
            j.x += 0.4 * bob * (2.0 * PI * 1.1 * t + 2.0 * phase).sin();
            (at + j * hover, perch, rest, hover)
        })
        .collect();
    let mut out = Path { legs, ..Default::default() };
    for (o, p, r, h) in rows {
        out.offset.push(o);
        out.perch.push(p);
        out.rest.push(r);
        out.hover.push(h);
    }
    out
}

// ======================================================================================================== in the world

/// A follow of `x` sampled every `dt` s, `tau` s behind it, starting on its first value: critically damped (a hand that
/// follows late, never past where it is going).
pub fn follow<V>(x: &[V], dt: f64, tau: f64) -> Vec<V>
where
    V: Copy + Add<Output = V> + Sub<Output = V> + Mul<f64, Output = V>,
{
    let Some(&first) = x.first().filter(|_| tau > 0.0) else { return x.to_vec() };
    let w = 1.0 / tau;
    let sub = (4.0 * dt * w).ceil().max(1.0) as usize;
    let h = dt / sub as f64;
    let (mut y, mut v) = (first, first - first);
    x.iter()
        .map(|&to| {
            for _ in 0..sub {
                v = v + ((to - y) * (w * w) - v * (2.0 * w)) * h;
                y = y + v * h;
            }
            y
        })
        .collect()
}

/// `p` pushed out of the capsule of radius `r` round the segment from `a` to `b` (the line between a camera and her face),
/// straight away from it and `down` of that downward (under her chin rather than over her eyes).
fn off_segment(p: DVec3, a: DVec3, b: DVec3, r: f64, down: f64) -> DVec3 {
    let length = (b - a).length().max(1e-9);
    let u = (b - a) / length;
    let s = (p - a).dot(u).clamp(0.0, length);
    let c = a + u * s;
    let d = p - c;
    let dist = d.length();
    if !(dist < r && s < length - 1e-6) {
        return p;
    }
    let away = if dist > 1e-6 { d / dist } else { DVec3::ZERO };
    let away = away + DVec3::new(0.0, 0.0, -down);
    let away = away - away.dot(u) * u;
    c + away / away.length().max(1e-9) * r
}

/// The points pushed off the lines from each of `a` to each of `b` ([`Flight::face`]); those `keep` says are left alone.
pub fn off_line(p: &mut [DVec3], a: &[DVec3], b: &[DVec3], r: f64, keep: impl Fn(usize) -> bool, down: f64) {
    for (i, p) in p.iter_mut().enumerate() {
        if !keep(i) {
            *p = off_segment(*p, a[i], b[i], r, down);
        }
    }
}

fn step_of(ts: &[f64]) -> f64 {
    if ts.len() > 1 { ts[1] - ts[0] } else { 1.0 / 60.0 }
}

/// World positions of the flown prop: the target followed `lag` late plus the path's offsets turned by `r` (the target's
/// frame), riding the raw target where it perches, and kept `clear` of it; with `eye` (the camera of `face`, per time) kept
/// off the line from it to the target.
pub fn place(f: &Flight, ts: &[f64], target: &[DVec3], r: &DMat3, path: &Path, eye: Option<&[DVec3]>) -> Vec<DVec3> {
    let dt = step_of(ts);
    let late = follow(target, dt, f.lag);
    let mix = |w: f64, a: DVec3, b: DVec3| (1.0 - w) * a + w * b;
    let mut p: Vec<DVec3> = (0..ts.len())
        .map(|i| {
            let off = *r * path.offset[i];
            mix(path.perch[i], late[i] + off, target[i] + off)
        })
        .collect();
    if let (Some(eye), Some((_, margin))) = (eye, &f.face) {
        off_line(&mut p, eye, target, *margin, |i| path.perch[i] >= 0.5, 0.35);
        let eased = follow(&p, dt, 0.03); // the push eased in, never a jump
        for (i, p) in p.iter_mut().enumerate() {
            *p = mix(path.perch[i], eased[i], *p);
        }
    }
    for (i, p) in p.iter_mut().enumerate() {
        let d = *p - target[i];
        let dist = d.length();
        if dist < f.clear && path.perch[i] < 0.5 {
            // never in the target: out along the way it came, up if dead on
            *p = target[i] + if dist > 1e-6 { d / dist } else { DVec3::Z } * f.clear;
        }
    }
    p
}

fn gradient(p: &[DVec3], h: f64) -> Vec<DVec3> {
    let n = p.len();
    (0..n)
        .map(|i| match i {
            0 => (p[1] - p[0]) / h,
            i if i == n - 1 => (p[i] - p[i - 1]) / h,
            i => (p[i + 1] - p[i - 1]) / (2.0 * h),
        })
        .collect()
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-9)
}

/// The flown prop's frames: columns its left, back and up in the world (its head toward -back). It faces where it flies, and
/// the target when it is slow (perched: where the target's frame faces, -y), its back tipped `show` degrees toward the
/// audience (-y of `r`), banking into its turns.
pub fn attitude(p: &[DVec3], target: &[DVec3], ts: &[f64], r: &DMat3, perch: &[f64], show: f64) -> Vec<DMat3> {
    let n = p.len();
    let dt = step_of(ts);
    let speed = if n < 2 { vec![DVec3::ZERO; n] } else { follow(&gradient(p, dt), dt, 0.04) };
    let ahead = *r * DVec3::NEG_Y;
    let facing: Vec<DVec3> = (0..n)
        .map(|i| {
            let v = speed[i].length();
            let mut way = speed[i] / v.max(1e-9);
            way.z = way.z.clamp(-0.45, 0.45);
            let to = (target[i] - p[i]).with_z(0.0);
            let k = to.length();
            let to = if k > 1e-6 { to / k } else { ahead };
            let w = smoothstep(0.12, 0.45, v);
            let f = (1.0 - w) * to + w * way;
            unit((1.0 - perch[i]) * f + perch[i] * ahead)
        })
        .collect();
    let mut facing = follow(&facing, dt, 0.05);
    facing.iter_mut().for_each(|f| *f = unit(*f));
    let (sin, cos) = show.to_radians().sin_cos();
    let up0 = *r * DVec3::new(0.0, -sin, cos);
    let up: Vec<DVec3> = facing
        .iter()
        .map(|&f| {
            let up = up0 - f.dot(up0) * f;
            unit(if up.length() < 0.2 { DVec3::Z - f.z * f } else { up })
        })
        .collect();
    let pull = if n > 1 { gradient(&speed, dt) } else { vec![DVec3::ZERO; n] };
    let bank: Vec<f64> = (0..n)
        .map(|i| {
            let left = up[i].cross(facing[i]);
            (0.9 * pull[i].dot(left).atan2(GRAVITY)).clamp(-0.6, 0.6) * (1.0 - perch[i])
        })
        .collect();
    follow(&bank, dt, 0.05)
        .iter()
        .zip(&facing)
        .zip(&up)
        .map(|((bank, &f), &up)| {
            let up = unit(up + up.cross(f) * bank.tan()); // into the turn: the back toward the turn's centre
            DMat3::from_cols(unit(up.cross(f)), -f, up)
        })
        .collect()
}

/// The wire's far end: the `hand` keys eased between, held past the ends; `default` without any.
pub fn hand_track(f: &Flight, ts: &[f64], default: DVec3) -> Vec<DVec3> {
    let keys = f.hand.as_deref().unwrap_or(&[]);
    let (Some(&(_, first)), Some(&(_, last))) = (keys.first(), keys.last()) else { return vec![default; ts.len()] };
    ts.iter()
        .map(|&t| match keys.partition_point(|k| k.0 <= t) {
            0 => first,
            k if k == keys.len() => last,
            k => {
                let ((ta, a), (tb, b)) = (keys[k - 1], keys[k]);
                a + (b - a) * smooth((t - ta) / (tb - ta))
            }
        })
        .collect()
}

// ============================================================================================================ the wire

/// A wire's points on every frame, one frame's after another's.
#[derive(Clone, Debug)]
pub struct Wire {
    pub at: Vec<DVec3>,
    pub points: usize,
}

/// The wire's shape at rest from the hand to the belly on every frame: a cubic leaving the hand along its aim (toward where
/// the belly has been, half a second late) and the belly downward (`down`, the prop's -z) and toward the hand.
pub fn wire_rest(hand: &[DVec3], belly: &[DVec3], down: &[DVec3], ts: &[f64], points: usize, reach: f64) -> Wire {
    let late = follow(belly, step_of(ts), 0.5);
    let s = np::linspace(0.0, 1.0, points);
    let mut at = Vec::with_capacity(belly.len() * points);
    for i in 0..belly.len() {
        let (h, d) = (hand[i], belly[i]);
        let aim = unit(late[i] - h);
        let long = (d - h).length();
        let leave = unit(0.7 * down[i] + 0.7 * unit((h - d).with_z(0.0)));
        let (p1, p2) = (h + aim * (0.4 * long), d + leave * (0.3 * long).min(reach));
        at.extend(s.iter().map(|&s| {
            let q = 1.0 - s;
            q * q * q * h + 3.0 * q * q * s * p1 + 3.0 * q * s * s * p2 + s * s * s * d
        }));
    }
    Wire { at, points }
}

/// A sphere the wire is kept out of: its centre on every frame, its radius.
pub type Sphere = (Vec<DVec3>, f64);
/// A capsule: its two ends on every frame, its radius.
pub type Capsule = (Vec<DVec3>, Vec<DVec3>, f64);

/// The wire's points pushed out of every sphere and capsule and smoothed, its ends held: the last pass only pushes, so no
/// point is left inside.
pub fn keep_out(wire: &mut Wire, spheres: &[Sphere], capsules: &[Capsule]) {
    const PASSES: usize = 4;
    let last = wire.points - 1;
    wire.at.par_chunks_mut(wire.points).with_min_len(64).enumerate().for_each(|(i, row)| {
        for pass in 0..=PASSES {
            for (centre, r) in spheres {
                let c = centre[i];
                for p in &mut row[1..last] {
                    let d = *p - c;
                    let dist = d.length();
                    if dist < *r {
                        let away = if dist > 1e-6 { d / dist } else { DVec3::Z };
                        *p = c + unit(away + DVec3::new(0.0, 0.0, 0.15)) * *r; // lifted over it rather than round it
                    }
                }
            }
            for (a, b, r) in capsules {
                for p in &mut row[1..last] {
                    *p = off_segment(*p, a[i], b[i], *r, 0.0);
                }
            }
            if pass < PASSES {
                let mut before = row[0];
                for k in 1..last {
                    let own = row[k];
                    row[k] = 0.5 * own + 0.25 * (before + row[k + 1]);
                    before = own;
                }
            }
        }
    });
}

/// How a wire swings: its middle's own wobble (Hz), its damping ratio, its points, and how far (m) it leaves the belly.
#[derive(Clone, Copy, Debug)]
pub struct Steel {
    pub freq: f64,
    pub damp: f64,
    pub points: usize,
    pub reach: f64,
}

impl Default for Steel {
    fn default() -> Self {
        Steel { freq: 2.4, damp: 0.2, points: POINTS, reach: 0.25 }
    }
}

/// The wire from the hand to the belly on every frame: its shape at rest with each point a damped spring toward it, so the
/// middle lags behind and overshoots as spring steel does, the ends held (weight sin(pi s)), then kept out of the spheres
/// and capsules.
pub fn wire(
    hand: &[DVec3],
    belly: &[DVec3],
    down: &[DVec3],
    ts: &[f64],
    steel: &Steel,
    spheres: &[Sphere],
    capsules: &[Capsule],
) -> Wire {
    let points = steel.points;
    let mut out = wire_rest(hand, belly, down, ts, points, steel.reach);
    if belly.is_empty() {
        return out;
    }
    let dt = step_of(ts);
    let w = 2.0 * PI * steel.freq;
    let sub = (8.0 * dt * w).ceil().max(1.0) as usize;
    let h = dt / sub as f64;
    let hold: Vec<f64> = np::linspace(0.0, 1.0, points).iter().map(|s| (PI * s).sin()).collect();
    let mut x = out.at[..points].to_vec();
    let mut v = vec![DVec3::ZERO; points];
    for (i, row) in out.at.chunks_mut(points).enumerate() {
        let most = 0.3 * (belly[i] - hand[i]).length();
        for (k, rest) in row.iter_mut().enumerate() {
            for _ in 0..sub {
                let push = w * w * (*rest - x[k]) - 2.0 * steel.damp * w * v[k];
                v[k] += push * h;
                x[k] += v[k] * h;
            }
            let dev = (x[k] - *rest) * hold[k];
            *rest += dev * (most / dev.length().max(1e-9)).min(1.0); // a wire bends, it does not fold
        }
    }
    keep_out(&mut out, spheres, capsules);
    out
}

/// The least distance (m) from the wire's inner points to the spheres' surfaces (negative: inside) and the frame it happens
/// on, None without a sphere.
pub fn clearance(wire: &Wire, spheres: &[Sphere]) -> Option<(f64, usize)> {
    let mut best: Option<(f64, usize)> = None;
    for (centre, r) in spheres {
        for (i, row) in wire.at.chunks(wire.points).enumerate() {
            for p in &row[1..wire.points - 1] {
                let d = (*p - centre[i]).length() - r;
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, i));
                }
            }
        }
    }
    best
}

/// XYZ Eulers of rotations, each continuous with the one before.
pub fn eulers(turns: impl IntoIterator<Item = DMat3>) -> Vec<Euler> {
    let mut before = None;
    turns
        .into_iter()
        .map(|m| {
            let e = Matrix3::from(m).to_euler(EulerOrder::Xyz, before);
            before = Some(e);
            e
        })
        .collect()
}
