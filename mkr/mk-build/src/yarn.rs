//! Yarn (docs/design.md: Yarn): a thread of yarn between two figures, tied in a bow at one end (its tie) and wound on a ball
//! at the other, which a figure holds. The `yarn` stage builds its objects and keys them.
//!
//! The thread runs from the tie (`from`: a target, a bone's point or a prop's use point) to where it leaves the ball's side.
//! It hangs in a parabola under gravity as deep as the `sag` keys say (metres at its middle, eased keys), or straight while
//! it is taut: ON each `taut` time it snaps straight, twangs (a whip across it in the plane it sagged in, the other way on
//! each pose, dying away) and jerks the ball toward the tie (a spring back, a little past), and it stays straight until
//! `until`, where the keyed sag eases back in. The ball pays out what the thread needs as the ends part and takes it back as
//! they close: it turns by the length paid out over its radius (its surface going off with the thread) and loses the volume
//! of the yarn it gave (`holds` metres on a full ball). Everything is worked out at the times of the poses the stage keys
//! (the set's `step` grid, or every frame), so it holds on twos with the set and the cast; a moment lands on the pose held
//! on its frame.
//!
//! The ball is a sphere of yarn of unit radius with strands wound round it (a second material), the bow two loops, two tails
//! and a knot of yarn about a ring tied round what it is tied to, all made here as meshes ([`ball_mesh`], [`bow_mesh`]).
//!
//! Poses and counts grade A; positions within 1e-9 of the Python.

use crate::maths::{Keys, eased_keys, smoothstep};
use crate::marionette::{sag as sag_thread, unit_or};
use crate::ribbon::Target;
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::pyjson::{Repr, g};
use mk_base::rng::Rng;
use mk_base::xf::{Euler, EulerOrder};
use mk_base::{np, table::Table};
use mk_geo::mesh::{Mesh, merge};
use mk_geo::shell::{self, LatheOpts, Plane, TubeOpts};
use serde::Serialize;
use std::f64::consts::PI;
use toml::Value;

const KEYS: [&str; 17] = [
    "name", "from", "ball", "bow", "color", "wind", "radius", "width", "sag", "taut", "step", "step_from", "shows", "seed",
    "beads", "bud", "via",
];
const VIA_KEYS: [&str; 2] = ["at", "sag"];
const BALL_KEYS: [&str; 8] = ["at", "offset", "size", "holds", "keys", "shape", "damp", "face"];
const BALL_KEY_KEYS: [&str; 3] = ["t", "at", "offset"];
const BOW_KEYS: [&str; 5] = ["size", "turn", "at", "wrap", "wrap_at"];
const BEAD_KEYS: [&str; 9] = ["count", "size", "from", "to", "every", "pulse", "gain", "attack", "decay"];
const BUD_KEYS: [&str; 2] = ["size", "at"];
const TAUT_KEYS: [&str; 5] = ["t", "until", "ease", "jerk", "twang"];
const SHAPES: [&str; 3] = ["yarn", "bauble", "none"];
/// The thread's points, the tie first and the ball's last (a fuse reads them).
pub const POINTS: usize = 40;
/// `via` points at most: each of the thread's runs keeps at least 3 intervals.
pub const MAX_VIA: usize = (POINTS - 1) / 3 - 1;
/// The yarn's radius (m): 4 mm thick, soft yarn, a line in a medium shot.
const RADIUS: f64 = 0.002;
/// The ball's diameter (m).
const BALL: f64 = 0.09;
/// Metres of yarn a full ball holds: paying out 6 m leaves it about 7 % smaller across.
const HOLDS: f64 = 30.0;
/// The ball keeps at least this share of its volume.
const LEAST: f64 = 0.3;
/// The sag at the thread's middle without `sag` keys (m).
const SAG: f64 = 0.12;
/// How far a snap jerks the ball toward the tie (m).
const JERK: f64 = 0.03;
/// The ball's spring back after a jerk (s): it goes a little past its rest.
const JERK_DECAY: f64 = 0.10;
const JERK_PERIOD: f64 = 0.40;
/// The whip across a snapped thread, as a share of the sag it took up (at most a tenth of its span).
const TWANG: f64 = 0.35;
const TWANG_DECAY: f64 = 0.11;
/// A slackening after `until` eases in over this (s).
const EASE: f64 = 0.5;
/// The bow across its loops (m): a bow at a guitar's horn in a close frame is 11 % of its width.
const BOW: f64 = 0.08;
/// The knot from the tie point, in the tie's frame (m): in front of a guitar's body at its horn.
const BOW_AT: [f64; 3] = [0.0, -0.03, 0.0];
/// The ring tied round what the tie is on (across, through; m): a strap button's post.
const WRAP: [f64; 2] = [0.016, 0.016];
/// Its middle from the tie point, in the tie's frame (m): round the post, out of the horn.
const WRAP_AT: [f64; 3] = [0.0, 0.0, 0.004];
/// The strands wound round the ball.
pub const STRANDS: usize = 9;
/// The most the ball turns in one pose (degrees): faster, on twos it reads as turning back.
const SPIN: f64 = 70.0;
/// The bauble's hook top above its middle, in its radii: where the fist holds it.
pub const BAUBLE_TOP: f64 = 1.5;
/// The bauble's swing: its damping ratio (a hung ball swings on a few times).
pub const DAMP: f64 = 0.12;
/// An earbud across (m).
const BUD: f64 = 0.016;
/// A fist that moves faster than this between two poses (and further than the rod) jumped (m/s).
const JUMP_SPEED: f64 = 7.0;

// ------------------------------------------------------------------------------------------------------ the entry
/// What is at the thread's far end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    /// a ball of yarn
    Yarn,
    /// a bauble hung by its hook from the fist
    Bauble,
    /// no ball: a cord's end
    None,
}

/// From `t` on, the ball rides `at`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BallKey {
    pub t: f64,
    pub at: Vec<Target>,
    pub offset: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ball {
    /// a target, or several: their middle
    pub at: Vec<Target>,
    pub offset: [f64; 3],
    pub size: f64,
    pub holds: f64,
    pub keys: Vec<BallKey>,
    pub shape: Shape,
    pub damp: f64,
    /// the way a bauble's ring faces
    pub face: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Bow {
    pub size: f64,
    pub turn: [f64; 3],
    pub at: [f64; 3],
    pub wrap: Option<[f64; 2]>,
    pub wrap_at: [f64; 3],
}

/// A moment the thread snaps taut.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Taut {
    pub t: f64,
    /// infinite: to the end
    pub until: f64,
    pub ease: f64,
    pub jerk: f64,
    pub twang: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Beads {
    pub count: usize,
    pub size: f64,
    pub from: f64,
    pub to: f64,
    /// one bead in so many swells
    pub every: usize,
    pub gain: f64,
    pub attack: f64,
    pub decay: f64,
    pub pulse: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Bud {
    pub size: f64,
    pub at: [f64; 3],
}

/// A point the thread lies over on its way from the tie, and the sag of its run up to there.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Via {
    pub at: Target,
    pub sag: Keys,
}

/// A checked `[[yarn]]` entry.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Yarn {
    pub name: String,
    pub from: Target,
    pub ball: Ball,
    pub bow: Option<Bow>,
    pub color: Option<String>,
    pub wind: String,
    pub radius: f64,
    pub width: Option<Keys>,
    pub sag: Keys,
    pub taut: Vec<Taut>,
    pub step: f64,
    pub step_from: f64,
    pub shows: Option<Vec<[f64; 2]>>,
    pub seed: u64,
    pub beads: Option<Beads>,
    pub bud: Option<Bud>,
    pub via: Vec<Via>,
}

fn num(v: &Value, what: &str, lo: Option<f64>, hi: Option<f64>) -> Result<f64> {
    let x = v.as_float().or(v.as_integer().map(|n| n as f64));
    let Some(x) = x.filter(|x| x.is_finite()) else { bail!("{what} = {}: expected a number", v.repr()) };
    if lo.is_some_and(|lo| x < lo) || hi.is_some_and(|hi| x > hi) {
        let lo = g(lo.unwrap_or(f64::NEG_INFINITY));
        match hi {
            Some(hi) => bail!("{what} = {}: expected {lo}..{}", v.repr(), g(hi)),
            None => bail!("{what} = {}: at least {lo}", v.repr()),
        }
    }
    Ok(x)
}

fn vec<const N: usize>(v: &Value, what: &str) -> Result<[f64; N]> {
    let list = v.as_array().filter(|a| a.len() == N);
    let Some(list) = list else {
        bail!("{what} = {}: expected [{}]", v.repr(), ["x", "y", "z"][..N].join(", "));
    };
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(list) {
        *o = num(x, what, None, None)?;
    }
    Ok(out)
}

/// `[[t, v], ...]` (or a number: held all through) in order of time.
fn keys(v: &Value, what: &str, lo: f64, hi: f64) -> Result<Keys> {
    let (lo, hi) = (Some(lo), Some(hi));
    if v.is_float() || v.is_integer() {
        return Ok(vec![[0.0, num(v, what, lo, hi)?]]);
    }
    let rows: Option<Vec<&[Value]>> = v
        .as_array()
        .filter(|a| !a.is_empty())
        .and_then(|a| a.iter().map(|k| k.as_array().map(Vec::as_slice).filter(|k| k.len() == 2)).collect());
    let Some(rows) = rows else { bail!("{what}: keys [[t, value], ...] (clip seconds) or a number") };
    let one = |k: &[Value]| Ok([num(&k[0], &format!("{what} t"), None, None)?, num(&k[1], what, lo, hi)?]);
    let mut out = rows.into_iter().map(one).collect::<Result<Keys>>()?;
    out.sort_by(|a, b| np::order(a[0], b[0]));
    Ok(out)
}

/// A table of the entry and its name in messages.
struct At<'a> {
    tab: &'a toml::Table,
    at: String,
}

impl<'a> At<'a> {
    fn new(v: &'a Value, at: String, keys: &[&str]) -> Result<Self> {
        let Value::Table(tab) = v else { bail!("{at}: expected a table {{{}}}", keys.join(", ")) };
        Table::new(tab, at.as_str()).only(keys)?;
        Ok(At { tab, at })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.tab.get(key)
    }

    fn within(&self, key: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
        self.get(key).map_or(Ok(default), |v| num(v, &format!("{}.{key}", self.at), Some(lo), Some(hi)))
    }

    fn vec<const N: usize>(&self, key: &str, default: [f64; N]) -> Result<[f64; N]> {
        self.get(key).map_or(Ok(default), |v| vec(v, &format!("{}.{key}", self.at)))
    }
}

/// A build target (docs/design.md: Targets), checked for its form only: the stage resolves it.
fn target(v: &Value, what: &str) -> Result<Target> {
    match v {
        Value::String(s) if !s.is_empty() => return Ok(Target::Name(s.clone())),
        Value::Table(t) if ["cast", "prop", "path"].iter().any(|k| t.contains_key(*k)) => {
            return Ok(Target::Table(t.clone()));
        }
        Value::Array(a) => {
            let p: Option<Vec<f64>> = a.iter().map(|x| x.as_float().or(x.as_integer().map(|n| n as f64))).collect();
            if let Some(Ok(p)) = p.map(<[f64; 3]>::try_from) {
                return Ok(Target::Point(p));
            }
        }
        _ => {}
    }
    bail!(
        "{what} = {}: a target: \"<prop>:<use point>\", \"cast:<name>.<bone>\", {{cast, bone, point}}, {{prop, point}} or \
         [x, y, z]",
        v.repr()
    )
}

/// A target or a list of up to four (their middle).
fn targets(v: &Value, what: &str) -> Result<Vec<Target>> {
    match v {
        Value::Array(a) if (1..=4).contains(&a.len()) && !a.iter().any(|x| x.is_float() || x.is_integer()) => {
            a.iter().map(|x| target(x, what)).collect()
        }
        v => Ok(vec![target(v, what)?]),
    }
}

/// A `[[yarn]]` entry checked and filled; `index` its place in the file, for messages before its name is known.
pub fn normalize(spec: &Value, index: usize) -> Result<Yarn> {
    let Value::Table(tab) = spec else { bail!("yarn {index}: expected a table {{{}}}", KEYS.join(", ")) };
    let at = format!("yarn {index}");
    Table::new(tab, at.as_str()).only(&KEYS)?;
    let name = match tab.get("name").and_then(Value::as_str) {
        Some(n) if !n.is_empty() => n.to_string(),
        _ => bail!("{at}: needs `name` (its objects' prefix)"),
    };
    let at = format!("yarn {}", name.repr());
    let (Some(from), Some(ball)) = (tab.get("from"), tab.get("ball")) else {
        bail!(
            "{at}: needs `from` (where it is tied: a target) and `ball` ({{at, size}}: the ball it is wound on, at a \
             target or between two)"
        );
    };
    let from = target(from, &format!("{at} from"))?;
    let ball = self::ball(ball, &at)?;
    let bow = match tab.get("bow") {
        Some(Value::Boolean(false)) => None,
        v => {
            let none = Value::Table(Default::default());
            let b = At::new(v.unwrap_or(&none), format!("{at} bow"), &BOW_KEYS)?;
            Some(Bow {
                size: b.within("size", BOW, 0.005, 1.0)?,
                turn: b.vec("turn", [0.0; 3])?,
                at: b.vec("at", BOW_AT)?,
                wrap: match b.get("wrap") {
                    Some(Value::Boolean(false)) => None,
                    _ => Some(b.vec("wrap", WRAP)?),
                },
                wrap_at: b.vec("wrap_at", WRAP_AT)?,
            })
        }
    };
    let colour = |k: &str| match tab.get(k) {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(v) => Err(anyhow!("{at} {k} = {}: a palette slot, \"slot:slot:t\" or \"#hex\"", v.repr())),
    };
    let color = colour("color")?.unwrap_or_else(|| "love".into());
    let wind = match colour("wind")? {
        Some(w) => w,
        None if color.starts_with('#') => color.clone(),
        None => format!("{color}:text:0.3"),
    };
    let top = |k: &str, default: f64, lo: f64, hi: f64| {
        tab.get(k).map_or(Ok(default), |v| num(v, &format!("{at} {k}"), Some(lo), Some(hi)))
    };
    let radius = top("radius", RADIUS, 0.0002, 0.02)?;
    let width = tab.get("width").map(|v| keys(v, &format!("{at} width"), 0.0002, 0.02)).transpose()?;
    let sag = tab.get("sag").map_or(Ok(vec![[0.0, SAG]]), |v| keys(v, &format!("{at} sag"), 0.0, 50.0))?;
    let taut = taut(tab.get("taut"), &at)?;
    let step = top("step", 0.0, 0.0, 240.0)?;
    let step_from = tab.get("step_from").map_or(Ok(0.0), |v| num(v, &format!("{at} step_from"), None, None))?;
    let shows = tab.get("shows").map(|v| shows(v, &at)).transpose()?;
    let seed = top("seed", 1.0, 0.0, 1e9)? as u64;
    let beads = tab.get("beads").map(|v| self::beads_of(v, format!("{at} beads"))).transpose()?;
    let bud = match tab.get("bud") {
        None => None,
        Some(v) => {
            let b = At::new(v, format!("{at} bud"), &BUD_KEYS)?;
            Some(Bud { size: b.within("size", BUD, 0.003, 0.2)?, at: b.vec("at", [0.0; 3])? })
        }
    };
    let none = Vec::new();
    let list = match tab.get("via") {
        None => &none,
        Some(Value::Array(a)) => a,
        Some(_) => bail!("{at} via: [{{at, sag}}, ...]: points the thread lies over on its way from the tie"),
    };
    if list.len() > MAX_VIA {
        bail!(
            "{at} via: {} points; at most {MAX_VIA} (each run of the thread keeps 3 of its {} intervals)",
            list.len(),
            POINTS - 1
        );
    }
    let one = |(i, v): (usize, &Value)| {
        let v = At::new(v, format!("{at} via[{i}]"), &VIA_KEYS)?;
        let Some(over) = v.get("at") else { bail!("{}: needs `at` (a target the thread lies over)", v.at) };
        let sag = v.get("sag").map_or(Ok(sag.clone()), |s| keys(s, &format!("{}.sag", v.at), 0.0, 50.0))?;
        Ok(Via { at: target(over, &format!("{}.at", v.at))?, sag })
    };
    let via = list.iter().enumerate().map(one).collect::<Result<_>>()?;
    Ok(Yarn {
        name,
        from,
        ball,
        bow,
        color: Some(color),
        wind,
        radius,
        width,
        sag,
        taut,
        step,
        step_from,
        shows,
        seed,
        beads,
        bud,
        via,
    })
}

fn ball(v: &Value, at: &str) -> Result<Ball> {
    let b = At::new(v, format!("{at} ball"), &BALL_KEYS)?;
    let Some(rides) = b.get("at") else {
        bail!("{at} ball: needs `at` (a target, or a list of targets: their middle)");
    };
    let offset = b.vec("offset", [0.0; 3])?;
    let shape = b.get("shape");
    let mut out = Ball {
        at: targets(rides, &format!("{at} ball.at"))?,
        offset,
        size: b.within("size", BALL, 0.01, 1.0)?,
        holds: b.within("holds", HOLDS, 0.5, 1e4)?,
        keys: Vec::new(),
        damp: b.within("damp", DAMP, 0.0, 2.0)?,
        face: b.vec("face", [0.0, -1.0, 0.0])?,
        shape: match shape.map_or(Some("yarn"), Value::as_str) {
            Some("yarn") => Shape::Yarn,
            Some("bauble") => Shape::Bauble,
            Some("none") => Shape::None,
            _ => bail!("{at} ball.shape = {}: one of {}", shape.repr(), SHAPES.join(", ")),
        },
    };
    if DVec3::from(out.face).length() < 1e-6 {
        bail!("{at} ball.face: a direction (the way the bauble's ring faces), not zero");
    }
    match b.get("keys") {
        None => {}
        Some(Value::Array(list)) => {
            for (i, k) in list.iter().enumerate() {
                let k = At::new(k, format!("{at} ball.keys[{i}]"), &BALL_KEY_KEYS)?;
                let (Some(t), Some(rides)) = (k.get("t"), k.get("at")) else {
                    bail!("{}: needs `t` (the clip second it changes hands on) and `at`", k.at);
                };
                out.keys.push(BallKey {
                    t: num(t, &format!("{}.t", k.at), None, None)?,
                    at: targets(rides, &format!("{}.at", k.at))?,
                    offset: k.vec("offset", offset)?,
                });
            }
        }
        Some(_) => bail!("{at} ball.keys: [{{t, at, offset}}, ...]: from each `t` on, the ball rides that `at`"),
    }
    out.keys.sort_by(|a, b| np::order(a.t, b.t));
    Ok(out)
}

fn taut(v: Option<&Value>, at: &str) -> Result<Vec<Taut>> {
    let list = match v {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a,
        Some(_) => bail!("{at} taut: a list of clip seconds or of tables {{t, until, ease, jerk, twang}}"),
    };
    let mut out = Vec::with_capacity(list.len());
    for (i, e) in list.iter().enumerate() {
        let at = format!("{at} taut[{i}]");
        if e.is_float() || e.is_integer() {
            let t = num(e, &format!("{at}.t"), None, None)?;
            out.push(Taut { t, until: f64::INFINITY, ease: EASE, jerk: JERK, twang: 1.0 });
            continue;
        }
        let e = At::new(e, at, &TAUT_KEYS)?;
        let Some(t) = e.get("t") else { bail!("{}: needs `t` (the clip second it snaps taut on)", e.at) };
        let t = num(t, &format!("{}.t", e.at), None, None)?;
        let until = e.get("until").map_or(Ok(f64::INFINITY), |v| num(v, &format!("{}.until", e.at), None, None))?;
        if until <= t {
            bail!("{}: until = {} is not after t = {}", e.at, g(until), g(t));
        }
        out.push(Taut {
            t,
            until,
            ease: e.within("ease", EASE, 0.0, 30.0)?,
            jerk: e.within("jerk", JERK, 0.0, 1.0)?,
            twang: e.within("twang", 1.0, 0.0, 4.0)?,
        });
    }
    out.sort_by(|a: &Taut, b| np::order(a.t, b.t));
    for i in 1..out.len() {
        // a snap while taut ends the one before
        out[i - 1].until = out[i - 1].until.min(out[i].t);
    }
    Ok(out)
}

fn shows(v: &Value, at: &str) -> Result<Vec<[f64; 2]>> {
    let rows: Option<Vec<&[Value]>> = v
        .as_array()
        .filter(|a| !a.is_empty())
        .and_then(|a| a.iter().map(|k| k.as_array().map(Vec::as_slice).filter(|k| k.len() == 2)).collect());
    let Some(rows) = rows else { bail!("{at} shows: [[from, to], ...] clip seconds") };
    let what = format!("{at} shows");
    let one = |k: &[Value]| Ok([num(&k[0], &what, None, None)?, num(&k[1], &what, None, None)?]);
    let mut out = rows.into_iter().map(one).collect::<Result<Vec<_>>>()?;
    out.sort_by(|a, b| np::order(a[0], b[0]).then(np::order(a[1], b[1])));
    if out.iter().any(|w| w[1] <= w[0]) {
        bail!("{at} shows: each window's `to` after its `from`");
    }
    Ok(out)
}

fn beads_of(v: &Value, at: String) -> Result<Beads> {
    let v = At::new(v, at, &BEAD_KEYS)?;
    let mut b = Beads {
        count: v.within("count", 12.0, 1.0, 200.0)? as usize,
        size: v.within("size", 0.012, 0.001, 0.2)?,
        from: v.within("from", 0.12, 0.0, 1.0)?,
        to: v.within("to", 0.94, 0.0, 1.0)?,
        every: v.within("every", 3.0, 1.0, 200.0)? as usize,
        gain: v.within("gain", 0.7, 0.0, 10.0)?,
        attack: v.within("attack", 0.04, 0.0, 2.0)?,
        decay: v.within("decay", 0.3, 0.01, 10.0)?,
        pulse: Vec::new(),
    };
    if b.to < b.from {
        bail!("{}: to = {} before from = {} (shares of the thread from the tie)", v.at, g(b.to), g(b.from));
    }
    let what = format!("{}.pulse", v.at);
    b.pulse = match v.get("pulse") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.iter().map(|t| num(t, &what, None, None)).collect::<Result<_>>()?,
        Some(_) => bail!("{what}: [t, ...] clip seconds (one bead in `every` swells ON each)"),
    };
    b.pulse.sort_by(|a, b| np::order(*a, *b));
    Ok(b)
}

impl Yarn {
    /// Its objects: what each is, and its name (beads from 0 at the tie's end).
    pub fn names(&self) -> Vec<(String, String)> {
        let n = &self.name;
        let part = |p: &str| (p.to_string(), format!("{n}_{p}"));
        let mut out = vec![("root".to_string(), n.clone()), part("thread"), part("ball"), part("bow")];
        out.extend(self.bud.map(|_| part("bud")));
        out.extend((0..self.beads.as_ref().map_or(0, |b| b.count)).map(|k| part(&format!("bead{k}"))));
        out
    }

    /// The materials' names: the yarn (the thread, the ball, the bow) and the strands wound on the ball.
    pub fn materials(&self) -> [String; 2] {
        [format!("{}_yarn", self.name), format!("{}_wind", self.name)]
    }
}

// ----------------------------------------------------------------------------------------------------- the motion
/// The pose held on clip second `t`: the last of the poses' times (sorted) at or before it.
pub fn held_index(ts: &[f64], t: f64) -> usize {
    np::searchsorted_right(ts, t + 1e-9).saturating_sub(1).min(ts.len() - 1)
}

/// The sag (m at the thread's middle) at the poses' times: the eased `keys` (the thread's `sag`, or a `via` run's), 0 while
/// a snap holds it taut (from the pose held on its `t` to its `until`), eased back in over its `ease` after that.
pub fn sag(p: &Yarn, ts: &[f64], keys: &[[f64; 2]]) -> Vec<f64> {
    let mut h = eased_keys(ts, keys);
    for e in &p.taut {
        let t0 = ts[held_index(ts, e.t)];
        for (h, &t) in h.iter_mut().zip(ts) {
            if t >= t0 - 1e-9 && t < e.until {
                *h = 0.0;
            }
            if t >= e.until && e.ease > 0.0 {
                *h *= smoothstep((t - e.until) / e.ease);
            }
        }
    }
    h.iter_mut().for_each(|h| *h = h.max(0.0));
    h
}

/// A snap of the thread inside the poses' times.
#[derive(Clone, Copy, Debug)]
pub struct Snap {
    /// the pose held on it
    pub pose: usize,
    pub event: Taut,
    /// the sag it took up (m)
    pub took: f64,
}

/// The `taut` events inside `ts`, with the sag `h` each took up.
pub fn snaps(p: &Yarn, ts: &[f64], h: &[f64]) -> Vec<Snap> {
    p.taut
        .iter()
        .filter(|e| e.t >= ts[0] - 1e-9 && e.t <= ts[ts.len() - 1] + 1e-9)
        .map(|e| {
            let pose = held_index(ts, e.t);
            Snap { pose, event: *e, took: if pose > 0 { h[pose - 1] } else { 0.0 } }
        })
        .collect()
}

/// How far the ball is pulled toward the tie at the poses' times: each snap's `jerk` on the pose held on it, springing back
/// (a little past) after.
pub fn jerk(ts: &[f64], snaps: &[Snap]) -> Vec<f64> {
    let one = |t: f64, s: &Snap| {
        let tau = t - ts[s.pose];
        if tau < -1e-9 {
            return 0.0;
        }
        s.event.jerk * (-tau / JERK_DECAY).exp() * (2.0 * PI * tau / JERK_PERIOD).cos()
    };
    ts.iter().map(|&t| snaps.iter().fold(0.0, |x, s| x + one(t, s))).collect()
}

/// The whip across the thread at the poses' times (m at its middle, along the way it sagged): each snap's share of the sag
/// it took up (at most a tenth of the span), the other way on each pose after it (on twos a vibration is two poses that
/// trade places), dying away.
pub fn twang(ts: &[f64], snaps: &[Snap], spans: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; ts.len()];
    for s in snaps {
        let a0 = (TWANG * s.event.twang * s.took).min(0.1 * spans[s.pose]);
        if a0 <= 0.0 {
            continue;
        }
        for j in s.pose..ts.len() {
            let amp = a0 * (-(ts[j] - ts[s.pose]) / TWANG_DECAY).exp();
            if amp < 1e-4 {
                break;
            }
            let k = j - s.pose;
            out[j] += amp * if k == 0 { 0.0 } else if k % 2 == 1 { -1.0 } else { 1.0 };
        }
    }
    out
}

/// The thread's own length over a chord `span` with a sag `h` at its middle (a parabola: d + 8 h^2 / 3 d).
pub fn length_of(span: f64, h: f64) -> f64 {
    span + 8.0 * h * h / (3.0 * span.max(1e-6))
}

/// The thread from `a` to `b` with a sag `h` (m at the middle, along gravity square to the chord) and a whip `whip` (m at
/// the middle, the same way: + down) over it.
pub fn hang(a: DVec3, b: DVec3, h: f64, whip: f64, out: &mut [DVec3]) {
    let d = b - a;
    let dist = d.length();
    sag_thread(a, b, length_of(dist, h), DVec3::X, out);
    if whip != 0.0 {
        let c = unit_or(d, DVec3::X);
        let down = unit_or(-DVec3::Z + c.z * c, DVec3::X); // gravity square to the chord
        let last = (out.len() - 1) as f64;
        for (i, p) in out.iter_mut().enumerate() {
            let u = i as f64 / last;
            *p += 4.0 * u * (1.0 - u) * whip * down;
        }
    }
}

/// The thread's `n - 1` intervals shared out over its runs of chords `spans` (m): as the square root of each chord, at
/// least 3 each (a short run over a pillow keeps a curve, a long one out of the window its smoothness).
pub fn shares(spans: &[f64], n: usize) -> Vec<usize> {
    let w: Vec<f64> = spans.iter().map(|s| s.max(1e-6).sqrt()).collect();
    let (whole, spare) = (np::sum(&w), (n - 1 - 3 * w.len()) as f64);
    let mut out: Vec<usize> = w.iter().map(|w| 3 + (spare * w / whole).floor() as usize).collect();
    let longest = (0..w.len()).fold(0, |b, i| if w[i] > w[b] { i } else { b });
    out[longest] += n - 1 - out.iter().sum::<usize>();
    out
}

/// The unit vector from a ball's middle `c` to where the thread leaves it: square to the way the thread goes (to `toward`),
/// on the upper side (yarn comes off the top of a ball held in the paws).
pub fn ball_side(c: DVec3, toward: DVec3) -> DVec3 {
    let d = unit_or(toward - c, -DVec3::Y);
    let up = DVec3::Z - d.z * d;
    unit_or(if up.length() < 1e-6 { DVec3::X - d.x * d } else { up }, DVec3::X)
}

/// Rotation by `ang` radians about the unit `axis`.
fn rotation(axis: DVec3, ang: f64) -> DMat3 {
    let DVec3 { x, y, z } = axis;
    let (s, c) = ang.sin_cos();
    let k = 1.0 - c;
    DMat3::from_cols(
        DVec3::new(c + x * x * k, y * x * k + z * s, z * x * k - y * s),
        DVec3::new(x * y * k - z * s, c + y * y * k, z * y * k + x * s),
        DVec3::new(x * z * k + y * s, y * z * k - x * s, c + z * z * k),
    )
}

/// Quaternions (w, x, y, z) of rotations, each on the side of the one before (no flips).
pub fn quats(rot: &[DMat3]) -> Vec<[f64; 4]> {
    let mut out: Vec<[f64; 4]> = Vec::with_capacity(rot.len());
    for m in rot {
        let r = |i: usize, j: usize| m.col(j)[i];
        let tr = r(0, 0) + r(1, 1) + r(2, 2);
        let mut q = [0.0; 4];
        if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            q = [0.25 * s, (r(2, 1) - r(1, 2)) / s, (r(0, 2) - r(2, 0)) / s, (r(1, 0) - r(0, 1)) / s];
        } else {
            let k = if r(0, 0) > r(1, 1) && r(0, 0) > r(2, 2) {
                0
            } else if r(1, 1) > r(2, 2) {
                1
            } else {
                2
            };
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let (lo, hi) = (i.min(j), i.max(j));
            let s = (1.0 + r(k, k) - r(lo, lo) - r(hi, hi)).sqrt() * 2.0;
            q[0] = (r(j, i) - r(i, j)) / s;
            q[1 + k] = 0.25 * s;
            q[1 + i] = (r(i, k) + r(k, i)) / s;
            q[1 + j] = (r(j, k) + r(k, j)) / s;
        }
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let back = out.last().is_some_and(|p| (0..4).map(|k| p[k] * q[k]).sum::<f64>() < 0.0);
        out.push(q.map(|x| if back { -(x / n) } else { x / n }));
    }
    out
}

/// The middle of a ball hung `length` m under a moving `pivot` at the times `ts`: a damped pendulum (damping ratio `damp`)
/// driven by the pivot's motion, hanging straight down at rest on the first pose. Integrated in substeps of at most 1/240 s,
/// the pivot moved linearly between poses (position-based: the rod is a constraint). A pivot that jumps between two poses (a
/// cut that moves her, a change of hands: further than the rod and faster than [`JUMP_SPEED`]) re-hangs the ball at rest
/// under its new place: no swing is carried across the jump.
pub fn swing(ts: &[f64], pivot: &[DVec3], length: f64, damp: f64) -> Vec<DVec3> {
    const G: f64 = 9.81;
    let Some(&first) = pivot.first() else { return Vec::new() };
    let l = length.max(1e-4);
    let c = 2.0 * damp * (G / l).sqrt(); // 1/s: the damping of its velocity
    let hang = DVec3::new(0.0, 0.0, -l);
    let (mut p, mut v) = (first + hang, DVec3::ZERO);
    let mut out = vec![p];
    for i in 1..ts.len() {
        let dt = ts[i] - ts[i - 1];
        let step = pivot[i] - pivot[i - 1];
        let far = step.length();
        if far > l && far > JUMP_SPEED * dt {
            (p, v) = (pivot[i] + hang, DVec3::ZERO);
            out.push(p);
            continue;
        }
        let k = ((dt * 240.0 - 1e-9).ceil() as i64).max(1);
        let hs = dt / k as f64;
        for j in 1..=k {
            let q = pivot[i - 1] + step * (j as f64 / k as f64);
            let new = p + v * (1.0 - c * hs) * hs + DVec3::new(0.0, 0.0, -G) * hs * hs;
            let d = new - q;
            let new = q + d * (l / d.length().max(1e-9));
            v = (new - p) / hs.max(1e-9);
            p = new;
        }
        out.push(p);
    }
    out
}

/// A hung bauble's turn: its +z (cap and hook) toward the pivot, its -y (the ring) as near `face` as that leaves it.
pub fn hung_rot(ball: DVec3, pivot: DVec3, face: DVec3) -> DMat3 {
    let u = unit_or(pivot - ball, DVec3::Z);
    let f = face / face.length();
    let front = f - u.dot(f) * u;
    let front = unit_or(if front.length() < 1e-6 { u.cross(DVec3::X) } else { front }, -DVec3::Y);
    DMat3::from_cols((-front).cross(u), -front, u)
}

/// A snap as a report tells it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Snapped {
    pub t: f64,
    /// the time of the pose held on it
    pub pose: f64,
    pub took_m: f64,
}

/// The yarn at the poses' times.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Plan {
    /// [`POINTS`] a pose, from the tie
    pub points: Vec<DVec3>,
    pub ball: Vec<DVec3>,
    pub radius: Vec<f64>,
    #[serde(serialize_with = "crate::marionette::world::as_rows")]
    pub rot: Vec<DMat3>,
    pub sag: Vec<f64>,
    /// the ball's own run's, as `length` without `via` points
    pub span: Vec<f64>,
    pub length: Vec<f64>,
    pub jerk: Vec<f64>,
    pub twang: Vec<f64>,
    /// m paid out since the first pose: + unwound
    pub paid: Vec<f64>,
    pub snaps: Vec<Snapped>,
}

/// The yarn from the tie's world point `a` and the ball's resting middle `c` at the poses' times `ts` (clip seconds,
/// sorted). The ball's turn and size run pose after pose (each pose's size moves where the thread leaves it). `vias`: the
/// places, at each pose, of the `via` points the thread lies over from the tie: the ball's numbers are then the last run's
/// (from the last via point), `length` the whole thread's.
pub fn plan(p: &Yarn, ts: &[f64], a: &[DVec3], c: &[DVec3], vias: &[Vec<DVec3>]) -> Plan {
    let n = ts.len();
    let h = sag(p, ts, &p.sag);
    let sn = snaps(p, ts, &h);
    let last = vias.last().map_or(a, Vec::as_slice);
    let r0 = 0.5 * p.ball.size;
    let mut out = Plan {
        snaps: sn
            .iter()
            .map(|s| Snapped { t: s.event.t, pose: ts[s.pose], took_m: np::py_round(s.took, 3) })
            .collect(),
        ..Default::default()
    };
    let ends: Vec<DVec3> = if p.ball.shape == Shape::Yarn {
        out.jerk = jerk(ts, &sn);
        let mut turned = DMat3::IDENTITY;
        let mut r = r0;
        let (mut first, mut before) = (None, 0.0);
        for i in 0..n {
            let toward = unit_or(last[i] - c[i], DVec3::Y);
            let ball = c[i] + out.jerk[i] * toward;
            let side = ball_side(ball, last[i]);
            let d = last[i] - (ball + r * side); // from where the thread leaves
            let span = d.length();
            let l = length_of(span, h[i]);
            let from = *first.get_or_insert_with(|| {
                before = l;
                l
            });
            let left = (1.0 - (l - from).max(0.0) / p.ball.holds).max(LEAST);
            let dl = l - before;
            if dl.abs() > 1e-9 {
                // the ball turns its surface off with the yarn it pays out
                let u = unit_or(d, toward);
                let axis = unit_or(side.cross(u), DVec3::X);
                let most = SPIN.to_radians();
                turned = rotation(axis, (dl / r.max(1e-6)).clamp(-most, most)) * turned;
            }
            before = l;
            r = r0 * left.powf(1.0 / 3.0);
            out.ball.push(ball);
            out.radius.push(r);
            out.rot.push(turned);
            out.span.push(span);
            out.length.push(l);
        }
        (0..n).map(|i| out.ball[i] + out.radius[i] * ball_side(out.ball[i], last[i])).collect()
    } else {
        // a cord whose end is held in the fist: a bauble hangs from it by its hook and swings (or the cord's end alone); it
        // keeps its size and pays nothing out
        out.span = (0..n).map(|i| (last[i] - c[i]).length()).collect();
        out.length = out.span.iter().zip(&h).map(|(s, h)| length_of(*s, *h)).collect();
        out.jerk = vec![0.0; n];
        out.radius = vec![r0; n];
        if p.ball.shape == Shape::Bauble {
            out.ball = swing(ts, c, r0 * BAUBLE_TOP, p.ball.damp);
            out.rot = (0..n).map(|i| hung_rot(out.ball[i], c[i], p.ball.face.into())).collect();
        } else {
            out.ball = c.to_vec();
            out.rot = vec![DMat3::IDENTITY; n];
        }
        c.to_vec()
    };
    out.twang = twang(ts, &sn, &out.span);
    out.points = vec![DVec3::ZERO; n * POINTS];
    if vias.is_empty() {
        for (i, line) in out.points.chunks_exact_mut(POINTS).enumerate() {
            hang(a[i], ends[i], h[i], out.twang[i], line);
        }
    } else {
        out.length = chain(p, ts, a, vias, &ends, &h, &out.twang, &mut out.points);
    }
    let first = out.length.first().copied().unwrap_or(0.0);
    out.paid = out.length.iter().map(|l| l - first).collect();
    out.sag = h;
    out
}

/// The thread over its `via` points, [`POINTS`] a pose into `out`: the runs before the last hang by their own `via` sags
/// (snapped taut with the rest of it), each with its own twang; the last is the thread's own (`h_last`, `whip_last`).
/// Returns the runs' lengths summed.
#[allow(clippy::too_many_arguments)]
fn chain(
    p: &Yarn,
    ts: &[f64],
    tie: &[DVec3],
    vias: &[Vec<DVec3>],
    end: &[DVec3],
    h_last: &[f64],
    whip_last: &[f64],
    out: &mut [DVec3],
) -> Vec<f64> {
    let stops: Vec<&[DVec3]> =
        std::iter::once(tie).chain(vias.iter().map(Vec::as_slice)).chain(std::iter::once(end)).collect();
    let spans: Vec<Vec<f64>> =
        stops.windows(2).map(|w| w[0].iter().zip(w[1]).map(|(a, b)| (*b - *a).length()).collect()).collect();
    let ns = shares(&spans.iter().map(|s| s[0]).collect::<Vec<_>>(), POINTS);
    let mut total = vec![0.0; ts.len()];
    let mut from = 0;
    for (k, span) in spans.iter().enumerate() {
        let own;
        let (h, whip) = if k < vias.len() {
            let h = sag(p, ts, &p.via[k].sag);
            let whip = twang(ts, &snaps(p, ts, &h), span);
            own = (h, whip);
            (&own.0[..], &own.1[..])
        } else {
            (h_last, whip_last)
        };
        for (i, line) in out.chunks_exact_mut(POINTS).enumerate() {
            // two runs share the point between them: the first one's stands
            let seam = line[from];
            hang(stops[k][i], stops[k + 1][i], h[i], whip[i], &mut line[from..=from + ns[k]]);
            if k > 0 {
                line[from] = seam;
            }
            total[i] += length_of(span[i], h[i]);
        }
        from += ns[k];
    }
    total
}

/// The beads strung on the thread at the poses' times: their middles, spread evenly from `from` to `to` of the thread's
/// points (a pose's after another's, [`POINTS`] each, from the tie), and their scale: 1, swelling to 1 + gain ON each
/// `pulse` time for one bead in `every` (the next one on each pulse: bead k on pulse j when (k - j) % every == 0), up over
/// `attack` s before it and dying over `decay` s after.
pub fn beads(b: &Beads, ts: &[f64], points: &[DVec3]) -> (Vec<DVec3>, Vec<f64>) {
    let share = np::linspace(b.from, b.to, b.count);
    let (mut at, mut scale) = (Vec::with_capacity(ts.len() * b.count), Vec::with_capacity(ts.len() * b.count));
    for (t, line) in ts.iter().zip(points.chunks_exact(POINTS)) {
        let swell: Vec<f64> = b
            .pulse
            .iter()
            .map(|p| {
                let dt = t - p;
                if dt < 0.0 {
                    let up = (1.0 + dt / b.attack.max(1e-6)).clamp(0.0, 1.0);
                    up * up
                } else {
                    (-dt / b.decay).exp()
                }
            })
            .collect();
        for (k, u) in share.iter().enumerate() {
            let u = u * (POINTS - 1) as f64;
            let i = (u.floor() as usize).min(POINTS - 2);
            let w = u - i as f64;
            at.push(line[i] * (1.0 - w) + line[i + 1] * w);
            let mine = swell.iter().enumerate().filter(|(j, _)| (k as i64 - *j as i64) % b.every as i64 == 0);
            scale.push(mine.fold(1.0, |s, (_, e)| s + b.gain * e));
        }
    }
    (at, scale)
}

/// Whether the yarn is drawn at clip second `t` (inside a `shows` window; everywhere without one).
pub fn shown(p: &Yarn, t: f64) -> bool {
    p.shows.as_ref().is_none_or(|w| w.iter().any(|[a, b]| t >= a - 1e-9 && t < b - 1e-9))
}

/// What the ball rides at each of the poses' times: its own `at` and `offset`, and from the pose held on each of its `keys`'
/// `t` on, the key's (the member that holds it changes on a cut).
pub fn ball_rides<'a>(p: &'a Yarn, ts: &[f64]) -> Vec<(&'a [Target], [f64; 3])> {
    let mut out = vec![(&p.ball.at[..], p.ball.offset); ts.len()];
    for k in &p.ball.keys {
        if ts.last().is_some_and(|t| k.t <= t + 1e-9) {
            out[held_index(ts, k.t)..].fill((&k.at, k.offset));
        }
    }
    out
}

/// Where the yarn's tie and ball are at its poses, and its plan from there.
#[derive(Clone, Debug)]
pub struct Laid {
    /// How the bow is turned at each pose.
    pub bow: Vec<DMat3>,
    /// Where the bud is at each pose, when there is one (it turns with what the yarn is tied to).
    pub bud: Option<Vec<DVec3>>,
    pub plan: Plan,
}

/// The yarn at its poses' times `ts` from the scene: `tied` the world point it is tied to and `turn` the unscaled turn of
/// what that rides, at each pose; `place` the world point of a target the ball rides at a pose; `vias` as [`plan`] takes
/// them. The thread starts at the bow's knot; the ball rests at the middle of its targets, moved by its offset.
pub fn laid(
    p: &Yarn,
    ts: &[f64],
    tied: &[DVec3],
    turn: &[DMat3],
    place: impl Fn(&Target, usize) -> DVec3,
    vias: &[Vec<DVec3>],
) -> Laid {
    let (own, knot) = p.bow.as_ref().map_or((DMat3::IDENTITY, DVec3::ZERO), |b| {
        let angles = b.turn.map(|a| a.to_radians() as f32);
        (Euler::new(angles, EulerOrder::Xyz).to_matrix().into(), b.at.into())
    });
    let bow: Vec<DMat3> = turn.iter().map(|m| *m * own).collect();
    let a: Vec<DVec3> = tied.iter().zip(&bow).map(|(t, m)| *t + *m * knot).collect();
    let rest = |(i, (at, offset)): (usize, (&[Target], [f64; 3]))| {
        at.iter().map(|t| place(t, i)).sum::<DVec3>() / at.len() as f64 + DVec3::from(offset)
    };
    let c: Vec<DVec3> = ball_rides(p, ts).into_iter().enumerate().map(rest).collect();
    let bud = p.bud.as_ref().map(|b| tied.iter().zip(turn).map(|(t, m)| *t + *m * DVec3::from(b.at)).collect());
    Laid { bow, bud, plan: plan(p, ts, &a, &c, vias) }
}

// ----------------------------------------------------------------------------------------------------- the meshes
/// A sphere of radius 1 (a lathe of a half circle about z).
fn sphere(seg: usize, rings: usize) -> Mesh {
    let mut profile: Vec<DVec2> = np::linspace(-0.5 * PI, 0.5 * PI, rings + 1)
        .into_iter()
        .map(|a| DVec2::new(a.cos(), a.sin()))
        .collect();
    profile[0].x = 0.0;
    profile[rings].x = 0.0;
    shell::lathe(&profile, LatheOpts { seg, ..Default::default() })
}

fn ring(path: &[DVec3], r: f64, sides: usize, mat: u16, up: DVec3) -> Mesh {
    shell::tube(path, r, TubeOpts { sides, caps: [false; 2], closed: true, mat, up, ..Default::default() })
}

fn rod(path: &[DVec3], r: f64, sides: usize, up: DVec3) -> Mesh {
    shell::tube(path, r, TubeOpts { sides, up, ..Default::default() })
}

/// A turn in `n` angles, the last not on the first.
fn turn(n: usize) -> impl Iterator<Item = f64> {
    let mut a = np::linspace(0.0, 2.0 * PI, n + 1);
    a.pop();
    a.into_iter()
}

/// The ball at radius 1 (the stage scales it): a sphere of the yarn (material 0) with `strands` strands of yarn (material
/// 1) wound round it on great circles at random tilts, lying on it, each `radius_yarn` thick (in units of the ball's
/// radius).
pub fn ball_mesh(radius_yarn: f64, seed: u64, strands: usize) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut parts = vec![sphere(28, 14)];
    for _ in 0..strands {
        let axis = unit_or(DVec3::from_slice(&rng.standard_normals(3)), DVec3::X);
        let e1 = unit_or(axis.cross(if axis.z.abs() < 0.9 { DVec3::Z } else { DVec3::X }), DVec3::X);
        let e2 = axis.cross(e1);
        let r = 1.0 + 0.4 * radius_yarn;
        let path: Vec<DVec3> = turn(48).map(|a| r * (a.cos() * e1 + a.sin() * e2)).collect();
        parts.push(ring(&path, radius_yarn, 6, 1, DVec3::Z));
    }
    merge(parts)
}

/// A bow's loop: a teardrop of yarn from the knot out to `side` (+1 its frame's +x, -1 -x), in the face plane (x, z).
fn bow_loop(size: f64, side: f64) -> impl Iterator<Item = DVec3> {
    turn(32).map(move |a| {
        let out = 1.0 - a.cos();
        DVec3::new(
            side * (0.5 * (0.5 * size) * out),
            -0.15 * size * out / 2.0 * 0.3,
            0.28 * size * a.sin() * (0.35 + 0.65 * out / 2.0) + 0.06 * size * out / 2.0,
        )
    })
}

/// A tail of the bow: from the knot down and out, a little wave in it.
fn bow_tail(size: f64, side: f64) -> impl Iterator<Item = DVec3> {
    np::linspace(0.0, 1.0, 12).into_iter().map(move |s| {
        let x = side * (0.18 * size * s + 0.03 * size * (PI * s * 2.0).sin());
        DVec3::new(x, -0.02 * size * s, -0.55 * size * s)
    })
}

/// The bow in the tie's frame (x across the face it is on, -y out of it, z up along what it is tied to): a ring of yarn
/// round what the tie is on (`wrap`: an ellipse across and through in the frame's x, y, its middle at `wrap_at`), and at
/// `at` (the knot: the thread starts there) two loops, two tails and a knot, the yarn running from the ring's nearest side
/// to the knot.
pub fn bow_mesh(bow: &Bow, radius: f64) -> Mesh {
    let mut parts = Vec::new();
    let at = DVec3::from(bow.at);
    if let Some([w, h]) = bow.wrap {
        let (wx, wy) = (0.5 * w + radius, 0.5 * h + radius);
        let path: Vec<DVec3> =
            turn(40).map(|a| DVec3::new(wx * a.cos(), wy * a.sin(), 0.0) + DVec3::from(bow.wrap_at)).collect();
        parts.push(ring(&path, radius, 6, 0, DVec3::Z));
        let near = path.iter().fold(path[0], |b, p| if (*p - at).length() < (b - at).length() { *p } else { b });
        if (near - at).length() > 2.0 * radius {
            let run: Vec<DVec3> = (0..6).map(|i| near + (at - near) * (i as f64 / 5.0)).collect();
            parts.push(rod(&run, radius, 6, DVec3::Z));
        }
    }
    for side in [1.0, -1.0] {
        let path: Vec<DVec3> = bow_loop(bow.size, side).map(|p| p + at).collect();
        parts.push(ring(&path, radius, 6, 0, DVec3::Z));
        let path: Vec<DVec3> = bow_tail(bow.size, side).map(|p| p + at).collect();
        parts.push(rod(&path, radius, 6, DVec3::Z));
    }
    let k = (1.8 * radius).max(0.07 * bow.size); // the knot: the loops' middle reads at any size
    parts.push(sphere(10, 6).scaled(DVec3::new(k * 1.3, k, k)).moved(at));
    merge(parts)
}

/// A bauble at radius 1 (the stage scales it), its middle at the origin: a plain ball (material 0) with a ring standing
/// proud on its front (-y) face (material 1, a wheel's ring), a cap on top (material 0) and the hook's loop over it up to
/// [`BAUBLE_TOP`] (material 0), the loop in the x-z plane.
pub fn bauble_mesh() -> Mesh {
    let a: f64 = 0.45; // the ring's radius on the face
    let face = shell::torus_path(a, 40, Plane::Xz, DVec3::new(0.0, -(1.0 - a * a).sqrt() - 0.02, 0.0));
    let cap = [(0.0, 0.9), (0.3, 0.9), (0.3, 1.12), (0.22, 1.18), (0.0, 1.18)].map(|(x, z)| DVec2::new(x, z));
    let hook = 0.5 * (BAUBLE_TOP - 1.18) - 0.035; // the loop's radius: from the cap's top to the hook's top
    let loop_ = shell::torus_path(hook, 24, Plane::Xz, DVec3::new(0.0, 0.0, 1.18 + hook + 0.035));
    merge([
        sphere(28, 14),
        ring(&face, 0.06, 8, 1, DVec3::Y),
        shell::lathe(&cap, LatheOpts { seg: 20, ..Default::default() }),
        ring(&loop_, 0.035, 6, 0, DVec3::Y),
    ])
}

/// A bead (a little bulb) `size` m across, its middle at the origin.
pub fn bead_mesh(size: f64) -> Mesh {
    sphere(12, 6).scaled(DVec3::splat(0.5 * size))
}

/// An earbud `size` m across at the tie (its frame: x across, -y out of what it is on, z up): a squat bud with a stem going
/// down out of it.
pub fn bud_mesh(size: f64) -> Mesh {
    let stem = [DVec3::new(0.0, 0.0, -0.3 * size), DVec3::new(0.0, 0.0, -1.1 * size)];
    merge([sphere(14, 7).scaled(DVec3::new(0.5, 0.42, 0.5) * size), rod(&stem, 0.16 * size, 8, DVec3::X)])
}
