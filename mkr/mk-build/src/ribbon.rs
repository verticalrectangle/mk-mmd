//! 3D paint ribbons in the scene (docs/design.md: Ribbons): `[[ribbon]]` entries checked ([`check`]), their centre lines
//! (an orbit round a bone, a spiral up a body, a swoop through points, a fall out of a prop's nozzle, each optionally led
//! out of that nozzle and ending in a pile), resampled evenly with the direction their flat side faces, a crayon's
//! hand-drawn wobble, the draw-on clock ([`clock`], [`clock_keys`]), the beat pulses ([`pulse_keys`]) and the push that
//! keeps a ribbon clear of the cast's bodies ([`push_clear`]). The `ribbons` stage resolves the targets, makes the
//! geometry and keys the clock.
//!
//! A ribbon's state at a clip second is (grow, tail): it shows from `tail * L` to `grow * L` of its arc length L. It draws
//! on over `draw` (grow 0 -> 1, eased), then optionally `retract`s (grow 1 -> 0: the stroke rewinds into its start) or is
//! `chase`d (tail 0 -> 1: it leaves along its own path); both ends are rounded caps one radius long.
//!
//! Frames, counts and choices grade A; positions within 1e-9 of the Python.

use crate::lanes;
use crate::maths::{along, along_points, arclen, gradient, tangents, unit};
use crate::path;
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{self, Repr, g};
use mk_base::rng::Rng;
use mk_base::table::Table;
use serde::Serialize;
use std::f64::consts::PI;
use toml::Value;

pub const STYLES: [&str; 3] = ["crayon", "toothpaste", "neon"];
pub const PATHS: [&str; 4] = ["orbit", "spiral", "swoop", "fall"];
pub const EASES: [&str; 4] = ["linear", "smooth", "in", "out"];
/// A toothpaste's stripes, round its profile.
pub const STRIPES: [&str; 5] = ["love", "gold", "foam", "iris", "rose"];
/// A crayon's wobble, as a share of its width.
pub const WOBBLE: f64 = 0.3;
/// A neon's glow shell: its radius in half widths, its light as a share of the ribbon's.
pub const HALO: Halo = Halo { size: 4.0, strength: 0.35 };
/// A neon's emission.
pub const GLOW: f64 = 6.0;
/// How far out of a halo's radius its glow still shows (the clearance counts that much).
pub const HALO_SEEN: f64 = 0.55;
/// Clearance kept from the bodies (m).
pub const MARGIN: f64 = 0.03;
/// Spacing of the raw centre lines before the even resample (m).
pub const RAW_STEP: f64 = 0.004;

pub const TOP: [&str; 28] = [
    "name", "style", "orbit", "spiral", "swoop", "fall", "from", "pile", "draw", "ease", "retract", "chase", "width",
    "thickness", "color", "stripes", "glow", "halo", "wobble", "seed", "pulse", "ride", "clear", "at", "face", "squeeze",
    "spacing", "shadow",
];

fn known(table: &str) -> &'static [&'static str] {
    match table {
        "orbit" => &["around", "radius", "height", "rise", "turns", "start", "tilt"],
        "spiral" => &["around", "radius", "bottom", "top", "turns", "start"],
        "swoop" => &["points", "cast", "closed"],
        "fall" => &["reach", "floor"],
        "pile" => &["turns", "radius", "shrink", "step"],
        "pulse" => &["lane", "hits", "gain", "attack", "decay", "min_db", "every", "from", "to"],
        "clear" => &["margin", "cast"],
        _ => &["size", "strength"],
    }
}

// ------------------------------------------------------------------------------------------------ what an entry says
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Style {
    Crayon,
    Toothpaste,
    Neon,
}

/// What a style's ribbon is unless its entry says otherwise.
#[derive(Clone, Copy, Debug)]
pub struct StyleDefaults {
    /// metres
    pub width: f64,
    /// its thickness as a share of its width
    pub flat: f64,
    pub color: Option<&'static str>,
    pub shadow: bool,
}

impl Style {
    pub fn defaults(self) -> StyleDefaults {
        match self {
            Style::Crayon => StyleDefaults { width: 0.05, flat: 0.45, color: Some("love"), shadow: true },
            Style::Toothpaste => StyleDefaults { width: 0.056, flat: 1.0, color: None, shadow: true },
            Style::Neon => StyleDefaults { width: 0.03, flat: 0.15, color: Some("iris"), shadow: false },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ease {
    Linear,
    Smooth,
    In,
    Out,
}

impl Ease {
    /// The share of a move done at `u` (0..1) of its time: linear, smooth (smoothstep), in (quadratic), out.
    pub fn at(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Ease::Linear => u,
            Ease::Smooth => u * u * (3.0 - 2.0 * u),
            Ease::In => u * u,
            Ease::Out => 1.0 - (1.0 - u) * (1.0 - u),
        }
    }
}

/// Something in the scene a path goes round or through: a name (`cast:<name>.<bone>`), a table that says more
/// (`{cast, point}`), or a plain point.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Target {
    Name(String),
    Table(toml::Table),
    Point([f64; 3]),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Orbit {
    pub around: Target,
    pub radius: [f64; 2],
    pub height: f64,
    pub rise: f64,
    pub turns: f64,
    /// degrees, 0 in front; not given: nearest the nozzle the ribbon comes from
    pub start: Option<f64>,
    pub tilt: [f64; 2],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Spiral {
    pub around: Target,
    pub radius: [f64; 2],
    pub bottom: f64,
    pub top: Option<f64>,
    pub turns: f64,
    pub start: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Swoop {
    pub points: Vec<Target>,
    pub cast: Option<String>,
    pub closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Fall {
    pub reach: f64,
    pub floor: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Route {
    Orbit(Orbit),
    Spiral(Spiral),
    Swoop(Swoop),
    Fall(Fall),
}

/// The use point of a prop a ribbon comes out of.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Source {
    pub prop: String,
    #[serde(rename = "use")]
    pub use_point: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Pile {
    pub turns: f64,
    pub radius: Option<f64>,
    pub shrink: f64,
    pub step: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Halo {
    pub size: f64,
    pub strength: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Pulse {
    pub gain: f64,
    pub attack: f64,
    pub decay: f64,
    /// clip seconds, or none when a lane gives them
    pub hits: Option<Vec<f64>>,
    pub lane: Option<lanes::Choice>,
}

/// Whether a ribbon moves with something: what its path goes round, or a named thing.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Ride {
    /// `true`: what the path goes round
    Around(bool),
    Name(String),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Clear {
    pub margin: f64,
    pub cast: Option<Vec<String>>,
}

/// Where the flat side looks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Face {
    Out,
    Up,
    #[serde(untagged)]
    Along([f64; 3]),
}

/// Whether, and between which values, the ribbon squeezes the prop it comes from.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Squeeze {
    Said(bool),
    Range([f64; 2]),
}

/// A checked `[[ribbon]]` entry. `width` stays `None` when the entry leaves it to the nozzle's radius or the style.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ribbon {
    pub name: String,
    pub style: Style,
    pub path: Route,
    pub from: Option<Source>,
    pub pile: Option<Pile>,
    pub draw: [f64; 2],
    pub ease: Ease,
    pub retract: Option<[f64; 2]>,
    pub chase: Option<[f64; 2]>,
    pub width: Option<f64>,
    pub thickness: Option<f64>,
    pub color: Option<String>,
    pub stripes: Option<Vec<String>>,
    pub glow: Option<f64>,
    pub halo: Option<Halo>,
    pub wobble: Option<f64>,
    pub seed: i64,
    pub pulse: Option<Pulse>,
    pub ride: Option<Ride>,
    pub clear: Option<Clear>,
    pub at: f64,
    pub face: Face,
    pub squeeze: Option<Squeeze>,
    pub spacing: Option<f64>,
    pub shadow: bool,
}

// ------------------------------------------------------------------------------------------------------ checking
/// The bound a number keeps to.
#[derive(Clone, Copy)]
enum Lo {
    None,
    AtLeast(f64),
    Above(f64),
}

fn num_to(v: &Value, what: &str, lo: Lo, hi: f64) -> Result<f64> {
    let x = match v {
        Value::Float(x) if x.is_finite() => *x,
        Value::Integer(n) => *n as f64,
        _ => bail!("{what} = {}: a number", v.repr()),
    };
    match lo {
        Lo::Above(lo) if x <= lo => bail!("{what} = {}: above {}", g(x), g(lo)),
        Lo::AtLeast(lo) if x < lo => bail!("{what} = {}: at least {}", g(x), g(lo)),
        _ if x > hi => bail!("{what} = {}: at most {}", g(x), g(hi)),
        _ => Ok(x),
    }
}

fn num(v: &Value, what: &str, lo: Lo) -> Result<f64> {
    num_to(v, what, lo, f64::INFINITY)
}

/// `[a, b]` clip seconds, b > a (and a >= `after`).
fn span(v: Option<&Value>, what: &str, after: Option<f64>) -> Result<[f64; 2]> {
    let Some([v0, v1]) = v.and_then(Value::as_array).map(Vec::as_slice) else {
        bail!("{what} = {}: [from, to] clip seconds", v.repr());
    };
    let (a, b) = (num(v0, &format!("{what}[0]"), Lo::None)?, num(v1, &format!("{what}[1]"), Lo::None)?);
    if b <= a {
        bail!("{what} = {}: `to` after `from`", v.repr());
    }
    if let Some(after) = after.filter(|after| a < after - 1e-9) {
        bail!("{what} = {}: starts before the draw ends ({} s)", v.repr(), g(after));
    }
    Ok([a, b])
}

/// A number or `[a, b]`.
fn pair(v: &Value, what: &str, lo: Lo) -> Result<[f64; 2]> {
    match v {
        Value::Array(a) => match a.as_slice() {
            [a, b] => Ok([num(a, &format!("{what}[0]"), lo)?, num(b, &format!("{what}[1]"), lo)?]),
            _ => bail!("{what} = {}: a number or [start, end]", v.repr()),
        },
        v => num(v, what, lo).map(|x| [x; 2]),
    }
}

/// A sub-table of an entry and the names its values go by in messages.
struct Sub<'a> {
    tab: Option<&'a toml::Table>,
    what: String,
}

impl<'a> Sub<'a> {
    fn new(spec: &Table<'a>, key: &str, required: &[&str]) -> Result<Self> {
        let keys = known(key);
        let tab = match spec.get(key) {
            Some(Value::Boolean(true)) => None,
            Some(Value::Table(t)) => Some(t),
            v => return Err(spec.fail(format_args!("{key} = {}: a table of {}", v.repr(), keys.join(", ")))),
        };
        let names = || tab.into_iter().flat_map(|t| t.keys());
        if names().any(|k| !keys.contains(&k.as_str())) {
            let extra = pyjson::sorted(names().filter(|k| !keys.contains(&k.as_str())));
            return Err(spec.fail(format_args!("{key} has unknown keys {extra} (known: {})", keys.join(", "))));
        }
        if let Some(k) = required.iter().find(|k| tab.is_none_or(|t| !t.contains_key(**k))) {
            return Err(spec.fail(format_args!("{key} needs `{k}`")));
        }
        Ok(Sub { tab, what: format!("{}: {key}", spec.what()) })
    }

    fn get(&self, key: &str) -> Option<&'a Value> {
        self.tab?.get(key)
    }

    fn name(&self, key: &str) -> String {
        format!("{}.{key}", self.what)
    }

    fn opt(&self, key: &str, lo: Lo) -> Result<Option<f64>> {
        self.get(key).map(|v| num(v, &self.name(key), lo)).transpose()
    }

    fn or(&self, key: &str, default: f64, lo: Lo) -> Result<f64> {
        Ok(self.opt(key, lo)?.unwrap_or(default))
    }

    fn pair(&self, key: &str, default: f64, lo: Lo) -> Result<[f64; 2]> {
        self.get(key).map_or(Ok([default; 2]), |v| pair(v, &self.name(key), lo))
    }

    fn turns(&self, default: f64, note: &str) -> Result<f64> {
        let turns = self.or("turns", default, Lo::None)?;
        if turns.abs() < 1e-3 {
            bail!("{} = {}: not zero{note}", self.name("turns"), g(turns));
        }
        Ok(turns)
    }
}

fn target(v: &Value, what: &str) -> Result<Target> {
    match v {
        Value::String(s) if !s.is_empty() => Ok(Target::Name(s.clone())),
        Value::Table(t) if ["cast", "prop", "path"].iter().any(|k| t.contains_key(*k)) => Ok(Target::Table(t.clone())),
        Value::Array(a) if a.len() == 3 => {
            Ok(Target::Point([num(&a[0], what, Lo::None)?, num(&a[1], what, Lo::None)?, num(&a[2], what, Lo::None)?]))
        }
        v => bail!("{what} = {}: a target (\"cast:<name>.<bone>\", [x, y, z], {{cast, point}}, ...)", v.repr()),
    }
}

/// `from = "prop:<name>.<use point>"`.
fn source(v: &Value, spec: &Table) -> Result<Source> {
    let Some((prop, at)) = v.as_str().and_then(|s| s.strip_prefix("prop:")).and_then(|s| s.split_once('.')) else {
        return Err(spec.fail(format_args!(
            "from = {}: \"prop:<prop>.<use point>\" (a nozzle: \"prop:tube.nozzle\")",
            v.repr()
        )));
    };
    if prop.is_empty() || at.is_empty() {
        return Err(spec.fail(format_args!("from = {}: \"prop:<prop>.<use point>\"", v.repr())));
    }
    Ok(Source { prop: prop.into(), use_point: at.into() })
}

fn ride(spec: &Table) -> Result<Option<Ride>> {
    match spec.get("ride") {
        None | Some(Value::Boolean(false)) => Ok(None),
        Some(Value::Boolean(true)) => Ok(Some(Ride::Around(true))),
        Some(Value::String(s)) if s.len() > 5 && (s.starts_with("cast:") || s.starts_with("prop:")) => {
            Ok(Some(Ride::Name(s.clone())))
        }
        Some(v) => Err(spec.fail(format_args!(
            "ride = {}: false, true (what the path goes round), \"cast:<name>[.<bone>]\" or \"prop:<name>\"",
            v.repr()
        ))),
    }
}

fn route(spec: &Table, kind: &str) -> Result<Route> {
    match kind {
        "orbit" => {
            let t = Sub::new(spec, kind, &["around"])?;
            let tilt = match t.get("tilt") {
                Some(v @ Value::Array(_)) => pair(v, &t.name("tilt"), Lo::None)?,
                _ => [t.or("tilt", 0.0, Lo::None)?, 0.0],
            };
            let turns = t.turns(1.0, " (negative turns the other way)")?;
            Ok(Route::Orbit(Orbit {
                around: target(&t.tab.unwrap()["around"], &t.name("around"))?,
                radius: t.pair("radius", 0.45, Lo::Above(0.0))?,
                height: t.or("height", 0.0, Lo::None)?,
                rise: t.or("rise", 0.0, Lo::None)?,
                turns,
                start: t.opt("start", Lo::None)?,
                tilt,
            }))
        }
        "spiral" => {
            let t = Sub::new(spec, kind, &["around"])?;
            let turns = t.turns(2.5, "")?;
            let s = Spiral {
                around: target(&t.tab.unwrap()["around"], &t.name("around"))?,
                radius: t.pair("radius", 0.4, Lo::Above(0.0))?,
                bottom: t.or("bottom", 0.1, Lo::None)?,
                top: t.opt("top", Lo::None)?,
                turns,
                start: t.or("start", 0.0, Lo::None)?,
            };
            if let Some(top) = s.top.filter(|top| *top <= s.bottom) {
                bail!("{}: top ({}) above bottom ({})", t.what, g(top), g(s.bottom));
            }
            Ok(Route::Spiral(s))
        }
        "swoop" => {
            let t = Sub::new(spec, kind, &["points"])?;
            let pts = match t.get("points") {
                Some(Value::Array(a)) if a.len() >= 2 => a,
                _ => bail!("{}.points: at least two targets", t.what),
            };
            let cast = match t.get("cast") {
                None => None,
                Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
                Some(v) => bail!(
                    "{}.cast = {}: a cast member's name (plain [x, y, z] points are then in her frame)",
                    t.what,
                    v.repr()
                ),
            };
            let closed = match t.get("closed") {
                None => false,
                Some(Value::Boolean(b)) => *b,
                Some(v) => bail!("{}.closed = {}: true or false", t.what, v.repr()),
            };
            if closed && pts.len() < 3 {
                bail!("{}: a closed swoop needs three points", t.what);
            }
            let points = pts.iter().enumerate().map(|(i, p)| target(p, &format!("{}.points[{i}]", t.what)));
            Ok(Route::Swoop(Swoop { points: points.collect::<Result<_>>()?, cast, closed }))
        }
        _ if !spec.has("fall") => Ok(Route::Fall(Fall { reach: 0.25, floor: 0.0 })),
        _ => {
            let t = Sub::new(spec, kind, &[])?;
            Ok(Route::Fall(Fall {
                reach: t.or("reach", 0.25, Lo::AtLeast(0.0))?,
                floor: t.or("floor", 0.0, Lo::None)?,
            }))
        }
    }
}

fn pulse(spec: &Table) -> Result<Pulse> {
    let t = Sub::new(spec, "pulse", &[])?;
    let w = &t.what;
    if t.get("lane").is_some() == t.get("hits").is_some() {
        bail!("{w}: give `lane` (a lane of the [audio] hits file) or `hits` (clip seconds), one of them");
    }
    let mut p = Pulse {
        gain: t.or("gain", 0.35, Lo::AtLeast(0.0))?,
        attack: t.or("attack", 0.04, Lo::Above(0.0))?,
        decay: t.or("decay", 0.3, Lo::Above(0.0))?,
        hits: None,
        lane: None,
    };
    match t.get("hits") {
        Some(Value::Array(a)) if !a.is_empty() => {
            let mut hits = a.iter().map(|h| num(h, &t.name("hits"), Lo::None)).collect::<Result<Vec<_>>>()?;
            hits.sort_by(f64::total_cmp);
            p.hits = Some(hits);
        }
        Some(v) => bail!("{w}.hits = {}: a list of clip seconds", v.repr()),
        None => p.lane = Some(lanes::choice(&Table::new(t.tab.unwrap(), w.as_str()), w)?),
    }
    Ok(p)
}

fn clear(spec: &Table) -> Result<Option<Clear>> {
    match spec.get("clear") {
        Some(Value::Boolean(false)) => Ok(None),
        None | Some(Value::Boolean(true)) => Ok(Some(Clear { margin: MARGIN, cast: None })),
        Some(v @ (Value::Integer(_) | Value::Float(_))) => {
            Ok(Some(Clear { margin: num(v, &format!("{}: clear", spec.what()), Lo::AtLeast(0.0))?, cast: None }))
        }
        Some(_) => {
            let t = Sub::new(spec, "clear", &[])?;
            let cast = match t.get("cast") {
                None => None,
                Some(Value::String(s)) => Some(vec![s.clone()]),
                Some(v) => match v.as_array().map(|a| a.iter().map(|c| c.as_str().map(String::from)).collect()) {
                    Some(Some(names)) if v.as_array().is_some_and(|a| !a.is_empty()) => Some(names),
                    _ => bail!("{}.cast = {}: a cast member's name or a list of them", t.what, v.repr()),
                },
            };
            Ok(Some(Clear { margin: t.or("margin", MARGIN, Lo::AtLeast(0.0))?, cast }))
        }
    }
}

fn face(spec: &Table, kind: &str) -> Result<Face> {
    let bad = |v: &Value| spec.fail(format_args!("face = {}: \"out\", \"up\" or a direction [x, y, z]", v.repr()));
    match spec.get("face") {
        None if kind == "orbit" || kind == "spiral" => Ok(Face::Out),
        None => Ok(Face::Up),
        Some(Value::String(s)) if s == "out" => Ok(Face::Out),
        Some(Value::String(s)) if s == "up" => Ok(Face::Up),
        Some(v @ Value::Array(a)) => {
            let what = format!("{}: face", spec.what());
            let d = a.iter().map(|x| num(x, &what, Lo::None)).collect::<Result<Vec<_>>>()?;
            match <[f64; 3]>::try_from(d) {
                Ok(d) if DVec3::from(d).length() >= 1e-9 => Ok(Face::Along(d)),
                _ => Err(bad(v)),
            }
        }
        Some(v) => Err(bad(v)),
    }
}

/// One `[[ribbon]]` entry, every default filled in that does not need the scene. `place` names it in messages before its
/// own name is known.
pub fn check(spec: &Value, place: Option<&str>) -> Result<Ribbon> {
    let Value::Table(tab) = spec else { bail!("[[ribbon]]: expected a table, got {}", spec.repr()) };
    let at = place.map_or_else(|| format!("ribbon {}", tab.get("name").repr()), String::from);
    let spec = Table::new(tab, at.as_str());
    let name = match spec.get("name").and_then(Value::as_str) {
        Some(n) if !n.is_empty() => n.to_string(),
        _ => return Err(spec.fail("`name` (the root object's name and its objects' prefix)")),
    };
    spec.only(&TOP)?;
    let one_of = |key: &str, default: &'static str, all: &'static [&'static str]| match spec.get(key) {
        None => Ok(default),
        Some(v) => match all.iter().find(|a| v.as_str() == Some(**a)) {
            Some(a) => Ok(*a),
            None => Err(spec.fail(format_args!("{key} = {} (one of {})", v.repr(), all.join(", ")))),
        },
    };
    let style_name = one_of("style", "crayon", &STYLES)?;
    let style = match style_name {
        "crayon" => Style::Crayon,
        "neon" => Style::Neon,
        _ => Style::Toothpaste,
    };
    let kinds: Vec<&str> = PATHS.into_iter().filter(|k| spec.has(k)).collect();
    let from = spec.get("from").map(|v| source(v, &spec)).transpose()?;
    if kinds.len() > 1 {
        return Err(spec.fail(format_args!("one path: {}", kinds.join(" or "))));
    }
    if kinds.is_empty() && from.is_none() {
        return Err(spec.fail("give a path: orbit, spiral or swoop = {...} (or `from` a nozzle: it falls)"));
    }
    let kind = kinds.first().copied().unwrap_or("fall");
    if kind == "fall" && from.is_none() {
        return Err(spec.fail("fall needs `from` (what the paste falls out of)"));
    }
    let named = |key: &str| format!("{at}: {key}");
    let path = route(&spec, kind)?;
    let draw = span(spec.get("draw"), &named("draw"), None)?;
    if spec.has("retract") && spec.has("chase") {
        return Err(spec.fail("retract (rewinds into its start) or chase (leaves along its path), not both"));
    }
    let after = |key: &str| spec.get(key).map(|v| span(Some(v), &named(key), Some(draw[1]))).transpose();
    let (retract, chase) = (after("retract")?, after("chase")?);
    let ease = match one_of("ease", "linear", &EASES)? {
        "smooth" => Ease::Smooth,
        "in" => Ease::In,
        "out" => Ease::Out,
        _ => Ease::Linear,
    };
    let opt = |key: &str, lo: Lo| spec.get(key).map(|v| num(v, &named(key), lo)).transpose();
    let width = opt("width", Lo::Above(0.0))?;
    let thickness = opt("thickness", Lo::Above(0.0))?;
    if thickness.is_some() && style == Style::Toothpaste {
        return Err(spec.fail("thickness is for the flat styles (crayon, neon); a toothpaste is round: give width"));
    }
    let (mut color, mut stripes) = (None, None);
    if style == Style::Toothpaste {
        if spec.has("color") {
            return Err(spec.fail("a toothpaste has stripes = [...] colours, not color"));
        }
        stripes = Some(match spec.get("stripes") {
            None => STRIPES.map(String::from).to_vec(),
            Some(v) => {
                let all = v.as_array().and_then(|a| {
                    a.iter().map(|c| c.as_str().filter(|c| !c.is_empty()).map(String::from)).collect::<Option<Vec<_>>>()
                });
                all.filter(|a| (2..=8).contains(&a.len())).ok_or_else(|| {
                    spec.fail(format_args!("stripes = {}: 2 to 8 colours (palette slots or #hex)", v.repr()))
                })?
            }
        });
    } else {
        if spec.has("stripes") {
            return Err(spec.fail(format_args!("stripes are a toothpaste's; a {style_name} has one color")));
        }
        color = match spec.get("color") {
            None => style.defaults().color.map(String::from),
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(v) => return Err(spec.fail(format_args!("color = {}: a palette slot or #hex", v.repr()))),
        };
    }
    for (k, whose) in [("glow", "neon"), ("halo", "neon"), ("wobble", "crayon")] {
        if spec.has(k) && style_name != whose {
            return Err(spec.fail(format_args!("{k} is a {whose}'s")));
        }
    }
    let halo = match spec.get("halo") {
        _ if style != Style::Neon => None,
        Some(Value::Boolean(false)) => None,
        None => Some(HALO),
        Some(_) => {
            let t = Sub::new(&spec, "halo", &[])?;
            Some(Halo {
                size: t.or("size", HALO.size, Lo::Above(1.0))?,
                strength: t.or("strength", HALO.strength, Lo::AtLeast(0.0))?,
            })
        }
    };
    let pile = match spec.get("pile") {
        None if kind == "fall" => Some(Pile { turns: 2.5, radius: None, shrink: 0.6, step: None }),
        None | Some(Value::Boolean(false)) => None,
        Some(_) => {
            let t = Sub::new(&spec, "pile", &[])?;
            Some(Pile {
                turns: t.or("turns", 2.5, Lo::Above(0.0))?,
                radius: t.opt("radius", Lo::Above(0.0))?,
                shrink: t.get("shrink").map_or(Ok(0.6), |v| num_to(v, &t.name("shrink"), Lo::AtLeast(0.0), 0.95))?,
                step: t.opt("step", Lo::AtLeast(0.0))?,
            })
        }
    };
    let clear = clear(&spec)?;
    let face = face(&spec, kind)?;
    let squeeze = match spec.get("squeeze") {
        None => None,
        Some(Value::Boolean(b)) => Some(Squeeze::Said(*b)),
        Some(v) => Some(Squeeze::Range(pair(v, &named("squeeze"), Lo::AtLeast(0.0))?)),
    };
    if from.is_none() && !matches!(squeeze, None | Some(Squeeze::Said(false))) {
        return Err(spec.fail("squeeze keys the prop of `from`; there is none"));
    }
    let seed = match spec.get("seed") {
        None => 1,
        Some(Value::Integer(n)) => *n,
        Some(v) => return Err(spec.fail(format_args!("seed = {}: a whole number", v.repr()))),
    };
    let shadow = match spec.get("shadow") {
        None => style.defaults().shadow,
        Some(Value::Boolean(b)) => *b,
        Some(v) => return Err(spec.fail(format_args!("shadow = {}: true or false", v.repr()))),
    };
    Ok(Ribbon {
        name,
        style,
        path,
        from,
        pile,
        draw,
        ease,
        retract,
        chase,
        width,
        thickness,
        color,
        stripes,
        glow: if style == Style::Neon { Some(opt("glow", Lo::AtLeast(0.0))?.unwrap_or(GLOW)) } else { None },
        halo,
        wobble: opt("wobble", Lo::AtLeast(0.0))?,
        seed,
        pulse: if spec.has("pulse") { Some(pulse(&spec)?) } else { None },
        ride: ride(&spec)?,
        clear,
        at: opt("at", Lo::None)?.unwrap_or(draw[0]),
        face,
        squeeze,
        spacing: opt("spacing", Lo::Above(0.0))?,
        shadow,
    })
}

/// The width, thickness and point spacing of a ribbon whose width is now known (the entry's, a nozzle's or the style's).
pub fn sizes(r: &Ribbon, width: f64) -> [f64; 3] {
    let thick = match r.style {
        Style::Toothpaste => width,
        _ => r.thickness.unwrap_or(r.style.defaults().flat * width),
    };
    [width, thick, r.spacing.unwrap_or(0.01f64.min(width / 4.0))]
}

// ------------------------------------------------------------------------------------------------------ the clock
/// (grow, tail) of a ribbon at clip second `t`: it shows from tail to grow (shares of its length).
pub fn clock(r: &Ribbon, t: f64) -> (f64, f64) {
    let share = |[a, b]: [f64; 2]| r.ease.at((t - a) / (b - a));
    let grow = match r.retract {
        Some(s) if t >= s[0] => 1.0 - share(s),
        _ => share(r.draw),
    };
    (grow, r.chase.filter(|s| t >= s[0]).map_or(0.0, share))
}

/// `(frame, grow, tail)` on every whole frame of the draw window and of a retract or chase (held outside them, linear
/// between): the values [`clock`] gives there.
pub fn clock_keys(r: &Ribbon, fps: f64, frame0: i64) -> Vec<(i64, f64, f64)> {
    let mut frames = Vec::new();
    for [a, b] in [Some(r.draw), r.retract, r.chase].into_iter().flatten() {
        frames.extend((frame0 as f64 + a * fps).floor() as i64..=(frame0 as f64 + b * fps).ceil() as i64);
    }
    frames.sort_unstable();
    frames.dedup();
    let key = |f| {
        let (grow, tail) = clock(r, (f - frame0) as f64 / fps);
        (f, grow, tail)
    };
    frames.into_iter().map(key).collect()
}

/// `(t, value)` of the thickness pulse, linear between: 1, rising to 1 + gain over `attack` s up to each hit and back to 1
/// over `decay` s after it; overlapping pulses take the larger (their crossing is a key, so the keys are exact).
pub fn pulse_keys(hits: &[f64], gain: f64, attack: f64, decay: f64) -> Vec<(f64, f64)> {
    if hits.is_empty() || gain <= 0.0 {
        return Vec::new();
    }
    let mut hits = hits.to_vec();
    hits.sort_by(f64::total_cmp);
    let tri = |h: f64, t: f64| {
        if attack > 0.0 && h - attack <= t && t < h {
            (t - (h - attack)) / attack
        } else if h <= t && t <= h + decay {
            if decay > 0.0 { 1.0 - (t - h) / decay } else { 1.0 }
        } else {
            0.0
        }
    };
    let mut ts: Vec<f64> = hits.iter().flat_map(|h| [h - attack, *h, h + decay]).collect();
    for w in hits.windows(2) {
        if w[1] - attack < w[0] + decay && attack + decay > 0.0 {
            // the fall of the first meets the rise of the second
            ts.push((w[0] * attack + w[1] * decay) / (attack + decay));
        }
    }
    ts.sort_by(f64::total_cmp);
    ts.dedup();
    // only the hits whose pulse can reach `t` count: the window moves along with it
    let mut from = 0;
    ts.into_iter()
        .map(|t| {
            while from < hits.len() && hits[from] + decay < t {
                from += 1;
            }
            let near = hits[from..].iter().take_while(|h| **h - attack <= t);
            (t, 1.0 + gain * near.fold(0.0, |m: f64, h| m.max(tri(*h, t))))
        })
        .collect()
}

/// A `(t, value)` curve (linear, held outside) at clip second `t`; `default` without keys.
pub fn value_at(keys: &[(f64, f64)], t: f64, default: f64) -> f64 {
    if keys.is_empty() { default } else { along(keys, t) }
}

/// `(t, value)` of the source prop's `squeeze` (lo -> hi over the draw, eased like it; back over a retract).
pub fn squeeze_keys(r: &Ribbon, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let mut keys = vec![(r.draw[0], lo), (r.draw[1], hi)];
    if let Some([a, b]) = r.retract {
        keys.extend([(a, hi), (b, lo)]);
    }
    keys
}

/// Whether a ribbon of `length` shows the point at arc length `s` at (grow, tail).
#[inline]
pub fn visible(s: f64, length: f64, grow: f64, tail: f64) -> bool {
    s >= tail * length - 1e-6 && s <= grow * length + 1e-6 && grow - tail > 1e-6
}

// ------------------------------------------------------------------------------------------------------ geometry
fn samples(length: f64) -> usize {
    ((length / RAW_STEP).ceil() as usize + 1).max(64)
}

/// The frame of an orbit's plane: `axes` leaned by its tilt.
fn leaned(axes: DMat3, tilt: [f64; 2]) -> DMat3 {
    let (sx, cx) = (-tilt[0]).to_radians().sin_cos();
    let (sy, cy) = (-tilt[1]).to_radians().sin_cos();
    let rx = DMat3::from_cols_array(&[1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx]);
    let ry = DMat3::from_cols_array(&[cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy]);
    axes * rx * ry
}

/// Points round `at` in the frame `m`, and the way out from the axis at each.
fn turning(at: DVec3, m: DMat3, n: usize, f: impl Fn(f64) -> (f64, f64, f64)) -> (Vec<DVec3>, Vec<DVec3>) {
    np::linspace(0.0, 1.0, n)
        .into_iter()
        .map(|u| {
            let (th, r, z) = f(u);
            let (s, c) = th.sin_cos();
            (at + m * DVec3::new(r * s, -r * c, z), m * DVec3::new(s, -c, 0.0))
        })
        .unzip()
}

/// The points of an orbit and the way out at each: round `center` in the frame `axes` (columns: x her left, y her back,
/// z up; the identity for the world), angle 0 in front (-y) and 90 at her left, `turns` from `start` (degrees; negative
/// turns go clockwise seen from above), the radius running from its first to its second value, `height` above the centre,
/// climbing `rise` over the turns, the plane leaning by `tilt` (front up, left up; degrees).
pub fn orbit(center: DVec3, axes: DMat3, o: &Orbit) -> (Vec<DVec3>, Vec<DVec3>) {
    let [r0, r1] = o.radius;
    let n = samples(2.0 * PI * r0.max(r1) * o.turns.abs() + o.rise.abs());
    let start = o.start.unwrap_or(0.0).to_radians();
    turning(center, leaned(axes, o.tilt), n, |u| {
        (start + 2.0 * PI * o.turns * u, r0 + (r1 - r0) * u, o.height + o.rise * u)
    })
}

/// The points of a spiral up a body and the way out at each: round the vertical axis through `base` (the floor under it)
/// from `bottom` to `top` metres above it (`top` the caller's when the entry gives none), `turns` from `start` (degrees,
/// 0 in front).
pub fn spiral(base: DVec3, axes: DMat3, o: &Spiral, top: f64) -> Result<(Vec<DVec3>, Vec<DVec3>)> {
    let [r0, r1] = o.radius;
    let (z0, z1) = (o.bottom, o.top.unwrap_or(top));
    if z1 <= z0 {
        bail!("spiral: its top ({} m) is not above its bottom ({} m)", g(z1), g(z0));
    }
    let n = samples((2.0 * PI * r0.max(r1) * o.turns.abs()).hypot(z1 - z0));
    let start = o.start.to_radians();
    Ok(turning(base, axes, n, |u| (start + 2.0 * PI * o.turns * u, r0 + (r1 - r0) * u, z0 + (z1 - z0) * u)))
}

/// A centripetal Catmull-Rom curve through `points`, sampled about [`RAW_STEP`] apart; closed: a loop (the first point
/// repeated at the end).
pub fn catmull(points: &[DVec3], closed: bool) -> Result<Vec<DVec3>> {
    if points.len() < 2 {
        bail!("a swoop needs at least two points");
    }
    if points.windows(2).any(|w| (w[1] - w[0]).length() < 1e-6) {
        bail!("a swoop has two points in the same place");
    }
    let mut out = Vec::new();
    for q in path::extended(points, closed).windows(4) {
        let n = (((q[2] - q[1]).length() * 1.6 / RAW_STEP).ceil() as usize).max(8);
        path::span([q[0], q[1], q[2], q[3]], n, &mut out);
    }
    out.push(if closed { points[0] } else { points[points.len() - 1] });
    Ok(out)
}

/// A cubic from `p0` heading `d0` to `p1` heading `d1` (tangent lengths the chord's), about [`RAW_STEP`] apart unless `n`
/// says how many.
pub fn hermite(p0: DVec3, d0: DVec3, p1: DVec3, d1: DVec3, n: Option<usize>) -> Vec<DVec3> {
    let chord = (p1 - p0).length();
    let (m0, m1) = (unit(d0) * chord, unit(d1) * chord);
    let n = n.unwrap_or_else(|| ((chord * 1.5 / RAW_STEP).ceil() as usize).max(16));
    np::linspace(0.0, 1.0, n)
        .into_iter()
        .map(|t| {
            let (t2, t3) = (t * t, t * t * t);
            (2.0 * t3 - 3.0 * t2 + 1.0) * p0
                + (t3 - 2.0 * t2 + t) * m0
                + (-2.0 * t3 + 3.0 * t2) * p1
                + (t3 - t2) * m1
        })
        .collect()
}

/// The path `p` led out of a nozzle at `p0` heading `d0`: a straight `inset` inside the nozzle up to its mouth, then a
/// cubic into `p`'s first point along its first tangent. Returns the points and how many of them come before `p`.
pub fn lead_in(p0: DVec3, d0: DVec3, p: &[DVec3], inset: f64) -> (Vec<DVec3>, usize) {
    let d0 = unit(d0);
    let n = ((inset / RAW_STEP).ceil() as usize + 1).max(3);
    let mut out: Vec<DVec3> =
        np::linspace(0.0, 1.0, n)[..n - 1].iter().map(|u| p0 - d0 * inset + *u * d0 * inset).collect();
    if (p[0] - p0).length() >= 1e-4 {
        out.extend(hermite(p0, d0, p[0], tangents(&p[..p.len().min(3)])[0], None));
        out.pop();
    }
    let lead = out.len();
    out.extend_from_slice(p);
    (out, lead)
}

/// `v` made level and unit; +x for one that stands upright.
fn level(v: DVec3) -> DVec3 {
    let h = DVec3::new(v.x, v.y, 0.0);
    if h.length() > 1e-6 { unit(h) } else { DVec3::X }
}

/// A paste rope out of a nozzle at `p0` heading `d0`: out along it, bending down under its weight to land `reach` metres
/// further on (across) on the floor at height `floor`, resting on it (its centre half a width up).
pub fn fall(p0: DVec3, d0: DVec3, f: &Fall, width: f64) -> Result<Vec<DVec3>> {
    let d0 = unit(d0);
    let h = level(d0);
    let mut land = p0 + h * f.reach;
    land.z = f.floor + 0.5 * width;
    if land.z >= p0.z - 1e-3 {
        bail!("fall: the nozzle ({:.3} m up) is not above the floor it falls onto ({} m)", p0.z, g(f.floor));
    }
    Ok(hermite(p0, d0, land, unit(h * 0.6 - DVec3::Z), None))
}

/// A pile at the end of the path `p`: a coil that starts at its end turning on from its last heading (made level),
/// counter-clockwise seen from above, and climbs `step` a turn (0.8 widths: each turn rests on the one under it), its
/// radius (1.6 widths) shrinking by `shrink` over `turns`. Returns the coil's points after `p`'s end and the way out from
/// its axis at each.
pub fn pile(p: &[DVec3], width: f64, c: &Pile) -> (Vec<DVec3>, Vec<DVec3>) {
    let end = p[p.len() - 1];
    let last = tangents(&p[p.len().saturating_sub(3)..]);
    let h = level(last[last.len() - 1]);
    let r0 = c.radius.unwrap_or(1.6 * width);
    let step = c.step.unwrap_or(0.8 * width);
    // the coil's axis, to the left of the heading
    let axis = end + DVec3::new(-h.y, h.x, 0.0) * r0;
    let a0 = (end.y - axis.y).atan2(end.x - axis.x);
    np::linspace(0.0, 1.0, samples(2.0 * PI * r0 * c.turns))[1..]
        .iter()
        .map(|u| {
            let (s, co) = (a0 + 2.0 * PI * c.turns * u).sin_cos();
            let r = r0 * (1.0 - c.shrink * u);
            (DVec3::new(axis.x + r * co, axis.y + r * s, end.z + step * c.turns * u), DVec3::new(co, s, 0.0))
        })
        .unzip()
}

/// The direction a flat ribbon's face looks at each point, square to the path: `Out` the path's own outward direction
/// (`out`: away from an orbit's or spiral's axis) or, without one, away from its bends; `Up` the world's up; `Along` that
/// direction; each made square to the tangent, carried on smoothly where the tangent runs along it.
pub fn faces(p: &[DVec3], face: Face, out: Option<&[DVec3]>) -> Vec<DVec3> {
    let t = tangents(p);
    let bends;
    let (want, one): (&[DVec3], DVec3) = match (face, out) {
        (Face::Out, Some(out)) => (out, DVec3::ZERO),
        (Face::Out, None) => {
            // toward the centre of the bend; smoothed, then outward
            let mut k = smooth(&gradient(&t), (p.len() / 40).max(3) as f64);
            k.iter_mut().for_each(|v| *v = -*v);
            bends = k;
            (&bends, DVec3::ZERO)
        }
        (Face::Up, _) => (&[], DVec3::Z),
        (Face::Along(d), _) => (&[], unit(d.into())),
    };
    let mut prev: Option<DVec3> = None;
    t.iter()
        .enumerate()
        .map(|(i, &t)| {
            let w = want.get(i).copied().unwrap_or(one);
            let mut f = w - w.dot(t) * t;
            let nf = f.length();
            if let Some(prev) = prev {
                let carried = unit(prev - prev.dot(t) * t);
                // where the wanted direction runs along the path, carry on
                let share = (nf / 0.25).min(1.0);
                f = if nf > 1e-9 { share * (f / nf.max(1e-12)) + (1.0 - share) * carried } else { carried };
            } else if nf < 1e-9 {
                f = t.cross(if t.x.abs() < 0.9 { DVec3::X } else { DVec3::Y });
            }
            let f = unit(f);
            prev = Some(f);
            f
        })
        .collect()
}

/// `x` smoothed along the path with a Gaussian of `k` samples (the ends held by reflection).
pub fn smooth(x: &[DVec3], k: f64) -> Vec<DVec3> {
    let n = x.len();
    if k <= 0.0 || n < 3 {
        return x.to_vec();
    }
    let half = (3.0 * k) as usize;
    let mut w: Vec<f64> = (0..=2 * half)
        .map(|j| {
            let d = (j as f64 - half as f64) / k;
            (-0.5 * (d * d)).exp()
        })
        .collect();
    let total = np::sum(&w);
    w.iter_mut().for_each(|w| *w /= total);
    let mut pad = Vec::with_capacity(n + 2 * half);
    if n > half + 1 {
        pad.extend(x[1..=half].iter().rev());
        pad.extend_from_slice(x);
        pad.extend(x[n - half - 1..n - 1].iter().rev());
    } else {
        pad.extend(std::iter::repeat_n(x[0], half));
        pad.extend_from_slice(x);
        pad.extend(std::iter::repeat_n(x[n - 1], half));
    }
    pad.windows(w.len()).map(|s| s[1..].iter().zip(&w[1..]).fold(s[0] * w[0], |a, (v, w)| a + *v * *w)).collect()
}

/// Which points of a polyline of arc lengths `s` are not on top of the one before.
fn apart(s: &[f64]) -> Vec<usize> {
    (0..s.len()).filter(|&i| i == 0 || s[i] - s[i - 1] > 1e-9).collect()
}

/// `p` evenly spaced `ds` apart by arc length, both ends kept, and the arc lengths.
fn even(p: &[DVec3], ds: f64) -> Result<(Vec<DVec3>, Vec<f64>, Vec<f64>, Vec<usize>)> {
    let s = arclen(p);
    let keep = apart(&s);
    let (q, s): (Vec<DVec3>, Vec<f64>) = keep.iter().map(|&i| (p[i], s[i])).unzip();
    let length = s.last().copied().unwrap_or(0.0);
    if length <= 0.0 {
        bail!("the path has no length");
    }
    let at = np::linspace(0.0, length, (((length / ds).ceil() as usize) + 1).max(2));
    Ok((at.iter().map(|&x| along_points(&s, &q, x)).collect(), at, s, keep))
}

/// `p` and its face directions `f` evenly spaced `ds` apart by arc length, both ends kept, and the arc lengths.
pub fn resample(p: &[DVec3], f: &[DVec3], ds: f64) -> Result<(Vec<DVec3>, Vec<DVec3>, Vec<f64>)> {
    let (q, at, s, keep) = even(p, ds)?;
    let f: Vec<DVec3> = keep.into_iter().map(|i| f[i]).collect();
    let t = tangents(&q);
    let squared = at.iter().zip(&t).map(|(&x, t)| {
        let v = along_points(&s, &f, x);
        unit(v - v.dot(*t) * *t)
    });
    let f = squared.collect();
    Ok((q, f, at))
}

/// A crayon's hand: the path pushed sideways (in the ribbon's plane, a little across it) by smooth noise of `amp` metres
/// at each point, its width varying by up to 12 % and its face rocking by up to 10 degrees, all slow along the stroke.
/// Returns the points, the face directions and the width scale per point.
pub fn wobble(
    p: &[DVec3],
    f: &[DVec3],
    s: &[f64],
    width: f64,
    amp: impl Fn(usize) -> f64,
    seed: i64,
) -> (Vec<DVec3>, Vec<DVec3>, Vec<f64>) {
    let mut rng = Rng::new(seed as u64);
    let scale = (width / 0.05).max(0.2);
    let noises: [_; 4] = std::array::from_fn(|_| {
        let lam = [0.95, 0.41, 0.17].map(|l| l * scale * (0.85 + 0.3 * rng.random()));
        let phase = [0; 3].map(|_| rng.random() * 2.0 * PI);
        move |s: f64| {
            let a = [1.0, 0.55, 0.25];
            let v = (0..3).fold(0.0, |v, j| v + a[j] * (2.0 * PI * s / lam[j] + phase[j]).sin());
            v / (a[0] + a[1] + a[2])
        }
    });
    let t = tangents(p);
    let n = p.len();
    let (mut q, mut face, mut scales) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let across = t[i].cross(f[i]);
        let [n1, n2, n3, n4] = std::array::from_fn(|k| noises[k](s[i]));
        q.push(p[i] + amp(i) * (n1 * across + 0.35 * n2 * f[i]));
        let (sn, cs) = (10f64.to_radians() * n4).sin_cos();
        face.push(unit(f[i] * cs + across * sn));
        scales.push(1.0 + 0.12 * n3);
    }
    (q, face, scales)
}

/// The start angle (degrees) of an orbit nearest a point `p0` (a nozzle): where the lead-in to it is shortest.
pub fn orbit_start(center: DVec3, axes: DMat3, o: &Orbit, p0: DVec3) -> f64 {
    let q = leaned(axes, o.tilt).transpose() * (p0 - center);
    q.x.atan2(-q.y).to_degrees()
}

/// What the scene says a ribbon goes round or through.
#[derive(Clone, Debug)]
pub enum Around {
    Orbit { center: DVec3, axes: DMat3 },
    Spiral { base: DVec3, axes: DMat3, top: f64 },
    Swoop(Vec<DVec3>),
    /// a fall goes by its nozzle alone
    Fall,
}

/// The nozzle a ribbon comes out of: its mouth, and the way it points (none: toward the path).
#[derive(Clone, Copy, Debug)]
pub struct Nozzle {
    pub at: DVec3,
    pub dir: Option<DVec3>,
}

/// A ribbon's centre line.
#[derive(Clone, Debug, Default)]
pub struct Line {
    pub p: Vec<DVec3>,
    /// the way the flat side faces
    pub f: Vec<DVec3>,
    /// arc lengths
    pub s: Vec<f64>,
    /// width scale per point
    pub wscale: Vec<f64>,
    /// the points from inside the nozzle to a width past its mouth, which stay put
    pub pinned: usize,
    /// the lead-in's length (m)
    pub lead_m: f64,
}

/// The centre line of a ribbon: the path led out of the nozzle, ending in its pile (the joint smoothed), resampled evenly
/// `ds` apart, a crayon's wobble on it.
pub fn centre_line(r: &Ribbon, geo: &Around, from: Option<Nozzle>, width: f64, ds: f64) -> Result<Line> {
    let (mut p, mut out) = match (&r.path, geo) {
        (Route::Orbit(o), Around::Orbit { center, axes }) => {
            let start = o.start.unwrap_or_else(|| from.map_or(0.0, |n| orbit_start(*center, *axes, o, n.at)));
            let (p, out) = orbit(*center, *axes, &Orbit { start: Some(start), ..o.clone() });
            (p, Some(out))
        }
        (Route::Spiral(o), Around::Spiral { base, axes, top }) => {
            let (p, out) = spiral(*base, *axes, o, *top)?;
            (p, Some(out))
        }
        (Route::Swoop(o), Around::Swoop(points)) => (catmull(points, o.closed)?, None),
        (Route::Fall(f), _) => {
            let nozzle = from.and_then(|n| Some((n.at, n.dir?)));
            let (at, dir) = nozzle.ok_or_else(|| anyhow!("ribbon {}: fall needs a nozzle and its way", r.name))?;
            (fall(at, dir, f, width)?, None)
        }
        _ => bail!("ribbon {}: the scene's numbers are another path's", r.name),
    };
    if r.face != Face::Out {
        out = None;
    }
    let mut lead = 0;
    if let Some(n) = from {
        let d0 = n.dir.unwrap_or_else(|| unit(p[0] - n.at));
        (p, lead) = lead_in(n.at, d0, &p, 1.5 * width);
        if let Some(out) = &mut out {
            out.splice(0..0, std::iter::repeat_n(out[0], lead));
        }
    }
    if let Some(c) = &r.pile {
        let join = p.len();
        let (coil, ways) = pile(&p, width, c);
        p.extend(coil);
        if let Some(out) = &mut out {
            out.extend(ways);
        }
        // round the turn into the coil off
        let k = (np::rint(1.5 * width / RAW_STEP)).max(2.0);
        let soft = smooth(&p, k);
        for i in lead..p.len() {
            let d = (i as f64 - join as f64) / (1.5 * k);
            let here = p[i];
            p[i] = here + (soft[i] - here) * (-0.5 * (d * d)).exp();
        }
    }
    let lead_m = if lead > 0 { arclen(&p[..=lead])[lead] } else { 0.0 };
    let f = faces(&p, r.face, out.as_deref());
    let (p, f, s) = resample(&p, &f, ds)?;
    let pinned = if from.is_some() { np::searchsorted_right(&s, lead_m + width) } else { 0 };
    if r.style != Style::Crayon {
        let wscale = vec![1.0; p.len()];
        return Ok(Line { p, f, s, wscale, pinned, lead_m });
    }
    let amp = r.wobble.unwrap_or(WOBBLE * width);
    let shy = |i: usize| amp * ((i as f64 - pinned as f64) / 12.0).clamp(0.0, 1.0);
    let (p, f, wscale) = wobble(&p, &f, &s, width, shy, r.seed);
    let (f, s) = settle(&p, &f);
    Ok(Line { p, f, s, wscale, pinned, lead_m })
}

/// The face directions and arc lengths of a centre line moved after its faces were set (pushed clear): each direction made
/// square to the new tangent, carried on smoothly.
pub fn settle(p: &[DVec3], f: &[DVec3]) -> (Vec<DVec3>, Vec<f64>) {
    (faces(p, Face::Out, Some(f)), arclen(p))
}

/// A moved centre line spaced `ds` apart again, its face directions carried and squared and its width scales following by
/// arc length: points, faces, width scales, arc lengths.
#[allow(clippy::type_complexity)]
pub fn respace(p: &[DVec3], f: &[DVec3], wscale: &[f64], ds: f64) -> Result<(Vec<DVec3>, Vec<DVec3>, Vec<f64>, Vec<f64>)> {
    let s0 = arclen(p);
    let whole = s0[s0.len() - 1];
    let known: Vec<(f64, f64)> = apart(&s0).into_iter().map(|i| (s0[i] / whole, wscale[i])).collect();
    let (q, g, _) = resample(p, f, ds)?;
    let (g, s) = settle(&q, &g);
    let length = s[s.len() - 1];
    let w = s.iter().map(|x| along(&known, x / length)).collect();
    Ok((q, g, w, s))
}

/// The radius round a centre-line point of width scale `wscale` that holds the ribbon's surface at its fattest (its half
/// width, a crayon's width scale, a neon's halo as far as its glow shows, the largest pulse): what keeps clear of the
/// bodies.
pub fn envelope(r: &Ribbon, width: f64, wscale: f64, thick_max: f64) -> f64 {
    let half = 0.5 * width * wscale;
    r.halo.map_or(half, |h| half.max(HALO_SEEN * h.size * 0.5 * width)) * thick_max
}

/// The largest value of `x` within `w` samples either side of each sample.
pub fn dilate(x: &[f64], w: usize) -> Vec<f64> {
    if w == 0 || x.len() < 2 {
        return x.to_vec();
    }
    let n = x.len();
    let most = |i: usize| x[i.saturating_sub(w)..(i + w + 1).min(n)].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (0..n).map(most).collect()
}

/// What pushing a ribbon clear did.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Pushed {
    pub rounds: usize,
    pub moved_m: f64,
    pub points: usize,
    /// what it could not clear: above the tolerance, bodies on both sides of the path are closer than the ribbon is fat
    pub need_m: f64,
}

/// How [`push_clear`] goes about it.
#[derive(Clone, Copy, Debug)]
pub struct Push {
    pub iters: usize,
    pub sigma: f64,
    pub tol: f64,
}

impl Default for Push {
    fn default() -> Self {
        Push { iters: 24, sigma: 4.0, tol: 5e-4 }
    }
}

/// Moves the points of `p` out of what `measure` reports until it reports nothing: `measure(p, need, dir)` writes for each
/// point how far it must go along `dir` to be clear (<= 0 when it is, -inf where nothing is near) and `dir`, unit, away
/// from what is nearest. Each round every point within two `sigma` of one that needs to move goes that far along its own
/// direction, smoothed along the path (a Gaussian of `sigma` points), so the ribbon bends round a body instead of kinking;
/// the first `pinned` points stay where they are (a nozzle's lead-in) and the moves fade in after them.
pub fn push_clear(
    p: &mut [DVec3],
    mut measure: impl FnMut(&[DVec3], &mut [f64], &mut [DVec3]),
    pinned: usize,
    how: Push,
) -> Pushed {
    let n = p.len();
    let p0 = p.to_vec();
    let ramp = n.saturating_sub(pinned).min((6.0 * how.sigma) as usize);
    let fade = |i: usize| match i.checked_sub(pinned) {
        _ if pinned == 0 => 1.0,
        None => 0.0,
        Some(k) if k < ramp => (k + 1) as f64 / (ramp as f64 + 1.0),
        Some(_) => 1.0,
    };
    let (mut need, mut dir) = (vec![0.0; n], vec![DVec3::ZERO; n]);
    let mut touched = vec![false; n];
    let mut worst = 0.0;
    let mut rounds = 0;
    while n > 0 {
        measure(p, &mut need, &mut dir);
        // what is left, pinned points included
        worst = need.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let free = |i: usize| if i >= pinned { need[i] } else { f64::NEG_INFINITY };
        if rounds == how.iters || (0..n).map(free).fold(f64::NEG_INFINITY, f64::max) <= how.tol {
            break;
        }
        rounds += 1;
        let go: Vec<f64> = (0..n).map(|i| if free(i) > 0.0 { free(i) + 0.5 * how.tol } else { 0.0 }).collect();
        touched.iter_mut().zip(&go).for_each(|(t, g)| *t |= *g > 0.0);
        let mut step = dilate(&go, (2.0 * how.sigma) as usize).iter().zip(&dir).map(|(g, d)| *g * *d).collect::<Vec<_>>();
        step = smooth(&step, how.sigma);
        p.iter_mut().zip(step).enumerate().for_each(|(i, (p, s))| *p += s * fade(i));
    }
    let moved = p.iter().zip(&p0).map(|(a, b)| (*a - *b).length()).fold(0.0, f64::max);
    Pushed {
        rounds,
        moved_m: np::py_round(moved, 4),
        points: touched.iter().filter(|t| **t).count(),
        need_m: np::py_round(f64::max(worst, 0.0), 4),
    }
}
