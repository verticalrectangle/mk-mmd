//! `[[transition]]`: what each kind is asked, checked and filled in, and where it stands on a frame of its window.
//! mkr-post draws them from these numbers. Grade A.

use super::spec::*;
use anyhow::{Result, anyhow};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{Repr, float};
use mk_base::rng::PyRandom;
use mk_base::table::{self, Table};
use mk_base::tween::{self, Ease};
use mk_base::np;
use serde::{Serialize, Serializer};
use toml::Value;

pub const KINDS: [&str; 11] =
    ["expand", "collapse", "slash", "whip", "slice", "spin", "page", "peel", "shatter", "tear", "melt"];
const SIDEWAYS: [&str; 2] = ["right", "left"];
/// The way the pictures travel: a pan to the right sends them left.
const WAYS: [&str; 4] = ["left", "right", "up", "down"];
const CORNERS: [&str; 4] = ["top-left", "top-right", "bottom-left", "bottom-right"];

/// One transition placed on the cut. `first ..= last` are the frames it changes; `matte` is the shot whose figure is
/// its shape and `plate` the shot drawn beside the cut's own frames.
#[derive(Clone, Debug, Serialize)]
pub struct Transition {
    pub index: usize,
    /// Clip seconds of the cut, and of the window.
    pub at: f64,
    pub dur: f64,
    /// The cut's frame, and the window's.
    pub cut: i64,
    pub n: i64,
    pub first: i64,
    pub last: i64,
    /// The shot before the cut and the one after it.
    pub out: String,
    #[serde(rename = "in")]
    pub into: String,
    pub matte: Option<String>,
    pub plate: Option<String>,
    #[serde(flatten)]
    pub motion: Motion,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Motion {
    Expand(Grow),
    Collapse(Grow),
    Slash(Slash),
    Whip(Whip),
    Slice(Slice),
    Spin(Spin),
    Page(Page),
    Peel(Peel),
    Shatter(Shatter),
    Tear(Tear),
    Melt(Melt),
}

/// Where an effect is centred.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Centre {
    /// The figure's own middle.
    Subject,
    Figure,
    /// Shares of the frame from its top left.
    Frame { at: [f64; 2] },
    /// A point of the scene, an expression, seen through a shot's camera.
    Point { expr: String },
}

/// An expand (the outgoing figure grows until it is the frame) or a collapse (the same backwards).
#[derive(Clone, Debug, Serialize)]
pub struct Grow {
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
    /// From, and to: `None` is whatever fills the frame.
    pub scale: (f64, Option<f64>),
    pub turn: [f64; 2],
    pub center: Centre,
    pub edge: Option<Ring>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Slash {
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
    pub angle: f64,
    pub width: f64,
    pub color: Rgb,
    pub dir: &'static str,
    pub second: Option<Band>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Band {
    pub color: Rgb,
    pub width: f64,
    pub offset: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Whip {
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
    pub dir: &'static str,
    pub blur: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Slice {
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
    pub angle: f64,
    pub center: Centre,
    pub edge: Option<Ring>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Spin {
    pub after: f64,
    pub turns: f64,
    pub blur: f64,
    pub scale: f64,
    pub center: Centre,
    pub back: SpinBack,
}

/// What shows round the turned picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpinBack {
    Mirror,
    Colour(Rgb),
}

impl Serialize for SpinBack {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            SpinBack::Mirror => s.serialize_str("mirror"),
            SpinBack::Colour(c) => c.serialize(s),
        }
    }
}

/// A picture book's page turn; `still` is the frame held under it where it is the loop's wrap at the clip's end.
#[derive(Clone, Debug, Serialize)]
pub struct Page {
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
    pub dir: &'static str,
    pub angle: f64,
    pub radius: f64,
    pub through: f64,
    pub shadow: f64,
    pub back: Rgb,
    pub still: Option<i64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Peel {
    /// The corner it is pinched at.
    pub from: &'static str,
    pub angle: f64,
    pub radius: f64,
    pub shadow: f64,
    pub pinch: f64,
    pub back: Rgb,
    pub ink: Rgb,
    pub edge: Option<PeelEdge>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PeelEdge {
    pub color: Rgb,
    pub width: f64,
    pub round: f64,
}

/// Degrees round the roll a peeled sheet goes at its full radius before it winds in: as the corner lifts, from the pinch's
/// end on (a share of the window), and at the end of the flick (which starts at another).
const ROUND: [f64; 3] = [150.0, 180.0, 170.0];
const PINCHED: f64 = 0.2;
const FLICK: f64 = 0.75;

impl Peel {
    /// The fold's normal, from what is still stuck toward the pinched corner.
    pub fn normal(&self) -> [f64; 2] {
        let sign = |low: bool| if low { -1.0 } else { 1.0 };
        let (sx, sy): (f64, f64) = (sign(self.from.ends_with("left")), sign(self.from.starts_with("top")));
        slice_normal((sy.atan2(sx) + self.angle.to_radians()).to_degrees())
    }

    /// Where the fold is `u` of the window through, px along its normal, and how far round the sheet goes, radians.
    pub fn fold(&self, u: f64, [w, h]: [f64; 2]) -> (f64, f64) {
        let n = self.normal();
        let along = [[-0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5]].map(|[x, y]| x * n[0] + y * n[1]);
        let from = along.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let to = along.into_iter().fold(f64::INFINITY, f64::min) - self.radius * w.min(h) - 2.0;
        let smooth = |s: f64| s * s * (3.0 - 2.0 * s);
        let [a, b, c] = ROUND;
        let round = if u < FLICK { a + (b - a) * smooth((u / PINCHED).min(1.0)) } else { b + (c - b) * smooth((u - FLICK) / (1.0 - FLICK)) };
        (from + (to - from) * hand(u, self.pinch), round.to_radians())
    }
}

/// A hand's pull, 0..1: the pinch (the first `pinch` of the time) lifts the corner at once and holds it under tension,
/// then the pull speeds up into a flick. A cubic between keys (when, how far, how fast).
fn hand(u: f64, pinch: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let held = |a: f64, p: f64, m: f64| [a * pinch, p, m * 0.34 / pinch];
    let keys = [held(0.0, 0.0, 0.5), held(0.53, 0.06, 0.12), held(1.0, 0.1, 0.55), [1.0, 1.0, 2.4 * 0.9 / (1.0 - pinch)]];
    for k in keys.windows(2) {
        let ([u0, p0, m0], [u1, p1, m1]) = (k[0], k[1]);
        if u <= u1 {
            let d = u1 - u0;
            let (x, m0, m1) = ((u - u0) / d, m0 * d, m1 * d);
            let (x2, x3) = (x * x, x * x * x);
            return (2.0 * x3 - 3.0 * x2 + 1.0) * p0 + (x3 - 2.0 * x2 + x) * m0 + (-2.0 * x3 + 3.0 * x2) * p1 + (x3 - x2) * m1;
        }
    }
    1.0
}

#[derive(Clone, Debug, Serialize)]
pub struct Shatter {
    pub center: Centre,
    pub material: &'static str,
    pub count: i64,
    pub seed: i64,
    pub crack: f64,
    pub shadow: f64,
    pub back: Rgb,
    pub ink: Rgb,
}

#[derive(Clone, Debug, Serialize)]
pub struct Tear {
    pub center: [f64; 2],
    /// The end the rip starts at.
    pub from: &'static str,
    pub angle: f64,
    pub jag: f64,
    pub run: f64,
    pub shadow: f64,
    pub seed: i64,
    pub back: Rgb,
    pub ink: Rgb,
}

/// A game's screen wipe: the finished frame `held` slides down in columns `over` the new shot's live frames, or at the
/// clip's end the live ones slide down over the first.
#[derive(Clone, Debug, Serialize)]
pub struct Melt {
    pub width: f64,
    pub seed: i64,
    pub stagger: f64,
    pub steps: i64,
    pub held: i64,
    pub over: bool,
}

impl Motion {
    pub fn name(&self) -> &'static str {
        match self {
            Motion::Expand(_) => "expand",
            Motion::Collapse(_) => "collapse",
            Motion::Slash(_) => "slash",
            Motion::Whip(_) => "whip",
            Motion::Slice(_) => "slice",
            Motion::Spin(_) => "spin",
            Motion::Page(_) => "page",
            Motion::Peel(_) => "peel",
            Motion::Shatter(_) => "shatter",
            Motion::Tear(_) => "tear",
            Motion::Melt(_) => "melt",
        }
    }

    /// Whether it may stand at the clip's end, the loop's wrap onto its first frame.
    pub fn wraps(&self) -> bool {
        matches!(self, Motion::Page(_) | Motion::Melt(_))
    }
}

/// An entry checked and filled in, not yet on the cut.
pub(crate) struct Asked {
    pub at: f64,
    pub dur: f64,
    pub motion: Motion,
}

fn centre(v: Option<&Value>) -> Result<Centre> {
    match v {
        None => Ok(Centre::Subject),
        Some(Value::String(s)) if s == "subject" => Ok(Centre::Subject),
        Some(Value::String(s)) => Ok(Centre::Point { expr: s.clone() }),
        Some(v @ Value::Array(a)) if a.len() == 2 => Ok(Centre::Frame { at: pair(v, "center")? }),
        Some(v @ Value::Array(a)) if a.len() == 3 => {
            let [x, y, z] = table::vector::<3>(v, "center")?.map(float);
            Ok(Centre::Point { expr: format!("({x}, {y}, {z})") })
        }
        Some(v) => Err(anyhow!(
            "center = {}: expected 'subject', [x, y] (frame fractions), [x, y, z] (a world point) or an expression such as \
             'bone(\"spine\").head'",
            v.repr()
        )),
    }
}

fn slice_centre(v: Option<&Value>, what: &str) -> Result<Centre> {
    match v {
        None => Ok(Centre::Frame { at: [0.5, 0.5] }),
        Some(Value::String(s)) if s == "figure" => Ok(Centre::Figure),
        Some(v @ Value::Array(a)) if a.len() == 2 => Ok(Centre::Frame { at: fractions(v, format_args!("{what}: center"))? }),
        Some(v) => Err(anyhow!(
            "{what}: center = {}: expected [x, y] (frame fractions) or \"figure\" (the centroid of the outgoing flat shot's \
             figure)",
            v.repr()
        )),
    }
}

/// The shutter of a whip and a spin, in frames.
fn blur(t: &Table) -> Result<f64> {
    let b = t.f64("blur", 1.0)?;
    if (0.0..=4.0).contains(&b) {
        Ok(b)
    } else {
        Err(t.fail(format_args!("blur = {}: the shutter in frames, 0 .. 4", float(b))))
    }
}

/// A whole number between `lo` and `hi` (a `true` or a `3.0` is not one).
fn whole(t: &Table, key: &str, default: i64, lo: i64, hi: i64) -> Result<i64> {
    match t.get(key) {
        None => Ok(default),
        Some(Value::Integer(n)) if (lo..=hi).contains(n) => Ok(*n),
        Some(v) => Err(t.fail(format_args!("{key} = {}: expected a whole number in {lo} .. {hi}", v.repr()))),
    }
}

/// One `[[transition]]` with its defaults, its colours resolved.
pub(crate) fn normalize_transition(spec: &Value, pal: &Palette) -> Result<Asked> {
    let Value::Table(tab) = spec else { return Err(anyhow!("transition {}: expected a table", spec.repr())) };
    let kind = tab.get("kind").and_then(Value::as_str).and_then(|k| KINDS.into_iter().find(|x| *x == k)).ok_or_else(|| {
        anyhow!("transition kind = {}: expected one of {}", tab.get("kind").repr(), one_of(&KINDS))
    })?;
    let t = Table::new(tab, format!("transition {kind} at {}", tab.get("at").map_or("None".into(), plain)));
    let what = t.what().to_owned();
    // the keys a kind takes beside `at` and `kind`, its length, and how it eases (None: its motion is set)
    let (keys, dur, how): (&[&str], f64, Option<&str>) = match kind {
        "expand" | "collapse" => (&["at", "kind", "dur", "ease", "scale", "turn", "center", "edge"], 0.4, Some("in")),
        "slash" => (&["at", "kind", "dur", "ease", "angle", "width", "color", "second", "dir"], 0.18, Some("inout")),
        "whip" => (&["at", "kind", "dur", "ease", "dir", "blur"], 0.15, Some("inout")),
        "slice" => (&["at", "kind", "dur", "ease", "center", "angle", "edge"], 0.3, Some("in")),
        "spin" => (&["at", "kind", "dur", "after", "turns", "blur", "scale", "center", "back"], 0.3, None),
        "page" => {
            (&["at", "kind", "dur", "ease", "dir", "angle", "radius", "back", "through", "shadow"], 0.6, Some("inout"))
        }
        "peel" => (&["at", "kind", "dur", "from", "angle", "radius", "back", "shadow", "edge", "pinch"], 1.0, None),
        "shatter" => (&["at", "kind", "dur", "center", "material", "count", "seed", "crack", "shadow"], 0.5, None),
        "tear" => {
            (&["at", "kind", "dur", "center", "angle", "from", "jag", "run", "seed", "back", "shadow"], 0.7, None)
        }
        _ => (&["at", "kind", "dur", "width", "seed", "stagger", "steps"], 1.0, None),
    };
    t.only_sorted(keys)?;
    if !t.has("at") {
        return Err(t.fail("needs `at` (clip seconds of the cut)"));
    }
    let (at, dur) = (t.f64_req("at")?, t.f64("dur", dur)?);
    if dur <= 0.0 {
        return Err(t.fail("dur must be positive"));
    }
    let ease = match how {
        None => Ease::In,
        Some(d) => ease(t.get("ease"), d, |got| t.fail(format_args!("ease = {got}, expected one of {}", one_of(&tween::EASES))))?,
    };
    let light = |key: &str| -> Result<Rgb> { rgb_or(&t, key, lightest(pal)?, pal, format_args!("{what}: {key}")) };
    let ink = || -> Result<Rgb> { named(palette::darkest(pal)?, pal, format_args!("{what}: shadow")) };
    let motion = match kind {
        "whip" => Motion::Whip(Whip { ease, dir: word(&t, "dir", "left", &WAYS, " (the way the pictures go)")?, blur: blur(&t)? }),
        "slash" => {
            let angle = t.f64("angle", -20.0)?;
            let width = t.f64("width", 0.3)?;
            if !(width > 0.0 && width <= 1.5) {
                return Err(t.fail(format_args!(
                    "width = {}: expected a fraction of the frame diagonal in (0, 1.5]",
                    float(width)
                )));
            }
            let color = rgb_or(&t, "color", "love", pal, format_args!("{what}: color"))?;
            let dir = word(&t, "dir", "right", &SIDEWAYS, "")?;
            let second = match t.get("second") {
                None => None,
                Some(Value::Table(tab)) => {
                    let s = Table::new(tab, format!("{what}: second"));
                    s.only_sorted(&["color", "width", "offset"])?;
                    let b = Band {
                        color: rgb_or(&s, "color", "text", pal, format_args!("{what}: second.color"))?,
                        width: s.f64("width", 0.04)?,
                        offset: s.f64("offset", -0.03)?,
                    };
                    if b.width <= 0.0 {
                        return Err(t.fail("second.width must be positive"));
                    }
                    Some(b)
                }
                Some(v) => return Err(t.fail(format_args!("second = {}: expected {{color, width, offset}}", v.repr()))),
            };
            Motion::Slash(Slash { ease, angle, width, color, dir, second })
        }
        "slice" => Motion::Slice(Slice {
            ease,
            angle: t.f64("angle", -20.0)?,
            center: slice_centre(t.get("center"), &what)?,
            edge: ring_opt(&t, "edge", pal, 4.0)?,
        }),
        "spin" => {
            let after = t.f64("after", dur)?;
            if after <= 0.0 {
                return Err(t.fail(format_args!("after = {}: the seconds it spins on after the cut, positive", float(after))));
            }
            let turns = t.f64("turns", 1.5)?;
            if turns == 0.0 {
                return Err(t.fail("turns = 0: a spin turns (clockwise; negative turns go counter-clockwise)"));
            }
            let blur = blur(&t)?;
            let scale = t.f64("scale", 0.9)?;
            if !(scale > 0.0 && scale <= 2.0) {
                return Err(t.fail(format_args!("scale = {}: the picture's scale at the cut, in (0, 2]", float(scale))));
            }
            let at = t.get("center").map_or(Ok([0.5, 0.5]), |v| fractions(v, format_args!("{what}: center")))?;
            let back = match t.get("back") {
                None => SpinBack::Mirror,
                Some(Value::String(s)) if s == "mirror" => SpinBack::Mirror,
                Some(v) => SpinBack::Colour(rgb(v, pal, format_args!("{what}: back"))?),
            };
            Motion::Spin(Spin { after, turns, blur, scale, center: Centre::Frame { at }, back })
        }
        "page" => Motion::Page(Page {
            ease,
            dir: word(&t, "dir", "left", &WAYS, " (the way the page turns over)")?,
            angle: ranged(&t, "angle", "angle", 20.0, -60.0, 60.0)?,
            radius: ranged(&t, "radius", "radius", 0.12, 0.01, 0.5)?,
            through: ranged(&t, "through", "through", 0.18, 0.0, 1.0)?,
            shadow: ranged(&t, "shadow", "shadow", 0.45, 0.0, 1.0)?,
            back: light("back")?,
            still: None,
        }),
        "peel" => Motion::Peel(Peel {
            from: word(&t, "from", "bottom-right", &CORNERS, " (the corner it is pinched at)")?,
            angle: ranged(&t, "angle", "angle", 0.0, -40.0, 40.0)?,
            radius: ranged(&t, "radius", "radius", 0.11, 0.01, 0.3)?,
            shadow: ranged(&t, "shadow", "shadow", 0.45, 0.0, 1.0)?,
            pinch: ranged(&t, "pinch", "pinch", 0.2, 0.05, 0.5)?,
            back: light("back")?,
            ink: ink()?,
            edge: match t.get("edge") {
                None => None,
                Some(Value::Table(tab)) => {
                    let e = Table::new(tab, format!("{what}: edge"));
                    e.only_sorted(&["color", "width", "round"])?;
                    let color = rgb_or(&e, "color", lightest(pal)?, pal, format_args!("{what}: edge.color"))?;
                    let e = e.named(what.clone());
                    Some(PeelEdge {
                        color,
                        width: ranged(&e, "width", "edge.width", 16.0, 0.0, 200.0)?,
                        round: ranged(&e, "round", "edge.round", 0.03, 0.0, 0.25)?,
                    })
                }
                Some(v) => return Err(t.fail(format_args!("edge = {}: expected {{color, width, round}}", v.repr()))),
            },
        }),
        "shatter" => {
            let center = match t.get("center") {
                None => Centre::Frame { at: [0.5, 0.45] },
                Some(v @ Value::Table(c)) => match (c.get("point").and_then(Value::as_str), c.len()) {
                    (Some(p), 1) if !p.trim().is_empty() => Centre::Point { expr: p.to_owned() },
                    _ => {
                        return Err(t.fail(format_args!("center = {}: expected {{point = \"<expression>\"}} or [x, y]", v.repr())));
                    }
                },
                Some(v) => Centre::Frame { at: fractions(v, format_args!("{what}: center"))? },
            };
            let material = word(&t, "material", "plastic", &["plastic", "paper", "glass"], "")?;
            let count = whole(&t, "count", 80, 12, 400)?;
            let seed = whole(&t, "seed", 1, -(1 << 31), (1 << 31) - 1)?;
            Motion::Shatter(Shatter {
                center,
                material,
                count,
                seed,
                crack: ranged(&t, "crack", "crack", 0.05, 0.0, 1.0)?,
                shadow: ranged(&t, "shadow", "shadow", 0.4, 0.0, 1.0)?,
                back: named(lightest(pal)?, pal, format_args!("{what}: back"))?,
                ink: ink()?,
            })
        }
        "tear" => {
            let center = t.get("center").map_or(Ok([0.5, 0.5]), |v| fractions(v, format_args!("{what}: center")))?;
            let from = word(&t, "from", "top", &["top", "bottom"], " (the end the rip starts at)")?;
            let angle = ranged(&t, "angle", "angle", 6.0, -45.0, 45.0)?;
            let jag = ranged(&t, "jag", "jag", 0.02, 0.0, 0.1)?;
            let run = ranged(&t, "run", "run", 0.13, 0.0, 60.0)?;
            let shadow = ranged(&t, "shadow", "shadow", 0.4, 0.0, 1.0)?;
            if run <= 0.0 || run >= dur {
                return Err(t.fail(format_args!(
                    "run = {}: the rip takes part of the window, in (0, dur = {})",
                    float(run),
                    float(dur)
                )));
            }
            let seed = match t.get("seed") {
                None => 1,
                Some(Value::Integer(n)) => *n,
                Some(v) => return Err(t.fail(format_args!("seed = {}: expected a whole number", v.repr()))),
            };
            Motion::Tear(Tear { center, from, angle, jag, run, shadow, seed, back: light("back")?, ink: ink()? })
        }
        "melt" => {
            let num = |k: &str, default: f64, lo: &str, hi: &str, whole: bool| -> Result<f64> {
                let (a, b): (f64, f64) = (lo.parse()?, hi.parse()?);
                match t.get(k).map(|v| (v, table::number(v, ""))) {
                    None => Ok(default),
                    Some((_, Ok(x))) if x >= a && x <= b && (!whole || x.fract() == 0.0) => Ok(x),
                    Some((v, _)) => Err(t.fail(format_args!(
                        "{k} = {}: expected a {}number in {lo} .. {hi}",
                        v.repr(),
                        if whole { "whole " } else { "" }
                    ))),
                }
            };
            Motion::Melt(Melt {
                width: num("width", 6.0, "1.0", "256.0", false)?,
                seed: num("seed", 1.0, "0", "2147483647", true)? as i64,
                stagger: num("stagger", 0.4, "0.0", "0.9", false)?,
                steps: num("steps", 16.0, "1", "256", true)? as i64,
                held: 0,
                over: false,
            })
        }
        _ => {
            let bad = |v: &Value| t.fail(format_args!("scale = {}: expected [lo, hi] or [lo, \"fill\"]", v.repr()));
            let scale = match t.get("scale") {
                None => (1.0, None),
                Some(v) => {
                    let Some([lo, hi]) = v.as_array().map(Vec::as_slice) else { return Err(bad(v)) };
                    let lo = table::number(lo, "").map_err(|_| bad(v))?;
                    let hi = match hi.as_str() {
                        Some("fill") => None,
                        _ => Some(table::number(hi, "").map_err(|_| bad(v))?),
                    };
                    if lo <= 0.0 || hi.is_some_and(|hi| hi <= lo) {
                        return Err(t.fail(format_args!("scale = {}: expected 0 < lo < hi", v.repr())));
                    }
                    (lo, hi)
                }
            };
            let grow = Grow {
                ease,
                scale,
                turn: t.get("turn").map_or(Ok([0.0, 90.0]), |v| pair(v, "turn"))?,
                center: centre(t.get("center"))?,
                edge: ring_opt(&t, "edge", pal, 4.0)?,
            };
            if kind == "expand" { Motion::Expand(grow) } else { Motion::Collapse(grow) }
        }
    };
    Ok(Asked { at, dur, motion })
}

/// A value as Python's `str()` gives it: a string without its quotes.
pub(crate) fn plain(v: &Value) -> String {
    v.as_str().map_or_else(|| v.repr(), str::to_owned)
}

// ================================================================================================= timing
/// How far a window's motion is at its frame `k`, eased, never exactly 0 or 1 inside it.
fn through(k: f64, n: i64, ease: Ease) -> f64 {
    ease.at((k + 1.0) / (n + 1) as f64)
}

/// What a spin shows on a frame: the picture before the cut or the one after it, its turn in degrees, the degrees about
/// that turn its shutter sweeps, and its scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SpinState {
    pub incoming: bool,
    pub turn: f64,
    pub smear: [f64; 2],
    pub scale: f64,
}

impl Transition {
    pub fn holds(&self, frame: i64) -> bool {
        self.first <= frame && frame <= self.last
    }

    /// The wrap's held first frame, where the transition is the loop's wrap turned over it (a page at the clip's end).
    pub fn still(&self) -> Option<i64> {
        match &self.motion {
            Motion::Page(p) => p.still,
            _ => None,
        }
    }

    /// The scale and the turn in degrees of an expand's or a collapse's matte at window frame `k`; `hi` the scale that
    /// fills the frame.
    pub fn pose(&self, k: i64, hi: Option<f64>) -> Result<[f64; 2]> {
        let (g, back) = match &self.motion {
            Motion::Expand(g) => (g, false),
            Motion::Collapse(g) => (g, true),
            _ => return Err(anyhow!("a {} has no matte to place", self.motion.name())),
        };
        let top = hi.or(g.scale.1).ok_or_else(|| anyhow!("scale = [lo, 'fill'] needs the scale that fills the frame: pass hi"))?;
        let e = g.ease.at(k as f64 / (self.n - 1) as f64);
        let p = if back { 1.0 - e } else { e };
        Ok([tween::geometric(g.scale.0, top, p), tween::lerp(g.turn[0], g.turn[1], p)])
    }

    /// The frame at which the matte must fill the frame: the last of an expand, the first of a collapse.
    pub fn covering_frame(&self) -> i64 {
        if matches!(self.motion, Motion::Expand(_)) { self.last } else { self.first }
    }

    /// 0 .. 1 of the way at window frame `k` (fractions of a frame for a whip's speed): a slash's band along its sweep, a
    /// whip's pan, a slice's halves, a page's curl.
    pub fn progress(&self, k: f64) -> f64 {
        match &self.motion {
            Motion::Slash(s) => through(k, self.n, s.ease),
            Motion::Slice(s) => through(k, self.n, s.ease),
            Motion::Page(p) => through(k, self.n, p.ease),
            Motion::Whip(w) => w.ease.at(((k + 1.0) / (self.n + 1) as f64).clamp(0.0, 1.0)),
            Motion::Expand(g) | Motion::Collapse(g) => g.ease.at(k / (self.n - 1) as f64),
            _ => (k + 1.0) / self.n as f64,
        }
    }

    /// At rest upright on the frame before the window, fastest between the two shots, at rest again after it.
    fn spin_times(&self) -> (f64, f64, f64) {
        (self.first as f64 - 1.0, self.cut as f64 - 0.5, self.last as f64 + 1.0)
    }

    fn spin_angle(&self, turns: f64, t: f64) -> f64 {
        let (t0, tc, t1) = self.spin_times();
        let total = 360.0 * turns;
        let a = total * (tc - t0) / (t1 - t0);
        if t <= t0 {
            0.0
        } else if t >= t1 {
            total
        } else if t <= tc {
            a * tween::pow((t - t0) / (tc - t0), 2.0)
        } else {
            let v = (t - tc) / (t1 - tc);
            a + (total - a) * (1.0 - tween::pow(1.0 - v, 2.0))
        }
    }

    pub fn spin_state(&self, frame: i64) -> Option<SpinState> {
        let Motion::Spin(s) = &self.motion else { return None };
        let (f, (t0, tc, t1)) = (frame as f64, self.spin_times());
        let th = self.spin_angle(s.turns, f);
        let half = s.blur / 2.0;
        let (a, b) = (self.spin_angle(s.turns, f - half) - th, self.spin_angle(s.turns, f + half) - th);
        let dip = Ease::InOut.at(if f <= tc { (f - t0) / (tc - t0) } else { (t1 - f) / (t1 - tc) });
        let incoming = frame >= self.cut;
        Some(SpinState {
            incoming,
            turn: if incoming { th - 360.0 * s.turns } else { th },
            smear: if b < a { [b, a] } else { [a, b] },
            scale: 1.0 - (1.0 - s.scale) * dip,
        })
    }

    /// How many px each column of a melt is wide, and how far each has slid down on `frame`, on a `size` picture.
    pub fn melt_columns(&self, frame: i64, size: [u32; 2], frame0: i64) -> Option<(u32, Vec<i64>)> {
        let Motion::Melt(m) = &self.motion else { return None };
        let (w, h) = (size[0] as f64, size[1] as f64);
        let px = np::rint(m.width * w.min(h) / 1080.0).max(1.0);
        let n = (w / px).ceil() as usize;
        // the moves: the even frames of the window, and the first even one after it, where every column has gone
        let moves = (self.first..=self.last).filter(|f| (f - frame0).rem_euclid(2) == 0).count() as i64 + 1;
        let done = (self.first..=self.last.min(frame)).filter(|f| (f - frame0).rem_euclid(2) == 0).count() as i64
            + i64::from(frame > self.last && frame >= self.last + 1 + (self.last + 1 - frame0).rem_euclid(2));
        let u = done as f64 / moves as f64;
        let slid = |a: f64| {
            let v = if u <= a { 0.0 } else { ((u - a) / (1.0 - a)).min(1.0) };
            np::rint(h * tween::pow(v, FALL)) as i64
        };
        Some((px as u32, m.starts(n).into_iter().map(slid).collect()))
    }
}

/// A moving column's place is its share of the way to this power: it gathers speed.
const FALL: f64 = 1.7;

impl Melt {
    /// When each of `n` columns starts, 0 .. `stagger`: a walk of a step or none from neighbour to neighbour.
    pub fn starts(&self, n: usize) -> Vec<f64> {
        let mut rnd = PyRandom::new(self.seed);
        let s = self.steps;
        let mut level = rnd.randrange(s as usize) as i64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i > 0 {
                level = (level + rnd.randrange(3) as i64 - 1).clamp(0, s - 1);
            }
            out.push(if s == 1 { 0.0 } else { self.stagger * level as f64 / (s - 1) as f64 });
        }
        out
    }
}

/// The unit normal of a slice's cut at `angle` degrees off vertical, the way the half on its side travels (y down).
pub fn slice_normal(angle: f64) -> [f64; 2] {
    let a = angle.to_radians();
    [a.cos(), a.sin()]
}

/// How far each half of a picture cut through `centre` across `normal` travels to leave it, the normal's side first.
pub fn slice_reach(size: [f64; 2], centre: [f64; 2], normal: [f64; 2]) -> [f64; 2] {
    let [w, h] = size;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for x in [-0.5, w - 0.5] {
        for y in [-0.5, h - 0.5] {
            let s = (x - centre[0]) * normal[0] + (y - centre[1]) * normal[1];
            (lo, hi) = (lo.min(s), hi.max(s));
        }
    }
    [hi + 1.0, 1.0 - lo]
}
