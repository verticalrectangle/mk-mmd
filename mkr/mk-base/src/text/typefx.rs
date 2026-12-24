//! Type effects (docs/design.md: Text, Lyrics): the `kinetic`, `backing` and `outline` tables of a text, checked, and the size
//! of the strip behind a word. A message is without the text's name (the stage adds it).
//!
//! `kinetic = {...}` (times in clip seconds, `[[t, v], ...]` lists are LINEAR keys, one per frame where it matters):
//!
//! ```text
//! show = [t_on, t_off]   the word is on screen from the frame at t_on until the frame at t_off (hidden after; optional)
//! scale, sx, sy          uniform scale and per-axis squash / stretch about the pivot (1 = rest)
//! dx, dy                 offset along the panel's right / up, in em (the font's size)
//! dxp, dyp               the same, in shares of the panel's width / height
//! rot                    rotation about the pivot, degrees (counter-clockwise seen from the front)
//! pivot                  "center" (default) | "bottom" | "top" of the word's ink box
//! tracking               character spacing multiplier over the text's own `tracking` (letters spreading)
//! weight                 radius (em) the filled letters are grown by (a bolder weight: copies on a ring)
//! opacity                0..1 alpha of the whole word
//! tint = {color, keys}   mix toward another palette colour, 0 = the text's own colour
//! drip = {t, g, stretch, life, seed}   the exit: from clip time t every letter stretches downward from its top and falls
//!                        (`g` px/s^2 at a 150 px em, `stretch` extra height, gone after `life` s), the first letter on t,
//!                        the rest within 0.1 s; opacity fades per letter
//! headroom               share the fit allows for the letters' spread (the lyrics stage sets it from the spread)
//! orbit = {center, keys, track}   a turn about `center` ([x, y] m in the text frame), keys in degrees counter-clockwise,
//!                        after everything above: a ring word carried round its ring; `track` names an object whose place
//!                        (seen from the text, on its plane) is where the centre has gone
//! bend = {radius, side}  the letters follow a circle of `radius` m through the word's pivot, its centre below the word
//!                        (side 1: the tops out) or above it (side -1: the tops in): type round a ring
//! wobble = {amp, phase, amount, sway, tilt, wave}   letters bobbing on a wave that travels along the word
//! yaw, pitch             the word turned in depth about its pivot, degrees: yaw its right side away (positive), pitch its
//!                        top away, then seen in perspective: big type skewed onto a tilted plane, flat in the text's own
//!                        plane again (a 2D projective warp)
//! persp                  the viewing distance of yaw and pitch, em (default 8; nearer is stronger)
//! ```
//!
//! Grade A.

use super::typewobble::Wobble;
use super::{Keys, number};
use crate::np;
use crate::pyjson::{self, Repr};
use anyhow::{Result, anyhow, bail};
use serde::de::{Error, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use toml::{Table, Value};

pub const KINETIC_KEYS: [&str; 22] = [
    "show", "scale", "sx", "sy", "dx", "dy", "dxp", "dyp", "rot", "tracking", "weight", "opacity", "tint", "drip", "pivot",
    "headroom", "orbit", "bend", "wobble", "yaw", "pitch", "persp",
];
/// The channels that move a word.
pub const MOTION: [&str; 10] = ["scale", "sx", "sy", "dx", "dy", "dxp", "dyp", "rot", "yaw", "pitch"];
/// The channels that are plain key lists.
pub const KEYED: [&str; 13] =
    ["scale", "sx", "sy", "dx", "dy", "dxp", "dyp", "rot", "yaw", "pitch", "tracking", "weight", "opacity"];
/// The viewing distance of a yaw or a pitch by default (em).
pub const PERSP: f64 = 8.0;
/// Emission tricks that need their own material.
const LOOK_KEYS: [&str; 6] = ["value", "blink", "flicker", "fade", "ghost", "halo"];

/// What a word turns and grows about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pivot {
    Center,
    Bottom,
    Top,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tint {
    pub color: Value,
    pub keys: Keys,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Drip {
    pub t: f64,
    pub g: f64,
    pub stretch: f64,
    pub life: f64,
    pub seed: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Orbit {
    pub center: [f64; 2],
    pub keys: Keys,
    pub track: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bend {
    pub radius: f64,
    pub side: i64,
}

/// A text's checked `kinetic`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kinetic {
    /// the plain channels ([`KEYED`]) in the order they were written
    pub keyed: Vec<(&'static str, Keys)>,
    /// from, and until when it is given
    pub show: Option<(f64, Option<f64>)>,
    pub pivot: Option<Pivot>,
    pub tint: Option<Tint>,
    pub drip: Option<Drip>,
    pub headroom: Option<f64>,
    pub orbit: Option<Orbit>,
    pub bend: Option<Bend>,
    pub wobble: Option<Wobble>,
    pub persp: Option<f64>,
}

impl Kinetic {
    /// A plain channel's keys.
    pub fn channel(&self, name: &str) -> Option<&Keys> {
        self.keyed.iter().find(|k| k.0 == name).map(|k| &k.1)
    }
}

impl Serialize for Kinetic {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(None)?;
        for (k, v) in &self.keyed {
            m.serialize_entry(k, v)?;
        }
        if let Some((on, off)) = self.show {
            m.serialize_entry("show", &[Some(on), off].into_iter().flatten().collect::<Vec<_>>())?;
        }
        macro_rules! put {
            ($($k:ident)*) => {$(if let Some(v) = &self.$k { m.serialize_entry(stringify!($k), v)?; })*};
        }
        put!(pivot tint drip headroom orbit bend wobble persp);
        m.end()
    }
}

/// What [`Kinetic`]'s `Serialize` writes, its channels in their order.
impl<'de> Deserialize<'de> for Kinetic {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Kinetic, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Kinetic;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("the keys of a moving text")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Kinetic, A::Error> {
                let mut out = Kinetic::default();
                while let Some(key) = m.next_key::<String>()? {
                    if let Some(name) = KEYED.iter().find(|n| **n == key) {
                        out.keyed.push((name, m.next_value()?));
                        continue;
                    }
                    match key.as_str() {
                        "show" => {
                            out.show = match m.next_value::<Vec<f64>>()?[..] {
                                [on] => Some((on, None)),
                                [on, off] => Some((on, Some(off))),
                                _ => return Err(A::Error::custom("show: one or two times")),
                            }
                        }
                        "pivot" => out.pivot = m.next_value()?,
                        "tint" => out.tint = m.next_value()?,
                        "drip" => out.drip = m.next_value()?,
                        "headroom" => out.headroom = m.next_value()?,
                        "orbit" => out.orbit = m.next_value()?,
                        "bend" => out.bend = m.next_value()?,
                        "wobble" => out.wobble = m.next_value()?,
                        "persp" => out.persp = m.next_value()?,
                        _ => return Err(A::Error::unknown_field(&key, &KINETIC_KEYS)),
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_map(Read)
    }
}

/// `[[t, v], ...]` in order.
pub fn key_list(v: &Value, what: &str) -> Result<Keys> {
    let pair = |k: &Value| match k.as_array()?.as_slice() {
        [t, x] => Some((number(t)?, number(x)?)),
        _ => None,
    };
    let keys: Option<Keys> = v.as_array().and_then(|a| a.iter().map(pair).collect());
    let mut keys = keys.ok_or_else(|| anyhow!("kinetic {what} is a list of [t, value] keys"))?;
    if keys.is_empty() {
        bail!("kinetic {what} has no keys");
    }
    keys.sort_by(|a, b| np::order(a.0, b.0).then(np::order(a.1, b.1)));
    Ok(keys)
}

fn only(t: &Table, known: &[&str]) -> bool {
    t.keys().all(|k| known.contains(&k.as_str()))
}

fn refuse(t: &Table, what: &str, known: &[&str]) -> Result<()> {
    if only(t, known) {
        return Ok(());
    }
    let odd = pyjson::sorted(t.keys().filter(|k| !known.contains(&k.as_str())));
    bail!("unknown {what} keys {odd} (known: {})", pyjson::sorted(known))
}

/// A number of a sub-table, `what` naming the table in the message.
fn or(t: &Table, what: &str, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| number(v).ok_or_else(|| anyhow!("{what} {key} = {}: a number", v.repr())))
}

/// The checked `kinetic` of a text, or `None` when it has none. A kinetic text takes no emission trick: they need a material
/// of their own.
pub fn kinetic_spec(spec: &Table) -> Result<Option<Kinetic>> {
    let k = match spec.get("kinetic") {
        None => return Ok(None),
        Some(Value::Table(k)) => k,
        Some(_) => bail!("kinetic must be a table"),
    };
    refuse(k, "kinetic", &KINETIC_KEYS)?;
    if let Some(bad) = LOOK_KEYS.iter().find(|b| spec.contains_key(**b)) {
        bail!("kinetic cannot be combined with `{bad}`");
    }
    let mut out = Kinetic::default();
    for (key, v) in k {
        if let Some(name) = KEYED.iter().find(|n| **n == key) {
            out.keyed.push((name, key_list(v, name)?));
            continue;
        }
        match key.as_str() {
            "tint" => {
                let bad = "kinetic tint is {color = slot, keys = [[t, v], ...]}";
                let (color, keys) = v.get("color").zip(v.get("keys")).ok_or_else(|| anyhow!(bad))?;
                if keys.as_array().is_some_and(Vec::is_empty) {
                    bail!(bad);
                }
                out.tint = Some(Tint { color: color.clone(), keys: key_list(keys, "tint")? });
            }
            "show" => {
                let t = v.as_array().and_then(|a| a.iter().map(number).collect::<Option<Vec<_>>>());
                out.show = match t.as_deref() {
                    Some([on]) => Some((*on, None)),
                    Some([on, off]) => Some((*on, Some(*off))),
                    _ => bail!("kinetic show is [t_on] or [t_on, t_off]"),
                };
            }
            "pivot" => {
                out.pivot = Some(match v.as_str() {
                    Some("center") => Pivot::Center,
                    Some("bottom") => Pivot::Bottom,
                    Some("top") => Pivot::Top,
                    _ => bail!("kinetic pivot is one of ['center', 'bottom', 'top']"),
                });
            }
            "drip" => {
                let known = ["t", "g", "stretch", "life", "seed"];
                let Some(d) = v.as_table().filter(|d| only(d, &known) && d.contains_key("t")) else {
                    bail!("kinetic drip is {{t, g, stretch, life, seed}} (t required)");
                };
                let n = |key: &str, default: f64| or(d, "kinetic drip", key, default);
                out.drip = Some(Drip {
                    t: n("t", 0.0)?,
                    g: n("g", 2600.0)?,
                    stretch: n("stretch", 3.2)?,
                    life: n("life", 0.55)?,
                    seed: n("seed", 1.0)? as i64,
                });
            }
            "headroom" => out.headroom = Some(or(k, "kinetic", "headroom", 0.0)?),
            "orbit" => out.orbit = Some(orbit(v)?),
            "bend" => {
                let b = v.as_table().filter(|b| only(b, &["radius", "side"]) && b.contains_key("radius"));
                let side = b.and_then(|b| or(b, "", "side", 1.0).ok()).filter(|s| s.abs() == 1.0);
                let (Some(b), Some(side)) = (b, side) else { bail!("kinetic bend is {{radius = m, side = 1 | -1}}") };
                let radius = or(b, "kinetic bend", "radius", 0.0)?;
                if !(radius > 0.0) {
                    bail!("kinetic bend radius must be positive");
                }
                out.bend = Some(Bend { radius, side: side as i64 });
            }
            "wobble" => out.wobble = Some(wobble(v)?),
            _ => {
                out.persp = Some(number(v).filter(|x| (0.5..=1000.0).contains(x)).ok_or_else(|| {
                    anyhow!("kinetic persp is the viewing distance of yaw and pitch in em, 0.5 .. 1000")
                })?);
            }
        }
    }
    if out.persp.is_some() && out.channel("yaw").is_none() && out.channel("pitch").is_none() {
        bail!("kinetic persp is the viewing distance of a yaw or a pitch: give one");
    }
    Ok(Some(out))
}

fn orbit(v: &Value) -> Result<Orbit> {
    let o = v.as_table().filter(|o| only(o, &["center", "keys", "track"]));
    let Some((o, keys)) = o.and_then(|o| Some((o, o.get("keys")?))) else {
        bail!("kinetic orbit is {{center = [x, y], keys = [[t, degrees], ...], track}}");
    };
    let center = match o.get("center").map(|c| c.as_array().map(Vec::as_slice)) {
        None => Some([0.0; 2]),
        Some(Some([x, y])) => number(x).zip(number(y)).map(|(x, y)| [x, y]),
        Some(_) => None,
    };
    let center = center.ok_or_else(|| anyhow!("kinetic orbit center is [x, y] metres in the text frame"))?;
    let track = match o.get("track") {
        None => None,
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(_) => bail!("kinetic orbit track is the name of an object"),
    };
    Ok(Orbit { center, keys: key_list(keys, "orbit")?, track })
}

fn wobble(v: &Value) -> Result<Wobble> {
    let w = v.as_table().filter(|w| only(w, &["amp", "phase", "amount", "sway", "tilt", "wave"]));
    let Some((w, amp, phase)) = w.and_then(|w| Some((w, w.get("amp")?, w.get("phase")?))) else {
        bail!("kinetic wobble is {{amp = [[t, v], ...], phase = [[t, cycles], ...], amount, sway, tilt, wave}}");
    };
    let n = |key: &str, default: f64| or(w, "kinetic wobble", key, default);
    let out = Wobble {
        amp: key_list(amp, "wobble amp")?,
        phase: key_list(phase, "wobble phase")?,
        amount: n("amount", 0.07)?,
        sway: n("sway", 0.35)?,
        tilt: n("tilt", 6.0)?,
        wave: n("wave", 4.0)?,
    };
    if !(out.wave > 0.0) || out.amount.min(out.sway).min(out.tilt) < 0.0 {
        bail!("kinetic wobble wave is positive and amount, sway and tilt are not negative");
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------- backing
const BACKING_KEYS: [&str; 11] =
    ["color", "pattern", "pattern_color", "pad", "height", "torn", "dz", "glow", "scale", "seed", "slant"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Pattern {
    Plain,
    Stripe,
    Dots,
    Check,
}

impl Pattern {
    /// The pattern's pitch (m) and its duty (a dot's radius).
    pub fn scale(self) -> Option<(f64, f64)> {
        match self {
            Pattern::Plain => None,
            Pattern::Stripe => Some((0.012, 0.38)),
            Pattern::Dots => Some((0.0165, 0.20)),
            Pattern::Check => Some((0.0102, 0.5)),
        }
    }
}

/// The strip behind a text.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Backing {
    pub color: Value,
    pub pattern: Pattern,
    pub pattern_color: Value,
    /// em each side
    pub pad: [f64; 2],
    /// em
    pub height: Option<f64>,
    /// share of the height
    pub torn: f64,
    /// metres behind the text
    pub dz: f64,
    pub glow: f64,
    /// of the pattern's pitch
    pub scale: f64,
    pub seed: i64,
    /// degrees its ends lean: a parallelogram
    pub slant: f64,
}

/// A table that may be left out or `false` (none) or `true` (all defaults).
fn wanted<'a>(spec: &'a Table, key: &str, empty: &'a Table, bad: &str) -> Result<Option<&'a Table>> {
    match spec.get(key) {
        None | Some(Value::Boolean(false)) => Ok(None),
        Some(Value::Boolean(true)) => Ok(Some(empty)),
        Some(Value::Table(t)) => Ok(Some(t)),
        Some(_) => bail!("{bad}"),
    }
}

/// The checked `backing` of a text, or `None`.
pub fn backing_spec(spec: &Table) -> Result<Option<Backing>> {
    let empty = Table::new();
    let Some(b) = wanted(spec, "backing", &empty, "backing is a table (color, pattern, pad, ...)")? else {
        return Ok(None);
    };
    refuse(b, "backing", &BACKING_KEYS)?;
    let pattern = match b.get("pattern").map_or(Some("plain"), Value::as_str) {
        Some("plain") => Pattern::Plain,
        Some("stripe") => Pattern::Stripe,
        Some("dots") => Pattern::Dots,
        Some("check") => Pattern::Check,
        _ => bail!("backing pattern must be one of ['plain', 'stripe', 'dots', 'check']"),
    };
    let pad = match b.get("pad").map(|p| p.as_array().map(Vec::as_slice)) {
        None => Some([0.55, 0.3]),
        Some(Some([x, y])) => number(x).zip(number(y)).map(|(x, y)| [x, y]),
        Some(_) => None,
    };
    let colour = |key: &str| b.get(key).cloned().unwrap_or_else(|| "surface".into());
    let n = |key: &str, default: f64| or(b, "backing", key, default);
    let out = Backing {
        color: colour("color"),
        pattern,
        pattern_color: colour("pattern_color"),
        pad: pad.ok_or_else(|| anyhow!("backing pad is [x, y] in em"))?,
        height: b.contains_key("height").then(|| n("height", 0.0)).transpose()?,
        torn: n("torn", 0.1)?,
        dz: n("dz", 0.0006)?,
        glow: n("glow", 0.3)?,
        scale: n("scale", 1.0)?,
        seed: n("seed", 1.0)? as i64,
        slant: n("slant", 0.0)?,
    };
    if out.height.is_some_and(|h| !(h > 0.0)) || !(out.scale > 0.0) || !(0.0..0.5).contains(&out.torn) {
        bail!("backing height and scale must be positive and torn in [0, 0.5)");
    }
    if !(-60.0..=60.0).contains(&out.slant) {
        bail!("backing slant is the lean of the strip's ends in degrees, -60 .. 60");
    }
    Ok(Some(out))
}

/// The width and height (m) of the strip behind an ink box (em at size 1) set at `em`: the ink plus `pad` each side, or the
/// fixed `height`.
pub fn tape_size(b: &Backing, ink: [f64; 2], em: f64) -> [f64; 2] {
    [(ink[0] + 2.0 * b.pad[0]) * em, b.height.unwrap_or(ink[1] + 2.0 * b.pad[1]) * em]
}

// ------------------------------------------------------------------------------------------------------- outline
/// The line round a text's letters.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Outline {
    pub color: Value,
    /// em
    pub width: f64,
    pub alpha: f64,
    /// metres behind the text
    pub dz: f64,
}

/// The checked `outline` of a text, or `None`.
pub fn outline_spec(spec: &Table) -> Result<Option<Outline>> {
    let empty = Table::new();
    let Some(o) = wanted(spec, "outline", &empty, "outline is a table (color, width, alpha)")? else { return Ok(None) };
    refuse(o, "outline", &["color", "width", "alpha", "dz"])?;
    let n = |key: &str, default: f64| or(o, "outline", key, default);
    let out = Outline {
        color: o.get("color").cloned().unwrap_or_else(|| "text".into()),
        width: n("width", 0.05)?,
        alpha: n("alpha", 0.5)?,
        dz: n("dz", 0.0003)?,
    };
    if !(out.width > 0.0) || !(out.alpha > 0.0 && out.alpha <= 1.0) {
        bail!("outline width must be positive and alpha in (0, 1]");
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moving_text_written_down_reads_back_the_same() {
        let t: Table = toml::from_str(
            r#"[kinetic]
            show = [0.1, 2.3]
            rot = [[0, -12.7], [0.30000000000000004, 5]]
            scale = [[0, 0.1]]
            pivot = "bottom"
            headroom = 0.2
            persp = 5.5
            yaw = [[1, 3]]
            tint = {color = "gold", keys = [[1, 0], [2, 0.8]]}
            drip = {t = 1, seed = -4}
            orbit = {keys = [[0, 0], [4, 90]]}
            bend = {radius = 0.9, side = -1}
            wobble = {amp = [[0, 0.7]], phase = [[0, 0.2]]}"#,
        )
        .unwrap();
        let k = kinetic_spec(&t).unwrap().unwrap();
        let said = serde_json::to_string(&k).unwrap();
        assert_eq!(serde_json::from_str::<Kinetic>(&said).unwrap(), k, "{said}");
        let open = Kinetic { show: Some((1.5, None)), ..Kinetic::default() };
        assert_eq!(serde_json::from_str::<Kinetic>(&serde_json::to_string(&open).unwrap()).unwrap(), open);
    }
}
