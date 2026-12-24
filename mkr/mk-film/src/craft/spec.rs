//! What a craft `[[text]]` may say, checked: the `craft` table with its kind's defaults and its colours, how a unit arrives
//! and how it leaves. Grade A, the errors too; they name keys and (line, word) numbers, never the words.

use anyhow::{Result, anyhow, bail};
use mk_base::colour;
use mk_base::np;
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, g, sorted};
use mkr_post::fx::craft::unit::Craft;
use mkr_post::fx::figure::Shadow;
use toml::{Table, Value};

type Rgb = [f32; 3];

pub const KINDS: [&str; 5] = ["emboss", "masking", "sticker", "cutpaper", "brush"];
const STYLES: [&str; 4] = ["slap", "write", "paint", "none"];
const LEAVES: [&str; 4] = ["cut", "peel", "drop", "wipe"];
const KEYS: [&str; 17] = [
    "kind", "color", "ink", "colors", "tape", "rim", "shadow", "arrive", "tilt", "tracking", "seed", "alpha", "halo", "jitter", "dry",
    "write", "rows",
];
const CORNERS: [&str; 5] = ["auto", "top_left", "top_right", "bottom_left", "bottom_right"];
const RIM: f64 = 16.0;
const RIM_COLOR: &str = "#ffffff";
/// The shadow under every unit: its offset in frame heights, its blur in px at 1080.
const SHADOW: (&str, [f64; 2], f64, f64) = ("text", [0.004, 0.007], 6.0, 0.3);

/// What a kind is by default: its colours (palette slots), how it arrives, how far off level it settles (degrees, a seeded
/// draw), its rim (px at 1080), the letter case it sets.
struct Defaults {
    color: &'static [&'static str],
    ink: Option<&'static str>,
    colors: Option<&'static [&'static str]>,
    tape: Option<&'static str>,
    style: &'static str,
    tilt: f64,
    rim: f64,
    case: &'static str,
    tracking: f64,
    alpha: f64,
    halo: f64,
    jitter: f64,
    dry: f64,
    write: f64,
}

const PLAIN: Defaults = Defaults {
    color: &["love"], ink: None, colors: None, tape: None, style: "slap", tilt: 3.0, rim: 0.0, case: "keep", tracking: 0.0, alpha: 1.0,
    halo: 0.0, jitter: 0.0, dry: 0.0, write: 0.4,
};
const DEFAULTS: [Defaults; 5] = [
    Defaults { ink: Some("base"), case: "upper", tracking: 0.12, halo: 0.55, ..PLAIN },
    Defaults { color: &["surface:gold:0.22"], ink: Some("text"), style: "write", tilt: 2.5, alpha: 0.88, ..PLAIN },
    Defaults { color: &[], colors: Some(&["love", "pine", "gold", "iris", "foam", "rose"]), rim: 16.0, tracking: 0.02, ..PLAIN },
    Defaults {
        color: &["surface", "overlay", "base"], ink: Some("text"), colors: Some(&["love", "gold", "pine", "rose", "foam", "iris"]),
        tape: Some("surface:gold:0.22"), tilt: 2.0, case: "upper", tracking: 0.06, jitter: 4.0, ..PLAIN
    },
    Defaults { style: "paint", tilt: 2.0, dry: 0.45, write: 0.3, ..PLAIN },
];

/// How a unit arrives. Over `fall` s it comes down from `big` times its size, `drop` frame heights up and `spin` degrees
/// round; on its contact it squashes `squash` deep, a spring of decay `td` and period `tp`. A pen or a brush starts `lead`
/// s before the unit's moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrive {
    pub big: f64,
    pub fall: f64,
    pub squash: f64,
    pub td: f64,
    pub tp: f64,
    pub spin: f64,
    pub drop: f64,
    pub lead: f64,
}

/// The numbers a style has, and their names in the order they are read; the last, `lead`, is a pen's and a brush's alone.
const ARRIVE_KEYS: [&str; 8] = ["big", "fall", "squash", "td", "tp", "spin", "drop", "lead"];
const ARRIVE: [&[f64]; 4] = [
    &[1.55, 0.08, 0.14, 0.07, 0.17, 9.0, 0.04],
    &[1.12, 0.05, 0.06, 0.05, 0.14, 4.0, 0.01, 0.15],
    &[1.0, 0.0, 0.0, 0.05, 0.14, 0.0, 0.0, 0.15],
    &[1.0, 0.0, 0.0, 0.05, 0.14, 0.0, 0.0],
];

/// How a unit leaves, in seconds. A peel is a hand's: a corner (across and down, 0 or 1; None: a seeded one of the top two)
/// lifts, the roll is pulled across, the unit is flicked off. A drop falls `g` frame heights/s^2 and turns `spin` degrees a
/// second. A wipe is a thumb's over paint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Leave {
    Cut,
    Peel { lift: f64, pull: f64, flick: f64, corner: Option<[f64; 2]> },
    Drop { g: f64, spin: f64, life: f64 },
    Wipe { life: f64 },
}

impl Leave {
    /// How long it takes; None: gone at once.
    pub fn takes(&self) -> Option<f64> {
        match self {
            Leave::Cut => None,
            Leave::Peel { lift, pull, flick, .. } => Some(lift + pull + flick),
            Leave::Drop { life, .. } | Leave::Wipe { life } => Some(*life),
        }
    }
}

/// A `craft` table, checked.
#[derive(Clone, Debug)]
pub struct Spec {
    pub kind: &'static str,
    /// What its units are drawn from: one a colour of `color`, taken in turn.
    pub crafts: Vec<Craft>,
    pub tilt: f64,
    pub tracking: f64,
    pub seed: i64,
    /// Seconds a pen or a brush takes for a unit in one go.
    pub write: f64,
    pub rows: usize,
    /// Its offset in frame heights and its blur in px at 1080.
    pub shadow: Option<Shadow>,
    pub arrive: Arrive,
    pub case: &'static str,
}

/// A finite number, within `lo..=hi` where they are given.
pub(super) fn num(v: &Value, what: impl std::fmt::Display, lo: Option<f64>, hi: Option<f64>) -> Result<f64> {
    let x = match v {
        Value::Float(x) => *x,
        Value::Integer(n) => *n as f64,
        _ => f64::NAN,
    };
    if !x.is_finite() {
        bail!("{what} = {}: expected a number", v.repr());
    }
    within(x, what, (lo, hi), |v| v.repr())
}

fn within(x: f64, what: impl std::fmt::Display, (lo, hi): (Option<f64>, Option<f64>), say: impl Fn(f64) -> String) -> Result<f64> {
    if lo.is_some_and(|lo| x < lo) || hi.is_some_and(|hi| x > hi) {
        bail!("{what} = {}: expected a number in [{}, {}]", g(x), lo.map_or("-inf".into(), &say), hi.map_or("inf".into(), &say));
    }
    Ok(x)
}

/// How many rows.
pub(super) fn rows(v: &Value, what: impl std::fmt::Display) -> Result<usize> {
    let x = num(v, &what, None, None)?;
    Ok(within(x, what, (Some(1.0), Some(6.0)), g)? as usize)
}

pub(super) fn pair(v: &Value, what: impl std::fmt::Display) -> Result<[f64; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([x, y]) => Ok([num(x, &what, None, None)?, num(y, &what, None, None)?]),
        _ => bail!("{what} = {}: expected [x, y]", v.repr()),
    }
}

/// The keys of `t` that are not in `known`, as an error lists them.
pub(super) fn extra<'k>(t: &'k Table, known: &[&str]) -> Option<String> {
    let bad: Vec<&'k String> = t.keys().filter(|k| !known.contains(&k.as_str())).collect();
    (!bad.is_empty()).then(|| sorted(bad))
}

fn place(name: &str, names: &[&str]) -> Option<usize> {
    names.iter().position(|n| *n == name)
}

/// The colours a table names, with their defaults.
struct Colours<'a> {
    craft: &'a Table,
    palette: &'a Palette,
    what: &'a str,
}

impl Colours<'_> {
    fn one(&self, v: &Value, what: std::fmt::Arguments) -> Result<Rgb> {
        let c = colour::resolve_colour(v, self.palette).map_err(|e| anyhow!("{what}: {e}"))?;
        Ok(c.map(|v| np::py_round(v, 6) as f32))
    }

    fn named(&self, slot: &str, what: std::fmt::Arguments) -> Result<Rgb> {
        self.one(&Value::from(slot), what)
    }

    fn many(&self, v: &Value, what: std::fmt::Arguments) -> Result<Vec<Rgb>> {
        match v {
            Value::String(_) => Ok(vec![self.one(v, what)?]),
            Value::Array(a) if !a.is_empty() => a.iter().map(|c| self.one(c, what)).collect(),
            v => bail!("{what} = {}: expected a colour or a list of them", v.repr()),
        }
    }

    fn slots(&self, slots: &[&str], what: std::fmt::Arguments) -> Result<Vec<Rgb>> {
        slots.iter().map(|s| self.named(s, what)).collect()
    }

    fn key(&self, key: &str, default: Option<&str>) -> Result<Option<Rgb>> {
        let what = format_args!("{} craft {key}", self.what);
        match (self.craft.get(key), default) {
            (Some(v), _) => self.one(v, what).map(Some),
            (None, Some(d)) => self.named(d, what).map(Some),
            (None, None) => Ok(None),
        }
    }
}

/// The `craft` table checked, with its kind's defaults and its colours resolved.
pub fn craft_spec(v: Option<&Value>, palette: &Palette, what: &str) -> Result<Spec> {
    let Some(c) = v.and_then(Value::as_table) else { bail!("{what}: craft = {{kind = ...}} is a table") };
    if let Some(bad) = extra(c, &KEYS) {
        bail!("{what}: unknown craft keys {bad} (known: {})", sorted(KEYS));
    }
    let Some(k) = c.get("kind").and_then(Value::as_str).and_then(|k| place(k, &KINDS)) else {
        bail!("{what}: craft kind {} is none of {}", c.get("kind").repr(), KINDS.join(", "));
    };
    let d = &DEFAULTS[k];
    let of = Colours { craft: c, palette, what };
    let color = match c.get("color") {
        Some(v @ Value::Array(_)) => of.many(v, format_args!("{what} craft color"))?,
        Some(v) => vec![of.one(v, format_args!("{what} craft color"))?],
        None => of.slots(d.color, format_args!("{what} craft color"))?,
    };
    let ink = of.key("ink", d.ink)?;
    let tape = of.key("tape", d.tape)?;
    let colors = match (c.get("colors"), d.colors) {
        (Some(v), _) => of.many(v, format_args!("{what} craft colors"))?,
        (None, Some(d)) => of.slots(d, format_args!("{what} craft colors"))?,
        (None, None) => color.clone(),
    };
    let or = |key: &str, default: f64, lo: f64, hi: f64| c.get(key).map_or(Ok(default), |v| num(v, format_args!("{what} craft {key}"), Some(lo), Some(hi)));
    let tilt = or("tilt", d.tilt, 0.0, 45.0)?;
    let tracking = or("tracking", d.tracking, -0.3, 1.0)?;
    let seed = c.get("seed").map_or(Ok(1.0), |v| num(v, format_args!("{what} craft seed"), None, None))? as i64;
    let alpha = or("alpha", d.alpha, 0.05, 1.0)?;
    let halo = or("halo", d.halo, 0.0, 1.0)?;
    let jitter = or("jitter", d.jitter, 0.0, 20.0)?;
    let dry = or("dry", d.dry, 0.0, 1.0)?;
    let write = or("write", d.write, 0.02, 5.0)?;
    let rows = c.get("rows").map_or(Ok(1), |v| rows(v, format_args!("{what} craft rows")))?;
    let rim = rim(c.get("rim"), d.rim, &of)?;
    let shadow = shadow(c.get("shadow"), &of)?;
    let arrive = arrive(c.get("arrive"), d.style, what)?;
    let ink = ink.unwrap_or_default();
    let crafts = match KINDS[k] {
        "emboss" => color.iter().map(|c| Craft::Emboss { color: *c, ink, halo }).collect(),
        "masking" => color.iter().map(|c| Craft::Masking { color: *c, ink, alpha }).collect(),
        "sticker" => vec![Craft::Sticker { colors, rim }],
        "cutpaper" => color.iter().map(|c| Craft::Cutpaper { color: *c, ink, colors: colors.clone(), tape: tape.unwrap_or_default(), jitter }).collect(),
        _ => color.iter().map(|c| Craft::Brush { color: *c, dry, rim }).collect(),
    };
    Ok(Spec { kind: KINDS[k], crafts, tilt, tracking, seed, write, rows, shadow, arrive, case: d.case })
}

fn rim(v: Option<&Value>, default: f64, of: &Colours) -> Result<Option<(Rgb, f64)>> {
    let what = of.what;
    let wide = |v: &Value, key: &str| num(v, format_args!("{what} craft {key}"), Some(0.0), Some(80.0));
    let width = match v {
        None => default,
        Some(Value::Boolean(false)) => 0.0,
        Some(Value::Table(t)) => {
            if extra(t, &["color", "width"]).is_some() {
                bail!("{what}: craft rim = {}: false, a width (px at 1080) or {{color, width}}", t.repr());
            }
            let said = format_args!("{what} craft rim color");
            let color = t.get("color").map_or_else(|| of.named(RIM_COLOR, said), |v| of.one(v, said))?;
            return Ok(Some((color, t.get("width").map_or(Ok(RIM), |v| wide(v, "rim width"))?)));
        }
        Some(v) => wide(v, "rim")?,
    };
    let color = of.named(RIM_COLOR, format_args!("{what} craft rim"))?;
    Ok((width > 0.0).then_some((color, width)))
}

fn shadow(v: Option<&Value>, of: &Colours) -> Result<Option<Shadow>> {
    let (none, what) = (Table::new(), of.what);
    let t = match v {
        Some(Value::Boolean(false)) => return Ok(None),
        None => &none,
        Some(Value::Table(t)) if extra(t, &["color", "offset", "blur", "alpha"]).is_none() => t,
        Some(v) => bail!("{what}: craft shadow = {}: false or {{color, offset, blur, alpha}}", v.repr()),
    };
    let said = format_args!("{what} craft shadow color");
    let or = |key: &str, default: f64, hi: f64| t.get(key).map_or(Ok(default), |v| num(v, format_args!("{what} craft shadow {key}"), Some(0.0), Some(hi)));
    Ok(Some(Shadow {
        color: t.get("color").map_or_else(|| of.named(SHADOW.0, said), |v| of.one(v, said))?,
        offset: t.get("offset").map_or(Ok(SHADOW.1), |v| pair(v, format_args!("{what} craft shadow offset")))?,
        blur: or("blur", SHADOW.2, 200.0)?,
        alpha: or("alpha", SHADOW.3, 1.0)?,
    }))
}

fn arrive(v: Option<&Value>, default: &str, what: &str) -> Result<Arrive> {
    let none = Table::new();
    let t = match v {
        None => &none,
        Some(Value::Table(t)) => t,
        Some(v) => bail!("{what}: craft arrive = {}: a table {{style, ...}}", v.repr()),
    };
    let style = t.get("style").map_or(Some(default), Value::as_str);
    let Some(k) = style.and_then(|s| place(s, &STYLES)) else {
        bail!("{what}: craft arrive style {} is none of {}", t.get("style").repr(), STYLES.join(", "));
    };
    let known = &ARRIVE_KEYS[..ARRIVE[k].len()];
    if let Some(bad) = extra(t, &[&["style"], known].concat()) {
        bail!("{what}: craft arrive keys {bad} are not {}'s (it has {})", STYLES[k].repr(), sorted(known));
    }
    let mut n = [0.0; 8];
    for ((n, key), default) in n.iter_mut().zip(known).zip(ARRIVE[k]) {
        *n = t.get(*key).map_or(Ok(*default), |v| num(v, format_args!("{what} craft arrive {key}"), Some(0.0), None))?;
    }
    let [big, fall, squash, td, tp, spin, drop, lead] = n;
    Ok(Arrive { big: big.max(0.05), fall, squash, td: td.max(1e-3), tp: tp.max(1e-3), spin, drop, lead })
}

/// `leave`: a style's name, or `{style, ...}` with that style's numbers.
pub fn leave_spec(v: Option<&Value>, what: &str) -> Result<Leave> {
    let mut named = Table::new();
    let shown;
    let t = match v {
        None => return Ok(Leave::Cut),
        Some(Value::String(s)) => {
            named.insert("style".into(), Value::from(s.as_str()));
            shown = named.repr();
            &named
        }
        Some(v) => {
            shown = v.repr();
            v.as_table().unwrap_or(&named)
        }
    };
    let Some(style) = t.get("style").and_then(Value::as_str).and_then(|s| place(s, &LEAVES)) else {
        bail!("{what} = {shown}: one of {} or {{style, ...}}", LEAVES.join(", "));
    };
    let known: &[&str] = [&[][..], &["lift", "pull", "flick", "corner"], &["g", "spin", "life"], &["life"]][style];
    if let Some(bad) = extra(t, &[&["style"], known].concat()) {
        bail!("{what}: keys {bad} are not {}'s (it has {})", LEAVES[style].repr(), sorted(known));
    }
    let or = |key: &str, default: f64| t.get(key).map_or(Ok(default), |v| num(v, format_args!("{what} {key}"), Some(0.0), None));
    Ok(match style {
        0 => Leave::Cut,
        1 => {
            let (lift, pull, flick) = (or("lift", 0.3)?, or("pull", 0.12)?, or("flick", 0.16)?);
            let corner = match t.get("corner").map_or(Some("auto"), Value::as_str).filter(|c| CORNERS.contains(c)) {
                Some("auto") => None,
                Some(c) => Some([f64::from(c.ends_with("right")), f64::from(c.starts_with("bottom"))]),
                None => bail!("{what} corner {} is none of {}", t.get("corner").repr(), CORNERS.join(", ")),
            };
            Leave::Peel { lift, pull, flick, corner }
        }
        2 => Leave::Drop { g: or("g", 8.0)?, spin: or("spin", 60.0)?, life: or("life", 0.5)? },
        _ => Leave::Wipe { life: or("life", 0.3)? },
    })
}
