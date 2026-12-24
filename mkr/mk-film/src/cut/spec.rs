//! What the cut's tables are written in: colours, pairs, shares of the frame, choices, and the words their errors are
//! said with. Grade A.

use anyhow::{Result, anyhow, bail};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{self, Repr};
use mk_base::table::{self, Table};
use mk_base::{colour, np};
use serde::{Serialize, Serializer};
use toml::Value;

/// A colour as the screen shows it, 0 .. 1.
pub type Rgb = [f64; 3];

/// The frame of clip second `t`, rounded as the build rounds.
pub fn frame_of(t: f64, fps: f64, frame0: i64) -> i64 {
    np::rint(frame0 as f64 + t * fps) as i64
}

/// `seconds` as whole frames.
pub(crate) fn frames(seconds: f64, fps: f64) -> i64 {
    np::rint(seconds * fps) as i64
}

/// Six decimals of a colour: what the scene and the bake keep of it.
pub(crate) fn six(c: Rgb) -> Rgb {
    c.map(|v| np::py_round(v, 6))
}

/// The names of a choice as an error lists them: `('left', 'right')`.
pub(crate) fn one_of(names: &[&str]) -> String {
    let list: Vec<String> = names.iter().map(|n| n.repr()).collect();
    if list.len() == 1 { format!("({},)", list[0]) } else { format!("({})", list.join(", ")) }
}

/// The tables under `key`: a list of them, one alone, or none.
pub(crate) fn entries<'a>(data: &'a toml::Table, key: &str) -> Vec<&'a Value> {
    match data.get(key) {
        None => Vec::new(),
        Some(Value::Array(a)) => a.iter().collect(),
        Some(v) if table::truthy(v) => vec![v],
        Some(_) => Vec::new(),
    }
}

pub(crate) fn rgb(v: &Value, pal: &Palette, what: impl std::fmt::Display) -> Result<Rgb> {
    colour::resolve_colour(v, pal).map(six).map_err(|e| anyhow!("{what}: {e}"))
}

/// The colour under `key`, a palette slot or a hex when it is not given.
pub(crate) fn rgb_or(t: &Table, key: &str, default: &str, pal: &Palette, what: impl std::fmt::Display) -> Result<Rgb> {
    match t.get(key) {
        Some(v) => rgb(v, pal, what),
        None => named(default, pal, what),
    }
}

pub(crate) fn named(slot: &str, pal: &Palette, what: impl std::fmt::Display) -> Result<Rgb> {
    colour::resolve_name(slot, pal).map(six).map_err(|e| anyhow!("{what}: {e}"))
}

/// The palette's lightest colour (paper), as a hex.
pub fn lightest(pal: &Palette) -> Result<&str> {
    let mut best: Option<(&str, f64)> = None;
    for (_, hex) in pal.slots() {
        let y = colour::luminance(palette::linear(hex)?);
        if best.is_none_or(|(_, b)| y > b) {
            best = Some((hex, y));
        }
    }
    best.map(|(hex, _)| hex).ok_or_else(|| anyhow!("the palette has no colours"))
}

pub(crate) fn pair(v: &Value, what: impl std::fmt::Display) -> Result<[f64; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => match (table::number(a, ""), table::number(b, "")) {
            (Ok(a), Ok(b)) => Ok([a, b]),
            _ => bail!("{what} = {}: expected [a, b]", v.repr()),
        },
        _ => bail!("{what} = {}: expected [a, b]", v.repr()),
    }
}

/// `[x, y]`: a point of the frame as shares from its top left, each in 0 .. 1.
pub(crate) fn fractions(v: &Value, what: impl std::fmt::Display) -> Result<[f64; 2]> {
    let p = pair(v, &what)?;
    if p.iter().all(|x| (0.0..=1.0).contains(x)) {
        Ok(p)
    } else {
        bail!("{what} = {}: expected frame fractions in 0..1", v.repr())
    }
}

/// The number under `key` between `lo` and `hi`: `WHAT: KEY = 7.0: expected 0.0 .. 1.0`.
pub(crate) fn ranged(t: &Table, key: &str, name: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
    let x = match t.get(key) {
        None => default,
        Some(v) => table::number(v, "").map_err(|_| anyhow!("{}: {name} = {}: expected a number", t.what(), v.repr()))?,
    };
    if x >= lo && x <= hi {
        Ok(x)
    } else {
        Err(t.fail(format_args!("{name} = {}: expected {} .. {}", pyjson::float(x), pyjson::float(lo), pyjson::float(hi))))
    }
}

/// A word of a list, said with the Python's `KEY = 'x', expected one of (...)`.
pub(crate) fn word<'c>(t: &Table, key: &str, default: &'c str, choices: &[&'c str], why: &str) -> Result<&'c str> {
    let Some(v) = t.get(key) else { return Ok(default) };
    match v.as_str().and_then(|s| choices.iter().find(|c| **c == s)) {
        Some(c) => Ok(c),
        None => Err(t.fail(format_args!("{key} = {}, expected one of {}{why}", v.repr(), one_of(choices)))),
    }
}

/// A coloured line: `{color, width}`, the width in px at 1080 on the short side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Ring {
    pub color: Rgb,
    pub width: f64,
}

pub(crate) fn ring(v: &Value, pal: &Palette, what: &str, width: f64) -> Result<Ring> {
    let Value::Table(tab) = v else { bail!("{what} = {}: expected {{color, width}}", v.repr()) };
    let t = Table::new(tab, what);
    t.only_sorted(&["color", "width"])?;
    let width = t.f64("width", width)?;
    if width <= 0.0 {
        bail!("{what}.width must be positive");
    }
    Ok(Ring { color: rgb_or(&t, "color", "text", pal, format_args!("{what}.color"))?, width })
}

pub(crate) fn ring_opt(t: &Table, key: &str, pal: &Palette, width: f64) -> Result<Option<Ring>> {
    t.get(key).map(|v| ring(v, pal, &format!("{}: {key}", t.what()), width)).transpose()
}

/// A table kept in the order it was written, by name.
pub type Named<T> = Vec<(String, T)>;

pub(crate) fn as_map<T: Serialize, S: Serializer>(v: &Named<T>, s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(v.iter().map(|(k, v)| (k, v)))
}

pub(crate) fn find<'a, T>(v: &'a Named<T>, name: &str) -> Option<&'a T> {
    v.iter().find(|(n, _)| n == name).map(|(_, t)| t)
}

pub(crate) fn ease_word<S: Serializer>(e: &mk_base::tween::Ease, s: S) -> Result<S::Ok, S::Error> {
    use mk_base::tween::Ease;
    s.serialize_str(match e {
        Ease::In => "in",
        Ease::Out => "out",
        Ease::InOut => "inout",
    })
}

pub(crate) fn ease(v: Option<&Value>, default: &str, bad: impl FnOnce(String) -> anyhow::Error) -> Result<mk_base::tween::Ease> {
    let Some(v) = v else { return mk_base::tween::Ease::parse(default) };
    v.as_str().and_then(|s| mk_base::tween::Ease::parse(s).ok()).ok_or_else(|| bad(v.repr()))
}

pub(crate) fn needs_colours<const N: usize>(slots: [&str; N], pal: &Palette, what: &str) -> Result<[Rgb; N]> {
    let mut out = [[0.0; 3]; N];
    for (o, s) in out.iter_mut().zip(slots) {
        *o = named(s, pal, what)?;
    }
    Ok(out)
}
