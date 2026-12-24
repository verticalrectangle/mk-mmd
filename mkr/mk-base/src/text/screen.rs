//! Type of the picture (docs/design.md: Text, Screen type): the `[[text]]` entries as each output sees them, and where a
//! screen text's panel is. It is measured in frame heights from the picture's middle, x right, y up. A message is without
//! the entry's name. Grade A.

use crate::pyjson::{Repr, sorted};
use crate::table::{deep_merge, number, truthy};
use anyhow::{Result, anyhow, bail};
use toml::{Table, Value};

const MARGIN: f64 = 0.04;
/// The height of a band by default.
const BAND: f64 = 0.25;
const KEYS: [&str; 5] = ["anchor", "side", "margin", "height", "width"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Anchor {
    Top,
    Bottom,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    Left,
    Center,
    Right,
}

/// A checked `screen`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screen {
    /// None: the whole frame inside the margin.
    pub anchor: Option<Anchor>,
    pub side: Side,
    pub margin: f64,
    pub height: Option<f64>,
    pub width: f64,
}

/// Neither left out nor `false`.
fn given(v: Option<&Value>) -> bool {
    v.is_some_and(|v| v.as_bool() != Some(false))
}

/// The entries with `extends` resolved (chains too), the `abstract` ones left out.
pub fn resolve_entries(entries: &[&Table]) -> Result<Vec<Table>> {
    fn resolve<'a>(entries: &[&'a Table], e: &'a Table, chain: &mut Vec<String>) -> Result<Table> {
        let own = |skip: &[&str]| e.iter().filter(|(k, _)| !skip.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        let Some(base) = e.get("extends") else { return Ok(own(&["abstract"])) };
        let base = base.as_str().ok_or_else(|| anyhow!("text {}: extends {}: the name of a [[text]]", e.get("name").repr(), base.repr()))?;
        let Some(name) = e.get("name") else { bail!("a [[text]] that extends {} needs a name of its own", base.repr()) };
        let name = name.as_str().unwrap_or_default().to_owned();
        if base == name || chain.iter().any(|c| c == base) {
            let mut all = chain.clone();
            all.extend([name.clone(), base.into()]);
            bail!("text {}: extends loops ({})", name.repr(), all.join(" -> "));
        }
        let Some(of) = entries.iter().find(|e| e.get("name").and_then(Value::as_str) == Some(base)) else {
            bail!("text {}: extends {}, which no [[text]] is named", name.repr(), base.repr());
        };
        chain.push(name);
        let base = resolve(entries, of, chain)?;
        Ok(deep_merge(&base, Some(&own(&["extends", "abstract"]))))
    }
    let built = entries.iter().filter(|e| !e.get("abstract").is_some_and(truthy));
    built.map(|e| resolve(entries, e, &mut Vec::new())).collect()
}

/// The entry as each output sees it: one for all (`None`) without `aspect` and `screen`, else one an output with
/// `aspect.<output>` laid over it.
pub fn per_output(spec: &Table, outputs: &[String]) -> Result<Vec<(Option<String>, Table)>> {
    let aspect = match spec.get("aspect") {
        None => None,
        Some(Value::Table(t)) => Some(t),
        Some(_) => bail!("aspect is a table of per-output overrides: [text.aspect.<output>]"),
    };
    for (name, over) in aspect.into_iter().flatten() {
        if !outputs.contains(name) {
            bail!("aspect.{name}: the project has no output {} (outputs: {})", name.repr(), outputs.repr());
        }
        if !over.is_table() {
            bail!("aspect.{name} is a table of overrides");
        }
    }
    if aspect.is_none() && !given(spec.get("screen")) {
        negative(spec)?;
        return Ok(vec![(None, spec.clone())]);
    }
    let mut base = spec.clone();
    base.remove("aspect");
    let of = |name: &String| {
        let s = deep_merge(&base, aspect.and_then(|a| a.get(name)?.as_table()));
        negative(&s)?;
        Ok((Some(name.clone()), s))
    };
    outputs.iter().map(of).collect()
}

/// The checked `screen` of an entry; None when it is not type of the picture.
pub fn screen(spec: &Table) -> Result<Option<Screen>> {
    let none = Table::new();
    let s = match spec.get("screen") {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Boolean(true)) => &none,
        Some(Value::Table(t)) => t,
        Some(_) => bail!("screen is true or a table (anchor, side, margin, height, width)"),
    };
    let unknown: Vec<&str> = s.keys().map(String::as_str).filter(|k| !KEYS.contains(k)).collect();
    if !unknown.is_empty() {
        bail!("unknown screen keys {} (known: {})", sorted(unknown), sorted(KEYS));
    }
    let anchor = match s.get("anchor").map(Value::as_str) {
        None => None,
        Some(Some("top")) => Some(Anchor::Top),
        Some(Some("bottom")) => Some(Anchor::Bottom),
        Some(Some("center")) => Some(Anchor::Center),
        Some(_) => bail!("screen anchor is one of ['top', 'bottom', 'center']"),
    };
    let side = match s.get("side").map(Value::as_str) {
        None | Some(Some("center")) => Side::Center,
        Some(Some("left")) => Side::Left,
        Some(Some("right")) => Side::Right,
        Some(_) => bail!("screen side is one of ['left', 'center', 'right']"),
    };
    let or = |k: &str, default: f64| s.get(k).map_or(Ok(default), |v| number(v, format_args!("screen {k}")));
    let out = Screen {
        anchor,
        side,
        margin: or("margin", MARGIN)?,
        height: s.contains_key("height").then(|| or("height", 0.0)).transpose()?,
        width: or("width", 1.0)?,
    };
    if !(0.0..0.5).contains(&out.margin) || !(out.width > 0.0 && out.width <= 1.0) {
        bail!("screen margin is in [0, 0.5) and width in (0, 1]");
    }
    if out.height.is_some_and(|h| !(h > 0.0 && h <= 1.0)) {
        bail!("screen height is in (0, 1] frame heights");
    }
    Ok(Some(out))
}

/// Whether an entry is type whose letters invert the picture under them.
pub fn negative(spec: &Table) -> Result<bool> {
    match spec.get("negative") {
        None | Some(Value::Boolean(false)) => return Ok(false),
        Some(Value::Boolean(true)) => {}
        Some(v) => bail!(
            "negative is true or false, not {} (a [[text]] with `screen`: the picture under its glyphs is inverted)",
            v.repr()
        ),
    }
    if screen(spec)?.is_none() {
        bail!(
            "negative = true needs `screen` (screen = true | {{anchor, side, margin, height, width}}): it inverts the picture \
             under the type"
        );
    }
    if spec.get("knockout").is_some_and(truthy) {
        bail!(
            "negative and knockout both reverse type (negative inverts the picture under the glyphs, knockout reverses them \
             out of a silhouette shot's figure): use one of them"
        );
    }
    let lyrics = spec.get("lyrics").and_then(|l| l.get("backing"));
    for (key, v) in [("backing", spec.get("backing")), ("outline", spec.get("outline")), ("lyrics.backing", lyrics)] {
        if given(v) {
            bail!(
                "negative and {key} cannot go together: negative type is the glyphs' coverage alone, a strip or ring would be \
                 inverted as a plate with the word cut out of it"
            );
        }
    }
    Ok(true)
}

/// Where a screen text's panel is and its size, for an output of `size` pixels: the band `s` asks for, unless the entry
/// gives `at` or `box` itself.
pub fn panel(s: &Screen, size: [f64; 2], at: Option<[f64; 2]>, own: Option<[f64; 2]>) -> ([f64; 2], [f64; 2]) {
    let (wide, m) = (size[0] / size[1], s.margin);
    let (h, v) = match s.anchor {
        None => (s.height.unwrap_or(1.0 - 2.0 * m), 0.0),
        Some(a) => {
            let h = s.height.unwrap_or(BAND);
            (h, match a {
                Anchor::Top => 0.5 - m - 0.5 * h,
                Anchor::Bottom => -(0.5 - m - 0.5 * h),
                Anchor::Center => 0.0,
            })
        }
    };
    let w = (wide - 2.0 * m).max(1e-6) * s.width;
    let u = match s.side {
        Side::Center => 0.0,
        Side::Left => -(0.5 * wide - m - 0.5 * w),
        Side::Right => 0.5 * wide - m - 0.5 * w,
    };
    (at.unwrap_or([u, v]), own.unwrap_or([w, h]))
}
