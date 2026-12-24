//! What the show props and most paper ones share (`props/showkit.py`): colours resolved from the `slots` a maker is
//! handed (the project's palette with the prop's own slots over it), and the checks of their options.
//!
//! A colour is a palette slot (`love`), `ink` or `paper` (the palette's darkest and lightest), a `#hex`, or a mix of
//! two such (`rose:text:0.4`, the second weighing 0.4). A colour role of a prop is its `slots` entry when it has one,
//! else the role's default. Grade A.

use anyhow::{Result, anyhow, bail};
use mk_base::colour::{luminance, resolve_colour, srgb_to_linear};
use mk_base::palette::{self, PALETTES, Palette};
use mk_base::pyjson::{Repr, g};
use mk_base::table::Table;
use toml::Value;

/// Whether `name` is a palette's slot.
pub fn is_slot(name: &str) -> bool {
    PALETTES[0].1.iter().any(|(k, _)| *k == name)
}

/// The palette slots among a prop's `slots`, over the default palette for one they lack, and (`extremes`) `ink` and
/// `paper`: its darkest and lightest colours, for what is dark or light by nature whatever the palette.
pub fn palette(slots: &Table, extremes: bool) -> Palette {
    let given = slots.tab().iter().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?))).filter(|(k, _)| is_slot(k));
    let mut p = palette::get(palette::DEFAULT, given).expect("the default palette");
    if extremes {
        let mut ends: Option<[(f64, String); 2]> = None;
        for (_, hex) in p.slots() {
            // a slot that is no colour is told by who reads it
            let Ok(c) = palette::linear(hex) else { continue };
            let y = luminance(c);
            let [dark, light] = ends.get_or_insert_with(|| [(y, hex.to_owned()), (y, hex.to_owned())]);
            if y < dark.0 {
                *dark = (y, hex.to_owned());
            }
            if y > light.0 {
                *light = (y, hex.to_owned());
            }
        }
        if let Some([(_, dark), (_, light)]) = ends {
            p.set("ink", &dark);
            p.set("paper", &light);
        }
    }
    p
}

/// Linear RGB (what a material's colour takes) of a colour from the prop's `slots`; an error names `what`.
pub fn rgb(spec: &Value, slots: &Table, what: &str) -> Result<[f64; 3]> {
    let extremes = spec.as_str().is_some_and(|s| s.split(':').any(|p| p == "ink" || p == "paper"));
    let c = resolve_colour(spec, &palette(slots, extremes)).map_err(|e| anyhow!("{what}: {e}"))?;
    Ok(c.map(srgb_to_linear))
}

/// [`rgb`], opaque.
pub fn rgba(spec: &Value, slots: &Table, what: &str) -> Result<[f64; 4]> {
    let [r, g, b] = rgb(spec, slots, what)?;
    Ok([r, g, b, 1.0])
}

/// The colour of a role: the prop's `slots` entry for it, else `default`; checked.
pub fn role(slots: &Table, name: &str, default: &str, prop: &str) -> Result<Value> {
    let spec = slots.get(name).cloned().unwrap_or_else(|| default.into());
    rgb(&spec, slots, &format!("{prop}: {name}"))?;
    Ok(spec)
}

/// The colours of a prop's roles, each a spec as it was given: the card's `slots`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Roles(pub Vec<(String, Value)>);

impl Roles {
    pub fn get(&self, role: &str) -> &Value {
        &self.0.iter().find(|r| r.0 == role).unwrap_or_else(|| panic!("no colour role {role:?}")).1
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }
    /// `{role: spec}`
    pub fn json(&self) -> serde_json::Value {
        let all: serde_json::Map<_, _> = self.0.iter().map(|(k, v)| (k.clone(), mk_base::pyjson::from_toml(v))).collect();
        all.into()
    }
}

/// Every role of `defaults` (role, colour) with the prop's own colours over them, checked before anything is made.
pub fn roles(slots: &Table, defaults: &[(&str, &str)], prop: &str) -> Result<Roles> {
    defaults.iter().map(|(k, d)| Ok(((*k).to_owned(), role(slots, k, d, prop)?))).collect::<Result<_>>().map(Roles)
}

/// The option `key` of a prop (or `default`), a finite number in `lo..=hi`.
pub fn number(slots: &Table, key: &str, default: f64, prop: &str, lo: f64, hi: f64) -> Result<f64> {
    read(slots, key, prop, lo, hi, false)?.map_or(Ok(default), Ok)
}

/// A whole number of the same kind.
pub fn whole(slots: &Table, key: &str, default: i64, prop: &str, lo: f64, hi: f64) -> Result<i64> {
    Ok(read(slots, key, prop, lo, hi, true)?.map_or(default, |v| v as i64))
}

fn read(slots: &Table, key: &str, prop: &str, lo: f64, hi: f64, whole: bool) -> Result<Option<f64>> {
    let Some(v) = slots.get(key) else { return Ok(None) };
    let x = match v {
        Value::Integer(i) => *i as f64,
        Value::Float(f) => *f,
        _ => f64::NAN,
    };
    if x.is_finite() && lo <= x && x <= hi && (!whole || x.fract() == 0.0) {
        return Ok(Some(x));
    }
    let range = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => format!(" {} .. {}", g(lo), g(hi)),
        (true, false) => format!(" >= {}", g(lo)),
        (false, true) => format!(" <= {}", g(hi)),
        _ => String::new(),
    };
    bail!("{prop}: {key} is {}{range} (got {})", if whole { "a whole number" } else { "a number" }, v.repr())
}
