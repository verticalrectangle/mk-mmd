//! Stickers: pictures of the asset registry (or files), and the drawn shapes with their own colours.

use anyhow::{Result, bail};
use mk_base::pyjson::Repr;
use serde_json::{Map, Value, json};

use super::chk::{self, Table};

/// The drawn shapes: each with its accent and its colours, palette slots.
pub const SHAPES: &[(&str, &str, &[&str])] = &[
    ("clover", "gold", &["pine", "foam"]),
    ("flower", "gold", &["love", "rose", "iris"]),
    ("heart", "rose", &["love", "rose"]),
    ("star", "love", &["gold", "rose"]),
    ("butterfly", "gold", &["iris", "love", "foam", "gold"]),
    ("moon", "rose", &["gold", "rose"]),
    ("rabbit", "love", &["rose", "love", "iris"]),
    ("carrot", "pine", &["gold", "rose"]),
    ("dango", "foam", &["rose", "love", "iris"]),
    ("daisy", "gold", &["gold", "rose", "love"]),
    ("cassette", "gold", &["iris", "foam", "love", "gold"]),
    ("pedal", "gold", &["love", "pine", "iris", "gold"]),
    ("cherry", "pine", &["love", "rose"]),
    ("book", "gold", &["iris", "love", "pine"]),
    ("teacup", "gold", &["rose", "iris", "foam"]),
    ("potion", "gold", &["iris", "foam", "love"]),
    ("pick", "rose", &["gold", "love", "iris"]),
    ("note", "gold", &["iris", "pine", "love"]),
    ("sparkle", "rose", &["gold", "rose", "foam"]),
    ("cloud", "rose", &["foam", "iris"]),
    ("strawberry", "pine", &["love", "rose"]),
    ("lily", "gold", &["rose", "love", "iris"]),
    ("lilypad", "gold", &["pine", "foam"]),
    ("bud", "pine", &["rose", "love", "iris"]),
    ("reed", "pine", &["love", "gold"]),
    ("dragonfly", "pine", &["iris", "foam", "pine"]),
    ("drop", "pine", &["foam", "iris"]),
    ("croissant", "gold", &["gold", "rose"]),
    ("cup", "gold", &["rose", "iris", "foam"]),
    ("sugar", "gold", &["rose", "iris", "foam"]),
    ("orange", "pine", &["gold", "love", "rose"]),
    ("bean", "gold", &["love", "rose"]),
    ("plane", "gold", &["foam", "iris", "rose"]),
    ("bird", "gold", &["foam", "iris", "rose"]),
    ("bird_up", "gold", &["iris", "foam", "rose"]),
    ("cumulus", "gold", &["foam", "iris", "rose"]),
    ("sun", "rose", &["gold", "love", "rose"]),
    ("kite", "gold", &["love", "iris", "foam"]),
    ("balloon", "gold", &["love", "rose", "iris", "foam", "gold"]),
    ("shooting_star", "love", &["gold", "rose"]),
    ("feather", "gold", &["rose", "iris", "foam", "pine"]),
];

fn shape(name: &str) -> Option<&'static (&'static str, &'static str, &'static [&'static str])> {
    SHAPES.iter().find(|s| s.0 == name)
}

/// The names of the drawn shapes, as an error lists them.
pub fn listed() -> String {
    SHAPES.iter().map(|s| s.0).collect::<Vec<_>>().join(", ")
}

/// Drawn shapes, a list or one; None: a name that is none.
pub fn shapes(v: &Value) -> Option<Vec<String>> {
    chk::names(v).filter(|n| n.iter().all(|n| shape(n).is_some()))
}

/// Sprites by slug, file, glob or `{tag = ...}`, one or a list.
pub fn refs(v: &Value, what: &str, key: &str) -> Result<Vec<Value>> {
    let one = std::slice::from_ref(v);
    let items = if v.is_string() || v.is_object() { one } else { v.as_array().map_or(&[][..], Vec::as_slice) };
    if items.is_empty() {
        bail!("{what}: {key} = {}: expected slugs, files, globs or {{tag = ...}}, one or a list", v.repr());
    }
    items
        .iter()
        .map(|r| {
            if let Some(s) = r.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                return Ok(json!(s));
            }
            let tags = r.as_object().filter(|m| m.len() == 1).and_then(|m| m.get("tag")).and_then(chk::names);
            let Some(tags) = tags else {
                bail!("{what}: {} {}: a slug, a file, a glob or {{tag = \"...\"}} (or a list of tags)", &key[..key.len() - 1], r.repr());
            };
            Ok(json!({"tag": tags.iter().map(|t| t.trim()).collect::<Vec<_>>()}))
        })
        .collect()
}

/// The shapes' own colours, by name: `[accent, second colour, all]`.
pub fn own(names: &[String], t: &Table, what: &str) -> Result<Map<String, Value>> {
    let col = |c: &str| chk::colour(&json!(c), t.pal, what);
    let mut out = Map::new();
    for (n, accent, colors) in names.iter().filter_map(|n| shape(n)) {
        let all = colors.iter().map(|c| col(c)).collect::<Result<Vec<_>>>()?;
        out.insert((*n).to_owned(), json!([col(accent)?, all[1], all]));
    }
    Ok(out)
}

/// A checked sprite reference as the finder takes it.
pub fn named(v: &Value) -> crate::cut::portal::Sprite {
    match v.as_str() {
        Some(s) => crate::cut::portal::Sprite::Name(s.to_owned()),
        None => crate::cut::portal::Sprite::Tag { tag: super::chk::names(&v["tag"]).unwrap_or_default() },
    }
}
