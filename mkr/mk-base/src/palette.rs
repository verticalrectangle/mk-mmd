//! Palettes and their colour slots, shared by sets, props, lights and the grade.
//!
//! A project picks one with `[look] palette` and may override slots with `[look.slots]`. Builders colour by slot name, so
//! a scene is coloured anew by switching palettes.

use crate::colour::luminance;
use crate::pyjson::{self, Repr};
use anyhow::{Result, anyhow, bail};

pub const PALETTES: &[(&str, &[(&str, &str)])] = &[
    ("rose-pine-moon", &[
        ("base", "#232136"), ("surface", "#2a273f"), ("overlay", "#393552"), ("muted", "#6e6a86"), ("subtle", "#908caa"),
        ("text", "#e0def4"), ("love", "#eb6f92"), ("gold", "#f6c177"), ("rose", "#ea9a97"), ("pine", "#3e8fb0"),
        ("foam", "#9ccfd8"), ("iris", "#c4a7e7"), ("hl_low", "#2a283e"), ("hl_med", "#44415a"), ("hl_high", "#56526e"),
    ]),
    ("rose-pine", &[
        ("base", "#191724"), ("surface", "#1f1d2e"), ("overlay", "#26233a"), ("muted", "#6e6a86"), ("subtle", "#908caa"),
        ("text", "#e0def4"), ("love", "#eb6f92"), ("gold", "#f6c177"), ("rose", "#ebbcba"), ("pine", "#31748f"),
        ("foam", "#9ccfd8"), ("iris", "#c4a7e7"), ("hl_low", "#21202e"), ("hl_med", "#403d52"), ("hl_high", "#524f67"),
    ]),
    ("rose-pine-dawn", &[
        ("base", "#faf4ed"), ("surface", "#fffaf3"), ("overlay", "#f2e9e1"), ("muted", "#9893a5"), ("subtle", "#797593"),
        ("text", "#575279"), ("love", "#b4637a"), ("gold", "#ea9d34"), ("rose", "#d7827e"), ("pine", "#286983"),
        ("foam", "#56949f"), ("iris", "#907aa9"), ("hl_low", "#f4ede8"), ("hl_med", "#dfdad9"), ("hl_high", "#cecacd"),
    ]),
];

/// The palette of a project that names none.
pub const DEFAULT: &str = "rose-pine-moon";

/// A palette: slot names and their `#rrggbb`, in the palette's order.
#[derive(Clone, Debug, PartialEq)]
pub struct Palette {
    slots: Vec<(String, String)>,
}

impl Palette {
    pub fn get(&self, slot: &str) -> Option<&str> {
        self.slots.iter().find(|(k, _)| k == slot).map(|(_, v)| v.as_str())
    }

    pub fn set(&mut self, slot: &str, hex: &str) {
        match self.slots.iter_mut().find(|(k, _)| k == slot) {
            Some((_, v)) => *v = hex.to_owned(),
            None => self.slots.push((slot.to_owned(), hex.to_owned())),
        }
    }

    pub fn slots(&self) -> impl Iterator<Item = (&str, &str)> {
        self.slots.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    fn names(&self) -> String {
        pyjson::sorted(self.slots.iter().map(|(k, _)| k))
    }
}

/// The palette `name` with slots of its own over it.
pub fn get<'a>(name: &str, overrides: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Palette> {
    let Some((_, slots)) = PALETTES.iter().find(|(n, _)| *n == name) else {
        bail!("palette {} (have {})", name.repr(), pyjson::sorted(PALETTES.iter().map(|(n, _)| n)));
    };
    let mut p = Palette { slots: slots.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect() };
    for (k, v) in overrides {
        p.set(k, v);
    }
    Ok(p)
}

/// The palette of `mk.toml`: `[look] palette` with `[look.slots]` over it.
pub fn of(data: &toml::Table) -> Result<Palette> {
    let look = data.get("look").and_then(toml::Value::as_table);
    let name = look.and_then(|l| l.get("palette")).and_then(toml::Value::as_str).unwrap_or(DEFAULT);
    let slots = look.and_then(|l| l.get("slots")).and_then(toml::Value::as_table);
    get(name, slots.into_iter().flatten().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?))))
}

/// `#rrggbb` as display-space RGB, 0..1.
pub fn srgb(hex: &str) -> Result<[f64; 3]> {
    let h = hex.trim_start_matches('#').as_bytes();
    let mut out = [0.0; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let part = h.get(i * 2..(i * 2 + 2).min(h.len())).unwrap_or_default();
        let text = std::str::from_utf8(part).unwrap_or_default();
        *o = u8::from_str_radix(text, 16)
            .map_err(|_| anyhow!("invalid literal for int() with base 16: {}", text.repr()))? as f64
            / 255.0;
    }
    Ok(out)
}

/// `#rrggbb` as linear-light RGB (what a material's colour input takes).
pub fn linear(hex: &str) -> Result<[f64; 3]> {
    Ok(srgb(hex)?.map(crate::colour::srgb_to_linear))
}

/// Two hex colours mixed in display space, the second weighing `t`.
pub fn mix(a: &str, b: &str, t: f64) -> Result<String> {
    let (a, b) = (srgb(a)?, srgb(b)?);
    let c: [i64; 3] = std::array::from_fn(|i| ((a[i] * (1.0 - t) + b[i] * t) * 255.0).round_ties_even() as i64);
    Ok(format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]))
}

/// A slot name or a hex value as a hex value.
pub fn resolve<'a>(colour: &'a str, palette: &'a Palette) -> Result<&'a str> {
    if colour.starts_with('#') {
        return Ok(colour);
    }
    palette.get(colour).ok_or_else(|| {
        anyhow!("colour {} is neither a hex value nor a palette slot ({})", colour.repr(), palette.names())
    })
}

/// The palette's darkest colour by luminance: `base` in the dark palettes, `text` in a light one.
pub fn darkest(palette: &Palette) -> Result<&str> {
    let mut best: Option<(f64, &str)> = None;
    for (_, hex) in palette.slots() {
        let y = luminance(linear(hex)?);
        if best.is_none_or(|(b, _)| y < b) {
            best = Some((y, hex));
        }
    }
    best.map(|(_, h)| h).ok_or_else(|| anyhow!("a palette without colours"))
}
