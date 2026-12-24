//! Colour spaces and conversions, and a colour as `mk.toml` writes it.

use crate::palette::{self, Palette};
use crate::pyjson::Repr;
use anyhow::{Result, anyhow, bail};
use toml::Value;

pub fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn linear_to_srgb(c: f64) -> f64 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// The luminance of a linear-light colour (Rec. 709).
pub fn luminance([r, g, b]: [f64; 3]) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Hue, saturation and value of a colour, all in 0..1, as Python's `colorsys` has them.
pub fn rgb_to_hsv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let (hi, lo) = (r.max(g).max(b), r.min(g).min(b));
    if lo == hi {
        return [0.0, 0.0, hi];
    }
    let span = hi - lo;
    let s = span / hi;
    let [rc, gc, bc] = [r, g, b].map(|c| (hi - c) / span);
    let h = if r == hi {
        bc - gc
    } else if g == hi {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    [(h / 6.0).rem_euclid(1.0), s, hi]
}

/// The colour of a hue, saturation and value, as Python's `colorsys` has it.
pub fn hsv_to_rgb([h, s, v]: [f64; 3]) -> [f64; 3] {
    if s == 0.0 {
        return [v; 3];
    }
    let i = (h * 6.0).trunc();
    let f = h * 6.0 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match (i as i64).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// A palette slot (`foam`), a `#hex`, a mix of two such (`iris:surface:0.3`, the second weighs t) or three floats in 0..1,
/// as display-space RGB.
pub fn resolve_colour(spec: &Value, palette: &Palette) -> Result<[f64; 3]> {
    let bad = |msg: &str| anyhow!("colour {}: {msg}", spec.repr());
    match spec {
        Value::Array(a) => {
            let mut out = [0.0; 3];
            if a.len() != 3 {
                return Err(bad("expected [r, g, b] in 0..1"));
            }
            for (o, v) in out.iter_mut().zip(a) {
                *o = match v {
                    Value::Float(x) => *x,
                    Value::Integer(n) => *n as f64,
                    Value::Boolean(b) => *b as i64 as f64,
                    _ => -1.0,
                };
                if !(0.0..=1.0).contains(o) {
                    return Err(bad("expected [r, g, b] in 0..1"));
                }
            }
            Ok(out)
        }
        Value::String(s) => resolve_name(s, palette),
        _ => Err(bad("expected a palette slot, '#hex', 'a:b:t' or [r, g, b]")),
    }
}

/// As [`resolve_colour`], of a colour written as a string.
pub fn resolve_name(spec: &str, palette: &Palette) -> Result<[f64; 3]> {
    let named = |e: anyhow::Error| anyhow!("colour {}: {e}", spec.repr());
    let weight = |_| anyhow!("colour {}: bad mix weight", spec.repr());
    let mut parts = spec.split(':');
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(a), None, ..) => palette::srgb(palette::resolve(a, palette).map_err(named)?).map_err(weight),
        (Some(a), Some(b), Some(t), None) => {
            let t = t.trim().parse::<f64>().ok().filter(|t| (0.0..=1.0).contains(t));
            let t = t.ok_or_else(|| anyhow!("colour {}: bad mix weight", spec.repr()))?;
            let (a, b) = (palette::resolve(a, palette).map_err(named)?, palette::resolve(b, palette).map_err(named)?);
            palette::srgb(&palette::mix(a, b, t).map_err(weight)?)
        }
        _ => bail!("colour {}: expected a slot, '#hex' or 'a:b:t'", spec.repr()),
    }
}
