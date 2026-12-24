//! An entry between two palettes: planned with each, its colours (and any number made of them) mixed frame by frame.

use std::borrow::Cow;

use anyhow::{Result, bail};
use mk_base::palette;
use mk_base::pyjson::Repr;
use serde_json::Value;

use super::Fx;

/// Entry `a` with the project's palette, `b` with the one it breathes to.
pub struct Pair<'a> {
    a: &'a Fx,
    b: &'a Fx,
}

impl<'a> Pair<'a> {
    /// None: nothing of it breathes.
    pub fn new(a: &'a Fx, b: &'a Fx) -> Result<Option<Pair<'a>>> {
        for (k, x) in &*a.map {
            let Some(y) = b.map.get(k) else { bail!("fx {}[{}]: only in one palette's", a.index, k.repr()) };
            mix(x, y, 0.5, &format!("fx {}[{}]", a.index, k.repr()))?;
        }
        Ok((a.map != b.map).then_some(Pair { a, b }))
    }

    /// The entry `m` of the way (0..1) from `a` to `b`.
    pub fn at(&self, m: f64) -> Result<Cow<'a, Fx>> {
        if m <= 0.0 || m >= 1.0 {
            return Ok(Cow::Borrowed(if m <= 0.0 { self.a } else { self.b }));
        }
        let mut wrong = None;
        let fx = self.a.with(|map| {
            for (k, v) in map.iter_mut().filter(|(k, v)| self.b.map[k.as_str()] != **v) {
                match mix(v, &self.b.map[k], m, k) {
                    Ok(x) => *v = x,
                    Err(e) => wrong = Some(e),
                }
            }
        })?;
        wrong.map_or(Ok(Cow::Owned(fx)), Err)
    }
}

/// `a` to `b`: numbers in a line, colours as the palettes mix, the rest the same in both.
fn mix(a: &Value, b: &Value, m: f64, what: &str) -> Result<Value> {
    if a == b {
        return Ok(a.clone());
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.len() == y.len() && x.keys().all(|k| y.contains_key(k)) => {
            x.iter().map(|(k, v)| Ok((k.clone(), mix(v, &y[k], m, &format!("{what}[{}]", k.repr()))?))).collect()
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            x.iter().zip(y).enumerate().map(|(i, (x, y))| mix(x, y, m, &format!("{what}[{i}]"))).collect()
        }
        (Value::Array(x), Value::Array(y)) => bail!("{what}: {} items with one palette, {} with the other", x.len(), y.len()),
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            let (x, y) = (x.as_f64().unwrap_or(0.0), y.as_f64().unwrap_or(0.0));
            Ok((x + (y - x) * m).into())
        }
        (Value::Number(x), Value::Number(y)) => bail!("{what}: {x} with one palette, {y} with the other: a whole number cannot be mixed"),
        (Value::String(x), Value::String(y)) if hex(x) && hex(y) => Ok(palette::mix(x, y, m)?.into()),
        _ => bail!("{what}: {} with one palette, {} with the other: only numbers and colours can breathe", a.repr(), b.repr()),
    }
}

fn hex(s: &str) -> bool {
    s.len() == 7 && s.starts_with('#') && s[1..].bytes().all(|b| b.is_ascii_hexdigit())
}
