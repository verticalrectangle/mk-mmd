//! Reading the project's tables: numbers, words, tables inside tables, with the Python's truth and error texts.

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::pyjson::Repr;
use mk_ctx::Table;
use serde_json::Value;

/// Whether a value counts as given: Python's truth.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(t) => !t.is_empty(),
    }
}

/// The value of a key when it counts as given.
pub fn given<'a>(t: &'a Table, key: &str) -> Option<&'a Value> {
    t.get(key).filter(|v| truthy(v))
}

/// A number.
pub fn float(v: &Value) -> Result<f64> {
    match v {
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        v => v.as_f64().ok_or_else(|| anyhow!("{}: expected a number", v.repr())),
    }
}

/// The number `key`, `default` without one.
pub fn num(t: &Table, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| float(v).map_err(|e| anyhow!("{key} = {e}")))
}

/// A number an entry cannot do without.
pub fn need(t: &Table, key: &str) -> Result<f64> {
    float(t.get(key).ok_or_else(|| anyhow!("'{key}'"))?).map_err(|e| anyhow!("{key} = {e}"))
}

pub fn floats(v: &Value) -> Result<Vec<f64>> {
    v.as_array().ok_or_else(|| anyhow!("{}: expected a list of numbers", v.repr()))?.iter().map(float).collect()
}

pub fn point(v: &Value) -> Result<DVec3> {
    match floats(v)?[..] {
        [x, y, z] => Ok(DVec3::new(x, y, z)),
        _ => bail!("{}: expected [x, y, z]", v.repr()),
    }
}

/// The entries of a list of tables under `key`; a table alone is a list of one.
pub fn tables<'a>(t: &'a Table, key: &str) -> Vec<&'a Table> {
    match t.get(key) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_object).collect(),
        Some(Value::Object(t)) if !t.is_empty() => vec![t],
        _ => Vec::new(),
    }
}
