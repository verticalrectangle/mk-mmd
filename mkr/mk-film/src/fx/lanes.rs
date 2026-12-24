//! The [audio] hits file: lanes of hits by name (`mk timeline hits` writes it), and the hits an effect picks from one.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use mk_base::pyjson::{self, Repr};
use serde_json::Value;

use super::chk::Map;

/// The hits file at `path`: {lane: [seconds or {t, db}, ...]}.
pub fn load(path: &Path) -> Result<Map> {
    match pyjson::read(path).with_context(|| format!("hits file {}", path.display()))? {
        Value::Object(m) => Ok(m),
        _ => bail!("hits file {}: not a table of lanes", path.display()),
    }
}

/// Which hits an entry picks: every `every`th of a lane's, those of at least `min_db`.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub lane: String,
    pub min_db: Option<f64>,
    pub every: i64,
}

/// The choice a table makes (`lane`, `min_db`, `every`), checked.
pub fn choice(spec: &Map, what: &str) -> Result<Choice> {
    let Some(lane) = spec.get("lane").and_then(Value::as_str).filter(|l| !l.is_empty()) else {
        bail!("{what}: `lane` names a lane of the [audio] hits file");
    };
    let min_db = spec.get("min_db").filter(|v| !v.is_null());
    let min_db = min_db.map(|v| v.as_f64().ok_or_else(|| anyhow!("{what}: min_db = {}: a number", v.repr()))).transpose()?;
    let every = spec.get("every").map_or(Ok(1), |v| {
        v.as_i64().filter(|&n| n >= 1).ok_or_else(|| anyhow!("{what}: every = {}: a whole number, at least 1", v.repr()))
    })?;
    Ok(Choice { lane: lane.to_owned(), min_db, every })
}

/// The clip seconds `choice` picks from `hits` in `t0..t1`, in order.
pub fn pick(hits: &Map, c: &Choice, t0: f64, t1: f64) -> Result<Vec<f64>> {
    let lane = c.lane.repr();
    let Some(list) = hits.get(&c.lane) else {
        let mut have: Vec<&str> = hits.keys().map(String::as_str).collect();
        have.sort_unstable();
        bail!("no lane {lane} in the hits file (have {})", have.join(", "));
    };
    let list = list.as_array().ok_or_else(|| anyhow!("lane {lane}: not a list of hits"))?;
    let mut out = Vec::new();
    for (i, h) in list.iter().enumerate() {
        let (t, db) = match h {
            Value::Object(d) => (d.get("t").and_then(Value::as_f64), d.get("db").and_then(Value::as_f64)),
            _ => (h.as_f64(), None),
        };
        let t = t.ok_or_else(|| anyhow!("lane {lane}: hit {i} is neither clip seconds nor {{t, db}}"))?;
        if (t0..t1).contains(&t) && c.min_db.is_none_or(|m| db.is_some_and(|db| db >= m)) {
            out.push(t);
        }
    }
    out.sort_by(f64::total_cmp);
    Ok(out.into_iter().step_by(c.every as usize).collect())
}

/// `times` in order, those within `gap` of the one kept before left out.
pub fn pace(times: &[f64], gap: f64) -> Vec<f64> {
    let mut ts = times.to_vec();
    ts.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(ts.len());
    for t in ts {
        if out.last().is_none_or(|&l| t - l >= gap - 1e-9) {
            out.push(t);
        }
    }
    out
}
