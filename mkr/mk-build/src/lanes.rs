//! Hit lanes (docs/design.md: Timeline, hit lanes): the moments of a project's `[audio] hits` file (`mk timeline hits`
//! writes it) picked for something that fires on them: a `[[key]]` on a prop's `start`, a zoom punch, a shock ring. A
//! lane is a list of hits, each a clip second or a table `{t, db, ...}` (`db`: the hit's level against the lane's
//! loudest, 0 the loudest); [`pick`] keeps the hits of one lane inside a span, at or above a level, every n-th one.
//! Grade A.

use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::table::Table;
use serde_json::{Map, Value};
use std::path::Path;

/// What a table that fires on a lane may say.
pub const KEYS: [&str; 5] = ["lane", "min_db", "every", "from", "to"];

/// The starting value of [`steps`] is keyed this long before the first hit (s).
const STEP_LEAD: f64 = 1e-3;

/// Which hits of a lane something fires on.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Choice {
    pub lane: String,
    pub min_db: Option<f64>,
    pub every: i64,
    pub t0: Option<f64>,
    pub t1: Option<f64>,
}

/// The hits file at `path`: a table of lanes.
pub fn load(path: &Path) -> Result<Map<String, Value>> {
    let text = mk_base::reads::read(path).map_err(|e| anyhow!("hits file {}: {e}", path.display()))?;
    match serde_json::from_slice(&text).map_err(|e| anyhow!("hits file {}: {e}", path.display()))? {
        Value::Object(doc) => Ok(doc),
        _ => bail!("hits file {}: not a table of lanes", path.display()),
    }
}

fn hit(h: &Value, lane: &str, i: usize) -> Result<(f64, Option<f64>)> {
    if let Some(t) = h.as_f64() {
        return Ok((t, None));
    }
    match h.get("t").and_then(Value::as_f64) {
        Some(t) => Ok((t, h.get("db").and_then(Value::as_f64))),
        None => bail!("lane {}: hit {i} is neither clip seconds nor {{t, db}}", lane.repr()),
    }
}

/// Clip seconds of the hits a choice takes, sorted: those from `t0` up to (not including) `t1`, at or above `min_db` (a
/// hit without a level is kept only when no level is asked for), then every `every`-th one, starting with the first.
pub fn pick(hits: &Map<String, Value>, c: &Choice) -> Result<Vec<f64>> {
    let lane = c.lane.as_str();
    let Some(row) = hits.get(lane) else {
        let mut have: Vec<&str> = hits.keys().map(String::as_str).collect();
        have.sort_unstable();
        bail!("no lane {} in the hits file (have {})", lane.repr(), have.join(", "));
    };
    let Some(row) = row.as_array() else { bail!("lane {}: not a list of hits", lane.repr()) };
    if c.every < 1 {
        bail!("every = {}: a whole number, at least 1", c.every);
    }
    let (lo, hi) = (c.t0.unwrap_or(f64::NEG_INFINITY), c.t1.unwrap_or(f64::INFINITY));
    let mut out = Vec::new();
    for (i, h) in row.iter().enumerate() {
        let (t, db) = hit(h, lane, i)?;
        if lo <= t && t < hi && c.min_db.is_none_or(|m| db.is_some_and(|db| db >= m)) {
            out.push(t);
        }
    }
    out.sort_by(|a, b| np::order(*a, *b));
    Ok(out.into_iter().step_by(c.every as usize).collect())
}

/// `times` in order, less every one sooner than `gap` seconds after the last one kept: what fires on them flash-safely
/// fires 1 / gap times a second at most.
pub fn pace(times: &[f64], gap: f64) -> Vec<f64> {
    let mut ts = times.to_vec();
    ts.sort_by(|a, b| np::order(*a, *b));
    let mut last = f64::NEG_INFINITY;
    ts.retain(|&t| {
        let keep = last == f64::NEG_INFINITY || t - last >= gap - 1e-9;
        if keep {
            last = t;
        }
        keep
    });
    ts
}

/// The lane choice of a table that fires on hits ([`KEYS`]), checked.
pub fn choice(spec: &Table, what: &str) -> Result<Choice> {
    let lane = match spec.get("lane").and_then(toml::Value::as_str) {
        Some(l) if !l.is_empty() => l.to_string(),
        _ => bail!("{what}: `lane` names a lane of the [audio] hits file"),
    };
    let number = |key: &str| match spec.get(key) {
        None => Ok(None),
        Some(toml::Value::Float(x)) => Ok(Some(*x)),
        Some(toml::Value::Integer(n)) => Ok(Some(*n as f64)),
        Some(v) => Err(anyhow!("{what}: {key} = {}: a number", v.repr())),
    };
    let (min_db, t0, t1) = (number("min_db")?, number("from")?, number("to")?);
    let every = match spec.get("every") {
        None => 1,
        Some(toml::Value::Integer(n)) if *n >= 1 => *n,
        Some(v) => bail!("{what}: every = {}: a whole number, at least 1", v.repr()),
    };
    Ok(Choice { lane, min_db, every, t0, t1 })
}

/// The keys `[t, v]` of a property that counts hits: `start` before the first hit of `times` (clip seconds) and
/// `start + k * step` once the k-th has landed (k = 1, 2 ...), a track laid a tie per hit. Without `pulse` each hit is a
/// jump (key them CONSTANT); `pulse` = `[[dt, share], ...]` shapes every step instead: `share` (0 .. 1) of the step `dt`
/// seconds after its hit (keys LINEAR or BEZIER), the rest of a step cut short by the next hit, from which the next step
/// goes on.
pub fn steps(times: &[f64], start: f64, step: f64, pulse: Option<&[[f64; 2]]>) -> Vec<[f64; 2]> {
    let mut ts = times.to_vec();
    ts.sort_by(|a, b| np::order(*a, *b));
    let Some(&first) = ts.first() else { return Vec::new() };
    let mut out = vec![[first - STEP_LEAD, start]];
    for (k, &t) in ts.iter().enumerate() {
        let base = start + k as f64 * step;
        match pulse {
            None => out.push([t, base + step]),
            Some(pulse) => {
                let next = ts.get(k + 1);
                let live = pulse.iter().filter(|p| next.is_none_or(|n| t + p[0] < n - 1e-6));
                out.extend(live.map(|p| [t + p[0], base + p[1] * step]));
            }
        }
    }
    out
}
