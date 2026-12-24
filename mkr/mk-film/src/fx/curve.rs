//! A level read off a list of one number a clip frame (a song analysed, kept in a project file), smoothed.

use anyhow::{Result, bail};
use mk_base::np::{self, Mode};
use mk_base::pyjson::Repr;
use serde::Deserialize;
use serde_json::{Value, json};

use super::chk::{self, In, num};

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Curve {
    pub values: Vec<f64>,
    /// Seconds.
    pub smooth: f64,
}

/// `{file, path, smooth}`, its `values` read by the project (`inline`), or `{values, smooth}`.
pub fn check(c: &Value, what: &str, smooth: f64, form: &str) -> Result<Value> {
    if c.is_null() {
        return Ok(Value::Null);
    }
    let Some(m) = c.as_object().filter(|m| chk::extra(m, &["file", "path", "smooth", "values"]).is_none()) else {
        bail!("{what} = {}: expected {form}", c.repr());
    };
    let vals = m.get("values").and_then(Value::as_array).filter(|a| !a.is_empty());
    let Some(vals) = vals.and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()) else {
        let of = |k: &str| m.get(k).unwrap_or(&Value::Null).repr();
        let src = if m.contains_key("file") { format!("{} in {}", of("path"), of("file")) } else { "values".into() };
        bail!("{what}: {src} is not a list of numbers (one a clip frame)");
    };
    let smooth = num(m.get("smooth").unwrap_or(&json!(smooth)), &format!("{what} smooth"), In(0.0, 10.0))?;
    Ok(json!({"values": vals, "smooth": smooth}))
}

/// `x` smoothed by a Gaussian of `sigma` entries, its ends held.
pub fn smoothed(x: Vec<f64>, sigma: f64) -> Vec<f64> {
    if sigma <= 0.25 {
        return x;
    }
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let sum = np::sum(&k);
    let k: Vec<f64> = k.into_iter().map(|v| v / sum).collect();
    let (r, last) = (r as usize, x[x.len() - 1]);
    let mut pad = vec![x[0]; r];
    pad.extend(&x);
    pad.extend(std::iter::repeat_n(last, r));
    np::convolve(&pad, &k, Mode::Valid)
}

impl Curve {
    /// The level of each clip frame.
    pub fn levels(&self, fps: f64) -> Vec<f64> {
        smoothed(self.values.clone(), self.smooth * fps)
    }
}

/// The level of clip frame `k`, the first and the last held past the ends.
pub fn at(levels: &[f64], k: i64) -> f64 {
    levels[k.clamp(0, levels.len() as i64 - 1) as usize]
}
