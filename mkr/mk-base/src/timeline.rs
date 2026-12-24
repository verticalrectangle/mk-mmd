//! Timeline files: beats, downbeats and ticks of a clip, in clip seconds. Older timelines keep them under `tempo`; both
//! layouts are read.

use serde_json::Value;

fn list(tl: &Value, key: &str) -> Vec<f64> {
    let full = |v: &Value| v.get(key).and_then(Value::as_array).filter(|a| !a.is_empty()).cloned();
    let a = full(tl).or_else(|| full(tl.get("tempo")?)).unwrap_or_default();
    a.iter().filter_map(Value::as_f64).collect()
}

/// The beats and the downbeats.
pub fn beats(tl: &Value) -> (Vec<f64>, Vec<f64>) {
    (list(tl, "beats"), list(tl, "downbeats"))
}

/// The tempo ticks, sorted: the timeline's own when it has them, else its beats.
pub fn ticks(tl: &Value) -> Vec<f64> {
    let mut t = list(tl, "ticks");
    if t.is_empty() {
        t = list(tl, "beats");
    }
    t.sort_by(f64::total_cmp);
    t
}

pub fn bpm(tl: &Value) -> Option<f64> {
    let of = |v: &Value| v.get("bpm").and_then(Value::as_f64).filter(|b| *b != 0.0);
    of(tl).or_else(|| of(tl.get("tempo")?))
}
