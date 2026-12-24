//! What a `[perform.<cast>]` table says of its beats, rocks and mouth, before any curve is made.


use crate::nums::{Table, float, float_or, smooth};
use anyhow::{Result, bail};
use glam::DVec3;
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, float as shown};
use serde_json::Value;

/// s: a rock comes in and goes out over this long.
pub const ROCK_EASE: f64 = 0.4;

/// A table's `from`..`to` in clip seconds (open where missing), eased in and out over `ease` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub from: f64,
    pub to: f64,
    pub ease: f64,
}

impl Window {
    pub fn read(t: &Table, ease: f64) -> Result<Window> {
        Ok(Window { from: float_or(t, "from", -1e9)?, to: float_or(t, "to", 1e9)?, ease })
    }

    /// 1 inside, 0 outside.
    pub fn at(&self, t: f64) -> f64 {
        smooth((t - self.from) / self.ease + 1.0) * smooth((self.to - t) / self.ease + 1.0)
    }
}

/// The table or list of tables `key` of member `name`'s `[perform]`, each with what an error calls it; `what` says what was
/// expected of one that is no table.
fn each<'a>(spec: &'a Table, key: &str, name: &str, what: &str) -> Result<Vec<(&'a Table, String)>> {
    let one = |v: &'a Value, at: String| match v {
        Value::Object(t) => Ok((t, at)),
        v => bail!("{at} = {}: expected {what}", v.repr()),
    };
    match spec.get(key) {
        Some(Value::Array(a)) => a.iter().enumerate().map(|(i, v)| one(v, format!("perform.{name}.{key}[{i}]"))).collect(),
        Some(v) if crate::nums::truthy(v) => Ok(vec![one(v, format!("perform.{name}.{key}"))?]),
        _ => Ok(Vec::new()),
    }
}

/// A `bob` or `bounce`: one table or a list of them, each over its own `from`..`to` (summed).
pub fn beat_tables<'a>(spec: &'a Table, key: &str, name: &str) -> Result<Vec<(&'a Table, String)>> {
    each(spec, key, name, "a table")
}

/// A `rock` or `head_rock`: one table or a list of them (sways summed), each with its window eased over its `ease`.
pub fn rocks<'a>(spec: &'a Table, key: &str, name: &str) -> Result<Vec<(&'a Table, Window)>> {
    each(spec, key, name, "a table {deg, period, phase, ...}")?
        .into_iter()
        .map(|(t, at)| {
            let ease = float_or(t, "ease", ROCK_EASE)?;
            if ease <= 0.0 {
                bail!("{at}: ease = {}: the seconds it takes to come in and go out, more than 0", shown(ease));
            }
            Ok((t, Window::read(t, ease)?))
        })
        .collect()
}

/// The weight of each beat: the downbeats' is `accent`, the others' 1.
pub fn beat_weights(beats: &[f64], downbeats: &[f64], accent: f64) -> Vec<f64> {
    let mut downs: Vec<f64> = downbeats.iter().map(|b| py_round(*b, 3)).collect();
    downs.sort_by(f64::total_cmp);
    let down = |b: f64| downs.binary_search_by(|d| d.total_cmp(&py_round(b, 3))).is_ok();
    beats.iter().map(|&b| if down(b) { accent } else { 1.0 }).collect()
}

/// `mouth = [[t0, t1], ...]`: the clip seconds where a move has the mouth (a yawn, a chomp, a brush), where the lip sync gives
/// way to the expressions on its vowels.
pub fn mouth_windows(spans: Option<&Value>, name: &str) -> Result<Vec<(f64, f64)>> {
    let Some(v) = spans.filter(|v| crate::nums::truthy(v)) else { return Ok(Vec::new()) };
    let pairs = v.as_array().map(|a| a.iter().map(|s| s.as_array().filter(|s| s.len() == 2)).collect::<Option<Vec<_>>>());
    let Some(Some(pairs)) = pairs else { bail!("perform.{name}.mouth: [[t0, t1], ...] (clip seconds)") };
    pairs.into_iter().map(|p| Ok((float(&p[0])?, float(&p[1])?))).collect()
}

/// A look point 1 m from the `eyes` (armature space) turned to a spin's: level, `yaw` radians from the armature's forward toward
/// its left, taking over from the gaze by `own` 0..1.
pub fn spun(point: DVec3, eyes: DVec3, yaw: f64, own: f64) -> DVec3 {
    let d = point - eyes;
    let d = d / d.length().max(1e-9);
    let d = d * (1.0 - own) + DVec3::new(yaw.sin(), -yaw.cos(), 0.0) * own;
    eyes + d / d.length().max(1e-9)
}
