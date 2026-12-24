//! `[[look.span]]` (docs/design.md: Lights and the look): a part of the clip seen through another look, the project's
//! `[look]` with an exposure, a contrast look or a gamma of its own (two scenes of one clip: a room at night with a darker
//! exposure and a harder contrast, then a figure on a sweep in day light).
//!
//! ```toml
//! [[look.span]]
//! from = 0.0                          # clip seconds (required, from < to)
//! to = 7.656
//! exposure = -0.5                     # any of exposure, contrast, gamma (one at least); what a span leaves out is
//! contrast = "Medium High Contrast"   # [look]'s
//! ```
//!
//! A span holds the frames a `[[shot]]` with the same `from` and `to` holds: from the frame of `from` up to the one before
//! the frame of `to`, each the build's rounding of its clip second. No `view`: a project has one view transform. Grade A.

use crate::maths::frame_of;
use anyhow::{Result, bail};
use mk_base::pyjson::Repr;
use mk_base::table::Table;
use toml::Value;

pub const LOOK: [&str; 3] = ["exposure", "contrast", "gamma"];
pub const KEYS: [&str; 5] = ["from", "to", "exposure", "contrast", "gamma"];

/// One span, holding `from <= frame < to`; `index` is its place in the file.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Span {
    pub index: usize,
    pub from: i64,
    pub to: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
}

fn number(v: Option<&Value>) -> Option<f64> {
    v.and_then(|v| v.as_float().or(v.as_integer().map(|n| n as f64)))
}

/// The `[[look.span]]` entries in time order. `last_frame` is the clip's last frame. An error names the span and what is
/// wrong with it.
pub fn normalize(spans: Option<&Value>, fps: f64, frame0: i64, last_frame: i64) -> Result<Vec<Span>> {
    let spans = match spans {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a.as_slice(),
        Some(t @ Value::Table(_)) => std::slice::from_ref(t),
        Some(_) => bail!("[[look.span]]: expected an array of tables"),
    };
    let mut out = Vec::with_capacity(spans.len());
    for (i, e) in spans.iter().enumerate() {
        let Value::Table(e) = e else {
            bail!("look span {i}: expected a table {{from, to, exposure, contrast, gamma}}");
        };
        let t = Table::new(e, format!("look span {i}"));
        if t.has("view") {
            return Err(t.fail(format_args!(
                "view: a project has one view transform ([look] view); a span sets {}",
                LOOK.join(", ")
            )));
        }
        t.only(&KEYS)?;
        let second = |k: &str| match number(t.get(k)) {
            Some(x) => Ok(x),
            None => Err(t.fail(format_args!("{k} = {}: clip seconds", t.get(k).repr()))),
        };
        let (from, to) = (second("from")?, second("to")?);
        let t = t.named(format!("look span {i} ({} .. {} s)", e["from"].repr(), e["to"].repr()));
        if from >= to || from.is_nan() || to.is_nan() {
            return Err(t.fail("from is not before to"));
        }
        if !LOOK.iter().any(|k| t.has(k)) {
            return Err(t.fail(format_args!("sets none of {}: a span is another look", LOOK.join(", "))));
        }
        let level = |k: &str| match (t.get(k), number(t.get(k))) {
            (Some(v), None) => Err(t.fail(format_args!("{k} = {}: a number", v.repr()))),
            (_, x) => Ok(x),
        };
        let (exposure, gamma) = (level("exposure")?, level("gamma")?);
        let contrast = match t.get("contrast") {
            None => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(v) => return Err(t.fail(format_args!("contrast = {}: the name of a Blender look", v.repr()))),
        };
        let (from, to) = (frame_of(from, fps, frame0 as f64), frame_of(to, fps, frame0 as f64));
        if to <= from {
            return Err(t.fail(format_args!("under a frame (frame {from} both ends)")));
        }
        if from < frame0 || to - 1 > last_frame {
            return Err(t.fail(format_args!(
                "frames {from}..{} reach outside the clip ({frame0}..{last_frame})",
                to - 1
            )));
        }
        out.push(Span { index: i, from, to, exposure, contrast, gamma });
    }
    out.sort_by_key(|s| s.from);
    for w in out.windows(2) {
        if w[1].from < w[0].to {
            bail!(
                "look span {} and look span {} overlap in frames {}..{}: one look a frame",
                w[0].index,
                w[1].index,
                w[1].from,
                w[0].to.min(w[1].to) - 1
            );
        }
    }
    Ok(out)
}
