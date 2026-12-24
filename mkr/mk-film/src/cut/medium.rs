//! `[[medium]]`: the whole picture in another look for a window of the clip, whatever shot is in the cut. Grade A.

use super::look::{self, Look, STYLES, merged, per_output};
use super::spec::*;
use anyhow::{Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::Repr;
use mk_base::table;
use serde::{Deserialize, Serialize};
use toml::Value;

/// The keys of a look, a shot's or a window's (the reflection is a shot's alone).
pub const LOOK: [&str; 15] = [
    "style", "colors", "tones", "materials", "lines", "sketch", "cutout", "light", "hide", "keep", "accent", "tint", "knockout",
    "grow", "samples",
];

/// A window on frames `from .. to`, and its look in each output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Medium {
    pub index: usize,
    pub from: i64,
    pub to: i64,
    #[serde(with = "per_output")]
    pub styles: Named<Option<Look>>,
}

fn seconds(v: Option<&Value>) -> Option<f64> {
    v.and_then(|v| table::number(v, "").ok())
}

/// The windows of a project (`film` is its `[vector]`), by their start; none may overlap another.
pub fn normalize(
    data: &toml::Table,
    outputs: &[String],
    pal: &Palette,
    fps: f64,
    frame0: i64,
    last_frame: Option<i64>,
) -> Result<Vec<Medium>> {
    let film = data.get("vector");
    let mut out = Vec::new();
    for (i, e) in entries(data, "medium").into_iter().enumerate() {
        let what = format!("medium {i}");
        let Value::Table(t) = e else { bail!("{what}: expected a table {{from, to, style, ...}}") };
        let known: Vec<&str> = ["from", "to", "aspect"].into_iter().chain(LOOK).collect();
        table::Table::new(t, what.as_str()).only(&known)?;
        let at = |k: &str| seconds(t.get(k)).ok_or_else(|| anyhow!("{what}: {k} = {}: clip seconds", t.get(k).repr()));
        let (a, b) = (at("from")?, at("to")?);
        let (f0, f1) = (frame_of(a, fps, frame0), frame_of(b, fps, frame0));
        if f1 <= f0 {
            bail!("{what}: {} .. {} s is under a frame", t["from"].repr(), t["to"].repr());
        }
        if f0 < frame0 || last_frame.is_some_and(|l| f1 - 1 > l) {
            bail!("{what}: frames {f0}..{} reach outside the clip ({frame0}..{})", f1 - 1, last_frame.repr());
        }
        let style = t.get("style");
        if !style.and_then(Value::as_str).is_some_and(|s| STYLES.contains(&s)) {
            bail!("{what}: style = {}: a window is drawn in a look ({})", style.repr(), STYLES.join(", "));
        }
        let none = toml::Table::new();
        let aspects = match t.get("aspect") {
            None => &none,
            Some(Value::Table(a)) => a,
            Some(_) => bail!("{what}: `aspect` holds one table per output, [medium.aspect.<output>]"),
        };
        for (name, over) in aspects {
            if !outputs.contains(name) {
                bail!(
                    "{what}: aspect.{name} is for an output the project does not have (outputs: {})",
                    outputs.join(", ")
                );
            }
            let Value::Table(o) = over else { bail!("{what}: aspect.{name} is a table of the look keys it changes") };
            table::Table::new(o, format!("{what} aspect.{name}")).only(&LOOK)?;
        }
        let own: toml::Table =
            t.iter().filter(|(k, _)| LOOK.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        let styles = outputs
            .iter()
            .map(|name| {
                let spec = merged(&own, aspects.get(name).and_then(Value::as_table));
                let look = look::normalize(&spec, pal, film)
                    .map_err(|e| anyhow!("{what} ({name}): {}", e.to_string().replace("shot None: ", "")))?;
                Ok((name.clone(), look))
            })
            .collect::<Result<_>>()?;
        out.push(Medium { index: i, from: f0, to: f1, styles });
    }
    out.sort_by_key(|w| w.from);
    for w in out.windows(2) {
        if w[1].from < w[0].to {
            bail!(
                "medium {} and medium {} overlap in frames {}..{}: one look at a time",
                w[0].index,
                w[1].index,
                w[1].from,
                w[0].to.min(w[1].to) - 1
            );
        }
    }
    Ok(out)
}

/// The window on a frame.
pub fn at(windows: &[Medium], frame: i64) -> Option<&Medium> {
    windows.get(windows.partition_point(|w| w.from <= frame).wrapping_sub(1)).filter(|w| frame < w.to)
}

/// One line for each shot (or plate) whose own look keys a window replaces: they do not show on its frames.
pub fn replaced(data: &toml::Table, fps: f64, frame0: i64) -> Vec<String> {
    let shots: Vec<(&toml::Table, f64)> = entries(data, "shot")
        .into_iter()
        .filter_map(Value::as_table)
        .filter_map(|s| Some((s, seconds(s.get("from"))?)))
        .collect();
    let plate = |s: &toml::Table| s.get("plate").is_some_and(table::truthy);
    let mut starts: Vec<f64> = shots.iter().filter(|(s, _)| !plate(s)).map(|(_, a)| *a).collect();
    starts.sort_by(f64::total_cmp);
    let mut out = Vec::new();
    for (i, e) in entries(data, "medium").into_iter().enumerate() {
        let (Some(a), Some(b)) = (seconds(e.get("from")), seconds(e.get("to"))) else { continue };
        let (f0, f1) = (frame_of(a, fps, frame0), frame_of(b, fps, frame0));
        for (s, from) in &shots {
            let to = seconds(s.get("to")).or_else(|| starts.iter().copied().find(|t| t > from));
            let (a, b) = (frame_of(*from, fps, frame0), to.map_or(f1, |t| frame_of(t, fps, frame0)));
            let (lo, hi) = (a.max(f0), b.min(f1));
            if lo >= hi {
                continue;
            }
            let aspects = s.get("aspect").and_then(Value::as_table).into_iter().flat_map(|a| a.values());
            let mut keys: Vec<&str> = std::iter::once(*s)
                .chain(aspects.filter_map(Value::as_table))
                .flat_map(|t| t.keys())
                .map(String::as_str)
                .filter(|k| *k != "style" && LOOK.contains(k))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            if !keys.is_empty() {
                out.push(format!(
                    "{} {}: medium {i} draws its frames {lo}..{} in the window's look; its own {} do not show there",
                    if plate(s) { "plate" } else { "shot" },
                    super::name_of(s),
                    hi - 1,
                    keys.join(", ")
                ));
            }
        }
    }
    out
}

/// The names of looks for a report.
pub fn kinds(w: &Medium) -> impl Iterator<Item = (&str, Option<&'static str>)> {
    w.styles.iter().map(|(o, l)| (o.as_str(), l.as_ref().map(Look::kind)))
}
