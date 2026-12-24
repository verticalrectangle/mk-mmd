//! Calls, the numbers (docs/design.md: Text, Calls).
//!
//! A `[[text]]` with `calls = {...}` sets words of its own, written in mk.toml, one on each hit: the shouts fans yell at a
//! show, a hype word, an onomatopoeia (never the song's words: those are lyric type). The hits are `times` (clip seconds) or a
//! lane of the project's [audio] hits file (`lane`, at or above `min_db`, every `every`-th), inside `from` .. `to`, and the
//! words take them round-robin: hit k shows `words[k mod len]`. Each call becomes one ordinary text made by the lyric machinery
//! ([`wordtype`]): it lands on its hit's frame, arrives in a lyric style, stands where the layout puts it, takes its colour,
//! tilt, size, nudge and strip from lists cycled over the hits (colours by call, or by hit), and leaves when the next call
//! takes its slot (`recycle`), when its `hold` is over, or at `to`.
//!
//! A call has no note: it starts and ends on its hit, so nothing spreads, wobbles, breathes or is typed over it. Its object is
//! `<name>_c<hit>` (the hit's number among those picked, from 1). Calls are not lyrics: their text may be logged. Grade A.

use crate::lanes;
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::{Repr, g, sorted};
use mk_base::table::{Table as Tab, truthy};
use mk_base::text::wordtype::{self as lyrics, Block, DB_FLOOR, DB_RANGE, LYRICS_KEYS, RingSummary, Spec, Stage, Word};
use serde::Serialize;
use serde_json::Map;
use toml::{Table, Value};

#[rustfmt::skip]
const CALL_KEYS: [&str; 19] = [
    "words", "times", "lane", "min_db", "every", "from", "to", "hold", "style", "arrive", "colors", "color_by", "tilt", "sizes",
    "offsets", "scales", "backing", "recycle", "layout",
];
/// The lyric machinery's own keys, handed on as they are.
const LOOK: [&str; 10] =
    ["style", "arrive", "colors", "tilt", "sizes", "offsets", "scales", "backing", "recycle", "layout"];
/// What a `colors` list cycles with, and the lyric machinery's name for it.
const COLOR_BY: [(&str, &str); 2] = [("call", "line"), ("hit", "word")];

/// The hits file: a table of lanes.
type Hits = Map<String, serde_json::Value>;

/// A `calls` table, checked.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Options {
    pub words: Vec<String>,
    /// The lyric machinery's name for what a list of colours cycles with.
    pub color_by: &'static str,
    /// Clip seconds.
    pub t0: Option<f64>,
    pub t1: Option<f64>,
    /// Seconds.
    pub hold: Option<f64>,
}

fn number(v: &Value, what: &str) -> Result<f64> {
    let x = v.as_float().or_else(|| v.as_integer().map(|n| n as f64)).filter(|x| x.is_finite());
    x.ok_or_else(|| anyhow!("calls: {what} = {}: a number", v.repr()))
}

/// `calls` checked (the hits are [`hit_times`]'; the look keys are the lyric machinery's and are checked there).
pub fn options(calls: &Table) -> Result<Options> {
    let unknown: Vec<&str> = calls.keys().map(String::as_str).filter(|k| !CALL_KEYS.contains(k)).collect();
    if !unknown.is_empty() {
        let lyric: Vec<&str> = unknown.iter().copied().filter(|k| LYRICS_KEYS.contains(k)).collect();
        let lyric = if lyric.is_empty() {
            String::new()
        } else {
            format!("; {} belong to lyrics: calls are set as written and have no note", sorted(lyric))
        };
        bail!("calls keys {} are unknown (known: {}){lyric}", sorted(unknown), sorted(CALL_KEYS));
    }
    let word = |w: &Value| w.as_str().filter(|w| !w.trim().is_empty()).map(str::to_string);
    let words = match calls.get("words") {
        Some(Value::Array(a)) => a.iter().map(word).collect::<Option<Vec<_>>>(),
        Some(w) => word(w).map(|w| vec![w]),
        None => None,
    };
    let Some(words) = words.filter(|w| !w.is_empty()) else {
        bail!("calls: words is the list of calls (strings, taken round-robin by the hits)");
    };
    if calls.get("style").and_then(Value::as_str) == Some("type") {
        bail!("calls: style 'type' plays over a sung note, and a call has none");
    }
    let by = calls.get("color_by").map_or(Some("call"), Value::as_str);
    let Some((_, color_by)) = COLOR_BY.iter().find(|c| Some(c.0) == by) else {
        bail!("calls: color_by is 'call' or 'hit' (a list of colors cycles with the call, or with the hit)");
    };
    let at = |key: &str| calls.get(key).map(|v| number(v, key)).transpose();
    let (t0, t1) = (at("from")?, at("to")?);
    if let (Some(t0), Some(t1)) = (t0, t1)
        && !(t1 > t0)
    {
        bail!("calls: to = {} comes before from = {}", g(t1), g(t0));
    }
    let hold = at("hold")?;
    if hold.is_some_and(|h| !(h > 0.0)) {
        bail!("calls: hold = {}: more than 0", calls["hold"].repr());
    }
    Ok(Options { words, color_by, t0, t1, hold })
}

/// The clip seconds the calls land on, sorted: `times`, or the hits of the `lane` in `hits` (the [audio] hits file) at or
/// above `min_db`, every `every`-th; both from `from` up to (not including) `to`.
pub fn hit_times(calls: &Table, hits: Option<&Hits>) -> Result<Vec<f64>> {
    let o = options(calls)?;
    let lane = match (calls.get("times"), calls.get("lane")) {
        (Some(ts), None) => {
            if calls.contains_key("min_db") || calls.contains_key("every") {
                bail!("calls: min_db and every pick from a lane; give the times you want");
            }
            let one = |t: &Value| number(t, "times[]");
            let mut ts = match ts {
                Value::Array(a) if !a.is_empty() => a.iter().map(one).collect::<Result<Vec<_>>>()?,
                Value::Integer(_) | Value::Float(_) => vec![one(ts)?],
                _ => bail!("calls: times is a list of clip seconds"),
            };
            ts.retain(|t| o.t0.is_none_or(|t0| t0 <= *t) && o.t1.is_none_or(|t1| *t < t1));
            ts.sort_by(|a, b| np::order(*a, *b));
            return Ok(ts);
        }
        (None, Some(lane)) => lane,
        _ => bail!("calls: give `times` (clip seconds) or `lane` (one of the [audio] hits file), one of them"),
    };
    let Some(hits) = hits else {
        bail!(
            "calls: lane {} reads the [audio] hits file, and the project names none (`mk timeline hits` writes it)",
            lane.repr()
        );
    };
    lanes::choice(&Tab::new(calls, "calls"), "calls").and_then(|c| lanes::pick(hits, &c)).map_err(|e| {
        let msg = e.to_string();
        if msg.starts_with("calls") { e } else { anyhow!("calls: {msg}") }
    })
}

/// What was built.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    pub calls: usize,
    pub hits: usize,
    pub words: usize,
    pub style: &'static str,
    pub layout: &'static str,
    /// The hits whose call is never on screen.
    pub skipped: Vec<i64>,
    /// Clip frames.
    pub first_frame: Option<i64>,
    pub last_frame: Option<i64>,
    pub cut_frame: i64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rings: Vec<RingSummary>,
    /// A scene point the rings turn about, and where the panel has their centre.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ring_track: Option<(Value, [f64; 2])>,
}

/// A `[[text]]` entry with `calls = {...}` as one text per hit whose call is ever on screen, named `<name>_c<hit>`, with what
/// was built. A text's `lyric` numbers are here its call's place in `words` and its hit, both from 1: a call is not a sung
/// word. `stage` is the lyric machinery's (its panel and measure serve only the layouts that set calls side by side), `hits`
/// the [audio] hits file for `calls.lane`, `end` the clip second the calls are gone at when `to` does not say (the end of the
/// build).
pub fn expand(entry: &Table, stage: &Stage, hits: Option<&Hits>, end: Option<f64>) -> Result<(Vec<Spec>, Summary)> {
    let Some(name) = entry.get("name").filter(|n| truthy(n)) else { bail!("[[text]] with calls needs a name") };
    let label = name.as_str().map_or_else(|| name.repr(), str::to_string);
    made(entry, &label, stage, hits, end).map_err(|e| {
        let msg = e.to_string();
        // the lyric machinery speaks of lyrics: these are calls
        let msg = msg.strip_prefix("lyrics: ").map_or_else(|| msg.clone(), |m| format!("calls: {m}"));
        if msg.starts_with("text ") { anyhow!(msg) } else { anyhow!("text {}: {msg}", name.repr()) }
    })
}

fn made(
    entry: &Table,
    name: &str,
    stage: &Stage,
    hits: Option<&Hits>,
    end: Option<f64>,
) -> Result<(Vec<Spec>, Summary)> {
    if let Some(bad) = ["text", "value", "kinetic", "reveal", "lyric", "lyrics"].iter().find(|k| entry.contains_key(**k)) {
        bail!("a calls entry takes its words from `calls.words`: drop `{bad}`");
    }
    let Some(Value::Table(calls)) = entry.get("calls") else {
        bail!("calls is a table {{words, times | lane, style, ...}}");
    };
    let o = options(calls)?;
    let times = hit_times(calls, hits)?;
    if times.is_empty() {
        match calls.get("lane") {
            Some(lane) => bail!("calls: no hit to land on (lane {}: mind from, to and min_db)", lane.repr()),
            None => bail!("calls: no hit to land on between from and to"),
        }
    }
    let Some(to) = o.t1.or(end) else { bail!("calls: give `to`, where the calls are gone") };
    let call = |(k, t): (usize, &f64)| Word {
        line: (k % o.words.len()) as i64 + 1,
        index: k as i64 + 1,
        k,
        start: *t,
        end: *t,
        voiced_end: *t,
        db: DB_FLOOR + 0.5 * DB_RANGE,
        text: o.words[k % o.words.len()].clone(),
        tag: format!("c{}", k + 1),
    };
    let words = times.iter().enumerate().map(call).collect();
    let mut lyr: Table = LOOK.iter().filter_map(|k| Some((k.to_string(), calls.get(*k)?.clone()))).collect();
    lyr.insert("color_by".into(), o.color_by.into());
    lyr.insert("spread".into(), false.into());
    lyr.insert("to".into(), to.into());
    let base: Table = entry.iter().filter(|e| e.0 != "calls").map(|(k, v)| (k.clone(), v.clone())).collect();
    let part = Block { only: None, words: Some(words), hold: o.hold, tight: true };
    let (specs, s) = lyrics::block(&base, name, &lyr, &serde_json::Value::Null, stage, part)?;
    let summary = Summary {
        calls: specs.len(),
        hits: times.len(),
        words: o.words.len(),
        style: s.style,
        layout: s.layout,
        skipped: s.skipped.iter().map(|w| w[1]).collect(),
        first_frame: s.first_frame,
        last_frame: s.last_frame,
        cut_frame: s.cut_frame,
        rings: s.rings,
        ring_track: s.ring_track,
    };
    Ok((specs, summary))
}
