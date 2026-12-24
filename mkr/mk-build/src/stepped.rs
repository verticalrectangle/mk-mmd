//! Stepped motion: `[[stepped]]` entries put cast members on twos for a window of clip seconds, the way hand-drawn
//! animation is shot: a new pose `fps` times a second (12: on twos at 24), each held until the next, while the cameras
//! keep every frame. The build's `stepped` stage keys the holds. Grade A.

use crate::nums::{float, unknown_keys};
use anyhow::{Result, anyhow, bail};
use mk_base::np::rint;
use mk_base::pyjson::{Repr, g};
use serde_json::Value;

pub const KEYS: [&str; 6] = ["from", "to", "cast", "fps", "on", "rides"];
/// Poses a second: on twos.
pub const FPS: f64 = 12.0;
/// Frames: a step closer than this before an `on` moment is dropped (the pose before it holds).
pub const MIN_GAP: i64 = 3;

/// One checked entry: the window holds from <= frame < to (scene frames), a new pose on each of `steps`.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    pub index: usize,
    pub cast: Vec<String>,
    pub from: i64,
    pub to: i64,
    pub fps: f64,
    pub steps: Vec<i64>,
    /// The goals of her hands that ride something outside her are held too.
    pub rides: bool,
}

/// The frames in f0..f1 a new pose is drawn on: f0 + round(k x clip_fps / fps) for k = 0, 1, ...
pub fn steps(f0: i64, f1: i64, clip_fps: f64, fps: f64) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::new();
    for k in 0.. {
        let at = f0 + rint(k as f64 * clip_fps / fps) as i64;
        if at >= f1 {
            break;
        }
        if out.last().is_none_or(|&last| at > last) {
            out.push(at);
        }
    }
    out
}

/// The frames in f0..f1 a new pose is drawn on when some moments must each be drawn ON their own frame (a stick on a
/// drum, a foot on a beat): the grid of [`steps`] from f0, begun again at each frame of `on`, a step closer than
/// [`MIN_GAP`] before one of them dropped, so the pose before it holds that much longer. Frames outside are left out.
pub fn phased(f0: i64, f1: i64, clip_fps: f64, fps: f64, on: &[f64]) -> Vec<i64> {
    let mut starts: Vec<i64> = on.iter().map(|&f| rint(f) as i64).filter(|&f| f > f0 && f < f1).collect();
    starts.push(f0);
    starts.sort_unstable();
    starts.dedup();
    let mut out = Vec::new();
    for (i, &s) in starts.iter().enumerate() {
        let next = starts.get(i + 1).copied();
        let mut seg = steps(s, next.unwrap_or(f1), clip_fps, fps);
        if let Some(next) = next
            && seg.len() > 1
            && next - seg[seg.len() - 1] < MIN_GAP
        {
            seg.pop();
        }
        out.extend(seg);
    }
    out
}

/// The frame whose pose `frame` shows (itself outside the window): the last step at or before it.
pub fn held(window: &Window, frame: i64) -> i64 {
    if !(window.from <= frame && frame < window.to) {
        return frame;
    }
    window.steps[window.steps.partition_point(|&s| s <= frame) - 1]
}

/// The entries checked, in time order. `cast` are the project's member names (an entry without one takes them all),
/// `fps` the clip's, `last_frame` the clip's last scene frame (None: not checked). A member is in one window at a time.
pub fn normalize(entries: &Value, cast: &[String], fps: f64, frame0: i64, last_frame: Option<i64>) -> Result<Vec<Window>> {
    let entries = match entries {
        Value::Object(_) => std::slice::from_ref(entries),
        Value::Array(a) => a,
        _ => bail!("[[stepped]]: expected an array of tables"),
    };
    let mut out: Vec<Window> = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        let at = format!("stepped {i}");
        let Some(e) = e.as_object() else { bail!("{at}: expected a table {{from, to, cast, fps}}") };
        let unknown = unknown_keys(e, &KEYS);
        if !unknown.is_empty() {
            bail!("{at}: unknown keys {} (known: {})", unknown.repr(), KEYS.join(", "));
        }
        let shown = |k: &str| e.get(k).map_or_else(|| "None".to_owned(), Repr::repr);
        let seconds = |k: &str| {
            e.get(k).and_then(Value::as_f64).ok_or_else(|| anyhow!("{at}: {k} = {}: clip seconds", shown(k)))
        };
        let (from, to) = (seconds("from")?, seconds("to")?);
        let frame = |t: f64| rint(frame0 as f64 + t * fps) as i64;
        let (f0, f1) = (frame(from), frame(to));
        if f1 <= f0 {
            bail!("{at}: {} .. {} s is under a frame", shown("from"), shown("to"));
        }
        if f0 < frame0 || last_frame.is_some_and(|last| f1 - 1 > last) {
            let last = last_frame.map_or("None".to_owned(), |f| f.to_string());
            bail!("{at}: frames {f0}..{} reach outside the clip ({frame0}..{last})", f1 - 1);
        }
        let rate = match e.get("fps") {
            None => FPS,
            Some(v) => v.as_f64().filter(|r| 0.0 < *r && *r <= fps).ok_or_else(|| {
                anyhow!("{at}: fps = {}: poses a second, above 0 and at most the clip's {}", v.repr(), g(fps))
            })?,
        };
        let names: Vec<String> = match e.get("cast") {
            None => cast.to_vec(),
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(|n| n.as_str().map(str::to_owned)).collect(),
            Some(_) => Vec::new(),
        };
        let given = e.get("cast").and_then(Value::as_array).map_or(names.len(), Vec::len);
        if names.is_empty() || given != names.len() {
            bail!("{at}: cast = {}: a member's name or a list of them", shown("cast"));
        }
        let mut missing: Vec<&String> = names.iter().filter(|n| !cast.contains(n)).collect();
        missing.sort();
        missing.dedup();
        if !missing.is_empty() {
            let missing: Vec<String> = missing.iter().map(|n| n.repr()).collect();
            let have = if cast.is_empty() { "none".to_owned() } else { cast.join(", ") };
            bail!("{at}: no cast member {} (cast: {have})", missing.join(", "));
        }
        let on: Vec<f64> = match e.get("on") {
            None => Vec::new(),
            Some(v) => v
                .as_array()
                .filter(|a| a.iter().all(Value::is_number))
                .ok_or_else(|| anyhow!("{at}: on = {}: a list of clip seconds, each drawn ON its frame", v.repr()))?
                .iter()
                .map(|t| float(t).map(|t| frame0 as f64 + t * fps))
                .collect::<Result<_>>()?,
        };
        let rides = match e.get("rides") {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(v) => bail!(
                "{at}: rides = {}: true (the goals of her hands that ride something outside her are held too) or false",
                v.repr()
            ),
        };
        let steps = phased(f0, f1, fps, rate, &on);
        out.push(Window { index: i, cast: names, from: f0, to: f1, fps: rate, steps, rides });
    }
    out.sort_by_key(|w| w.from);
    for a in &out {
        for b in &out {
            if a.index < b.index && a.from < b.to && b.from < a.to {
                let mut both: Vec<&str> = a.cast.iter().filter(|n| b.cast.contains(n)).map(String::as_str).collect();
                both.sort_unstable();
                both.dedup();
                if !both.is_empty() {
                    bail!("stepped {} and stepped {} overlap for {}: one rate at a time", a.index, b.index, both.join(", "));
                }
            }
        }
    }
    Ok(out)
}
