//! Lyric type (docs/design.md: Text, Lyrics): the words a voice sings, one text each.
//!
//! A `[[text]]` with `lyrics = {...}` becomes one ordinary text per sung word. This module turns a timeline's words into
//! those texts: which words, when each lands, how it arrives, spreads while its note is held, leaves, and where it stands.
//! What moves is a [`Kinetic`] a word: keys in clip seconds, one a frame, the straight ones left out.
//!
//! A word LANDS on clip frame `floor(onset * fps + 0.4)`, never before the first frame of its shot (`from`), and is at its
//! place there: a travel (`drop`, `slide`, `slam`) plays before it. While its note is held the letters spread (an ease-out
//! cubic, then a 0.13 s relaxation) and a louder voice makes the weight bolder. A line that ends before the cut may drip
//! away or rewind on a tempo tick; any other holds to the cut, hidden from the first frame of the next shot.
//!
//! A word's text is in [`Word::text`] and [`Spec::text`] only, which are never printed: messages, `Debug` and the summary
//! carry `(line, word)` numbers from 1 and counts.
//!
//! Frames and choices grade A; places and keys within 1e-9 of the Python.

use super::tapefx::{self as tape, Rewind, Slide, Wow};
use super::typefx::{self, Bend, Drip, Kinetic, Orbit, Pivot, Tint};
use super::typering as ring;
use super::typewobble as wobble;
use super::typezones::{plan_blocks, split_words};
use super::{Keys, number, sstep};
use crate::pyjson::{self, Repr};
use crate::table::{deep_merge, truthy};
use crate::timeline;
use crate::tween::pow;
use anyhow::{Result, anyhow, bail};
use serde::Serialize;
use serde_json::Value as Json;
use std::f64::consts::PI;
use toml::{Table, Value};

pub const LYRICS_KEYS: [&str; 32] = [
    "timeline", "line", "lines", "words", "case", "clean", "style", "arrive", "from", "to", "leave", "drip", "spread",
    "weight", "colors", "color_by", "sizes", "offsets", "layout", "tilt", "recycle", "recolor", "backing", "scales",
    "punch", "write", "wow", "rewind", "carry", "zones", "bullets", "wobble",
];
const CASES: [&str; 4] = ["keep", "lower", "upper", "title"];
const LAYOUTS: [&str; 6] = ["same", "flow", "stack", "slots", "ring", "bleed"];
const LEAVES: [&str; 3] = ["cut", "drip", "rewind"];
const CARRIES: [&str; 2] = ["land", "still"];
/// The look a word that stands out takes.
const LOOK_KEYS: [&str; 12] = [
    "font", "color", "glow", "outline", "scale", "backing", "style", "arrive", "tilt", "weight", "reveal", "wobble",
];
const BULLET_KEYS: [&str; 9] = ["at", "offsets", "box", "facing", "up", "come", "go", "lead", "after"];
/// The keys of an entry that bullets leave to `bullets`.
const BULLET_PLACEMENT: [&str; 7] = ["on", "mount", "at", "facing", "up", "box", "screen"];
const BLEED_KEYS: [&str; 11] =
    ["width", "height", "rows", "align", "at", "yaw", "pitch", "persp", "swing", "tilt", "inset"];
const DRIP_KEYS: [&str; 6] = ["g", "stretch", "life", "gap", "min_run", "order"];
const RECYCLE_KEYS: [&str; 4] = ["gap", "fade", "assign", "slide"];
const RECOLOR_KEYS: [&str; 5] = ["color", "from", "over", "ease", "words"];
const WEIGHT_KEYS: [&str; 3] = ["lo", "hi", "breath"];
const WOW_KEYS: [&str; 9] =
    ["amount", "rate", "flutter", "flutter_rate", "pitch", "tilt", "min_hold", "attack", "tail"];
const REWIND_KEYS: [&str; 6] = ["life", "dist", "stretch", "gap", "order", "min_run"];

/// Seconds a bleed word takes to swing in to its yaw.
const BLEED_SWING: f64 = 0.2;
/// Frame heights between the words of screen type, so strips never fight for one depth.
const LIFT_STEP: f64 = 0.002;
/// The voice's level (dB re its peak) mapped to a 0..1 weight.
pub const DB_FLOOR: f64 = -34.0;
pub const DB_RANGE: f64 = 29.0;
const DB_GAMMA: f64 = 0.9;
/// Frames: the Gaussian that smooths the level for the breathing.
const SMOOTH_SIGMA: f64 = 1.6;
const SMOOTH_HALF: usize = 5;
/// The share of the voice's level the weight follows while the note is held.
const BREATH: f64 = 0.65;
/// Seconds the breathing lingers after the note.
const HOLD_TAIL: f64 = 0.10;
/// Seconds of the shot a drip needs.
const MIN_RUN: f64 = 0.40;
/// Seconds: a tick this close before the last word's end still counts.
const DRIP_LEAD: f64 = 0.03;
/// Seconds within which the letters of a word leave.
const DRIP_SPREAD: f64 = 0.10;
/// Seconds of a `drop` word's fall, before it lands.
const DROP_FALL: f64 = 0.115;

/// A selected word.
#[derive(Clone)]
pub struct Word {
    /// from 1
    pub line: i64,
    /// from 1, in its line
    pub index: i64,
    /// from 0, in the selection
    pub k: usize,
    pub start: f64,
    pub end: f64,
    pub voiced_end: f64,
    /// the mean level over the note (mid-range when the timeline has no voice)
    pub db: f64,
    /// the only field that holds lyric text
    pub text: String,
    /// what its text's name ends in: `l3w2`
    pub tag: String,
}

impl std::fmt::Debug for Word {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Word({},{})", self.line, self.index)
    }
}

// ------------------------------------------------------------------------------------------------------ small maths
fn eo2(x: f64) -> f64 {
    1.0 - pow(1.0 - x.clamp(0.0, 1.0), 2.0)
}

fn eo3(x: f64) -> f64 {
    1.0 - pow(1.0 - x.clamp(0.0, 1.0), 3.0)
}

/// Whole numbers to one in [0, 1), the same every time.
pub fn h01(ints: &[i64]) -> f64 {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for v in ints {
        x ^= (*v as u64).wrapping_add(0x7F4A_7C15).wrapping_add(x << 6).wrapping_add(x >> 2);
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
    }
    (x & 0xFF_FFFF) as f64 / (1u64 << 24) as f64
}

/// The clip frame of clip second `t`, as the shots round their cuts.
pub fn cut_frame(t: f64, fps: f64, frame0: i64) -> i64 {
    (frame0 as f64 + t * fps).round_ties_even() as i64 - frame0
}

/// The clip frame a word lands on, not before `first` (its shot's first frame).
pub fn landing_frame(onset: f64, fps: f64, first: Option<i64>) -> i64 {
    let f = (onset * fps + 0.4).floor() as i64;
    first.map_or(f, |first| f.max(first))
}

/// `x` to `n` decimals, as Python rounds.
fn rounded(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

/// One of a list, cycled.
fn cycle<T>(seq: &[T], k: usize) -> Option<&T> {
    if seq.is_empty() { None } else { seq.get(k % seq.len()) }
}

// ------------------------------------------------------------------------------------------------------ the voice
/// The voice's level a frame, smoothed for the breathing.
pub fn smooth_vocal(vdb: &[f64]) -> Vec<f64> {
    let n = vdb.len();
    if n == 0 {
        return Vec::new();
    }
    let mut k: [f64; 2 * SMOOTH_HALF + 1] =
        std::array::from_fn(|i| (-0.5 * pow((i as f64 - SMOOTH_HALF as f64) / SMOOTH_SIGMA, 2.0)).exp());
    let total: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= total);
    let at = |i: usize, j: usize| vdb[(i + j).saturating_sub(SMOOTH_HALF).min(n - 1)];
    (0..n).map(|i| k.iter().enumerate().map(|(j, w)| w * at(i, j)).sum()).collect()
}

/// The smoothed level at clip second `t`.
pub fn vocal_at(vs: &[f64], t: f64, fps: f64) -> f64 {
    if vs.is_empty() {
        return DB_FLOOR + 0.5 * DB_RANGE;
    }
    let x = (t * fps).max(0.0).min(vs.len() as f64 - 1.001);
    let i = x as usize;
    let next = vs[(i + 1).min(vs.len() - 1)];
    vs[i] + (next - vs[i]) * (x - x.trunc())
}

/// The 0..1 weight of a level in dB.
pub fn level(db: f64) -> f64 {
    ((db - DB_FLOOR) / DB_RANGE).clamp(0.0, 1.0).powf(DB_GAMMA)
}

/// The mean level over a note.
pub fn word_db(vdb: &[f64], start: f64, voiced_end: f64, fps: f64) -> f64 {
    // a slice as Python takes one: a negative end counts from the back
    let place = |i: i64| (if i < 0 { i + vdb.len() as i64 } else { i }).clamp(0, vdb.len() as i64) as usize;
    let a = (start * fps) as i64;
    let b = (a + 1).max((voiced_end * fps).round_ties_even() as i64);
    match vdb.get(place(a)..place(b)) {
        Some(seg) if !seg.is_empty() => crate::np::sum(seg) / seg.len() as f64,
        _ => DB_FLOOR + 0.5 * DB_RANGE,
    }
}

// ------------------------------------------------------------------------------------------------------ the selection
fn whole(v: &Value, what: &str) -> Result<i64> {
    v.as_integer().ok_or_else(|| anyhow!("lyrics: {what} must be a whole number"))
}

/// A word as it is set: `clean` keeps letters, digits and apostrophes (a curly one turns straight; a word with nothing else
/// stays as it was).
pub fn spell(text: &str, case: &str, clean: bool) -> String {
    let mut t = text.trim().to_owned();
    if clean {
        let c: String = t.replace('\u{2019}', "'").chars().filter(|c| c.is_alphanumeric() || *c == '\'').collect();
        if !c.is_empty() {
            t = c;
        }
    }
    match case {
        "lower" => t.to_lowercase(),
        "upper" => t.to_uppercase(),
        "title" => {
            let cut = t.chars().next().map_or(0, char::len_utf8);
            t[..cut].to_uppercase() + &t[cut..].to_lowercase()
        }
        _ => t,
    }
}

fn vocal(tl: &Json) -> Vec<f64> {
    tl["vocal_db"].as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()
}

/// The words of a `lyrics` table in song order: `line = N` or `lines = [a, b]`, and `words = [i, j]` in every one of them,
/// all from 1 with both ends.
pub fn select(tl: &Json, lyr: &Table, fps: f64) -> Result<Vec<Word>> {
    let case = match lyr.get("case") {
        None => "keep",
        Some(v) => v.as_str().filter(|c| CASES.contains(c)).ok_or_else(|| anyhow!("lyrics: case is one of {}", CASES.repr()))?,
    };
    let clean = lyr.get("clean").is_some_and(truthy);
    let rows = tl["lines"].as_array().filter(|r| !r.is_empty()).ok_or_else(|| anyhow!("the timeline has no lines"))?;
    let (a, b) = match (lyr.get("line"), lyr.get("lines")) {
        (Some(n), None) => (whole(n, "line")?, whole(n, "line")?),
        (None, Some(v)) => match v.as_array().map(Vec::as_slice) {
            Some([a, b]) => (whole(a, "lines")?, whole(b, "lines")?),
            _ => bail!("lyrics: `lines` is [first, last] (1-based, inclusive)"),
        },
        _ => bail!("lyrics: give exactly one of `line` and `lines`"),
    };
    let n_rows = rows.len() as i64;
    if !(1 <= a && a <= b && b <= n_rows) {
        bail!("lyrics: lines {a}..{b} are out of range (the timeline has {n_rows} lines)");
    }
    let span = match lyr.get("words") {
        None => None,
        Some(Value::Integer(n)) => Some((*n, *n)),
        Some(v) => match v.as_array().map(Vec::as_slice) {
            Some([i, j]) => Some((whole(i, "words")?, whole(j, "words")?)),
            _ => bail!("lyrics: `words` is [first, last] (1-based, inclusive within each line)"),
        },
    };
    let vdb = vocal(tl);
    let mut out = Vec::new();
    for ln in a..=b {
        let ws = rows[ln as usize - 1]["words"].as_array().filter(|w| !w.is_empty());
        let ws = ws.ok_or_else(|| anyhow!("timeline: line {ln} has no words"))?;
        let (i0, i1) = span.unwrap_or((1, ws.len() as i64));
        if !(1 <= i0 && i0 <= i1 && i1 <= ws.len() as i64) {
            bail!("lyrics: words {i0}..{i1} are out of range (line {ln} has {} words)", ws.len());
        }
        for wi in i0..=i1 {
            let w = &ws[wi as usize - 1];
            let Some(text) = w["text"].as_str().filter(|t| !t.trim().is_empty()) else {
                bail!("timeline: word ({ln}, {wi}) has no text");
            };
            let time = |key: &str, default: Option<f64>| match (w.get(key), default) {
                (None, Some(d)) => Ok(d),
                (v, _) => v.and_then(Json::as_f64).filter(|v| v.is_finite()).ok_or_else(|| {
                    anyhow!("timeline: {key} of word ({ln}, {wi}) is not a number")
                }),
            };
            let start = time("start", None)?;
            let end = time("end", Some(start))?;
            let voiced_end = time("voiced_end", Some(end))?;
            let db = if vdb.is_empty() { DB_FLOOR + 0.5 * DB_RANGE } else { word_db(&vdb, start, voiced_end, fps) };
            let (k, text) = (out.len(), spell(text, case, clean));
            out.push(Word { line: ln, index: wi, k, start, end, voiced_end, db, text, tag: format!("l{ln}w{wi}") });
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------ motion
/// The largest letter spread (a share of the word's own layout) of a note held from `t0` to `t1`.
pub fn spread_max(t0: f64, t1: f64) -> f64 {
    0.07 + 0.27 * sstep(0.12, 0.85, (t1 - t0).max(0.06))
}

/// The letter spread at `t`: an ease-out cubic to the largest while the note is held, relaxing after it.
pub fn spread_amount(t0: f64, t1: f64, t: f64) -> f64 {
    let amp = spread_max(t0, t1);
    let u = t - t0;
    if u < 0.0 {
        0.0
    } else if t <= t1 {
        amp * eo3(u / (t1 - t0).max(0.06))
    } else {
        amp * (-(t - t1) / 0.13).exp()
    }
}

/// The 0..1 weight of a word at `t`: its own level, breathing with the voice while the note is held.
fn weight_level(w: &Word, vs: &[f64], t: f64, fps: f64, breath: f64) -> f64 {
    let base = level(w.db);
    if w.start <= t && t <= w.voiced_end + HOLD_TAIL {
        let env = sstep(0.0, 0.05, t - w.start) * (1.0 - sstep(0.0, 0.10, t - w.voiced_end));
        return base + breath * env * (level(vocal_at(vs, t, fps)) - base);
    }
    base
}

/// A spring that overshoots: `1 + a` at the landing, settling to 1.
fn pop_scale(tau: f64, a: f64, td: f64, tp: f64) -> f64 {
    if tau < 0.0 { 1.0 } else { 1.0 + a * (-tau / td).exp() * (2.0 * PI * tau / tp).cos() }
}

/// When a drip or a rewind starts: a frame before the first tick from the last word's end to `min_run` before the cut, so
/// the first frame that moves is the tick's own. `None`: the line holds to the cut.
pub fn exit_tick(ticks: &[f64], t_end: f64, t_cut: f64, fps: f64, min_run: f64) -> Option<f64> {
    let tk = ticks.iter().find(|tk| t_end - DRIP_LEAD <= **tk && **tk <= t_cut - min_run)?;
    Some(((tk * fps + 0.4).floor() - 1.0) / fps)
}

// ------------------------------------------------------------------------------------------------------ arrival styles
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Pop,
    Drop,
    Rise,
    Slap,
    Slide,
    Slam,
    Type,
    None,
}

const STYLES: [(&str, Style); 8] = [
    ("pop", Style::Pop),
    ("drop", Style::Drop),
    ("rise", Style::Rise),
    ("slap", Style::Slap),
    ("slide", Style::Slide),
    ("slam", Style::Slam),
    ("type", Style::Type),
    ("none", Style::None),
];

/// The numbers of an arrival; a style reads its own.
#[derive(Clone, Debug)]
struct Arrive {
    style: Style,
    a: f64,
    td: f64,
    tp: f64,
    rise: f64,
    rise_s: f64,
    jitter: f64,
    wobble: f64,
    alpha0: f64,
    alpha_frames: f64,
    drop: f64,
    sway: f64,
    sway_rot: f64,
    /// where steam rises from, shares of the panel (none: the last word's place)
    base: Option<[f64; 2]>,
    from: String,
    slide: Slide,
    big: f64,
    dur: f64,
    shake: f64,
    // what each word adds: the side a slide comes from, a steam word's way
    side: f64,
    span: f64,
    dxp0: f64,
    dyp0: f64,
    phi: f64,
}

impl Style {
    /// Seconds an arrival can last.
    fn span(self) -> f64 {
        match self {
            Style::Drop => 1.0,
            Style::Pop | Style::Slap | Style::Slide | Style::Slam => 0.6,
            _ => 0.0,
        }
    }

    fn keys(self) -> &'static [&'static str] {
        match self {
            Style::Pop => &["a", "td", "tp", "rise", "rise_s", "jitter", "alpha0", "alpha_frames"],
            Style::Slap => &["a", "td", "tp", "rise", "rise_s", "jitter", "alpha0", "alpha_frames", "wobble"],
            Style::Drop => &["alpha0", "alpha_frames", "drop"],
            Style::Rise => &["a", "td", "tp", "alpha0", "alpha_frames", "sway", "sway_rot", "base"],
            Style::Slide => &["from", "dist", "dur", "tilt", "clunk", "alpha0", "alpha_frames"],
            Style::Slam => &["big", "dur", "a", "td", "tp", "shake", "alpha0", "alpha_frames"],
            Style::Type | Style::None => &["alpha0", "alpha_frames"],
        }
    }

    fn parse(v: &Value) -> Result<Style> {
        let hit = v.as_str().and_then(|s| STYLES.iter().find(|(n, _)| *n == s));
        hit.map(|(_, s)| *s)
            .ok_or_else(|| anyhow!("lyrics: style {} must be one of {}", v.repr(), STYLES.map(|(n, _)| n).repr()))
    }

    fn name(self) -> &'static str {
        STYLES.iter().find(|(_, s)| *s == self).map_or("", |(n, _)| n)
    }
}

impl Arrive {
    fn new(style: Style, over: Option<&Value>) -> Result<Arrive> {
        let (a, td, tp) = match style {
            Style::Pop => (0.20, 0.06, 0.18),
            Style::Slap => (0.17, 0.045, 0.13),
            Style::Rise => (0.22, 0.06, 0.20),
            _ => (-0.10, 0.05, 0.16),
        };
        let mut p = Arrive {
            style,
            a,
            td,
            tp,
            rise: 0.0,
            rise_s: 0.2,
            jitter: 0.0,
            wobble: if style == Style::Slap { 2.8 } else { 0.0 },
            alpha0: 1.0,
            alpha_frames: 2.0,
            drop: 1.0,
            sway: 0.13,
            sway_rot: 7.0,
            base: None,
            from: "alt".into(),
            slide: Slide::default(),
            big: 2.6,
            dur: 0.05,
            shake: 0.05,
            side: 1.0,
            span: 0.0,
            dxp0: 0.0,
            dyp0: 0.0,
            phi: 0.0,
        };
        let none = Table::new();
        let over = match over {
            None => &none,
            Some(v) => v.as_table().ok_or_else(|| anyhow!("lyrics: `arrive` must be a table"))?,
        };
        let known = style.keys();
        if over.keys().any(|k| !known.contains(&k.as_str())) {
            bail!(
                "lyrics: arrive keys {} do not belong to style {} (known: {})",
                pyjson::sorted(over.keys().filter(|k| !known.contains(&k.as_str()))),
                style.name().repr(),
                pyjson::sorted(known)
            );
        }
        for (k, v) in over {
            if k == "from" {
                p.from = v.as_str().map_or_else(|| v.repr(), str::to_owned);
                continue;
            }
            if k == "base" {
                p.base = if truthy(v) { Some(pair(v, "arrive base")?) } else { None };
                continue;
            }
            let x = float(v, &format!("arrive {k}"))?;
            *match k.as_str() {
                "a" => &mut p.a,
                "td" => &mut p.td,
                "tp" => &mut p.tp,
                "rise" => &mut p.rise,
                "rise_s" => &mut p.rise_s,
                "jitter" => &mut p.jitter,
                "wobble" => &mut p.wobble,
                "alpha0" => &mut p.alpha0,
                "alpha_frames" => &mut p.alpha_frames,
                "drop" => &mut p.drop,
                "sway" => &mut p.sway,
                "sway_rot" => &mut p.sway_rot,
                "dist" => &mut p.slide.dist,
                "tilt" => &mut p.slide.tilt,
                "clunk" => &mut p.slide.clunk,
                "big" => &mut p.big,
                "shake" => &mut p.shake,
                _ if style == Style::Slide => &mut p.slide.dur,
                _ => &mut p.dur,
            } = x;
        }
        if style == Style::Slide {
            tape::slide_side(&p.from, 0).map_err(|e| anyhow!("lyrics: {e}"))?;
            if p.slide.dur.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                bail!("lyrics: slide dur must be positive");
            }
        }
        if style == Style::Slam && !(p.dur > 0.0 && p.big > 0.0) {
            bail!("lyrics: slam dur and big must be positive");
        }
        Ok(p)
    }

    /// Seconds the word travels before it is at its place: that plays before the landing, so it is there when it is sung.
    fn travel(&self) -> f64 {
        match self.style {
            Style::Drop => DROP_FALL,
            Style::Slide => self.slide.dur,
            Style::Slam => self.dur,
            _ => 0.0,
        }
    }

    /// The clip frame the arrival begins: its travel before the landing, never before the entry's `from` or the clip's first
    /// frame, where it is cut short.
    fn start(&self, land: i64, fps: f64, first: Option<i64>) -> i64 {
        let pre = self.travel();
        if pre <= 0.0 {
            return land;
        }
        land.min((land - (pre * fps - 1e-9).ceil() as i64).max(first.unwrap_or(0)).max(0))
    }

    /// The channels `tau` seconds into the arrival.
    fn at(&self, tau: f64, fps: f64) -> [f64; 9] {
        let mut c = REST;
        let turn = |x: f64| 2.0 * PI * x;
        if self.alpha0 < 1.0 {
            c[ALPHA] = self.alpha0 + (1.0 - self.alpha0) * sstep(0.0, self.alpha_frames / fps, tau);
        }
        match self.style {
            Style::Pop | Style::Slap => {
                c[SCALE] = pop_scale(tau, self.a, self.td, self.tp);
                c[DY] = if self.rise != 0.0 { -self.rise * (1.0 - eo3(tau / self.rise_s)) } else { 0.0 };
                c[DX] = self.jitter * (-tau / 0.05).exp();
                if self.style == Style::Slap {
                    c[ROT] = self.wobble * (-tau / 0.07).exp() * (turn(tau) / 0.16).cos();
                }
            }
            Style::Drop => {
                let (dy, sy, sx) = if tau < DROP_FALL {
                    let x = tau / DROP_FALL;
                    (0.50 * (1.0 - x * x), 1.0 + 0.05 * x, 1.0 - 0.02 * x)
                } else {
                    let u = tau - DROP_FALL;
                    let bounce = 0.045 * (PI * u / 0.16).sin().abs() * (-u / 0.13).exp();
                    (bounce, 1.0 - 0.12 * (-u / 0.045).exp(), 1.0 + 0.05 * (-u / 0.05).exp())
                };
                (c[DYP], c[SY], c[SX]) = (dy * self.drop, sy, sx);
            }
            Style::Rise => {
                // the share of the way from the rim to its slot the steam has risen
                let g = if self.span > 1e-9 {
                    let x = (tau / self.span).clamp(0.0, 1.0);
                    0.85 * eo2(x) + 0.15 * x
                } else {
                    0.0
                };
                c[DXP] = self.dxp0 * (1.0 - g);
                c[DYP] = self.dyp0 * (1.0 - g);
                let a = tau.min(self.span);
                c[ROT] = self.sway_rot * sstep(0.0, 0.5, a) * (2.0 * PI * 0.95 * a + self.phi).cos();
                c[DX] = self.sway * sstep(0.0, 0.5, a) * (2.0 * PI * 0.95 * a + self.phi).sin();
                c[DY] = 0.033 * sstep(0.0, 0.4, a) * (2.0 * PI * 1.6 * a + 1.7 * self.phi).sin();
                c[SCALE] = if tau <= self.span + 0.2 { pop_scale(tau, self.a, self.td, self.tp) } else { 1.0 };
            }
            Style::Slide => {
                let s = tape::slide_state(tau, &self.slide, self.side);
                (c[DXP], c[ROT]) = (s.dxp, s.rot);
                if let Some([sx, sy]) = s.squash {
                    (c[SX], c[SY]) = (sx, sy);
                }
            }
            Style::Slam if tau < self.dur => {
                // faster and faster down to its size: it hits
                let u = tau.max(0.0) / self.dur;
                c[SCALE] = self.big + (1.0 - self.big) * u * u;
            }
            Style::Slam => {
                let k = tau - self.dur;
                c[SCALE] = pop_scale(k, self.a, self.td, self.tp);
                c[DX] = self.shake * (-k / 0.06).exp() * (turn(k) / 0.045).sin();
            }
            Style::Type | Style::None => {}
        }
        c
    }
}

// the channels of an arrival: scales, em right and up, shares of the panel, stretches, degrees, opacity
const SCALE: usize = 0;
const SX: usize = 1;
const SY: usize = 2;
const DX: usize = 3;
const DY: usize = 4;
const DXP: usize = 5;
const DYP: usize = 6;
const ROT: usize = 7;
const ALPHA: usize = 8;
const CHANNELS: [&str; 8] = ["scale", "sx", "sy", "dx", "dy", "dxp", "dyp", "rot"];
const REST: [f64; 9] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

// ------------------------------------------------------------------------------------------------------ reading values
fn float(v: &Value, what: &str) -> Result<f64> {
    number(v).ok_or_else(|| anyhow!("lyrics: {what} must be a number"))
}

fn seconds(v: &Value, what: &str) -> Result<f64> {
    number(v).filter(|x| x.is_finite()).ok_or_else(|| anyhow!("lyrics: {what} must be a number of seconds"))
}

/// A number of a table that may be there.
fn get(t: &Table, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| float(v, key))
}

fn pair(v: &Value, what: &str) -> Result<[f64; 2]> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => Ok([float(a, what)?, float(b, what)?]),
        _ => bail!("lyrics: {what} is a list of 2 numbers"),
    }
}

/// `lyrics[key]` as a table with only the keys `known` (`true`: an empty one); `None` when it is not there or `false`.
fn options<'a>(lyr: &'a Table, key: &str, known: &[&str]) -> Result<Option<std::borrow::Cow<'a, Table>>> {
    use std::borrow::Cow;
    let t = match lyr.get(key) {
        None | Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Boolean(true)) => return Ok(Some(Cow::Owned(Table::new()))),
        Some(Value::Table(t)) => t,
        Some(_) => bail!("lyrics: `{key}` must be a table"),
    };
    if t.keys().any(|k| !known.contains(&k.as_str())) {
        let odd = pyjson::sorted(t.keys().filter(|k| !known.contains(&k.as_str())));
        bail!("lyrics: {key} keys {odd} are unknown (known: {})", pyjson::sorted(known));
    }
    Ok(Some(Cow::Borrowed(t)))
}

/// A number, or a list of numbers that `ok` takes.
fn numbers(v: &Value, ok: impl Fn(f64) -> bool) -> Option<Vec<f64>> {
    match v {
        Value::Array(a) if !a.is_empty() => a.iter().map(|x| number(x).filter(|x| ok(*x))).collect(),
        Value::Array(_) => None,
        v => number(v).filter(|x| ok(*x)).map(|x| vec![x]),
    }
}

/// The keys of a list that lie on the straight line between their neighbours left out, and a constant tail.
pub fn compress(keys: &[(f64, f64)]) -> Keys {
    const TOL: f64 = 1e-5;
    let mut out: Keys = Vec::with_capacity(keys.len());
    if keys.len() > 2 {
        out.push(keys[0]);
        for w in keys[1..].windows(2) {
            let ((t0, v0), (t1, v1), (t2, v2)) = (out[out.len() - 1], w[0], w[1]);
            let line = v0 + (v2 - v0) * (t1 - t0) / (t2 - t0);
            if (v1 - line).abs() > TOL * v1.abs().max(1.0) {
                out.push(w[0]);
            }
        }
        out.push(keys[keys.len() - 1]);
    } else {
        out.extend_from_slice(keys);
    }
    while let [.., (_, a), (_, b)] = out[..]
        && (b - a).abs() <= TOL * b.abs().max(1.0)
    {
        out.pop();
    }
    out
}

fn constant(keys: &[(f64, f64)], value: f64) -> bool {
    keys.iter().all(|(_, v)| (v - value).abs() <= 1e-9)
}

// ------------------------------------------------------------------------------------------------------ layouts
/// A word's ink box in em, the baseline at 0: its width (with room for its spread), its bottom, its top.
pub type InkBox = [f64; 3];

/// Where type may stand and how large it may be.
#[derive(Clone, Copy, Debug)]
struct Room {
    panel: Option<[f64; 2]>,
    fit: Option<f64>,
    size: Option<f64>,
    cap: f64,
}

impl Room {
    fn share(&self) -> f64 {
        self.fit.unwrap_or(0.9)
    }

    /// The largest em a block fits at.
    fn em(&self, width: f64, height: f64) -> Result<f64> {
        let f = self.share();
        if !(0.0 < f && f <= 1.0) {
            bail!("lyrics: fit must be in (0, 1]");
        }
        let mut em = f64::INFINITY;
        if let Some([pw, ph]) = self.panel {
            if width > 0.0 {
                em = em.min(pw * f / width);
            }
            if height > 0.0 {
                em = em.min(ph * f / height);
            }
        }
        if let Some(size) = self.size {
            if !(size > 0.0) {
                bail!("lyrics: size must be positive");
            }
            em = em.min(size / self.cap);
        }
        if em.is_infinite() {
            bail!("lyrics: this layout needs a panel (`on`, or `box`) or a `size`");
        }
        Ok(em)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Align {
    Left,
    Center,
    Right,
}

impl Align {
    fn parse(s: &str) -> Option<Align> {
        Some(match s {
            "left" => Align::Left,
            "center" => Align::Center,
            "right" => Align::Right,
            _ => return None,
        })
    }
}

/// How the rows of a flow stand.
#[derive(Clone, Copy)]
struct Flow<'a> {
    /// em between words
    gap: f64,
    /// cap heights between rows
    leading: f64,
    /// em the rows are apart at least
    floor: f64,
    align: Align,
    /// each word's size as a share of the common one
    rel: Option<&'a [f64]>,
}

/// Words side by side along rows, the block centred on the panel: the em, and metres from the panel's centre to each word's
/// ink. A row with a word above the common size stands off from its neighbours by what that word rises above, or hangs
/// below, the others.
fn layout_flow(boxes: &[InkBox], rows: &[usize], room: &Room, o: &Flow) -> Result<(f64, Vec<[f64; 2]>)> {
    let n_rows = rows.iter().max().map_or(0, |r| r + 1);
    let mut row_w = vec![0.0; n_rows];
    let mut count = vec![0usize; n_rows];
    for (b, r) in boxes.iter().zip(rows) {
        row_w[*r] += b[0];
        count[*r] += 1;
    }
    for (w, c) in row_w.iter_mut().zip(&count) {
        *w += o.gap * c.saturating_sub(1) as f64;
    }
    let common = |k: usize| o.rel.is_none_or(|r| r[k] <= 1.0 + 1e-9);
    let none = !(0..boxes.len()).any(common);
    let (mut top, mut bot) = (f64::NEG_INFINITY, f64::INFINITY);
    for (_, b) in boxes.iter().enumerate().filter(|(k, _)| none || common(*k)) {
        (top, bot) = (top.max(b[2]), bot.min(b[1]));
    }
    let (mut asc, mut dep) = (vec![top; n_rows], vec![bot; n_rows]);
    for (b, r) in boxes.iter().zip(rows) {
        (asc[*r], dep[*r]) = (asc[*r].max(b[2]), dep[*r].min(b[1]));
    }
    let pitch = (o.leading * room.cap).max(o.floor);
    // each row's baseline below the first's
    let mut below = vec![0.0; n_rows];
    for i in 1..n_rows {
        below[i] = below[i - 1] + pitch + (asc[i] - top) + (bot - dep[i - 1]);
    }
    let height = asc[0] + below[n_rows - 1] - dep[n_rows - 1];
    let widest = row_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let em = room.em(widest, height)?;
    let half = room.panel.map_or(0.5 * widest, |p| 0.5 * p[0] * room.share() / em);
    let mut used = vec![0.0; n_rows];
    let place = |(b, r): (&InkBox, &usize)| {
        let [w, y0, y1] = *b;
        let left = match o.align {
            Align::Center => -row_w[*r] / 2.0,
            Align::Left => -half,
            Align::Right => half - row_w[*r],
        };
        let x = left + used[*r] + w / 2.0;
        used[*r] += w + o.gap;
        let base = 0.5 * height - asc[0] - below[*r];
        [x * em, (base + 0.5 * (y0 + y1)) * em]
    };
    Ok((em, boxes.iter().zip(rows).map(place).collect()))
}

/// How many rows a flow takes when it may decide: the fewest that let the words be set at the size asked for, or without
/// one the number that sets them biggest (fewer on a tie).
fn auto_rows(boxes: &[InkBox], room: &Room, o: &Flow) -> Result<usize> {
    let widths: Vec<f64> = boxes.iter().map(|b| b[0]).collect();
    let mut best: Option<(f64, usize)> = None;
    for r in 1..=boxes.len() {
        let em = layout_flow(boxes, &tape::wrap_rows(&widths, r, o.gap), room, o)?.0;
        if room.size.is_some_and(|s| em >= s / room.cap - 1e-9) {
            return Ok(r);
        }
        if best.is_none_or(|(b, _)| em > b * (1.0 + 1e-9)) {
            best = Some((em, r));
        }
    }
    Ok(best.map_or(1, |b| b.1))
}

/// One word a row, word k on row `k % n_rows`, the first at the top (or at the bottom: `up`).
fn layout_stack(boxes: &[InkBox], n_rows: usize, room: &Room, lay: &Table) -> Result<(f64, Vec<[f64; 2]>)> {
    let pitch = get(lay, "pitch", 1.3)?;
    let down = match lay.get("dir").map(Value::as_str) {
        None | Some(Some("down")) => true,
        Some(Some("up")) => false,
        _ => bail!("lyrics: stack dir is 'down' (first word on top) or 'up' (first word at the bottom)"),
    };
    let list = |key: &str| lay.get(key).and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let (aligns, shifts) = (list("align"), list("shift"));
    if lay.get("align").is_some_and(|v| !v.is_array()) {
        bail!("lyrics: stack align is left, center or right");
    }
    let top = boxes.iter().map(|b| b[2]).fold(f64::NEG_INFINITY, f64::max);
    let bot = boxes.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min);
    let widest = boxes.iter().map(|b| b[0]).fold(f64::NEG_INFINITY, f64::max);
    let height = (top - bot) + (n_rows - 1) as f64 * pitch;
    let em = room.em(widest, height)?;
    let across = room.panel.map_or(widest * em, |p| p[0] * room.share());
    let mut out = Vec::with_capacity(boxes.len());
    for (k, [w, y0, y1]) in boxes.iter().enumerate() {
        let r = k % n_rows;
        let a = cycle(aligns, r).map_or(Some(Align::Center), |v| v.as_str().and_then(Align::parse));
        let x = match a {
            None => bail!("lyrics: stack align is left, center or right"),
            Some(Align::Left) => -across / 2.0 + w * em / 2.0,
            Some(Align::Center) => 0.0,
            Some(Align::Right) => across / 2.0 - w * em / 2.0,
        };
        let shift = cycle(shifts, r).map_or(Ok(0.0), |v| float(v, "stack shift"))?;
        let line = if down { r } else { n_rows - 1 - r };
        let base = 0.5 * height - top - line as f64 * pitch;
        out.push([x + shift * across, (base + 0.5 * (y0 + y1)) * em]);
    }
    Ok((em, out))
}

/// The options of a `bleed` layout; the lists are cycled over the words.
struct Bleed {
    width: f64,
    height: f64,
    persp: f64,
    swing: f64,
    inset: f64,
    rows: usize,
    align: Vec<Align>,
    at: Vec<[f64; 2]>,
    yaw: Vec<f64>,
    pitch: Vec<f64>,
    tilt: Option<Vec<f64>>,
}

fn bleed_options(lay: &Table) -> Result<Bleed> {
    let ranged = |k: &str, default: f64, lo: f64, hi: f64| match lay.get(k) {
        None => Ok(default),
        Some(v) => number(v).filter(|x| (lo..=hi).contains(x)).ok_or_else(|| {
            anyhow!("lyrics: bleed {k} = {}: a number in {} .. {}", v.repr(), pyjson::g(lo), pyjson::g(hi))
        }),
    };
    let width = ranged("width", 1.2, 0.1, 10.0)?;
    let height = ranged("height", 0.8, 0.05, 4.0)?;
    let persp = ranged("persp", 3.0, 0.5, 1000.0)?;
    let swing = ranged("swing", 0.0, -180.0, 180.0)?;
    let inset = ranged("inset", 0.04, -1.0, 1.0)?;
    let rows = match lay.get("rows") {
        None => 1,
        Some(v) => v.as_integer().filter(|n| (1..=8).contains(n)).ok_or_else(|| {
            anyhow!("lyrics: bleed rows = {}: a whole number of bands, 1 .. 8", v.repr())
        })? as usize,
    };
    let list = |k: &str| -> Result<Option<Vec<Value>>> {
        Ok(match lay.get(k) {
            None => None,
            Some(v @ (Value::String(_) | Value::Integer(_) | Value::Float(_))) => Some(vec![v.clone()]),
            Some(v @ Value::Array(a)) if k == "at" && a.len() == 2 && a.iter().all(|x| number(x).is_some()) => {
                Some(vec![v.clone()])
            }
            Some(Value::Array(a)) if !a.is_empty() => Some(a.clone()),
            Some(_) => bail!("lyrics: bleed {k} is a value or a list of them, cycled over the words"),
        })
    };
    let align = match list("align")? {
        None => vec![Align::Left, Align::Right],
        Some(v) => v.iter().map(|a| a.as_str().and_then(Align::parse)).collect::<Option<_>>().ok_or_else(|| {
            anyhow!("lyrics: bleed align is left, center or right (the side a word starts from)")
        })?,
    };
    let at = match list("at")? {
        None => vec![[0.0, 0.0]],
        Some(v) => v.iter().map(|a| pair(a, "").ok()).collect::<Option<_>>().ok_or_else(|| {
            anyhow!("lyrics: bleed at is [u, v] (shares of the panel) or a list of them")
        })?,
    };
    let turns = |k: &str| -> Result<Option<Vec<f64>>> {
        list(k)?
            .map(|v| v.iter().map(number).collect::<Option<_>>())
            .map(|v| v.ok_or_else(|| anyhow!("lyrics: bleed {k} is degrees, a number or a list of them")))
            .transpose()
    };
    let yaw = turns("yaw")?.unwrap_or_else(|| vec![-24.0, 18.0]);
    let pitch = turns("pitch")?.unwrap_or_else(|| vec![8.0, -6.0]);
    Ok(Bleed { width, height, persp, swing, inset, rows, align, at, yaw, pitch, tilt: turns("tilt")? })
}

/// A word turned in depth: degrees, the viewing distance in em, and how much further it is turned on its landing.
#[derive(Clone, Copy, Debug)]
struct Depth {
    yaw: f64,
    pitch: f64,
    persp: f64,
    swing: f64,
}

/// A word's place on a turning ring.
#[derive(Clone, Copy, Debug)]
struct RingPlace {
    ring: usize,
    orient: f64,
    radius: f64,
    turn: f64,
}

/// Where a word goes and what the layout says of its text.
#[derive(Clone, Debug, Default)]
struct Place {
    /// metres from the panel's centre
    offset: Option<[f64; 2]>,
    tilt: Option<f64>,
    size: Option<f64>,
    frame: Option<[f64; 2]>,
    align: Option<Value>,
    middle: bool,
    ring: Option<RingPlace>,
    depth: Option<Depth>,
}

struct Places {
    kind: &'static str,
    of: Vec<Place>,
    /// the slot each word stands in
    slot: Vec<i64>,
    /// the common cap height
    size: Option<f64>,
    ring: Option<(ring::Options, [f64; 2])>,
}

/// What a font says of a string at em size 1, centred, its baseline at 0: the ink's width, bottom and top, and the font's
/// cap height.
#[derive(Clone, Copy, Debug)]
pub struct Ink {
    pub w: f64,
    pub y0: f64,
    pub y1: f64,
    pub cap: f64,
}

/// Measures a string in the entry's font, or in the font and with the tracking given.
pub type Measure<'a> = dyn Fn(&str, Option<&str>, Option<&Value>) -> Result<Ink> + 'a;

/// What the build knows beside the entry.
#[derive(Clone, Copy, Default)]
pub struct Stage<'a> {
    pub fps: f64,
    pub frame0: i64,
    /// metres of the entry's surface or `box`
    pub panel: Option<[f64; 2]>,
    /// for the layouts that put words next to each other
    pub measure: Option<&'a Measure<'a>>,
    /// the project's cut: each shot's name and clip seconds (for `zones`)
    pub shots: &'a [(String, f64, f64)],
    /// the panel of an entry with a zone's overlay laid over it (`None`: `panel` for all)
    #[allow(clippy::type_complexity)]
    pub panel_of: Option<&'a dyn Fn(&Table) -> Result<Option<[f64; 2]>>>,
    /// the world point of a target at each clip second (for `bullets`)
    #[allow(clippy::type_complexity)]
    pub marks: Option<&'a dyn Fn(&Value, &[f64]) -> Result<Vec<[f64; 3]>>>,
}

/// How a word differs from the plain ones before it is laid out.
struct Looks<'a> {
    fonts: Vec<Option<&'a str>>,
    rel: Vec<f64>,
    /// em each side and the height of the strip behind each word
    pads: Vec<Option<([f64; 2], Option<f64>)>>,
    /// em of the common size round each word
    rims: Vec<f64>,
}

/// Each word's ink box in the common em, and the cap height an em. A word in a font of its own or at another size is scaled
/// so that its cap height comes out at its share of the common one; with a strip behind it, the box is the strip's.
fn word_boxes(
    words: &[Word],
    entry: &Table,
    kind: &str,
    looks: &Looks,
    measure: Option<&Measure>,
    headroom: bool,
) -> Result<(Vec<InkBox>, f64)> {
    let Some(measure) = measure else {
        bail!("lyrics: layout {} measures the words; the build supplies that", kind.repr());
    };
    let (font, tracking) = (entry.get("font").and_then(Value::as_str), entry.get("tracking"));
    let inks = words.iter().zip(&looks.fonts).map(|(w, f)| measure(&w.text, f.or(font), tracking));
    let inks = inks.collect::<Result<Vec<_>>>()?;
    let cap = match looks.fonts.iter().position(Option::is_none) {
        Some(k) => inks[k].cap,
        None => measure(&words[0].text, font, tracking)?.cap,
    };
    let one = |(k, (w, m)): (usize, (&Word, &Ink))| {
        let f = looks.rel[k] * cap / m.cap;
        let spread = if headroom { spread_max(w.start, w.voiced_end) } else { 0.0 };
        let (mut x, mut y0, mut y1) = (m.w * (1.0 + spread) * f, m.y0 * f, m.y1 * f);
        if let Some(([px, py], h)) = looks.pads[k] {
            x += 2.0 * px * f;
            if let Some(h) = h {
                let mid = 0.5 * (y0 + y1);
                (y0, y1) = (y0.min(mid - 0.5 * h * f), y1.max(mid + 0.5 * h * f));
            } else {
                (y0, y1) = (y0 - py * f, y1 + py * f);
            }
        }
        [x, y0, y1]
    };
    Ok((words.iter().zip(&inks).enumerate().map(one).collect(), cap))
}

fn optional(t: &Table, key: &str) -> Result<Option<f64>> {
    t.get(key).map(|v| float(v, key)).transpose()
}

/// Where every word goes.
fn places(
    words: &[Word],
    entry: &Table,
    lyr: &Table,
    stage: &Stage,
    looks: &Looks,
    headroom: bool,
) -> Result<Places> {
    let n = words.len();
    let none = Table::new();
    let same = Value::String("same".into());
    let (kind, lay) = match lyr.get("layout") {
        None => (&same, &none),
        Some(Value::Table(t)) => (t.get("kind").unwrap_or(&same), t),
        Some(v) => (v, &none),
    };
    let Some(kind) = LAYOUTS.into_iter().find(|k| kind.as_str() == Some(k)) else {
        bail!("lyrics: layout kind {} must be one of {}", kind.repr(), LAYOUTS.repr());
    };
    let known: &[&str] = match kind {
        "flow" => &["gap", "rows", "align"],
        "stack" => &["rows", "pitch", "dir", "align", "shift", "tilt"],
        "slots" => &["slots", "assign"],
        "ring" => &ring::RING_KEYS,
        "bleed" => &BLEED_KEYS,
        _ => &[],
    };
    let odd: Vec<&String> = lay.keys().filter(|k| *k != "kind" && !known.contains(&k.as_str())).collect();
    if !odd.is_empty() {
        let (odd, known) = (pyjson::sorted(odd), pyjson::sorted(known));
        bail!("lyrics: layout {} keys {odd} are unknown (known: {known})", kind.repr());
    }
    let surfaces = entry.get("on").and_then(Value::as_array).map_or(1, Vec::len).max(1);
    let mut out = Places {
        kind,
        of: vec![Place::default(); n],
        slot: (0..n).map(|k| (k % surfaces) as i64).collect(),
        size: None,
        ring: None,
    };
    if kind == "same" {
        return Ok(out);
    }
    let (boxes, cap) = word_boxes(words, entry, kind, looks, stage.measure, headroom)?;
    let room = Room { panel: stage.panel, fit: optional(entry, "fit")?, size: optional(entry, "size")?, cap };
    let rel = looks.rel.iter().any(|r| *r != 1.0).then_some(&looks.rel[..]);
    let spacing = get(entry, "word_spacing", 1.0)?;
    let each: Vec<i64> = (0..n as i64).collect();
    let (em, offs) = match kind {
        "bleed" => {
            let Some([pw, ph]) = stage.panel else {
                bail!("lyrics: layout 'bleed' needs a panel (`screen`, `on` or `box`): the words run off its edges");
            };
            let o = bleed_options(lay)?;
            let band = ph / o.rows as f64;
            for (k, (p, [w, ..])) in out.of.iter_mut().zip(&boxes).enumerate() {
                // as large as makes its ink `width` of the panel, at most `height` of its band in cap height
                let em = (o.width * pw / w.max(1e-9)).min(o.height * band / cap.max(1e-9));
                let ink = w * em;
                let u = match o.align[k % o.align.len()] {
                    Align::Left => -0.5 * pw - o.inset * ink + 0.5 * ink,
                    Align::Center => 0.0,
                    Align::Right => 0.5 * pw + o.inset * ink - 0.5 * ink,
                };
                let row = k % o.rows;
                let [nu, nv] = o.at[k % o.at.len()];
                p.offset = Some([u + nu * pw, 0.5 * ph - (row as f64 + 0.5) * band + nv * ph]);
                p.size = Some(em * cap);
                (p.align, p.middle) = (Some("center".into()), true);
                p.tilt = o.tilt.as_ref().map(|t| t[k % t.len()]);
                let (yaw, pitch) = (o.yaw[k % o.yaw.len()], o.pitch[k % o.pitch.len()]);
                p.depth = Some(Depth { yaw, pitch, persp: o.persp, swing: o.swing });
                out.slot[k] = row as i64;
            }
            return Ok(out);
        }
        "slots" => {
            let slots = lay.get("slots").and_then(Value::as_array).filter(|s| !s.is_empty()).ok_or_else(|| {
                anyhow!("lyrics: layout 'slots' needs slots = [{{at = [u, v], box = [w, h], align, tilt}}, ...]")
            })?;
            let Some([pw, ph]) = stage.panel else {
                bail!("lyrics: layout 'slots' needs a panel (`on`, or `box`)");
            };
            let assign = lay.get("assign").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
            for (k, p) in out.of.iter_mut().enumerate() {
                let i = cycle(assign, k).map_or(Ok(k as i64), |v| float(v, "slots assign").map(|v| v as i64))?;
                let i = i.rem_euclid(slots.len() as i64);
                out.slot[k] = i;
                let s = slots[i as usize].as_table();
                let Some((s, at)) = s.and_then(|s| Some((s, s.get("at")?))) else {
                    bail!("lyrics: a slot is a table with `at = [u, v]` (shares of the panel, 0 = its centre)");
                };
                let at = pair(at, "a slot's at")?;
                p.offset = Some([at[0] * pw, at[1] * ph]);
                p.frame = s.get("box").map(|b| pair(b, "a slot's box")).transpose()?.map(|b| [b[0] * pw, b[1] * ph]);
                p.size = optional(s, "size")?;
                p.align = s.get("align").cloned();
                p.tilt = optional(s, "tilt")?;
            }
            return Ok(out);
        }
        "flow" => {
            let side = entry.get("screen").and_then(|s| s.get("side")).and_then(Value::as_str);
            let align = match lay.get("align").filter(|a| truthy(a)) {
                None => side.and_then(Align::parse).unwrap_or(Align::Center),
                Some(v) => v.as_str().and_then(Align::parse).ok_or_else(|| {
                    anyhow!("lyrics: flow align is left, center or right")
                })?,
            };
            // no strip lies over another
            let floor = if looks.pads.iter().any(Option::is_some) {
                let top = boxes.iter().map(|b| b[2]).fold(f64::NEG_INFINITY, f64::max);
                1.05 * (top - boxes.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min))
            } else {
                0.0
            };
            let gap = get(lay, "gap", 0.28)? * spacing;
            let o = Flow { gap, leading: get(entry, "leading", 1.5)?, floor, align, rel };
            let rows = match lay.get("rows") {
                None => {
                    // a row for each lyric line
                    let mut lines: Vec<i64> = words.iter().map(|w| w.line).collect();
                    lines.sort_unstable();
                    lines.dedup();
                    words.iter().map(|w| lines.partition_point(|l| *l < w.line)).collect()
                }
                Some(v) => {
                    let rows = match v {
                        Value::String(s) if s == "auto" => auto_rows(&boxes, &room, &o)?,
                        Value::Integer(n @ 1..) => *n as usize,
                        _ => bail!("lyrics: flow rows is a whole number of rows (at least 1) or 'auto'"),
                    };
                    tape::wrap_rows(&boxes.iter().map(|b| b[0]).collect::<Vec<_>>(), rows, gap)
                }
            };
            out.slot = each;
            layout_flow(&boxes, &rows, &room, &o)?
        }
        "stack" => {
            let rows = get(lay, "rows", n as f64)? as i64;
            if rows < 1 {
                bail!("lyrics: stack rows must be at least 1");
            }
            let rows = (rows as usize).min(n);
            let tilts = lay.get("tilt").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
            for (k, p) in out.of.iter_mut().enumerate() {
                out.slot[k] = (k % rows) as i64;
                p.tilt = cycle(tilts, k % rows).map(|v| float(v, "stack tilt")).transpose()?;
            }
            layout_stack(&boxes, rows, &room, lay)?
        }
        _ => {
            let lay: Table = lay.iter().filter(|(k, _)| *k != "kind").map(|(k, v)| (k.clone(), v.clone())).collect();
            let lines: Vec<i64> = words.iter().map(|w| w.line).collect();
            let room = ring::Room { panel: room.panel, fit: room.fit, size: room.size, cap };
            let got = ring::options(&lay)
                .and_then(|o| Ok((ring::layout_ring(&boxes, &lines, &room, &o, &looks.rims, spacing)?, o)));
            let (res, o) = got.map_err(|e| anyhow!("lyrics: {e}"))?;
            for (p, w) in out.of.iter_mut().zip(&res.words) {
                let r = &res.rings[w.ring];
                p.ring = Some(RingPlace { ring: w.ring, orient: w.orient, radius: r.radius, turn: r.turn });
            }
            out.slot = each;
            out.ring = Some((o, res.center));
            (res.em, res.words.iter().map(|w| w.offset).collect())
        }
    };
    for (p, off) in out.of.iter_mut().zip(offs) {
        p.offset = Some(off);
        (p.align, p.middle) = (Some("center".into()), true);
    }
    out.size = Some(em * cap);
    Ok(out)
}

// ------------------------------------------------------------------------------------------------------ expanding
/// One word as a text of its own.
#[derive(Clone)]
pub struct Spec {
    pub name: String,
    /// lyric text: never printed
    pub text: String,
    /// its line and its place in it, from 1
    pub lyric: [i64; 2],
    /// the other keys of the `[[text]]` entry it is: placement and look
    pub entry: Table,
    pub kinetic: Kinetic,
    /// clip seconds its letters are written over
    pub reveal: Option<[f64; 2]>,
    /// a bullet's way: clip seconds and world points
    pub path: Option<[(f64, [f64; 3]); 3]>,
    /// the shot it is set in (`zones`)
    pub shot: Option<String>,
}

impl std::fmt::Debug for Spec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Spec({})", self.name)
    }
}

/// A ring of a ring layout.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RingSummary {
    /// from 1
    pub ring: usize,
    pub words: usize,
    pub radius: f64,
    pub turn: f64,
    pub first_frame: i64,
}

/// A shot's part of a line.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BlockSummary {
    pub shot: String,
    pub words: [i64; 2],
    pub style: &'static str,
    pub layout: &'static str,
    pub first_frame: Option<i64>,
    pub last_frame: Option<i64>,
}

/// What was built, in numbers: `[line, word]` pairs, counts and clip frames.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Summary {
    pub words: usize,
    pub lines: Vec<i64>,
    pub style: &'static str,
    pub layout: &'static str,
    pub skipped: Vec<[i64; 2]>,
    pub first_frame: Option<i64>,
    pub last_frame: Option<i64>,
    pub cut_frame: i64,
    /// clip seconds
    pub drip_from: Option<f64>,
    pub rewind_from: Option<f64>,
    pub carried: Vec<[i64; 2]>,
    pub punch: Vec<[i64; 2]>,
    pub write: Vec<[i64; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rings: Vec<RingSummary>,
    /// a scene point the rings turn about, and where the panel has their centre
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ring_track: Option<(Value, [f64; 2])>,
    /// how many words' letters bob
    pub wobble: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<BlockSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bullets: Option<usize>,
}

/// A `[[text]]` entry with `lyrics` as one text for each selected word that is ever on screen, and what was built.
pub fn expand(entry: &Table, tl: &Json, stage: &Stage) -> Result<(Vec<Spec>, Summary)> {
    let name = entry.get("name").filter(|n| truthy(n)).ok_or_else(|| anyhow!("[[text]] with lyrics needs a name"))?;
    let who = name.repr();
    let name = name.as_str().ok_or_else(|| anyhow!("text {who}: a name is a string"))?;
    let Some(lyr) = entry.get("lyrics").and_then(Value::as_table) else { bail!("text {who}: lyrics must be a table") };
    let odd: Vec<&String> = lyr.keys().filter(|k| !LYRICS_KEYS.contains(&k.as_str())).collect();
    if !odd.is_empty() {
        let (odd, known) = (pyjson::sorted(odd), pyjson::sorted(LYRICS_KEYS));
        bail!("text {who}: lyrics keys {odd} are unknown (known: {known})");
    }
    if let Some(bad) = ["text", "value", "kinetic", "reveal", "lyric", "calls"].iter().find(|k| entry.contains_key(**k)) {
        bail!("text {who}: a lyrics entry takes its words from the timeline: drop `{bad}`");
    }
    let work = || match Bullets::of(lyr)? {
        Some(o) => bullets(entry, name, lyr, tl, stage, &o),
        None if lyr.contains_key("zones") => zones(entry, name, lyr, tl, stage),
        None => block(entry, name, lyr, tl, stage, Block::default()),
    };
    work().map_err(|e| {
        let msg = e.to_string();
        if msg.starts_with("text ") { e } else { anyhow!("text {who}: {msg}") }
    })
}

/// Words that fly past a target as it stands when each is sung.
struct Bullets<'a> {
    at: &'a Value,
    offsets: Vec<[f64; 3]>,
    frame: [f64; 2],
    facing: [f64; 3],
    up: [f64; 3],
    come: [f64; 3],
    go: [f64; 3],
    lead: f64,
    after: f64,
}

impl<'a> Bullets<'a> {
    fn of(lyr: &'a Table) -> Result<Option<Self>> {
        let b = match lyr.get("bullets") {
            None | Some(Value::Boolean(false)) => return Ok(None),
            Some(Value::Table(b)) => b,
            Some(_) => bail!("lyrics: bullets is a table {{at, offsets, box, facing, up, come, go, lead, after}}"),
        };
        let odd: Vec<&String> = b.keys().filter(|k| !BULLET_KEYS.contains(&k.as_str())).collect();
        if !odd.is_empty() {
            bail!("lyrics: bullets keys {} are unknown (known: {})", pyjson::sorted(odd), pyjson::sorted(BULLET_KEYS));
        }
        if lyr.contains_key("zones") {
            bail!("lyrics: bullets fly in the world, zones set words on the screen of each shot: give one of them");
        }
        if lyr.get("leave").is_some_and(|l| l.as_str() != Some("cut")) {
            bail!("lyrics: a bullet leaves by flying on (`after`): drop `leave`");
        }
        let at = b.get("at").ok_or_else(|| {
            anyhow!("lyrics: bullets needs `at`, the target the words fly past (\"cast:NAME.center\")")
        })?;
        fn vec<const N: usize>(v: &Value, what: &str) -> Result<[f64; N]> {
            let list: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(number).collect());
            let list = list.and_then(|l| <[f64; N]>::try_from(l).ok());
            list.ok_or_else(|| anyhow!("lyrics: bullets {what} is a list of {N} numbers"))
        }
        fn part<const N: usize>(b: &Table, key: &str, default: [f64; N]) -> Result<[f64; N]> {
            b.get(key).map_or(Ok(default), |v| vec(v, key))
        }
        let offsets = match b.get("offsets") {
            None => vec![[0.0; 3]],
            Some(v) => match v.as_array().filter(|a| !a.is_empty()) {
                Some(a) if number(&a[0]).is_some() => vec![vec(v, "offsets[]")?],
                Some(a) => a.iter().map(|v| vec(v, "offsets[]")).collect::<Result<_>>()?,
                None => bail!("lyrics: bullets offsets is a list of [x, y, z] metres (cycled over the words)"),
            },
        };
        let frame = part(b, "box", [1.0, 0.3])?;
        let (facing, up) = (part(b, "facing", [0.0, -1.0, 0.0])?, part(b, "up", [0.0, 0.0, 1.0])?);
        let (come, go) = (part(b, "come", [6.0, 0.0, 0.0])?, part(b, "go", [-6.0, 0.0, 0.0])?);
        let time = |key: &str| match b.get(key) {
            None => Ok(0.6),
            Some(v) => number(v).filter(|x| *x >= 0.0).ok_or_else(|| {
                anyhow!("lyrics: bullets {key} is seconds (not negative)")
            }),
        };
        let (lead, after) = (time("lead")?, time("after")?);
        if frame[0].min(frame[1]) <= 0.0 {
            bail!("lyrics: bullets box is [w, h] metres, both positive");
        }
        Ok(Some(Bullets { at, offsets, frame, facing, up, come, go, lead, after }))
    }
}

fn values(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|x| Value::Float(*x)).collect())
}

/// A bullets entry: the words set on a free panel, then each put where its target is on the frame it lands, coming from
/// `come` and going on to `go`.
fn bullets(entry: &Table, name: &str, lyr: &Table, tl: &Json, stage: &Stage, o: &Bullets) -> Result<(Vec<Spec>, Summary)> {
    let Some(marks) = stage.marks else {
        bail!("lyrics: bullets need the scene: the text stage reads where `at` is when each word lands");
    };
    let clash: Vec<&str> = BULLET_PLACEMENT.into_iter().filter(|k| entry.contains_key(*k)).collect();
    if !clash.is_empty() {
        bail!(
            "lyrics: bullets place every word where its target is: drop {} (the panel is bullets' box, facing and up)",
            clash.repr()
        );
    }
    let mut panel = entry.clone();
    for (k, v) in [("at", &[0.0; 3][..]), ("facing", &o.facing), ("up", &o.up), ("box", &o.frame)] {
        panel.insert(k.into(), values(v));
    }
    let on = Stage { panel: Some(o.frame), ..*stage };
    let (mut specs, mut summary) = block(&panel, name, lyr, tl, &on, Block::default())?;
    let start = |s: &Spec| tl["lines"][s.lyric[0] as usize - 1]["words"][s.lyric[1] as usize - 1]["start"].as_f64();
    let times: Vec<f64> =
        specs.iter().map(|s| landing_frame(start(s).unwrap_or(0.0), stage.fps, None) as f64 / stage.fps).collect();
    let points = if specs.is_empty() { Vec::new() } else { marks(o.at, &times)? };
    if points.len() != specs.len() {
        bail!("lyrics: bullets got {} point(s) for {} word(s)", points.len(), specs.len());
    }
    let add = |a: [f64; 3], b: [f64; 3]| std::array::from_fn(|i| a[i] + b[i]);
    for (k, ((s, t), mark)) in specs.iter_mut().zip(times).zip(points).enumerate() {
        let p = add(mark, o.offsets[k % o.offsets.len()]);
        let (t0, t1) = (t - o.lead, t + o.after);
        s.entry.insert("at".into(), values(&p));
        s.kinetic.show = Some((t0, Some(t1)));
        s.path = Some([(t0, add(p, o.come)), (t, p), (t1, add(p, o.go))]);
        let cut = cut_frame(t1, stage.fps, stage.frame0);
        summary.cut_frame = if k == 0 { cut } else { summary.cut_frame.max(cut) };
    }
    summary.bullets = Some(specs.len());
    Ok((specs, summary))
}

/// A `wobble`, checked; `what` names it in a message.
fn wobble_options(v: Option<&Value>, what: &str) -> Result<Option<wobble::Options>> {
    match v {
        None | Some(Value::Boolean(false)) => Ok(None),
        Some(v) => wobble::options(v)
            .map(Some)
            .map_err(|e| anyhow!("lyrics: {}", e.to_string().replacen("wobble", what, 1))),
    }
}

/// The look a punch or write table gives has to make sense even when no word takes it.
fn check_look(t: &Table, what: &str) -> Result<()> {
    if t.get("style").and_then(Value::as_str) == Some("rise") {
        bail!("lyrics: a {what} word cannot arrive as steam; give the whole line style 'rise'");
    }
    if !(get(t, "scale", 1.0)? > 0.0) {
        bail!("lyrics: {what} scale must be positive");
    }
    wobble_options(t.get("wobble"), &format!("{what} wobble")).map(drop)
}

type Taken<'a> = (Option<std::borrow::Cow<'a, Table>>, Vec<bool>);

/// The words `lyrics.punch` picks: the louder ones (`above`), the `top` loudest, those numbered (`words`).
fn punch<'a>(lyr: &'a Table, words: &[Word]) -> Result<Taken<'a>> {
    let mut known = LOOK_KEYS.to_vec();
    known.extend(["above", "top", "words"]);
    let Some(t) = options(lyr, "punch", &known)? else { return Ok((None, vec![false; words.len()])) };
    let (above, top, idx) = (t.get("above"), t.get("top"), t.get("words"));
    if above.is_none() && idx.is_none() && top.is_none() {
        bail!(
            "lyrics: punch needs `above` (a level in dB), `top` (a number of words) or `words` (numbers within the \
             selection)"
        );
    }
    let above = above.map(|v| seconds(v, "punch above")).transpose()?;
    let top = match top {
        None => 0,
        Some(Value::Integer(n @ 1..)) => *n as usize,
        Some(_) => bail!("lyrics: punch top is a whole number of words (at least 1)"),
    };
    let idx: Vec<i64> = match idx {
        None => Vec::new(),
        Some(v) => v.as_array().and_then(|a| a.iter().map(Value::as_integer).collect()).ok_or_else(|| {
            anyhow!("lyrics: punch words is a list of whole numbers (1-based, within the selection)")
        })?,
    };
    check_look(&t, "punch")?;
    let mut loud: Vec<usize> = (0..words.len()).collect();
    loud.sort_by(|a, b| words[*b].db.total_cmp(&words[*a].db));
    loud.truncate(top);
    let picked = |(k, w): (usize, &Word)| {
        above.is_some_and(|a| w.db >= a) || idx.contains(&(k as i64 + 1)) || loud.contains(&k)
    };
    let flags = words.iter().enumerate().map(picked).collect();
    Ok((Some(t), flags))
}

/// The words `lyrics.write` picks: those not punched whose note is held for `min_hold` seconds.
fn write<'a>(lyr: &'a Table, words: &[Word], taken: &[bool]) -> Result<Taken<'a>> {
    let mut known = LOOK_KEYS.to_vec();
    known.push("min_hold");
    let Some(t) = options(lyr, "write", &known)? else { return Ok((None, vec![false; words.len()])) };
    let hold = t.get("min_hold").map_or(Ok(0.6), |v| seconds(v, "write min_hold"))?;
    check_look(&t, "write")?;
    let flags = words.iter().zip(taken).map(|(w, taken)| !taken && w.voiced_end - w.start >= hold).collect();
    Ok((Some(t), flags))
}

/// How a block differs from the whole of an entry.
#[derive(Default)]
pub struct Block<'a> {
    /// only these of the words are set (the layout is the whole line's)
    pub only: Option<&'a [usize]>,
    /// the words, when they are not the timeline's (calls on hits)
    pub words: Option<Vec<Word>>,
    /// seconds each word stays up after it lands
    pub hold: Option<f64>,
    /// words without a note never spread: no room for it
    pub tight: bool,
}

/// What a word leaves with.
#[derive(Clone, Copy, Default)]
struct Leaving {
    /// the first frame it is gone
    hide: i64,
    drip: Option<f64>,
    rewind: Option<f64>,
    /// the frame its `hold` is over
    gone: Option<i64>,
}

/// What the words of a block share.
struct Common<'a> {
    fps: f64,
    first: Option<i64>,
    lands: Vec<i64>,
    /// who takes whose place
    group: Vec<i64>,
    /// the last word's landing: steam stops then
    t_last: f64,
    vs: Vec<f64>,
    spread: f64,
    drip: Option<std::borrow::Cow<'a, Table>>,
    recycle: Option<std::borrow::Cow<'a, Table>>,
    wow: Option<Wow>,
    rewind: Rewind,
}

/// The words of one block as texts.
pub fn block(
    entry: &Table,
    name: &str,
    lyr: &Table,
    tl: &Json,
    stage: &Stage,
    part: Block,
) -> Result<(Vec<Spec>, Summary)> {
    let (fps, frame0) = (stage.fps, stage.frame0);
    let words = part.words.map_or_else(|| select(tl, lyr, fps), Ok)?;
    let n = words.len();
    let pop = Value::String("pop".into());
    let style = Style::parse(lyr.get("style").unwrap_or(&pop))?;
    let plain = Arrive::new(style, lyr.get("arrive"))?;
    let first = lyr.get("from").map(|v| seconds(v, "from")).transpose()?.map(|t| cut_frame(t, fps, frame0));
    let t_end = words.iter().map(|w| w.voiced_end).fold(f64::NEG_INFINITY, f64::max);
    let t_to = lyr.get("to").map_or(Ok(t_end), |v| seconds(v, "to"))?;
    let cut = cut_frame(t_to, fps, frame0);
    let lands: Vec<i64> = words.iter().map(|w| landing_frame(w.start, fps, first)).collect();

    // words that stand out in a look of their own, and words already up when this block starts
    let (punched, is_punch) = punch(lyr, &words)?;
    let (written, is_write) = write(lyr, &words, &is_punch)?;
    let var: Vec<Option<&Table>> = (0..n)
        .map(|k| if is_punch[k] { punched.as_deref() } else if is_write[k] { written.as_deref() } else { None })
        .collect();
    let scales = match lyr.get("scales") {
        None => Vec::new(),
        Some(v) => numbers(v, |x| x > 0.0).ok_or_else(|| {
            anyhow!("lyrics: scales is a list of positive numbers (cap heights as shares of the common one)")
        })?,
    };
    let mut rel: Vec<f64> = (0..n).map(|k| cycle(&scales, k).copied().unwrap_or(1.0)).collect();
    for (r, v) in rel.iter_mut().zip(&var) {
        if let Some(v) = v {
            *r *= get(v, "scale", 1.0)?;
        }
    }
    let carry = lyr.get("carry").map_or(Some("land"), Value::as_str).filter(|c| CARRIES.contains(c));
    let still = carry.ok_or_else(|| anyhow!("lyrics: carry is one of {}", CARRIES.repr()))? == "still";
    let carried: Vec<bool> = words.iter().map(|w| first.is_some_and(|f| landing_frame(w.start, fps, None) < f)).collect();

    let backing = lyr.get("backing");
    if backing.is_some_and(|b| !matches!(b, Value::Table(_) | Value::Array(_) | Value::Boolean(_))) {
        bail!("lyrics: backing is a table or a list of tables (cycled over the words)");
    }
    let cycled = |v: &'_ Value, k: usize| -> Option<Value> {
        match v {
            Value::Array(a) => cycle(a, k).cloned(),
            v => Some(v.clone()),
        }
    };
    // type reversed out of a figure has no strip or ring
    let bare = entry.get("knockout").is_some_and(truthy);
    // a strip, and an outline round a ring, take room beside the ink
    let (mut pads, mut rims) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for k in 0..n {
        let own = |key: &str| var[k].and_then(|v| v.get(key)).cloned();
        let strip = own("backing").or_else(|| backing.map_or_else(|| entry.get("backing").cloned(), |b| cycled(b, k)));
        let edge = own("outline").or_else(|| entry.get("outline").cloned());
        let alone = |key: &str, v: Option<Value>| -> Table { v.map(|v| (key.to_owned(), v)).into_iter().collect() };
        let (strip, edge) = if bare { (None, None) } else { (strip, edge) };
        pads.push(typefx::backing_spec(&alone("backing", strip))?.map(|b| (b.pad, b.height)));
        rims.push(typefx::outline_spec(&alone("outline", edge))?.map_or(0.0, |o| o.width * rel[k]));
    }
    let fonts = var.iter().map(|v| v.and_then(|v| v.get("font")).and_then(Value::as_str)).collect();
    let looks = Looks { fonts, rel, pads, rims };
    let places = places(&words, entry, lyr, stage, &looks, !part.tight)?;
    let rel = looks.rel;
    let off0 = entry.get("offset").filter(|o| truthy(o)).map_or(Ok([0.0; 2]), |o| pair(o, "offset"))?;
    // a ring turns from the moment its first word is sung
    let ring_t0 = |ring: usize| {
        let on = places.of.iter().zip(&words).filter(|(p, _)| p.ring.is_some_and(|r| r.ring == ring));
        on.map(|(_, w)| landing_frame(w.start, fps, None) as f64 / fps).fold(f64::INFINITY, f64::min)
    };
    let wob = wobble_options(lyr.get("wobble"), "wobble")?;
    let (mut tilts, mut tilt_rnd) = (Vec::new(), 0.0);
    match lyr.get("tilt") {
        None => {}
        Some(Value::Table(t)) => {
            if t.keys().any(|k| k != "random") {
                bail!("lyrics: tilt is a number, a list of numbers or {{random = degrees}}");
            }
            tilt_rnd = get(t, "random", 0.0)?;
        }
        Some(Value::Array(a)) => tilts = a.iter().map(|v| float(v, "tilt")).collect::<Result<_>>()?,
        Some(v) => tilts = vec![float(v, "tilt")?],
    }

    // when each word is gone: the cut, its drip or rewind, the next word taking its slot
    let mut leaving = vec![Leaving { hide: cut, ..Leaving::default() }; n];
    let leave = lyr.get("leave").map_or(Some("cut"), Value::as_str).filter(|l| LEAVES.contains(l)).ok_or_else(|| {
        anyhow!(
            "lyrics: leave is one of {}: hold to the cut, drip away or rewind on a tempo tick when one fits",
            LEAVES.repr()
        )
    })?;
    let drip = options(lyr, "drip", &DRIP_KEYS)?;
    let none = Table::new();
    let d = drip.as_deref().unwrap_or(&none);
    let mut t_drip = None;
    if leave == "drip" {
        t_drip = exit_tick(&timeline::ticks(tl), t_end, t_to, fps, get(d, "min_run", MIN_RUN)?);
    }
    if let Some(t) = t_drip {
        let ranks: Vec<usize> = match d.get("order").map_or(Some("none"), Value::as_str) {
            Some("none") => vec![0; n],
            Some("last_first") => (0..n).rev().collect(),
            Some("bottom_first") => {
                let v: Vec<f64> = places.of.iter().map(|p| rounded(p.offset.map_or(0.0, |o| o[1]), 6)).collect();
                let mut low = v.clone();
                low.sort_by(f64::total_cmp);
                low.dedup();
                v.iter().map(|v| low.partition_point(|l| l < v)).collect()
            }
            _ => bail!("lyrics: drip order is 'none', 'bottom_first' (rows low to high) or 'last_first'"),
        };
        let (gap, life) = (get(d, "gap", 0.0)?, get(d, "life", 0.55)?);
        for (l, rank) in leaving.iter_mut().zip(ranks) {
            let t0 = t + gap * rank as f64;
            l.drip = Some(t0);
            l.hide = l.hide.min(((t0 + DRIP_SPREAD + life) * fps).ceil() as i64 + 1);
        }
    }
    let mut rewind = Rewind::default();
    let mut t_rewind = None;
    let r = options(lyr, "rewind", &REWIND_KEYS)?;
    let r = r.as_deref().unwrap_or(&none);
    for (key, v) in [
        ("life", &mut rewind.life),
        ("dist", &mut rewind.dist),
        ("stretch", &mut rewind.stretch),
        ("gap", &mut rewind.gap),
        ("min_run", &mut rewind.min_run),
    ] {
        *v = get(r, key, *v)?;
    }
    if leave == "rewind" {
        if !(rewind.life > 0.0) {
            bail!("lyrics: rewind life must be positive");
        }
        let order = r.get("order").map_or_else(|| "first_first".to_owned(), |v| v.as_str().map_or_else(|| v.repr(), str::to_owned));
        let ranks = tape::rewind_ranks(&order, n).map_err(|e| anyhow!("lyrics: {e}"))?;
        t_rewind = exit_tick(&timeline::ticks(tl), t_end, t_to, fps, rewind.min_run);
        if let Some(t) = t_rewind {
            for (l, rank) in leaving.iter_mut().zip(ranks) {
                let t0 = t + rewind.gap * rank as f64;
                l.rewind = Some(t0);
                l.hide = l.hide.min(((t0 + rewind.life) * fps).ceil() as i64 + 1);
            }
        }
    }
    let wow = options(lyr, "wow", &WOW_KEYS)?.map(|t| {
        let mut w = Wow::default();
        for (key, v) in [
            ("amount", &mut w.amount),
            ("rate", &mut w.rate),
            ("flutter", &mut w.flutter),
            ("flutter_rate", &mut w.flutter_rate),
            ("pitch", &mut w.pitch),
            ("tilt", &mut w.tilt),
            ("min_hold", &mut w.min_hold),
            ("attack", &mut w.attack),
            ("tail", &mut w.tail),
        ] {
            *v = get(&t, key, *v)?;
        }
        Ok::<_, anyhow::Error>(w)
    });
    let wow = wow.transpose()?;
    let recycle = options(lyr, "recycle", &RECYCLE_KEYS)?;
    let mut group = places.slot.clone();
    if let Some(rec) = &recycle {
        // who takes whose place may be told apart from where they stand
        if let Some(v) = rec.get("assign") {
            let Some(a) = v.as_array().filter(|a| !a.is_empty()) else {
                bail!("lyrics: recycle assign is a list of group numbers, cycled over the words");
            };
            for (k, g) in group.iter_mut().enumerate() {
                *g = float(&a[k % a.len()], "recycle assign")? as i64;
            }
        }
        let gap = get(rec, "gap", 0.0)? as i64;
        for k in 0..n {
            if let Some(j) = (k + 1..n).find(|j| group[*j] == group[k]) {
                leaving[k].hide = leaving[k].hide.min(lands[j] - gap);
            }
        }
    }
    if let Some(hold) = part.hold {
        for (l, land) in leaving.iter_mut().zip(&lands) {
            let gone = land + ((hold * fps).round_ties_even() as i64).max(1);
            l.gone = Some(gone);
            l.hide = l.hide.min(gone);
        }
    }

    // a word that is never on screen drops out
    let wanted = |k: &usize| part.only.is_none_or(|o| o.contains(k));
    let (keep, out): (Vec<usize>, Vec<usize>) = (0..n).filter(wanted).partition(|k| leaving[*k].hide > lands[*k]);
    let t_last = keep.last().map_or(0.0, |k| lands[*k] as f64 / fps);
    let spread = match lyr.get("spread") {
        Some(Value::Boolean(false)) => 0.0,
        _ => options(lyr, "spread", &["scale"])?.map_or(Ok(1.0), |t| get(&t, "scale", 1.0))?,
    };
    let weight = options(lyr, "weight", &WEIGHT_KEYS)?;
    let recolor = options(lyr, "recolor", &RECOLOR_KEYS)?;
    let mut recolored = None;
    if let Some(rc) = &recolor {
        if !rc.contains_key("color") {
            bail!("lyrics: recolor needs a `color`");
        }
        if let Some(v) = rc.get("words") {
            let ends = v.as_array().and_then(|a| match a[..] {
                [ref a, ref b] => Some((a.as_integer()?, b.as_integer()?)),
                _ => None,
            });
            recolored = Some(ends.filter(|(a, b)| 1 <= *a && a <= b).ok_or_else(|| {
                anyhow!("lyrics: recolor words is [first, last] (1-based, inclusive, in the selection)")
            })?);
        }
    }
    let mut base_off = None;
    if style == Style::Rise {
        let (Some([pw, ph]), Some(_)) = (stage.panel, places.of[0].offset) else {
            bail!(
                "lyrics: style 'rise' needs a layout (stack or slots) and a panel: the words rise to their slots"
            );
        };
        base_off = match plain.base {
            Some(b) => Some([b[0] * pw, b[1] * ph]),
            None => keep.last().and_then(|k| places.of[*k].offset),
        };
    }
    let sizes = lyr.get("sizes").map(|v| {
        numbers(v, |x| x > 0.0)
            .ok_or_else(|| anyhow!("lyrics: sizes is a list of cap heights in metres (cycled over the words)"))
    });
    let sizes = sizes.transpose()?;
    let nudges = lyr.get("offsets").map(|v| {
        let list = v.as_array().filter(|a| !a.is_empty());
        let list = list.and_then(|a| a.iter().map(|o| pair(o, "").ok()).collect::<Option<Vec<_>>>());
        list.ok_or_else(|| anyhow!("lyrics: offsets is a list of [u, v] metres (cycled over the words)"))
    });
    let nudges = nudges.transpose()?;
    let by_word = match lyr.get("color_by").filter(|_| lyr.get("colors").is_some_and(truthy)) {
        None => false,
        Some(v) => match v.as_str() {
            Some("line") => false,
            Some("word") => true,
            _ => bail!(
                "lyrics: color_by is 'line' (cycle with the line's number) or 'word' (with the word's place in the \
                 selection)"
            ),
        },
    };
    let screen = entry.get("screen").is_some_and(|s| *s != Value::Boolean(false));
    let inherit: Table = entry
        .iter()
        .filter(|(k, _)| !["lyrics", "name", "on"].contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let all = Common { fps, first, lands, group, t_last, vs: smooth_vocal(&vocal(tl)), spread, drip, recycle, wow, rewind };
    let still_look = Arrive::new(Style::None, None)?;

    let mut specs = Vec::with_capacity(keep.len());
    for &k in &keep {
        let (w, p, v) = (&words[k], &places.of[k], var[k]);
        let mut sub = inherit.clone();
        let mut set = |key: &str, v: Value| drop(sub.insert(key.to_owned(), v));
        if let Some(a) = &p.align {
            set("align", a.clone());
        }
        if p.middle {
            set("valign", "middle".into());
        }
        if let Some(b) = p.frame {
            set("box", values(&b));
        }
        // the word's size: its slot's, the list's, the layout's, or the entry's own
        let listed = sizes.as_ref().filter(|_| p.size.is_none()).and_then(|s| cycle(s, k).copied());
        let own = || entry.get("size").map(|v| float(v, "size")).transpose();
        let size = match (places.size, p.size.or(listed)) {
            (Some(s), _) => Some(s * rel[k]),
            (None, Some(s)) => Some(if rel[k] != 1.0 { s * rel[k] } else { s }),
            (None, None) if rel[k] != 1.0 => own()?.map(|s| s * rel[k]),
            (None, None) => None,
        };
        if let Some(s) = size {
            set("size", Value::Float(s));
        }
        let at = p.offset.map(|o| [off0[0] + o[0], off0[1] + o[1]]);
        let at = match &nudges {
            None => at,
            Some(list) => {
                let (at, by) = (at.unwrap_or(off0), list[k % list.len()]);
                Some([at[0] + by[0], at[1] + by[1]])
            }
        };
        if let Some(at) = at {
            set("offset", values(&at));
        }
        if let Some(on) = entry.get("on") {
            set("on", cycled(on, k).unwrap_or_else(|| on.clone()));
        }
        if let Some(c) = lyr.get("colors").filter(|c| truthy(c)) {
            let i = if by_word { w.k as i64 } else { w.line - 1 };
            let c = match c {
                Value::Array(a) => &a[i.rem_euclid(a.len() as i64) as usize],
                c => c,
            };
            set("color", c.clone());
        }
        if let Some(b) = backing.and_then(|b| cycled(b, k)) {
            set("backing", b);
        }
        let mut tilt = match p.tilt {
            Some(t) => t,
            // the same turn for the same word, every build
            None if tilt_rnd != 0.0 => tilt_rnd * (2.0 * h01(&[w.line, w.index, 31]) - 1.0),
            None => cycle(&tilts, k).copied().unwrap_or(0.0),
        };
        let mut own_weight = None;
        let mut bob = wob;
        if let Some(v) = v {
            for key in ["font", "color", "glow", "outline", "backing"] {
                if let Some(x) = v.get(key) {
                    set(key, x.clone());
                }
            }
            tilt = get(v, "tilt", tilt)?;
            if v.contains_key("weight") {
                own_weight = Some(options(v, "weight", &WEIGHT_KEYS)?.unwrap_or_default());
            }
            if let Some(x) = v.get("wobble") {
                bob = wobble_options(Some(x), "wobble")?;
            }
        }
        if let Some(r) = p.ring {
            tilt += r.orient;
        }
        if screen {
            set("lift", Value::Float(get(&inherit, "lift", 0.0)? + LIFT_STEP * (k + 1) as f64));
        }
        if places.kind == "bleed" || places.size.is_some() {
            sub.remove("fit");
        }
        if bare {
            sub.remove("backing");
            sub.remove("outline");
        }
        let mut arrive = if still && carried[k] {
            still_look.clone()
        } else if let Some(v) = v.filter(|v| v.get("style").is_some_and(truthy)) {
            Arrive::new(Style::parse(&v["style"])?, v.get("arrive"))?
        } else {
            plain.clone()
        };
        if arrive.style == Style::Slide {
            arrive.side = tape::slide_side(&arrive.from, k)?;
        }
        if arrive.style == Style::Rise {
            arrive.span = (t_last - all.lands[k] as f64 / fps).max(0.0);
            if let (Some(base), Some(off), Some(panel), true) = (base_off, p.offset, stage.panel, arrive.span > 0.0) {
                (arrive.dxp0, arrive.dyp0) = ((base[0] - off[0]) / panel[0], (base[1] - off[1]) / panel[1]);
            }
            arrive.phi = 2.0 * PI * h01(&[w.line, w.index, 3]);
        }
        let place = k as i64 + 1;
        let tint = recolor.as_deref().filter(|_| recolored.is_none_or(|(a, b)| a <= place && place <= b));
        let weight = own_weight.as_deref().or(weight.as_deref());
        let mut kin = kinetic(&all, w, k, &leaving[k], &arrive, weight, tint, tilt)?;
        let (on, off) = (kin.show.map_or(0.0, |s| s.0), leaving[k].hide as f64 / fps);
        if let (Some(r), Some((o, center))) = (p.ring, &places.ring) {
            // carried round the turning ring, the letters following its curve
            let way = ring::orbit_keys(r.turn, ring_t0(r.ring), on, off).map(|[t, v]| (t, v));
            let center = [off0[0] + center[0], off0[1] + center[1]];
            kin.orbit = Some(Orbit { center, keys: compress(&way), track: None });
            if o.bend {
                kin.bend = Some(Bend { radius: r.radius, side: o.face.side() });
            }
        }
        if let Some(d) = p.depth.filter(|d| d.yaw != 0.0 || d.pitch != 0.0 || d.swing != 0.0) {
            // tilted onto a plane in depth: held, or swung in
            let t = all.lands[k] as f64 / fps;
            kin.keyed.push(("pitch", vec![(t, d.pitch)]));
            kin.persp = Some(d.persp);
            let steps = ((BLEED_SWING * fps).round_ties_even() as i64).max(1);
            let swung = |j: i64| (t + j as f64 / fps, d.yaw + d.swing * (1.0 - eo3(j as f64 / steps as f64)));
            let yaw = if d.swing != 0.0 { compress(&(0..=steps).map(swung).collect::<Vec<_>>()) } else { vec![(t, d.yaw)] };
            kin.keyed.push(("yaw", yaw));
        }
        if let Some(o) = bob.filter(|o| wobble::held(w.start, w.voiced_end, o)) {
            let level_at = |t: f64| level(vocal_at(&all.vs, t, fps));
            let phase = h01(&[w.line, w.index, 59]);
            let got = wobble::keys(w.start, w.voiced_end, all.lands[k], leaving[k].hide - 1, fps, level_at, &o, phase);
            kin.wobble = got.map(|mut b| {
                b.amp = compress(&b.amp);
                b
            });
        }
        // written letter by letter over the note
        let reveal = (arrive.style == Style::Type || v.is_some_and(|v| v.get("reveal").is_some_and(truthy))).then(|| {
            let t = all.lands[k] as f64 / fps;
            [t, w.voiced_end.max(t + 1.0 / fps)]
        });
        specs.push(Spec {
            name: format!("{name}_{}", w.tag),
            text: w.text.clone(),
            lyric: [w.line, w.index],
            entry: sub,
            kinetic: kin,
            reveal,
            path: None,
            shot: None,
        });
    }
    let ids = |of: &[usize], flags: Option<&[bool]>| -> Vec<[i64; 2]> {
        of.iter().filter(|k| flags.is_none_or(|f| f[**k])).map(|k| [words[*k].line, words[*k].index]).collect()
    };
    let mut lines: Vec<i64> = words.iter().map(|w| w.line).collect();
    lines.sort_unstable();
    lines.dedup();
    let mut summary = Summary {
        words: specs.len(),
        lines,
        style: style.name(),
        layout: places.kind,
        skipped: ids(&out, None),
        first_frame: keep.iter().map(|k| all.lands[*k]).min(),
        last_frame: keep.iter().map(|k| all.lands[*k]).max(),
        cut_frame: cut,
        drip_from: t_drip.map(|t| rounded(t, 4)),
        rewind_from: t_rewind.map(|t| rounded(t, 4)),
        carried: ids(&keep, Some(&carried)),
        punch: ids(&keep, Some(&is_punch)),
        write: ids(&keep, Some(&is_write)),
        wobble: specs.iter().filter(|s| s.kinetic.wobble.is_some()).count(),
        ..Summary::default()
    };
    if let Some((o, center)) = &places.ring {
        for &k in &keep {
            let Some(r) = places.of[k].ring else { continue };
            let land = all.lands[k];
            match summary.rings.iter_mut().find(|s| s.ring == r.ring + 1) {
                Some(s) => {
                    s.words += 1;
                    s.first_frame = s.first_frame.min(land);
                }
                None => {
                    let (radius, turn) = (rounded(r.radius, 5), r.turn);
                    summary.rings.push(RingSummary { ring: r.ring + 1, words: 1, radius, turn, first_frame: land });
                }
            }
        }
        summary.rings.sort_by_key(|r| r.ring);
        if let ring::Center::Target(t) = &o.center {
            // a point of the scene: the build keys where it is, the words follow it
            summary.ring_track = Some((t.clone(), [off0[0] + center[0], off0[1] + center[1]]));
        }
    }
    Ok((specs, summary))
}

/// A line set again in every shot it is on screen in: each shot's block is the entry with that shot's overlay laid over it.
/// The words that are up at a cut come with it; only the last block leaves as the line does, the others hold to their shot's
/// end.
fn zones(entry: &Table, name: &str, lyr: &Table, tl: &Json, stage: &Stage) -> Result<(Vec<Spec>, Summary)> {
    let (fps, frame0) = (stage.fps, stage.frame0);
    let Some(zones) = lyr.get("zones").and_then(Value::as_table).filter(|z| !z.is_empty()) else {
        bail!("lyrics: zones is a table of `<shot> = {{overlay}}` tables");
    };
    let (Some(line), None) = (lyr.get("line"), lyr.get("lines")) else {
        bail!("lyrics: zones set one `line` shot by shot (not `lines`)");
    };
    if stage.shots.is_empty() {
        bail!("lyrics: zones need the project's [[shot]]s (the build gives the cut to the lyrics stage)");
    }
    let mut shots: Vec<&(String, f64, f64)> = stage.shots.iter().collect();
    shots.sort_by(|a, b| a.1.total_cmp(&b.1));
    for (z, over) in zones {
        if !shots.iter().any(|s| s.0 == *z) {
            let have: Vec<&str> = shots.iter().map(|s| s.0.as_str()).collect();
            bail!("lyrics: zones name the shot {}, which the project does not cut to (shots: {})", z.repr(), have.repr());
        }
        if !over.is_table() {
            bail!("lyrics: zone {} is a table of overrides", z.repr());
        }
    }
    let words = select(tl, lyr, fps)?;
    let t_from = lyr.get("from").map(|v| seconds(v, "from")).transpose()?;
    let first = t_from.map(|t| cut_frame(t, fps, frame0));
    let t_end = words.iter().map(|w| w.voiced_end).fold(f64::NEG_INFINITY, f64::max);
    let t_to = lyr.get("to").map_or(Ok(t_end), |v| seconds(v, "to"))?;
    let cut = cut_frame(t_to, fps, frame0);
    let lands: Vec<i64> = words.iter().map(|w| landing_frame(w.start, fps, first)).collect();
    let spans: Vec<(&str, i64, i64)> =
        shots.iter().map(|s| (s.0.as_str(), cut_frame(s.1, fps, frame0), cut_frame(s.2, fps, frame0))).collect();
    let blocks = plan_blocks(&lands, &vec![cut; words.len()], &spans, 2);
    let line = whole(line, "line")?;
    if blocks.is_empty() {
        bail!("lyrics: no word of line {line} is on screen in a shot of the cut");
    }
    let id = |k: usize| [words[k].line, words[k].index];
    let mut specs = Vec::new();
    let mut sum = Summary {
        lines: vec![line],
        skipped: split_words(&blocks, words.len()).into_iter().map(id).collect(),
        cut_frame: cut,
        ..Summary::default()
    };
    let less = |t: &Table, key: &str| -> Table {
        t.iter().filter(|(k, _)| *k != key).map(|(k, v)| (k.clone(), v.clone())).collect()
    };
    let mut base = entry.clone();
    base.insert("lyrics".into(), Value::Table(less(lyr, "zones")));
    for (i, b) in blocks.iter().enumerate() {
        let (a, z) = (b.words[0], b.words[b.words.len() - 1]);
        if z - a + 1 != b.words.len() {
            bail!("lyrics: the words on screen in shot {} are not a run of the line", b.shot.repr());
        }
        let Some((_, from, to)) = shots.iter().find(|s| s.0 == b.shot).copied() else { continue };
        let mut merged = deep_merge(&base, zones.get(b.shot).and_then(Value::as_table));
        let mut ml = merged.get("lyrics").and_then(Value::as_table).map(|l| less(l, "zones")).unwrap_or_default();
        ml.insert("from".into(), Value::Float(t_from.map_or(*from, |t| t.max(*from))));
        if i == 0 {
            // a word that began before its first shot lands there as usual
            ml.insert("carry".into(), "land".into());
        }
        if i + 1 < blocks.len() {
            ml.insert("to".into(), Value::Float(*to));
            ml.insert("leave".into(), "cut".into());
        } else {
            ml.insert("to".into(), Value::Float(t_to));
        }
        merged.insert("lyrics".into(), Value::Table(ml.clone()));
        let panel = stage.panel_of.map_or(Ok(stage.panel), |f| f(&merged))?;
        let on = Stage { panel, ..*stage };
        let (sub, s) = block(&merged, name, &ml, tl, &on, Block { only: Some(&b.words), ..Block::default() })?;
        specs.extend(sub.into_iter().map(|mut s| {
            s.name = format!("{}_{}", s.name, b.shot);
            s.shot = Some(b.shot.to_owned());
            s
        }));
        sum.words += s.words;
        sum.skipped.extend(s.skipped);
        sum.carried.extend(s.carried);
        sum.wobble += s.wobble;
        for (all, new) in [(&mut sum.punch, s.punch), (&mut sum.write, s.write)] {
            let new: Vec<_> = new.into_iter().filter(|x| !all.contains(x)).collect();
            all.extend(new);
        }
        let (words, shot) = ([words[a].index, words[z].index], b.shot.to_owned());
        let (style, layout, first_frame, last_frame) = (s.style, s.layout, s.first_frame, s.last_frame);
        sum.blocks.push(BlockSummary { shot, words, style, layout, first_frame, last_frame });
        sum.first_frame = [sum.first_frame, first_frame].into_iter().flatten().min();
        sum.last_frame = [sum.last_frame, last_frame].into_iter().flatten().max();
        sum.drip_from = s.drip_from.or(sum.drip_from);
        sum.rewind_from = s.rewind_from.or(sum.rewind_from);
    }
    (sum.style, sum.layout) = (sum.blocks[0].style, sum.blocks[0].layout);
    Ok((specs, sum))
}

/// The keys of one word. `leaving` says when it is gone, `tilt` the degrees it stands at.
#[allow(clippy::too_many_arguments)]
fn kinetic(
    all: &Common,
    w: &Word,
    k: usize,
    leaving: &Leaving,
    p: &Arrive,
    weight: Option<&Table>,
    tint: Option<&Table>,
    tilt: f64,
) -> Result<Kinetic> {
    let (fps, land, hide) = (all.fps, all.lands[k], leaving.hide);
    let last = hide - 1;
    let start = p.start(land, fps, all.first);
    let at = |c: i64| c as f64 / fps;
    let mut kin = Kinetic { show: Some((at(start), Some(at(hide)))), ..Kinetic::default() };

    // the arrival, a value a frame from its start: at the landing its clock reads its travel
    let mut span = match p.style {
        Style::Rise => p.span + 0.25,
        Style::Slide => p.slide.dur + 0.4,
        s => s.span(),
    };
    if p.alpha0 < 1.0 {
        span = span.max(p.alpha_frames / fps);
    }
    let settled = (land + (span * fps).ceil() as i64 + 1).min(hide - 1).max(land);
    let pre = p.travel();
    let sign = if p.jitter != 0.0 { 2.0 * h01(&[w.line, w.index, 21]) - 1.0 } else { 1.0 };
    let frames: Vec<[f64; 9]> = (start..=settled)
        .map(|c| {
            let mut ch = p.at((c - land) as f64 / fps + pre, fps);
            ch[DX] *= sign;
            if p.wobble != 0.0 && k % 2 == 0 {
                ch[ROT] = -ch[ROT];
            }
            ch
        })
        .collect();
    let mut arr: [Keys; 9] =
        std::array::from_fn(|i| frames.iter().enumerate().map(|(j, ch)| (at(start + j as i64), ch[i])).collect());

    // the held note's wow and flutter and the rewind, on top of the arrival
    let phase = 2.0 * PI * h01(&[w.line, w.index, 41]);
    let wow = all.wow.as_ref().filter(|o| tape::wow_held(w.start, w.voiced_end, o));
    if wow.is_some() || leaving.rewind.is_some() {
        let mut end = land;
        if let Some(o) = wow {
            end = end.max(last.min(((w.voiced_end + o.tail) * fps).ceil() as i64));
        }
        if leaving.rewind.is_some() {
            end = end.max(last);
        }
        let from = start.min(land);
        for ch in [DX, DY, DXP, SX, ROT, ALPHA] {
            arr[ch] = held(&arr[ch], from, end, fps, REST[ch]);
        }
        for c in land..=end {
            let (t, i) = (at(c), (c - from) as usize);
            if let Some(o) = wow {
                let a = tape::wow_at(t, w.start, w.voiced_end, o, phase);
                arr[DX][i].1 += a.dx;
                arr[DY][i].1 += a.dy;
                arr[ROT][i].1 += a.rot;
                arr[SX][i].1 *= 1.0 + a.sx;
            }
            if let Some(t0) = leaving.rewind.filter(|t0| t >= *t0) {
                let [dxp, sx, alpha] = tape::rewind_state((t - t0) / all.rewind.life, &all.rewind);
                arr[DXP][i].1 += dxp;
                arr[SX][i].1 *= sx;
                arr[ALPHA][i].1 *= alpha;
            }
        }
    }

    // when the word leaves its slot (the next word takes it, or its hold is over), and the frames of fade before that
    let mut exit = None;
    if let Some(rec) = &all.recycle {
        let fade = get(rec, "fade", 0.0)?;
        if fade > 0.0 {
            let next = (k + 1..all.lands.len()).find(|j| all.group[*j] == all.group[k]).map(|j| all.lands[j] as f64);
            let gap = get(rec, "gap", 0.0)?;
            let ends = [next.map(|n| n - gap), leaving.gone.map(|g| g as f64)];
            let end = ends.into_iter().flatten().fold(f64::INFINITY, f64::min);
            exit = end.is_finite().then_some((end / fps, fade, get(rec, "slide", 0.0)?));
        }
    }
    let frame_of = |t: f64| (t * fps).round_ties_even() as i64;
    if let Some((t_exp, fade, slide)) = exit.filter(|e| e.2 != 0.0) {
        // flung off sideways over the fade, faster and faster
        let c0 = ((t_exp * fps - fade).floor() as i64).max(land);
        let stood = held(&arr[DX], land, last, fps, 0.0);
        arr[DX].retain(|(t, _)| frame_of(*t) < c0);
        arr[DX].extend((c0..=last).map(|c| {
            let go = slide * pow(sstep(t_exp - fade / fps, t_exp, at(c)), 2.0);
            (at(c), stood[(c - land) as usize].1 + go)
        }));
    }
    if tilt != 0.0 {
        arr[ROT].iter_mut().for_each(|(_, v)| *v += tilt);
    }
    for (i, name) in CHANNELS.into_iter().enumerate() {
        if !constant(&arr[i], REST[i]) || (i == ROT && tilt != 0.0) {
            kin.keyed.push((name, compress(&arr[i])));
        }
    }
    if p.style == Style::Drop {
        kin.pivot = Some(Pivot::Bottom);
    }
    // opacity: the arrival's ramp times the fade before the next word takes the slot
    let mut op = std::mem::take(&mut arr[ALPHA]);
    if let Some((t_exp, fade, _)) = exit {
        let share = |t: f64| 1.0 - sstep(t_exp - fade / fps, t_exp - 0.5 / fps, t);
        let have: Vec<i64> = op.iter().map(|(t, _)| frame_of(*t)).collect();
        op.iter_mut().for_each(|(t, v)| *v *= share(*t));
        let c0 = ((t_exp * fps - fade).floor() as i64).max(land);
        op.extend((c0..=last).filter(|c| have.binary_search(c).is_err()).map(|c| (at(c), share(at(c)))));
        op.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    if !constant(&op, 1.0) {
        kin.keyed.push(("opacity", compress(&op)));
    }
    let over = |end: f64| land..=last.min((end * fps).ceil() as i64).max(land);
    if all.spread > 0.0 {
        // tracking grows while the note is held and relaxes after it
        let spread = |c: i64| (at(c), 1.0 + all.spread * spread_amount(w.start, w.voiced_end, at(c)));
        let keys: Keys = over(w.voiced_end + 8.0 * 0.13).map(spread).collect();
        if !constant(&keys, 1.0) {
            kin.keyed.push(("tracking", compress(&keys)));
        }
        kin.headroom = Some(all.spread * spread_max(w.start, w.voiced_end));
    }
    if let Some(t) = weight {
        // a stroke radius (em) from the word's level
        let (lo, hi, breath) = (get(t, "lo", 0.0)?, get(t, "hi", 0.03)?, get(t, "breath", BREATH)?);
        let heavy = |c: i64| (at(c), lo + (hi - lo) * weight_level(w, &all.vs, at(c), fps, breath));
        kin.keyed.push(("weight", compress(&over(w.voiced_end + HOLD_TAIL).map(heavy).collect::<Vec<_>>())));
    }
    if let Some(rc) = tint {
        let t0 = match rc.get("from") {
            None => all.t_last,
            Some(Value::String(s)) if s == "last" => all.t_last,
            Some(v) => seconds(v, "recolor from")?,
        };
        let run = get(rc, "over", 0.5)?;
        let smooth = match rc.get("ease").map_or(Some("smooth"), Value::as_str) {
            Some("smooth") => true,
            Some("linear") => false,
            _ => bail!("lyrics: recolor ease is 'smooth' or 'linear'"),
        };
        // 0 until then, then the ramp: a word that is gone by then never changes
        let end = (((t0 + run) * fps).ceil() as i64).max(land).min(last.max(land));
        let mixed = |c: i64| {
            let x = if run > 0.0 { (at(c) - t0) / run } else { 1.0 };
            (at(c), if smooth { sstep(0.0, 1.0, x) } else { x.clamp(0.0, 1.0) })
        };
        let keys = compress(&(land..=end).map(mixed).collect::<Vec<_>>());
        kin.tint = Some(Tint { color: rc["color"].clone(), keys });
    }
    if let Some(t) = leaving.drip {
        let none = Table::new();
        let d = all.drip.as_deref().unwrap_or(&none);
        let seed = 1 + (1000 * w.line + w.index).rem_euclid(997);
        let (g, stretch, life) = (get(d, "g", 2600.0)?, get(d, "stretch", 3.2)?, get(d, "life", 0.55)?);
        kin.drip = Some(Drip { t, g, stretch, life, seed });
    }
    Ok(kin)
}

/// A key on every frame from `a` to `b` of keys on whole frames: the last one's value is held.
fn held(keys: &[(f64, f64)], a: i64, b: i64, fps: f64, rest: f64) -> Keys {
    let mut keys = keys.iter().map(|(t, v)| ((t * fps).round_ties_even() as i64, *v)).peekable();
    let mut now = rest;
    let mut out = Vec::with_capacity((b - a + 1).max(0) as usize);
    for c in a..=b {
        while let Some((_, v)) = keys.next_if(|(f, _)| *f <= c) {
            now = v;
        }
        out.push((c as f64 / fps, now));
    }
    out
}
