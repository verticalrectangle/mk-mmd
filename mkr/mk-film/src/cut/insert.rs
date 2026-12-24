//! `[[insert]]`: another picture inside the host shot's, in a thought bubble, half the frame, a round window or an
//! opening of the scene. What each is asked, checked and timed, and what it shows on a frame. Grade A.

use super::Cut;
use super::portal::{self, Portal, PortalKind};
use super::quad::Quad;
use super::spec::*;
use anyhow::{Result, anyhow, bail};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{Repr, float};
use mk_base::table::{self, Table};
use mk_base::tween::{self, Ease};
use serde::Serialize;
use toml::Value;

/// The fewest frames a window, a pop or an opening may take.
pub(crate) const MIN_WINDOW: i64 = 2;
const SHAPES: [&str; 4] = ["thought", "split", "iris", "quad"];
const SIDES: [&str; 4] = ["left", "right", "top", "bottom"];

/// One insert placed on the cut: on frames `f0 .. f1` of its `host` shot.
#[derive(Clone, Debug, Serialize)]
pub struct Insert {
    pub index: usize,
    /// Clip seconds.
    pub from: f64,
    pub to: f64,
    pub f0: i64,
    pub f1: i64,
    pub host: String,
    #[serde(flatten)]
    pub shape: Shape,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "shape", rename_all = "lowercase")]
pub enum Shape {
    Thought(Box<Thought>),
    Split(Box<Split>),
    Iris(Box<Iris>),
    Quad(Box<Quad>),
}

#[derive(Clone, Debug, Serialize)]
pub struct Thought {
    pub shot: String,
    /// The point of the scene it is thought from, and the metres its first circle keeps off it.
    pub anchor: String,
    pub radius: f64,
    #[serde(flatten)]
    pub place: Place,
    pub outline: Ring,
    pub pop: Pop,
    pub out: &'static str,
    pub expand: Expand,
    #[serde(serialize_with = "as_map")]
    pub aspect: Named<PlaceOver>,
    pub n_in: i64,
    pub n_exit: i64,
}

/// A bubble's height and its place off the anchor (frame heights), and how much wider than tall it is.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Place {
    pub size: f64,
    pub offset: [f64; 2],
    pub ratio: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PlaceOver {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Pop {
    pub dur: f64,
    pub overshoot: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Expand {
    pub dur: f64,
    pub turn: f64,
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
}

/// The frame split in two, the inner half (a shot or a video) sliding in, trading sides and sliding out.
#[derive(Clone, Debug, Serialize)]
pub struct Split {
    pub shot: Option<String>,
    pub clip: Option<Video>,
    pub side: Option<&'static str>,
    pub share: f64,
    pub focus: Focus,
    pub divider: Option<Ring>,
    #[serde(rename = "in")]
    pub slide_in: f64,
    #[serde(rename = "out")]
    pub slide_out: f64,
    #[serde(serialize_with = "as_map")]
    pub aspect: Named<SplitOver>,
    /// The clip seconds of its swaps, and the frames they land on.
    pub swap: Vec<f64>,
    pub n_in: i64,
    pub n_exit: i64,
    pub swaps: Vec<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Focus {
    pub host: [f64; 2],
    pub inner: [f64; 2],
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct FocusOver {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SplitOver {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focus: Option<FocusOver>,
}

/// A video shown in a shape, and how it plays.
#[derive(Clone, Debug, Serialize)]
pub struct Video {
    pub src: String,
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub loops: bool,
    pub fit: &'static str,
    pub mirror: bool,
    pub back: Rgb,
}

/// A round window that opens from its anchor, holds, and closes or grows until its picture is the frame.
#[derive(Clone, Debug, Serialize)]
pub struct Iris {
    pub shot: Option<String>,
    pub clip: Option<Video>,
    pub anchor: String,
    #[serde(flatten)]
    pub rest: Extent,
    pub open: Timing,
    pub out: &'static str,
    pub expand: Timing,
    pub ring: Option<Portal>,
    pub rim: Option<Rim>,
    pub edge: Option<Ring>,
    #[serde(serialize_with = "as_map")]
    pub aspect: Named<Extent>,
    pub n_in: i64,
    pub n_exit: i64,
}

/// A circle's size at rest: metres at the anchor's depth, or its diameter as a share of the frame's short side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Extent {
    pub radius: Option<f64>,
    pub size: Option<f64>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Timing {
    pub dur: f64,
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
}

/// The glass round an iris: the share of the radius it darkens over, how dark, its light and its colour fringe (px at
/// 1080 on the short side).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Rim {
    pub width: f64,
    pub dark: f64,
    pub glint: f64,
    pub fringe: f64,
    pub color: Rgb,
    pub light: Rgb,
}

/// What an insert is placed against.
pub(crate) struct Host<'a> {
    pub f0: i64,
    pub f1: i64,
    pub fps: f64,
    pub frame0: i64,
    pub cuts: &'a [Cut],
}

impl Host<'_> {
    /// That the shot starting on the window's end is the insert's own (it grows into it).
    pub(crate) fn lands_on(&self, shot: &str, what: &str, out: &str, verb: &str) -> Result<()> {
        let next = self.cuts.iter().find(|c| c.from == self.f1);
        if next.is_some_and(|c| c.name == shot) {
            return Ok(());
        }
        let got = next.map_or("no shot starts there".to_owned(), |c| c.name.repr());
        bail!("{what}: out = '{out}' {verb} the shot that starts at `to` ({got}), so `shot` must be that shot, not {}", shot.repr())
    }
}

/// An insert's table, its kind and its window (`INSERT from-to`).
pub(crate) fn shape_of<'a>(spec: &'a Value) -> Result<(Table<'a>, &'static str)> {
    let Value::Table(tab) = spec else { bail!("insert {}: expected a table", spec.repr()) };
    let say = |k: &str| tab.get(k).map_or("None".to_owned(), super::transition::plain);
    let t = Table::new(tab, format!("insert {}-{}", say("from"), say("to")));
    let shape = word(&t, "shape", "thought", &SHAPES, "")?;
    Ok((t, shape))
}

pub(crate) fn window(t: &Table) -> Result<(f64, f64)> {
    let (from, to) = (t.f64_req("from")?, t.f64_req("to")?);
    if to <= from {
        return Err(t.fail("`to` must come after `from`"));
    }
    Ok((from, to))
}

pub(crate) fn needs(t: &Table, keys: &[&str]) -> Result<()> {
    keys.iter().find(|k| !t.has(k)).map_or(Ok(()), |k| Err(t.fail(format_args!("needs `{k}`"))))
}

fn aspects<'a>(t: &Table<'a>) -> Result<Vec<(&'a String, Table<'a>)>> {
    let Some(v) = t.get("aspect") else { return Ok(Vec::new()) };
    let Value::Table(tab) = v else { return Err(t.fail(format_args!("aspect = {}: expected a table of outputs", v.repr()))) };
    tab.iter()
        .map(|(name, over)| match over {
            Value::Table(o) => Ok((name, Table::new(o, format!("{}: aspect.{name}", t.what())))),
            v => Err(t.fail(format_args!("aspect.{name} = {}: expected a table", v.repr()))),
        })
        .collect()
}

fn whether(tab: &Table, key: &str) -> Result<bool, ()> {
    tab.get(key).map_or(Ok(false), |v| v.as_bool().ok_or(()))
}

/// A shape's video: a file or an asset's slug, or a table of how it plays.
fn video(v: &Value, pal: &Palette, what: &str) -> Result<Video> {
    let empty = toml::Table::new();
    let (tab, src) = match v {
        Value::String(s) => (&empty, Some(s.as_str())),
        Value::Table(tab) => (tab, tab.get("src").and_then(Value::as_str)),
        _ => (&empty, None),
    };
    let Some(src) = src.filter(|s| !s.is_empty()) else {
        bail!("{what}: clip = {}: expected a video (a file or an asset slug) or {{src, in, rate, loop, fit, mirror, back}}", v.repr());
    };
    let t = Table::new(tab, format!("{what}: clip"));
    t.only_sorted(&["src", "in", "rate", "loop", "fit", "mirror", "back"])?;
    let back = rgb_or(&t, "back", "base", pal, format_args!("{what}: clip.back"))?;
    let (start, rate) = (t.f64("in", 0.0)?, t.f64("rate", 1.0)?);
    if start < 0.0 {
        bail!("{what}: clip.in = {}: seconds into the video, not negative", float(start));
    }
    if !(0.0..=16.0).contains(&rate) {
        bail!("{what}: clip.rate = {}: the playback speed, 0 (a still) .. 16", float(rate));
    }
    let (Ok(loops), Ok(mirror)) = (whether(&t, "loop"), whether(&t, "mirror")) else {
        bail!("{what}: clip.loop and clip.mirror are true or false");
    };
    let fits = ["cover", "contain"];
    let fit = match t.get("fit") {
        None => "cover",
        Some(v) => v.as_str().and_then(|s| fits.into_iter().find(|f| *f == s)).ok_or_else(|| {
            anyhow!("{what}: clip.fit = {}, expected one of {}", v.repr(), one_of(&fits))
        })?,
    };
    Ok(Video { src: src.to_owned(), start, rate, loops, fit, mirror, back })
}

fn picture(t: &Table, pal: &Palette) -> Result<(Option<String>, Option<Video>)> {
    Ok((
        t.get("shot").map(super::transition::plain),
        t.get("clip").map(|v| video(v, pal, t.what())).transpose()?,
    ))
}

// ================================================================================================= a thought
impl Thought {
    pub(crate) fn read(t: &Table, pal: &Palette) -> Result<(f64, f64, Thought)> {
        let what = t.what().to_owned();
        t.only_sorted(&[
            "from", "to", "shot", "shape", "anchor", "radius", "size", "offset", "ratio", "outline", "pop", "out", "expand",
            "aspect",
        ])?;
        needs(t, &["from", "to", "shot", "anchor"])?;
        let outline = match t.get("outline") {
            Some(v) => ring(v, pal, &format!("{what}: outline"), 5.0)?,
            None => Ring { color: named("text", pal, format_args!("{what}: outline.color"))?, width: 5.0 },
        };
        let place = Place {
            size: t.f64("size", 0.34)?,
            offset: t.get("offset").map_or(Ok([0.12, -0.30]), |v| pair(v, "offset"))?,
            ratio: t.f64("ratio", 1.35)?,
        };
        let radius = t.f64("radius", 0.11)?;
        let (from, to) = window(t)?;
        if !(place.size > 0.0 && place.size <= 1.0) {
            return Err(t.fail(format_args!("size = {}: expected a fraction of the frame height in (0, 1]", float(place.size))));
        }
        if radius < 0.0 {
            return Err(t.fail(format_args!("radius = {}: expected metres, not negative", float(radius))));
        }
        if place.ratio <= 0.0 {
            return Err(t.fail("ratio must be positive"));
        }
        let none = toml::Table::new();
        let part = |key: &str, form: &str| match t.get(key) {
            None => Ok(Table::new(&none, format!("{what}: {key}"))),
            Some(Value::Table(p)) => Ok(Table::new(p, format!("{what}: {key}"))),
            Some(v) => Err(t.fail(format_args!("{key} = {}: expected {form}", v.repr()))),
        };
        let p = part("pop", "{dur, overshoot}")?;
        p.only_sorted(&["dur", "overshoot"])?;
        let pop = Pop { dur: p.f64("dur", 0.3)?, overshoot: p.f64("overshoot", 0.12)? };
        if pop.dur <= 0.0 || pop.overshoot < 0.0 {
            return Err(t.fail("pop.dur must be positive and pop.overshoot not negative"));
        }
        let out = match t.get("out") {
            None => "pop",
            Some(Value::String(s)) if s == "pop" => "pop",
            Some(Value::String(s)) if s == "expand" => "expand",
            Some(v) => return Err(t.fail(format_args!("out = {}, expected 'pop' or 'expand'", v.repr()))),
        };
        let e = part("expand", "{dur, turn, ease}")?;
        e.only_sorted(&["dur", "turn", "ease"])?;
        if !e.tab().is_empty() && out != "expand" {
            return Err(t.fail("`expand` only applies to out = 'expand'"));
        }
        let bad = || t.fail(format_args!("expand.dur must be positive and expand.ease one of {}", one_of(&tween::EASES)));
        let expand = Expand { dur: e.f64("dur", 0.4)?, turn: e.f64("turn", 0.0)?, ease: ease(e.get("ease"), "in", |_| bad())? };
        if expand.dur <= 0.0 {
            return Err(bad());
        }
        let mut aspect = Named::new();
        for (name, over) in aspects(t)? {
            over.only_sorted(&["size", "offset", "ratio"])?;
            let offset = over.get("offset").map(|v| pair(v, format_args!("aspect.{name}.offset"))).transpose()?;
            aspect.push((name.clone(), PlaceOver { size: over.f64_opt("size")?, offset, ratio: over.f64_opt("ratio")? }));
        }
        let shot = super::transition::plain(t.need("shot")?);
        let anchor = super::transition::plain(t.need("anchor")?);
        Ok((from, to, Thought { shot, anchor, radius, place, outline, pop, out, expand, aspect, n_in: 0, n_exit: 0 }))
    }

    pub(crate) fn place(&mut self, what: &str, h: &Host) -> Result<()> {
        self.n_in = frames(self.pop.dur, h.fps).max(MIN_WINDOW);
        self.n_exit = self.n_in;
        if self.out == "expand" {
            h.lands_on(&self.shot, what, "expand", "grows into")?;
            self.n_exit = frames(self.expand.dur, h.fps).max(MIN_WINDOW);
        }
        if self.n_in + self.n_exit > h.f1 - h.f0 {
            bail!("{what}: {} frames are too few for a {}-frame pop and a {}-frame exit", h.f1 - h.f0, self.n_in, self.n_exit);
        }
        Ok(())
    }

    /// Its place in one output.
    pub fn place_in(&self, output: &str) -> Place {
        let p = self.place;
        match find(&self.aspect, output) {
            None => p,
            Some(o) => {
                Place { size: o.size.unwrap_or(p.size), offset: o.offset.unwrap_or(p.offset), ratio: o.ratio.unwrap_or(p.ratio) }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    None,
    In,
    Hold,
    Out,
    Expand,
}

/// A bubble on a frame: its scale and its three circles' (1 at rest, over 1 in the overshoot; the first the one nearest
/// the anchor), and how far an expanding one has grown.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Bubble {
    pub phase: Phase,
    pub bubble: f64,
    pub dots: [f64; 3],
    pub p: f64,
}

/// The circles pop one after another, then the bubble: where each starts, as shares of the pop.
const DOT_STARTS: [f64; 3] = [0.0, 0.14, 0.28];
const DOT_SPAN: f64 = 0.30;
const BUBBLE_START: f64 = 0.45;
/// An expanding bubble has lost its circles by this share of its growth.
const DOTS_GONE: f64 = 0.35;

/// The scales of the circles and of the shape at pop progress `u`.
pub fn pop_scales(u: f64, overshoot: f64) -> Result<([f64; 3], f64)> {
    let c = tween::back_coeff(overshoot)?;
    Ok((
        DOT_STARTS.map(|s| tween::pop(tween::stagger(u, s, DOT_SPAN), c)),
        tween::pop(tween::stagger(u, BUBBLE_START, 1.0 - BUBBLE_START), c),
    ))
}

impl Insert {
    /// Whether the eyes round its ring are jolted by a lane of the hits file.
    pub fn on_a_lane(&self) -> bool {
        let Shape::Iris(s) = &self.shape else { return false };
        matches!(s.ring.as_ref().map(|r| &r.kind), Some(PortalKind::Plate { face: Some(f), .. }) if f.lane.is_some())
    }

    /// The shot inside its shape (a video's has none).
    pub fn shot(&self) -> Option<&str> {
        match &self.shape {
            Shape::Thought(s) => Some(&s.shot),
            Shape::Split(s) => s.shot.as_deref(),
            Shape::Iris(s) => s.shot.as_deref(),
            Shape::Quad(s) => Some(&s.shot),
        }
    }

    pub fn clip(&self) -> Option<&Video> {
        match &self.shape {
            Shape::Split(s) => s.clip.as_ref(),
            Shape::Iris(s) => s.clip.as_ref(),
            _ => None,
        }
    }

    pub fn holds(&self, frame: i64) -> bool {
        self.f0 <= frame && frame < self.f1
    }

    /// Frames since it began and until its last.
    fn sides(&self, frame: i64) -> Option<(i64, i64)> {
        self.holds(frame).then_some((frame - self.f0, self.f1 - 1 - frame))
    }

    pub fn bubble(&self, frame: i64) -> Result<Option<Bubble>> {
        let Shape::Thought(s) = &self.shape else { return Ok(None) };
        let still = |phase, b: f64| Bubble { phase, bubble: b, dots: [b; 3], p: 0.0 };
        let Some((i, j)) = self.sides(frame) else { return Ok(Some(still(Phase::None, 0.0))) };
        let popping = |phase, u: f64| -> Result<Bubble> {
            let (dots, bubble) = pop_scales(u, s.pop.overshoot)?;
            Ok(Bubble { phase, bubble, dots, p: 0.0 })
        };
        Ok(Some(if i < s.n_in {
            popping(Phase::In, (i + 1) as f64 / s.n_in as f64)?
        } else if j >= s.n_exit {
            still(Phase::Hold, 1.0)
        } else if s.out == "pop" {
            popping(Phase::Out, j as f64 / s.n_exit as f64)?
        } else {
            let e = s.expand.ease.at((s.n_exit - 1 - j) as f64 / (s.n_exit - 1) as f64);
            let (dots, _) = pop_scales(tween::clamp01(1.0 - e / DOTS_GONE), s.pop.overshoot)?;
            Bubble { phase: Phase::Expand, bubble: 1.0, dots, p: e }
        }))
    }

    pub fn halves(&self, frame: i64) -> Option<Halves> {
        let Shape::Split(s) = &self.shape else { return None };
        let Some((i, j)) = self.sides(frame) else {
            return Some(Halves { phase: Phase::None, u: 0.0, swaps: 0, q: 0.0 });
        };
        let (n_in, n_out) = (s.n_in, s.n_exit);
        let (phase, u) = if i < n_in {
            (Phase::In, Ease::Out.at((i + 1) as f64 / (n_in + 1) as f64))
        } else if j < n_out {
            (Phase::Out, 1.0 - Ease::In.at((n_out - j) as f64 / (n_out + 1) as f64))
        } else {
            (Phase::Hold, 1.0)
        };
        let under_way = s.swaps.iter().rev().find(|fs| **fs - n_in <= frame && frame < **fs);
        let q = under_way.map_or(0.0, |fs| Ease::InOut.at((frame - fs + n_in + 1) as f64 / (n_in + 1) as f64));
        Some(Halves { phase, u, swaps: s.swaps.iter().filter(|fs| **fs <= frame).count(), q })
    }

    /// An iris on frame time `frame` (fractions allowed: eyes on its ring look at where it was).
    pub fn opening(&self, frame: f64) -> Option<Opening> {
        let Shape::Iris(s) = &self.shape else { return None };
        let (i, j) = (frame - self.f0 as f64, (self.f1 - 1) as f64 - frame);
        if !(i >= 0.0 && i < (self.f1 - self.f0) as f64) {
            return Some(Opening { phase: Phase::None, open: 0.0, p: 0.0 });
        }
        let (n_in, n_exit) = (s.n_in as f64, s.n_exit as f64);
        Some(if i < n_in {
            Opening { phase: Phase::In, open: s.open.ease.at((i + 1.0) / n_in), p: 0.0 }
        } else if j >= n_exit {
            Opening { phase: Phase::Hold, open: 1.0, p: 0.0 }
        } else if s.out == "close" {
            Opening { phase: Phase::Out, open: s.open.ease.at((j + 1.0) / n_exit), p: 0.0 }
        } else {
            Opening { phase: Phase::Expand, open: 1.0, p: s.expand.ease.at((n_exit - j) / n_exit) }
        })
    }
}

// ================================================================================================= a split
/// How far a split's inner half is in, how many swaps have landed and the progress of one under way.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Halves {
    pub phase: Phase,
    pub u: f64,
    pub swaps: usize,
    pub q: f64,
}

/// A split's layout in one output.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Layout {
    pub side: &'static str,
    pub share: f64,
    pub focus: Focus,
}

/// A panel of a split along its axis: the host's picture or the inner one, from `start` px, `size` px long.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Panel {
    pub host: bool,
    pub start: f64,
    pub size: f64,
}

fn side(v: &Value, what: &str) -> Result<&'static str> {
    v.as_str().and_then(|s| SIDES.into_iter().find(|x| *x == s)).ok_or_else(|| {
        anyhow!("{what}: side = {}, expected one of {} (where the inner half sits)", v.repr(), one_of(&SIDES))
    })
}

fn share(v: &Value, what: &str) -> Result<f64> {
    table::number(v, "").ok().filter(|s| *s > 0.0 && *s < 1.0).ok_or_else(|| {
        anyhow!("{what}: share = {}: expected the inner half's share of the frame, in (0, 1)", v.repr())
    })
}

fn focus(v: &Value, what: &str) -> Result<FocusOver> {
    let Value::Table(tab) = v else {
        bail!("{what}: focus = {}: expected {{host = [x, y], inner = [x, y]}} (frame fractions)", v.repr());
    };
    let t = Table::new(tab, format!("{what}: focus"));
    t.only_sorted(&["host", "inner"])?;
    let at = |k: &str| t.get(k).map(|v| fractions(v, format_args!("{what}: focus.{k}"))).transpose();
    Ok(FocusOver { host: at("host")?, inner: at("inner")? })
}

impl Focus {
    fn over(self, o: FocusOver) -> Focus {
        Focus { host: o.host.unwrap_or(self.host), inner: o.inner.unwrap_or(self.inner) }
    }
}

impl Split {
    pub(crate) fn read(t: &Table, pal: &Palette) -> Result<(f64, f64, Split)> {
        let what = t.what();
        t.only_sorted(&[
            "from", "to", "shot", "clip", "shape", "side", "share", "focus", "divider", "in", "out", "swap", "aspect",
        ])?;
        needs(t, &["from", "to"])?;
        if t.has("shot") == t.has("clip") {
            return Err(t.fail(
                "a split needs exactly one of `shot` (the [[shot]] in its inner half) and `clip` (a video there)",
            ));
        }
        let (shot, clip) = picture(t, pal)?;
        let side_ = t.get("side").map(|v| side(v, what)).transpose()?;
        let share_ = t.get("share").map_or(Ok(0.5), |v| share(v, what))?;
        let mid = Focus { host: [0.5, 0.5], inner: [0.5, 0.5] };
        let focus_ = t.get("focus").map(|v| focus(v, what)).transpose()?.map_or(mid, |o| mid.over(o));
        let divider = ring_opt(t, "divider", pal, 6.0)?;
        let (slide_in, slide_out) = (t.f64("in", 0.3)?, t.f64("out", 0.3)?);
        let (from, to) = window(t)?;
        if slide_in < 0.0 || slide_out < 0.0 {
            return Err(t.fail(format_args!(
                "in = {}, out = {}: the seconds the inner half slides in and out, 0 (a cut) or more",
                float(slide_in),
                float(slide_out)
            )));
        }
        let mut swap = match t.get("swap") {
            None => Vec::new(),
            Some(v @ (Value::Integer(_) | Value::Float(_))) => vec![table::number(v, "")?],
            Some(v) => v
                .as_array()
                .and_then(|a| a.iter().map(|x| table::number(x, "").ok()).collect())
                .ok_or_else(|| t.fail(format_args!("swap = {}: expected clip seconds, a list or one", v.repr())))?,
        };
        swap.sort_by(f64::total_cmp);
        if let Some(s) = swap.iter().find(|s| !(from < **s && **s < to)) {
            return Err(t.fail(format_args!(
                "swap at {} s: expected clip seconds inside the window ({} .. {})",
                float(*s),
                float(from),
                float(to)
            )));
        }
        let mut aspect = Named::new();
        for (name, over) in aspects(t)? {
            over.only_sorted(&["side", "share", "focus"])?;
            let here = over.what();
            aspect.push((
                name.clone(),
                SplitOver {
                    side: over.get("side").map(|v| side(v, here)).transpose()?,
                    share: over.get("share").map(|v| share(v, here)).transpose()?,
                    focus: over.get("focus").map(|v| focus(v, here)).transpose()?,
                },
            ));
        }
        let split = Split {
            shot,
            clip,
            side: side_,
            share: share_,
            focus: focus_,
            divider,
            slide_in,
            slide_out,
            aspect,
            swap,
            n_in: 0,
            n_exit: 0,
            swaps: Vec::new(),
        };
        Ok((from, to, split))
    }

    /// The slides in frames, and the frames the swaps land on. A swap slides as long as the slide in, from the frame the
    /// inner half is in at the earliest, and lands before the half starts to slide out.
    pub(crate) fn place(&mut self, what: &str, h: &Host) -> Result<()> {
        let slide = |s: f64| if s <= 0.0 { 0 } else { frames(s, h.fps).max(1) };
        let (n_in, n_exit) = (slide(self.slide_in), slide(self.slide_out));
        if n_in + n_exit > h.f1 - h.f0 {
            bail!("{what}: {} frames are too few for a {n_in}-frame slide in and a {n_exit}-frame slide out", h.f1 - h.f0);
        }
        let latest = (h.f1 - n_exit).min(h.f1 - 1);
        let (mut free, mut prev) = (h.f0 + n_in, None::<(f64, i64)>);
        for &t in &self.swap {
            let fs = frame_of(t, h.fps, h.frame0);
            if fs - n_in < free || fs <= h.f0 || prev.is_some_and(|p| fs <= p.1) {
                let after = prev.map_or(format!("the slide in (the inner half is in on frame {free})"), |p| {
                    format!("the swap at {} s", float(p.0))
                });
                bail!(
                    "{what}: the swap at {} s (landing on frame {fs} after a {n_in}-frame slide) comes too soon after {after}",
                    float(t)
                );
            }
            if fs > latest {
                bail!(
                    "{what}: the swap at {} s lands on frame {fs}, too late: a swap must land by frame {latest}, before the \
                     inner half slides out",
                    float(t)
                );
            }
            self.swaps.push(fs);
            (free, prev) = (fs, Some((t, fs)));
        }
        (self.n_in, self.n_exit) = (n_in, n_exit);
        Ok(())
    }

    /// Its layout in one output of `size`: with no side given the inner half is on the right, at the bottom of a frame
    /// taller than wide.
    pub fn layout_in(&self, output: &str, size: [u32; 2]) -> Layout {
        let over = find(&self.aspect, output);
        let side = over.and_then(|o| o.side).or(self.side);
        Layout {
            side: side.unwrap_or(if size[1] > size[0] { "bottom" } else { "right" }),
            share: over.and_then(|o| o.share).unwrap_or(self.share),
            focus: over.and_then(|o| o.focus).map_or(self.focus, |f| self.focus.over(f)),
        }
    }
}

impl Halves {
    /// The panels along the split's axis, `length` px, in order: they tile the frame and may run past it. The inner half
    /// comes in from its `side` and moves on the same way when the halves trade places, as a carousel.
    pub fn panels(&self, share: f64, length: f64, side: &str) -> Vec<Panel> {
        let (l, u, q, odd) = (length, self.u, self.q, self.swaps % 2 == 1);
        let a = share * l;
        let b = l - a;
        let (host, inner) = (
            |start, size| Panel { host: true, start, size },
            |start, size| Panel { host: false, start, size },
        );
        let mut out = match (q > 0.0, odd) {
            (true, false) => vec![host(-q * b, b), inner(b - q * b, a), host(l - q * b, b)],
            (true, true) => vec![inner(-q * a, a), host(a - q * a, b), inner(l - q * a, a)],
            (false, false) => vec![host(0.0, l - a * u), inner(l - a * u, a)],
            (false, true) => vec![inner(-a * (1.0 - u), a), host(a * u, l - a * u)],
        };
        if side == "left" || side == "top" {
            out.reverse();
            for p in &mut out {
                p.start = l - p.start - p.size;
            }
        }
        out
    }
}

/// Where a picture `length` long starts along the axis in a panel: its point `focus` mid-panel, as near as it can be
/// while the picture covers the panel (cropped, never squeezed).
pub fn panel_offset(p: Panel, focus: f64, length: f64) -> f64 {
    p.start + (p.size / 2.0 - focus * length).max(p.size - length).min(0.0)
}

/// Where the divider lines run: the seams between a host panel and an inner one inside the frame.
pub fn split_dividers(panels: &[Panel], length: f64) -> impl Iterator<Item = f64> {
    panels.windows(2).filter(move |w| w[0].host != w[1].host && w[1].start > 0.0 && w[1].start < length).map(|w| w[1].start)
}

// ================================================================================================= an iris
/// An iris on a frame: its radius as a share of the rest radius, and how far an expanding one has grown (1: its
/// picture is the frame).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Opening {
    pub phase: Phase,
    pub open: f64,
    pub p: f64,
}

/// Where an iris stands: its circle in px, the scale `k` and the middle `at` of the picture inside it, its glint.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Circle {
    pub centre: [f64; 2],
    pub radius: f64,
    pub k: f64,
    pub at: [f64; 2],
    pub glint: f64,
    pub p: f64,
}

/// How much more than the circle its picture covers.
const COVER: f64 = 1.04;
const FILL_MARGIN: f64 = 1.02;
const MIN_RADIUS: f64 = 0.5;

fn extent(t: &Table) -> Result<Extent> {
    let what = t.what();
    if t.has("radius") && t.has("size") {
        return Err(t.fail(
            "radius and size together: give one (radius: metres at the anchor's depth; size: the diameter as a share of the \
             frame's short side)",
        ));
    }
    if let Some(v) = t.get("radius") {
        let r = table::number(v, format_args!("{what}: radius"))?;
        if r <= 0.0 {
            bail!("{what}: radius = {}: expected metres, positive", float(r));
        }
        return Ok(Extent { radius: Some(r), size: None });
    }
    let s = t.get("size").map_or(Ok(0.3), |v| table::number(v, format_args!("{what}: size")))?;
    if !(s > 0.0 && s <= 1.0) {
        bail!("{what}: size = {}: expected the diameter as a share of the frame's short side, in (0, 1]", float(s));
    }
    Ok(Extent { radius: None, size: Some(s) })
}

fn timing(t: &Table, key: &str, dur: f64, how: &str, zero: bool) -> Result<Timing> {
    let what = format!("{}: {key}", t.what());
    let none = toml::Table::new();
    let tab = match t.get(key) {
        None => &none,
        Some(Value::Table(tab)) => tab,
        Some(v) => bail!("{what} = {}: expected {{dur, ease}}", v.repr()),
    };
    let p = Table::new(tab, what.as_str());
    p.only_sorted(&["dur", "ease"])?;
    let dur = p.get("dur").map_or(Ok(dur), |v| table::number(v, format_args!("{what}.dur")))?;
    if dur < 0.0 || (dur == 0.0 && !zero) {
        bail!("{what}.dur = {}: expected seconds, {}", float(dur), if zero { "0 or more" } else { "positive" });
    }
    let ease = ease(p.get("ease"), how, |got| anyhow!("{what}.ease = {got}, expected one of {}", one_of(&tween::EASES)))?;
    Ok(Timing { dur, ease })
}

fn rim(t: &Table, pal: &Palette, [width, dark, glint, fringe]: [f64; 4]) -> Result<Option<Rim>> {
    let what = t.what();
    let none = toml::Table::new();
    let tab = match t.get("rim") {
        None => &none,
        Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Table(tab)) => tab,
        Some(v) => bail!("{what}: rim = {}: expected {{width, dark, color, glint, fringe}} or false", v.repr()),
    };
    let r = Table::new(tab, format!("{what}: rim"));
    r.only_sorted(&["width", "dark", "color", "glint", "fringe"])?;
    let num = |k: &str, d: f64| r.get(k).map_or(Ok(d), |v| table::number(v, format_args!("{what}: rim.{k}")));
    let (width, dark, glint, fringe) = (num("width", width)?, num("dark", dark)?, num("glint", glint)?, num("fringe", fringe)?);
    if !(width > 0.0 && width < 1.0) {
        bail!("{what}: rim.width = {}: expected the vignette's share of the radius, in (0, 1)", float(width));
    }
    for (k, v) in [("dark", dark), ("glint", glint)] {
        if !(0.0..=1.0).contains(&v) {
            bail!("{what}: rim.{k} = {}: expected 0..1", float(v));
        }
    }
    if !(0.0..=32.0).contains(&fringe) {
        bail!("{what}: rim.fringe = {}: expected px at 1080 on the short side, 0..32", float(fringe));
    }
    let color = rgb_or(&r, "color", palette::darkest(pal)?, pal, format_args!("{what}: rim.color"))?;
    let light = named(lightest(pal)?, pal, format_args!("{what}: rim"))?;
    Ok(Some(Rim { width, dark, glint, fringe, color, light }))
}

impl Iris {
    pub(crate) fn read(t: &Table, pal: &Palette) -> Result<(f64, f64, Iris)> {
        t.only_sorted(&[
            "from", "to", "shot", "clip", "shape", "anchor", "radius", "size", "open", "out", "expand", "rim", "edge", "ring",
            "aspect",
        ])?;
        needs(t, &["from", "to", "anchor"])?;
        if t.has("shot") == t.has("clip") {
            return Err(t.fail("an iris needs exactly one of `shot` (the [[shot]] inside it) and `clip` (a video there)"));
        }
        let anchor = t.need("anchor")?;
        let Some(anchor) = anchor.as_str().filter(|a| !a.trim().is_empty()) else {
            return Err(t.fail(format_args!(
                "anchor = {}: expected a `mk q` expression such as 'obj(\"toy_eyehole\").loc'",
                anchor.repr()
            )));
        };
        let (shot, clip) = picture(t, pal)?;
        let rest = extent(t)?;
        let open = timing(t, "open", 0.25, "out", true)?;
        let (from, to) = window(t)?;
        let out = word(t, "out", "close", &["close", "expand"], "")?;
        if t.truthy("expand") && out != "expand" {
            return Err(t.fail("`expand` only applies to out = 'expand'"));
        }
        let expand = timing(t, "expand", 0.6, "in", false)?;
        let ring = t.get("ring").map(|v| portal::read(v, pal, t.what())).transpose()?.flatten();
        let rim = rim(t, pal, ring.as_ref().map_or([0.3, 0.8, 0.85, 2.0], Portal::rim))?;
        let edge = ring_opt(t, "edge", pal, 4.0)?;
        let mut aspect = Named::new();
        for (name, over) in aspects(t)? {
            over.only_sorted(&["radius", "size"])?;
            if over.tab().is_empty() {
                return Err(over.fail("expected {radius} or {size}"));
            }
            aspect.push((name.clone(), extent(&over)?));
        }
        let anchor = anchor.to_owned();
        Ok((from, to, Iris { shot, clip, anchor, rest, open, out, expand, ring, rim, edge, aspect, n_in: 0, n_exit: 0 }))
    }

    pub(crate) fn place(&mut self, what: &str, h: &Host) -> Result<()> {
        self.n_in = if self.open.dur <= 0.0 { 0 } else { frames(self.open.dur, h.fps).max(MIN_WINDOW) };
        self.n_exit = self.n_in;
        if self.out == "expand" {
            if let Some(shot) = &self.shot {
                h.lands_on(shot, what, "expand", "grows into")?;
            }
            self.n_exit = frames(self.expand.dur, h.fps).max(MIN_WINDOW);
        }
        let need = (self.n_in + self.n_exit).max(MIN_WINDOW);
        if h.f1 - h.f0 < need {
            bail!(
                "{what}: {} frames are too few: its opening takes {} and its {} {}, at least {need} in all",
                h.f1 - h.f0,
                self.n_in,
                self.out,
                self.n_exit
            );
        }
        Ok(())
    }

    fn rest_radius(&self, output: &str, size: [f64; 2], per_metre: f64) -> f64 {
        let e = find(&self.aspect, output).unwrap_or(&self.rest);
        match (e.radius, e.size) {
            (Some(r), _) => r * per_metre * size[1],
            (None, s) => s.unwrap_or(0.0) * size[0].min(size[1]) / 2.0,
        }
    }

    /// The circle at `st` on a `size` picture, its anchor seen at `anchor` px with `per_metre` frame heights a metre there.
    pub fn circle(&self, st: Opening, output: &str, size: [f64; 2], anchor: [f64; 2], per_metre: f64) -> Circle {
        let [w, h] = size;
        let mid = [(w - 1.0) / 2.0, (h - 1.0) / 2.0];
        let glint = self.rim.map_or(0.0, |r| r.glint);
        let half = w.hypot(h) / 2.0;
        let full = self.rim.map_or(half * FILL_MARGIN, |r| half / (1.0 - r.width) * FILL_MARGIN);
        if st.p >= 1.0 {
            return Circle { centre: mid, radius: full, k: 1.0, at: mid, glint: 0.0, p: 1.0 };
        }
        let rest = self.rest_radius(output, size, per_metre).max(0.0);
        let k0 = 2.0 * rest.max(MIN_RADIUS) / w.min(h) * COVER;
        if st.phase != Phase::Expand {
            let (k, at) = cover(size, anchor, rest.max(MIN_RADIUS), k0);
            return Circle { centre: anchor, radius: rest * st.open, k, at, glint, p: 0.0 };
        }
        let p = st.p;
        let centre = [tween::lerp(anchor[0], mid[0], p), tween::lerp(anchor[1], mid[1], p)];
        let radius = tween::geometric(rest.max(MIN_RADIUS), full, p);
        let (k, at) = cover(size, centre, radius, tween::geometric(k0, 1.0, p));
        Circle { centre, radius, k, at, glint: glint * (1.0 - p), p }
    }
}

/// The stretch of an axis `n` px long a circle covers inside the frame.
fn span(c: f64, n: f64, o: f64, m: f64, r: f64) -> Option<[f64; 2]> {
    let d = if (0.0..=m - 1.0).contains(&o) { 0.0 } else { o.abs().min((o - (m - 1.0)).abs()) };
    if d >= r {
        return None;
    }
    let half = (r * r - d * d).sqrt();
    let (lo, hi) = ((c - half).max(0.0), (c + half).min(n - 1.0));
    (hi >= lo).then_some([lo, hi])
}

/// The scale and the middle of a picture that covers a circle where it is on the frame, no smaller than `k`.
fn cover([w, h]: [f64; 2], c: [f64; 2], radius: f64, k: f64) -> (f64, [f64; 2]) {
    let r = radius + 0.5;
    let (Some([x0, x1]), Some([y0, y1])) = (span(c[0], w, c[1], h, r), span(c[1], h, c[0], w, r)) else { return (k, c) };
    let k = k.max((x1 - x0) / (w - 1.0)).max((y1 - y0) / (h - 1.0));
    let (hx, hy) = (k * (w - 1.0) / 2.0, k * (h - 1.0) / 2.0);
    (k, [c[0].max(x1 - hx).min(x0 + hx), c[1].max(y1 - hy).min(y0 + hy)])
}
