//! Ring type (docs/design.md: Text, Lyrics, Rings): `layout = {kind = "ring", ...}`.
//!
//! The words of a lyrics entry sit round circles about a point of the panel, reading round them: word k+1 follows word k
//! clockwise with the tops of the letters pointing away from the centre (`face = "out"`, the way type runs round the top of a
//! badge) or counter-clockwise with the tops pointing at it (`face = "in"`, the way type runs along a badge's bottom). The
//! letters follow the curve (`bend`; `bend = false` sets each word straight on its tangent). Each word takes an arc as long
//! as its ink box (with the spread headroom, the strip behind it and its outline) plus `gap`, so long words take more of the
//! ring than short ones. Every word stays up from its landing to the cut, so a phrase sung several times ACCUMULATES:
//!
//! - rings = "line": each lyric line is a ring of its own, one `pitch` further out than the one before: every repeat of the
//!   phrase adds a ring round the last. A line that does not go all the way round is centred on `start` (`even = true`: its
//!   words share the whole ring out between them)
//! - rings = "fill": the words wind round a ring, a repeat taking up where the last one stopped, until the next word would not
//!   fit; that ring is full (its free arc is shared out between its words, so it closes evenly) and the words go on round the
//!   next ring out
//!
//! Each ring turns about the centre at `turn` degrees a second (clockwise for a positive number), the next ring the other way
//! (a list gives every ring its own, signed); a ring turns rigidly from the moment its first word lands, so every word lands
//! where its place on the turning ring has got to. The common size comes from the panel as for the other layouts: the
//! largest em at which the rings fit `fit` of the room round the centre (and at most `size`), no line wraps into itself, and
//! the innermost ring keeps half a word's height clear of the centre.
//!
//! Units: the layout works in em (the font's size) and returns metres in the text frame (x right, y up from the panel's
//! centre). `angle` is degrees clockwise from the top (where the word sits on its ring when the ring has not turned),
//! `orient` is the word's own rotation, degrees counter-clockwise.

use super::number;
use crate::np;
use crate::pyjson::{self, g};
use anyhow::{Result, anyhow, bail};
use serde::Serialize;
use std::f64::consts::PI;
use toml::Value;

pub const RING_KEYS: [&str; 10] =
    ["center", "radius", "pitch", "gap", "turn", "start", "rings", "face", "even", "bend"];
/// Word heights the innermost ring's words keep clear of the centre.
const CLEAR: f64 = 0.5;
const TWO_PI: f64 = 2.0 * PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Rings {
    /// a ring per lyric line
    Line,
    /// each ring filled before the next
    Fill,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Face {
    /// the tops away from the centre, reading clockwise
    Out,
    /// the tops toward it, reading counter-clockwise
    In,
}

impl Face {
    /// Which side of a bent word its ring's centre is on: +1 below it, -1 above it.
    pub fn side(self) -> i64 {
        if self == Face::Out { 1 } else { -1 }
    }
}

/// Where the rings are centred.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Center {
    /// shares of the panel from its centre
    Panel([f64; 2]),
    /// a point of the scene
    Target(Value),
}

/// Degrees a second, clockwise positive: one number alternates its sign ring by ring, a list is cycled.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Turn {
    Alternating(f64),
    Each(Vec<f64>),
}

impl Turn {
    /// Degrees a second ring `i` turns.
    pub fn of(&self, i: usize) -> f64 {
        match self {
            Turn::Each(t) => t[i % t.len()],
            Turn::Alternating(t) => t * if i % 2 == 0 { 1.0 } else { -1.0 },
        }
    }
}

/// A checked ring layout.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Options {
    pub center: Center,
    /// the first ring's, a share of half the panel's shorter side
    pub radius: f64,
    /// em between rings
    pub pitch: Option<f64>,
    /// em between words
    pub gap: f64,
    pub turn: Turn,
    /// degrees clockwise from the top
    pub start: f64,
    pub rings: Rings,
    pub face: Face,
    pub even: bool,
    pub bend: bool,
}

fn num(v: &Value, what: &str) -> Result<f64> {
    number(v).filter(|x| x.is_finite()).ok_or_else(|| anyhow!("ring {what} must be a number"))
}

/// Whether a ring `center` names a point of the scene (a string, a table, or [x, y, z] in the world) rather than a point of
/// the panel ([u, v]).
pub fn is_target(c: &Value) -> bool {
    match c {
        Value::String(_) | Value::Table(_) => true,
        Value::Array(a) => a.len() == 3,
        _ => false,
    }
}

/// The checked ring layout (the `layout` table without `kind`) with its defaults.
pub fn options(lay: &toml::Table) -> Result<Options> {
    let odd: Vec<&String> = lay.keys().filter(|k| !RING_KEYS.contains(&k.as_str())).collect();
    if !odd.is_empty() {
        bail!("layout 'ring' keys {} are unknown (known: {})", pyjson::sorted(odd), pyjson::sorted(RING_KEYS));
    }
    let word = |k: &str, default: &'static str| lay.get(k).map_or(Some(default), Value::as_str);
    let rings = match word("rings", "line") {
        Some("line") => Rings::Line,
        Some("fill") => Rings::Fill,
        _ => bail!("ring rings is 'line' (a ring per lyric line) or 'fill' (each ring filled before the next)"),
    };
    let face = match word("face", "out") {
        Some("out") => Face::Out,
        Some("in") => Face::In,
        _ => bail!(
            "ring face is 'out' (the tops away from the centre, reading clockwise) or 'in' (the tops toward it, reading \
             counter-clockwise)"
        ),
    };
    let flag = |k: &str, default: bool| {
        lay.get(k).map_or(Some(default), Value::as_bool).ok_or_else(|| anyhow!("ring {k} is true or false"))
    };
    let (even, bend) = (flag("even", false)?, flag("bend", true)?);
    let center = match lay.get("center") {
        None => Center::Panel([0.0; 2]),
        Some(c) if is_target(c) => Center::Target(c.clone()),
        Some(Value::Array(a)) if a.len() == 2 => Center::Panel([num(&a[0], "center")?, num(&a[1], "center")?]),
        Some(_) => {
            bail!("ring center is [u, v] (shares of the panel from its centre) or a target (a point of the scene)")
        }
    };
    let or = |k: &str, default: f64| lay.get(k).map_or(Ok(default), |v| num(v, k));
    let radius = or("radius", 0.35)?;
    if radius <= 0.0 {
        bail!("ring radius is a positive share of half the panel's shorter side");
    }
    let pitch = lay.get("pitch").map(|v| num(v, "pitch")).transpose()?;
    if pitch.is_some_and(|p| p <= 0.0) {
        bail!("ring pitch is em between rings, positive");
    }
    let gap = or("gap", 0.3)?;
    if gap < 0.0 {
        bail!("ring gap is em between words, not negative");
    }
    let turn = match lay.get("turn") {
        None => Turn::Alternating(8.0),
        Some(Value::Array(a)) if a.is_empty() => {
            bail!("ring turn is degrees a second, or a list of them (one per ring, cycled)")
        }
        Some(Value::Array(a)) => Turn::Each(a.iter().map(|t| num(t, "turn")).collect::<Result<_>>()?),
        Some(v) => Turn::Alternating(num(v, "turn")?),
    };
    let start = or("start", if face == Face::In { 180.0 } else { 0.0 })?;
    Ok(Options { center, radius, pitch, gap, turn, start, rings, face, even, bend })
}

// ------------------------------------------------------------------------------------------------------- extents
/// A word's ink box (em, the baseline at 0): width, bottom, top.
pub type InkBox = [f64; 3];

/// What a word takes of its ring.
#[derive(Clone, Copy, Debug)]
struct Extent {
    /// radians of it
    share: f64,
    /// em it reaches inward and outward of the ring line
    inner: f64,
    outer: f64,
}

/// A word on a ring of radius `rho` (em): its ink box grown by `pad` em (its outline) all round, the ring line through the
/// box's middle, plus `gap` em of clear ring. The share is measured at the word's inner edge, where neighbours come closest.
fn extent([w, y0, y1]: InkBox, pad: f64, rho: f64, bend: bool, gap: f64) -> Extent {
    let (hw, hh) = (0.5 * w + pad, 0.5 * (y1 - y0) + pad);
    let edge = rho - hh; // radius of the word's inner edge
    if edge <= 1e-9 {
        return Extent { share: f64::INFINITY, inner: hh, outer: hh };
    }
    if bend {
        // the letters follow the ring: the ink is w long on the ring line
        return Extent { share: w / rho + (2.0 * pad + gap) / edge, inner: hh, outer: hh };
    }
    // a straight word on its tangent: the inner corners spread widest, the outer corners reach out past the ring line
    Extent { share: 2.0 * (hw / edge).atan() + gap / edge, inner: hh, outer: (rho + hh).hypot(hw) - rho }
}

// --------------------------------------------------------------------------------------------------- arrangement
/// The words to set.
struct Words<'a> {
    boxes: &'a [InkBox],
    /// each one's lyric line, as its place among the lines in the order they come
    line: Vec<usize>,
    lines: usize,
    pads: Vec<f64>,
    gap: f64,
}

/// Which ring each word is on, the rings' radii (em) and what each word takes.
struct Arranged {
    ring_of: Vec<usize>,
    radii: Vec<f64>,
    extents: Vec<Extent>,
}

impl Words<'_> {
    fn extent(&self, k: usize, rho: f64, bend: bool) -> Extent {
        extent(self.boxes[k], self.pads[k], rho, bend, self.gap)
    }

    /// Rings in em, the first at radius `rho0`; `None` when a line of its own ring would wrap into itself or a word cannot sit
    /// on its ring at all.
    fn arrange(&self, rho0: f64, pitch: f64, o: &Options) -> Option<Arranged> {
        const FULL: f64 = TWO_PI * (1.0 + 1e-9);
        let n = self.boxes.len();
        let (mut ring_of, mut extents) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let rho = |i: usize| rho0 + i as f64 * pitch;
        let rings = if o.rings == Rings::Line {
            let mut used = vec![0.0; self.lines];
            for k in 0..n {
                let i = self.line[k];
                let e = self.extent(k, rho(i), o.bend);
                used[i] += e.share;
                ring_of.push(i);
                extents.push(e);
            }
            if used.iter().any(|u| *u > FULL) {
                return None;
            }
            self.lines
        } else {
            let (mut i, mut used) = (0, 0.0);
            for k in 0..n {
                let mut e = self.extent(k, rho(i), o.bend);
                if used > 0.0 && used + e.share > FULL {
                    // this ring is full: on round the next one out
                    (i, used) = (i + 1, 0.0);
                    e = self.extent(k, rho(i), o.bend);
                }
                if e.share > FULL {
                    return None;
                }
                used += e.share;
                ring_of.push(i);
                extents.push(e);
            }
            i + 1
        };
        Some(Arranged { ring_of, radii: (0..rings).map(rho).collect(), extents })
    }

    /// Em between ring lines when `pitch` is not given: the furthest reach outward plus the furthest reach inward plus the gap,
    /// so the words of neighbouring rings never touch however the rings turn (straight words reach furthest on the innermost
    /// ring).
    fn auto_pitch(&self, rho0: f64, bend: bool) -> f64 {
        let reach = (0..self.boxes.len()).map(|k| self.extent(k, rho0, bend));
        let (outer, inner) = reach
            .fold((f64::NEG_INFINITY, f64::NEG_INFINITY), |(o, i): (f64, f64), e| (o.max(e.outer), i.max(e.inner)));
        outer + inner + self.gap
    }
}

/// A ring and its words.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ring {
    /// metres
    pub radius: f64,
    /// degrees a second, clockwise
    pub turn: f64,
    pub words: Vec<usize>,
    pub full: bool,
}

/// A word on its ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Placed {
    pub ring: usize,
    /// degrees clockwise from the top
    pub angle: f64,
    /// its own rotation, degrees counter-clockwise
    pub orient: f64,
    /// metres from the panel's centre
    pub offset: [f64; 2],
}

/// Words round their rings.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Layout {
    /// the font's size (m)
    pub em: f64,
    /// metres from the panel's centre
    pub center: [f64; 2],
    pub rings: Vec<Ring>,
    pub words: Vec<Placed>,
}

/// What the words are set in.
#[derive(Clone, Copy, Debug, Default)]
pub struct Room {
    /// metres
    pub panel: Option<[f64; 2]>,
    /// the share of it the rings may fill (0.9)
    pub fit: Option<f64>,
    /// the largest cap height (m)
    pub size: Option<f64>,
    /// the font's cap height per em
    pub cap: f64,
}

/// Where every word goes round its ring. `boxes`: each word's ink box, in reading order (widths include the spread headroom
/// and the strip behind it); `lines`: each word's lyric line; `pads`: em each word's outline grows it by all round (empty:
/// none); `gap_scale`: the entry's `word_spacing`.
pub fn layout_ring(
    boxes: &[InkBox],
    lines: &[i64],
    room: &Room,
    o: &Options,
    pads: &[f64],
    gap_scale: f64,
) -> Result<Layout> {
    let Some([pw, ph]) = room.panel.filter(|p| p[0] > 0.0 && p[1] > 0.0) else {
        bail!("layout 'ring' needs a panel (`on`, `box` or `screen`): the rings are sized from it");
    };
    let n = boxes.len();
    if n == 0 {
        bail!("layout 'ring' has no words to set");
    }
    let f = room.fit.unwrap_or(0.9);
    if !(f > 0.0 && f <= 1.0) {
        bail!("fit must be in (0, 1]");
    }
    let [cx, cy] = match o.center {
        Center::Panel([u, v]) => [u * pw, v * ph],
        Center::Target(_) => [0.0; 2],
    };
    let clear = f * (0.5 * pw - cx.abs()).min(0.5 * ph - cy.abs());
    let r0 = o.radius * 0.5 * pw.min(ph); // metres: the first ring
    if clear <= r0 {
        bail!(
            "ring radius {} leaves no room for the words inside {} of the panel round its centre (the first ring is {}, the \
             room {})",
            g(o.radius),
            g(f),
            g4(r0),
            g4(clear.max(0.0))
        );
    }
    let mut order: Vec<i64> = Vec::new();
    let line = (0..n)
        .map(|k| {
            let l = lines.get(k).copied().unwrap_or(0);
            order.iter().position(|o| *o == l).unwrap_or_else(|| {
                order.push(l);
                order.len() - 1
            })
        })
        .collect();
    let pads: Vec<f64> = (0..n).map(|k| pads.get(k).copied().unwrap_or(0.0)).collect();
    let words = Words { boxes, line, lines: order.len(), pads, gap: o.gap * gap_scale };
    // the tallest half word, em
    let hh = boxes.iter().zip(&words.pads).map(|(b, p)| 0.5 * (b[2] - b[1]) + p).fold(f64::NEG_INFINITY, f64::max);
    let mut em = r0 / (hh + CLEAR * 2.0 * hh); // the innermost words clear of the centre
    if let Some(size) = room.size {
        if size <= 0.0 {
            bail!("size must be positive");
        }
        em = em.min(size / room.cap);
    }
    let attempt = |em: f64| {
        let rho0 = r0 / em;
        let pitch = o.pitch.unwrap_or_else(|| words.auto_pitch(rho0, o.bend));
        let got = words.arrange(rho0, pitch, o)?;
        let reach = got.ring_of.iter().zip(&got.extents).map(|(i, e)| got.radii[*i] + e.outer);
        (reach.fold(f64::NEG_INFINITY, f64::max) * em <= clear * (1.0 + 1e-9)).then_some(got)
    };
    let mut best = attempt(em);
    if best.is_none() {
        // the largest em that still fits: fitting only gets harder as em grows
        let (mut lo, mut hi) = (0.0, em);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            match attempt(mid) {
                Some(got) => (lo, best) = (mid, Some(got)),
                None => hi = mid,
            }
        }
        em = lo;
    }
    let Some(got) = best else { bail!("the words cannot be set round the rings at any size") };
    Ok(place(&got, em, [cx, cy], o))
}

/// Python's `f"{x:.4g}"`.
fn g4(x: f64) -> String {
    let e = format!("{x:.3e}");
    let (_, exp) = e.split_once('e').unwrap();
    let rounded: f64 = e.parse().unwrap();
    match exp.parse::<i32>().unwrap() {
        -4..=3 => pyjson::g(rounded),
        x => {
            let (d, _) = e.split_once('e').unwrap();
            let d = if d.contains('.') { d.trim_end_matches('0').trim_end_matches('.') } else { d };
            format!("{d}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs())
        }
    }
}

/// Angles, offsets and orientations of the words once the rings are known.
fn place(got: &Arranged, em: f64, center: [f64; 2], o: &Options) -> Layout {
    let n = got.ring_of.len();
    let d = if o.face == Face::In { -1.0 } else { 1.0 }; // reading direction: clockwise, or counter-clockwise
    let start = o.start.to_radians();
    let last = got.radii.len() - 1;
    let rings: Vec<Ring> = got
        .radii
        .iter()
        .enumerate()
        .map(|(i, rho)| Ring {
            radius: rho * em,
            turn: o.turn.of(i),
            words: (0..n).filter(|&k| got.ring_of[k] == i).collect(),
            full: o.rings == Rings::Fill && i < last,
        })
        .collect();
    let mut words = vec![Placed::default(); n];
    for (i, r) in rings.iter().enumerate().filter(|(_, r)| !r.words.is_empty()) {
        let mut a: Vec<f64> = r.words.iter().map(|&k| got.extents[k].share).collect();
        if r.full || o.even {
            let slack = (TWO_PI - a.iter().sum::<f64>()) / a.len() as f64;
            a.iter_mut().for_each(|a| *a += slack);
        }
        // a line that does not go round is centred on `start`; else the ring reads round from there, its first word on it
        let centred = o.rings == Rings::Line && !o.even;
        let mut phi = if centred { start - d * (0.5 * a.iter().sum::<f64>() - 0.5 * a[0]) } else { start };
        for (j, &k) in r.words.iter().enumerate() {
            if j > 0 {
                phi += d * 0.5 * (a[j - 1] + a[j]);
            }
            let deg = phi.to_degrees();
            let orient = if o.face == Face::Out { -deg } else { 180.0 - deg };
            words[k] = Placed {
                ring: i,
                angle: np::py_mod(deg, 360.0),
                orient: np::py_mod(orient + 180.0, 360.0) - 180.0,
                offset: [center[0] + r.radius * phi.sin(), center[1] + r.radius * phi.cos()],
            };
        }
    }
    Layout { em, center, rings, words }
}

// ------------------------------------------------------------------------------------------------------ the turn
/// Linear keys of a ring word's turn about the centre, degrees counter-clockwise (the kinetic `orbit`): the ring turns `turn`
/// degrees a second clockwise from `t_ref` (when its first word lands), so the key at t is -turn (t - t_ref).
pub fn orbit_keys(turn: f64, t_ref: f64, t_on: f64, t_off: f64) -> [[f64; 2]; 2] {
    [t_on, t_off].map(|t| [t, -turn * (t - t_ref)])
}

/// A word's centre (m) at clip time `t`: its place on the ring turned on since `t_ref` (what the text's shader does with the
/// `orbit` keys).
pub fn word_at(ring: &Ring, word: &Placed, center: [f64; 2], t: f64, t_ref: f64) -> [f64; 2] {
    let (s, c) = (word.angle + ring.turn * (t - t_ref)).to_radians().sin_cos();
    [center[0] + ring.radius * s, center[1] + ring.radius * c]
}
