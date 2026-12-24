//! Line capitals (docs/design.md: Text, Line capitals): thin capitals drawn as single strokes of even width, set in widely
//! spaced rows with a ruled line under each, written in the wake of a moving pen (a toe, a hand, a ribbon's tip) so that
//! every word is whole on its own moment.
//!
//! The alphabet is the library's own: geometric capitals of one line each, on a cap height of 1 (x right, y up, the
//! baseline at y = 0), every letter a few polylines (arcs sampled every 6 degrees). A row is set from its words (any case;
//! letters outside the alphabet are refused), each word its letters `track` caps apart and the words `space` caps apart.
//! A pass is the pen going along a row from `x0` to `x1` between two clip seconds: the wake is a front that runs with it,
//! and a stroke is laid where the front has been, so each stroke is split into pieces that run the same way as the front,
//! every piece with the clip seconds the front crosses its points.
//!
//! Grade A in where a stroke is split and which way a piece runs, places and seconds within 1e-12.

use std::sync::LazyLock;

use anyhow::{Result, bail};
use glam::{DVec2, DVec3, dvec2};

use crate::np::linspace;

/// Degrees between sampled points on an arc.
const STEP: f64 = 6.0;

/// A line through points, in pen order.
pub type Stroke = Vec<DVec2>;

/// A letter: its advance width in caps, and its strokes.
pub struct Glyph {
    pub width: f64,
    pub strokes: Vec<Stroke>,
}

/// A word of a row: its ink from `x0` to `x1` (caps from the row's left end) and its strokes on the row's baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub x0: f64,
    pub x1: f64,
    pub strokes: Vec<Stroke>,
}

/// How a row is spaced, in caps: `track` between letters, `space` between words; `condense` narrows every letter by that
/// factor (a tall frame's row set large), the spacing staying as given.
#[derive(Clone, Copy, Debug)]
pub struct Set {
    pub track: f64,
    pub space: f64,
    pub condense: f64,
}

impl Default for Set {
    fn default() -> Set {
        Set { track: 0.42, space: 0.75, condense: 1.0 }
    }
}

/// A part of a stroke as the pen lays it: its points in the front's order, and the clip second each is laid.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub p: Vec<DVec2>,
    pub t: Vec<f64>,
}

/// The letters A to Z.
pub static GLYPHS: LazyLock<[Glyph; 26]> = LazyLock::new(glyphs);

/// Points straight, then round an arc, and so on.
struct Pen(Stroke);

impl Pen {
    fn to(mut self, points: &[(f64, f64)]) -> Pen {
        self.0.extend(points.iter().map(|&p| DVec2::from(p)));
        self
    }

    fn arc(mut self, c: (f64, f64), r: (f64, f64), from: f64, to: f64) -> Pen {
        let n = ((to - from).abs() / STEP).ceil() as usize + 1;
        let on = |a: f64| dvec2(c.0 + r.0 * a.to_radians().cos(), c.1 + r.1 * a.to_radians().sin());
        self.0.extend(linspace(from, to, n.max(2)).into_iter().map(on));
        self
    }
}

fn line(points: &[(f64, f64)]) -> Pen {
    Pen(Vec::new()).to(points)
}

fn arc(c: (f64, f64), r: (f64, f64), from: f64, to: f64) -> Pen {
    Pen(Vec::new()).arc(c, r, from, to)
}

fn glyphs() -> [Glyph; 26] {
    /// A round letter's half width.
    const R: f64 = 0.43;
    let round = |from, to| arc((R, 0.5), (R, 0.5), from, to);
    let bowl = || line(&[(0.0, 0.0), (0.0, 1.0), (0.3, 1.0)]).arc((0.3, 0.74), (0.26, 0.26), 90.0, -90.0).to(&[(0.0, 0.48)]);
    let stem = |x: f64| line(&[(x, 0.0), (x, 1.0)]);
    let all: [(f64, Vec<Pen>); 26] = [
        (0.68, vec![line(&[(0.0, 0.0), (0.34, 1.0), (0.68, 0.0)]), line(&[(0.13, 0.38), (0.55, 0.38)])]),
        (0.56, vec![
            line(&[(0.0, 0.0), (0.0, 1.0), (0.3, 1.0)]).arc((0.3, 0.755), (0.245, 0.245), 90.0, -90.0).to(&[(0.0, 0.51)]),
            line(&[(0.0, 0.51), (0.32, 0.51)]).arc((0.32, 0.255), (0.255, 0.255), 90.0, -90.0).to(&[(0.0, 0.0)]),
        ]),
        (0.8, vec![round(42.0, 318.0)]),
        (0.72, vec![line(&[(0.0, 0.0), (0.0, 1.0), (0.24, 1.0)]).arc((0.24, 0.5), (0.48, 0.5), 90.0, -90.0).to(&[(0.0, 0.0)])]),
        (0.54, vec![line(&[(0.54, 1.0), (0.0, 1.0), (0.0, 0.0), (0.54, 0.0)]), line(&[(0.0, 0.5), (0.44, 0.5)])]),
        (0.54, vec![line(&[(0.54, 1.0), (0.0, 1.0), (0.0, 0.0)]), line(&[(0.0, 0.5), (0.44, 0.5)])]),
        (0.86, vec![round(42.0, 360.0).to(&[(0.5, 0.5)])]),
        (0.64, vec![stem(0.0), stem(0.64), line(&[(0.0, 0.5), (0.64, 0.5)])]),
        (0.0, vec![stem(0.0)]),
        (0.44, vec![line(&[(0.44, 1.0)]).arc((0.22, 0.24), (0.22, 0.24), 0.0, -180.0)]),
        (0.6, vec![stem(0.0), line(&[(0.6, 1.0), (0.0, 0.4)]), line(&[(0.2, 0.6), (0.62, 0.0)])]),
        (0.5, vec![line(&[(0.0, 1.0), (0.0, 0.0), (0.5, 0.0)])]),
        (0.8, vec![line(&[(0.0, 0.0), (0.0, 1.0), (0.4, 0.18), (0.8, 1.0), (0.8, 0.0)])]),
        (0.66, vec![line(&[(0.0, 0.0), (0.0, 1.0), (0.66, 0.0), (0.66, 1.0)])]),
        (0.86, vec![round(90.0, 450.0)]),
        (0.56, vec![bowl()]),
        (0.86, vec![round(90.0, 450.0), line(&[(0.54, 0.26), (0.88, -0.06)])]),
        (0.6, vec![bowl(), line(&[(0.24, 0.48), (0.6, 0.0)])]),
        (0.58, vec![arc((0.29, 0.75), (0.27, 0.25), 30.0, 270.0).arc((0.29, 0.25), (0.29, 0.25), 90.0, -150.0)]),
        (0.62, vec![line(&[(0.0, 1.0), (0.62, 1.0)]), line(&[(0.31, 1.0), (0.31, 0.0)])]),
        (0.62, vec![line(&[(0.0, 1.0)]).arc((0.31, 0.31), (0.31, 0.31), 180.0, 360.0).to(&[(0.62, 1.0)])]),
        (0.66, vec![line(&[(0.0, 1.0), (0.33, 0.0), (0.66, 1.0)])]),
        (0.94, vec![line(&[(0.0, 1.0), (0.22, 0.0), (0.47, 0.78), (0.72, 0.0), (0.94, 1.0)])]),
        (0.62, vec![line(&[(0.0, 0.0), (0.62, 1.0)]), line(&[(0.0, 1.0), (0.62, 0.0)])]),
        (0.64, vec![line(&[(0.0, 1.0), (0.32, 0.5), (0.64, 1.0)]), line(&[(0.32, 0.5), (0.32, 0.0)])]),
        (0.6, vec![line(&[(0.0, 1.0), (0.6, 1.0), (0.0, 0.0), (0.6, 0.0)])]),
    ];
    all.map(|(width, strokes)| Glyph { width, strokes: strokes.into_iter().map(|p| p.0).collect() })
}

/// A row set at a cap height of 1: its words and its width. The error names a word and a letter by their places only.
pub fn setrow<S: AsRef<str>>(words: &[S], set: Set) -> Result<(Vec<Word>, f64)> {
    let (mut out, mut x) = (Vec::with_capacity(words.len()), 0.0);
    for (i, word) in words.iter().enumerate() {
        if i > 0 {
            x += set.space;
        }
        let (x0, mut strokes) = (x, Vec::new());
        for (j, ch) in word.as_ref().chars().flat_map(char::to_uppercase).enumerate() {
            if !ch.is_ascii_uppercase() {
                bail!("word {}: letter {} is not in the alphabet (A to Z)", i + 1, j + 1);
            }
            if j > 0 {
                x += set.track;
            }
            let g = &GLYPHS[ch as usize - 'A' as usize];
            strokes.extend(g.strokes.iter().map(|s| s.iter().map(|p| dvec2(p.x * set.condense + x, p.y)).collect::<Stroke>()));
            x += g.width * set.condense;
        }
        out.push(Word { x0, x1: x, strokes });
    }
    Ok((out, x))
}

/// The seconds a run upright to the front is laid over unless the caller says otherwise: a frame of 60 a second.
pub const LEAST: f64 = 1.0 / 60.0;

/// The pieces of `strokes` (caps or metres, x along the pass) laid by a front running evenly from x = `x0` at clip second
/// `t0` to `x1` at `t1` (x1 < x0: a pass to the left). A point is laid when the front is at its x; a run upright to the
/// front (the stem of an I) is spread over the `least` seconds up to the front's reaching it, so that a word is whole on
/// the pass's last moment, and never before the pass starts. Seconds never go back along a piece.
pub fn wake(strokes: &[Stroke], x0: f64, x1: f64, t0: f64, t1: f64, least: f64) -> Result<Vec<Piece>> {
    if t1 <= t0 || x1 == x0 {
        bail!("a pass needs t1 > t0 and two different ends");
    }
    let d = if x1 > x0 { 1.0 } else { -1.0 };
    let speed = (x1 - x0) / (t1 - t0);
    let mut pieces = Vec::with_capacity(strokes.len());
    for s in strokes {
        // split where the stroke turns back against the front
        let (mut from, mut run) = (0, 0.0);
        for k in 1..=s.len() {
            let turn = if k == s.len() {
                true
            } else {
                let du = d * s[k].x - d * s[k - 1].x;
                if du.abs() < 1e-9 {
                    continue;
                }
                let turn = run != 0.0 && du.signum() != run;
                run = du.signum();
                turn
            };
            if turn {
                pieces.push(piece(&s[from..k], d, |x| t0 + (x - x0) / speed, t0, least));
                from = k - 1;
            }
        }
    }
    Ok(pieces)
}

fn piece(s: &[DVec2], d: f64, front: impl Fn(f64) -> f64, t0: f64, least: f64) -> Piece {
    let mut p = s.to_vec();
    if d * (p[p.len() - 1].x - p[0].x) < 0.0 {
        p.reverse();
    }
    let mut t: Vec<f64> = p.iter().map(|p| front(p.x)).collect();
    let (lo, hi) = t.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
    if hi - lo < least {
        let mut along = Vec::with_capacity(p.len());
        let mut length = 0.0;
        for (i, q) in p.iter().enumerate() {
            if i > 0 {
                length += (q.x - p[i - 1].x).hypot(q.y - p[i - 1].y);
            }
            along.push(length);
        }
        if length > 0.0 {
            t.iter_mut().zip(along).for_each(|(t, l)| *t = (*t - least * (1.0 - l / length)).max(t0));
        }
    }
    Piece { p, t }
}

/// Row coordinates (x along, y up; metres) into the world.
pub fn onto(p: &[DVec2], origin: DVec3, along: DVec3, up: DVec3) -> Vec<DVec3> {
    p.iter().map(|p| origin + p.x * along + p.y * up).collect()
}

/// Row coordinates (x along, y up; metres) bent onto a circle about `pivot` in the plane of the unit vectors `right` and
/// `down`: the baseline is the circle of `radius` (its lowest point at x = `centre_x`), x is arc length along it and y is
/// toward the pivot, so a row hangs like a smile under the pivot and its letters fan out.
pub fn arc_row(p: &[DVec2], pivot: DVec3, radius: f64, right: DVec3, down: DVec3, centre_x: f64) -> Vec<DVec3> {
    let at = |p: &DVec2| {
        let (a, r) = ((p.x - centre_x) / radius, radius - p.y);
        pivot + (r * a.sin()) * right + (r * a.cos()) * down
    };
    p.iter().map(at).collect()
}
