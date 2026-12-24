//! The gel pen's hand: letters as the strokes a pen writes them in, for what is written over a picture.
//!
//! A letter is strokes in a box one capital tall: x right from its left edge, y down from the top of the capitals, the
//! line it stands on at 1; the strokes come in the order a hand writes them.

use std::f64::consts::{PI, TAU};

use mk_base::np::linspace;
use mk_base::rng::Rng;

use super::strokes::{Stroke, lengths};

/// The top of a small letter.
const X: f64 = 0.42;
/// Between two letters, and a space.
const SPACING: f64 = 0.2;
const SPACE: f64 = 0.4;
/// A curve has a point about this often.
const STEP: f64 = 0.03;
/// How far a letter is turned (degrees), lifted and grown.
const TURN: f64 = 4.0;
const LIFT: f64 = 0.035;
const GROW: f64 = 0.04;

type P = [f64; 2];

/// An ellipse's points from angle `a0` to `a1`, degrees: 0 to the right, 90 down.
fn arc(cx: f64, cy: f64, rx: f64, ry: f64, a0: f64, a1: f64) -> Stroke {
    let span = (a1 - a0).abs().to_radians() * rx.max(ry);
    let n = ((span / STEP).ceil() as usize).max(2) + 1;
    linspace(a0, a1, n).into_iter().map(f64::to_radians).map(|a| [cx + rx * a.cos(), cy + ry * a.sin()]).collect()
}

/// An ellipse round once and a little on.
fn oval(cx: f64, cy: f64, rx: f64, ry: f64, start: f64) -> Stroke {
    arc(cx, cy, rx, ry, start, start + 380.0)
}

fn dot(x: f64, y: f64) -> Stroke {
    oval(x, y, 0.035, 0.035, -120.0)
}

/// A piece of a stroke: a point, points, or a curve from where the pen is, pulled by one point, to another.
enum Bit {
    To(f64, f64),
    Run(Stroke),
    Bend(P, P),
}
use Bit::{Bend, Run, To};

fn path(bits: Vec<Bit>) -> Stroke {
    let mut out: Stroke = Vec::new();
    for b in bits {
        let run = match b {
            To(x, y) => vec![[x, y]],
            Run(p) => p,
            Bend(c, b) => {
                let a = out[out.len() - 1];
                let long = (c[0] - a[0]).hypot(c[1] - a[1]) + (b[0] - c[0]).hypot(b[1] - c[1]);
                super::strokes::bend(a, c, b, ((long / STEP).ceil() as usize).max(2) + 1)
            }
        };
        // a run that starts where the pen is does not say so twice
        let there = out.last().is_some_and(|p| (0..2).all(|i| (p[i] - run[0][i]).abs() <= 1e-8 + 1e-5 * run[0][i].abs()));
        out.extend_from_slice(&run[usize::from(there)..]);
    }
    out
}

fn line(p: &[(f64, f64)]) -> Stroke {
    p.iter().map(|(x, y)| [*x, *y]).collect()
}

fn heart() -> Stroke {
    let mut p: Stroke = linspace(0.0, TAU, 72).into_iter().map(|t| {
        let x = 16.0 * t.sin().powi(3);
        let y = -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos());
        [x / 33.0 * 0.95 + 0.47, (y - 2.5) / 33.0 * 0.95 + 0.52]
    }).collect();
    p.extend_from_within(1..4);
    p
}

fn star() -> Stroke {
    let mut p: Stroke = (0..11).map(|i| {
        let (a, r) = (-PI / 2.0 + f64::from(i) * PI / 5.0, if i % 2 == 0 { 0.5 } else { 0.21 });
        [0.47 + 0.95 * r * a.cos(), 0.54 + 0.95 * r * a.sin()]
    }).collect();
    p.push([0, 1].map(|i| p[1][i] * 0.25 + p[0][i] * 0.75));
    p
}

/// A letter's width and its strokes; None: the pen does not write it.
fn glyph(c: char) -> Option<(f64, Vec<Stroke>)> {
    let l = line;
    Some(match c {
        ' ' => (SPACE, vec![]),
        'A' => (0.66, vec![l(&[(0.0, 1.0), (0.33, 0.0), (0.66, 1.0)]), l(&[(0.15, 0.6), (0.51, 0.6)])]),
        'B' => (0.6, vec![l(&[(0.0, 0.0), (0.0, 1.0)]),
                          path(vec![To(0.0, 0.0), Run(arc(0.28, 0.24, 0.25, 0.24, -90.0, 90.0)), To(0.02, 0.48),
                                    Run(arc(0.31, 0.74, 0.29, 0.26, -90.0, 90.0)), To(0.0, 1.0)])]),
        'C' => (0.68, vec![arc(0.36, 0.5, 0.34, 0.5, -42.0, -318.0)]),
        'D' => (0.64, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), path(vec![To(0.0, 0.0), Run(arc(0.16, 0.5, 0.46, 0.5, -90.0, 90.0)), To(0.0, 1.0)])]),
        'E' => (0.54, vec![l(&[(0.52, 0.0), (0.0, 0.0), (0.0, 1.0), (0.54, 1.0)]), l(&[(0.0, 0.5), (0.44, 0.5)])]),
        'F' => (0.5, vec![l(&[(0.5, 0.0), (0.0, 0.0), (0.0, 1.0)]), l(&[(0.0, 0.48), (0.42, 0.48)])]),
        'G' => (0.7, vec![path(vec![Run(arc(0.36, 0.5, 0.34, 0.5, -42.0, -340.0)), To(0.69, 0.52), To(0.42, 0.52)])]),
        'H' => (0.6, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), l(&[(0.6, 0.0), (0.6, 1.0)]), l(&[(0.0, 0.5), (0.6, 0.5)])]),
        'I' => (0.3, vec![l(&[(0.0, 0.0), (0.3, 0.0)]), l(&[(0.15, 0.0), (0.15, 1.0)]), l(&[(0.0, 1.0), (0.3, 1.0)])]),
        'J' => (0.48, vec![path(vec![To(0.46, 0.0), To(0.46, 0.72), Run(arc(0.24, 0.72, 0.22, 0.28, 0.0, 180.0))])]),
        'K' => (0.58, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), l(&[(0.56, 0.0), (0.02, 0.6)]), l(&[(0.2, 0.42), (0.6, 1.0)])]),
        'L' => (0.5, vec![l(&[(0.0, 0.0), (0.0, 1.0), (0.5, 1.0)])]),
        'M' => (0.76, vec![l(&[(0.0, 1.0), (0.05, 0.0), (0.38, 0.64), (0.71, 0.0), (0.76, 1.0)])]),
        'N' => (0.62, vec![l(&[(0.0, 1.0), (0.0, 0.0), (0.62, 1.0), (0.62, 0.0)])]),
        'O' => (0.76, vec![oval(0.38, 0.5, 0.38, 0.5, -120.0)]),
        'P' => (0.56, vec![path(vec![To(0.0, 1.0), To(0.0, 0.0), Run(arc(0.26, 0.27, 0.28, 0.27, -90.0, 90.0)), To(0.0, 0.54)])]),
        'Q' => (0.78, vec![oval(0.38, 0.5, 0.38, 0.5, -120.0), l(&[(0.46, 0.7), (0.8, 1.05)])]),
        'R' => (0.6, vec![path(vec![To(0.0, 1.0), To(0.0, 0.0), Run(arc(0.26, 0.27, 0.28, 0.27, -90.0, 90.0)), To(0.0, 0.54)]),
                          l(&[(0.24, 0.54), (0.6, 1.0)])]),
        'S' => (0.56, vec![path(vec![Run(arc(0.28, 0.25, 0.26, 0.25, -25.0, -270.0)), Run(arc(0.28, 0.75, 0.28, 0.25, -90.0, 155.0))])]),
        'T' => (0.62, vec![l(&[(0.0, 0.0), (0.62, 0.0)]), l(&[(0.31, 0.0), (0.31, 1.0)])]),
        'U' => (0.62, vec![path(vec![To(0.0, 0.0), Run(arc(0.31, 0.66, 0.31, 0.34, 180.0, 0.0)), To(0.62, 0.0)])]),
        'V' => (0.64, vec![l(&[(0.0, 0.0), (0.32, 1.0), (0.64, 0.0)])]),
        'W' => (0.86, vec![l(&[(0.0, 0.0), (0.2, 1.0), (0.43, 0.32), (0.66, 1.0), (0.86, 0.0)])]),
        'X' => (0.6, vec![l(&[(0.0, 0.0), (0.6, 1.0)]), l(&[(0.6, 0.0), (0.0, 1.0)])]),
        'Y' => (0.62, vec![l(&[(0.0, 0.0), (0.31, 0.5), (0.62, 0.0)]), l(&[(0.31, 0.5), (0.31, 1.0)])]),
        'Z' => (0.6, vec![l(&[(0.02, 0.0), (0.6, 0.0), (0.0, 1.0), (0.62, 1.0)])]),
        'a' => (0.5, vec![oval(0.24, 0.71, 0.24, 0.29, -30.0), l(&[(0.48, X), (0.48, 1.0)])]),
        'b' => (0.5, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), oval(0.25, 0.71, 0.25, 0.29, 150.0)]),
        'c' => (0.46, vec![arc(0.24, 0.71, 0.23, 0.29, -40.0, -320.0)]),
        'd' => (0.5, vec![oval(0.24, 0.71, 0.24, 0.29, -30.0), l(&[(0.48, 0.0), (0.48, 1.0)])]),
        'e' => (0.5, vec![path(vec![To(0.02, 0.72), To(0.47, 0.72), Run(arc(0.25, 0.71, 0.23, 0.29, 0.0, -322.0))])]),
        'f' => (0.36, vec![path(vec![To(0.38, 0.04), Bend([0.12, -0.06], [0.12, 0.3]), To(0.12, 1.0)]), l(&[(0.0, 0.44), (0.32, 0.44)])]),
        'g' => (0.5, vec![oval(0.24, 0.7, 0.24, 0.28, -30.0),
                          path(vec![To(0.48, X), To(0.48, 1.14), Bend([0.48, 1.38], [0.24, 1.38]), Bend([0.08, 1.38], [0.02, 1.28])])]),
        'h' => (0.48, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), path(vec![Run(arc(0.23, 0.66, 0.23, 0.24, 180.0, 360.0)), To(0.46, 1.0)])]),
        'i' => (0.1, vec![l(&[(0.04, 0.44), (0.04, 1.0)]), dot(0.04, 0.22)]),
        'j' => (0.26, vec![path(vec![To(0.2, 0.44), To(0.2, 1.16), Bend([0.2, 1.38], [0.0, 1.32])]), dot(0.2, 0.22)]),
        'k' => (0.44, vec![l(&[(0.0, 0.0), (0.0, 1.0)]), l(&[(0.42, 0.44), (0.02, 0.78)]), l(&[(0.16, 0.66), (0.44, 1.0)])]),
        'l' => (0.18, vec![path(vec![To(0.04, 0.0), To(0.04, 0.86), Bend([0.04, 1.0], [0.18, 0.98])])]),
        'm' => (0.7, vec![l(&[(0.0, X), (0.0, 1.0)]), path(vec![Run(arc(0.175, 0.62, 0.175, 0.2, 180.0, 360.0)), To(0.35, 1.0)]),
                          path(vec![Run(arc(0.525, 0.62, 0.175, 0.2, 180.0, 360.0)), To(0.7, 1.0)])]),
        'n' => (0.46, vec![l(&[(0.0, X), (0.0, 1.0)]), path(vec![Run(arc(0.23, 0.64, 0.23, 0.22, 180.0, 360.0)), To(0.46, 1.0)])]),
        'o' => (0.5, vec![oval(0.25, 0.71, 0.25, 0.29, -120.0)]),
        'p' => (0.5, vec![l(&[(0.0, X), (0.0, 1.36)]), oval(0.25, 0.71, 0.25, 0.29, 150.0)]),
        'q' => (0.5, vec![oval(0.24, 0.71, 0.24, 0.29, -30.0), l(&[(0.48, X), (0.48, 1.36), (0.58, 1.28)])]),
        'r' => (0.36, vec![l(&[(0.0, X), (0.0, 1.0)]), path(vec![To(0.0, 0.66), Bend([0.08, X], [0.36, 0.44])])]),
        's' => (0.42, vec![path(vec![Run(arc(0.21, 0.565, 0.19, 0.145, -25.0, -270.0)), Run(arc(0.21, 0.855, 0.21, 0.145, -90.0, 155.0))])]),
        't' => (0.36, vec![path(vec![To(0.14, 0.1), To(0.14, 0.86), Bend([0.14, 1.0], [0.32, 0.98])]), l(&[(0.0, 0.44), (0.34, 0.44)])]),
        'u' => (0.46, vec![path(vec![To(0.0, X), Run(arc(0.23, 0.76, 0.23, 0.24, 180.0, 0.0)), To(0.46, X)]), l(&[(0.46, X), (0.46, 1.0)])]),
        'v' => (0.46, vec![l(&[(0.0, X), (0.23, 1.0), (0.46, X)])]),
        'w' => (0.66, vec![l(&[(0.0, X), (0.16, 1.0), (0.33, 0.6), (0.5, 1.0), (0.66, X)])]),
        'x' => (0.44, vec![l(&[(0.0, X), (0.44, 1.0)]), l(&[(0.44, X), (0.0, 1.0)])]),
        'y' => (0.46, vec![l(&[(0.0, X), (0.23, 0.94)]), l(&[(0.46, X), (0.12, 1.36)])]),
        'z' => (0.44, vec![l(&[(0.02, X), (0.44, X), (0.0, 1.0), (0.46, 1.0)])]),
        '0' => (0.56, vec![oval(0.28, 0.5, 0.28, 0.5, -120.0)]),
        '1' => (0.36, vec![l(&[(0.04, 0.2), (0.26, 0.0), (0.26, 1.0)])]),
        '2' => (0.56, vec![path(vec![Run(arc(0.27, 0.27, 0.26, 0.27, -165.0, 10.0)), Bend([0.42, 0.6], [0.0, 1.0]), To(0.58, 1.0)])]),
        '3' => (0.56, vec![path(vec![Run(arc(0.26, 0.25, 0.25, 0.25, -160.0, 90.0)), Run(arc(0.26, 0.74, 0.29, 0.26, -90.0, 160.0))])]),
        '4' => (0.6, vec![l(&[(0.44, 1.0), (0.44, 0.0), (0.0, 0.68), (0.6, 0.68)])]),
        '5' => (0.56, vec![path(vec![To(0.52, 0.0), To(0.08, 0.0), To(0.04, 0.46), Run(arc(0.27, 0.7, 0.29, 0.3, -128.0, 155.0))])]),
        '6' => (0.56, vec![path(vec![To(0.48, 0.03), Bend([0.02, 0.18], [0.01, 0.68]), Run(arc(0.28, 0.7, 0.27, 0.3, 180.0, 540.0))])]),
        '7' => (0.56, vec![l(&[(0.0, 0.0), (0.56, 0.0), (0.18, 1.0)])]),
        '8' => (0.56, vec![oval(0.28, 0.25, 0.22, 0.25, 90.0), oval(0.28, 0.74, 0.28, 0.26, -90.0)]),
        '9' => (0.56, vec![path(vec![Run(arc(0.28, 0.3, 0.27, 0.3, 0.0, -360.0)), Bend([0.56, 0.95], [0.12, 1.0])])]),
        '.' => (0.1, vec![dot(0.05, 0.95)]),
        ',' => (0.14, vec![l(&[(0.08, 0.9), (0.02, 1.14)])]),
        ':' => (0.1, vec![dot(0.05, 0.42), dot(0.05, 0.95)]),
        '/' => (0.42, vec![l(&[(0.42, 0.0), (0.0, 1.0)])]),
        '-' => (0.38, vec![l(&[(0.0, 0.56), (0.38, 0.56)])]),
        '!' => (0.1, vec![l(&[(0.05, 0.0), (0.05, 0.68)]), dot(0.05, 0.95)]),
        '?' => (0.48, vec![path(vec![Run(arc(0.24, 0.25, 0.24, 0.25, -160.0, 60.0)), Bend([0.24, 0.52], [0.24, 0.7])]), dot(0.24, 0.95)]),
        '\'' => (0.1, vec![l(&[(0.05, 0.0), (0.02, 0.26)])]),
        '+' => (0.56, vec![l(&[(0.28, 0.28), (0.28, 0.84)]), l(&[(0.0, 0.56), (0.56, 0.56)])]),
        '~' => (0.56, vec![linspace(0.0, 0.56, 24).into_iter().zip(linspace(0.0, TAU, 24)).map(|(x, a)| [x, 0.56 - 0.09 * a.sin()]).collect()]),
        '♡' | '♥' | '❤' => (0.95, vec![heart()]),
        '☆' | '★' => (0.95, vec![star()]),
        '♪' | '♫' => (0.62, vec![oval(0.17, 0.85, 0.17, 0.13, -60.0),
                                 path(vec![To(0.34, 0.85), To(0.34, 0.0), Bend([0.38, 0.22], [0.62, 0.32])])]),
        _ => return None,
    })
}

/// A text's width.
pub fn width(text: &str) -> f64 {
    text.chars().filter_map(glyph).map(|g| g.0).sum::<f64>() + SPACING * text.chars().count().saturating_sub(1) as f64
}

/// The strokes of `text` about the middle of its line, each letter turned, lifted and grown a little by `seed`'s hand.
pub fn strokes(text: &str, seed: i64) -> Vec<Stroke> {
    let mut rng = Rng::new([seed, 77]);
    let w = width(text);
    let (mut out, mut x) = (Vec::new(), 0.0);
    for (wide, parts) in text.chars().filter_map(glyph) {
        let a = (rng.uniform(-1.0, 1.0) * TURN).to_radians();
        let lift = rng.uniform(-1.0, 1.0) * LIFT;
        let k = 1.0 + rng.uniform(-1.0, 1.0) * GROW;
        let (c, s) = (a.cos() * k, a.sin() * k);
        let mid = [wide / 2.0, 0.5];
        out.extend(parts.into_iter().map(|p| {
            p.into_iter().map(|p| [p[0] - mid[0], p[1] - mid[1]])
                .map(|[u, v]| [u * c + v * s + mid[0] + (x - w / 2.0), v * c - u * s + mid[1] + (lift - 0.5)]).collect::<Stroke>()
        }));
        x += wide + SPACING;
    }
    out
}

/// How long each stroke is.
pub fn long(strokes: &[Stroke]) -> Vec<f64> {
    strokes.iter().map(|p| lengths(p).pop().unwrap_or(0.0)).collect()
}

/// The strokes as far as the pen is when `share` (0..1) of `long`, their lengths as they were laid out, is written.
pub fn written(strokes: Vec<Stroke>, share: f64, long: &[f64]) -> Vec<Stroke> {
    let total: f64 = long.iter().sum();
    if share >= 1.0 || total <= 0.0 {
        return strokes;
    }
    let mut left = share.max(0.0) * total;
    let mut out = Vec::new();
    for (mut p, n) in strokes.into_iter().zip(long) {
        if left <= 0.0 {
            break;
        }
        if left >= *n {
            out.push(p);
            left -= n;
            continue;
        }
        let s = lengths(&p);
        let at = left / n * s[s.len() - 1];
        let k = s.partition_point(|v| *v <= at).min(p.len() - 1);
        let u = (at - s[k - 1]) / (s[k] - s[k - 1]).max(1e-12);
        let tip = [0, 1].map(|i| p[k - 1][i] + (p[k][i] - p[k - 1][i]) * u);
        p.truncate(k);
        p.push(tip);
        out.push(p);
        break;
    }
    out
}
