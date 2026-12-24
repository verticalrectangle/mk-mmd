//! The drawn stickers (`core/mandala.py`'s shapes, `core/pondkit.py`, `core/skykit.py`): each a list of polygons and
//! lines about its middle, x right and y down, painted in order in roles of colour, and its picture at a size.
//!
//! [`own`] draws the first kit, [`pond`] the pond's and the café's, [`sky`] the sky's. Points and widths are the
//! Python's (grade B, 1e-15); the picture is painted at three times the size with OpenCV's antialiased polygons, to the
//! bit ([`aa`]), and shrunk.

pub mod aa;
mod own;
mod paint;
mod pond;
mod sky;

use std::f64::consts::{PI, TAU};

use glam::DVec2;

use crate::np::{linspace, linspace_open};
pub use paint::{Colours, SUPER, Tile, tile};

/// What a part is painted in: the copy's colour, it darkened toward the ink, lightened toward white; the accent and it
/// darkened; the ink; white.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Main,
    Dark,
    Light,
    Accent,
    AccentDark,
    Ink,
    Paper,
}

/// One polygon or line.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub role: Role,
    /// The width of a line through the points; `None`: the polygon they close, filled.
    pub line: Option<f64>,
    pub points: Vec<DVec2>,
}

/// Every shape's name.
pub const SHAPES: [&str; 41] = [
    "clover", "flower", "heart", "star", "butterfly", "moon", "rabbit", "carrot", "dango", "daisy", "cassette", "pedal", "cherry",
    "book", "teacup", "potion", "pick", "note", "sparkle", "cloud", "strawberry", "lily", "lilypad", "bud", "reed", "dragonfly",
    "drop", "croissant", "cup", "sugar", "orange", "bean", "plane", "bird", "bird_up", "cumulus", "sun", "kite", "balloon",
    "shooting_star", "feather",
];

/// The parts of a shape in the order they are painted, scaled so that its box (lines' widths in) is 1 on its longer
/// side.
pub fn parts(name: &str) -> Option<Vec<Part>> {
    let mut s = match name {
        "clover" => own::clover(),
        "flower" => own::flower(),
        "heart" => own::heart_parts(),
        "star" => own::star(),
        "butterfly" => own::butterfly(),
        "moon" => own::moon(),
        "rabbit" => own::rabbit(),
        "carrot" => own::carrot(),
        "dango" => own::dango(),
        "daisy" => own::daisy(),
        "cassette" => own::cassette(),
        "pedal" => own::pedal(),
        "cherry" => own::cherry(),
        "book" => own::book(),
        "teacup" => own::teacup(),
        "potion" => own::potion(),
        "pick" => own::pick(),
        "note" => own::note(),
        "sparkle" => own::sparkle(),
        "cloud" => own::cloud(),
        "strawberry" => own::strawberry(),
        "lily" => pond::lily(),
        "lilypad" => pond::lilypad(),
        "bud" => pond::bud(),
        "reed" => pond::reed(),
        "dragonfly" => pond::dragonfly(),
        "drop" => pond::drop(),
        "croissant" => pond::croissant(),
        "cup" => pond::cup(),
        "sugar" => pond::sugar(),
        "orange" => pond::orange(),
        "bean" => pond::bean(),
        "plane" => sky::plane(),
        "bird" => sky::bird(),
        "bird_up" => sky::bird_up(),
        "cumulus" => sky::cumulus(),
        "sun" => sky::sun(),
        "kite" => sky::kite(),
        "balloon" => sky::balloon(),
        "shooting_star" => sky::shooting_star(),
        "feather" => sky::feather(),
        _ => return None,
    }
    .0;
    let [lo, hi] = bounds(&s);
    let k = 1.0 / (hi - lo).max_element();
    for p in &mut s {
        p.points.iter_mut().for_each(|q| *q *= k);
        p.line.iter_mut().for_each(|w| *w *= k);
    }
    Some(s)
}

/// The box of some parts, their lines' widths in.
pub fn bounds(parts: &[Part]) -> [DVec2; 2] {
    let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for p in parts {
        let half = p.line.unwrap_or(0.0) / 2.0;
        for &q in &p.points {
            (lo, hi) = (lo.min(q - half), hi.max(q + half));
        }
    }
    [lo, hi]
}

/// The ink line round a drawn sticker's parts, of its box before scaling.
const PEN: f64 = 0.022;

type Points = Vec<DVec2>;

const fn v(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn pts<const N: usize>(p: [[f64; 2]; N]) -> Points {
    p.map(DVec2::from).into()
}

/// A sticker being drawn.
#[derive(Default)]
struct Sheet(Vec<Part>);

impl Sheet {
    fn fill(&mut self, role: Role, points: Points) {
        self.0.push(Part { role, line: None, points });
    }
    fn line(&mut self, role: Role, points: Points, width: f64) {
        self.0.push(Part { role, line: Some(width), points });
    }
    /// A polygon with the pen's ink line round it.
    fn drawn(&mut self, role: Role, points: Points, width: f64) {
        let round = closed(&points);
        self.fill(role, points);
        self.line(Role::Ink, round, width);
    }
    /// A straight line.
    fn dash(&mut self, role: Role, a: [f64; 2], b: [f64; 2], width: f64) {
        self.line(role, pts([a, b]), width);
    }
    fn map(mut self, f: impl Fn(DVec2) -> DVec2) -> Sheet {
        self.0.iter_mut().flat_map(|p| &mut p.points).for_each(|q| *q = f(*q));
        self
    }
    /// Turned `angle` degrees counter-clockwise: drawn upright and laid askew.
    fn tilted(self, angle: f64) -> Sheet {
        let t = Turn::new(angle);
        self.map(|p| t.of(p))
    }
    /// Its mirror images across x = 0 after it.
    fn mirrored(mut self) -> Sheet {
        for i in 0..self.0.len() {
            let mut p = self.0[i].clone();
            p.points.iter_mut().for_each(|q| q.x = -q.x);
            self.0.push(p);
        }
        self
    }
    /// Moved so that its box's middle is (0, 0).
    fn centred(self) -> Sheet {
        let [lo, hi] = bounds(&self.0);
        let c = (lo + hi) / 2.0;
        self.map(|p| p - c)
    }
    fn join(&mut self, s: Sheet) {
        self.0.extend(s.0);
    }
}

/// A turn counter-clockwise on screen (y down).
struct Turn {
    c: f64,
    s: f64,
}
impl Turn {
    fn new(degrees: f64) -> Turn {
        let (s, c) = degrees.to_radians().sin_cos();
        Turn { c, s }
    }
    fn of(&self, p: DVec2) -> DVec2 {
        v(p.x * self.c + p.y * self.s, p.y * self.c - p.x * self.s)
    }
}
fn turned(p: Points, degrees: f64) -> Points {
    let t = Turn::new(degrees);
    p.into_iter().map(|p| t.of(p)).collect()
}
fn moved(p: Points, by: DVec2) -> Points {
    p.into_iter().map(|p| p + by).collect()
}
fn scaled(p: Points, k: f64) -> Points {
    p.into_iter().map(|p| p * k).collect()
}
fn flipped(p: &[DVec2]) -> impl DoubleEndedIterator<Item = DVec2> + '_ {
    p.iter().map(|p| v(-p.x, p.y))
}

/// `n` points round an ellipse.
fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64, n: usize) -> Points {
    linspace_open(0.0, TAU, n).into_iter().map(|a| v(cx + rx * a.cos(), cy + ry * a.sin())).collect()
}
/// The same, turned `degrees` clockwise on screen about its middle.
fn oval(cx: f64, cy: f64, rx: f64, ry: f64, degrees: f64, n: usize) -> Points {
    moved(turned(ellipse(0.0, 0.0, rx, ry, n), -degrees), v(cx, cy))
}
/// Points along an ellipse's rim from `a0` to `a1` degrees (clockwise on screen from 3 o'clock).
fn arc(cx: f64, cy: f64, rx: f64, ry: f64, a0: f64, a1: f64, n: usize) -> Points {
    linspace(a0, a1, n).into_iter().map(|a| a.to_radians()).map(|a| v(cx + rx * a.cos(), cy + ry * a.sin())).collect()
}

/// A closed Catmull-Rom curve through the points, `n` a span.
fn smooth(p: &[DVec2], n: usize) -> Points {
    let k = p.len();
    let us = linspace_open(0.0, 1.0, n);
    let mut out = Vec::with_capacity(k * n);
    for i in 0..k {
        let [p0, p1, p2, p3] = [p[(i + k - 1) % k], p[i], p[(i + 1) % k], p[(i + 2) % k]];
        out.extend(us.iter().map(|&u| {
            0.5 * (2.0 * p1 + (p2 - p0) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (u * u) + (3.0 * p1 - p0 - 3.0 * p2 + p3) * u.powi(3))
        }));
    }
    out
}

/// A quadratic Bezier from p0 to p1 pulled toward c.
fn curve(p0: DVec2, c: DVec2, p1: DVec2, n: usize) -> Points {
    linspace(0.0, 1.0, n).into_iter().map(|u| (1.0 - u).powi(2) * p0 + 2.0 * (1.0 - u) * u * c + u * u * p1).collect()
}
/// A cubic one, pulled toward c0 and then c1.
fn cubic(p0: DVec2, c0: DVec2, c1: DVec2, p1: DVec2, n: usize) -> Points {
    linspace(0.0, 1.0, n).into_iter().map(|u| {
        let w = 1.0 - u;
        w.powi(3) * p0 + 3.0 * w * w * u * c0 + 3.0 * w * u * u * c1 + u.powi(3) * p1
    }).collect()
}

/// A polygon's points and the first again.
fn closed(p: &[DVec2]) -> Points {
    [p, &p[..1]].concat()
}

/// A closed polygon with each corner rounded by an arc of radius `r` tangent to both its sides.
fn rounded(p: &[DVec2], r: f64) -> Points {
    const N: usize = 10;
    let k = p.len();
    let mut out = Vec::with_capacity(k * N);
    for i in 0..k {
        let (at, a, b) = (p[i], p[(i + k - 1) % k], p[(i + 1) % k]);
        let (u, w) = ((a - at) / (a - at).length(), (b - at) / (b - at).length());
        let half = u.dot(w).clamp(-1.0, 1.0).acos() / 2.0;
        let c = at + (u + w) / (u + w).length() * (r / half.sin());
        let (a0, a1) = (at + u * (r / half.tan()) - c, at + w * (r / half.tan()) - c);
        let t0 = a0.y.atan2(a0.x);
        let dt = (a1.y.atan2(a1.x) - t0 + PI).rem_euclid(TAU) - PI;
        out.extend(linspace(0.0, 1.0, N).into_iter().map(|s| {
            let (s, c0) = (t0 + dt * s).sin_cos();
            c + r * v(c0, s)
        }));
    }
    out
}
/// A box, its corners rounded by `r`.
fn rect(x0: f64, y0: f64, x1: f64, y1: f64, r: f64) -> Points {
    rounded(&pts([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), r)
}

/// A heart, its point down, its box 1 wide, about its box's middle.
fn heart() -> Points {
    let p: Points = linspace_open(0.0, TAU, 96).into_iter().map(|t| {
        v(16.0 * t.sin().powi(3), -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos()))
    }).collect();
    let (lo, hi) = p.iter().fold((p[0], p[0]), |(a, b), q| (a.min(*q), b.max(*q)));
    scaled(moved(p, -(lo + hi) / 2.0), 1.0 / (hi.x - lo.x))
}

/// A four-pointed sparkle, its points `r` out, its sides pulled in toward the middle.
fn twinkle(cx: f64, cy: f64, r: f64) -> Points {
    let tips = [v(0.0, -r), v(r * 0.78, 0.0), v(0.0, r), v(-r * 0.78, 0.0)];
    let mut p = Vec::with_capacity(52);
    for i in 0..4 {
        let (a, b) = (tips[i], tips[(i + 1) % 4]);
        p.extend_from_slice(&curve(a, (a + b) * 0.16, b, 14)[..13]);
    }
    moved(p, v(cx, cy))
}

/// The outline of round bumps (x, y, rx, ry), cut flat along y = `foot` when given: from `o`, inside every bump's
/// reach, each ray out to where it leaves the last bump it is in.
fn billow(bumps: &[[f64; 4]], o: DVec2, foot: Option<f64>) -> Points {
    linspace_open(0.0, TAU, 240).into_iter().map(|a| {
        let u = v(a.cos(), a.sin());
        let mut reach = bumps.iter().map(|&[cx, cy, rx, ry]| {
            let r = v(rx, ry);
            let (q, w) = ((o - v(cx, cy)) / r, u / r);
            let (a, b, c) = (w.dot(w), 2.0 * q.dot(w), q.dot(q) - 1.0);
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 { (-b + disc.sqrt()) / (2.0 * a) } else { 0.0 }
        }).fold(0.0, f64::max);
        if let Some(foot) = foot
            && u.y > 1e-6
        {
            reach = reach.min((foot - o.y) / u.y);
        }
        o + u * reach
    }).collect()
}

/// `y` rows of a wave or another function of them.
fn along(ys: &[f64], x: impl Fn(f64) -> f64) -> Points {
    ys.iter().map(|&y| v(x(y), y)).collect()
}
