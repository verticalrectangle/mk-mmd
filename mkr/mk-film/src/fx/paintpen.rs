//! The pen of the paint program's pixel style: shapes on a canvas of large pixels, and the drawings made of them.

use std::f64::consts::PI;

use mk_base::np::rint;
use serde::Deserialize;

use super::paintplan::{outline, stroke};
use super::parts::Rgb;

type P2 = [f64; 2];

/// The palette's colours the program is drawn in.
#[derive(Debug, Clone, Deserialize)]
pub struct Inks {
    pub base: Rgb,
    pub surface: Rgb,
    pub overlay: Rgb,
    pub muted: Rgb,
    pub text: Rgb,
    pub love: Rgb,
    pub gold: Rgb,
    pub rose: Rgb,
    pub pine: Rgb,
    pub foam: Rgb,
    pub iris: Rgb,
}

impl Inks {
    pub fn accent(&self, i: usize) -> Rgb {
        [self.love, self.gold, self.rose, self.pine, self.foam, self.iris][i % 6]
    }
}

/// Patterns of a fill besides those of the bucket.
pub const CHECKER: u32 = 6;
pub const ROWS: u32 = 7;

/// How a shape is painted: its colour, a second with a pattern of `k` cells, its line (canvas pixels wide), its corners'
/// radius, its turn and its opacity.
#[derive(Clone, Copy)]
pub struct Look {
    pub fill: Option<Rgb>,
    pub second: Option<Rgb>,
    pub pattern: u32,
    pub k: f64,
    pub line: Option<Rgb>,
    pub round: f64,
    pub turn: f64,
    pub alpha: f64,
}

pub const PLAIN: Look = Look { fill: None, second: None, pattern: 0, k: 1.0, line: None, round: 0.0, turn: 0.0, alpha: 1.0 };

pub fn filled(c: Rgb) -> Look {
    Look { fill: Some(c), ..PLAIN }
}

pub fn lined(c: Rgb, line: Rgb) -> Look {
    Look { fill: Some(c), line: Some(line), ..PLAIN }
}

/// Shapes as mkr-post takes them, and the corners of the free ones.
pub struct Pen {
    pub cell: f64,
    pub verts: Vec<[f32; 2]>,
    pub out: Vec<[f32; 32]>,
}

/// A picture laid on the canvas by the map from it to its own pixels.
pub struct Mapped {
    pub kind: u32,
    pub map: [[f64; 3]; 2],
    pub of: P2,
    pub alpha: f64,
    pub line: Option<Rgb>,
    pub area: [f64; 4],
    pub part: [f64; 4],
    pub first: f64,
}

impl Pen {
    pub fn new(cell: f64) -> Pen {
        Pen { cell, verts: Vec::new(), out: Vec::new() }
    }

    pub fn snap(&self, v: f64) -> f64 {
        rint(v / self.cell) * self.cell
    }

    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, head: [f64; 4], v1: [f64; 4], v2: [f64; 4], fills: [[f64; 4]; 2], line: Option<Rgb>, area: [f64; 4], last: [f64; 4]) {
        let l = line.unwrap_or_default();
        let line = [l[0], l[1], l[2], f64::from(u8::from(line.is_some()))];
        let all = [head, v1, v2, fills[0], fills[1], line, area, last];
        self.out.push(std::array::from_fn(|i| all[i / 4][i % 4] as f32));
    }

    #[allow(clippy::too_many_arguments)]
    fn laid(&mut self, kind: f64, first: f64, v1: [f64; 4], v2: [f64; 4], k: &Look, area: [f64; 4], n: f64) {
        let ink = |c: Option<Rgb>| c.map_or([0.0; 4], |c| [c[0], c[1], c[2], 1.0]);
        self.put([kind, f64::from(k.pattern), k.k, first], v1, v2, [ink(k.fill), ink(k.second)], k.line, area, [k.alpha, n, 0.0, 0.0]);
    }

    /// The room round a shape its line takes.
    fn room(&self, line: Option<Rgb>) -> f64 {
        (if line.is_some() { 1.0 } else { 0.0 } + 1.5) * self.cell
    }

    pub fn cuboid(&mut self, [x, y]: P2, [hw, hh]: P2, k: Look) {
        let e = hw.hypot(hh) + self.room(k.line);
        self.laid(0.0, 0.0, [x, y, k.turn.cos(), k.turn.sin()], [hw, hh, k.round, 0.0], &k, [x - e, y - e, x + e, y + e], 0.0);
    }

    pub fn rect(&mut self, [x0, y0, x1, y1]: [f64; 4], k: Look) {
        self.cuboid([0.5 * (x0 + x1), 0.5 * (y0 + y1)], [0.5 * (x1 - x0), 0.5 * (y1 - y0)], k);
    }

    pub fn oval(&mut self, [x, y]: P2, [rx, ry]: P2, k: Look) {
        let e = rx.max(ry) + self.room(k.line);
        self.laid(1.0, 0.0, [x, y, k.turn.cos(), k.turn.sin()], [rx, ry, 0.0, 0.0], &k, [x - e, y - e, x + e, y + e], 0.0);
    }

    /// A stroke `r` px to each side, round at its ends.
    pub fn bar(&mut self, a: P2, b: P2, r: f64, k: Look) {
        let r = r.max(0.55 * self.cell);
        let e = r + self.room(k.line);
        let area = [a[0].min(b[0]) - e, a[1].min(b[1]) - e, a[0].max(b[0]) + e, a[1].max(b[1]) + e];
        self.laid(2.0, 0.0, [a[0], a[1], 1.0, 0.0], [b[0], b[1], r, 0.0], &k, area, 0.0);
    }

    pub fn poly(&mut self, p: &[P2], k: Look) {
        if p.len() < 3 {
            return;
        }
        let first = self.verts.len() as f64;
        self.verts.extend(p.iter().map(|q| q.map(|v| v as f32)));
        let e = self.room(k.line);
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in p {
            for i in 0..2 {
                (lo[i], hi[i]) = (lo[i].min(q[i]), hi[i].max(q[i]));
            }
        }
        let area = [lo[0] - e, lo[1] - e, hi[0] + e, hi[1] + e];
        self.laid(3.0, first, [0.0, 0.0, 1.0, 0.0], [0.0; 4], &k, area, p.len() as f64);
    }

    /// A line through points, those nearer than a canvas pixel left out.
    pub fn line(&mut self, p: &[P2], r: f64, k: Look) {
        let Some(first) = p.first() else { return };
        let far = |a: &P2, b: &P2| (a[0] - b[0]).hypot(a[1] - b[1]);
        let mut keep = vec![*first];
        for q in &p[1..] {
            if far(q, &keep[keep.len() - 1]) >= 1.2 * self.cell {
                keep.push(*q);
            }
        }
        let last = &p[p.len() - 1];
        if keep.len() == 1 || far(last, &keep[keep.len() - 1]) > 0.0 {
            keep.push(*last);
        }
        for w in keep.windows(2) {
            self.bar(w[0], w[1], r, k);
        }
    }

    pub fn mapped(&mut self, m: Mapped) {
        let [[a, b, c], [d, e, f]] = m.map;
        let fills = [[0.0, 0.0, 0.0, m.alpha], [0.0; 4]];
        self.put([f64::from(m.kind), 0.0, 1.0, m.first], [a, b, c, d], [e, f, m.of[0], m.of[1]], fills, m.line, m.area, m.part);
    }
}

/// A drawing's own space on the canvas: its middle, its size, its turn, and the colour of its shadow where it is that.
pub struct Xf<'p> {
    pub pen: &'p mut Pen,
    pub at: P2,
    pub size: f64,
    pub turn: f64,
    pub flip: bool,
    pub shadow: Option<Rgb>,
}

impl<'p> Xf<'p> {
    pub fn new(pen: &'p mut Pen, at: P2, size: f64, turn: f64) -> Xf<'p> {
        Xf { pen, at, size, turn, flip: false, shadow: None }
    }

    /// Draws `art` as a checkered shadow a canvas pixel off, then as it is.
    pub fn over_shadow(&mut self, ink: Rgb, art: impl Fn(&mut Xf)) {
        self.in_shadow(ink, &art);
        art(self);
    }

    pub fn in_shadow(&mut self, ink: Rgb, art: impl Fn(&mut Xf)) {
        let c = self.pen.cell;
        let at = [self.at[0] + c, self.at[1] + c];
        art(&mut Xf { pen: self.pen, at, shadow: Some(ink), ..*self });
    }

    pub fn p(&self, [x, y]: P2) -> P2 {
        let x = if self.flip { -x } else { x };
        let (c, s) = (self.turn.cos(), self.turn.sin());
        [self.at[0] + self.size * (x * c - y * s), self.at[1] + self.size * (x * s + y * c)]
    }

    /// The look as it is, or a shadow's, and how much larger that is.
    fn look(&self, k: Look) -> (Look, f64) {
        let turn = if self.flip { -k.turn } else { k.turn } + self.turn;
        match self.shadow {
            None => (Look { turn, round: k.round * self.size, ..k }, 0.0),
            Some(c) => (Look { fill: Some(c), pattern: CHECKER, alpha: k.alpha, turn, round: k.round * self.size, ..PLAIN }, self.pen.cell),
        }
    }

    pub fn cuboid(&mut self, at: P2, half: P2, k: Look) {
        let (k, grow) = self.look(k);
        let (at, s) = (self.p(at), self.size);
        self.pen.cuboid(at, half.map(|v| v * s + grow), k);
    }

    pub fn oval(&mut self, at: P2, r: P2, k: Look) {
        let (k, grow) = self.look(k);
        let (at, s) = (self.p(at), self.size);
        self.pen.oval(at, r.map(|v| v * s + grow), Look { round: 0.0, ..k });
    }

    pub fn bar(&mut self, a: P2, b: P2, r: f64, ink: Rgb, line: Option<Rgb>) {
        let (a, b, r) = (self.p(a), self.p(b), r * self.size);
        match self.shadow {
            Some(c) => self.pen.bar(a, b, r + self.pen.cell, filled(c)),
            None => self.pen.bar(a, b, r, Look { line, ..filled(ink) }),
        }
    }

    pub fn poly(&mut self, p: &[P2], k: Look) {
        let (k, _) = self.look(k);
        let p: Vec<P2> = p.iter().map(|q| self.p(*q)).collect();
        self.pen.poly(&p, Look { round: 0.0, turn: 0.0, ..k });
    }

    pub fn line(&mut self, p: &[P2], r: f64, ink: Rgb, alpha: f64) {
        let p: Vec<P2> = p.iter().map(|q| self.p(*q)).collect();
        let r = (r * self.size).max(0.55 * self.pen.cell);
        self.pen.line(&p, r, Look { alpha, ..filled(self.shadow.unwrap_or(ink)) });
    }
}

/// Where the glove holds a tool, and the way the tool points from there.
const GRIP: P2 = [-0.12, 0.8];

fn away() -> P2 {
    let n = 0.42f64.hypot(0.91);
    [-0.42 / n, 0.91 / n]
}

/// `a` and `k` times `d` from it.
fn off(a: P2, k: f64, d: P2) -> P2 {
    [a[0] + k * d[0], a[1] + k * d[1]]
}

/// The point of the glove, or of the tool in it, that is on the spot.
pub fn tip(tool: Option<&str>) -> P2 {
    match tool {
        Some("pencil") => off(GRIP, 0.46, away()),
        Some("stamp") => [GRIP[0], GRIP[1] + 0.4],
        Some("firecracker") => off(GRIP, 0.34, away()),
        Some("eraser") => off(GRIP, 0.3, away()),
        Some("brush") => off(GRIP, 0.44, away()),
        Some("bucket") => [GRIP[0] - 0.05, GRIP[1] + 0.42],
        _ => [0.0; 2],
    }
}

/// The white glove, pressed down by `press`, with the tool it holds.
pub fn glove(xf: &mut Xf, p: &Inks, press: f64, tool: Option<&str>) {
    let s = 1.0 - 0.08 * press;
    let tool = tool.filter(|t| matches!(*t, "pencil" | "stamp" | "firecracker" | "eraser" | "brush" | "bucket"));
    xf.in_shadow(p.text, |x| {
        hand(x, p, s);
        if let Some(t) = tool {
            held(x, p, t);
        }
    });
    if let Some(t) = tool {
        held(xf, p, t);
    }
    hand(xf, p, s);
}

fn hand(x: &mut Xf, p: &Inks, s: f64) {
    let (white, t) = (p.surface, p.text);
    x.bar([0.0, 0.08 * s], [0.0, 0.5], 0.085, white, Some(t));
    for [a, b] in [[0.165, 0.36], [0.315, 0.41], [0.445, 0.48]] {
        x.bar([a, b], [a, 0.62], 0.075, white, Some(t));
    }
    x.cuboid([0.22, 0.73], [0.3, 0.2], Look { round: 0.12, ..lined(white, t) });
    if x.shadow.is_none() {
        for a in [0.14, 0.24, 0.34] {
            x.bar([a, 0.68], [a, 0.8], 0.0, t, None);
        }
    }
    x.cuboid([0.22, 0.98], [0.25, 0.07], Look { round: 0.03, ..lined(white, t) });
    x.bar([-0.04, 0.86], [-0.17, 0.66], 0.075, white, Some(t));
}

fn held(x: &mut Xf, p: &Inks, tool: &str) {
    let (t, g, d) = (p.text, GRIP, away());
    let n = [-d[1], d[0]];
    let turn = d[1].atan2(d[0]) - 0.5 * PI;
    match tool {
        "pencil" => {
            let (a, b, end) = (off(g, -0.22, d), off(g, 0.26, d), tip(Some("pencil")));
            x.bar(off(g, -0.32, d), a, 0.075, p.rose, Some(t));
            x.bar(a, b, 0.075, p.gold, Some(t));
            x.poly(&[off(b, 0.075, n), off(b, -0.075, n), end], lined(p.overlay, t));
            let q = [end[0] + 0.3 * (b[0] - end[0]), end[1] + 0.3 * (b[1] - end[1])];
            x.poly(&[off(q, 0.025, n), off(q, -0.025, n), end], filled(t));
        }
        "stamp" => {
            x.oval([g[0], g[1] - 0.02], [0.1, 0.08], lined(p.love, t));
            x.cuboid([g[0], g[1] + 0.14], [0.04, 0.12], lined(p.gold, t));
            x.cuboid([g[0], g[1] + 0.31], [0.17, 0.06], Look { round: 0.02, ..lined(p.pine, t) });
            x.cuboid([g[0], g[1] + 0.38], [0.15, 0.02], filled(t));
        }
        "firecracker" => {
            x.cuboid(off(g, 0.1, d), [0.075, 0.24], Look { turn, ..paper(p) });
            let top = off(g, -0.14, d);
            x.line(&[top, off(off(top, -0.08, d), 0.06, n), off(off(top, -0.12, d), 0.14, n)], 0.0, t, 1.0);
        }
        "eraser" => {
            x.cuboid(off(g, 0.1, d), [0.12, 0.2], Look { round: 0.03, turn, ..lined(p.rose, t) });
            x.cuboid(g, [0.125, 0.1], Look { turn, ..lined(p.surface, t) });
        }
        "brush" => {
            x.bar(off(g, -0.25, d), off(g, 0.22, d), 0.05, p.iris, Some(t));
            x.oval(off(g, 0.33, d), [0.08, 0.12], Look { turn, ..lined(p.love, t) });
        }
        _ => {
            let (a, b) = (g[0] - 0.05, g[1]);
            x.poly(&[[a - 0.2, b + 0.12], [a + 0.2, b + 0.12], [a + 0.15, b + 0.42], [a - 0.15, b + 0.42]], lined(p.foam, t));
            x.line(&[[a - 0.18, b + 0.12], [a, b], [a + 0.18, b + 0.12]], 0.0, t, 1.0);
        }
    }
}

/// A firecracker's striped paper.
pub fn paper(p: &Inks) -> Look {
    Look { second: Some(p.gold), pattern: ROWS, k: 3.0, ..lined(p.love, p.text) }
}

/// A star of `n` corners in and out, `r` across from its middle.
fn spikes([x, y]: P2, r: f64, n: i32, inner: f64) -> Vec<P2> {
    (0..n).map(|i| {
        let (a, k) = (f64::from(i) * (2.0 * PI) / f64::from(n), if i % 2 == 0 { 1.0 } else { inner });
        [x + r * a.cos() * k, y + r * a.sin() * k]
    }).collect()
}

/// A tool's picture on its button.
pub fn icon(x: &mut Xf, p: &Inks, tool: &str) {
    let t = p.text;
    match tool {
        "pencil" => {
            let r = 2f64.sqrt();
            let (d, n) = ([1.0 / r, -1.0 / r], [1.0 / r, 1.0 / r]);
            let (a, b) = ([-0.18, 0.18], [0.2, -0.2]);
            x.bar(off(a, -0.12, d), a, 0.09, p.rose, Some(t));
            x.bar(a, b, 0.09, p.gold, Some(t));
            let end = off(b, 0.2, d);
            x.poly(&[off(b, 0.09, n), off(b, -0.09, n), end], lined(p.overlay, t));
            let q = off(end, -0.07, d);
            x.poly(&[off(q, 0.03, n), off(q, -0.03, n), end], filled(t));
        }
        "brush" => {
            x.bar([0.28, -0.3], [0.0, 0.05], 0.06, p.iris, Some(t));
            x.oval([-0.08, 0.16], [0.12, 0.16], Look { turn: 0.6, ..lined(p.love, t) });
            for (at, c) in [([-0.32, -0.2], p.gold), ([-0.2, -0.36], p.foam), ([0.3, 0.3], p.gold)] {
                x.poly(&spikes(at, 0.09, 8, 0.4), filled(c));
            }
        }
        "bucket" => {
            x.poly(&[[-0.28, -0.12], [0.24, -0.12], [0.17, 0.32], [-0.21, 0.32]], lined(p.foam, t));
            x.oval([-0.02, -0.12], [0.26, 0.07], lined(p.gold, t));
            x.line(&[[-0.26, -0.12], [-0.18, -0.34], [0.16, -0.34], [0.22, -0.12]], 0.0, t, 1.0);
            x.oval([0.3, 0.12], [0.06, 0.12], lined(p.gold, t));
        }
        "stamp" => {
            x.oval([0.0, -0.26], [0.13, 0.1], lined(p.love, t));
            x.cuboid([0.0, -0.06], [0.05, 0.12], lined(p.gold, t));
            x.cuboid([0.0, 0.16], [0.3, 0.1], Look { round: 0.03, ..lined(p.pine, t) });
            x.cuboid([0.0, 0.3], [0.26, 0.03], filled(t));
        }
        "eraser" => {
            x.cuboid([0.0, 0.0], [0.32, 0.18], Look { round: 0.04, turn: -0.5, ..lined(p.rose, t) });
            x.cuboid([0.1, -0.05], [0.16, 0.18], Look { turn: -0.5, ..lined(p.surface, t) });
        }
        "firecracker" => {
            x.cuboid([-0.06, 0.08], [0.13, 0.28], paper(p));
            x.line(&[[-0.06, -0.2], [0.02, -0.3], [0.14, -0.3]], 0.0, t, 1.0);
            x.poly(&spikes([0.2, -0.32], 0.12, 10, 0.45), lined(p.gold, t));
        }
        "van" => {
            x.cuboid([-0.1, -0.02], [0.24, 0.18], lined(p.gold, t));
            x.cuboid([0.25, 0.05], [0.12, 0.11], Look { round: 0.03, ..lined(p.pine, t) });
            x.cuboid([0.27, 0.0], [0.06, 0.04], filled(p.foam));
            for a in [-0.2, 0.22] {
                x.oval([a, 0.2], [0.09, 0.09], filled(t));
                x.oval([a, 0.2], [0.035, 0.035], filled(p.muted));
            }
        }
        "mixer" => {
            x.poly(&[[-0.24, -0.22], [0.24, -0.22], [0.17, 0.3], [-0.17, 0.3]], lined(p.surface, t));
            x.cuboid([0.0, -0.28], [0.27, 0.06], lined(p.iris, t));
            for (at, c) in [([-0.08, 0.16], p.love), ([0.08, 0.16], p.gold), ([0.0, 0.0], p.pine)] {
                x.cuboid(at, [0.07, 0.07], filled(c));
            }
        }
        // the face that takes back
        _ => {
            x.oval([0.0, 0.0], [0.32, 0.32], lined(p.gold, t));
            x.oval([-0.11, -0.08], [0.04, 0.07], filled(t));
            x.oval([0.11, -0.08], [0.04, 0.07], filled(t));
            x.line(&[[-0.15, 0.1], [-0.06, 0.18], [0.06, 0.18], [0.15, 0.1]], 0.0, t, 1.0);
        }
    }
}

/// A stamp's or a sticker's shape: `ink` None: only its line; `odd`: every other footprint is the other foot's.
pub fn shape(x: &mut Xf, p: &Inks, name: &str, ink: Option<Rgb>, alpha: f64, shadow: bool, odd: bool) {
    if name == "hanamaru" {
        x.line(&stroke("hanamaru", 140), 0.022, p.love, alpha);
        return;
    }
    let polys = outline(name);
    let flip = x.flip != (name == "footprint" && odd);
    let mut x = Xf { pen: x.pen, flip, ..*x };
    let look = Look { fill: ink, alpha, line: Some(p.text), ..PLAIN };
    if shadow && ink.is_some() {
        x.in_shadow(p.text, |x| polys.iter().for_each(|q| x.poly(q, look)));
    }
    polys.iter().for_each(|q| x.poly(q, look));
}
