//! A body, hands and a face found in pictures and followed through a clip: MediaPipe's published networks (the `.task`
//! bundles) and the rules of its graphs around them. Grade B against MediaPipe on its CPU path: the same regions, points
//! to a small fraction of a pixel.
//!
//! Every tracker works the same way: a [`Finder`] looks over the whole picture for the thing's box, a [`Looker`] takes the
//! box, turned upright, and gives its points and how sure it is; the points give the box for the next picture, so the
//! finder rests while the thing is in sight.

pub mod face;
pub mod hand;
pub mod pose;

use std::f32::consts::PI;
use std::path::Path;

use anyhow::{Context, Result};

use crate::nn::cpu::Cpu;
use crate::nn::tflite::Bundle;
use crate::nn::{Engine, Graph};

/// An RGB picture.
#[derive(Clone, Default)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// A box in a picture: middle and size in shares of the picture's width and height, turned by `turn` (radians).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub turn: f32,
}

/// A point of a body, a hand or a face: its place in shares of the picture, its depth in shares of the width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// How likely it is in sight (bodies only).
    pub seen: f32,
}

/// An angle brought into -pi..pi.
fn around(a: f32) -> f32 {
    a - 2.0 * PI * ((a + PI) / (2.0 * PI)).floor()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Rect {
    /// The whole picture.
    pub const ALL: Rect = Rect { x: 0.5, y: 0.5, w: 1.0, h: 1.0, turn: 0.0 };

    /// The box moved by `down` of its height along its own axis, made square by its longer side in pixels, and scaled.
    fn grown(self, pic: &Picture, scale: f32, down: f32) -> Rect {
        let (pw, ph) = (pic.w as f32, pic.h as f32);
        let (w, h) = (self.w * pw, self.h * ph);
        let side = w.max(h) * scale;
        Rect {
            x: self.x - h * down * self.turn.sin() / pw,
            y: self.y + h * down * self.turn.cos() / ph,
            w: side / pw,
            h: side / ph,
            turn: self.turn,
        }
    }

    /// How much two boxes share, their turns left out: 0 nothing, 1 all.
    pub fn overlap(&self, o: &Rect) -> f32 {
        let along = |a: f32, aw: f32, b: f32, bw: f32| {
            ((a + aw / 2.0).min(b + bw / 2.0) - (a - aw / 2.0).max(b - bw / 2.0)).max(0.0)
        };
        let both = along(self.x, self.w, o.x, o.w) * along(self.y, self.h, o.y, o.h);
        let all = self.w * self.h + o.w * o.h - both;
        if all > 0.0 { both / all } else { 0.0 }
    }

    /// The box around points.
    fn around(marks: impl Iterator<Item = (f32, f32)>) -> Rect {
        let (mut a, mut b) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
        for (x, y) in marks {
            a = (a.0.min(x), a.1.min(y));
            b = (b.0.max(x), b.1.max(y));
        }
        Rect { x: (a.0 + b.0) / 2.0, y: (a.1 + b.1) / 2.0, w: b.0 - a.0, h: b.1 - a.1, turn: 0.0 }
    }

    /// The box around `from` that reaches twice as far as `to`, turned so that `to` is above it.
    fn from_axis(from: (f32, f32), to: (f32, f32), pic: &Picture) -> Rect {
        let (pw, ph) = (pic.w as f32, pic.h as f32);
        let side = ((to.0 - from.0) * pw).hypot((to.1 - from.1) * ph) * 2.0;
        Rect { x: from.0, y: from.1, w: side / pw, h: side / ph, turn: turn_of(from, to, pic, PI / 2.0) }
    }
}

/// How far the line between two points is turned from `target`.
fn turn_of(from: (f32, f32), to: (f32, f32), pic: &Picture, target: f32) -> f32 {
    let (dx, dy) = ((to.0 - from.0) * pic.w as f32, (to.1 - from.1) * pic.h as f32);
    around(target - (-dy).atan2(dx))
}

/// What a cut shows where it reaches past the picture.
#[derive(Clone, Copy, PartialEq)]
enum Beyond {
    Black,
    Edge,
}

/// The box `r` of a picture as a square of `side` pixels, upright, its values put from 0..255 into `range`. `whole`: a box
/// that is not square is widened to one, and what is added on each side (across, down) is given back.
fn cut(pic: &Picture, r: Rect, side: usize, range: (f32, f32), beyond: Beyond, whole: bool, out: &mut Vec<f32>) -> [f32; 2] {
    let (mut w, mut h) = (r.w * pic.w as f32, r.h * pic.h as f32);
    let mut added = [0.0; 2];
    if whole {
        if h < w {
            added[1] = (1.0 - h / w) / 2.0;
            h = w;
        } else {
            added[0] = (1.0 - w / h) / 2.0;
            w = h;
        }
    }
    let (sin, cos) = (r.turn as f64).sin_cos();
    let (cx, cy) = (r.x as f64 * pic.w as f64, r.y as f64 * pic.h as f64);
    let (w, h, n) = (w as f64, h as f64, side as f64);
    // Where a pixel of the cut lies in the picture: one step along each axis, and the first corner.
    let (ax, ay) = (w * cos / n, w * sin / n);
    let (bx, by) = (-h * sin / n, h * cos / n);
    let (ox, oy) = (cx - 0.5 * w * cos + 0.5 * h * sin, cy - 0.5 * w * sin - 0.5 * h * cos);
    let (pw, ph) = (pic.w as i32, pic.h as i32);
    let scale = (range.1 - range.0) / 255.0;
    out.clear();
    out.reserve(side * side * 3);
    for j in 0..side {
        for i in 0..side {
            // In 32nds of a pixel, as the original's.
            let x = ((ox + ax * i as f64 + bx * j as f64) * 32.0).round_ties_even() as i32;
            let y = ((oy + ay * i as f64 + by * j as f64) * 32.0).round_ties_even() as i32;
            let (ix, iy) = (x >> 5, y >> 5);
            let (fx, fy) = ((x & 31) as u32, (y & 31) as u32);
            let share = [(32 - fx) * (32 - fy), fx * (32 - fy), (32 - fx) * fy, fx * fy];
            if ix >= 0 && iy >= 0 && ix + 1 < pw && iy + 1 < ph {
                let at = (iy as usize * pic.w + ix as usize) * 3;
                let below = at + pic.w * 3;
                let (top, low) = (&pic.data[at..at + 6], &pic.data[below..below + 6]);
                for c in 0..3 {
                    let v = top[c] as u32 * share[0] + top[c + 3] as u32 * share[1] + low[c] as u32 * share[2] + low[c + 3] as u32 * share[3];
                    out.push(((v + 512) >> 10) as f32 * scale + range.0);
                }
                continue;
            }
            let mut v = [0u32; 3];
            for (k, s) in share.into_iter().enumerate() {
                let (px, py) = (ix + (k as i32 & 1), iy + (k as i32 >> 1));
                let inside = px >= 0 && py >= 0 && px < pw && py < ph;
                if inside || beyond == Beyond::Edge {
                    let at = (py.clamp(0, ph - 1) as usize * pic.w + px.clamp(0, pw - 1) as usize) * 3;
                    v.iter_mut().zip(&pic.data[at..at + 3]).for_each(|(v, p)| *v += *p as u32 * s);
                }
            }
            out.extend(v.map(|v| ((v + 512) >> 10) as f32 * scale + range.0));
        }
    }
    added
}

/// A network that takes a square cut of a picture.
struct Looker {
    engine: Cpu,
    id: usize,
    side: usize,
    range: (f32, f32),
    input: Vec<f32>,
}

impl Looker {
    fn new(bundle: &Bundle, name: &str, range: (f32, f32), outputs: &[usize]) -> Result<Looker> {
        let mut g: Graph = bundle.network(name)?;
        g.keep(outputs);
        let side = (g.tensors[g.inputs[0]].len / 3).isqrt();
        let mut engine = Cpu::new(false);
        let id = engine.load(g)?;
        Ok(Looker { engine, id, side, range, input: Vec::new() })
    }

    /// The network's answers for the box `r`.
    fn look(&mut self, pic: &Picture, r: Rect) -> Result<Vec<Vec<f32>>> {
        cut(pic, r, self.side, self.range, Beyond::Edge, false, &mut self.input);
        self.engine.run(self.id, 0, &[&self.input])
    }
}

/// Something found: its box (corners) and key points, in shares of the picture.
#[derive(Clone, Debug)]
struct Found {
    score: f32,
    corners: [f32; 4],
    keys: Vec<(f32, f32)>,
}

impl Found {
    fn rect(&self) -> Rect {
        let [x0, y0, x1, y1] = self.corners;
        Rect { x: (x0 + x1) / 2.0, y: (y0 + y1) / 2.0, w: x1 - x0, h: y1 - y0, turn: 0.0 }
    }
}

/// How a finder's answers are read.
struct Grid {
    /// The cells' sizes in pixels and the guesses each makes.
    cells: &'static [(usize, usize)],
    range: (f32, f32),
    /// Two boxes that share more than this are one thing.
    same: f32,
}

/// A network that looks over the whole picture: every cell of its grids guesses a box and how sure it is.
struct Finder {
    looker: Looker,
    grid: Grid,
    middles: Vec<(f32, f32)>,
}

impl Finder {
    fn new(bundle: &Bundle, name: &str, grid: Grid) -> Result<Finder> {
        let looker = Looker::new(bundle, name, grid.range, &[0, 1])?;
        let mut middles = Vec::new();
        for (size, guesses) in grid.cells {
            let n = looker.side.div_ceil(*size);
            for i in 0..n * n {
                let middle = ((i % n) as f32 + 0.5, (i / n) as f32 + 0.5);
                middles.extend(std::iter::repeat_n((middle.0 / n as f32, middle.1 / n as f32), *guesses));
            }
        }
        Ok(Finder { looker, grid, middles })
    }

    /// What is in the picture, the surest first.
    fn find(&mut self, pic: &Picture, sure: f32) -> Result<Vec<Found>> {
        let l = &mut self.looker;
        let added = cut(pic, Rect::ALL, l.side, l.range, Beyond::Black, true, &mut l.input);
        let answer = l.engine.run(l.id, 0, &[&l.input])?;
        let (boxes, scores) = (&answer[0], &answer[1]);
        let wide = boxes.len() / scores.len();
        let side = l.side as f32;
        let mut all: Vec<Found> = Vec::new();
        for ((raw, score), middle) in boxes.chunks_exact(wide).zip(scores).zip(&self.middles) {
            let score = sigmoid(score.clamp(-100.0, 100.0));
            if score < sure || raw[2] < 0.0 || raw[3] < 0.0 {
                continue;
            }
            // From the square back to the picture inside it.
            let place = |x: f32, y: f32| {
                let back = |v: f32, by: f32| (v - by) / (1.0 - 2.0 * by);
                (back(x / side + middle.0, added[0]), back(y / side + middle.1, added[1]))
            };
            let (a, b) = (place(raw[0] - raw[2] / 2.0, raw[1] - raw[3] / 2.0), place(raw[0] + raw[2] / 2.0, raw[1] + raw[3] / 2.0));
            let keys = raw[4..].chunks_exact(2).map(|k| place(k[0], k[1])).collect();
            all.push(Found { score, corners: [a.0, a.1, b.0, b.1], keys });
        }
        all.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(self.joined(all))
    }

    /// The guesses of one thing made one: their mean, weighted by how sure each is.
    fn joined(&self, mut all: Vec<Found>) -> Vec<Found> {
        let mut out = Vec::new();
        while let Some(first) = all.first() {
            let own = first.rect();
            let (same, rest): (Vec<Found>, Vec<Found>) = all.into_iter().partition(|f| f.rect().overlap(&own) > self.grid.same);
            let Some(best) = same.first() else {
                break;
            };
            let total: f32 = same.iter().map(|f| f.score).sum();
            let mean = |of: &dyn Fn(&Found) -> f32| same.iter().map(|f| of(f) * f.score).sum::<f32>() / total;
            out.push(Found {
                score: best.score,
                corners: std::array::from_fn(|i| mean(&|f| f.corners[i])),
                keys: (0..best.keys.len()).map(|i| (mean(&|f| f.keys[i].0), mean(&|f| f.keys[i].1))).collect(),
            });
            all = rest;
        }
        out
    }
}

/// Keeps what is smoothed of one number: a low pass whose reach shrinks as the number moves faster.
#[derive(Clone, Default)]
struct Slow {
    /// The last value given, the last one handed out, and the last speed.
    raw: f32,
    value: f32,
    speed: f32,
    begun: bool,
}

/// Smoothing of points over time: the slower a point, the longer the time its place is the mean of.
struct Smoother {
    /// Hz below which a resting point's motion is kept, and how much that grows with speed.
    rest: f64,
    gain: f64,
    slow: Vec<[Slow; 3]>,
    /// Microseconds of the last picture; none before the first.
    last: Option<i64>,
    rate: f64,
}

impl Smoother {
    fn new(rest: f64, gain: f64) -> Smoother {
        Smoother { rest, gain, slow: Vec::new(), last: None, rate: 30.0 }
    }

    /// The points (their place in shares of the picture) smoothed; `size`: of what they belong to, in pixels, None: the
    /// points' own box.
    fn smooth(&mut self, marks: &mut [Mark], pic: [usize; 2], time_us: i64, size: Option<f32>) {
        let [w, h] = pic.map(|v| v as f32);
        let size = size.unwrap_or_else(|| {
            let r = Rect::around(marks.iter().map(|m| (m.x * w, m.y * h)));
            (r.w + r.h) / 2.0
        });
        if size < 1e-6 {
            return;
        }
        self.slow.resize(marks.len(), Default::default());
        // The first two pictures count as a 30th of a second apart.
        if let Some(last) = self.last.filter(|l| *l != 0) {
            self.rate = 1.0 / ((time_us - last) as f64 * 1e-6);
        }
        self.last = Some(time_us);
        let rate = self.rate;
        let share = |hz: f64| 1.0 / (1.0 + rate / (2.0 * std::f64::consts::PI * hz));
        let blend = |new: f64, old: f32, by: f64| (by as f32 as f64 * new as f32 as f64 + (1.0 - by as f32 as f64) * old as f64) as f32;
        for (m, slow) in marks.iter_mut().zip(&mut self.slow) {
            for ((v, by), s) in [(&mut m.x, w), (&mut m.y, h), (&mut m.z, w)].into_iter().zip(slow) {
                let x = *v * by;
                if s.begun {
                    let speed = (x as f64 - s.raw as f64) * (1.0 / size) as f64 * rate;
                    s.speed = blend(speed, s.speed, share(1.0));
                    s.value = blend(x as f64, s.value, share(self.rest + self.gain * (s.speed as f64).abs()));
                } else {
                    (s.value, s.speed, s.begun) = (x, 0.0, true);
                }
                s.raw = x;
                *v = s.value / by;
            }
        }
    }
}

/// A bundle of networks of the user's cache.
fn bundle(models: &Path, name: &str) -> Result<Bundle> {
    Bundle::open(&models.join(name)).with_context(|| format!("{name}: `mk ref` could not read it"))
}
