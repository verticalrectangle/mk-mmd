//! A sticker's picture (`mandala.shape_tile`): its parts painted in order at [`SUPER`] times the size and shrunk,
//! with or without the pen's line round the whole.

use rayon::prelude::*;

use super::aa::Plane;
use super::{Role, bounds, parts};

/// A shape is painted this many times larger and shrunk: smooth edges, fine lines.
pub const SUPER: usize = 3;
/// A shape's `dark` and `light`: its colour this far toward the ink, toward white.
const DARKEN: f32 = 0.35;
const LIGHTEN: f32 = 0.55;

/// What a sticker is painted in: RGB, 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Colours {
    pub main: [f32; 3],
    pub accent: [f32; 3],
    pub ink: [f32; 3],
}

impl Colours {
    pub fn of(&self, role: Role) -> [f32; 3] {
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t);
        match role {
            Role::Main => self.main,
            Role::Dark => mix(self.main, self.ink, DARKEN),
            Role::Light => mix(self.main, [1.0; 3], LIGHTEN),
            Role::Accent => self.accent,
            Role::AccentDark => mix(self.accent, self.ink, DARKEN),
            Role::Ink => self.ink,
            Role::Paper => [1.0; 3],
        }
    }
}

/// A sticker's picture.
#[derive(Clone, Debug)]
pub struct Tile {
    pub width: usize,
    pub height: usize,
    /// The colour times the coverage.
    pub rgb: Vec<[f32; 3]>,
    pub alpha: Vec<f32>,
    /// The pixel the shape's middle lies on.
    pub anchor: [f64; 2],
}

/// The shape `name` as a tile, its box's longer side `size` px. With a `pen` (a width, of the box's longer side) an ink
/// line that wide goes round the whole shape, outside it and inside the `size`.
pub fn tile(name: &str, colours: &Colours, size: f64, pen: f64) -> Option<Tile> {
    let shape = parts(name)?;
    let [lo, hi] = bounds(&shape);
    let k = size * SUPER as f64 / (1.0 + 2.0 * pen);
    let grow = if pen > 0.0 { ((pen * k).round_ties_even() as usize).max(1) } else { 0 };
    let m = 2.0 * SUPER as f64 + grow as f64; // canvas px round the shape
    let side = |x: f64| ((x * k + 2.0 * m).ceil() as usize).next_multiple_of(SUPER);
    let (w, h) = (side(hi.x - lo.x), side(hi.y - lo.y));
    let mut rgb = vec![[0.0f32; 3]; w * h];
    let mut alpha = vec![0.0f32; w * h];
    let mut cov = Plane::new(w, h);
    for part in &shape {
        let p: Vec<[i32; 2]> = part.points.iter().map(|&p| (((p - lo) * k + m) * 16.0).to_array().map(|x| x.round_ties_even() as i32)).collect();
        cov.data.fill(0);
        match part.line {
            None => cov.fill(&p),
            Some(x) => cov.line(&p, ((x * k).round_ties_even() as i64).max(1)),
        }
        let c = colours.of(part.role);
        for ((x, a), v) in rgb.iter_mut().zip(&mut alpha).zip(&cov.data).filter(|p| *p.1 > 0) {
            let v = *v as f32 / 255.0;
            (0..3).for_each(|i| x[i] = x[i] * (1.0 - v) + c[i] * v);
            *a += (1.0 - *a) * v;
        }
    }
    if grow > 0 {
        let grown = dilate(&alpha, w, h, grow);
        for ((x, a), g) in rgb.iter_mut().zip(&alpha).zip(&grown) {
            (0..3).for_each(|i| x[i] += colours.ink[i] * (g - a)); // the line under the shape
        }
        alpha = grown;
    }
    let (tw, th) = (w / SUPER, h / SUPER);
    let share = 1.0 / (SUPER * SUPER) as f32;
    let mut out = Tile {
        width: tw, height: th, rgb: vec![[0.0; 3]; tw * th], alpha: vec![0.0; tw * th],
        anchor: [-lo.x, -lo.y].map(|x| (x * k + m + 0.5) / SUPER as f64 - 0.5),
    };
    for y in 0..h {
        for x in 0..w {
            let (i, o) = (y * w + x, y / SUPER * tw + x / SUPER);
            (0..3).for_each(|c| out.rgb[o][c] += rgb[i][c] * share);
            out.alpha[o] += alpha[i] * share;
        }
    }
    out.alpha.iter_mut().for_each(|a| *a = a.clamp(0.0, 1.0));
    Some(out)
}

/// The highest value within an ellipse `r` out: OpenCV's round structuring element.
fn dilate(a: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let wide: Vec<usize> = (0..=r).map(|y| ((r * r - y * y) as f64).sqrt().round_ties_even() as usize).collect();
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let mut deque: std::collections::VecDeque<usize> = Default::default();
        for from in y.saturating_sub(r)..(y + r + 1).min(h) {
            let src = &a[from * w..(from + 1) * w];
            if src.iter().all(|v| *v == 0.0) {
                continue;
            }
            let reach = wide[from.abs_diff(y)];
            // the highest of a sliding window
            deque.clear();
            for x in 0..w + reach {
                if x < w {
                    while deque.back().is_some_and(|&b| src[b] <= src[x]) {
                        deque.pop_back();
                    }
                    deque.push_back(x);
                }
                if x >= reach {
                    let at = x - reach;
                    while deque.front().is_some_and(|&f| f + reach < at) {
                        deque.pop_front();
                    }
                    if let Some(&f) = deque.front() {
                        row[at] = row[at].max(src[f]);
                    }
                }
            }
        }
    });
    out
}
