//! Places on an outline with the way they face, and how far a point is from them to a fraction of a pixel.
use crate::eyes::outline::{Edge, Outline, Runs};
use crate::eyes::{Look, View};

/// A place on an outline, pixels (y down); `out`: a unit vector away from what is covered.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub at: [f32; 2],
    pub out: [f32; 2],
    pub form: u32,
    /// The points of the form's edge it is on, and how far along it is in the picture.
    pub ends: [u32; 2],
    pub t: f32,
}
/// The nearest spot found.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub spot: usize,
    /// How far the point is outside of the outline there (inside: below zero), pixels.
    pub off: f32,
    /// The way that grows.
    pub way: [f32; 2],
}

/// Spots in cells of eight pixels, to find the nearest of them.
#[derive(Clone, Default)]
pub struct Near {
    pub spots: Vec<Spot>,
    first: Vec<u32>,
    wide: usize,
    high: usize,
}
const CELL: f32 = 8.0;

impl std::fmt::Debug for Near {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} spots", self.spots.len())
    }
}

impl Near {
    pub fn new(mut spots: Vec<Spot>, size: [usize; 2]) -> Near {
        let [wide, high] = size.map(|s| s / CELL as usize + 1);
        let cell = |s: &Spot| {
            let [x, y] = s.at.map(|v| (v.max(0.0) / CELL) as usize);
            y.min(high - 1) * wide + x.min(wide - 1)
        };
        spots.sort_by_cached_key(cell);
        let mut first = vec![0u32; wide * high + 1];
        spots.iter().for_each(|s| first[cell(s) + 1] += 1);
        for i in 1..first.len() {
            first[i] += first[i - 1];
        }
        Near { spots, first, wide, high }
    }

    /// The nearest spot that faces the way `out` does, to a dot of `least`. None: nothing within `cap` pixels.
    pub fn from(&self, p: [f32; 2], out: [f32; 2], cap: f32, least: f32) -> Option<Hit> {
        if self.spots.is_empty() {
            return None;
        }
        let c = p.map(|v| (v / CELL).floor() as isize);
        let (mut best, mut d2) = (None, cap * cap);
        for ring in 0..=(cap / CELL).ceil() as isize {
            // everything in this ring is at least that far
            let close = (ring - 1).max(0) as f32 * CELL;
            if close * close > d2 {
                break;
            }
            for y in c[1] - ring..=c[1] + ring {
                if y < 0 || y >= self.high as isize {
                    continue;
                }
                let step = if (y - c[1]).abs() == ring { 1 } else { (2 * ring).max(1) };
                let mut x = c[0] - ring;
                while x <= c[0] + ring {
                    if x >= 0 && x < self.wide as isize {
                        let i = y as usize * self.wide + x as usize;
                        for k in self.first[i] as usize..self.first[i + 1] as usize {
                            let s = &self.spots[k];
                            let (dx, dy) = (p[0] - s.at[0], p[1] - s.at[1]);
                            let d = dx * dx + dy * dy;
                            if d < d2 && s.out[0] * out[0] + s.out[1] * out[1] > least {
                                (best, d2) = (Some(k), d);
                            }
                        }
                    }
                    x += step;
                }
            }
        }
        let k = best?;
        let s = &self.spots[k];
        let (dx, dy) = (p[0] - s.at[0], p[1] - s.at[1]);
        let off = dx * s.out[0] + dy * s.out[1];
        // beside the spot by more than the spots are apart: round a corner
        let beside = ((dx * s.out[1] - dy * s.out[0]).abs() - 0.75).max(0.0);
        let d = dx.hypot(dy).copysign(off);
        let way = if beside > 0.0 && d.abs() > 1e-6 { [dx / d, dy / d] } else { s.out };
        Some(Hit { spot: k, off: off.hypot(beside).copysign(off), way })
    }
}

/// The spots of a drawn outline, about two a pixel.
pub fn spots(o: &Outline, look: &Look, only: Option<u32>) -> Vec<Spot> {
    let [w, h] = o.size;
    let k = h as f64 / o.view.height;
    let flat = |e: &Edge| {
        let f = &look.forms[only.unwrap_or(e.form) as usize];
        e.v.map(|v| {
            let p = o.view.flat(f.turn * f.body.v[v as usize].as_dvec3() + f.at) * k;
            [(w as f64 / 2.0 + p.x) as f32, (h as f64 / 2.0 - p.y) as f32]
        })
    };
    let mut out = Vec::with_capacity(4 * (w + h));
    let mut go = |runs: &Runs, axis: usize| {
        let most = o.size[axis] as f32;
        for i in 0..o.size[1 - axis] {
            for r in runs.line(i) {
                for (x, e, sign) in [(r.from, &r.by[0], -1f32), (r.to, &r.by[1], 1f32)] {
                    if x <= 0.5 || x >= most - 0.5 || e.v[0] == u32::MAX {
                        continue;
                    }
                    let [a, b] = flat(e);
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let l = dx.hypot(dy);
                    if l < 1e-6 {
                        continue;
                    }
                    let mut n = [dy / l, -dx / l];
                    if n[axis] * sign < 0.0 {
                        n = [-n[0], -n[1]];
                    }
                    // an edge along the row is told by the columns
                    if n[axis].abs() < 0.2 {
                        continue;
                    }
                    let m = i as f32 + 0.5;
                    let at = if axis == 0 { [x, m] } else { [m, x] };
                    let t = (((at[0] - a[0]) * dx + (at[1] - a[1]) * dy) / (l * l)).clamp(0.0, 1.0);
                    out.push(Spot { at, out: n, form: only.unwrap_or(e.form), ends: e.v, t });
                }
            }
        }
    };
    go(&o.rows, 0);
    go(&o.cols, 1);
    out
}

/// The spots of a photo's outline, one a pixel; what its border cuts is left out.
pub fn of_mask(on: &[f32], size: [usize; 2]) -> (Vec<Spot>, Option<[[f32; 2]; 2]>) {
    let [w, h] = size.map(|s| s as f64);
    let view = View { height: h, ..View::side("front").expect("a side") };
    let o = Outline::of_mask(on, size, &view);
    let mut out = Vec::new();
    for l in o.lines(0.12) {
        for (i, a) in l.iter().enumerate() {
            let b = l[(i + 1) % l.len()];
            let d = b - *a;
            let len = d.length();
            if len < 1e-6 {
                continue;
            }
            let u = d / len;
            let n = (len.round() as usize).max(1);
            for j in 0..n {
                let p = *a + d * ((j as f64 + 0.5) / n as f64);
                let at = [(w / 2.0 + p.x) as f32, (h / 2.0 - p.y) as f32];
                if at[0] > 1.5 && at[1] > 1.5 && at[0] < w as f32 - 1.5 && at[1] < h as f32 - 1.5 {
                    out.push(Spot { at, out: [u.y as f32, u.x as f32], form: 0, ends: [0; 2], t: 0.0 });
                }
            }
        }
    }
    (out, o.frame())
}
