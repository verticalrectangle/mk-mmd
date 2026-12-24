//! The sweeps that lay a strap taut over its wearer (wear: `_strap_side`, `_taut`; solvers
//! strapfit.py). Grade A: the same operations in the same order, so the same bits.
//!
//! Points come in rows of three: `ground` where the band would touch her, `out` the way out of her there, `side` the way
//! across the band. One half sweep (the odd points, then the even) reads only the other half's.

use crate::geom::V3;

// numpy's maximum, minimum and clip: a number that is none stays
fn max(a: f64, b: f64) -> f64 {
    if a >= b || a.is_nan() { a } else { b }
}
fn min(a: f64, b: f64) -> f64 {
    if a <= b || a.is_nan() { a } else { b }
}
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let y = if x > lo { x } else { lo };
    if y < hi { y } else { hi }
}

fn dot(a: V3, b: V3) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// The height over `floor` of a point between the neighbours `a` and `b` (from its own ground) at which the way over it
/// is shortest, and that length.
fn best(a: V3, b: V3, n: V3, floor: f64) -> (f64, f64) {
    let (ha, hb) = (dot(a, n), dot(b, n));
    let ra = max(dot(a, a) - ha * ha, 0.0).sqrt();
    let rb = max(dot(b, b) - hb * hb, 0.0).sqrt();
    let h = max(floor, (ha * rb + hb * ra) / max(ra + rb, 1e-12));
    let (u, v) = (h - ha, h - hb);
    (h, (u * u + ra * ra).sqrt() + (v * v + rb * rb).sqrt())
}

/// The greatest change of a half sweep, nan when any is.
#[derive(Clone, Copy)]
struct Most(f64);

impl Most {
    fn see(&mut self, d: f64) {
        if d.is_nan() || d > self.0 {
            self.0 = if self.0.is_nan() { self.0 } else { d };
        }
    }
    /// Python's `max(moved, x)`.
    fn onto(self, moved: f64) -> f64 {
        if self.0 > moved { self.0 } else { moved }
    }
}

fn start(floor: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut h: Vec<f64> = floor.map(|f| max(f, 0.0)).collect();
    if let Some(v) = h.first_mut() {
        *v = 0.0;
    }
    if let Some(v) = h.last_mut() {
        *v = 0.0;
    }
    h
}

/// How far each point goes sideways and how high it lies, for the shortest way over her. `floor`: per point her height
/// at 2k + 1 places across, `step` apart, the middle one straight below; `most`: how far a point may go toward `side`.
#[allow(clippy::too_many_arguments)]
pub fn strap_side(ground: &[V3], out: &[V3], side: &[V3], floor: &[f64], step: f64, most: &[f64], sweeps: usize, tol: f64) -> (Vec<f64>, Vec<f64>) {
    let m = ground.len();
    let wide = floor.len() / m;
    let k = wide / 2;
    let row = |i: usize| &floor[i * wide..][..wide];
    let mut h = start((0..m).map(|i| row(i)[k]));
    let mut s = vec![0.0; m];
    let grid: Vec<f64> = (0..wide).map(|j| (j as f64 - k as f64) * step).collect();
    let mut cost = vec![0.0; wide];
    for _ in 0..sweeps {
        let mut moved = 0.0;
        for first in [1, 2] {
            let (mut mh, mut ms) = (Most(-1.0), Most(-1.0));
            for i in (first..m.saturating_sub(1)).step_by(2) {
                let place = |j: usize| -> V3 { std::array::from_fn(|c| (ground[j][c] + s[j] * side[j][c]) + h[j] * out[j][c]) };
                let (p0, p2) = (place(i - 1), place(i + 1));
                let over = |at: f64, floor: f64| {
                    let b: V3 = std::array::from_fn(|c| ground[i][c] + at * side[i][c]);
                    let from = |p: V3| -> V3 { std::array::from_fn(|c| p[c] - b[c]) };
                    best(from(p0), from(p2), out[i], floor)
                };
                // the first least cost, a nan before any number
                let mut b = 0;
                for j in 0..wide {
                    cost[j] = over(grid[j], row(i)[j]).1;
                    if !cost[b].is_nan() && (cost[j].is_nan() || cost[j] < cost[b]) {
                        b = j;
                    }
                }
                let b = b.max(1).min(2 * k - 1);
                let bend = (cost[b - 1] - 2.0 * cost[b]) + cost[b + 1];
                let sub = if bend > 1e-12 { clip(0.5 * (cost[b - 1] - cost[b + 1]) / max(bend, 1e-12), -0.5, 0.5) } else { 0.0 };
                let new = min(s[i] + 0.7 * (((b as f64 - k as f64) + sub) * step - s[i]), most[i]);
                let f = clip(new / step + k as f64, 0.0, (2 * k) as f64 - 1e-9);
                let kf = f.floor() as usize;
                let t = f - kf as f64;
                let nh = over(new, row(i)[kf] * (1.0 - t) + row(i)[kf + 1] * t).0;
                mh.see((nh - h[i]).abs());
                ms.see((new - s[i]).abs());
                s[i] = new;
                h[i] = nh;
            }
            moved = ms.onto(mh.onto(moved));
        }
        if moved < tol {
            break;
        }
    }
    (s, h)
}

/// How high each point of a line drawn taut over the heights `floor` lies.
pub fn taut(ground: &[V3], out: &[V3], floor: &[f64], sweeps: usize, tol: f64) -> Vec<f64> {
    let m = ground.len();
    let mut h = start(floor.iter().copied());
    for _ in 0..sweeps {
        let mut moved = 0.0;
        for first in [1, 2] {
            let mut mh = Most(-1.0);
            for i in (first..m.saturating_sub(1)).step_by(2) {
                let from = |j: usize| -> V3 { std::array::from_fn(|c| (ground[j][c] + h[j] * out[j][c]) - ground[i][c]) };
                let nh = best(from(i - 1), from(i + 1), out[i], floor[i]).0;
                mh.see((nh - h[i]).abs());
                h[i] = nh;
            }
            moved = mh.onto(moved);
        }
        if moved < tol {
            break;
        }
    }
    h
}
