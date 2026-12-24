//! A figure's shape as a window that grows over the frame or shrinks away from it, another picture inside (`grown`;
//! cutfx.CutFx._matte, matte): an expand or a collapse. The shape is the figure layer's coverage as a distance
//! to its edge, which stays sharp whatever its size; how large it must be to fill the frame comes from the frame where it
//! does. The distance is worked out here as OpenCV does it (fx/cv.rs), the frame's pixels from it on the GPU (shaders/fx_cut.wgsl).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::Deserialize;

use super::cut::{COVER_MARGIN, Params, SRC, Stroke};
use super::kit::{self, Plate};
use super::{Ctx, Decoded, Drawn, Effect, Input, cv};
use crate::pngio::Kind;

/// A figure layer's coverage and the place its shape grows round, in frame px (None: the middle of the figure).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Matte {
    pub path: String,
    #[serde(default)]
    pub at: Option<[f64; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Grown {
    /// The picture inside the shape, and the one round it.
    pub plate: Plate,
    pub back: Plate,
    pub matte: Matte,
    /// The frame at which the shape fills the picture.
    pub full: Matte,
    /// Its size at the start of the way, and at the end (None, or too small: the size that fills the frame).
    pub scale: (f64, Option<f64>),
    /// Degrees.
    pub turn: [f64; 2],
    /// How far along the way it is, 0..1.
    pub p: f64,
    #[serde(default)]
    pub edge: Option<Stroke>,
}

/// Distances (px of the layer) to a coverage's edge, under 0 inside, on the part of the layer round the figure (`w` x `h`
/// from `at0`), and the point its shape grows round.
struct Field {
    d: Vec<f32>,
    w: usize,
    h: usize,
    at0: [usize; 2],
    /// Layer px a frame px.
    k: f64,
    at: Option<[f64; 2]>,
}

const EPS: f32 = 0.5 / 255.0;
const FAR: f32 = 1.0e4;

/// How far the edge lies along the normal from the middle of a pixel covered by `a`.
fn offset(a: f32, nx: f32, ny: f32) -> f32 {
    let (nx, ny) = (nx.abs(), ny.abs());
    let (c, s) = (nx.max(ny), nx.min(ny));
    let x1 = (c + s) / 2.0;
    let lo = s / (2.0 * c.max(1e-6));
    -if a <= lo {
        -x1 + (2.0 * s * c * a).max(0.0).sqrt()
    } else if a >= 1.0 - lo {
        x1 - (2.0 * s * c * (1.0 - a)).max(0.0).sqrt()
    } else {
        c * (a - 0.5)
    }
}

/// matte.signed_distance.
fn signed(a: &[f32], w: usize, h: usize) -> Vec<f32> {
    let inside = |i: usize| a[i] >= 0.5;
    let partial = |i: usize| a[i] > EPS && a[i] < 1.0 - EPS;
    let step = |i: usize, j: usize| inside(i) != inside(j) && !partial(i) && !partial(j);
    let edge: Vec<bool> = (0..w * h).into_par_iter().map(|i| {
        let (x, y) = (i % w, i / w);
        partial(i) || (x > 0 && step(i, i - 1)) || (x + 1 < w && step(i, i + 1)) || (y > 0 && step(i, i - w)) || (y + 1 < h && step(i, i + w))
    }).collect();
    if !edge.par_iter().any(|e| *e) {
        return vec![if a.iter().any(|v| *v >= 0.5) { -FAR } else { FAR }; w * h];
    }
    // each edge pixel's outward normal and the distance from its middle to the edge
    let lines: Vec<[f32; 3]> = (0..w * h).into_par_iter().map(|i| {
        if !edge[i] {
            return [0.0; 3];
        }
        let (x, y) = (i % w, i / w);
        let (l, r, u, d) = (x.saturating_sub(1), (x + 1).min(w - 1), y.saturating_sub(1), (y + 1).min(h - 1));
        let v = |x: usize, y: usize| a[y * w + x];
        let gx = 0.125 * ((v(r, u) - v(l, u)) + 2.0 * (v(r, y) - v(l, y)) + (v(r, d) - v(l, d)));
        let gy = 0.125 * ((v(l, d) - v(l, u)) + 2.0 * (v(x, d) - v(x, u)) + (v(r, d) - v(r, u)));
        let g = gx.hypot(gy);
        let (nx, ny) = if g > 1e-6 { (-gx / g, -gy / g) } else { (1.0, 0.0) };
        [nx, ny, offset(a[i], nx, ny)]
    }).collect();
    let (dist, from) = cv::distance(&edge, w, h);
    (0..w * h).into_par_iter().map(|i| {
        let side = if inside(i) { -1.0 } else { 1.0 };
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        if !edge[i] {
            let mut best = f32::INFINITY;
            for dy in -2..=2i64 {
                for dx in -2..=2i64 {
                    let (ex, ey) = (x + dx, y + dy);
                    if ex < 0 || ey < 0 || ex >= w as i64 || ey >= h as i64 {
                        continue;
                    }
                    let j = ey as usize * w + ex as usize;
                    if edge[j] {
                        let [nx, ny, o] = lines[j];
                        let line = o - (nx * dx as f32 + ny * dy as f32);
                        if line.abs() < best.abs() {
                            best = line;
                        }
                    }
                }
            }
            if best.is_finite() {
                return side * best.abs().max(0.5);
            }
        }
        lines[from[i] as usize][2] + side * dist[i]
    }).collect()
}

impl Field {
    /// Of a layer's coverage `a` (`w` x `h`) for a frame `frame` px wide, true to `past` layer px outside the figure.
    fn new(a: &[f32], w: usize, h: usize, frame: u32, at: Option<[f64; 2]>, past: f64) -> Field {
        let k = w as f64 / frame as f64;
        let (x0, y0, x1, y1) = a.par_chunks(w).enumerate().filter_map(|(y, row)| {
            let first = row.iter().position(|v| *v > 0.0)?;
            Some((first, y, row.iter().rposition(|v| *v > 0.0)? + 1, y + 1))
        }).reduce(|| (w, h, 0, 0), |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)));
        if x1 <= x0 {
            return Field { d: vec![FAR], w: 1, h: 1, at0: [0, 0], k, at: None };
        }
        let m = past.ceil() as usize + 8;
        let (x0, y0, x1, y1) = (x0.saturating_sub(m), y0.saturating_sub(m), (x1 + m).min(w), (y1 + m).min(h));
        let (w, a) = (x1 - x0, (y0..y1).flat_map(|y| &a[y * w + x0..y * w + x1]).copied().collect::<Vec<f32>>());
        let h = y1 - y0;
        let d = signed(&a, w, h);
        let deepest = d.par_iter().copied().reduce(|| f32::INFINITY, f32::min);
        let o = [x0 as f64, y0 as f64];
        let (from, depth) = match at {
            None => (centroid(&a, w, h), (0.35 * -deepest as f64).max(1.0)),
            Some(p) => ([0, 1].map(|i| (p[i] + 0.5) * k - 0.5 - o[i]), 0.5 * k),
        };
        let at = within(&d, w, h, from, depth, deepest).map(|p| [0, 1].map(|i| (p[i] + o[i] + 0.5) / k - 0.5));
        Field { d, w, h, at0: [x0, y0], k, at }
    }

    /// The distance at a frame px (matte.AlphaField.sample), in frame px.
    fn sample(&self, x: f64, y: f64) -> f64 {
        let (x, y) = ((x + 0.5) * self.k - 0.5 - self.at0[0] as f64, (y + 0.5) * self.k - 0.5 - self.at0[1] as f64);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = ((x - x0) as f32, (y - y0) as f32);
        let v = |i: i64, j: i64| {
            let (x, y) = ((x0 as i64 + i).clamp(0, self.w as i64 - 1), (y0 as i64 + j).clamp(0, self.h as i64 - 1));
            self.d[y as usize * self.w + x as usize]
        };
        let near = (v(0, 0) * (1.0 - fx) + v(1, 0) * fx) * (1.0 - fy) + (v(0, 1) * (1.0 - fx) + v(1, 1) * fx) * fy;
        if near.abs() >= 3.0 {
            return near as f64 / self.k;
        }
        let weights = |f: f32| {
            let (f2, f3) = (f * f, f * f * f);
            [0.5 * (-f3 + 2.0 * f2 - f), 0.5 * (3.0 * f3 - 5.0 * f2 + 2.0), 0.5 * (-3.0 * f3 + 4.0 * f2 + f), 0.5 * (f3 - f2)]
        };
        let (wx, wy) = (weights(fx), weights(fy));
        let row = |j: usize| (0..4).map(|i| wx[i] * v(i as i64 - 1, j as i64 - 1)).sum::<f32>();
        (0..4).map(|j| wy[j] * row(j)).sum::<f32>() as f64 / self.k
    }

    /// How large the shape must be round `c`, turned by `turn` degrees, to cover the frame (None: at no size it does).
    fn cover_scale(&self, c: [f64; 2], (w, h): (u32, u32), turn: f64) -> Option<f64> {
        let (s, co) = turn.to_radians().sin_cos();
        let side = |n: u32| {
            let m = n.min(240);
            (0..m).map(move |i| i as f64 * (n as f64 - 1.0) / (m as f64 - 1.0).max(1.0)).collect::<Vec<_>>()
        };
        let (xs, ys) = (side(w), side(h));
        let covered = |scale: f64| ys.par_iter().all(|y| {
            let dy = y - c[1];
            xs.iter().all(|x| {
                let dx = x - c[0];
                self.sample(c[0] + (co * dx + s * dy) / scale, c[1] + (-s * dx + co * dy) / scale) * scale <= -1.5
            })
        });
        let (mut lo, mut hi) = (1.0e-3f64, 1.0e4f64);
        if !covered(hi) {
            return None;
        }
        for _ in 0..40 {
            let mid = (lo * hi).sqrt();
            if covered(mid) { hi = mid } else { lo = mid }
        }
        Some(hi)
    }
}

fn centroid(a: &[f32], w: usize, h: usize) -> [f64; 2] {
    let (t, x, y) = a.par_chunks(w).enumerate().map(|(y, row)| {
        let (t, x) = row.iter().enumerate().fold((0.0f64, 0.0f64), |(t, sx), (x, &v)| (t + v as f64, sx + v as f64 * x as f64));
        (t, x, t * y as f64)
    }).reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    if t <= 1e-6 { [(w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0] } else { [x / t, y / t] }
}

/// `p`, or the nearest place `depth` px inside the shape (its deepest, where none is; None: no shape).
fn within(d: &[f32], w: usize, h: usize, p: [f64; 2], depth: f64, deepest: f32) -> Option<[f64; 2]> {
    let near = |v: f64, n: usize| (v.round_ties_even().max(0.0) as usize).min(n - 1);
    if (d[near(p[1], h) * w + near(p[0], w)] as f64) <= -depth {
        return Some(p);
    }
    let level = if deepest as f64 <= -depth { -depth } else if deepest < 0.0 { deepest as f64 + 1e-3 } else { return None };
    let best = d.par_chunks(w).enumerate().filter_map(|(y, row)| {
        row.iter().enumerate().filter(|(_, v)| **v as f64 <= level)
            .map(|(x, _)| ((x as f64 - p[0]).powi(2) + (y as f64 - p[1]).powi(2), y, x))
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    best.map(|(_, y, x)| [x as f64, y as f64])
}

/// The sizes that fill the frame, by all they depend on: one for every frame of a shape that grows.
static FILLS: Mutex<Option<HashMap<String, f64>>> = Mutex::new(None);

fn input(m: &Matte) -> Input {
    Input::Png(m.path.clone(), Kind::Own)
}

fn field(cx: &Ctx, m: &Matte, d: &Decoded, past: f64) -> Result<Field> {
    let Decoded::Sized(px, [w, h]) = d else { bail!("grown: {}: not a layer read at its own size", m.path) };
    let a: Vec<f32> = px.par_iter().map(|v| (v & 255) as f32 / 255.0).collect();
    Ok(Field::new(&a, *w as usize, *h as usize, cx.w, m.at, past * *w as f64 / cx.w as f64))
}

impl Effect for Grown {
    fn inputs(&self) -> Vec<Input> {
        let mut v = vec![input(&self.matte), input(&self.full)];
        v.extend(self.back.inputs());
        v.extend(self.plate.inputs());
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (rest, inside) = files[2..].split_at(self.back.inputs().len());
        let f = field(cx, &self.matte, &files[0], self.edge.map_or(0.0, |e| e.width))?;
        let key = format!("{:?} {:?} {w} {h}", self.full, self.turn[1].to_bits());
        let known = FILLS.lock().unwrap().get_or_insert_default().get(&key).copied();
        let need = match known {
            Some(v) => v,
            None => {
                let other;
                let full = if self.full == self.matte { &f } else { other = field(cx, &self.full, &files[1], 0.0)?; &other };
                let Some(c) = full.at else { bail!("{}: no figure on it, so it cannot fill the frame", self.full.path) };
                let Some(v) = full.cover_scale(c, (w, h), self.turn[1]) else {
                    bail!("{}: its shape cannot fill the frame from {:.0}, {:.0}, which is not inside the figure (\"subject\" always can)",
                          self.full.path, c[0], c[1]);
                };
                FILLS.lock().unwrap().get_or_insert_default().insert(key, v);
                v
            }
        };
        let back = self.back.draw(cx, rest)?;
        let Some(c) = f.at else {
            let dst = cx.dst.clone();
            super::figure::copy(cx, &back, &dst, w, h);
            return Ok(Drawn::Dst);
        };
        // the plate has its own scratch: the back is set aside before the other picture is drawn
        let n = super::figure::plane_bytes(w, h);
        let kept = cx.scratch("grown.back", n);
        super::figure::copy(cx, &back, &kept, w, h);
        let plate = self.plate.draw(cx, inside)?;
        let top = (need * COVER_MARGIN).max(self.scale.1.unwrap_or(0.0));
        let scale = self.scale.0 * (top / self.scale.0).powf(self.p);
        let turn = self.turn[0] + (self.turn[1] - self.turn[0]) * self.p;
        let (s, co) = turn.to_radians().sin_cos();
        // the part of the field the frame reads
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for [x, y] in [[0.0, 0.0], [w as f64, 0.0], [0.0, h as f64], [w as f64, h as f64]] {
            let (dx, dy) = (x - c[0], y - c[1]);
            let q = [c[0] + (co * dx + s * dy) / scale, c[1] + (-s * dx + co * dy) / scale];
            let q = [0, 1].map(|i| (q[i] + 0.5) * f.k - f.at0[i] as f64);
            b = [b[0].min(q[0]), b[1].min(q[1]), b[2].max(q[0]), b[3].max(q[1])];
        }
        let lo = |v: f64, n: usize| ((v - 4.0).floor().max(0.0) as usize).min(n - 1);
        let hi = |v: f64, n: usize| ((v + 4.0).ceil().max(1.0) as usize).min(n);
        let (x0, y0) = (lo(b[0], f.w), lo(b[1], f.h));
        let (x1, y1) = (hi(b[2], f.w).max(x0 + 1), hi(b[3], f.h).max(y0 + 1));
        let part: Vec<f32> = if x1 - x0 == f.w { f.d[y0 * f.w..y1 * f.w].to_vec() } else {
            (y0..y1).flat_map(|y| &f.d[y * f.w + x0..y * f.w + x1]).copied().collect()
        };
        let part = cx.table("grown.field", &part);
        let (width, colour) = self.edge.as_ref().map_or((0.0, [0.0; 3]), |e| (e.width as f32, e.color));
        let p = Params { w, h, n: (x0 + f.at0[0]) as u32, m: (y0 + f.at0[1]) as i32, flag: self.edge.is_some() as u32, sw: (x1 - x0) as u32, sh: (y1 - y0) as u32, k: 0,
                         a: [c[0] as f32, c[1] as f32, scale as f32, width], b: [co as f32, s as f32, 0.0, 0.0],
                         colour: [colour[0], colour[1], colour[2], f.k as f32] };
        let dst = cx.dst.clone();
        kit::pass(cx, SRC, "grown", &p, &[(1, &kept), (2, &dst), (3, &plate), (7, &part)], (w, h));
        Ok(Drawn::Dst)
    }
}
