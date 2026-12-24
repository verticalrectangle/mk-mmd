//! lasers: fans of beams sweeping over the picture (lasers, lasers; shaders/fx_lasers.wgsl): each
//! fan's beams of a colour drawn as OpenCV draws a line (fx/lines.rs), fading along their length, their glow blurred
//! round them, the light their haze catches worked out at a quarter of the size.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::tween;
use serde::Deserialize;

use super::fields::{Region, noise_tables};
use super::figure::{blur, plane_bytes, resize_area, resize_linear};
use super::kit::{self, Source};
use super::lines::{self, Segment};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_lasers", concat!(include_str!("../shaders/fields.wgsl"), "\n",
                                          include_str!("../shaders/fx_lasers.wgsl")));
const SHIFT: u32 = 4;
const PAD: i64 = 2;
const GLOW_SIGMA: f64 = 8.0;
const HAZE_SIGMA: f64 = 30.0;
const HAZE_SCALE: f64 = 0.25;
const HAZE_CELLS: f64 = 4.0;
const HAZE_DRIFT: f64 = 0.12;
const HOT: f64 = 0.15;
const ATTACK: f64 = 0.03;

/// The entry (lasers' normalised `lasers`) at clip second `t`: `s` its strength (0..1), `at` its fans'
/// origins on this frame (px), `hits` its hits on their frames, paced (lasers.paced).
#[derive(Debug, Clone, Deserialize)]
pub struct Lasers {
    pub from: f64,
    pub count: usize,
    pub spread: f64,
    pub aim: f64,
    pub sweep: f64,
    pub fan: f64,
    pub rate: f64,
    pub colors: Vec<[f32; 3]>,
    pub by: String,
    pub width: f64,
    pub glow: f64,
    pub haze: f64,
    pub length: f64,
    pub fade: f64,
    pub pulse: f64,
    pub snap: f64,
    pub decay: f64,
    pub mirror: bool,
    pub blend: String,
    pub seed: i64,
    pub at: Vec<[f64; 2]>,
    pub t: f64,
    pub s: f64,
    pub hits: Vec<f64>,
    #[serde(default)]
    pub mask: Option<Region>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    mw: u32,
    pad: u32,
    first: u32,
    fade: f32,
    length: f32,
    a: f32,
    ox: f32,
    oy: f32,
    b: f32,
    mask: u32,
    colour: [f32; 4],
}

impl Lasers {
    /// lasers.state: (hits so far, which way the fans lean, how far they are open, how bright they are).
    fn state(&self) -> (usize, f64, f64, f64) {
        if self.hits.is_empty() {
            let ph = 2.0 * std::f64::consts::PI * self.rate * (self.t - self.from);
            return (0, ph.sin(), 0.5 + 0.5 * (2.0 * ph).cos(), 1.0);
        }
        let side = |k: usize| if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let past = self.hits.iter().filter(|&&h| h <= self.t).count();
        let Some(last) = past.checked_sub(1).map(|i| self.hits.iter().filter(|&&h| h <= self.t).nth(i).unwrap()) else {
            return (0, side(0), 0.0, 1.0 - self.pulse);
        };
        let age = self.t - last;
        let u = if self.snap <= 0.0 { 1.0 } else { tween::Ease::InOut.at(age / self.snap) };
        let lean = side(past - 1) + (side(past) - side(past - 1)) * u;
        let rise = if age >= ATTACK { 1.0 } else { 1.0 - (1.0 - age / ATTACK).powi(2) };
        let flash = rise * (-(age - ATTACK).max(0.0) / self.decay).exp();
        (past, lean, flash, 1.0 - self.pulse + self.pulse * flash)
    }

    /// lasers.fan: fan `i`'s beams, (angle, colour).
    fn beams(&self, i: usize, (k, side, opened, _): (usize, f64, f64, f64)) -> Vec<(f64, usize)> {
        let flip = self.mirror && i % 2 == 1;
        let aim = if flip { 180.0 - self.aim } else { self.aim } + if flip { -1.0 } else { 1.0 } * self.sweep * side;
        let spread = self.spread * (1.0 - self.fan * (1.0 - opened));
        let n = self.count;
        (0..n).map(|j| {
            let a = if n == 1 { aim } else { aim - 0.5 * spread + spread * j as f64 / (n - 1) as f64 };
            (a, (k + if self.by == "beam" { j } else { i }) % self.colors.len())
        }).collect()
    }
}

/// Liang and Barsky's clip of a segment to a box (lasers.clip_segment).
fn clip(p: [f64; 2], q: [f64; 2], b: [f64; 4]) -> Option<([f64; 2], [f64; 2])> {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let (mut u0, mut u1) = (0.0f64, 1.0f64);
    for (pk, qk) in [(-dx, p[0] - b[0]), (dx, b[2] - p[0]), (-dy, p[1] - b[1]), (dy, b[3] - p[1])] {
        if pk == 0.0 {
            if qk < 0.0 {
                return None;
            }
        } else if pk < 0.0 {
            u0 = u0.max(qk / pk);
        } else {
            u1 = u1.min(qk / pk);
        }
    }
    (u0 <= u1).then(|| ([p[0] + u0 * dx, p[1] + u0 * dy], [p[0] + u1 * dx, p[1] + u1 * dy]))
}

impl Effect for Lasers {
    fn inputs(&self) -> Vec<Input> {
        kit::region_input(&self.mask)
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let px = w.min(h) as f64 / 1080.0;
        let st = self.state();
        let thick = kit::round(self.width * px).max(1);
        let length = self.length * h as f64;
        let sg = GLOW_SIGMA * px;
        let pad = PAD + thick;
        let (mw, mh) = (w + 2 * pad as u32, h + 2 * pad as u32);
        let k = (1i64 << SHIFT) as f64;
        let m = 3.0 * sg;
        let bounds = [-m, -m, w as f64 - 1.0 + m, h as f64 - 1.0 + m];
        // one mask a fan and colour, in the order the reference adds them
        let mut masks: Vec<(usize, usize, Vec<Segment>)> = Vec::new();
        for (i, o) in self.at.iter().enumerate() {
            for (a, c) in self.beams(i, st) {
                let at = match masks.iter().position(|m| m.0 == i && m.1 == c) {
                    Some(at) => at,
                    None => {
                        masks.push((i, c, Vec::new()));
                        masks.len() - 1
                    }
                };
                let r = a.to_radians();
                if let Some((a, b)) = clip(*o, [o[0] + length * r.cos(), o[1] - length * r.sin()], bounds) {
                    let q = |v: f64| kit::round((v + pad as f64) * k);
                    masks[at].2.push([q(a[0]), q(a[1]), q(b[0]), q(b[1]), 255, thick, 3]);
                }
            }
        }
        masks.retain(|m| !m.2.is_empty());
        let n = plane_bytes(w, h);
        let lit = cx.scratch("lasers.lit", n);
        let total = cx.scratch("lasers.total", n);
        let base = Params { w, h, mw, pad: pad as u32, ..Default::default() };
        kit::pass(cx, SRC, "clear", &base, &[(2, &lit)], (w, h));
        if !masks.is_empty() {
            let cov = cx.scratch("lasers.mask", masks.len() as u64 * mw as u64 * mh as u64 * 4);
            let segs: Vec<&[Segment]> = masks.iter().map(|m| &m.2[..]).collect();
            lines::draw(cx, &segs, SHIFT, (mw, mh), &cov);
            for (j, (i, c, _)) in masks.iter().enumerate() {
                let p = Params { first: j as u32 * mw * mh, fade: self.fade as f32, length: length as f32,
                                 ox: self.at[*i][0] as f32, oy: self.at[*i][1] as f32, colour: kit::v4(self.colors[*c]),
                                 ..base };
                kit::pass(cx, SRC, "beam", &p, &[(2, &lit), (3, &cov)], (w, h));
            }
        }
        // the beams' own light and the white of their middles; their glow; what the haze catches of them
        let root = (2.0 * std::f64::consts::PI).sqrt();
        kit::pass(cx, SRC, "core", &Params { a: HOT as f32, ..base }, &[(1, &lit), (2, &total)], (w, h));
        let (t1, t2) = (cx.scratch("lasers.t1", n), cx.scratch("lasers.t2", n));
        if self.glow > 0.0 {
            blur(cx, &lit, &t2, &t1, w, h, sg);
            let a = (self.glow * root * sg / thick as f64) as f32;
            kit::pass(cx, SRC, "add", &Params { a, ..base }, &[(1, &t2), (2, &total)], (w, h));
        }
        if self.haze > 0.0 {
            let side = |v: u32| kit::round(v as f64 * HAZE_SCALE).max(1) as u32;
            let (sw, sh) = (side(w), side(h));
            resize_area(cx, &lit, (w, h), &t1, (sw, sh));
            blur(cx, &t1, &t1, &t2, sw, sh, HAZE_SIGMA * px * HAZE_SCALE);
            let cell = sw.min(sh) as f64 / HAZE_CELLS;
            let (cubic, calls) = noise_tables(cx, &[kit::noise_call(HAZE_DRIFT * self.t, self.seed as i32)]);
            let p = Params { w: sw, h: sh, a: (self.haze * root * HAZE_SIGMA * px / thick as f64) as f32,
                             length: cell as f32, ox: (HAZE_DRIFT * self.t) as f32, oy: (0.5 * HAZE_DRIFT * self.t) as f32,
                             ..Default::default() };
            kit::pass(cx, SRC, "smoke", &p, &[(2, &t1), (10, &cubic), (11, &calls)], (sw, sh));
            resize_linear(cx, &t1, (sw, sh), &t2, (w, h));
            kit::pass(cx, SRC, "add", &Params { a: 1.0, ..base }, &[(1, &t2), (2, &total)], (w, h));
        }
        let (reg, mask) = kit::region(cx, self.mask.as_ref(), files.first());
        let p = Params { a: (self.s * st.3) as f32, first: (self.blend == "screen") as u32, mask, ..base };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "lay", &p, &[(1, &src), (2, &dst), (4, &total), (5, &reg)], (w, h));
        Ok(Drawn::Dst)
    }
}
