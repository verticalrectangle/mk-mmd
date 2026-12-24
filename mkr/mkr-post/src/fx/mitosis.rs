//! mitosis: the figure divides like a cell on each hit (mitosis, mitosis; shaders/fx_mitosis.wgsl):
//! copies drawn apart from their middle, a membrane round them where their softened coverage crosses a level.

use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{self, Cutout, plane_bytes};
use super::kit::{self, Source};
use super::{Ctx, Decoded, Drawn, Effect, Input, masked};
use crate::pngio::Kind;

const SRC: Source = ("fx_mitosis", include_str!("../shaders/fx_mitosis.wgsl"));
const FIELD: u32 = 4;
const SHRINK: f64 = 0.68;
const PULL: f64 = 0.25;
const RING: [f64; 2] = [0.28, 3.0];
const MARGIN: i64 = 2;

/// The entry (mitosis' normalised `mitosis`) at clip second `t`: `s` its strength (0..1), `hits` its hits on
/// their frames; the figure on this frame, `first` its layer on the span's first frame, which its size is taken from;
/// `cytoplasm`, `membrane` and the `ground` behind it (None: the picture, the figure's place filled in from round it when
/// `heal`).
#[derive(Debug, Clone, Deserialize)]
pub struct Mitosis {
    pub figure: Cutout,
    pub first: String,
    pub heal: bool,
    pub split: f64,
    pub max: usize,
    pub gap: f64,
    pub tilt: f64,
    pub fit: f64,
    pub body: f64,
    pub alpha: f64,
    pub wobble: f64,
    pub seed: u64,
    pub cytoplasm: [f32; 3],
    pub membrane: [f32; 3],
    #[serde(default)]
    pub ground: Option<[f32; 3]>,
    pub t: f64,
    pub s: f64,
    pub hits: Vec<f64>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    /// The part of the frame the figure is cut from (x0, y0, x1, y1).
    part: [f32; 4],
    cytoplasm: [f32; 4],
    membrane: [f32; 4],
}

/// One cell: the map from the frame to the figure's own place.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Cell {
    m: [f32; 4],
    o: [f32; 4],
}

/// The box of what cut-out `c` covers half or more on the frame, its layer decoded in `layer`.
fn half_box(cx: &mut Ctx, layer: &Arc<Decoded>, c: &Cutout) -> Result<Option<[f64; 4]>> {
    let got = if c.warp.is_none() {
        let half = super::first_over(cx.levels, 0.4999);
        half.and_then(|half| layer.cover()?.bbox(half))
    } else {
        // as the warp leaves it, which only the card has
        let cov = cx.scratch("mitosis.cov", plane_bytes(cx.w, cx.h));
        figure::cut(cx, c, std::slice::from_ref(layer), &cov, None);
        masked::box_over(cx, &cov, 0.5f32.next_down())?
    };
    Ok(got.map(|b| b.map(f64::from)))
}

impl Mitosis {
    /// The cells in the figure's sizes from its middle: (place, scale, angle, stretch), and how far each is grown
    /// (mitosis: divisions, state, cells).
    fn cells(&self, size: [f64; 2]) -> Vec<([f64; 2], f64, f64, f64)> {
        let mut hits = self.hits.clone();
        hits.sort_by(f64::total_cmp);
        let mut starts: Vec<f64> = Vec::new();
        for t in hits {
            if starts.len() >= self.max {
                break;
            }
            if starts.last().is_none_or(|l| t >= l + self.split - 1e-9) {
                starts.push(t);
            }
        }
        let done: Vec<f64> = starts.iter().copied().filter(|s| self.t >= s + self.split).collect();
        let phase = starts.iter().find(|&&s| s <= self.t && self.t < s + self.split).map_or(0.0, |s| (self.t - s) / self.split);
        let since = done.last().map_or(f64::INFINITY, |s| self.t - (s + self.split));
        let generations = done.len();
        let mut rng = Rng::new(&[self.seed, 4421][..]);
        let mut out = vec![([0.0; 2], 1.0, 0.0, 0.0)];
        for k in 1..=generations + (phase > 0.0) as usize {
            let raw = if k <= generations { 1.0 } else { phase };
            let p = raw * raw * (3.0 - 2.0 * raw);
            let flat = k % 2 == 1;
            let a = (if flat { 0.0 } else { 90.0 } + (rng.random() * 2.0 - 1.0) * self.tilt).to_radians();
            let way = [a.cos(), -a.sin()];
            let pull = if k > generations { PULL * (PI * raw).sin() }
                       else if k == generations && since.is_finite() {
                           -self.wobble * (-since / RING[0]).exp() * (2.0 * PI * RING[1] * since).cos()
                       } else { 0.0 };
            let half = |sign: f64| out.iter().map(move |(at, s, ..)| {
                let s2 = s * (1.0 + (SHRINK - 1.0) * p);
                let d = 0.5 * size[!flat as usize] * s2 * (1.0 + self.gap) * p * sign;
                ([at[0] + way[0] * d, at[1] + way[1] * d], s2, a, pull)
            }).collect::<Vec<_>>();
            out = [half(1.0), half(-1.0)].concat();
        }
        out
    }
}

impl Effect for Mitosis {
    fn inputs(&self) -> Vec<Input> {
        let mut v = self.figure.inputs();
        v.push(Input::Png(self.first.clone(), Kind::Luma));
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (wi, hi) = (cx.w, cx.h);
        let (w, h) = (wi as f64, hi as f64);
        if self.s <= 0.0 {
            return Ok(Drawn::Src);
        }
        let first = Cutout { layer: self.first.clone(), ..self.figure.clone() };
        let rest = files.last().map_or(Ok(None), |f| half_box(cx, f, &first))?;
        let (Some(rest), Some(now)) = (rest, half_box(cx, &files[0], &self.figure)?) else { return Ok(Drawn::Src) };
        // the cells in short sides round the figure's middle, then drawn in until they fit (mitosis.fit)
        let short = w.min(h);
        let size = [(rest[2] - rest[0]) / short, (rest[3] - rest[1]) / short];
        let centre = [0.5 * (rest[0] + rest[2]) / short, 0.5 * (rest[1] + rest[3]) / short];
        let cells = self.cells(size);
        let frame = [w / short, h / short];
        let (mut k, mut shift) = (1.0f64, [0.0; 2]);
        let mut ends = [[0.0; 2]; 2];
        for i in 0..2 {
            let reach = |c: &([f64; 2], f64, f64, f64)| 0.5 * size[i] * c.1 * (1.0 + c.3.abs());
            ends[i] = [cells.iter().map(|c| c.0[i] - reach(c)).fold(f64::MAX, f64::min),
                       cells.iter().map(|c| c.0[i] + reach(c)).fold(f64::MIN, f64::max)];
            k = k.min(self.fit * frame[i] / (ends[i][1] - ends[i][0]).max(1e-9));
        }
        for i in 0..2 {
            let (lo, hi) = (centre[i] + k * ends[i][0], centre[i] + k * ends[i][1]);
            let edge = 0.5 * frame[i] * (1.0 - self.fit);
            shift[i] = (edge - lo).max(0.0) - (hi - (frame[i] - edge)).max(0.0);
        }
        let step = [0.5 * (now[0] + now[2] - rest[0] - rest[2]), 0.5 * (now[1] + now[3] - rest[1] - rest[3])];
        let mid = [0.5 * (now[0] + now[2]), 0.5 * (now[1] + now[3])];
        let mut laid: Vec<([f64; 2], f64, f64, f64)> = cells.iter().map(|&(at, s, a, pull)| {
            let s = s * k;
            ([(centre[0] + k * at[0] + shift[0]) * short + step[0] * s, (centre[1] + k * at[1] + shift[1]) * short + step[1] * s], s, a, pull)
        }).collect();
        laid.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]));
        let mean = laid.iter().map(|c| c.1).sum::<f64>() / laid.len() as f64;
        let table: Vec<Cell> = laid.iter().map(|&(at, s, a, pull)| {
            let (sin, cos) = (-a.sin(), a.cos());
            let (sx, sy) = (1.0 / (s * (1.0 + pull)), 1.0 / (s * (1.0 - 0.5 * pull)));
            let m = [cos * cos * sx + sin * sin * sy, cos * sin * (sx - sy), cos * sin * (sx - sy), sin * sin * sx + cos * cos * sy];
            Cell { m: m.map(|v| v as f32), o: [at[0] as f32, at[1] as f32, mid[0] as f32, mid[1] as f32] }
        }).collect();
        // the figure cut out, and what is behind it
        let n = plane_bytes(wi, hi);
        let (cov, rgb) = (cx.scratch("mitosis.cov", n), cx.scratch("mitosis.rgb", n));
        let pic = figure::cut(cx, &self.figure, &files[..files.len() - 1], &cov, Some(&rgb)).unwrap_or_else(|| cx.src.clone());
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let base = Params { w: wi, h: hi, n: table.len() as u32, pad: 0,
                            part: [(now[0] as i64 - MARGIN).max(0) as f32, (now[1] as i64 - MARGIN).max(0) as f32,
                                   (now[2] as i64 + MARGIN).min(wi as i64) as f32, (now[3] as i64 + MARGIN).min(hi as i64) as f32],
                            cytoplasm: [self.cytoplasm[0], self.cytoplasm[1], self.cytoplasm[2], self.alpha as f32],
                            membrane: kit::v4(self.membrane) };
        let picture = cx.scratch("mitosis.pic", n);
        kit::pass(cx, SRC, "join", &base, &[(1, &pic), (2, &picture), (3, &cov)], (wi, hi));
        match self.ground {
            Some(c) => figure::fill(cx, &dst, wi, hi, c),
            None if self.heal => self.healed(cx, &src, &dst, &files[0], &base)?,
            None => figure::copy(cx, &src, &dst, wi, hi),
        }
        // the cells' coverage at a quarter of the size, softened; its slope's light; both at the full size
        let (fw, fh) = ((wi / FIELD).max(2), (hi / FIELD).max(2));
        let (pw, ph) = ((base.part[2] - base.part[0]) as u32, (base.part[3] - base.part[1]) as u32);
        let (sw, sh) = ((pw / FIELD).max(1), (ph / FIELD).max(1));
        let (part, small) = (cx.scratch("mitosis.part", plane_bytes(pw, ph)), cx.scratch("mitosis.small", plane_bytes(sw, sh)));
        kit::pass(cx, SRC, "part_of", &Params { w: pw, h: ph, pad: wi, ..base }, &[(1, &cov), (2, &part)], (pw, ph));
        figure::resize_area(cx, &part, (pw, ph), &small, (sw, sh));
        let field = cx.scratch("mitosis.field", plane_bytes(fw, fh));
        let cells_b = cx.table("mitosis.cells", &table);
        let q = [fw as f32 / wi as f32, fh as f32 / hi as f32];
        let p = Params { w: fw, h: fh, membrane: [q[0], q[1], sw as f32, sh as f32], ..base };
        kit::pass(cx, SRC, "spread", &p, &[(1, &small), (2, &field), (4, &cells_b)], (fw, fh));
        let (t, slope) = (cx.scratch("kit.t", n), cx.scratch("mitosis.slope", plane_bytes(fw, fh)));
        figure::blur(cx, &field, &field, &t, fw, fh, (self.body * short * mean / FIELD as f64).max(0.5));
        kit::pass(cx, SRC, "light", &p, &[(1, &field), (2, &slope)], (fw, fh));
        let wide = cx.scratch("mitosis.wide", n);
        figure::resize_linear(cx, &slope, (fw, fh), &wide, (wi, hi));
        kit::pass(cx, SRC, "divide", &base, &[(1, &picture), (2, &dst), (3, &wide), (4, &cells_b)], (wi, hi));
        if self.s < 1.0 {
            figure::mix(cx, &src, &dst, wi, hi, self.s);
        }
        Ok(Drawn::Dst)
    }
}

impl Mitosis {
    /// mitosis.ground: the picture with the figure's place filled in from what is round it, by halves.
    fn healed(&self, cx: &mut Ctx, src: &wgpu::Buffer, dst: &wgpu::Buffer, layer: &Arc<Decoded>, base: &Params) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        let packed = cx.upload(&Input::Png(self.figure.layer.clone(), Kind::Luma), layer);
        let own = cx.scratch("mitosis.own", plane_bytes(w, h));
        figure::unpack(cx, &packed, &own, w, h);
        let mut levels = vec![(cx.scratch_at("mitosis.level", 0, plane_bytes(w, h)), w, h)];
        kit::pass(cx, SRC, "outside", base, &[(1, src), (2, &levels[0].0), (3, &own)], (w, h));
        while levels.last().is_some_and(|l| l.1.min(l.2) > 2) {
            let (from, sw, sh) = levels.last().unwrap().clone();
            let (dw, dh) = (sw.div_ceil(2), sh.div_ceil(2));
            let to = cx.scratch_at("mitosis.level", levels.len(), plane_bytes(dw, dh));
            figure::resize_area(cx, &from, (sw, sh), &to, (dw, dh));
            levels.push((to, dw, dh));
        }
        let (mut fill, mut fw, mut fh) = levels.pop().unwrap();
        kit::pass(cx, SRC, "even", &Params { w: fw, h: fh, ..*base }, &[(2, &fill)], (fw, fh));
        while let Some((level, lw, lh)) = levels.pop() {
            let up = cx.scratch_at("mitosis.up", levels.len(), plane_bytes(lw, lh));
            figure::resize_linear(cx, &fill, (fw, fh), &up, (lw, lh));
            kit::pass(cx, SRC, "fill_in", &Params { w: lw, h: lh, ..*base }, &[(1, &level), (2, &up)], (lw, lh));
            (fill, fw, fh) = (up, lw, lh);
        }
        kit::pass(cx, SRC, "put", base, &[(1, src), (2, dst), (3, &own), (5, &fill)], (w, h));
        Ok(())
    }
}
