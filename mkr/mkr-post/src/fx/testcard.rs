//! testcard: a television test card round the picture, which shows in its circle and opens to fill the frame
//! (eralook: card_ground, testcard; eralook.card_layout; shaders/fx_testcard.wgsl). The card is drawn
//! once; its words come as coverages (fx/inks.rs).

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::inks::{self, Ink};
use super::kit::{self, Poly, Source};
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_testcard", include_str!("../shaders/fx_testcard.wgsl"));
const GRATINGS: [f64; 6] = [18.0, 12.0, 8.0, 6.0, 4.5, 3.5];

/// The card's inks: its white and black, the colours round its edge, its bars' rows.
#[derive(Debug, Clone, Deserialize)]
pub struct CardInks {
    pub white: [f32; 3],
    pub black: [f32; 3],
    pub accents: Vec<[f32; 3]>,
    pub rows: Vec<Vec<[f32; 3]>>,
}

/// The entry (eralook's normalised `testcard`) on this frame: `centre` what of the picture is in the middle
/// of the circle (px), `share` how far the circle has opened, `labels` its words' boxes and letters laid over it.
#[derive(Debug, Clone, Deserialize)]
pub struct Testcard {
    pub at: [f64; 2],
    pub radius: f64,
    pub zoom: f64,
    pub grid: f64,
    pub ground: [f32; 3],
    pub line: [f32; 3],
    pub inks: CardInks,
    pub centre: [f64; 2],
    pub share: f64,
    #[serde(default)]
    pub labels: Vec<Ink>,
    pub s: f64,
}

type Rect = [f64; 4];

/// Where the card's parts are (eralook.card_layout).
pub struct Layout {
    s: f64,
    period: f64,
    edge: f64,
    circle: [f64; 3],
    bars: Vec<Rect>,
    wedge: Vec<Rect>,
    gratings: Vec<Rect>,
    corners: [Rect; 4],
}

impl Testcard {
    pub fn layout(&self, w: f64, h: f64) -> Layout {
        let s = w.min(h);
        let p = s / self.grid;
        let e = 0.42 * p;
        let (cx, cy, r) = (self.at[0] * w, self.at[1] * h, self.radius * s);
        let rows = self.inks.rows.len() as f64;
        let bar = 0.8 * p / rows;
        let bars: Vec<Rect> = (0..self.inks.rows.len()).map(|i| {
            let y = e + 0.12 * p + i as f64 * bar;
            [e + 0.12 * p, y, w - e - 0.12 * p, y + bar]
        }).collect();
        let inner = [e + 0.12 * p, e + 0.12 * p + rows * bar + 0.15 * p, w - e - 0.12 * p, h - e - 0.12 * p];
        let foot = cy + r + 1.2 * 0.24 * p + 1.0;
        let step = 0.5 * p;
        let (mut wedge, mut gratings) = (Vec::new(), Vec::new());
        let across = w >= h;
        let room = if across { (cx - r - inner[0]).min(inner[2] - cx - r) } else { (cy - r - inner[1]).min(inner[3] - foot) };
        let gap = (0.35 * p).min(0.25 * room);
        let wide = (0.85 * p).min(room - 2.0 * gap);
        if wide >= 0.3 * p {
            for k in 0..6 {
                let (a, b) = (k as f64 * step, (k + 1) as f64 * step);
                if across {
                    let (wx, gx, top) = (cx - r - gap - wide, cx + r + gap, cy - 3.0 * step);
                    wedge.push([wx, top + a, wx + wide, top + b]);
                    gratings.push([gx, top + a, gx + wide, top + b]);
                } else {
                    let (wy, gy, left) = (cy - r - gap - wide, foot + gap, cx - 3.0 * step);
                    wedge.push([left + a, wy, left + b, wy + wide]);
                    gratings.push([left + a, gy, left + b, gy + wide]);
                }
            }
        }
        let c = 0.8 * p;
        let [x0, y0, x1, y1] = inner;
        Layout { s, period: p, edge: e, circle: [cx, cy, r], bars, wedge, gratings,
                 corners: [[x0, y0, x0 + c, y0 + c], [x1 - c, y0, x1, y0 + c], [x0, y1 - c, x0 + c, y1], [x1 - c, y1 - c, x1, y1]] }
    }

    /// The card's flat parts in the order they are laid: a box in a colour, or in stripes.
    fn parts(&self, l: &Layout, w: f64, h: f64) -> Vec<Part> {
        let mut out = Vec::new();
        let rect = |b: Rect, c: [f32; 3]| Part { area: b.map(|v| v as f32), colour: kit::v4(c), other: [0.0; 4], stripe: [0.0; 4] };
        let (white, black) = (self.inks.white, self.inks.black);
        let e = l.edge;
        let half = l.period / 2.0;
        for side in 0..4 {
            let n = if side < 2 { w } else { h };
            let k0 = (n / 2.0 / half).ceil() as i64 + 1;
            let shift = if side == 3 { half / 2.0 } else { 0.0 };
            for k in -k0..=k0 {
                let (a, b) = (n / 2.0 + k as f64 * half + shift, n / 2.0 + (k + 1) as f64 * half + shift);
                let even = k.rem_euclid(2) == 0;
                let acc = &self.inks.accents;
                out.push(match side {
                    0 => rect([a, 0.0, b, e], if even { acc[k.div_euclid(2).rem_euclid(acc.len() as i64) as usize] } else { white }),
                    1 => rect([a, h - e, b, h], if even { black } else { white }),
                    2 => rect([0.0, a, e, b], if even { white } else { black }),
                    _ => rect([w - e, a, w, b], if even { black } else { white }),
                });
            }
        }
        for b in [[0.0, 0.0, e, e], [w - e, 0.0, w, e], [0.0, h - e, e, h], [w - e, h - e, w, h]] {
            out.push(rect(b, black));
        }
        for (b, row) in l.bars.iter().zip(&self.inks.rows) {
            let n = row.len() as f64;
            for (k, c) in row.iter().enumerate() {
                let at = |k: f64| b[0] + (b[2] - b[0]) * k / n;
                out.push(rect([at(k as f64), b[1], at(k as f64 + 1.0), b[3]], *c));
            }
        }
        let rim = (l.s / 400.0).max(1.0);
        let wider = |b: &Rect| [b[0] - rim, b[1] - rim, b[2] + rim, b[3] + rim];
        let last = (l.wedge.len() as f64 - 1.0).max(1.0);
        for (k, b) in l.wedge.iter().enumerate() {
            out.push(rect(wider(b), black));
            let u = k as f64 / last;
            out.push(rect(*b, std::array::from_fn(|i| (black[i] as f64 + (white[i] as f64 - black[i] as f64) * u) as f32)));
        }
        let s = l.s / 1080.0;
        let stripes = |b: &Rect, period: f64, angle: f64| {
            let (sin, cos) = angle.to_radians().sin_cos();
            let k = 2.0 * std::f64::consts::PI / period;
            let at = |v: f64, top: f64| kit::round(v).clamp(0, top as i64) as f32;
            Part { area: [at(b[0], w), at(b[1], h), at(b[2], w), at(b[3], h)], colour: kit::v4(black), other: kit::v4(white),
                   stripe: [(cos * k) as f32, (sin * k) as f32, (period / 3.0).max(1.0) as f32, 1.0] }
        };
        for (b, period) in l.gratings.iter().zip(GRATINGS) {
            out.push(rect(wider(b), black));
            out.push(stripes(b, (period * s).max(2.0), 0.0));
        }
        out.extend(l.corners.iter().map(|b| stripes(b, (9.0 * s).max(2.0), 45.0)));
        out
    }

    /// The small arrows at the middle of each side.
    fn arrows(&self, l: &Layout, w: f64, h: f64) -> Vec<Poly> {
        let (e, a) = (l.edge, 0.32 * l.period);
        [((w / 2.0, e), (0.0, -1.0)), ((w / 2.0, h - e), (0.0, 1.0)), ((e, h / 2.0), (-1.0, 0.0)), ((w - e, h / 2.0), (1.0, 0.0))]
            .iter().map(|&((x, y), (dx, dy))| {
                let (bx, by) = (x - dx * a, y - dy * a);
                let n = [-dy * a * 0.6, dx * a * 0.6];
                Poly { points: vec![[x - 0.5, y - 0.5], [bx + n[0] - 0.5, by + n[1] - 0.5], [bx - n[0] - 0.5, by - n[1] - 0.5]],
                       colour: self.inks.black, alpha: 1.0 }
            }).collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Part {
    area: [f32; 4],
    colour: [f32; 4],
    other: [f32; 4],
    /// Stripes: the way across them (radians a px), how sharp they are, 1; a flat box: 0.
    stripe: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    period: f32,
    half: f32,
    rim: f32,
    r: f32,
    centre: [f32; 4],
    ground: [f32; 4],
    line: [f32; 4],
    black: [f32; 4],
}

impl Effect for Testcard {
    fn inputs(&self) -> Vec<Input> {
        self.labels.iter().filter_map(Ink::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (wi, hi) = (cx.w, cx.h);
        let (w, h) = (wi as f64, hi as f64);
        let l = self.layout(w, h);
        let [cx_, cy, r0] = l.circle;
        let cover = [0.0, w].iter().flat_map(|x| [0.0, h].map(|y| (x - cx_).hypot(y - cy))).fold(0.0, f64::max) + 4.0;
        let parts = self.parts(&l, w, h);
        let p = Params {
            w: wi, h: hi, n: parts.len() as u32, pad: 0, period: l.period as f32, half: (l.s / 540.0).max(0.6) as f32,
            rim: (l.s / 110.0).max(1.5) as f32, r: (r0 + (cover - r0) * self.share) as f32,
            centre: [cx_ as f32, cy as f32, 0.0, 0.0], ground: kit::v4(self.ground), line: kit::v4(self.line),
            black: kit::v4(self.inks.black),
        };
        let n = plane_bytes(wi, hi);
        let key = format!("testcard.{wi}.{hi}.{:?}.{}.{}.{:?}.{:?}.{:?}", self.at, self.radius, self.grid, self.ground, self.line,
                          self.inks);
        let card = kit::once(cx, &key, n, |cx, out| {
            let table = cx.table("testcard.parts", &parts);
            kit::pass(cx, SRC, "card", &p, &[(2, out), (4, &table)], (wi, hi));
            kit::polys(cx, out, &self.arrows(&l, w, h));
            Ok(())
        })?;
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let z = self.zoom;
        let t = [cx_ - 0.5 - z * self.centre[0], cy - 0.5 - z * self.centre[1]];
        let scene = if (z - 1.0).abs() < 1e-6 && t[0].abs() < 1e-3 && t[1].abs() < 1e-3 { src.clone() } else {
            let b = cx.scratch("testcard.scene", n);
            let m = figure::inverse(&[z as f32, 0.0, t[0] as f32, 0.0, z as f32, t[1] as f32]);
            warp(cx, &src, (wi, hi), &b, (wi, hi), &m, 4, [0.0; 3]);
            b
        };
        kit::pass(cx, SRC, "open", &p, &[(1, &scene), (2, &dst), (3, &card)], (wi, hi));
        inks::lay(cx, &dst, &self.labels, files);
        if self.s < 1.0 {
            figure::mix(cx, &src, &dst, wi, hi, self.s);
        }
        Ok(Drawn::Dst)
    }
}
