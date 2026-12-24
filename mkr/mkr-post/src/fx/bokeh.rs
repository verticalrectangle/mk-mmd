//! bokeh: soft discs of light drifting before the picture (haze.discs, HazeFx._bokeh; haze.lights;
//! shaders/fx_bokeh.wgsl). The lights of a moment are worked out here from the entry's seed; the kernel adds them up,
//! each 16 x 16 tile from the lights that reach it.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::{np, rng::Rng};
use serde::Deserialize;

use super::fields::Region;
use super::kit::{self, Source};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_bokeh", include_str!("../shaders/fx_bokeh.wgsl"));
const MARGIN: f64 = 1.25;
const DISC: f64 = 0.5;
const RIM: f64 = 0.18;
const SWELL: f64 = 0.25;

/// The entry (haze's normalised `bokeh`) at clip second `t`: `s` its strength, `hits` its hit times on
/// their frames (clip seconds).
#[derive(Debug, Clone, Deserialize)]
pub struct Bokeh {
    pub index: u64,
    pub count: usize,
    pub size: [f64; 2],
    pub colors: Vec<[f32; 3]>,
    pub speed: f64,
    pub angle: f64,
    pub wander: f64,
    pub twinkle: f64,
    pub rate: f64,
    pub soft: f64,
    pub rim: f64,
    pub front: f64,
    pub pulse: f64,
    pub decay: f64,
    pub blend: String,
    pub seed: u64,
    pub t: f64,
    pub s: f64,
    pub hits: Vec<f64>,
    #[serde(default)]
    pub mask: Option<Region>,
}

/// One light: where it is (px), its radius and edge (px), its opacity, its colour, whether it lies before the figure.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Light {
    at: [f32; 2],
    r_out: f32,
    edge: f32,
    ring: f32,
    ring_w: f32,
    level: f32,
    front: u32,
    colour: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    mask: u32,
    count: u32,
    screen: u32,
    s: f32,
    rim: f32,
    pad: f32,
}

impl Bokeh {
    /// haze.lights at `t`, smallest first, swollen and lit by the hits' pulse (HazeFx.bokeh_at).
    fn plan(&self, w: u32, h: u32) -> Vec<Light> {
        let n = self.count;
        let u: Vec<f64> = Rng::new(&[self.seed, self.index, 977][..]).randoms(n * 8);
        let u = |i: usize, k: usize| u[i * 8 + k];
        let [lo, hi] = self.size;
        let rad: Vec<f64> = (0..n).map(|i| lo + (hi - lo) * u(i, 0).powf(2.2)).collect();
        let aspect = w as f64 / h as f64;
        let (fw, fh) = if aspect >= 1.0 { (aspect, 1.0) } else { (1.0, 1.0 / aspect) };
        let m = MARGIN * hi;
        let span = [fw + 2.0 * m, fh + 2.0 * m];
        let short = w.min(h) as f64;
        let age = self.hits.iter().filter(|&&x| x <= self.t + 1e-9).map(|x| self.t - x).fold(f64::INFINITY, f64::min);
        let p = self.pulse * if age.is_finite() { (-age / self.decay).exp() } else { 0.0 };
        let swell = 1.0 + SWELL * p;
        let tau = 2.0 * std::f64::consts::PI;
        let order = np::argsort(&rad);
        let front = kit::round(self.front * n as f64) as usize;
        order.iter().enumerate().map(|(k, &i)| {
            let head = (self.angle + (u(i, 1) * 2.0 - 1.0) * 60.0 * self.wander).to_radians();
            let pace = self.speed * (0.5 + u(i, 2));
            let sway = self.wander * 0.04 * (tau * (0.07 + 0.1 * u(i, 5)) * self.t + tau * u(i, 6)).sin();
            let at = |a: usize, vel: f64, across: f64| {
                np::py_mod(u(i, 3 + a) * span[a] + vel * pace * self.t + across * sway, span[a]) - m
            };
            let (x, y) = (at(0, head.cos(), head.sin()), at(1, -head.sin(), head.cos()));
            let level = 1.0 - self.twinkle * 0.5
                * (1.0 + (tau * (self.rate * (0.6 + 0.8 * u(i, 5)) * self.t + u(i, 7))).sin());
            let c = ((u(i, 6) * self.colors.len() as f64) as usize).min(self.colors.len() - 1);
            let r = rad[i] * short * swell;
            let edge = (self.soft * r).max(1.0);
            Light {
                at: [(x * short - 0.5) as f32, (y * short - 0.5) as f32], r_out: (r + 0.5 * edge) as f32,
                edge: edge as f32, ring: (r - 0.5 * edge) as f32, ring_w: (RIM * r).max(1.0) as f32,
                level: (DISC * level * (1.0 + p)) as f32, front: (k >= n - front) as u32, colour: kit::v4(self.colors[c]),
            }
        }).collect()
    }
}

impl Effect for Bokeh {
    fn inputs(&self) -> Vec<Input> {
        kit::region_input(&self.mask)
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 || self.count == 0 {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let lights = self.plan(w, h);
        let (reg, mask) = kit::region(cx, self.mask.as_ref(), files.first());
        let table = cx.table("bokeh", &lights);
        let p = Params { w, h, mask, count: lights.len() as u32, screen: (self.blend == "screen") as u32,
                         s: self.s as f32, rim: self.rim as f32, pad: 0.0 };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "bokeh", &p, &[(1, &src), (2, &dst), (3, &table), (4, &reg)], (w, h));
        Ok(Drawn::Dst)
    }
}
