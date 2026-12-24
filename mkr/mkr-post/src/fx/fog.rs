//! fog: sheets of drifting noise laid over the picture (haze.fog, HazeFx._fog; shaders/fx_fog.wgsl), worked out
//! at a small size (WORK px on the short side) and enlarged, as the reference does.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::fields::{NoiseCall, Region, noise_tables};
use super::figure::{plane_bytes, resize_linear};
use super::kit::{self, Source};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SMALL: Source = ("fx_fog_sheets", concat!(include_str!("../shaders/fields.wgsl"), "\n",
                                                include_str!("../shaders/fx_fog_sheets.wgsl")));
const SRC: Source = ("fx_fog", include_str!("../shaders/fx_fog.wgsl"));
const WORK: f64 = 270.0;
const SHEET: [f32; 2] = [0.75, 0.55];
const TURN: f64 = 25.0;
const SLOW: f64 = 0.35;
const MORPH: f64 = 0.15;

/// The entry (haze's normalised `fog`) at clip second `t`; `s` its strength (0..1).
#[derive(Debug, Clone, Deserialize)]
pub struct Fog {
    pub colors: Vec<[f32; 3]>,
    pub density: f64,
    pub scale: f64,
    pub speed: f64,
    pub angle: f64,
    pub layers: u32,
    pub detail: u32,
    pub floor: f64,
    pub veil: f64,
    pub blend: String,
    pub seed: i64,
    pub t: f64,
    pub s: f64,
    #[serde(default)]
    pub mask: Option<Region>,
}

/// One octave of one sheet: its shift and scale of the lattice, its weight; `last` closes the sheet (its share of the
/// clear air taken off, `total` the octaves' weights added up).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Octave {
    ox: f32,
    oy: f32,
    f: f32,
    dx: f32,
    dy: f32,
    amp: f32,
    total: f32,
    sheet: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sheets {
    w: u32,
    h: u32,
    octaves: u32,
    colors: u32,
    cell: f32,
    floor: f32,
    unfloor: f32,
    pad: f32,
    colour: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    mask: u32,
    screen: u32,
    a: f32,
    veil: f32,
    pad0: f32,
    pad1: f32,
}

impl Fog {
    /// The octaves of every sheet and their noise calls.
    fn plan(&self) -> (Vec<Octave>, Vec<NoiseCall>) {
        let (mut octaves, mut calls) = (Vec::new(), Vec::new());
        for layer in 0..self.layers {
            let way = (self.angle + TURN * layer as f64).to_radians();
            let run = self.speed / self.scale * (1.0 - SLOW).powi(layer as i32) * self.t;
            let (mut amp, mut total) = (1.0f64, 0.0f64);
            for o in 0..self.detail {
                calls.push(kit::noise_call(MORPH * self.t * (1.0 + 0.5 * o as f64) + 5.0 * layer as f64,
                                           (self.seed + 31 * layer as i64 + 7 * o as i64) as i32));
                total += amp;
                octaves.push(Octave {
                    ox: (way.cos() * run) as f32, oy: (-way.sin() * run) as f32, f: (1u32 << o) as f32,
                    dx: (17.3 * layer as f64) as f32, dy: (9.1 * o as f64) as f32, amp: amp as f32, total: 0.0, sheet: 0.0,
                });
                amp *= 0.5;
            }
            if let Some(l) = octaves.last_mut() {
                l.total = total as f32;
                l.sheet = SHEET[(layer > 0) as usize];
            }
        }
        (octaves, calls)
    }
}

impl Effect for Fog {
    fn inputs(&self) -> Vec<Input> {
        kit::region_input(&self.mask)
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 || self.density <= 0.0 {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let short = w.min(h) as f64;
        let k = (short / WORK).max(1.0);
        let (sw, sh) = (kit::round(w as f64 / k).max(2) as u32, kit::round(h as f64 / k).max(2) as u32);
        let (octaves, calls) = self.plan();
        let mut colour = [[0.0f32; 4]; 4];
        for (o, c) in colour.iter_mut().zip(&self.colors) {
            *o = kit::v4(*c);
        }
        let small = cx.scratch("fog.small", plane_bytes(sw, sh));
        let table = cx.table("fog.octaves", &octaves);
        let (cubic, calls) = noise_tables(cx, &calls);
        let p = Sheets { w: sw, h: sh, octaves: octaves.len() as u32, colors: self.colors.len() as u32,
                         cell: (self.scale * short / k) as f32, floor: self.floor as f32,
                         unfloor: (1.0 - self.floor) as f32, pad: 0.0, colour };
        kit::pass(cx, SMALL, "sheets", &p, &[(2, &small), (3, &table), (10, &cubic), (11, &calls)], (sw, sh));
        let wide = cx.scratch("fog.wide", plane_bytes(w, h));
        resize_linear(cx, &small, (sw, sh), &wide, (w, h));
        let (reg, mask) = kit::region(cx, self.mask.as_ref(), files.first());
        let p = Params { w, h, mask, screen: (self.blend == "screen") as u32, a: (self.density * self.s) as f32,
                         veil: self.veil as f32, pad0: 0.0, pad1: 0.0 };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "fog", &p, &[(1, &src), (2, &dst), (3, &wide), (4, &reg)], (w, h));
        Ok(Drawn::Dst)
    }
}
