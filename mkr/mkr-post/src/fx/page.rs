//! page: the picture turned over as a sheet of paper rolled round a cylinder, the next one under it (pageturn;
//! shaders/fx_page.wgsl). Drawn after a frame's effects it is also the loop's wrap: the sheet is this frame as finished
//! and the page under it the clip's first frame, kept by a `hold` op (kit::Plate's `held`).

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Plate, Source};
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_page", include_str!("../shaders/fx_page.wgsl"));
const GRAIN: f32 = 0.035;
const SHADOW: [f64; 2] = [0.45, 0.3];
const STEP: u32 = 4;
pub const LIGHT: [f64; 3] = [-0.45, -0.55, 0.70];

/// The roll on this frame: the way the sheet goes (`normal`), where its line starts (`from`) and is now (`line`, px
/// along the normal), the cylinder's radius (px), the paper's back, how much of the picture shows through it, and how
/// dark its shadow is (pageturn).
#[derive(Debug, Clone, Deserialize)]
pub struct Page {
    pub normal: [f64; 2],
    pub from: f64,
    pub line: f64,
    pub radius: f64,
    pub back: [f32; 3],
    pub through: f64,
    pub shadow: f64,
    #[serde(default)]
    pub plate: Plate,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    print: u32,
    pad1: u32,
    n: [f32; 2],
    c: f32,
    r: f32,
    light: [f32; 4],
    half: [f32; 4],
    back: [f32; 4],
    through: f32,
    shadow: f32,
    pad2: f32,
    pad3: f32,
}

impl Effect for Page {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if !self.lifted() {
            return Ok(Drawn::Src);
        }
        let plate = self.plate.draw(cx, files)?;
        self.turn(cx, &plate, Print::Picture)?;
        Ok(Drawn::Dst)
    }
}

/// What of a frame is turned: its picture, a layer to be laid over it later (straight colours, an alpha), or a coverage.
#[derive(Clone, Copy, PartialEq)]
pub enum Print {
    Picture,
    Layer,
    Cover,
}

impl Page {
    /// Whether the sheet has lifted anywhere.
    pub fn lifted(&self) -> bool {
        self.line < self.from
    }

    /// `cx.src` turned over `under` into `cx.dst`.
    pub fn turn(&self, cx: &mut Ctx, under: &wgpu::Buffer, print: Print) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let grain = kit::grain(cx, 3, GRAIN)?;
        let norm = |v: [f64; 3]| {
            let l = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.map(|x| (x / l) as f32)
        };
        let light = norm(LIGHT);
        let half = norm([light[0] as f64, light[1] as f64, light[2] as f64 + 1.0]);
        let p = Params {
            w, h, print: print as u32, pad1: 0, n: self.normal.map(|v| v as f32), c: self.line as f32, r: self.radius as f32,
            light: kit::v4(light), half: kit::v4(half), back: kit::v4(self.back), through: self.through as f32,
            shadow: self.shadow as f32, pad2: 0.0, pad3: 0.0,
        };
        // the sheet's shadow: what is lifted, moved away from the light and blurred, at a quarter of the size
        let caster = cx.scratch("page.caster", n);
        kit::pass(cx, SRC, "caster", &p, &[(2, &caster)], (w, h));
        let (sw, sh) = (w.div_ceil(STEP), h.div_ceil(STEP));
        let (small, moved, t) = (cx.scratch("kit.small", plane_bytes(sw, sh)), cx.scratch("kit.moved", plane_bytes(sw, sh)),
                                 cx.scratch("kit.t", n));
        figure::resize_area(cx, &caster, (w, h), &small, (sw, sh));
        let off = SHADOW[1] * self.radius / STEP as f64;
        let l = light.map(|v| v as f64);
        let away = l[0].hypot(l[1]);
        let m = figure::inverse(&[1.0, 0.0, (-l[0] / away * off) as f32, 0.0, 1.0, (-l[1] / away * off) as f32]);
        warp(cx, &small, (sw, sh), &moved, (sw, sh), &m, figure::BORDER_CONSTANT, [0.0; 3]);
        figure::blur(cx, &moved, &moved, &t, sw, sh, (SHADOW[0] * self.radius / STEP as f64).max(0.5));
        figure::resize_linear(cx, &moved, (sw, sh), &caster, (w, h));
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        if print == Print::Picture {
            kit::pass(cx, SRC, "page", &p, &[(1, &src), (2, &dst), (3, under), (4, &caster), (5, &grain)], (w, h));
        } else {
            kit::pass(cx, SRC, "turned", &p, &[(1, &src), (2, &dst), (3, under), (4, &caster)], (w, h));
        }
        Ok(())
    }
}
