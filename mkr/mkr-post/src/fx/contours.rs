//! contours: bands leaving a figure's outline and travelling outward as contours of her silhouette, laid behind her
//! (mkmmd.core.contours; mkmmd.gpufx.contours gives each band's place). The figure layer's coverage seeds a jump flood
//! (each pixel's nearest pixel of the figure, by passes of halving steps), each pixel outside her lies that far from
//! her outline, and a band `r` .. `r + w` px out is painted there in its stripes, from the outline outward, their edges
//! antialiased; the bands are laid oldest first and kept off the figure by her coverage (shaders/fx_contours.wgsl).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_contours.wgsl");
/// The most bands a frame lays, and stripes a band has.
const BANDS: usize = 32;
const STRIPES: usize = 4;

/// A band on this frame: its inner edge `r` px out from the outline, `w` px wide, its opacity `a`.
#[derive(Debug, Clone, Deserialize)]
pub struct Band {
    pub r: f32,
    pub w: f32,
    pub a: f32,
}

/// The figure drawn in the picture itself: its pixels within `tol` (an RGB distance over sqrt 3) of `color`, fading out
/// by twice it.
#[derive(Debug, Clone, Deserialize)]
pub struct Ink {
    pub color: [f32; 3],
    pub tol: f32,
}

/// The figure layer (`figure`) or the `ink` the picture draws her in, the bands, oldest first, and the stripes each
/// band is painted in, from the outline out; `close` px: gaps in her outline narrower than twice it closed first
/// (0: none); `ground`: a band paints only where the picture is the ground beside the outline it left (within `gtol`).
#[derive(Debug, Clone, Deserialize)]
pub struct Contours {
    #[serde(default)]
    pub figure: Option<String>,
    #[serde(default)]
    pub ink: Option<Ink>,
    pub bands: Vec<Band>,
    pub colors: Vec<[f32; 3]>,
    #[serde(default)]
    pub close: f32,
    #[serde(default)]
    pub ground: bool,
    #[serde(default)]
    pub gtol: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    step: u32,
    nbands: u32,
    nstripes: u32,
    ink: u32,
    tol: f32,
    pad: u32,
    color: [f32; 4],
    close: f32,
    ground: u32,
    gtol: f32,
    pad1: f32,
}

impl Effect for Contours {
    fn inputs(&self) -> Vec<Input> {
        self.figure.iter().map(|f| Input::Png(f.clone(), Kind::Luma)).collect()
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.bands.len() > BANDS || self.colors.is_empty() || self.colors.len() > STRIPES {
            bail!("contours: {} bands of {} stripes (at most {BANDS} of 1 to {STRIPES})", self.bands.len(),
                  self.colors.len());
        }
        if self.figure.is_some() == self.ink.is_some() {
            bail!("contours: a figure layer or an ink, one of them");
        }
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let fig = match &self.figure {
            Some(_) => cx.upload(&self.inputs()[0], &inputs[0]),
            None => cx.table("contours.nofig", &[0u32]),
        };
        let mut base = Params { w: cx.w, h: cx.h, nbands: self.bands.len() as u32,
                                nstripes: self.colors.len() as u32, close: self.close.max(0.0),
                                ground: self.ground as u32, gtol: self.gtol, ..Default::default() };
        if let Some(i) = &self.ink {
            (base.ink, base.tol, base.color) = (1, i.tol, [i.color[0], i.color[1], i.color[2], 0.0]);
        }
        let seeds = flood(cx, &fig, base);
        let outside = if base.close > 0.0 {
            let n = (cx.w as u64) * (cx.h as u64) * 4;
            let first = cx.scratch_at("contours.far", 0, n);
            let u = cx.uniform(&base);
            let k = cx.kernel("fx_contours", SRC, "seed_out");
            cx.pass(&k, &[(0, &u), (5, &seeds), (6, &first)], cx.tiles());
            jump(cx, "contours.far", base)
        } else {
            cx.table("contours.nofar", &[u32::MAX])
        };
        let mut table: Vec<[f32; 4]> = self.bands.iter().map(|b| [b.r, b.w, b.a, 0.0]).collect();
        table.extend(self.colors.iter().map(|c| [c[0], c[1], c[2], 0.0]));
        let bands = cx.table("contours.bands", &table);
        let u = cx.uniform(&base);
        let k = cx.kernel("fx_contours", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &fig), (4, &lut), (5, &seeds), (7, &bands),
                      (9, &outside)], cx.tiles());
        Ok(Drawn::Dst)
    }
}

/// Each pixel's nearest pixel of the figure (half covered or more: hers; her packed coverage `fig`, or with `base.ink`
/// the picture's pixels of the ink), by a jump flood: a buffer of `y << 16 | x` per pixel (u32::MAX where the figure is
/// nowhere), one of two kept scratch buffers.
fn flood(cx: &mut Ctx, fig: &wgpu::Buffer, base: Params) -> wgpu::Buffer {
    let (w, h, src, lut) = (cx.w, cx.h, cx.src.clone(), cx.lut.clone());
    let first = cx.scratch_at("contours.seed", 0, (w as u64) * (h as u64) * 4);
    let u = cx.uniform(&base);
    let k = cx.kernel("fx_contours", SRC, "seed");
    cx.pass(&k, &[(0, &u), (1, &src), (3, fig), (4, &lut), (5, &first)], cx.tiles());
    jump(cx, "contours.seed", base)
}

/// The jump flood's passes over the seeds in the first of the two scratch buffers known by `label`: the one holding
/// each pixel's nearest seed at the end.
fn jump(cx: &mut Ctx, label: &'static str, base: Params) -> wgpu::Buffer {
    let (w, h) = (cx.w, cx.h);
    let n = (w as u64) * (h as u64) * 4;
    let seeds = [cx.scratch_at(label, 0, n), cx.scratch_at(label, 1, n)];
    let k = cx.kernel("fx_contours", SRC, "flood");
    let mut step = w.max(h).next_power_of_two() / 2;
    let mut at = 0;
    while step >= 1 {
        let u = cx.uniform(&Params { step, ..base });
        cx.pass(&k, &[(0, &u), (5, &seeds[at]), (6, &seeds[1 - at])], cx.tiles());
        at = 1 - at;
        step /= 2;
    }
    seeds[at].clone()
}

/// Each pixel's distance (px, f32) from the outline of the figure whose packed coverage `fig` is, into `out`: to its
/// nearest pixel of hers (`flood`) less half a pixel, so -0.5 on her and about 0 on her edge; 1e9 with no figure.
pub fn field(cx: &mut Ctx, fig: &wgpu::Buffer, out: &wgpu::Buffer) {
    let base = Params { w: cx.w, h: cx.h, ..Default::default() };
    let seeds = flood(cx, fig, base);
    let u = cx.uniform(&base);
    let k = cx.kernel("fx_contours", SRC, "field");
    cx.pass(&k, &[(0, &u), (5, &seeds), (8, out)], cx.tiles());
}
