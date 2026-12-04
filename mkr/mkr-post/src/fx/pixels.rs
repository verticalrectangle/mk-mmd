//! pixels: the picture as chunky pixel art (mkmmd.gpufx.pixels works out the numbers; shaders/fx_pixels.wgsl). The
//! frame is cut into cells of `cell` px from its top-left corner, and every cell is one flat colour: the most common
//! colour of its samples (never their mean). A figure (its layer, carried by the map that lays it: a sheet's, or none
//! for the cut's own shot) is redrawn on that grid with a canvas pixel of outline round it and a checker for its drop
//! shadow, its shade in a checker with its lit tone, lines between its parts; squashed about its pivot when it lands
//! as a stamp does, sparkles thrown off it. The ground is kept on the grid, or through the palette's ramps in ordered
//! dither, held from frame to frame at its own pictures a second. A mask keeps the figure or the ground as it was.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, Cutout, plane_bytes};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = include_str!("../shaders/fx_pixels.wgsl");

/// The palette's ramps a ground is dithered through (mkmmd.core.pixels.ramps): each stop (r, g, b, its luma), the cool
/// ramp's then the warm's; which one (`mode`: 0 cool, 1 warm, 2 each cell's warmth picks, times `warmth` plus `lean`),
/// the luma levels stretched to 0..1 and the picture held for (`hold`: its key and the frame it is of: a step of the
/// ground's pictures a second; None: every frame its own).
#[derive(Debug, Clone, Deserialize)]
pub struct Dither {
    pub cool: Vec<[f32; 4]>,
    pub warm: Vec<[f32; 4]>,
    pub mode: u32,
    pub warmth: f32,
    pub lean: f32,
    pub levels: [f32; 2],
    #[serde(default)]
    pub hold: Option<(String, i64)>,
}

impl Dither {
    /// The ramps' stops as the kernels read them (at least one word).
    pub fn stops(&self) -> Vec<[f32; 4]> {
        let mut v: Vec<[f32; 4]> = self.cool.iter().chain(&self.warm).copied().collect();
        if v.is_empty() {
            v.push([0.0; 4]);
        }
        v
    }
}

/// A sparkle thrown off the figure: where (u, v: its box's half width and height from its middle), its shape (the
/// arm of a plus sign in cells: 0 a dot) and colour.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Spark {
    pub at: [f32; 2],
    pub arm: u32,
    pub color: [f32; 3],
}

/// The pixel look on this frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Pixels {
    /// A canvas pixel (px).
    pub cell: u32,
    /// The figure (its layer and the map that lays it; no plate: its picture is the frame's); None: none.
    #[serde(default)]
    pub figure: Option<Cutout>,
    /// 0 everything, 1 the figure (the ground as it was), 2 the ground (the figure as it was).
    pub part: u32,
    #[serde(default)]
    pub dither: Option<Dither>,
    pub shade: bool,
    pub lines: bool,
    /// The outline's colour (None: no outline) and the drop shadow's (None: none) with its offset (cells).
    #[serde(default)]
    pub outline: Option<[f32; 3]>,
    #[serde(default)]
    pub shadow: Option<([f32; 3], [i32; 2])>,
    /// The ground where none is to be read.
    pub back: [f32; 3],
    /// The colour of the picture's own drawn lines, kept whole a canvas pixel wide where a quarter of a cell is
    /// theirs (None: sampled as any colour).
    #[serde(default)]
    pub ink: Option<[f32; 3]>,
    /// The squash (x, y: 1 at rest) about the figure's foot.
    pub squash: [f32; 2],
    #[serde(default)]
    pub sparks: Vec<Spark>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    cell: u32,
    gw: u32,
    gh: u32,
    flags: u32,
    part: u32,
    ramp: u32,
    ncool: u32,
    nwarm: u32,
    nspark: u32,
    taps: u32,
    dx: i32,
    dy: i32,
    reach: u32,
    pad: u32,
    sx: f32,
    sy: f32,
    px: f32,
    py: f32,
    lo: f32,
    hi: f32,
    warmth: f32,
    lean: f32,
    line: [f32; 4],
    shade: [f32; 4],
    back: [f32; 4],
    ink: [f32; 4],
}

/// Cells a shade looks for its lit tone in.
const REACH: u32 = 6;

fn run(cx: &mut Ctx, entry: &'static str, p: &Params, bind: &[(u32, &wgpu::Buffer)], groups: (u32, u32)) {
    let k = cx.kernel("fx_pixels", SRC, entry);
    let u = cx.uniform(p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, groups);
}

impl Effect for Pixels {
    fn inputs(&self) -> Vec<Input> {
        self.figure.as_ref().map(|f| f.inputs()).unwrap_or_default()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let cell = self.cell.max(1);
        let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let mut p = Params {
            w, h, cell, gw, gh, part: self.part, taps: cell.min(8), reach: REACH, sx: 1.0, sy: 1.0,
            back: [self.back[0], self.back[1], self.back[2], 0.0], ..Default::default()
        };
        // the figure's coverage over the frame, and its foot and box (the squash's pivot, the sparkles' ring)
        let mut cov = src.clone();
        let mut sparks: Vec<[f32; 4]> = Vec::new();
        if let Some(c) = &self.figure {
            let support = figure::support(cx, c, &files[0]);
            let found = match support {
                Some(None) => None,
                Some(Some([x0, y0, x1, y1])) => Some([x0 as f32, y0 as f32, x1 as f32, y1 as f32]),
                None => Some([0.0, 0.0, w as f32, h as f32]),
            };
            if let Some([x0, y0, x1, y1]) = found {
                let plane = cx.scratch("pixels.cov", plane_bytes(w, h));
                figure::cut(cx, c, files, &plane, None);
                cov = plane;
                p.flags |= 1;
                p.sx = self.squash[0];
                p.sy = self.squash[1];
                p.px = 0.5 * (x0 + x1);
                p.py = y1;
                let (mx, my, hw, hh) = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0));
                for s in &self.sparks {
                    sparks.push([mx + s.at[0] * hw, my + s.at[1] * hh, s.arm as f32, 0.0]);
                    sparks.push([s.color[0], s.color[1], s.color[2], 0.0]);
                }
            }
        }
        if let Some(d) = &self.dither {
            p.flags |= 2;
            p.ramp = d.mode;
            p.ncool = d.cool.len() as u32;
            p.nwarm = d.warm.len() as u32;
            p.lo = d.levels[0];
            p.hi = d.levels[1];
            p.warmth = d.warmth;
            p.lean = d.lean;
        }
        if self.shade {
            p.flags |= 4;
        }
        if let Some(c) = self.ink {
            p.flags |= 64;
            p.ink = [c[0], c[1], c[2], 0.0];
        }
        if self.lines {
            p.flags |= 8;
        }
        if let Some(c) = self.outline {
            p.flags |= 16;
            p.line = [c[0], c[1], c[2], 0.0];
        }
        if let Some((c, [dx, dy])) = self.shadow {
            p.flags |= 32;
            p.shade = [c[0], c[1], c[2], 0.0];
            (p.dx, p.dy) = (dx, dy);
        }
        p.nspark = (sparks.len() / 2) as u32;
        if sparks.is_empty() {
            sparks.push([0.0; 4]);
        }
        let cells = plane_bytes(gw, gh);
        let fig = cx.scratch("pixels.fig", cells);
        let gnd = cx.scratch("pixels.gnd", cells);
        let gnd2 = cx.scratch("pixels.gnd2", cells);
        let outc = cx.scratch("pixels.out", cells);
        let groups = crate::gpu::tiles(gw, gh);
        run(cx, "sample", &p, &[(1, &src), (3, &cov), (4, &fig), (5, &gnd)], groups);
        // a dithered ground held at its pictures a second: the step's first frame's ground, read again
        if let Some((key, frame)) = self.dither.as_ref().and_then(|d| d.hold.as_ref()) {
            let (held, of) = cx.held(&format!("pixels.{key}.{cell}"), cells);
            if of == Some(*frame) {
                cx.enc.copy_buffer_to_buffer(&held, 0, &gnd, 0, cells);
            } else {
                cx.enc.copy_buffer_to_buffer(&gnd, 0, &held, 0, cells);
                cx.hold(&format!("pixels.{key}.{cell}"), *frame);
            }
        }
        run(cx, "fill", &p, &[(5, &gnd), (6, &gnd2)], groups);
        let ramps = cx.table("pixels.ramps", &self.dither.as_ref().map(|d| d.stops()).unwrap_or(vec![[0.0; 4]]));
        let sp = cx.table("pixels.sparks", &sparks);
        run(cx, "look", &p, &[(4, &fig), (6, &gnd2), (7, &outc), (8, &ramps), (9, &sp)], groups);
        run(cx, "expand", &p, &[(1, &src), (2, &dst), (3, &cov), (6, &gnd2), (7, &outc), (8, &ramps)], cx.tiles());
        cx.mark("pixels");
        Ok(Drawn::Dst)
    }
}
