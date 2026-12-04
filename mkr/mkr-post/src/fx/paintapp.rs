//! paintapp: a toy paint app as pixel art on a grid (mkmmd.gpufx.paintgrid plans it; docs/design.md: Toy paint app,
//! the pixel style). Everything it draws is decided per cell of a grid of `cell` px from the frame's top left corner,
//! at the cell's middle (shaders/fx_paintapp.wgsl): the picture drawn back into a rect on the canvas (`base`), the
//! bucket's fills (each a colour region of the grid found again on this frame round its seed, spread out from it in
//! city-block steps and laid in a pattern), and its layers of shapes in order (the paint on the canvas, the chrome, a
//! transition's held picture blown or carried away, the cursor). A held transition reads the frame before its cut as
//! this op left it after the layer `hold` names: it is copied there on that frame and kept (Ctx::held) for the frames
//! after. Python works out every shape (its geometry in px, its colours from the palette) on the frame.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = include_str!("../shaders/fx_paintapp.wgsl");

/// The picture drawn back into a rect on the canvas: the rect (px), the canvas's rect and colour round it, its checker
/// shadow's colour and offset (cells).
#[derive(Debug, Clone, Deserialize)]
pub struct Base {
    pub rect: [f32; 4],
    pub canvas: [f32; 4],
    pub back: [f32; 3],
    pub shadow: [f32; 3],
    pub offset: f32,
}

/// A bucket fill: its seed cell (x, y), the tolerance on each channel, how far it has spread (cells, city-block), its
/// opacity (dithered), its pattern and the pattern's size (cells), its colours (`second` None: the pattern's other
/// cells keep the picture), and how many rounds of row and column relaxing find its distances.
#[derive(Debug, Clone, Deserialize)]
pub struct Fill {
    pub seed: [u32; 2],
    pub tol: f32,
    pub radius: f32,
    pub opacity: f32,
    pub pattern: u32,
    pub k: u32,
    pub first: [f32; 3],
    #[serde(default)]
    pub second: Option<[f32; 3]>,
    pub rounds: u32,
}

/// A sprite's tile (mkmmd.gpufx.figure.tile_files: premultiplied rgb and coverage, w x h vec4 float32), laid at the
/// texel offset the shapes name (the tiles one after another in the order given).
#[derive(Debug, Clone, Deserialize)]
pub struct TileFile {
    pub rgba: String,
    pub size: [u32; 2],
}

/// Where the blocks of the held picture still rest: blocks `block` cells wide, `cols` across, a flag each.
#[derive(Debug, Clone, Deserialize)]
pub struct Rest {
    pub block: u32,
    pub cols: u32,
    pub flags: Vec<u32>,
}

/// A layer of shapes (eight vec4 each: shaders/fx_paintapp.wgsl, Shape), topmost last; with `rest`, the held
/// picture's resting blocks under them.
#[derive(Debug, Clone, Deserialize)]
pub struct Layer {
    pub shapes: Vec<[f32; 32]>,
    #[serde(default)]
    pub rest: Option<Rest>,
}

/// The held picture: known by `key`, of frame `of`; `hold` (on that frame): copied after layer `after` (-1: after
/// the fills), else read by the layers.
#[derive(Debug, Clone, Deserialize)]
pub struct Held {
    pub key: String,
    pub of: i64,
    pub hold: bool,
    pub after: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Paintapp {
    pub cell: u32,
    #[serde(default)]
    pub base: Option<Base>,
    #[serde(default)]
    pub fills: Vec<Fill>,
    pub layers: Vec<Layer>,
    #[serde(default)]
    pub verts: Vec<[f32; 2]>,
    #[serde(default)]
    pub tiles: Vec<TileFile>,
    #[serde(default)]
    pub held: Option<Held>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    cell: u32,
    gw: u32,
    gh: u32,
    first: u32,
    last: u32,
    rest: u32,
    block: u32,
    bcols: u32,
    seed: u32,
    pattern: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    d: [f32; 4],
}

fn v4(c: [f32; 3], w: f32) -> [f32; 4] {
    [c[0], c[1], c[2], w]
}

impl Paintapp {
    fn input(t: &TileFile) -> Input {
        Input::Kept { path: t.rgba.clone(), count: t.size[0] as usize * t.size[1] as usize * 4 }
    }

    fn hold(&self, cx: &mut Ctx, after: i32) {
        if let Some(h) = &self.held {
            if h.hold && h.after == after {
                let (w, h2, dst) = (cx.w, cx.h, cx.dst.clone());
                let (buf, _) = cx.held(&h.key, plane_bytes(w, h2));
                figure::copy(cx, &dst, &buf, w, h2);
                cx.hold(&h.key, h.of);
            }
        }
    }
}

impl Effect for Paintapp {
    fn inputs(&self) -> Vec<Input> {
        self.tiles.iter().map(Self::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let cell = self.cell.max(1);
        let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
        let p0 = Params { w, h, cell, gw, gh, ..Default::default() };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        match &self.base {
            Some(b) => {
                let u = cx.uniform(&Params { a: b.rect, b: v4(b.back, 0.0), c: v4(b.shadow, b.offset), d: b.canvas, ..p0 });
                let k = cx.kernel("fx_paintapp", SRC, "base");
                cx.pass(&k, &[(0, &u), (1, &src), (2, &dst)], cx.tiles());
            }
            None => cx.copy_src_to_dst(),
        }
        if !self.fills.is_empty() {
            let dist = cx.scratch("paintapp.dist", gw as u64 * gh as u64 * 4);
            let (region, rows, cols, fill) = (cx.kernel("fx_paintapp", SRC, "region"),
                                              cx.kernel("fx_paintapp", SRC, "rows"),
                                              cx.kernel("fx_paintapp", SRC, "cols"),
                                              cx.kernel("fx_paintapp", SRC, "fill"));
            for f in &self.fills {
                let seed = f.seed[1].min(gh - 1) * gw + f.seed[0].min(gw - 1);
                let u = cx.uniform(&Params {
                    seed, pattern: f.pattern, k: f.k, a: [f.tol, f.radius, f.opacity, 0.0], b: v4(f.first, 1.0),
                    c: f.second.map_or([0.0; 4], |c| v4(c, 1.0)), ..p0
                });
                cx.pass(&region, &[(0, &u), (2, &dst), (3, &dist)], crate::gpu::tiles(gw, gh));
                for _ in 0..f.rounds.max(1) {
                    cx.pass(&rows, &[(0, &u), (3, &dist)], (gh.div_ceil(64), 1));
                    cx.pass(&cols, &[(0, &u), (3, &dist)], (gw.div_ceil(64), 1));
                }
                cx.pass(&fill, &[(0, &u), (2, &dst), (3, &dist)], cx.tiles());
            }
        }
        self.hold(cx, -1);
        let all: Vec<[f32; 32]> = self.layers.iter().flat_map(|l| l.shapes.iter().copied()).collect();
        let uses_held = self.layers.iter().any(|l| l.rest.is_some())
            || all.iter().any(|s| s[0] as u32 == 5);
        let held = match &self.held {
            Some(hd) if uses_held && !hd.hold => {
                let (buf, of) = cx.held(&hd.key, plane_bytes(w, h));
                if of != Some(hd.of) {
                    bail!("paintapp: the held picture {} should be of frame {} but is of {of:?} (a chunk of frames \
                           started inside a transition)", hd.key, hd.of);
                }
                buf
            }
            _ => {
                if uses_held {
                    bail!("paintapp: a layer reads the held picture but the op holds none");
                }
                cx.table("held", &[0.0f32; 4])
            }
        };
        if all.is_empty() && self.held.as_ref().is_none_or(|h| !h.hold) {
            return Ok(Drawn::Dst);
        }
        let shapes = if all.is_empty() { cx.table("shapes", &[[0.0f32; 32]]) } else { cx.table("shapes", &all) };
        let verts = if self.verts.is_empty() { cx.table("verts", &[[0.0f32; 2]; 2]) } else { cx.table("verts", &self.verts) };
        let tiles = if self.tiles.is_empty() {
            cx.table("tiles", &[0.0f32; 4])
        } else {
            let total: u64 = self.tiles.iter().map(|t| t.size[0] as u64 * t.size[1] as u64 * 16).sum();
            let joined = cx.scratch("paintapp.tiles", total);
            let mut at = 0u64;
            for (t, d) in self.tiles.iter().zip(files) {
                let b = cx.upload(&Self::input(t), d);
                let n = t.size[0] as u64 * t.size[1] as u64 * 16;
                cx.enc.copy_buffer_to_buffer(&b, 0, &joined, at, n);
                at += n;
            }
            joined
        };
        let cells = cx.scratch("paintapp.cells", gw as u64 * gh as u64 * 16);
        let pass = cx.kernel("fx_paintapp", SRC, "cells_pass");
        let (lay, lay_held) = (cx.kernel("fx_paintapp", SRC, "lay"), cx.kernel("fx_paintapp", SRC, "lay_held"));
        let mut first = 0u32;
        for (i, l) in self.layers.iter().enumerate() {
            let last = first + l.shapes.len() as u32;
            if last > first || l.rest.is_some() {
                let (rest, block, bcols) = match &l.rest {
                    Some(r) => (cx.table("rest", &r.flags), r.block.max(1), r.cols),
                    None => (cx.table("rest", &[0u32]), 1, 1),
                };
                let u = cx.uniform(&Params { first, last, rest: l.rest.is_some() as u32, block, bcols, ..p0 });
                cx.pass(&pass, &[(0, &u), (4, &shapes), (5, &verts), (6, &tiles), (7, &held), (8, &cells), (9, &rest)],
                        crate::gpu::tiles(gw, gh));
                if l.rest.is_some() {
                    cx.pass(&lay_held, &[(0, &u), (2, &dst), (7, &held), (8, &cells)], cx.tiles());
                } else {
                    cx.pass(&lay, &[(0, &u), (2, &dst), (8, &cells)], cx.tiles());
                }
            }
            first = last;
            self.hold(cx, i as i32);
        }
        Ok(Drawn::Dst)
    }
}
