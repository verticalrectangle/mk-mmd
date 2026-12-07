//! sleeve: a record sleeve's hard copy (mkmmd.core.sleeve; mkmmd.gpufx.sleeve works out each frame's numbers;
//! shaders/fx_sleeve.wgsl). The figure (its layer) is copied in two inks: under `level` all is ink; a light from one
//! side sinks the side of her away from it into one mass of ink (her silhouette blurred into a relief, its slope lit);
//! over that a threshold that follows the picture's own mean round each pixel keeps her features; a copier's grain
//! along the border of the two, a thin ink outline round her, a margin of paper cut by wandering scissors and lifted
//! over its shadow (or one flat silhouette of ink, `solid`), on the page or on the picture as it came; one part printed
//! flat in a spot colour a few pixels out of register; under a water line her reflection, upside down, paler, shifted,
//! torn in strips, lying down as it is keyed to; blocks of cut paper with wandering edges lifted over their shadows, and
//! ruled lines, under her or over her; mixed in by the strength. Sizes are px of the frame for a figure as tall as 0.45
//! of it or taller; a smaller figure's grain, outline and rim shrink with her (to 0.4 of theirs), its reach too.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::plane_bytes;
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_sleeve.wgsl");

/// One part printed flat in a second ink: its own layer, or the picture's colours near `match` (within `tolerance`),
/// its ink only where it is darker than `level`.
#[derive(Debug, Clone, Deserialize)]
pub struct Spot {
    #[serde(default)]
    pub layer: Option<String>,
    #[serde(default, rename = "match")]
    pub near: Vec<[f32; 3]>,
    pub color: [f32; 3],
    /// px, the print's offset (out of register).
    pub offset: [f32; 2],
    pub tolerance: f32,
    /// The threshold inside the part (its darkest folds and lines stay ink).
    pub level: f32,
}

/// The light the mass is cast by: the way to it (screen x right, y down, z to the viewer; unit), the threshold in
/// full shadow, and the reach of the relief (a share of her height).
#[derive(Debug, Clone, Deserialize)]
pub struct Light {
    pub dir: [f32; 3],
    pub mass: f32,
    pub body: f32,
}

/// The figure upside down under a water line (px of the frame): `gap` px below it, `shift` px sideways, its height
/// times `scale` (1 a mirror, less lying down), in `color`, torn across by `strips` ([below the line, height, shift],
/// px) whose edges wander `rough` px.
#[derive(Debug, Clone, Deserialize)]
pub struct Reflection {
    pub line: f32,
    pub gap: f32,
    pub shift: f32,
    pub scale: f32,
    pub color: [f32; 3],
    pub rough: f32,
    #[serde(default)]
    pub strips: Vec<[f32; 3]>,
}

/// A block of cut paper: its middle and half size (px), turned (cos, sin), its shadow (dx, dy, blur: px), colour,
/// alpha, whether it lies over the figure, and its own seed for the scissors.
#[derive(Debug, Clone, Deserialize)]
pub struct Block {
    pub at: [f32; 2],
    pub half: [f32; 2],
    pub turn: [f32; 2],
    pub shadow: [f32; 3],
    pub color: [f32; 3],
    pub alpha: f32,
    pub over: bool,
    pub seed: u32,
}

/// A ruled line from `a` to `b` (px), `half` its half width.
#[derive(Debug, Clone, Deserialize)]
pub struct Rule {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub half: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    pub over: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Sleeve {
    pub layer: String,
    pub paper: [f32; 3],
    pub ink: [f32; 3],
    pub picture: bool,
    pub solid: bool,
    pub level: f32,
    pub adapt: f32,
    /// px: the reach of the mean the threshold follows.
    pub radius: u32,
    pub grain: f32,
    /// px: the outline's width.
    pub outline: f32,
    /// px: the paper round her (0: none), and its shadow (dx, dy, blur: px).
    #[serde(default)]
    pub rim: f32,
    #[serde(default)]
    pub rim_shadow: [f32; 3],
    /// px: how far the scissors wander.
    pub rough: f32,
    /// The paper's cut (a seed: the same number, the same edges and grain).
    pub cut: u32,
    pub shade: [f32; 3],
    pub shade_alpha: f32,
    /// The frame's short side / 1080.
    pub px: f32,
    #[serde(default)]
    pub light: Option<Light>,
    #[serde(default)]
    pub spot: Option<Spot>,
    #[serde(default)]
    pub reflection: Option<Reflection>,
    #[serde(default)]
    pub blocks: Vec<Block>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    pub s: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    paper: [f32; 4],
    ink: [f32; 4],
    shade: [f32; 4],
    spot: [f32; 4],
    refl: [f32; 4],
    w: u32,
    h: u32,
    flags: u32,
    radius: u32,
    nblocks: u32,
    nrules: u32,
    nstrips: u32,
    nmatch: u32,
    cut: u32,
    spot_level: f32,
    rim: f32,
    body: u32,
    level: f32,
    adapt: f32,
    grain: f32,
    outline: f32,
    rough: f32,
    shade_alpha: f32,
    px: f32,
    s: f32,
    spot_dx: f32,
    spot_dy: f32,
    tolerance: f32,
    line: f32,
    gap: f32,
    shift: f32,
    scale: f32,
    tear: f32,
    light: [f32; 4],
    bend: f32,
    rim_dx: f32,
    rim_dy: f32,
    rim_blur: f32,
}

const SOLID: u32 = 1;
const PICTURE: u32 = 2;
const SPOT: u32 = 4;
const SPOT_LAYER: u32 = 8;
const REFLECT: u32 = 16;
const LIGHT: u32 = 32;

/// A figure this share of the frame's height or taller wears the entry's sizes; a smaller one shrinks them with her.
const FULL: f32 = 0.45;
/// But never below this share of them.
const LEAST: f32 = 0.4;

impl Effect for Sleeve {
    fn inputs(&self) -> Vec<Input> {
        let mut v = vec![Input::Png(self.layer.clone(), Kind::Luma)];
        if let Some(l) = self.spot.as_ref().and_then(|s| s.layer.clone()) {
            v.push(Input::Png(l, Kind::Luma));
        }
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let c4 = |c: [f32; 3]| [c[0], c[1], c[2], 0.0];
        // her height (the rows her copy covers): what the relief reaches over and what a small figure shrinks by
        let tall = files[0].cover().and_then(|c| c.bbox(128)).map(|b| (b[3] - b[1]) as f32).unwrap_or(0.0);
        let k = (tall / (FULL * h as f32)).clamp(LEAST, 1.0);
        let radius = (self.radius as f32).min((0.1 * tall).max(3.0)).round().max(1.0) as u32;
        let mut p = Params {
            paper: c4(self.paper), ink: c4(self.ink), shade: c4(self.shade), w, h, radius, cut: self.cut,
            level: self.level, adapt: self.adapt, grain: self.grain * k, outline: self.outline * k,
            rough: self.rough, shade_alpha: self.shade_alpha, px: self.px, s: self.s, rim: self.rim * k,
            rim_dx: self.rim_shadow[0] * k, rim_dy: self.rim_shadow[1] * k, rim_blur: self.rim_shadow[2] * k,
            ..Default::default()
        };
        if self.solid {
            p.flags |= SOLID;
        }
        if self.picture {
            p.flags |= PICTURE;
        }
        let mut body = 0u32;
        if let (Some(l), false, true) = (&self.light, self.solid, tall > 0.0) {
            body = (l.body * tall).round().clamp(2.0, 256.0) as u32;
            p.flags |= LIGHT;
            p.light = [l.dir[0], l.dir[1], l.dir[2], l.mass];
            p.body = body;
            p.bend = 3.0 * body as f32;
        }
        let fig = cx.upload(&Input::Png(self.layer.clone(), Kind::Luma), &files[0]);
        let mut spot_layer = fig.clone();
        let mut near: Vec<[f32; 4]> = Vec::new();
        if let Some(sp) = &self.spot {
            p.flags |= SPOT;
            p.spot = c4(sp.color);
            p.spot_dx = sp.offset[0];
            p.spot_dy = sp.offset[1];
            p.tolerance = sp.tolerance;
            p.spot_level = sp.level;
            if let Some(l) = &sp.layer {
                p.flags |= SPOT_LAYER;
                spot_layer = cx.upload(&Input::Png(l.clone(), Kind::Luma), &files[1]);
            }
            near = sp.near.iter().map(|c| c4(*c)).collect();
        }
        p.nmatch = near.len() as u32;
        if near.is_empty() {
            near.push([0.0; 4]);
        }
        let mut strips: Vec<[f32; 4]> = Vec::new();
        if let Some(r) = &self.reflection {
            p.flags |= REFLECT;
            p.refl = c4(r.color);
            p.line = r.line;
            p.gap = r.gap;
            p.shift = r.shift;
            p.scale = r.scale.max(1e-3);
            p.tear = r.rough;
            strips = r.strips.iter().map(|s| [s[0], s[1], s[2], 0.0]).collect();
        }
        p.nstrips = strips.len() as u32;
        if strips.is_empty() {
            strips.push([0.0; 4]);
        }
        // blocks: four words each (middle and half size; turn and shadow offset; colour and alpha; blur, over, seed);
        // rules: three (ends; colour and alpha; half width, over)
        let mut blocks: Vec<[f32; 4]> = Vec::new();
        for b in &self.blocks {
            blocks.push([b.at[0], b.at[1], b.half[0], b.half[1]]);
            blocks.push([b.turn[0], b.turn[1], b.shadow[0], b.shadow[1]]);
            blocks.push([b.color[0], b.color[1], b.color[2], b.alpha]);
            blocks.push([b.shadow[2], b.over as u32 as f32, b.seed as f32, 0.0]);
        }
        p.nblocks = self.blocks.len() as u32;
        let mut rules: Vec<[f32; 4]> = Vec::new();
        for r in &self.rules {
            rules.push([r.a[0], r.a[1], r.b[0], r.b[1]]);
            rules.push([r.color[0], r.color[1], r.color[2], r.alpha]);
            rules.push([r.half, r.over as u32 as f32, 0.0, 0.0]);
        }
        p.nrules = self.rules.len() as u32;
        for v in [&mut blocks, &mut rules] {
            if v.is_empty() {
                v.push([0.0; 4]);
            }
        }
        let u = cx.uniform(&p);
        let plane = plane_bytes(w, h);
        let floats = w as u64 * h as u64 * 4;
        let a = cx.scratch("sleeve.a", plane);
        let m1 = cx.scratch("sleeve.m1", floats);
        let m2 = cx.scratch("sleeve.m2", floats);
        let b2 = cx.scratch("sleeve.b2", floats);
        let kp = cx.scratch("sleeve.k", plane);
        let near = cx.table("sleeve.match", &near);
        let strips = cx.table("sleeve.strips", &strips);
        let blocks = cx.table("sleeve.blocks", &blocks);
        let rules = cx.table("sleeve.rules", &rules);
        let tiles = cx.tiles();
        let run = |cx: &mut Ctx, entry: &'static str, bind: &[(u32, &wgpu::Buffer)]| {
            let kern = cx.kernel("fx_sleeve", SRC, entry);
            let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
            all.extend_from_slice(bind);
            cx.pass(&kern, &all, tiles);
        };
        run(cx, "prep", &[(1, &src), (3, &fig), (4, &spot_layer), (5, &a), (9, &near)]);
        if !self.solid {
            run(cx, "mean_h", &[(5, &a), (6, &m1)]);
            run(cx, "mean_v", &[(6, &m1), (7, &m2)]);
            if body > 0 {
                run(cx, "body_h", &[(5, &a), (6, &m1)]);
                run(cx, "body_v", &[(6, &m1), (13, &b2)]);
            }
            run(cx, "ink_pass", &[(5, &a), (7, &m2), (13, &b2), (6, &m1)]);
        }
        run(cx, "copy", &[(5, &a), (6, &m1), (8, &kp)]);
        run(cx, "compose", &[(1, &src), (2, &dst), (8, &kp), (10, &strips), (11, &blocks), (12, &rules)]);
        cx.mark("sleeve");
        Ok(Drawn::Dst)
    }
}
