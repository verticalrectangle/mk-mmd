//! screens: a wall of toy televisions (or roundels) on the canvas's grid (mkmmd.gpufx.screens works out the layout,
//! which set shows which clip's frame and which have just landed; shaders/fx_screens.wgsl). Each set is drawn in its
//! tile on cells of `cell` px from the frame's top-left corner: a television is a rounded box in its colour, a canvas
//! pixel of outline, two knobs, an aerial, a checker drop shadow, and on its screen its clip's frame (decoded by
//! mkr-post itself, fx/clip.rs) through the palette's ramps in ordered dither; a roundel is a disc in its colour, a
//! ring round it, an upright window outlined in the ring's colour showing the clip, the outline and the shadow. A set
//! that has just landed is squashed about its foot. Under a `ground` mask the figure (its layer, carried by its sheet's
//! map) stays in front.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::clip::Source;
use super::figure::{self, Cutout, plane_bytes};
use super::pixels::Dither;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = include_str!("../shaders/fx_screens.wgsl");

/// One set: its tile (cells: x0, y0, x1, y1, past it), the clip it shows (an index into `clips`), mirrored, its
/// squash (x, y: 1 at rest) and its colour.
#[derive(Debug, Clone, Deserialize)]
pub struct Set {
    pub tile: [u32; 4],
    pub clip: usize,
    pub mirror: bool,
    pub squash: [f32; 2],
    pub body: [f32; 3],
}

/// A clip's frame on this frame: the clip and the frame's index.
#[derive(Debug, Clone, Deserialize)]
pub struct Shown {
    pub source: Source,
    pub index: u32,
}

/// What each set of the wall is.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A toy television: a rounded box, a screen, two knobs, an aerial.
    Tv,
    /// A round badge: a disc, a ring round it, an upright window twice as high as wide in the middle.
    Roundel,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Screens {
    pub cell: u32,
    pub sets: Vec<Set>,
    pub clips: Vec<Shown>,
    pub dither: Dither,
    /// The figure kept in front (its layer and the map that lays it); None: none.
    #[serde(default)]
    pub figure: Option<Cutout>,
    pub set: Kind,
    /// A roundel's ring and its window's outline.
    pub ring: [f32; 3],
    pub line: [f32; 3],
    pub knob: [f32; 3],
    /// The drop shadow's colour and offset (cells); None: none.
    #[serde(default)]
    pub shadow: Option<([f32; 3], [i32; 2])>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    cell: u32,
    flags: u32,
    tx0: u32,
    ty0: u32,
    tx1: u32,
    ty1: u32,
    ramp: u32,
    ncool: u32,
    nwarm: u32,
    n: u32,
    fw: u32,
    fh: u32,
    cw: u32,
    subx: u32,
    suby: u32,
    u_at: u32,
    v_at: u32,
    pad: u32,
    dx: i32,
    dy: i32,
    pad2: u32,
    pad3: u32,
    sx: f32,
    sy: f32,
    lo: f32,
    hi: f32,
    warmth: f32,
    lean: f32,
    a: f32,
    pad4: f32,
    body: [f32; 4],
    line: [f32; 4],
    shade: [f32; 4],
    knob: [f32; 4],
    ring: [f32; 4],
}

impl Effect for Screens {
    fn inputs(&self) -> Vec<Input> {
        let mut v = self.figure.as_ref().map(|f| f.inputs()).unwrap_or_default();
        v.extend(self.clips.iter().map(|c| Input::Clip { source: c.source.clone(), index: c.index }));
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        cx.copy_src_to_dst();
        let mut flags = 0u32;
        let mut cov = src.clone();
        let skip = self.figure.as_ref().map_or(0, |f| f.inputs().len());
        if let Some(c) = &self.figure {
            if !matches!(figure::support(cx, c, &files[0]), Some(None)) {
                let plane = cx.scratch("screens.cov", plane_bytes(w, h));
                figure::cut(cx, c, files, &plane, None);
                cov = plane;
                flags |= 1;
            }
        }
        let mut planes = Vec::new();
        for (k, shown) in self.clips.iter().enumerate() {
            let s = &shown.source;
            if s.depth < 8 || s.depth > 16 || s.sub[0] == 0 || s.sub[1] == 0 {
                bail!("screens: {}: {} bits, subsampling {:?}: no true read of it", s.path, s.depth, s.sub);
            }
            let input = Input::Clip { source: s.clone(), index: shown.index };
            let got = &files[skip + k];
            if got.bytes().len() != s.frame_bytes() {
                bail!("screens: {}: frame {} has {} bytes, not the {} of its planes", s.path, shown.index,
                      got.bytes().len(), s.frame_bytes());
            }
            let buf = cx.upload(&input, got);
            let luts = cx.table("luts", &s.luts());
            planes.push((buf, luts));
        }
        let d = &self.dither;
        let ramps = cx.table("screens.ramps", &d.stops());
        let k = cx.kernel("fx_screens", SRC, match self.set { Kind::Tv => "tv", Kind::Roundel => "roundel" });
        let cell = self.cell.max(1);
        let (shade, [dx, dy]) = self.shadow.unwrap_or(([0.0; 3], [0, 0]));
        for set in &self.sets {
            let Some((buf, luts)) = planes.get(set.clip) else {
                bail!("screens: a set shows clip {} of {}", set.clip, planes.len());
            };
            let s = &self.clips[set.clip].source;
            let [fw, fh] = s.size;
            let (cw, ch) = s.chroma();
            let [x0, y0, x1, y1] = set.tile;
            let p = Params {
                w, h, cell, flags: flags | if set.mirror { 2 } else { 0 } | if s.depth > 8 { 4 } else { 0 },
                tx0: x0, ty0: y0, tx1: x1, ty1: y1, ramp: d.mode, ncool: d.cool.len() as u32, nwarm: d.warm.len() as u32,
                n: 1 << s.depth, fw, fh, cw, subx: s.sub[0], suby: s.sub[1], u_at: fw * fh, v_at: fw * fh + cw * ch,
                dx: if self.shadow.is_some() { dx } else { 0 }, dy: if self.shadow.is_some() { dy } else { 0 },
                sx: set.squash[0], sy: set.squash[1], lo: d.levels[0], hi: d.levels[1], warmth: d.warmth,
                lean: d.lean, a: (1.0f64 / 255.0) as f32,
                body: [set.body[0], set.body[1], set.body[2], 0.0], line: [self.line[0], self.line[1], self.line[2], 0.0],
                shade: if self.shadow.is_some() { [shade[0], shade[1], shade[2], 0.0] } else { [-1.0; 4] },
                knob: [self.knob[0], self.knob[1], self.knob[2], 0.0],
                ring: [self.ring[0], self.ring[1], self.ring[2], 0.0], ..Default::default()
            };
            let u = cx.uniform(&p);
            let groups = crate::gpu::tiles((x1 - x0) * cell, (y1 - y0) * cell);
            cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &cov), (4, buf), (5, luts), (6, &ramps)], groups);
        }
        cx.mark("screens");
        Ok(Drawn::Dst)
    }
}
