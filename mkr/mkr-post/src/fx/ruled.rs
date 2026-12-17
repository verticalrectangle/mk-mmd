//! ruled: a drawing's paper as a ruled notebook page under the picture (mkmmd.core.ruled; mkmmd.gpufx.ruled gives it
//! in px): the picture multiplied by the page over the look's paper colour, then by the rules and the margin line,
//! fixed to the frame (shaders/fx_ruled.wgsl).

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect};

const SRC: &str = include_str!("../shaders/fx_ruled.wgsl");

/// The look's `paper` colour, the page's `color`, the `rule` and `margin` lines' colours; the rules every `spacing` px
/// from `top` (px) down, the margin at `left` (px), both `width` px; the strength `mix`; the ink's unevenness `seed`.
#[derive(Debug, Clone, Deserialize)]
pub struct Ruled {
    pub mix: f32,
    pub paper: [f32; 3],
    pub color: [f32; 3],
    pub rule: [f32; 3],
    pub margin: [f32; 3],
    pub spacing: f32,
    pub top: f32,
    pub left: f32,
    pub width: f32,
    pub seed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    seed: u32,
    pad0: u32,
    spacing: f32,
    top: f32,
    left: f32,
    width: f32,
    mix: f32,
    pad: [f32; 3],
    paper: [f32; 4],
    color: [f32; 4],
    rule: [f32; 4],
    margin: [f32; 4],
}

fn v4(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 0.0]
}

impl Effect for Ruled {
    fn draw(&self, cx: &mut Ctx, _inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let p = Params {
            w: cx.w, h: cx.h, seed: self.seed, pad0: 0, spacing: self.spacing.max(1.0), top: self.top, left: self.left,
            width: self.width.max(0.0), mix: self.mix.clamp(0.0, 1.0), pad: [0.0; 3], paper: v4(self.paper),
            color: v4(self.color), rule: v4(self.rule), margin: v4(self.margin),
        };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let u = cx.uniform(&p);
        let k = cx.kernel("fx_ruled", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst)], cx.tiles());
        Ok(Drawn::Dst)
    }
}
