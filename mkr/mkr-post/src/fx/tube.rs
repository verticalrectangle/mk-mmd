//! tube: a picture on a screen in the scene as a picture tube at close range, and the light it throws
//! (mkmmd.core.tube; mkmmd.gpufx.tube gives this frame's level). The screen's layer says where the glass is: its box on
//! this frame sets the picture rows' pitch and the light's centre; a faint line under each row on the glass, a soft
//! glow of its own colours round it, and with `lit` that layer's coverage lit in the light's colour, falling off from
//! the glass's middle (shaders/fx_tube.wgsl). A frame with no glass in it is left as it is.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_tube.wgsl");

/// What the screen lights: its layer, the light's colour, its level on this frame and its reach (px).
#[derive(Debug, Clone, Deserialize)]
pub struct Lit {
    pub figure: String,
    pub color: [f32; 3],
    pub level: f32,
    pub reach: f32,
    /// The light's own place on the frame (px; its scene point's): its centre there, the glass in the frame or not.
    #[serde(default)]
    pub at: Option<[f32; 2]>,
}

/// The screen's layer, its picture rows, how dark a row's line (`lines`), the glow's strength and spread (px), the
/// strength (`mix`) and the light.
#[derive(Debug, Clone, Deserialize)]
pub struct Tube {
    pub mix: f32,
    pub screen: String,
    pub rows: u32,
    pub lines: f32,
    pub glow: f32,
    pub spread: f32,
    #[serde(default)]
    pub lit: Option<Lit>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    rows: u32,
    haslit: u32,
    lines: f32,
    glow: f32,
    spread: f32,
    mix: f32,
    top: f32,
    bottom: f32,
    cx: f32,
    cy: f32,
    level: f32,
    reach: f32,
    pad: [f32; 2],
    color: [f32; 4],
}

impl Effect for Tube {
    fn inputs(&self) -> Vec<Input> {
        let mut v = vec![Input::Png(self.screen.clone(), Kind::Luma)];
        v.extend(self.lit.iter().map(|l| Input::Png(l.figure.clone(), Kind::Luma)));
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let at = self.lit.as_ref().and_then(|l| l.at);
        let glass = inputs[0].cover().and_then(|c| c.bbox(128));
        let [x0, y0, x1, y1] = match (glass, at) {
            (Some(b), _) => b,
            (None, Some(_)) => [0, 0, 0, 0],             // no glass on this frame, but its light has its own place
            (None, None) => return Ok(Drawn::Src),       // no glass on this frame
        };
        let (lx, ly) = at.map_or((0.5 * (x0 + x1) as f32, 0.5 * (y0 + y1) as f32), |a| (a[0], a[1]));
        let own = self.inputs();
        let screen = cx.upload(&own[0], &inputs[0]);
        let lit = match &self.lit {
            Some(_) => cx.upload(&own[1], &inputs[1]),
            None => cx.table("tube.nolit", &[0u32; 4]),
        };
        let l = self.lit.as_ref();
        let p = Params {
            w: cx.w, h: cx.h, rows: self.rows.max(1), haslit: l.is_some() as u32, lines: self.lines.clamp(0.0, 1.0),
            glow: self.glow.max(0.0), spread: self.spread.max(0.0), mix: self.mix.clamp(0.0, 1.0), top: y0 as f32,
            bottom: y1 as f32, cx: lx, cy: ly,
            level: l.map_or(0.0, |l| l.level.max(0.0)), reach: l.map_or(1.0, |l| l.reach.max(1.0)), pad: [0.0; 2],
            color: l.map_or([0.0; 4], |l| [l.color[0], l.color[1], l.color[2], 0.0]),
        };
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let u = cx.uniform(&p);
        let k = cx.kernel("fx_tube", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &screen), (4, &lut), (5, &lit)], cx.tiles());
        Ok(Drawn::Dst)
    }
}
