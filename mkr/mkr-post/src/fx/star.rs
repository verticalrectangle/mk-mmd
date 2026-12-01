//! star: a star as a lens draws a bright point (mkmmd.star.star_light; StarFx._star): four rays whose colour planes
//! part, a white-hot core and a glow, worked out over the box round it, light added to the picture, kept to its mask,
//! burned white past white (mkmmd.lasers.burn) and clipped (shaders/fx_star.wgsl). Python (mkmmd.gpufx.star) works the
//! star's numbers out on the frame.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::fields::Region;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = concat!(include_str!("../shaders/exact.wgsl"), "\n", include_str!("../shaders/fx_star.wgsl"));

/// Every number float32 as numpy rounds it in star_light.
#[derive(Debug, Clone, Deserialize)]
pub struct Star {
    /// The box the star is worked out in (x0, y0, x1, y1; x1, y1 past it; empty: nothing of it on the picture).
    #[serde(rename = "box")]
    pub area: [u32; 4],
    /// Its centre (px).
    pub c: [f32; 2],
    /// Each ray's direction (mkmmd.core.star.RAYS order: up, right, down, left; y down) and its colour planes' lengths
    /// (px).
    pub d: [[f32; 2]; 4],
    pub len: [[f32; 3]; 4],
    /// Each colour plane's width at the core (px).
    pub wide: [f32; 3],
    pub color: [f32; 3],
    /// 0.5 + 0.5 x the colour: the core's.
    pub hot: [f32; 3],
    /// The core's radius squared (None: no core).
    #[serde(default)]
    pub core: Option<f32>,
    /// The box's reach, the glow's radius and its halo's, squared (None: no glow).
    #[serde(default)]
    pub glow: Option<[f32; 3]>,
    /// The light times the strength.
    pub light: f32,
    /// mkmmd.star's CORE_HOT, HALO and TAPER, mkmmd.lasers' BURN.
    pub k: [f32; 4],
    #[serde(default)]
    pub mask: Option<Region>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    mask: u32,
    zero: u32,
    core: u32,
    glow: u32,
    pad0: u32,
    pad1: u32,
    cx: f32,
    cy: f32,
    light: f32,
    c2: f32,
    r2: f32,
    g2: f32,
    h2: f32,
    pad2: f32,
    k: [f32; 4],
    wide: [f32; 4],
    color: [f32; 4],
    hot: [f32; 4],
    d: [[f32; 4]; 4],
    len: [[f32; 4]; 4],
}

fn v4(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 0.0]
}

impl Effect for Star {
    fn inputs(&self) -> Vec<Input> {
        self.mask.iter().map(Region::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let fig = match &self.mask {
            Some(r) => cx.upload(&r.input(), &files[0]),
            None => cx.table("fig", &[0u32]),
        };
        let [x0, y0, x1, y1] = self.area;
        let [r2, g2, h2] = self.glow.unwrap_or_default();
        let u = cx.uniform(&Params {
            w: cx.w, h: cx.h, x0, y0, x1, y1,
            mask: self.mask.as_ref().map_or(0, |r| if r.ground { 2 } else { 1 }), zero: 0,
            core: self.core.is_some() as u32, glow: self.glow.is_some() as u32, pad0: 0, pad1: 0,
            cx: self.c[0], cy: self.c[1], light: self.light, c2: self.core.unwrap_or(0.0), r2, g2, h2, pad2: 0.0,
            k: self.k, wide: v4(self.wide), color: v4(self.color), hot: v4(self.hot),
            d: self.d.map(|d| [d[0], d[1], 0.0, 0.0]), len: self.len.map(v4),
        });
        let k = cx.kernel("fx_star", SRC, "star");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (5, &fig), (6, &lut)], cx.tiles());
        Ok(Drawn::Dst)
    }
}
