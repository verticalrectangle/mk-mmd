//! mist: a bloom (mkmmd.haze.mist, bloom, blur; HazeFx._mist): what each pixel's brightest channel has over the
//! threshold (eased in over the knee) in its own colour, blurred at the radius and fainter at 2.5 times it, times the
//! strength and the tint, screened or added over the picture (softened first by its diffusion: the picture blurred at
//! half the radius, mixed in), clipped and kept to its mask (shaders/fx_mist.wgsl). Each blur is mkmmd.haze.blur's: the
//! picture shrunk by area to a size where the Gaussian's sigma is 4 px, blurred there with its edge repeated and
//! enlarged back (OpenCV's INTER_AREA, Gaussian and INTER_LINEAR: fx/figure.rs), or blurred at full size where the
//! sigma is that small. Python (mkmmd.gpufx.mist) works the numbers out.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::fields::Region;
use super::figure::{self, plane_bytes};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = concat!(include_str!("../shaders/exact.wgsl"), "\n", include_str!("../shaders/fx_mist.wgsl"));

/// How mkmmd.haze.blur blurs: OpenCV's Gaussian of `sigma` px at `small` (w, h: the picture shrunk to it by area, the
/// blur enlarged back), or at full size (None).
#[derive(Debug, Clone, Deserialize)]
pub struct Blur {
    pub sigma: f64,
    #[serde(default)]
    pub small: Option<[u32; 2]>,
}

/// The diffusion: the picture blurred so, mixed in by `mix`.
#[derive(Debug, Clone, Deserialize)]
pub struct Diffuse {
    pub blur: Blur,
    pub mix: f32,
}

/// Every number float32 as numpy rounds it in mkmmd.haze.mist.
#[derive(Debug, Clone, Deserialize)]
pub struct Mist {
    pub threshold: f32,
    /// The knee and 4 x it (None: no knee).
    #[serde(default)]
    pub knee: Option<[f32; 2]>,
    /// mkmmd.haze's GLOW, the least brightest channel the light is divided by (1e-4), and BLOOM's near and far shares.
    pub k: [f32; 4],
    /// The blurs at the radius and at 2.5 times it.
    pub blurs: [Blur; 2],
    /// The strength.
    pub s: f32,
    #[serde(default)]
    pub tint: Option<[f32; 3]>,
    #[serde(default)]
    pub diffuse: Option<Diffuse>,
    /// Screened on (else added).
    pub screen: bool,
    #[serde(default)]
    pub mask: Option<Region>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    knee: u32,
    zero: u32,
    tint: u32,
    diffuse: u32,
    screen: u32,
    mask: u32,
    threshold: f32,
    knee_at: f32,
    knee4: f32,
    s: f32,
    k: [f32; 4],
    colour: [f32; 4],
    mix: f32,
    pad: [f32; 3],
}

/// mkmmd.haze.blur of `src` (a picture or plane of the frame's size) into `dst`, as `b` says.
fn blur(cx: &mut Ctx, src: &wgpu::Buffer, dst: &wgpu::Buffer, b: &Blur) {
    let (w, h) = (cx.w, cx.h);
    match b.small {
        Some([sw, sh]) => {
            let small = cx.scratch("mist.small", plane_bytes(sw, sh));
            let tmp = cx.scratch("mist.small_tmp", plane_bytes(sw, sh));
            figure::resize_area(cx, src, (w, h), &small, (sw, sh));
            figure::blur_replicate(cx, &small, &small, &tmp, sw, sh, b.sigma);
            figure::resize_linear(cx, &small, (sw, sh), dst, (w, h));
        }
        None => {
            let tmp = cx.scratch("mist.tmp", plane_bytes(w, h));
            figure::blur_replicate(cx, src, dst, &tmp, w, h, b.sigma);
        }
    }
}

impl Effect for Mist {
    fn inputs(&self) -> Vec<Input> {
        self.mask.iter().map(Region::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let fig = match &self.mask {
            Some(r) => cx.upload(&r.input(), &files[0]),
            None => cx.table("fig", &[0u32]),
        };
        let [knee_at, knee4] = self.knee.unwrap_or_default();
        let tint = self.tint.unwrap_or_default();
        let u = cx.uniform(&Params {
            w, h, knee: self.knee.is_some() as u32, zero: 0, tint: self.tint.is_some() as u32,
            diffuse: self.diffuse.is_some() as u32, screen: self.screen as u32,
            mask: self.mask.as_ref().map_or(0, |r| if r.ground { 2 } else { 1 }), threshold: self.threshold, knee_at,
            knee4, s: self.s, k: self.k, colour: [tint[0], tint[1], tint[2], 0.0],
            mix: self.diffuse.as_ref().map_or(0.0, |d| d.mix), pad: [0.0; 3],
        });
        let full = plane_bytes(w, h);
        let lit = cx.scratch("mist.lit", full);
        let k = cx.kernel("fx_mist", SRC, "bloom");
        cx.pass(&k, &[(0, &u), (1, &src), (3, &lit)], cx.tiles());
        let near = cx.scratch("mist.near", full);
        let far = cx.scratch("mist.far", full);
        blur(cx, &lit, &near, &self.blurs[0]);
        blur(cx, &lit, &far, &self.blurs[1]);
        let soft = match &self.diffuse {
            Some(d) => {
                let soft = cx.scratch("mist.soft", full);
                blur(cx, &src, &soft, &d.blur);
                soft
            }
            None => near.clone(),
        };
        cx.mark("mist blurs");
        let k = cx.kernel("fx_mist", SRC, "mist");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (4, &near), (5, &fig), (6, &lut), (7, &far), (8, &soft)],
                cx.tiles());
        Ok(Drawn::Dst)
    }
}
