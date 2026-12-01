//! fuse: an ember run along threads, the thread lit behind it (mkmmd.fuse: FuseFx._fuse, fuse_light). Python
//! (mkmmd.gpufx.fuse) works out the frame's numbers with the FrameFx methods the CPU path draws with: each mask's
//! segments as mkmmd.fuse.stroke hands them to cv2.line (the cool and the hot line, the white heat down the hot
//! stretch, each ember's sparks), the glow's sigma and gain, each ember's and flare's centre, radii and weights, the
//! strength and the mask. Here the masks are drawn byte for byte as OpenCV draws them (fx/lines.rs), then
//! (shaders/fx_fuse.wgsl) worked into paint, cover and heat as numpy does in float32, the glow blurred as
//! cv2.GaussianBlur blurs it (figure::blur), the embers, their sparks and the flares laid over it, and the light laid on
//! the picture by the strength and the mask: painted, its white heat burnt (mkmmd.lasers.burn) and screened.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::fields::Region;
use super::figure::{self, plane_bytes};
use super::lines::{self, Segment};
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = include_str!("../shaders/fx_fuse.wgsl");

/// The glow under the lit line (fuse_light): cv2.GaussianBlur's sigma (px) and the saturation's gain on the blurred
/// cover (float32 of -log(1 - GLOW_PEAK) sqrt(2 pi) sigma / least).
#[derive(Debug, Clone, Deserialize)]
pub struct Glow {
    pub sigma: f64,
    pub gain: f32,
}

/// An ember (fuse_light's embers): its centre (px, float32), r² of its cover blob, its white-hot middle and its soft
/// glow (float32 of numpy's max(r, 1e-3)²), their weights (float32: min(1, 1.1 k), 2.2 k, 0.28 k) and the mask its
/// sparks are drawn on (an index of `masks`), if any.
#[derive(Debug, Clone, Deserialize)]
pub struct Ember {
    pub at: [f32; 2],
    pub r2: [f32; 3],
    pub k: [f32; 3],
    #[serde(default)]
    pub sparks: Option<u32>,
}

/// A flare where a leg's ember arrived: its centre, r² of its cover blob and its soft glow, their weights (float32:
/// min(1, 1.4 fl), 0.25 fl).
#[derive(Debug, Clone, Deserialize)]
pub struct Flare {
    pub at: [f32; 2],
    pub r2: [f32; 2],
    pub k: [f32; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Fuse {
    /// The masks' segments (lines::Segment, 4 fractional bits), each in the order cv2 draws them: the cool line, the
    /// hot line, the white heat, then the embers' sparks.
    pub masks: Vec<Vec<Segment>>,
    pub color: [f32; 3],
    pub core: [f32; 3],
    /// float32 0.5 core + 0.5: the tint of an ember's white heat.
    pub mid: [f32; 3],
    /// float32 of float32(1 / 255) * WHITE: the heat a byte of the white mask stands for.
    pub white: f32,
    #[serde(default)]
    pub glow: Option<Glow>,
    #[serde(default)]
    pub embers: Vec<Ember>,
    #[serde(default)]
    pub flares: Vec<Flare>,
    pub strength: f32,
    #[serde(default)]
    pub mask: Option<Region>,
}

/// fx_fuse.wgsl's Light: an ember (kind 0) or a flare (1).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Light {
    kind: u32,
    sparks: u32,
    at: [f32; 2],
    r2: [f32; 4],
    k: [f32; 4],
}

/// No sparks (Light::sparks).
const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    lights: u32,
    glow: u32,
    mask: u32,
    pad0: u32,
    white: f32,
    gain: f32,
    strength: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    color: [f32; 4],
    core: [f32; 4],
    mid: [f32; 4],
}

impl Effect for Fuse {
    fn inputs(&self) -> Vec<Input> {
        self.mask.iter().map(Region::input).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let segs: Vec<&[Segment]> = self.masks.iter().map(|m| &m[..]).collect();
        let masks = cx.scratch("fuse.masks", lines::mask_bytes(segs.len().max(3), w, h));
        lines::draw(cx, &segs, 4, (w, h), &masks);
        cx.mark("fuse masks");
        let mut lights: Vec<Light> = self.embers.iter().map(|e| Light {
            kind: 0, sparks: e.sparks.unwrap_or(NONE), at: e.at, r2: [e.r2[0], e.r2[1], e.r2[2], 0.0],
            k: [e.k[0], e.k[1], e.k[2], 0.0],
        }).collect();
        lights.extend(self.flares.iter().map(|f| Light {
            kind: 1, sparks: NONE, at: f.at, r2: [f.r2[0], f.r2[1], 0.0, 0.0], k: [f.k[0], f.k[1], 0.0, 0.0],
        }));
        let c4 = |c: [f32; 3]| [c[0], c[1], c[2], 0.0];
        let p = Params {
            w, h, lights: lights.len() as u32, glow: self.glow.is_some() as u32,
            mask: self.mask.as_ref().map_or(0, |r| if r.ground { 2 } else { 1 }), pad0: 0, white: self.white,
            gain: self.glow.as_ref().map_or(0.0, |g| g.gain), strength: self.strength, pad1: 0.0, pad2: 0.0, pad3: 0.0,
            color: c4(self.color), core: c4(self.core), mid: c4(self.mid),
        };
        let u = cx.uniform(&p);
        let light = cx.scratch("fuse.light", plane_bytes(w, h));
        let k = cx.kernel("fx_fuse", SRC, "light");
        cx.pass(&k, &[(0, &u), (3, &masks), (4, &light)], cx.tiles());
        let blurred = match &self.glow {
            Some(g) => {
                let b = cx.scratch("fuse.glow", plane_bytes(w, h));
                let t = cx.scratch("fuse.tmp", plane_bytes(w, h));
                figure::blur(cx, &light, &b, &t, w, h, g.sigma);
                cx.mark("fuse glow");
                b
            }
            None => light.clone(),
        };
        let region = match &self.mask {
            Some(r) => r.plane(cx, &files[0]),
            None => light.clone(),
        };
        if lights.is_empty() {
            lights.push(Light::zeroed());           // a table to bind; P.lights says there is none
        }
        let table = cx.table("fuse.lights", &lights);
        let k = cx.kernel("fx_fuse", SRC, "lay");
        cx.pass(&k, &[(0, &u), (1, &src), (2, &dst), (3, &masks), (5, &light), (6, &blurred), (7, &table),
                      (8, &region)], cx.tiles());
        Ok(Drawn::Dst)
    }
}
