//! cutout and clip: a video sticker laid on the frame (mkmmd.videosticker: StickerFx._cutout, _clip and `lay`;
//! mkmmd.gpufx.videosticker works out where it stands, the part of its clip it shows and at what size, its maps into
//! the frame and the box it works over with the CPU path's own code). The clip's frame (and a cutout's matte) is
//! decoded by fx/clip.rs through the matrix OpenCV's decode takes (fx/sky.rs `decode`), the part shown resized as
//! cv2.resize fits it (by area, or bicubic), rounded to 8 bits, mirrored, a matte's noise under its floor cut and a
//! cutout's grade laid on (mkmmd.videosticker.grade); then carried into the frame (shrunk by area first where it is laid
//! much smaller) and cut out by the matte carried with it, or by the sticker's outline filled antialiased, under its
//! die-cut rim and drop shadow (fx/plane.rs, as a collage's figure wears them), laid over, screened or added and mixed
//! in by the strength (shaders/fx_vsticker.wgsl).
//!
//! A cutout's matte is not cut to what it covers first as the CPU's is: the same pixels, but where it is laid smaller
//! than its own size (a shrink by area) the grid the shrink falls on differs by a part of a pixel.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::clip::Source;
use super::figure::{self, BORDER_CONSTANT, BORDER_REPLICATE, Edge, Shadow, plane_bytes};
use super::plane::{self, Area};
use super::{Ctx, Decoded, Drawn, Effect, Input, sky, warp};

const SRC: &str = include_str!("../shaders/fx_vsticker.wgsl");
const MIRROR: u32 = 1;
const GRADE: u32 = 2;

/// The part of the clip's frame shown: frame `index` of `source`, its `crop` (x0, y0, x1, y1 px) resized to `size`
/// (bicubic when `cubic`, else by area; one of its own size as it is), mirrored left for right.
#[derive(Debug, Clone, Deserialize)]
pub struct Part {
    pub source: Source,
    pub index: u32,
    pub crop: [u32; 4],
    pub size: [u32; 2],
    pub cubic: bool,
    pub mirror: bool,
}

/// A cutout's matte: frame `index` of its own clip, shown as the clip's part is.
#[derive(Debug, Clone, Deserialize)]
pub struct Matte {
    pub source: Source,
    pub index: u32,
}

/// A cutout's grade (mkmmd.videosticker.grade) in float32 as numpy works it: the gain, saturation, warm gains, the
/// colour lifted toward and by how much, and the near-white paper left as shot (luma from, chroma under).
#[derive(Debug, Clone, Deserialize)]
pub struct Grade {
    pub gain: f32,
    pub saturation: f32,
    pub warm: [f32; 3],
    pub toward: [f32; 3],
    pub lift: f32,
    pub paper: [f32; 2],
}

/// How a tile is carried into the frame: shrunk by area to `shrink` first (None: not), then warped by `m` (each frame
/// pixel's place in it, float32, as cv2.warpAffine inverts the map).
#[derive(Debug, Clone, Deserialize)]
pub struct Carry {
    pub m: [f32; 6],
    #[serde(default)]
    pub shrink: Option<[u32; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Vsticker {
    pub clip: Part,
    /// A cutout's matte and its map (`mask`), or (None) the outline `polygon` (points of the 4 x finer grid).
    #[serde(default)]
    pub matte: Option<Matte>,
    #[serde(default)]
    pub mask: Option<Carry>,
    #[serde(default)]
    pub polygon: Option<Vec<[f32; 2]>>,
    #[serde(default)]
    pub grade: Option<Grade>,
    /// The least 8-bit matte code over the matte's floor.
    #[serde(default)]
    pub kmin: u32,
    pub rgb: Carry,
    /// The box of the frame it works over (x0, y0, x1, y1): everything it, its rim and its shadow reach.
    pub area: [u32; 4],
    /// 0 over, 1 screen, 2 add.
    pub blend: u32,
    /// Its rim (width px, already times `scale`) and its shadow (cast `scale` times as large), each None for none.
    #[serde(default)]
    pub edge: Option<Edge>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
    pub scale: f64,
    pub strength: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    fw: u32,
    flags: u32,
    n: u32,
    kmin: u32,
    gain: f32,
    sat: f32,
    lift: f32,
    p0: f32,
    p1: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    warm: [f32; 4],
    toward: [f32; 4],
}

fn run(cx: &mut Ctx, entry: &'static str, p: Params, bind: &[(u32, &wgpu::Buffer)]) {
    let k = cx.kernel("fx_vsticker", SRC, entry);
    let u = cx.uniform(&p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, crate::gpu::tiles(p.w, p.h));
}

/// The part `part` of `source`'s frame (its planes `decoded`) decoded and resized as mkmmd.footage.fitted resizes it,
/// a vec4 plane of the part's size, through the scratch planes `labels`.
fn fitted(cx: &mut Ctx, source: &Source, index: u32, decoded: &Arc<Decoded>, part: &Part,
          labels: [&'static str; 2]) -> Result<wgpu::Buffer> {
    let input = Input::Clip { source: source.clone(), index };
    let crop = sky::decode(cx, source, &input, decoded, part.crop, labels[0])?;
    let [x0, y0, x1, y1] = part.crop;
    let (cw, ch) = (x1 - x0, y1 - y0);
    let [tw, th] = part.size;
    if (cw, ch) == (tw, th) {
        return Ok(crop);
    }
    let out = cx.scratch(labels[1], plane_bytes(tw, th));
    if part.cubic {
        let (sx, sy) = (cw as f64 / tw as f64, ch as f64 / th as f64);
        let m = [sx as f32, 0.0, (0.5 * sx - 0.5) as f32, 0.0, sy as f32, (0.5 * sy - 0.5) as f32];
        sky::cubic(cx, &crop, (cw, ch), &out, (tw, th), &m, BORDER_REPLICATE, [0.0; 3]);
    } else {
        figure::resize_area(cx, &crop, (cw, ch), &out, (tw, th));
    }
    Ok(out)
}

impl Effect for Vsticker {
    fn inputs(&self) -> Vec<Input> {
        let mut v = vec![Input::Clip { source: self.clip.source.clone(), index: self.clip.index }];
        if let Some(m) = &self.matte {
            v.push(Input::Clip { source: m.source.clone(), index: m.index });
        }
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let [x0, y0, x1, y1] = self.area;
        if x1 <= x0 || y1 <= y0 || x1 > w || y1 > h {
            bail!("vsticker: box {:?} is no part of the {w}x{h} frame", self.area);
        }
        let at = Area::of((w, h), self.area);
        let [tw, th] = self.clip.size;
        let mirror = if self.clip.mirror { MIRROR } else { 0 };
        cx.mark("vsticker start");

        // the tile: the clip's part, 8-bit, mirrored, graded
        let fit = fitted(cx, &self.clip.source, self.clip.index, &inputs[0], &self.clip,
                         ["vsticker.crop", "vsticker.fit"])?;
        let tile = cx.scratch("vsticker.tile", plane_bytes(tw, th));
        let mut p = Params { w: tw, h: th, flags: mirror, kmin: self.kmin, ..Default::default() };
        if let Some(g) = &self.grade {
            p.flags |= GRADE;
            (p.gain, p.sat, p.lift, p.p0, p.p1) = (g.gain, g.saturation, g.lift, g.paper[0], g.paper[1]);
            p.warm = [g.warm[0], g.warm[1], g.warm[2], 0.0];
            p.toward = [g.toward[0], g.toward[1], g.toward[2], 0.0];
        }
        run(cx, "tile", p, &[(1, &fit), (2, &tile)]);
        let (pic, size) = match self.rgb.shrink {
            Some([sw, sh]) => {
                let small = cx.scratch("vsticker.small", plane_bytes(sw, sh));
                figure::resize_area(cx, &tile, (tw, th), &small, (sw, sh));
                (small, (sw, sh))
            }
            None => (tile, (tw, th)),
        };
        let rgb = cx.scratch("vsticker.rgb", at.bytes4());
        warp::warp_box(cx, &pic, size, &rgb, self.area, &self.rgb.m, BORDER_REPLICATE, [0.0; 3]);
        cx.mark("vsticker tile");

        // its coverage: the matte carried with it, or the outline filled
        let cov = cx.scratch("vsticker.cov", at.bytes());
        match (&self.matte, &self.mask, &self.polygon) {
            (Some(m), Some(carry), _) => {
                let Some(decoded) = inputs.get(1) else { bail!("vsticker: the matte was not read") };
                let fit = fitted(cx, &m.source, m.index, decoded, &self.clip, ["vsticker.mcrop", "vsticker.mfit"])?;
                let alpha = cx.scratch("vsticker.alpha", tw as u64 * th as u64 * 4);
                run(cx, "alpha", Params { w: tw, h: th, flags: mirror, kmin: self.kmin, ..Default::default() },
                    &[(1, &fit), (3, &alpha)]);
                let (a, from) = match carry.shrink {
                    Some([sw, sh]) => {
                        let small = cx.scratch("vsticker.asmall", sw as u64 * sh as u64 * 4);
                        plane::resize_area(cx, &alpha, (tw, th), &small, (sw, sh));
                        (small, Area::whole(sw, sh))
                    }
                    None => (alpha, Area::whole(tw, th)),
                };
                plane::warp(cx, &a, &from, &cov, &at, &carry.m, BORDER_CONSTANT);
            }
            (None, None, Some(points)) if points.len() >= 3 => {
                let t = cx.table("polygon", points);
                run(cx, "polygon", Params { w: at.w, h: at.h, x0, y0, n: points.len() as u32, ..Default::default() },
                    &[(4, &t), (3, &cov)]);
            }
            _ => bail!("vsticker: neither a matte with its map nor an outline"),
        }
        cx.mark("vsticker cover");

        // laid on the frame under its rim and shadow, mixed in by the strength
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, w, h);
        let opaque = self.blend == 0;
        let t1 = cx.scratch("vsticker.t1", at.bytes());
        let t2 = cx.scratch("vsticker.t2", at.bytes());
        let edge = self.edge.as_ref().filter(|e| e.width > 0.0);
        let paper = match edge {
            Some(e) => {
                let ring = cx.scratch("vsticker.ring", at.bytes());
                plane::grow(cx, &cov, &ring, &t1, &t2, &at, e.width);
                if opaque {
                    Some(ring)
                } else {                                   // over a face of light the rim alone is paper
                    let rim = cx.scratch("vsticker.paper", at.bytes());
                    run(cx, "rim", Params { w: at.w, h: at.h, ..Default::default() }, &[(5, &cov), (6, &ring), (3, &rim)]);
                    Some(rim)
                }
            }
            None => None,
        };
        if let Some(s) = self.shadow.as_ref().filter(|s| s.alpha > 0.0) {
            plane::cast(cx, &dst, paper.as_ref().unwrap_or(&cov), &t1, &t2, &at, s, self.scale);
        }
        if let (Some(g), Some(e)) = (&paper, edge) {
            plane::colour_by(cx, &dst, g, &at, e.color, None);
        }
        if opaque {
            let pre = cx.scratch("vsticker.pre", at.bytes4());
            plane::premultiply(cx, &rgb, &at, &cov, &pre, &at);
            plane::paste(cx, &dst, &pre, &cov, &at, None);
        } else {
            run(cx, "blend", Params { w: at.w, h: at.h, x0, y0, fw: w, flags: self.blend, ..Default::default() },
                &[(1, &rgb), (5, &cov), (2, &dst)]);
        }
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.strength);
        }
        cx.mark("vsticker lay");
        Ok(Drawn::Dst)
    }
}
