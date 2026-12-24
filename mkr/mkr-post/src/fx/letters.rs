//! letters: words as a sticker over the picture (videosticker, a clip of `shape = "text"`), or a face that shows
//! the picture under it in its negative: a coverage the words were set in, carried into the frame, its face (a clip's
//! frame, or the negative), its rim and its shadow (shaders/fx_letters.wgsl).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, BORDER_CONSTANT, BORDER_REPLICATE, Edge, Shadow, plane_bytes};
use super::kit::{self, Source};
use super::plane::{self, Area};
use super::vsticker::{Carry, Part, filled, fitted};
use super::{Ctx, Decoded, Drawn, Effect, Input, warp};

const SRC: Source = ("fx_letters", include_str!("../shaders/fx_letters.wgsl"));

/// The words' coverage and its map (`mask`, as a Vsticker's matte);
/// the face: the clip's part with its map, or with neither the picture's negative; how it is laid (0 over, 1 screen,
/// 2 add), its rim, shadow, `scale` and strength, over the box `area` of the frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Letters {
    #[serde(default)]
    pub mask: Option<Mask>,
    /// Without words: an outline, as a Vsticker's.
    #[serde(default)]
    pub polygon: Option<Vec<[f32; 2]>>,
    #[serde(default)]
    pub clip: Option<(Part, Carry)>,
    pub area: [u32; 4],
    #[serde(default)]
    pub blend: u32,
    #[serde(default)]
    pub edge: Option<Edge>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
    pub scale: f64,
    pub strength: f64,
}

/// Words set: `size` float32 0..1 in a file kept for the run, and how they are carried into the frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Mask {
    pub file: String,
    pub size: [u32; 2],
    pub carry: Carry,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    fw: u32,
    blend: u32,
    face: u32,
    rim: u32,
}

impl Mask {
    fn input(&self) -> Input {
        Input::Kept { path: self.file.clone(), count: (self.size[0] * self.size[1]) as usize }
    }
}

impl Effect for Letters {
    fn inputs(&self) -> Vec<Input> {
        let mut v: Vec<Input> = self.mask.iter().map(Mask::input).collect();
        v.extend(self.clip.iter().map(|(c, _)| Input::Clip { source: c.source.clone(), index: c.index }));
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let at = Area::of((w, h), self.area);
        let [x0, y0, ..] = self.area;
        let cov = cx.scratch("vsticker.cov", at.bytes());
        match (&self.mask, &self.polygon) {
            (Some(mask), _) => {
                let ([mw, mh], words) = (mask.size, cx.upload(&mask.input(), &inputs[0]));
                match mask.carry.shrink {
                    Some([sw, sh]) => {
                        let small = cx.scratch("vsticker.asmall", sw as u64 * sh as u64 * 4);
                        plane::resize_area(cx, &words, (mw, mh), &small, (sw, sh));
                        plane::warp(cx, &small, &Area::whole(sw, sh), &cov, &at, &mask.carry.m, BORDER_CONSTANT);
                    }
                    None => plane::warp(cx, &words, &Area::whole(mw, mh), &cov, &at, &mask.carry.m, BORDER_CONSTANT),
                }
            }
            (None, Some(points)) if points.len() >= 3 => filled(cx, points, &at, &cov),
            _ => bail!("letters: neither words nor an outline"),
        }
        let rgb = cx.scratch("vsticker.rgb", at.bytes4());
        if let Some((part, carry)) = &self.clip {
            let fit = fitted(cx, &part.source, part.index, &inputs[usize::from(self.mask.is_some())], part, ["vsticker.crop", "vsticker.fit"])?;
            let [tw, th] = part.size;
            let (pic, size) = match carry.shrink {
                Some([sw, sh]) => {
                    let small = cx.scratch("vsticker.small", plane_bytes(sw, sh));
                    figure::resize_area(cx, &fit, (tw, th), &small, (sw, sh));
                    (small, (sw, sh))
                }
                None => (fit, (tw, th)),
            };
            warp::warp_box(cx, &pic, size, &rgb, self.area, &carry.m, BORDER_REPLICATE, [0.0; 3]);
        }
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, w, h);
        let (t1, t2) = (cx.scratch("vsticker.t1", at.bytes()), cx.scratch("vsticker.t2", at.bytes()));
        let edge = self.edge.as_ref().filter(|e| e.width > 0.0);
        let p = Params { w: at.w, h: at.h, x0, y0, fw: w, blend: self.blend, face: self.clip.is_some() as u32, rim: 0 };
        let paper = edge.map(|e| {
            let ring = cx.scratch("vsticker.ring", at.bytes());
            plane::grow(cx, &cov, &ring, &t1, &t2, &at, e.width);
            if self.blend != 0 {                           // over a face of light the rim alone is paper
                kit::pass(cx, SRC, "rim", &p, &[(4, &cov), (5, &ring)], (at.w, at.h));
            }
            ring
        });
        if let Some(s) = self.shadow.as_ref().filter(|s| s.alpha > 0.0) {
            plane::cast(cx, &dst, paper.as_ref().unwrap_or(&cov), &t1, &t2, &at, s, self.scale);
        }
        if let (Some(g), Some(e)) = (&paper, edge) {
            plane::colour_by(cx, &dst, g, &at, e.color, None);
        }
        kit::pass(cx, SRC, "lay", &p, &[(1, &src), (2, &dst), (3, &rgb), (4, &cov)], (at.w, at.h));
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.strength);
        }
        Ok(Drawn::Dst)
    }
}
