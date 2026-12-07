//! quad (mkmmd.core.quad): another shot's picture set into an opening of the host frame, a quad pinned to four scene
//! points, in perspective (shaders/fx_quad.wgsl). mkmmd.core.quad.op works out the homography from the corners' point
//! layers, the edges, where the shot's own frame lies in the opening and the hairline's width and darkness; this
//! unpacks the plates, draws the frame effects of the shot's plate on it first (`narrow_ops`, the ops of
//! mkmmd.gpufx.onplate, each as it draws on a frame), then sets the picture into the host frame in place.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input, Op};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_quad.wgsl");
const UNPACK: &str = include_str!("../shaders/unpack.wgsl");

/// `wide` the widened view's plate (None: the shot's own plate alone, `edge`), `narrow` the shot's own (on a dive's
/// frames, or with `edge`), `front` the host's coverage of what stands in front of the opening; `narrow_ops` drawn on
/// the shot's own plate first; `h` pixel (x, y, 1) -> the opening's (u, v, 1), row-major; `edges` (a, b, c) of the top,
/// right, bottom and left sides, a x + b y + c px inside; `centre` and `half` where the shot's own frame lies in the
/// opening's (u, v), `s` how much wider the widened view is; `shadow` (width px, darkness); `color` the shadow's.
#[derive(Debug, Clone, Deserialize)]
pub struct Quad {
    pub wide: Option<String>,
    pub narrow: Option<String>,
    pub front: Option<String>,
    #[serde(default)]
    pub edge: bool,
    #[serde(default)]
    pub narrow_ops: Vec<Op>,
    pub h: [f32; 9],
    pub edges: [[f32; 3]; 4],
    pub centre: [f32; 2],
    pub half: [f32; 2],
    pub s: f32,
    pub shadow: [f32; 2],
    pub color: [f32; 3],
    pub narrow_full: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    flags: u32,
    front: u32,
    hm: [[f32; 4]; 3],
    edges: [[f32; 4]; 4],
    place: [f32; 4],
    more: [f32; 4],
    shadow: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    w: u32,
    h: u32,
    a: u32,
    b: u32,
}

impl Quad {
    /// Its own files: the plates and the coverage, in this order, before the nested ops' files.
    fn own(&self) -> Vec<Input> {
        let mut v = Vec::new();
        if let Some(p) = &self.wide {
            v.push(Input::Png(p.clone(), Kind::Picture));
        }
        if let Some(p) = &self.narrow {
            v.push(Input::Png(p.clone(), Kind::Picture));
        }
        if let Some(p) = &self.front {
            v.push(Input::Png(p.clone(), Kind::Luma));
        }
        v
    }
}

impl Effect for Quad {
    fn inputs(&self) -> Vec<Input> {
        let mut v = self.own();
        for op in &self.narrow_ops {
            v.extend(op.effect().inputs());
        }
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        if !(self.narrow_full > 0.0 && self.narrow_full < 1.0) {
            bail!("quad: narrow_full {} is not in (0, 1)", self.narrow_full);
        }
        if self.wide.is_none() && self.narrow.is_none() {
            bail!("quad: neither a wide nor a narrow plate");
        }
        if !self.narrow_ops.is_empty() && self.narrow.is_none() {
            bail!("quad: ops for a narrow plate it does not have");
        }
        let (w, h) = (cx.w, cx.h);
        let own = self.own();
        let unpack = cx.kernel("unpack", UNPACK, "unpack_picture");
        let dims = cx.uniform(&Dims { w, h, a: 0, b: 0 });
        let lut = cx.lut.clone();
        let bytes = w as u64 * h as u64 * 16;
        let groups = cx.tiles();
        let mut at = 0;
        let picture = |cx: &mut Ctx, i: usize, slot: usize| {
            let packed = cx.upload(&own[i], &inputs[i]);
            let pic = cx.scratch_at("quad_plate", slot, bytes);
            cx.pass(&unpack, &[(0, &dims), (1, &packed), (2, &lut), (3, &pic)], groups);
            pic
        };
        let wide = match &self.wide {
            Some(_) => {
                at += 1;
                Some(picture(cx, at - 1, 0))
            }
            None => None,
        };
        let mut narrow = match &self.narrow {
            Some(_) => {
                at += 1;
                Some(picture(cx, at - 1, 1))
            }
            None => None,
        };
        let front = match &self.front {
            Some(_) => {
                at += 1;
                cx.upload(&own[at - 1], &inputs[at - 1])
            }
            None => cx.table("quad_none", &[0u32; 4]),
        };
        if let Some(first) = narrow.clone().filter(|_| !self.narrow_ops.is_empty()) {
            // the shot's own frame effects, on its plate: ping-pong between two plate pictures, as the frame's are
            let other = cx.scratch_at("quad_plate", 2, bytes);
            let pics = [first, other];
            let mut cur = 0usize;
            let mut rest = &inputs[own.len()..];
            for op in &self.narrow_ops {
                let n = op.effect().inputs().len();
                if rest.len() < n {
                    bail!("quad: the plate's ops have fewer files than they name");
                }
                let (files, more) = rest.split_at(n);
                rest = more;
                let mut sub = Ctx {
                    gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: &pics[cur], dst: &pics[1 - cur], lut: cx.lut,
                    levels: cx.levels, res: cx.res, stamps: None, staged: cx.staged,
                };
                if op.effect().draw(&mut sub, files)? == Drawn::Dst {
                    cur = 1 - cur;
                }
            }
            narrow = Some(pics[cur].clone());
        }
        let none = cx.table("quad_nopic", &[0f32; 4]);
        let e = self.edges;
        let m = self.h;
        let p = cx.uniform(&Params {
            w,
            h,
            flags: (self.wide.is_some() as u32) | ((self.narrow.is_some() as u32) << 1) | ((self.edge as u32) << 2),
            front: self.front.is_some() as u32,
            hm: [[m[0], m[1], m[2], 0.0], [m[3], m[4], m[5], 0.0], [m[6], m[7], m[8], 0.0]],
            edges: [
                [e[0][0], e[0][1], e[0][2], 0.0],
                [e[1][0], e[1][1], e[1][2], 0.0],
                [e[2][0], e[2][1], e[2][2], 0.0],
                [e[3][0], e[3][1], e[3][2], 0.0],
            ],
            place: [self.centre[0], self.centre[1], self.half[0], self.half[1]],
            more: [self.s, self.narrow_full, 0.0, 0.0],
            shadow: [self.shadow[0], self.shadow[1], 0.0, 0.0],
            color: [self.color[0], self.color[1], self.color[2], 0.0],
        });
        let k = cx.kernel("fx_quad", SRC, "quad");
        let pic = cx.src.clone();
        let wide = wide.unwrap_or_else(|| none.clone());
        let narrow = narrow.unwrap_or(none);
        cx.pass(&k, &[(0, &p), (1, &pic), (2, &wide), (3, &narrow), (4, &front)], groups);
        Ok(Drawn::Src)
    }
}
