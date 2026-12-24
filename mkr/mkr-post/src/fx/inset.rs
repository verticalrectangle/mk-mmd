//! inset: the picture set into a part of a recording, the view moving from the recording's whole frame to the picture
//! alone (inset, inset; shaders/fx_inset.wgsl); and `within`: other effects drawn on a part of the frame
//! as if it were the whole of it (picturefx.PictureFx._region).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, BORDER_REPLICATE, plane_bytes};
use super::kit::{self, Source};
use super::vsticker::{Part, shown};
use super::{Ctx, Decoded, Drawn, Effect, Input, Op, sky, warp};

const SRC: Source = ("fx_inset", include_str!("../shaders/fx_inset.wgsl"));

/// The clip's frame (its part fitted to the frame when the view is the whole of it, else all of it at its own size with
/// `map`, the frame's px to the clip's), and the box of the frame the picture lands in (px, x0, y0, x1, y1).
#[derive(Debug, Clone, Deserialize)]
pub struct Inset {
    pub clip: Part,
    #[serde(default)]
    pub map: Option<[f32; 6]>,
    pub into: [f64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    m: [f32; 4],
    at: [u32; 4],
}

impl Effect for Inset {
    fn inputs(&self) -> Vec<Input> {
        vec![Input::Clip { source: self.clip.source.clone(), index: self.clip.index }]
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let mut back = shown(cx, &self.clip, &files[0])?;
        let [cw, ch] = self.clip.size;
        if let Some(m) = &self.map {
            let out = cx.scratch("inset.back", n);
            if m[0] < 1.0 {
                sky::cubic(cx, &back, (cw, ch), &out, (w, h), m, BORDER_REPLICATE, [0.0; 3]);
            } else {
                warp::warp(cx, &back, (cw, ch), &out, (w, h), m, BORDER_REPLICATE, [0.0; 3]);
            }
            back = out;
        } else if (cw, ch) != (w, h) {
            bail!("inset: the clip's part is {cw}x{ch}, not the frame's {w}x{h}, and has no map");
        }
        let [x0, y0, x1, y1] = self.into;
        let (bw, bh) = (x1 - x0, y1 - y0);
        let (iw, ih) = (kit::round(bw).max(1) as u32, kit::round(bh).max(1) as u32);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let small = if (iw, ih) == (w, h) { src } else {
            let small = cx.scratch("inset.small", plane_bytes(iw, ih));
            if (iw as u64) * (ih as u64) < w as u64 * h as u64 {
                figure::resize_area(cx, &src, (w, h), &small, (iw, ih));
            } else {
                figure::resize_linear(cx, &src, (w, h), &small, (iw, ih));
            }
            small
        };
        let (kx, ky) = (bw / iw as f64, bh / ih as f64);
        let p = Params { w, h, sw: iw, sh: ih,
                         m: [(1.0 / kx) as f32, (1.0 / ky) as f32, ((0.5 - x0 - 0.5 * kx) / kx) as f32, ((0.5 - y0 - 0.5 * ky) / ky) as f32],
                         at: [0; 4] };
        kit::pass(cx, SRC, "inset", &p, &[(1, &small), (2, &dst), (3, &back)], (w, h));
        Ok(Drawn::Dst)
    }
}

/// `ops` drawn on the box `area` (x0, y0, x1, y1 px) of the frame, cut out, and put back.
#[derive(Debug, Clone, Deserialize)]
pub struct Within {
    pub area: [u32; 4],
    pub ops: Vec<Op>,
}

impl Effect for Within {
    fn inputs(&self) -> Vec<Input> {
        self.ops.iter().flat_map(|o| o.effect().inputs()).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let [x0, y0, x1, y1] = self.area;
        if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h {
            bail!("within: box {:?} is no part of the {w}x{h} frame", self.area);
        }
        let (bw, bh) = (x1 - x0, y1 - y0);
        let n = plane_bytes(bw, bh);
        let pics = [cx.scratch_at("within", 0, n), cx.scratch_at("within", 1, n)];
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let at = [x0, y0, bw, bh];
        kit::pass(cx, SRC, "cut", &Params { w: bw, h: bh, sw: w, sh: h, m: [0.0; 4], at }, &[(1, &src), (2, &pics[0])], (bw, bh));
        let (mut cur, mut rest) = (0usize, files);
        for op in &self.ops {
            let (mine, more) = rest.split_at(op.effect().inputs().len());
            rest = more;
            let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w: bw, h: bh, src: &pics[cur], dst: &pics[1 - cur], lut: cx.lut,
                                levels: cx.levels, res: cx.res, stamps: None, staged: cx.staged };
            if op.effect().draw(&mut sub, mine)? == Drawn::Dst {
                cur = 1 - cur;
            }
        }
        figure::copy(cx, &src, &dst, w, h);
        kit::pass(cx, SRC, "put", &Params { w, h, sw: bw, sh: bh, m: [0.0; 4], at }, &[(1, &pics[cur]), (2, &dst)], (bw, bh));
        Ok(Drawn::Dst)
    }
}
