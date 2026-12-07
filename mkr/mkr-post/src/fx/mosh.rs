//! mosh (mkmmd.framefx.mosh_step, mosh_carry, FrameFx._moshed, _mosh, mkmmd.gpufx.mosh): a held picture carried along
//! block moves from frame to frame, mixed over the frame by the strength (shaders/fx_mosh.wgsl). Without a made-up
//! flow, the cut's frame before the span (or the one its `hold` names) is held and carried along the cut's own motion:
//! mkmmd.gpufx.mosh works the motion out on the CPU (optical flow at a quarter size, its blocks); when what is held is
//! of the frame before, only this frame's step is taken, else the whole way from the start, as FrameFx._moshed does.
//! With a flow, the picture as it reaches the op on the span's first frame (or the held second's frame) is held and
//! carried its `carries` whole-pixel steps along the flow's fixed block moves on every frame; with `add` the flow is
//! carried after each step of the cut's own motion instead. A held picture may carry an alpha (`alpha`: a picture
//! file it holds, `plate`, premultiplied; or a mosh that clears): what is read past the frame's edges is then empty
//! (`edges`) and her figure on each frame empties what lies under it (`sweeps`), so the motion drags the held picture
//! off the frame and carries what she swept away on. The held picture stays here from one frame to the next
//! (Ctx::held).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::pixelsort::Mask;
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = concat!(include_str!("../shaders/sample.wgsl"), "\n", include_str!("../shaders/fx_mosh.wgsl"));

/// A made-up flow (mkmmd.framefx.mosh_flow): `moves`, its blocks' whole-pixel moves (gw x gh x 2 float32 kept on
/// disk); `fresh` on the span's first frame (the picture it starts from is held), else what is held is of the frame
/// before; `carries` steps along the moves a frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Flow {
    pub moves: String,
    pub fresh: bool,
    pub carries: u32,
}

/// Mosh `id` on `frame`. Held from `plate` (a picture file of the frame's size, RGBA, premultiplied here), else
/// `start` (the cut's frame, a PNG), else the picture as it reaches the op, and carried along `steps` ((frame g, the
/// blocks of the motion into g: gw x gh x 2 float32 kept on disk), every one since the start) and/or a `flow` (its
/// moves on every frame, or with `add` after each step). `sweeps` ((frame g, her figure layer there)) empty the held
/// picture under her after frame g's motion; `edges` empties what is read past the frame; `alpha`: the held picture
/// carries an alpha and is laid by it. `cols` and `rows` the block each pixel's column and row read; mixed in by the
/// strength `s` (0: the held picture goes on, the frame is left as it is), with a mask by the figure.
#[derive(Debug, Clone, Deserialize)]
pub struct Mosh {
    pub id: u32,
    pub frame: i64,
    #[serde(default)]
    pub start: Option<String>,
    pub steps: Vec<(i64, String)>,
    #[serde(default)]
    pub flow: Option<Flow>,
    pub gw: u32,
    pub gh: u32,
    pub cols: Vec<u32>,
    pub rows: Vec<u32>,
    pub s: f64,
    #[serde(default)]
    pub mask: Option<Mask>,
    #[serde(default)]
    pub plate: Option<String>,
    #[serde(default)]
    pub alpha: bool,
    #[serde(default)]
    pub edges: bool,
    #[serde(default)]
    pub add: bool,
    #[serde(default)]
    pub sweeps: Vec<(i64, String)>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    gw: u32,
    masked: u32,
    s: f32,
    one_minus: f32,
    carries: u32,
    pad: f32,
    edges: u32,
    alpha: u32,
    plate: u32,
    pad2: u32,
}

impl Effect for Mosh {
    fn inputs(&self) -> Vec<Input> {
        let n = (self.gw * self.gh * 2) as usize;
        let mut out: Vec<Input> = self.start.iter().map(|p| Input::Png(p.clone(), Kind::Picture)).collect();
        out.extend(self.plate.iter().map(|p| Input::Png(p.clone(), Kind::Layer)));
        out.extend(self.steps.iter().map(|(_, p)| Input::Kept { path: p.clone(), count: n }));
        out.extend(self.flow.iter().map(|f| Input::Kept { path: f.moves.clone(), count: n }));
        out.extend(self.sweeps.iter().map(|(_, p)| Input::Png(p.clone(), Kind::Luma)));
        out.extend(self.mask.iter().map(|m| Input::Png(m.figure.clone(), Kind::Luma)));
        out
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        if self.cols.len() != w as usize || self.rows.len() != h as usize {
            bail!("mosh {}: {} columns and {} rows of blocks for a {w}x{h} frame", self.id, self.cols.len(),
                  self.rows.len());
        }
        let key = format!("mosh{}", self.id);
        let (held, at) = cx.held(&key, plane_bytes(w, h));
        let all = self.inputs();
        let p = Params {
            w, h, gw: self.gw, masked: self.mask.as_ref().map_or(0, |m| if m.inside { 1 } else { 2 }),
            s: self.s as f32, one_minus: (1.0 - self.s) as f32, carries: self.flow.as_ref().map_or(0, |f| f.carries),
            edges: self.edges as u32, alpha: self.alpha as u32, plate: self.plate.is_some() as u32,
            ..Default::default()
        };
        let u = cx.uniform(&p);
        let (cols, rows) = (cx.table("cols", &self.cols), cx.table("rows", &self.rows));
        let tmp = cx.scratch("mosh_tmp", plane_bytes(w, h));
        // where each kind of input starts in `all`
        let start_k = 0usize;
        let plate_k = start_k + self.start.is_some() as usize;
        let steps_k = plate_k + self.plate.is_some() as usize;
        let flow_k = steps_k + self.steps.len();
        let sweeps_k = flow_k + self.flow.is_some() as usize;
        let mask_k = sweeps_k + self.sweeps.len();

        let pure_flow = self.flow.is_some() && !self.add;
        let on = at == Some(self.frame - 1);             // what is held is of the frame before: one frame on
        let restart = match &self.flow {
            Some(f) if pure_flow => {
                if !f.fresh && !on {
                    bail!("mosh {} on frame {}: its flow goes on from frame {} but what is held is of {at:?}", self.id,
                          self.frame, self.frame - 1);
                }
                f.fresh
            }
            _ => !on,
        };
        if restart {
            // the picture it starts from: the plate, the start, or the picture as it reaches the op
            let target = if self.alpha { &tmp } else { &held };
            if self.plate.is_some() {
                let b = cx.upload(&all[plate_k], &inputs[plate_k]);
                figure::unpack(cx, &b, target, w, h);
            } else if self.start.is_some() {
                let b = cx.upload(&all[start_k], &inputs[start_k]);
                figure::unpack(cx, &b, target, w, h);
            } else {
                let src = cx.src.clone();
                figure::copy(cx, &src, target, w, h);
            }
            if self.alpha {                               // premultiplied by the plate's alpha, or opaque
                let ready = cx.kernel("fx_mosh", SRC, "ready");
                cx.pass(&ready, &[(0, &u), (1, &tmp), (2, &held)], crate::gpu::tiles(w, h));
            }
        }
        let moves = if self.flow.is_some() { Some(cx.upload(&all[flow_k], &inputs[flow_k])) } else { None };
        let carry = cx.kernel("fx_mosh", SRC, "carry");
        let sweep = cx.kernel("fx_mosh", SRC, "sweep");
        let step = cx.kernel("fx_mosh", SRC, "step");
        let do_sweep = |cx: &mut Ctx, j: usize| {
            let fig = cx.upload(&all[sweeps_k + j], &inputs[sweeps_k + j]);
            let lut = cx.lut.clone();
            cx.pass(&sweep, &[(0, &u), (2, &held), (7, &fig), (8, &lut)], crate::gpu::tiles(w, h));
        };
        if pure_flow {
            let mv = moves.as_ref().expect("a flow's moves");
            cx.pass(&carry, &[(0, &u), (1, &held), (2, &tmp), (3, mv), (4, &cols), (5, &rows)], crate::gpu::tiles(w, h));
            figure::copy(cx, &tmp, &held, w, h);
            for (j, (g, _)) in self.sweeps.iter().enumerate() {
                if *g == self.frame {
                    do_sweep(cx, j);
                }
            }
        } else {
            // every frame since the start (or this one alone): its step, the flow after it with `add`, her sweep
            let mut frames: Vec<i64> = self.steps.iter().map(|(g, _)| *g).chain(self.sweeps.iter().map(|(g, _)| *g))
                .filter(|g| restart || *g >= self.frame).collect();
            frames.sort_unstable();
            frames.dedup();
            for g in frames {
                if let Some(j) = self.steps.iter().position(|(f, _)| *f == g) {
                    let blocks = cx.upload(&all[steps_k + j], &inputs[steps_k + j]);
                    cx.pass(&step, &[(0, &u), (1, &held), (2, &tmp), (3, &blocks), (4, &cols), (5, &rows)],
                            crate::gpu::tiles(w, h));
                    figure::copy(cx, &tmp, &held, w, h);
                    if let (true, Some(mv)) = (self.add, moves.as_ref()) {
                        cx.pass(&carry, &[(0, &u), (1, &held), (2, &tmp), (3, mv), (4, &cols), (5, &rows)],
                                crate::gpu::tiles(w, h));
                        figure::copy(cx, &tmp, &held, w, h);
                    }
                }
                if let Some(j) = self.sweeps.iter().position(|(f, _)| *f == g) {
                    do_sweep(cx, j);
                }
            }
        }
        cx.hold(&key, self.frame);
        if self.s <= 0.0 {
            return Ok(Drawn::Src);
        }
        let fig = if self.mask.is_some() { cx.upload(&all[mask_k], &inputs[mask_k]) } else { cx.table("fig", &[0u32]) };
        let (img, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let mix = cx.kernel("fx_mosh", SRC, "mix");
        cx.pass(&mix, &[(0, &u), (1, &held), (2, &dst), (6, &img), (7, &fig), (8, &lut)], crate::gpu::tiles(w, h));
        Ok(Drawn::Dst)
    }
}
