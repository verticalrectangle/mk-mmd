//! sheet: a sticker sheet's live figure sticker (mkmmd.sheet.SheetFx._sheet without paper, hollows, doodles, tapes,
//! scribbles or a peel; laid as mkmmd.zap.ZapFx._lay_live lays it with no zap). mkmmd.gpufx.sheet works out the map
//! that lays the figure (its placement, keys, slap and the desk's drift), its rim, its lifted shadow and the strength.
//! The figure is cut as SheetFx cuts it: its coverage, and its picture times its coverage, each carried by the map into
//! the frame (framefx._warp: shrunk by area first where the map shrinks it), over the box they reach (the figure's
//! support from its layer's Cover, its rim and its shadow round it; fx/plane.rs); its die-cut rim is grown round it
//! (live_rim: with `bare`, round the figure opened by a disc, its thin parts left bare: shaders/fx_sheet.wgsl), the
//! shadow cast from the rim, the sticker laid, face + picture * (1 - rim), and the whole mixed in by the strength.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, BORDER_CONSTANT, Cutout, Edge, Shadow, WarpSpec};
use super::plane::{self, Area};
use super::warp::warp_box;
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_sheet.wgsl");
/// The map of a figure left where its frame shows it.
const IDENTITY: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// live_rim's `thin` as bounds on OpenCV's exact distances (px squared, whole numbers): a pixel of the figure is of its
/// core when no pixel of the ground lies under `core` from it, and keeps its rim when a pixel of the core lies `near`
/// from it at most.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Bare {
    pub core: u32,
    pub near: u32,
}

/// The live sticker on this frame: its figure (layer, the plate it is cut from or None for the picture as it reaches
/// the op, the map that lays it), its rim (None: none) and how its thin parts are left bare (None: the rim grown round
/// all of it), its shadow (lifted as its slap lifts it) and the strength.
#[derive(Debug, Clone, Deserialize)]
pub struct Sheet {
    pub figure: Cutout,
    #[serde(default)]
    pub edge: Option<Edge>,
    #[serde(default)]
    pub bare: Option<Bare>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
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
    fh: u32,
    n: u32,
    flag: u32,
    colour: [f32; 4],
}

impl Params {
    fn over(at: &Area) -> Params {
        Params { w: at.w, h: at.h, x0: at.x0, y0: at.y0, fw: at.fw, fh: at.fh, ..Default::default() }
    }
}

fn run(cx: &mut Ctx, entry: &'static str, p: Params, bind: &[(u32, &wgpu::Buffer)]) {
    let k = cx.kernel("fx_sheet", SRC, entry);
    let u = cx.uniform(&p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, crate::gpu::tiles(p.w, p.h));
}

/// The largest whole number whose square is `n` at most.
fn isqrt(n: u32) -> u32 {
    let mut r = (n as f64).sqrt() as u32;
    while r * r > n {
        r -= 1;
    }
    while (r + 1) * (r + 1) <= n {
        r += 1;
    }
    r
}

impl Sheet {
    /// The figure cut over `at` into `cov` (its coverage, clipped to 0..1) and `rgb` (its picture times its coverage,
    /// then carried: a vec4 plane over `at`).
    fn cut(&self, cx: &mut Ctx, files: &[Arc<Decoded>], at: &Area, cov: &wgpu::Buffer, rgb: &wgpu::Buffer) {
        let (w, h) = (cx.w, cx.h);
        let frame = Area::whole(w, h);
        let spec = self.figure.warp.clone().unwrap_or(WarpSpec { m: IDENTITY, shrink: None });
        let inv = figure::inverse(&spec.m);
        let layer = cx.upload(&Input::Png(self.figure.layer.clone(), Kind::Luma), &files[0]);
        let m = cx.scratch("sheet.m", frame.bytes());
        plane::unpack(cx, &layer, &m, &frame);
        let pm = cx.scratch("sheet.pm", frame.bytes4());
        let lut = cx.lut.clone();
        match &self.figure.plate {
            Some(p) => {
                let plate = cx.upload(&Input::Png(p.clone(), Kind::Picture), &files[1]);
                run(cx, "premul_plate", Params::over(&frame), &[(1, &m), (6, &plate), (7, &lut), (9, &pm)]);
            }
            None => {
                let src = cx.src.clone();
                run(cx, "premul_picture", Params::over(&frame), &[(1, &m), (8, &src), (9, &pm)]);
            }
        }
        let span = [at.x0, at.y0, at.x0 + at.w, at.y0 + at.h];
        match spec.shrink {
            Some([tw, th]) => {
                let small = Area::whole(tw, th);
                let ms = cx.scratch("sheet.ms", small.bytes());
                plane::resize_area(cx, &m, (w, h), &ms, (tw, th));
                plane::warp(cx, &ms, &small, cov, at, &inv, BORDER_CONSTANT);
                let ps = cx.scratch("sheet.ps", small.bytes4());
                figure::resize_area(cx, &pm, (w, h), &ps, (tw, th));
                warp_box(cx, &ps, (tw, th), rgb, span, &inv, BORDER_CONSTANT, [0.0; 3]);
            }
            None => {
                plane::warp(cx, &m, &frame, cov, at, &inv, BORDER_CONSTANT);
                warp_box(cx, &pm, (w, h), rgb, span, &inv, BORDER_CONSTANT, [0.0; 3]);
            }
        }
        run(cx, "unit", Params::over(at), &[(2, cov)]);
        cx.mark("sheet cut");
    }

    /// live_rim's opening of coverage `cov` (over `at`) into `out` (1 in it, else 0): its core (the pixels of the figure,
    /// covered a half or more, with no pixel of the ground under `core` px squared from them), then the pixels of the
    /// figure within `near` px squared of the core; through `t1`, `t2`.
    #[allow(clippy::too_many_arguments)]
    fn open(cx: &mut Ctx, b: Bare, cov: &wgpu::Buffer, out: &wgpu::Buffer, t1: &wgpu::Buffer, t2: &wgpu::Buffer,
            at: &Area) {
        let far = isqrt(b.core.saturating_sub(1));
        let near = isqrt(b.near);
        let p = Params::over(at);
        run(cx, "ground_cols", Params { n: far, ..p }, &[(1, cov), (2, t1)]);
        run(cx, "core_rows", Params { n: far, flag: b.core, ..p }, &[(1, t1), (3, cov), (2, t2)]);
        run(cx, "core_cols", Params { n: near, ..p }, &[(1, t2), (2, t1)]);
        run(cx, "open_rows", Params { n: near, flag: b.near, ..p }, &[(1, t1), (3, cov), (2, out)]);
    }

    /// The sticker laid on `pic` (the frame's picture, in place) over `at`: cut, rimmed, its shadow cast and laid.
    fn lay(&self, cx: &mut Ctx, files: &[Arc<Decoded>], at: &Area, pic: &wgpu::Buffer, edge: Option<&Edge>,
           shadow: Option<&Shadow>) {
        let cov = cx.scratch("sheet.cov", at.bytes());
        let rgb = cx.scratch("sheet.rgb", at.bytes4());
        self.cut(cx, files, at, &cov, &rgb);
        let t1 = cx.scratch("sheet.t1", at.bytes());
        let t2 = cx.scratch("sheet.t2", at.bytes());
        let ring = match edge {
            None => cov.clone(),
            Some(e) => {
                let ring = cx.scratch("sheet.ring", at.bytes());
                match self.bare {
                    None => plane::grow(cx, &cov, &ring, &t1, &t2, at, e.width),
                    Some(b) => {
                        let open = cx.scratch("sheet.open", at.bytes());
                        Self::open(cx, b, &cov, &open, &t1, &t2, at);
                        plane::grow(cx, &open, &ring, &t1, &t2, at, e.width);
                        run(cx, "rim", Params::over(at), &[(3, &cov), (2, &ring)]);
                    }
                }
                cx.mark("sheet rim");
                ring
            }
        };
        if let Some(s) = shadow {
            plane::cast(cx, pic, &ring, &t1, &t2, at, s, 1.0);
            cx.mark("sheet shadow");
        }
        let mut p = Params::over(at);
        if let Some(e) = edge {
            p.flag = 1;
            p.colour = [e.color[0], e.color[1], e.color[2], 0.0];
        }
        run(cx, "lay", p, &[(1, &cov), (3, &ring), (8, &rgb), (9, pic)]);
        cx.mark("sheet lay");
    }
}

impl Effect for Sheet {
    fn inputs(&self) -> Vec<Input> {
        self.figure.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let mixed = self.strength < 1.0;
        let pic = if mixed {
            cx.copy_src_to_dst();
            dst.clone()
        } else {
            src.clone()
        };
        let edge = self.edge.filter(|e| e.width > 0.0);
        let shadow = self.shadow.filter(|s| s.alpha > 0.0);
        // the box the figure, its rim and its shadow reach; none of it: nothing laid
        let reach = figure::paste_reach(edge.as_ref(), shadow.as_ref());
        let at = match figure::support(cx, &self.figure, &files[0]) {
            Some(None) => None,
            Some(Some([x0, y0, x1, y1])) => Some(Area::of((w, h), [x0.saturating_sub(reach), y0.saturating_sub(reach),
                                                                   (x1 + reach).min(w), (y1 + reach).min(h)])),
            None => Some(Area::whole(w, h)),
        };
        if let Some(at) = at {
            self.lay(cx, files, &at, &pic, edge.as_ref(), shadow.as_ref());
        }
        if mixed {
            figure::mix(cx, &src, &dst, w, h, self.strength);
            return Ok(Drawn::Dst);
        }
        Ok(Drawn::Src)
    }
}
