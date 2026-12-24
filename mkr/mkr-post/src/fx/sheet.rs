//! sheet: a sticker sheet's live figure sticker (sheet.SheetFx._sheet without paper, hollows, doodles, tapes,
//! scribbles or a peel; laid as zap.ZapFx._lay_live lays it with no zap). sheet works out the map
//! that lays the figure (its placement, keys, slap and the desk's drift), its rim, its lifted shadow and the strength.
//! The figure is cut as SheetFx cuts it: its coverage, and its picture times its coverage, each carried by the map into
//! the frame (framefx._warp: shrunk by area first where the map shrinks it), over the box they reach (the figure's
//! support from its layer's Cover, its rim and its shadow round it; fx/plane.rs); its die-cut rim is grown round it
//! (live_rim: with `bare`, round the figure opened by a disc, its thin parts left bare: shaders/fx_sheet.wgsl), the
//! shadow cast from the rim, the sticker laid, face + picture * (1 - rim), and the whole mixed in by the strength.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, BORDER_CONSTANT, Cutout, Edge, Shadow, WarpSpec};
use super::peel::Pull;
use super::plane::{self, Area};
use super::warp::warp_box;
use super::zap::{self, Zaps};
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
    /// The zaps its sticker goes through.
    #[serde(default)]
    pub zaps: Option<Zaps>,
    /// The picture the figure is cut from, where it is one a `hold` op kept and not the picture as it reaches the op.
    #[serde(default)]
    pub kept: Option<(String, i64)>,
    /// A flat colour in place of the figure's picture.
    #[serde(default)]
    pub fill: Option<[f32; 3]>,
    /// It is coming off, rolled up (and casts the roll's shadow, not its own).
    #[serde(default)]
    pub pull: Option<Pull>,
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
    fn cut(&self, cx: &mut Ctx, files: &[Arc<Decoded>], at: &Area, cov: &wgpu::Buffer, rgb: &wgpu::Buffer) -> Result<()> {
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
                let src = match &self.kept {
                    None => cx.src.clone(),
                    Some((key, frame)) => {
                        let (b, of) = cx.held(key, figure::plane_bytes(w, h));
                        if of != Some(*frame) {
                            bail!("frame {frame} is not kept under {key} (it holds {of:?}): the pass did not draw it first");
                        }
                        b
                    }
                };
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
        if let Some(c) = self.fill {
            const FILL: &str = "struct P { w: u32, h: u32, a: u32, b: u32, c: vec4<f32> }
                @group(0) @binding(0) var<uniform> D: P;
                @group(0) @binding(1) var<storage, read> cov: array<f32>;
                @group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;
                @compute @workgroup_size(16, 16)
                fn tint(@builtin(global_invocation_id) id: vec3<u32>) {
                    if (id.x < D.w && id.y < D.h) { let i = id.y * D.w + id.x; o[i] = vec4<f32>(D.c.xyz * cov[i], 0.0); }
                }";
            let p = [f32::from_bits(at.w), f32::from_bits(at.h), 0.0, 0.0, c[0], c[1], c[2], 0.0];
            super::kit::pass(cx, ("sheet_fill", FILL), "tint", &p, &[(1, cov), (2, rgb)], (at.w, at.h));
        }
        cx.mark("sheet cut");
        Ok(())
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

    /// The sticker laid on `pic` (the frame's picture, in place) over `at`: cut, rimmed, its shadow cast and laid; or put
    /// `aside` in a clear plane, with its coverage, for its zaps to lay.
    #[allow(clippy::too_many_arguments)]
    fn lay(&self, cx: &mut Ctx, files: &[Arc<Decoded>], at: &Area, pic: &wgpu::Buffer, edge: Option<&Edge>,
           shadow: Option<&Shadow>, aside: Option<&wgpu::Buffer>) -> Result<()> {
        let cov = cx.scratch("sheet.cov", at.bytes());
        let rgb = cx.scratch("sheet.rgb", at.bytes4());
        self.cut(cx, files, at, &cov, &rgb)?;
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
        if let Some(s) = shadow.filter(|_| aside.is_none()) {
            plane::cast(cx, pic, &ring, &t1, &t2, at, s, 1.0);
            cx.mark("sheet shadow");
        }
        let mut p = Params::over(at);
        if let Some(e) = edge {
            p.flag = 1;
            p.colour = [e.color[0], e.color[1], e.color[2], 0.0];
        }
        run(cx, "lay", p, &[(1, &cov), (3, &ring), (8, &rgb), (9, aside.unwrap_or(pic))]);
        if let Some(b) = aside {
            zap::cover_in(cx, b, &ring, at);
        }
        cx.mark("sheet lay");
        Ok(())
    }
}

impl Sheet {
    /// The box the figure, its rim and its shadow reach; None: nothing to lay.
    fn reached(&self, cx: &mut Ctx, layer: &Decoded, edge: Option<&Edge>, shadow: Option<&Shadow>) -> Option<Area> {
        let (w, h) = (cx.w, cx.h);
        let reach = figure::paste_reach(edge, shadow);
        match figure::support(cx, &self.figure, layer) {
            Some(b) => b.map(|[x0, y0, x1, y1]| Area::of((w, h), [x0.saturating_sub(reach), y0.saturating_sub(reach),
                                                                  (x1 + reach).min(w), (y1 + reach).min(h)])),
            None => Some(Area::whole(w, h)),
        }
    }

    /// The sticker alone, its picture times its coverage with its coverage in w, in the clear plane `out` of the frame's size.
    pub fn aside(&self, cx: &mut Ctx, files: &[Arc<Decoded>], out: &wgpu::Buffer) -> Result<()> {
        cx.enc.clear_buffer(out, 0, None);
        let edge = self.edge.filter(|e| e.width > 0.0);
        match self.reached(cx, &files[0], edge.as_ref(), None) {
            Some(at) => self.lay(cx, files, &at, out, edge.as_ref(), None, Some(out)),
            None => Ok(()),
        }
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
        let at = self.reached(cx, &files[0], edge.as_ref(), shadow.as_ref());
        let zaps = self.zaps.as_ref().filter(|z| z.on());
        let aside = zaps.map(|_| ()).or(self.pull.as_ref().map(|_| ())).map(|_| cx.scratch("sheet.aside", figure::plane_bytes(w, h)));
        if let Some(b) = &aside {
            cx.enc.clear_buffer(b, 0, None);
        }
        if let Some(at) = at {
            self.lay(cx, files, &at, &pic, edge.as_ref(), shadow.as_ref(), aside.as_ref())?;
        }
        if let (Some(z), Some(b)) = (zaps, &aside) {
            z.lay(cx, b, shadow.as_ref(), &pic)?;
        } else if let (Some(p), Some(b)) = (&self.pull, &aside) {
            p.draw(cx, b, &pic)?;
        }
        if mixed {
            figure::mix(cx, &src, &dst, w, h, self.strength);
            return Ok(Drawn::Dst);
        }
        Ok(Drawn::Src)
    }
}
