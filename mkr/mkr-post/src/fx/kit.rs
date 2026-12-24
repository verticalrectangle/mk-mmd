//! What the effects planned from their own entry share: a pass over a plane with the parameters and buffers it binds,
//! the part of the picture a mask keeps, the noise's calls, and the entry's clock.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::fields::{NoiseCall, Region};
use super::figure::{self, plane_bytes};
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Input, Op};
use crate::pngio::Kind;

const KIT: Source = ("fx_kit", concat!(include_str!("../shaders/poly.wgsl"), "\n", include_str!("../shaders/fx_kit.wgsl")));

/// A kernel source file: its name and its text.
pub type Source = (&'static str, &'static str);

/// One dispatch of `entry` of `src` over a `w` x `h` plane: `p` its uniform (binding 0), `bind` the rest.
pub fn pass<P: Pod>(cx: &mut Ctx, src: Source, entry: &'static str, p: &P, bind: &[(u32, &wgpu::Buffer)],
                    (w, h): (u32, u32)) {
    let k = cx.kernel(src.0, src.1, entry);
    let u = cx.uniform(p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = Vec::with_capacity(bind.len() + 1);
    all.push((0, &u));
    all.extend_from_slice(bind);
    cx.pass(&k, &all, crate::gpu::tiles(w, h));
}

/// The part of the picture an entry's `mask` keeps (FrameFx._masked): the figure's coverage as a plane (.x) and which
/// of it counts: 0 the whole picture (a plane that is never read), 1 the figure, 2 what it leaves.
pub fn region(cx: &mut Ctx, mask: Option<&Region>, file: Option<&Arc<Decoded>>) -> (wgpu::Buffer, u32) {
    match (mask, file) {
        (Some(r), Some(f)) => (r.plane(cx, f), if r.ground { 2 } else { 1 }),
        _ => (cx.scratch("kit.none", 16), 0),
    }
}

/// The input of an entry's mask, for Effect::inputs.
pub fn region_input(mask: &Option<Region>) -> Vec<Input> {
    mask.iter().map(Region::input).collect()
}

/// fields.noise's call at time `tau` with `seed` (fields.wgsl's field_noise): its slice and Catmull-Rom weights.
pub fn noise_call(tau: f64, seed: i32) -> NoiseCall {
    let k = tau.floor();
    let f = tau - k;
    let w = [0.5 * (-f + 2.0 * f * f - f * f * f), 0.5 * (2.0 - 5.0 * f * f + 3.0 * f * f * f),
             0.5 * (f + 4.0 * f * f - 3.0 * f * f * f), 0.5 * (f * f * f - f * f)];
    NoiseCall { k: k as i32, seed, pad: [0; 2], w: w.map(|v| v as f32) }
}

/// A colour (or any triple) as a kernel's vec4.
pub fn v4(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 0.0]
}

/// Python's int(round(x)): halves to even.
pub fn round(x: f64) -> i64 {
    x.round_ties_even() as i64
}


/// fx_kit.wgsl's parameters.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    n: u32,
    first: u32,
    x0: i32,
    y0: i32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    colour: [f32; 4],
}

// ---------------------------------------------------------------------------------------------- the other picture
/// A picture of the output's size besides the one that reaches the op, with frame effects of its own drawn on it first:
/// a file (another shot's plate), a finished frame a `hold` op kept (fx/columns.rs), or with neither the picture that
/// reaches the op itself.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Plate {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub held: Option<String>,
    #[serde(default)]
    pub held_frame: i64,
    #[serde(default)]
    pub ops: Vec<Op>,
}

impl Plate {
    pub fn inputs(&self) -> Vec<Input> {
        let mut v: Vec<Input> = self.path.iter().map(|p| Input::Png(p.clone(), Kind::Picture)).collect();
        for op in &self.ops {
            v.extend(op.effect().inputs());
        }
        v
    }

    /// The picture on the GPU, its effects drawn; `files` its inputs.
    pub fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<wgpu::Buffer> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let mut rest = files;
        let first = match (&self.path, &self.held) {
            (Some(p), _) => {
                let packed = cx.upload(&Input::Png(p.clone(), Kind::Picture), &files[0]);
                rest = &files[1..];
                let out = cx.scratch_at("kit.plate", 0, n);
                figure::unpack(cx, &packed, &out, w, h);
                out
            }
            (None, Some(key)) => {
                let (kept, at) = cx.held(key, n);
                if at != Some(self.held_frame) {
                    bail!("frame {} is not kept under {key} (it holds {at:?}): the pass did not draw it first",
                          self.held_frame);
                }
                kept
            }
            (None, None) => cx.src.clone(),
        };
        if self.ops.is_empty() {
            return Ok(first);
        }
        // the first op may draw over its source in place: never the frame's own picture, nor a kept one
        let first = if self.path.is_some() { first } else {
            let own = cx.scratch_at("kit.plate", 0, n);
            figure::copy(cx, &first, &own, w, h);
            own
        };
        over(cx, first, &self.ops, rest)
    }
}

/// `ops` drawn on `first` (which they may write), `files` theirs in turn: the picture they leave.
pub fn over(cx: &mut Ctx, first: wgpu::Buffer, ops: &[Op], files: &[Arc<Decoded>]) -> Result<wgpu::Buffer> {
    let (w, h) = (cx.w, cx.h);
    let pics = [first, cx.scratch_at("kit.plate", 1, plane_bytes(w, h))];
    let (mut cur, mut rest) = (0usize, files);
    for op in ops {
        let (mine, more) = rest.split_at(op.effect().inputs().len());
        rest = more;
        let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: &pics[cur], dst: &pics[1 - cur], lut: cx.lut,
                            levels: cx.levels, res: cx.res, stamps: None, staged: cx.staged };
        if op.effect().draw(&mut sub, mine)? == Drawn::Dst {
            cur = 1 - cur;
        }
    }
    Ok(pics[cur].clone())
}

// ---------------------------------------------------------------------------------------------- shared pictures
/// A buffer worked out once and kept for every frame after: `make` fills it when it is not there yet.
pub fn once(cx: &mut Ctx, key: &str, bytes: u64, make: impl FnOnce(&mut Ctx, &wgpu::Buffer) -> Result<()>)
            -> Result<wgpu::Buffer> {
    let (b, done) = cx.held(key, bytes);
    if done.is_none() {
        make(cx, &b)?;
        cx.hold(key, 0);
    }
    Ok(b)
}

/// The back of a sheet of paper's fine grain (pageturn._grain, peel._grain), a plane (.x) within +-`amount`:
/// numpy's normal noise of `seed`, two blurs of it, its largest value the amount.
pub fn grain(cx: &mut Ctx, seed: u64, amount: f32) -> Result<wgpu::Buffer> {
    let (w, h) = (cx.w, cx.h);
    let n = plane_bytes(w, h);
    once(cx, &format!("grain.{seed}"), n, |cx, out| {
        let g: Vec<[f32; 4]> = Rng::new(seed).standard_normals((w * h) as usize).iter().map(|&v| [v as f32, 0.0, 0.0, 0.0])
            .collect();
        let g = cx.table("grain", &g);
        let (t, wide) = (cx.scratch("kit.t", n), cx.scratch("kit.wide", n));
        figure::blur(cx, &g, &g, &t, w, h, 0.8);
        figure::blur(cx, &g, &wide, &t, w, h, 3.0);
        pass(cx, KIT, "weigh", &Params { w, h, a: 0.7, b: 2.0, ..Default::default() }, &[(1, &wide), (2, &g)], (w, h));
        let bytes = cx.read_back(&g, n)?;
        let top = bytes.as_chunks::<16>().0.iter().map(|c| f32::from_le_bytes(c[..4].try_into().unwrap()).abs()).fold(1e-6, f32::max);
        pass(cx, KIT, "weigh", &Params { w, h, a: amount / top, b: 0.0, ..Default::default() }, &[(1, &wide), (2, &g)], (w, h));
        figure::copy(cx, &g, out, w, h);
        Ok(())
    })
}

/// The frame's picture halved by OpenCV's pyrDown while `k` of it is under half its size: the picture, its size and what is
/// left of `k`. `slot` names the scratch it is made in.
pub fn halved(cx: &mut Ctx, pic: &wgpu::Buffer, mut k: f64, slot: usize) -> (wgpu::Buffer, [u32; 2], f64) {
    let (mut src, mut sw, mut sh) = (pic.clone(), cx.w, cx.h);
    let mut level = 0;
    while k < 0.5 && sw.min(sh) > 2 {
        let (dw, dh) = (sw.div_ceil(2), sh.div_ceil(2));
        let dst = cx.scratch_at("kit.pyr", 8 * slot + level, plane_bytes(dw, dh));
        pass(cx, KIT, "pyr_down", &Params { w: dw, h: dh, sw, sh, ..Default::default() }, &[(1, &src), (2, &dst)], (dw, dh));
        (src, sw, sh) = (dst, dw, dh);
        k *= 2.0;
        level += 1;
    }
    (src, [sw, sh], k)
}

/// matte.warp_scaled: the picture scaled by `k` about its middle, which lands on `at` (px), its edge repeated:
/// halved by OpenCV's pyrDown while it is under half the size, then warped. `slot` names the scratch it is made in.
pub fn warp_scaled(cx: &mut Ctx, pic: &wgpu::Buffer, at: [f64; 2], k: f64, slot: usize) -> wgpu::Buffer {
    let (w, h) = (cx.w, cx.h);
    let (src, [sw, sh], k) = halved(cx, pic, k, slot);
    let out = cx.scratch_at("kit.scaled", slot, plane_bytes(w, h));
    let m = [k, 0.0, at[0] - k * (sw as f64 - 1.0) / 2.0, 0.0, k, at[1] - k * (sh as f64 - 1.0) / 2.0];
    warp(cx, &src, (sw, sh), &out, (w, h), &figure::inverse64(&m), figure::BORDER_REPLICATE, [0.0; 3]);
    out
}

/// Two planes mixed half and half into the first.
pub fn average(cx: &mut Ctx, dst: &wgpu::Buffer, other: &wgpu::Buffer, (w, h): (u32, u32)) {
    pass(cx, KIT, "weigh", &Params { w, h, a: 0.5, b: 0.5, ..Default::default() }, &[(1, other), (2, dst)], (w, h));
}

/// `colour` laid on `dst` by the byte mask `mask` (fx/lines.rs) starting at word `first`, `alpha` where it is 255.
pub fn ink(cx: &mut Ctx, dst: &wgpu::Buffer, mask: &wgpu::Buffer, first: u32, colour: [f32; 3], alpha: f32) {
    let (w, h) = (cx.w, cx.h);
    let p = Params { w, h, first, a: alpha / 255.0, colour: v4(colour), ..Default::default() };
    pass(cx, KIT, "ink", &p, &[(2, dst), (3, mask)], (w, h));
}

/// A flat polygon laid on a picture, its rim antialiased as OpenCV's filled polygons are (fx_kit.wgsl).
pub struct Poly {
    pub points: Vec<[f64; 2]>,
    pub colour: [f32; 3],
    pub alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PolyHead {
    bounds: [f32; 4],
    first: u32,
    count: u32,
    alpha: f32,
    pad: f32,
    colour: [f32; 4],
}

/// The box round `points`, `grow` wider.
pub fn bounds(points: &[[f64; 2]], grow: f64) -> [f32; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in points {
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
    }
    [b[0] - grow, b[1] - grow, b[2] + grow, b[3] + grow].map(|v| v as f32)
}

/// `polys` laid on `dst`, in order.
pub fn polys(cx: &mut Ctx, dst: &wgpu::Buffer, polys: &[Poly]) {
    let (w, h) = (cx.w, cx.h);
    for some in polys.chunks(256) {
        let (mut heads, mut points) = (Vec::new(), Vec::<[f32; 2]>::new());
        for p in some {
            heads.push(PolyHead { bounds: bounds(&p.points, 3.0), first: points.len() as u32, count: p.points.len() as u32,
                                  alpha: p.alpha, pad: 0.0, colour: v4(p.colour) });
            points.extend(p.points.iter().map(|q| q.map(|v| v as f32)));
        }
        let (heads_b, points_b) = (cx.table("kit.heads", &heads), cx.table("kit.points", &points));
        let p = Params { w, h, n: heads.len() as u32, ..Default::default() };
        pass(cx, KIT, "polys", &p, &[(2, dst), (4, &heads_b), (9, &points_b)], (w, h));
    }
}

// ---------------------------------------------------------------------------------------------- a sheet's shadow
/// The bands of height (in short sides) a lifted sheet's shadow is cast by (peel).
const SHADOW_STEP: u32 = 4;

/// peel.shadow: how dark the light of a lifted sheet falls under it, from plane `sheet` (its coverage .x, its
/// height .y in px), as a plane (.x) of the picture's size: the small sheet split into `bands` of height, each moved
/// along the light by its mean height and blurred by it, and a halo round what is well lifted.
pub fn sheet_shadow(cx: &mut Ctx, sheet: &wgpu::Buffer, spec: &SheetShadow) -> Result<wgpu::Buffer> {
    let (w, h) = (cx.w, cx.h);
    let s = w.min(h) as f64;
    let st = SHADOW_STEP;
    let (sw, sh) = (w.div_ceil(st), h.div_ceil(st));
    let small_n = plane_bytes(sw, sh);
    let n = plane_bytes(w, h);
    let raised = cx.scratch("kit.raised", n);
    let base = Params { w: sw, h: sh, ..Default::default() };
    pass(cx, KIT, "raise", &Params { w, h, ..Default::default() }, &[(1, sheet), (2, &raised)], (w, h));
    let small = cx.scratch("kit.small", small_n);
    figure::resize_area(cx, &raised, (w, h), &small, (sw, sh));
    let edges: Vec<[f32; 4]> = spec.bands.iter().map(|&b| [(b * s) as f32, 0.0, 0.0, 0.0]).collect();
    let count = edges.len() as u32 - 1;
    let edges = cx.table("kit.edges", &edges);
    let sums = cx.scratch("kit.sums", count as u64 * sh as u64 * 16);
    let p = Params { n: count, sw, ..base };
    let k = cx.kernel(KIT.0, KIT.1, "band_rows");
    let u = cx.uniform(&p);
    cx.pass(&k, &[(0, &u), (1, &small), (2, &sums), (5, &edges)], (count, sh));
    let got = cx.read_back(&sums, count as u64 * sh as u64 * 16)?;
    let got: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&got);
    let keep = cx.scratch("kit.keep", small_n);
    figure::fill(cx, &keep, sw, sh, [1.0; 3]);
    let (band, moved, t) = (cx.scratch("kit.band", small_n), cx.scratch("kit.moved", small_n), cx.scratch("kit.t", n));
    let mut lifted = false;
    for b in 0..count as usize {
        let rows = &got[b * sh as usize..(b + 1) * sh as usize];
        let (sum, sumz) = rows.iter().fold((0.0f64, 0.0f64), |a, r| (a.0 + r[0] as f64, a.1 + r[1] as f64));
        if rows.iter().all(|r| r[2] <= 0.0) {
            continue;
        }
        lifted |= b > 0;
        let zm = sumz / sum;
        let p = Params { a: (spec.bands[b] * s) as f32, b: (spec.bands[b + 1] * s) as f32, ..base };
        pass(cx, KIT, "band", &p, &[(1, &small), (2, &band)], (sw, sh));
        let (ox, oy) = (spec.run[0] * zm / st as f64, spec.run[1] * zm / st as f64);
        let m = figure::inverse(&[1.0, 0.0, ox as f32, 0.0, 1.0, oy as f32]);
        warp(cx, &band, (sw, sh), &moved, (sw, sh), &m, figure::BORDER_CONSTANT, [0.0; 3]);
        figure::blur(cx, &moved, &moved, &t, sw, sh, ((spec.blur[0] * s + spec.blur[1] * zm) / st as f64).max(0.5));
        pass(cx, KIT, "darken", &Params { a: 1.0, ..base }, &[(1, &moved), (2, &keep)], (sw, sh));
    }
    if lifted {
        let p = Params { a: (spec.bands[1] * s) as f32, b: f32::MAX, ..base };
        pass(cx, KIT, "band", &p, &[(1, &small), (2, &band)], (sw, sh));
        figure::blur(cx, &band, &moved, &t, sw, sh, (spec.halo[0] * s / st as f64).max(0.5));
        pass(cx, KIT, "darken", &Params { a: spec.halo[1] as f32, ..base }, &[(1, &moved), (2, &keep)], (sw, sh));
    }
    pass(cx, KIT, "invert", &base, &[(2, &keep)], (sw, sh));
    let out = cx.scratch("kit.shadow", n);
    figure::resize_linear(cx, &keep, (sw, sh), &out, (w, h));
    Ok(out)
}

/// The numbers of `sheet_shadow`: its bands' edges (short sides), the light's run along the page for a px of height,
/// a band's blur (short sides, and a share of its height) and the halo's (short sides) and strength.
pub struct SheetShadow {
    pub bands: &'static [f64],
    pub run: [f64; 2],
    pub blur: [f64; 2],
    pub halo: [f64; 2],
}
