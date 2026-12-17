//! sky: real footage behind everything laid after it (mkmmd.sky.SkyFx; mkmmd.gpufx.sky works out each frame's numbers
//! with the CPU path's own code). A clip layer is its clip's frame as the true read decodes it (fx/clip.rs: the clip's
//! own planes from one long-lived ffmpeg a clip) carried into the frame through its view as mkmmd.table.carried_rgb
//! carries it (the part the frame shows, shrunk by area first where the view is far, softened, warped bilinear or
//! bicubic as OpenCV 5's warpAffine, or nearest to keep a game's pixels hard, past the clip's edges reflected) and graded by mkmmd.table.trued, every step a
//! kernel of shaders/fx_sky.wgsl or the sticker work's (fx/figure.rs: INTER_AREA, the Gaussian; fx/warp.rs: the
//! bilinear warp). A sky's picture on a frame (`Picture`) is its segment's layer there, melted by the layer's melts,
//! or through a smear's window the held picture carried along the new segment's motion (Farneback's flow on the GPU,
//! fx/farneback.rs, or a made-up one) with the new picture breaking through block by block (`Smear`: kept here from
//! frame to frame, worked out again from its start when the frame before went another way), then the sky's melts.
//!
//! `layer` and `picture` draw into a plane of the frame's size and are what a key that shows a clip through a view and
//! a grade, or a sky, draws its back with (fx/key.rs).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::clip::Source;
use super::figure::{self, plane_bytes};
use super::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: &str = include_str!("../shaders/fx_sky.wgsl");
/// cv2.BORDER_REFLECT_101: past the clip's edges it is reflected.
const REFLECT_101: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    x0: u32,
    y0: u32,
    n: u32,
    flags: u32,
    cw: u32,
    sx: u32,
    sy: u32,
    border: u32,
    u_at: u32,
    v_at: u32,
    zero: u32,
    pad: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    v0: [f32; 4],
    v1: [f32; 4],
}

/// One dispatch of fx_sky.wgsl's `entry` over `groups` with `bind` beside the parameters.
fn run(cx: &mut Ctx, entry: &'static str, p: Params, bind: &[(u32, &wgpu::Buffer)], groups: (u32, u32)) {
    let k = cx.kernel("fx_sky", SRC, entry);
    let u = cx.uniform(&p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, groups);
}

/// A true-colour grade as mkmmd.table.trued lays it on, its numbers as numpy holds them in float32: the `gain` (None:
/// 1 all three), the `power` 1 / gamma (None: gamma 1), the `saturation` (None: 1), the `floor` and 1 / the toe's knee
/// (`knee`; None: no toe, a floor with no plane over 0).
#[derive(Debug, Clone, Deserialize)]
pub struct Grade {
    #[serde(default)]
    pub gain: Option<[f32; 3]>,
    #[serde(default)]
    pub power: Option<f32>,
    #[serde(default)]
    pub saturation: Option<f32>,
    pub floor: [f32; 3],
    #[serde(default)]
    pub knee: Option<f32>,
}

/// A grade by ramps as mkmmd.table.painted lays it on what mkmmd.table.carried reads (mkmmd.gpufx.sky.ramps): each
/// pixel's luma (the carried colours times the weights `luma`, which carry 255), its step rint(luma * `step`) of the
/// lookup tables in `luts` (a kept file of `count` RGB steps a table: a gradient map's, or the cool ramp's then the warm
/// one's) clipped to them; by warmth (`warmth`: float32 of warmth / 255 and 0.5 + lean) the two mixed by each pixel's
/// warmth (red less blue, times 255) times the first plus the second, clipped to 0..1.
#[derive(Debug, Clone, Deserialize)]
pub struct Ramps {
    pub luts: String,
    pub count: u32,
    pub luma: [f32; 3],
    pub step: f32,
    #[serde(default)]
    pub warmth: Option<[f32; 2]>,
}

/// A clip layer on a frame (mkmmd.gpufx.sky.layer: mkmmd.table.carry_plan's numbers): frame `index` of `source`, the
/// part of it read (`crop`: x0, y0, x1, y1), shrunk by area to `shrink` first, blurred by a Gaussian of `blur` (0:
/// none), warped into the frame by `m` (each frame pixel's place in that picture: the inverse of the view's map as
/// cv2.warpAffine works it out, float32), bicubic or bilinear (`cubic`), through the true-colour `grade` or the grade
/// by `ramps` (one of them).
#[derive(Debug, Clone, Deserialize)]
pub struct Layer {
    pub source: Source,
    pub index: u32,
    pub crop: [u32; 4],
    #[serde(default)]
    pub shrink: Option<[u32; 2]>,
    #[serde(default)]
    pub blur: f64,
    #[serde(default)]
    pub m: [f32; 6],
    /// Laid on a quad of the scene (mkmmd.core.onquad): the 3 x 3 (row-major) taking a frame pixel's centre (x + 0.5,
    /// y + 0.5, 1) to the crop's (u, v, 1) up to a scale that is positive where the quad's plane is in front of the
    /// camera; in place of `m`, the crop whole, no `shrink` or `blur`. Off the quad the crop's edge is held; behind the
    /// camera, black.
    #[serde(default)]
    pub quad: Option<[f32; 9]>,
    pub cubic: bool,
    /// Each pixel the clip's pixel its map lands nearest (a game's pixels kept hard), not bicubic or bilinear.
    #[serde(default)]
    pub nearest: bool,
    #[serde(default)]
    pub grade: Option<Grade>,
    #[serde(default)]
    pub ramps: Option<Ramps>,
}

impl Layer {
    /// The clip's frame, its planes decoded by mkr-post's reader, and a grade by ramps' lookup tables.
    pub fn inputs(&self) -> Vec<Input> {
        let mut v = vec![Input::Clip { source: self.source.clone(), index: self.index }];
        v.extend(self.ramps.iter().map(|r| Input::Kept { path: r.luts.clone(), count: r.count as usize * 3
            * if r.warmth.is_some() { 2 } else { 1 } }));
        v
    }
}

/// cv2.warpAffine(src, M, size, INTER_CUBIC, border) of a sw x sh plane into `dst` (dw x dh), `m` the inverse map
/// (float32) as OpenCV 5's genericWarp takes it: its row terms y * m01 + m02, y * m11 + m12 and column terms m00 * x,
/// m10 * x worked out here in float32, each product rounded before the sum (shaders/fx_sky.wgsl `cubic`).
#[allow(clippy::too_many_arguments)]
pub fn cubic(cx: &mut Ctx, src: &wgpu::Buffer, size: (u32, u32), dst: &wgpu::Buffer, out: (u32, u32), m: &[f32; 6],
             border: u32, cval: [f32; 3]) {
    remap(cx, "cubic", src, size, dst, out, m, border, cval);
}

/// cv2.warpAffine(src, M, size, INTER_NEAREST, border), as `cubic` (shaders/fx_sky.wgsl `nearest`: the map's place
/// rounded half to even, as OpenCV 5 rounds it).
#[allow(clippy::too_many_arguments)]
pub fn nearest(cx: &mut Ctx, src: &wgpu::Buffer, size: (u32, u32), dst: &wgpu::Buffer, out: (u32, u32), m: &[f32; 6],
               border: u32, cval: [f32; 3]) {
    remap(cx, "nearest", src, size, dst, out, m, border, cval);
}

#[allow(clippy::too_many_arguments)]
fn remap(cx: &mut Ctx, entry: &'static str, src: &wgpu::Buffer, (sw, sh): (u32, u32), dst: &wgpu::Buffer,
         (dw, dh): (u32, u32), m: &[f32; 6], border: u32, cval: [f32; 3]) {
    let rows: Vec<f32> = (0..dh).flat_map(|y| {
        let y = y as f32;
        [y * m[1] + m[2], y * m[4] + m[5]]
    }).collect();
    let cols: Vec<f32> = (0..dw).flat_map(|x| {
        let x = x as f32;
        [m[0] * x, m[3] * x]
    }).collect();
    let (rows, cols) = (cx.table("rows", &rows), cx.table("cols", &cols));
    let p = Params {
        w: dw, h: dh, sw, sh, border, a: sw.max(16) as f32, b: sh.max(16) as f32, v0: [cval[0], cval[1], cval[2], 0.0],
        ..Default::default()
    };
    run(cx, entry, p, &[(1, src), (2, dst), (4, &rows), (5, &cols)], crate::gpu::tiles(dw, dh));
}

/// Frame `index` of `s` (its planes `decoded`, read as `input`: Input::Clip) as the true read decodes it (the
/// fx_sky.wgsl `yuv` kernel through the source's matrix and range), the part `crop` (x0, y0, x1, y1 px) alone, into the
/// scratch plane `label` of the crop's size.
pub fn decode(cx: &mut Ctx, s: &Source, input: &Input, decoded: &Arc<Decoded>, crop: [u32; 4], label: &'static str)
              -> Result<wgpu::Buffer> {
    let [fw, fh] = s.size;
    let [x0, y0, x1, y1] = crop;
    if x1 <= x0 || y1 <= y0 || x1 > fw || y1 > fh {
        bail!("clip: crop {crop:?} is no part of {}'s {fw}x{fh} frame", s.path);
    }
    if s.depth < 8 || s.depth > 16 || s.sub[0] == 0 || s.sub[1] == 0 {
        bail!("clip: {}: {} bits, subsampling {:?}: no true read of it", s.path, s.depth, s.sub);
    }
    let Decoded::Planes(bytes) = &**decoded else {
        bail!("clip: {}: its frame was not read", s.path);
    };
    if bytes.len() != s.frame_bytes() {
        bail!("clip: {}: a frame of {} bytes, not the {} of its planes", s.path, bytes.len(), s.frame_bytes());
    }
    let planes = cx.upload(input, decoded);
    let luts = cx.table("luts", &s.luts());
    let (cw, ch) = (x1 - x0, y1 - y0);
    let out = cx.scratch(label, plane_bytes(cw, ch));
    let (chroma_w, chroma_h) = s.chroma();
    let p = Params {
        w: cw, h: ch, sw: fw, sh: fh, x0, y0, n: 1 << s.depth, flags: (s.depth > 8) as u32, cw: chroma_w,
        sx: s.sub[0], sy: s.sub[1], u_at: fw * fh, v_at: fw * fh + chroma_w * chroma_h, a: (1.0f64 / 255.0) as f32,
        ..Default::default()
    };
    run(cx, "yuv", p, &[(2, &out), (3, &planes), (4, &luts)], crate::gpu::tiles(cw, ch));
    Ok(out)
}

/// Clip layer `spec` on this frame into `out` (a plane of the frame's size), `inputs` what Layer::inputs names.
pub fn layer(cx: &mut Ctx, spec: &Layer, inputs: &[Arc<Decoded>], out: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let s = &spec.source;
    let Some(first) = inputs.first() else {
        bail!("sky: {}: frame {} was not read", spec.source.path, spec.index);
    };
    cx.mark("sky start");
    let crop = decode(cx, &spec.source, &spec.inputs()[0], first, spec.crop, "sky.crop")?;
    let [x0, y0, x1, y1] = spec.crop;
    let (cw, ch) = (x1 - x0, y1 - y0);
    cx.mark("sky yuv");
    let (mut pic, mut size) = (crop, (cw, ch));
    if let Some([sw, sh]) = spec.shrink {
        let small = cx.scratch("sky.small", plane_bytes(sw, sh));
        figure::resize_area(cx, &pic, size, &small, (sw, sh));
        (pic, size) = (small, (sw, sh));
    }
    if spec.blur > 0.0 {
        let tmp = cx.scratch("sky.tmp", plane_bytes(size.0, size.1));
        figure::blur(cx, &pic, &pic, &tmp, size.0, size.1, spec.blur);
    }
    let warped = cx.scratch("sky.warped", plane_bytes(w, h));
    if let Some(q) = &spec.quad {
        let p = Params { w, h, sw: size.0, sh: size.1, flags: spec.nearest as u32, ..Default::default() };
        let hm = cx.table("sky.quad", &q[..]);
        run(cx, "quad_map", p, &[(1, &pic), (2, &warped), (4, &hm)], crate::gpu::tiles(w, h));
    } else if spec.nearest {
        nearest(cx, &pic, size, &warped, (w, h), &spec.m, REFLECT_101, [0.0; 3]);
    } else if spec.cubic {
        cubic(cx, &pic, size, &warped, (w, h), &spec.m, REFLECT_101, [0.0; 3]);
    } else {
        warp::warp(cx, &pic, size, &warped, (w, h), &spec.m, REFLECT_101, [0.0; 3]);
    }
    cx.mark("sky warp");
    if let Some(r) = &spec.ramps {
        let names = spec.inputs();
        let Some(tables) = inputs.get(1) else {
            bail!("sky: {}: the ramps' lookup tables were not read", s.path);
        };
        let luts = cx.upload(&names[1], tables);
        let [wa, wb] = r.warmth.unwrap_or([0.0, 0.0]);
        let p = Params {
            w, h, n: r.count, flags: r.warmth.is_some() as u32, a: wa, b: wb, c: r.step,
            v0: [r.luma[0], r.luma[1], r.luma[2], 0.0], ..Default::default()
        };
        run(cx, "ramp", p, &[(1, &warped), (2, out), (4, &luts)], crate::gpu::tiles(w, h));
        cx.mark("sky ramp");
        return Ok(());
    }
    let Some(g) = &spec.grade else {
        if spec.quad.is_none() {
            bail!("sky: {}: a layer with neither a true-colour grade nor ramps", s.path);
        }
        figure::copy(cx, &warped, out, w, h);               // a quad's clip in its own colours, as the true read decodes it
        cx.mark("sky copy");
        return Ok(());
    };
    let flags = g.gain.is_some() as u32 | (g.power.is_some() as u32) << 1 | (g.saturation.is_some() as u32) << 2
        | (g.knee.is_some() as u32) << 3;
    let gain = g.gain.unwrap_or([1.0; 3]);
    let p = Params {
        w, h, flags, a: g.power.unwrap_or(1.0), b: g.saturation.unwrap_or(1.0), c: g.knee.unwrap_or(0.0),
        v0: [gain[0], gain[1], gain[2], 0.0], v1: [g.floor[0], g.floor[1], g.floor[2], 0.0], ..Default::default()
    };
    run(cx, "grade", p, &[(1, &warped), (2, out)], crate::gpu::tiles(w, h));
    cx.mark("sky grade");
    Ok(())
}

/// A melt on a frame (mkmmd.sky.melt_light and melt_all; SkyFx._sky_melt): with `light` what is darker than `level`
/// runs into the light beside it, `up` or down, the column under its edge read back `stretch` (1 / STRETCH) as fast;
/// else each pixel is the mean of its column about it. `length` the float32 of the melt's length (frame px, its
/// strength in), times each column's share (`shares`: a file of w float32 written once and kept); inside its `area`
/// (a file of the rect's ramps, h rows then w columns, mkmmd.picturefx.rect_ramps) or over the whole frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Melt {
    pub light: bool,
    #[serde(default)]
    pub up: bool,
    #[serde(default)]
    pub level: f32,
    #[serde(default)]
    pub stretch: f32,
    pub length: f32,
    pub shares: String,
    #[serde(default)]
    pub area: Option<String>,
}

impl Melt {
    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = vec![Input::Kept { path: self.shares.clone(), count: w as usize }];
        v.extend(self.area.iter().map(|p| Input::Kept { path: p.clone(), count: (w + h) as usize }));
        v
    }
}

/// The inputs an op reads, taken in the order its parts named them.
struct Files<'a> {
    all: &'a [Arc<Decoded>],
    at: usize,
}

impl<'a> Files<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [Arc<Decoded>]> {
        let Some(got) = self.all.get(self.at..self.at + n) else {
            bail!("sky: {} inputs read, {} wanted", self.all.len(), self.at + n);
        };
        self.at += n;
        Ok(got)
    }
}

/// Melt `m` over the plane `pic` (w x h), in place (through the plane `tmp`).
fn melt(cx: &mut Ctx, m: &Melt, files: &mut Files, pic: &wgpu::Buffer, tmp: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let names = m.inputs(w, h);
    let got = files.take(names.len())?;
    let shares = cx.upload(&names[0], &got[0]);
    let area = match &m.area {
        Some(_) => cx.upload(&names[1], &got[1]),
        None => cx.table("area", &[0.0f32]),
    };
    let p = Params {
        w, h, n: m.up as u32, flags: m.area.is_some() as u32, a: m.level, b: m.stretch, c: m.length,
        ..Default::default()
    };
    let columns = (w.div_ceil(64), 1);
    if m.light {
        run(cx, "melt_light", p, &[(1, pic), (2, tmp), (4, &shares), (5, &area)], columns);
    } else {
        let sums = cx.scratch("sky.sums", (h as u64 + 1) * w as u64 * 16);
        run(cx, "melt_sums", p, &[(1, pic), (6, &sums)], columns);
        run(cx, "melt_all", p, &[(1, pic), (2, tmp), (4, &shares), (5, &area), (6, &sums)], crate::gpu::tiles(w, h));
    }
    figure::copy(cx, tmp, pic, w, h);
    cx.mark("sky melt");
    Ok(())
}

/// A segment's picture on a frame (SkyFx.sky_segment): its clip layer, melted by the layer's own melts there.
#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub layer: Layer,
    #[serde(default)]
    pub melts: Vec<Melt>,
}

impl Segment {
    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = self.layer.inputs();
        v.extend(self.melts.iter().flat_map(|m| m.inputs(w, h)));
        v
    }
}

/// Segment `seg` into `out` (a plane of the frame's size).
fn segment(cx: &mut Ctx, seg: &Segment, files: &mut Files, out: &wgpu::Buffer) -> Result<()> {
    let got = files.take(seg.layer.inputs().len())?;
    layer(cx, &seg.layer, got, out)?;
    if !seg.melts.is_empty() {
        let tmp = cx.scratch("sky.melt", plane_bytes(cx.w, cx.h));
        for m in &seg.melts {
            melt(cx, m, files, out, &tmp)?;
        }
    }
    Ok(())
}

/// Segment `seg` into `out`, its inputs read here and now (a smear worked out again from its start: the frames before
/// this one's were not asked for).
fn segment_now(cx: &mut Ctx, seg: &Segment, out: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let got = seg.inputs(w, h).iter().map(|i| super::read(i, w, h)).collect::<Result<Vec<_>>>()?;
    segment(cx, seg, &mut Files { all: &got, at: 0 }, out)
}

/// A smear's made-up motion (mkmmd.framefx.mosh_flow, carried by mosh_carry): its blocks' whole-pixel moves (a kept
/// file of gh x gw x 2 float32), the block of each of the frame's columns then rows (a kept file of w + h float32),
/// `steps` carries a frame.
#[derive(Debug, Clone, Deserialize)]
pub struct Made {
    pub moves: String,
    pub gw: u32,
    pub gh: u32,
    pub blocks: String,
    pub steps: u32,
}

/// The new picture's own motion (mkmmd.sky.flow_moves and carry): Farneback's flow between its pictures shrunk by area
/// to `small` (w, h; fx/farneback.rs), averaged by area over gw x gh blocks, times `gain`, times `scale` (frame px a
/// small px), rounded to whole pixels.
#[derive(Debug, Clone, Deserialize)]
pub struct Own {
    pub small: [u32; 2],
    pub gw: u32,
    pub gh: u32,
    pub gain: f32,
    pub scale: f32,
}

/// A frame of a smear's window: the new segment there and how much of it has broken through (`u`, float32).
#[derive(Debug, Clone, Deserialize)]
pub struct Step {
    pub frame: i64,
    pub segment: Segment,
    pub u: f32,
}

/// A smear on its frame (SkyFx._smeared): `old` (the segment before, or the sky it is from, on the frame before the
/// smear, the sky's melts there in `old_melts`) held and carried from frame to frame along the new segment's own
/// motion (`own`; its first picture `first`, the new segment on the frame before) or a made-up one (`made`), the new
/// picture breaking through block by block by the break order (a kept file of oh x ow float32); `steps` the window's
/// frames up to this one (mkr-post takes only the last when it holds the frame before, as the CPU path does); the
/// bleed's (BLEED_HELD x bleed x u, BLEED_NEW x bleed x (1 - u)) on this frame, None without one. `segment` is the
/// segment's index (what is held is known by it and the sky's).
#[derive(Debug, Clone, Deserialize)]
pub struct Smear {
    pub segment: u32,
    pub old: Segment,
    #[serde(default)]
    pub old_melts: Vec<Melt>,
    #[serde(default)]
    pub first: Option<Segment>,
    pub steps: Vec<Step>,
    pub order: String,
    pub ow: u32,
    pub oh: u32,
    #[serde(default)]
    pub made: Option<Made>,
    #[serde(default)]
    pub own: Option<Own>,
    #[serde(default)]
    pub bleed: Option<[f32; 2]>,
}

impl Smear {
    /// This frame's: its step's segment, the break order, the made-up flow's moves and blocks (the steps before are
    /// read when they are needed).
    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = self.steps.last().map(|s| s.segment.inputs(w, h)).unwrap_or_default();
        v.push(Input::Kept { path: self.order.clone(), count: (self.ow * self.oh) as usize });
        if let Some(m) = &self.made {
            v.push(Input::Kept { path: m.moves.clone(), count: (m.gw * m.gh * 2) as usize });
            v.push(Input::Kept { path: m.blocks.clone(), count: (w + h) as usize });
        }
        v
    }
}

/// Smear `sm` of sky `id` on `frame` into `out`.
fn smeared(cx: &mut Ctx, id: u32, frame: i64, sm: &Smear, files: &mut Files, out: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let bytes = plane_bytes(w, h);
    let Some(last) = sm.steps.last() else { bail!("sky {id}: a smear on frame {frame} with no step") };
    if last.frame != frame {
        bail!("sky {id}: a smear's last step is frame {}, not {frame}", last.frame);
    }
    let names = sm.inputs(w, h);
    let now = names.len() - 1 - 2 * sm.made.is_some() as usize;
    let mine = files.take(now)?;
    let more = files.take(names.len() - now)?;
    let order = cx.upload(&names[now], &more[0]);
    let made = match &sm.made {
        Some(m) => Some((cx.upload(&names[now + 1], &more[1]), cx.upload(&names[now + 2], &more[2]), m)),
        None => None,
    };
    let tag = format!("sky{id}.{}:{}", sm.segment, sm.order);   // the order's file: this smear's, of this output
    let (kept, kept_at) = cx.held(&format!("{tag}.out"), bytes);
    if kept_at == Some(frame) {                         // the same frame again: the same picture
        figure::copy(cx, &kept, out, w, h);
        return Ok(());
    }
    let (held, at) = cx.held(&format!("{tag}.held"), bytes);
    let prev = sm.own.as_ref().map(|o| cx.held(&format!("{tag}.prev"), plane_bytes(o.small[0], o.small[1])));
    let on = at == Some(frame - 1) && prev.as_ref().is_none_or(|(_, a)| *a == Some(frame - 1));
    let fresh = cx.scratch("sky.new", bytes);
    let carried = cx.scratch("sky.carried", bytes);
    let todo = if on {
        &sm.steps[sm.steps.len() - 1..]
    } else {                                            // from the start: the old picture held, the motion's first
        segment_now(cx, &sm.old, &held)?;
        if !sm.old_melts.is_empty() {
            let got = sm.old_melts.iter().flat_map(|m| m.inputs(w, h)).map(|i| super::read(&i, w, h))
                .collect::<Result<Vec<_>>>()?;
            let mut f = Files { all: &got, at: 0 };
            let tmp = cx.scratch("sky.melt", bytes);
            for m in &sm.old_melts {
                melt(cx, m, &mut f, &held, &tmp)?;
            }
        }
        if let (Some(o), Some((p, _))) = (&sm.own, &prev) {
            let Some(first) = &sm.first else { bail!("sky {id}: a smear along its own motion with no first picture") };
            segment_now(cx, first, &fresh)?;
            figure::resize_area(cx, &fresh, (w, h), p, (o.small[0], o.small[1]));
        }
        &sm.steps[..]
    };
    for (j, step) in todo.iter().enumerate() {
        if j + 1 == todo.len() {
            segment(cx, &step.segment, &mut Files { all: mine, at: 0 }, &fresh)?;
        } else {
            segment_now(cx, &step.segment, &fresh)?;
        }
        match (&made, &sm.own, &prev) {
            (Some((moves, blocks, m)), _, _) => {
                figure::copy(cx, &held, &carried, w, h);
                let tmp = cx.scratch("sky.carry", bytes);
                let p = Params { w, h, cw: m.gw, ..Default::default() };
                for _ in 0..m.steps {
                    run(cx, "carry_made", p, &[(1, &carried), (2, &tmp), (4, moves), (5, blocks)], crate::gpu::tiles(w, h));
                    figure::copy(cx, &tmp, &carried, w, h);
                }
            }
            (None, Some(o), Some((prev, _))) => {
                let [sw, sh] = o.small;
                let cur = cx.scratch("sky.cur", plane_bytes(sw, sh));
                figure::resize_area(cx, &fresh, (w, h), &cur, (sw, sh));
                let flow = cx.scratch("sky.flow", plane_bytes(sw, sh));
                super::farneback::flow(cx, prev, &cur, (sw, sh), &flow);
                let blocks = cx.scratch("sky.blocks", plane_bytes(o.gw, o.gh));
                figure::resize_area(cx, &flow, (sw, sh), &blocks, (o.gw, o.gh));
                let p = Params { w, h, cw: o.gw, n: o.gh, a: o.gain, b: o.scale, ..Default::default() };
                run(cx, "carry_own", p, &[(1, &held), (2, &carried), (6, &blocks)], crate::gpu::tiles(w, h));
                figure::copy(cx, &cur, prev, sw, sh);
            }
            _ => bail!("sky {id}: a smear with no motion"),
        }
        let p = Params { w, h, cw: sm.ow, n: sm.oh, a: step.u, ..Default::default() };
        run(cx, "smear_step", p, &[(1, &fresh), (2, &held), (4, &order), (6, &carried)], crate::gpu::tiles(w, h));
        cx.mark("sky smear step");
    }
    match sm.bleed {
        Some([a, b]) => {
            let p = Params { w, h, cw: sm.ow, n: sm.oh, a: last.u, b: a, c: b, ..Default::default() };
            run(cx, "bled", p, &[(1, &fresh), (2, out), (4, &order), (6, &carried), (7, &held)],
                crate::gpu::tiles(w, h));
        }
        None => figure::copy(cx, &held, out, w, h),
    }
    figure::copy(cx, out, &kept, w, h);
    for k in ["held", "out", "prev"] {
        cx.hold(&format!("{tag}.{k}"), frame);
    }
    Ok(())
}

/// What a sky draws on a frame (mkmmd.gpufx.sky.picture; SkyFx.sky_picture): its segment there, or the smear into it
/// through the smear's window, then the sky's own melts (`melts`).
#[derive(Debug, Clone, Deserialize)]
pub struct Picture {
    /// The sky's entry.
    pub id: u32,
    pub frame: i64,
    #[serde(default)]
    pub segment: Option<Segment>,
    #[serde(default)]
    pub smear: Option<Smear>,
    #[serde(default)]
    pub melts: Vec<Melt>,
    /// The output's size (w, h) the inputs' counts are worked out for.
    pub size: [u32; 2],
}

impl Picture {
    pub fn inputs(&self) -> Vec<Input> {
        let [w, h] = self.size;
        let mut v = match (&self.smear, &self.segment) {
            (Some(sm), _) => sm.inputs(w, h),
            (None, Some(seg)) => seg.inputs(w, h),
            (None, None) => Vec::new(),
        };
        v.extend(self.melts.iter().flat_map(|m| m.inputs(w, h)));
        v
    }
}

/// Sky picture `spec` into `out` (a plane of the frame's size), `inputs` what Picture::inputs names.
pub fn picture(cx: &mut Ctx, spec: &Picture, inputs: &[Arc<Decoded>], out: &wgpu::Buffer) -> Result<()> {
    if spec.size != [cx.w, cx.h] {
        bail!("sky {}: a picture of {:?} for a {}x{} frame", spec.id, spec.size, cx.w, cx.h);
    }
    let mut files = Files { all: inputs, at: 0 };
    match (&spec.smear, &spec.segment) {
        (Some(sm), _) => smeared(cx, spec.id, spec.frame, sm, &mut files, out)?,
        (None, Some(seg)) => segment(cx, seg, &mut files, out)?,
        (None, None) => bail!("sky {}: a picture with neither a segment nor a smear", spec.id),
    }
    if !spec.melts.is_empty() {
        let tmp = cx.scratch("sky.melt", plane_bytes(cx.w, cx.h));
        for m in &spec.melts {
            melt(cx, m, &mut files, out, &tmp)?;
        }
    }
    Ok(())
}

/// The sky entry itself (SkyFx._sky): its picture, mixed over the frame by the strength (`s`, 1 - s as numpy's float32
/// takes them; 1: the picture alone).
#[derive(Debug, Clone, Deserialize)]
pub struct Sky {
    pub picture: Picture,
    pub s: f64,
}

impl Effect for Sky {
    fn inputs(&self) -> Vec<Input> {
        self.picture.inputs()
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        picture(cx, &self.picture, inputs, &dst)?;
        if self.s < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.s);
        }
        Ok(Drawn::Dst)
    }
}
