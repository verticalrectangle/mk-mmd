//! sky: real footage behind everything laid after it (sky.SkyFx; sky works out each frame's numbers
//! with the CPU path's own code). A clip layer is its clip's frame as the true read decodes it (fx/clip.rs: the clip's
//! own planes from one long-lived ffmpeg a clip) carried into the frame through its view as table.carried_rgb
//! carries it (the part the frame shows, shrunk by area first where the view is far, softened, warped bilinear or
//! bicubic as OpenCV 5's warpAffine, or nearest to keep a game's pixels hard, past the clip's edges reflected) and graded by table.trued, every step a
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

/// A true-colour grade as table.trued lays it on, its numbers as numpy holds them in float32: the `gain` (None:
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

/// A grade by ramps as table.painted lays it on what table.carried reads (sky.ramps): each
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

/// A clip layer on a frame (sky.layer: table.carry_plan's numbers): frame `index` of `source`, the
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
    /// Laid on a quad of the scene (onquad): the 3 x 3 (row-major) taking a frame pixel's centre (x + 0.5,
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
        v.extend(self.ramps.iter().map(Ramps::input));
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
    let quick = s.quick();
    let q = quick.unwrap_or_default().map(|v| v as f32);
    let p = Params {
        v0: [q[0], q[1], q[2], q[3]], v1: [q[4], q[5], 0.0, 0.0],
        w: cw, h: ch, sw: fw, sh: fh, x0, y0, n: 1 << s.depth, flags: (s.depth > 8) as u32 | (quick.is_some() as u32) << 1, cw: chroma_w,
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
        let p = r.params(w, h);
        run(cx, "ramp", p, &[(1, &warped), (2, out), (4, &luts)], crate::gpu::tiles(w, h));
        cx.mark("sky ramp");
        return Ok(());
    }
    let Some(g) = &spec.grade else {
        figure::copy(cx, &warped, out, w, h);               // a clip in its own colours
        cx.mark("sky copy");
        return Ok(());
    };
    grade(cx, g, &warped, out);
    cx.mark("sky grade");
    Ok(())
}

/// The plane `pic` of the frame's size through the true-colour grade `g` into `out`.
pub fn grade(cx: &mut Ctx, g: &Grade, pic: &wgpu::Buffer, out: &wgpu::Buffer) {
    let (w, h) = (cx.w, cx.h);
    let flags = g.gain.is_some() as u32 | (g.power.is_some() as u32) << 1 | (g.saturation.is_some() as u32) << 2
        | (g.knee.is_some() as u32) << 3;
    let gain = g.gain.unwrap_or([1.0; 3]);
    let p = Params {
        w, h, flags, a: g.power.unwrap_or(1.0), b: g.saturation.unwrap_or(1.0), c: g.knee.unwrap_or(0.0),
        v0: [gain[0], gain[1], gain[2], 0.0], v1: [g.floor[0], g.floor[1], g.floor[2], 0.0], ..Default::default()
    };
    run(cx, "grade", p, &[(1, pic), (2, out)], crate::gpu::tiles(w, h));
}

/// A melt on a frame (sky.melt_light and melt_all; SkyFx._sky_melt): with `light` what is darker than `level`
/// runs into the light beside it, `up` or down, the column under its edge read back `stretch` (1 / STRETCH) as fast;
/// else each pixel is the mean of its column about it. `length` the float32 of the melt's length (frame px, its
/// strength in), times each column's share (`shares`: a file of w float32 written once and kept); inside its `area`
/// (a file of the rect's ramps, h rows then w columns, picturefx.rect_ramps) or over the whole frame.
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
    /// Under a grade by ramps, what a melt of every pixel mixed is no colour of theirs: coloured by them again.
    #[serde(default)]
    pub again: Option<Again>,
}

/// The ramps over the whole range (their steps from black to white) and how far they colour what ran: the melt's strength.
#[derive(Debug, Clone, Deserialize)]
pub struct Again {
    pub ramps: Ramps,
    pub mix: f32,
}

impl Ramps {
    fn input(&self) -> Input {
        Input::Kept { path: self.luts.clone(), count: self.count as usize * 3 * if self.warmth.is_some() { 2 } else { 1 } }
    }

    fn params(&self, w: u32, h: u32) -> Params {
        let [a, b] = self.warmth.unwrap_or([0.0, 0.0]);
        Params { w, h, n: self.count, flags: self.warmth.is_some() as u32, a, b, c: self.step,
                 v0: [self.luma[0], self.luma[1], self.luma[2], 0.0], ..Default::default() }
    }
}

impl Melt {
    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = vec![Input::Kept { path: self.shares.clone(), count: w as usize }];
        v.extend(self.area.iter().map(|p| Input::Kept { path: p.clone(), count: (w + h) as usize }));
        v.extend(self.again.iter().map(|a| a.ramps.input()));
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
        w, h, n: m.up as u32, flags: (m.area.is_some() && m.again.is_none()) as u32, a: m.level, b: m.stretch, c: m.length,
        ..Default::default()
    };
    let columns = (w.div_ceil(64), 1);
    if m.light {
        run(cx, "melt_light", p, &[(1, pic), (2, tmp), (4, &shares), (5, &area)], columns);
    } else {
        let sums = cx.scratch("sky.sums", (h as u64 + 1) * w as u64 * 16);
        run(cx, "melt_sums", p, &[(1, pic), (6, &sums)], columns);
        run(cx, "melt_all", p, &[(1, pic), (2, tmp), (4, &shares), (5, &area), (6, &sums)], crate::gpu::tiles(w, h));
        if let (Some(g), Some((name, file))) = (&m.again, names.last().zip(got.last())) {
            let luts = cx.upload(name, file);
            let mut p = g.ramps.params(w, h);
            p.flags |= (m.area.is_some() as u32) << 1;
            p.v1[0] = g.mix;
            run(cx, "melt_again", p, &[(1, pic), (2, tmp), (4, &luts), (5, &area)], crate::gpu::tiles(w, h));
        }
    }
    figure::copy(cx, tmp, pic, w, h);
    cx.mark("sky melt");
    Ok(())
}

/// A layer of a segment on a frame: a clip's or a sheet of paper (a kept file of the frame's size, float32 RGBA), one of them, melted
/// by its own melts there.
#[derive(Debug, Clone, Deserialize)]
pub struct Piece {
    #[serde(default)]
    pub layer: Option<Layer>,
    #[serde(default)]
    pub paper: Option<String>,
    #[serde(default)]
    pub melts: Vec<Melt>,
}

/// A layer laid over those before it: inside its `area` (a file of its ramps as a melt's), and with `dark` where it is darker than
/// what is round it.
#[derive(Debug, Clone, Deserialize)]
pub struct Over {
    #[serde(flatten)]
    pub piece: Piece,
    #[serde(default)]
    pub area: Option<String>,
    #[serde(default)]
    pub dark: Option<Dark>,
}

/// A flock kept against its sky: wholly where its luma is `range` under the largest of the `reach` px square round it, softened;
/// nothing past the clip's edges (`m` from a frame px to the clip's shrunk to `size`).
#[derive(Debug, Clone, Deserialize)]
pub struct Dark {
    pub reach: u32,
    pub range: f32,
    pub m: [f32; 6],
    pub size: [u32; 2],
}

/// A segment's picture on a frame (SkyFx.sky_segment): its layers, in order.
#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    #[serde(flatten)]
    pub first: Piece,
    #[serde(default)]
    pub over: Vec<Over>,
}

const OVER: &str = "struct P_ { w: u32, h: u32, half: i32, flags: u32, range: f32, sw: f32, sh: f32, pad: f32, u: vec4<f32>, v: vec4<f32> }
    @group(0) @binding(0) var<uniform> P: P_;
    @group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;
    @group(0) @binding(3) var<storage, read> near: array<vec4<f32>>;
    @group(0) @binding(4) var<storage, read> ramps: array<f32>;
    fn light(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
    @compute @workgroup_size(16, 16)
    fn put(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x < P.w && id.y < P.h) { let i = id.y * P.w + id.x; o[i] = a[i]; }
    }
    @compute @workgroup_size(16, 16)
    fn across(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= P.w || id.y >= P.h) { return; }
        var most = 0.0;
        let x = i32(id.x);
        for (var j = max(x - P.half, 0); j <= min(x + P.half, i32(P.w) - 1); j += 1) { most = max(most, light(a[id.y * P.w + u32(j)].xyz)); }
        o[id.y * P.w + id.x] = vec4<f32>(most, 0.0, 0.0, 0.0);
    }
    @compute @workgroup_size(16, 16)
    fn down(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= P.w || id.y >= P.h) { return; }
        var most = 0.0;
        let y = i32(id.y);
        for (var j = max(y - P.half, 0); j <= min(y + P.half, i32(P.h) - 1); j += 1) { most = max(most, a[u32(j) * P.w + id.x].x); }
        o[id.y * P.w + id.x] = vec4<f32>(most, 0.0, 0.0, 0.0);
    }
    @compute @workgroup_size(16, 16)
    fn over(@builtin(global_invocation_id) id: vec3<u32>) {
        if (id.x >= P.w || id.y >= P.h) { return; }
        let i = id.y * P.w + id.x;
        var m = 1.0;
        if ((P.flags & 1u) != 0u) { m = ramps[id.y] * ramps[P.h + id.x]; }
        if ((P.flags & 2u) != 0u) {
            let p = vec3<f32>(f32(id.x), f32(id.y), 1.0);
            let q = vec2<f32>(dot(P.u.xyz, p), dot(P.v.xyz, p));
            let n = clamp(min(q + 1.0, vec2<f32>(P.sw, P.sh) - q), vec2<f32>(0.0), vec2<f32>(1.0));
            m *= clamp((near[i].x - light(a[i].xyz)) / P.range, 0.0, 1.0) * n.x * n.y;
        }
        o[i] = vec4<f32>(o[i].xyz + (a[i].xyz - o[i].xyz) * m, o[i].w);
    }";

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct OverParams {
    w: u32,
    h: u32,
    half: i32,
    flags: u32,
    range: f32,
    size: [f32; 2],
    pad: f32,
    m: [[f32; 4]; 2],
}

impl Piece {
    fn paper(&self, w: u32, h: u32) -> Option<Input> {
        self.paper.as_ref().map(|p| Input::Kept { path: p.clone(), count: (w * h * 4) as usize })
    }

    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = self.layer.as_ref().map(Layer::inputs).unwrap_or_default();
        v.extend(self.paper(w, h));
        v.extend(self.melts.iter().flat_map(|m| m.inputs(w, h)));
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &mut Files, out: &wgpu::Buffer) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        match (&self.layer, self.paper(w, h)) {
            (Some(l), None) => {
                let got = files.take(l.inputs().len())?;
                layer(cx, l, got, out)?;
            }
            (None, Some(paper)) => {
                let sheet = cx.upload(&paper, &files.take(1)?[0]);
                super::kit::pass(cx, ("fx_sky_over", OVER), "put", &OverParams { w, h, ..Default::default() }, &[(1, &sheet), (2, out)], (w, h));
            }
            _ => bail!("sky: a layer is a clip or a sheet of paper"),
        }
        if !self.melts.is_empty() {
            let tmp = cx.scratch("sky.melt", plane_bytes(w, h));
            for m in &self.melts {
                melt(cx, m, files, out, &tmp)?;
            }
        }
        Ok(())
    }
}

impl Over {
    fn ramps(&self, w: u32, h: u32) -> Option<Input> {
        self.area.as_ref().map(|p| Input::Kept { path: p.clone(), count: (w + h) as usize })
    }

    fn draw(&self, cx: &mut Ctx, files: &mut Files, out: &wgpu::Buffer) -> Result<()> {
        let (w, h) = (cx.w, cx.h);
        let n = plane_bytes(w, h);
        let pic = cx.scratch("sky.over", n);
        self.piece.draw(cx, files, &pic)?;
        let ramps = match self.ramps(w, h) {
            Some(i) => cx.upload(&i, &files.take(1)?[0]),
            None => cx.table("area", &[0.0f32]),
        };
        let mut p = OverParams { w, h, flags: u32::from(self.area.is_some()), ..Default::default() };
        let round = cx.scratch("sky.round", n);
        if let Some(d) = &self.dark {
            let [a, b, c, e, f, g] = d.m;
            p = OverParams { half: (d.reach / 2) as i32, flags: p.flags | 2, range: d.range, size: d.size.map(|v| v as f32),
                             m: [[a, b, c, 0.0], [e, f, g, 0.0]], ..p };
            let tmp = cx.scratch("sky.round2", n);
            super::kit::pass(cx, ("fx_sky_over", OVER), "across", &p, &[(1, &pic), (2, &tmp)], (w, h));
            super::kit::pass(cx, ("fx_sky_over", OVER), "down", &p, &[(1, &tmp), (2, &round)], (w, h));
            figure::blur(cx, &round, &round, &tmp, w, h, f64::from(d.reach) / 2.0);
        }
        super::kit::pass(cx, ("fx_sky_over", OVER), "over", &p, &[(1, &pic), (2, out), (3, &round), (4, &ramps)], (w, h));
        cx.mark("sky over");
        Ok(())
    }
}

impl Segment {
    fn inputs(&self, w: u32, h: u32) -> Vec<Input> {
        let mut v = self.first.inputs(w, h);
        for o in &self.over {
            v.extend(o.piece.inputs(w, h));
            v.extend(o.ramps(w, h));
        }
        v
    }
}

/// Segment `seg` into `out` (a plane of the frame's size).
fn segment(cx: &mut Ctx, seg: &Segment, files: &mut Files, out: &wgpu::Buffer) -> Result<()> {
    seg.first.draw(cx, files, out)?;
    seg.over.iter().try_for_each(|o| o.draw(cx, files, out))
}

/// Segment `seg` into `out`, its inputs read here and now (a smear worked out again from its start: the frames before
/// this one's were not asked for).
fn segment_now(cx: &mut Ctx, seg: &Segment, out: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let got = seg.inputs(w, h).iter().map(|i| super::read(i, w, h)).collect::<Result<Vec<_>>>()?;
    segment(cx, seg, &mut Files { all: &got, at: 0 }, out)
}

/// A smear's made-up motion (framefx.mosh_flow, carried by mosh_carry): its blocks' whole-pixel moves (a kept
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

/// The new picture's own motion (sky.flow_moves and carry): Farneback's flow between its pictures shrunk by area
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

/// A smear on its frame (SkyFx._smeared): `old` (the picture on the frame before the smear, melted: of the segment
/// before, or of the sky it is from, itself in a smear or not) held and carried from frame to frame along the new segment's own
/// motion (`own`; its first picture `first`, the new segment on the frame before) or a made-up one (`made`), the new
/// picture breaking through block by block by the break order (a kept file of oh x ow float32); `steps` the window's
/// frames up to this one (mkr-post takes only the last when it holds the frame before, as the CPU path does); the
/// bleed's (BLEED_HELD x bleed x u, BLEED_NEW x bleed x (1 - u)) on this frame, None without one. `segment` is the
/// segment's index (what is held is known by it and the sky's).
#[derive(Debug, Clone, Deserialize)]
pub struct Smear {
    pub segment: u32,
    pub old: Box<Picture>,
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
    let made = sm.made.as_ref().map(|m| (cx.upload(&names[now + 1], &more[1]), cx.upload(&names[now + 2], &more[2]), m));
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
        let got = sm.old.inputs().iter().map(|i| super::read(i, w, h)).collect::<Result<Vec<_>>>()?;
        picture(cx, &sm.old, &got, &held)?;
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

/// What a sky draws on a frame (sky.picture; SkyFx.sky_picture): its segment there, or the smear into it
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
