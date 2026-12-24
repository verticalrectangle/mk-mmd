//! key: a colour of the picture keyed out and pushed too far (colorkey; FrameFx._key), what lies behind laid in
//! plane by plane (shaders/fx_key.wgsl). key works out the tolerances (the frame's, and each trail frame's at
//! its own), the float32 constants and what shows through; here each pixel's distance from the key colour becomes a
//! matte for each plane, the `burn` trail's frames (the cut's frames before, read from their PNGs) keyed at their own
//! tolerance and kept as bytes, weighed by their age and the strongest taken, then the back laid in, the spill's stain,
//! the mask and the mix.
//!
//! A grown key (KeyFx._key_grown) is read in blocks (`Grown::cell` px): each cell's tolerance worked out from its front
//! and its noise (the noise's lattice resized as cv2.resize resizes a float picture through IPP: `noise_tab`), the
//! distance as a keyer reads 4:2:0 video, the mattes at the cells' tolerances (the trail's frames at theirs), and the
//! ember burning round the hole on the cells (their block means, the chamfer distance to the hole, the hole's share
//! round each, the glow blurred and spread back over the pixels). Blocks round a figure a `ground` mask keeps are read
//! pixel by pixel there (`Round`: KeyFx.key_round, own_distance), each pixel's nearest body pixel found by an exact
//! Euclidean nearest-seed transform (not OpenCV's labelled chamfer distance).

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::footage::Clip;
use super::pixelsort::Mask;
use super::plan::{Plan, values};
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::gpu::tiles;
use crate::pngio::Kind;

const SRC: &str = include_str!("../shaders/fx_key.wgsl");

/// What shows through the key.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "source", rename_all = "lowercase")]
#[allow(clippy::large_enum_variant)] // one a layer: nothing holds many
pub enum Back {
    /// The picture as it reaches the op (a `delay` before the cut has a frame).
    Picture,
    Colour { color: [f32; 3] },
    /// The cut's frame `delay` before, a PNG.
    Png { path: String },
    /// A clip's frame decoded and fitted to cover (`Key::clip`).
    Clip,
    /// The picture of the sky the key names (fx/sky.rs, as the sky draws it).
    Sky { picture: super::sky::Picture },
    /// A clip's frame seen through the key's view and graded in true colour (fx/sky.rs, as a sky's clip layer).
    Layer { layer: super::sky::Layer },
    /// A clip's frame filling the frame (its part `nearest`: each pixel the clip's nearest), read in true colour and graded.
    Graded { part: super::vsticker::Part, nearest: bool, #[serde(default)] grade: Option<super::sky::Grade> },
    /// The picture with the mask's figure taken out and filled from round it; the key works where it was seen.
    Mend(super::mend::Mend),
}

/// A cut frame of the `burn` trail: keyed at its own tolerance `tol` (the spread's centre there `centre`; a grown key's
/// tolerance on that frame `grid`), the matte's bytes weighed by `factor` (fade ** j / 255).
#[derive(Debug, Clone, Deserialize)]
pub struct Trail {
    pub path: String,
    pub tol: f32,
    pub centre: [f32; 2],
    pub factor: f32,
    #[serde(default)]
    pub grid: Option<Grid>,
    /// Its own key colour where that changes from frame to frame, as `Key::color` and `Key::refs`.
    #[serde(default)]
    pub color: Option<[f32; 3]>,
    #[serde(default)]
    pub refs: Option<[f32; 5]>,
    /// Its figure's layer, where blocks round a figure the mask keeps are read pixel by pixel.
    #[serde(default)]
    pub figure: Option<String>,
}

impl Trail {
    /// The parameters of its mattes, from the frame's.
    fn params(&self, p: &Params) -> Params {
        let mut q = Params { tol: self.tol, cx: self.centre[0], cy: self.centre[1], factor: self.factor, ..*p };
        if let (Some(c), Some([y, kb, kr, icb, icr])) = (self.color, self.refs) {
            (q.color, q.refs, q.icr) = (v4(c), [y, kb, kr, icb], icr);
        }
        q
    }
}

/// The spill's stain: its colour and `amount`, fading out at `edge` (soft + reach) past the tolerance over 1 / `inv`.
#[derive(Debug, Clone, Deserialize)]
pub struct Spill {
    pub color: [f32; 3],
    pub amount: f32,
    pub edge: f32,
    pub inv: f32,
}

/// A grown key's front on a frame (colorkey.front_past's float32 constants): a ring `reach` frame heights round
/// `centre` (px), a line `reach` in from an `edge` (0 top, 1 bottom, 2 left, 3 right; `base` H - 0.5 or W - 0.5), a
/// wedge toward `u` (its way), `cs` its half angle's cosine and sine, its tip `tip` px out, or the outline of the
/// figure whose layer `figure` is, `reach` frame heights out round her (each pixel's distance from her by
/// contours::field); `inv` 1 / the frame's height.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Front {
    Ring { centre: [f32; 2], inv: f32, reach: f32 },
    Edge { edge: u32, base: f32, inv: f32, reach: f32 },
    Wedge { centre: [f32; 2], inv: f32, tip: f32, u: [f32; 2], cs: [f32; 2] },
    Outline { figure: String, inv: f32, reach: f32 },
}

impl Grid {
    /// The figure layer of an outline front.
    fn outline(&self) -> Option<Input> {
        match &self.front {
            Some(Front::Outline { figure, .. }) => Some(Input::Png(figure.clone(), Kind::Luma)),
            _ => None,
        }
    }
}

/// A grown key's noise on a frame: its lattice (`size` [nx, ny] float32, a file kept for the frames it is redrawn on),
/// the size cv2.resize makes of it (`big`, [w, h]) and its `amount`.
#[derive(Debug, Clone, Deserialize)]
pub struct Noise {
    pub lattice: String,
    pub size: [u32; 2],
    pub big: [u32; 2],
    pub amount: f32,
}

/// A grown key's tolerance on a frame: float32 of its tolerance, its front and its noise.
#[derive(Debug, Clone, Deserialize)]
pub struct Grid {
    pub tol: f32,
    #[serde(default)]
    pub front: Option<Front>,
    #[serde(default)]
    pub noise: Option<Noise>,
}

/// A grown key's ember (colorkey.ember_of): its `reach` in cells (and `inv` 1 / it), 1 / its colour reach
/// (`short`), 1 / its width (`width`), the `box` (cells) its share is blurred over, the Gaussian of its light (`sigma`,
/// cells; None: none), its colours, its `glow`, float32 of EMBER_SPECK and 1 / (EMBER_WHOLE - EMBER_SPECK), and its
/// leading edge (the front's, a wedge's tip: None without a front).
#[derive(Debug, Clone, Deserialize)]
pub struct Ember {
    pub reach: f64,
    pub inv: f32,
    pub short: f32,
    pub width: f32,
    #[serde(rename = "box")]
    pub boxed: u32,
    #[serde(default)]
    pub sigma: Option<f64>,
    pub colors: Vec<[f32; 3]>,
    pub glow: f32,
    pub speck: f32,
    pub whole: f32,
    #[serde(default)]
    pub lead: Option<Front>,
}

/// Blocks round a figure a `ground` mask keeps (KeyFx.key_round, colorkey.own_distance): the body's erosion
/// (`body` px either side), the `guard` (px) a nearest body pixel counts within, the shadow sweep's shifts (px, each a
/// way from where the figure is drawn to where its shadow may fall), the drawn region's and the paper's dilations (px
/// either side), float32 of 1 - the shadow's alpha (`lo`) and of 1 / (c . c), and the coverages past which the figure
/// is drawn (`cut`) and from which it is its body (`half`).
#[derive(Debug, Clone, Deserialize)]
pub struct Round {
    pub body: u32,
    pub guard: f32,
    pub sweep: Vec<[i32; 2]>,
    pub drawn: u32,
    pub paper: u32,
    pub lo: f32,
    pub cc: f32,
    pub cut: f32,
    pub half: f32,
}

/// What a grown key reads in blocks: the block (`cell` px), its tolerance on the frame (`grid`), its `spread`, its
/// ember, float32 of 1 / 3, BT.709's luma weights and 1 / the green one, and the blocks round a figure its ground
/// mask keeps (`round`).
#[derive(Debug, Clone, Deserialize)]
pub struct Grown {
    pub cell: u32,
    pub grid: Grid,
    pub spread: f32,
    #[serde(default)]
    pub ember: Option<Ember>,
    pub third: f32,
    pub luma: [f32; 3],
    pub green: f32,
    #[serde(default)]
    pub round: Option<Round>,
}

/// The distance in `space` (0 rgb, 1 chroma, 2 luma) from `color`; `ref` its luma, Cb and Cr (the scales applied) and
/// the scales' reciprocals; each plane keyed within `tol` (less `spread` x the pixel's distance from `centre`, in frame
/// heights) + its `split` and falling to 0 by `soft` more (`inv` = 1 / soft; None: a hard step), crushed into `bands`
/// steps of `bscale` (0 bands: smooth); what shows through times `gain`; `trail` the frames before; the strength `s`
/// and 1 - it; a grown key's blocks, front, noise and ember (`grown`); the planes drifting apart (`drift`).
#[derive(Debug, Clone, Deserialize)]
pub struct Key {
    pub space: u32,
    pub color: [f32; 3],
    #[serde(rename = "ref")]
    pub refs: [f32; 5],
    pub tol: f32,
    pub centre: [f32; 2],
    pub split: [f32; 3],
    pub soft: f32,
    pub spread: f32,
    #[serde(default)]
    pub inv: Option<f32>,
    pub bands: u32,
    pub bscale: f32,
    pub gain: [f32; 3],
    pub back: Back,
    #[serde(default)]
    pub clip: Option<Clip>,
    pub trail: Vec<Trail>,
    #[serde(default)]
    pub spill: Option<Spill>,
    #[serde(default)]
    pub mask: Option<Mask>,
    pub s: [f32; 2],
    #[serde(default)]
    pub grown: Option<Grown>,
    #[serde(default)]
    pub drift: Option<Drift>,
    /// px the matte reaches past what it keys (a looked object's rim of a paler key colour), the mask still cutting it.
    #[serde(default)]
    pub grow: f32,
}

/// The key's planes drifting apart: plane c of the keyed picture (what the lay made of the picture, its mattes, what
/// shows through, the mask and the mix) moved `offsets[c]` px (x right, y down), each pixel's plane read from that far
/// back, between pixels bilinearly, the frame's edge repeated past it; with a `trail`, the picture read again at each
/// copy's offsets (the planes' places on frames before) times its `weight`, the brightest of them kept: the ghosts
/// leave light along their ways.
#[derive(Debug, Clone, Deserialize)]
pub struct Drift {
    pub offsets: [[f32; 2]; 3],
    #[serde(default)]
    pub trail: Vec<DriftCopy>,
}

/// A copy of a drift's trail: the planes' offsets on a frame before and its weight.
#[derive(Debug, Clone, Deserialize)]
pub struct DriftCopy {
    pub offsets: [[f32; 2]; 3],
    pub weight: f32,
}

/// fx_key.wgsl's Drift.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct DParams {
    w: u32,
    h: u32,
    n: u32,
    pad: u32,
    r: [f32; 4],
    g: [f32; 4],
    b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    space: u32,
    bands: u32,
    hard: u32,
    masked: u32,
    back: u32,
    spill: u32,
    mixed: u32,
    grown: u32,
    pad0: [u32; 2],
    inv: f32,
    bscale: f32,
    factor: f32,
    amount: f32,
    edge: f32,
    sinv: f32,
    s: f32,
    s1: f32,
    icr: f32,
    tol: f32,
    soft: f32,
    spread: f32,
    cx: f32,
    cy: f32,
    pad1: [f32; 2],
    split: [f32; 4],
    color: [f32; 4],
    refs: [f32; 4],
    gain: [f32; 4],
    flat: [f32; 4],
    stain: [f32; 4],
}

/// fx_key.wgsl's Grown.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct GParams {
    gw: u32,
    gh: u32,
    b: u32,
    dist: u32,
    front: u32,
    edge: u32,
    noise: u32,
    nx: u32,
    ny: u32,
    ytab: u32,
    which: u32,
    work: u32,
    zero: u32,
    reach_c: u32,
    box_r: u32,
    ncol: u32,
    tol: f32,
    spread: f32,
    cx: f32,
    cy: f32,
    inv_h: f32,
    reach: f32,
    ux: f32,
    uy: f32,
    ca: f32,
    sa: f32,
    lead: u32,
    amount: f32,
    third: f32,
    l0: f32,
    l1: f32,
    l2: f32,
    il1: f32,
    soft: f32,
    e_inv: f32,
    e_short: f32,
    e_width: f32,
    speck: f32,
    whole: f32,
    glow: f32,
    box_n: f32,
    fw: u32,
    fh: u32,
    pad: f32,
    colors: [[f32; 4]; 4],
}

/// fx_key.wgsl's Round.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct RParams {
    w: u32,
    h: u32,
    body: u32,
    drawn: u32,
    paper: u32,
    reach: u32,
    nsweep: u32,
    pad0: u32,
    guard2: f32,
    lo: f32,
    cc: f32,
    cut: f32,
    half: f32,
    pad: [f32; 3],
}

fn v4(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 0.0]
}

/// Keys' cubic, A = -0.75, in float64 at distance `d` (0 .. 2).
fn keys(d: f64) -> f64 {
    let a = -0.75;
    let d = d.abs();
    if d <= 1.0 {
        (a + 2.0) * d * d * d - (a + 3.0) * d * d + 1.0
    } else if d < 2.0 {
        a * d * d * d - 5.0 * a * d * d + 8.0 * a * d - 4.0 * a
    } else {
        0.0
    }
}

/// cv2.resize's INTER_CUBIC of a float picture through IPP along a side of `n` px resized to `big`, for its first `count`
/// outputs: each output's kind (0 inner, in a run of four from the first inner one; 1 inner, past the last run; 2 by
/// the edge: a tap past it), its first tap's px less one (the source px under it, floored) and its four weights. IPP
/// places an output at (o + 0.5) n / big - 0.5 in float64, rounds 1 + the fraction to float32 and weighs the taps by
/// the cubic at their float32 distances, worked out in float64 and rounded (measured against cv2 5.0's IPP: exact).
pub fn noise_tab(n: u32, big: u32, count: u32) -> Vec<u32> {
    let scale = n as f64 / big as f64;
    let at: Vec<(i64, [f32; 4])> = (0..big).map(|o| {
        let xs = (o as f64 + 0.5) * scale - 0.5;
        let s = xs.floor();
        let d0 = 1.0f32 + (xs - s) as f32;
        let ds = [d0, d0 - 1.0, 2.0 - d0, 3.0 - d0];
        (s as i64, ds.map(|d| keys(d as f64) as f32))
    }).collect();
    let inner: Vec<usize> = (0..at.len()).filter(|&o| at[o].0 >= 1 && at[o].0 + 2 < n as i64).collect();
    let (lo, hi) = (inner.first().copied(), inner.last().copied());
    let mut out = Vec::with_capacity(6 * count as usize);
    for (o, (s, w)) in at.iter().enumerate().take(count as usize) {
        let kind = match (lo, hi) {
            (Some(lo), Some(hi)) if o >= lo && o <= hi => {
                if o - lo < (hi - lo + 1) / 4 * 4 { 0 } else { 1 }
            }
            _ => 2,
        };
        out.extend([kind, *s as i32 as u32, w[0].to_bits(), w[1].to_bits(), w[2].to_bits(), w[3].to_bits()]);
    }
    out
}

impl Key {
    /// What shows through as inputs: the delay's frame, the clip's, or what the sky's picture or the clip layer reads.
    fn back_inputs(&self) -> Vec<Input> {
        match &self.back {
            Back::Png { path } => vec![Input::Png(path.clone(), Kind::Picture)],
            Back::Clip => self.clip.iter().map(|c| Input::Rgb { path: c.path.clone(), size: c.size, keep: c.keep })
                .collect(),
            Back::Sky { picture } => picture.inputs(),
            Back::Layer { layer } => layer.inputs(),
            Back::Mend(m) => m.inputs(),
            Back::Graded { part, .. } => vec![part.input()],
            _ => Vec::new(),
        }
    }
}

/// The part of a clip's frame that fills the frame, whole levels, mirrored where it is, through its grade into `out`.
fn graded(cx: &mut Ctx, part: &super::vsticker::Part, nearest: bool, grade: Option<&super::sky::Grade>, decoded: &Arc<Decoded>, out: &wgpu::Buffer) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let pic = if nearest {
        let crop = super::sky::decode(cx, &part.source, &part.input(), decoded, part.crop, "key.crop")?;
        let [x0, y0, x1, y1] = part.crop;
        let mut p = Plan::default();
        let pic = cx.scratch("key.fit", plane_bytes(w, h));
        p.give("crop", crop, [x1 - x0, y1 - y0]);
        p.give("fit", pic.clone(), [w, h]);
        p.formula("fit", None, &["crop"], values([("w", w.into()), ("h", h.into()), ("mirror", f64::from(u8::from(part.mirror)))]),
                  "let q = vec2<f32>(select(f32(p.x), w - 1.0 - f32(p.x), mirror > 0.5), f32(p.y));
                   return crop(vec2<i32>(floor(q * vec2<f32>(crop_size()) / vec2<f32>(w, h))));");
        p.run_aside(cx, &[], &[])?;
        pic
    } else {
        super::vsticker::shown(cx, part, decoded)?
    };
    match grade {
        Some(g) => super::sky::grade(cx, g, &pic, out),
        None => figure::copy(cx, &pic, out, w, h),
    }
    Ok(())
}

/// A grid's noise lattice as an input.
fn lattice(g: &Grid) -> Option<Input> {
    g.noise.as_ref().map(|n| Input::Kept { path: n.lattice.clone(), count: (n.size[0] * n.size[1]) as usize })
}

impl Effect for Key {
    /// The trail's frames and their figures' layers, then what shows through (a delay's frame, a clip's, a sky's or a clip layer's inputs), then
    /// the mask's figure; then a grown key's noise lattices (the frame's, then each trail frame's), then its outline
    /// front's figure layers (the frame's, then each trail frame's).
    fn inputs(&self) -> Vec<Input> {
        let mut v: Vec<Input> = self.trail.iter().map(|t| Input::Png(t.path.clone(), Kind::Picture)).collect();
        v.extend(self.trail.iter().filter_map(|t| Some(Input::Png(t.figure.clone()?, Kind::Luma))));
        v.extend(self.back_inputs());
        v.extend(self.mask.iter().map(|m| Input::Png(m.figure.clone(), Kind::Luma)));
        if let Some(g) = &self.grown {
            v.extend(lattice(&g.grid));
            v.extend(self.trail.iter().filter_map(|t| t.grid.as_ref().and_then(lattice)));
            v.extend(g.grid.outline());
            v.extend(self.trail.iter().filter_map(|t| t.grid.as_ref().and_then(Grid::outline)));
        }
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        if let (Back::Clip, Some(c)) = (&self.back, &self.clip) {
            if c.size != [w, h] {
                bail!("key: a clip frame of {}x{} for a {w}x{h} frame", c.size[0], c.size[1]);
            }
        } else if matches!(self.back, Back::Clip) {
            bail!("key: a clip back without its frame");
        }
        if self.drift.is_some() && self.grown.as_ref().is_some_and(|g| g.ember.is_some()) {
            bail!("key: a drift and an ember");
        }
        let all = self.inputs();
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let [yc, kb, kr, icb, icr] = self.refs;
        let mut p = Params {
            w, h, space: self.space, bands: self.bands, hard: self.inv.is_none() as u32,
            masked: self.mask.as_ref().map_or(0, |m| if m.inside { 1 } else { 2 }), mixed: (self.s[0] < 1.0) as u32,
            inv: self.inv.unwrap_or(0.0), bscale: self.bscale, s: self.s[0], s1: self.s[1], icr, tol: self.tol,
            soft: self.soft, spread: self.spread, cx: self.centre[0], cy: self.centre[1], split: v4(self.split), color: v4(self.color), refs: [yc, kb, kr, icb], gain: v4(self.gain),
            grown: self.grown.is_some() as u32,
            ..Default::default()
        };
        let acc = cx.scratch("key.acc", plane_bytes(w, h));
        let none = cx.table("pic", &[0u32]);
        let mut at = self.trail.len() + self.trail.iter().filter(|t| t.figure.is_some()).count();
        let nb = self.back_inputs().len();
        let mut mended = None;
        let back = match &self.back {
            Back::Mend(m) => {
                let Some(mask) = self.mask.as_ref().filter(|m| m.inside) else { bail!("key: a mend without the figure it takes out") };
                let (pic, words) = m.draw(cx, &mask.figure, &inputs[at..at + nb + 1])?;
                mended = Some(words);
                Some(pic)
            }
            Back::Png { .. } | Back::Clip => Some(cx.upload(&all[at], &inputs[at])),
            Back::Sky { picture } => {
                let plane = cx.scratch("key.back", plane_bytes(w, h));
                super::sky::picture(cx, picture, &inputs[at..at + nb], &plane)?;
                Some(plane)
            }
            Back::Graded { part, nearest, grade } => {
                let plane = cx.scratch("key.back", plane_bytes(w, h));
                graded(cx, part, *nearest, grade.as_ref(), &inputs[at], &plane)?;
                Some(plane)
            }
            Back::Layer { layer } => {
                let plane = cx.scratch("key.back", plane_bytes(w, h));
                super::sky::layer(cx, layer, &inputs[at..at + nb], &plane)?;
                Some(plane)
            }
            _ => None,
        };
        at += nb;
        let fig = if self.mask.is_some() {
            at += 1;
            mended.unwrap_or_else(|| cx.upload(&all[at - 1], &inputs[at - 1]))
        } else {
            cx.table("fig", &[0u32])
        };
        let grid = match &self.grown {
            None => {
                let u = cx.uniform(&p);
                let k = cx.kernel("fx_key", SRC, "matte_now");
                cx.pass(&k, &[(0, &u), (1, &src), (3, &acc)], cx.tiles());
                let k = cx.kernel("fx_key", SRC, "matte_trail");
                for (n, t) in self.trail.iter().enumerate() {
                    let pic = cx.upload(&all[n], &inputs[n]);
                    let u = cx.uniform(&t.params(&p));
                    cx.pass(&k, &[(0, &u), (3, &acc), (4, &pic), (6, &lut)], cx.tiles());
                }
                if self.grow > 0.0 {                        // the matte grown past the key colour's rim
                    let was = cx.scratch("key.was", plane_bytes(w, h));
                    cx.enc.copy_buffer_to_buffer(&acc, 0, &was, 0, plane_bytes(w, h));
                    let gr = cx.uniform(&[self.grow.min(32.0), 0.0f32, 0.0, 0.0]);
                    let k = cx.kernel("fx_key", SRC, "grow_matte");
                    cx.pass(&k, &[(0, &u), (3, &acc), (30, &was), (31, &gr)], cx.tiles());
                }
                None
            }
            Some(g) => Some(self.mattes_grown(cx, g, &p, &acc, &all, inputs, &mut at, &fig)?),
        };
        let mut stain = [0.0; 4];
        let none_plane = cx.table("plane", &[0f32; 4]);
        let (pixels, plane) = match (&self.back, back) {
            (Back::Colour { color }, _) => {
                p.flat = v4(*color);
                (none.clone(), none_plane)
            }
            (Back::Picture, _) => {
                p.back = 2;
                (none.clone(), none_plane)
            }
            (Back::Sky { .. } | Back::Layer { .. } | Back::Mend(_) | Back::Graded { .. }, Some(b)) => {
                p.back = 3;
                (none.clone(), b)
            }
            (_, Some(b)) => {
                p.back = 1;
                (b, none_plane)
            }
            (_, None) => unreachable!(),
        };
        if let Some(s) = &self.spill {
            p.spill = 1;
            p.amount = s.amount;
            p.edge = s.edge;
            p.sinv = s.inv;
            stain = v4(s.color);
        }
        p.stain = stain;
        let ember = self.grown.as_ref().and_then(|g| g.ember.as_ref().map(|e| (g, e)));
        let lay = Params { mixed: if ember.is_some() { 2 } else { p.mixed }, ..p };
        let u = cx.uniform(&lay);
        let k = cx.kernel("fx_key", SRC, "lay");
        let none_grid = cx.table("grid", &[0f32; 4]);
        let (grid_buf, gq) = match &grid {
            Some((b, q)) => (b, *q),
            None => (&none_grid, GParams { b: 1, gw: w, gh: h, ..Default::default() }),
        };
        let gu = cx.uniform(&gq);
        let laid = match &self.drift {
            Some(_) => cx.scratch("key.laid", plane_bytes(w, h)),
            None => dst.clone(),
        };
        cx.pass(&k, &[(0, &u), (1, &src), (2, &laid), (3, &acc), (4, &pixels), (5, &fig), (6, &lut), (7, &gu),
                      (8, grid_buf), (16, &plane)], cx.tiles());
        if let (Some((g, e)), Some((grid, gp))) = (ember, grid) {
            self.ember(cx, g, e, &p, &gp, &grid, &acc, &fig)?;
        }
        if let Some(d) = &self.drift {
            let o = d.offsets;
            let q = DParams { w, h, n: d.trail.len() as u32, pad: 0, r: [o[0][0], o[0][1], 0.0, 0.0],
                              g: [o[1][0], o[1][1], 0.0, 0.0], b: [o[2][0], o[2][1], 0.0, 0.0] };
            let du = cx.uniform(&q);
            let mut copies: Vec<[f32; 4]> = Vec::with_capacity(2 * d.trail.len() + 1);
            for c in &d.trail {
                let o = c.offsets;
                copies.push([o[0][0], o[0][1], o[1][0], o[1][1]]);
                copies.push([o[2][0], o[2][1], c.weight, 0.0]);
            }
            if copies.is_empty() {
                copies.push([0.0; 4]);
            }
            let tc = cx.table("key.drifttrail", &copies);
            let k = cx.kernel("fx_key", SRC, "drift_planes");
            cx.pass(&k, &[(2, &dst), (25, &du), (26, &laid), (28, &tc)], cx.tiles());
        }
        Ok(Drawn::Dst)
    }
}

impl Key {
    /// fx_key.wgsl's Grown for grid `g` (a frame's or a trail frame's) of a grown key `gr`.
    fn gparams(&self, cx: &Ctx, gr: &Grown, g: &Grid) -> GParams {
        let b = gr.cell.max(1);
        let (gw, gh) = (cx.w.div_ceil(b), cx.h.div_ceil(b));
        let dist = if b <= 1 || self.space == 2 { 0 } else if self.space == 0 { 1 } else { 2 };
        let mut q = GParams {
            gw, gh, b, dist, tol: g.tol, spread: gr.spread, third: gr.third, l0: gr.luma[0], l1: gr.luma[1],
            l2: gr.luma[2], il1: gr.green, soft: self.soft, ytab: gw,
            work: self.mask.as_ref().map_or(0, |m| if m.inside { 1 } else { 2 }),
            ..Default::default()
        };
        match &g.front {
            None => {}
            Some(Front::Ring { centre, inv, reach }) => {
                (q.front, q.cx, q.cy, q.inv_h, q.reach) = (1, centre[0], centre[1], *inv, *reach);
            }
            Some(Front::Edge { edge, base, inv, reach }) => {
                (q.front, q.edge, q.cx, q.inv_h, q.reach) = (2, *edge, *base, *inv, *reach);
            }
            Some(Front::Wedge { centre, inv, tip, u, cs }) => {
                (q.front, q.cx, q.cy, q.inv_h, q.reach) = (3, centre[0], centre[1], *inv, *tip);
                (q.ux, q.uy, q.ca, q.sa) = (u[0], u[1], cs[0], cs[1]);
            }
            Some(Front::Outline { inv, reach, .. }) => {
                (q.front, q.inv_h, q.reach, q.fw, q.fh) = (4, *inv, *reach, cx.w, cx.h);
            }
        }
        if let Some(n) = &g.noise {
            (q.noise, q.nx, q.ny, q.amount) = (1, n.size[0], n.size[1], n.amount);
        }
        q
    }

    /// A grown key's tolerance grid on a frame (grid_t into `grid`), and its picture's block means where its distance
    /// reads them (means_of, `which` 1: the packed picture `pic`).
    #[allow(clippy::too_many_arguments)]
    fn grid_and_means(&self, cx: &mut Ctx, q: &GParams, g: &Grid, lat: Option<&wgpu::Buffer>, grid: &wgpu::Buffer,
                      means: &wgpu::Buffer, pic: Option<&wgpu::Buffer>, field: Option<&wgpu::Buffer>) {
        let (gw, gh) = (q.gw, q.gh);
        let tabs = match &g.noise {
            Some(n) => {
                let mut t = noise_tab(n.size[0], n.big[0], gw);
                t.extend(noise_tab(n.size[1], n.big[1], gh));
                cx.table("key.tabs", &t)
            }
            None => cx.table("key.tabs", &[0u32; 6]),
        };
        let dummy = cx.table("key.lattice", &[0f32]);
        let u = cx.uniform(q);
        let k = cx.kernel("fx_key", SRC, "grid_t");
        let nofield = cx.table("key.nofield", &[0f32]);
        cx.pass(&k, &[(7, &u), (8, grid), (9, lat.unwrap_or(&dummy)), (10, &tabs), (27, field.unwrap_or(&nofield))],
                tiles(gw, gh));
        if q.dist != 0 {
            let src = cx.src.clone();
            let lut = cx.lut.clone();
            let none = cx.table("pic", &[0u32]);
            let k = cx.kernel("fx_key", SRC, "means_of");
            let p = Params { w: cx.w, h: cx.h, ..Default::default() };
            let pu = cx.uniform(&p);
            cx.pass(&k, &[(0, &pu), (1, &src), (4, pic.unwrap_or(&none)), (6, &lut), (7, &u), (11, means)],
                    tiles(gw, gh));
        }
    }

    /// A grown key's mattes into `acc` (the frame's, then its trail's at their own grids), its frame's grid returned
    /// (and its parameters) for the lay and the ember; `fig` the mask's figure (blocks round it read pixel by pixel:
    /// `round`).
    #[allow(clippy::too_many_arguments)]
    fn mattes_grown(&self, cx: &mut Ctx, gr: &Grown, p: &Params, acc: &wgpu::Buffer, all: &[Input],
                    inputs: &[Arc<Decoded>], at: &mut usize, fig: &wgpu::Buffer) -> Result<(wgpu::Buffer, GParams)> {
        let b = gr.cell.max(1);
        let (gw, gh) = (cx.w.div_ceil(b), cx.h.div_ceil(b));
        let cells = gw as u64 * gh as u64 * 16;
        let grid = cx.scratch("key.grid", cells);
        let means = cx.scratch("key.means", cells);
        let mut lat = |cx: &mut Ctx, g: &Grid| -> Option<wgpu::Buffer> {
            g.noise.as_ref().map(|_| {
                *at += 1;
                cx.upload(&all[*at - 1], &inputs[*at - 1])
            })
        };
        let outlines = gr.grid.outline().iter().count()
            + self.trail.iter().filter(|t| t.grid.as_ref().is_some_and(|g| g.outline().is_some())).count();
        let mut oat = all.len() - outlines;                 // the outline fronts' figure layers come last
        let mut field_of = |cx: &mut Ctx, g: &Grid| -> Option<wgpu::Buffer> {
            g.outline().map(|_| {
                oat += 1;
                let fig = cx.upload(&all[oat - 1], &inputs[oat - 1]);
                let out = cx.scratch("key.field", plane_bytes(cx.w, cx.h) / 4);
                super::contours::field(cx, &fig, &out);
                out
            })
        };
        let mut q = self.gparams(cx, gr, &gr.grid);
        q.lead = match (&gr.ember, &gr.grid.front) {
            (Some(_), Some(Front::Wedge { .. })) => 2,
            (Some(_), Some(_)) => 1,
            _ => 0,
        };
        let l = lat(cx, &gr.grid);
        let f = field_of(cx, &gr.grid);
        self.grid_and_means(cx, &q, &gr.grid, l.as_ref(), &grid, &means, None, f.as_ref());
        let (src, lut) = (cx.src.clone(), cx.lut.clone());
        let u = cx.uniform(p);
        let gu = cx.uniform(&q);
        match &gr.round {
            None => {
                let k = cx.kernel("fx_key", SRC, "matte_grown");
                cx.pass(&k, &[(0, &u), (1, &src), (3, acc), (7, &gu), (8, &grid), (11, &means)], cx.tiles());
            }
            Some(r) => {
                if self.mask.as_ref().is_none_or(|m| m.inside) || b <= 1 {
                    bail!("key: blocks round a kept figure need its ground mask and blocks");
                }
                self.round(cx, r, &q, [&u, &gu], &src, &grid, &means, acc, fig);
            }
        }
        if !self.trail.is_empty() {
            let tgrid = cx.scratch("key.tgrid", cells);
            let k = cx.kernel("fx_key", SRC, "matte_grown_trail");
            for (n, t) in self.trail.iter().enumerate() {
                let Some(tg) = &t.grid else { bail!("key: a grown key's trail frame without its grid") };
                let pic = cx.upload(&all[n], &inputs[n]);
                let mut tq = self.gparams(cx, gr, tg);
                tq.which = 1;
                let l = lat(cx, tg);
                let f = field_of(cx, tg);
                self.grid_and_means(cx, &tq, tg, l.as_ref(), &tgrid, &means, Some(&pic), f.as_ref());
                let pu = cx.uniform(&t.params(p));
                let gu = cx.uniform(&tq);
                if let (Some(r), Some(_)) = (&gr.round, &t.figure) {
                    // its mattes as the frame's own are made, then kept as bytes and weighed
                    let c = t.color.unwrap_or(self.color);
                    let r = &Round { cc: (1.0 / c.iter().map(|c| f64::from(c * c)).sum::<f64>().max(1e-6)) as f32, ..r.clone() };
                    let i = self.trail.len() + self.trail[..n].iter().filter(|t| t.figure.is_some()).count();
                    let fig = cx.upload(&all[i], &inputs[i]);
                    let (plane, own) = (cx.scratch("key.trailpic", plane_bytes(cx.w, cx.h)), cx.scratch("key.trailacc", plane_bytes(cx.w, cx.h)));
                    figure::unpack(cx, &pic, &plane, cx.w, cx.h);
                    self.round(cx, r, &tq, [&pu, &gu], &plane, &tgrid, &means, &own, &fig);
                    let mut p = Plan::default();
                    p.give("own", own, [cx.w, cx.h]);
                    p.give("acc", acc.clone(), [cx.w, cx.h]);
                    p.formula("acc", None, &["own"], values([("k", f64::from(t.factor))]),
                              "return vec4<f32>(max(old.rgb, round(own(p).rgb * 255.0) * k), old.w);");
                    p.run_aside(cx, &[], &[])?;
                    continue;
                }
                cx.pass(&k, &[(0, &pu), (3, acc), (4, &pic), (6, &lut), (7, &gu), (8, &tgrid), (11, &means)],
                        cx.tiles());
            }
        }
        Ok((grid, q))
    }

    /// The frame's mattes into `acc` with the blocks round the figure its ground mask keeps read pixel by pixel
    /// (key_mattes, key_round, own_distance): the figure's body (eroded) and its drawn region (swept out to its shadow,
    /// dilated), each pixel's nearest body pixel within the guard (exact: its column's nearest, then the row's least
    /// squared distance), the blocks the drawn region touches, the paper within the shadow's reach, then
    /// matte_grown_round. `us` the frame's Params and Grown uniforms.
    #[allow(clippy::too_many_arguments)]
    fn round(&self, cx: &mut Ctx, r: &Round, q: &GParams, us: [&wgpu::Buffer; 2], src: &wgpu::Buffer, grid: &wgpu::Buffer,
             means: &wgpu::Buffer, acc: &wgpu::Buffer, fig: &wgpu::Buffer) {
        let (w, h) = (cx.w, cx.h);
        let [pu, gu] = us;
        let rp = RParams {
            w, h, body: r.body, drawn: r.drawn, paper: r.paper, reach: r.guard.max(0.0).floor() as u32,
            nsweep: r.sweep.len() as u32, guard2: r.guard * r.guard, lo: r.lo, cc: r.cc, cut: r.cut, half: r.half,
            ..Default::default()
        };
        let ru = cx.uniform(&rp);
        let px = w as u64 * h as u64 * 4;
        let (rb1, rb2, rb3) = (cx.scratch("key.rb1", px), cx.scratch("key.rb2", px), cx.scratch("key.rb3", px));
        let (rnear, rfin) = (cx.scratch("key.rnear", px), cx.scratch("key.rfin", px));
        let rcell = cx.scratch("key.rcell", q.gw as u64 * q.gh as u64 * 4);
        let tab = if r.sweep.is_empty() { cx.table("key.sweep", &[[0i32; 2]]) } else { cx.table("key.sweep", &r.sweep) };
        let (lut, t) = (cx.lut.clone(), cx.tiles());
        let k = cx.kernel("fx_key", SRC, "round_rows");
        cx.pass(&k, &[(5, fig), (6, &lut), (17, &ru), (18, &rb1)], t);
        let k = cx.kernel("fx_key", SRC, "round_cols");
        cx.pass(&k, &[(17, &ru), (18, &rb1), (19, &rb2), (23, &tab)], t);
        let k = cx.kernel("fx_key", SRC, "round_near_cols");
        cx.pass(&k, &[(17, &ru), (18, &rb1), (19, &rb2), (21, &rnear)], t);
        let k = cx.kernel("fx_key", SRC, "round_zone");
        cx.pass(&k, &[(17, &ru), (18, &rb1), (20, &rb3), (21, &rnear), (22, &rfin)], t);
        let k = cx.kernel("fx_key", SRC, "round_cells");
        cx.pass(&k, &[(7, gu), (17, &ru), (20, &rb3), (24, &rcell)], tiles(q.gw, q.gh));
        let k = cx.kernel("fx_key", SRC, "round_lit");
        cx.pass(&k, &[(0, pu), (1, src), (7, gu), (8, grid), (18, &rb1)], t);
        let k = cx.kernel("fx_key", SRC, "round_paper_rows");
        cx.pass(&k, &[(17, &ru), (18, &rb1), (19, &rb2)], t);
        let k = cx.kernel("fx_key", SRC, "round_paper_cols");
        cx.pass(&k, &[(17, &ru), (18, &rb1), (19, &rb2)], t);
        let k = cx.kernel("fx_key", SRC, "matte_grown_round");
        cx.pass(&k, &[(0, pu), (1, src), (3, acc), (7, gu), (8, grid), (11, means), (17, &ru), (18, &rb1),
                      (20, &rb3), (22, &rfin), (24, &rcell)], t);
    }

    /// The ember over the laid picture in `dst` (key_ember): the cells' block means and how short of keying they are,
    /// their distance to the hole and its share round them, their alpha, colour and light, the light's glow, then each
    /// pixel burnt, screened, kept to the mask and mixed.
    #[allow(clippy::too_many_arguments)]
    fn ember(&self, cx: &mut Ctx, gr: &Grown, e: &Ember, p: &Params, q0: &GParams, grid: &wgpu::Buffer,
             acc: &wgpu::Buffer, fig: &wgpu::Buffer) -> Result<()> {
        if e.colors.is_empty() || e.colors.len() > 4 {
            bail!("key: an ember of {} colours", e.colors.len());
        }
        let (gw, gh) = (q0.gw, q0.gh);
        let mut colors = [[0f32; 4]; 4];
        for (c, k) in colors.iter_mut().zip(&e.colors) {
            *c = v4(*k);
        }
        let box_r = e.boxed / 2;
        let q = GParams {
            reach_c: (e.reach + 0.5).ceil() as u32 + 1, box_r, box_n: (e.boxed * e.boxed) as f32,
            ncol: e.colors.len() as u32, e_inv: e.inv, e_short: e.short, e_width: e.width, speck: e.speck,
            whole: e.whole, glow: e.glow, colors, soft: self.soft, spread: gr.spread, ..*q0
        };
        let cells_b = gw as u64 * gh as u64 * 16;
        let cells = cx.scratch("key.cells", cells_b);
        let rows = cx.scratch("key.rows", cells_b);
        let light = cx.scratch("key.light", cells_b);
        let glow = cx.scratch("key.glow", cells_b);
        let tmp = cx.scratch("key.glowtmp", cells_b);
        let flag = cx.scratch("key.flag", 16);
        cx.enc.clear_buffer(&flag, 0, None);
        let (src, dst, lut) = (cx.src.clone(), cx.dst.clone(), cx.lut.clone());
        let pu = cx.uniform(p);
        let u = cx.uniform(&q);
        let k = cx.kernel("fx_key", SRC, "ember_cells");
        cx.pass(&k, &[(0, &pu), (3, acc), (5, fig), (6, &lut), (7, &u), (8, grid), (12, &cells), (15, &flag)],
                tiles(gw, gh));
        let k = cx.kernel("fx_key", SRC, "ember_rows");
        cx.pass(&k, &[(7, &u), (12, &cells), (13, &rows)], tiles(gw, gh));
        let k = cx.kernel("fx_key", SRC, "ember_cols");
        cx.pass(&k, &[(7, &u), (11, &glow), (12, &cells), (13, &rows), (14, &light)], tiles(gw, gh));
        if let Some(sigma) = e.sigma {
            figure::blur(cx, &glow, &glow, &tmp, gw, gh, sigma);
        }
        let last = Params { mixed: (self.s[0] < 1.0) as u32, ..*p };
        let lu = cx.uniform(&last);
        let k = cx.kernel("fx_key", SRC, "ember_lay");
        cx.pass(&k, &[(0, &lu), (1, &src), (2, &dst), (5, fig), (6, &lut), (7, &u), (11, &glow), (14, &light),
                      (15, &flag)], cx.tiles());
        Ok(())
    }
}
