//! orbit, mirror, panels: the figure cut out and pasted again and again (framefx: orbit, mirror, panels;
//! FrameFx._orbit, _mirror, _panels), each paste a figure::paste_figure of the figure carried to its place
//! (shaders/fx_collage.wgsl). A back is a colour, a pattern or the picture as it reaches the op; a fill a colour, a print
//! in flat inks or the figure's own picture.

use std::sync::Arc;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;

use super::figure::{self, Cutout, Edge, Shadow, WarpSpec, plane_bytes};
use super::kit::{self, Source};
use super::mandala::Back;
use super::plan::Plan;
use super::plane::{self, Area};
use super::silk::{self, Bands, Silk};
use super::spiral;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_collage", include_str!("../shaders/fx_collage.wgsl"));
const DEPTH_SCALE: f64 = 0.3;
/// framefx.SHRINK_BY_AREA: a map that shrinks more than this shrinks the picture by area first.
const SHRINK_BY_AREA: f64 = 0.75;

/// What a figure is drawn in: its picture, a colour, a silkscreen print of it.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dyed {
    Picture,
    Flat([f32; 3]),
    Print(Silk),
}

/// The plates of the prints made of a frame's figures so far: of which figure, in how many inks, over the whole frame.
#[derive(Default)]
pub(super) struct Prints(Vec<(usize, u32, wgpu::Buffer)>);

impl Prints {
    /// The plates of figure `which`, `c`, printed as `b` says.
    pub(super) fn of(&mut self, cx: &mut Ctx, which: usize, c: &Cutout, files: &[Arc<Decoded>], b: &Bands) -> Result<wgpu::Buffer> {
        if let Some((.., made)) = self.0.iter().find(|(i, n, _)| (*i, *n) == (which, b.n)) {
            return Ok(made.clone());
        }
        let n = plane_bytes(cx.w, cx.h);
        let (cov, rgb) = (cx.scratch("figure.cov", n), cx.scratch("figure.rgb", n));
        let Some(pic) = figure::cut(cx, c, files, &cov, Some(&rgb)) else { bail!("a silkscreen without the figure's picture") };
        let made = cx.scratch_at("collage.plates", self.0.len(), n);
        silk::bands(cx, &pic, &cov, &made, b)?;
        self.0.push((which, b.n, made.clone()));
        Ok(made)
    }
}

/// A print laid over the figure that lies on `dst` in the first of its colours, its coverage `cov` over the frame.
pub(super) fn printed(cx: &mut Ctx, dst: &wgpu::Buffer, cov: &wgpu::Buffer, plates: wgpu::Buffer, s: &Silk) -> Result<()> {
    let (w, h) = (cx.w, cx.h);
    let cover = cx.scratch("collage.cover", plane_bytes(w, h));
    plane::spread(cx, cov, &cover, &Area::whole(w, h));
    let mut p = Plan::default();
    p.give("plates", plates, [w, h]);
    p.give("cover", cover, [w, h]);
    p.give("on", dst.clone(), [w, h]);
    s.over(&mut p, "on");
    p.run_aside(cx, &[], &[])
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    region: u32,
    back: u32,
    a: [f32; 4],
    colour: [f32; 4],
}

/// The figure's middle on the frame (framefx.centroid): the mean place of its layer's coverage, carried by its map.
/// None: no figure.
fn centroid(c: &Cutout, layer: &Decoded, w: u32) -> Option<[f64; 2]> {
    let Decoded::Figure(px, _) = layer else { return None };
    let (mut m, mut mx, mut my) = (0u64, 0u64, 0u64);
    for (y, row) in px.chunks_exact(w as usize).enumerate() {
        let (mut r, mut rx) = (0u64, 0u64);
        for (x, &v) in row.iter().enumerate() {
            r += v as u64;
            rx += v as u64 * x as u64;
        }
        m += r;
        mx += rx;
        my += r * y as u64;
    }
    if m < 255 {
        return None;
    }
    let p = [mx as f64 / m as f64, my as f64 / m as f64];
    Some(match &c.warp {
        None => p,
        Some(WarpSpec { m, shrink }) => {
            let k = shrink.map_or([1.0; 2], |[sw, _]| [sw as f64 / w as f64; 2]);
            let q = [(p[0] + 0.5) * k[0] - 0.5, (p[1] + 0.5) * k[1] - 0.5];
            let m = m.map(|v| v as f64);
            [m[0] * q[0] + m[1] * q[1] + m[2], m[3] * q[0] + m[4] * q[1] + m[5]]
        }
    })
}

/// framefx.warp_spec of the map that scales by `s` and takes `a` to `p`, after the figure's own.
fn placed(own: Option<&WarpSpec>, s: f64, a: [f64; 2], p: [f64; 2], (w, h): (u32, u32)) -> Option<WarpSpec> {
    if (s - 1.0).abs() < 1e-9 && (p[0] - a[0]).abs() < 1e-6 && (p[1] - a[1]).abs() < 1e-6 {
        return own.cloned();
    }
    let (o, own_shrink) = match own {
        Some(o) => (o.m.map(|v| v as f64), o.shrink),
        None => ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], None),
    };
    let (dx, dy) = (p[0] - s * a[0], p[1] - s * a[1]);
    let m = [s * o[0], s * o[1], s * o[2] + dx, s * o[3], s * o[4], s * o[5] + dy];
    // from the layer's own px, then shrunk by area where it all shrinks enough
    let k0 = own_shrink.map_or([1.0; 2], |[sw, sh]| [sw as f64 / w as f64, sh as f64 / h as f64]);
    let full = [m[0] * k0[0], m[1] * k0[1], m[2] + m[0] * (0.5 * k0[0] - 0.5) + m[1] * (0.5 * k0[1] - 0.5),
                m[3] * k0[0], m[4] * k0[1], m[5] + m[3] * (0.5 * k0[0] - 0.5) + m[4] * (0.5 * k0[1] - 0.5)];
    let z = (full[0] * full[4] - full[1] * full[3]).abs().sqrt();
    if z >= SHRINK_BY_AREA {
        return Some(WarpSpec { m: full.map(|v| v as f32), shrink: None });
    }
    let side = |n: u32| kit::round(n as f64 * z).max(1) as u32;
    let (sw, sh) = (side(w), side(h));
    let k = [sw as f64 / w as f64, sh as f64 / h as f64];
    let off = [0.5 / k[0] - 0.5, 0.5 / k[1] - 0.5];
    Some(WarpSpec {
        m: [full[0] / k[0], full[1] / k[1], full[2] + full[0] * off[0] + full[1] * off[1], full[3] / k[0], full[4] / k[1],
            full[5] + full[3] * off[0] + full[4] * off[1]].map(|v| v as f32),
        shrink: Some([sw, sh]),
    })
}

/// How a copy is dressed: its die-cut edge and its shadow.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Dress {
    #[serde(default)]
    pub edge: Option<Edge>,
    #[serde(default)]
    pub shadow: Option<Shadow>,
}

/// framefx._paste: the figure scaled by `s` about `a`, which lands on `p`, laid on `dst`.
#[allow(clippy::too_many_arguments)]
fn paste(cx: &mut Ctx, dst: &wgpu::Buffer, (which, c): (usize, &Cutout), files: &[Arc<Decoded>], fill: &Dyed, s: f64, a: [f64; 2], p: [f64; 2],
         dress: &Dress, prints: &mut Prints) -> Result<()> {
    let plates = match fill {
        Dyed::Print(silk) => {
            let plates = prints.of(cx, which, c, files, &silk.bands)?;
            Some((silk, match placed(None, s, a, p, (cx.w, cx.h)) {
                None => plates,
                Some(m) => {
                    let (w, h, n) = (cx.w, cx.h, plane_bytes(cx.w, cx.h));
                    let (set, tmp) = (cx.scratch("collage.set", n), cx.scratch("collage.tmp", n));
                    figure::affine(cx, &plates, (w, h), &set, (w, h), &tmp, &m);
                    set
                }
            }))
        }
        _ => None,
    };
    let flat = match fill {
        Dyed::Picture => None,
        Dyed::Flat(c) => Some(*c),
        Dyed::Print(silk) => silk.inks.get(1).copied(),
    };
    let at = Area::whole(cx.w, cx.h);
    let c = Cutout { layer: c.layer.clone(), plate: c.plate.clone(), warp: placed(c.warp.as_ref(), s, a, p, (cx.w, cx.h)) };
    let cov = cx.scratch("collage.cov", at.bytes());
    let rgb = cx.scratch("collage.rgb", at.bytes4());
    figure::cut_box(cx, &c, files, &at, &cov, flat.is_none().then_some(&rgb));
    let shadow = dress.shadow.map(|d| Shadow { offset: d.offset.map(|v| v * s), blur: d.blur * s, ..d });
    figure::paste_figure(cx, dst, &at, &cov, &rgb, flat, dress.edge.as_ref(), shadow.as_ref());
    if let Some((silk, plates)) = plates {
        printed(cx, dst, &cov, plates, silk)?;
    }
    Ok(())
}

pub(super) fn back(cx: &mut Ctx, dst: &wgpu::Buffer, on: &Back) {
    let (w, h) = (cx.w, cx.h);
    match on {
        Back::Color(c) => figure::fill(cx, dst, w, h, *c),
        Back::Picture => {
            let src = cx.src.clone();
            figure::copy(cx, &src, dst, w, h);
        }
        Back::Pattern(p) => spiral::paint(cx, p, dst, w, h),
    }
}

fn finish(cx: &mut Ctx, strength: f64) -> Result<Drawn> {
    if strength < 1.0 {
        let (src, dst, w, h) = (cx.src.clone(), cx.dst.clone(), cx.w, cx.h);
        figure::mix(cx, &src, &dst, w, h, strength);
    }
    Ok(Drawn::Dst)
}

/// Copies going round the figure on a tilted ring: `centre` and `radius` (px), `theta` where the first is (radians), how
/// big the figure and its copies are, each one's fill (the figure's own first).
#[derive(Debug, Clone, Deserialize)]
pub struct Orbit {
    pub figure: Cutout,
    pub back: Back,
    pub centre: [f64; 2],
    pub radius: f64,
    pub tilt: f64,
    pub theta: f64,
    pub count: usize,
    pub scale: f64,
    pub size: f64,
    pub fills: Vec<Dyed>,
    #[serde(flatten)]
    pub dress: Dress,
    pub s: f64,
}

impl Effect for Orbit {
    fn inputs(&self) -> Vec<Input> {
        self.figure.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let dst = cx.dst.clone();
        back(cx, &dst, &self.back);
        let mut prints = Prints::default();
        if let Some(a) = centroid(&self.figure, &files[0], cx.w) {
            let (st, ct) = self.tilt.to_radians().sin_cos();
            let c = self.centre;
            let mut order = vec![(0.0, 1, 0usize, c, self.scale)];
            for j in 1..=self.count {
                let (sin, cos) = (self.theta + 2.0 * std::f64::consts::PI * (j - 1) as f64 / self.count as f64).sin_cos();
                let depth = (sin * 1e9).round_ties_even() / 1e9;
                order.push((depth, 0, j, [c[0] + self.radius * cos, c[1] + self.radius * ct * sin],
                            self.scale * self.size * (1.0 + DEPTH_SCALE * st * depth)));
            }
            order.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            for (_, _, j, p, s) in order {
                paste(cx, &dst, (0, &self.figure), files, &self.fills[j % self.fills.len()], s, a, p, &self.dress, &mut prints)?;
            }
        }
        finish(cx, self.s)
    }
}

/// The picture folded about `centre` (px) left for right (`x`), top for bottom (`y`) or both, the figure standing on
/// its own side (or set at `place`); each quarter its own back and fill.
#[derive(Debug, Clone, Deserialize)]
pub struct Mirror {
    pub figure: Cutout,
    pub centre: [f64; 2],
    pub axes: String,
    #[serde(default)]
    pub place: Option<[f64; 2]>,
    pub backs: [Back; 4],
    pub fills: [Dyed; 4],
    #[serde(flatten)]
    pub dress: Dress,
    pub s: f64,
}

impl Effect for Mirror {
    fn inputs(&self) -> Vec<Input> {
        self.figure.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let dst = cx.dst.clone();
        let a = centroid(&self.figure, &files[0], w);
        let c = self.centre;
        let p = match (a, self.place) {
            (None, _) => [c[0] - 1.0, c[1] - 1.0],
            (Some(a), None) => a,
            (_, Some(p)) => p,
        };
        let comp = cx.scratch("collage.comp", plane_bytes(w, h));
        let mut prints = Prints::default();
        for j in 0..4u32 {
            if (j & 1 != 0 && !self.axes.contains('x')) || (j & 2 != 0 && !self.axes.contains('y')) {
                continue;
            }
            let on = &self.backs[j as usize];
            back(cx, &comp, on);
            if let Some(a) = a {
                paste(cx, &comp, (0, &self.figure), files, &self.fills[j as usize], 1.0, a, p, &self.dress, &mut prints)?;
            }
            let u = Params {
                w, h, region: j, back: matches!(on, Back::Color(_)) as u32,
                a: [c[0] as f32, c[1] as f32, if self.axes.contains('x') { if p[0] < c[0] { 1.0 } else { -1.0 } } else { 0.0 },
                    if self.axes.contains('y') { if p[1] < c[1] { 1.0 } else { -1.0 } } else { 0.0 }],
                colour: kit::v4(if let Back::Color(c) = on { *c } else { [0.0; 3] }),
            };
            kit::pass(cx, SRC, "fold", &u, &[(1, &comp), (2, &dst)], (w, h));
        }
        finish(cx, self.s)
    }
}

/// The frame in slanted panels side by side (down a tall frame), the figure in each as `figures` has it (None: not
/// there on that panel's frame).
#[derive(Debug, Clone, Deserialize)]
pub struct Panels {
    pub figures: Vec<Option<Cutout>>,
    pub slant: f64,
    pub size: f64,
    pub backs: Vec<Back>,
    pub fills: Vec<Dyed>,
    #[serde(flatten)]
    pub dress: Dress,
    pub s: f64,
}

impl Effect for Panels {
    fn inputs(&self) -> Vec<Input> {
        self.figures.iter().flatten().flat_map(Cutout::inputs).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let dst = cx.dst.clone();
        let n = self.figures.len();
        let tall = h > w;
        let span = w.max(h) as f64;
        let tn = self.slant.to_radians().tan();
        let s = if tall { self.size / n as f64 } else { self.size };
        let comp = cx.scratch("collage.comp", plane_bytes(w, h));
        let mut rest = files;
        let mut prints = Prints::default();
        for (j, f) in self.figures.iter().enumerate() {
            let (lo, hi) = (j as f64 * span / n as f64, (j + 1) as f64 * span / n as f64);
            back(cx, &comp, &self.backs[j]);
            if let Some(c) = f {
                let (mine, more) = rest.split_at(c.inputs().len());
                rest = more;
                if let Some(a) = centroid(c, &mine[0], w) {
                    let mid = (lo + hi) / 2.0 - 0.5;
                    let p = if tall { [a[0], mid - (a[0] + 0.5 - w as f64 / 2.0) * tn] }
                            else { [mid - (a[1] + 0.5 - h as f64 / 2.0) * tn, a[1]] };
                    paste(cx, &comp, (j, c), mine, &self.fills[j], s, a, p, &self.dress, &mut prints)?;
                }
            }
            let u = Params { w, h, region: (j == 0) as u32, back: tall as u32,
                             a: [if j > 0 { lo as f32 } else { f32::MIN }, if j + 1 < n { hi as f32 } else { f32::MAX }, tn as f32, 0.0],
                             ..Default::default() };
            kit::pass(cx, SRC, "panel", &u, &[(1, &comp), (2, &dst)], (w, h));
        }
        finish(cx, self.s)
    }
}
