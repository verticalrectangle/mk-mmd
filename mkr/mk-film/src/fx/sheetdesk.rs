//! All that lies on a sticker sheet's desk besides the figure's sticker: the paper, the outlines its stickers leave, the
//! tapes, the pen's marks, the doodles and how they jump, hop and come off, and the dust a slap throws up. What stands
//! still is painted once an output.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

use anyhow::{Result, anyhow, bail};
use mk_base::np::{self, linspace, rint};
use mk_base::rng::Rng;
use mk_base::stickers::aa::Plane;
use mkr_post::fx::cv;
use mkr_post::fx::figure::{Shadow as PostShadow, area_tab};
use mkr_post::fx::fling::{Moment, Thrown, Tile as FlungTile};
use mkr_post::fx::mandala::{Back, Mandala, Sticker as Laid};
use mkr_post::fx::peel::Pull;
use mkr_post::fx::recipe::{File, Past, Recipe, Step};
use mkr_post::fx::{Op, fling, sheet as post};
use rayon::prelude::*;
use serde::Deserialize;

use super::collage::{self, shrunk};
use super::lettering::{self, Cover, q16, shares};
use super::parts::{self, Affine, Rgb, carried, compose, placement};
use super::sheet::{LAND, Peel, Sheet, Slap, lifted, slapped, spring};
use super::tiles::{self, Tile, grow};
use super::{FrameFx, Fx, f32s, masked, skydraw};

type P2 = [f64; 2];
const REST: Affine = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const WHITE: Rgb = [1.0; 3];

// ------------------------------------------------------------------------------------------------ what is asked for
#[derive(Debug, Clone, Deserialize)]
pub struct Paper {
    pub color: Rgb,
    pub shade: Rgb,
    pub light: Rgb,
    pub ink: Rgb,
    pub mottle: f64,
    pub fibres: f64,
    pub tooth: f64,
    pub grid: Option<String>,
    /// Frame heights.
    pub spacing: f64,
    pub scale: f64,
    pub lamp: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Doodles {
    pub count: usize,
    pub shapes: Vec<String>,
    pub colors: Option<Vec<Rgb>>,
    /// Each shape's own: `[accent, second accent, all]`.
    pub own: HashMap<String, (Rgb, Rgb, Vec<Rgb>)>,
    pub ink: Rgb,
    /// Frame heights.
    pub size: f64,
    pub vary: f64,
    pub tilt: f64,
    pub area: [f64; 4],
    pub clear: Vec<[f64; 4]>,
    pub gap: f64,
    pub hop: Option<Hop>,
    pub jump: Option<Jump>,
    pub peel: Option<Coming>,
    pub slap: Option<Slaps>,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Hop {
    pub height: f64,
    pub dur: f64,
    pub ripple: f64,
    #[serde(default)]
    pub beats: bool,
    #[serde(default)]
    pub every: Option<i64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Jump {
    pub t: f64,
    pub from: From,
    pub dur: f64,
    pub stagger: f64,
    pub height: f64,
    pub spin: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum From {
    At(P2),
    /// "figure".
    Figure(String),
}

/// The seconds doodles come off on.
#[derive(Debug, Clone, Deserialize)]
pub struct Coming {
    pub times: Vec<f64>,
    pub dur: f64,
    pub radius: f64,
    pub order: String,
    pub corner: Option<String>,
}

/// The seconds doodles are slapped down on.
#[derive(Debug, Clone, Deserialize)]
pub struct Slaps {
    pub times: Vec<f64>,
    pub size: f64,
    pub drop: f64,
    pub squash: f64,
    pub settle: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tapes {
    pub count: usize,
    pub colors: Vec<Rgb>,
    pub patterns: Vec<String>,
    pub width: f64,
    pub length: f64,
    pub alpha: f64,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Scribbles {
    pub count: usize,
    pub shapes: Vec<String>,
    pub inks: Vec<Rgb>,
    pub size: f64,
    pub width: f64,
    pub fps: f64,
    pub wobble: f64,
    pub seed: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Hollow {
    pub t: f64,
    pub at: Option<P2>,
    pub height: Option<f64>,
    pub turn: f64,
    pub mirror: bool,
    pub sheen: f64,
    pub dash: bool,
    pub peel: Option<Blank>,
}

/// A hollow's own peel: the blank sticker that lies in it until then.
#[derive(Debug, Clone, Deserialize)]
pub struct Blank {
    #[serde(flatten)]
    pub peel: Peel,
    pub color: Rgb,
    pub fade: Option<P2>,
}

/// The seconds a sheet's doodles hop on: the timeline's beats, or its own.
pub fn hops(d: Option<&Doodles>, spec: Option<&serde_json::Value>, fx: &Fx, hits: Option<&super::chk::Map>) -> Result<Vec<f64>> {
    let (Some(h), Some(spec)) = (d.and_then(|d| d.hop.as_ref()), spec.and_then(|s| s["hop"].as_object())) else { return Ok(Vec::new()) };
    if !h.beats {
        let what = fx.what();
        if let Some(t) = spec.get("times").and_then(serde_json::Value::as_array) {
            return Ok(t.iter().filter_map(serde_json::Value::as_f64).collect());
        }
        let Some(hits) = hits else {
            bail!("{what}: lane {} needs the [audio] hits file (`mk timeline hits` writes it)", mk_base::pyjson::Repr::repr(&spec["lane"]));
        };
        return super::lanes::pick(hits, &super::lanes::choice(spec, &what)?, fx.from - 2.0, fx.to + 1.0).map_err(|e| anyhow!("{what}: {e}"));
    }
    let list = |k: &str| hits.and_then(|h| h.get(k)).and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_f64).collect::<Vec<_>>());
    let Some(mut beats) = list("beats") else {
        bail!("fx {} (sheet): hop beats = true needs the timeline's beats (audio/timeline.json or [audio] timeline)", fx.index);
    };
    beats.sort_by(f64::total_cmp);
    let every = h.every.unwrap_or(1).max(1) as usize;
    let first = list("downbeats").unwrap_or_default().into_iter().reduce(f64::min);
    let from = match first {
        Some(d) if every > 1 => (0..beats.len()).min_by(|a, b| (beats[*a] - d).abs().total_cmp(&(beats[*b] - d).abs())).unwrap_or(0) % every,
        _ => 0,
    };
    Ok(beats.into_iter().skip(from).step_by(every).collect())
}

// ------------------------------------------------------------------------------------------------ what stands still
/// A sheet's desk for one output, laid out and painted.
pub struct Desk {
    paper: Option<(String, [u32; 2], f64)>,
    /// The middle of the figure's sticker as it lies on the span's first frame, px.
    centre: Option<P2>,
    hollows: Vec<Layer>,
    /// The figure's own hollow, once it is peeled off.
    left: Option<Layer>,
    blanks: Vec<(Blank, i64, Affine)>,
    tapes: Option<Layer>,
    scribbles: Vec<Scribble>,
    doodles: Vec<Doodle>,
    /// The outline of the figure's sticker as it lies, inside the frame: where a slap's dust flies from.
    rim: Vec<P2>,
}

/// A picture with its coverage that lies on the desk with its first pixel at `at`.
struct Layer {
    tile: Tile,
    at: P2,
}

struct Scribble {
    at: P2,
    shape: String,
    ink: Rgb,
    angle: f64,
    size: f64,
}

/// A doodle: its place (frame shares), what was drawn for it, its part in a ripple, when it comes off and is slapped on.
pub struct Doodle {
    pub at: P2,
    /// Where it jumps from.
    pub from: P2,
    shape: String,
    color: i64,
    size: f64,
    angle: f64,
    spin: f64,
    twist: f64,
    wave: f64,
    off: Option<f64>,
    slap: Option<Slap>,
}

/// A coverage the size of the frame or smaller, row by row.
pub struct Shape {
    pub px: Vec<f32>,
    pub w: usize,
    pub h: usize,
}

impl Shape {
    /// The box round what it covers by over a 512th, `pad` px more each way: [x0, y0, x1, y1].
    fn area(&self, pad: usize) -> Option<[usize; 4]> {
        let mut b: Option<[usize; 4]> = None;
        for (y, r) in self.px.chunks_exact(self.w).enumerate() {
            let Some(x0) = r.iter().position(|v| *v > 1.0 / 512.0) else { continue };
            let x1 = r.iter().rposition(|v| *v > 1.0 / 512.0).map_or(x0, |x| x + 1);
            b = Some(b.map_or([x0, y, x1, y + 1], |b| [b[0].min(x0), b[1], b[2].max(x1), y + 1]));
        }
        b.map(|[x0, y0, x1, y1]| [x0.saturating_sub(pad), y0.saturating_sub(pad), (x1 + pad).min(self.w), (y1 + pad).min(self.h)])
    }

    fn grown(&self, width: f64) -> Shape {
        let px = if width > 0.0 { grow(&self.px, self.w, width) } else { self.px.clone() };
        Shape { px, ..*self }
    }

    /// Carried by `m` into a frame of `size`, shrunk by area first where it is laid much smaller.
    pub fn carried(&self, m: &Affine, [w, h]: [usize; 2]) -> Shape {
        let (m, small) = shrunk(m, [self.w as u32, self.h as u32]);
        let small = small.map(|[sw, sh]| {
            let (across, down) = (area_tab(self.w as u32, sw), area_tab(self.h as u32, sh));
            let wide: Vec<f32> = self.px.par_chunks_exact(self.w)
                .flat_map_iter(|r| across.iter().map(|on| on.iter().map(|(i, k)| r[*i as usize] * k).sum::<f32>())).collect();
            let sw = sw as usize;
            let px = down.iter().flat_map(|on| (0..sw).map(|x| on.iter().map(|(i, k)| wide[*i as usize * sw + x] * k).sum::<f32>())).collect();
            Shape { px, w: sw, h: sh as usize }
        });
        let from = small.as_ref().unwrap_or(self);
        let [a, b, c, d, e, f] = skydraw::inverse(&m);
        let at = |x: i64, y: i64| if x < 0 || y < 0 || x >= from.w as i64 || y >= from.h as i64 { 0.0 } else { from.px[y as usize * from.w + x as usize] };
        let px = (0..h).into_par_iter().flat_map_iter(|y| (0..w).map(move |x| {
            let (x, y) = (x as f32, y as f32);
            let (u, v) = (a * x + b * y + c, d * x + e * y + f);
            let (i, j) = (u.floor(), v.floor());
            let (s, t) = (u - i, v - j);
            let (i, j) = (i as i64, j as i64);
            (at(i, j) * (1.0 - s) + at(i + 1, j) * s) * (1.0 - t) + (at(i, j + 1) * (1.0 - s) + at(i + 1, j + 1) * s) * t
        })).collect();
        Shape { px, w, h }
    }

    /// Moved by `off` px, its edge repeated, and softened.
    fn cast(&self, off: P2, blur: f64) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        let (dx, dy) = (off[0] as f32, off[1] as f32);
        let at = |x: i64, y: i64| self.px[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize];
        let moved: Vec<f32> = (0..h).into_par_iter().flat_map_iter(|y| (0..w).map(move |x| {
            let (u, v) = (x as f32 - dx, y as f32 - dy);
            let (i, j) = (u.floor(), v.floor());
            let (s, t) = (u - i, v - j);
            let (i, j) = (i as i64, j as i64);
            (at(i, j) * (1.0 - s) + at(i + 1, j) * s) * (1.0 - t) + (at(i, j + 1) * (1.0 - s) + at(i + 1, j + 1) * s) * t
        })).collect();
        softened(moved, w, blur)
    }
}

/// A coverage blurred by `sigma`, a wide blur worked out at half the size.
fn softened(x: Vec<f32>, w: usize, sigma: f64) -> Vec<f32> {
    let h = x.len() / w;
    if sigma <= 0.3 {
        return x;
    }
    if sigma < 4.0 || w.min(h) < 16 {
        return skydraw::blurred(&x, w, sigma);
    }
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let (across, down) = (area_tab(w as u32, hw as u32), area_tab(h as u32, hh as u32));
    let wide: Vec<f32> = x.chunks_exact(w).flat_map(|r| across.iter().map(|on| on.iter().map(|(i, k)| r[*i as usize] * k).sum::<f32>()).collect::<Vec<_>>()).collect();
    let half: Vec<f32> = down.iter().flat_map(|on| (0..hw).map(|x| on.iter().map(|(i, k)| wide[*i as usize * hw + x] * k).sum::<f32>()).collect::<Vec<_>>()).collect();
    let half = skydraw::blurred(&half, hw, sigma / 2.0);
    let (across, down) = ((0..w).map(|i| tiles::between(i, w, hw)).collect::<Vec<_>>(), (0..h).map(|i| tiles::between(i, h, hh)).collect::<Vec<_>>());
    let wide: Vec<f32> = half.chunks_exact(hw).flat_map(|r| across.iter().map(|on| on.iter().map(|(i, k)| r[*i as usize] * k).sum::<f32>()).collect::<Vec<_>>()).collect();
    down.iter().flat_map(|on| (0..w).map(|x| on.iter().map(|(i, k)| wide[*i as usize * w + x] * k).sum::<f32>()).collect::<Vec<_>>()).collect()
}

/// A premultiplied picture painted one coverage over another.
struct Paint(Vec<[f32; 4]>);

impl Paint {
    fn over(&mut self, i: usize, c: [f32; 3], k: f32) {
        let p = &mut self.0[i];
        (0..3).for_each(|j| p[j] = p[j] * (1.0 - k) + c[j] * k);
        p[3] += k - p[3] * k;
    }
}

/// What the desk is drawn with on every frame.
pub struct Draw<'a, 'c> {
    pub cx: &'a FrameFx<'c>,
    pub fx: &'a Fx,
    pub sheet: &'a Sheet,
}

impl Draw<'_, '_> {
    fn rim(&self) -> f64 {
        self.sheet.figure.edge.as_ref().map_or(0.0, |e| e.edge.width * self.cx.px)
    }

    fn shadow(&self) -> Option<PostShadow> {
        masked::shadow(self.cx, &self.sheet.figure.shadow)
    }

    pub fn figure(&self, g: i64) -> Result<Shape> {
        let c = self.cx.reads.cover(self.cx.figure_name(self.fx, 0)?, g)?;
        Ok(Shape { px: c.px.iter().map(|v| f32::from(*v) / 255.0).collect(), w: c.size[0] as usize, h: c.size[1] as usize })
    }

    fn whole(&self) -> [usize; 2] {
        self.cx.size.map(|n| n as usize)
    }

    fn frame_of(&self, t: f64) -> i64 {
        super::frame_of(t, self.cx.fps, self.cx.frame0)
    }

    /// The desk laid out and painted: once an output.
    pub fn lay_out(&self) -> Result<Desk> {
        let (cx, fx, sheet) = (self.cx, self.fx, self.sheet);
        let [w, h] = cx.wh();
        let paper = sheet.paper.as_ref().map(|p| self.paper(p)).transpose()?;
        let mut d = Desk { paper, centre: None, hollows: Vec::new(), left: None, blanks: Vec::new(), tapes: None, scribbles: Vec::new(),
                           doodles: Vec::new(), rim: Vec::new() };
        let mut taken: Option<Vec<f32>> = None;
        if !fx.objects.is_empty() {
            let m = self.figure(fx.f0)?;
            let map = cx.pose(fx, &sheet.figure.stand, fx.f0)?.unwrap_or(REST);
            let lies = if map == REST { m } else { m.carried(&map, self.whole()) }.grown(self.rim());
            d.centre = Some(carried(&map, cx.middle(fx)?));
            for (i, o) in sheet.hollows.iter().enumerate() {
                let g = self.frame_of(o.t);
                let map = self.hollow_map(o, g)?;
                d.hollows.extend(self.hollow(g, &map, o.sheen, o.dash, &format!("{i}"))?);
                d.blanks.extend(o.peel.clone().map(|p| (p, g, map)));
            }
            if let Some(p) = &sheet.peel {
                let g = self.frame_of(p.t);
                d.left = self.hollow(g, &sheet.figure_map(cx, fx, cx.t(g))?.0, 0.35, true, "left")?;
            }
            if sheet.slap.iter().any(|s| s.dust > 0.0) {
                let on: Vec<bool> = lies.px.iter().map(|v| *v >= 0.5).collect();
                let inside = |p: &[i32; 2]| p[0] > 0 && f64::from(p[0]) < w - 1.0 && p[1] > 0 && f64::from(p[1]) < h - 1.0;
                // OpenCV lists the outline it met last first
                let all = cv::outlines(&on, lies.w, lies.h).into_iter().rev().filter(|o| !o.1).flat_map(|o| o.0);
                d.rim = all.filter(inside).map(|p| p.map(f64::from)).collect();
            }
            taken = Some(lies.px);
        }
        self.scatter_all(&mut d, taken)?;
        Ok(d)
    }

    // -------------------------------------------------------------------------------------------- the paper
    /// The paper, larger than the frame by what it drifts: its file, its size and that margin.
    fn paper(&self, p: &Paper) -> Result<(String, [u32; 2], f64)> {
        let [fw, fh] = self.cx.wh();
        let drift = self.sheet.drift.as_ref().map_or((0.0, 0.0), |d| (d.amount, d.turn));
        let pad = (drift.0 * fh * 1.3 + drift.1.to_radians() * fw.hypot(fh) / 2.0).ceil() + 4.0;
        let (w, h) = (fw as usize + 2 * pad as usize, fh as usize + 2 * pad as usize);
        let px = fw.min(fh) / 1080.0;
        let k = p.scale;
        let mut rng = Rng::new([self.sheet.seed, 17]);
        let (base, light, shade, ink) = (f32s(p.color), f32s(p.light), f32s(p.shade), f32s(p.ink));
        let clouds: [Vec<f32>; 3] = [0.16, 0.045, 0.012].map(|s| field(&mut rng, w, h, s * fh * k));
        let mottle = (0.42 * p.mottle) as f32;
        let mut out: Vec<[f32; 3]> = (0..w * h).map(|i| {
            let m = ((0.62 * clouds[0][i] + 0.45 * clouds[1][i] + 0.22 * clouds[2][i]) * mottle).clamp(-1.0, 1.0);
            std::array::from_fn(|c| base[c] + (light[c] - base[c]) * m.max(0.0) + (shade[c] - base[c]) * (-m).max(0.0))
        }).collect();
        if p.fibres > 0.0 {
            let mut inks = [Plane::new(w, h), Plane::new(w, h)];
            let n = (p.fibres * 1100.0 * w as f64 * h as f64 / (1080.0 * 1920.0) / (k * k)) as usize;
            for i in 0..n {
                let mut at = [rng.uniform(0.0, w as f64), rng.uniform(0.0, h as f64)];
                let (mut a, step) = (rng.uniform(0.0, TAU), rng.uniform(2.5, 7.0) * px * k);
                let mut strand = vec![at.map(q16)];
                for _ in 0..6 {
                    a += rng.normal(0.0, 0.35);
                    at = [at[0] + step * a.cos(), at[1] + step * a.sin()];
                    strand.push(at.map(q16));
                }
                let plane = &mut inks[usize::from(i % 3 == 0)];
                plane.ink = rng.uniform(90.0, 255.0) as u8;
                plane.line(&strand, 1);
            }
            let soft = (0.45 * px * k).max(0.35);
            let [dark, lite] = inks.map(|p| skydraw::blurred(&shares(&p), w, soft));
            let f = p.fibres as f32;
            out.iter_mut().zip(dark.iter().zip(&lite)).for_each(|(o, (d, l))| (0..3).for_each(|c| {
                o[c] = o[c] + (shade[c] - o[c]) * (0.5 * d * f) + (1.0 - o[c]) * (0.45 * l * f);
            }));
        }
        if p.tooth > 0.0 {
            let relief = field(&mut rng, w, h, 1.8 * px * k);
            let at = |x: i64, y: i64| {
                let turn = |i: i64, n: usize| if i < 0 { -i } else if i >= n as i64 { 2 * n as i64 - 2 - i } else { i } as usize;
                relief[turn(y, h) * w + turn(x, w)]
            };
            let mut lit: Vec<f32> = (0..(w * h) as i64).map(|i| {
                let (x, y) = (i % w as i64, i / w as i64);
                let dx = at(x + 1, y - 1) - at(x - 1, y - 1) + 2.0 * (at(x + 1, y) - at(x - 1, y)) + at(x + 1, y + 1) - at(x - 1, y + 1);
                let dy = at(x - 1, y + 1) - at(x - 1, y - 1) + 2.0 * (at(x, y + 1) - at(x, y - 1)) + at(x + 1, y + 1) - at(x + 1, y - 1);
                dx * -0.6 + dy * -0.8
            }).collect();
            let s = spread_of(&lit).1 + 1e-6;
            lit.iter_mut().for_each(|v| *v /= s);
            let grain = field(&mut rng, w, h, 0.8 * px);
            let t = p.tooth as f32;
            out.iter_mut().zip(lit.iter().zip(&grain)).for_each(|(o, (l, g))| {
                let m = 1.0 + t * (0.0045 * l + 0.0035 * g);
                o.iter_mut().for_each(|c| *c *= m);
            });
        }
        if let Some(grid) = &p.grid {
            let mut g = Plane::new(w, h);
            let s = p.spacing * fh * k;
            let rows = np::arange(s / 2.0, h as f64, s);
            let cols = np::arange(s / 2.0, w as f64, s);
            let alpha = if grid == "dots" {
                let r = q16((1.6 * px * k).max(0.8));
                rows.iter().for_each(|y| cols.iter().for_each(|x| g.circle([q16(*x), q16(*y)], r)));
                0.16
            } else {
                let th = (rint(1.2 * px) as i64).max(1);
                let (right, foot) = ((w as i32 - 1) * 16, (h as i32 - 1) * 16);
                rows.iter().for_each(|y| g.line(&[[0, q16(*y)], [right, q16(*y)]], th));
                if grid == "squares" {
                    cols.iter().for_each(|x| g.line(&[[q16(*x), 0], [q16(*x), foot]], th));
                }
                0.11f32
            };
            out.iter_mut().zip(&g.data).for_each(|(o, v)| {
                let a = f32::from(*v) / 255.0 * alpha;
                (0..3).for_each(|c| o[c] += (ink[c] - o[c]) * a);
            });
        }
        let tag = format!("sheet-paper-{}-{:?}-{p:?}-{drift:?}", self.sheet.seed, self.cx.size);
        let px = out.into_iter().flat_map(|[r, g, b]| [r, g, b, 1.0]).collect();
        Ok((self.cx.put(format_args!("{tag}"), px)?, [w as u32, h as u32], pad))
    }

    // -------------------------------------------------------------------------------------------- the hollows
    /// The map that lays the figure of frame `g` as a hollow: where the sticker lay then, or by its own place and height;
    /// turned and mirrored about that point.
    fn hollow_map(&self, o: &Hollow, g: i64) -> Result<Affine> {
        let (cx, fx) = (self.cx, self.fx);
        let c = cx.reads.cover(cx.figure_name(fx, 0)?, g)?;
        let (Some(b), Some(mid)) = (super::run::bounds(&c, 128), super::run::centroid(&c)) else {
            bail!("fx {} (sheet): hollow at {} s: the figure is not in the frame there", fx.index, mk_base::pyjson::g(o.t));
        };
        let stand = &self.sheet.figure.stand;
        let pose = cx.pose(fx, stand, g)?;
        let (mut m, p);
        if o.at.is_none() && o.height.is_none() {
            m = pose.unwrap_or(REST);
            p = carried(&m, mid);
        } else {
            let a = match &stand.pivot {
                parts::Pivot::At(p) => cx.place(*p),
                parts::Pivot::Found(w) if w == "center" => mid,
                parts::Pivot::Found(_) => [(b[0] + b[2] - 1.0) / 2.0, b[3] - 0.5],
            };
            let s = match o.height {
                Some(h) => h * cx.wh()[1] / (b[3] - b[1]),
                None => cx.placing(fx, stand)?.map_or(1.0, |(m, _)| m[0][0].hypot(m[1][0])),
            };
            p = o.at.map_or_else(|| pose.map_or(a, |m| carried(&m, a)), |at| cx.place(at));
            m = placement(a, p, s);
        }
        if o.turn != 0.0 || o.mirror {
            m = compose(&tiles::placed(p, p, o.turn, 1.0, o.mirror), &m);
        }
        Ok(m)
    }

    /// The outline a sticker leaves: its rim with nothing inside but the paper, a soft shadow round it and in it, a faint
    /// gloss where the glue was and a dashed cut line inside.
    fn hollow(&self, g: i64, map: &Affine, sheen: f64, dash: bool, name: &str) -> Result<Option<Layer>> {
        const INSET: f64 = 3.0;
        let (px, sheet) = (self.cx.px, self.sheet);
        let cov = self.figure(g)?.carried(map, self.whole());
        let (edge, shadow) = (sheet.figure.edge.as_ref(), self.shadow());
        let reach = self.rim() + shadow.map_or(0.0, |s| s.offset[0].hypot(s.offset[1]) + 3.0 * s.blur);
        let Some([x0, y0, x1, y1]) = cov.area(reach.ceil() as usize + 2) else { return Ok(None) };
        let (w, h) = (x1 - x0, y1 - y0);
        let cov = Shape { px: (y0..y1).flat_map(|y| &cov.px[y * cov.w + x0..y * cov.w + x1]).copied().collect(), w, h };
        let ring = cov.grown(self.rim());
        let rim = Shape { px: ring.px.iter().zip(&cov.px).map(|(r, c)| (r - c).clamp(0.0, 1.0)).collect(), w, h };
        let paper = sheet.paper.as_ref();
        let light = f32s(paper.map_or(WHITE, |p| p.light));
        let ink = f32s(paper.map_or([0.34, 0.32, 0.47], |p| p.ink));
        let mut out = Paint(vec![[0.0; 4]; w * h]);
        if let Some(s) = shadow.filter(|s| s.alpha > 0.0) {
            for (i, k) in rim.cast(s.offset, s.blur).into_iter().enumerate() {
                out.over(i, s.color, s.alpha as f32 * k * (1.0 - rim.px[i]));
            }
        }
        if sheen > 0.0 {
            let period = (0.9 * w.max(h) as f64).max(8.0) as f32;
            for i in 0..w * h {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let band = 0.5 + 0.5 * (TAU as f32 * (x * 0.8 + y * 0.6) / period).cos();
                out.over(i, light, sheen as f32 * cov.px[i] * (0.18 + 0.5 * band.powi(3)));
            }
        }
        if dash {
            for (i, d) in dashes(&cov, INSET * px, px).into_iter().enumerate() {
                out.over(i, ink, 0.42 * d * cov.px[i]);
            }
        }
        if let Some(e) = edge {
            let c = f32s(e.edge.color);
            rim.px.iter().enumerate().for_each(|(i, k)| out.over(i, c, *k));
        }
        let tag = format!("sheet-hollow-{}-{:?}-{:?}-{name}-{:?}", self.fx.index, self.cx.size, map, (ink, light, sheen, dash, edge, shadow.map(|s| s.color)));
        Ok(Some(self.layer(tag, out, [w, h], [x0 as f64, y0 as f64])?))
    }

    fn layer(&self, tag: String, p: Paint, size: [usize; 2], at: P2) -> Result<Layer> {
        let rgba = self.cx.put(format_args!("{tag}"), p.0.into_flattened())?;
        Ok(Layer { tile: Tile { rgba, ring: None, size: size.map(|n| n as u32), anchor: [0.0; 2], face: None }, at })
    }

    /// Where on `frame` the point is seen by which a hollow's blank sticker (None: the figure's own) is pulled off: px.
    pub fn gripped(&self, hollow: Option<usize>, frame: i64) -> Result<P2> {
        let (cx, fx, sheet) = (self.cx, self.fx, self.sheet);
        let peel = match hollow {
            None => sheet.peel.as_ref(),
            Some(i) => sheet.hollows.get(i).and_then(|h| h.peel.as_ref()).map(|b| &b.peel),
        };
        let kept = if let super::run::Film::Any(k) = cx.film(fx) { k.downcast_ref::<super::sheet::Kept>() } else { None };
        let (Some(peel), Some(kept)) = (peel, kept) else { bail!("{}: nothing comes off it", fx.what()) };
        let n = normal(&peel.corner);
        let known = || kept.grips.lock().unwrap_or_else(|e| e.into_inner());
        let had = known().get(&hollow).copied();
        let grip = match had {
            Some(p) => p,
            None => {
                let (g, map) = match hollow {
                    None => {
                        let g = self.frame_of(peel.t);
                        (g, sheet.figure_map(cx, fx, cx.t(g))?.0)
                    }
                    Some(i) => {
                        let g = self.frame_of(sheet.hollows[i].t);
                        (g, self.hollow_map(&sheet.hollows[i], g)?)
                    }
                };
                let cov = self.figure(g)?.carried(&map, self.whole()).grown(self.rim());
                let on = cov.px.iter().enumerate().filter(|(_, v)| **v >= 0.5).map(|(i, _)| [(i % cov.w) as f64, (i / cov.w) as f64]);
                let along = |p: &P2| p[0] * n[0] + p[1] * n[1];
                let p = on.reduce(|a, b| if along(&b) > along(&a) { b } else { a })
                    .ok_or_else(|| anyhow!("fx {} (sheet): the sticker is not in the frame when its peel begins", fx.index))?;
                known().insert(hollow, p);
                p
            }
        };
        let t = cx.t(frame);
        Ok(self.pull(peel, peel.through(t).unwrap_or(0.0)).gripped(carried(&sheet.desk(cx, t), grip), cx.wh()))
    }

    // -------------------------------------------------------------------------------------------- the furniture
    /// The doodles, the pen's marks and the tapes put where there is room: clear of the figure, the hollows and each other.
    fn scatter_all(&self, d: &mut Desk, taken: Option<Vec<f32>>) -> Result<()> {
        let sheet = self.sheet;
        let (dd, sc, tp) = (sheet.doodles.as_ref(), sheet.scribbles.as_ref(), sheet.tapes.as_ref());
        if dd.is_none_or(|d| d.count == 0) && sc.is_none() && tp.is_none() {
            return Ok(());
        }
        let [w, h] = self.cx.wh();
        let [wide, high] = self.whole();
        let mut taken = taken.unwrap_or_else(|| vec![0.0; wide * high]);
        for o in &sheet.hollows {
            let g = self.frame_of(o.t);
            let on = self.figure(g)?.carried(&self.hollow_map(o, g)?, self.whole()).grown(self.rim());
            taken.iter_mut().zip(&on.px).for_each(|(t, v)| *t = t.max(f32::from(u8::from(*v >= 0.5))));
        }
        let far = tiles::distance(&taken, wide);
        let away = |p: P2| {
            let x = (rint(p[0] * h - 0.5) as i64).clamp(0, wide as i64 - 1) as usize;
            let y = (rint(p[1] * h - 0.5) as i64).clamp(0, high as i64 - 1) as usize;
            f64::from(far[y * wide + x]) / h
        };
        let aspect = w / h;
        let centre = d.centre.map_or([0.5; 2], |c| [(c[0] + 0.5) / w, (c[1] + 0.5) / h]);
        let mut clear = dd.map_or_else(Vec::new, |d| d.clear.clone());
        let area = dd.map_or([0.03, 0.03, 0.97, 0.97], |d| d.area);
        if let Some(dd) = dd {
            d.doodles = lie(dd, sheet.seed, self.rim() / h, aspect, area, &mut clear, centre, &away);
        }
        if let Some(sc) = sc.filter(|s| s.count > 0) {
            let got = scatter(&vec![0.6 * sc.size; sc.count], aspect, area, &clear, 0.004, sheet.seed * 7919 + sc.seed, &away);
            let mut rng = Rng::new([sheet.seed, sc.seed, 29]);
            for (j, at) in got.into_iter().enumerate() {
                let Some(at) = at else { continue };
                let ink = sc.inks[rng.integers(0, sc.inks.len() as i64) as usize];
                d.scribbles.push(Scribble { at, shape: sc.shapes[j % sc.shapes.len()].clone(), ink, angle: rng.uniform(-25.0, 25.0),
                                            size: sc.size * rng.uniform(0.75, 1.3) });
            }
        }
        if let Some(tp) = tp.filter(|t| t.count > 0) {
            d.tapes = self.tapes(tp, &tape_places(tp, aspect, sheet.seed, &away))?;
        }
        Ok(())
    }

    /// The strips of tape as one picture the size of the frame: each its colour lightened and patterned, its ends torn, the
    /// paper showing through, a soft shadow under it.
    fn tapes(&self, tapes: &Tapes, places: &[Strip]) -> Result<Option<Layer>> {
        let ([w, h], [wide, high]) = (self.cx.wh(), self.whole());
        let px = self.cx.px;
        let mut out = Paint(vec![[0.0; 4]; wide * high]);
        for (k, tp) in places.iter().enumerate() {
            const ENDS: usize = 7;
            let mut rng = Rng::new([self.sheet.seed, tapes.seed, k as i64, 31]);
            let (long, broad) = (tp.length * h, tp.width * h);
            let (s, c) = tp.angle.to_radians().sin_cos();
            let (u, v) = ([c, -s], [s, c]);
            let mid = [tp.at[0] * w - 0.5, tp.at[1] * h - 0.5];
            // across one end and back across the other
            let mut end = |far: f64| -> Vec<P2> {
                (0..ENDS).map(|i| [far * long / 2.0 + rng.uniform(-0.05, 0.05) * broad, far * (broad / 2.0 - broad * i as f64 / (ENDS - 1) as f64)]).collect()
            };
            let (near, far) = (end(-1.0), end(1.0));
            let torn = near.into_iter().enumerate().chain(far.into_iter().enumerate())
                .map(|(i, [a, q])| [a + if i % 2 == 1 { 0.06 * broad } else { -0.06 * broad }, q]);
            let poly: Vec<[i32; 2]> = torn.map(|[a, q]| [0, 1].map(|i| q16(mid[i] + a * u[i] + q * v[i]))).collect();
            let mut mask = Plane::new(wide, high);
            mask.fill(&poly);
            let m = Shape { px: shares(&mask), w: wide, h: high };
            let Some([x0, y0, x1, y1]) = m.area(2) else { continue };
            let (bw, bh) = (x1 - x0, y1 - y0);
            let m = Shape { px: (y0..y1).flat_map(|y| &m.px[y * wide + x0..y * wide + x1]).copied().collect(), w: bw, h: bh };
            let step = (broad / 3.0) as f32;
            let col = f32s(tapes.colors[tp.color]);
            let light = col.map(|c| c + (1.0 - c) * 0.55);
            let shadow = self.shadow().filter(|s| s.alpha > 0.0);
            let cast = shadow.map(|s| (s, m.cast(s.offset.map(|v| 0.5 * v), (s.blur * 0.7).max(px))));
            for i in 0..bw * bh {
                let (x, y) = (((x0 + i % bw) as f64 - mid[0]) as f32, ((y0 + i / bw) as f64 - mid[1]) as f32);
                let (su, sv) = (x * u[0] as f32 + y * u[1] as f32, x * v[0] as f32 + y * v[1] as f32);
                let part = |v: f32| v.rem_euclid(1.0);
                let ink = match tp.pattern.as_str() {
                    "stripes" => f32::from(u8::from(part((su + sv) / step) < 0.45)),
                    "dots" => {
                        let gu = part(su / step + 0.5) - 0.5;
                        let gv = part(sv / step + 0.5 * (su / step + 0.5).floor()) - 0.5;
                        ((0.22 - gu.hypot(gv)) * step + 0.5).clamp(0.0, 1.0)
                    }
                    _ => 0.5 * f32::from(u8::from(part(su / step) < 0.5)) + 0.5 * f32::from(u8::from(part(sv / step) < 0.5)),
                };
                let mm = m.px[i] * tapes.alpha as f32;
                let at = (y0 + i / bw) * wide + x0 + i % bw;
                if let Some((s, cast)) = &cast {
                    out.over(at, s.color, 0.6 * s.alpha as f32 * cast[i] * (1.0 - mm));
                }
                out.over(at, std::array::from_fn(|c| light[c] + (col[c] - light[c]) * ink), mm);
            }
        }
        if out.0.iter().all(|p| p[3] == 0.0) {
            return Ok(None);
        }
        let tag = format!("sheet-tapes-{}-{:?}-{tapes:?}-{:?}", self.fx.index, self.cx.size, self.shadow().map(|s| s.color));
        self.layer(tag, out, [wide, high], [0.0; 2]).map(Some)
    }

    // -------------------------------------------------------------------------------------------- on a frame
    /// All of the desk under the figure's sticker on `frame`.
    pub fn draw(&self, desk: &Desk, frame: i64, out: &mut Vec<Op>) -> Result<()> {
        let (cx, sheet) = (self.cx, self.sheet);
        let t = cx.t(frame);
        let map = sheet.desk(cx, t);
        if let Some((file, size, pad)) = &desk.paper {
            self.ground(file, *size, *pad, &map, out);
        }
        self.marks(desk, t, frame, &map, out)?;
        let layers: Vec<&Layer> = desk.hollows.iter().chain(&desk.tapes).collect();
        self.lay(&layers, &map, out);
        for (b, g, m) in &desk.blanks {
            self.blank(b, *g, &compose(&map, m), t, out)?;
        }
        if sheet.peel.as_ref().is_some_and(|p| t >= p.t) {
            self.lay(&desk.left.iter().collect::<Vec<_>>(), &map, out);
        }
        self.doodles(desk, t, &map, out)?;
        self.dust(desk, t, frame, &map, out)
    }

    /// The paper drifting under the camera, in the lamp's light, darker toward the corner far from it.
    fn ground(&self, file: &str, size: [u32; 2], pad: f64, map: &Affine, out: &mut Vec<Op>) {
        let [w, h] = self.cx.wh();
        let m = compose(map, &[[1.0, 0.0, -pad], [0.0, 1.0, -pad]]);
        let long = w.max(h);
        let far = |x: f64, y: f64| (x / long - 0.22 * w / long).hypot(y / long - 0.12 * h / long);
        let most = [(0.0, 0.0), (w - 1.0, 0.0), (0.0, h - 1.0), (w - 1.0, h - 1.0)].map(|(x, y)| far(x, y)).into_iter().fold(0.0, f64::max);
        let lamp = self.sheet.paper.as_ref().map_or(0.0, |p| p.lamp);
        let values = [("long", long), ("cx", 0.22 * w / long), ("cy", 0.12 * h / long), ("most", most), ("lamp", lamp)];
        out.push(Op::Recipe(Recipe {
            of: None,
            files: vec![File::Floats(file.to_owned(), size)],
            steps: vec![
                Step::Read { file: 0, to: "paper".into() },
                Step::Warp { from: "paper".into(), to: "out".into(), size: None, m: [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]], past: Past::Mirror },
                Step::Formula { to: "out".into(), size: None, area: None, reads: Vec::new(), values: values.map(|(n, v)| (n.into(), v as f32)).to_vec(),
                                code: "let q = vec2<f32>(p) / long - vec2<f32>(cx, cy);
                                       return vec4<f32>(old.xyz * (1.0 - lamp * pow(length(q) / most, 1.6)), 1.0);".into() },
            ],
        }));
    }

    fn lay(&self, layers: &[&Layer], map: &Affine, out: &mut Vec<Op>) {
        let (mut tiles, mut stickers) = (Vec::new(), Vec::new());
        for l in layers {
            let m = compose(map, &[[1.0, 0.0, l.at[0]], [0.0, 1.0, l.at[1]]]);
            let Some((area, warp)) = tiles::laid(self.cx, l.tile.size, &m, None) else { continue };
            stickers.push(Laid { tile: Some(tiles.len()), area, warp: Some(warp), opacity: 1.0, inks: Vec::new() });
            tiles.push(l.tile.file());
        }
        if !stickers.is_empty() {
            out.push(Op::Mandala(Mandala { back: Back::Picture, figure: None, pose: None, tiles, stickers, edge: None, shadow: None, strength: 1.0 }));
        }
    }

    /// The pen's marks, drawn anew so many times a second by a hand that wobbles.
    fn marks(&self, desk: &Desk, t: f64, frame: i64, map: &Affine, out: &mut Vec<Op>) -> Result<()> {
        let Some(sc) = self.sheet.scribbles.as_ref().filter(|_| !desk.scribbles.is_empty()) else { return Ok(()) };
        let step = if sc.fps > 0.0 { (t * sc.fps).floor() as i64 } else { 0 };
        let width = sc.width * self.cx.px;
        let pad = width.trunc() + 3.0;
        let mut covers = Vec::new();
        for (j, it) in desk.scribbles.iter().enumerate() {
            let lines = pen_lines(&it.shape);
            let n = lines.iter().map(Vec::len).sum::<usize>();
            let shake = Rng::new([self.sheet.seed, sc.seed, j as i64, step]).normals(0.0, sc.wobble * self.cx.px, 2 * n);
            let shake: Vec<P2> = if n >= 5 {
                let at = |i: i64, c: usize| {
                    let i = if i < 0 { -i } else if i >= n as i64 { 2 * n as i64 - 2 - i } else { i };
                    shake[2 * i as usize + c]
                };
                (0..n as i64).map(|i| [0, 1].map(|c| 0.375 * at(i, c) + 0.25 * (at(i - 1, c) + at(i + 1, c)) + 0.0625 * (at(i - 2, c) + at(i + 2, c)))).collect()
            } else {
                shake.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect()
            };
            let at = carried(map, self.cx.place(it.at));
            let (s, c) = (it.angle + turn_of(map)).to_radians().sin_cos();
            let size = it.size * self.cx.wh()[1];
            let mut shake = shake.into_iter();
            let lines: Vec<Vec<P2>> = lines.into_iter().map(|l| l.into_iter().zip(shake.by_ref())
                .map(|([x, y], k)| [(x * c + y * s) * size + at[0] + k[0], (-x * s + y * c) * size + at[1] + k[1]]).collect()).collect();
            let all = || lines.iter().flatten();
            let lo = [0, 1].map(|i| (all().map(|p| p[i]).fold(f64::MAX, f64::min) - pad).max(0.0) as i64);
            let hi = [0, 1].map(|i| (all().map(|p| p[i]).fold(f64::MIN, f64::max) + pad).min(self.cx.size[i].into()) as i64);
            if hi[0] <= lo[0] || hi[1] <= lo[1] {
                continue;
            }
            let area = [0, 1].map(|i| (hi[i] - lo[i]) as usize);
            let mut m = Plane::new(area[0], area[1]);
            for l in &lines {
                m.line(&l.iter().map(|p| [0, 1].map(|i| q16(p[i] - lo[i] as f64))).collect::<Vec<_>>(), (rint(width) as i64).max(1));
            }
            covers.push(Cover { size: area, px: shares(&m), at: lo, color: it.ink, alpha: 0.9 });
        }
        if !covers.is_empty() {
            let inks = lettering::inks(self.cx, format_args!("sheet-marks-{}-{frame}", self.fx.index), covers)?;
            let sticker = Laid { tile: None, area: [0; 4], warp: None, opacity: 1.0, inks };
            out.push(Op::Mandala(Mandala { back: Back::Picture, figure: None, pose: None, tiles: Vec::new(), stickers: vec![sticker], edge: None, shadow: None, strength: 1.0 }));
        }
        Ok(())
    }

    /// How a peel `u` of its time through takes a sticker off.
    pub fn pull(&self, p: &Peel, u: f64) -> Pull {
        let s = self.shadow();
        Pull { normal: normal(&p.corner), u, radius: p.radius * self.short(), back: f32s(p.back), ink: s.map_or([0.0; 3], |s| s.color),
               shadow: s.map_or(0.0, |s| (1.5 * s.alpha).min(1.0)), own: false }
    }

    fn short(&self) -> f64 {
        self.cx.size[0].min(self.cx.size[1]).into()
    }

    /// The blank sticker that lies in a hollow until it is peeled off, paling meanwhile.
    fn blank(&self, b: &Blank, g: i64, map: &Affine, t: f64, out: &mut Vec<Op>) -> Result<()> {
        const PALE: f64 = 0.8;
        if t >= b.peel.t + b.peel.dur {
            return Ok(());
        }
        let mut color = b.color;
        if let Some([from, to]) = b.fade {
            let light = self.sheet.paper.as_ref().map_or(WHITE, |p| p.light);
            let k = PALE * ((t - from) / (to - from)).clamp(0.0, 1.0);
            color = std::array::from_fn(|i| color[i] + (light[i] - color[i]) * k);
        }
        let pull = b.peel.through(t).map(|u| self.pull(&b.peel, u));
        out.push(Op::Sheet(post::Sheet {
            figure: mkr_post::fx::figure::Cutout { layer: self.cx.figure(self.fx, 0, g)?, plate: None, warp: Some(collage::warp(map, self.cx.size)) },
            edge: masked::edge(self.cx, &self.sheet.figure.edge.as_ref().map(|e| e.edge.clone())),
            bare: None,
            shadow: self.shadow().filter(|_| pull.is_none()),
            strength: 1.0,
            zaps: None,
            kept: None,
            fill: Some(f32s(color)),
            pull,
        }));
        Ok(())
    }

    /// The doodles, the highest lifted last; one that moves fast is smeared over the shutter.
    fn doodles(&self, desk: &Desk, t: f64, map: &Affine, out: &mut Vec<Op>) -> Result<()> {
        let Some(dd) = &self.sheet.doodles else { return Ok(()) };
        let super::run::Film::Any(kept) = self.cx.film(self.fx) else { return Ok(()) };
        let Some(kept) = kept.downcast_ref::<super::sheet::Kept>() else { return Ok(()) };
        self.group(dd, &desk.doodles, &kept.hops, None, t, map, out)
    }

    /// The doodles `all` of a group that hops on the seconds `hops`. Their places are shares of the frame, or of a table of
    /// `space` px that `map` zooms into it: each is then cut at about the size it is seen at.
    #[allow(clippy::too_many_arguments)]
    pub fn group(&self, dd: &Doodles, all: &[Doodle], hops: &[f64], space: Option<P2>, t: f64, map: &Affine, out: &mut Vec<Op>) -> Result<()> {
        const SAMPLES: f64 = 16.0;
        let [w, h] = space.unwrap_or(self.cx.wh());
        let z = space.map_or(1.0, |_| map[0][0].hypot(map[1][0]));
        let state = |d: &Doodle, t: f64| d.at(dd, hops, t);
        let mut drawn: Vec<(&Doodle, Stood)> = all.iter().filter_map(|d| state(d, t).map(|s| (d, s))).collect();
        drawn.sort_by(|a, b| a.1.lift.total_cmp(&b.1.lift));
        let (dt, turn) = (1.0 / self.cx.fps, turn_of(map));
        let (mut tiles, mut thrown) = (Vec::new(), Vec::new());
        for (d, s) in drawn {
            let size = dd.size * d.size * h * z;
            let mut cut = (size, 1.0);
            if space.is_some() {
                if !near(carried(map, [s.at[0] * w - 0.5, s.at[1] * h - 0.5]), size * (1.0 + s.scale), self.cx.wh()) {
                    continue;
                }
                cut = step_up(size);
            }
            let own = &dd.own[&d.shape];
            let main = *parts::pick(dd.colors.as_ref().unwrap_or(&own.2), d.color);
            let accent = if own.0 == main { own.1 } else { own.0 };
            let tl = tiles::sticker(self.cx, &d.shape, [main, accent, dd.ink], rint(cut.0), self.rim(), true)?;
            let moment = |s: &Stood, shadow: bool| Moment {
                at: carried(map, [s.at[0] * w - 0.5, s.at[1] * h - 0.5]),
                angle: s.angle + turn,
                scale: s.squash.map(|v| cut.1 * s.scale * v),
                shade: 1.0,
                over: false,
                shadow: self.shadow().filter(|_| shadow).map(|k| lifted(k, s.lift)),
            };
            let mut moments = vec![moment(&s, s.off.is_none())];
            let mut pull = None;
            if let (Some(u), Some(p)) = (s.off, &dd.peel) {
                let m = &moments[0];
                // pinched on the side away from the nearest edge of the frame
                let mid = self.middle_of(&tl, m);
                let corner = p.corner.clone().unwrap_or_else(|| {
                    format!("{}-{}", if mid[1] < 0.5 { "bottom" } else { "top" }, if mid[0] < 0.5 { "right" } else { "left" })
                });
                let back = self.sheet.peel.as_ref().map(|p| p.back).or(self.sheet.paper.as_ref().map(|p| p.light)).unwrap_or(WHITE);
                let of = Peel { t: 0.0, dur: p.dur, corner, radius: 0.0, back };
                pull = Some(Pull { radius: p.radius * size, own: true, ..self.pull(&of, u) });
            } else {
                let (a, b) = (state(d, t - 0.5 * dt), state(d, t + 0.5 * dt));
                if let (Some(a), Some(b)) = (a, b) {
                    let far = ((b.at[0] - a.at[0]) * w).hypot((b.at[1] - a.at[1]) * h) * z + (b.angle - a.angle).abs().to_radians() * size / 2.0;
                    let n = (far / (4.0 * self.cx.px)).ceil().clamp(1.0, SAMPLES);
                    if n > 1.0 {
                        moments = (0..n as usize).filter_map(|i| state(d, t + ((i as f64 + 0.5) / n - 0.5) * dt)).map(|s| moment(&s, true)).collect();
                    }
                }
            }
            thrown.push(Thrown { tile: tiles.len(), moments, pull });
            tiles.push(FlungTile { rgba: tl.rgba, ring: tl.ring, size: tl.size, anchor: tl.anchor });
        }
        if !thrown.is_empty() {
            let edge = self.sheet.figure.edge.as_ref().map(|e| f32s(e.edge.color));
            out.push(Op::Fling(fling::Fling { tiles, thrown, edge, s: 1.0 }));
        }
        Ok(())
    }

    /// The middle of the box a tile covers as it is laid, frame shares.
    fn middle_of(&self, t: &Tile, m: &Moment) -> P2 {
        let (s, c) = m.angle.to_radians().sin_cos();
        let [sx, sy] = m.scale;
        let a = [[sx * c, sx * s], [-sy * s, sy * c]];
        let [w, h] = t.size.map(f64::from);
        let round: Vec<P2> = [[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]].iter()
            .map(|p| [0, 1].map(|i| m.at[i] + a[i][0] * (p[0] - t.anchor[0]) + a[i][1] * (p[1] - t.anchor[1]))).collect();
        let size = self.cx.wh();
        super::run::around(&round, self.cx.size, 0.0).map_or([0.5; 2], |b| [(f64::from(b[0]) + f64::from(b[2])) / 2.0 / size[0], (f64::from(b[1]) + f64::from(b[3])) / 2.0 / size[1]])
    }

    /// The specks of paper a slap throws up from round the sticker, each over its own little shadow.
    fn dust(&self, desk: &Desk, t: f64, frame: i64, map: &Affine, out: &mut Vec<Op>) -> Result<()> {
        const LIFE: f64 = super::sheet::DUST_LIFE;
        const SLOWS: f64 = 0.11;
        let (Some(centre), [w, h]) = (desk.centre.filter(|_| !desk.rim.is_empty()), self.cx.wh()) else { return Ok(()) };
        let paper = self.sheet.paper.as_ref();
        let (ink, shade) = (paper.map_or([0.34, 0.32, 0.47], |p| p.ink), paper.map_or([0.95, 0.91, 0.88], |p| p.shade));
        let dusk: Rgb = std::array::from_fn(|i| shade[i] * 0.6 + ink[i] * 0.4);
        for (k, sl) in self.sheet.slap.iter().enumerate() {
            let age = t - sl.t;
            if sl.dust <= 0.0 || !(0.0..LIFE).contains(&age) {
                continue;
            }
            let n = sl.dust as usize;
            let mut rng = Rng::new([self.sheet.seed, k as i64, 23]);
            let from: Vec<P2> = rng.integers_n(0, desk.rim.len() as i64, n).into_iter().map(|i| desk.rim[i as usize]).collect();
            let turn = rng.normals(0.0, 0.45, n);
            let speed = rng.uniforms(0.15, 0.9, n);
            let radius = rng.uniforms(1.8, 6.0, n);
            let kind = rng.randoms(n);
            let fade = (1.0 - age / LIFE).powf(1.5);
            let under = 1.6 * self.cx.px;
            let specks: Vec<(P2, i32)> = (0..n).map(|i| {
                let a = (from[i][1] - centre[1]).atan2(from[i][0] - centre[0]) + turn[i];
                let far = speed[i] * h * SLOWS * (1.0 - (-age / SLOWS).exp());
                (carried(map, [from[i][0] + a.cos() * far, from[i][1] + a.sin() * far]), q16(radius[i] * self.cx.px))
            }).collect();
            for layer in 0..2 {
                let seen: Vec<(P2, i32, Rgb, f64)> = specks.iter().zip(&kind)
                    .filter(|((p, _), _)| (-10.0..w + 10.0).contains(&p[0]) && (-10.0..h + 10.0).contains(&p[1]))
                    .map(|(&(p, r), &kind)| {
                        if layer == 0 {
                            return ([p[0] + under, p[1] + 1.5 * under], r, ink, 0.3 * fade);
                        }
                        (p, r, if kind < 0.55 { WHITE } else if kind < 0.9 { dusk } else { ink }, fade * if kind < 0.9 { 1.0 } else { 0.5 })
                    }).collect();
                let reach = seen.iter().map(|s| f64::from(s.1) / 16.0).fold(0.0, f64::max) + 2.0;
                let Some([x0, y0, x1, y1]) = super::run::around(&seen.iter().map(|s| s.0).collect::<Vec<_>>(), self.cx.size, reach) else { continue };
                let (bw, bh) = ((x1 - x0) as usize, (y1 - y0) as usize);
                let mut planes: [Plane; 4] = std::array::from_fn(|_| Plane::new(bw, bh));
                for (p, r, c, a) in &seen {
                    let at = [q16(p[0]) - (x0 * 16) as i32, q16(p[1]) - (y0 * 16) as i32];
                    for (plane, v) in planes.iter_mut().zip([c[0], c[1], c[2], *a]) {
                        plane.ink = rint(v * 255.0) as u8;
                        plane.circle(at, *r);
                    }
                }
                let px = Paint((0..bw * bh).map(|i| {
                    let [r, g, b, a] = [0, 1, 2, 3].map(|c| f32::from(planes[c].data[i]) / 255.0);
                    [r * a, g * a, b * a, a]
                }).collect());
                let l = self.layer(format!("sheet-dust-{}-{frame}-{k}-{layer}", self.fx.index), px, [bw, bh], [x0.into(), y0.into()])?;
                self.lay(&[&l], &REST, out);
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------ doodles
/// How a doodle is: where (frame shares), turned, how large, squashed across and down, how high, how far off the paper.
struct Stood {
    at: P2,
    angle: f64,
    scale: f64,
    squash: P2,
    lift: f64,
    off: Option<f64>,
}

impl Doodle {
    /// How it is at `t`; None: it is not there.
    fn at(&self, dd: &Doodles, hops: &[f64], t: f64) -> Option<Stood> {
        const LANDS: f64 = 0.78;
        const BOUNCE: f64 = 0.16;
        const WOBBLES: f64 = 0.35;
        let mut s = Stood { at: self.at, angle: self.angle, scale: 1.0, squash: [1.0; 2], lift: 0.0, off: None };
        let squashed = |q: f64| [1.0 / (1.0 - q), 1.0 - q];
        if let (Some(from), Some(p)) = (self.off.filter(|o| t >= *o), &dd.peel) {
            s.off = Some((t - from) / p.dur);
            return (t < from + p.dur).then_some(s);
        }
        if let Some(k) = &self.slap {
            if t < k.t - k.drop {
                return None;
            }
            if t < k.t + k.settle {
                let q = slapped(std::slice::from_ref(k), t);
                (s.scale, s.squash, s.lift) = (q.scale, [q.across, q.down], q.lift);
                return Some(s);
            }
        }
        let mut land: Option<f64> = None;
        if let Some(j) = &dd.jump {
            let from = j.t + self.wave * j.stagger;
            if t < from {
                return None;
            }
            let u = (t - from) / j.dur;
            if u < 1.0 {
                let a = (u / LANDS).min(1.0);
                let e = 1.0 - (1.0 - a).powf(2.2);
                s.at = [0, 1].map(|i| self.from[i] + (self.at[i] - self.from[i]) * e);
                let z = if u < LANDS { (PI * a).sin() } else { BOUNCE * (PI * (u - LANDS) / (1.0 - LANDS)).sin() };
                s.lift = j.height * z;
                s.angle = self.angle + j.spin * self.spin * (1.0 - e);
                s.scale = 1.0 + 0.6 * s.lift;
                if u > LANDS {
                    s.squash = squashed(spring((u - LANDS) * j.dur, LAND[0], LAND[1]));
                }
                return Some(s);
            }
            land = Some(t - (from + j.dur));
        }
        let mut wobble = 0.0;
        if let Some(h) = &dd.hop
            && let Some(k) = hops.iter().rposition(|x| t >= x - h.dur + self.wave * h.ripple)
        {
            let from = hops[k] - h.dur + self.wave * h.ripple;
            let u = (t - from) / h.dur;
            let way = if k % 2 == 0 { self.twist } else { -self.twist };
            if u < 1.0 {
                let z = (PI * u).sin();
                s.lift = h.height * z;
                s.scale = 1.0 + 0.6 * s.lift;
                s.angle = self.angle + 7.0 * way * z;
                return Some(s);
            }
            let after = t - (from + h.dur);
            if land.is_none_or(|l| after < l) {
                land = Some(after);
                wobble = 4.0 * way * spring(after, 1.0, WOBBLES);
            }
        }
        if let Some(l) = land.filter(|l| *l > 0.0 && *l < LAND[1]) {
            s.squash = squashed(spring(l, LAND[0], LAND[1]));
        }
        s.angle += wobble;
        Some(s)
    }
}

/// The doodles of a group dealt and laid out, those that found room: in `area` of a picture `aspect` times as wide as high,
/// clear of the boxes `clear` (each its own box more) and of what lies `away`, their rims `rim` heights wide.
#[allow(clippy::too_many_arguments)]
pub fn lie(dd: &Doodles, seed: i64, rim: f64, aspect: f64, area: [f64; 4], clear: &mut Vec<[f64; 4]>, centre: P2, away: &dyn Fn(P2) -> f64) -> Vec<Doodle> {
    if dd.count == 0 {
        return Vec::new();
    }
    let deal = deal(dd, seed);
    let radii: Vec<f64> = deal.iter().map(|d| 0.62 * dd.size * d.size + rim).collect();
    let places = scatter(&radii, aspect, area, clear, dd.gap, seed * 1009 + dd.seed, away);
    let far = |at: &P2| (at[0] - centre[0]).hypot(at[1] - centre[1]);
    let all = places.iter().flatten().map(far);
    let (lo, hi) = all.fold((f64::MAX, f64::MIN), |m, v| (m.0.min(v), m.1.max(v)));
    // the seconds they come off on and are slapped on, dealt to those that found room
    let found: Vec<usize> = (0..deal.len()).filter(|i| places[*i].is_some()).collect();
    let mut order = found.clone();
    if let Some(p) = &dd.peel {
        match p.order.as_str() {
            "shuffle" => order = Rng::new([seed, dd.seed, 9]).permutation(found.len()).into_iter().map(|i| found[i]).collect(),
            "near" | "far" => {
                let by = |i: &usize| places[*i].as_ref().map_or(0.0, far);
                order.sort_by(|a, b| if p.order == "near" { by(a).total_cmp(&by(b)) } else { by(b).total_cmp(&by(a)) });
            }
            _ => {}
        }
    }
    let from = match dd.jump.as_ref().map(|j| &j.from) {
        Some(From::At(p)) => *p,
        _ => centre,
    };
    let mut out = Vec::with_capacity(found.len());
    for (j, (mut o, at)) in deal.into_iter().zip(&places).enumerate() {
        let Some(at) = at else { continue };
        (o.at, o.from) = (*at, from);
        o.wave = if hi <= lo { 0.0 } else { (far(at) - lo) / (hi - lo) };
        o.off = dd.peel.as_ref().and_then(|p| p.times.get(order.iter().position(|i| *i == j)?).copied());
        o.slap = dd.slap.as_ref().and_then(|s| {
            let t = *s.times.get(found.iter().position(|i| *i == j)?)?;
            Some(Slap { t, size: s.size, drop: s.drop, squash: s.squash, settle: s.settle, dust: 0.0 })
        });
        let r = radii[j];
        clear.push([at[0] - r / aspect, at[1] - r, at[0] + r / aspect, at[1] + r]);
        out.push(o);
    }
    out
}

/// Whether something at `p` that reaches `reach` px round it can show in a picture of `size`.
pub fn near(p: P2, reach: f64, size: P2) -> bool {
    (0..2).all(|i| -reach < p[i] && p[i] < size[i] + reach)
}

/// The size a tile seen `size` px large is cut at, and the scale it is laid at.
pub fn step_up(size: f64) -> (f64, f64) {
    const STEP: f64 = 1.25;
    let cut = STEP.powf((size.max(2.0).ln() / STEP.ln()).ceil());
    (cut, size / cut)
}

/// What each doodle is: its shapes dealt shuffled, every one before any comes again.
fn deal(d: &Doodles, seed: i64) -> Vec<Doodle> {
    let mut rng = Rng::new([seed, d.seed, 3]);
    let mut shapes = Vec::new();
    while shapes.len() < d.count {
        shapes.extend(rng.permutation(d.shapes.len()));
    }
    let colors = rng.permutation(12 * d.count + 1);
    (0..d.count).map(|j| {
        let size = 1.0 + d.vary * rng.uniform(-1.0, 1.0);
        let angle = d.tilt * rng.uniform(-1.0, 1.0);
        let spin = rng.uniform(-1.0, 1.0);
        let twist = if rng.integers(0, 2) == 0 { -1.0 } else { 1.0 };
        // a corner that nothing reads any more is drawn too: what follows depends on it
        rng.integers(0, 4);
        Doodle { at: [0.0; 2], from: [0.0; 2], shape: d.shapes[shapes[j]].clone(), color: colors[j] as i64, size, angle, spin, twist, wave: 0.0, off: None, slap: None }
    }).collect()
}

/// Places for things of reach `radii` (frame heights) in a frame `aspect` times as wide as high, the largest first, each the
/// roomiest of many tried; None: no room.
fn scatter(radii: &[f64], aspect: f64, area: [f64; 4], clear: &[[f64; 4]], gap: f64, seed: i64, away: &dyn Fn(P2) -> f64) -> Vec<Option<P2>> {
    const TRIES: usize = 96;
    let mut rng = Rng::new([seed, radii.len() as i64, 7]);
    let boxes: Vec<[f64; 4]> = clear.iter().map(|b| [b[0] * aspect, b[1], b[2] * aspect, b[3]]).collect();
    let mut order: Vec<usize> = (0..radii.len()).collect();
    order.sort_by(|a, b| radii[*b].total_cmp(&radii[*a]));
    let mut placed: Vec<(P2, f64)> = Vec::new();
    let mut out = vec![None; radii.len()];
    for j in order {
        let r = radii[j];
        let (lo, hi) = ([area[0] * aspect + r, area[1] + r], [area[2] * aspect - r, area[3] - r]);
        let tried: Vec<P2> = rng.randoms(2 * TRIES).as_chunks::<2>().0.iter().map(|c| [0, 1].map(|i| lo[i] + c[i] * (hi[i] - lo[i]).max(0.0))).collect();
        if hi[0] < lo[0] || hi[1] < lo[1] {
            continue;
        }
        let room: Vec<f64> = tried.iter().map(|p| {
            let others = placed.iter().map(|(q, s)| (p[0] - q[0]).hypot(p[1] - q[1]) - s - r);
            let kept = boxes.iter().map(|b| {
                let d = |v: f64, lo: f64, hi: f64| (lo - v).max(v - hi).max(0.0);
                d(p[0], b[0], b[2]).hypot(d(p[1], b[1], b[3])) - r
            });
            others.chain(kept).fold(away(*p) - r, f64::min)
        }).collect();
        if !room.iter().any(|v| *v >= gap) {
            continue;
        }
        let odd = rng.randoms(TRIES);
        let worth = |i: usize| if room[i] >= gap { room[i].min(4.0 * gap + r) + 1e-9 * odd[i] } else { f64::NEG_INFINITY };
        let best = (1..TRIES).fold(0, |b, i| if worth(i) > worth(b) { i } else { b });
        placed.push((tried[best], r));
        out[j] = Some([tried[best][0] / aspect, tried[best][1]]);
    }
    out
}

// ------------------------------------------------------------------------------------------------ tapes and marks
struct Strip {
    at: P2,
    angle: f64,
    length: f64,
    width: f64,
    pattern: String,
    color: usize,
}

/// Strips across the sheet's corners and over its edges, those left out that would lie on the figure or on another.
fn tape_places(t: &Tapes, aspect: f64, seed: i64, away: &dyn Fn(P2) -> f64) -> Vec<Strip> {
    let mut rng = Rng::new([seed, t.seed, 13]);
    let mut may: Vec<(P2, f64)> = Vec::new();
    for [cx, cy] in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
        let (dx, dy) = (if cx == 0.0 { 1.0 } else { -1.0 }, if cy == 0.0 { 1.0 } else { -1.0 });
        let r = 0.18 * t.length / 2f64.sqrt();
        may.push(([cx + dx * r / aspect, cy + dy * r], if dx * dy > 0.0 { 45.0 } else { -45.0 } + rng.normal(0.0, 6.0)));
    }
    for _ in 0..12 {
        let side = rng.integers(0, 4);
        let s = rng.uniform(0.15, 0.85);
        let across = rng.random() < 0.6;
        let inset = if across { 0.12 * t.length } else { 0.25 * t.width };
        let at = match side {
            0 => [s, inset],
            1 => [1.0 - inset / aspect, s],
            2 => [s, 1.0 - inset],
            _ => [inset / aspect, s],
        };
        let level = side == 0 || side == 2;
        may.push((at, if across == level { 90.0 } else { 0.0 } + rng.normal(0.0, 9.0)));
    }
    let mut out: Vec<Strip> = Vec::new();
    for i in rng.permutation(may.len()) {
        if out.len() >= t.count {
            break;
        }
        let (at, angle) = may[i];
        if away([at[0] * aspect, at[1]]) < 0.6 * t.length || out.iter().any(|q| ((at[0] - q.at[0]) * aspect).hypot(at[1] - q.at[1]) < 0.9 * t.length) {
            continue;
        }
        let (length, width) = (t.length * rng.uniform(0.8, 1.2), t.width * rng.uniform(0.85, 1.15));
        let pattern = t.patterns[rng.integers(0, t.patterns.len() as i64) as usize].clone();
        out.push(Strip { at, angle, length, width, pattern, color: rng.integers(0, t.colors.len() as i64) as usize });
    }
    out
}

/// A mark of the pen as lines about (0, 0), about 1 across.
fn pen_lines(shape: &str) -> Vec<Vec<P2>> {
    let round = || linspace(0.0, TAU, 64);
    let oval = |c: P2, r: P2| round().into_iter().map(|a| [c[0] + r[0] * a.cos(), c[1] + r[1] * a.sin()]).collect::<Vec<P2>>();
    match shape {
        "heart" => vec![round().into_iter().map(|a| {
            [16.0 * a.sin().powi(3) / 34.0, -(13.0 * a.cos() - 5.0 * (2.0 * a).cos() - 2.0 * (3.0 * a).cos() - (4.0 * a).cos()) / 34.0]
        }).collect()],
        "star" => vec![(0..11).map(|k| {
            let (r, a) = (if k % 2 == 0 { 0.5 } else { 0.22 }, f64::from(k) * PI / 5.0);
            [r * a.sin(), -r * a.cos()]
        }).collect()],
        "spiral" => {
            let s = linspace(0.0, 5.5 * PI, 90);
            let last = s[s.len() - 1];
            vec![s.into_iter().map(|s| [(0.03 + 0.47 * s / last) * s.cos(), (0.03 + 0.47 * s / last) * s.sin()]).collect()]
        }
        "underline" => {
            let x = linspace(-0.5, 0.5, 40);
            vec![x.iter().map(|x| [*x, 0.06 * (x * 9.0).sin()]).collect(), x[4..34].iter().map(|x| [x * 0.9, 0.16 + 0.04 * (x * 7.0).sin()]).collect()]
        }
        "arrow" => {
            let shaft: Vec<P2> = linspace(0.0, 1.0, 30).into_iter().map(|s| [-0.5 + s, 0.25 - 0.55 * s + 0.3 * s * (1.0 - s)]).collect();
            let (tip, back) = (shaft[29], shaft[26]);
            let d = [tip[0] - back[0], tip[1] - back[1]];
            let l = d[0].hypot(d[1]);
            let (d, n) = ([d[0] / l, d[1] / l], [-d[1] / l, d[0] / l]);
            let barb = |k: f64| [0, 1].map(|i| tip[i] - 0.18 * d[i] + k * 0.12 * n[i]);
            vec![shaft, vec![barb(1.0), tip, barb(-1.0)]]
        }
        // a rabbit's face
        _ => vec![oval([0.0, 0.12], [0.3, 0.26]), oval([-0.12, -0.28], [0.07, 0.2]), oval([0.12, -0.28], [0.07, 0.2]),
                  vec![[-0.1, 0.08], [-0.1, 0.1]], vec![[0.1, 0.08], [0.1, 0.1]], vec![[-0.05, 0.2], [0.0, 0.23], [0.05, 0.2]]],
    }
}

/// A dashed line `inset` px inside a coverage's outlines.
fn dashes(cov: &Shape, inset: f64, px: f64) -> Vec<f32> {
    const DASH: P2 = [9.0, 6.0];
    const WIDTH: f64 = 1.7;
    /// Points either side the outline is evened out over.
    const EVEN: i64 = 5;
    let mut on: Vec<bool> = cov.px.iter().map(|v| *v >= 0.5).collect();
    if inset > 0.0 {
        // how far each is from what is not covered
        let not: Vec<f32> = on.iter().map(|v| f32::from(u8::from(!v))).collect();
        on = tiles::distance(&not, cov.w).into_iter().zip(on).map(|(d, v)| v && f64::from(d) > inset).collect();
    }
    let mut out = Plane::new(cov.w, cov.h);
    let width = (rint(WIDTH * px) as i64).max(1);
    let (dash, period) = (DASH[0] * px, DASH[0] * px + DASH[1] * px);
    for (line, hole) in cv::outlines(&on, cov.w, cov.h) {
        let n = line.len() as i64;
        if hole || n < 12 {
            continue;
        }
        let mean = |i: i64| [0, 1].map(|c| (-EVEN..=EVEN).map(|s| f64::from(line[(i + s).rem_euclid(n) as usize][c])).sum::<f64>() / (2 * EVEN + 1) as f64);
        let p: Vec<P2> = (0..=n).map(|i| mean(i % n)).collect();
        let mut far = 0.0;
        let mut run: Vec<[i32; 2]> = Vec::new();
        for (i, q) in p.iter().enumerate() {
            if i > 0 {
                far += (q[0] - p[i - 1][0]).hypot(q[1] - p[i - 1][1]);
            }
            if far % period < dash {
                run.push(q.map(q16));
                continue;
            }
            if run.len() > 1 {
                out.line(&run, width);
            }
            run.clear();
        }
        if run.len() > 1 {
            out.line(&run, width);
        }
    }
    shares(&out)
}

/// Smooth noise of unit spread, features about `sigma` px: drawn coarser and blurred.
fn field(rng: &mut Rng, w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let f = ((sigma / 3.0) as usize).max(1);
    let (nw, nh) = (w / f + 3, h / f + 3);
    let n: Vec<f32> = rng.standard_normals(nw * nh).into_iter().map(|v| v as f32).collect();
    let n = skydraw::blurred(&n, nw, (sigma / f as f64).max(0.5));
    let at = |i: usize| -> (i64, [f32; 4]) {
        let x = ((i as f64 + 0.5) / f as f64 - 0.5) as f32;
        let s = x.floor();
        (s as i64, cubic(x - s))
    };
    let mut out = if f == 1 {
        (0..h).flat_map(|y| n[y * nw..y * nw + w].to_vec()).collect()
    } else {
        let (across, down): (Vec<_>, Vec<_>) = ((0..w).map(at).collect(), (0..h).map(at).collect());
        let wide: Vec<f32> = n.par_chunks_exact(nw).flat_map_iter(|r| across.iter().map(|(s, k)| {
            (0..4).map(|j| r[(s - 1 + j as i64).clamp(0, nw as i64 - 1) as usize] * k[j]).sum::<f32>()
        })).collect();
        down.par_iter().flat_map_iter(|(s, k)| {
            let rows: [usize; 4] = std::array::from_fn(|j| (s - 1 + j as i64).clamp(0, nh as i64 - 1) as usize * w);
            let wide = &wide;
            (0..w).map(move |x| (0..4).map(|j| wide[rows[j] + x] * k[j]).sum::<f32>())
        }).collect::<Vec<f32>>()
    };
    let (mean, sd) = spread_of(&out);
    out.iter_mut().for_each(|v| *v = (*v - mean) / (sd + 1e-6));
    out
}

/// OpenCV's weights of a cubic at `x` past the second of four.
fn cubic(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let a = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let b = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let y = 1.0 - x;
    let c = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
    [a, b, c, 1.0 - a - b - c]
}

/// Mean and spread.
fn spread_of(v: &[f32]) -> (f32, f32) {
    let n = v.len() as f64;
    let mean = v.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let sd = (v.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n).sqrt();
    (mean as f32, sd as f32)
}

/// The normal of a fold, toward the pinched corner.
pub fn normal(corner: &str) -> P2 {
    let k = 0.5f64.sqrt();
    [if corner.ends_with("left") { -k } else { k }, if corner.starts_with("top") { -k } else { k }]
}

/// How far a map turns, degrees counter-clockwise.
fn turn_of(m: &Affine) -> f64 {
    m[0][1].atan2(m[0][0]).to_degrees()
}
