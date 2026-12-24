//! What a sky shows on a frame, as mkr-post draws it: a clip through its camera and its grade, the segment before smeared
//! into it, melting. A key shows one through its hole too.

use std::sync::OnceLock;

use anyhow::{Result, anyhow};
use mk_base::np;
use mk_base::rng::Rng;
use mk_base::tween::{Ease, clamp01};
use mkr_post::fx::sky as post;

use super::flow::{self, Flow, Way};
use super::grade::{self, Grade, True, View};
use super::parts::{Affine, Rgb, keyed};
use super::run::{Clip, Film, Pixels, once, rect_ramps, round};
use super::sky::{Layer, Melt, Paper, Sky, Smear};
use super::{Body, FrameFx, Fx, f32s, frame_of, onquad, tabledraw};

/// A clip drawn this much smaller is shrunk by area first; this much larger, softened.
const SHRINK: f64 = 0.7;
const SOFTEN: f64 = 3.0;
/// Colours in a grade's table.
const LUT: usize = 4096;
/// A smear works its own motion out on the frame shrunk to this share.
const SMALL: f64 = 0.25;
/// How far what was before a smear shows in what it carries, and the new picture in it.
const BLEED: [f64; 2] = [0.6, 0.5];
/// How a melt stretches what it runs from.
const STRETCH: f64 = 4.0;
/// A melt's streaks: their widths, px at 1080, and how far each runs, a share of the longest.
const BAND: [f64; 2] = [2.0, 14.0];
const SHARE: [f64; 2] = [0.25, 1.0];

/// A layer kept where it is dark is darker than what is within this share of the height round it, wholly at `KEEP_RANGE` under it.
const KEEP_REACH: f64 = 0.02;
/// The luma it is wholly kept at, under that.
const KEEP_RANGE: f32 = 0.12;
/// A sheet of paper's clouds: their size, a share of the height, and depth; its relief: its size, px at 1080, and depth.
const MOTTLE_CELL: f64 = 0.45;
/// How deep they go.
const MOTTLE_DEPTH: f64 = 0.035;
/// The relief's size.
const TOOTH_SIZE: f64 = 0.9;
/// Its depth.
const TOOTH: f64 = 0.012;
const GRAIN: f64 = 0.6 / 255.0;

/// What a sky keeps for a film, each made when a frame first asks.
#[derive(Default)]
struct Kept {
    segments: Vec<KeptSegment>,
    melts: Vec<OnceLock<Streaks>>,
    /// The tables what a melt mixed is coloured through again.
    again: OnceLock<String>,
}

/// The file a melt's streaks are in, and the longest.
type Streaks = (String, f32);

#[derive(Default)]
struct KeptSegment {
    layers: Vec<KeptLayer>,
    order: OnceLock<Order>,
}

#[derive(Default)]
struct KeptLayer {
    /// Its clip, and the tables it is coloured through where that is not a true-colour grade.
    layer: OnceLock<(Clip, Option<post::Ramps>)>,
    paper: OnceLock<String>,
    melts: Vec<OnceLock<Streaks>>,
}

/// A smear's plan: the file its blocks' turns are in, how many there are, and the motion made up for it.
pub struct Order {
    path: String,
    size: [u32; 2],
    made: Option<post::Made>,
}

/// The sky, or the table, named `name` in this output.
pub fn named<'a>(cx: &FrameFx<'a>, name: &str) -> Option<&'a Fx> {
    let shows = |e: &Fx| match &*e.body {
        Body::Sky(_) => true,
        Body::Sheet(s) => s.clip.is_some(),
        _ => false,
    };
    cx.fxs.iter().copied().find(|e| e.name.as_deref() == Some(name) && shows(e))
}

/// What is kept of a film's sky `s`, nothing of it made yet.
pub fn kept(s: &Sky) -> Film {
    let locks = |n: usize| (0..n).map(|_| OnceLock::new()).collect();
    let layer = |l: &Layer| KeptLayer { melts: locks(l.melt.len()), ..Default::default() };
    let segments = s.clips.iter().map(|c| KeptSegment { layers: c.layers.iter().flatten().map(layer).collect(), order: OnceLock::new() }).collect();
    Film::Any(Box::new(Kept { segments, melts: locks(s.melt.len()), again: OnceLock::new() }))
}

fn kept_of<'c>(cx: &'c FrameFx, fx: &Fx) -> Result<&'c Kept> {
    match cx.film(fx) {
        Film::Any(k) => k.downcast_ref().ok_or_else(|| anyhow!("{}: not a sky", fx.what())),
        _ => Err(anyhow!("{}: not a sky", fx.what())),
    }
}

impl Sky {
    /// The segment on at `t`.
    pub fn segment_at(&self, t: f64) -> usize {
        self.clips.iter().rposition(|s| s.t <= t + 1e-9).unwrap_or(0)
    }
}

/// How far a smear is at `t` (0..1), where it is on: it began at `t0`.
pub fn share(sm: &Smear, t: f64, t0: f64) -> Option<f64> {
    let u = (t - t0) / sm.dur;
    (-1e-9..1.0).contains(&u).then(|| {
        let u = clamp01(u);
        match sm.ease.as_str() {
            "in" => Ease::In.at(u),
            "out" => Ease::Out.at(u),
            "inout" => Ease::InOut.at(u),
            _ => u,
        }
    })
}

/// What sky `fx` shows on `frame`; None: mkr-post does not draw it there.
pub fn picture(cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<post::Picture>> {
    let sky = match &*fx.body {
        Body::Sky(sky) => sky,
        Body::Sheet(_) => {
            let segment = tabledraw::segment(cx, fx, frame)?;
            return Ok(segment.map(|s| post::Picture { id: fx.index as u32, frame, segment: Some(s), smear: None, melts: Vec::new(), size: cx.size }));
        }
        _ => return Ok(None),
    };
    let t = cx.t(frame);
    let i = sky.segment_at(t);
    let on = sky.clips[i].smear.as_ref().filter(|sm| share(sm, t, sky.clips[i].t).is_some());
    let (mut segment, mut smear) = (None, None);
    match on {
        Some(sm) => match self::smear(cx, fx, sm, (i, sky.clips[i].t), frame, &kept_of(cx, fx)?.segments[i].order, i.checked_sub(1).map(|b| (sky, b)), &|g| drawn(cx, fx, sky, i, g))? {
            Some(s) => smear = Some(s),
            None => return Ok(None),
        },
        None => match drawn(cx, fx, sky, i, frame)? {
            Some(s) => segment = Some(s),
            None => return Ok(None),
        },
    }
    let melts = melting(cx, fx, sky, t)?;
    Ok(Some(post::Picture { id: fx.index as u32, frame, segment, smear, melts, size: cx.size }))
}

/// The melts over the whole sky.
fn melting(cx: &FrameFx, fx: &Fx, sky: &Sky, t: f64) -> Result<Vec<post::Melt>> {
    melts(cx, fx, sky, &sky.melt, &kept_of(cx, fx)?.melts, &[], t)
}

/// The melts on at `t` of those in `list`; `key` tells whose they are.
fn melts(cx: &FrameFx, fx: &Fx, sky: &Sky, list: &[Melt], made: &[OnceLock<Streaks>], key: &[usize], t: f64) -> Result<Vec<post::Melt>> {
    let h = cx.wh()[1];
    let mut out = Vec::new();
    for (k, m) in list.iter().enumerate().filter(|(_, m)| m.from <= t && t < m.to) {
        let s = keyed(&m.strength, t);
        if s <= 0.0 {
            continue;
        }
        let light = m.run == "light";
        let length = (m.length * h * s) as f32;
        let seed = m.seed * 1009 + (fx.index + key.iter().sum::<usize>() + k) as i64;
        let (shares, longest) = once(&made[k], || {
            let v = bands(cx.size[0] as usize, seed, cx.px);
            let most = v.iter().copied().fold(0.0, f32::max);
            Ok((cx.put(format_args!("melt-{seed}"), v)?, most))
        })?;
        if !light && (0.5 * length * longest).round_ties_even() == 0.0 {
            continue;
        }
        out.push(post::Melt {
            light,
            up: m.dir == "up",
            level: m.level as f32,
            stretch: (1.0 / STRETCH) as f32,
            length,
            shares: shares.clone(),
            area: match m.area {
                None => None,
                Some(a) => {
                    let (rows, cols) = rect_ramps(cx.size, a, m.feather * h);
                    Some(cx.put(format_args!("melt-area-{}-{key:?}-{k}", fx.index), [rows, cols].concat())?)
                }
            },
            again: if light || sky.grade.own.is_some() {
                None
            } else {
                let luts = once(&kept_of(cx, fx)?.again, || cx.put(format_args!("melt-ramps-{}", fx.index), tables(&sky.grade, 0.0, 1.0)))?;
                Some(post::Again { ramps: coloured(&sky.grade, luts.clone(), 0.0), mix: s.min(1.0) as f32 })
            },
        });
    }
    Ok(out)
}

/// How far each column of a melt runs: streaks, their edges a little soft.
fn bands(width: usize, seed: i64, px: f64) -> Vec<f32> {
    let mut rng = Rng::new([seed, 67]);
    let mut out = Vec::with_capacity(width);
    while out.len() < width {
        let n = round(rng.uniform(BAND[0], BAND[1]) * px).max(1) as usize;
        let v = rng.uniform(SHARE[0], SHARE[1]) as f32;
        out.resize((out.len() + n).min(width), v);
    }
    if width > 2 { blurred(&out, width, (0.6 * px).max(0.3)) } else { out }
}

/// A picture `w` px wide blurred as OpenCV's GaussianBlur blurs one of 32-bit numbers, mirrored about its edges.
pub fn blurred(px: &[f32], w: usize, sigma: f64) -> Vec<f32> {
    let r = (round(sigma * 8.0 + 1.0) | 1) / 2;
    let k: Vec<f64> = (0..=r).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    let k: Vec<f32> = k.iter().map(|v| (v / sum) as f32).collect();
    let h = px.len() / w;
    let mirrored = |i: i64, n: usize| {
        let last = n as i64 - 1;
        let i = i.rem_euclid(2 * last.max(1));
        i.min(2 * last - i).max(0) as usize
    };
    // OpenCV's order, to the last bit: along a row from the left, down a column from its middle; what its vectors leave of a row
    // (four px wide there, eight here) rounds the product too
    let mut across = Vec::with_capacity(px.len());
    for row in px.chunks_exact(w) {
        let at = |i: i64| row[mirrored(i, w)];
        across.extend((0..w).map(|x| {
            let x0 = x as i64 - r;
            let once = x < w - w % 4;
            (1..=2 * r).fold(k[r as usize] * at(x0), |s, i| {
                let c = k[(i - r).unsigned_abs() as usize];
                if once { added(s, at(x0 + i), c) } else { s + at(x0 + i) * c }
            })
        }));
    }
    let mut out = Vec::with_capacity(px.len());
    for y in 0..h as i64 {
        let row = |i: i64| &across[mirrored(i, h) * w..];
        out.extend((0..w).map(|x| {
            let once = x < w - w % 8;
            (1..=r).fold(k[0] * row(y)[x], |s, i| {
                let (v, c) = (row(y - i)[x] + row(y + i)[x], k[i as usize]);
                if once { added(s, v, c) } else { s + v * c }
            })
        }));
    }
    out
}

/// `s + v * k`, rounded once.
fn added(s: f32, v: f32, k: f32) -> f32 {
    (f64::from(v) * f64::from(k) + f64::from(s)) as f32
}

/// A segment that is one layer of a clip.
pub fn alone(layer: post::Layer) -> post::Segment {
    post::Segment { first: post::Piece { layer: Some(layer), paper: None, melts: Vec::new() }, over: Vec::new() }
}

/// Segment `i` alone on `frame`; None: mkr-post does not draw it (a clip's trail).
fn drawn(cx: &FrameFx, fx: &Fx, sky: &Sky, i: usize, frame: i64) -> Result<Option<post::Segment>> {
    let seg = &sky.clips[i];
    if let Some(name) = &seg.table {
        return match named(cx, name) {
            Some(e) if matches!(&*e.body, Body::Sheet(_)) => tabledraw::segment(cx, e, frame),
            _ => Ok(None),
        };
    }
    let layers = seg.layers.as_deref().unwrap_or(&[]);
    let mut out: Option<post::Segment> = None;
    for (j, lay) in layers.iter().enumerate() {
        let Some((piece, dark)) = piece(cx, fx, sky, (i, j), lay, frame)? else { return Ok(None) };
        match &mut out {
            None => out = Some(post::Segment { first: piece, over: Vec::new() }),
            Some(s) => s.over.push(post::Over {
                piece,
                area: match lay.area {
                    None => None,
                    Some(a) => {
                        let (rows, cols) = rect_ramps(cx.size, a, lay.feather * cx.wh()[1]);
                        Some(cx.put(format_args!("sky-area-{}-{i}-{j}", fx.index), [rows, cols].concat())?)
                    }
                },
                dark,
            }),
        }
    }
    Ok(out)
}

/// Layer `j` of segment `i` on `frame`, and how it is kept where it is dark.
fn piece(cx: &FrameFx, fx: &Fx, sky: &Sky, (i, j): (usize, usize), lay: &Layer, frame: i64) -> Result<Option<(post::Piece, Option<post::Dark>)>> {
    let t = cx.t(frame);
    let seg = &sky.clips[i];
    let kept = &kept_of(cx, fx)?.segments[i].layers[j];
    let melts = melts(cx, fx, sky, &lay.melt, &kept.melts, &[i, j], t)?;
    if let Some(p) = &lay.paper {
        let sheet = once(&kept.paper, || cx.put(format_args!("sky-paper-{}-{i}-{j}", fx.index), paper(cx.size, p)))?;
        return Ok(Some((post::Piece { layer: None, paper: Some(sheet.clone()), melts }, None)));
    }
    let Some(clip) = lay.clip.as_deref() else { return Ok(None) };
    let (clip, ramps) = once(&kept.layer, || {
        let c = cx.reads.clip(clip).map_err(|e| anyhow!("fx {} (sky) clips[{i}]: {e}", fx.index))?;
        c.index(0.0, lay.start, lay.rate, lay.looped).map_err(|e| anyhow!("fx {} (sky) clips[{i}]: {e}", fx.index))?;
        let r = if lay.own.is_some() { None } else {
            let (g, tag) = (&sky.grade, format!("sky-{}-{i}-{j}", fx.index));
            Some(ramps(cx, g, lay.stretch.or(g.stretch), lay.at.unwrap_or(lay.start), lay.lean.or(g.lean), lay.looped, &c, &tag)?)
        };
        Ok((c, r))
    })?;
    if trailing(lay, t, clip.source.fps) {
        return Ok(None);
    }
    let shown = Shown {
        clip,
        index: clip.index(t - seg.t, lay.start, lay.rate, lay.looped)?,
        view: lay.view.as_deref(),
        grade: lay.own.as_ref(),
        soften: sky.grade.soften * f64::from(clip.size()[1]),
        ramps: ramps.as_ref(),
        nearest: sky.sample == "nearest",
        opencv: false,
    };
    let size = clip.size().map(f64::from);
    let layer = match &sky.on {
        Some(on) => shown.on(onquad::on_map(cx, fx, 0, frame, size, on.turn)?),
        None => shown.layer(cx, t),
    };
    let dark = (lay.keep.as_deref() == Some("dark")).then(|| {
        // where the clip is, worked out on an eighth of it
        const K: f64 = 8.0;
        let d = grade::view_map(lay.view.as_deref(), t, cx.wh(), size, 0.5 / cx.fps);
        let d = d.map(|r| [r[0] * K, r[1] * K, (r[0] + r[1]) * (0.5 * K - 0.5) + r[2]]);
        post::Dark {
            reach: (round(KEEP_REACH * cx.wh()[1]) | 1).max(3) as u32,
            range: KEEP_RANGE,
            m: inverse(&d),
            size: size.map(|v| (v / K).max(1.0) as u32),
        }
    });
    Ok(Some((post::Piece { layer: Some(layer), paper: None, melts }, dark)))
}

/// A clear sky as paper: going smoothly from its top colour to its bottom one, in soft clouds of light and shade, with a fine relief lit
/// from the upper left and a grain finer than a pixel.
fn paper([w, h]: [u32; 2], p: &Paper) -> Vec<f32> {
    let (w, h) = (w as usize, h as usize);
    let unit = h as f64;
    let mut out: Vec<[f32; 3]> = Vec::with_capacity(w * h);
    let (top, bottom) = (f32s(p.top), f32s(p.bottom));
    for y in 0..h {
        let y = (y as f32 + 0.5) / h as f32;
        let k = y * y * (3.0 - 2.0 * y);
        let c = std::array::from_fn(|i| top[i] + (bottom[i] - top[i]) * k);
        out.extend(std::iter::repeat_n(c, w));
    }
    if p.mottle > 0.0 {
        let small = [w, h].map(|n| n.div_ceil(8).max(2));
        let cell = (MOTTLE_CELL * unit / 8.0) as f32;
        let (a, b) = (lattice(small, cell, 1.0, p.seed), lattice(small, cell, 2.3, p.seed + 7));
        let n: Vec<[f32; 1]> = a.iter().zip(&b).map(|(a, b)| [a - 0.5 + 0.5 * (b - 0.5)]).collect();
        let deep = (MOTTLE_DEPTH * p.mottle) as f32 * 2.0;
        for (c, [n]) in out.iter_mut().zip(flow::cubic(&n, small, [w, h])) {
            *c = c.map(|v| v + if n > 0.0 { (1.0 - v) * n } else { v * n } * deep);
        }
    }
    let mut rng = Rng::new([p.seed, 61]);
    if p.tooth > 0.0 {
        let r: Vec<f32> = rng.standard_normals(w * h).into_iter().map(|v| v as f32).collect();
        let r = blurred(&r, w, (TOOTH_SIZE * unit / 1080.0).max(0.5));
        let n = r.len() as f64;
        let mean = r.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
        let spread = (r.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-6) as f32;
        let deep = (TOOTH * p.tooth) as f32;
        for (i, c) in out.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let lit = (r[(y + h - 1) % h * w + x] + r[y * w + (x + w - 1) % w] - 2.0 * r[i]) / spread;
            *c = c.map(|v| v * (1.0 + deep * lit));
        }
    }
    let grain = rng.standard_normals(w * h);
    out.into_iter().zip(grain).flat_map(|(c, g)| {
        let g = g as f32 * GRAIN as f32;
        [c[0] + g, c[1] + g, c[2] + g, 0.0]
    }).collect()
}

/// Smooth noise about 0..1 over `w` x `h` px, one lattice cell `cell` / `times` px.
fn lattice([w, h]: [usize; 2], cell: f32, times: f32, seed: i64) -> Vec<f32> {
    const UP: usize = 32;
    let at = |i: usize| i as f32 / cell * times;
    let side = |n: usize| at(n - 1).floor() as i64 + 6;
    let [gw, gh] = [side(w), side(h)];
    // a whole second's slice: the lattice of it alone
    let salt = (seed.wrapping_mul(0x9E37_79B1).wrapping_add(0x632B_E5AB) & 0xFFFF_FFFF) as u64;
    let value = |x: i64, y: i64| {
        const LOW: u64 = 0xFFFF_FFFF;
        let mut v = ((x as u64).wrapping_mul(0x8DA6_B343) ^ (y as u64).wrapping_mul(0xD816_3841) ^ salt) & LOW;
        v ^= v >> 16;
        v = v.wrapping_mul(0x7FEB_352D) & LOW;
        v ^= v >> 15;
        v = v.wrapping_mul(0x846C_A68B) & LOW;
        v ^= v >> 16;
        (v >> 8) as f32 / 16_777_216.0
    };
    let cells: Vec<[f32; 1]> = (0..gh).flat_map(|y| (0..gw).map(move |x| (x, y))).map(|(x, y)| [value(x - 2, y - 2)]).collect();
    let (fw, fh) = (gw as usize * UP, gh as usize * UP);
    let fine = flow::cubic(&cells, [gw as usize, gh as usize], [fw, fh]);
    let taps = |i: usize, n: usize| {
        let p = (at(i) + 2.5) * UP as f32 - 0.5;
        let f = p.floor();
        let of = |v: f32| (v.max(0.0) as usize).min(n - 1);
        (of(f), of(f + 1.0), p - f)
    };
    let across: Vec<_> = (0..w).map(|x| taps(x, fw)).collect();
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (a, b, v) = taps(y, fh);
        for &(l, r, u) in &across {
            let row = |y: usize| fine[y * fw + l][0] * (1.0 - u) + fine[y * fw + r][0] * u;
            out.push(row(a) * (1.0 - v) + row(b) * v);
        }
    }
    out
}

/// Whether a layer drags what it showed before along at `t`.
fn trailing(lay: &Layer, t: f64, fps: f64) -> bool {
    lay.trails.as_ref().is_some_and(|k| (keyed(k, t) * fps + 1e-6).floor() > 0.0)
}

/// A clip's frame as it is laid under a camera.
pub struct Shown<'a> {
    pub clip: &'a Clip,
    pub index: u32,
    pub view: Option<&'a [View]>,
    pub grade: Option<&'a True>,
    /// The blur of the clip itself, its px.
    pub soften: f64,
    pub ramps: Option<&'a post::Ramps>,
    pub nearest: bool,
    /// Its luma for the ramps is read as OpenCV reads it.
    pub opencv: bool,
}

impl Shown<'_> {
    fn source(&self) -> mkr_post::fx::clip::Source {
        // in its own colours it is read as OpenCV reads it
        match (self.ramps, self.grade) {
            (Some(_), _) if !self.opencv => self.clip.untagged(),
            (None, Some(_)) => self.clip.source.clone(),
            _ => self.clip.opencv.clone(),
        }
    }

    /// Laid on an object by `quad`, frame px to its own.
    pub fn on(&self, quad: [f32; 9]) -> post::Layer {
        let [w, h] = self.clip.size();
        post::Layer {
            source: if self.ramps.is_some() { self.clip.untagged() } else { self.clip.source.clone() },
            index: self.index,
            crop: [0, 0, w, h],
            shrink: None,
            blur: 0.0,
            m: [0.0; 6],
            quad: Some(quad),
            cubic: false,
            nearest: self.nearest,
            grade: self.grade.filter(|_| self.ramps.is_none()).map(graded),
            ramps: self.ramps.cloned(),
        }
    }

    /// Under its view at clip second `t`.
    pub fn layer(&self, cx: &FrameFx, t: f64) -> post::Layer {
        let size = self.clip.size().map(f64::from);
        self.through(cx, &grade::view_map(self.view, t, cx.wh(), size, 0.5 / cx.fps))
    }

    /// Laid in the frame by `d`, its px to the frame's.
    pub fn through(&self, cx: &FrameFx, d: &Affine) -> post::Layer {
        let d = *d;
        let z = d[0][0].hypot(d[1][0]);
        let mut soften = self.soften;
        let crop = footprint(&d, cx.wh(), self.clip.size(), 4.0 / z.min(1.0) + 3.0 + 3.0 * soften);
        let (x0, y0) = (f64::from(crop[0]), f64::from(crop[1]));
        let mut m = d.map(|r| [r[0], r[1], r[2] + (r[0] * x0 + r[1] * y0)]);
        let (mut shrink, mut blur) = (None, 0.0);
        if self.nearest {
        } else if z < SHRINK {
            let f = z / SHRINK;
            let n = [f64::from(crop[2]) - x0, f64::from(crop[3]) - y0];
            let s = n.map(|n| round(n * f).max(1));
            let k = [s[0] as f64 / n[0], s[1] as f64 / n[1]];
            m = m.map(|r| [r[0] * (1.0 / k[0]), r[1] * (1.0 / k[1]), r[0] * (0.5 / k[0] - 0.5) + r[1] * (0.5 / k[1] - 0.5) + r[2]]);
            soften *= k[1];
            shrink = Some(s.map(|v| v as u32));
        } else if z > SOFTEN {
            blur = (0.25 * z / SOFTEN).min(1.2);
        }
        let blur = blur.hypot(soften);
        post::Layer {
            source: self.source(),
            index: self.index,
            crop,
            shrink,
            blur: if blur > 0.25 { blur } else { 0.0 },
            m: inverse(&m),
            quad: None,
            cubic: z > 1.0 && !self.nearest,
            nearest: self.nearest,
            grade: self.grade.filter(|_| self.ramps.is_none()).map(graded),
            ramps: self.ramps.cloned(),
        }
    }
}

/// The part of a clip of `clip` px that `d` lays in the frame, `pad` px round it: [x0, y0, x1, y1].
fn footprint(d: &Affine, [w, h]: [f64; 2], clip: [u32; 2], pad: f64) -> [u32; 4] {
    let m = inverse64(d);
    let at = |x: f64, y: f64| [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]];
    let c = [at(0.0, 0.0), at(w, 0.0), at(0.0, h), at(w, h)];
    let mut out = [0; 4];
    for i in 0..2 {
        let (lo, hi) = c.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p[i]), b.max(p[i])));
        let n = i64::from(clip[i]);
        let (mut a, mut b) = (((lo - pad).floor() as i64).max(0), ((hi + pad).ceil() as i64 + 1).min(n));
        if b <= a {
            (a, b) = if a >= n { (n - 1, n) } else { (0, 1) };
        }
        (out[i], out[i + 2]) = (a as u32, b as u32);
    }
    out
}

fn inverse64(m: &Affine) -> [f64; 6] {
    let [[a, b, c], [d, e, f]] = *m;
    let det = a * e - b * d;
    let k = if det != 0.0 { 1.0 / det } else { 0.0 };
    let [a, b, d, e] = [e * k, b * -k, d * -k, a * k];
    [a, b, -a * c - b * f, d, e, -d * c - e * f]
}

/// The map that undoes `m`, as mkr-post takes one.
pub fn inverse(m: &Affine) -> [f32; 6] {
    f32s(inverse64(m))
}

/// A true-colour grade's numbers; None where a step leaves the picture as it is.
pub fn graded(g: &True) -> post::Grade {
    let floor = f32s(g.floor);
    let knee = (grade::TOE * f64::from(floor.iter().copied().fold(f32::NEG_INFINITY, f32::max))) as f32;
    let gain = f32s(g.gain);
    post::Grade {
        gain: gain.iter().any(|v| *v != 1.0).then_some(gain),
        power: (g.gamma != 1.0).then(|| (1.0 / g.gamma) as f32),
        saturation: (g.saturation != 1.0).then_some(g.saturation as f32),
        floor,
        knee: (knee > 0.0).then(|| 1.0 / knee),
    }
}

/// The tables a layer of ramps is coloured through, spread over what its clip's frame holds.
#[allow(clippy::too_many_arguments)]
pub fn ramps(cx: &FrameFx, g: &Grade, stretch: Option<[f64; 2]>, at: f64, lean: Option<f64>, looped: bool, clip: &Clip, tag: &str) -> Result<post::Ramps> {
    let by = g.cool.as_ref().zip(g.warm.as_ref());
    let q = stretch.unwrap_or([0.0, 100.0]);
    let index = clip.index(0.0, at, 0.0, looped)?;
    let px = cx.reads.pixels(clip, index)?;
    let [a, b] = if by.is_some() { stretch_709(&px, q) } else { stretch_601(&px, q) };
    let luts = tables(g, a / 255.0, b.max(a + 1.0) / 255.0);
    Ok(coloured(g, cx.put(format_args!("{tag}"), luts)?, lean.unwrap_or(0.0)))
}

/// The luma the layer of `ramps` reads, through a map of its own instead: a cup's coffee.
pub fn coffee(cx: &FrameFx, g: &Grade, own: (&[Rgb], Option<&[f64]>), at: f64, looped: bool, clip: &Clip, tag: &str) -> Result<post::Ramps> {
    let by = g.cool.is_some() && g.warm.is_some();
    let lumas = match own.1.filter(|l| !l.is_empty()) {
        Some(l) => l.to_vec(),
        None => {
            let q = g.stretch.unwrap_or([0.0, 100.0]);
            let px = cx.reads.pixels(clip, clip.index(0.0, at, 0.0, looped)?)?;
            let [a, b] = if by { stretch_709(&px, q) } else { stretch_601(&px, q) };
            np::linspace(a / 255.0, b.max(a + 1.0) / 255.0, own.0.len())
        }
    };
    let mut luts = Vec::with_capacity(LUT * 3);
    lut(own.0, &lumas, &mut luts);
    Ok(post::Ramps { warmth: None, ..coloured(g, cx.put(format_args!("{tag}"), luts)?, 0.0) })
}

/// The ramps' colours from the luma `a` to `b`.
fn tables(g: &Grade, a: f64, b: f64) -> Vec<f32> {
    let mut luts = Vec::with_capacity(LUT * 6);
    match g.cool.as_ref().zip(g.warm.as_ref()) {
        Some((cool, warm)) => {
            for r in [cool, warm] {
                let at: Vec<f64> = r.at.iter().map(|u| a + u * (b - a)).collect();
                lut(&r.colors, &at, &mut luts);
            }
        }
        None => {
            let map = g.map.as_deref().unwrap_or(&[]);
            match g.lumas.as_ref().filter(|l| !l.is_empty()) {
                Some(l) => lut(map, l, &mut luts),
                None => lut(map, &np::linspace(a, b, map.len()), &mut luts),
            }
        }
    }
    luts
}

/// The ramps in the file `luts`, their warmth leant by `lean`.
fn coloured(g: &Grade, luts: String, lean: f64) -> post::Ramps {
    let by = g.cool.is_some() && g.warm.is_some();
    let weights = if by { LUMA709 } else { [0.299, 0.587, 0.114] };
    post::Ramps {
        luts,
        count: LUT as u32,
        luma: weights.map(|w| w * 255.0),
        step: ((LUT - 1) as f64 / 255.0) as f32,
        warmth: by.then(|| f32s([g.warmth.unwrap_or(0.0) / 255.0, 0.5 + lean])),
    }
}

const LUMA709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// `colors` at `lumas`, linear between, at `LUT` places from 0 to 1.
fn lut(colors: &[[f64; 3]], lumas: &[f64], out: &mut Vec<f32>) {
    let cols: [Vec<f64>; 3] = std::array::from_fn(|k| colors.iter().map(|c| f64::from(c[k] as f32)).collect());
    let u = np::linspace(0.0, 1.0, LUT);
    let [r, g, b] = cols.map(|c| np::interp(&u, lumas, &c));
    out.extend((0..LUT).flat_map(|i| [r[i] as f32, g[i] as f32, b[i] as f32]));
}

/// The percentiles `q` of a picture's luma in whole steps, as OpenCV's grey has it.
fn stretch_601(p: &Pixels, q: [f64; 2]) -> [f64; 2] {
    let mut count = [0u64; 256];
    for c in p.px.as_chunks::<3>().0.iter() {
        let [r, g, b] = [c[0], c[1], c[2]].map(u32::from);
        count[((r * 9798 + g * 19235 + b * 3735 + (1 << 14)) >> 15) as usize] += 1;
    }
    let n = (p.px.len() / 3) as f64;
    let nth = |i: f64| {
        let mut left = i as u64;
        count.iter().position(|c| if left < *c { true } else { left -= c; false }).unwrap_or(255) as f64
    };
    q.map(|q| {
        let at = (n - 1.0) * (q / 100.0);
        let (lo, u) = (at.floor(), at - at.floor());
        let (a, b) = (nth(lo), nth((lo + 1.0).min(n - 1.0)));
        if u >= 0.5 { b - (b - a) * (1.0 - u) } else { a + (b - a) * u }
    })
}

/// The percentiles `q` of a picture's luma by the weights of Rec. 709, worked out as numpy does on 32-bit numbers.
fn stretch_709(p: &Pixels, q: [f64; 2]) -> [f64; 2] {
    let [kr, kg, kb] = LUMA709;
    // each product is added before it is rounded
    let mut v: Vec<f32> = p.px.as_chunks::<3>().0.iter().map(|c| added(added(f32::from(c[0]) * kr, f32::from(c[1]), kg), f32::from(c[2]), kb)).collect();
    q.map(|q| percentile(&mut v, q))
}

/// The percentile `q` of some 32-bit numbers, worked out as numpy does.
pub fn percentile(v: &mut [f32], q: f64) -> f64 {
    let last = v.len() - 1;
    let at = last as f32 * (q as f32 / 100.0);
    let lo = (at.floor() as usize).min(last);
    let u = f64::from(at) - lo as f64;
    let (_, a, above) = v.select_nth_unstable_by(lo, f32::total_cmp);
    let a = *a;
    let b = above.iter().copied().reduce(f32::min).unwrap_or(a);
    let d = f64::from(b - a);
    if u >= 0.5 { f64::from(b) - d * (1.0 - u) } else { f64::from(a) + d * u }
}

/// What comes in through smear `sm` on `frame`, from its number and its first second `(i, t0)`: every frame since it began (`own_at`),
/// each carrying the one before on; `before` the sky's segment it comes from where it names none.
#[allow(clippy::too_many_arguments)]
pub fn smear(cx: &FrameFx, fx: &Fx, sm: &Smear, (i, t0): (usize, f64), frame: i64, order: &OnceLock<Order>, before: Option<(&Sky, usize)>,
             own_at: &dyn Fn(i64) -> Result<Option<post::Segment>>) -> Result<Option<post::Smear>> {
    let f0 = frame_of(t0, cx.fps, cx.frame0);
    let old = match (&sm.from, before) {
        (Some(name), _) => named(cx, name).map(|e| picture(cx, e, f0 - 1)).transpose()?.flatten(),
        (None, Some((sky, b))) => match drawn(cx, fx, sky, b, f0 - 1)? {
            Some(s) => {
                let melts = melting(cx, fx, sky, cx.t(f0 - 1))?;
                Some(post::Picture { id: fx.index as u32, frame: f0 - 1, segment: Some(s), smear: None, melts, size: cx.size })
            }
            None => None,
        },
        (None, None) => None,
    };
    let Some(old) = old else { return Ok(None) };
    let mut steps = Vec::with_capacity((frame - f0 + 1).max(0) as usize);
    for g in f0..=frame {
        let Some(segment) = own_at(g)? else { return Ok(None) };
        steps.push(post::Step { frame: g, segment, u: share(sm, cx.t(g), t0).unwrap_or(1.0) as f32 });
    }
    let block = sm.block * cx.px;
    let tag = format!("smear-{}-{i}", fx.index);
    let order = once(order, || plan(cx, sm, block, &tag))?;
    let u = f64::from(steps.last().map_or(1.0, |s| s.u));
    let (mut first, mut own) = (None, None);
    if order.made.is_none() {
        first = own_at(f0 - 1)?;
        if first.is_none() {
            return Ok(None);
        }
        let small = cx.wh().map(|n| round(n * SMALL).max(8) as u32);
        let cell = (block * SMALL).max(1.0);
        let cells = |n: u32| (f64::from(n) / cell).ceil().max(1.0) as u32;
        own = Some(post::Own {
            small,
            gw: cells(small[0]),
            gh: cells(small[1]),
            gain: sm.gain as f32,
            scale: (cx.wh()[0] / f64::from(small[0])) as f32,
        });
    }
    let [held, new] = BLEED;
    Ok(Some(post::Smear {
        segment: i as u32,
        old: Box::new(old),
        first,
        steps,
        order: order.path.clone(),
        ow: order.size[0],
        oh: order.size[1],
        made: order.made.clone(),
        own,
        bleed: (sm.bleed > 0.0).then(|| f32s([held * sm.bleed * u, new * sm.bleed * (1.0 - u)])),
    }))
}

/// In what order a smear's blocks give way (0..1 a block), and the motion made up for it.
fn plan(cx: &FrameFx, sm: &Smear, block: f64, tag: &str) -> Result<Order> {
    let [w, h] = cx.wh();
    let (gw, gh) = ((w / block).ceil().max(1.0) as usize, (h / block).ceil().max(1.0) as usize);
    let mut rng = Rng::new([sm.seed, 71]);
    let (cw, ch) = ((gw / 6).max(1) + 2, (gh / 6).max(1) + 2);
    let cells: Vec<[f32; 1]> = rng.randoms(cw * ch).into_iter().map(|v| [v as f32]).collect();
    let smooth = flow::cubic(&cells, [cw, ch], [gw, gh]);
    let (patch, rest) = (sm.patch as f32, (1.0 - sm.patch) as f32);
    let score: Vec<f32> = smooth.iter().zip(rng.randoms(gw * gh)).map(|(s, r)| patch * s[0] + rest * r as f32).collect();
    let mut by: Vec<usize> = (0..score.len()).collect();
    by.sort_by(|a, b| score[*a].total_cmp(&score[*b]));
    let mut order = vec![0.0f32; score.len()];
    for (n, i) in by.into_iter().enumerate() {
        order[i] = n as f32 / score.len() as f32;
    }
    let jump = sm.jump.map(|[x, y]| Flow {
        way: Way::Drift { angle: (-y).atan2(x).to_degrees() },
        amount: x.hypot(y) * 1080.0 / (sm.dur * cx.fps).max(1.0),
        steps: 1,
        jitter: 0.25,
        stuck: 0.3,
        seed: sm.seed,
        add: false,
    });
    let made = match jump.as_ref().or(sm.flow.as_ref()) {
        None => None,
        Some(f) => {
            let m = f.moves(cx.size, block, cx.px, sm.seed);
            let blocks = m.cols.iter().chain(&m.rows).map(|v| *v as f32).collect();
            Some(post::Made {
                moves: cx.put(format_args!("{tag}-moves"), m.floats())?,
                gw: m.gw,
                gh: m.gh,
                blocks: cx.put(format_args!("{tag}-blocks"), blocks)?,
                steps: f.steps,
            })
        }
    };
    Ok(Order { path: cx.put(format_args!("{tag}-order"), order)?, size: [gw as u32, gh as u32], made })
}
