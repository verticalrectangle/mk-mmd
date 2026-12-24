//! The cut's own pictures (cutfx.CutFx.frame): one shot laid against another in a transition (`slash`, `whip`,
//! `slice`, `spin`), a panel of another shot beside the host's (`split`), a thought bubble (`thought`) and a figure
//! breaking up over the scene without it (`glitch`; glitch). Each op is numbers alone, worked out by the cut
//! (which frame shows what, how far a move has come); the other shot's picture is a kit::Plate, its frame effects drawn
//! on it first (shaders/fx_cut.wgsl).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::vsticker::Video;
use super::kit::{self, Plate, Source};
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect, Input};

pub(super) const SRC: Source = ("fx_cut", include_str!("../shaders/fx_cut.wgsl"));

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(super) struct Params {
    pub w: u32,
    pub h: u32,
    pub n: u32,
    pub flag: u32,
    pub sw: u32,
    pub sh: u32,
    pub m: i32,
    pub k: i32,
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub colour: [f32; 4],
}

/// A colour and its width in px.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Stroke {
    pub width: f64,
    pub color: [f32; 3],
}

// ---------------------------------------------------------------------------------------------------- split
/// One panel of a split: whose it is, where it starts along the split and how long it is (px, sub-pixel), and where its
/// picture's first pixel lies (transition.split_panels, panel_offset).
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Panel {
    pub inner: bool,
    pub start: f64,
    pub size: f64,
    pub at: f64,
}

/// The host's picture and another's side by side (`across`: left and right, else above and below), the dividers laid
/// over where they meet. The inner picture is a shot's plate or a clip's frame fitted to the panel.
#[derive(Debug, Clone, Deserialize)]
pub struct Split {
    pub across: bool,
    pub panels: Vec<Panel>,
    #[serde(default)]
    pub plate: Plate,
    #[serde(default)]
    pub clip: Option<Video>,
    #[serde(default)]
    pub divider: Option<Stroke>,
    #[serde(default)]
    pub dividers: Vec<f64>,
}

impl Effect for Split {
    fn inputs(&self) -> Vec<Input> {
        match &self.clip {
            Some(c) => vec![c.part.input()],
            None => self.plate.inputs(),
        }
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let (inner, (sw, sh)) = match &self.clip {
            Some(c) => (c.draw(cx, &files[0])?, (c.size[0], c.size[1])),
            None => (self.plate.draw(cx, files)?, (w, h)),
        };
        let mut rows: Vec<[f32; 4]> = self.panels.iter()
            .map(|p| [p.start as f32, (p.start + p.size) as f32, kit::round(p.at) as f32, p.inner as u32 as f32]).collect();
        let half = self.divider.map_or(0.0, |d| d.width / 2.0);
        if self.divider.is_some() {
            rows.extend(self.dividers.iter().map(|&s| [(s - half) as f32, (s + half) as f32, 0.0, 2.0]));
        }
        let p = Params { w, h, n: rows.len() as u32, flag: self.across as u32, sw, sh,
                         colour: kit::v4(self.divider.map_or([0.0; 3], |d| d.color)), ..Default::default() };
        let table = cx.table("cut.panels", &rows);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "split", &p, &[(1, &src), (2, &dst), (3, &inner), (4, &table)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- slash
/// The new shot uncovered behind a slanted line moving across: `normal` its unit normal, `pos` how far along it the
/// line's middle is (px from the frame's middle), then the bands laid over both, in order: (middle along the normal,
/// width in px, colour).
#[derive(Debug, Clone, Deserialize)]
pub struct Slash {
    pub normal: [f64; 2],
    pub pos: f64,
    pub bands: Vec<(f64, f64, [f32; 3])>,
    #[serde(default)]
    pub plate: Plate,
}

impl Effect for Slash {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let plate = self.plate.draw(cx, files)?;
        let mut rows = vec![[0.0f32; 4]];
        for (mid, width, c) in &self.bands {
            rows.push([*mid as f32, (width / 2.0) as f32, 0.0, 0.0]);
            rows.push(kit::v4(*c));
        }
        let table = cx.table("cut.bands", &rows);
        let p = Params { w, h, n: self.bands.len() as u32, a: [self.normal[0] as f32, self.normal[1] as f32, self.pos as f32, 0.0],
                         ..Default::default() };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "slash", &p, &[(1, &src), (2, &dst), (3, &plate), (4, &table)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- whip
/// Both shots on one strip whipped past the lens: `across` along the rows, `first` whether the old shot is the strip's
/// first half, `start` where the frame begins on it (px), `blur` how long the smear is (whole px).
#[derive(Debug, Clone, Deserialize)]
pub struct Whip {
    pub across: bool,
    pub first: bool,
    pub start: f64,
    pub blur: i64,
    #[serde(default)]
    pub plate: Plate,
}

impl Effect for Whip {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let plate = self.plate.draw(cx, files)?;
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let (a, b) = if self.first { (&src, &plate) } else { (&plate, &src) };
        let (lines, span) = if self.across { (h, w) } else { (w, h) };
        let sums = cx.scratch("cut.sums", plane_bytes(lines, 2 * span + 1));
        let start = self.start;
        let p = Params { w, h, n: span, flag: self.across as u32, k: self.blur.max(1) as i32,
                         a: [start.floor() as f32, (start - start.floor()) as f32, 0.0, 0.0], ..Default::default() };
        let k = cx.kernel(SRC.0, SRC.1, "whip_sum");
        let u = cx.uniform(&p);
        cx.pass(&k, &[(0, &u), (1, a), (2, &sums), (3, b)], (lines.div_ceil(64), 1));
        kit::pass(cx, SRC, "whip", &p, &[(1, &sums), (2, &dst)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- slice
/// The old shot cut in two through `centre` (px) along the line whose unit normal is `normal`, its halves moved apart:
/// how far each has gone (px along the normal, against it), and the paper edge along the cut.
#[derive(Debug, Clone, Deserialize)]
pub struct Slice {
    pub centre: [f64; 2],
    pub normal: [f64; 2],
    pub gone: [f64; 2],
    #[serde(default)]
    pub edge: Option<Stroke>,
    #[serde(default)]
    pub plate: Plate,
}

impl Effect for Slice {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let plate = self.plate.draw(cx, files)?;
        let e = self.edge.unwrap_or(Stroke { width: 0.0, color: [0.0; 3] });
        let p = Params {
            w, h, a: [self.centre[0] as f32, self.centre[1] as f32, self.normal[0] as f32, self.normal[1] as f32],
            b: [self.gone[0] as f32, self.gone[1] as f32, e.width as f32, 0.0], colour: kit::v4(e.color), ..Default::default()
        };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "slice", &p, &[(1, &src), (2, &dst), (3, &plate)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- spin
/// The picture turned about `centre` (px) by `turn` degrees at `scale`, smeared from `smear[0]` to `smear[1]` degrees
/// about it; past its edges it is mirrored, or `back`.
#[derive(Debug, Clone, Deserialize)]
pub struct Spin {
    pub centre: [f64; 2],
    pub turn: f64,
    pub scale: f64,
    pub smear: [f64; 2],
    #[serde(default)]
    pub back: Option<[f32; 3]>,
}

const SMEAR_STEP: f64 = 1.5;
const MAX_TAPS: u32 = 2048;
const BORDER_REFLECT_101: u32 = 4;

/// cv2.getRotationMatrix2D: the map that turns by `angle` degrees at `scale` about `c`.
pub fn rotation(c: [f64; 2], angle: f64, scale: f64) -> [f64; 6] {
    let c = c.map(|v| v as f32 as f64);
    let (s, k) = angle.to_radians().sin_cos();
    let (a, b) = (k * scale, s * scale);
    [a, b, (1.0 - a) * c[0] - b * c[1], -b, a, b * c[0] + (1.0 - a) * c[1]]
}

impl Effect for Spin {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let c = self.centre;
        let [lo, hi] = self.smear;
        let border = if self.back.is_some() { figure::BORDER_CONSTANT } else { BORDER_REFLECT_101 };
        let value = self.back.unwrap_or([0.0; 3]);
        let radius = [-0.5, w as f64 - 0.5].iter().flat_map(|x| [-0.5, h as f64 - 0.5].map(|y| (x - c[0]).hypot(y - c[1])))
            .fold(0.0, f64::max);
        let sweep = (hi - lo).to_radians() * radius;
        let mut taps = if sweep <= SMEAR_STEP { 1 } else { MAX_TAPS.min(1 << (sweep / SMEAR_STEP).log2().ceil() as u32) };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        if taps == 1 {
            let m = rotation(c, -(self.turn + (lo + hi) / 2.0), self.scale);
            warp(cx, &src, (w, h), &dst, (w, h), &figure::inverse64(&m), border, value);
            return Ok(Drawn::Dst);
        }
        // a square big enough that nothing turned about the centre leaves it, smeared by halves
        let r = radius.ceil() + 2.0;
        let pad = |v: f64| (r - v.floor()).max(0.0) as u32;
        let (pl, pt) = (pad(c[0]), pad(c[1]));
        let big = (w + pl + pad(w as f64 - 1.0 - c[0]), h + pt + pad(h as f64 - 1.0 - c[1]));
        let mut m = rotation(c, -(self.turn + lo + (hi - lo) / taps as f64 / 2.0), self.scale);
        m[2] += pl as f64;
        m[5] += pt as f64;
        let n = plane_bytes(big.0, big.1);
        let (acc, turned) = (cx.scratch("cut.spin", n), cx.scratch("cut.turned", n));
        warp(cx, &src, (w, h), &acc, big, &figure::inverse64(&m), border, value);
        let (centre, mut turn) = ([c[0] + pl as f64, c[1] + pt as f64], (hi - lo) / 2.0);
        while taps > 1 {
            warp(cx, &acc, big, &turned, big, &figure::inverse64(&rotation(centre, -turn, 1.0)), figure::BORDER_REPLICATE,
                 [0.0; 3]);
            kit::average(cx, &acc, &turned, big);
            turn /= 2.0;
            taps /= 2;
        }
        let p = Params { w, h, sw: big.0, m: pl as i32, k: pt as i32, ..Default::default() };
        kit::pass(cx, SRC, "crop", &p, &[(1, &acc), (2, &dst)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- glitch
/// The figure that breaks up and is gone (glitch.frame): frame `k` of `n`, the scene without it (`bare`), how
/// far its bands jump (a share of the width), how far its colour ghosts stand off (px) and their two colours.
#[derive(Debug, Clone, Deserialize)]
pub struct Glitch {
    #[serde(default)]
    pub bare: Plate,
    pub k: i64,
    pub n: i64,
    pub seed: u64,
    pub shift: f64,
    pub split: f64,
    pub colors: [[f32; 3]; 2],
}

impl Effect for Glitch {
    fn inputs(&self) -> Vec<Input> {
        self.bare.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (w, h) = (cx.w, cx.h);
        let bare = self.bare.draw(cx, files)?;
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let gone = |cx: &mut Ctx| {
            figure::copy(cx, &bare, &dst, w, h);
            Ok(Drawn::Dst)
        };
        if self.k >= self.n - 1 {
            return gone(cx);
        }
        // where the figure is: a bit a pixel over half covered, and whether it is anywhere at all
        let words = w.div_ceil(32);
        let bits = cx.scratch("cut.bits", (words * h + 1) as u64 * 4);
        cx.enc.clear_buffer(&bits, 0, None);
        let base = Params { w, h, n: words, ..Default::default() };
        let k = cx.kernel(SRC.0, SRC.1, "glitch_bits");
        let u = cx.uniform(&base);
        cx.pass(&k, &[(0, &u), (1, &src), (3, &bare), (5, &bits)], (words.div_ceil(8), h.div_ceil(8)));
        let got = cx.read_back(&bits, (words * h + 1) as u64 * 4)?;
        let got: Vec<u32> = bytemuck::pod_collect_to_vec(&got);
        if got[(words * h) as usize] == 0 {
            return Ok(Drawn::Src);
        }
        let mut rng = Rng::new(&[self.seed, self.k as u64][..]);
        let u = self.k as f64 / (self.n - 1) as f64;
        let roll = rng.random();
        if self.k > 0 && roll < 0.12 + 0.3 * u {
            return gone(cx);
        }
        if roll > 1.0 - 0.15 * (1.0 - u) {
            return Ok(Drawn::Src);
        }
        let power = (0.35 + 1.3 * u).min(1.0);
        let drop = u.powf(1.3);
        // each row's jump (px), or that it is dropped
        const DROPPED: i32 = i32::MAX;
        let mut bands = Vec::new();
        let mut y = 0i64;
        while y < h as i64 {
            let y1 = (h as i64).min(y + kit::round(rng.uniform(0.012, 0.07) * h as f64).max(1));
            bands.push((y, y1));
            y = y1;
        }
        let mut jumps = vec![0i32; h as usize];
        for (y0, y1) in bands {
            let dropped = rng.random() < drop;
            let jump = rng.random() < 0.45;
            let dx = if jump { kit::round(rng.uniform(-1.0, 1.0) * self.shift * w as f64 * power) as i32 } else { 0 };
            jumps[y0 as usize..y1 as usize].fill(if dropped { DROPPED } else { dx });
        }
        let covered = |y: usize| {
            let (row, dx) = (&got[y * words as usize..(y + 1) * words as usize], jumps[y]);
            (0..w as i64).filter(move |&x| {
                let from = x - dx as i64;
                dx != DROPPED && (0..w as i64).contains(&from) && row[from as usize / 32] >> (from % 32) & 1 != 0
            })
        };
        let counts: Vec<usize> = (0..h as usize).map(|y| covered(y).count()).collect();
        let total: usize = counts.iter().sum();
        let mut blocks: Vec<[f32; 4]> = Vec::new();
        for _ in 0..rng.integers(0, 3) {
            if total == 0 {
                break;
            }
            let mut i = rng.index(total);
            let y = counts.iter().position(|&c| if i < c { true } else { i -= c; false }).unwrap();
            let x = covered(y).nth(i).unwrap();
            let bh = kit::round(rng.uniform(0.01, 0.03) * h as f64).max(1);
            let bw = kit::round(rng.uniform(0.04, 0.14) * w as f64).max(1);
            let (y0, x0) = ((y as i64 - bh / 2).max(0), (x - bw / 2).max(0));
            blocks.push([x0 as f32, y0 as f32, (x0 + bw) as f32, (y0 + bh) as f32]);
            blocks.push(kit::v4(self.colors[rng.integers(0, 2) as usize]));
        }
        let count = blocks.len() as u32 / 2;
        blocks.push([0.0; 4]);
        let (jumps, blocks) = (cx.table("cut.jumps", &jumps), cx.table("cut.blocks", &blocks));
        let p = Params { n: count, m: kit::round(self.split * (0.5 + power)) as i32, a: kit::v4(self.colors[0]),
                         b: kit::v4(self.colors[1]), ..base };
        kit::pass(cx, SRC, "glitch", &p, &[(1, &src), (2, &dst), (3, &bare), (4, &blocks), (6, &jumps)], (w, h));
        Ok(Drawn::Dst)
    }
}

// ---------------------------------------------------------------------------------------------------- thought
/// A thought bubble (cutfx.CutFx._insert): the cloud another shot shows in, dots leading to it from who thinks it.
/// `anchor` the head (px) and `per_metre` frame heights a metre there; the bubble's `size` (frame heights), `ratio` and
/// `offset` (frame heights) as the output has them; its outline; how big its dots and bubble are now, and with `p` how
/// far it has grown to fill the frame, turned by `turn` degrees at the end.
#[derive(Debug, Clone, Deserialize)]
pub struct Thought {
    pub anchor: [f64; 2],
    pub per_metre: f64,
    pub radius: f64,
    pub size: f64,
    pub ratio: f64,
    pub offset: [f64; 2],
    pub outline: Stroke,
    pub dots: [f64; 3],
    pub bubble: f64,
    #[serde(default)]
    pub p: Option<f64>,
    #[serde(default)]
    pub turn: f64,
    #[serde(default)]
    pub plate: Plate,
}

pub(super) const COVER_MARGIN: f64 = 1.02;

/// matte.CloudField: the bubble's outline as lumps round an ellipse: the ellipse's half axes, then each lump
/// (x, y, radius).
fn cloud(a: f64, b: f64) -> ([f64; 2], Vec<[f64; 3]>) {
    let tau = 2.0 * std::f64::consts::PI;
    let r = 0.34 * b;
    let (ea, eb) = ((a - r).max(1e-3), (b - r).max(1e-3));
    let n = kit::round(tau * ((ea * ea + eb * eb) / 2.0).sqrt() / (1.35 * r)).max(8);
    ([ea, eb], (0..n).map(|i| {
        let th = tau * (i as f64 + 0.5) / n as f64;
        [ea * th.cos(), eb * th.sin(), r * (1.0 + 0.10 * (2.3 * i as f64 + 0.4).sin())]
    }).collect())
}

/// matte.CloudField.sample.
fn cloud_at((e, lumps): &([f64; 2], Vec<[f64; 3]>), x: f64, y: f64) -> f64 {
    let k0 = (x / e[0]).hypot(y / e[1]);
    let k1 = (x / (e[0] * e[0])).hypot(y / (e[1] * e[1]));
    let d = if k1 > 1e-9 { k0 * (k0 - 1.0) / k1 } else { -e[0].min(e[1]) };
    lumps.iter().fold(d, |d, l| d.min((x - l[0]).hypot(y - l[1]) - l[2]))
}

/// matte.cover_scale of a cloud set in the middle of the frame and turned by `turn` degrees: how many times its
/// size it must be to cover every pixel.
fn cover_scale(field: &([f64; 2], Vec<[f64; 3]>), w: u32, h: u32, turn: f64) -> f64 {
    let (s, c) = turn.to_radians().sin_cos();
    let side = |n: u32| {
        let m = n.min(240);
        (0..m).map(move |i| i as f64 * (n as f64 - 1.0) / (m as f64 - 1.0) - (n as f64 - 1.0) / 2.0)
    };
    let covered = |scale: f64| {
        side(h).all(|dy| side(w).all(|dx| {
            cloud_at(field, (c * dx + s * dy) / scale, (-s * dx + c * dy) / scale) * scale <= -1.5
        }))
    };
    let (mut lo, mut hi) = (1.0e-3f64, 1.0e4f64);
    for _ in 0..40 {
        let mid = (lo * hi).sqrt();
        if covered(mid) { hi = mid } else { lo = mid }
    }
    hi
}

/// `cover_scale` by its arguments' bits: the same for every frame of a bubble that grows.
static COVERS: Mutex<Option<HashMap<[u64; 4], f64>>> = Mutex::new(None);

impl Effect for Thought {
    fn inputs(&self) -> Vec<Input> {
        self.plate.inputs()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (wi, hi) = (cx.w, cx.h);
        let (w, h) = (wi as f64, hi as f64);
        let ring = self.outline.width;
        let b = self.size * h / 2.0;
        let a = b * self.ratio;
        let pad = ring + 0.015 * h;
        let mid = [(w - 1.0) / 2.0, (h - 1.0) / 2.0];
        let clamp = |v: f64, half: f64, n: f64| if half + pad > (n - 1.0) / 2.0 { (n - 1.0) / 2.0 } else {
            v.max(half + pad).min(n - 1.0 - half - pad)
        };
        let at = [clamp(self.anchor[0] + self.offset[0] * h, a, w), clamp(self.anchor[1] + self.offset[1] * h, b, h)];
        let (dx, dy) = (at[0] - self.anchor[0], at[1] - self.anchor[1]);
        let dist = dx.hypot(dy);
        let reach = (self.radius * self.per_metre * h).min(dist);
        let start = if dist > 1e-3 { [self.anchor[0] + dx / dist * reach, self.anchor[1] + dy / dist * reach] } else { self.anchor };
        // the dots from the head to the bubble's edge (CutFx._dots)
        let mut rows: Vec<[f32; 4]> = Vec::new();
        let (dx, dy) = (start[0] - at[0], start[1] - at[1]);
        let dist = dx.hypot(dy);
        if dist >= 1e-3 {
            let (ux, uy) = (dx / dist, dy / dist);
            let gap = dist - 1.0 / (ux / a).hypot(uy / b);
            if gap >= 3.0 {
                for (((share, base), cap), s) in [0.12, 0.40, 0.75].iter().zip([0.12, 0.19, 0.28]).zip([0.085, 0.13, 0.18])
                    .zip(self.dots) {
                    let along = dist - share * gap;
                    if s > 0.01 {
                        rows.push([(at[0] + ux * along) as f32, (at[1] + uy * along) as f32,
                                   ((base * b).min(cap * gap) * s) as f32, 0.0]);
                    }
                }
            }
        }
        let dots = rows.len() as u32;
        let field = cloud(a, b);
        let fit = (2.0 * a / w).max(2.0 * b / h) * 1.04;
        let (centre, scale, turn, k) = match self.p {
            Some(p) => {
                let key = [a.to_bits(), b.to_bits(), self.turn.to_bits(), (wi as u64) << 32 | hi as u64];
                let known = COVERS.lock().unwrap().get_or_insert_default().get(&key).copied();
                let top = known.unwrap_or_else(|| {
                    let v = cover_scale(&field, wi, hi, self.turn) * COVER_MARGIN;
                    COVERS.lock().unwrap().get_or_insert_default().insert(key, v);
                    v
                });
                ([at[0] + (mid[0] - at[0]) * p, at[1] + (mid[1] - at[1]) * p], top.powf(p), self.turn * p, fit * (1.0 / fit).powf(p))
            }
            None => (at, self.bubble, 0.0, fit * self.bubble),
        };
        let shown = scale >= 0.01;
        let picture = if shown {
            let pic = self.plate.draw(cx, files)?;
            if (k - 1.0).abs() > 1e-4 || (centre[0] - mid[0]).abs() > 1e-3 || (centre[1] - mid[1]).abs() > 1e-3 {
                kit::warp_scaled(cx, &pic, centre, k, 0)
            } else {
                pic
            }
        } else {
            cx.src.clone()
        };
        rows.push([field.0[0] as f32, field.0[1] as f32, 0.0, 0.0]);
        rows.extend(field.1.iter().map(|l| [l[0] as f32, l[1] as f32, l[2] as f32, 0.0]));
        let table = cx.table("cut.cloud", &rows);
        let (s, c) = turn.to_radians().sin_cos();
        let p = Params { w: wi, h: hi, n: dots, flag: shown as u32, m: field.1.len() as i32,
                         a: [centre[0] as f32, centre[1] as f32, scale.max(1e-6) as f32, ring as f32],
                         b: [c as f32, s as f32, 0.0, 0.0], colour: kit::v4(self.outline.color), ..Default::default() };
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        kit::pass(cx, SRC, "thought", &p, &[(1, &src), (2, &dst), (3, &picture), (4, &table)], (wi, hi));
        Ok(Drawn::Dst)
    }
}
