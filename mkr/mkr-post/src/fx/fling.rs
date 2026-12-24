//! fling: stickers thrown at the lens on the hits (sheet.FrameFx._fling, sheet: fling_items, fling_at;
//! shaders/fx_fling.wgsl), each smeared over the shutter: laid at up to 16 moments of it and averaged. `throws` says
//! which stickers fly on a frame and what tile each wants; the tiles themselves are made once by who plans the frame.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{self, Shadow, plane_bytes};
use super::kit::{self, Source};
use super::peel::Pull;
use super::{Ctx, Decoded, Drawn, Effect, Input};

const SRC: Source = ("fx_fling", include_str!("../shaders/fx_fling.wgsl"));
const SAMPLES: usize = 16;
const SIZE_STEP: f64 = 1.25;
const SHUTTER: f64 = 0.5;
const RIM_AT: f64 = 0.1;
const UP: f64 = 0.55;
const POP: f64 = 0.05;
const STAGGER: f64 = 0.06;
const FLIP: f64 = 0.07;
const AIM: f64 = 0.8;

/// The entry (sheet's normalised `fling`): what `throws` needs of it; `edge` its rim's width (px).
#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub seed: u64,
    pub count: usize,
    pub spread: f64,
    pub grow: f64,
    pub flip: f64,
    pub shapes: Vec<String>,
    pub spin: f64,
    pub life: f64,
    pub away: bool,
    pub size: f64,
    #[serde(default)]
    pub aimed: usize,
}

/// One sticker's tile (rgb premultiplied and its coverage, w x h x 4 float32; its rim's coverage, w x h x 4 with .x,
/// none without a rim): files kept from frame to frame, its size and the point of it that is placed.
#[derive(Debug, Clone, Deserialize)]
pub struct Tile {
    pub rgba: String,
    #[serde(default)]
    pub ring: Option<String>,
    pub size: [u32; 2],
    pub anchor: [f64; 2],
}

/// One sticker at one moment of the shutter: where it is (px), turned (degrees), how much larger than its tile across
/// and down, how lit, its shadow; `over` it shows its back.
#[derive(Debug, Clone, Deserialize)]
pub struct Moment {
    pub at: [f64; 2],
    pub angle: f64,
    pub scale: [f64; 2],
    pub shade: f32,
    #[serde(default)]
    pub over: bool,
    #[serde(default)]
    pub shadow: Option<Shadow>,
}

/// A sticker in flight: its tile (an index of Fling::tiles) and its moments.
#[derive(Debug, Clone, Deserialize)]
pub struct Thrown {
    pub tile: usize,
    pub moments: Vec<Moment>,
    /// It is coming off the picture, rolled up.
    #[serde(default)]
    pub pull: Option<Pull>,
}

/// A sticker in flight before it has a tile: the shape and the colour (picked round and round from its list) it wants,
/// the size (px) its tile is cut at and its rim's width there.
pub struct Throw {
    pub shape: String,
    pub color: usize,
    pub size: i64,
    pub rim: f64,
    pub moments: Vec<Moment>,
}

struct Item {
    t0: f64,
    v: [f64; 2],
    shape: usize,
    color: usize,
    size: f64,
    angle: f64,
    spin: f64,
    flip: Option<f64>,
}

struct Pose {
    off: [f64; 2],
    scale: f64,
    angle: f64,
    face: f64,
    depth: f64,
}

impl Entry {
    fn items(&self, times: &[f64], aim: Option<[f64; 2]>) -> Vec<Item> {
        let tau = 2.0 * std::f64::consts::PI;
        let mut out = Vec::new();
        for (i, &h) in times.iter().enumerate() {
            let mut rng = Rng::new(&[self.seed, i as u64, 11][..]);
            let a0 = rng.uniform(0.0, tau);
            for k in 0..self.count {
                let a = a0 + tau * (k as f64 + rng.uniform(-0.3, 0.3)) / self.count as f64;
                let v = [a.cos(), a.sin() - UP];
                let r = self.spread * rng.uniform(0.8, 1.3) / (v[0] * v[0] + v[1] * v[1]).sqrt();
                let mut v = [v[0] * r, v[1] * r];
                if let Some(aim) = aim.filter(|_| k < self.aimed) {
                    let z = 1.0 - (1.0 - 1.0 / self.grow) * AIM;
                    let jitter = rng.normals(0.0, 0.004, 2);
                    v = [aim[0] * z / AIM + jitter[0], aim[1] * z / AIM + jitter[1]];
                }
                let flips = rng.random() < self.flip;
                out.push(Item {
                    t0: h + rng.uniform(0.0, STAGGER), v, shape: rng.integers(0, self.shapes.len() as i64) as usize,
                    color: rng.integers(0, 1 << 16) as usize, size: rng.uniform(0.8, 1.2), angle: rng.uniform(-30.0, 30.0),
                    spin: self.spin * rng.uniform(-1.0, 1.0), flip: flips.then(|| rng.uniform(0.15, 0.6) * self.life),
                });
            }
        }
        out
    }

    fn pose(&self, it: &Item, t: f64) -> Option<Pose> {
        let age = t - it.t0;
        if !(0.0..=self.life).contains(&age) {
            return None;
        }
        let (u, pop) = if self.away { (1.0 - age / self.life, self.life - age) } else { (age / self.life, age) };
        let z = 1.0 - (1.0 - 1.0 / self.grow) * u;
        let pop = 1.0 - (1.0 - (pop / POP).min(1.0)).powi(3);
        let face = it.flip.map_or(1.0, |f| (2.0 * std::f64::consts::PI * ((age - f) / FLIP).clamp(0.0, 1.0)).cos());
        Some(Pose { off: [it.v[0] * u / z, it.v[1] * u / z], scale: self.size * it.size * pop / z,
                    angle: it.angle + it.spin * age, face, depth: z })
    }

    /// The stickers in flight at clip second `t` on a `w` x `h` frame, the furthest first: thrown at `times` (s) from
    /// `centre` (px), the first of each hit past `aim` (px); `edge` the rim's width (px), `shadow` a resting sticker's.
    #[allow(clippy::too_many_arguments)]
    pub fn throws(&self, times: &[f64], t: f64, fps: f64, (w, h): (u32, u32), centre: [f64; 2], aim: Option<[f64; 2]>,
                  edge: Option<f64>, shadow: Option<&Shadow>) -> Vec<Throw> {
        let hf = h as f64;
        let px = w.min(h) as f64 / 1080.0;
        let aim = aim.map(|a| [(a[0] - centre[0]) / hf, (a[1] - centre[1]) / hf]);
        let mut live: Vec<(Item, Pose)> = self.items(times, aim).into_iter().filter_map(|it| self.pose(&it, t).map(|p| (it, p))).collect();
        live.sort_by(|a, b| b.1.depth.total_cmp(&a.1.depth));
        let dt = SHUTTER / fps;
        live.iter().map(|(it, s)| {
            let at = |tau: f64| self.pose(it, tau);
            let off = |p: Option<Pose>| p.map_or(s.off, |p| p.off);
            let (a, b) = (off(at(t - 0.5 * dt)), off(at(t + 0.5 * dt)));
            let gone = ((b[0] - a[0]) * hf).hypot((b[1] - a[1]) * hf);
            let n = ((gone / (4.0 * px)).ceil() as usize).clamp(1, SAMPLES);
            let q = SIZE_STEP.powi(((s.scale * hf).max(2.0).ln() / SIZE_STEP.ln()).ceil() as i32);
            let moments = (0..n).map(|i| {
                let tau = if n > 1 { t + ((i as f64 + 0.5) / n as f64 - 0.5) * dt } else { t };
                let own = at(tau);
                let p = own.as_ref().unwrap_or(s);
                let k = p.scale * hf / q;
                let m = p.scale / self.size;
                Moment {
                    at: [centre[0] + p.off[0] * hf, centre[1] + p.off[1] * hf], angle: p.angle,
                    scale: [k * p.face.abs().max(0.04), k], shade: (0.82 + 0.18 * p.face.abs()) as f32, over: p.face < 0.0,
                    shadow: shadow.map(|d| Shadow { offset: d.offset.map(|v| v * m), blur: d.blur * m, ..*d }),
                }
            }).collect();
            Throw { shape: self.shapes[it.shape].clone(), color: it.color, size: kit::round(q),
                    rim: edge.map_or(0.0, |e| e * q / (RIM_AT * hf)), moments }
        }).collect()
    }
}

/// The stickers of a frame, in the order they are laid; `edge` their rim's colour.
#[derive(Debug, Clone, Deserialize)]
pub struct Fling {
    pub tiles: Vec<Tile>,
    pub thrown: Vec<Thrown>,
    #[serde(default)]
    pub edge: Option<[f32; 3]>,
    pub s: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
    x0: u32,
    y0: u32,
    ring: u32,
    over: u32,
    m: [f32; 4],
    o: [f32; 4],
    colour: [f32; 4],
    shadow: [f32; 4],
}

impl Tile {
    fn inputs(&self) -> Vec<Input> {
        let count = (self.size[0] * self.size[1] * 4) as usize;
        std::iter::once(&self.rgba).chain(&self.ring).map(|p| Input::Kept { path: p.clone(), count }).collect()
    }
}

impl Effect for Fling {
    fn inputs(&self) -> Vec<Input> {
        self.tiles.iter().flat_map(Tile::inputs).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 || self.thrown.is_empty() {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, w, h);
        let mut rest = files;
        let mut tiles = Vec::new();
        for t in &self.tiles {
            let inputs = t.inputs();
            let (mine, more) = rest.split_at(inputs.len());
            rest = more;
            let up: Vec<wgpu::Buffer> = inputs.iter().zip(mine).map(|(i, d)| cx.upload(i, d)).collect();
            tiles.push(up);
        }
        for it in &self.thrown {
            let tile = &self.tiles[it.tile];
            let up = &tiles[it.tile];
            let [tw, th] = tile.size.map(|v| v as f64);
            let ring = up.get(1).is_some() && self.edge.is_some();
            // where all its moments can reach, and each one's map from the frame back to the tile
            let mut area = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
            let mut maps = Vec::new();
            for m in &it.moments {
                let (sin, cos) = m.angle.to_radians().sin_cos();
                let [sx, sy] = m.scale;
                let a = [sx * cos, sx * sin, -sy * sin, sy * cos];
                let o = [m.at[0] - a[0] * tile.anchor[0] - a[1] * tile.anchor[1], m.at[1] - a[2] * tile.anchor[0] - a[3] * tile.anchor[1]];
                let grow = m.shadow.map_or(0.0, |s| s.offset[0].hypot(s.offset[1]) + 4.0 * s.blur) + 2.0;
                for (x, y) in [(0.0, 0.0), (tw, 0.0), (0.0, th), (tw, th)] {
                    let q = [a[0] * x + a[1] * y + o[0], a[2] * x + a[3] * y + o[1]];
                    area = [area[0].min(q[0] - grow), area[1].min(q[1] - grow), area[2].max(q[0] + grow), area[3].max(q[1] + grow)];
                }
                let d = 1.0 / (a[0] * a[3] - a[1] * a[2]);
                let i = [a[3] * d, -a[1] * d, -a[2] * d, a[0] * d];
                maps.push((i, [-i[0] * o[0] - i[1] * o[1], -i[2] * o[0] - i[3] * o[1]]));
            }
            let (x0, y0) = (area[0].floor().max(0.0), area[1].floor().max(0.0));
            let (x1, y1) = (area[2].ceil().min(w as f64), area[3].ceil().min(h as f64));
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let (bw, bh) = ((x1 - x0) as u32, (y1 - y0) as u32);
            let n = plane_bytes(bw, bh);
            let (one, cast, sum, t) = (cx.scratch("fling.one", n), cx.scratch("fling.cast", n), cx.scratch("fling.sum", n), cx.scratch("kit.t", n));
            figure::fill(cx, &sum, bw, bh, [0.0; 3]);
            for (m, (i, o)) in it.moments.iter().zip(&maps) {
                let edge = self.edge.unwrap_or([1.0; 3]);
                let shade = m.shade;
                let mut p = Params {
                    w: bw, h: bh, tw: tile.size[0], th: tile.size[1], x0: x0 as u32, y0: y0 as u32, ring: ring as u32, over: m.over as u32,
                    m: i.map(|v| v as f32), o: [o[0] as f32, o[1] as f32, shade, m.scale[0].min(m.scale[1]) as f32],
                    colour: kit::v4(edge), shadow: [0.0; 4],
                };
                let rim = up.get(1).unwrap_or(&up[0]);
                kit::pass(cx, SRC, "sticker", &p, &[(1, &up[0]), (2, &one), (3, rim)], (bw, bh));
                if let Some(s) = m.shadow.filter(|s| s.alpha > 0.0) {
                    figure::shift(cx, &one, &cast, bw, bh, s.offset[0], s.offset[1]);
                    if s.blur > 0.3 {
                        figure::blur(cx, &cast, &cast, &t, bw, bh, s.blur);
                    }
                    p.shadow = [s.color[0], s.color[1], s.color[2], s.alpha as f32];
                }
                p.o[3] = 1.0 / it.moments.len() as f32;
                kit::pass(cx, SRC, "add", &p, &[(1, &one), (2, &sum), (3, &cast)], (bw, bh));
            }
            let p = Params { w: bw, h: bh, tw: w, th: h, x0: x0 as u32, y0: y0 as u32, ring: 0, over: 0, m: [0.0; 4], o: [0.0; 4],
                             colour: [0.0; 4], shadow: [0.0; 4] };
            match &it.pull {
                None => kit::pass(cx, SRC, "lay", &p, &[(1, &sum), (2, &dst)], (bw, bh)),
                Some(pull) => {
                    const ALONE: &str = "struct P { w: u32, h: u32, x0: u32, y0: u32, fw: u32, a: u32, b: u32, c: u32 }
                        @group(0) @binding(0) var<uniform> D: P;
                        @group(0) @binding(1) var<storage, read> s: array<vec4<f32>>;
                        @group(0) @binding(2) var<storage, read_write> o: array<vec4<f32>>;
                        @compute @workgroup_size(16, 16)
                        fn alone(@builtin(global_invocation_id) id: vec3<u32>) {
                            if (id.x < D.w && id.y < D.h) { o[(id.y + D.y0) * D.fw + id.x + D.x0] = s[id.y * D.w + id.x]; }
                        }";
                    let clear = cx.scratch("fling.alone", plane_bytes(w, h));
                    cx.enc.clear_buffer(&clear, 0, None);
                    kit::pass(cx, ("fling_alone", ALONE), "alone", &[bw, bh, x0 as u32, y0 as u32, w, 0, 0, 0], &[(1, &sum), (2, &clear)], (bw, bh));
                    pull.draw(cx, &clear, &dst)?;
                }
            }
        }
        if self.s < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.s);
        }
        Ok(Drawn::Dst)
    }
}
