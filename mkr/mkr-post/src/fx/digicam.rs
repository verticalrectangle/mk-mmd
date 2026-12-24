//! digicam: a cheap digital camera of the 2000s (eralook.digicam; shaders/fx_digicam.wgsl): the lens's barrel and
//! its purple fringes, the sensor's size and noise, a white balance that hunts, sharpening halos, JPEG's blocks (libjpeg's
//! own whole-number arithmetic, 4:2:0) and the date burnt into the corner.

use std::sync::Arc;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::figure::{self, plane_bytes};
use super::kit::{self, Source};
use super::lines::{self, Shape};
use super::warp::warp;
use super::{Ctx, Decoded, Drawn, Effect};

const SRC: Source = ("fx_digicam", include_str!("../shaders/fx_digicam.wgsl"));
const JPEG: Source = ("fx_jpeg", include_str!("../shaders/fx_jpeg.wgsl"));
const CA: f64 = 0.0022;
const BORDER_REFLECT_101: u32 = 4;

/// The entry (eralook's normalised `digicam`) on `frame`, clip second `t`; `px` a design px of the output,
/// `s` its strength.
#[derive(Debug, Clone, Deserialize)]
pub struct Digicam {
    pub index: u64,
    pub noise: f64,
    pub sharpen: f64,
    pub halo: f64,
    pub jpeg: u32,
    pub pixel: f64,
    pub fringe: f64,
    pub barrel: f64,
    pub wb: f64,
    pub hunt: f64,
    pub contrast: f64,
    #[serde(default)]
    pub date: Option<String>,
    pub corner: String,
    pub color: [f32; 3],
    pub size: f64,
    pub seed: u64,
    pub from: f64,
    pub frame: u64,
    pub t: f64,
    pub px: f64,
    pub s: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    flag: u32,
    a: [f32; 4],
    b: [f32; 4],
}

/// Where each strip of the float32 ziggurat ends without a look at its edge: numpy's own constants (BSD-3-Clause, the NumPy
/// developers). Worked out anew 118 of the 256 come out one off, and a frame that meets one leaves numpy's stream.
static ENDS: &[u8; 1024] = include_bytes!("../../data/ziggurat32.bin");

/// numpy's float32 normals (Generator.standard_normal(dtype=float32)): the ziggurat on halves of the stream's words.
pub(super) struct Normals {
    rng: Rng,
    kept: Option<u32>,
    k: [u32; 256],
    w: [f32; 256],
    f: [f32; 256],
}

impl Normals {
    pub(super) fn new(rng: Rng) -> Normals {
        const R: f64 = 3.654_152_885_361_009;
        const V: f64 = 0.00492867323399;
        let m = (1u32 << 23) as f64;
        let k = std::array::from_fn(|i| u32::from_le_bytes(ENDS.as_chunks::<4>().0[i]));
        let (mut w, mut f) = ([0f32; 256], [0f32; 256]);
        let gauss = |x: f64| (-0.5 * x * x).exp();
        let q = V / gauss(R);
        (w[0], f[0]) = ((q / m) as f32, 1.0);
        (w[255], f[255]) = ((R / m) as f32, gauss(R) as f32);
        let mut d = R;
        for i in (1..255).rev() {
            d = (-2.0 * (V / d + gauss(d)).ln()).sqrt();
            (w[i], f[i]) = ((d / m) as f32, gauss(d) as f32);
        }
        Normals { rng, kept: None, k, w, f }
    }

    /// The stream, for draws of other kinds after these (a half word drawn is lost to them, as numpy keeps it for its own).
    pub(super) fn done(self) -> Rng {
        self.rng
    }

    fn word(&mut self) -> u32 {
        self.kept.take().unwrap_or_else(|| {
            let v = self.rng.next_u64();
            self.kept = Some((v >> 32) as u32);
            v as u32
        })
    }

    fn unit(&mut self) -> f32 {
        (self.word() >> 8) as f32 * (1.0 / 16777216.0)
    }

    pub(super) fn next(&mut self) -> f32 {
        const R: f32 = 3.654_152_9;
        loop {
            let r = self.word();
            let i = (r & 0xff) as usize;
            let sign = (r >> 8) & 1 != 0;
            let mag = (r >> 9) & 0x007f_ffff;
            let x = mag as f32 * self.w[i];
            let x = if sign { -x } else { x };
            if mag < self.k[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let xx = -(1.0 / R) * (-self.unit()).ln_1p();
                    let yy = -(-self.unit()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (mag >> 8) & 1 != 0 { -(R + xx) } else { R + xx };
                    }
                }
            } else if f64::from((self.f[i - 1] - self.f[i]) * self.unit() + self.f[i]) < (-0.5 * f64::from(x) * f64::from(x)).exp() {
                return x;
            }
        }
    }
}

/// The seven-segment letters of a date (eralook.glyphs) in heights of the line: convex pieces, and how wide.
fn glyphs(text: &str) -> (Vec<Vec<[f64; 2]>>, f64) {
    const W: f64 = 0.58;
    const T: f64 = 0.13;
    const G: f64 = 0.025;
    let hseg = |xa: f64, xb: f64, y: f64| vec![[xa, y], [xa + T / 2.0, y - T / 2.0], [xb - T / 2.0, y - T / 2.0], [xb, y],
                                               [xb - T / 2.0, y + T / 2.0], [xa + T / 2.0, y + T / 2.0]];
    let vseg = |x: f64, ya: f64, yb: f64| vec![[x, ya], [x + T / 2.0, ya + T / 2.0], [x + T / 2.0, yb - T / 2.0], [x, yb],
                                               [x - T / 2.0, yb - T / 2.0], [x - T / 2.0, ya + T / 2.0]];
    let (left, right, top, bottom) = (T / 2.0, W - T / 2.0, T / 2.0, 1.0 - T / 2.0);
    let seg = |s: char| match s {
        'a' => hseg(left + G, right - G, top),
        'b' => vseg(right, top + G, 0.5 - G),
        'c' => vseg(right, 0.5 + G, bottom - G),
        'd' => hseg(left + G, right - G, bottom),
        'e' => vseg(left, 0.5 + G, bottom - G),
        'f' => vseg(left, top + G, 0.5 - G),
        _ => hseg(left + G, right - G, 0.5),
    };
    let (mut out, mut x) = (Vec::new(), 0.0);
    for ch in text.chars() {
        let segments = match ch {
            '0' => "abcdef", '1' => "bc", '2' => "abged", '3' => "abgcd", '4' => "fgbc", '5' => "afgcd", '6' => "afgedc",
            '7' => "abc", '8' => "abcdefg", '9' => "abcdfg", '-' => "g", _ => "",
        };
        let mut wide = W;
        let mut put = |p: Vec<[f64; 2]>| out.push(p.into_iter().map(|q| [q[0] + x, q[1]]).collect());
        segments.chars().for_each(|s| put(seg(s)));
        match ch {
            '\'' => {
                put(vec![[0.0, 0.0], [T, 0.0], [T * 0.7, 0.3], [0.0, 0.3]]);
                wide = T;
            }
            '/' => put(vec![[0.0, 1.0], [T * 1.2, 1.0], [W, 0.0], [W - T * 1.2, 0.0]]),
            '.' => {
                put(vec![[0.0, 1.0 - T], [T, 1.0 - T], [T, 1.0], [0.0, 1.0]]);
                wide = T;
            }
            ':' => {
                for y in [0.28, 0.72] {
                    put(vec![[0.0, y - T / 2.0], [T, y - T / 2.0], [T, y + T / 2.0], [0.0, y + T / 2.0]]);
                }
                wide = T;
            }
            ' ' => wide = W * 0.5,
            _ => {}
        }
        x += wide + 0.18;
    }
    (out, (x - 0.18).max(0.0))
}

/// libjpeg's quantisation tables at `quality` (natural order): luma, then chroma.
fn tables(quality: u32) -> Vec<i32> {
    const LUMA: [i32; 64] = [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87,
        80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92,
        95, 98, 112, 100, 103, 99,
    ];
    const CHROMA: [i32; 64] = [
        17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99,
    ];
    let q = quality.clamp(1, 100) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    LUMA.iter().chain(&CHROMA).map(|v| ((v * scale + 50) / 100).clamp(1, 255)).collect()
}

/// `pic` (w x h) once through a JPEG file of `quality` (cv2.imencode and imdecode), in place.
pub fn jpeg(cx: &mut Ctx, pic: &wgpu::Buffer, (w, h): (u32, u32), quality: u32) {
    // the planes: luma padded to whole 16 px units, then both chromas at half the size
    let (pw, ph) = (w.next_multiple_of(16), h.next_multiple_of(16));
    let planes = cx.scratch("jpeg.planes", (pw * ph) as u64 * 6);
    let table = cx.table("jpeg.tables", &tables(quality));
    let p = Params { w, h, n: pw, flag: ph, ..Default::default() };
    kit::pass(cx, JPEG, "split", &p, &[(1, pic), (3, &planes)], (pw, ph));
    kit::pass(cx, JPEG, "halve", &p, &[(3, &planes)], (pw / 2, ph / 2));
    let k = cx.kernel(JPEG.0, JPEG.1, "blocks");
    for (first, bw, bh, table_at) in [(0, pw, ph, 0), (pw * ph, pw / 2, ph / 2, 64), (pw * ph / 4 * 5, pw / 2, ph / 2, 64)] {
        let u = cx.uniform(&Params { w: bw, h: bh, n: first, flag: table_at, ..Default::default() });
        cx.pass(&k, &[(0, &u), (3, &planes), (4, &table)], (bw / 8, bh / 8));
    }
    kit::pass(cx, JPEG, "merge", &p, &[(2, pic), (3, &planes)], (w, h));
}

impl Digicam {
    /// eralook.wb_gains.
    fn gains(&self) -> [f64; 3] {
        let tau = 2.0 * std::f64::consts::PI;
        let p = Rng::new(&[self.seed, self.index, 51][..]).uniforms(0.0, tau, 2);
        let u = self.t - self.from;
        let s = (self.wb + self.hunt * 0.6 * ((tau * 0.17 * u + p[0]).sin() + 0.5 * (tau * 0.43 * u + p[1]).sin())).clamp(-1.0, 1.0);
        if s >= 0.0 { [1.0 + 0.16 * s, 1.0 + 0.03 * s, 1.0 - 0.24 * s] } else { [1.0 + 0.18 * s, 1.0 - 0.04 * s, 1.0 - 0.2 * s] }
    }
}

impl Effect for Digicam {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.s <= 0.0 {
            return Ok(Drawn::Src);
        }
        let (w, h) = (cx.w, cx.h);
        let (wf, hf) = (w as f64, h as f64);
        let n = plane_bytes(w, h);
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        let (a, b, t) = (cx.scratch("digicam.a", n), cx.scratch("digicam.b", n), cx.scratch("kit.t", n));
        // the lens
        let k = if self.barrel.abs() < 1e-4 { 0.0 } else { mk_base::np::round(self.barrel, 5) };
        kit::pass(cx, SRC, "barrel", &Params { w, h, a: [k as f32, ((wf - 1.0) / 2.0).hypot((hf - 1.0) / 2.0) as f32, 0.0, 0.0],
                                               ..Default::default() }, &[(1, &src), (2, &a)], (w, h));
        if self.fringe > 0.0 {
            let s = CA * self.fringe;
            let near = cx.scratch("digicam.near", n);
            for (z, to) in [(1.0 + s, &b), (1.0 - s, &near)] {
                let m = figure::inverse(&[z as f32, 0.0, ((1.0 - z) * (wf - 1.0) / 2.0) as f32, 0.0, z as f32,
                                          ((1.0 - z) * (hf - 1.0) / 2.0) as f32]);
                warp(cx, &a, (w, h), to, (w, h), &m, BORDER_REFLECT_101, [0.0; 3]);
            }
            let p = Params { w, h, a: [self.fringe as f32, 0.0, 0.0, 0.0], ..Default::default() };
            kit::pass(cx, SRC, "shift", &p, &[(1, &b), (2, &a), (3, &near)], (w, h));
            kit::pass(cx, SRC, "bright", &p, &[(1, &a), (2, &b)], (w, h));
            figure::blur(cx, &b, &near, &t, w, h, (2.5 * self.px).max(0.6));
            kit::pass(cx, SRC, "fringe", &p, &[(1, &near), (2, &a), (3, &b)], (w, h));
        }
        // the sensor
        let px = self.pixel * self.px;
        let side = |v: f64| kit::round(v / px).max(16) as u32;
        let (sw, sh) = (side(wf), side(hf));
        let small = if (sw, sh) == (w, h) { a.clone() } else {
            let small = cx.scratch("digicam.small", plane_bytes(sw, sh));
            if sw < w { figure::resize_area(cx, &a, (w, h), &small, (sw, sh)) } else { figure::resize_linear(cx, &a, (w, h), &small, (sw, sh)) }
            small
        };
        let g = self.gains();
        let mut p = Params { w: sw, h: sh, a: [g[0] as f32, g[1] as f32, g[2] as f32, self.contrast as f32],
                             b: [self.noise as f32, self.sharpen as f32, 0.0, 0.0], ..Default::default() };
        let (sn, st) = (plane_bytes(sw, sh), cx.scratch("digicam.chroma", n));
        let grain = if self.noise > 0.0 {
            let mut rng = Normals::new(Rng::new(&[self.seed, self.index, 41, self.frame][..]));
            let grain: Vec<f32> = (0..sw * sh).map(|_| rng.next()).collect();
            let (cw, ch) = ((sw / 3).max(2), (sh / 3).max(2));
            let chroma: Vec<[f32; 4]> = (0..cw * ch).map(|_| [rng.next(), rng.next(), 0.0, 0.0]).collect();
            let chroma = cx.table("digicam.chroma", &chroma);
            figure::resize_linear(cx, &chroma, (cw, ch), &st, (sw, sh));
            cx.table("digicam.grain", &grain)
        } else {
            cx.scratch("digicam.none", 16)
        };
        let shot = cx.scratch("digicam.shot", sn);
        kit::pass(cx, SRC, "expose", &p, &[(1, &small), (2, &shot), (3, &st), (4, &grain)], (sw, sh));
        if self.sharpen > 0.0 {
            kit::pass(cx, SRC, "luma_of", &p, &[(1, &shot), (2, &st)], (sw, sh));
            figure::blur(cx, &st, &b, &t, sw, sh, (self.halo / self.pixel).max(0.3));
            kit::pass(cx, SRC, "sharpen", &p, &[(1, &b), (2, &shot), (3, &st)], (sw, sh));
        }
        jpeg(cx, &shot, (sw, sh), self.jpeg);
        if (sw, sh) == (w, h) {
            figure::copy(cx, &shot, &dst, w, h);
        } else if sw < w {
            figure::resize_linear(cx, &shot, (sw, sh), &dst, (w, h));
        } else {
            figure::resize_area(cx, &shot, (sw, sh), &dst, (w, h));
        }
        // the date
        if let Some(text) = self.date.as_deref().filter(|t| !t.is_empty()) {
            let (pieces, wide) = glyphs(text);
            let high = self.size * 1080.0 * self.px;
            let lean = 8f64.to_radians().tan();
            let margin = 0.055 * wf.min(hf);
            let x0 = if self.corner.ends_with("right") { wf - margin - (wide + lean) * high } else { margin };
            let y0 = if self.corner.starts_with("bottom") { hf - margin - high } else { margin };
            let shapes: Vec<Shape> = pieces.iter().map(|p| Shape::Convex(p.iter().map(|q| {
                [x0 + (q[0] + (1.0 - q[1]) * lean) * high, y0 + q[1] * high].map(|v| kit::round(v * 16.0))
            }).collect(), 255)).collect();
            let mask = cx.scratch("digicam.date", lines::mask_bytes(1, w, h));
            lines::shapes(cx, &[&shapes], 4, (w, h), &mask);
            p = Params { w, h, a: kit::v4(self.color), ..Default::default() };
            kit::pass(cx, SRC, "widen", &p, &[(2, &a), (5, &mask)], (w, h));
            figure::blur(cx, &a, &b, &t, w, h, (0.22 * high * 0.5).max(0.6));
            kit::pass(cx, SRC, "burn", &p, &[(1, &b), (2, &dst), (3, &a)], (w, h));
        }
        kit::pass(cx, SRC, "clip", &Params { w, h, ..Default::default() }, &[(2, &dst)], (w, h));
        if self.s < 1.0 {
            figure::mix(cx, &src, &dst, w, h, self.s);
        }
        Ok(Drawn::Dst)
    }
}
