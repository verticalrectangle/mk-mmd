//! A video laid in the frame as a sticker: the part of it that shows, its map, its outline, and the box it, its rim and its
//! shadow reach.

use std::f64::consts::PI;

use mk_base::np;
use mkr_post::fx::{figure, letters, vsticker as post};

use super::masked;
use super::parts::{Affine, Edge, Shadow, carried, compose};
use super::run::{Clip, around, round};
use super::{FrameFx, f32s, skydraw};

/// A sticker's shadow is drawn as far as this many sigmas of its blur, and all of it this many px round.
const REACH: f64 = 4.0;
const MARGIN: f64 = 3.0;
/// An outline is filled on a grid this many times finer.
const SUPER: f64 = 4.0;
/// A star's inner radius, a share of its outer, and how round its points are.
const STAR: [f64; 2] = [0.5, 0.11];

/// The part `crop` of a clip's frame `index`, filling `size` px, the part about `focus` where the shapes differ.
pub fn part(clip: &Clip, index: u32, crop: Option<[f64; 4]>, size: [u32; 2], focus: [f64; 2], mirror: bool) -> post::Part {
    let n = clip.size().map(i64::from);
    let c = crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let mut at = [0; 4];
    let mut s = 0.0f64;
    for i in 0..2 {
        let f = n[i] as f64;
        at[i] = round(c[i] * f);
        at[i + 2] = round(c[i + 2] * f).max(at[i] + 1).min(n[i]);
        s = s.max(f64::from(size[i]) / (at[i + 2] - at[i]) as f64);
    }
    let mut out = [0; 4];
    for i in 0..2 {
        let whole = at[i + 2] - at[i];
        let long = round(f64::from(size[i]) / s).max(1).min(whole);
        let f = if i == 0 && mirror { 1.0 - focus[0] } else { focus[i] };
        let mut from = round((f * whole as f64 - long as f64 / 2.0).max(0.0).min((whole - long) as f64));
        if i == 0 && mirror {
            from = whole - from - long;
        }
        out[i] = (at[i] + from) as u32;
        out[i + 2] = (at[i] + from + long) as u32;
    }
    post::Part { source: clip.opencv.clone(), index, crop: out, size, cubic: s >= 1.0, mirror }
}

/// A sticker as it lies: `map` takes its own px (0, 0 its middle, `size` of them) to the frame's.
pub struct Laid<'a> {
    pub map: Affine,
    pub size: [f64; 2],
    /// How many times larger than its rim and its shadow were given for it is drawn.
    pub scale: f64,
    pub edge: &'a Option<Edge>,
    pub shadow: &'a Option<Shadow>,
    /// What it reaches to, its own px.
    pub outline: &'a [[f64; 2]],
    /// "over", "screen" or "add".
    pub blend: &'a str,
    pub strength: f64,
}

impl Laid<'_> {
    /// Its rim and its shadow in the frame's px, and how far they reach past it.
    fn dress(&self, cx: &FrameFx) -> (Option<figure::Edge>, Option<figure::Shadow>, f64) {
        let edge = masked::edge(cx, self.edge).filter(|e| e.width > 0.0).map(|e| figure::Edge { width: e.width * self.scale, ..e });
        let ew = edge.as_ref().map_or(0.0, |e| e.width);
        let shadow = masked::shadow(cx, self.shadow).filter(|s| s.alpha > 0.0 && (self.blend == "over" || ew > 0.0));
        let cast = shadow.as_ref().map_or(0.0, |s| (s.offset[0].hypot(s.offset[1]) + REACH * s.blur) * self.scale);
        (edge, shadow, ew + cast + MARGIN)
    }

    fn placed(&self) -> Vec<[f64; 2]> {
        self.outline.iter().map(|q| carried(&self.map, *q)).collect()
    }

    /// Its outline on the finer grid it is filled on.
    fn polygon(&self) -> Vec<[f32; 2]> {
        let fine = |v: f64| np::rint(((v + 0.5) * SUPER - 0.5) * 16.0) / 16.0;
        self.placed().into_iter().map(|q| f32s(q.map(fine))).collect()
    }

    /// The map of a tile of `tile` px spread over it.
    fn spread(&self, tile: [u32; 2]) -> Affine {
        let k = [self.size[0] / f64::from(tile[0]), self.size[1] / f64::from(tile[1])];
        compose(&self.map, &[[k[0], 0.0, 0.5 * k[0] - self.size[0] / 2.0], [0.0, k[1], 0.5 * k[1] - self.size[1] / 2.0]])
    }

    /// How a picture of `tile` px is carried onto it.
    fn face(&self, tile: [u32; 2]) -> post::Carry {
        let (m, shrink) = super::collage::shrunk(&self.spread(tile), tile);
        post::Carry { m: skydraw::inverse(&m.map(|r| r.map(|v| f64::from(v as f32)))), shrink }
    }

    /// How a coverage of `tile` px is.
    fn cut(&self, tile: [u32; 2]) -> post::Carry {
        let map = self.spread(tile);
        let k = (map[0][0] * map[1][1] - map[0][1] * map[1][0]).abs().sqrt();
        if k >= 1.0 {
            return post::Carry { m: skydraw::inverse(&map), shrink: None };
        }
        let small = tile.map(|n| round(f64::from(n) * k).max(1) as u32);
        let f = [0, 1].map(|i| f64::from(tile[i]) / f64::from(small[i]));
        post::Carry { m: skydraw::inverse(&map.map(|r| [r[0] * f[0], r[1] * f[1], r[2]])), shrink: Some(small) }
    }

    /// Its op, its shape the letters `words` (a file of their coverage, and its size; None: its outline), its face the video
    /// in `part` (None: the picture under it in its negative). None: out of the frame.
    pub fn letters(&self, cx: &FrameFx, words: Option<(String, [u32; 2])>, part: Option<post::Part>) -> Option<letters::Letters> {
        let (edge, shadow, reach) = self.dress(cx);
        let area = around(&self.placed(), cx.size, reach)?;
        Some(letters::Letters {
            polygon: words.is_none().then(|| self.polygon()),
            mask: words.map(|(file, size)| letters::Mask { file, size, carry: self.cut(size) }),
            clip: part.map(|p| { let face = self.face(p.size); (p, face) }),
            area,
            blend: self.blended(),
            edge,
            shadow,
            scale: self.scale,
            strength: self.strength,
        })
    }

    fn blended(&self) -> u32 {
        ["over", "screen", "add"].iter().position(|b| *b == self.blend).unwrap_or(0) as u32
    }

    /// Its op, the video in `part`; `matte`: what is cut out of it (else its outline is filled). None: out of the frame.
    pub fn op(&self, cx: &FrameFx, part: post::Part, matte: Option<post::Matte>, grade: Option<post::Grade>, kmin: u32) -> Option<post::Vsticker> {
        let area = around(&self.placed(), cx.size, self.dress(cx).2)?;
        Some(self.on(area, cx, part, matte, grade, kmin))
    }

    /// The same, worked out over `area` of the frame.
    pub fn on(&self, area: [u32; 4], cx: &FrameFx, part: post::Part, matte: Option<post::Matte>, grade: Option<post::Grade>, kmin: u32) -> post::Vsticker {
        let (edge, shadow, _) = self.dress(cx);
        let (face, mask) = (self.face(part.size), matte.is_some().then(|| self.cut(part.size)));
        post::Vsticker {
            clip: part,
            polygon: matte.is_none().then(|| self.polygon()),
            matte,
            mask,
            grade,
            extend: None,
            kmin,
            rgb: face,
            area,
            blend: self.blended(),
            edge,
            shadow,
            scale: self.scale,
            strength: self.strength,
        }
    }
}

/// The outline of a drawn shape `w` x `h` px about its middle, points about `step` px apart; `radius`: how round a
/// rect's corners are, a share of its shorter side.
pub fn outline(shape: &str, [w, h]: [f64; 2], radius: f64, step: f64) -> Vec<[f64; 2]> {
    let step = step.max(0.001);
    let (a, b) = (w / 2.0, h / 2.0);
    match shape {
        "rect" => {
            let r = radius.clamp(0.0, 0.5) * w.min(h);
            if r < 0.25 {
                return vec![[-a, -b], [a, -b], [a, b], [-a, b]];
            }
            let u = np::linspace(0.0, 0.5 * PI, ((0.5 * PI * r / step).ceil() as usize).max(2));
            let corners = [[a - r, b - r], [r - a, b - r], [r - a, r - b], [a - r, r - b]];
            let corner = |(k, c): (usize, [f64; 2])| {
                let turn = 0.5 * PI * k as f64;
                u.iter().map(move |u| [c[0] + r * (u + turn).cos(), c[1] + r * (u + turn).sin()]).collect::<Vec<_>>()
            };
            corners.into_iter().enumerate().flat_map(corner).collect()
        }
        "circle" => {
            let around = PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt());
            let n = 4 * ((around / step / 4.0).ceil() as usize).max(4);
            np::linspace_open(0.0, 2.0 * PI, n).into_iter().map(|t| [a * t.cos(), b * t.sin()]).collect()
        }
        _ => {
            let big = w.max(h);
            let p = if shape == "heart" {
                heart(((4.3 * big / step).ceil() as usize).max(64))
            } else {
                star(((PI * 0.5 * STAR[1] * big / step).ceil() as usize).max(3))
            };
            let [lo, hi] = bounds(&p);
            p.iter().map(|q| std::array::from_fn(|i| (q[i] - (lo[i] + hi[i]) / 2.0) / (hi[i] - lo[i]) * [w, h][i])).collect()
        }
    }
}

fn bounds(p: &[[f64; 2]]) -> [[f64; 2]; 2] {
    let by = |f: fn(f64, f64) -> f64, from: f64| p.iter().fold([from; 2], |m, q| [f(m[0], q[0]), f(m[1], q[1])]);
    [by(f64::min, f64::INFINITY), by(f64::max, f64::NEG_INFINITY)]
}

/// A heart one wide about 0, 0, in `n` points.
fn heart(n: usize) -> Vec<[f64; 2]> {
    let at = |t: f64| {
        [16.0 * t.sin().powi(3), -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos())]
    };
    let p: Vec<[f64; 2]> = np::linspace_open(0.0, 2.0 * PI, n).into_iter().map(at).collect();
    let [lo, hi] = bounds(&p);
    p.iter().map(|q| std::array::from_fn(|i| (q[i] - (lo[i] + hi[i]) / 2.0) / (hi[0] - lo[0]))).collect()
}

/// A star of five points one across, each corner an arc of `n` points.
fn star(n: usize) -> Vec<[f64; 2]> {
    let p: Vec<[f64; 2]> = (0..10)
        .map(|i| {
            let (a, r) = ((f64::from(i) * 36.0).to_radians(), if i % 2 == 0 { 0.5 } else { 0.5 * STAR[0] });
            [r * a.sin(), -r * a.cos()]
        })
        .collect();
    let r = 0.5 * STAR[1];
    let unit = |a: [f64; 2]| {
        let n = a[0].hypot(a[1]);
        a.map(|v| v / n)
    };
    let mut out = Vec::with_capacity(10 * n);
    for i in 0..10 {
        let (o, a, b) = (p[i], p[(i + 9) % 10], p[(i + 1) % 10]);
        let (u, v) = (unit([a[0] - o[0], a[1] - o[1]]), unit([b[0] - o[0], b[1] - o[1]]));
        let half = (u[0] * v[0] + u[1] * v[1]).clamp(-1.0, 1.0).acos() / 2.0;
        let m = unit([u[0] + v[0], u[1] + v[1]]);
        let c = [o[0] + m[0] * (r / half.sin()), o[1] + m[1] * (r / half.sin())];
        let from = |u: [f64; 2]| {
            let d = [o[0] + u[0] * (r / half.tan()) - c[0], o[1] + u[1] * (r / half.tan()) - c[1]];
            d[1].atan2(d[0])
        };
        let t0 = from(u);
        let dt = np::py_mod(from(v) - t0 + PI, 2.0 * PI) - PI;
        out.extend(np::linspace(0.0, 1.0, n).into_iter().map(|s| [c[0] + r * (t0 + dt * s).cos(), c[1] + r * (t0 + dt * s).sin()]));
    }
    out
}
