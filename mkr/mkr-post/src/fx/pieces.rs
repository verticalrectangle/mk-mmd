//! pieces: small things of paper made by hand and laid on the picture, each drawn once at rest and carried by a map, its soft
//! shadow under it: photographs mounted as prints and stereocards with tape and pins (prints), the tape, playhead, marks
//! and counter of a rewind (rewind). What a piece looks like is put down as a recipe (fx/recipe.rs) and kept.

use std::borrow::Cow;
use std::sync::Arc;

use anyhow::{Result, bail};
use mk_base::np;
use mk_base::rng::{self, Rng};
use mk_base::stickers::aa;
use mk_base::text::draw::{Anchor, Plane, Type};
use mk_base::text::outline::Font;
use rayon::prelude::*;
use serde::Deserialize;

use super::figure;
use super::plan::{Plan, values};
use super::recipe::{By, Form, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input};
use crate::pngio::Kind;

#[derive(Debug, Clone, Deserialize)]
pub struct Pieces {
    pub arts: Vec<Art>,
    /// Laid one over another, in order.
    pub laid: Vec<Laid>,
    pub strength: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Laid {
    /// Which of the arts.
    pub art: usize,
    /// The map [a, b, x, c, d, y] from px round the piece's middle to the frame's.
    pub m: [f64; 6],
    #[serde(default)]
    pub shadow: Option<figure::Shadow>,
    /// A bar played this far, 0..1 along it: its other colour up to there.
    #[serde(default)]
    pub played: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "art", rename_all = "snake_case")]
pub enum Art {
    Card(Card),
    Pin { color: [f32; 3], size: f64 },
    Bar(Bar),
    /// A round head `size` across with a paper rim.
    Head { size: f64, color: [f32; 3], rim: f64, seed: u64 },
    /// Two arrows back, embossed on a strip `size` tall.
    Mark { size: f64, color: [f32; 3], ink: [f32; 3], seed: u64 },
    /// A text on a tag, `cap` px tall, its place wide enough for `widest`.
    Counter { text: String, widest: String, cap: f64, color: [f32; 3], ink: [f32; 3], font: String, seed: u64 },
}

/// A card with one photograph, or two under arches.
#[derive(Debug, Clone, Deserialize)]
pub struct Card {
    /// Its size in px, the radius of its corners, its paper, and the size its worn edge goes by.
    pub size: [f64; 2],
    pub corner: f64,
    pub color: [f32; 3],
    pub worn: f64,
    pub windows: Vec<Window>,
    /// A ramp of colours the photographs' light goes through, laid `toning` strong.
    #[serde(default)]
    pub tone: Vec<[f32; 3]>,
    #[serde(default)]
    pub toning: f64,
    /// Strips of tape over it.
    #[serde(default)]
    pub tape: Vec<Tape>,
    /// numpy's seed for its grain (and the tape's torn ends).
    pub seed: Vec<u64>,
}

/// A photograph on a card: the first px and the size (whole px) of it, and how far its top is an arch (px of radius).
#[derive(Debug, Clone, Deserialize)]
pub struct Window {
    pub photo: String,
    pub at: [i64; 2],
    pub size: [u32; 2],
    #[serde(default)]
    pub arch: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tape {
    pub at: [f64; 2],
    /// Degrees counter-clockwise.
    pub angle: f64,
    pub width: f64,
    pub length: f64,
    pub color: [f32; 3],
    pub alpha: f64,
}

/// A strip of washi with a time line's ticks.
#[derive(Debug, Clone, Deserialize)]
pub struct Bar {
    pub length: f64,
    pub height: f64,
    pub color: [f32; 3],
    /// Its colour where it has been played.
    #[serde(default)]
    pub played: Option<[f32; 3]>,
    pub ink: [f32; 3],
    /// (where, 0..1, and whether it is a long one)
    pub marks: Vec<(f64, bool)>,
    pub seed: u64,
    pub px: f64,
}

/// What a rewind's pieces are drawn at, times their size.
pub(super) const FINE: f64 = 2.0;
const HAIRLINE: f64 = 0.3;
/// Pieces kept besides those of the frame.
const MOST: usize = 48;
const TAPE_JAG: f64 = 0.06;

pub(super) type Tag = &'static str;

pub(super) fn rgb([r, g, b]: [f32; 3]) -> [(Tag, f64); 3] {
    [("r", r as f64), ("g", g as f64), ("b", b as f64)]
}

pub(super) fn put(p: &mut Plan, to: Tag, size: [u32; 2], data: impl IntoIterator<Item = f32>) {
    p.steps.push(Step::Put { to: to.into(), size, data: data.into_iter().map(|v| [v, 0.0, 0.0, 0.0]).collect() });
}

/// Smooth noise in -1..1, a cell `cell` px wide, each octave half the last (crafttype._noise).
pub(super) fn noise(p: &mut Plan, to: Tag, size: [u32; 2], cell: f64, seed: u64, octaves: usize) {
    let mut rng = rng::Rng::new(seed);
    let (mut amp, mut cell, mut sum) = (1.0f64, cell, 0.0f64);
    let total = 2.0 - 0.5f64.powi(octaves as i32 - 1);
    for k in 0..octaves {
        let [w, h] = size.map(|v| ((v as f64 / cell.max(1.0)) as u32 + 3).max(3));
        put(p, "lattice", [w, h], rng.uniforms(-1.0, 1.0, (w * h) as usize).into_iter().map(|v| v as f32));
        let v = values([("k", amp / total), ("sx", w as f64 / size[0] as f64), ("sy", h as f64 / size[1] as f64)]);
        let code = "let n = lattice_cubic((vec2<f32>(p) + 0.5) * vec2<f32>(sx, sy) - 0.5).x * k;";
        if k == 0 {
            p.plane(to, size, &["lattice"], v, format!("{code} return vec4<f32>(n);"));
        } else {
            p.formula(to, None, &["lattice"], v, format!("{code} return old + n;"));
        }
        sum += amp;
        amp *= 0.5;
        cell *= 0.5;
    }
    debug_assert!((sum - total).abs() < 1e-9);
}

/// Fine lines `length` long and `width` apart at `angle` degrees, laid `k` strong on what `to` holds (None: first).
pub(super) fn streaks(p: &mut Plan, to: Tag, size: [u32; 2], (length, width, angle, seed): (f64, f64, f64, u64), k: f64, first: bool) {
    let n = size.map(f64::from);
    let d = n[1].hypot(n[0]).ceil() + 4.0;
    let cells = |v: f64| ((d / v.max(1.0)) as u32).max(3);
    let (h, w) = (cells(width), cells(length));
    put(p, "lattice", [w, h], Rng::new(seed).uniforms(-1.0, 1.0, (w * h) as usize).into_iter().map(|v| v as f32));
    let mut m = super::cut::rotation([d / 2.0, d / 2.0], angle, 1.0);
    m[2] -= (d - n[0]) / 2.0;
    m[5] -= (d - n[1]) / 2.0;
    let i = figure::inverse64(&m).map(f64::from);
    let v = values([("a", i[0]), ("b", i[1]), ("c", i[2]), ("d", i[3]), ("e", i[4]), ("f", i[5]),
                    ("sx", w as f64 / d), ("sy", h as f64 / d), ("k", k)]);
    let code = "let q = vec2<f32>(p);
                let n = lattice_cubic((vec2<f32>(a * q.x + b * q.y + c, d * q.x + e * q.y + f) + 0.5) * vec2<f32>(sx, sy) - 0.5).x * k;";
    if first {
        p.plane(to, size, &["lattice"], v, format!("{code} return vec4<f32>(n);"));
    } else {
        p.formula(to, None, &["lattice"], v, format!("{code} return old + n;"));
    }
}

pub(super) fn blur(p: &mut Plan, plane: Tag, sigma: f64) {
    if sigma >= 0.3 {
        p.steps.push(Step::Blur { plane: plane.into(), sigma: [sigma; 2], past: Past::MirrorOnce });
    }
}

/// `v` along `n` px, a smooth curve through its values (cv2.resize, INTER_CUBIC).
fn curve(v: &[f32], n: usize) -> Vec<f32> {
    let k = v.len() as f64 / n as f64;
    (0..n).map(|i| {
        let x = ((i as f64 + 0.5) * k - 0.5) as f32;
        let w = figure::cubic_weights(x - x.floor());
        (0..4).map(|j| w[j as usize] * v[(x.floor() as i64 + j - 1).clamp(0, v.len() as i64 - 1) as usize]).sum()
    }).collect()
}

/// How deep each of `n` px of a torn edge goes (crafttype._torn_edge).
fn torn(n: usize, depth: f64, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let slow: Vec<f32> = rng.uniforms(0.0, 1.0, (n / 18).max(3)).into_iter().map(|v| v as f32).collect();
    let slow = curve(&slow, n);
    let fine: Vec<f64> = rng.uniforms(0.0, 1.0, n).into_iter().map(|v| v as f32 as f64).collect();
    let at = |i: i64| fine.get(i as usize).copied().unwrap_or(0.0);
    (0..n as i64).map(|i| depth * (0.65 * slow[i as usize] as f64 + 0.35 * (at(i - 1) + at(i) + at(i + 1)) / 3.0).clamp(0.0, 1.0)).collect()
}

/// A strip of torn tape as a coverage "strip" (crafttype._tape_strip): from `l` to `r`, `t` to `b`.
pub(super) fn strip(p: &mut Plan, size: [u32; 2], [l, r, t, b]: [f64; 4], depth: f64, seed: u64, slant: f64) {
    let n = (b - t) as usize + 1;
    let (left, right) = (torn(n, depth, seed), torn(n, depth, seed + 7));
    let mid = (t + b) / 2.0;
    let rows = (0..size[1]).map(|y| {
        let y = y as f64;
        let k = ((y as i64 - t as i64).max(0) as usize).min(n - 1);
        let s = slant * (y - mid);
        let v = if y >= t && y < b { (y - t + 0.5).clamp(0.0, 1.0) * (b - y + 0.5).clamp(0.0, 1.0) } else { 0.0 };
        [(l + left[k] + s) as f32, (r - right[k] - s) as f32, v as f32, ((y - mid).abs() < (b - t) / 2.0) as u32 as f32]
    });
    p.steps.push(Step::Put { to: "rows".into(), size: [1, size[1]], data: rows.collect() });
    let mut rng = Rng::new(seed + 11);
    let q = |v: f64| (v * 4.0).trunc() / 4.0;
    let mut fibres = Vec::new();
    for (side, torn) in [(-1.0, &left), (1.0, &right)] {
        for _ in 0..(n / 5).max(6) {
            let k = rng.index(n);
            let y = t + k as f64;
            let s = slant * (y - mid);
            let x = if side < 0.0 { l + torn[k] + s } else { r - torn[k] - s };
            let long = rng.uniform(0.3, 1.0) * depth * 1.1;
            let a = rng.uniform(-0.6, 0.6);
            let points = vec![[q(x), q(y)], [q(x + side * long * a.cos()), q(y + long * a.sin())]];
            fibres.push(Form::Path { points, closed: false, width: (rng.uniform(0.6, 1.4) * 4.0).trunc().max(1.0), v: 1.0 });
        }
    }
    p.draw("fibres", [0, 0, size[0] as i32, size[1] as i32], fibres);
    p.plane("strip", size, &["rows", "fibres"], Vec::new(),
            "let e = rows(vec2<i32>(0, p.y));
             let x = f32(p.x);
             let m = clamp(x - e.x + 0.5, 0.0, 1.0) * clamp(e.y - x + 0.5, 0.0, 1.0) * e.z;
             return vec4<f32>(max(m, fibres(p).x * 0.55 * e.w));");
}

/// A sheet of coverage drawn here, as the plane `to`.
pub(super) fn drawn(p: &mut Plan, to: Tag, size: [u32; 2], draw: impl FnOnce(&mut aa::Plane)) {
    let mut m = aa::Plane::new(size[0] as usize, size[1] as usize);
    draw(&mut m);
    put(p, to, size, m.data.into_iter().map(|v| v as f32 / 255.0));
}

pub(super) fn fine(p: &mut Plan, from: Tag, to: Cow<'static, str>, size: [u32; 2]) {
    p.steps.push(Step::Resize { from: from.into(), to, size: less(size), by: By::Area });
}

pub(super) fn less(size: [u32; 2]) -> [u32; 2] {
    size.map(|v| (v / FINE as u32).max(1))
}

impl Bar {
    fn size(&self) -> ([u32; 2], [f64; 5]) {
        let (l, h) = (self.length * FINE, self.height * FINE);
        let (depth, pad, margin) = (0.32 * h / 1.9, 0.35 * h, 0.5 * h);
        ([(l + 2.0 * (pad + depth + margin)).ceil() as u32, (h + 2.0 * margin).ceil() as u32], [l, h, depth, pad, margin])
    }

    fn middle(&self) -> [f64; 2] {
        let (_, [l, h, depth, pad, margin]) = self.size();
        [(margin + depth + pad + 0.5 * l) / FINE, (margin + 0.5 * h) / FINE]
    }

    fn draw(&self, p: &mut Plan, to: Cow<'static, str>, color: [f32; 3]) {
        let (size, [l, h, depth, pad, margin]) = self.size();
        let cap = h / 1.9;
        let (left, right, top, foot) = (margin, size[0] as f64 - margin, margin, margin + h);
        strip(p, size, [left, right, top, foot], depth, self.seed, 0.05);
        streaks(p, "crepe", size, (0.2 * cap, 0.035 * cap, 82.0, self.seed + 3), 0.5, true);
        streaks(p, "crepe", size, (0.15 * cap, 0.03 * cap, 97.0, self.seed + 4), 0.5, false);
        noise(p, "grain", size, 0.8 * cap, self.seed + 5, 2);
        noise(p, "thin", size, 0.4 * cap, self.seed + 6, 1);
        noise(p, "worn", size, 0.3 * cap, self.seed + 8, 1);
        let mut rng = Rng::new(self.seed + 9);
        let q = |v: f64| (v * 4.0).round_ties_even() / 4.0;
        let ticks = self.marks.iter().map(|(u, long)| {
            let x = margin + depth + pad + u * l;
            let dx = rng.uniform(-0.6, 0.6) * FINE;
            let points = vec![[q(x), q(foot - 0.1 * h)], [q(x + dx), q(foot - if *long { 0.68 } else { 0.4 } * h)]];
            Form::Path { points, closed: false, width: (2.6 * self.px * FINE).round_ties_even().max(1.0), v: 1.0 }
        }).collect();
        p.draw("ticks", [0, 0, size[0] as i32, size[1] as i32], ticks);
        let ([r, g, b], [ir, ig, ib]) = (rgb(color), self.ink.map(f64::from));
        p.plane("body", size, &["strip", "crepe", "grain", "thin", "worn", "ticks"],
                values([r, g, b, ("ir", ir), ("ig", ig), ("ib", ib), ("top", top), ("tall", h)]),
                "let y = (f32(p.y) - top) / tall;
                 let edge = clamp(1.0 - min(y, 1.0 - y) / 0.14, 0.0, 1.0) * select(0.0, 1.0, abs(y - 0.5) <= 0.5);
                 let k = 0.04 * crepe(p).x + 0.035 * grain(p).x - 0.22 * pow(edge, 1.5);
                 let s = strip(p).x;
                 let d = over(vec4<f32>(0.0), unit3(shaded(vec3<f32>(r, g, b), k)), s * 0.92 * (0.95 + 0.05 * thin(p).x));
                 return over(d, vec3<f32>(ir, ig, ib), ticks(p).x * 0.95 * (0.92 + 0.08 * worn(p).x) * s);");
        fine(p, "body", to, size);
    }
}

/// The strip paint is embossed on: the row its top is on, how tall its shades and its slit edges take it to be, and how
/// strong the pale halo round the paint.
pub(super) struct Ground {
    pub top: f64,
    pub tall: f64,
    pub slit: f64,
    pub halo: f64,
}

/// Paint embossed on tape where "shape" covers it, into "col" (crafttype._emboss_strip, rewind._embossed).
pub(super) fn embossed(p: &mut Plan, size: [u32; 2], color: [f32; 3], ink: [f32; 3], seed: u64, unit: f64, on: Ground) {
    noise(p, "grain", size, 1.2 * unit, seed, 2);
    noise(p, "sheen", size, 3.0 * unit, seed + 2, 1);
    noise(p, "face", size, 0.4 * unit, seed + 4, 1);
    let grown = "let reach = i32(ceil(by + 0.5));
                 var d = 1e6;
                 for (var y = -reach; y <= reach; y += 1) {
                     for (var x = -reach; x <= reach; x += 1) {
                         if (shape_or(p + vec2<i32>(x, y)).x >= 0.5) { d = min(d, length(vec2<f32>(f32(x), f32(y)))); }
                     }
                 }
                 return vec4<f32>(max(clamp(by + 0.5 - d, 0.0, 1.0), shape(p).x));";
    p.plane("halo", size, &["shape"], values([("by", 0.06 * unit)]), grown);
    blur(p, "halo", 0.07 * unit);
    p.plane("near", size, &["shape"], values([("by", 0.04 * unit)]), grown);
    let sigma = 0.022 * unit;
    p.steps.push(Step::Copy { from: "shape".into(), to: "relief".into() });
    blur(p, "relief", sigma);
    let ([r, g, b], [ir, ig, ib]) = (rgb(color), ink.map(f64::from));
    p.plane("col", size, &["grain", "sheen", "face", "halo", "near", "relief", "shape"],
            values([r, g, b, ("ir", ir), ("ig", ig), ("ib", ib), ("unit", unit), ("sigma", sigma), ("top", on.top), ("tall", on.tall), ("slit", on.slit), ("pale", on.halo)]),
            "let base = vec3<f32>(r, g, b);
             let y = (f32(p.y) - top) / tall;
             let edge = clamp(1.0 - min(abs(y), abs(y - 1.0)) * slit / (0.06 * unit), 0.0, 1.0);
             var c = shaded(base, 0.03 - 0.07 * clamp(y, 0.0, 1.0) + 0.015 * grain(p).x - 0.12 * edge);
             let lit = 0.32 * bell((y - 0.16) / 0.05) + 0.10 * bell((y - 0.3) / 0.12);
             c += (1.0 - c) * clamp(lit * (0.8 + 0.2 * sheen(p).x), 0.0, 1.0);
             c += (mix(base, vec3<f32>(1.0), 0.5) - c) * clamp(halo(p).x * 1.4, 0.0, 1.0) * pale;
             c += (mix(vec3<f32>(ir, ig, ib), base, 0.10) + 0.025 * face(p).x - c) * shape(p).x;
             let slope = vec2<f32>(relief(p + vec2<i32>(1, 0)).x - relief(p - vec2<i32>(1, 0)).x,
                               relief(p + vec2<i32>(0, 1)).x - relief(p - vec2<i32>(0, 1)).x) * 0.5;
             let light = clamp((slope.x * 0.55 + slope.y * 0.83) * sigma * 4.0, -1.0, 1.0);
             c += (1.0 - c) * max(light, 0.0) * near(p).x * 0.55;
             c += (shaded(base, -0.35) - c) * max(-light, 0.0) * near(p).x * 0.45;
             return vec4<f32>(unit3(c), 1.0);");
}

/// The photograph's px at `size`: whole levels, as OpenCV brings a picture of bytes to fewer px.
fn shrunk(words: &[u32], [sw, sh]: [u32; 2], [w, h]: [u32; 2]) -> Vec<[f32; 4]> {
    let spans = |s: u32, d: u32| -> Vec<Vec<(usize, f32)>> {
        let k = s as f64 / d as f64;
        (0..d).map(|i| {
            let (a, b) = (i as f64 * k, ((i + 1) as f64 * k).min(s as f64));
            (a.floor() as usize..(b.ceil() as usize).min(s as usize))
                .map(|x| (x, ((b.min(x as f64 + 1.0) - a.max(x as f64)) / (b - a)) as f32)).filter(|(_, w)| *w > 1e-6).collect()
        }).collect()
    };
    let (xs, ys) = (spans(sw, w), spans(sh, h));
    ys.par_iter().flat_map_iter(|rows| {
        let mut line = vec![[0.0f32; 3]; w as usize];
        for (y, ky) in rows {
            let row = &words[y * sw as usize..(y + 1) * sw as usize];
            for (c, cols) in line.iter_mut().zip(&xs) {
                for (x, kx) in cols {
                    let (v, k) = (row[*x], ky * kx);
                    for (i, c) in c.iter_mut().enumerate() {
                        *c += (v >> (8 * i) & 255) as f32 * k;
                    }
                }
            }
        }
        line.into_iter().map(|c| {
            let [r, g, b] = c.map(|v| v.round_ties_even().clamp(0.0, 255.0) / 255.0);
            [r, g, b, 1.0]
        })
    }).collect()
}

impl Card {
    /// How far its tape sticks out.
    fn pad(&self) -> f64 {
        self.tape.iter().fold(2.0f64, |m, t| m.max(t.length / 2.0 + t.width)).ceil()
    }

    fn size(&self) -> [u32; 2] {
        self.size.map(|v| v.ceil() as u32 + 2 * self.pad() as u32)
    }

    fn rounding(&self) -> [(Tag, f64); 4] {
        [("pad", self.pad()), ("cw", self.size[0]), ("ch", self.size[1]), ("round", self.corner.min(self.size[0] / 2.0).min(self.size[1] / 2.0))]
    }

    /// The card alone, what its shadow falls from, as a coverage.
    fn cast(&self, p: &mut Plan, to: Cow<'static, str>) {
        p.plane(to, self.size(), &[], values(self.rounding()), "return vec4<f32>(rounded(p - i32(pad), vec2<f32>(cw, ch), round, 0.0));");
    }

    fn draw(&self, p: &mut Plan, to: Cow<'static, str>, photos: &[&Decoded]) -> Result<()> {
        let size = self.size();
        let mut rng = Rng::new(self.seed.as_slice());
        let slow = size.map(|v| (v / 24).max(2));
        put(p, "slow", slow, rng.standard_normals((slow[0] * slow[1]) as usize).into_iter().map(|v| v as f32));
        put(p, "fine", size, rng.standard_normals((size[0] * size[1]) as usize).into_iter().map(|v| v as f32));
        let ([r, g, b], [pad, cw, ch, round]) = (rgb(self.color), self.rounding());
        p.plane("paint", size, &["slow", "fine"],
                values([pad, cw, ch, round, r, g, b, ("sx", slow[0] as f64 / size[0] as f64), ("sy", slow[1] as f64 / size[1] as f64),
                        ("reach", (0.035 * self.worn).max(1.0))]),
                "let grain = 0.018 * slow_cubic((vec2<f32>(p) + 0.5) * vec2<f32>(sx, sy) - 0.5).x + 0.008 * fine(p).x;
                 // px in from the card's edge, as OpenCV's 3 x 3 distance counts them
                 let q = vec2<f32>(p - i32(pad)) + 0.5;
                 let inside = max(min(min(q.x, cw - q.x), min(q.y, ch - q.y)) + 0.5, 0.0) * 0.955;
                 return vec4<f32>(unit3(vec3<f32>(r, g, b) * (1.0 + grain - 0.07 * exp(-inside / reach))), 1.0);");
        if !self.tone.is_empty() {
            p.steps.push(Step::Put { to: "tones".into(), size: [self.tone.len() as u32, 1], data: self.tone.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect() });
        }
        for (w, d) in self.windows.iter().zip(photos) {
            let Decoded::Sized(px, from) = d else { bail!("{}: not a picture read at its own size", w.photo) };
            if w.size[0] < from[0] || w.size[1] < from[1] {
                p.steps.push(Step::Put { to: "photo".into(), size: w.size, data: shrunk(px, *from, w.size) });
            } else {
                p.steps.push(Step::Put { to: "small".into(), size: *from, data: shrunk(px, *from, *from) });
                p.steps.push(Step::Resize { from: "small".into(), to: "grown".into(), size: w.size, by: By::Cubic });
                p.plane("photo", w.size, &["grown"], Vec::new(), "return vec4<f32>(round(unit3(grown(p).rgb) * 255.0) / 255.0, 1.0);");
            }
            if !self.tone.is_empty() && self.toning > 0.0 {
                p.formula("photo", None, &["tones"], values([("k", self.toning)]),
                          "let u = round(luma_of(old.rgb) * 1023.0) / 1023.0 * f32(tones_size().x - 1);
                           return vec4<f32>(mix(old.rgb, tones_at(vec2<f32>(u, 0.0)).rgb, k), 1.0);");
            }
            let n = w.size.map(f64::from);
            let arch = w.arch.map_or(0.0, |r| r.min(n[0] / 2.0).min(n[1] / 2.0));
            let at = w.at.map(|v| v as f64 + self.pad());
            p.plane("window", size, &[], values([("x", at[0]), ("y", at[1]), ("w", n[0]), ("h", n[1]), ("arch", arch)]),
                    "let q = vec2<i32>(i32(x), i32(y));
                     let i = p - q;
                     if (any(i < vec2<i32>(0)) || any(i >= vec2<i32>(i32(w), i32(h)))) { return vec4<f32>(0.0); }
                     let c = vec2<f32>(i) + 0.5;
                     let d = max(vec2<f32>(abs(c.x - w * 0.5) - (w * 0.5 - arch), select(abs(c.y - h * 0.5) - (h * 0.5 - arch), 0.0, c.y > h * 0.5)), vec2<f32>(0.0));
                     return vec4<f32>(select(1.0, clamp(0.5 - (length(d) - arch), 0.0, 1.0), d.x > 0.0 && d.y > 0.0));");
            p.formula("paint", None, &["window", "photo"], values([("x", at[0]), ("y", at[1]), ("k", HAIRLINE)]),
                      "let a = window(p).x;
                       var most = 0.0;
                       for (var y = -1; y <= 1; y += 1) {
                           for (var x = -1; x <= 1; x += 1) { most = max(most, window_or(p + vec2<i32>(x, y)).x); }
                       }
                       let c = old.rgb * (1.0 - clamp(most - a, 0.0, 1.0) * k);
                       return vec4<f32>(c * (1.0 - a) + photo(p - vec2<i32>(i32(x), i32(y))).rgb * a, 1.0);");
        }
        self.cast(p, "edge".into());
        p.formula(to.clone(), None, &["paint", "edge"], Vec::new(), "let a = edge(p).x; return vec4<f32>(paint(p).rgb * a, a);");
        for t in &self.tape {
            let jag = TAPE_JAG * t.width;
            put(p, "tears", [9, 2], rng.uniforms(-jag, jag, 18).into_iter().map(|v| v as f32));
            let (s, c) = t.angle.to_radians().sin_cos();
            let [r, g, b] = rgb(t.color);
            p.formula(to.clone(), None, &["tears"], values([r, g, b, ("x", t.at[0] + self.pad()), ("y", t.at[1] + self.pad()), ("c", c), ("s", s), ("w", t.width),
                      ("l", t.length), ("alpha", t.alpha)]),
                      "let q = vec2<f32>(p) + 0.5 - vec2<f32>(x, y);
                       let u = q.x * c - q.y * s;
                       let v = q.x * s + q.y * c;
                       let at = clamp((v / w + 0.5) * 8.0, 0.0, 8.0);
                       let end = select(-u - (l * 0.5 + tears_at(vec2<f32>(at, 1.0)).x), u - (l * 0.5 + tears_at(vec2<f32>(at, 0.0)).x), u >= 0.0);
                       let a = clamp(0.5 - max(end, abs(v) - w * 0.5), 0.0, 1.0) * alpha;
                       let lit = unit3(vec3<f32>(r, g, b) * (1.0 + 0.05 * (1.0 - abs(v / (w * 0.5)))));
                       return over(old, lit, a);");
        }
        Ok(())
    }
}

impl Art {
    fn photos(&self) -> impl Iterator<Item = Input> + '_ {
        let windows = if let Art::Card(c) = self { &c.windows[..] } else { &[] };
        windows.iter().map(|w| Input::Png(w.photo.clone(), Kind::Own))
    }

    /// Its sheet and the piece's middle on it.
    fn sheet(&self) -> Result<([u32; 2], [f64; 2])> {
        let middle = |s: [u32; 2]| (s, s.map(|v| (v as f64 - 1.0) / 2.0));
        Ok(match self {
            Art::Card(c) => (c.size(), c.size.map(|v| c.pad() + v / 2.0 - 0.5)),
            Art::Pin { size, .. } => middle([(size.ceil() as u32 + 2).max(3); 2]),
            Art::Bar(b) => (less(b.size().0), b.middle()),
            Art::Head { size, rim, .. } => middle(less([head(*size, *rim); 2])),
            Art::Mark { size, .. } => middle(less(mark(*size * FINE).0)),
            Art::Counter { widest, cap, font, .. } => middle(less(tag(font, widest, *cap)?.0)),
        })
    }

    fn draw(&self, p: &mut Plan, to: Cow<'static, str>, photos: &[&Decoded]) -> Result<()> {
        match self {
            Art::Card(c) => c.draw(p, to, photos)?,
            Art::Bar(b) => b.draw(p, to, b.color),
            Art::Pin { color, size } => {
                let [r, g, b] = rgb(*color);
                p.formula(to, None, &[], values([r, g, b, ("size", *size)]),
                          "let mid = f32((max(i32(ceil(size)) + 2, 3))) * 0.5;
                           let r_ = size * 0.5;
                           var s = vec4<f32>(0.0);
                           for (var k = 0; k < 16; k += 1) {
                               let q = vec2<f32>(p) + (vec2<f32>(f32(k % 4), f32(k / 4)) + 0.5) * 0.25 - mid;
                               let d = length(q);
                               let a = clamp((r_ - d) * 4.0 + 0.5, 0.0, 1.0);
                               let light = pow(clamp(1.0 - length(q / r_ + 0.35), 0.0, 1.0), 1.5);
                               let rim = pow(clamp(d / r_, 0.0, 1.0), 4.0);
                               let base = vec3<f32>(r, g, b);
                               let c = base * (1.0 - 0.35 * rim) + (1.0 - base) * 0.45 * light;
                               let glint = clamp((0.16 * r_ - length(q + 0.36 * r_)) * 4.0 + 0.5, 0.0, 1.0);
                               s += vec4<f32>((c * (1.0 - 0.85 * glint) + 0.85 * glint) * a, a);
                           }
                           return clamp(s / 16.0, vec4<f32>(0.0), vec4<f32>(1.0));");
            }
            Art::Head { size, color, rim, seed } => {
                let n = head(*size, *rim);
                noise(p, "grain", [n; 2], 0.3 * size * FINE, *seed, 1);
                let [r, g, b] = rgb(*color);
                p.plane("body", [n; 2], &["grain"], values([r, g, b, ("d", size * FINE), ("rim", rim * FINE), ("fine", FINE)]),
                        "let q = vec2<f32>(p) - f32(grain_size().x - 1) * 0.5;
                         let rho = length(q);
                         let u = q / (0.5 * d);
                         var c = shaded(vec3<f32>(r, g, b), -0.16 * clamp(0.55 * u.x + 0.83 * u.y, -1.0, 1.0) + 0.02 * grain(p).x);
                         let gloss = 0.55 * exp(-((u.x + 0.3) * (u.x + 0.3) / 0.05 + (u.y + 0.42) * (u.y + 0.42) / 0.02));
                         c += (1.0 - c) * clamp(gloss, 0.0, 1.0);
                         let white = shaded(vec3<f32>(1.0, 0.995, 0.985), -0.05 * max(rho - (0.5 * d + rim - 1.5 * fine), 0.0) / (1.5 * fine));
                         return over(over(vec4<f32>(0.0), unit3(white), 0.5 * d + rim - rho + 0.5), unit3(c), 0.5 * d - rho + 0.5);");
                fine(p, "body", to, [n; 2]);
            }
            Art::Mark { size, color, ink, seed } => {
                let h = size * FINE;
                let (sheet, w) = mark(h);
                let (tall, wide, tooth, margin) = (0.5 * h, 0.42 * h, 0.08 * h, 0.2 * h);
                let q = |x: f64, y: f64| [x, y].map(|v| (v * 16.0).round_ties_even() as i32);
                let n = 9;
                let side = |k: i32| (if k % 2 == 0 { tooth } else { 0.0 }, margin + h * k as f64 / n as f64);
                let edge: Vec<_> = (0..=n).map(|k| { let (t, y) = side(k); q(margin + w - t, y) })
                    .chain((0..=n).rev().map(|k| { let (t, y) = side(k); q(margin + t, y) })).collect();
                drawn(p, "strip", sheet, |m| m.fill(&edge));
                let (cx, cy) = (margin + 0.5 * w, margin + 0.5 * h);
                drawn(p, "arrows", sheet, |m| for x in [cx - wide, cx] {
                    m.fill(&[q(x, cy), q(x + wide, cy - 0.5 * tall), q(x + wide, cy + 0.5 * tall)]);
                });
                p.steps.push(Step::Copy { from: "arrows".into(), to: "shape".into() });
                blur(p, "shape", 0.6 * FINE);
                embossed(p, sheet, *color, *ink, *seed, tall, Ground { top: 0.0, tall: sheet[1] as f64 - 1.0, slit: sheet[1] as f64, halo: 0.55 });
                p.plane("body", sheet, &["col", "strip"], Vec::new(), "return over(vec4<f32>(0.0), col(p).rgb, strip(p).x);");
                fine(p, "body", to, sheet);
            }
            Art::Counter { text, widest, cap, color, ink, font, seed } => {
                let (sheet, [w, h], face) = tag(font, widest, *cap)?;
                let c = cap * FINE;
                let margin = 0.2 * c;
                let round = 0.28 * h;
                drawn(p, "card", sheet, |m| {
                    let wide = m.width;
                    let mut fill = |x0: f64, y0: f64, x1: f64, y1: f64| for y in y0 as usize..=y1 as usize {
                        m.data[y * wide + x0 as usize..=y * wide + x1 as usize].fill(255);
                    };
                    fill(margin + round, margin, margin + w - round, margin + h);
                    fill(margin, margin + round, margin + w, margin + h - round);
                    let q = |v: f64| v.round_ties_even() as i32 * 16;
                    for x in [margin + round, margin + w - round] {
                        for y in [margin + round, margin + h - round] {
                            m.circle([q(x), q(y)], q(round));
                        }
                    }
                });
                p.steps.push(Step::Copy { from: "card".into(), to: "tag".into() });
                blur(p, "tag", 0.6 * FINE);
                p.steps.push(Step::Copy { from: "tag".into(), to: "soft".into() });
                blur(p, "soft", 1.2 * FINE);
                let mut digits = Plane::new(sheet[0] as usize, sheet[1] as usize);
                let end = face.bbox(text, Anchor::LeftBase)[2];
                face.draw(&mut digits, [margin + w - 0.55 * c - end, margin + 0.42 * c + c], text, Anchor::LeftBase);
                put(p, "digits", sheet, digits.data);
                noise(p, "grain", sheet, 0.5 * c, *seed, 2);
                let ([r, g, b], [ir, ig, ib]) = (rgb(*color), ink.map(f64::from));
                p.plane("body", sheet, &["tag", "soft", "digits", "grain"], values([r, g, b, ("ir", ir), ("ig", ig), ("ib", ib)]),
                        "let t = tag(p).x;
                         let c = shaded(shaded(vec3<f32>(r, g, b), 0.03 * grain(p).x), -0.12 * clamp((1.0 - soft(p).x) * t * 2.5, 0.0, 1.0));
                         return over(over(vec4<f32>(0.0), unit3(c), t), vec3<f32>(ir, ig, ib), digits(p).x * t * 0.92);");
                fine(p, "body", to, sheet);
            }
        }
        Ok(())
    }
}

fn head(size: f64, rim: f64) -> u32 {
    (size * FINE + 2.0 * rim * FINE + 6.0 * FINE).ceil() as u32
}

/// A mark's sheet, `h` tall itself, and the width of its strip.
fn mark(h: f64) -> ([u32; 2], f64) {
    let w = 2.0 * 0.42 * h + 2.0 * 0.42 * h + 2.0 * 0.08 * h;
    ([(w + 0.4 * h).ceil() as u32, (h + 0.4 * h).ceil() as u32], w)
}

/// A counter's sheet, its tag's size and its type.
fn tag(font: &str, widest: &str, cap: f64) -> Result<([u32; 2], [f64; 2], Type)> {
    let c = cap * FINE;
    let font = Font::open(font)?;
    let [_, top, _, foot] = Type::new(font.clone(), 400.0).bbox("8", Anchor::LeftBase);
    let face = Type::new(font, np::rint(400.0 * c / (foot - top).max(1.0)).max(4.0));
    let [x0, _, x1, _] = face.bbox(widest, Anchor::LeftBase);
    let (w, h) = (x1 - x0 + 1.1 * c, c + 0.84 * c);
    Ok(([(w + 0.4 * c).ceil() as u32, (h + 0.4 * c).ceil() as u32], [w, h], face))
}

/// The plane `tile` (`size` large, and the coverage `cast` its shadow falls from: None, its own) laid on "out" by `m`;
/// `layer`: "out" is a layer, its colours multiplied by its coverage, which grows with what is laid.
#[allow(clippy::too_many_arguments)]
pub(super) fn lay(p: &mut Plan, frame: (u32, u32), tile: Tag, cast: Option<Tag>, size: [u32; 2], mut m: [f64; 6], shadow: Option<&figure::Shadow>, layer: bool) {
    let shadow = shadow.filter(|s| s.alpha > 0.0);
    let reach = 2.0 + shadow.map_or(0.0, |s| s.offset[0].abs().max(s.offset[1].abs()) + 3.0 * s.blur);
    let n = size.map(f64::from);
    let corners = [[0.0, 0.0], [n[0], 0.0], [0.0, n[1]], n].map(|[x, y]| [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]]);
    let Some(area) = super::plan::around(&corners, reach, frame) else { return };
    // laid much smaller: shrunk by area first
    let s = (m[0] * m[4] - m[1] * m[3]).abs().sqrt();
    let small = s < 0.75;
    if small {
        let less = n.map(|v| (v * s).round_ties_even().max(1.0));
        let k = [less[0] / n[0], less[1] / n[1]];
        let o = [0.5 / k[0] - 0.5, 0.5 / k[1] - 0.5];
        m = [m[0] / k[0], m[1] / k[1], m[2] + m[0] * o[0] + m[1] * o[1], m[3] / k[0], m[4] / k[1], m[5] + m[3] * o[0] + m[4] * o[1]];
        for (from, to) in [(Some(tile), "tile_less"), (cast, "cast_less")] {
            if let Some(from) = from {
                p.steps.push(Step::Resize { from: from.into(), to: to.into(), size: less.map(|v| v as u32), by: By::Area });
            }
        }
    }
    p.warp(if small { "tile_less" } else { tile }, "laid", area, m);
    let at = [("x", area[0] as f64), ("y", area[1] as f64)];
    let Some(sh) = shadow else {
        p.formula("out", Some(area), &["laid"], values(at),
                  format!("let t = laid(p - vec2<i32>(i32(x), i32(y))); return vec4<f32>(old.rgb * (1.0 - t.w) + t.rgb, {});",
                          if layer { "old.w * (1.0 - t.w) + t.w" } else { "old.w" }));
        return;
    };
    let from = match cast {
        Some(c) => {
            p.warp(if small { "cast_less" } else { c }, "fallen", area, m);
            "fallen"
        }
        None => "laid",
    };
    p.plane("shade", super::plan::size(area), &[from], values([("dx", sh.offset[0]), ("dy", sh.offset[1])]),
            format!("return vec4<f32>({from}_in(vec2<f32>(p) - vec2<f32>(dx, dy)).w);"));
    blur(p, "shade", sh.blur);
    let [r, g, b] = rgb(sh.color);
    p.formula("out", Some(area), &["laid", "shade"], values([at[0], at[1], r, g, b, ("alpha", sh.alpha)]),
              format!("let q = p - vec2<i32>(i32(x), i32(y));
               let t = laid(q);
               let k = shade(q).x * alpha * (1.0 - t.w);
               return vec4<f32>(old.rgb * (1.0 - t.w - k) + vec3<f32>(r, g, b) * k + t.rgb, {});",
                      if layer { "old.w * (1.0 - t.w - k) + t.w + k" } else { "old.w" }));
}

impl Effect for Pieces {
    fn inputs(&self) -> Vec<Input> {
        self.arts.iter().flat_map(Art::photos).collect()
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.laid.iter().any(|l| l.art >= self.arts.len()) {
            bail!("pieces: laid from art {:?} of {}", self.laid.iter().map(|l| l.art).max(), self.arts.len());
        }
        let frame = (cx.w, cx.h);
        let mut photos = Vec::with_capacity(self.arts.len());
        let mut rest = files;
        for a in &self.arts {
            let (mine, more) = rest.split_at(a.photos().count());
            photos.push(mine.iter().map(|d| &**d).collect::<Vec<_>>());
            rest = more;
        }
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, frame.0, frame.1);
        let mut used = Vec::with_capacity(self.arts.len());
        for l in &self.laid {
            let art = &self.arts[l.art];
            let (size, middle) = art.sheet()?;
            let mut p = Plan::default();
            let mut made = Ok(());
            if let Art::Counter { .. } = art {
                p.steps.push(Step::Fill { to: "tile".into(), size: Some(size), color: [0.0; 4] });
                art.draw(&mut p, "tile".into(), &photos[l.art])?;
            } else {
                p.keep(cx, "tile", size, format!("piece {art:?}"), |p, to| made = art.draw(p, to, &photos[l.art]));
            }
            made?;
            used.push(format!("piece {art:?}"));
            let m = l.m;
            let m = [m[0], m[1], m[2] - m[0] * middle[0] - m[1] * middle[1], m[3], m[4], m[5] - m[3] * middle[0] - m[4] * middle[1]];
            let (mut tile, mut cast) = ("tile", None);
            match art {
                Art::Card(c) if !c.tape.is_empty() => {
                    p.keep(cx, "card", size, format!("piece's card {:?} {:?} {}", c.size, c.corner, c.pad()), |p, to| c.cast(p, to));
                    cast = Some("card");
                }
                Art::Bar(b) => if let Some(color) = b.played {
                    p.keep(cx, "played", size, format!("piece's played {b:?}"), |p, to| b.draw(p, to, color));
                    let u = l.played.unwrap_or(0.0).clamp(0.0, 1.0);
                    p.plane("bar", size, &["tile", "played"], values([("x", middle[0] + (u - 0.5) * b.length)]),
                            "return mix(tile(p), played(p), clamp(0.5 - (f32(p.x) - x), 0.0, 1.0));");
                    tile = "bar";
                },
                _ => (),
            }
            lay(&mut p, frame, tile, cast, size, m, l.shadow.as_ref(), false);
            p.run_aside(cx, &[], &[])?;
        }
        // colours on their way to others make every piece anew each frame
        cx.release("piece ", used.len() + MOST, |k| used.iter().any(|u| u == k));
        cx.release("piece's played ", used.len() + MOST, |_| false);
        if self.strength < 1.0 {
            figure::mix(cx, &src, &dst, frame.0, frame.1, self.strength);
        }
        Ok(Drawn::Dst)
    }
}
