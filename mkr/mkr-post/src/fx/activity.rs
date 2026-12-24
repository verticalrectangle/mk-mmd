//! A page of a children's activity book over the picture (activity): ruled paper the picture is printed on, an
//! outline traced in crayon, dots joined in turn, a drawing coloured by number.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow};
use mk_base::rng::Rng;
use mk_base::text::draw::{Anchor, Plane, Type};
use mk_base::text::outline::Font;
use serde::Deserialize;

use super::plan::{Plan, around, luma, values};
use super::recipe::{File, Form, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input, Op, crayon, cv};

const DOT_INK: f64 = 0.95;
/// A number's capital height, a share of the frame's.
const NUMBER_CAP: f64 = 0.016;
const NUMBER_GAP: f64 = 9.0;
const LINE: f64 = 1.6;
const OUTLINE: f64 = 2.4;
const LEGEND_DOT: f64 = 0.018;
const REVEAL: f64 = 0.4;
/// The crayon's length and width, shares of the frame's height.
const TIP: [f64; 2] = [0.085, 0.017];

#[derive(Debug, Clone, Deserialize)]
pub struct Activity {
    pub index: u64,
    pub t: f64,
    /// Its strength.
    pub s: f64,
    pub seed: u64,
    pub paper: [f32; 3],
    pub grain: f64,
    pub rule: Option<Line>,
    pub margin: Option<Line>,
    /// The paper's colour the picture is multiplied against (None: the picture is not on the page).
    pub key: Option<[f32; 3]>,
    pub ink: [f32; 3],
    /// The numbers' font file.
    #[serde(default)]
    pub font: Option<String>,
    /// The figure a trace follows, its layer on this frame.
    #[serde(default)]
    pub figure: Option<String>,
    /// The hits, clip seconds.
    pub times: Vec<f64>,
    pub snap: f64,
    pub fps: f64,
    pub boil: f64,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Line {
    pub color: [f32; 3],
    pub alpha: f64,
    pub width: f64,
    /// The rules' distance, a share of the height; the margin's place, a share of the width.
    #[serde(alias = "pitch")]
    pub at: f64,
}

/// The picture an item shows or takes its outline from: premultiplied float32 RGBA.
#[derive(Debug, Clone, Deserialize)]
pub struct Tile {
    pub rgba: String,
    pub size: [u32; 2],
    pub anchor: [f64; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Item {
    pub index: u64,
    pub t: f64,
    pub at: [f64; 2],
    pub angle: f64,
    pub color: [f32; 3],
    #[serde(default)]
    pub steps: Option<u32>,
    /// None: `points`, or the figure.
    #[serde(default)]
    pub tile: Option<Tile>,
    #[serde(default)]
    pub points: Option<Vec<[f64; 2]>>,
    pub closed: bool,
    #[serde(flatten)]
    pub what: What,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum What {
    Trace {
        dash: f64,
        width: f64,
        offset: f64,
        tip: bool,
    },
    Dots {
        count: usize,
        per: Option<u32>,
        dot: f64,
        width: f64,
        numbers: bool,
        reveal: bool,
        /// What is shown once they are all joined, drawn whole over the page (none: the shape is scribbled over).
        #[serde(default)]
        shown: Vec<Op>,
    },
    Paint {
        per: Option<u32>,
        legend: bool,
        /// Wedges of these crayons, `count` of them; none: the picture's own `clusters` of colour.
        #[serde(default)]
        colors: Vec<[f32; 3]>,
        count: usize,
        #[serde(default)]
        clusters: usize,
    },
}

fn smooth(u: f64) -> f64 {
    u * u * (3.0 - 2.0 * u)
}

impl Item {
    fn hits(&self, times: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = times.iter().copied().filter(|h| *h >= self.t - 1e-9).collect();
        v.sort_by(f64::total_cmp);
        v
    }

    fn count(&self, times: &[f64]) -> f64 {
        self.steps.map_or_else(|| self.hits(times).len().max(1), |s| s as usize) as f64
    }

    /// Steps done at `t`, each taken over `snap` seconds from its hit.
    fn progress(&self, t: f64, times: &[f64], snap: f64) -> f64 {
        let done: f64 = self.hits(times).iter().take_while(|h| t >= **h)
            .map(|h| smooth(if snap <= 0.0 { 1.0 } else { ((t - h) / snap).clamp(0.0, 1.0) })).sum();
        done.min(self.count(times))
    }

    fn per(&self, per: Option<u32>, count: usize, times: &[f64]) -> f64 {
        per.map_or_else(|| (count as f64 / self.count(times)).ceil().max(1.0), f64::from)
    }

    fn placed(&self, anchor: [f64; 2], [w, h]: [u32; 2]) -> [f64; 6] {
        let (s, c) = self.angle.to_radians().sin_cos();
        let at = [self.at[0] * w as f64 - 0.5, self.at[1] * h as f64 - 0.5];
        [c, s, at[0] - (c * anchor[0] + s * anchor[1]), -s, c, at[1] - (-s * anchor[0] + c * anchor[1])]
    }
}

fn carry(m: &[f64; 6], p: [f64; 2]) -> [f64; 2] {
    [m[0] * p[0] + m[1] * p[1] + m[2], m[3] * p[0] + m[4] * p[1] + m[5]]
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1]];
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

fn mix(a: [f64; 2], b: [f64; 2], u: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
}

/// An outline from its highest point on, clockwise.
fn start_top(mut p: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    let area: f64 = (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum();
    if area < 0.0 {
        p.reverse();
    }
    let i = (0..p.len()).min_by(|a, b| p[*a][1].total_cmp(&p[*b][1]).then(p[*a][0].total_cmp(&p[*b][0]))).unwrap_or(0);
    p.rotate_left(i);
    p
}

fn contour(m: &[bool], [w, h]: [u32; 2]) -> Option<Vec<[f64; 2]>> {
    let c = cv::fewer(&cv::outline(m, w as usize, h as usize)?, 0.6);
    (c.len() >= 3).then(|| start_top(c.iter().map(|p| p.map(f64::from)).collect()))
}

/// `n` points evenly along a path.
fn resample(p: &[[f64; 2]], n: usize, closed: bool) -> Vec<[f64; 2]> {
    let mut p = p.to_vec();
    if closed {
        p.push(p[0]);
    }
    let seg: Vec<f64> = p.windows(2).map(|w| dist(w[0], w[1])).collect();
    let total: f64 = seg.iter().sum();
    if total <= 0.0 {
        return vec![p[0]; n];
    }
    let (mut k, mut acc) = (0, 0.0);
    (0..n).map(|j| {
        let s = total * j as f64 / if closed { n } else { (n - 1).max(1) } as f64;
        while k < seg.len() - 1 && acc + seg[k] < s {
            acc += seg[k];
            k += 1;
        }
        mix(p[k], p[k + 1], if seg[k] <= 0.0 { 0.0 } else { ((s - acc) / seg[k]).clamp(0.0, 1.0) })
    }).collect()
}

/// The first `share` of a path.
fn head(p: &[[f64; 2]], share: f64, closed: bool) -> Vec<[f64; 2]> {
    let mut p = p.to_vec();
    if closed {
        p.push(p[0]);
    }
    let seg: Vec<f64> = p.windows(2).map(|w| dist(w[0], w[1])).collect();
    let s = seg.iter().sum::<f64>() * share.clamp(0.0, 1.0);
    let (mut out, mut acc) = (vec![p[0]], 0.0);
    for (w, d) in p.windows(2).zip(seg) {
        if acc + d >= s {
            out.push(mix(w[0], w[1], if d <= 0.0 { 0.0 } else { (s - acc) / d }));
            return out;
        }
        out.push(w[1]);
        acc += d;
    }
    out
}

// ------------------------------------------------------------------------------------------- colour by number
#[derive(Clone)]
struct Region {
    label: u32,
    number: u32,
    color: [f32; 3],
    at: [f64; 2],
    area: usize,
    room: f64,
}

/// A drawing cut into its numbered regions: each pixel's (0: none), and the lines between them.
struct Sheet {
    lab: Vec<[f32; 4]>,
    edge: Vec<[f32; 4]>,
    regions: Vec<Region>,
    outline: Option<Vec<[f64; 2]>>,
}

/// The middle of the widest place of a region, and how wide.
fn room(m: &[bool], w: usize, h: usize) -> ([f64; 2], f64) {
    // (a pixel of nothing all round)
    let (pw, ph) = (w + 2, h + 2);
    let mut off = vec![true; pw * ph];
    for (i, v) in m.iter().enumerate() {
        off[(i / w + 1) * pw + i % w + 1] = !v;
    }
    let d = cv::distance(&off, pw, ph).0;
    let i = d.iter().enumerate().fold(0, |b, (i, v)| if *v > d[b] { i } else { b });
    ([(i % pw) as f64 - 1.0, (i / pw) as f64 - 1.0], d[i] as f64)
}

/// OpenCV's Lab of floating RGB: between the entries of a table 33 colours a side, in 16ths of a step.
struct Lab(Vec<[i32; 3]>);

impl Lab {
    const SIDE: usize = 33;
    const ONE: f64 = 16384.0;

    fn new() -> Lab {
        let lines: Vec<f64> = (0..Self::SIDE).map(|i| {
            let v = i as f64 / (Self::SIDE - 1) as f64;
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        }).collect();
        const DARK: f64 = 216.0 / 24389.0;
        let f = |v: f64| if v > DARK { v.cbrt() } else { v * (841.0 / 108.0) + 16.0 / 116.0 };
        let mut out = Vec::with_capacity(Self::SIDE.pow(3));
        for r in &lines {
            for g in &lines {
                for b in &lines {
                    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
                    let (fx, fy) = (f((0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456), f(y));
                    let fz = f((0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754);
                    let l = if y > DARK { 116.0 * fy - 16.0 } else { y * (24389.0 / 27.0) };
                    out.push([l / 100.0, (500.0 * (fx - fy) + 128.0) / 256.0, (200.0 * (fy - fz) + 128.0) / 256.0]
                        .map(|v| (v * Self::ONE).round_ties_even() as i32));
                }
            }
        }
        Lab(out)
    }

    fn of(&self, c: [f32; 3]) -> [f32; 3] {
        let at = c.map(|v| (f64::from(v) * Self::ONE).round_ties_even() as usize);
        let (cell, part) = (at.map(|v| v >> 9), at.map(|v| ((v & 511) >> 5) as i32));
        let mut sum = [0i32; 3];
        for corner in 0..8usize {
            let on = [corner & 1, corner >> 1 & 1, corner >> 2];
            let w: i32 = (0..3).map(|k| if on[k] == 1 { part[k] } else { 16 - part[k] }).product();
            let [r, g, b]: [usize; 3] = std::array::from_fn(|k| (cell[k] + on[k]).min(Self::SIDE - 1));
            let entry = self.0[(r * Self::SIDE + g) * Self::SIDE + b];
            (0..3).for_each(|k| sum[k] += w * entry[k]);
        }
        let [l, a, b] = sum.map(|v| f64::from((v + 2048) >> 12) / Self::ONE);
        [(l * 100.0) as f32, (a * 256.0 - 128.0) as f32, (b * 256.0 - 128.0) as f32]
    }
}

fn by_colour(tile: &[f32], w: usize, h: usize, k: usize, seed: u64) -> (Vec<u32>, Vec<Region>) {
    const MIN_SHARE: f64 = 0.006;
    const MOST: usize = 24;
    let n = w * h;
    let inside: Vec<bool> = (0..n).map(|i| tile[4 * i + 3] >= 0.5).collect();
    let px: Vec<usize> = (0..n).filter(|i| inside[*i]).collect();
    if px.is_empty() {
        return (vec![0; n], Vec::new());
    }
    let col = |i: usize| -> [f32; 3] { std::array::from_fn(|c| (tile[4 * i + c] / tile[4 * i + 3].max(1e-6)).clamp(0.0, 1.0)) };
    let table = Lab::new();
    let data: Vec<[f32; 3]> = px.iter().map(|i| table.of(col(*i))).collect();
    let k = k.min(data.len());
    let idx = cv::clusters(&data, k, seed, 30, 0.5, 3);
    let mut counts = vec![0usize; k];
    idx.iter().for_each(|i| counts[*i as usize] += 1);
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|i| std::cmp::Reverse(counts[*i]));
    let mut rank = vec![0u8; k];
    order.iter().enumerate().for_each(|(r, i)| rank[*i] = r as u8 + 1);
    let mut cl = vec![0u8; n];
    px.iter().zip(&idx).for_each(|(p, i)| cl[*p] = rank[*i as usize]);
    let mut cl = cv::median5(&cl, w, h);
    cl.iter_mut().zip(&inside).for_each(|(c, i)| *c *= *i as u8);
    // the largest parts keep a number, the crumbs go to the nearest of them
    let mut found: Vec<(usize, u32, Vec<bool>)> = Vec::new();
    for c in 1..=k as u32 {
        let of: Vec<bool> = cl.iter().map(|v| *v as u32 == c).collect();
        let (part, sizes) = cv::parts(&of, w, h);
        for (j, size) in sizes.iter().enumerate().skip(1).filter(|(_, s)| **s as f64 >= MIN_SHARE * px.len() as f64) {
            found.push((*size, c, part.iter().map(|p| *p == j as u32).collect()));
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    if found.is_empty() {
        found.push((px.len(), 1, inside.clone()));
    }
    found.truncate(MOST);
    let mut big = vec![0u32; n];
    for (r, f) in found.iter().enumerate() {
        f.2.iter().zip(&mut big).filter(|(m, _)| **m).for_each(|(_, b)| *b = r as u32 + 1);
    }
    if (0..n).any(|i| inside[i] && big[i] == 0) {
        let set: Vec<bool> = big.iter().map(|b| *b > 0).collect();
        let near = cv::distance(&set, w, h).1;
        for i in (0..n).filter(|i| inside[*i] && !set[*i]) {
            big[i] = big[near[i] as usize];
        }
    }
    let regions = found.iter().enumerate().filter_map(|(r, f)| {
        let label = r as u32 + 1;
        let m: Vec<bool> = big.iter().map(|b| *b == label).collect();
        let mine: Vec<usize> = (0..n).filter(|i| m[*i]).collect();
        let mut sum = [0f64; 3];
        mine.iter().for_each(|i| sum.iter_mut().zip(col(*i)).for_each(|(s, v)| *s += v as f64));
        let (at, room) = room(&m, w, h);
        (!mine.is_empty()).then(|| Region { label, number: f.1, color: sum.map(|s| (s / mine.len() as f64) as f32), at, area: mine.len(), room })
    }).collect();
    (big, regions)
}

fn wedges(tile: &[f32], w: usize, h: usize, anchor: [f64; 2], count: usize, colors: &[[f32; 3]]) -> (Vec<u32>, Vec<Region>) {
    let label = |i: usize| {
        if tile[4 * i + 3] < 0.5 {
            return 0;
        }
        let (x, y) = ((i % w) as f64 - anchor[0], (i / w) as f64 - anchor[1]);
        let a = (x.atan2(-y).to_degrees() + 360.0) % 360.0;
        (a * count as f64 / 360.0) as u32 % count as u32 + 1
    };
    let lab: Vec<u32> = (0..w * h).map(label).collect();
    let regions = (0..count).filter_map(|j| {
        let m: Vec<bool> = lab.iter().map(|l| *l == j as u32 + 1).collect();
        let area = m.iter().filter(|v| **v).count();
        let c = j % colors.len();
        let (at, room) = room(&m, w, h);
        (area > 0).then(|| Region { label: j as u32 + 1, number: c as u32 + 1, color: colors[c], at, area, room })
    }).collect();
    (lab, regions)
}

/// The sheets of the run, by what they are made of.
static SHEETS: Mutex<VecDeque<(String, Arc<Sheet>)>> = Mutex::new(VecDeque::new());
/// The outlines of the run's pictures, the same way.
#[allow(clippy::type_complexity)]
static OUTLINES: Mutex<VecDeque<(String, Arc<Option<Vec<[f64; 2]>>>)>> = Mutex::new(VecDeque::new());

fn known<T>(store: &Mutex<VecDeque<(String, Arc<T>)>>, key: &str, make: impl FnOnce() -> T) -> Arc<T> {
    if let Some(v) = store.lock().unwrap().iter().find(|e| e.0 == key) {
        return v.1.clone();
    }
    let v = Arc::new(make());
    let mut s = store.lock().unwrap();
    s.push_back((key.to_owned(), v.clone()));
    if s.len() > 32 {
        s.pop_front();
    }
    v
}

// ---------------------------------------------------------------------------------------------------- drawing
struct Page<'a> {
    a: &'a Activity,
    p: Plan,
    size: [u32; 2],
    px: f64,
    step: u64,
    font: Option<Type>,
}

impl Page<'_> {
    fn frame(&self) -> (u32, u32) {
        (self.size[0], self.size[1])
    }

    fn rng(&self, more: &[u64]) -> Rng {
        let mut v = vec![self.a.seed, self.a.index];
        v.extend_from_slice(more);
        Rng::new(&v[..])
    }

    /// Shapes in one colour on the page.
    fn inked(&mut self, points: &[[f64; 2]], margin: f64, forms: Vec<Form>, color: [f32; 3], alpha: f64) {
        if let Some(b) = around(points, margin, self.frame()) {
            self.p.draw("mask", b, forms);
            self.p.ink("out", "mask", b, color, alpha);
        }
    }

    fn discs(&mut self, points: &[[f64; 2]], radius: f64, color: [f32; 3]) {
        let forms = points.iter().map(|p| Form::Disc { at: *p, radius, v: 1.0 }).collect();
        self.inked(points, radius + 3.0, forms, color, DOT_INK);
    }

    fn crayon(&mut self, path: &[[f64; 2]], width: f64, color: [f32; 3], key: [u64; 2]) {
        if path.len() < 2 {
            return;
        }
        let mut rng = self.rng(&[key[0], key[1], self.step]);
        let mut path = path.to_vec();
        let wob = self.a.boil * self.px;
        if wob > 0.0 && path.len() > 2 {
            // (a few places along it moved, those between with them)
            let k = (path.len() / 8).max(2);
            let r: Vec<[f64; 2]> = rng.uniform_rows(-wob, wob, k);
            let last = (path.len() - 1) as f64;
            for (i, p) in path.iter_mut().enumerate() {
                let u = i as f64 / last * (k - 1) as f64;
                let j = (u as usize).min(k - 2);
                let m = mix(r[j], r[j + 1], u - j as f64);
                *p = [p[0] + m[0], p[1] + m[1]];
            }
        }
        let wpx = width * self.px;
        let Some(b) = around(&path, wpx + 6.0, self.frame()) else { return };
        self.p.draw("mask", b, vec![Form::Path { points: path, closed: false, width: wpx, v: 1.0 }]);
        crayon::stroke(&mut self.p, "out", "mask", b, wpx, self.px, &mut rng, 0.8, color, 0.92);
    }

    /// A number in the page's font, its middle at `at`.
    fn number(&mut self, text: &str, at: [f64; 2], color: [f32; 3], cap: f64) -> Result<()> {
        let font = self.font.as_ref().context("an activity's numbers have no font")?;
        let [_, t, _, b] = Type::new(font.font.clone(), 200.0).bbox("H", Anchor::LeftTop);
        let em = (200.0 * cap * self.size[1] as f64 / (b - t).max(1.0)).round_ties_even().max(4.0);
        let font = Type::new(font.font.clone(), em);
        let (up, down) = font.metrics();
        let adv = font.length(text);
        let mut on = Plane::new(adv.ceil() as usize + 6, (up + down) as usize + 6);
        font.draw(&mut on, [3.0, 3.0 + up], text, Anchor::LeftBase);
        let inked = |y: &usize| on.data[y * on.w..(y + 1) * on.w].iter().any(|v| *v > 0.05);
        let mid = match ((0..on.h).find(inked), (0..on.h).rev().find(inked)) {
            (Some(a), Some(b)) => 0.5 * (a + b) as f64,
            _ => 3.0 + up,
        };
        let (x, y) = ((at[0] - 3.0 - adv / 2.0).round_ties_even() as i32, (at[1] - mid).round_ties_even() as i32);
        let wh = [on.w as u32, on.h as u32];
        self.p.steps.push(Step::Put { to: "text".into(), size: wh, data: on.data.iter().map(|v| [*v; 4]).collect() });
        self.p.ink("out", "text", [x, y, x + wh[0] as i32, y + wh[1] as i32], color, DOT_INK);
        Ok(())
    }

    /// The crayon itself, its tip at `at`, drawing toward `d`.
    fn tip(&mut self, at: [f64; 2], d: [f64; 2], color: [f32; 3]) {
        let h = self.size[1] as f64;
        let (l, w) = (TIP[0] * h, TIP[1] * h);
        let unit = |v: [f64; 2]| {
            let n = v[0].hypot(v[1]).max(1e-9);
            [v[0] / n, v[1] / n]
        };
        let d = unit(d);
        let back = unit([0.55 - 0.45 * d[0], -0.83 - 0.45 * d[1]]);
        let on = |along: f64, side: f64| [at[0] + back[0] * along * l - back[1] * side * w, at[1] + back[1] * along * l + back[0] * side * w];
        let bar = |a: f64, b: f64, s: f64| vec![on(a, s), on(b, s), on(b, -s), on(a, -s)];
        let dark = color.map(|c| c * 0.72);
        let reach = [at, on(1.0, 1.0), on(1.0, -1.0), on(0.16, 1.0), on(0.16, -1.0)];
        let Some(b) = around(&reach, 3.0, self.frame()) else { return };
        for (points, c) in [(vec![at, on(0.16, 0.5), on(0.16, -0.5)], dark), (bar(0.16, 1.0, 0.5), color), (bar(0.38, 0.86, 0.52), [0.96, 0.94, 0.9])] {
            self.p.draw("mask", b, vec![Form::Fill { points, v: 1.0 }]);
            self.p.ink("out", "mask", b, c, 1.0);
        }
        let bands = [0.5, 0.74].map(|u| Form::Path { points: vec![on(u, 0.5), on(u, -0.5)], closed: false, width: (0.06 * w).max(1.0), v: 1.0 });
        self.p.draw("mask", b, bands.to_vec());
        self.p.ink("out", "mask", b, dark, 0.9);
    }

    /// The path an item follows, frame px.
    fn outline(&self, it: &Item, tile: Option<&[f32]>, figure: Option<&[u8]>) -> Option<Vec<[f64; 2]>> {
        let [w, h] = self.size;
        if let Some(p) = &it.points {
            return Some(p.iter().map(|p| [p[0] * w as f64 - 0.5, p[1] * h as f64 - 0.5]).collect());
        }
        if let (Some(t), Some(f)) = (&it.tile, tile) {
            let c = known(&OUTLINES, &t.rgba, || contour(&f.as_chunks::<4>().0.iter().map(|c| c[3] >= 0.5).collect::<Vec<_>>(), t.size));
            let m = it.placed(t.anchor, self.size);
            return Some(c.as_ref().as_ref()?.iter().map(|p| carry(&m, *p)).collect());
        }
        let off = match it.what {
            What::Trace { offset, .. } => offset * self.px,
            _ => 0.0,
        };
        // only the figure's box and what it grows by is looked at
        let on: Vec<bool> = figure?.iter().map(|v| *v >= 128).collect();
        let (wu, hu, g) = (w as usize, h as usize, off.ceil() as usize + 1);
        let (x0, y0, x1, y1) = cv::bounds(&on, wu, hu)?;
        let (x0, y0, x1, y1) = (x0.saturating_sub(g), y0.saturating_sub(g), (x1 + g).min(wu), (y1 + g).min(hu));
        let (bw, bh) = (x1 - x0, y1 - y0);
        let mut m: Vec<bool> = (y0..y1).flat_map(|y| on[y * wu + x0..y * wu + x1].iter().copied()).collect();
        if off > 0.0 {
            m = cv::distance(&m, bw, bh).0.iter().map(|d| *d as f64 <= off).collect();
        }
        let mut c = cv::fewer(&cv::outline(&m, bw, bh)?, 0.6);
        c.iter_mut().for_each(|p| *p = [p[0] + x0 as i32, p[1] + y0 as i32]);
        (c.len() >= 3).then(|| start_top(c.iter().map(|p| p.map(f64::from)).collect()))
    }

    fn trace(&mut self, it: &Item, path: &[[f64; 2]], (dash, width, tip): (f64, f64, bool)) {
        let a = self.a;
        let long: f64 = path.windows(2).map(|w| dist(w[0], w[1])).sum::<f64>() + if it.closed { dist(path[path.len() - 1], path[0]) } else { 0.0 };
        let n = ((long / (dash * self.px).max(1.0)) as usize).max(2);
        self.discs(&resample(path, n, it.closed), 1.9 * self.px, a.ink);
        let share = it.progress(a.t, &a.times, a.snap) / it.count(&a.times);
        if share <= 0.0 {
            return;
        }
        let done = head(path, share, it.closed);
        self.crayon(&done, width, it.color, [it.index, 1]);
        let last = it.hits(&a.times).into_iter().rfind(|h| *h <= a.t);
        if tip && last.is_some_and(|l| a.t - l < a.snap + 0.35) && share < 1.0 + 1e-9 && done.len() > 1 {
            let (p, q) = (done[done.len() - 2], done[done.len() - 1]);
            self.tip(q, [q[0] - p[0], q[1] - p[1]], it.color);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dots(&mut self, it: &Item, path: &[[f64; 2]], count: usize, per: Option<u32>, dot: f64, width: f64, numbers: bool,
            reveal: Option<(&[Op], [usize; 2])>) -> Result<()> {
        let a = self.a;
        let pts = resample(path, count, true);
        let n = pts.len();
        let c = pts.iter().fold([0.0; 2], |s, p| [s[0] + p[0] / n as f64, s[1] + p[1] / n as f64]);
        let per = it.per(per, n, &a.times);
        let joined = (it.progress(a.t, &a.times, a.snap) * per).min(n as f64);
        let k = (joined + 1e-9).floor() as usize;
        if joined > 0.0 {
            let mut line = pts[..(k + 1).min(n)].to_vec();
            if k >= n {
                line.push(pts[0]);
            } else if joined > k as f64 {
                line.push(mix(pts[k], pts[(k + 1) % n], joined - k as f64));
            }
            self.crayon(&line, width, it.color, [it.index, 2]);
        }
        if let Some((shown, file)) = reveal.filter(|_| joined >= n as f64 - 1e-9) {
            let hits = it.hits(&a.times);
            let need = (n as f64 / per).ceil() as usize;
            let whole = hits.get(need - 1).or(hits.last()).copied().unwrap_or(a.t) + a.snap;
            let u = smooth(((a.t - whole) / REVEAL).clamp(0.0, 1.0));
            if u > 0.0 {
                self.reveal(it, shown, file, u);
            }
        }
        let r = dot * self.px;
        self.discs(&pts, r, a.ink);
        if numbers {
            let gap = r + NUMBER_GAP * self.px + 0.5 * NUMBER_CAP * self.size[1] as f64;
            for (j, q) in pts.iter().enumerate() {
                let v = [q[0] - c[0], q[1] - c[1]];
                let l = v[0].hypot(v[1]).max(1e-9);
                self.number(&(j + 1).to_string(), [q[0] + v[0] / l * gap, q[1] + v[1] / l * gap], a.ink, NUMBER_CAP)?;
            }
        }
        Ok(())
    }

    /// The box of the frame a tile laid by `m` covers.
    fn covers(&self, m: &[f64; 6], [tw, th]: [u32; 2]) -> Option<[i32; 4]> {
        let (tw, th) = (tw as f64, th as f64);
        around(&[[0.0, 0.0], [tw, 0.0], [0.0, th], [tw, th]].map(|p| carry(m, p)), 2.0, self.frame())
    }

    fn reveal(&mut self, it: &Item, shown: &[Op], [file, first]: [usize; 2], u: f64) {
        if !shown.is_empty() {
            self.p.steps.push(Step::Copy { from: "out".into(), to: "shown".into() });
            self.p.steps.push(Step::Ops { on: "shown".into(), ops: shown.to_vec(), first: Some(first) });
            self.p.formula("out", None, &["shown"], values([("u", u)]), "return mix(old, shown(p), u);");
            return;
        }
        let Some(t) = &it.tile else { return };
        let m = it.placed(t.anchor, self.size);
        let Some(b) = self.covers(&m, t.size) else { return };
        self.p.steps.push(Step::Read { file, to: "tile".into() });
        self.p.warp("tile", "carried", b, m);
        let mut rng = self.rng(&[it.index, self.step, 5]);
        crayon::Scribble { on: "out", area: b, region: "carried(at).w >= 0.5", reads: &["carried"], label: 0.0, tooth: "tooth", angle: 35.0,
                           density: 0.85, color: it.color, alpha: 0.92 * u }.lay(&mut self.p, self.px, &mut rng, false);
    }

    fn sheet(&self, it: &Item, tile: &[f32], (colors, count, clusters): (&[[f32; 3]], usize, usize)) -> Option<(String, Arc<Sheet>)> {
        let t = it.tile.as_ref()?;
        let [w, h] = t.size.map(|v| v as usize);
        let key = format!("{} {colors:?} {count} {clusters} {}", t.rgba, self.a.seed);
        let made = known(&SHEETS, &key, || {
            let (lab, regions) = if colors.is_empty() { by_colour(tile, w, h, clusters, self.a.seed) }
                                 else { wedges(tile, w, h, t.anchor, count, colors) };
            let line = |i: usize| (!i.is_multiple_of(w) && lab[i] != lab[i - 1] || i >= w && lab[i] != lab[i - w]) && lab[i] > 0;
            let edge: Vec<[f32; 4]> = (0..w * h).map(|i| {
                let (x, y) = (i % w, i / w);
                [(line(i) || x > 0 && line(i - 1) || y > 0 && line(i - w) || x > 0 && y > 0 && line(i - w - 1)) as u8 as f32; 4]
            }).collect();
            Sheet { edge, regions, lab: lab.iter().map(|l| [*l as f32; 4]).collect(),
                    outline: contour(&tile.as_chunks::<4>().0.iter().map(|c| c[3] >= 0.5).collect::<Vec<_>>(), t.size) }
        });
        Some((key, made))
    }

    fn paint(&mut self, cx: &Ctx, it: &Item, tile: &[f32], per: Option<u32>, how: (&[[f32; 3]], usize, usize), legend: bool) -> Result<()> {
        let (a, px) = (self.a, self.px);
        let (Some(t), Some((key, sheet))) = (&it.tile, self.sheet(it, tile, how)) else { return Ok(()) };
        if sheet.regions.is_empty() {
            return Ok(());
        }
        let m = it.placed(t.anchor, self.size);
        let whole = [0, 0, t.size[0] as i32, t.size[1] as i32];
        let mut order: Vec<&Region> = sheet.regions.iter().collect();
        order.sort_by_key(|r| (r.number, std::cmp::Reverse(r.area)));
        let filled = (it.progress(a.t, &a.times, a.snap) * it.per(per, order.len(), &a.times)).min(order.len() as f64);
        let covers = self.covers(&m, t.size);
        if let (true, Some(b)) = (filled > 0.0, covers) {
            let key = format!("activity.lab {key}");
            self.p.keep(cx, "lab", t.size, key, |p, to| crayon::put(p, to, t.size, sheet.lab.clone()));
            let seed = a.seed + 17 * (it.index + 1);
            self.p.keep(cx, "grain", t.size, format!("tooth {:?} {px} {seed}", t.size), |p, to| crayon::put(p, to, t.size, crayon::tooth(t.size, px, seed)));
            self.p.steps.push(Step::Fill { to: "wax".into(), size: Some(t.size), color: [0.0; 4] });
            for (j, r) in order.iter().enumerate() {
                let share = (filled - j as f64).clamp(0.0, 1.0);
                if share <= 0.0 {
                    break;
                }
                let mut rng = self.rng(&[it.index, r.label as u64, self.step]);
                let angle = 20.0 + 140.0 * rng.random();
                crayon::Scribble { on: "wax", area: whole, region: "lab(at).x == label", reads: &["lab"], label: r.label as f64, tooth: "grain",
                                   angle, density: 0.55 + 0.4 * share, color: r.color, alpha: (share * 1.5).min(1.0) * 0.93 }
                    .lay(&mut self.p, px, &mut rng, true);
            }
            self.p.warp("wax", "carried", b, m);
            self.p.formula("out", Some(b), &["carried"], values([("x", b[0] as f64), ("y", b[1] as f64)]),
                           "let c = carried(p - vec2<i32>(i32(x), i32(y)));
                            return vec4<f32>(old.xyz * (1.0 - clamp(c.w, 0.0, 1.0)) + c.xyz, old.w);");
        }
        if let Some(b) = covers {
            self.p.keep(cx, "lines", t.size, format!("activity.lines {key} {px}"), |p, to| {
                p.steps.push(Step::Put { to: "put".into(), size: t.size, data: sheet.edge.clone() });
                p.steps.push(Step::Copy { from: "put".into(), to: "inner".into() });
                let sigma = (0.35 * LINE * px).max(0.3);
                p.steps.push(Step::Blur { plane: "inner".into(), sigma: [sigma; 2], past: Past::MirrorOnce });
                let rim = sheet.outline.iter().map(|c| Form::Path { points: c.clone(), closed: true, width: OUTLINE * px, v: 1.0 }).collect();
                p.draw("mask", whole, rim);
                p.plane(to, t.size, &["inner", "mask"], Vec::new(), "return max(clamp(inner(p) * 1.6, vec4<f32>(0.0), vec4<f32>(1.0)), mask(p));");
            });
            self.p.warp("lines", "carried", b, m);
            self.p.ink("out", "carried", b, a.ink, DOT_INK);
        }
        for r in &sheet.regions {
            if r.room >= 0.45 * NUMBER_CAP * self.size[1] as f64 {
                self.number(&r.number.to_string(), carry(&m, r.at), a.ink, NUMBER_CAP * 0.9)?;
            }
        }
        if legend {
            let r = LEGEND_DOT * self.size[1] as f64;
            // the last region of a number gives its colour
            let nums: std::collections::BTreeMap<u32, [f32; 3]> = sheet.regions.iter().map(|r| (r.number, r.color)).collect();
            let base = carry(&m, [t.anchor[0], t.size[1] as f64 + 2.5 * r]);
            let x = base[0] - 4.2 * r * (nums.len() as f64 - 1.0) / 2.0;
            for (j, (num, color)) in nums.into_iter().enumerate() {
                let c = [x + j as f64 * 4.2 * r, base[1]];
                if around(&[c], r + 3.0, self.frame()).is_none() {
                    continue;
                }
                self.inked(&[c], r + 3.0, vec![Form::Disc { at: c, radius: r, v: 1.0 }], color, 0.95);
                self.inked(&[c], r + 3.0, vec![Form::Ring { at: c, radius: r, width: 1.2 * px, v: 1.0 }], a.ink, DOT_INK);
                self.number(&num.to_string(), [c[0] + 1.75 * r, c[1]], a.ink, NUMBER_CAP)?;
            }
        }
        Ok(())
    }

    /// The paper, its rules and its margin.
    fn paper(&mut self, cx: &Ctx) {
        let (a, px, size) = (self.a, self.px, self.size);
        let (w, h) = (size[0] as f64, size[1] as f64);
        let key = format!("activity.page {size:?} {} {} {:?} {:?} {:?}", a.seed, a.grain, a.paper, a.rule, a.margin);
        self.p.keep(cx, "page", size, key, |p, to| {
            crayon::put(p, to.clone(), size, crayon::fibres(size, px, a.seed, a.grain, a.paper));
            let all = [0, 0, size[0] as i32, size[1] as i32];
            let line = |a: [f64; 2], b: [f64; 2], l: &Line| Form::Path { points: vec![a, b], closed: false, width: l.width * px, v: 1.0 };
            if let Some(r) = &a.rule {
                let ys = std::iter::successors(Some(r.at * h), |y| Some(y + r.at * h)).take_while(|y| *y < h);
                p.draw("mask", all, ys.map(|y| line([-4.0, y], [w + 4.0, y], r)).collect());
                p.ink(to.clone(), "mask", all, r.color, r.alpha);
            }
            if let Some(m) = &a.margin {
                let x = m.at * w;
                p.draw("mask", all, vec![line([x, -4.0], [x, h + 4.0], m)]);
                p.ink(to.clone(), "mask", all, m.color, m.alpha);
            }
            p.formula(to, None, &[], Vec::new(), "return clamp(old, vec4<f32>(0.0), vec4<f32>(1.0));");
        });
    }
}

impl Activity {
    fn files(&self) -> Vec<File> {
        self.items.iter().filter_map(|i| i.tile.as_ref()).map(|t| File::Floats(t.rgba.clone(), t.size)).collect()
    }

    fn shown(&self) -> impl Iterator<Item = &Op> {
        self.items.iter().flat_map(|i| match &i.what {
            What::Dots { shown, .. } => shown.iter(),
            _ => [].iter(),
        })
    }
}

impl Effect for Activity {
    fn inputs(&self) -> Vec<Input> {
        let mut v: Vec<Input> = self.files().iter().map(File::input).collect();
        self.shown().for_each(|o| v.extend(o.effect().inputs()));
        v.extend(self.figure.iter().map(|f| Input::Png(f.clone(), crate::pngio::Kind::Luma)));
        v
    }

    fn draw(&self, cx: &mut Ctx, inputs: &[Arc<Decoded>]) -> Result<Drawn> {
        let s = self.s.clamp(0.0, 1.0);
        let size = [cx.w, cx.h];
        let px = cx.w.min(cx.h) as f64 / 1080.0;
        let figure = match &self.figure {
            Some(_) => Some(luma(cx, inputs.last().context("an activity's figure is missing")?)?),
            None => None,
        };
        let font = match &self.font {
            Some(f) => Some(Type::new(Font::open(f).map_err(|e| anyhow!("{f}: {e}"))?, 10.0)),
            None => None,
        };
        let step = (self.t * self.fps + 1e-6).floor() as i64 as u64 % (1 << 32);
        let mut g = Page { a: self, p: Plan::default(), size, px, step, font };
        g.paper(cx);
        g.p.keep(cx, "tooth", size, format!("tooth {size:?} {px} {}", self.seed), |p, to| crayon::put(p, to, size, crayon::tooth(size, px, self.seed)));
        let k = self.key.unwrap_or([1.0; 3]).map(|v| v.max(1e-3) as f64);
        g.p.formula("out", None, &["in", "page"], values([("r", k[0]), ("g", k[1]), ("b", k[2]), ("keyed", self.key.is_some() as u8 as f64)]),
                    "let page_c = page(p).xyz;
                     let pic = select(vec3<f32>(1.0), min(in_(p).xyz / vec3<f32>(r, g, b), vec3<f32>(1.0)), keyed > 0.5);
                     return vec4<f32>(unit3(page_c * pic), 1.0);");
        let mut files = 0..;
        let mut first = self.files().len();
        for it in &self.items {
            let file = it.tile.as_ref().and_then(|_| files.next());
            let tile = match file.map(|f: usize| &*inputs[f]) {
                Some(Decoded::Floats(v)) => Some(&v[..]),
                _ => None,
            };
            let own = first;
            if let What::Dots { shown, .. } = &it.what {
                first += shown.iter().map(|o| o.effect().inputs().len()).sum::<usize>();
            }
            if self.t < it.t {
                continue;
            }
            match &it.what {
                What::Paint { per, legend, colors, count, clusters } => {
                    g.paint(cx, it, tile.context("a picture to colour by number has no tile")?, *per, (colors, *count, *clusters), *legend)?;
                }
                what => {
                    let Some(path) = g.outline(it, tile, figure.as_deref()).filter(|p| p.len() >= 2) else { continue };
                    match what {
                        What::Trace { dash, width, tip, .. } => g.trace(it, &path, (*dash, *width, *tip)),
                        What::Dots { count, per, dot, width, numbers, reveal, shown } =>
                            g.dots(it, &path, *count, *per, *dot, *width, *numbers, reveal.then_some((&shown[..], [file.unwrap_or(0), own])))?,
                        What::Paint { .. } => {}
                    }
                }
            }
        }
        g.p.run(cx, &self.files(), inputs, s)
    }
}
