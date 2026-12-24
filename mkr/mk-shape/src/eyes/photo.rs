//! A photo's outline, and how far the thing's own is from it: by how much, where, and in which direction.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::{DVec2, DVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::cut::{Hints, Open, areas, cut, numbers, widest};
use super::report::{length, place, way, whereabouts};
use super::wide::fast;
use super::stretch::{Left, Patch, Stretch, Whole, left};
use super::{Look, Mark, Outline, View};

/// Which part of a photo is the thing: 1 on it, 0 beside it, between at its edge. Rows top first.
#[derive(Clone, Debug, Default)]
pub struct Mask {
    pub size: [usize; 2],
    pub on: Vec<f32>,
    /// What makes it doubtful, in words; empty: good enough to measure by.
    pub doubts: Vec<String>,
    /// Where the photo shows no edge although the outline is there; empty: nowhere.
    pub blind: Vec<bool>,
    /// Parts that may be the thing or not.
    pub open: Vec<Open>,
    /// Where it was said that nothing is known (the grey of a mask in black, grey and white); empty: nowhere.
    pub untold: Vec<bool>,
    /// Where its edge is so faint that the thing may go on beyond it in the ground's own colour; empty: nowhere.
    pub faint: Vec<bool>,
    /// Pixels that are said to be the thing although they look like the ground.
    pub said: Vec<usize>,
    /// Why it is not the thing's outline at all ([`Mask::unsure`]).
    pub lost: Option<String>,
    /// Pixels of the photo to one of its own.
    pub scale: f64,
}

/// A place where the outlines differ.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Miss {
    /// The form whose edge that is.
    pub form: String,
    /// On the thing, metres.
    pub at: [f64; 3],
    /// How the thing's edge would have to move there.
    pub to: [f64; 3],
    pub off: f64,
    pub says: String,
}

/// A thing against a photo.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Against {
    pub photo: String,
    /// What both cover of what either covers, 0 to 1.
    pub overlap: f64,
    /// Between the outlines, metres.
    pub mean: f64,
    pub most: f64,
    /// The worst places, the worst first.
    pub misses: Vec<Miss>,
    /// All that is left, piece by piece, what costs most first; and what one change of a whole form would take of it.
    pub runs: Vec<Stretch>,
    pub patches: Vec<Patch>,
    pub wholes: Vec<Whole>,
    pub doubts: Vec<String>,
    /// Why the photo's outline is not sure; then the numbers above say nothing and are not told.
    pub unsure: Option<String>,
}

impl Against {
    /// Of a photo whose outline is not known.
    pub fn none(name: &str, mask: &Mask) -> Against {
        Against { photo: name.into(), overlap: 0.0, mean: 0.0, most: 0.0, misses: Vec::new(), runs: Vec::new(), patches: Vec::new(), wholes: Vec::new(), doubts: mask.doubts.clone(), unsure: mask.unsure() }
    }
    fn head(&self) -> String {
        format!("{}: outline {:.1} %, off by {} on average, {} at most", self.photo, 100.0 * self.overlap, length(self.mean), length(self.most))
    }
    /// One line.
    pub fn short(&self) -> String {
        if let Some(why) = &self.unsure {
            return format!("{}: its outline is not sure, so nothing is measured: {why}", self.photo);
        }
        let mut t = self.head();
        for (i, m) in self.misses.iter().enumerate() {
            t += &format!("{} {}", if i == 0 { "; worst:" } else { ";" }, m.says);
        }
        t
    }
    pub fn text(&self) -> String {
        let mut t = if self.unsure.is_some() { self.short() } else { self.head() };
        if self.unsure.is_none() && self.runs.len() + self.patches.len() > 0 {
            t += "\n  what is left, by what it costs:";
            let mut all: Vec<(f64, String)> = self.runs.iter().map(|r| (r.share, r.says())).chain(self.patches.iter().map(|p| (p.share, p.says()))).collect();
            all.sort_by(|a, b| b.0.total_cmp(&a.0));
            let told = all.iter().take(10).take_while(|r| r.0 > 2e-4).count().max(1);
            all[..told].iter().for_each(|r| t += &format!("\n    {}", r.1));
            let rest: f64 = all[told..].iter().map(|r| r.0).sum();
            if rest > 1e-4 {
                t += &format!("\n    {:.2} %  {} smaller pieces", 100.0 * rest, all.len() - told);
            }
            for w in self.wholes.iter().take(5) {
                t += &format!("\n  {}", w.says());
            }
        }
        for d in &self.doubts {
            t += &format!("\n          (not a sure photo: {d})");
        }
        t
    }
}

/// A photo no larger than an outline needs: a thousand rows are finer than any outline of a photo.
pub(crate) struct Small {
    pub px: Vec<[u8; 4]>,
    pub size: [usize; 2],
    /// The photo's own size.
    pub whole: [usize; 2],
}
impl Small {
    pub fn open(path: &Path) -> Result<Small> {
        let img = mk_base::picture::open(path).with_context(|| format!("the photo {}", path.display()))?.into_rgba8();
        let whole @ [w, h] = [img.width() as usize, img.height() as usize];
        let px = img.into_raw();
        let k = 1024.0 / w.max(h) as f64;
        if k >= 1.0 {
            return Ok(Small { px: px.as_chunks().0.to_vec(), size: whole, whole });
        }
        let size = whole.map(|s| ((s as f64 * k).round() as usize).max(1));
        let wide: Vec<[f32; 4]> = px.as_chunks::<4>().0.par_iter().map(|p| p.map(f32::from)).collect();
        Ok(Small { px: shrunk(&wide, whole, size).into_par_iter().map(|p| p.map(|v| v.round() as u8)).collect(), size, whole })
    }
    /// Its brightness, 0 to 1.
    pub fn grey(&self) -> Vec<f32> {
        self.px.iter().map(|p| (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.0).collect()
    }
}

/// A picture made smaller: each pixel the mean of what it covers.
pub(crate) fn shrunk<const N: usize>(v: &[[f32; N]], [w, h]: [usize; 2], [nw, nh]: [usize; 2]) -> Vec<[f32; N]> {
    // for each new place the first old one it covers, and how much of each
    let shares = |n: usize, of: usize| -> Vec<(usize, Vec<f32>)> {
        let k = of as f64 / n as f64;
        (0..n)
            .map(|i| {
                let (a, b) = (i as f64 * k, (i + 1) as f64 * k);
                let (from, to) = (a as usize, (b.ceil() as usize).min(of));
                (from, (from..to).map(|j| ((b.min(j as f64 + 1.0) - a.max(j as f64)) / k) as f32).collect())
            })
            .collect()
    };
    let (across, down) = (shares(nw, w), shares(nh, h));
    let mut out = vec![[0f32; N]; nw * nh];
    out.par_chunks_mut(nw).zip(&down).for_each(|(o, (y, parts))| {
        let mut row = vec![[0f32; N]; w];
        for (k, p) in parts.iter().enumerate() {
            row.iter_mut().zip(&v[(y + k) * w..(y + k + 1) * w]).for_each(|(r, s)| (0..N).for_each(|c| r[c] += s[c] * p));
        }
        for (o, (x, parts)) in o.iter_mut().zip(&across) {
            row[*x..].iter().zip(parts).for_each(|(s, p)| (0..N).for_each(|c| o[c] += s[c] * p));
        }
    });
    out
}

impl Mask {
    /// A picture whose alpha, or whose black and white, says what is the thing; or a photo.
    pub fn read(path: impl AsRef<Path>) -> Result<Mask> {
        Mask::told(path, &Hints::default())
    }
    /// The same with what is said of the photo.
    pub fn told(path: impl AsRef<Path>, hints: &Hints) -> Result<Mask> {
        let path = path.as_ref();
        Mask::seen(path, &Small::open(path)?, hints)
    }
    pub(crate) fn seen(path: &Path, photo: &Small, hints: &Hints) -> Result<Mask> {
        Mask::from(Some(path), &photo.px, photo.size, photo.whole[0] as f64 / photo.size[0] as f64, hints).with_context(|| format!("the photo {}", path.display()))
    }

    pub fn of(px: &[[u8; 4]], size: [usize; 2]) -> Result<Mask> {
        Mask::from(None, px, size, 1.0, &Hints::default())
    }
    fn from(path: Option<&Path>, px: &[[u8; 4]], size: [usize; 2], scale: f64, hints: &Hints) -> Result<Mask> {
        let [w, h] = size;
        ensure!(w >= 16 && h >= 16, "{w} x {h} pixels are too few to see anything in");
        let n = px.len();
        let clear = px.iter().filter(|p| p[3] < 128).count();
        if clear > n / 100 && clear < n {
            return Mask { size, on: px.iter().map(|p| p[3] as f32 / 255.0).collect(), scale, ..Default::default() }.checked();
        }
        let edge: Vec<usize> = (0..n).filter(|i| i % w < 2 || i % w >= w - 2 || i / w < 2 || i / w >= h - 2).collect();
        let grey = |p: &[u8; 4]| p[0].abs_diff(p[1]) < 6 && p[1].abs_diff(p[2]) < 6;
        let of = |on: &dyn Fn(u8) -> bool| px.iter().filter(|p| grey(p) && on(p[0])).count();
        // a white thing before white has no black in it, or many whites
        if of(&|v| v < 12 || v > 243) > n * 97 / 100 && of(&|v| v < 12) > n / 200 && of(&|v| (244..251).contains(&v)) < n / 100 {
            // drawn in two colours: the picture's edge is what is not the thing
            let dark = edge.iter().filter(|&&i| px[i][0] < 128).count() * 2 > edge.len();
            let on = px.iter().map(|p| if dark { p[0] as f32 / 255.0 } else { 1.0 - p[0] as f32 / 255.0 }).collect();
            return Mask { size, on, scale, ..Default::default() }.checked();
        }
        let even = |v: u8| (120..137).contains(&v);
        if of(&|v| v < 12 || v > 243 || even(v)) > n * 97 / 100 && of(&|v| v < 12) > n / 200 && of(&|v| v > 243) > n / 200 && of(&even) > n / 200 {
            // the grey says nothing: what is not told is not the thing, and nothing is measured beside it
            let grey: Vec<bool> = px.iter().map(|p| (64..192).contains(&p[0])).collect();
            let on = px.iter().zip(&grey).map(|(p, g)| if *g { 0.0 } else { p[0] as f32 / 255.0 }).collect();
            let blind = widest(&numbers(&grey), size, 2).iter().map(|v| *v > 0.5).collect();
            return Mask { size, on, scale, blind, untold: grey, ..Default::default() }.checked();
        }
        cut(path, px, size, scale, hints)?.checked()
    }

    /// How many pixels wide its edge is on average; a clean one is one or two.
    fn softness(&self) -> f64 {
        let soft = self.on.iter().filter(|v| (0.15..0.85).contains(*v)).count();
        let o = Outline::of_mask(&self.on, self.size, &View::side("front").expect("a side"));
        soft as f64 / (o.marks().len().max(1) as f64 / 1.3)
    }

    /// Specks go, and pinholes in the thing.
    pub(super) fn tidy(&mut self) {
        let bits: Vec<bool> = self.on.iter().map(|v| *v > 0.5).collect();
        let (id, sizes) = areas(&bits, self.size);
        let most = id.iter().zip(&bits).filter(|x| *x.1).map(|x| sizes[*x.0 as usize]).max().unwrap_or(0);
        for ((v, k), b) in self.on.iter_mut().zip(&id).zip(&bits) {
            let s = sizes[*k as usize];
            if *b && s * 50 < most {
                *v = 0.0;
            } else if !*b && s * 500 < most {
                *v = 1.0;
            }
        }
    }

    fn checked(mut self) -> Result<Mask> {
        let [w, h] = self.size;
        let on = |x: usize, y: usize| self.on[y * w + x] > 0.5;
        let count = self.on.iter().filter(|v| **v > 0.5).count();
        ensure!(count > 0, "the mask is empty");
        ensure!(count < w * h * 98 / 100, "the mask covers the whole picture");
        let mut cut = Vec::new();
        for (name, n) in [
            ("left", (0..h).filter(|&y| on(0, y)).count()),
            ("right", (0..h).filter(|&y| on(w - 1, y)).count()),
            ("top", (0..w).filter(|&x| on(x, 0)).count()),
            ("bottom", (0..w).filter(|&x| on(x, h - 1)).count()),
        ] {
            if n > 2 {
                cut.push(name);
            }
        }
        if !cut.is_empty() {
            self.doubts.push(format!("the thing is cut off by the picture's {} edge", cut.join(" and ")));
        }
        let rows = (0..h).filter(|&y| (0..w).any(|x| on(x, y))).count();
        if rows < 100 {
            self.doubts.push(format!("the thing is only {rows} pixels high: nothing under {:.1} % of its height is measured", 100.0 / rows as f64));
        }
        let soft = self.softness();
        if soft > 5.0 {
            self.doubts.push(format!("its edge is {soft:.0} pixels wide: a shadow, or out of focus"));
        }
        Ok(self)
    }

    /// The same at another number of rows.
    pub(crate) fn rows(&self, h: usize) -> Mask {
        let [w0, h0] = self.size;
        if h == h0 {
            return self.clone();
        }
        let size @ [w, _] = [((w0 * h) as f64 / h0 as f64).round().max(1.0) as usize, h];
        let there = |v: &[bool]| if v.is_empty() { Vec::new() } else { (0..w * h).map(|i| v[(i / w * h0 / h) * w0 + i % w * w0 / w]).collect() };
        Mask { size, on: self.resized(size), blind: there(&self.blind), untold: there(&self.untold), faint: there(&self.faint), said: self.said.iter().map(|i| (i / w0 * h / h0) * w + i % w0 * w / w0).collect(), doubts: self.doubts.clone(), lost: self.lost.clone(), scale: self.scale * w0 as f64 / w as f64, open: Vec::new() }
    }
    pub(super) fn resized(&self, [w, h]: [usize; 2]) -> Vec<f32> {
        if w <= self.size[0] && h <= self.size[1] {
            return shrunk::<1>(self.on.as_chunks().0, self.size, [w, h]).into_iter().map(|[v]| v).collect();
        }
        let [w0, h0] = self.size.map(|s| s as u32);
        let img = image::ImageBuffer::<image::Luma<f32>, _>::from_raw(w0, h0, self.on.clone()).expect("a pixel a number");
        image::imageops::resize(&img, w as u32, h as u32, image::imageops::FilterType::Triangle).into_raw()
    }
}

fast! {
    /// The nearest of some points to one: its number and squared distance.
    fn nearest(x: &[f32], y: &[f32], p: [f32; 2]) -> (usize, f32) {
        let mut best = (0, f32::INFINITY);
        for (k, (cx, cy)) in x.chunks(256).zip(y.chunks(256)).enumerate() {
            let mut least = f32::INFINITY;
            for (cx, cy) in cx.chunks(8).zip(cy.chunks(8)) {
                let mut m = [f32::INFINITY; 8];
                for i in 0..cx.len().min(8) {
                    let (a, b) = (cx[i] - p[0], cy[i] - p[1]);
                    m[i] = a * a + b * b;
                }
                for v in m {
                    least = if v < least { v } else { least };
                }
            }
            if least < best.1 {
                let i = cx.iter().zip(cy).position(|(a, b)| (a - p[0]) * (a - p[0]) + (b - p[1]) * (b - p[1]) <= least * 1.000001);
                best = (k * 256 + i.unwrap_or(0), least);
            }
        }
        best
    }
}

/// For each mark of `a` the nearest of `b`: (its number, pixels).
fn between(a: &[Mark], b: &[Mark]) -> Vec<(usize, f32)> {
    let (x, y): (Vec<f32>, Vec<f32>) = b.iter().map(|m| (m.at[0], m.at[1])).unzip();
    a.par_iter().with_min_len(128).map(|m| nearest(&x, &y, m.at)).map(|(i, d)| (i, d.sqrt())).collect()
}

fn overlap(a: &Outline, b: &Outline) -> f64 {
    let (mut both, mut any) = (0u32, 0u32);
    for (x, y) in a.bits.iter().zip(&b.bits) {
        both += (x & y).count_ones();
        any += (x | y).count_ones();
    }
    both as f64 / any.max(1) as f64
}

/// The camera of a photo taken straight from a side: where and how large the thing is in it, so that the two outlines
/// cover each other most.
fn place_photo(look: &Look, mask: &Mask, side: &View) -> View {
    let (lo, hi) = look.frame();
    let v = side.framing(lo, hi);
    let small = mask.rows(160.min(mask.size[1]));
    let photo = Outline::of_mask(&small.on, small.size, &v);
    let own = look.outline(&v, small.size);
    let (Some(p), Some(o)) = (photo.frame(), own.frame()) else { return v };
    // first box on box, then a search
    let k = ((o[1][1] - o[0][1]) / (p[1][1] - p[0][1])) as f64;
    let mut best = View { height: v.height * k, ..v };
    let px = best.height / small.size[1] as f64;
    let mid = |b: [[f32; 2]; 2]| DVec2::new((b[0][0] + b[1][0]) as f64 / 2.0 - small.size[0] as f64 / 2.0, small.size[1] as f64 / 2.0 - (b[0][1] + b[1][1]) as f64 / 2.0);
    let d = mid(o) * v.height / small.size[1] as f64 - mid(p) * px;
    best.centre += v.right * d.x + v.up * d.y;
    let score = |v: &View| overlap(&look.outline(v, small.size), &photo);
    let mut most = score(&best);
    let mut step = 0.04;
    while step > 0.0006 {
        let s = step * best.height;
        let tries = [
            View { centre: best.centre + best.right * s, ..best },
            View { centre: best.centre - best.right * s, ..best },
            View { centre: best.centre + best.up * s, ..best },
            View { centre: best.centre - best.up * s, ..best },
            View { height: best.height * (1.0 + step), ..best },
            View { height: best.height / (1.0 + step), ..best },
        ];
        let (v, n) = tries.into_iter().map(|v| (v, score(&v))).max_by(|a, b| a.1.total_cmp(&b.1)).expect("six tries");
        if n > most {
            (best, most) = (v, n);
        } else {
            step /= 2.0;
        }
    }
    best
}

/// A thing's outline against a photo's. `camera`: how the photo was taken; one that frames nothing yet
/// ([`View::side`]) is placed and sized here so that the outlines lie on each other as well as they can.
pub fn against(look: &Look, name: &str, mask: &Mask, camera: &View) -> Result<Against> {
    ensure!(look.forms.iter().any(|f| !f.body.tri.is_empty()), "{name}: there is nothing to compare with it");
    let unsure = mask.unsure();
    let mask = mask.rows(512.min(mask.size[1]).max(128));
    let v = if camera.height == 1.0 && camera.centre == DVec3::ZERO && camera.distance.is_none() { place_photo(look, &mask, camera) } else { *camera };
    let photo = Outline::of_mask(&mask.on, mask.size, &v);
    let own = look.outline(&v, mask.size);
    let (p, o) = (photo.marks(), own.marks());
    ensure!(!o.is_empty(), "{name}: the thing is outside the picture");
    ensure!(!p.is_empty(), "{name}: the photo's mask has no outline");
    let (mut to_own, mut to_photo) = rayon::join(|| between(&p, &o), || between(&o, &p));
    let Left { runs, patches, wholes, overlap, unknown, dark, untold } = left(look, &own, &mask, &photo);
    // nothing is measured where the photo does not tell
    let [w, h] = mask.size;
    let silent = |m: &Mark| untold[(m.at[1].max(0.0) as usize).min(h - 1) * w + (m.at[0].max(0.0) as usize).min(w - 1)];
    to_photo.iter_mut().zip(&o).filter(|(x, m)| silent(m) || silent(&p[x.0])).for_each(|(x, _)| x.1 = 0.0);
    to_own.iter_mut().zip(&p).filter(|(x, m)| silent(m) || silent(&o[x.0])).for_each(|(x, _)| x.1 = 0.0);
    let heard = p.iter().filter(|m| !silent(m)).count().max(1);
    let px = own.pixel();
    let mean = to_own.iter().map(|x| x.1 as f64).sum::<f64>() / heard as f64 * px;
    // (pixels off, on the thing, on the photo)
    let mut far: Vec<(f32, usize, usize)> = to_own.iter().enumerate().map(|(i, x)| (x.1, x.0, i)).chain(to_photo.iter().enumerate().map(|(i, x)| (x.1, i, x.0))).collect();
    far.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let most = far[0].0 as f64 * px;
    let high = own.frame().map_or(1.0, |f| (f[1][0] - f[0][0]).max(f[1][1] - f[0][1]));
    let mut misses: Vec<Miss> = Vec::new();
    let mut taken: Vec<[f32; 2]> = Vec::new();
    for (d, i, j) in far {
        // under a pixel and a half, or small beside the worst, is no news
        if misses.len() == 3 || (d as f64) < (0.3 * most / px).max(1.5) {
            break;
        }
        let (a, b) = (o[i].at, p[j].at);
        if taken.iter().any(|t| (t[0] - a[0]).hypot(t[1] - a[1]) < 0.15 * high) {
            continue;
        }
        let Some((k, at)) = own.on_thing(&look.forms, &o[i]) else { continue };
        taken.push(a);
        let to = (v.right * (b[0] - a[0]) as f64 - v.up * (b[1] - a[1]) as f64) * px;
        let f = &look.forms[k];
        let out = !own.covers(b[0] as isize, b[1] as isize);
        let off = d as f64 * px;
        let part = format!("{} {}", f.name, whereabouts(at, f.lo, f.hi));
        let says = if d > 0.1 * high {
            // too far for one edge to be the other: something is there in one and not in the other
            if out {
                format!("the photo shows more: {} {} of {part} at {}", length(off), way(to), place(at))
            } else {
                format!("the photo shows nothing where {part} is, at {}, {} from its outline", place(at), length(off))
            }
        } else {
            let how = if to.z.abs() > 0.8 * to.length() {
                (if to.z > 0.0 { "too low" } else { "too high" }).to_owned()
            } else {
                format!("too far {}", way(-to))
            };
            format!("{part} {} {how} at {}", length(off), place(at))
        };
        misses.push(Miss { form: f.name.clone(), at: at.to_array(), to: to.to_array(), off, says });
    }
    let unsure = unsure.or_else(|| (dark > 0.1).then(|| unknown.first().cloned()).flatten().map(|u| format!("{u}. A point of it under `on` (it is there) or a `mask` says it")));
    let doubts = mask.doubts.iter().cloned().chain(unknown).collect();
    Ok(Against { photo: name.into(), overlap, mean, most, misses, runs, patches, wholes, doubts, unsure })
}
