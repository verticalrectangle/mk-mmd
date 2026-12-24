//! Where a screenshot lies on a sheet: by the corners both have (an oriented corner, 256 comparisons round it, the best
//! similarity most pairs agree on), else by laying the picture over the sheet at many sizes. Grade C: the Python asks OpenCV.

use crate::picture::{Filter, resize};
use anyhow::{Context, Result};
use glam::{DMat3, DVec2, DVec3, Vec3Swizzles};
use image::RgbImage;
use mk_base::np::py_round;
use mk_base::rng::Rng;
use rayon::prelude::*;

/// Turned, scaled and moved: (a, b) is the turn times the scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    pub a: DVec2,
    pub t: DVec2,
}

impl Similarity {
    pub fn at(&self, p: DVec2) -> DVec2 {
        self.a.rotate(p) + self.t
    }

    pub fn scale(&self) -> f64 {
        self.a.length()
    }

    /// The best one for pairs of points.
    fn of(pairs: &[(DVec2, DVec2)]) -> Option<Similarity> {
        let n = pairs.len() as f64;
        let (p, q) = pairs.iter().fold((DVec2::ZERO, DVec2::ZERO), |(p, q), s| (p + s.0, q + s.1));
        let (p, q) = (p / n, q / n);
        let (mut a, mut d) = (DVec2::ZERO, 0.0);
        for (from, to) in pairs {
            let (from, to) = (*from - p, *to - q);
            a += DVec2::new(from.dot(to), from.perp_dot(to));
            d += from.length_squared();
        }
        let a = a / d;
        (d > 1e-9).then(|| Similarity { a, t: q - a.rotate(p) })
    }
}

pub struct Placed {
    pub map: Similarity,
    pub method: &'static str,
    /// Pairs that agree, or how alike the pictures are (0..1).
    pub score: f64,
}

/// A grey picture.
#[derive(Clone)]
struct Grey {
    w: usize,
    h: usize,
    px: Vec<[u8; 1]>,
}

impl Grey {
    fn of(im: &RgbImage) -> Grey {
        let grey = |p: &image::Rgb<u8>| {
            let [r, g, b] = p.0.map(u32::from);
            [((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14) as u8]
        };
        Grey { w: im.width() as usize, h: im.height() as usize, px: im.pixels().map(grey).collect() }
    }

    fn at(&self, x: usize, y: usize) -> i32 {
        i32::from(self.px[y * self.w + x][0])
    }

    fn resized(&self, w: usize, h: usize) -> Grey {
        Grey { w, h, px: resize(&self.px, [self.w, self.h], [w, h], Filter::Bilinear) }
    }

    /// Averaged over 5 x 5.
    fn soft(&self) -> Grey {
        let mean = |i: usize| {
            let (x, y) = (i % self.w, i / self.w);
            let (xs, ys) = (x.saturating_sub(2)..(x + 3).min(self.w), y.saturating_sub(2)..(y + 3).min(self.h));
            let n = (xs.len() * ys.len()) as i32;
            [(ys.flat_map(|y| xs.clone().map(move |x| (x, y))).map(|(x, y)| self.at(x, y)).sum::<i32>() / n) as u8]
        };
        Grey { px: (0..self.w * self.h).into_par_iter().map(mean).collect(), ..*self }
    }
}

const CIRCLE: [(i32, i32); 16] = [
    (0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3),
];
/// Pixels round a corner that its direction and its comparisons use.
const REACH: usize = 18;

struct Feature {
    at: DVec2,
    bits: [u64; 4],
}

/// The pairs of places compared, within 13 pixels of the corner, the same for every picture.
fn pattern() -> Vec<[DVec2; 2]> {
    let mut rng = Rng::new(7);
    let mut spot = move || loop {
        let p = DVec2::new(rng.normal(0.0, 5.0), rng.normal(0.0, 5.0));
        if p.length() < 13.0 {
            return p;
        }
    };
    (0..256).map(|_| [spot(), spot()]).collect()
}

/// A corner: nine or more pixels in a row round it all brighter, or all darker; how much says which of two near ones stays.
fn corner(g: &Grey, x: usize, y: usize) -> i32 {
    let c = g.at(x, y);
    let ring = CIRCLE.map(|(dx, dy)| g.at((x as i32 + dx) as usize, (y as i32 + dy) as usize) - c);
    let run = |on: &dyn Fn(i32) -> bool| {
        let mut run = 0;
        (0..24).any(|i| {
            run = if on(ring[i % 16]) { run + 1 } else { 0 };
            run >= 9
        })
    };
    const LEAST: i32 = 12;
    if run(&|v| v > LEAST) || run(&|v| v < -LEAST) { ring.iter().map(|v| (v.abs() - LEAST).max(0)).sum() } else { 0 }
}

/// The strongest corners of the picture at eight sizes, with what is round each, turned to its own direction.
fn features(g: &Grey, most: usize) -> Vec<Feature> {
    let pattern = pattern();
    let mut out = Vec::new();
    for level in 0..8 {
        let k = 1.2f64.powi(level);
        let (w, h) = ((g.w as f64 / k) as usize, (g.h as f64 / k) as usize);
        if w < 3 * REACH || h < 3 * REACH {
            break;
        }
        let small = if level == 0 { g.clone() } else { g.resized(w, h) };
        let soft = small.soft();
        let score: Vec<i32> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let inside = x >= REACH && y >= REACH && x < w - REACH && y < h - REACH;
                if inside { corner(&small, x, y) } else { 0 }
            })
            .collect();
        let peak = |i: usize| {
            score[i] > 0 && [i - w - 1, i - w, i - w + 1, i - 1].iter().all(|&j| score[j] < score[i]) && [i + 1, i + w - 1, i + w, i + w + 1].iter().all(|&j| score[j] <= score[i])
        };
        let mut at: Vec<usize> = (0..w * h).filter(|&i| score[i] > 0 && peak(i)).collect();
        at.sort_by_key(|&i| (-score[i], i));
        at.truncate((most as f64 * 0.217 / k) as usize);
        let of = |&i: &usize| {
            let (x, y) = (i % w, i / w);
            let c = DVec2::new(x as f64, y as f64);
            let mut way = DVec2::ZERO;
            for dy in -15i32..=15 {
                for dx in -15i32..=15 {
                    if dx * dx + dy * dy <= 225 {
                        let v = soft.at((x as i32 + dx) as usize, (y as i32 + dy) as usize);
                        way += f64::from(v) * DVec2::new(dx.into(), dy.into());
                    }
                }
            }
            let turn = way.try_normalize().unwrap_or(DVec2::X);
            let see = |p: DVec2| {
                let p = (c + turn.rotate(p)).round();
                soft.at(p.x as usize, p.y as usize)
            };
            let mut bits = [0u64; 4];
            for (i, [a, b]) in pattern.iter().enumerate() {
                bits[i / 64] |= u64::from(see(*a) < see(*b)) << (i % 64);
            }
            let grow = DVec2::new(g.w as f64 / w as f64, g.h as f64 / h as f64);
            Feature { at: (c + 0.5) * grow - 0.5, bits }
        };
        out.par_extend(at.par_iter().map(of));
    }
    out
}

/// The similarity most of the pairs agree on to 3 pixels, then fitted to those that agree ever closer, and how many do.
fn agreed(pairs: &[(DVec2, DVec2)]) -> Option<(Similarity, usize)> {
    let near = |s: &Similarity, by: f64| pairs.iter().filter(|(p, q)| s.at(*p).distance(*q) < by).copied().collect::<Vec<_>>();
    let mut rng = Rng::new(11);
    let mut best: (usize, Option<Similarity>) = (0, None);
    for _ in 0..5000 {
        let mut one = || pairs[rng.index(pairs.len())];
        let two = [one(), one()];
        if let Some(s) = Similarity::of(&two).filter(|s| (0.05..20.0).contains(&s.scale())) {
            let n = pairs.iter().filter(|(p, q)| s.at(*p).distance(*q) < 3.0).count();
            if n > best.0 {
                best = (n, Some(s));
            }
        }
    }
    let mut s = Similarity::of(&near(&best.1?, 3.0))?;
    let n = near(&s, 3.0).len();
    for by in [2.0, 1.5, 1.0] {
        let close = near(&s, by);
        if close.len() < 12 {
            break;
        }
        s = Similarity::of(&close)?;
    }
    Some((s, n))
}

/// The placing sharpened by the pictures themselves: the scale and the shift (no turn: a screenshot has none) that make
/// their greys agree best where corners were matched.
fn sharpened(im: &Grey, sheet: &Grey, s: Similarity, at: &[DVec2]) -> Similarity {
    let within = |g: &Grey, p: DVec2| p.x >= 1.0 && p.y >= 1.0 && p.x < g.w as f64 - 2.0 && p.y < g.h as f64 - 2.0;
    let value = |g: &Grey, p: DVec2| {
        let (i, f) = (p.floor(), p - p.floor());
        let v = |dx: usize, dy: usize| f64::from(g.at(i.x as usize + dx, i.y as usize + dy));
        (v(0, 0) * (1.0 - f.x) + v(1, 0) * f.x) * (1.0 - f.y) + (v(0, 1) * (1.0 - f.x) + v(1, 1) * f.x) * f.y
    };
    let mut p = DVec3::new(s.scale(), s.t.x, s.t.y);
    for _ in 0..12 {
        let step = 1.0 / p.x;
        let (mut m, mut r) = (DMat3::ZERO, DVec3::ZERO);
        for a in at {
            // a pixel of the sheet a step, so the two pictures are looked at equally closely
            for (i, j) in (-5..=5).flat_map(|i| (-5..=5).map(move |j| (i, j))) {
                let from = *a + step * DVec2::new(i.into(), j.into());
                let to = p.x * from + p.yz();
                if !within(im, from) || !within(sheet, to) {
                    continue;
                }
                let g = 0.5 * DVec2::new(value(sheet, to + DVec2::X * 0.999) - value(sheet, to - DVec2::X * 0.999),
                    value(sheet, to + DVec2::Y * 0.999) - value(sheet, to - DVec2::Y * 0.999));
                let off = value(im, from) - value(sheet, to);
                if off.abs() < 60.0 {
                    let d = DVec3::new(g.dot(from), g.x, g.y);
                    m += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
                    r += d * off;
                }
            }
        }
        // numbers of the scale's column are hundreds of times the others'
        let k = DVec3::new(1.0 / m.x_axis.x.max(1e-9).sqrt(), 1.0 / m.y_axis.y.max(1e-9).sqrt(), 1.0 / m.z_axis.z.max(1e-9).sqrt());
        let k3 = DMat3::from_diagonal(k);
        let even = k3 * m * k3;
        if even.determinant().abs() < 1e-9 {
            return s;
        }
        let d = k * (even.inverse() * (k * r));
        p += d;
        if d.x.abs() * im.w as f64 + d.y.abs() + d.z.abs() < 1e-3 {
            break;
        }
    }
    // a step that ran away says the pictures do not agree there
    let to = Similarity { a: DVec2::new(p.x, 0.0), t: p.yz() };
    if at.iter().all(|a| to.at(*a).distance(s.at(*a)) < 4.0) { to } else { s }
}

fn by_features(im: &Grey, sheet: &Grey) -> Option<Placed> {
    let (from, to) = (features(im, 6000), features(sheet, 6000));
    let pair = |f: &Feature| {
        let mut two = [(u32::MAX, 0); 2];
        for (i, t) in to.iter().enumerate() {
            let d = f.bits.iter().zip(&t.bits).map(|(a, b)| (a ^ b).count_ones()).sum();
            if d < two[0].0 {
                two = [(d, i), two[0]];
            } else if d < two[1].0 {
                two[1] = (d, i);
            }
        }
        (two[1].0 != u32::MAX && f64::from(two[0].0) < 0.8 * f64::from(two[1].0)).then(|| (f.at, to[two[0].1].at))
    };
    let pairs: Vec<_> = from.par_iter().filter_map(pair).collect();
    if pairs.len() < 10 {
        return None;
    }
    let (map, n) = agreed(&pairs)?;
    let level = map.a.to_angle().to_degrees().abs() < 3.0;
    let on: Vec<DVec2> = pairs.iter().filter(|(p, q)| map.at(*p).distance(*q) < 2.0).map(|p| p.0).collect();
    (n >= 12 && level).then(|| Placed { map: sharpened(im, sheet, map, &on), method: "features", score: n as f64 })
}

/// How alike a picture is to the part of the sheet at (x, y), -1..1.
struct Template {
    t: Grey,
    /// Less its mean.
    v: Vec<f32>,
    norm: f64,
}

impl Template {
    fn new(t: Grey) -> Template {
        let n = t.px.len() as f64;
        let mean = t.px.iter().map(|p| f64::from(p[0])).sum::<f64>() / n;
        let v: Vec<f32> = t.px.iter().map(|p| (f64::from(p[0]) - mean) as f32).collect();
        let norm = v.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        Template { t, v, norm }
    }

    fn on(&self, s: &Grey, x: usize, y: usize) -> f64 {
        let (mut dot, mut sum, mut sq) = (0.0f64, 0u64, 0u64);
        for (j, row) in self.v.chunks_exact(self.t.w).enumerate() {
            let there = &s.px[(y + j) * s.w + x..][..self.t.w];
            dot += f64::from(row.iter().zip(there).map(|(a, b)| a * f32::from(b[0])).sum::<f32>());
            sum += there.iter().map(|p| u64::from(p[0])).sum::<u64>();
            sq += there.iter().map(|p| u64::from(p[0]) * u64::from(p[0])).sum::<u64>();
        }
        let spread = sq as f64 - (sum as f64).powi(2) / self.v.len() as f64;
        if spread * self.norm <= 0.0 { 0.0 } else { dot / (self.norm * spread.sqrt()) }
    }

    /// The best place on the sheet within the given corners.
    fn best(&self, s: &Grey, [x0, x1]: [usize; 2], [y0, y1]: [usize; 2]) -> (f64, usize, usize) {
        let (x1, y1) = (x1.min(s.w - self.t.w), y1.min(s.h - self.t.h));
        let row = |y: usize| (x0..=x1).map(|x| (self.on(s, x, y), x, y)).max_by(|a, b| a.0.total_cmp(&b.0));
        (y0..=y1).into_par_iter().filter_map(row).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((-1.0, 0, 0))
    }
}

fn by_laying(im: &Grey, sheet: &Grey) -> Option<Placed> {
    // every size on small pictures, then the best few on the whole ones
    let k = (sheet.w.max(sheet.h) as f64 / 256.0).max(1.0);
    let small = sheet.resized((sheet.w as f64 / k).round() as usize, (sheet.h as f64 / k).round() as usize);
    let at = |s: f64, on: &Grey, k: f64| {
        let (w, h) = ((im.w as f64 * s / k).round() as usize, (im.h as f64 * s / k).round() as usize);
        let fits = im.w as f64 * s >= 24.0 && im.h as f64 * s >= 24.0 && w >= 5 && h >= 5 && w <= on.w && h <= on.h;
        fits.then(|| Template::new(im.resized(w, h)))
    };
    let mut rough: Vec<(f64, f64, usize, usize)> = (0..90)
        .map(|i| 0.05 * 160f64.powf(f64::from(i) / 89.0))
        .filter_map(|s| at(s, &small, k).map(|t| (t.best(&small, [0, usize::MAX], [0, usize::MAX]), s)))
        .map(|((score, x, y), s)| (score, s, x, y))
        .collect();
    rough.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best = (-1.0, 0.0, 0, 0);
    for &(_, s0, x, y) in rough.iter().take(4) {
        for i in -12..=12 {
            let s = s0 * (1.0 + 0.005 * f64::from(i));
            let Some(t) = at(s, sheet, 1.0) else { continue };
            let near = |v: usize| [((v as f64 - 1.5) * k).max(0.0) as usize, ((v as f64 + 1.5) * k) as usize];
            let (xs, ys) = (near(x), near(y));
            if xs[0] + t.t.w > sheet.w || ys[0] + t.t.h > sheet.h {
                continue;
            }
            let (score, x, y) = t.best(sheet, xs, ys);
            if score > best.0 {
                best = (score, s, x, y);
            }
        }
    }
    let (score, s, x, y) = best;
    let map = Similarity { a: DVec2::new(s, 0.0), t: DVec2::new(x as f64, y as f64) };
    (score >= 0.6).then(|| Placed { map, method: "template", score: py_round(score, 3) })
}

/// Takes the pixels of `im` onto the sheet.
pub fn place(im: &RgbImage, sheet: &RgbImage) -> Result<Placed> {
    let (im, sheet) = (Grey::of(im), Grey::of(sheet));
    by_features(&im, &sheet)
        .or_else(|| by_laying(&im, &sheet))
        .context("could not place the marked image on the sheet (is it a screenshot of this sheet?)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_soft_picture_without_corners_is_laid_where_it_came_from() {
        let blob = |x: f64, y: f64, at: [f64; 2], r: f64| (-((x - at[0]).powi(2) + (y - at[1]).powi(2)) / (r * r)).exp();
        let sheet = RgbImage::from_fn(300, 240, |x, y| {
            let (x, y) = (x.into(), y.into());
            let v = 40.0 + 150.0 * blob(x, y, [110.0, 90.0], 30.0) + 90.0 * blob(x, y, [160.0, 130.0], 22.0) + 60.0 * blob(x, y, [230.0, 60.0], 40.0);
            image::Rgb([v as u8; 3])
        });
        let part = image::imageops::crop_imm(&sheet, 60, 50, 140, 110).to_image();
        let shot = image::imageops::resize(&part, 210, 165, image::imageops::FilterType::Triangle);
        let p = place(&shot, &sheet).unwrap();
        assert_eq!(p.method, "template");
        assert!((p.map.scale() - 2.0 / 3.0).abs() < 0.006 && p.map.t.distance(DVec2::new(60.0, 50.0)) < 1.5, "{:?} {}", p.map, p.score);
        let other = RgbImage::from_fn(90, 80, |x, y| image::Rgb([if (x / 3 + y / 5) % 2 == 0 { 250 } else { 5 }; 3]));
        assert!(place(&other, &sheet).is_err());
    }
}
