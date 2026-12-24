//! Pictures: files read, Pillow's resizing in its own arithmetic, and labels.

use anyhow::Result;
use image::{DynamicImage, RgbImage, RgbaImage};
use mk_base::text::draw::{Anchor, Plane, Type};
use std::f64::consts::PI;
use std::path::Path;

pub fn open(path: &Path) -> Result<DynamicImage> {
    mk_base::picture::open(path)
}

#[derive(Clone, Copy)]
pub enum Filter {
    Bilinear,
    Lanczos,
}

impl Filter {
    fn reach(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn at(self, x: f64) -> f64 {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * PI).sin() / (x * PI) };
        match self {
            Filter::Bilinear => (1.0 - x.abs()).max(0.0),
            Filter::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Filter::Lanczos => 0.0,
        }
    }
}

/// For every new pixel along one axis: the first old one it takes from, and their shares of 2^22.
fn shares(filter: Filter, from: usize, to: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let reach = filter.reach() * wide;
    let share = |i: usize| {
        let center = (i as f64 + 0.5) * scale;
        let first = (center - reach + 0.5).max(0.0) as usize;
        let last = ((center + reach + 0.5) as usize).min(from);
        let w: Vec<f64> = (first..last).map(|x| filter.at((x as f64 - center + 0.5) / wide)).collect();
        let sum: f64 = w.iter().sum();
        let whole = |w: &f64| {
            let w = if sum != 0.0 { w / sum } else { *w };
            (w * f64::from(1 << 22) + 0.5f64.copysign(w)) as i32
        };
        (first, w.iter().map(whole).collect())
    };
    (0..to).map(share).collect()
}

/// `C` bytes a pixel, resized as Pillow does: along the rows, then down the columns.
pub fn resize<const C: usize>(px: &[[u8; C]], [w, h]: [usize; 2], [nw, nh]: [usize; 2], filter: Filter) -> Vec<[u8; C]> {
    let mix = |share: &[i32], at: &dyn Fn(usize) -> [u8; C]| {
        let mut sum = [1i64 << 21; C];
        for (i, &s) in share.iter().enumerate() {
            let p = at(i);
            (0..C).for_each(|c| sum[c] += i64::from(p[c]) * i64::from(s));
        }
        sum.map(|s| (s >> 22).clamp(0, 255) as u8)
    };
    let mut rows = px.to_vec();
    if nw != w {
        let along = shares(filter, w, nw);
        let row = |r: &[[u8; C]]| along.iter().map(|(first, s)| mix(s, &|i| r[first + i])).collect::<Vec<_>>();
        rows = px.chunks_exact(w).flat_map(row).collect();
    }
    if nh == h {
        return rows;
    }
    let mut out = Vec::with_capacity(nw * nh);
    for (first, s) in shares(filter, h, nh) {
        out.extend((0..nw).map(|x| mix(&s, &|i| rows[(first + i) * nw + x])));
    }
    out
}

/// Resized with see-through pixels weighing what they show, as Pillow resizes RGBA.
pub fn resize_rgba(im: &RgbaImage, to: [usize; 2], filter: Filter) -> Vec<[u8; 4]> {
    let mut px: Vec<[u8; 4]> = im.pixels().map(|p| p.0).collect();
    for [r, g, b, a] in &mut px {
        for c in [r, g, b] {
            // Pillow's MULDIV255
            let t = u32::from(*c) * u32::from(*a) + 128;
            *c = (((t >> 8) + t) >> 8) as u8;
        }
    }
    let mut out = resize(&px, [im.width() as usize, im.height() as usize], to, filter);
    for [r, g, b, a] in &mut out {
        if !matches!(*a, 0 | 255) {
            for c in [r, g, b] {
                *c = (255 * u32::from(*c) / u32::from(*a)).min(255) as u8;
            }
        }
    }
    out
}

/// A picture of any size as RGB of another.
pub fn resize_rgb(im: &RgbImage, to: [u32; 2], filter: Filter) -> RgbImage {
    let px: Vec<[u8; 3]> = im.pixels().map(|p| p.0).collect();
    let [w, h] = to;
    let px = resize(&px, [im.width() as usize, im.height() as usize], [w as usize, h as usize], filter);
    RgbImage::from_fn(w, h, |x, y| image::Rgb(px[(y * w + x) as usize]))
}

/// Writes a line of text into the picture, its top left at (x, y).
pub fn label(im: &mut RgbImage, font: &Type, [x, y]: [u32; 2], text: &str, ink: [u8; 3]) {
    let [_, _, right, bottom] = font.bbox(text, Anchor::LeftTop);
    let (w, h) = ((right as u32 + 2).min(im.width().saturating_sub(x)), (bottom as u32 + 2).min(im.height().saturating_sub(y)));
    let mut plane = Plane::new(w as usize, h as usize);
    font.draw(&mut plane, [0.0, 0.0], text, Anchor::LeftTop);
    for (i, &a) in plane.data.iter().enumerate().filter(|(_, a)| **a > 0.0) {
        let p = im.get_pixel_mut(x + i as u32 % w, y + i as u32 / w);
        for (p, ink) in p.0.iter_mut().zip(ink) {
            *p = (f32::from(*p) + a * (f32::from(ink) - f32::from(*p))).round() as u8;
        }
    }
}
