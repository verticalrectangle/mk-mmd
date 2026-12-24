//! Stickers as tiles, drawn shapes and pictures: each painted once, its rim round it, and laid on a frame by a map.

use anyhow::{Context, Result, bail};
use mk_base::np;
use mk_base::stickers::{Colours, tile};
use mkr_post::fx::figure::area_tab;
use mkr_post::fx::mandala as post;
use serde_json::Value;

use super::eyes::{self, Drawn, Picture};
use super::parts::{Affine, Rgb, carried};
use super::run::around;
use super::{FrameFx, collage, f32s, skydraw};
use crate::cut::portal::Face;

/// A tile's files, its size and the pixel its middle lies on.
#[derive(Debug, Clone)]
pub struct Tile {
    pub rgba: String,
    pub ring: Option<String>,
    pub size: [u32; 2],
    pub anchor: [f64; 2],
    /// The face it wears.
    pub face: Option<Drawn>,
}

/// A picture file as a sprite: trimmed to what its alpha covers.
#[derive(Debug, Clone)]
pub struct Sprite {
    pub path: String,
    pub size: [usize; 2],
    pub rgba: Vec<u8>,
    /// Where its registry entry says a face sits (`extra.eyes`).
    pub eyes: Option<Value>,
}

impl Sprite {
    /// The picture at `path`; `eyes`: its registry entry's `extra.eyes`.
    pub fn read(path: &std::path::Path, eyes: Option<Value>) -> Result<Sprite> {
        let what = || format!("sprite {}", path.display());
        let pic = mk_base::picture::open(path).with_context(what)?.into_rgba8();
        let on = pic.enumerate_pixels().filter(|(.., p)| p[3] > 0);
        let Some([x0, y0, x1, y1]) = on.fold(None, |b: Option<[u32; 4]>, (x, y, _)| {
            let [a, b, c, d] = b.unwrap_or([x, y, x, y]);
            Some([a.min(x), b.min(y), c.max(x), d.max(y)])
        }) else {
            bail!("{}: nothing in it (its alpha is clear everywhere)", what());
        };
        let size = [x1 - x0 + 1, y1 - y0 + 1];
        let rgba = image::imageops::crop_imm(&pic, x0, y0, size[0], size[1]).to_image().into_raw();
        Ok(Sprite { path: path.to_string_lossy().into_owned(), size: size.map(|n| n as usize), rgba, eyes })
    }
}

/// The ink line round a drawn shape's parts, a share of its size; these shapes have none of it round them.
const PEN: f64 = 0.022;
const UNLINED: [&str; 5] = ["clover", "flower", "heart", "star", "butterfly"];

/// The shape `name` in its colours, its longer side `size` px, a rim `edge` px wide round it.
pub fn sticker(cx: &FrameFx, name: &str, [main, accent, ink]: [Rgb; 3], size: f64, edge: f64, pen: bool) -> Result<Tile> {
    let colours = Colours { main: f32s(main), accent: f32s(accent), ink: f32s(ink) };
    let line = if pen && UNLINED.contains(&name) { PEN } else { 0.0 };
    let tag = format!("tile-{name}-{main:?}-{accent:?}-{ink:?}-{size:.2}-{edge:.2}-{line}");
    cx.tile(&tag, || drawn(cx, &tag, name, &colours, size, edge, line))
}

fn drawn(cx: &FrameFx, tag: &str, name: &str, colours: &Colours, size: f64, edge: f64, line: f64) -> Result<Tile> {
    let t = tile(name, colours, size, line).ok_or_else(|| anyhow::anyhow!("no drawn shape is named {name}"))?;
    let pad = edge.ceil() as usize + 2;
    let (w, h) = (t.width + 2 * pad, t.height + 2 * pad);
    let mut alpha = vec![0.0; w * h];
    let mut rgba = vec![0.0; w * h * 4];
    for (i, (c, a)) in t.rgb.iter().zip(&t.alpha).enumerate() {
        let at = (i / t.width + pad) * w + i % t.width + pad;
        alpha[at] = *a;
        rgba[at * 4..at * 4 + 4].copy_from_slice(&[c[0], c[1], c[2], *a]);
    }
    let ring = if edge > 0.0 {
        let grown = grow(&alpha, w, edge).into_iter().flat_map(|v| [v, 0.0, 0.0, 0.0]).collect();
        Some(cx.put(format_args!("{tag}-ring"), grown)?)
    } else {
        None
    };
    Ok(Tile {
        rgba: cx.put(format_args!("{tag}"), rgba)?,
        ring,
        size: [w as u32, h as u32],
        anchor: t.anchor.map(|v| v + pad as f64),
        face: None,
    })
}

/// A sprite, its longer side `size` px, about its middle, with a rim `edge` px wide (0: none) and `face`'s whites and
/// smile on it; its pupils are laid with it (`laid`).
pub fn sprite(cx: &FrameFx, s: &Sprite, size: f64, edge: f64, face: Option<&Face>) -> Result<Tile> {
    tinted(cx, s, size, edge, face, None)
}

/// The same, its picture mixed toward a colour by a share of 0..1.
pub fn tinted(cx: &FrameFx, s: &Sprite, size: f64, edge: f64, face: Option<&Face>, tint: Option<(Rgb, f64)>) -> Result<Tile> {
    let tag = format!("sprite-{}-{size:.4}-{edge:.2}-{face:?}-{tint:?}", s.path);
    cx.tile(&tag, || laid_out(cx, &tag, s, size, edge, face, tint))
}

fn laid_out(cx: &FrameFx, tag: &str, s: &Sprite, size: f64, edge: f64, face: Option<&Face>, tint: Option<(Rgb, f64)>) -> Result<Tile> {
    let [w, h] = s.size;
    let k = size / w.max(h) as f64;
    let to = s.size.map(|n| (np::rint(n as f64 * k) as usize).max(1));
    let clear = |p: &[u8; 4]| {
        let a = f32::from(p[3]) / 255.0;
        [f32::from(p[0]) / 255.0 * a, f32::from(p[1]) / 255.0 * a, f32::from(p[2]) / 255.0 * a, a]
    };
    let own: Vec<[f32; 4]> = s.rgba.as_chunks::<4>().0.iter().map(clear).collect();
    let mut pic = Picture { size: to, px: if to == s.size { own } else { resized(&own, s.size, to, k < 1.0) } };
    if let Some((c, k)) = tint {
        let (c, k) = (f32s(c), k as f32);
        pic.px.iter_mut().for_each(|p| (0..3).for_each(|i| p[i] += (c[i] * p[3] - p[i]) * k));
    }
    let mut anchor = to.map(|n| (n as f64 - 1.0) / 2.0);
    let mut drawn = None;
    if let Some(face) = face {
        let alpha: Vec<f32> = s.rgba.as_chunks::<4>().0.iter().map(|p| f32::from(p[3]) / 255.0).collect();
        let found = eyes::anchors(s.eyes.as_ref(), &alpha, w, &format!("sprite {}", s.path))?;
        let (painted, at, on) = eyes::paint(pic, anchor, face, &found);
        (pic, anchor, drawn) = (painted, at, Some(on));
    }
    let pad = edge.ceil() as usize + 2;
    let pic = pic.padded([pad; 4]);
    let ring = if edge > 0.0 {
        let alpha: Vec<f32> = pic.px.iter().map(|p| p[3]).collect();
        let grown = grow(&alpha, pic.size[0], edge).into_iter().flat_map(|v| [v, 0.0, 0.0, 0.0]).collect();
        Some(cx.put(format_args!("{tag}-ring"), grown)?)
    } else {
        None
    };
    Ok(Tile {
        rgba: cx.put(format_args!("{tag}"), pic.px.into_flattened())?,
        ring,
        size: pic.size.map(|n| n as u32),
        anchor: anchor.map(|v| v + pad as f64),
        face: drawn.map(|d| d.moved([pad as f64; 2])),
    })
}

/// A picture resized: by the area each pixel covers where it shrinks, else between the four about it.
fn resized(px: &[[f32; 4]], [w, h]: [usize; 2], [nw, nh]: [usize; 2], shrinks: bool) -> Vec<[f32; 4]> {
    let table = |from: usize, to: usize| match shrinks {
        true => area_tab(from as u32, to as u32),
        false => (0..to).map(|i| between(i, to, from)).collect(),
    };
    let mix = |at: &dyn Fn(usize) -> [f32; 4], on: &[(u32, f32)]| {
        on.iter().fold([0.0f32; 4], |mut o, (i, k)| {
            o.iter_mut().zip(at(*i as usize)).for_each(|(o, v)| *o += v * k);
            o
        })
    };
    let (across, down) = (table(w, nw), table(h, nh));
    let wide: Vec<[f32; 4]> = (0..h * nw).map(|i| mix(&|x| px[i / nw * w + x], &across[i % nw])).collect();
    (0..nh * nw)
        .map(|i| {
            let p = mix(&|y| wide[y * nw + i % nw], &down[i / nw]);
            let a = p[3].clamp(0.0, 1.0);
            [p[0].clamp(0.0, 1.0).min(a), p[1].clamp(0.0, 1.0).min(a), p[2].clamp(0.0, 1.0).min(a), a]
        })
        .collect()
}

/// The two of `from` pixels that pixel `i` of `to` lies between, and how much of each.
pub fn between(i: usize, to: usize, from: usize) -> Vec<(u32, f32)> {
    let x = (i as f64 + 0.5) * (1.0 / (to as f64 / from as f64)) - 0.5;
    let at = x.floor();
    match at {
        a if a < 0.0 => vec![(0, 1.0)],
        a if a as usize >= from - 1 => vec![(from as u32 - 1, 1.0)],
        a => {
            let f = (x - a) as f32;
            vec![(a as u32, 1.0 - f), (a as u32 + 1, f)]
        }
    }
}

/// The map that lays it with its anchor at `at` px, turned `angle` degrees counter-clockwise on screen, `scale` times
/// its size, flipped left to right first with `mirror`.
pub fn placed(anchor: [f64; 2], at: [f64; 2], angle: f64, scale: f64, mirror: bool) -> Affine {
    let a = angle.to_radians();
    let (c, s, f) = (a.cos() * scale, a.sin() * scale, if mirror { -1.0 } else { 1.0 });
    let turn = [[c * f, s, 0.0], [-s * f, c, 0.0]];
    let to = carried(&turn, anchor);
    [[c * f, s, at[0] - to[0]], [-s * f, c, at[1] - to[1]]]
}

/// The box it covers laid by `m`, its drop shadow (`off` px, blurred by `blur`) with it, and the warp from its px to
/// the box's. None: out of the frame.
pub fn laid(cx: &FrameFx, size: [u32; 2], m: &Affine, shadow: Option<([f64; 2], f64)>) -> Option<([u32; 4], mkr_post::fx::figure::WarpSpec)> {
    laid_in(cx.size, size, m, shadow)
}

/// The same in a picture of `frame` px.
pub fn laid_in(frame: [u32; 2], size: [u32; 2], m: &Affine, shadow: Option<([f64; 2], f64)>) -> Option<([u32; 4], mkr_post::fx::figure::WarpSpec)> {
    let [w, h] = size.map(f64::from);
    let corners = [[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]].map(|p| carried(m, p));
    let mut round = corners.to_vec();
    let mut reach = 0.0;
    if let Some((off, blur)) = shadow {
        round.extend(corners.map(|p| [p[0] + off[0], p[1] + off[1]]));
        reach = 3.0 * blur;
    }
    let area = around(&round, frame, reach)?;
    let mut inside = *m;
    inside[0][2] -= f64::from(area[0]);
    inside[1][2] -= f64::from(area[1]);
    Some((area, collage::warp(&inside, size)))
}

impl Tile {
    pub fn file(&self) -> post::Tile {
        post::Tile::File { rgba: self.rgba.clone(), ring: self.ring.clone(), size: self.size, once: false }
    }
}

/// A coverage `w` px wide grown by `width` px all round, its corners rounded where it grows far.
pub fn grow(a: &[f32], w: usize, width: f64) -> Vec<f32> {
    let r = width.max(0.5);
    if !a.iter().any(|v| *v >= 0.5) {
        return a.to_vec();
    }
    let mut g: Vec<f32> = distance(a, w).into_iter().map(|d| ((r + 0.5) as f32 - d).clamp(0.0, 1.0)).collect();
    if r >= 3.0 {
        let sigma = 0.25 * r;
        let k = (sigma * 2.5066) as f32;
        g = skydraw::blurred(&g, w, sigma).into_iter().map(|v| ((v - 0.5) * k + 0.5).clamp(0.0, 1.0)).collect();
    }
    g.iter().zip(a).map(|(g, a)| g.max(*a)).collect()
}

/// How far each pixel is from the nearest one covered by half or more.
pub fn distance(a: &[f32], w: usize) -> Vec<f32> {
    let h = a.len() / w;
    let far = (w * w + h * h) as i64;
    // down each column, then across: the lower envelope of the parabolas
    let mut d = vec![far; a.len()];
    for x in 0..w {
        let mut last = None;
        for y in (0..h).chain((0..h).rev()) {
            if a[y * w + x] >= 0.5 {
                last = Some(y);
            }
            if let Some(l) = last {
                let e = (y as i64 - l as i64).pow(2);
                d[y * w + x] = d[y * w + x].min(e);
            }
        }
    }
    let mut out = Vec::with_capacity(a.len());
    let (mut at, mut from) = (vec![0usize; w], vec![0i64; w]);
    for row in d.chunks_exact(w) {
        let f = |q: usize, x: i64| (x - q as i64).pow(2) + row[q];
        // the first x at which parabola q lies under p (p < q)
        let meet = |p: usize, q: usize| {
            let (p2, q2) = ((p * p) as i64 + row[p], (q * q) as i64 + row[q]);
            (q2 - p2).div_euclid(2 * (q - p) as i64) + 1
        };
        let mut n = 0;
        for q in 0..w {
            while n > 0 && f(at[n - 1], from[n - 1]) >= f(q, from[n - 1]) {
                n -= 1;
            }
            let start = if n == 0 { 0 } else { meet(at[n - 1], q).max(0) };
            if start < w as i64 {
                (at[n], from[n]) = (q, start);
                n += 1;
            }
        }
        let mut k = 0;
        for x in 0..w as i64 {
            while k + 1 < n && from[k + 1] <= x {
                k += 1;
            }
            out.push((f(at[k], x) as f64).sqrt() as f32);
        }
    }
    out
}
