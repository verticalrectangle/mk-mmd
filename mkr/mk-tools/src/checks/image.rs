//! Metrics on rendered frames: `flicker` (noise in time) and `palette` (near black, distance to a palette).

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use mk_base::np::{median, percentile};
use mk_base::pyjson::Repr;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, number, round, text};
use super::need::Need;
use super::{Compute, Run};

const PALETTES: [(&str, [&str; 15]); 3] = [
    ("rose-pine-moon", [
        "#232136", "#2a273f", "#393552", "#6e6a86", "#908caa", "#e0def4", "#eb6f92", "#f6c177", "#ea9a97", "#3e8fb0",
        "#9ccfd8", "#c4a7e7", "#2a283e", "#44415a", "#56526e",
    ]),
    ("rose-pine", [
        "#191724", "#1f1d2e", "#26233a", "#6e6a86", "#908caa", "#e0def4", "#eb6f92", "#f6c177", "#ebbcba", "#31748f",
        "#9ccfd8", "#c4a7e7", "#21202e", "#403d52", "#524f67",
    ]),
    ("rose-pine-dawn", [
        "#faf4ed", "#fffaf3", "#f2e9e1", "#9893a5", "#797593", "#575279", "#b4637a", "#ea9d34", "#d7827e", "#286983",
        "#56949f", "#907aa9", "#f4ede8", "#dfdad9", "#cecacd",
    ]),
];

/// A picture as its width and its pixels in 0..1, no wider than `width`.
fn load(path: &Path, width: u32) -> Result<(usize, Vec<[f32; 3]>)> {
    let mut im = mk_base::picture::open(path)?.to_rgb8();
    if width > 0 && im.width() > width {
        let h = mk_base::np::rint(im.height() as f64 * width as f64 / im.width() as f64).max(1.0) as u32;
        im = bilinear(&im, width, h);
    }
    Ok((im.width() as usize, im.pixels().map(|p| p.0.map(|v| v as f32 / 255.0)).collect()))
}

/// Pillow's BILINEAR to the bit: a triangle as wide as the step, across and then down, each pass rounded to bytes.
fn bilinear(im: &image::RgbImage, w: u32, h: u32) -> image::RgbImage {
    const BITS: u32 = 22;
    let weights = |from: u32, to: u32| -> Vec<(usize, Vec<i32>)> {
        let step = from as f64 / to as f64;
        let wide = step.max(1.0);
        let row = |i: u32| {
            let centre = (i as f64 + 0.5) * step;
            let lo = ((centre - wide + 0.5) as i64).max(0) as usize;
            let hi = ((centre + wide + 0.5) as usize).min(from as usize);
            let k: Vec<f64> = (lo..hi).map(|x| (1.0 - ((x as f64 - centre + 0.5) / wide).abs()).max(0.0)).collect();
            let sum: f64 = k.iter().sum();
            (lo, k.iter().map(|k| (0.5 + k / sum * (1u32 << BITS) as f64) as i32).collect())
        };
        (0..to).map(row).collect()
    };
    // `of(i)`: the i-th pixel of the line that the weights run along
    let mix = |(lo, k): &(usize, Vec<i32>), of: &dyn Fn(usize) -> [u8; 3]| {
        let mut sum = [1i32 << (BITS - 1); 3];
        for (i, k) in k.iter().enumerate() {
            let p = of(lo + i);
            (0..3).for_each(|c| sum[c] += p[c] as i32 * k);
        }
        image::Rgb(sum.map(|s| (s >> BITS).clamp(0, 255) as u8))
    };
    let (across, down) = (weights(im.width(), w), weights(im.height(), h));
    let narrow = image::RgbImage::from_fn(w, im.height(), |x, y| mix(&across[x as usize], &|i| im.get_pixel(i as u32, y).0));
    image::RgbImage::from_fn(w, h, |x, y| mix(&down[y as usize], &|i| narrow.get_pixel(x, i as u32).0))
}

fn luma([r, g, b]: [f32; 3]) -> f32 {
    r * 0.2126 + g * 0.7152 + b * 0.0722
}

fn lab(rgb: [f64; 3]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]];
    const WHITE: [f64; 3] = [0.95047, 1.0, 1.08883];
    let l = rgb.map(|c| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) });
    let f: [f64; 3] = std::array::from_fn(|i| {
        let x = (M[i][0] * l[0] + M[i][1] * l[1] + M[i][2] * l[2]) / WHITE[i];
        if x > 0.008856 { x.cbrt() } else { 7.787 * x + 16.0 / 116.0 }
    });
    [116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])]
}

fn hex(h: &str) -> Result<[f64; 3]> {
    let h = h.trim_start_matches('#');
    let part = |i: usize| h.get(i..i + 2).and_then(|s| u8::from_str_radix(s, 16).ok()).map(|v| v as f64 / 255.0);
    match (part(0), part(2), part(4)) {
        (Some(r), Some(g), Some(b)) => Ok([r, g, b]),
        _ => Err(anyhow!("palette: {} is no hex colour", h.repr())),
    }
}

/// The frame a picture is of, by its name.
fn frame_of(path: &Path) -> Value {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    if stem.bytes().all(|b| b.is_ascii_digit()) { json!(stem.parse::<i64>().ok()) } else { Value::Null }
}

fn name(path: &Path) -> Value {
    json!(path.file_name().map(|n| n.to_string_lossy()))
}

fn files(args: &Table, ctx: &Context, metric: &str) -> Result<Vec<PathBuf>> {
    ctx.images(text(args, "images").ok_or_else(|| anyhow!("{metric}: give `images`, a glob of frames"))?)
}

pub fn flicker<'a>(args: &'a Table, ctx: &'a Context<'a>, _: &mut Need) -> Result<Compute<'a>> {
    Ok(Box::new(move |_: &mut Run| {
        let files = files(args, ctx, "flicker")?;
        if files.len() < 3 {
            bail!("flicker: needs at least 3 consecutive frames");
        }
        let width = number(args, "width", 320.0)? as u32;
        // Each picture's luma, the mean of each 8x8 block.
        let blocks: Vec<Vec<f32>> = files.par_iter().map(|f| {
            let (w, px) = load(f, width)?;
            let (bw, bh) = (w / 8, px.len() / w.max(1) / 8);
            let mut out = vec![0.0f32; bw * bh];
            for (y, row) in px.chunks_exact(w).take(bh * 8).enumerate() {
                for (x, p) in row.iter().take(bw * 8).enumerate() {
                    out[y / 8 * bw + x / 8] += luma(*p) / 64.0;
                }
            }
            Ok(out)
        }).collect::<Result<_>>()?;
        if blocks.iter().any(|b| b.len() != blocks[0].len()) || blocks[0].is_empty() {
            bail!("flicker: the pictures are not of one size, 8 pixels or more");
        }
        let per: Vec<f64> = blocks.par_windows(3).map(|w| {
            let d: Vec<f64> = (0..w[1].len()).map(|i| (w[1][i] - 0.5 * (w[0][i] + w[2][i])).abs() as f64).collect();
            percentile(&d, 99.0)
        }).collect();
        let k = argmax(per.iter().copied());
        let mut d = Table::new();
        d.insert("frames".into(), json!(files.len()));
        d.insert("worst".into(), name(&files[k + 1]));
        d.insert("at_frame".into(), frame_of(&files[k + 1]));
        d.insert("median_frame_p99".into(), round(median(&per), 4));
        Ok((per[k], d))
    }))
}

pub fn palette<'a>(args: &'a Table, ctx: &'a Context<'a>, _: &mut Need) -> Result<Compute<'a>> {
    Ok(Box::new(move |_: &mut Run| {
        let files = files(args, ctx, "palette")?;
        let colours: Vec<String> = match args.get("palette") {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
            v => {
                let n = v.and_then(Value::as_str).unwrap_or("rose-pine-moon");
                let p = PALETTES.iter().find(|p| p.0 == n);
                p.ok_or_else(|| anyhow!("palette: {} is none of {}", n.repr(), PALETTES.map(|p| p.0).join(", ")))?.1.map(str::to_owned).to_vec()
            }
        };
        let colours: Vec<[f64; 3]> = colours.iter().map(|h| hex(h).map(lab)).collect::<Result<_>>()?;
        let black = number(args, "black", 0.035)? as f32;
        let width = number(args, "width", 240.0)? as u32;
        // Each picture's share near black, and the median and 90th percentile of its pixels' distances.
        let rows: Vec<[f64; 3]> = files.par_iter().map(|f| {
            let (_, px) = load(f, width)?;
            let dark = px.iter().filter(|p| luma(**p) < black).count() as f64 / px.len() as f64;
            let far: Vec<f64> = px.iter().map(|p| {
                let c = lab(p.map(f64::from));
                colours.iter().map(|q| (0..3).map(|i| (c[i] - q[i]) * (c[i] - q[i])).sum::<f64>()).fold(f64::INFINITY, f64::min).sqrt()
            }).collect();
            Ok([dark, median(&far), percentile(&far, 90.0)])
        }).collect::<Result<_>>()?;
        let by = (text(args, "measure") == Some("distance")) as usize;
        let k = argmax(rows.iter().map(|r| r[by]));
        let col = |i: usize| rows.iter().map(|r| r[i]).collect::<Vec<f64>>();
        let most = |i: usize| rows.iter().map(|r| r[i]).fold(f64::NEG_INFINITY, f64::max);
        let mut d = Table::new();
        d.insert("images".into(), json!(rows.len()));
        d.insert("worst".into(), name(&files[k]));
        d.insert("at_frame".into(), frame_of(&files[k]));
        d.insert("near_black_max".into(), round(most(0), 4));
        d.insert("near_black_median".into(), round(median(&col(0)), 4));
        d.insert("distance_median".into(), round(median(&col(1)), 2));
        d.insert("distance_p90_max".into(), round(most(2), 2));
        Ok((rows[k][by], d))
    }))
}
