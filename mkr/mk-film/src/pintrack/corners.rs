//! The corners of a picture that can be found again in another (Shi and Tomasi): where the picture changes both ways within
//! a small block. The very corners, in the very order, OpenCV's `goodFeaturesToTrack` gives (grade A; the ways are
//! OpenCV's, Apache 2.0).

use rayon::prelude::*;

use super::image::Grey;

/// The block a corner is judged by (px a side).
const BLOCK: usize = 7;

/// A row or column past the edge is the one as far inside it.
fn mirrored(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let (mut i, n) = (i, n as isize);
    while !(0..n).contains(&i) {
        i = if i < 0 { -i } else { 2 * (n - 1) - i };
    }
    i as usize
}

/// How much the picture changes in the direction it changes least, round each pixel.
pub fn strength(g: &Grey) -> Vec<f32> {
    let (w, h) = (g.w, g.h);
    let s = (1.0 / (4.0 * BLOCK as f64 * 255.0)) as f32;
    let row = |y: isize| &g.data[mirrored(y, h) * w..][..w];
    let reach = BLOCK / 2;
    // each row's products of the two slopes, summed over the block's width
    let sums: Vec<[f64; 3]> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let (up, at, down) = (row(y as isize - 1), row(y as isize), row(y as isize + 1));
            let across = |r: &[u8], x: usize| f32::from(r[mirrored(x as isize + 1, w)]) - f32::from(r[mirrored(x as isize - 1, w)]);
            let along = |r: &[u8], x: usize| {
                let v = |i: isize| f32::from(r[mirrored(x as isize + i, w)]);
                // OpenCV works along a row 32 pixels at a time, and rounds what is left over once more
                if x < w & !31 { fused(v(1), s, fused(v(0), 2.0 * s, v(-1) * s)) } else { v(-1) * s + v(0) * (2.0 * s) + v(1) * s }
            };
            let slopes: Vec<[f32; 3]> = (0..w)
                .map(|x| {
                    let dx = fused(across(up, x) + across(down, x), s, across(at, x) * (2.0 * s));
                    let dy = along(down, x) - along(up, x);
                    [dx * dx, dx * dy, dy * dy]
                })
                .collect();
            let at = |x: isize| slopes[mirrored(x, w)].map(f64::from);
            let mut sum = [0.0; 3];
            (0..BLOCK).for_each(|i| add(&mut sum, at(i as isize - reach as isize)));
            (0..w).map(move |x| {
                let here = sum;
                let (new, old) = (at((x + reach + 1) as isize), at(x as isize - reach as isize));
                (0..3).for_each(|k| sum[k] += new[k] - old[k]);
                here
            }).collect::<Vec<_>>()
        })
        .collect();
    let row = |y: isize| &sums[mirrored(y, h) * w..][..w];
    let mut total = vec![[0.0; 3]; w];
    for i in 0..BLOCK - 1 {
        total.iter_mut().zip(row(i as isize - reach as isize)).for_each(|(t, &r)| add(t, r));
    }
    let mut out = vec![0.0; w * h];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        let (new, old) = (row((y + reach) as isize), row(y as isize - reach as isize));
        for (((o, t), &n), l) in out.iter_mut().zip(&mut total).zip(new).zip(old) {
            add(t, n);
            let [a, b, c] = t.map(|v| v as f32);
            let (a, c) = (a * 0.5, c * 0.5);
            *o = (a + c) - (b * b + (a - c) * (a - c)).sqrt();
            (0..3).for_each(|k| t[k] -= l[k]);
        }
    }
    out
}

fn add(t: &mut [f64; 3], v: [f64; 3]) {
    (0..3).for_each(|k| t[k] += v[k]);
}

/// `a * b + c`, rounded once.
#[inline(always)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    // the product of two f32 is whole in f64, and so is a sum this near: levels of 0 to 255
    (f64::from(a) * f64::from(b) + f64::from(c)) as f32
}

/// The corners where `mask` is set, the strongest first: at most `most`, none weaker than `quality` times the strongest,
/// none within `apart` px of a stronger one.
pub fn corners(g: &Grey, mask: &Grey, most: usize, quality: f64, apart: f64) -> Vec<[f32; 2]> {
    let (w, h) = (g.w, g.h);
    let mut eig = strength(g);
    let best = eig.iter().zip(&mask.data).filter(|(_, m)| **m != 0).map(|(e, _)| *e).fold(f32::NEG_INFINITY, f32::max);
    if best == f32::NEG_INFINITY {
        return Vec::new();
    }
    let least = (f64::from(best) * quality) as f32;
    eig.iter_mut().filter(|e| **e <= least).for_each(|e| *e = 0.0);
    let mut peaks: Vec<(f32, usize)> = Vec::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w - 1 {
            let at = y * w + x;
            let v = eig[at];
            if v != 0.0 && mask.data[at] != 0 && [at - w, at, at + w].iter().all(|r| eig[r - 1..=r + 1].iter().all(|o| *o <= v)) {
                peaks.push((v, at));
            }
        }
    }
    peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    let cell = (apart.round_ties_even() as usize).max(1);
    let (gw, gh) = (w.div_ceil(cell), h.div_ceil(cell));
    // the corners taken in each cell of a grid, by the last of them and the one before each
    const NONE: u32 = u32::MAX;
    let (mut last, mut before) = (vec![NONE; gw * gh], Vec::with_capacity(most));
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(most);
    for (_, at) in peaks {
        if out.len() == most {
            break;
        }
        let (x, y) = (at % w, at / w);
        let (cx, cy) = (x / cell, y / cell);
        let near = |of: &[f32; 2]| {
            let (dx, dy) = (x as f32 - of[0], y as f32 - of[1]);
            f64::from(dx * dx + dy * dy) < apart * apart
        };
        let clear = (cy.saturating_sub(1)..=(cy + 1).min(gh - 1)).all(|v| {
            (cx.saturating_sub(1)..=(cx + 1).min(gw - 1)).all(|u| {
                let mut i = last[v * gw + u];
                while i != NONE {
                    if near(&out[i as usize]) {
                        return false;
                    }
                    i = before[i as usize];
                }
                true
            })
        });
        if clear {
            before.push(last[cy * gw + cx]);
            last[cy * gw + cx] = out.len() as u32;
            out.push([x as f32, y as f32]);
        }
    }
    out
}
