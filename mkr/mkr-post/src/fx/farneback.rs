//! farneback: OpenCV's dense optical flow on the GPU, cv2.calcOpticalFlowFarneback(prev, next, None, 0.5, 3, 15, 3, 5,
//! 1.2, 0) as its CPU code works it out (modules/video/src/optflowgf.cpp; shaders/fx_farneback.wgsl): the pictures'
//! 8-bit luma at each level of a pyramid (blurred by OpenCV's Gaussian for the level and resized bilinear), their
//! polynomial expansion, the matrices and their box blur over the window, the flow solved from them three times a
//! level and carried up to the next. The same algorithm in float32 (the CPU sums some of it in float64), so the flow is
//! OpenCV's within a small fraction of a pixel, not bit for bit: a smear's motion (fx/sky.rs), whose blocks move by
//! whole pixels of its average.

use super::figure::{self, plane_bytes};
use super::Ctx;
use bytemuck::{Pod, Zeroable};

const SRC: &str = include_str!("../shaders/fx_farneback.wgsl");
const PYR_SCALE: f64 = 0.5;
const LEVELS: u32 = 3;
const WINSIZE: u32 = 15;
const ITERATIONS: u32 = 3;
const POLY_N: u32 = 5;
const POLY_SIGMA: f64 = 1.2;
/// A level's picture is never smaller than this (px) on either side.
const MIN_SIZE: f64 = 32.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    w: u32,
    h: u32,
    n: u32,
    zero: u32,
    a: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    k: [f32; 4],
}

fn run(cx: &mut Ctx, entry: &'static str, p: Params, bind: &[(u32, &wgpu::Buffer)]) {
    let k = cx.kernel("fx_farneback", SRC, entry);
    let u = cx.uniform(&p);
    let mut all: Vec<(u32, &wgpu::Buffer)> = vec![(0, &u)];
    all.extend_from_slice(bind);
    cx.pass(&k, &all, crate::gpu::tiles(p.w, p.h));
}

/// cv2.getGaussianKernel(n, sigma, CV_32F), as GaussianBlur takes it with a kernel size of its own: OpenCV's fixed
/// kernels for a sigma of 0 and n up to 7, else exp(-x² / 2 sigma²) normalised (sigma 0: from n), in float64.
pub fn gaussian(n: usize, sigma: f64) -> Vec<f32> {
    const FIXED: [&[f32]; 4] = [&[1.0], &[0.25, 0.5, 0.25], &[0.0625, 0.25, 0.375, 0.25, 0.0625],
                                &[0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]];
    if n % 2 == 1 && n <= 7 && sigma <= 0.0 {
        return FIXED[n / 2].to_vec();
    }
    let sigma = if sigma > 0.0 { sigma } else { ((n as f64 - 1.0) * 0.5 - 1.0) * 0.3 + 0.8 };
    let scale2x = -0.5 / (sigma * sigma);
    let c: Vec<f64> = (0..n).map(|i| {
        let x = i as f64 - (n as f64 - 1.0) * 0.5;
        (scale2x * x * x).exp()
    }).collect();
    let sum = 1.0 / c.iter().sum::<f64>();
    c.iter().map(|v| (v * sum) as f32).collect()
}

/// FarnebackPrepareGaussian(n, sigma): g, xg and xxg over 0..=n one after the other, and (ig11, ig03, ig33, ig55) of
/// the inverse of the expansion's Gram matrix.
pub fn poly_tables(n: usize, sigma: f64) -> (Vec<f32>, [f32; 4]) {
    let ni = n as i64;
    let raw: Vec<f32> = (-ni..=ni).map(|x| (-(x * x) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let s = 1.0 / raw.iter().map(|&v| v as f64).sum::<f64>();
    let g: Vec<f32> = raw.iter().map(|&v| (v as f64 * s) as f32).collect();
    let at = |x: i64| g[(x + ni) as usize];
    let mut gram = [[0.0f64; 6]; 6];
    for y in -ni..=ni {
        for x in -ni..=ni {
            let gg = at(y) * at(x);
            let (xf, yf) = (x as f32, y as f32);
            gram[0][0] += gg as f64;
            gram[1][1] += (gg * xf * xf) as f64;
            gram[3][3] += (gg * xf * xf * xf * xf) as f64;
            gram[5][5] += (gg * xf * xf * yf * yf) as f64;
        }
    }
    let g11 = gram[1][1];
    for (r, c) in [(2, 2), (0, 3), (0, 4), (3, 0), (4, 0)] {
        gram[r][c] = g11;
    }
    gram[4][4] = gram[3][3];
    gram[3][4] = gram[5][5];
    gram[4][3] = gram[5][5];
    let inv = invert6(gram);
    let mut tab: Vec<f32> = (0..=ni).map(at).collect();
    tab.extend((0..=ni).map(|x| x as f32 * at(x)));
    tab.extend((0..=ni).map(|x| (x * x) as f32 * at(x)));
    (tab, [inv[1][1] as f32, inv[0][3] as f32, inv[3][3] as f32, inv[5][5] as f32])
}

/// The inverse of a 6 x 6 matrix (Gauss-Jordan with partial pivoting, float64).
fn invert6(m: [[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut a = m;
    let mut inv = [[0.0f64; 6]; 6];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for c in 0..6 {
        let p = (c..6).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for k in 0..6 {
            a[c][k] /= d;
            inv[c][k] /= d;
        }
        for r in 0..6 {
            if r != c {
                let f = a[r][c];
                for k in 0..6 {
                    a[r][k] -= f * a[c][k];
                    inv[r][k] -= f * inv[c][k];
                }
            }
        }
    }
    inv
}

/// Plane `src` (w x h vec4, its .x) blurred by `taps` into `dst` through `tmp` (OpenCV's reflect-101 border:
/// fx_figure.wgsl's blur passes).
fn blur(cx: &mut Ctx, src: &wgpu::Buffer, dst: &wgpu::Buffer, tmp: &wgpu::Buffer, w: u32, h: u32, taps: &[f32]) {
    let t = cx.table("gauss", taps);
    let p = figure::Params { w, h, n: taps.len() as u32, ..Default::default() };
    figure::run(cx, "blur_h_wide", p, &[(1, src), (2, tmp), (3, &t)]);
    figure::run(cx, "blur_v", p, &[(1, tmp), (2, dst), (3, &t)]);
}

/// The flow from picture `prev` to picture `next` (w x h vec4 planes, read by their luma) into `out` (w x h, .xy: px
/// right and down).
pub fn flow(cx: &mut Ctx, prev: &wgpu::Buffer, next: &wgpu::Buffer, (w, h): (u32, u32), out: &wgpu::Buffer) {
    let bytes = plane_bytes(w, h);
    let size = Params { w, h, ..Default::default() };
    let grey = [cx.scratch_at("fb.grey", 0, bytes), cx.scratch_at("fb.grey", 1, bytes)];
    run(cx, "grey", size, &[(1, prev), (2, &grey[0])]);
    run(cx, "grey", size, &[(1, next), (2, &grey[1])]);
    let mut levels = 0;
    let mut s = 1.0;
    while levels < LEVELS {
        s *= PYR_SCALE;
        if w as f64 * s < MIN_SIZE || h as f64 * s < MIN_SIZE {
            break;
        }
        levels += 1;
    }
    let (tab, ig) = poly_tables(POLY_N as usize, POLY_SIGMA);
    let tab = cx.table("fb.poly", &tab);
    let blurred = cx.scratch("fb.blurred", bytes);
    let tmp = cx.scratch("fb.tmp", bytes);
    let mut before: Option<(wgpu::Buffer, u32, u32)> = None;
    for k in (0..=levels).rev() {
        let scale = PYR_SCALE.powi(k as i32);
        let sigma = (1.0 / scale - 1.0) * 0.5;
        let ksize = (((sigma * 5.0).round_ties_even() as i64 | 1).max(3)) as usize;
        let (lw, lh) = ((w as f64 * scale).round_ties_even() as u32, (h as f64 * scale).round_ties_even() as u32);
        let lb = plane_bytes(lw, lh);
        let level = Params { w: lw, h: lh, ..Default::default() };
        let flow = if k == 0 { out.clone() } else { cx.scratch_at("fb.flow", k as usize, lb) };
        match &before {
            None => figure::fill(cx, &flow, lw, lh, [0.0; 3]),
            Some((f, pw, ph)) => {
                let up = cx.scratch("fb.up", lb);
                figure::resize_linear(cx, f, (*pw, *ph), &up, (lw, lh));
                run(cx, "scale", Params { a: (1.0 / PYR_SCALE) as f32, ..level }, &[(1, &up), (2, &flow)]);
            }
        }
        let taps = gaussian(ksize, sigma);
        let r = [cx.scratch_at("fb.r", 0, 2 * lb), cx.scratch_at("fb.r", 1, 2 * lb)];
        let pic = cx.scratch("fb.level", lb);
        let sums = cx.scratch("fb.sums", lb);
        for (g, r) in grey.iter().zip(&r) {
            blur(cx, g, &blurred, &tmp, w, h, &taps);
            figure::resize_linear(cx, &blurred, (w, h), &pic, (lw, lh));
            run(cx, "poly_v", Params { n: POLY_N, ..level }, &[(1, &pic), (2, &sums), (3, &tab)]);
            run(cx, "poly_h", Params { n: POLY_N, k: ig, ..level }, &[(1, &sums), (2, r), (3, &tab)]);
        }
        let m = cx.scratch("fb.m", 2 * lb);
        let vsum = cx.scratch("fb.vsum", 2 * lb);
        run(cx, "matrices", level, &[(2, &m), (4, &r[0]), (5, &r[1]), (6, &flow)]);
        let half = Params { n: WINSIZE / 2, a: (1.0 / (WINSIZE * WINSIZE) as f64) as f32, ..level };
        for it in 0..ITERATIONS {
            run(cx, "box_v", half, &[(2, &vsum), (4, &m)]);
            run(cx, "solve", half, &[(2, &flow), (4, &vsum)]);
            if it + 1 < ITERATIONS {
                run(cx, "matrices", level, &[(2, &m), (4, &r[0]), (5, &r[1]), (6, &flow)]);
            }
        }
        before = Some((flow, lw, lh));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_kernels_are_opencvs() {
        assert_eq!(super::gaussian(3, 0.0), vec![0.25, 0.5, 0.25]);
        let g = super::gaussian(19, 3.5);
        assert_eq!(g.len(), 19);
        assert!((g.iter().map(|&v| v as f64).sum::<f64>() - 1.0).abs() < 1e-6);
        let (tab, ig) = super::poly_tables(5, 1.2);
        assert_eq!(tab.len(), 18);
        assert_eq!(tab[6], 0.0);                          // xg[0]
        assert!(ig.iter().all(|v| v.is_finite()) && ig[0] > 0.0);
    }
}
