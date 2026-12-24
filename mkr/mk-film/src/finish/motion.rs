//! The cut's own motion from one frame to the next, measured in blocks, for a mosh: dense optical flow (Farneback's, with
//! the numbers cv2.calcOpticalFlowFarneback(prev, next, None, 0.5, 3, 15, 3, 5, 1.2, 0) works with; the GPU's twin is
//! mkr-post's fx/farneback.rs) on grey pictures a quarter of the frame's size, averaged over square blocks. Grade B: the
//! sums run in float32 where OpenCV's run partly in float64.

use mk_base::np::rint;
use mkr_post::fx::farneback::{gaussian, poly_tables};

/// The share of the frame's size the flow is worked out at.
const SCALE: f64 = 0.25;
const LEVELS: i32 = 3;
const WINDOW: usize = 15;
const ITERATIONS: usize = 3;
const REACH: usize = 5;
const SIGMA: f64 = 1.2;
/// A level's picture is never smaller than this on either side.
const LEAST: f64 = 32.0;
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// A plane of numbers, `N` a pixel, row by row.
#[derive(Clone)]
struct Plane<const N: usize> {
    w: usize,
    h: usize,
    px: Vec<[f32; N]>,
}

impl<const N: usize> Plane<N> {
    fn of(w: usize, h: usize, at: impl Fn(usize, usize) -> [f32; N]) -> Self {
        let at = &at;
        Plane { w, h, px: (0..h).flat_map(|y| (0..w).map(move |x| at(x, y))).collect() }
    }

    fn at(&self, x: usize, y: usize) -> &[f32; N] {
        &self.px[y * self.w + x]
    }

    /// Resized with linear interpolation between pixel centres, the edges held.
    fn resized(&self, w: usize, h: usize) -> Self {
        let steps = |n: usize, m: usize| -> Vec<(usize, usize, f32)> {
            let k = m as f64 / n as f64;
            (0..n)
                .map(|i| {
                    let x = ((i as f64 + 0.5) * k - 0.5).max(0.0);
                    let a = (x as usize).min(m - 1);
                    (a, (a + 1).min(m - 1), if a + 1 < m { (x - a as f64) as f32 } else { 0.0 })
                })
                .collect()
        };
        let (across, down) = (steps(w, self.w), steps(h, self.h));
        Plane::of(w, h, |x, y| {
            let ((a, b, f), (c, d, g)) = (across[x], down[y]);
            std::array::from_fn(|i| {
                let row = |y: usize| self.at(a, y)[i] * (1.0 - f) + self.at(b, y)[i] * f;
                row(c) * (1.0 - g) + row(d) * g
            })
        })
    }
}

/// A frame's grey picture at the flow's size: each pixel the mean of the frame's under it, its luma as 8 bits.
fn grey(rgb: &[u8], [w, h]: [usize; 2], [sw, sh]: [usize; 2]) -> Plane<1> {
    let small = super::clips::by_area(rgb, [w, h], [sw, sh]);
    let light = |p: &[f32]| (0..3).map(|c| p[c] / 255.0 * LUMA[c]).sum::<f32>();
    Plane { w: sw, h: sh, px: small.as_chunks::<3>().0.iter().map(|p| [(light(p).clamp(0.0, 1.0) * 255.0 + 0.5).floor()]).collect() }
}

/// Blurred by `taps` both ways, the picture mirrored about its edge pixels.
fn blurred(p: &Plane<1>, taps: &[f32]) -> Plane<1> {
    let r = (taps.len() / 2) as isize;
    let mirror = |i: isize, n: usize| -> usize {
        let last = n as isize - 1;
        let i = if i < 0 { -i } else { i };
        (if i > last { 2 * last - i } else { i }).clamp(0, last) as usize
    };
    let sum = |at: &dyn Fn(isize) -> f32| [taps.iter().enumerate().map(|(k, t)| t * at(k as isize - r)).sum()];
    let across = Plane::of(p.w, p.h, |x, y| sum(&|k| p.at(mirror(x as isize + k, p.w), y)[0]));
    Plane::of(p.w, p.h, |x, y| sum(&|k| across.at(x, mirror(y as isize + k, p.h))[0]))
}

/// The polynomial each neighbourhood is like: r0..r4 of FarnebackPolyExp.
fn expansion(p: &Plane<1>, tab: &[f32], ig: [f32; 4]) -> Plane<5> {
    let (g, xg, xxg) = (&tab[..=REACH], &tab[REACH + 1..], &tab[2 * (REACH + 1)..]);
    let down = Plane::of(p.w, p.h, |x, y| {
        let mut t = [p.at(x, y)[0] * g[0], 0.0, 0.0];
        for k in 1..=REACH {
            let (a, b) = (p.at(x, y.saturating_sub(k))[0], p.at(x, (y + k).min(p.h - 1))[0]);
            t[0] += g[k] * (a + b);
            t[1] += xg[k] * (b - a);
            t[2] += xxg[k] * (a + b);
        }
        t
    });
    Plane::of(p.w, p.h, |x, y| {
        let c = down.at(x, y);
        let mut b = [c[0] * g[0], 0.0, c[1] * g[0], 0.0, c[2] * g[0], 0.0];
        for k in 1..=REACH {
            let (l, r) = (down.at(x.saturating_sub(k), y), down.at((x + k).min(p.w - 1), y));
            b[0] += (r[0] + l[0]) * g[k];
            b[3] += (r[0] + l[0]) * xxg[k];
            b[1] += (r[0] - l[0]) * xg[k];
            b[2] += (r[1] + l[1]) * g[k];
            b[5] += (r[1] - l[1]) * xg[k];
            b[4] += (r[2] + l[2]) * g[k];
        }
        [b[2] * ig[0], b[1] * ig[0], b[0] * ig[1] + b[4] * ig[2], b[0] * ig[1] + b[3] * ig[2], b[5] * ig[3]]
    })
}

/// What the five pixels along an edge weigh.
fn edge(x: usize, n: usize) -> f32 {
    let one = |d: usize| if d < 2 { 0.14 } else if d < 5 { 0.4472 } else { 1.0 };
    one(x) * one(n - 1 - x)
}

/// FarnebackUpdateMatrices: what each pixel says of the flow, `r1` read where the flow so far leads.
fn matrices(r0: &Plane<5>, r1: &Plane<5>, flow: &Plane<2>) -> Plane<5> {
    let (w, h) = (r0.w, r0.h);
    Plane::of(w, h, |x, y| {
        let (a, [dx, dy]) = (r0.at(x, y), *flow.at(x, y));
        let (fx, fy) = (x as f32 + dx, y as f32 + dy);
        let (x1, y1) = (fx.floor(), fy.floor());
        let inside = x1 >= 0.0 && y1 >= 0.0 && x1 < w as f32 - 1.0 && y1 < h as f32 - 1.0;
        let (q, mut r4, mut r5, mut r6) = if inside {
            let (u, v, i, j) = (fx - x1, fy - y1, x1 as usize, y1 as usize);
            let k = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
            let four = [r1.at(i, j), r1.at(i + 1, j), r1.at(i, j + 1), r1.at(i + 1, j + 1)];
            let q: [f32; 5] = std::array::from_fn(|c| (0..4).map(|n| k[n] * four[n][c]).sum());
            (q, (a[2] + q[2]) * 0.5, (a[3] + q[3]) * 0.5, (a[4] + q[4]) * 0.25)
        } else {
            ([0.0; 5], a[2], a[3], a[4] * 0.5)
        };
        let mut r2 = (a[0] - q[0]) * 0.5 + r4 * dy + r6 * dx;
        let mut r3 = (a[1] - q[1]) * 0.5 + r6 * dy + r5 * dx;
        let s = edge(x, w) * edge(y, h);
        for r in [&mut r2, &mut r3, &mut r4, &mut r5, &mut r6] {
            *r *= s;
        }
        [r4 * r4 + r6 * r6, (r4 + r5) * r6, r5 * r5 + r6 * r6, r4 * r2 + r6 * r3, r6 * r2 + r5 * r3]
    })
}

/// FarnebackUpdateFlow_Blur: the flow that answers the matrices summed over the window, by running sums.
fn solved(m: &Plane<5>) -> Plane<2> {
    let (w, h, n) = (m.w, m.h, (WINDOW / 2) as isize);
    let held = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let add = |s: &mut [f64; 5], v: &[f64; 5], k: f64| s.iter_mut().zip(v).for_each(|(s, v)| *s += k * v);
    let wide = |x: usize, y: usize| m.at(x, y).map(f64::from);
    let k = 1.0 / (WINDOW * WINDOW) as f64;
    let mut out = Vec::with_capacity(w * h);
    // each column over the window's rows, moved down a row at a time
    let mut columns: Vec<[f64; 5]> = (0..w)
        .map(|x| {
            let mut s = [0.0; 5];
            (-n..=n).for_each(|d| add(&mut s, &wide(x, held(d, h)), 1.0));
            s
        })
        .collect();
    for y in 0..h {
        if y > 0 {
            for (x, s) in columns.iter_mut().enumerate() {
                add(s, &wide(x, held(y as isize + n, h)), 1.0);
                add(s, &wide(x, held(y as isize - 1 - n, h)), -1.0);
            }
        }
        let mut s = [0.0; 5];
        (-n..=n).for_each(|d| add(&mut s, &columns[held(d, w)], 1.0));
        for x in 0..w {
            if x > 0 {
                add(&mut s, &columns[held(x as isize + n, w)], 1.0);
                add(&mut s, &columns[held(x as isize - 1 - n, w)], -1.0);
            }
            let [g11, g12, g22, h1, h2] = s.map(|v| v * k);
            let d = 1.0 / (g11 * g22 - g12 * g12 + 1e-3);
            out.push([((g11 * h2 - g12 * h1) * d) as f32, ((g22 * h1 - g12 * h2) * d) as f32]);
        }
    }
    Plane { w, h, px: out }
}

fn farneback(prev: &Plane<1>, next: &Plane<1>) -> Plane<2> {
    let (w, h) = (prev.w as f64, prev.h as f64);
    let top = (1..=LEVELS).take_while(|k| w * 0.5f64.powi(*k) >= LEAST && h * 0.5f64.powi(*k) >= LEAST).last().unwrap_or(0);
    let (tab, ig) = poly_tables(REACH, SIGMA);
    let mut flow: Option<Plane<2>> = None;
    for k in (0..=top).rev() {
        let scale = 0.5f64.powi(k);
        let sigma = (1.0 / scale - 1.0) * 0.5;
        let taps = gaussian((rint(sigma * 5.0) as usize | 1).max(3), sigma);
        let (lw, lh) = (rint(w * scale) as usize, rint(h * scale) as usize);
        let [r0, r1] = [prev, next].map(|p| expansion(&blurred(p, &taps).resized(lw, lh), &tab, ig));
        let mut f = match flow {
            None => Plane { w: lw, h: lh, px: vec![[0.0; 2]; lw * lh] },
            Some(f) => {
                let mut up = f.resized(lw, lh);
                up.px.iter_mut().for_each(|p| *p = p.map(|v| v * 2.0));
                up
            }
        };
        for _ in 0..ITERATIONS {
            f = solved(&matrices(&r0, &r1, &f));
        }
        flow = Some(f);
    }
    flow.expect("the loop runs at least once")
}

/// How a motion was measured: a block's side and the flow's picture (px), and the blocks across and down.
pub struct Measure {
    pub block: u32,
    pub small: [u32; 2],
    pub grid: [u32; 2],
}

/// The motion between two frames of `size` (rgb, 8 bits), `block` px of the frame a block: each block's mean move (px at
/// the flow's size, x and y), row by row.
pub fn blocks(prev: &[u8], next: &[u8], size: [u32; 2], block: f64) -> (Vec<f32>, Measure) {
    let full = size.map(|v| v as usize);
    let small = size.map(|v| (rint(f64::from(v) * SCALE) as usize).max(8));
    let flow = farneback(&grey(prev, full, small), &grey(next, full, small));
    let b = (rint(block * SCALE) as usize).max(1);
    let [sw, sh] = small;
    let (gw, gh) = (sw.div_ceil(b), sh.div_ceil(b));
    let mut out = Vec::with_capacity(gw * gh * 2);
    for by in 0..gh {
        for bx in 0..gw {
            let mut s = [0.0f32; 2];
            for y in by * b..(by + 1) * b {
                for x in bx * b..(bx + 1) * b {
                    let v = flow.at(x.min(sw - 1), y.min(sh - 1));
                    s = [s[0] + v[0], s[1] + v[1]];
                }
            }
            out.extend(s.map(|v| v / (b * b) as f32));
        }
    }
    (out, Measure { block: b as u32, small: small.map(|v| v as u32), grid: [gw as u32, gh as u32] })
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_picture_moved_aside_is_measured_so() {
        // soft hills, moved 8 px to the right and 4 px down: 2 and 1 px at the flow's size
        let (w, h) = (320u32, 256u32);
        let picture = |dx: f64, dy: f64| -> Vec<u8> {
            let hill = |x: f64, y: f64| 127.0 + 60.0 * (x / 17.0).sin() * (y / 23.0).cos() + 50.0 * ((x + 2.0 * y) / 41.0).sin();
            (0..h).flat_map(|y| (0..w).flat_map(move |x| [hill(f64::from(x) - dx, f64::from(y) - dy) as u8; 3])).collect()
        };
        let (moves, m) = super::blocks(&picture(0.0, 0.0), &picture(8.0, 4.0), [w, h], 16.0);
        assert_eq!((m.block, m.small, m.grid), (4, [80, 64], [20, 16]));
        for y in 4..12 {
            for x in 4..16 {
                let v = &moves[2 * (y * 20 + x)..][..2];
                assert!((v[0] - 2.0).abs() < 0.2 && (v[1] - 1.0).abs() < 0.2, "block {x}, {y}: {v:?}");
            }
        }
    }
}
