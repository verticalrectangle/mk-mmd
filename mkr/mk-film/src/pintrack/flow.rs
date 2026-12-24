//! Points of one picture followed into another (Lucas and Kanade, over a pyramid of halved pictures): each point's window
//! is moved until it lies on the same picture in the other. The very places OpenCV's `calcOpticalFlowPyrLK` gives, its
//! sums taken in its order (grade A: which points are kept hangs on them; the ways are OpenCV's, Apache 2.0).

use rayon::prelude::*;

use super::image::Grey;

/// The window (px a side): also the border kept round each picture.
const WIN: usize = 25;
const HALF: f32 = 12.0;
/// How often the pictures are halved.
const LEVELS: usize = 4;
/// Steps a point takes at most on one picture of the pyramid, and the (squared) step that is small enough.
const STEPS: usize = 40;
const STILL: f64 = 0.005 * 0.005;
/// How little a window may change in the direction it changes least.
const FLAT: f32 = 1e-4;
/// Parts of a pixel are counted in 1 / 2^14.
const BITS: i32 = 14;
const SCALE: f32 = 1.0 / (1 << 20) as f32;

/// A picture of the pyramid, `WIN` px of border round it: the picture mirrored.
struct Level {
    w: usize,
    h: usize,
    stride: usize,
    data: Vec<u8>,
}

/// A picture and its halves, ready to be followed from or into.
pub struct Pyramid(Vec<Level>);

fn mirrored(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let i = i.rem_euclid(2 * (n - 1));
    (if i < n { i } else { 2 * (n - 1) - i }) as usize
}

impl Level {
    fn of(g: &Grey) -> Level {
        let (w, h, stride) = (g.w, g.h, g.w + 2 * WIN);
        let mut data = vec![0; stride * (h + 2 * WIN)];
        data.par_chunks_exact_mut(stride).enumerate().for_each(|(y, out)| {
            let row = &g.data[mirrored(y as isize - WIN as isize, h) * w..][..w];
            out[WIN..WIN + w].copy_from_slice(row);
            for i in 0..WIN {
                out[i] = row[mirrored(i as isize - WIN as isize, w)];
                out[WIN + w + i] = row[mirrored((w + i) as isize, w)];
            }
        });
        Level { w, h, stride, data }
    }
}

/// The slopes along x and y of the pixels a window lies between, its first pixel at `start`; the border has none.
#[inline(always)]
fn slopes(l: &Level, start: usize) -> [[[i16; 2]; WIN + 1]; WIN + 1] {
    let mut out = [[[0; 2]; WIN + 1]; WIN + 1];
    let (top, left) = (start / l.stride, start % l.stride);
    let (a, b) = (WIN.saturating_sub(left), (WIN + l.w - left).min(WIN + 1));
    for (y, out) in out.iter_mut().enumerate().filter(|(y, _)| (WIN..WIN + l.h).contains(&(top + y))) {
        let row = |dy: usize| &l.data[(top + y + dy - 1) * l.stride + left + a - 1..][..b - a + 2];
        if b - a == WIN + 1 {
            scharr(row(0), row(1), row(2), out);
        } else {
            scharr(row(0), row(1), row(2), &mut out[a..b]);
        }
    }
    out
}

/// The slopes of a row, from the rows about it, each one pixel wider either way.
#[inline(always)]
fn scharr(up: &[u8], at: &[u8], down: &[u8], out: &mut [[i16; 2]]) {
    let n = out.len();
    let (up, at, down) = (&up[..n + 2], &at[..n + 2], &down[..n + 2]);
    let v = |r: &[u8], x: usize| i16::from(r[x]);
    let smooth = |x: usize| (v(up, x) + v(down, x)) * 3 + v(at, x) * 10;
    let steep = |x: usize| v(down, x) - v(up, x);
    for (x, o) in out.iter_mut().enumerate() {
        *o = [smooth(x + 2) - smooth(x), (steep(x + 2) + steep(x)) * 3 + steep(x + 1) * 10];
    }
}

/// Half as large, each pixel weighed with the ones about it.
fn halved(g: &Grey) -> Grey {
    let (w, h) = (g.w.div_ceil(2), g.h.div_ceil(2));
    let across = |y: usize, out: &mut [u16]| {
        let row = &g.data[y * g.w..][..g.w];
        for (x, o) in out.iter_mut().enumerate() {
            let c = 2 * x;
            *o = if c >= 2 && c + 2 < g.w {
                let v: [u16; 5] = std::array::from_fn(|i| u16::from(row[c - 2 + i]));
                v[0] + v[4] + 4 * (v[1] + v[3]) + 6 * v[2]
            } else {
                let v = |i: isize| u16::from(row[mirrored(c as isize + i, g.w)]);
                v(-2) + v(2) + 4 * (v(-1) + v(1)) + 6 * v(0)
            };
        }
    };
    let mut rows = vec![0u16; w * g.h];
    rows.par_chunks_exact_mut(w).enumerate().for_each(|(y, out)| across(y, out));
    let mut data = vec![0; w * h];
    data.par_chunks_exact_mut(w).enumerate().for_each(|(y, out)| {
        let r: [&[u16]; 5] = std::array::from_fn(|i| &rows[mirrored((2 * y + i) as isize - 2, g.h) * w..][..w]);
        for (x, o) in out.iter_mut().enumerate() {
            let v = |i: usize| u32::from(r[i][x]);
            *o = ((v(0) + v(4) + 4 * (v(1) + v(3)) + 6 * v(2) + 128) >> 8) as u8;
        }
    });
    Grey { w, h, data }
}

impl Pyramid {
    pub fn of(g: &Grey) -> Pyramid {
        let mut levels = vec![Level::of(g)];
        let mut last = None;
        for _ in 0..LEVELS {
            let from = last.as_ref().unwrap_or(g);
            if from.w.div_ceil(2) <= WIN || from.h.div_ceil(2) <= WIN {
                break;
            }
            let half = halved(from);
            levels.push(Level::of(&half));
            last = Some(half);
        }
        Pyramid(levels)
    }
}

/// How much of each of four pixels a place between them takes, in 1 / 2^14.
#[inline(always)]
fn weights(a: f32, b: f32) -> [i32; 4] {
    const ONE: f32 = (1 << BITS) as f32;
    let round = |v: f32| v.round_ties_even() as i32;
    let w = [round((1.0 - a) * (1.0 - b) * ONE), round(a * (1.0 - b) * ONE), round((1.0 - a) * b * ONE)];
    [w[0], w[1], w[2], (1 << BITS) - w[0] - w[1] - w[2]]
}

/// Where a window's corner lies in a level's arrays; None: the window lies wholly outside.
#[inline(always)]
fn corner(l: &Level, p: [f32; 2]) -> Option<(usize, [i32; 4])> {
    let whole = p.map(|v| v.floor());
    let at = whole.map(|v| v as i64);
    let win = WIN as i64;
    if at[0] < -win || at[0] >= l.w as i64 || at[1] < -win || at[1] >= l.h as i64 {
        return None;
    }
    let start = (at[1] + win) as usize * l.stride + (at[0] + win) as usize;
    Some((start, weights(p[0] - whole[0], p[1] - whole[1])))
}

/// A sum in the order four-wide registers take it: the window's first 24 columns four at a time, its last one apart.
#[derive(Clone, Copy, Default)]
struct Sum([f32; 4], f32);

impl Sum {
    #[inline(always)]
    fn four(&mut self, v: [f32; 4]) {
        self.0.iter_mut().zip(v).for_each(|(s, v)| *s += v);
    }

    #[inline(always)]
    fn whole(self) -> f32 {
        let [a, b, c, d] = self.0;
        self.1 + ((a + c) + (b + d))
    }
}

/// A window cut from the first picture: its levels (in 1/32) and slopes, and what the slopes come to.
struct Window {
    data: [[i16; WIN]; WIN],
    slope: [[[i16; 2]; WIN]; WIN],
    a11: f32,
    a12: f32,
    a22: f32,
    /// 1 / the determinant
    d: f32,
}

#[inline(always)]
fn window(l: &Level, start: usize, w: &[i32; 4]) -> Option<Window> {
    let mut out = Window { data: [[0; WIN]; WIN], slope: [[[0; 2]; WIN]; WIN], a11: 0.0, a12: 0.0, a22: 0.0, d: 0.0 };
    let [mut a11, mut a12, mut a22] = [Sum::default(); 3];
    let of = slopes(l, start);
    for y in 0..WIN {
        let at = start + y * l.stride;
        patch(l, at, w, &mut out.data[y]);
        let (r0, r1) = (&of[y], &of[y + 1]);
        let slope = &mut out.slope[y];
        for x in 0..WIN {
            for k in 0..2 {
                let v = i32::from(r0[x][k]) * w[0] + i32::from(r0[x + 1][k]) * w[1] + i32::from(r1[x][k]) * w[2] + i32::from(r1[x + 1][k]) * w[3];
                slope[x][k] = ((v + (1 << (BITS - 1))) >> BITS) as i16;
            }
        }
        for four in slope.as_chunks::<4>().0 {
            let (x, y) = (four.map(|s| f32::from(s[0])), four.map(|s| f32::from(s[1])));
            a11.four(std::array::from_fn(|i| x[i] * x[i]));
            a12.four(std::array::from_fn(|i| x[i] * y[i]));
            a22.four(std::array::from_fn(|i| y[i] * y[i]));
        }
        let [x, y] = slope[WIN - 1].map(i32::from);
        a11.1 += (x * x) as f32;
        a12.1 += (x * y) as f32;
        a22.1 += (y * y) as f32;
    }
    let [a11, a12, a22] = [a11, a12, a22].map(|s| s.whole() * SCALE);
    let d = a11 * a22 - a12 * a12;
    let least = (a22 + a11 - ((a11 - a22) * (a11 - a22) + 4.0 * a12 * a12).sqrt()) / (2 * WIN * WIN) as f32;
    if least < FLAT || d < f32::EPSILON {
        return None;
    }
    (out.a11, out.a12, out.a22, out.d) = (a11, a12, a22, 1.0 / d);
    Some(out)
}

/// A row of a window between pixels, in 1/32 of a level.
#[inline(always)]
fn patch(l: &Level, at: usize, w: &[i32; 4], out: &mut [i16; WIN]) {
    let (r0, r1) = (&l.data[at..at + WIN + 1], &l.data[at + l.stride..at + l.stride + WIN + 1]);
    for x in 0..WIN {
        let v = i32::from(r0[x]) * w[0] + i32::from(r0[x + 1]) * w[1] + i32::from(r1[x]) * w[2] + i32::from(r1[x + 1]) * w[3];
        out[x] = ((v + (1 << (BITS - 6))) >> (BITS - 5)) as i16;
    }
}

/// The step that takes the window at `start` nearer the picture of `of`.
#[inline(always)]
fn step(of: &Window, l: &Level, start: usize, w: &[i32; 4]) -> [f32; 2] {
    // a register adds columns four apart together before they are floats: 0 4 and 1 5, then 2 6 and 3 7
    let (mut q0, mut q1) = ([0f32; 4], [0f32; 4]);
    let mut last = [0f32; 2];
    for y in 0..WIN {
        let mut row = [0i16; WIN];
        patch(l, start + y * l.stride, w, &mut row);
        for (r, o) in row.iter_mut().zip(&of.data[y]) {
            *r -= o;
        }
        let slope = &of.slope[y];
        for (r, s) in row.as_chunks::<8>().0.iter().zip(slope.as_chunks::<8>().0) {
            let part = |x: usize, k: usize| i32::from(r[x]) * i32::from(s[x][k]);
            let pairs = |from: usize| -> [f32; 4] {
                let p = |a: usize, k: usize| (part(a, k) + part(a + 4, k)) as f32;
                [p(from, 0), p(from, 1), p(from + 1, 0), p(from + 1, 1)]
            };
            let (a, b) = (pairs(0), pairs(2));
            (0..4).for_each(|i| q0[i] += a[i]);
            (0..4).for_each(|i| q1[i] += b[i]);
        }
        let s = slope[WIN - 1];
        (0..2).for_each(|k| last[k] += (i32::from(row[WIN - 1]) * i32::from(s[k])) as f32);
    }
    let q: [f32; 4] = std::array::from_fn(|i| q0[i] + q1[i]);
    let b1 = (last[0] + (q[0] + q[2])) * SCALE;
    let b2 = (last[1] + (q[1] + q[3])) * SCALE;
    [(of.a12 * b2 - of.a22 * b1) * of.d, (of.a12 * b1 - of.a11 * b2) * of.d]
}

#[inline(always)]
fn followed(from: &Pyramid, into: &Pyramid, p: [f32; 2], guess: [f32; 2]) -> Option<[f32; 2]> {
    let top = from.0.len().min(into.0.len()) - 1;
    let mut next = guess.map(|v| v * (1.0 / (1u32 << top) as f32));
    let mut found = true;
    for level in (0..=top).rev() {
        let (i, j) = (&from.0[level], &into.0[level]);
        if level < top {
            next = next.map(|v| v * 2.0);
        }
        let at = p.map(|v| v * (1.0 / (1u32 << level) as f32) - HALF);
        let Some(of) = corner(i, at).and_then(|(start, w)| window(i, start, &w)) else {
            found = level > 0;
            continue;
        };
        let mut here = next.map(|v| v - HALF);
        let mut last = [0f32; 2];
        for n in 0..STEPS {
            let Some((start, w)) = corner(j, here) else {
                found = level > 0;
                break;
            };
            let d = step(&of, j, start, &w);
            here = [here[0] + d[0], here[1] + d[1]];
            next = here.map(|v| v + HALF);
            if d.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() <= STILL {
                break;
            }
            // to and fro: between the two
            if n > 0 && (0..2).all(|k| f64::from((d[k] + last[k]).abs()) < 0.01) {
                (0..2).for_each(|k| next[k] -= d[k] * 0.5);
                break;
            }
            last = d;
        }
        if level == 0 {
            found &= corner(j, next.map(|v| v - HALF)).is_some();
        }
    }
    found.then_some(next)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn followed_wide(from: &Pyramid, into: &Pyramid, p: [f32; 2], guess: [f32; 2]) -> Option<[f32; 2]> {
    followed(from, into, p, guess)
}

/// A point of one picture, and where it is looked for in the other.
pub type Sought = ([f32; 2], [f32; 2]);

/// Where the points of `from` lie in `into`; None: a point that was lost, or there was none.
pub fn follow(from: &Pyramid, into: &Pyramid, points: &[Option<Sought>]) -> Vec<Option<[f32; 2]>> {
    #[cfg(target_arch = "x86_64")]
    let wide = is_x86_feature_detected!("avx2");
    let one = |of: &Option<Sought>| {
        let (p, guess) = (*of)?;
        #[cfg(target_arch = "x86_64")]
        if wide {
            // SAFETY: just asked of the processor
            return unsafe { followed_wide(from, into, p, guess) };
        }
        followed(from, into, p, guess)
    };
    points.par_iter().with_min_len(8).map(one).collect()
}
