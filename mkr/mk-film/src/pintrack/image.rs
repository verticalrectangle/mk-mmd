//! A frame as the tracker sees it: grey, smaller, with a border round it, and turned back onto another frame. Each gives
//! the very levels OpenCV gives (grade A: which corners are found hangs on them); the ways are OpenCV's (Apache 2.0).

use rayon::prelude::*;

/// A grey picture, row after row.
#[derive(Clone, Debug, PartialEq)]
pub struct Grey {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Grey {
    /// Of an RGB picture `w` wide.
    pub fn of(rgb: &[u8], w: usize) -> Grey {
        let mut data = vec![0; rgb.len() / 3];
        data.par_chunks_mut(w).zip(rgb.par_chunks(w * 3)).for_each(|(out, row)| {
            for (o, p) in out.iter_mut().zip(row.as_chunks::<3>().0) {
                let [r, g, b] = p.map(u32::from);
                *o = ((r * 9798 + g * 19235 + b * 3735 + (1 << 14)) >> 15) as u8;
            }
        });
        Grey { w, h: data.len() / w, data }
    }

    /// Made smaller by `k` (at most 1), each pixel the mean of the ones it covers.
    pub fn shrunk(self, k: f64) -> Grey {
        let to = |n: usize| ((n as f64 * k).round_ties_even() as usize).max(1);
        let (w, h) = (to(self.w), to(self.h));
        if (w, h) == (self.w, self.h) {
            return self;
        }
        let scale = |from: usize, to: usize| 1.0 / (to as f64 / from as f64);
        let (sx, sy) = (scale(self.w, w), scale(self.h, h));
        let whole = |s: f64| (s - s.round_ties_even()).abs() < f64::EPSILON;
        let mut out = Grey { w, h, data: vec![0; w * h] };
        if whole(sx) && whole(sy) {
            self.by_blocks([sx.round_ties_even() as usize, sy.round_ties_even() as usize], &mut out);
        } else {
            self.by_shares(&shares(self.w, w, sx), &shares(self.h, h, sy), &mut out);
        }
        out
    }

    fn by_blocks(&self, [bx, by]: [usize; 2], out: &mut Grey) {
        let share = 1.0 / (bx * by) as f32;
        out.data.par_chunks_mut(out.w).enumerate().for_each_init(
            || vec![0u32; out.w],
            |sum, (y, row)| {
                sum.fill(0);
                for line in self.data[y * by * self.w..(y + 1) * by * self.w].chunks_exact(self.w) {
                    if bx == 2 {
                        sum.iter_mut().zip(line.as_chunks::<2>().0).for_each(|(s, p)| *s += u32::from(p[0]) + u32::from(p[1]));
                    } else {
                        sum.iter_mut().zip(line.chunks_exact(bx)).for_each(|(s, p)| *s += p.iter().map(|&v| u32::from(v)).sum::<u32>());
                    }
                }
                if (bx, by) == (2, 2) {
                    row.iter_mut().zip(&*sum).for_each(|(o, s)| *o = ((s + 2) >> 2) as u8);
                } else {
                    row.iter_mut().zip(&*sum).for_each(|(o, s)| *o = (*s as f32 * share).round_ties_even() as u8);
                }
            },
        );
    }

    fn by_shares(&self, across: &[Vec<(usize, f32)>], down: &[Vec<(usize, f32)>], out: &mut Grey) {
        out.data.par_chunks_mut(out.w).zip(down).for_each_init(
            || vec![0f32; across.len()],
            |sum, (row, lines)| {
                sum.fill(0.0);
                for &(y, beta) in lines {
                    let line = &self.data[y * self.w..(y + 1) * self.w];
                    for (s, of) in sum.iter_mut().zip(across) {
                        *s += beta * of.iter().fold(0.0, |v, &(x, a)| v + f32::from(line[x]) * a);
                    }
                }
                row.iter_mut().zip(&*sum).for_each(|(o, s)| *o = s.round_ties_even().clamp(0.0, 255.0) as u8);
            },
        );
    }

    /// The picture that `m` (2 x 3, a pixel here -> its place in the picture) turns onto one of `w` x `h`: each pixel by
    /// the cubic through the sixteen round its place, the edges held.
    pub fn turned(&self, m: &[f64; 6], w: usize, h: usize) -> Grey {
        let mut data = vec![0; w * h];
        let m = m.map(|v| v as f32);
        data.par_chunks_mut(w).enumerate().for_each(|(y, row)| cubic_row(self, &m, y as f32, row));
        Grey { w, h, data }
    }
}

/// For each of `m` pixels, which of `n` it covers and by what share, `scale` = n / m.
fn shares(n: usize, m: usize, scale: f64) -> Vec<Vec<(usize, f32)>> {
    let one = |i: usize| {
        let from = i as f64 * scale;
        let to = from + scale;
        let cell = scale.min(n as f64 - from);
        let b = (to.floor() as usize).min(n - 1);
        let a = (from.ceil() as usize).min(b);
        let mut out = Vec::with_capacity(b - a + 2);
        if a as f64 - from > 1e-3 {
            out.push((a - 1, ((a as f64 - from) / cell) as f32));
        }
        out.extend((a..b).map(|x| (x, (1.0 / cell) as f32)));
        if to - b as f64 > 1e-3 {
            out.push((b, ((to - b as f64).min(1.0).min(cell) / cell) as f32));
        }
        out
    };
    (0..m).map(one).collect()
}

/// Pixels worked on at a time.
const N: usize = 16;
type F = [f32; N];

#[inline(always)]
fn each(f: impl Fn(usize) -> f32) -> F {
    std::array::from_fn(f)
}

/// The four weights of the cubic (a = -0.75) at `t` past the second pixel.
#[inline(always)]
fn weights(t: &F) -> [F; 4] {
    const A: f32 = -0.75;
    let w0 = each(|i| A * (t[i] * ((1.0 - t[i]) * (1.0 - t[i]))));
    let w3 = each(|i| A * ((t[i] * t[i]) * (1.0 - t[i])));
    let w1 = each(|i| (t[i] * t[i]).mul_add((A + 2.0).mul_add(t[i], -(A + 3.0)), 1.0));
    let w2 = each(|i| ((1.0 - w0[i]) - w1[i]) - w3[i]);
    [w0, w1, w2, w3]
}

fn cubic_row(src: &Grey, m: &[f32; 6], y: f32, row: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: just asked of the processor
        return unsafe { cubic_row_fused(src, m, y, row) };
    }
    cubic_row_plain(src, m, y, row);
}

/// # Safety
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cubic_row_fused(src: &Grey, m: &[f32; 6], y: f32, row: &mut [u8]) {
    cubic_row_plain(src, m, y, row);
}

#[inline(always)]
fn cubic_row_plain(src: &Grey, m: &[f32; 6], y: f32, row: &mut [u8]) {
    let (w, h) = (src.w as i32, src.h as i32);
    let (big_w, big_h) = (w.max(16) as f32, h.max(16) as f32);
    let (x0, y0) = (y * m[1] + m[2], y * m[4] + m[5]);
    for (block, out) in row.chunks_mut(N).enumerate() {
        let x = each(|i| (block * N + i) as f32);
        let px = each(|i| (x0 + m[0] * x[i]).max(-big_w).min(big_w * 2.0));
        let py = each(|i| (y0 + m[3] * x[i]).max(-big_h).min(big_h * 2.0));
        let (fx, fy) = (each(|i| px[i].floor()), each(|i| py[i].floor()));
        let (wx, wy) = (weights(&each(|i| px[i] - fx[i])), weights(&each(|i| py[i] - fy[i])));
        // the four pixels of each of the four rows, side by side in one number
        let mut taps = [[0u32; N]; 4];
        for i in 0..out.len() {
            let (left, top) = (fx[i] as i32 - 1, fy[i] as i32 - 1);
            if left >= 0 && top >= 0 && left + 3 < w && top + 3 < h {
                let at = top as usize * src.w + left as usize;
                let block = &src.data[at..at + 3 * src.w + 4];
                for (r, tap) in taps.iter_mut().enumerate() {
                    tap[i] = u32::from_le_bytes(block[r * src.w..][..4].try_into().unwrap());
                }
            } else {
                for (r, tap) in taps.iter_mut().enumerate() {
                    let at = (top + r as i32).clamp(0, h - 1) as usize * src.w;
                    tap[i] = u32::from_le_bytes(std::array::from_fn(|c| src.data[at + (left + c as i32).clamp(0, w - 1) as usize]));
                }
            }
        }
        let mut acc = [0f32; N];
        for (tap, wy) in taps.iter().zip(&wy) {
            let v: [F; 4] = std::array::from_fn(|c| each(|i| (tap[i] >> (8 * c) & 255) as i32 as f32));
            let s = each(|i| v[1][i].mul_add(wx[1][i], v[0][i] * wx[0][i]));
            let s = each(|i| v[2][i].mul_add(wx[2][i], s[i]));
            let s = each(|i| v[3][i].mul_add(wx[3][i], s[i]));
            acc = each(|i| s[i].mul_add(wy[i], acc[i]));
        }
        out.iter_mut().zip(acc).for_each(|(o, v)| *o = v.round_ties_even().clamp(0.0, 255.0) as u8);
    }
}

/// The way back of a 2 x 3 map.
pub fn inverse(m: &[f64; 6]) -> [f64; 6] {
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let (a, b, c, e) = (m[4] * d, m[1] * -d, m[3] * -d, m[0] * d);
    [a, b, -a * m[2] - b * m[5], c, e, -c * m[2] - e * m[5]]
}
