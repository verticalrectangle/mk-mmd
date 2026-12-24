//! The few numpy forms the shell functions are written in, with numpy's own rounding: grade A.

use glam::{DVec2, DVec3};
use std::ops::{Add, Div, Mul, Sub};

/// A point of the plane or of space: what the functions that work on both are generic over.
pub trait Point:
    Copy + Default + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<f64, Output = Self> + Div<f64, Output = Self>
{
    fn len(self) -> f64;
}

impl Point for DVec2 {
    fn len(self) -> f64 {
        self.length()
    }
}

impl Point for DVec3 {
    fn len(self) -> f64 {
        self.length()
    }
}

/// `n` evenly spaced values from `a` to `b`, both included (`np.linspace`).
pub fn linspace(a: f64, b: f64, n: usize) -> impl ExactSizeIterator<Item = f64> + Clone {
    let div = n.saturating_sub(1).max(1) as f64;
    let step = (b - a) / div;
    (0..n).map(move |i| if i > 0 && i + 1 == n { b } else { i as f64 * step + a })
}

/// Rounded to `scale` = 10^decimals steps, halves to even (`np.round`).
#[inline]
pub fn round_to(x: f64, scale: f64) -> f64 {
    (x * scale).round_ties_even() / scale
}

/// The values rounded to 1 / `scale`, sorted, each once (`np.unique(np.round(...))`).
pub fn unique_rounded(mut x: Vec<f64>, scale: f64) -> Vec<f64> {
    for v in &mut x {
        *v = round_to(*v, scale);
    }
    x.sort_unstable_by(f64::total_cmp);
    x.dedup();
    x
}

/// Linear interpolation of the rising table `(xp, fp)` at `x`, held at both ends (`np.interp`).
pub fn interp1(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let last = xp.len() - 1;
    let j = xp.partition_point(|&k| k <= x);
    if j == 0 {
        return fp[0];
    }
    let j = j - 1;
    if j >= last {
        return fp[last];
    }
    if xp[j] == x {
        return fp[j];
    }
    (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j]
}

/// The position of the smallest value, the first of equals (`np.argmin`).
pub fn argmin(x: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, v) in x.into_iter().enumerate() {
        if v < best.1 {
            best = (i, v);
        }
    }
    best.0
}

/// -1, 0 or 1 (`np.sign`, which gives 0 for 0 where `f64::signum` gives 1).
#[inline]
pub fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `v` as a unit vector; one shorter than `eps` is only divided by `eps`.
#[inline]
pub fn unit_or(v: DVec3, eps: f64) -> DVec3 {
    v / v.length().max(eps)
}

/// The places of the pairs in the order in which a Python `set` they are put in gives them back, each pair once: chains that start
/// from a set follow it.
pub fn set_order(pairs: &[[i64; 2]]) -> Vec<u32> {
    const NONE: u32 = u32::MAX;
    const P: [u64; 3] = [11_400_714_785_074_694_791, 14_029_467_366_897_019_727, 2_870_177_450_012_600_261];
    // Python's hash of a pair of whole numbers
    let hash = |k: &[i64; 2]| {
        let h = k.iter().fold(P[2], |h, &x| {
            let x = if x == -1 { -2 } else { x };
            h.wrapping_add((x as u64).wrapping_mul(P[1])).rotate_left(31).wrapping_mul(P[0])
        });
        let h = h.wrapping_add(2 ^ P[2] ^ 3_527_539);
        if h == u64::MAX { 1_546_275_796 } else { h }
    };
    // its table: ten places in a row are tried, then a jump; whether the pair is new
    let put = |table: &mut [u32], k: u32| {
        let mask = table.len() - 1;
        let mut left = hash(&pairs[k as usize]);
        let mut i = left as usize & mask;
        loop {
            for j in i..=if i + 9 <= mask { i + 9 } else { i } {
                if table[j] == NONE {
                    table[j] = k;
                    return true;
                }
                if pairs[table[j] as usize] == pairs[k as usize] {
                    return false;
                }
            }
            left >>= 5;
            i = i.wrapping_mul(5).wrapping_add(1).wrapping_add(left as usize) & mask;
        }
    };
    let (mut table, mut used) = (vec![NONE; 8], 0);
    for k in 0..pairs.len() as u32 {
        if put(&mut table, k) {
            used += 1;
            if used * 5 >= (table.len() - 1) * 3 {
                let size = (if used > 50_000 { used * 2 } else { used * 4 } + 1).next_power_of_two().max(8);
                let old = std::mem::replace(&mut table, vec![NONE; size]);
                old.into_iter().filter(|&k| k != NONE).for_each(|k| _ = put(&mut table, k));
            }
        }
    }
    table.retain(|&k| k != NONE);
    table
}
