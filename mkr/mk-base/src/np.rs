//! The numpy functions whose exact result something later depends on: a sum that is compared, a grid whose last point must
//! be the end, a rounding that picks a frame (grade A: the same bits as numpy on 64-bit floats).
//!
//! Only what plain Rust would get different is here. Elementwise arithmetic, `min`, `max`, `cumsum` are the same bits
//! written as a loop. Orders of equal elements: numpy's default sort is not stable and its order of ties depends on the
//! processor, so [`argsort`] is stable and a port that met ties says so.

/// `numpy.sum` of a contiguous array (pairwise: blocks of 128 in eight lanes), also what `mean`, `var`, `std` add with.
pub fn sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(-0.0, |s, v| s + v) + 0.0;
    }
    if n <= 128 {
        let mut r: [f64; 8] = a[..8].try_into().unwrap();
        let whole = n - n % 8;
        for c in a[8..whole].chunks_exact(8) {
            for (r, v) in r.iter_mut().zip(c) {
                *r += v;
            }
        }
        let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[whole..].iter().fold(s, |s, v| s + v);
    }
    let half = n / 2 - (n / 2) % 8;
    sum(&a[..half]) + sum(&a[half..])
}

/// [`sum`] of 32-bit floats, added in 32 bits as numpy adds them.
pub fn sum_f32(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(-0.0, |s, v| s + v) + 0.0;
    }
    if n <= 128 {
        let mut r: [f32; 8] = a[..8].try_into().unwrap();
        let whole = n - n % 8;
        for c in a[8..whole].chunks_exact(8) {
            for (r, v) in r.iter_mut().zip(c) {
                *r += v;
            }
        }
        let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[whole..].iter().fold(s, |s, v| s + v);
    }
    let half = n / 2 - (n / 2) % 8;
    sum_f32(&a[..half]) + sum_f32(&a[half..])
}

/// `numpy.mean`. Panics on an empty array (numpy warns and gives nan).
pub fn mean(a: &[f64]) -> f64 {
    assert!(!a.is_empty(), "mean of empty slice");
    sum(a) / a.len() as f64
}

/// `numpy.var` (population variance).
pub fn var(a: &[f64]) -> f64 {
    let m = mean(a);
    let d: Vec<f64> = a.iter().map(|v| (v - m) * (v - m)).collect();
    sum(&d) / a.len() as f64
}

/// `numpy.std`.
pub fn std(a: &[f64]) -> f64 {
    var(a).sqrt()
}

/// The mean of each column of rows, as `numpy.mean(a, axis=0)` adds them (row after row, not pairwise).
pub fn mean_rows<const K: usize>(a: &[[f64; K]]) -> [f64; K] {
    assert!(!a.is_empty(), "mean of empty slice");
    let mut s = [0.0; K];
    for r in a {
        for (s, v) in s.iter_mut().zip(r) {
            *s += v;
        }
    }
    s.map(|v| v / a.len() as f64)
}

/// `numpy.linspace(start, stop, n)`.
pub fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n < 2 {
        return vec![start; n];
    }
    let div = (n - 1) as f64;
    let step = (stop - start) / div;
    let mut out: Vec<f64> = if step == 0.0 {
        (0..n).map(|i| i as f64 / div * (stop - start) + start).collect()
    } else {
        (0..n).map(|i| i as f64 * step + start).collect()
    };
    out[n - 1] = stop;
    out
}

/// `numpy.linspace(start, stop, n, endpoint=False)`.
pub fn linspace_open(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let div = n as f64;
    let step = (stop - start) / div;
    if step == 0.0 {
        return (0..n).map(|i| i as f64 / div * (stop - start) + start).collect();
    }
    (0..n).map(|i| i as f64 * step + start).collect()
}

/// `numpy.arange(start, stop, step)` of floats: `ceil((stop - start) / step)` values, each `start + i * delta` with the
/// delta rounded as numpy rounds it (the second value less the first).
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    let delta = (start + step) - start;
    (0..n).map(|i| if i == 1 { start + step } else { start + i as f64 * delta }).collect()
}

/// `numpy.searchsorted(a, v)`: the first place `v` keeps `a` sorted.
#[inline]
pub fn searchsorted(a: &[f64], v: f64) -> usize {
    a.partition_point(|&x| x < v)
}

/// `numpy.searchsorted(a, v, side="right")`.
#[inline]
pub fn searchsorted_right(a: &[f64], v: f64) -> usize {
    a.partition_point(|&x| x <= v)
}

/// `numpy.interp(x, xp, fp)` at one place: `fp`'s ends outside `xp`, nan for nan.
pub fn interp1(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    assert!(!xp.is_empty() && xp.len() == fp.len(), "fp and xp are not of the same length.");
    let last = xp.len() - 1;
    if x.is_nan() {
        return x;
    }
    if x > xp[last] {
        return fp[last];
    }
    let j = searchsorted_right(xp, x);
    if j == 0 {
        return fp[0];
    }
    let j = j - 1;
    if j == last || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if !r.is_nan() {
        return r;
    }
    let r = slope * (x - xp[j + 1]) + fp[j + 1];
    if r.is_nan() && fp[j] == fp[j + 1] { fp[j] } else { r }
}

/// `numpy.interp(xs, xp, fp)`.
pub fn interp(xs: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    xs.iter().map(|&x| interp1(x, xp, fp)).collect()
}

/// `numpy.rint`, and `numpy.round` with no decimals: halves to the even neighbour.
#[inline(always)]
pub fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// `numpy.round(x, decimals)`: scaled, rounded half to even, scaled back (not the decimal rounding of [`py_round`]).
pub fn round(x: f64, decimals: i32) -> f64 {
    let p = 10f64.powi(decimals.abs());
    if decimals >= 0 { rint(x * p) / p } else { rint(x / p) * p }
}

/// Python's `round(x, digits)`: the nearest decimal of the number's exact value, a true tie to even.
pub fn py_round(x: f64, digits: usize) -> f64 {
    // Rust formats from the exact binary value and rounds a tie to even, which is Python's rule.
    if x.is_finite() { format!("{x:.digits$}").parse().unwrap() } else { x }
}

/// Python's `a % b` on floats: the sign of `b`.
#[inline]
pub fn py_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m == 0.0 {
        0f64.copysign(b)
    } else if (b < 0.0) != (m < 0.0) {
        m + b
    } else {
        m
    }
}

/// Indices that sort `a`, equal elements in their order (nan last).
pub fn argsort(a: &[f64]) -> Vec<usize> {
    let mut at: Vec<usize> = (0..a.len()).collect();
    at.sort_by(|&i, &j| order(a[i], a[j]));
    at
}

/// numpy's order of floats: nan after everything.
#[inline]
pub fn order(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// `numpy.unique(a)`.
pub fn unique(a: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    v.sort_by(|a, b| order(*a, *b));
    v.dedup();
    v
}

/// `numpy.unique(a, return_index=True, return_inverse=True)` of anything ordered (rows of integers too): the values, the
/// first index of each, and for every element its value's place.
pub fn unique_of<T: Ord + Copy>(a: &[T]) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    let mut at: Vec<usize> = (0..a.len()).collect();
    at.sort_by_key(|&i| a[i]);
    let (mut values, mut first, mut inverse) = (Vec::new(), Vec::new(), vec![0; a.len()]);
    for i in at {
        if values.last() != Some(&a[i]) {
            values.push(a[i]);
            first.push(i);
        }
        inverse[i] = values.len() - 1;
    }
    (values, first, inverse)
}

/// `numpy.percentile(a, q)` (linear between neighbours).
pub fn percentile(a: &[f64], q: f64) -> f64 {
    assert!(!a.is_empty(), "percentile of an empty array");
    let mut v = a.to_vec();
    v.sort_by(|a, b| order(*a, *b));
    let at = q / 100.0 * (v.len() - 1) as f64;
    let i = (at.floor() as usize).min(v.len() - 1);
    let j = (i + 1).min(v.len() - 1);
    let t = at - i as f64;
    let d = v[j] - v[i];
    // numpy's lerp: from the nearer end, so t = 1 gives the end itself.
    if t >= 0.5 { v[j] - d * (1.0 - t) } else { v[i] + d * t }
}

/// `numpy.median`.
pub fn median(a: &[f64]) -> f64 {
    assert!(!a.is_empty(), "median of an empty array");
    let mut v = a.to_vec();
    v.sort_by(|a, b| order(*a, *b));
    let m = v.len() / 2;
    if v.len() % 2 == 1 { v[m] } else { (v[m - 1] + v[m]) / 2.0 }
}

/// `numpy.gradient(a, h)` (second order inside, first order at the ends).
pub fn gradient(a: &[f64], h: f64) -> Vec<f64> {
    let n = a.len();
    assert!(n >= 2, "Shape of array too small to calculate a numerical gradient, at least 2 elements are required.");
    (0..n)
        .map(|i| match i {
            0 => (a[1] - a[0]) / h,
            i if i == n - 1 => (a[n - 1] - a[n - 2]) / h,
            i => (a[i + 1] - a[i - 1]) / (2.0 * h),
        })
        .collect()
}

/// `numpy.gradient(a, x)` over uneven places.
pub fn gradient_at(a: &[f64], x: &[f64]) -> Vec<f64> {
    let n = a.len();
    assert!(n >= 2 && x.len() == n, "when 1d, distances must match the length of the corresponding dimension");
    let d: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    if d.iter().all(|v| *v == d[0]) {
        return gradient(a, d[0]);
    }
    (0..n)
        .map(|i| match i {
            0 => (a[1] - a[0]) / d[0],
            i if i == n - 1 => (a[n - 1] - a[n - 2]) / d[n - 2],
            i => {
                let (l, r) = (d[i - 1], d[i]);
                -r / (l * (l + r)) * a[i - 1] + (r - l) / (l * r) * a[i] + l / (r * (l + r)) * a[i + 1]
            }
        })
        .collect()
}

/// How much of a convolution is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Full,
    Same,
    Valid,
}

/// `numpy.convolve(a, v, mode)`. The sums' order is numpy's, its BLAS' lanes are not: the last bits may differ.
pub fn convolve(a: &[f64], v: &[f64], mode: Mode) -> Vec<f64> {
    assert!(!a.is_empty() && !v.is_empty(), "a cannot be empty");
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    let (n, m) = (a.len(), v.len());
    let full = |k: usize| {
        let lo = (k + 1).saturating_sub(m);
        (lo..=k.min(n - 1)).map(|i| a[i] * v[k - i]).sum::<f64>()
    };
    match mode {
        Mode::Full => (0..n + m - 1).map(full).collect(),
        Mode::Same => ((m - 1) / 2..(m - 1) / 2 + n).map(full).collect(),
        Mode::Valid => (m - 1..n).map(full).collect(),
    }
}

/// `numpy.unwrap(p)`: jumps over half a turn taken out.
pub fn unwrap(p: &[f64]) -> Vec<f64> {
    use std::f64::consts::{PI, TAU};
    let mut carry = 0.0;
    let mut out = p.to_vec();
    for i in 1..p.len() {
        let d = p[i] - p[i - 1];
        let mut m = py_mod(d + PI, TAU) - PI;
        if m == -PI && d > 0.0 {
            m = PI;
        }
        if d.abs() >= PI {
            carry += m - d;
        }
        out[i] = p[i] + carry;
    }
    out
}

/// `numpy.trapezoid(y, x)`.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let t: Vec<f64> = y.windows(2).zip(x.windows(2)).map(|(y, x)| (x[1] - x[0]) * (y[1] + y[0]) / 2.0).collect();
    sum(&t)
}
