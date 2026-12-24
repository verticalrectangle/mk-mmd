//! The processor's inner loops: the product of matrices, and functions over runs of values. Written once in plain Rust and
//! compiled twice: for any processor, and for one with AVX2, FMA and F16C, chosen when mk runs.

use std::ops::Range;
use std::sync::OnceLock;

use rayon::prelude::*;

use super::Fun;
use super::weights::Real;

/// Whether this processor has the wide instructions.
pub fn wide() -> bool {
    static WIDE: OnceLock<bool> = OnceLock::new();
    *WIDE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Columns of a panel.
const COLS: usize = 16;
/// Rows a kernel works on at once.
const ROWS: usize = 6;
/// Depth of a block: a panel of it stays in the first cache.
const DEPTH: usize = 384;

/// A matrix [k, m] cut into panels of 16 columns, each stored row after row (the last one filled up with zeros).
pub struct Panels<T> {
    pub k: usize,
    pub m: usize,
    data: Vec<T>,
}

impl<T: Real> Panels<T> {
    /// `b[row * stride + column]`.
    pub fn new(b: &[T], stride: usize, k: usize, m: usize, parallel: bool) -> Self {
        let mut data = vec![T::default(); m.div_ceil(COLS) * k * COLS];
        let fill = |(p, panel): (usize, &mut [T])| {
            let from = p * COLS;
            let n = COLS.min(m - from);
            for (r, row) in panel.chunks_exact_mut(COLS).enumerate() {
                row[..n].copy_from_slice(&b[r * stride + from..][..n]);
            }
        };
        if k > 0 && parallel {
            data.par_chunks_mut(k * COLS).enumerate().for_each(fill);
        } else if k > 0 {
            data.chunks_mut(k * COLS).enumerate().for_each(fill);
        }
        Panels { k, m, data }
    }
}

/// A place in memory several threads write to, each its own values.
#[derive(Clone, Copy)]
pub struct Shared(pub *mut f32);
// SAFETY: every user hands each thread values no other thread touches (said at each use).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// The pointer, taken through the wrapper so a closure captures the wrapper.
    #[inline(always)]
    pub fn at(self, i: usize) -> *mut f32 {
        // SAFETY: the callers' offsets stay inside the buffer the pointer was taken from.
        unsafe { self.0.add(i) }
    }
}

/// `R` rows of `a` (`stride` apart) times `k` rows of a panel, into (or, with `more`, onto) `R` x 16 values of `out`.
///
/// # Safety
/// `a` must hold `(R - 1) * stride + k` values, `b` `k * 16`, `out` `(R - 1) * pitch + 16`; with AVX2, FMA and F16C on.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn tile_wide<T: Real, const R: usize>(k: usize, a: *const f32, stride: usize, b: *const T, out: *mut f32, pitch: usize, more: bool) {
    use std::arch::x86_64::*;
    // SAFETY: every access is inside the lengths the caller promises.
    unsafe {
        let mut c = [[_mm256_setzero_ps(); 2]; R];
        if more {
            for (r, c) in c.iter_mut().enumerate() {
                *c = [_mm256_loadu_ps(out.add(r * pitch)), _mm256_loadu_ps(out.add(r * pitch + 8))];
            }
        }
        for i in 0..k {
            let (b0, b1) = if size_of::<T>() == 2 {
                let p = b.add(i * COLS) as *const __m128i;
                (_mm256_cvtph_ps(_mm_loadu_si128(p)), _mm256_cvtph_ps(_mm_loadu_si128(p.add(1))))
            } else {
                let p = b.add(i * COLS) as *const f32;
                (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)))
            };
            for (r, c) in c.iter_mut().enumerate() {
                let v = _mm256_set1_ps(*a.add(r * stride + i));
                c[0] = _mm256_fmadd_ps(v, b0, c[0]);
                c[1] = _mm256_fmadd_ps(v, b1, c[1]);
            }
        }
        for (r, c) in c.iter().enumerate() {
            _mm256_storeu_ps(out.add(r * pitch), c[0]);
            _mm256_storeu_ps(out.add(r * pitch + 8), c[1]);
        }
    }
}

/// The same in plain Rust.
///
/// # Safety
/// As [`tile_wide`], without the instructions.
unsafe fn tile_plain<T: Real, const R: usize>(k: usize, a: *const f32, stride: usize, b: *const T, out: *mut f32, pitch: usize, more: bool) {
    // SAFETY: every access is inside the lengths the caller promises; T is f32 or a 16-bit float's bits.
    unsafe {
        let mut c = [[0f32; COLS]; R];
        if more {
            for (r, c) in c.iter_mut().enumerate() {
                *c = std::ptr::read_unaligned(out.add(r * pitch) as *const [f32; COLS]);
            }
        }
        for i in 0..k {
            let mut row = [0f32; COLS];
            for (j, v) in row.iter_mut().enumerate() {
                let p = b.add(i * COLS + j);
                *v = if size_of::<T>() == 2 { super::weights::full(*(p as *const u16)) } else { *(p as *const f32) };
            }
            for (r, c) in c.iter_mut().enumerate() {
                let v = *a.add(r * stride + i);
                for (c, b) in c.iter_mut().zip(&row) {
                    *c += v * b;
                }
            }
        }
        for (r, c) in c.iter().enumerate() {
            std::ptr::write_unaligned(out.add(r * pitch) as *mut [f32; COLS], *c);
        }
    }
}

/// Rows `rows` of `a` (`stride` apart, `depth` values each) times rows `from..from + depth` of the panels `cols` of `b`, into
/// (or, with `more`, onto) those rows and columns of `out` [n, m].
///
/// # Safety
/// `out` must hold every row named, and nobody else may touch these columns of them meanwhile.
unsafe fn strip<T: Real>(a: &[f32], stride: usize, rows: Range<usize>, b: &Panels<T>, [from, depth]: [usize; 2], cols: Range<usize>, out: Shared, more: bool) {
    let (k, m) = (b.k, b.m);
    let wide = wide();
    let mut edge = [0f32; ROWS * COLS];
    for p in cols {
        let b = &b.data[(p * k + from) * COLS..][..depth * COLS];
        let width = COLS.min(m - p * COLS);
        for r in rows.clone().step_by(ROWS) {
            let count = ROWS.min(rows.end - r);
            let a = &a[r * stride..];
            assert!(a.len() >= (count - 1) * stride + depth);
            let whole = width == COLS;
            let (dst, pitch) = if whole { (out.at(r * m + p * COLS), m) } else { (edge.as_mut_ptr(), COLS) };
            if !whole && more {
                for i in 0..count {
                    // SAFETY: row r + i, columns of this panel: inside `out`, and the caller's own.
                    unsafe { std::ptr::copy_nonoverlapping(out.at((r + i) * m + p * COLS), dst.add(i * COLS), width) };
                }
            }
            macro_rules! go {
                ($r:literal) => {
                    // SAFETY: `a` and `b` are cut to what the kernel reads; `dst` is either the edge buffer or 16 whole
                    // columns of `count` rows of `out` that are the caller's own.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if wide {
                            tile_wide::<T, $r>(depth, a.as_ptr(), stride, b.as_ptr(), dst, pitch, more);
                        } else {
                            tile_plain::<T, $r>(depth, a.as_ptr(), stride, b.as_ptr(), dst, pitch, more);
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        tile_plain::<T, $r>(depth, a.as_ptr(), stride, b.as_ptr(), dst, pitch, more);
                    }
                };
            }
            match count {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                5 => go!(5),
                _ => go!(6),
            }
            if !whole {
                for i in 0..count {
                    // SAFETY: as above.
                    unsafe { std::ptr::copy_nonoverlapping(dst.add(i * COLS), out.at((r + i) * m + p * COLS), width) };
                }
            }
        }
    }
}

/// `n` windows of `parts` rows each (`apart` from one row to the next, `stride` from one window to the next) times `b`, into
/// `out` [n, m]: a convolution that reads its picture where it lies.
pub fn windows<T: Real>(a: &[f32], stride: usize, n: usize, [parts, apart]: [usize; 2], b: &Panels<T>, out: &mut [f32]) {
    assert!(out.len() >= n * b.m && b.k.is_multiple_of(parts));
    let depth = b.k / parts;
    let to = Shared(out.as_mut_ptr());
    for part in 0..parts {
        // SAFETY: `out` holds the n rows and is this call's alone.
        unsafe { strip(&a[part * apart..], stride, 0..n, b, [part * depth, depth], 0..b.m.div_ceil(COLS), to, part > 0) };
    }
}

/// `a` [n, k] (its rows `stride` apart) times `b`, into `out` [n, m].
pub fn matmul<T: Real>(a: &[f32], stride: usize, n: usize, b: &Panels<T>, out: &mut [f32], parallel: bool) {
    let (k, m) = (b.k, b.m);
    assert!(out.len() >= n * m && (n == 0 || a.len() >= (n - 1) * stride + k));
    if n == 0 || m == 0 {
        return;
    }
    if k == 0 {
        out[..n * m].fill(0.0);
        return;
    }
    let to = Shared(out.as_mut_ptr());
    let panels = m.div_ceil(COLS);
    // One piece: some rows by some panels.
    let piece = |rows: Range<usize>, cols: Range<usize>| {
        for from in (0..k).step_by(DEPTH) {
            // SAFETY: `out` holds the n rows; no two pieces share rows and panels.
            unsafe { strip(&a[from..], stride, rows.clone(), b, [from, DEPTH.min(k - from)], cols.clone(), to, from > 0) };
        }
    };
    if !parallel || n * m * k < 1 << 17 {
        piece(0..n, 0..panels);
        return;
    }
    // Pieces of about equal work, more than there are threads: cut along the longer side first.
    let want = rayon::current_num_threads() * 3;
    let row_step = (n.div_ceil(want)).next_multiple_of(ROWS).max(ROWS);
    let row_parts = n.div_ceil(row_step);
    let col_step = panels.div_ceil(want.div_ceil(row_parts)).max(1);
    let col_parts = panels.div_ceil(col_step);
    (0..row_parts * col_parts).into_par_iter().for_each(|i| {
        let (r, c) = (i / col_parts * row_step, i % col_parts * col_step);
        piece(r..(r + row_step).min(n), c..(c + col_step).min(panels));
    });
}

/// e to the x, to the last place or so.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.3, 88.7);
    let n = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let p = 1.987_569_2e-4f32;
    let p = p.mul_add(r, 1.398_199_9e-3);
    let p = p.mul_add(r, 8.333_452e-3);
    let p = p.mul_add(r, 4.166_579_6e-2);
    let p = p.mul_add(r, 1.666_666_5e-1);
    let p = p.mul_add(r, 0.5);
    let p = (p * r).mul_add(r, r) + 1.0;
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

/// The normal distribution's share below x, to 1e-7 (Abramowitz and Stegun 7.1.26).
#[inline(always)]
fn below(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let p = 1.061_405_4f32;
    let p = p.mul_add(t, -1.453_152);
    let p = p.mul_add(t, 1.421_413_7);
    let p = p.mul_add(t, -0.284_496_74);
    let p = p.mul_add(t, 0.254_829_6);
    let tail = 0.5 * p * t * exp(-z * z);
    if x < 0.0 { tail } else { 1.0 - tail }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// Values a run is worked on at once, at most.
pub const RUN: usize = 256;

#[inline(always)]
fn apply_any(fun: Fun, add: bool, a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    let n = out.len();
    let (a, b, c) = (&a[..n], &b[..n], &c[..n]);
    macro_rules! each {
        ($f:expr) => {
            if add {
                for i in 0..n {
                    out[i] += $f(a[i], b[i], c[i]);
                }
            } else {
                for i in 0..n {
                    out[i] = $f(a[i], b[i], c[i]);
                }
            }
        };
    }
    match fun {
        Fun::Fill(v) => each!(|_: f32, _: f32, _: f32| v),
        Fun::Copy => each!(|a: f32, _: f32, _: f32| a),
        Fun::Relu => each!(|a: f32, _: f32, _: f32| if a > 0.0 { a } else { 0.0 }),
        Fun::Clamp(lo, hi) => each!(|a: f32, _: f32, _: f32| {
            let a = if a > lo { a } else { lo };
            if a < hi { a } else { hi }
        }),
        Fun::Gelu => each!(|a: f32, _: f32, _: f32| a * below(a)),
        Fun::Sigmoid => each!(|a: f32, _: f32, _: f32| sigmoid(a)),
        Fun::Tanh => each!(|a: f32, _: f32, _: f32| 2.0 * sigmoid(2.0 * a) - 1.0),
        Fun::Exp => each!(|a: f32, _: f32, _: f32| exp(a)),
        Fun::Sqrt => each!(|a: f32, _: f32, _: f32| a.sqrt()),
        Fun::Rsqrt => each!(|a: f32, _: f32, _: f32| 1.0 / a.sqrt()),
        Fun::Square => each!(|a: f32, _: f32, _: f32| a * a),
        Fun::HardSwish => each!(|a: f32, _: f32, _: f32| a * (a + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0)),
        Fun::Add => each!(|a: f32, b: f32, _: f32| a + b),
        Fun::Sub => each!(|a: f32, b: f32, _: f32| a - b),
        Fun::Mul => each!(|a: f32, b: f32, _: f32| a * b),
        Fun::Div => each!(|a: f32, b: f32, _: f32| a / b),
        Fun::Max => each!(|a: f32, b: f32, _: f32| if a > b { a } else { b }),
        Fun::Min => each!(|a: f32, b: f32, _: f32| if a < b { a } else { b }),
        Fun::SquaredDifference => each!(|a: f32, b: f32, _: f32| (a - b) * (a - b)),
        Fun::Prelu => each!(|a: f32, b: f32, _: f32| if a < 0.0 { a * b } else { a }),
        Fun::Glu => each!(|a: f32, b: f32, _: f32| a * sigmoid(b)),
        Fun::MulAdd => each!(|a: f32, b: f32, c: f32| a.mul_add(b, c)),
    }
}

/// `body` compiled for the wide instructions and for any processor, and the right one called.
macro_rules! both {
    ($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? = $body:ident) => {
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma,f16c")]
                fn fast($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if wide() {
                    // SAFETY: the processor has just been asked for these instructions.
                    return unsafe { fast($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

both! {
    /// out = fun(a, b, c), or with `add` out += it, for a run of values; a, b and c are at least as long as out.
    pub fn apply(fun: Fun, add: bool, a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) = apply_any
}

/// Sums eight at a time; a long run in parts, so the small ones are not lost against the sum.
#[inline(always)]
fn total(x: &[f32], f: impl Fn(f32) -> f32) -> f64 {
    x.chunks(1024)
        .map(|part| {
            let (lanes, rest) = part.as_chunks::<8>();
            let mut s = [0f32; 8];
            for l in lanes {
                for (s, v) in s.iter_mut().zip(l) {
                    *s += f(*v);
                }
            }
            s.iter().map(|v| *v as f64).sum::<f64>() + rest.iter().map(|v| f(*v) as f64).sum::<f64>()
        })
        .sum()
}

#[inline(always)]
fn sum_any(x: &[f32]) -> f64 {
    total(x, |v| v)
}

#[inline(always)]
fn spread_any(x: &[f32], mean: f32) -> f64 {
    total(x, |v| (v - mean) * (v - mean))
}

#[inline(always)]
fn shift_scale_any(x: &[f32], mean: f32, scale: f32, out: &mut [f32]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o = (v - mean) * scale;
    }
}

#[inline(always)]
fn largest_any(x: &[f32]) -> f32 {
    let (lanes, rest) = x.as_chunks::<8>();
    let mut m = [f32::NEG_INFINITY; 8];
    for l in lanes {
        for (m, v) in m.iter_mut().zip(l) {
            *m = if *v > *m { *v } else { *m };
        }
    }
    m.iter().chain(rest).copied().fold(f32::NEG_INFINITY, f32::max)
}

#[inline(always)]
fn softmax_any(x: &[f32], out: &mut [f32]) {
    let top = largest_any(x);
    for (o, v) in out.iter_mut().zip(x) {
        *o = if *v == f32::NEG_INFINITY { 0.0 } else { exp(*v - top) };
    }
    let by = 1.0 / sum_any(out) as f32;
    out.iter_mut().for_each(|o| *o *= by);
}

#[inline(always)]
fn apart_any(x: &[f32], places: &[usize], stride: usize, w: &[f32], bias: &[f32], out: &mut [f32]) {
    let c = bias.len();
    for (pixel, out) in out.chunks_exact_mut(c).enumerate() {
        let x = &x[pixel * stride..];
        let mut from = 0;
        macro_rules! run {
            ($n:literal) => {
                while from + $n <= c {
                    let mut s = [0f32; $n];
                    s.copy_from_slice(&bias[from..from + $n]);
                    for (k, at) in places.iter().enumerate() {
                        let (x, w) = (&x[at + from..][..$n], &w[k * c + from..][..$n]);
                        for i in 0..$n {
                            s[i] = x[i].mul_add(w[i], s[i]);
                        }
                    }
                    out[from..from + $n].copy_from_slice(&s);
                    from += $n;
                }
            };
        }
        run!(32);
        run!(8);
        for i in from..c {
            out[i] = places.iter().enumerate().fold(bias[i], |s, (k, at)| x[at + i].mul_add(w[k * c + i], s));
        }
    }
}

#[inline(always)]
fn bend_any(fun: Fun, b: &[f32], out: &mut [f32]) {
    let mut a = [0f32; 512];
    for (i, out) in out.chunks_mut(512).enumerate() {
        let a = &mut a[..out.len()];
        a.copy_from_slice(out);
        // What a function does not take is not read, but must be as long.
        apply_any(fun, false, a, if b.is_empty() { a } else { &b[i * 512..] }, a, out);
    }
}

/// out = the four rows' blend.
#[inline(always)]
fn blend_any(rows: [&[f32]; 4], share: [f32; 4], out: &mut [f32]) {
    let n = out.len();
    let [a, b, c, d] = rows.map(|r| &r[..n]);
    for i in 0..n {
        out[i] = a[i] * share[0] + b[i] * share[1] + c[i] * share[2] + d[i] * share[3];
    }
}

both! { pub fn sum(x: &[f32]) -> f64 = sum_any }
both! {
    /// The sum of the squared differences from `mean`.
    pub fn spread(x: &[f32], mean: f32) -> f64 = spread_any
}
both! { pub fn shift_scale(x: &[f32], mean: f32, scale: f32, out: &mut [f32]) = shift_scale_any }
both! { pub fn largest(x: &[f32]) -> f32 = largest_any }
both! { pub fn softmax(x: &[f32], out: &mut [f32]) = softmax_any }
both! {
    /// A row of pixels, each channel by itself: per pixel (`stride` from one to the next) the window's `places` times their
    /// weights [places, channels], plus the bias of each channel.
    pub fn apart(x: &[f32], places: &[usize], stride: usize, w: &[f32], bias: &[f32], out: &mut [f32]) = apart_any
}
both! {
    /// out = fun(out, b), value by value.
    pub fn bend(fun: Fun, b: &[f32], out: &mut [f32]) = bend_any
}
both! { pub fn blend(rows: [&[f32]; 4], share: [f32; 4], out: &mut [f32]) = blend_any }
