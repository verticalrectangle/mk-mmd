//! Small matrix and vector products as plain left-to-right sums, `((a0 b0 + a1 b1) + a2 b2) + a3 b3`, and the inverse
//! LAPACK's solve gives (`exact`; docs/native_build.md, "Exactness"). Grade A: the same bits as the
//! Python on every input. A product that feeds a cache key, a stored value or a discrete choice goes through these.
//!
//! Matrices are arrays of rows. Everything works in the type it is given: f64 stays f64, f32 stays f32.

use anyhow::{Result, bail};
use rayon::prelude::*;
use std::ops::{Add, Mul};

/// `f32` or `f64`.
pub trait Real: Copy + Add<Output = Self> + Mul<Output = Self> + Send + Sync {
    fn root(self) -> Self;
}

impl Real for f32 {
    fn root(self) -> f32 {
        self.sqrt()
    }
}

impl Real for f64 {
    fn root(self) -> f64 {
        self.sqrt()
    }
}

/// Rows from which the array forms spread over the threads.
const PARALLEL: usize = 16_384;

/// The sum of `f(0) .. f(k - 1)`, left to right from `f(0)` itself (not from zero: a lone -0 stays -0).
#[inline(always)]
fn sum<T: Real>(k: usize, f: impl Fn(usize) -> T) -> T {
    let mut s = f(0);
    for i in 1..k {
        s = s + f(i);
    }
    s
}

/// `a @ b` of an (n, k) and a (k, m) matrix.
#[inline]
pub fn mm<T: Real, const N: usize, const K: usize, const M: usize>(a: &[[T; K]; N], b: &[[T; M]; K]) -> [[T; M]; N] {
    std::array::from_fn(|i| vm(&a[i], b))
}

/// `a @ v` of an (n, k) matrix and a k-vector.
#[inline]
pub fn mv<T: Real, const N: usize, const K: usize>(a: &[[T; K]; N], v: &[T; K]) -> [T; N] {
    std::array::from_fn(|i| dot(&a[i], v))
}

/// `v @ a` of a k-vector and a (k, m) matrix.
#[inline]
pub fn vm<T: Real, const K: usize, const M: usize>(v: &[T; K], a: &[[T; M]; K]) -> [T; M] {
    std::array::from_fn(|j| sum(K, |k| v[k] * a[k][j]))
}

/// `u . v`.
#[inline]
pub fn dot<T: Real, const K: usize>(u: &[T; K], v: &[T; K]) -> T {
    sum(K, |k| u[k] * v[k])
}

/// The Euclidean length, its squares summed in index order.
#[inline]
pub fn norm<T: Real, const K: usize>(a: &[T; K]) -> T {
    dot(a, a).root()
}

/// The transpose.
#[inline]
pub fn transpose<T: Copy, const N: usize, const M: usize>(a: &[[T; M]; N]) -> [[T; N]; M] {
    std::array::from_fn(|j| std::array::from_fn(|i| a[i][j]))
}

/// `p @ a` of an (n, k) array of rows of any length n: each row's [`vm`].
pub fn rows_mm<T: Real, const K: usize, const M: usize>(p: &[[T; K]], a: &[[T; M]; K]) -> Vec<[T; M]> {
    if p.len() >= PARALLEL {
        p.par_iter().map(|v| vm(v, a)).collect()
    } else {
        p.iter().map(|v| vm(v, a)).collect()
    }
}

/// The inverse of an (n, n) matrix, bit for bit as LAPACK's solve of `A X = I` gives it: LU with partial pivoting (the
/// first row of the largest magnitude in the column), right-looking, each multiplier the entry times its pivot's
/// reciprocal; then each column of the permuted identity solved forward and back, the products subtracted one by one,
/// the back substitution from the last column inward. An error on a zero pivot.
pub fn inv<const N: usize>(a: &[[f64; N]; N]) -> Result<[[f64; N]; N]> {
    let mut a = *a;
    let mut perm: [usize; N] = std::array::from_fn(|i| i);
    for k in 0..N {
        let mut p = k;
        for i in k + 1..N {
            if a[i][k].abs() > a[p][k].abs() {
                p = i;
            }
        }
        a.swap(k, p);
        perm.swap(k, p);
        let row = a[k];
        if row[k] == 0.0 {
            bail!("Singular matrix");
        }
        let rec = 1.0 / row[k];
        for low in &mut a[k + 1..] {
            low[k] *= rec;
            for j in k + 1..N {
                low[j] -= low[k] * row[j];
            }
        }
    }
    let mut out = [[0.0; N]; N];
    for c in 0..N {
        let mut x = [0.0; N];
        for i in 0..N {
            let mut s = if perm[i] == c { 1.0 } else { 0.0 };
            for t in 0..i {
                s -= a[i][t] * x[t];
            }
            x[i] = s;
        }
        for i in (0..N).rev() {
            let mut s = x[i];
            for t in (i + 1..N).rev() {
                s -= a[i][t] * x[t];
            }
            x[i] = s / a[i][i];
        }
        for i in 0..N {
            out[i][c] = x[i];
        }
    }
    Ok(out)
}

/// [`inv`] of a 3x3 matrix.
pub fn inv3(a: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    inv(a)
}

/// [`inv`] of a 4x4 matrix.
pub fn inv4(a: &[[f64; 4]; 4]) -> Result<[[f64; 4]; 4]> {
    inv(a)
}
