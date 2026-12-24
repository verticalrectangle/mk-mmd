//! `@` as numpy gives it to the last bit: the sums in the order of its library's loops (OpenBLAS on a processor with AVX2
//! and FMA), a product and the sum after it rounded once where those do so. Measured on numpy 2.4.3 for every width to 41.
//! From some 9,000 products on it divides a table among threads, which moves the rows that count as the last ones; that is
//! not followed, and shows from 8 columns on only.

/// How a table lies in memory: which of the library's loops it gets.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Lies {
    /// Row after row.
    Rows,
    /// Column after column: one turned by `.T`.
    Columns,
    /// A single row or column with gaps between its numbers.
    Gaps,
    /// A table with gaps, or anything backwards: a plain loop.
    Apart,
}

/// `p` (n x k) @ `q` (k x m), the numbers of both row after row. `same`: `q` is `p` itself, turned.
pub fn product(p: &[f64], q: &[f64], size: [usize; 3], lie: [Lies; 2], same: bool, out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn go(p: &[f64], q: &[f64], size: [usize; 3], lie: [Lies; 2], same: bool, out: &mut [f64]) {
            choose(p, q, size, lie, same, out)
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the processor has what `go` is compiled for, as was asked just now
            return unsafe { go(p, q, size, lie, same, out) };
        }
    }
    choose(p, q, size, lie, same, out)
}
#[inline(always)]
fn choose(p: &[f64], q: &[f64], [n, k, m]: [usize; 3], [a, b]: [Lies; 2], same: bool, out: &mut [f64]) {
    match (n, m) {
        (1, 1) => {
            out[0] = match (a, b) {
                (Lies::Apart, _) | (_, Lies::Apart) => plain(|j| p[j], q, k),
                (Lies::Gaps, _) | (_, Lies::Gaps) => gaps(&p[..k], &q[..k]),
                _ => dot(&p[..k], &q[..k]),
            }
        }
        (_, 1) => match a {
            Lies::Rows if b != Lies::Apart => rows(p, q, [n, k], out),
            Lies::Columns if b != Lies::Apart => columns(|i, j| p[i * k + j], q, [n, k], out),
            _ => (0..n).for_each(|i| out[i] = plain(|j| p[i * k + j], q, k)),
        },
        (1, _) => match b {
            Lies::Rows if a != Lies::Apart => columns(|i, j| q[j * m + i], p, [m, k], out),
            Lies::Columns if a != Lies::Apart => {
                let turned: Vec<f64> = (0..m * k).map(|at| q[at % k * m + at / k]).collect();
                rows(&turned, p, [m, k], out)
            }
            _ => (0..m).for_each(|i| out[i] = plain(|j| q[j * m + i], p, k)),
        },
        _ => {
            out.fill(0.0);
            for (o, p) in out.chunks_exact_mut(m).zip(p.chunks_exact(k)) {
                for (v, q) in p.iter().zip(q.chunks_exact(m)) {
                    o.iter_mut().zip(q).for_each(|(o, q)| *o = v.mul_add(*q, *o));
                }
            }
            if n % 2 == 1 && k >= 8 && !same {
                let (o, p) = (&mut out[(n - 1) * m..], &p[(n - 1) * k..]);
                (0..m / 4 * 4).for_each(|c| o[c] = eights(p, |j| q[j * m + c], k));
            }
        }
    }
}
#[inline(always)]
fn plain(a: impl Fn(usize) -> f64, x: &[f64], k: usize) -> f64 {
    (0..k).fold(0.0, |s, j| s + a(j) * x[j])
}
/// A row by a column.
#[inline(always)]
fn dot(a: &[f64], x: &[f64]) -> f64 {
    let ((a, more), (x, rest)) = (a.as_chunks::<16>(), x.as_chunks::<16>());
    let mut s = [0.0; 16];
    for (a, x) in a.iter().zip(x) {
        (0..16).for_each(|q| s[q] = a[q].mul_add(x[q], s[q]));
    }
    let mut sum = 0.0;
    if !a.is_empty() {
        for w in [8, 4, 2] {
            // neighbours, two and two
            for i in 0..w / 2 {
                s[2 * i] = s[4 * i] + s[4 * i + 2];
                s[2 * i + 1] = s[4 * i + 1] + s[4 * i + 3];
            }
        }
        sum = s[0] + s[1];
    }
    more.iter().zip(rest).fold(sum, |s, (a, x)| s + a * x)
}
/// A row by a column where one has gaps.
#[inline(always)]
fn gaps(a: &[f64], x: &[f64]) -> f64 {
    let ((a, more), (x, rest)) = (a.as_chunks::<4>(), x.as_chunks::<4>());
    let (mut even, mut odd) = (0.0, 0.0);
    for (a, x) in a.iter().zip(x) {
        even += a[0] * x[0] + a[2] * x[2];
        odd += a[1] * x[1] + a[3] * x[3];
    }
    more.iter().zip(rest).fold(even, |s, (a, x)| s + a * x) + odd
}
/// A table lying in rows by a column.
#[inline(always)]
fn rows(p: &[f64], x: &[f64], [n, k]: [usize; 2], out: &mut [f64]) {
    let (fours, end) = (x[..k].as_chunks::<4>().0, &x[k / 4 * 4..k]);
    for (i, (o, a)) in out.iter_mut().zip(p.chunks_exact(k)).enumerate() {
        let (lots, last) = a.as_chunks::<4>();
        let last_rows = i >= n / 4 * 4;
        let mut s = [0.0; 4];
        if !last_rows {
            for (a, x) in lots.iter().zip(fours) {
                (0..4).for_each(|q| s[q] = a[q].mul_add(x[q], s[q]));
            }
        } else if n % 4 >= 2 && i < n / 4 * 4 + 2 {
            for (a, x) in lots.iter().zip(fours) {
                [0, 1].iter().for_each(|&q| s[q] = s[q] + a[q] * x[q]);
                [0, 1].iter().for_each(|&q| s[q] = s[q] + a[q + 2] * x[q + 2]);
            }
        } else {
            for (a, x) in lots.iter().zip(fours) {
                (0..4).for_each(|q| s[q] += a[q] * x[q]);
            }
        }
        let sum = (s[0] + s[2]) + (s[1] + s[3]);
        *o = match (last, end) {
            ([], _) => sum,
            ([a], [x]) => a.mul_add(*x, sum),
            ([a, b], [x, y]) => sum + a.mul_add(*x, b * y),
            ([a, b, c], [x, y, z]) => sum + c.mul_add(*z, a.mul_add(*x, b * y)),
            _ => unreachable!("fours leave less than four"),
        };
    }
}
/// A table lying in columns by a column: `a(i, j)` is what stands in its row i.
#[inline(always)]
fn columns(a: impl Fn(usize, usize) -> f64, x: &[f64], [n, k]: [usize; 2], out: &mut [f64]) {
    let whole = n / 4 * 4;
    let fours = k / 4 * 4;
    out[..n].fill(0.0);
    for j in (0..fours).step_by(4) {
        for (i, o) in out[..whole].iter_mut().enumerate() {
            let even = a(i, j + 2).mul_add(x[j + 2], a(i, j) * x[j]);
            let odd = a(i, j + 3).mul_add(x[j + 3], a(i, j + 1) * x[j + 1]);
            *o += even + odd;
        }
    }
    let mut j = fours;
    if k - j >= 2 {
        out[..whole].iter_mut().enumerate().for_each(|(i, o)| *o += a(i, j) * x[j] + a(i, j + 1) * x[j + 1]);
        j += 2;
    }
    if j < k {
        out[..whole].iter_mut().enumerate().for_each(|(i, o)| *o += a(i, j) * x[j]);
    }
    for (i, o) in out[..n].iter_mut().enumerate().skip(whole) {
        *o = if whole > 0 {
            plain(|j| a(i, j), x, k)
        } else {
            let s = (0..fours).step_by(2).fold(0.0, |s, j| s + (a(i, j) * x[j] + a(i, j + 1) * x[j + 1]));
            (fours..k).fold(s, |s, j| s + a(i, j) * x[j])
        };
    }
}
/// The last row of an odd number of them, in a table by a table.
#[inline(always)]
fn eights(a: &[f64], b: impl Fn(usize) -> f64, k: usize) -> f64 {
    let mut s = [0.0; 4];
    let whole = k / 8 * 8;
    (0..whole).for_each(|j| s[j % 4] = a[j].mul_add(b(j), s[j % 4]));
    s[0] = (whole..k).fold(s[0], |s, j| a[j].mul_add(b(j), s));
    (s[0] + s[1]) + (s[2] + s[3])
}
