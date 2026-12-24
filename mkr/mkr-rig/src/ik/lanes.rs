//! Four chains solved at once, a lane each: [`Solver::run`]'s arithmetic, operation for operation, on trees of bones
//! free on every axis without limits (or locked) with one position goal. That is nearly every IK tree of a cast. A lane
//! whose chain is done takes the next one of the queue, so the lanes stay full.
//!
//! Every branch of the original is a choice per lane; what a lane works out on the way not taken is thrown away. Kept to
//! the original's bits: the order of every sum, no fused multiply-add, and the C library's sine and cosine.

use std::arch::x86_64::*;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::{CONVERGED, EPS, Kind, MAX_STEP, MIN_ITERATIONS, SINGULAR, STEP_SHARE, Solver};
use crate::math::{DMat3, DVec3};

/// The lanes.
pub(super) const WIDTH: usize = 4;

/// A number of each lane. Its operations are AVX's: made and used only inside [`run`].
#[derive(Clone, Copy)]
struct F(__m256d);

macro_rules! op {
    ($($t:ident $f:ident $i:ident;)*) => { $(impl $t for F {
        type Output = F;
        #[inline(always)]
        fn $f(self, o: F) -> F {
            // SAFETY: only reached from `run`, whose caller has checked for AVX2.
            F(unsafe { $i(self.0, o.0) })
        }
    })* };
}
op!(Add add _mm256_add_pd; Sub sub _mm256_sub_pd; Mul mul _mm256_mul_pd; Div div _mm256_div_pd;);

impl Neg for F {
    type Output = F;
    #[inline(always)]
    fn neg(self) -> F {
        F(unsafe { _mm256_xor_pd(self.0, _mm256_set1_pd(-0.0)) })
    }
}

/// A yes or no of each lane.
#[derive(Clone, Copy)]
struct Is(__m256d);

impl Is {
    #[inline(always)]
    fn and(self, o: Is) -> Is {
        Is(unsafe { _mm256_and_pd(self.0, o.0) })
    }
    #[inline(always)]
    fn or(self, o: Is) -> Is {
        Is(unsafe { _mm256_or_pd(self.0, o.0) })
    }
    #[inline(always)]
    fn not(self) -> Is {
        Is(unsafe { _mm256_xor_pd(self.0, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))) })
    }
    #[inline(always)]
    fn bits(self) -> i32 {
        unsafe { _mm256_movemask_pd(self.0) }
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.bits() != 0
    }
    /// `a` where it holds, else `b`.
    #[inline(always)]
    fn pick(self, a: F, b: F) -> F {
        F(unsafe { _mm256_blendv_pd(b.0, a.0, self.0) })
    }
}

impl F {
    #[inline(always)]
    fn all(x: f64) -> F {
        F(unsafe { _mm256_set1_pd(x) })
    }
    #[inline(always)]
    fn of(x: [f64; WIDTH]) -> F {
        F(unsafe { _mm256_loadu_pd(x.as_ptr()) })
    }
    #[inline(always)]
    fn lanes(self) -> [f64; WIDTH] {
        let mut x = [0.0; WIDTH];
        unsafe { _mm256_storeu_pd(x.as_mut_ptr(), self.0) };
        x
    }
    #[inline(always)]
    fn set(&mut self, lane: usize, x: f64) {
        let mut l = self.lanes();
        l[lane] = x;
        *self = F::of(l);
    }
    #[inline(always)]
    fn sqrt(self) -> F {
        F(unsafe { _mm256_sqrt_pd(self.0) })
    }
    #[inline(always)]
    fn abs(self) -> F {
        F(unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0) })
    }
    /// The larger (of numbers).
    #[inline(always)]
    fn max(self, o: F) -> F {
        F(unsafe { _mm256_max_pd(self.0, o.0) })
    }
    #[inline(always)]
    fn min(self, o: F) -> F {
        F(unsafe { _mm256_min_pd(self.0, o.0) })
    }
    #[inline(always)]
    fn gt(self, o: F) -> Is {
        Is(unsafe { _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, o.0) })
    }
    #[inline(always)]
    fn lt(self, o: F) -> Is {
        o.gt(self)
    }
    #[inline(always)]
    fn ge(self, o: F) -> Is {
        Is(unsafe { _mm256_cmp_pd::<_CMP_GE_OQ>(self.0, o.0) })
    }
    #[inline(always)]
    fn is(self, o: F) -> Is {
        Is(unsafe { _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, o.0) })
    }
}

/// Exchanges `a` and `b` where `m` holds.
#[inline(always)]
fn swap(m: Is, a: &mut F, b: &mut F) {
    (*a, *b) = (m.pick(*b, *a), m.pick(*a, *b));
}

type V = [F; 3];
/// By columns.
type M = [V; 3];

#[inline(always)]
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn scale(a: V, s: F) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - b[1] * a[2], a[2] * b[0] - b[2] * a[0], a[0] * b[1] - b[0] * a[1]]
}
#[inline(always)]
fn length(a: V) -> F {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
/// `super::emulv`.
#[inline(always)]
fn mulv(a: &M, v: V) -> V {
    [
        a[0][0] * v[0] + a[1][0] * v[1] + a[2][0] * v[2],
        a[0][1] * v[0] + a[1][1] * v[1] + a[2][1] * v[2],
        a[0][2] * v[0] + (a[1][2] * v[1] + a[2][2] * v[2]),
    ]
}
#[inline(always)]
fn mul(a: &M, b: &M) -> M {
    [mulv(a, b[0]), mulv(a, b[1]), mulv(a, b[2])]
}

/// `super::exp`.
#[inline(always)]
fn exp(v: V) -> M {
    let (zero, one) = (F::all(0.0), F::all(1.0));
    let theta = length(v);
    let still = theta.lt(F::all(EPS));
    let w = scale(v, one / theta);
    let t = theta.lanes();
    let (s, c) = (F::of(t.map(f64::sin)), F::of(t.map(f64::cos)));
    let ci = one - c;
    let [xs, ys, zs] = scale(w, s);
    let (xx, xy, xz) = (w[0] * w[0] * ci, w[0] * w[1] * ci, w[0] * w[2] * ci);
    let (yy, yz, zz) = (w[1] * w[1] * ci, w[1] * w[2] * ci, w[2] * w[2] * ci);
    let m = [[c + xx, zs + xy, -ys + xz], [-zs + xy, c + yy, xs + yz], [ys + xz, -xs + yz, c + zz]];
    std::array::from_fn(|i| std::array::from_fn(|k| still.pick(if i == k { one } else { zero }, m[i][k])))
}

/// `super::squared_norm`.
#[inline(always)]
fn squared_norm(x: &[F]) -> F {
    let n = x.len();
    let sq = |i: usize| x[i] * x[i];
    let (end2, end) = (n / 4 * 4, n / 2 * 2);
    let mut res;
    if end == 0 {
        res = sq(0);
    } else {
        let mut p0 = [sq(0), sq(1)];
        if end > 2 {
            let mut p1 = [sq(2), sq(3)];
            for i in (4..end2).step_by(4) {
                p0 = [p0[0] + sq(i), p0[1] + sq(i + 1)];
                p1 = [p1[0] + sq(i + 2), p1[1] + sq(i + 3)];
            }
            p0 = [p0[0] + p1[0], p0[1] + p1[1]];
            if end > end2 {
                p0 = [p0[0] + sq(end2), p0[1] + sq(end2 + 1)];
            }
        }
        res = p0[0] + p0[1];
    }
    for i in end.max(1)..n {
        res = res + sq(i);
    }
    res + F::all(0.0)
}

/// `super::dot`, of fewer than eight.
#[inline(always)]
fn dot(a: &[F], b: &[F]) -> F {
    let n = a.len();
    let pr = |k: usize| a[k] * b[k];
    if n < 2 {
        return pr(0);
    }
    let packets = n / 2;
    let mut p0 = [pr(0), pr(1)];
    if packets >= 2 {
        let mut p1 = [pr(2), pr(3)];
        if packets >= 3 {
            p1 = [p1[0] + pr(4), p1[1] + pr(5)];
        }
        p0 = [p0[0] + p1[0], p0[1] + p1[1]];
    }
    let mut res = p0[0] + p0[1];
    for k in packets * 2..n {
        res = res + pr(k);
    }
    res
}

/// `super::gemv_entry`.
#[inline(always)]
fn gemv_entry(a: &[F], b: &[F]) -> F {
    let n = a.len();
    let end = n / 2 * 2;
    let mut c = [F::all(0.0); 2];
    for j in (0..end).step_by(2) {
        c = [a[j] * b[j] + c[0], a[j + 1] * b[j + 1] + c[1]];
    }
    let mut cc = c[0] + c[1];
    for j in end..n {
        cc = cc + a[j] * b[j];
    }
    cc
}

/// `super::householder_left` on columns `a`, rows `k` down.
#[inline(always)]
fn householder_left<const N: usize>(a: &mut [[F; N]], k: usize, ess: &[F], tau: F) {
    let moves = tau.is(F::all(0.0)).not();
    let one = a.len() == 1;
    for c in a {
        let bottom = &c[k + 1..];
        let p = if one { dot(ess, bottom) } else { gemv_entry(ess, bottom) };
        let t = F::all(0.0) + p + c[k];
        c[k] = moves.pick(c[k] - tau * t, c[k]);
        for (x, &e) in c[k + 1..].iter_mut().zip(ess) {
            *x = moves.pick(*x - t * (tau * e), *x);
        }
    }
}

/// Where the first largest of `x` is, as a choice of each place.
#[inline(always)]
fn arg_max(x: &[F]) -> [Is; 3] {
    let none = Is(F::all(0.0).0);
    let mut at = [none; 3];
    at[0] = none.not();
    let mut most = x[0];
    for (i, &v) in x.iter().enumerate().skip(1) {
        let more = v.gt(most);
        most = more.pick(v, most);
        for a in &mut at[..i] {
            *a = a.and(more.not());
        }
        at[i] = more;
    }
    at
}

/// Eigen's 2x2 rotation (`super::Rot`).
#[derive(Clone, Copy)]
struct Rot {
    c: F,
    s: F,
}
impl Rot {
    #[inline(always)]
    fn turns(self) -> Is {
        self.c.is(F::all(1.0)).and(self.s.is(F::all(0.0))).not()
    }
    /// On `x` and `y` where `m` holds.
    #[inline(always)]
    fn apply(self, m: Is, x: &mut F, y: &mut F) {
        let (xi, yi) = (*x, *y);
        *x = m.pick(self.c * xi + self.s * yi, xi);
        *y = m.pick(-self.s * xi + self.c * yi, yi);
    }
    #[inline(always)]
    fn transpose(self) -> Rot {
        Rot { c: self.c, s: -self.s }
    }
    #[inline(always)]
    fn jacobi(x: F, y: F, z: F) -> Rot {
        let (zero, one) = (F::all(0.0), F::all(1.0));
        let deno = F::all(2.0) * y.abs();
        let none = deno.lt(F::all(f64::MIN_POSITIVE));
        let tau = (x - z) / deno;
        let w = (tau * tau + one).sqrt();
        let t = one / tau.gt(zero).pick(tau + w, tau - w);
        let sign_t = t.gt(zero).pick(one, -one);
        let n = one / (t * t + one).sqrt();
        Rot { c: none.pick(one, n), s: none.pick(zero, -sign_t * (y / y.abs()) * t.abs() * n) }
    }
}

/// Columns `a[p]` and `a[q]` turned by `r` where `m` holds.
#[inline(always)]
fn turn<const N: usize>(a: &mut [[F; N]; 3], p: usize, q: usize, r: Rot, m: Is) {
    let m = m.and(r.turns());
    for k in 0..N {
        let (mut x, mut y) = (a[p][k], a[q][k]);
        r.apply(m, &mut x, &mut y);
        (a[p][k], a[q][k]) = (x, y);
    }
}

/// `super::Svd::run` of `a` (`N` x 3, by columns), `N` > 3 or 3: `U`, the singular values, `V`.
#[inline(always)]
fn svd<const N: usize>(a: &[[F; N]; 3]) -> ([[F; N]; 3], V, M) {
    let (zero, one) = (F::all(0.0), F::all(1.0));
    let mut size = zero;
    a.iter().flatten().for_each(|x| size = size.max(x.abs()));
    size = size.is(zero).pick(one, size);
    let mut qr: [[F; N]; 3] = std::array::from_fn(|c| std::array::from_fn(|r| a[c][r] / size));
    let mut w: M = [[zero; 3]; 3];
    let mut u = [[zero; N]; 3];
    let mut v: M = [[zero; 3]; 3];
    for i in 0..3 {
        u[i][i] = one;
        v[i][i] = one;
    }
    if N == 3 {
        w = std::array::from_fn(|c| std::array::from_fn(|r| qr[c][r]));
    } else {
        // the column-pivoting Householder QR (`v`: the identity, its columns exchanged as the pivots are)
        let mut tau = [zero; 3];
        let mut direct: V = std::array::from_fn(|k| squared_norm(&qr[k]).sqrt());
        let mut norms = direct;
        for k in 0..3 {
            let big = arg_max(&norms[k..]);
            for (j, &m) in (k + 1..3).zip(&big[1..]) {
                if !m.any() {
                    continue;
                }
                let (l, r) = qr.split_at_mut(j);
                l[k].iter_mut().zip(&mut r[0]).for_each(|(a, b)| swap(m, a, b));
                let (l, r) = v.split_at_mut(j);
                l[k].iter_mut().zip(&mut r[0]).for_each(|(a, b)| swap(m, a, b));
                for x in [&mut norms, &mut direct] {
                    let (l, r) = x.split_at_mut(j);
                    swap(m, &mut l[k], &mut r[0]);
                }
            }
            let (left, right) = qr.split_at_mut(k + 1);
            let x = &mut left[k][k..];
            let tail = squared_norm(&x[1..]);
            let c0 = x[0];
            let flat = F::all(f64::MIN_POSITIVE).ge(tail);
            let mut beta = (c0 * c0 + tail).sqrt();
            beta = c0.ge(zero).pick(-beta, beta);
            let d = c0 - beta;
            for e in &mut x[1..] {
                *e = flat.pick(zero, *e / d);
            }
            tau[k] = flat.pick(zero, (beta - c0) / beta);
            x[0] = flat.pick(c0, beta);
            if k < 2 {
                householder_left(right, k, &x[1..], tau[k]);
            }
            for j in k + 1..3 {
                let any = norms[j].is(zero).not();
                let t = qr[j][k].abs() / norms[j];
                let t = (one + t) * (one - t);
                let t = t.lt(zero).pick(zero, t);
                let ratio = norms[j] / direct[j];
                let anew = F::all(f64::EPSILON.sqrt()).ge(t * (ratio * ratio)).and(any);
                let fresh = squared_norm(&qr[j][k + 1..]).sqrt();
                direct[j] = anew.pick(fresh, direct[j]);
                norms[j] = anew.pick(fresh, any.pick(norms[j] * t.sqrt(), norms[j]));
            }
        }
        for c in 0..3 {
            w[c][..=c].copy_from_slice(&qr[c][..=c]);
        }
        for k in (0..3).rev() {
            let q = qr[k];
            householder_left(&mut u, k, &q[k + 1..], tau[k]);
        }
    }
    // the two-sided Jacobi sweeps
    let precision = F::all(2.0 * f64::EPSILON);
    let least = F::all(f64::MIN_POSITIVE);
    let mut most = w[0][0].abs().max(w[1][1].abs()).max(w[2][2].abs());
    loop {
        let mut finished = true;
        for (p, q) in [(1, 0), (2, 0), (2, 1)] {
            let threshold = least.max(precision * most);
            let m = w[q][p].abs().gt(threshold).or(w[p][q].abs().gt(threshold));
            if !m.any() {
                continue;
            }
            finished = false;
            let (mut m00, mut m01, mut m10, mut m11) = (w[p][p], w[q][p], w[p][q], w[q][q]);
            let d = m10 - m01;
            let none = d.abs().lt(least);
            let k = (m00 + m11) / d;
            let tmp = (one + k * k).sqrt();
            let rot1 = Rot { c: none.pick(one, k / tmp), s: none.pick(zero, one / tmp) };
            let turns = rot1.turns();
            rot1.apply(turns, &mut m00, &mut m10);
            rot1.apply(turns, &mut m01, &mut m11);
            let right = Rot::jacobi(m00, m01, m11);
            let rt = right.transpose();
            let left = Rot { c: rot1.c * rt.c - rot1.s * rt.s, s: rot1.c * rt.s + rot1.s * rt.c };
            let on = m.and(left.turns());
            for c in &mut w {
                let (mut x, mut y) = (c[p], c[q]);
                left.apply(on, &mut x, &mut y);
                (c[p], c[q]) = (x, y);
            }
            // (a column turns by the rotation's transpose: twice turned over, `u` by `left` itself)
            turn(&mut u, p, q, left, m);
            turn(&mut w, p, q, rt, m);
            turn(&mut v, p, q, rt, m);
            most = m.pick(most.max(w[p][p].abs().max(w[q][q].abs())), most);
        }
        if finished {
            break;
        }
    }
    let mut sigma: V = std::array::from_fn(|i| w[i][i].abs());
    for i in 0..3 {
        let under = w[i][i].lt(zero);
        for x in &mut u[i] {
            *x = under.pick(-*x, *x);
        }
        sigma[i] = sigma[i] * size;
    }
    // sorted down
    let mut on = Is(zero.0).not();
    for i in 0..2 {
        let at = arg_max(&sigma[i..]);
        let mut most = sigma[i];
        for (j, &m) in (i + 1..3).zip(&at[1..]) {
            most = m.pick(sigma[j], most);
        }
        on = on.and(most.is(zero).not());
        for (j, &m) in (i + 1..3).zip(&at[1..]) {
            let m = m.and(on);
            if !m.any() {
                continue;
            }
            let (l, r) = sigma.split_at_mut(j);
            swap(m, &mut l[i], &mut r[0]);
            let (l, r) = u.split_at_mut(j);
            l[i].iter_mut().zip(&mut r[0]).for_each(|(a, b)| swap(m, a, b));
            let (l, r) = v.split_at_mut(j);
            l[i].iter_mut().zip(&mut r[0]).for_each(|(a, b)| swap(m, a, b));
        }
    }
    (u, sigma, v)
}

/// `super::Jacobian::invert` for one task: `j` its rows, `e` the error.
#[inline(always)]
fn invert<const N: usize>(j: &[[F; N]; 3], e: V, weight: &[F; N], weight_sqrt: &[F; N]) -> [F; N] {
    let (zero, one) = (F::all(0.0), F::all(1.0));
    // u: 3 x 3, v: N x 3, by columns
    let (u, sigma, v): (M, V, [[F; N]; 3]) = if N == 3 {
        let by_columns: M = std::array::from_fn(|c| std::array::from_fn(|r| j[r][c]));
        let (u, s, v) = svd::<3>(&by_columns);
        (u, s, std::array::from_fn(|i| std::array::from_fn(|c| v[i][c])))
    } else {
        let (u, s, v) = svd::<N>(j);
        (v, s, u)
    };
    let norms: [F; N] = std::array::from_fn(|c| {
        zero + (zero + j[0][c] * j[0][c] + j[1][c] * j[1][c] + j[2][c] * j[2][c]).sqrt()
    });
    let mut dtheta = [zero; N];
    for i in 0..3 {
        let on = sigma[i].gt(F::all(SINGULAR));
        if !on.any() {
            continue;
        }
        let ui = &u[i];
        let w_inv = one / sigma[i];
        let alpha = (zero + ui[0] * e[0] + ui[1] * e[1] + ui[2] * e[2]) * w_inv;
        let big_n = zero + (ui[0] * ui[0] + ui[1] * ui[1] + ui[2] * ui[2]).sqrt();
        let (mut big_m, mut max_d) = (zero, zero);
        let mut tmp = [zero; N];
        for c in 0..N {
            let vc = v[i][c];
            big_m = big_m + vc.abs() * norms[c];
            tmp[c] = vc * alpha;
            max_d = max_d.max(tmp[c].abs() * weight_sqrt[c]);
        }
        big_m = big_m * w_inv;
        let gamma = F::all(MAX_STEP);
        let gamma = big_n.lt(big_m).pick(gamma * (big_n / big_m), gamma);
        let damp = gamma.lt(max_d).pick(gamma / max_d, one);
        for c in 0..N {
            let dd = (damp / weight[c]).min(one);
            dtheta[c] = on.pick(dtheta[c] + F::all(STEP_SHARE) * dd * tmp[c], dtheta[c]);
        }
    }
    let mut max_a = zero;
    for c in 0..N {
        dtheta[c] = dtheta[c] * weight[c];
        max_a = max_a.max(dtheta[c].abs());
    }
    let most = F::all(MAX_STEP);
    let over = max_a.gt(most);
    let damp = most / (most + max_a);
    dtheta.map(|x| over.pick(x * damp, x))
}

/// A segment of every lane's chain.
#[derive(Clone, Copy)]
struct Seg {
    start: V,
    length: F,
    rest: M,
    basis: M,
    rot: M,
    head: V,
    tail: V,
}

/// Whether [`run`] takes a chain, and its shape: chains of one shape share lanes. `None`: [`Solver::run`]'s.
pub(super) fn shape(s: &Solver) -> Option<usize> {
    let fits = s.tasks.len() == 1
        && matches!(s.dofs, 3 | 6 | 9)
        && s.segs.iter().all(|s| s.kind == Kind::Fixed || (s.kind == Kind::Ball && s.limit.iter().all(Option::is_none)))
        && std::arch::is_x86_feature_detected!("avx2");
    fits.then_some(s.dofs)
}

/// Whether two chains [`run`] takes may share lanes.
pub(super) fn alike(a: &Solver, b: &Solver) -> bool {
    a.dofs == b.dofs
        && a.tasks[0].tip == b.tasks[0].tip
        && a.segs.len() == b.segs.len()
        && a.segs.iter().zip(&b.segs).all(|(a, b)| a.kind == b.kind && a.parent == b.parent)
}

/// Solves chains of `N` degrees of freedom, all [`alike`], each to at most its count of iterations.
///
/// # Safety
/// The processor has AVX2 (as [`shape`] found).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn run<const N: usize>(all: &mut [(&mut Solver, u32)]) {
    let (zero, one) = (F::all(0.0), F::all(1.0));
    let blank = Seg { start: [zero; 3], length: zero, rest: [[zero; 3]; 3], basis: [[zero; 3]; 3], rot: [[zero; 3]; 3], head: [zero; 3], tail: [zero; 3] };
    let n = all[0].0.segs.len();
    let mut few = [blank; 8];
    let mut many = Vec::new();
    let segs: &mut [Seg] = if n <= few.len() {
        &mut few[..n]
    } else {
        many.resize(n, blank);
        &mut many
    };
    let plan: Vec<(Option<usize>, usize, bool)> = all[0].0.segs.iter().map(|s| (s.parent, s.col, s.kind == Kind::Ball)).collect();
    let tip = all[0].0.tasks[0].tip;
    let (mut root, mut goal, mut clamp, mut share) = ([[zero; 3]; 3], [zero; 3], zero, zero);
    let (mut weight, mut weight_sqrt) = ([one; N], [one; N]);
    let mut lane: [Option<usize>; WIDTH] = [None; WIDTH];
    let mut done = [0u32; WIDTH];
    let mut next = 0;
    let put = |v: &mut V, l: usize, x: DVec3| (0..3).for_each(|k| v[k].set(l, x[k]));
    let put_m = |m: &mut M, l: usize, x: &DMat3| (0..3).for_each(|c| (0..3).for_each(|k| m[c][k].set(l, x.col(c)[k])));
    loop {
        for l in 0..WIDTH {
            while lane[l].is_none() && next < all.len() {
                let (s, iterations) = &mut all[next];
                next += 1;
                s.aim_pole();
                if *iterations == 0 {
                    continue;
                }
                for (x, s) in segs.iter_mut().zip(&s.segs) {
                    put(&mut x.start, l, s.start);
                    x.length.set(l, s.length);
                    put_m(&mut x.rest, l, &s.rest);
                    put_m(&mut x.basis, l, &s.basis);
                    for k in 0..s.kind.dofs() {
                        weight[s.col + k].set(l, s.weight[k]);
                        weight_sqrt[s.col + k].set(l, s.weight[k].sqrt());
                    }
                }
                put_m(&mut root, l, &s.root_rot);
                put(&mut goal, l, s.tasks[0].goal);
                clamp.set(l, s.tasks[0].clamp);
                share.set(l, s.tasks[0].weight);
                (lane[l], done[l]) = (Some(next - 1), 0);
            }
        }
        if lane.iter().all(Option::is_none) {
            return;
        }
        for i in 0..n {
            let (rot, tail) = plan[i].0.map_or((root, [zero; 3]), |p| (segs[p].rot, segs[p].tail));
            let s = &mut segs[i];
            s.head = add(tail, mulv(&rot, s.start));
            s.rot = mul(&mul(&rot, &s.rest), &s.basis);
            s.tail = add(s.head, scale(s.rot[1], s.length));
        }
        let end = segs[tip].tail;
        let mut err = sub(goal, end);
        let far = length(err);
        let k = clamp / far;
        let over = far.gt(clamp);
        err = err.map(|x| over.pick(x * k, x) * share);
        let mut j = [[zero; N]; 3];
        let mut at = Some(tip);
        while let Some(i) = at {
            let (parent, col, free) = plan[i];
            if free {
                let p = sub(segs[i].head, end);
                for k in 0..3 {
                    let d = scale(cross(p, scale(segs[i].rot[k], share)), weight_sqrt[col + k]);
                    (0..3).for_each(|r| j[r][col + k] = d[r]);
                }
            }
            at = parent;
        }
        let dtheta = invert(&j, err, &weight, &weight_sqrt);
        for (s, &(_, col, free)) in segs.iter_mut().zip(&plan) {
            if free {
                s.basis = mul(&s.basis, &exp([dtheta[col], dtheta[col + 1], dtheta[col + 2]]));
            }
        }
        let mut norm = zero;
        dtheta.iter().for_each(|x| norm = norm.max(x.abs()));
        let small = norm.lt(F::all(CONVERGED)).bits();
        for l in 0..WIDTH {
            let Some(i) = lane[l] else { continue };
            let it = done[l];
            done[l] += 1;
            if (small >> l & 1 == 1 && it > MIN_ITERATIONS) || done[l] >= all[i].1 {
                for (s, x) in all[i].0.segs.iter_mut().zip(segs.iter()) {
                    if s.kind == Kind::Ball {
                        s.basis = DMat3::from_cols_array_2d(&x.basis.map(|c| c.map(|v| v.lanes()[l])));
                    }
                }
                lane[l] = None;
            }
        }
    }
}
