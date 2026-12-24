//! Bounded nonlinear least squares: scipy's `least_squares` (BSD-3-Clause, the SciPy Developers), methods `trf` and
//! `dogbox`, with the same steps, radii and stopping rules, so a solve walks where the Python's walked.
//!
//! What differs is what is kept. scipy holds the whole Jacobian and takes its SVD each iteration; here every residual's
//! gradient goes straight into the normal matrix `A = J^T J` and `g = J^T r` ([`Normal`]), and the trust region works on
//! the eigenvectors of `A` (at most 28 square). A residual that is zero (skin clear of the prop: nearly all of them)
//! costs nothing.

use super::ad::{Dual, Num};
use super::hand::{Hand, Work};
use mk_base::rng::Rng;
use rayon::prelude::*;

/// Takes the residuals of a problem, one after another.
pub trait Sink<S> {
    fn push(&mut self, r: S);
    #[inline(always)]
    fn all(&mut self, rs: &[S])
    where
        S: Copy,
    {
        for r in rs {
            self.push(*r);
        }
    }
}

/// Half the sum of squares.
#[derive(Default)]
pub struct Cost(pub f64);

impl Sink<f64> for Cost {
    #[inline(always)]
    fn push(&mut self, r: f64) {
        self.0 += 0.5 * r * r;
    }
}

/// The normal equations of the residuals pushed.
pub struct Normal<const W: usize> {
    pub a: [[f64; W]; W],
    pub g: [f64; W],
    pub cost: f64,
}

impl<const W: usize> Default for Normal<W> {
    fn default() -> Self {
        Normal { a: [[0.0; W]; W], g: [0.0; W], cost: 0.0 }
    }
}

impl<const W: usize> Sink<Dual<W>> for Normal<W> {
    #[inline(always)]
    fn push(&mut self, r: Dual<W>) {
        self.cost += 0.5 * r.v * r.v;
        for i in 0..W {
            self.g[i] += r.d[i] * r.v;
        }
        for i in 0..W {
            let k = r.d[i];
            if k != 0.0 {
                let row = &mut self.a[i];
                for j in 0..W {
                    row[j] += k * r.d[j];
                }
            }
        }
    }
}

/// A least-squares problem: its residuals at `x`, written for any [`Num`].
pub trait Problem {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>);

    fn cost(&self, x: &[f64], ws: &mut Work) -> f64 {
        let mut c = Cost::default();
        self.residuals(x, ws, &mut c);
        c.0
    }

    fn normal<const W: usize>(&self, x: &[f64], ws: &mut Work) -> Normal<W> {
        let xs: [Dual<W>; W] = std::array::from_fn(|i| if i < x.len() { Dual::var(x[i], i) } else { Dual::c(0.0) });
        let mut n = Normal::default();
        self.residuals(&xs[..x.len()], ws, &mut n);
        n
    }
}

#[derive(Clone, Copy)]
pub enum Scale<'a> {
    /// The unknowns' characteristic sizes.
    Fixed(&'a [f64]),
    /// The inverse of the Jacobian's column norms, the largest seen (scipy's `x_scale="jac"`).
    Jac,
}

#[derive(Clone, Copy)]
pub struct Limits<'a> {
    pub lo: &'a [f64],
    pub hi: &'a [f64],
    pub scale: Scale<'a>,
    pub max_nfev: usize,
    pub ftol: f64,
    pub xtol: f64,
}

pub struct Solved {
    pub x: Vec<f64>,
    pub cost: f64,
}

const GTOL: f64 = 1e-8;

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
fn max_abs(a: impl Iterator<Item = f64>) -> f64 {
    a.fold(0.0, |m, v| m.max(v.abs()))
}

/// s^T A t
#[inline(always)]
fn form<const W: usize>(a: &[[f64; W]; W], s: &[f64; W], t: &[f64; W], n: usize) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        if s[i] != 0.0 {
            let mut r = 0.0;
            for j in 0..W {
                r += a[i][j] * t[j];
            }
            sum += s[i] * r;
        }
    }
    sum
}

/// (the smallest step along `s` that meets a bound, which unknowns meet it there: -1 the lower, 1 the upper).
fn step_to_bound<const W: usize>(x: &[f64; W], s: &[f64; W], lo: &[f64], hi: &[f64]) -> (f64, [i8; W]) {
    let n = lo.len();
    let mut steps = [f64::INFINITY; W];
    let mut least = f64::INFINITY;
    for i in 0..n {
        if s[i] != 0.0 {
            steps[i] = ((lo[i] - x[i]) / s[i]).max((hi[i] - x[i]) / s[i]);
            least = least.min(steps[i]);
        }
    }
    let mut hits = [0; W];
    for i in 0..n {
        if s[i] != 0.0 && steps[i] == least {
            hits[i] = if s[i] > 0.0 { 1 } else { -1 };
        }
    }
    (least, hits)
}

/// (t, value) of the least a t^2 + b t + c over [lo, hi].
fn least_quadratic(a: f64, b: f64, lo: f64, hi: f64, c: f64) -> (f64, f64) {
    let f = |t: f64| t * (a * t + b) + c;
    let mut best = (lo, f(lo));
    if f(hi) < best.1 {
        best = (hi, f(hi));
    }
    if a != 0.0 {
        let t = -0.5 * b / a;
        if lo < t && t < hi && f(t) < best.1 {
            best = (t, f(t));
        }
    }
    best
}

fn trust_radius(radius: f64, actual: f64, predicted: f64, step: f64, hit: bool) -> (f64, f64) {
    let ratio = if predicted > 0.0 {
        actual / predicted
    } else if predicted == 0.0 && actual == 0.0 {
        1.0
    } else {
        0.0
    };
    if ratio < 0.25 {
        (0.25 * step, ratio)
    } else if ratio > 0.75 && hit {
        (2.0 * radius, ratio)
    } else {
        (radius, ratio)
    }
}

fn done(actual: f64, cost: f64, step: f64, x: f64, ratio: f64, l: &Limits) -> bool {
    (actual < l.ftol * cost && ratio > 0.25) || step < l.xtol * (l.xtol + x)
}

/// `x` moved off its bounds: by `rstep` of them, or to the next number inside for 0.
fn inside(x: &mut [f64], lo: &[f64], hi: &[f64], rstep: f64) {
    for i in 0..lo.len() {
        let (l, h) = (lo[i], hi[i]);
        if rstep == 0.0 {
            if x[i] >= h {
                x[i] = h.next_down();
            } else if x[i] <= l {
                x[i] = l.next_up();
            }
        } else {
            let (dl, dh) = (x[i] - l, h - x[i]);
            let (tl, th) = (rstep * l.abs().max(1.0), rstep * h.abs().max(1.0));
            if h.is_finite() && dh <= dl.min(th) {
                x[i] = h - th;
            } else if l.is_finite() && dl <= dh.min(tl) {
                x[i] = l + tl;
            }
        }
        if x[i] < l || x[i] > h {
            x[i] = 0.5 * (l + h);
        }
    }
}

fn to_array<const W: usize>(v: &[f64]) -> [f64; W] {
    let mut a = [0.0; W];
    a[..v.len()].copy_from_slice(v);
    a
}

/// Trust region reflective (scipy's `trf`), bounds infinite where there are none.
pub fn trf<const W: usize>(p: &impl Problem, x0: &[f64], ws: &mut Work, l: Limits) -> Solved {
    let n = x0.len();
    let mut x: [f64; W] = to_array(x0);
    inside(&mut x[..n], l.lo, l.hi, 1e-10);
    let mut eq: Normal<W> = p.normal(&x[..n], ws);
    let mut cost = eq.cost;
    let mut nfev = 1;
    let mut inv = [1.0; W];
    match l.scale {
        Scale::Fixed(s) => (0..n).for_each(|i| inv[i] = 1.0 / s[i]),
        Scale::Jac => (0..n).for_each(|i| {
            let s = eq.a[i][i].sqrt();
            inv[i] = if s == 0.0 { 1.0 } else { s };
        }),
    }
    // Coleman and Li's scaling: the distance to the bound the gradient pushes an unknown toward, and its slope
    let near = |x: &[f64; W], g: &[f64; W]| {
        let (mut v, mut dv) = ([1.0; W], [0.0; W]);
        for i in 0..n {
            if g[i] < 0.0 && l.hi[i].is_finite() {
                (v[i], dv[i]) = (l.hi[i] - x[i], -1.0);
            } else if g[i] > 0.0 && l.lo[i].is_finite() {
                (v[i], dv[i]) = (x[i] - l.lo[i], 1.0);
            }
        }
        (v, dv)
    };
    let (v, dv) = near(&x, &eq.g);
    let mut radius = (0..n)
        .map(|i| {
            let vi = if dv[i] != 0.0 { v[i] * inv[i] } else { v[i] };
            (x[i] * inv[i]).powi(2) / vi
        })
        .sum::<f64>()
        .sqrt();
    if radius == 0.0 {
        radius = 1.0;
    }
    let mut alpha = 0.0;
    loop {
        let (mut v, dv) = near(&x, &eq.g);
        let g_norm = max_abs((0..n).map(|i| eq.g[i] * v[i]));
        if g_norm < GTOL || nfev >= l.max_nfev {
            break;
        }
        let (mut d, mut gh) = ([0.0; W], [0.0; W]);
        let mut a = [[0.0; W]; W];
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= inv[i];
            }
            d[i] = v[i].sqrt() / inv[i];
            gh[i] = d[i] * eq.g[i];
        }
        for i in 0..n {
            for j in 0..W {
                a[i][j] = d[i] * eq.a[i][j] * d[j];
            }
            a[i][i] += eq.g[i] * dv[i] / inv[i];
        }
        let eig = Eigen::new(&a, n);
        let mut suf = [0.0; W];
        eig.project(&gh, &mut suf);
        let theta = (1.0 - g_norm).max(0.995);
        let mut actual = -1.0;
        let mut stop = false;
        let mut x_new = x;
        while actual <= 0.0 && nfev < l.max_nfev {
            let ph;
            (ph, alpha) = trust_step(&eig, &suf, radius, alpha);
            let (step, step_h, predicted) = select_step(&x, &a, &gh, ph, &d, radius, &l, theta, n);
            x_new = std::array::from_fn(|i| x[i] + step[i]);
            inside(&mut x_new[..n], l.lo, l.hi, 0.0);
            let new = p.cost(&x_new[..n], ws);
            nfev += 1;
            let sh = norm(&step_h);
            if !new.is_finite() {
                radius = 0.25 * sh;
                continue;
            }
            actual = cost - new;
            let (r, ratio) = trust_radius(radius, actual, predicted, sh, sh > 0.95 * radius);
            stop = done(actual, cost, norm(&step), norm(&x), ratio, &l);
            if stop {
                break;
            }
            alpha *= radius / r;
            radius = r;
        }
        if actual > 0.0 {
            x = x_new;
            eq = p.normal(&x[..n], ws);
            cost = eq.cost;
            if let Scale::Jac = l.scale {
                (0..n).for_each(|i| inv[i] = inv[i].max(eq.a[i][i].sqrt()));
            }
        }
        if stop {
            break;
        }
    }
    Solved { x: x[..n].to_vec(), cost }
}

/// A solve's end, looked for again from close around it: the walls and soft minima bend within a tenth of a millimetre,
/// and a walk stops at such a fold where one that comes from beside it goes on. [`SHAKES`] walks, each started `near` to
/// eight times that, as a share of the unknowns' `sizes`, away; the best end of all is kept. Once, not until nothing changes: a hand
/// that is asked for more than its bones allow has a long flight of such folds down to quite another pose.
pub fn shaken<const W: usize>(p: &(impl Problem + Sync), from: Solved, hd: &Hand, sizes: &[f64], near: f64, l: Limits) -> Solved {
    let tries: Vec<Solved> = (0..SHAKES)
        .into_par_iter()
        .map_init(
            || hd.work(),
            |ws, k| {
                let mut rng = Rng::new([0, k as u64]);
                let share = near * 2f64.powi(k as i32 % 4);
                let x: Vec<f64> = (0..from.x.len())
                    .map(|i| (from.x[i] + rng.normal(0.0, share) * sizes[i]).clamp(l.lo[i], l.hi[i]))
                    .collect();
                trf::<W>(p, &x, ws, l)
            },
        )
        .collect();
    tries.into_iter().fold(from, |a, b| if b.cost < a.cost { b } else { a })
}

const SHAKES: usize = 12;

/// The step within `radius` of the quadratic model whose eigenvectors are `e` and whose gradient there is `suf`, and the
/// Levenberg-Marquardt parameter that makes it (More's iteration, started from the last one).
fn trust_step<const W: usize>(e: &Eigen<W>, suf: &[f64; W], radius: f64, start: f64) -> ([f64; W], f64) {
    let n = e.n;
    let (least, most) = (e.val[0], e.val[n - 1]);
    let full = least > 4e-15 * most;
    let back = |k: &dyn Fn(usize) -> f64| {
        let mut c = [0.0; W];
        (0..n).for_each(|i| c[i] = -suf[i] * k(i));
        let mut p = [0.0; W];
        e.compose(&c, &mut p);
        p
    };
    if full {
        let p = back(&|i| 1.0 / e.val[i]);
        if norm(&p) <= radius {
            return (p, 0.0);
        }
    }
    let phi = |alpha: f64| {
        let (mut s2, mut s3) = (0.0, 0.0);
        for i in 0..n {
            let q = e.val[i].max(0.0) + alpha;
            s2 += (suf[i] / q).powi(2);
            s3 += suf[i] * suf[i] / (q * q * q);
        }
        let len = s2.sqrt();
        (len - radius, -s3 / len)
    };
    let mut upper = norm(suf) / radius;
    let mut lower = 0.0;
    if full {
        let (f, df) = phi(0.0);
        lower = -f / df;
    }
    let guess = |lower: f64, upper: f64| (0.001 * upper).max((lower * upper).sqrt());
    let mut alpha = if !full && start == 0.0 { guess(lower, upper) } else { start };
    for _ in 0..10 {
        if alpha < lower || alpha > upper {
            alpha = guess(lower, upper);
        }
        let (f, df) = phi(alpha);
        if f < 0.0 {
            upper = alpha;
        }
        let ratio = f / df;
        lower = lower.max(alpha - ratio);
        alpha -= (f + radius) * ratio / radius;
        if f.abs() < 0.01 * radius {
            break;
        }
    }
    let mut p = back(&|i| 1.0 / (e.val[i].max(0.0) + alpha));
    let k = radius / norm(&p);
    p.iter_mut().for_each(|v| *v *= k);
    (p, alpha)
}

/// The best of the trust-region step cut at the bounds, its reflection off them and the steepest descent:
/// (the step, the same in the scaled unknowns, the reduction the model predicts).
#[allow(clippy::too_many_arguments)]
fn select_step<const W: usize>(
    x: &[f64; W],
    a: &[[f64; W]; W],
    gh: &[f64; W],
    mut ph: [f64; W],
    d: &[f64; W],
    radius: f64,
    l: &Limits,
    theta: f64,
    n: usize,
) -> ([f64; W], [f64; W], f64) {
    let model = |s: &[f64; W]| 0.5 * form(a, s, s, n) + dot(s, gh);
    let full = |s: &[f64; W]| std::array::from_fn::<f64, W, _>(|i| s[i] * d[i]);
    let mut p = full(&ph);
    if (0..n).all(|i| x[i] + p[i] >= l.lo[i] && x[i] + p[i] <= l.hi[i]) {
        let v = model(&ph);
        return (p, ph, -v);
    }
    let (stride, hits) = step_to_bound(x, &p, l.lo, l.hi);
    let mut rh: [f64; W] = std::array::from_fn(|i| if hits[i] != 0 { -ph[i] } else { ph[i] });
    let mut r = full(&rh);
    p.iter_mut().for_each(|v| *v *= stride);
    ph.iter_mut().for_each(|v| *v *= stride);
    let on: [f64; W] = std::array::from_fn(|i| x[i] + p[i]);
    let to_tr = {
        let (aa, b, c) = (dot(&rh, &rh), dot(&ph, &rh), (dot(&ph, &ph) - radius * radius).min(0.0));
        let q = -(b + (b * b - aa * c).sqrt().copysign(b));
        (q / aa).max(c / q)
    };
    let (to_bound, _) = step_to_bound(&on, &r, l.lo, l.hi);
    let rs = to_bound.min(to_tr);
    let (low, high) = if rs > 0.0 {
        ((1.0 - theta) * stride / rs, if rs == to_bound { theta * to_bound } else { to_tr })
    } else {
        (0.0, -1.0)
    };
    let mut r_value = f64::INFINITY;
    if low <= high {
        let qa = 0.5 * form(a, &rh, &rh, n);
        let qb = dot(gh, &rh) + form(a, &ph, &rh, n);
        let (t, v) = least_quadratic(qa, qb, low, high, model(&ph));
        r_value = v;
        (0..n).for_each(|i| rh[i] = rh[i] * t + ph[i]);
        r = full(&rh);
    }
    p.iter_mut().for_each(|v| *v *= theta);
    ph.iter_mut().for_each(|v| *v *= theta);
    let p_value = model(&ph);
    let mut ah: [f64; W] = std::array::from_fn(|i| -gh[i]);
    let mut ag = full(&ah);
    let to_tr = radius / norm(&ah);
    let (to_bound, _) = step_to_bound(x, &ag, l.lo, l.hi);
    let most = if to_bound < to_tr { theta * to_bound } else { to_tr };
    let (t, a_value) = least_quadratic(0.5 * form(a, &ah, &ah, n), dot(gh, &ah), 0.0, most, 0.0);
    ah.iter_mut().for_each(|v| *v *= t);
    ag.iter_mut().for_each(|v| *v *= t);
    if p_value < r_value && p_value < a_value {
        (p, ph, -p_value)
    } else if r_value < p_value && r_value < a_value {
        (r, rh, -r_value)
    } else {
        (ag, ah, -a_value)
    }
}

/// Dogleg steps in a box (scipy's `dogbox`).
pub fn dogbox<const W: usize>(p: &impl Problem, x0: &[f64], ws: &mut Work, l: Limits) -> Solved {
    let n = x0.len();
    let Scale::Fixed(scale) = l.scale else { unreachable!("dogbox is given its scales") };
    let mut x: [f64; W] = to_array(x0);
    let mut eq: Normal<W> = p.normal(&x[..n], ws);
    let mut cost = eq.cost;
    let mut nfev = 1;
    let mut radius = max_abs((0..n).map(|i| x[i] / scale[i]));
    if radius == 0.0 {
        radius = 1.0;
    }
    let mut on = [0i8; W];
    for i in 0..n {
        on[i] = if x[i] == l.hi[i] { 1 } else { -((x[i] == l.lo[i]) as i8) };
    }
    loop {
        let free: [bool; W] = std::array::from_fn(|i| i < n && !(on[i] as f64 * eq.g[i] < 0.0));
        let g: [f64; W] = std::array::from_fn(|i| if free[i] { eq.g[i] } else { 0.0 });
        if max_abs(g.iter().copied()) < GTOL || nfev >= l.max_nfev {
            break;
        }
        // Gauss-Newton on the free unknowns, in units of their scales
        let at: [usize; W] = {
            let mut it = (0..n).filter(|&i| free[i]);
            std::array::from_fn(|_| it.next().unwrap_or(usize::MAX))
        };
        let m = at.iter().filter(|&&i| i != usize::MAX).count();
        let (mut a, mut gs) = ([[0.0; W]; W], [0.0; W]);
        for r in 0..m {
            gs[r] = g[at[r]] * scale[at[r]];
            for c in 0..m {
                a[r][c] = eq.a[at[r]][at[c]] * scale[at[r]] * scale[at[c]];
            }
        }
        let eig = Eigen::new(&a, m);
        let (mut suf, mut q) = ([0.0; W], [0.0; W]);
        eig.project(&gs, &mut suf);
        let most = eig.val[m - 1];
        (0..m).for_each(|i| suf[i] = if eig.val[i] > 1e-15 * most { -suf[i] / eig.val[i] } else { 0.0 });
        eig.compose(&suf, &mut q);
        let mut newton = [0.0; W];
        (0..m).for_each(|r| newton[at[r]] = q[r] * scale[at[r]]);
        let (qa, qb) = (0.5 * form(&eq.a, &g, &g, n), -dot(&g, &g));

        let mut actual = -1.0;
        let mut stop = false;
        let (mut x_new, mut on_new) = (x, on);
        while actual <= 0.0 && nfev < l.max_nfev {
            let (mut lo, mut hi) = ([0.0; W], [0.0; W]);
            for i in (0..n).filter(|&i| free[i]) {
                lo[i] = (l.lo[i] - x[i]).max(-radius * scale[i]);
                hi[i] = (l.hi[i] - x[i]).min(radius * scale[i]);
            }
            let (step, hits, hit) = if (0..n).all(|i| newton[i] >= lo[i] && newton[i] <= hi[i]) {
                (newton, [0; W], false)
            } else {
                let down: [f64; W] = std::array::from_fn(|i| -g[i]);
                let (to, _) = step_to_bound(&[0.0; W], &down, &lo[..n], &hi[..n]);
                let t = least_quadratic(qa, qb, 0.0, to, 0.0).0;
                let cauchy: [f64; W] = std::array::from_fn(|i| -t * g[i]);
                let diff: [f64; W] = std::array::from_fn(|i| newton[i] - cauchy[i]);
                let (k, met) = step_to_bound(&cauchy, &diff, &lo[..n], &hi[..n]);
                let (mut hits, mut hit) = ([0i8; W], false);
                for i in (0..n).filter(|&i| free[i]) {
                    let r = radius * scale[i];
                    if met[i] < 0 {
                        hits[i] = -((lo[i] == l.lo[i] - x[i]) as i8);
                        hit |= lo[i] == -r;
                    } else if met[i] > 0 {
                        hits[i] = (hi[i] == l.hi[i] - x[i]) as i8;
                        hit |= hi[i] == r;
                    }
                }
                (std::array::from_fn(|i| cauchy[i] + k * diff[i]), hits, hit)
            };
            let predicted = -(0.5 * form(&eq.a, &step, &step, n) + dot(&step, &g));
            for i in 0..n {
                x_new[i] = (x[i] + step[i]).clamp(l.lo[i], l.hi[i]);
            }
            let new = p.cost(&x_new[..n], ws);
            nfev += 1;
            let sh = max_abs((0..n).map(|i| step[i] / scale[i]));
            if !new.is_finite() {
                radius = 0.25 * sh;
                continue;
            }
            actual = cost - new;
            let ratio;
            (radius, ratio) = trust_radius(radius, actual, predicted, sh, hit);
            for i in (0..n).filter(|&i| free[i]) {
                on_new[i] = hits[i];
            }
            stop = done(actual, cost, norm(&step), norm(&x), ratio, &l);
            if stop {
                break;
            }
        }
        if actual > 0.0 {
            on = on_new;
            x = x_new;
            for i in 0..n {
                match on[i] {
                    -1 => x[i] = l.lo[i],
                    1 => x[i] = l.hi[i],
                    _ => {}
                }
            }
            eq = p.normal(&x[..n], ws);
            cost = eq.cost;
        }
        if stop {
            break;
        }
    }
    Solved { x: x[..n].to_vec(), cost }
}

// ---------------------------------------------------------------- symmetric eigenvectors
/// The eigenvalues (ascending) and eigenvectors (columns of `vec`) of a symmetric matrix: Householder's
/// tridiagonal form, then QL with implicit shifts (the EISPACK pair tred2 / tql2).
struct Eigen<const W: usize> {
    n: usize,
    val: [f64; W],
    /// `vec[k]` is eigenvector number k.
    vec: [[f64; W]; W],
}

impl<const W: usize> Eigen<W> {
    fn new(a: &[[f64; W]; W], n: usize) -> Self {
        let mut v = *a;
        let (mut d, mut e) = ([0.0; W], [0.0; W]);
        tridiagonal(&mut v, &mut d, &mut e, n);
        let mut t = [[0.0; W]; W]; // rows are vectors: the rotations then run along memory
        for i in 0..n {
            for j in 0..n {
                t[j][i] = v[i][j];
            }
        }
        ql(&mut t, &mut d, &mut e, n);
        Eigen { n, val: d, vec: t }
    }

    /// V^T g
    fn project(&self, g: &[f64; W], out: &mut [f64; W]) {
        for k in 0..self.n {
            out[k] = dot(&self.vec[k], g);
        }
    }

    /// V c
    fn compose(&self, c: &[f64; W], out: &mut [f64; W]) {
        for k in 0..self.n {
            for i in 0..W {
                out[i] += self.vec[k][i] * c[k];
            }
        }
    }
}

fn tridiagonal<const W: usize>(v: &mut [[f64; W]; W], d: &mut [f64; W], e: &mut [f64; W], n: usize) {
    d[..n].copy_from_slice(&v[n - 1][..n]);
    for i in (1..n).rev() {
        let scale: f64 = d[..i].iter().map(|x| x.abs()).sum();
        let mut h = 0.0;
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[i - 1][j];
                v[i][j] = 0.0;
                v[j][i] = 0.0;
            }
        } else {
            for x in &mut d[..i] {
                *x /= scale;
                h += *x * *x;
            }
            let f = d[i - 1];
            let g = if f > 0.0 { -h.sqrt() } else { h.sqrt() };
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            e[..i].fill(0.0);
            for j in 0..i {
                let f = d[j];
                v[j][i] = f;
                let mut g = e[j] + v[j][j] * f;
                for k in j + 1..i {
                    g += v[k][j] * d[k];
                    e[k] += v[k][j] * f;
                }
                e[j] = g;
            }
            let mut f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                let (f, g) = (d[j], e[j]);
                for k in j..i {
                    v[k][j] -= f * e[k] + g * d[k];
                }
                d[j] = v[i - 1][j];
                v[i][j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..n - 1 {
        v[n - 1][i] = v[i][i];
        v[i][i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k][i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0;
                for k in 0..=i {
                    g += v[k][i + 1] * v[k][j];
                }
                for k in 0..=i {
                    v[k][j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k][i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[n - 1][j];
        v[n - 1][j] = 0.0;
    }
    v[n - 1][n - 1] = 1.0;
    e[0] = 0.0;
}

fn ql<const W: usize>(v: &mut [[f64; W]; W], d: &mut [f64; W], e: &mut [f64; W], n: usize) {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let (mut f, mut tst) = (0.0f64, 0.0f64);
    for l in 0..n {
        tst = tst.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 && e[m].abs() > f64::EPSILON * tst {
            m += 1;
        }
        if m > l {
            for _ in 0..60 {
                let g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let r = p.hypot(1.0).copysign(p);
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let h = g - d[l];
                for x in &mut d[l + 2..n] {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let (mut c, mut c2, mut c3) = (1.0, 1.0, 1.0);
                let el1 = e[l + 1];
                let (mut s, mut s2) = (0.0, 0.0);
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    let g = c * e[i];
                    let h = c * p;
                    let r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    let (a, b) = v.split_at_mut(i + 1);
                    let (a, b) = (&mut a[i], &mut b[0]);
                    for k in 0..W {
                        let h = b[k];
                        b[k] = s * a[k] + c * h;
                        a[k] = c * a[k] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= f64::EPSILON * tst {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    for i in 0..n {
        let k = (i..n).min_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
        if k != i {
            d.swap(i, k);
            v.swap(i, k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigenvectors_rebuild_the_matrix() {
        const W: usize = 12;
        let n = 11;
        let mut rng = mk_base::rng::Rng::new(3u64);
        let mut a = [[0.0; W]; W];
        for _ in 0..7 {
            // rank 7 of 11: the flat directions a grip's placement can have
            let r: [f64; W] = std::array::from_fn(|i| if i < n { rng.standard_normal() * 10f64.powi(i as i32 % 4) } else { 0.0 });
            for i in 0..n {
                for j in 0..n {
                    a[i][j] += r[i] * r[j];
                }
            }
        }
        let e = Eigen::new(&a, n);
        let big = e.val[n - 1];
        for i in 0..n {
            for j in 0..n {
                let back: f64 = (0..n).map(|k| e.val[k] * e.vec[k][i] * e.vec[k][j]).sum();
                assert!((back - a[i][j]).abs() < 1e-13 * big, "{i} {j}: {back} {}", a[i][j]);
                let unit = dot(&e.vec[i], &e.vec[j]) - (i == j) as i32 as f64;
                assert!(unit.abs() < 1e-13);
            }
        }
        assert!(e.val.windows(2).take(n - 1).all(|w| w[0] <= w[1]));
        assert!(e.val[3].abs() < 1e-13 * big && e.val[4] > 0.0);
    }
}
