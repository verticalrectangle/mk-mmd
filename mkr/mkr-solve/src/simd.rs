//! Four 64-bit floats, or eight 32-bit ones, side by side in one AVX2 register.
//!
//! Every function here is `inline(always)` and safe only inside code compiled for AVX2 and FMA ([`check`] is asked
//! before any is entered): the caller's features are what it is compiled with once inlined.

use std::arch::x86_64::*;
use std::mem::transmute;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use anyhow::{Result, ensure};

pub const W: usize = 4;

/// The solvers' vector code needs a processor with AVX2 and FMA (Intel's since 2013, AMD's since 2015).
pub fn check() -> Result<()> {
    ensure!(
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        "the hair, cord and strap solvers need a processor with AVX2 and FMA"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(32))]
pub struct F(pub [f64; W]);

/// A vector of three, four of them side by side.
pub type P = [F; 3];

/// Which lanes a comparison holds in: all bits or none.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct Mask([u64; W]);

/// Eight 32-bit floats side by side, as two halves of four.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct G(pub [f32; 8]);

// SAFETY (every `unsafe` below): F and Mask are 32 bytes, aligned to 32, any bits valid, as __m256d is; G likewise as
// __m256. The intrinsics touch no memory and need AVX2 and FMA, which every caller has asked for (`check`).
macro_rules! f {
    ($e:expr) => {
        unsafe { transmute::<__m256d, F>($e) }
    };
}
macro_rules! g {
    ($e:expr) => {
        unsafe { transmute::<__m256, G>($e) }
    };
}
macro_rules! m {
    ($e:expr) => {
        unsafe { transmute::<__m256d, Mask>($e) }
    };
}
#[inline(always)]
fn d(v: F) -> __m256d {
    unsafe { transmute(v) }
}
#[inline(always)]
fn dm(v: Mask) -> __m256d {
    unsafe { transmute(v) }
}
#[inline(always)]
fn s(v: G) -> __m256 {
    unsafe { transmute(v) }
}

macro_rules! op {
    ($t:ident $f:ident $wide:ident $slim:ident) => {
        impl $t for F {
            type Output = F;
            #[inline(always)]
            fn $f(self, o: F) -> F {
                f!($wide(d(self), d(o)))
            }
        }
        impl $t<f64> for F {
            type Output = F;
            #[inline(always)]
            fn $f(self, o: f64) -> F {
                f!($wide(d(self), _mm256_set1_pd(o)))
            }
        }
        impl $t for G {
            type Output = G;
            #[inline(always)]
            fn $f(self, o: G) -> G {
                g!($slim(s(self), s(o)))
            }
        }
    };
}
op!(Add add _mm256_add_pd _mm256_add_ps);
op!(Sub sub _mm256_sub_pd _mm256_sub_ps);
op!(Mul mul _mm256_mul_pd _mm256_mul_ps);
op!(Div div _mm256_div_pd _mm256_div_ps);

impl Neg for F {
    type Output = F;
    #[inline(always)]
    fn neg(self) -> F {
        f!(_mm256_xor_pd(d(self), _mm256_set1_pd(-0.0)))
    }
}
impl AddAssign for F {
    #[inline(always)]
    fn add_assign(&mut self, o: F) {
        *self = *self + o;
    }
}
impl SubAssign for F {
    #[inline(always)]
    fn sub_assign(&mut self, o: F) {
        *self = *self - o;
    }
}

impl Mask {
    /// The lanes as bits.
    #[inline(always)]
    pub fn bits(self) -> u32 {
        unsafe { _mm256_movemask_pd(dm(self)) as u32 }
    }
    #[inline(always)]
    pub fn and(self, o: Mask) -> Mask {
        m!(_mm256_and_pd(dm(self), dm(o)))
    }
    /// `a` in the lanes that hold, `b` in the others.
    #[inline(always)]
    pub fn pick(self, a: F, b: F) -> F {
        f!(_mm256_blendv_pd(d(b), d(a), dm(self)))
    }
    #[inline(always)]
    pub fn pick3(self, a: P, b: P) -> P {
        [self.pick(a[0], b[0]), self.pick(a[1], b[1]), self.pick(a[2], b[2])]
    }
}

impl F {
    pub const ZERO: F = F([0.0; W]);
    pub const ONE: F = F([1.0; W]);

    #[inline(always)]
    pub fn all(v: f64) -> F {
        f!(_mm256_set1_pd(v))
    }
    /// `self * a + b`, rounded once.
    #[inline(always)]
    pub fn mul_add(self, a: F, b: F) -> F {
        f!(_mm256_fmadd_pd(d(self), d(a), d(b)))
    }
    /// `b - self * a`, rounded once.
    #[inline(always)]
    pub fn off(self, a: F, b: F) -> F {
        f!(_mm256_fnmadd_pd(d(self), d(a), d(b)))
    }
    /// Lane `K` in every lane.
    #[inline(always)]
    pub fn spread<const K: i32>(self) -> F {
        f!(match K {
            0 => _mm256_permute4x64_pd::<0x00>(d(self)),
            1 => _mm256_permute4x64_pd::<0x55>(d(self)),
            2 => _mm256_permute4x64_pd::<0xaa>(d(self)),
            _ => _mm256_permute4x64_pd::<0xff>(d(self)),
        })
    }
    #[inline(always)]
    pub fn sqrt(self) -> F {
        f!(_mm256_sqrt_pd(d(self)))
    }
    /// The greater; `o` where either is no number.
    #[inline(always)]
    pub fn max(self, o: F) -> F {
        f!(_mm256_max_pd(d(self), d(o)))
    }
    #[inline(always)]
    pub fn min(self, o: F) -> F {
        f!(_mm256_min_pd(d(self), d(o)))
    }
    #[inline(always)]
    pub fn lt(self, o: F) -> Mask {
        m!(_mm256_cmp_pd::<_CMP_LT_OQ>(d(self), d(o)))
    }
    /// The least lane.
    #[inline(always)]
    pub fn least(self) -> f64 {
        unsafe {
            let a = _mm_min_pd(_mm256_castpd256_pd128(d(self)), _mm256_extractf128_pd::<1>(d(self)));
            _mm_cvtsd_f64(_mm_min_sd(a, _mm_unpackhi_pd(a, a)))
        }
    }
    /// The greatest lane.
    #[inline(always)]
    pub fn most(self) -> f64 {
        -(-self).least()
    }

    /// e^x for |x| under 700, to a rounding or two.
    #[inline(always)]
    pub fn exp(self) -> F {
        let magic = F::all(6755399441055744.0); // 1.5 * 2^52: adding it leaves the nearest integer in the low bits
        let m = self.mul_add(F::all(std::f64::consts::LOG2_E), magic);
        let n = m - magic;
        let r = n.off(F::all(6.93147180369123816490e-01), self);
        let r = n.off(F::all(1.90821492927058770002e-10), r);
        const C: [f64; 14] = [
            1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0, 1.0 / 40320.0,
            1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0, 1.0 / 479001600.0, 1.0 / 6227020800.0,
        ];
        let r2 = r * r;
        let r4 = r2 * r2;
        let two = |i: usize| r.mul_add(F::all(C[i + 1]), F::all(C[i]));
        let four = |i: usize| r2.mul_add(two(i + 2), two(i));
        let p = r4.mul_add(r4.mul_add(r4.mul_add(two(12), four(8)), four(4)), four(0));
        f!({
            let e = _mm256_add_epi64(_mm256_castpd_si256(d(m)), _mm256_set1_epi64x(1023));
            _mm256_mul_pd(d(p), _mm256_castsi256_pd(_mm256_slli_epi64::<52>(e)))
        })
    }

    /// The natural logarithm of positive numbers, to a rounding or two.
    #[inline(always)]
    pub fn ln(self) -> F {
        const HALF: i64 = 0x3fe6a09e667f3bcd; // the bits of root one half: m below lies from there to root two
        let (k, m) = unsafe {
            let as_f = |v: __m256i| transmute::<__m256d, F>(_mm256_castsi256_pd(v));
            let x = _mm256_add_epi64(_mm256_castpd_si256(d(self)), _mm256_set1_epi64x(0x3ff0000000000000 - HALF));
            let k = _mm256_or_si256(_mm256_srli_epi64::<52>(x), _mm256_set1_epi64x(0x4330000000000000));
            let m = _mm256_add_epi64(_mm256_and_si256(x, _mm256_set1_epi64x(0x000fffffffffffff)), _mm256_set1_epi64x(HALF));
            (as_f(k) - (4503599627370496.0 + 1023.0), as_f(m))
        };
        const C: [f64; 7] = [
            6.666666666666735130e-01, 3.999999999940941908e-01, 2.857142874366239149e-01, 2.222219843214978396e-01,
            1.818357216161805012e-01, 1.531383769920937332e-01, 1.479819860511658591e-01,
        ];
        let f = m - 1.0;
        let s = f / (f + 2.0);
        let z = s * s;
        let mut p = F::all(C[6]);
        for i in (0..6).rev() {
            p = p.mul_add(z, F::all(C[i]));
        }
        let half = f * f * 0.5;
        let low = s.mul_add(half + p * z, k * 1.90821492927058770002e-10);
        k * 6.93147180369123816490e-01 - ((half - low) - f)
    }

    /// cos x for |x| below a million, to a few roundings of 1.
    #[inline(always)]
    pub fn cos(self) -> F {
        let magic = F::all(6755399441055744.0);
        let m = self.mul_add(F::all(std::f64::consts::FRAC_1_PI), magic);
        let n = m - magic;
        // pi in three parts, the first two short enough to multiply exactly
        let r = n.off(F::all(3.141592651605606), self);
        let r = n.off(F::all(1.9841871583270443e-9), r);
        let r = n.off(F::all(1.034036596358821e-18), r);
        const C: [f64; 12] = [
            1.0, -0.5, 1.0 / 24.0, -1.0 / 720.0, 1.0 / 40320.0, -1.0 / 3628800.0, 1.0 / 479001600.0,
            -1.0 / 87178291200.0, 1.0 / 20922789888000.0, -1.0 / 6402373705728000.0, 1.0 / 2432902008176640000.0,
            -1.0 / 1124000727777607680000.0,
        ];
        let q = r * r;
        let q2 = q * q;
        let q4 = q2 * q2;
        let two = |i: usize| q.mul_add(F::all(C[i + 1]), F::all(C[i]));
        let four = |i: usize| q2.mul_add(two(i + 2), two(i));
        let p = q4.mul_add(q4.mul_add(four(8), four(4)), four(0));
        // odd turns of pi change the sign
        f!(_mm256_xor_pd(d(p), _mm256_castsi256_pd(_mm256_slli_epi64::<63>(_mm256_castpd_si256(d(m))))))
    }
}

impl G {
    pub const ZERO: G = G([0.0; 8]);

    #[inline(always)]
    pub fn all(v: f32) -> G {
        g!(_mm256_set1_ps(v))
    }
    /// The four of `a`, twice.
    #[inline(always)]
    pub fn twice(a: F) -> G {
        g!({
            let h = _mm256_cvtpd_ps(d(a));
            _mm256_set_m128(h, h)
        })
    }
    /// `a` in the first half, `b` in the second.
    #[inline(always)]
    pub fn of(a: F, b: F) -> G {
        g!(_mm256_set_m128(_mm256_cvtpd_ps(d(b)), _mm256_cvtpd_ps(d(a))))
    }
    /// The first halves of `a` and `b`.
    #[inline(always)]
    pub fn firsts(a: G, b: G) -> G {
        g!(_mm256_permute2f128_ps::<0x20>(s(a), s(b)))
    }
    /// The second halves of `a` and `b`.
    #[inline(always)]
    pub fn seconds(a: G, b: G) -> G {
        g!(_mm256_permute2f128_ps::<0x31>(s(a), s(b)))
    }
    /// Number `K` of each half, all over that half.
    #[inline(always)]
    pub fn spread<const K: i32>(self) -> G {
        g!(match K {
            0 => _mm256_permute_ps::<0x00>(s(self)),
            1 => _mm256_permute_ps::<0x55>(s(self)),
            2 => _mm256_permute_ps::<0xaa>(s(self)),
            _ => _mm256_permute_ps::<0xff>(s(self)),
        })
    }
    #[inline(always)]
    pub fn mul_add(self, a: G, b: G) -> G {
        g!(_mm256_fmadd_ps(s(self), s(a), s(b)))
    }
    #[inline(always)]
    pub fn off(self, a: G, b: G) -> G {
        g!(_mm256_fnmadd_ps(s(self), s(a), s(b)))
    }
    #[inline(always)]
    pub fn sqrt(self) -> G {
        g!(_mm256_sqrt_ps(s(self)))
    }
    #[inline(always)]
    pub fn max(self, o: G) -> G {
        g!(_mm256_max_ps(s(self), s(o)))
    }
    #[inline(always)]
    pub fn min(self, o: G) -> G {
        g!(_mm256_min_ps(s(self), s(o)))
    }
    /// The two halves' sum.
    #[inline(always)]
    pub fn halves(self) -> F {
        f!(_mm256_cvtps_pd(_mm_add_ps(_mm256_castps256_ps128(s(self)), _mm256_extractf128_ps::<1>(s(self)))))
    }
    /// e^x for |x| under 85, to 2e-7 of itself.
    #[inline(always)]
    pub fn exp(self) -> G {
        let magic = G::all(12582912.0); // 1.5 * 2^23
        let m = self.mul_add(G::all(std::f32::consts::LOG2_E), magic);
        let n = m - magic;
        let r = n.off(G::all(-2.12194440e-4), n.off(G::all(0.693359375), self));
        let c = |v: f32| G::all(v);
        let r2 = r * r;
        let two = |a: f32, b: f32| r.mul_add(c(b), c(a));
        let p = r2.mul_add(r2.mul_add(r2.mul_add(c(1.0 / 720.0), two(1.0 / 24.0, 1.0 / 120.0)), two(0.5, 1.0 / 6.0)), two(1.0, 1.0));
        g!({
            let e = _mm256_add_epi32(_mm256_castps_si256(s(m)), _mm256_set1_epi32(127));
            _mm256_mul_ps(s(p), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)))
        })
    }
}

/// Rows to columns.
#[inline(always)]
pub fn transposed(a: [F; 4]) -> [F; 4] {
    unsafe {
        let (a, b, c, e) = (d(a[0]), d(a[1]), d(a[2]), d(a[3]));
        let (p, q) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
        let (r, s) = (_mm256_unpacklo_pd(c, e), _mm256_unpackhi_pd(c, e));
        transmute::<[__m256d; 4], [F; 4]>([
            _mm256_permute2f128_pd::<0x20>(p, r),
            _mm256_permute2f128_pd::<0x20>(q, s),
            _mm256_permute2f128_pd::<0x31>(p, r),
            _mm256_permute2f128_pd::<0x31>(q, s),
        ])
    }
}

#[inline(always)]
pub fn dot(a: P, b: P) -> F {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}
#[inline(always)]
pub fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
pub fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
pub fn mul(a: P, s: F) -> P {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
pub fn all3(v: [f64; 3]) -> P {
    v.map(F::all)
}
/// Lane `i`.
#[inline(always)]
pub fn lane(a: &P, i: usize) -> [f64; 3] {
    [a[0].0[i], a[1].0[i], a[2].0[i]]
}
#[inline(always)]
pub fn set_lane(a: &mut P, i: usize, v: [f64; 3]) {
    a[0].0[i] = v[0];
    a[1].0[i] = v[1];
    a[2].0[i] = v[2];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_and_cos_are_the_library_s() {
        check().unwrap();
        for i in 0..4000 {
            let x = -(i as f64) * 0.0091;
            let e = F::all(x).exp().0[0];
            assert!((e / x.exp() - 1.0).abs() < 5e-16, "exp({x}) = {e}");
            let l = F::all(e * 3.0 + 1e-9).ln().0[1];
            assert!((l - (e * 3.0 + 1e-9).ln()).abs() < 3e-16 * l.abs().max(1.0), "ln = {l}");
            let e = G::all(x as f32).exp().0[5];
            assert!((e / (x as f32).exp() - 1.0).abs() < 4e-7, "exp({x}) = {e} in 32 bits");
            let y = (i as f64 - 2000.0) * 3.777;
            let c = F::all(y).cos().0[2];
            assert!((c - y.cos()).abs() < 1e-14 + 1e-16 * y.abs(), "cos({y}) = {c}, not {}", y.cos());
        }
    }
}
