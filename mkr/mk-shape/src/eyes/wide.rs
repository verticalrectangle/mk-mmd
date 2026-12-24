//! Eight numbers at a time: plain arrays whose loops the compiler turns into vector instructions, and [`fast!`], which
//! compiles a function twice, for any processor and for one with AVX2, and picks at the call.
use std::ops::{Add, Mul, Sub};

use glam::Vec3;

pub const N: usize = 8;

#[derive(Clone, Copy, Debug)]
#[repr(align(32))]
pub struct F8(pub [f32; N]);

impl F8 {
    #[inline(always)]
    pub fn all(v: f32) -> F8 {
        F8([v; N])
    }
    #[inline(always)]
    pub fn of(f: impl Fn(usize) -> f32) -> F8 {
        let mut o = [0.0; N];
        for (i, o) in o.iter_mut().enumerate() {
            *o = f(i);
        }
        F8(o)
    }
    #[inline(always)]
    pub fn min(self, o: F8) -> F8 {
        F8::of(|i| if self.0[i] < o.0[i] { self.0[i] } else { o.0[i] })
    }
    #[inline(always)]
    pub fn max(self, o: F8) -> F8 {
        F8::of(|i| if self.0[i] > o.0[i] { self.0[i] } else { o.0[i] })
    }
    /// 1 / x, and 0 for 0.
    #[inline(always)]
    pub fn recip_or_zero(self) -> F8 {
        F8::of(|i| if self.0[i] != 0.0 { 1.0 / self.0[i] } else { 0.0 })
    }
    /// Bit i: x[i] <= o[i].
    #[inline(always)]
    pub fn le(self, o: F8) -> u32 {
        let mut m = 0;
        for i in 0..N {
            m |= ((self.0[i] <= o.0[i]) as u32) << i;
        }
        m
    }
}

macro_rules! op {
    ($t:ident, $f:ident, $o:tt) => {
        impl $t for F8 {
            type Output = F8;
            #[inline(always)]
            fn $f(self, b: F8) -> F8 {
                F8::of(|i| self.0[i] $o b.0[i])
            }
        }
    };
}
op!(Add, add, +);
op!(Sub, sub, -);
op!(Mul, mul, *);

/// Eight points or vectors.
#[derive(Clone, Copy, Debug)]
pub struct V8 {
    pub x: F8,
    pub y: F8,
    pub z: F8,
}

impl V8 {
    #[inline(always)]
    pub fn all(v: Vec3) -> V8 {
        V8 { x: F8::all(v.x), y: F8::all(v.y), z: F8::all(v.z) }
    }
    #[inline(always)]
    pub fn get(&self, i: usize) -> Vec3 {
        Vec3::new(self.x.0[i], self.y.0[i], self.z.0[i])
    }
    #[inline(always)]
    pub fn set(&mut self, i: usize, v: Vec3) {
        (self.x.0[i], self.y.0[i], self.z.0[i]) = (v.x, v.y, v.z);
    }
    #[inline(always)]
    pub fn dot(self, o: V8) -> F8 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline(always)]
    pub fn cross(self, o: V8) -> V8 {
        V8 { x: self.y * o.z - self.z * o.y, y: self.z * o.x - self.x * o.z, z: self.x * o.y - self.y * o.x }
    }
    #[inline(always)]
    pub fn scale(self, k: F8) -> V8 {
        V8 { x: self.x * k, y: self.y * k, z: self.z * k }
    }
}
impl Add for V8 {
    type Output = V8;
    #[inline(always)]
    fn add(self, o: V8) -> V8 {
        V8 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
}
impl Sub for V8 {
    type Output = V8;
    #[inline(always)]
    fn sub(self, o: V8) -> V8 {
        V8 { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z }
    }
}

/// Compiles a function for any processor and once more for AVX2 with fused multiply-add, and calls the one this
/// processor can run.
macro_rules! fast {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn plain($($a: $t),*) $(-> $r)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                fn wide($($a: $t),*) $(-> $r)? {
                    plain($($a),*)
                }
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: the processor has the two features `wide` is compiled for, asked just above.
                    return unsafe { wide($($a),*) };
                }
            }
            plain($($a),*)
        }
    };
}
pub(crate) use fast;
