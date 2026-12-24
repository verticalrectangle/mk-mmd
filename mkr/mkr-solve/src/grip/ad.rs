//! Numbers that carry their derivatives. A grip's residuals are written once, over [`Num`]: run on `f64` they give the
//! cost, run on [`Dual`] the same lines give every residual's gradient too, exact to rounding, where the solver used to
//! run the whole hand once more per unknown to difference it.

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

pub trait Num:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
{
    /// Whether this number carries derivatives (loops that only make them are skipped when not).
    const DIFF: bool;
    fn c(v: f64) -> Self;
    fn v(self) -> f64;
    /// The number `v` whose derivatives are this one's times `d`.
    fn chain(self, v: f64, d: f64) -> Self;
    /// self + o * k
    fn add_scaled(&mut self, o: &Self, k: f64);
    /// Only the derivatives of `o`, times `k`, added to this one's; the value stays.
    fn lean(&mut self, o: &Self, k: f64);
    /// The same derivatives at the value `v`.
    fn set(self, v: f64) -> Self;

    #[inline(always)]
    fn sq(self) -> Self {
        let v = self.v();
        self.chain(v * v, 2.0 * v)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        let r = self.v().sqrt();
        self.chain(r, 0.5 / r.max(1e-150))
    }
    #[inline(always)]
    fn recip(self) -> Self {
        let r = 1.0 / self.v();
        self.chain(r, -r * r)
    }
    #[inline(always)]
    fn over(self, o: Self) -> Self {
        self * o.recip()
    }
    #[inline(always)]
    fn abs(self) -> Self {
        if self.v() < 0.0 { -self } else { self }
    }
    /// max(0, self)
    #[inline(always)]
    fn hinge(self) -> Self {
        if self.v() > 0.0 { self } else { Self::c(0.0) }
    }
    #[inline(always)]
    fn at_least(self, lo: f64) -> Self {
        if self.v() < lo { Self::c(lo) } else { self }
    }
    #[inline(always)]
    fn clip(self, lo: f64, hi: f64) -> Self {
        let v = self.v();
        if v < lo {
            Self::c(lo)
        } else if v > hi {
            Self::c(hi)
        } else {
            self
        }
    }
    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.v().sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }
    /// Degrees of the angle whose cosine this is (clipped to a cosine).
    #[inline(always)]
    fn acos_deg(self) -> Self {
        let v = self.v().clamp(-1.0, 1.0);
        self.chain(v.acos().to_degrees(), (-1.0 / (1.0 - v * v).max(1e-14).sqrt()).to_degrees())
    }
    #[inline(always)]
    fn asin_deg(self) -> Self {
        let v = self.v().clamp(-1.0, 1.0);
        self.chain(v.asin().to_degrees(), (1.0 / (1.0 - v * v).max(1e-14).sqrt()).to_degrees())
    }
    /// atan2(self, x) in radians.
    #[inline(always)]
    fn atan2(self, x: Self) -> Self {
        let (yv, xv) = (self.v(), x.v());
        let n = (xv * xv + yv * yv).max(1e-300);
        let mut out = self.chain(yv.atan2(xv), xv / n);
        out.lean(&x, -yv / n);
        out
    }
}

impl Num for f64 {
    const DIFF: bool = false;
    #[inline(always)]
    fn c(v: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn v(self) -> f64 {
        self
    }
    #[inline(always)]
    fn chain(self, v: f64, _: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn add_scaled(&mut self, o: &f64, k: f64) {
        *self += o * k;
    }
    #[inline(always)]
    fn lean(&mut self, _: &f64, _: f64) {}
    #[inline(always)]
    fn set(self, v: f64) -> f64 {
        v
    }
}

/// A value and its derivatives by `W` unknowns.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Dual<const W: usize> {
    pub v: f64,
    pub d: [f64; W],
}

impl<const W: usize> Dual<W> {
    /// Unknown number `i` at the value `v`.
    pub fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; W];
        d[i] = 1.0;
        Dual { v, d }
    }
}

impl<const W: usize> Num for Dual<W> {
    const DIFF: bool = true;
    #[inline(always)]
    fn c(v: f64) -> Self {
        Dual { v, d: [0.0; W] }
    }
    #[inline(always)]
    fn v(self) -> f64 {
        self.v
    }
    #[inline(always)]
    fn chain(mut self, v: f64, k: f64) -> Self {
        self.v = v;
        for d in &mut self.d {
            *d *= k;
        }
        self
    }
    #[inline(always)]
    fn add_scaled(&mut self, o: &Self, k: f64) {
        self.v += o.v * k;
        for i in 0..W {
            self.d[i] += o.d[i] * k;
        }
    }
    #[inline(always)]
    fn lean(&mut self, o: &Self, k: f64) {
        for i in 0..W {
            self.d[i] += o.d[i] * k;
        }
    }
    #[inline(always)]
    fn set(mut self, v: f64) -> Self {
        self.v = v;
        self
    }
}

impl<const W: usize> Add for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn add(mut self, o: Self) -> Self {
        self += o;
        self
    }
}
impl<const W: usize> AddAssign for Dual<W> {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        self.v += o.v;
        for i in 0..W {
            self.d[i] += o.d[i];
        }
    }
}
impl<const W: usize> Sub for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn sub(mut self, o: Self) -> Self {
        self.v -= o.v;
        for i in 0..W {
            self.d[i] -= o.d[i];
        }
        self
    }
}
impl<const W: usize> Mul for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn mul(mut self, o: Self) -> Self {
        for i in 0..W {
            self.d[i] = self.d[i] * o.v + o.d[i] * self.v;
        }
        self.v *= o.v;
        self
    }
}
impl<const W: usize> Neg for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let v = -self.v;
        self.chain(v, -1.0)
    }
}
impl<const W: usize> Add<f64> for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn add(mut self, o: f64) -> Self {
        self.v += o;
        self
    }
}
impl<const W: usize> Sub<f64> for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn sub(mut self, o: f64) -> Self {
        self.v -= o;
        self
    }
}
impl<const W: usize> Mul<f64> for Dual<W> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: f64) -> Self {
        let v = self.v * o;
        self.chain(v, o)
    }
}

// ---------------------------------------------------------------- vectors and matrices over them
#[derive(Clone, Copy, Debug)]
pub struct V3<S> {
    pub x: S,
    pub y: S,
    pub z: S,
}

/// A 3x3 matrix by its columns.
#[derive(Clone, Copy, Debug)]
pub struct M3<S> {
    pub x: V3<S>,
    pub y: V3<S>,
    pub z: V3<S>,
}

impl<S: Num> V3<S> {
    #[inline(always)]
    pub fn new(x: S, y: S, z: S) -> Self {
        V3 { x, y, z }
    }
    #[inline(always)]
    pub fn c(v: glam::DVec3) -> Self {
        V3 { x: S::c(v.x), y: S::c(v.y), z: S::c(v.z) }
    }
    #[inline(always)]
    pub fn v(&self) -> glam::DVec3 {
        glam::DVec3::new(self.x.v(), self.y.v(), self.z.v())
    }
    #[inline(always)]
    pub fn dot(&self, o: &Self) -> S {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline(always)]
    pub fn dotc(&self, o: glam::DVec3) -> S {
        let mut s = self.x * o.x;
        s.add_scaled(&self.y, o.y);
        s.add_scaled(&self.z, o.z);
        s
    }
    #[inline(always)]
    pub fn cross(&self, o: &Self) -> Self {
        V3 {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }
    #[inline(always)]
    pub fn scale(&self, k: S) -> Self {
        V3 { x: self.x * k, y: self.y * k, z: self.z * k }
    }
    #[inline(always)]
    pub fn times(&self, k: f64) -> Self {
        V3 { x: self.x * k, y: self.y * k, z: self.z * k }
    }
    #[inline(always)]
    pub fn plus(&self, o: glam::DVec3) -> Self {
        V3 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
    #[inline(always)]
    pub fn add_scaled(&mut self, o: &Self, k: f64) {
        self.x.add_scaled(&o.x, k);
        self.y.add_scaled(&o.y, k);
        self.z.add_scaled(&o.z, k);
    }
    #[inline(always)]
    pub fn norm(&self) -> S {
        self.dot(self).sqrt()
    }
    #[inline(always)]
    pub fn unit(&self) -> Self {
        self.scale(self.norm().recip())
    }
    /// Without its component along the unit `axis`.
    #[inline(always)]
    pub fn perp(&self, axis: &Self) -> Self {
        *self - axis.scale(self.dot(axis))
    }
    #[inline(always)]
    pub fn perpc(&self, axis: glam::DVec3) -> Self {
        let k = self.dotc(axis);
        V3 { x: self.x - k * axis.x, y: self.y - k * axis.y, z: self.z - k * axis.z }
    }
}

impl<S: Num> Add for V3<S> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        V3 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }
}
impl<S: Num> Sub for V3<S> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        V3 { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z }
    }
}

impl<S: Num> M3<S> {
    #[inline(always)]
    pub fn c(m: &glam::DMat3) -> Self {
        M3 { x: V3::c(m.x_axis), y: V3::c(m.y_axis), z: V3::c(m.z_axis) }
    }
    #[inline(always)]
    pub fn v(&self) -> glam::DMat3 {
        glam::DMat3::from_cols(self.x.v(), self.y.v(), self.z.v())
    }
    /// M v
    #[inline(always)]
    pub fn mulv(&self, v: &V3<S>) -> V3<S> {
        self.x.scale(v.x) + self.y.scale(v.y) + self.z.scale(v.z)
    }
    /// M v for a constant v
    #[inline(always)]
    pub fn mulc(&self, v: glam::DVec3) -> V3<S> {
        let mut o = self.x.times(v.x);
        o.add_scaled(&self.y, v.y);
        o.add_scaled(&self.z, v.z);
        o
    }
    /// M^T v
    #[inline(always)]
    pub fn tmulv(&self, v: &V3<S>) -> V3<S> {
        V3 { x: self.x.dot(v), y: self.y.dot(v), z: self.z.dot(v) }
    }
    #[inline(always)]
    pub fn tmulc(&self, v: glam::DVec3) -> V3<S> {
        V3 { x: self.x.dotc(v), y: self.y.dotc(v), z: self.z.dotc(v) }
    }
    #[inline(always)]
    pub fn mul(&self, o: &Self) -> Self {
        M3 { x: self.mulv(&o.x), y: self.mulv(&o.y), z: self.mulv(&o.z) }
    }
    #[inline(always)]
    pub fn mulm(&self, o: &glam::DMat3) -> Self {
        M3 { x: self.mulc(o.x_axis), y: self.mulc(o.y_axis), z: self.mulc(o.z_axis) }
    }
    #[inline(always)]
    pub fn transpose(&self) -> Self {
        M3 {
            x: V3::new(self.x.x, self.y.x, self.z.x),
            y: V3::new(self.x.y, self.y.y, self.z.y),
            z: V3::new(self.x.z, self.y.z, self.z.z),
        }
    }
}

/// The rotation by `rad` about the constant unit `axis`.
#[inline(always)]
pub fn about<S: Num>(axis: glam::DVec3, rad: S) -> M3<S> {
    let (s, c) = rad.sin_cos();
    let k = -c + 1.0;
    let (x, y, z) = (axis.x, axis.y, axis.z);
    let e = |a: f64, b: f64, sg: f64| k * (a * b) + s * sg;
    M3 {
        x: V3::new(c + k * (x * x), e(x, y, z), e(x, z, -y)),
        y: V3::new(e(x, y, -z), c + k * (y * y), e(y, z, x)),
        z: V3::new(e(x, z, y), e(y, z, -x), c + k * (z * z)),
    }
}

/// The rotation of a rotation vector (rad): smooth at zero, where the solves start.
pub fn rotvec<S: Num>(v: &V3<S>) -> M3<S> {
    let s = v.dot(v);
    let t2 = s.v();
    // R = 1 + a K + b K^2 with a = sin t / t, b = (1 - cos t) / t^2 as functions of t^2
    let (a, da, b, db) = if t2 < 1e-3 {
        (
            1.0 - t2 / 6.0 * (1.0 - t2 / 20.0 * (1.0 - t2 / 42.0)),
            -1.0 / 6.0 + t2 / 60.0 - t2 * t2 / 1680.0,
            0.5 - t2 / 24.0 * (1.0 - t2 / 30.0 * (1.0 - t2 / 56.0)),
            -1.0 / 24.0 + t2 / 360.0 - t2 * t2 / 13440.0,
        )
    } else {
        let t = t2.sqrt();
        let (sn, cs) = t.sin_cos();
        let (a, b) = (sn / t, (1.0 - cs) / t2);
        (a, (cs - a) / (2.0 * t2), b, (a - 2.0 * b) / (2.0 * t2))
    };
    let (a, b) = (s.chain(a, da), s.chain(b, db));
    let (x, y, z) = (v.x, v.y, v.z);
    let (xx, yy, zz) = (x.sq(), y.sq(), z.sq());
    let (xy, xz, yz) = (b * x * y, b * x * z, b * y * z);
    let (ax, ay, az) = (a * x, a * y, a * z);
    M3 {
        x: V3::new(-(b * (yy + zz)) + 1.0, xy + az, xz - ay),
        y: V3::new(xy - az, -(b * (xx + zz)) + 1.0, yz + ax),
        z: V3::new(xz + ay, yz - ax, -(b * (xx + yy)) + 1.0),
    }
}
