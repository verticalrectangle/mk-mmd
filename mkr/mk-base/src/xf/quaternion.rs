//! `Quaternion`, `(w, x, y, z)`.

use super::euler::to_quat_64;
use super::libm::{acosf, cosf, sinf};
use super::matrix::{m3_to_quat, unit_m3_to_euler};
use super::vector::{Vector, Vector3, dot32, normalized_32};
use super::{Axis, Euler, EulerOrder, M3, Matrix3, Rotation, narrow, widen, wrap_angle};
use crate::exact;
use anyhow::{Result, bail};
use std::f64::consts::PI;
use std::ops::{Add, Index, IndexMut, Mul, Neg, Sub};

/// `(w, x, y, z)` in 32-bit floats. Nothing makes it unit unless it says so.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Quaternion(pub [f32; 4]);

// SAFETY: `repr(transparent)` over an array of f32, which is itself plain old data without padding.
unsafe impl bytemuck::Zeroable for Quaternion {}
// SAFETY: as above.
unsafe impl bytemuck::Pod for Quaternion {}

impl Default for Quaternion {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<[f32; 4]> for Quaternion {
    fn from(a: [f32; 4]) -> Self {
        Quaternion(a)
    }
}

/// Rounded to 32 bits, as Blender does when it makes a value.
impl From<[f64; 4]> for Quaternion {
    fn from(a: [f64; 4]) -> Self {
        Quaternion(a.map(|x| x as f32))
    }
}

impl Index<usize> for Quaternion {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        &self.0[i]
    }
}

impl IndexMut<usize> for Quaternion {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        &mut self.0[i]
    }
}

/// `a b` in 64 bits.
#[inline]
pub(crate) fn mul_64(a: &[f64; 4], b: &[f64; 4]) -> [f64; 4] {
    let ([aw, ax, ay, az], [bw, bx, by, bz]) = (*a, *b);
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// The turn by `angle` about `axis` in 64 bits; no turn for a zero axis.
pub(crate) fn axis_angle_64(axis: &[f64; 3], angle: f64) -> [f64; 4] {
    let ln = exact::norm(axis);
    if ln == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let h = 0.5 * angle;
    let k = h.sin() / ln;
    [h.cos(), axis[0] * k, axis[1] * k, axis[2] * k]
}

impl Quaternion {
    pub const IDENTITY: Self = Quaternion([1.0, 0.0, 0.0, 0.0]);

    pub fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Quaternion([w, x, y, z])
    }

    /// The turn by `angle` radians (rounded to 32 bits and wrapped into [-pi, pi)) about `axis`; no turn for a zero one.
    #[inline]
    pub fn from_axis_angle(axis: Vector3, angle: f64) -> Self {
        Self::about(&axis.0, wrap_angle(angle as f32))
    }

    /// `(cosf h, axis sinf h)` with `h = 0.5f angle`, the angle not wrapped.
    #[inline]
    fn about(axis: &[f32; 3], angle: f32) -> Self {
        let n = normalized_32(axis);
        if n == [0.0; 3] {
            return Self::IDENTITY;
        }
        let h = 0.5 * angle;
        let s = sinf(h);
        Quaternion([cosf(h), n[0] * s, n[1] * s, n[2] * s])
    }

    /// A rotation vector's (its direction the axis, its length the angle).
    pub fn from_exponential_map(v: Vector3) -> Self {
        let v = v.to_f64();
        let angle = exact::norm(&v);
        if angle == 0.0 {
            return Self::IDENTITY;
        }
        axis_angle_64(&v.map(|x| x / angle), angle).into()
    }

    /// A rotation mode changed from axis-angle `(angle, x, y, z)` to quaternion: as
    /// [`from_axis_angle`](Self::from_axis_angle) but the angle not wrapped.
    pub fn from_aa_channel(aa: [f32; 4]) -> Self {
        Self::about(&[aa[1], aa[2], aa[3]], aa[0])
    }

    /// A rotation mode changed from quaternion to axis-angle `(angle, x, y, z)`; no turn gives the axis Y.
    /// `from_euler`: the quaternion comes from an Euler and is not made unit first.
    pub fn to_aa_channel(self, from_euler: bool) -> [f32; 4] {
        let q = if from_euler { self.0 } else { self.normalized().0 };
        let h = acosf(q[0].clamp(-1.0, 1.0));
        let s = sinf(h);
        if s == 0.0 { [0.0, 0.0, 1.0, 0.0] } else { [h * 2.0, q[1] / s, q[2] / s, q[3] / s] }
    }

    #[inline]
    pub fn to_f64(self) -> [f64; 4] {
        self.0.map(f64::from)
    }

    /// In 64 bits.
    pub fn magnitude(self) -> f64 {
        exact::norm(&self.to_f64())
    }

    /// In 64 bits.
    pub fn dot(self, o: Self) -> f64 {
        exact::dot(&self.to_f64(), &o.to_f64())
    }

    /// The product formed in 64 bits and rounded once (`*` rounds each step).
    pub fn cross(self, o: Self) -> Self {
        mul_64(&self.to_f64(), &o.to_f64()).into()
    }

    /// Unit length, in 32 bits; zero gives (0, 1, 0, 0), as Blender.
    #[inline]
    pub fn normalized(self) -> Self {
        let n = dot32(&self.0, &self.0).sqrt();
        if n == 0.0 {
            return Quaternion([0.0, 1.0, 0.0, 0.0]);
        }
        let k = 1.0 / n;
        Quaternion(self.0.map(|x| x * k))
    }

    /// The conjugate over the squared length; zero stays zero.
    #[inline]
    pub fn inverted(self) -> Self {
        let d = dot32(&self.0, &self.0);
        if d == 0.0 {
            return self;
        }
        let k = 1.0 / d;
        let [w, x, y, z] = self.0;
        Quaternion([w * k, -x * k, -y * k, -z * k])
    }

    pub fn conjugated(self) -> Self {
        let [w, x, y, z] = self.0;
        Quaternion([w, -x, -y, -z])
    }

    /// The matrix's rows, nothing made unit: in 64 bits from sqrt(2) q, rounded once.
    #[inline]
    pub(crate) fn m3(self) -> M3 {
        let [w, x, y, z] = self.0.map(|c| f64::from(c) * std::f64::consts::SQRT_2);
        narrow(&[
            [(1.0 - y * y) - z * z, x * y - w * z, x * z + w * y],
            [x * y + w * z, (1.0 - x * x) - z * z, y * z - w * x],
            [x * z - w * y, y * z + w * x, (1.0 - x * x) - y * y],
        ])
    }

    #[inline]
    pub fn to_matrix(self) -> Matrix3 {
        self.m3().into()
    }

    /// The angles turning in `order`, the solution nearest `compat` where one is given.
    #[inline]
    pub fn to_euler(self, order: EulerOrder, compat: Option<Euler>) -> Euler {
        Euler::new(unit_m3_to_euler(&self.normalized().m3(), order, compat.as_ref().map(|e| &e.angles)), order)
    }

    /// The turn's angle in radians.
    #[inline]
    pub fn angle(self) -> f64 {
        f64::from(acosf(self.normalized().0[0].clamp(-1.0, 1.0)) * 2.0)
    }

    /// The turn's axis; Y where there is no turn.
    pub fn axis(self) -> Vector3 {
        self.to_axis_angle().0
    }

    /// Axis and angle: under a half angle's sine of 0.0005 the vector part as it stands, and Y where that is zero.
    pub fn to_axis_angle(self) -> (Vector3, f64) {
        let [w, x, y, z] = self.normalized().0;
        let h = acosf(w.clamp(-1.0, 1.0));
        let s = sinf(h);
        let mut axis = [x, y, z];
        if s.abs() >= 0.0005 {
            axis = axis.map(|c| c / s);
        }
        if axis == [0.0; 3] {
            axis = [0.0, 1.0, 0.0];
        }
        (Vector(axis), f64::from(h * 2.0))
    }

    /// The axis times the angle.
    pub fn to_exponential_map(self) -> Vector3 {
        let (axis, angle) = self.to_axis_angle();
        axis.to_f64().map(|x| x * angle).into()
    }

    /// Another angle about the same axis, the length kept.
    pub fn set_angle(&mut self, angle: f64) {
        let ln = self.magnitude();
        let wrapped = (angle + PI).rem_euclid(2.0 * PI) - PI;
        *self = axis_angle_64(&self.axis().to_f64(), wrapped).map(|x| x * ln).into();
    }

    /// Another axis with the same angle, the length kept; a zero axis stands for X.
    pub fn set_axis(&mut self, axis: impl Into<[f64; 3]>) {
        let ln = self.magnitude();
        let mut axis = axis.into();
        if axis == [0.0; 3] {
            axis = [1.0, 0.0, 0.0];
        }
        *self = axis_angle_64(&axis, self.to_axis_angle().1).map(|x| x * ln).into();
    }

    /// The swing and the angle of the twist about `axis`: this turn is the swing after the twist.
    pub fn to_swing_twist(self, axis: Axis) -> (Self, f64) {
        let q = self.to_f64();
        let a = 1 + axis.index();
        let mut t = q[a].atan2(q[0]) * 2.0;
        let mut back = [(t / 2.0).cos(), -0.0, -0.0, -0.0];
        back[a] = -(t / 2.0).sin();
        let swing = mul_64(&q, &back);
        if t > PI {
            t -= 2.0 * PI;
        } else if t < -PI {
            t += 2.0 * PI;
        }
        (swing.into(), t)
    }

    /// The turn from this to `o`: `self⁻¹ o`, neither made unit.
    #[inline]
    pub fn rotation_difference(self, o: Self) -> Self {
        self.inverted() * o
    }

    /// Between the two by `t` in 0..1 the short way round; straight where they are nearly equal (a cosine of 0.9999 or
    /// more). An error for a factor outside 0..1.
    pub fn slerp(self, o: Self, t: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&t) {
            bail!("Quaternion.slerp(): interpolation factor must be between 0.0 and 1.0");
        }
        Ok(self.slerp_32(o, t as f32))
    }

    #[inline]
    pub(crate) fn slerp_32(self, o: Self, t: f32) -> Self {
        let (mut a, b) = (self.0, o.0);
        let mut c = dot32(&a, &b);
        if c < 0.0 {
            c = -c;
            a = a.map(|x| -x);
        }
        let (k1, k2) = if c >= 1.0 - 1e-4 {
            (1.0 - t, t)
        } else {
            let w = acosf(c.min(1.0));
            let s = sinf(w);
            (sinf((1.0 - t) * w) / s, sinf(t * w) / s)
        };
        Quaternion(std::array::from_fn(|i| a[i] * k1 + b[i] * k2))
    }

    /// Negated where it lies on the other side from `o`, so that the two turn the same way round.
    pub fn make_compatible(&mut self, o: Self) {
        if self.dot(o) < 0.0 {
            *self = -*self;
        }
    }

    /// Turned by `r` from the left, the length kept.
    pub fn rotate(&mut self, r: impl Into<Rotation>) {
        let ln = self.magnitude();
        let m = exact::mm(&r.into().unit_m3(), &widen(&self.normalized().m3()));
        *self = m3_to_quat(&narrow(&m)).map(|x| f64::from(x) * ln).into();
    }
}

/// A rotation mode changed from Euler to axis-angle `(angle, x, y, z)`.
pub fn euler_to_aa(e: &Euler) -> [f32; 4] {
    Quaternion::from(to_quat_64(&e.angles, e.order)).to_aa_channel(true)
}

/// A rotation mode changed from axis-angle `(angle, x, y, z)` to Euler.
pub fn aa_to_euler(aa: [f32; 4], order: EulerOrder) -> Euler {
    Euler::new(unit_m3_to_euler(&Quaternion::from_aa_channel(aa).m3(), order, None), order)
}

impl Mul for Quaternion {
    type Output = Self;
    /// The product (Python's `@`): `o` turns first.
    #[inline]
    fn mul(self, o: Self) -> Self {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (self.0, o.0);
        Quaternion([
            ((a0 * b0 - a1 * b1) - a2 * b2) - a3 * b3,
            ((a0 * b1 + a1 * b0) + a2 * b3) - a3 * b2,
            ((a0 * b2 + a2 * b0) + a3 * b1) - a1 * b3,
            ((a0 * b3 + a3 * b0) + a1 * b2) - a2 * b1,
        ])
    }
}

impl Mul<Vector3> for Quaternion {
    type Output = Vector3;
    /// The vector turned (and scaled by the squared length of a quaternion that is not unit).
    #[inline]
    fn mul(self, v: Vector3) -> Vector3 {
        let ([q0, q1, q2, q3], [v0, v1, v2]) = (self.0, v.0);
        let t0 = (-q1 * v0 - q2 * v1) - q3 * v2;
        let t1 = (q0 * v0 + q2 * v2) - q3 * v1;
        let t2 = (q0 * v1 + q3 * v0) - q1 * v2;
        let t3 = (q0 * v2 + q1 * v1) - q2 * v0;
        Vector([
            ((t1 * q0 - t0 * q1) - t2 * q3) + t3 * q2,
            ((t2 * q0 - t0 * q2) - t3 * q1) + t1 * q3,
            ((t3 * q0 - t0 * q3) - t1 * q2) + t2 * q1,
        ])
    }
}

/// Every part times `k`, the factor in 64 bits.
impl Mul<f64> for Quaternion {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        self.to_f64().map(|x| x * k).into()
    }
}

impl Add for Quaternion {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Quaternion(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
}

impl Sub for Quaternion {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Quaternion(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
}

impl Neg for Quaternion {
    type Output = Self;
    fn neg(self) -> Self {
        Quaternion(self.0.map(|x| -x))
    }
}
