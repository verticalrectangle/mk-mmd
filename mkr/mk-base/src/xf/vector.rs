//! `Vector` of 2, 3 or 4 components.

use super::libm::{acosf, asinf, atan2f, cosf, sinf};
use super::matrix::Matrix;
use super::quaternion::{axis_angle_64, mul_64};
use super::{Axis, PI32, Quaternion, Rotation, TINY2, Track};
use crate::exact;
use anyhow::{Result, bail};
use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// A vector of N 32-bit floats.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Vector<const N: usize>(pub [f32; N]);

pub type Vector2 = Vector<2>;
pub type Vector3 = Vector<3>;
pub type Vector4 = Vector<4>;

// SAFETY: `repr(transparent)` over an array of f32, which is itself plain old data without padding.
unsafe impl<const N: usize> bytemuck::Zeroable for Vector<N> {}
// SAFETY: as above.
unsafe impl<const N: usize> bytemuck::Pod for Vector<N> {}

impl<const N: usize> Default for Vector<N> {
    fn default() -> Self {
        Vector([0.0; N])
    }
}

impl<const N: usize> From<[f32; N]> for Vector<N> {
    fn from(a: [f32; N]) -> Self {
        Vector(a)
    }
}

/// Rounded to 32 bits, as Blender does when it makes a value.
impl<const N: usize> From<[f64; N]> for Vector<N> {
    fn from(a: [f64; N]) -> Self {
        Vector(a.map(|x| x as f32))
    }
}

/// In 64 bits, for what takes either a value or 64-bit numbers.
impl<const N: usize> From<Vector<N>> for [f64; N] {
    fn from(v: Vector<N>) -> Self {
        v.to_f64()
    }
}

impl From<glam::DVec3> for Vector3 {
    fn from(v: glam::DVec3) -> Self {
        v.to_array().into()
    }
}

impl From<Vector3> for glam::DVec3 {
    fn from(v: Vector3) -> Self {
        v.to_f64().into()
    }
}

impl<const N: usize> Index<usize> for Vector<N> {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        &self.0[i]
    }
}

impl<const N: usize> IndexMut<usize> for Vector<N> {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        &mut self.0[i]
    }
}

/// `(x x + y y) + z z` and on, each step in 32 bits.
#[inline]
pub(crate) fn dot32<const N: usize>(a: &[f32; N], b: &[f32; N]) -> f32 {
    exact::dot(a, b)
}

/// A vector made unit with its squared length summed in 32 bits: the form the rotations give their axes
/// ([`Vector::normalized`] sums in 64).
#[inline]
pub(crate) fn normalized_32(a: &[f32; 3]) -> [f32; 3] {
    let s = dot32(a, a);
    let k = if s > TINY2 { 1.0 / s.sqrt() } else { 0.0 };
    a.map(|x| x * k)
}

#[inline]
pub(crate) fn cross32(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The angle between unit vectors, exact near 0 and pi, in 64 bits.
fn angle_unit_64<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let half = |v: [f64; N]| (exact::norm(&v) / 2.0).min(1.0).asin();
    if exact::dot(a, b) >= 0.0 {
        2.0 * half(std::array::from_fn(|i| a[i] - b[i]))
    } else {
        std::f64::consts::PI - 2.0 * half(std::array::from_fn(|i| a[i] + b[i]))
    }
}

/// The turn from `a` to `b` by the factor `t`, of unit length, in 64 bits; None where either is zero or they are
/// opposite.
fn slerp_64<const N: usize>(a: Vector<N>, b: Vector<N>, t: f64) -> Option<Vector<N>> {
    let (a, b) = (a.to_f64(), b.to_f64());
    let (la, lb) = (exact::norm(&a), exact::norm(&b));
    if la == 0.0 || lb == 0.0 {
        return None;
    }
    let (a, b) = (a.map(|x| x / la), b.map(|x| x / lb));
    let c = exact::dot(&a, &b);
    if c < -1.0 + 1e-6 {
        return None;
    }
    let th = c.min(1.0).acos();
    let (ka, kb) = if th < 1e-12 {
        (1.0 - t, t)
    } else {
        let s = th.sin();
        (((1.0 - t) * th).sin() / s, (t * th).sin() / s)
    };
    Some(std::array::from_fn(|i| a[i] * ka + b[i] * kb).into())
}

impl<const N: usize> Vector<N> {
    pub const ZERO: Self = Vector([0.0; N]);

    /// The components in 64 bits.
    #[inline]
    pub fn to_f64(self) -> [f64; N] {
        self.0.map(f64::from)
    }

    /// The first M components, the ones past N zero (`to_2d`, `to_3d`, `resized`).
    pub fn resized<const M: usize>(self) -> Vector<M> {
        Vector(std::array::from_fn(|i| if i < N { self.0[i] } else { 0.0 }))
    }

    /// Four components: a missing z is 0, a missing w is 1.
    pub fn to_4d(self) -> Vector4 {
        let mut v = [0.0, 0.0, 0.0, 1.0];
        v[..N.min(4)].copy_from_slice(&self.0[..N.min(4)]);
        Vector(v)
    }

    pub fn to_3d(self) -> Vector3 {
        self.resized()
    }

    pub fn to_2d(self) -> Vector2 {
        self.resized()
    }

    /// 32-bit products summed in 64 bits.
    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        let mut s = 0.0;
        for i in 0..N {
            s += f64::from(self.0[i] * o.0[i]);
        }
        s
    }

    /// In 64 bits: of a 3D vector the root of its [`dot`](Self::dot) with itself, else of its exact squares.
    #[inline]
    pub fn length(self) -> f64 {
        if N == 3 { self.dot(self).sqrt() } else { self.length_squared().sqrt() }
    }

    /// The exact squares summed in 64 bits.
    #[inline]
    pub fn length_squared(self) -> f64 {
        let a = self.to_f64();
        exact::dot(&a, &a)
    }

    /// Scaled to the length `v`; a zero vector stays. An error for a negative length.
    pub fn set_length(&mut self, v: f64) -> Result<()> {
        if v < 0.0 {
            bail!("Vector.length = value: cannot set a vectors length to a negative value");
        }
        let n = self.length_squared().sqrt();
        if n != 0.0 {
            let k = v / n;
            *self = self.to_f64().map(|x| x * k).into();
        }
        Ok(())
    }

    /// Unit length: the squared length from exact products summed in 64 bits, then times `1f / f32(root)`; zero where
    /// it is 1e-35 or less. A 4D vector's xyz only, its w kept.
    #[inline]
    pub fn normalized(self) -> Self {
        let mut s = 0.0f64;
        for i in 0..N.min(3) {
            s += f64::from(self.0[i]) * f64::from(self.0[i]);
        }
        let k = if s > 1e-35 { 1.0 / (s.sqrt() as f32) } else { 0.0 };
        Vector(std::array::from_fn(|i| if i < 3 { self.0[i] * k } else { self.0[i] }))
    }

    /// `self s + o (1 - s)` with `s = 1 - t`, in 32 bits.
    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        let s = 1.0 - t;
        let u = 1.0 - s;
        Vector(std::array::from_fn(|i| self.0[i] * s + o.0[i] * u))
    }

    /// The angle to `o` in radians (a 4D vector's by its xyz); None where either is zero.
    pub fn angle(self, o: Self) -> Option<f64> {
        if N == 2 {
            let (a, b) = (self.to_f64(), o.to_f64());
            let (la, lb) = (exact::dot(&a, &a), exact::dot(&b, &b));
            if la == 0.0 || lb == 0.0 {
                return None;
            }
            let (la, lb) = (la.sqrt(), lb.sqrt());
            return Some(angle_unit_64(&a.map(|x| x / la), &b.map(|x| x / lb)));
        }
        let (a, b) = (self.to_3d().to_f64(), o.to_3d().to_f64());
        let (la, lb) = (exact::dot(&a, &a), exact::dot(&b, &b));
        if la == 0.0 || lb == 0.0 {
            return None;
        }
        let x = (exact::dot(&a, &b) / (la * lb).sqrt()).clamp(-1.0, 1.0);
        Some(f64::from(acosf(x as f32)))
    }

    /// The part of `self` along `o`; zero for a zero `o`.
    pub fn project(self, o: Self) -> Self {
        let (a, b) = (self.to_f64(), o.to_f64());
        let d = exact::dot(&b, &b);
        if d == 0.0 {
            return Self::ZERO;
        }
        let k = exact::dot(&a, &b) / d;
        b.map(|x| x * k).into()
    }

    /// Mirrored in the plane square to `mirror`. Of 4D vectors the xyz, the result's w the mirror's x (as Blender).
    pub fn reflect(self, mirror: Self) -> Self {
        let k = N.min(3);
        let (a, mut m) = (self.to_f64(), mirror.to_f64());
        let sum = |u: &[f64; N], v: &[f64; N]| (1..k).fold(u[0] * v[0], |s, i| s + u[i] * v[i]);
        let ln = sum(&m, &m).sqrt();
        if ln != 0.0 {
            m = m.map(|x| x / ln);
        }
        let d = 2.0 * sum(&a, &m);
        let r: [f64; N] = std::array::from_fn(|i| if i < k { a[i] - m[i] * d } else { f64::from(mirror.0[0]) });
        r.into()
    }
}

impl Vector2 {
    pub fn new(x: f32, y: f32) -> Self {
        Vector([x, y])
    }

    /// The turn from `self` to `o` by the factor `t`, of unit length; None where either is zero or they are opposite.
    pub fn slerp(self, o: Self, t: f64) -> Option<Self> {
        slerp_64(self, o, t)
    }

    pub fn cross(self, o: Self) -> f64 {
        let (a, b) = (self.to_f64(), o.to_f64());
        a[0] * b[1] - a[1] * b[0]
    }

    /// The angle to `o`, clockwise positive; None where either is zero.
    pub fn angle_signed(self, o: Self) -> Option<f64> {
        if self.length_squared() == 0.0 || o.length_squared() == 0.0 {
            return None;
        }
        Some(-self.cross(o).atan2(exact::dot(&self.to_f64(), &o.to_f64())))
    }

    pub fn orthogonal(self) -> Self {
        Vector([self.0[1], -self.0[0]])
    }

    /// Turned by a 2x2 matrix.
    pub fn rotate(&mut self, m: &Matrix<2>) {
        *self = exact::mv(&super::widen(&m.0), &self.to_f64()).into();
    }
}

impl Vector3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Vector([x, y, z])
    }

    /// The turn from `self` to `o` by the factor `t`, of unit length; None where either is zero or they are opposite.
    pub fn slerp(self, o: Self, t: f64) -> Option<Self> {
        slerp_64(self, o, t)
    }

    /// In 32 bits.
    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Vector(cross32(&self.0, &o.0))
    }

    /// A vector square to this one, not made unit: from the largest component (a tie goes to the later axis) the other
    /// two summed and negated in its place, it copied into the other two.
    #[inline]
    pub fn orthogonal(self) -> Self {
        let [x, y, z] = self.0;
        let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
        Vector(if az >= ax && az >= ay {
            [z, z, -(x + y)]
        } else if ay >= ax {
            [y, -(x + z), y]
        } else {
            [-(y + z), x, x]
        })
    }

    pub fn rotate(&mut self, r: impl Into<Rotation>) {
        *self = exact::mv(&r.into().unit_m3(), &self.to_f64()).into();
    }

    /// The shortest turn from this direction to `o`'s: the axis their 32-bit cross product, the angle from the chord.
    /// Opposite directions turn about [`orthogonal`](Self::orthogonal); a zero vector gives no turn.
    pub fn rotation_difference(self, o: Self) -> Quaternion {
        let (a, b) = (normalized_32(&self.0), normalized_32(&o.0));
        if a == [0.0; 3] {
            return Quaternion::IDENTITY;
        }
        let c = cross32(&a, &b);
        let d = dot32(&a, &b);
        let (axis, h) = if dot32(&c, &c).sqrt() <= f32::EPSILON {
            if d > 0.0 {
                return Quaternion::IDENTITY;
            }
            (normalized_32(&Vector(a).orthogonal().0), 0.5 * PI32)
        } else {
            let near = d >= 0.0;
            let chord: [f32; 3] = std::array::from_fn(|i| if near { a[i] - b[i] } else { a[i] + b[i] });
            let r = 2.0 * asinf(dot32(&chord, &chord).sqrt() / 2.0);
            (normalized_32(&c), 0.5 * if near { r } else { PI32 - r })
        };
        let s = sinf(h);
        Quaternion([cosf(h), axis[0] * s, axis[1] * s, axis[2] * s])
    }

    /// The rotation that points the axis `track` along this direction with the axis `up` as near world Z as it goes.
    /// An error where `up` is the track axis itself.
    pub fn to_track_quat(self, track: Track, up: Axis) -> Result<Quaternion> {
        if track.axis == up && !track.negative {
            bail!("Can't have the up axis match the track axis");
        }
        Ok(self.track_quat(track, up))
    }

    /// [`to_track_quat`](Self::to_track_quat) without its refusal (an `up` on the track axis: no twist).
    pub(crate) fn track_quat(self, track: Track, up: Axis) -> Quaternion {
        if self.0 == [0.0; 3] {
            return Quaternion::IDENTITY;
        }
        self.track_quat_32(track, up).unwrap_or_else(|| self.track_quat_64(track, up))
    }

    /// Blender's 32-bit form: the arc from the track axis onto the direction, then the twist about the direction that
    /// brings `up` round. None where the form is not known to be Blender's: a direction shorter than 1e-4 or along the
    /// track axis, a twist of exactly a half turn.
    fn track_quat_32(self, track: Track, up: Axis) -> Option<Quaternion> {
        let (ti, ui) = (track.axis.index(), up.index());
        let v = if track.negative { self.0.map(|x| -x) } else { self.0 };
        let ln = dot32(&v, &v).sqrt();
        if f64::from(ln) < 1e-4 {
            return None;
        }
        let axis = normalized_32(&cross32(&super::EYE3[ti], &v));
        if axis == [0.0; 3] {
            return None;
        }
        let h = 0.5 * acosf((v[ti] / ln).clamp(-1.0, 1.0));
        let s = sinf(h);
        let q1 = Quaternion([cosf(h), axis[0] * s, axis[1] * s, axis[2] * s]);
        if ti == ui {
            return Some(q1);
        }
        let z = q1.m3()[2];
        let k = 3 - ti - ui;
        let num = if (ui + 3 - ti) % 3 == 1 { z[k] } else { -z[k] };
        if num == 0.0 && z[ui] <= 0.0 {
            return None;
        }
        let g = 0.5 * atan2f(num, z[ui]);
        let sg = sinf(g) / ln;
        Some(Quaternion([cosf(g), v[0] * sg, v[1] * sg, v[2] * sg]) * q1)
    }

    /// The remaining directions, by the values found in 64 bits. A direction exactly along world Z leaves the twist
    /// open; which one Blender gives is a table by track and up axis.
    fn track_quat_64(self, track: Track, up: Axis) -> Quaternion {
        use std::f64::consts::PI;
        let (ti, ui) = (track.axis.index(), up.index());
        let v = self.to_f64();
        let ln = exact::norm(&v);
        let ts = if track.negative { -1.0 } else { 1.0 };
        let d = v.map(|x| x * (ts / ln));
        let unit = |i: usize| -> [f64; 3] { std::array::from_fn(|k| if k == i { 1.0 } else { 0.0 }) };
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let t_axis = unit(ti);
        let c = cross(t_axis, d);
        let lc = exact::norm(&c);
        let q1 = if lc > 1e-12 {
            axis_angle_64(&c.map(|x| x / lc), angle_unit_64(&t_axis, &d))
        } else if d[ti] > 0.0 {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            // Opposite the track axis: the half turn about Y for X with no twist to follow, else about Z, Z, X.
            axis_angle_64(&unit(if ti == ui && ti == 0 { 1 } else { [2, 2, 0][ti] }), PI)
        };
        if ti == ui {
            return q1.into();
        }
        let above = v[2] > 0.0;
        let psi = if d[0] == 0.0 && d[1] == 0.0 {
            // Degrees of twist for a direction up and down.
            let (high, low) = match (track.negative, track.axis, up) {
                (_, Axis::X, Axis::Y) => (90.0, 90.0),
                (_, Axis::Y, Axis::X) => (-90.0, -90.0),
                (false, Axis::Z, Axis::X) => (-180.0, -90.0),
                (false, Axis::Z, Axis::Y) => (180.0, 180.0),
                (true, Axis::Z, Axis::X) => (-90.0, 180.0),
                (true, Axis::Z, Axis::Y) => (180.0, 0.0),
                _ => (0.0, 0.0),
            };
            f64::to_radians(if above { high } else { low })
        } else {
            let z = Quaternion::from(q1).m3()[2].map(f64::from);
            let num = exact::dot(&z, &cross(t_axis, unit(ui)));
            let den = z[ui];
            // The way round of an exact half turn.
            let way = match (track.negative, track.axis, up) {
                (_, Axis::X, Axis::Z) => Some(above),
                (_, Axis::Y, Axis::Z) => Some(true),
                (negative, Axis::Z, Axis::Y) => Some(!negative),
                (_, Axis::Z, Axis::X) => Some(false),
                _ => None,
            };
            match way {
                Some(positive) if num == 0.0 && den < 0.0 => {
                    if positive {
                        PI
                    } else {
                        -PI
                    }
                }
                _ => num.atan2(den),
            }
        };
        let mut q2 = [(0.5 * psi).cos(), 0.0, 0.0, 0.0];
        q2[1 + ti] = (0.5 * psi).sin();
        mul_64(&q1, &q2).into()
    }
}

impl Vector4 {
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Vector([x, y, z, w])
    }
}

impl<const N: usize> Neg for Vector<N> {
    type Output = Self;
    fn neg(self) -> Self {
        Vector(self.0.map(|x| -x))
    }
}

impl<const N: usize> Add for Vector<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Vector(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
}

impl<const N: usize> Sub for Vector<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Vector(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
}

/// Component by component.
impl<const N: usize> Mul for Vector<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Vector(std::array::from_fn(|i| self.0[i] * o.0[i]))
    }
}

impl<const N: usize> Mul<f32> for Vector<N> {
    type Output = Self;
    #[inline]
    fn mul(self, k: f32) -> Self {
        Vector(self.0.map(|x| x * k))
    }
}

/// Times `1f / k`, as Blender divides.
impl<const N: usize> Div<f32> for Vector<N> {
    type Output = Self;
    #[inline]
    fn div(self, k: f32) -> Self {
        self * (1.0 / k)
    }
}

/// A 64-bit factor is rounded to 32 bits first, as Blender takes it.
impl<const N: usize> Mul<f64> for Vector<N> {
    type Output = Self;
    #[inline]
    fn mul(self, k: f64) -> Self {
        self * k as f32
    }
}

impl<const N: usize> Div<f64> for Vector<N> {
    type Output = Self;
    #[inline]
    fn div(self, k: f64) -> Self {
        self / k as f32
    }
}

impl<const N: usize> Mul<Vector<N>> for f32 {
    type Output = Vector<N>;
    #[inline]
    fn mul(self, v: Vector<N>) -> Vector<N> {
        v * self
    }
}

impl<const N: usize> Mul<Vector<N>> for f64 {
    type Output = Vector<N>;
    #[inline]
    fn mul(self, v: Vector<N>) -> Vector<N> {
        v * self
    }
}

impl<const N: usize> AddAssign for Vector<N> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl<const N: usize> SubAssign for Vector<N> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

impl<const N: usize, T> MulAssign<T> for Vector<N>
where
    Self: Mul<T, Output = Self>,
{
    fn mul_assign(&mut self, k: T) {
        *self = *self * k;
    }
}

impl<const N: usize, T> DivAssign<T> for Vector<N>
where
    Self: Div<T, Output = Self>,
{
    fn div_assign(&mut self, k: T) {
        *self = *self / k;
    }
}
