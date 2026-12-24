//! Blender's transform maths (`mathutils`) to the bit: `Vector`, `Matrix`, `Quaternion`, `Euler`, `BVHTree`, `KDTree`
//! (`_xf`, `_xf32.py`, `_xf_bvh.py`; docs/native_build.md, "The transform maths natively").
//!
//! Grade A: values are 32-bit floats as Blender stores them, and each operation takes the steps, in the order, that
//! Blender's numbers showed. Every rule was found from recorded numbers (`tests/data/scn_xf*.json.gz`), none from
//! Blender's source. Three kinds of operation:
//!
//! - in 32 bits step by step (rotations, inverses, normalised quaternions, cross products): plain `f32` arithmetic;
//! - 32-bit products summed in 64 bits from +0.0 and rounded once (matrix products, `Vector::dot`);
//! - found in 64 bits only (`Vector::slerp`, `reflect`, `Euler::to_matrix`, `Quaternion::to_swing_twist`, ...):
//!   Blender's value, within 1e-6 of its scale, its last bit not promised.
//!
//! One thing differs from the Python on purpose: an operation in place (`rotate`, `set_length`, ...) leaves 32-bit
//! floats, as in Blender; the Python left its 64-bit result in the value until the next operation rounded it.
//!
//! Matrices are arrays of ROWS (`m[row][col]`), quaternions `(w, x, y, z)`. The sine, cosine, arc functions and
//! hypotenuse are the C library's single-precision ones ([`libm`]), as Blender calls them. [`many`] holds the array
//! forms, the same bits over slices.

mod euler;
pub mod libm;
pub mod many;
mod matrix;
mod quaternion;
mod tree;
mod vector;

pub use euler::Euler;
pub use matrix::{Matrix, Matrix2, Matrix3, Matrix4};
pub use mkr_rig::math::EulerOrder;
pub use quaternion::{Quaternion, aa_to_euler, euler_to_aa};
pub use tree::{BVHTree, Hit, KDTree, KdHit};
pub use vector::{Vector, Vector2, Vector3, Vector4};

use std::f64::consts::PI;

pub(crate) const PI32: f32 = PI as f32;
pub(crate) const TWO_PI32: f32 = (2.0 * PI) as f32;
/// A squared length at or below this makes a vector or a matrix's column normalise to zero.
pub(crate) const TINY2: f32 = 1e-35;

pub(crate) type M3 = [[f32; 3]; 3];
pub(crate) type D3 = [[f64; 3]; 3];

pub(crate) const EYE3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// One of the axes X, Y, Z.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];

    /// From its letter; None for anything else.
    pub fn parse(s: &str) -> Option<Axis> {
        Some(match s {
            "X" => Axis::X,
            "Y" => Axis::Y,
            "Z" => Axis::Z,
            _ => return None,
        })
    }

    /// 0, 1 or 2.
    pub fn index(self) -> usize {
        self as usize
    }
}

/// A signed axis: the one `to_track_quat` points along a direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Track {
    pub axis: Axis,
    pub negative: bool,
}

impl Track {
    /// From `X`, `Y`, `Z`, `-X`, `-Y`, `-Z`; None for anything else.
    pub fn parse(s: &str) -> Option<Track> {
        let (negative, letter) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
        Axis::parse(letter).map(|axis| Track { axis, negative })
    }
}

/// What turns a vector, a matrix, a quaternion or an Euler in `rotate`, and what `Matrix::loc_rot_scale` places.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rotation {
    Euler(Euler),
    Quaternion(Quaternion),
    Matrix(Matrix3),
}

impl From<Euler> for Rotation {
    fn from(e: Euler) -> Self {
        Rotation::Euler(e)
    }
}

impl From<Quaternion> for Rotation {
    fn from(q: Quaternion) -> Self {
        Rotation::Quaternion(q)
    }
}

impl From<Matrix3> for Rotation {
    fn from(m: Matrix3) -> Self {
        Rotation::Matrix(m)
    }
}

impl From<Matrix4> for Rotation {
    fn from(m: Matrix4) -> Self {
        Rotation::Matrix(m.to_3x3())
    }
}

impl Rotation {
    /// The turn's matrix: a quaternion made unit first, a matrix's columns too.
    pub(crate) fn unit_m3(&self) -> D3 {
        match self {
            Rotation::Euler(e) => e.m3_64(),
            Rotation::Quaternion(q) => widen(&q.normalized().m3()),
            Rotation::Matrix(m) => widen(&matrix::unit_columns(&m.0)),
        }
    }

    /// The matrix as it stands, nothing made unit.
    pub(crate) fn raw_m3(&self) -> D3 {
        match self {
            Rotation::Euler(e) => e.m3_64(),
            Rotation::Quaternion(q) => widen(&q.m3()),
            Rotation::Matrix(m) => widen(&m.0),
        }
    }
}

pub(crate) fn widen<const R: usize, const C: usize>(m: &[[f32; C]; R]) -> [[f64; C]; R] {
    m.map(|r| r.map(f64::from))
}

pub(crate) fn narrow<const R: usize, const C: usize>(m: &[[f64; C]; R]) -> [[f32; C]; R] {
    m.map(|r| r.map(|x| x as f32))
}

/// An angle into [-pi, pi) in 32 bits, every step rounded (an angle's sine is taken after this).
#[inline]
pub(crate) fn wrap_angle(a: f32) -> f32 {
    let t = a + PI32;
    (t - TWO_PI32 * (t / TWO_PI32).floor()) - PI32
}

/// The right-handed turn about axis `i`, from its cosine and sine.
#[inline]
pub(crate) fn turn3<T: Copy>(i: usize, c: T, s: T, minus_s: T, zero: T, one: T) -> [[T; 3]; 3] {
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    let mut m = [[zero; 3]; 3];
    m[i][i] = one;
    m[j][j] = c;
    m[k][k] = c;
    m[j][k] = minus_s;
    m[k][j] = s;
    m
}
