//! `Matrix`: square, of 2, 3 or 4 rows, `m[row][col]`; vectors are columns, a 4x4's translation is its last column.

use super::libm::{atan2f, cosf, hypotf, sinf};
use super::vector::{Vector, Vector3, Vector4, dot32, normalized_32};
use super::{Axis, D3, EYE3, Euler, EulerOrder, M3, Quaternion, Rotation, TINY2, narrow, turn3, widen, wrap_angle};
use crate::exact;
use std::ops::{Add, Index, IndexMut, Mul, MulAssign, Sub};

/// N rows of N 32-bit floats.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Matrix<const N: usize>(pub [[f32; N]; N]);

pub type Matrix2 = Matrix<2>;
pub type Matrix3 = Matrix<3>;
pub type Matrix4 = Matrix<4>;

// SAFETY: `repr(transparent)` over arrays of f32, which are plain old data without padding.
unsafe impl<const N: usize> bytemuck::Zeroable for Matrix<N> {}
// SAFETY: as above.
unsafe impl<const N: usize> bytemuck::Pod for Matrix<N> {}

impl<const N: usize> Default for Matrix<N> {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl<const N: usize> From<[[f32; N]; N]> for Matrix<N> {
    fn from(a: [[f32; N]; N]) -> Self {
        Matrix(a)
    }
}

/// Rounded to 32 bits, as Blender does when it makes a value.
impl<const N: usize> From<[[f64; N]; N]> for Matrix<N> {
    fn from(a: [[f64; N]; N]) -> Self {
        Matrix(narrow(&a))
    }
}

impl From<glam::DMat4> for Matrix4 {
    fn from(m: glam::DMat4) -> Self {
        m.transpose().to_cols_array_2d().into()
    }
}

impl From<Matrix4> for glam::DMat4 {
    fn from(m: Matrix4) -> Self {
        glam::DMat4::from_cols_array_2d(&m.to_f64()).transpose()
    }
}

impl From<glam::DMat3> for Matrix3 {
    fn from(m: glam::DMat3) -> Self {
        m.transpose().to_cols_array_2d().into()
    }
}

impl From<Matrix3> for glam::DMat3 {
    fn from(m: Matrix3) -> Self {
        glam::DMat3::from_cols_array_2d(&m.to_f64()).transpose()
    }
}

impl<const N: usize> Index<usize> for Matrix<N> {
    type Output = [f32; N];
    fn index(&self, row: usize) -> &[f32; N] {
        &self.0[row]
    }
}

impl<const N: usize> IndexMut<usize> for Matrix<N> {
    fn index_mut(&mut self, row: usize) -> &mut [f32; N] {
        &mut self.0[row]
    }
}

/// The first three columns made unit over the first three rows (squared lengths summed in 32 bits, times `1f / root`;
/// zero at 1e-35 or less). A 4x4's last row is divided by the same lengths.
#[inline]
pub(crate) fn unit_columns<const N: usize>(m: &[[f32; N]; N]) -> [[f32; N]; N] {
    let mut out = *m;
    for j in 0..3 {
        let s = (m[0][j] * m[0][j] + m[1][j] * m[1][j]) + m[2][j] * m[2][j];
        if s > TINY2 {
            let ln = s.sqrt();
            let k = 1.0 / ln;
            for i in 0..3 {
                out[i][j] = m[i][j] * k;
            }
            if N == 4 {
                out[3][j] = m[3][j] / ln;
            }
        } else {
            for row in &mut out {
                row[j] = 0.0;
            }
        }
    }
    out
}

/// In 32 bits over the columns.
#[inline]
fn det3_32(m: &M3) -> f32 {
    (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]))
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn det3_64(m: &D3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `m` without row `i` and column `j` (of a 4x4).
#[inline]
fn minor<T: Copy + Default>(m: &[[T; 4]; 4], i: usize, j: usize) -> [[T; 3]; 3] {
    let past = |k: usize, gap: usize| if k < gap { k } else { k + 1 };
    std::array::from_fn(|r| std::array::from_fn(|c| m[past(r, i)][past(c, j)]))
}

/// The rotation of a 3x3 of any scale: columns made unit, negated where mirrored, then the quaternion from its largest
/// part, made unit again only where it is off by 6e-4 or more.
#[inline]
pub(crate) fn m3_to_quat(m: &M3) -> [f32; 4] {
    let mut m = unit_columns(m);
    if det3_32(&m) < 0.0 {
        m = m.map(|r| r.map(|x| -x));
    }
    let [[e00, e10, e20], [e01, e11, e21], [e02, e12, e22]] = m; // e(column, row)
    let (big, tr, flip, rest) = if e22 < 0.0 {
        if e00 > e11 {
            (1, ((1.0 + e00) - e11) - e22, e12 < e21, [(0, e12 - e21), (2, e01 + e10), (3, e20 + e02)])
        } else {
            (2, ((1.0 - e00) + e11) - e22, e20 < e02, [(0, e20 - e02), (1, e01 + e10), (3, e12 + e21)])
        }
    } else if e00 < -e11 {
        (3, ((1.0 - e00) - e11) + e22, e01 < e10, [(0, e01 - e10), (1, e20 + e02), (2, e12 + e21)])
    } else {
        (0, ((1.0 + e00) + e11) + e22, false, [(1, e12 - e21), (2, e20 - e02), (3, e01 - e10)])
    };
    let root = 2.0 * tr.sqrt();
    let s = if flip { -root } else { root };
    let r = 1.0 / s;
    let mut q = [0.0f32; 4];
    q[big] = 0.25 * s;
    let mut alone = true;
    for (i, v) in rest {
        q[i] = v * r;
        alone &= q[i] == 0.0;
    }
    if tr == 1.0 && alone {
        q[big] = 1.0;
    }
    let ls = dot32(&q, &q);
    if (ls - 1.0).abs() >= 0.0002f32 * 3.0 {
        let n = ls.sqrt();
        if n != 0.0 {
            let k = 1.0 / n;
            q = q.map(|x| x * k);
        }
    }
    q
}

/// The middle angle's cosine at or below this: a gimbal pole, the last angle 0.
const GIMBAL: f32 = 3.75e-5;

/// The angles of a matrix whose columns are unit: of its two solutions the one nearer zero, or nearer `compat` after
/// each is moved by whole turns towards it (the first on a tie).
#[inline]
pub(crate) fn unit_m3_to_euler(m: &M3, order: EulerOrder, compat: Option<&[f32; 3]>) -> [f32; 3] {
    let ax = order.axes();
    let odd = (ax[1] + 3 - ax[0]) % 3 != 1;
    let r = |a: usize, b: usize| m[ax[a]][ax[b]];
    let cb = hypotf(r(0, 0), r(1, 0));
    let (one, two) = if cb > GIMBAL {
        (
            [atan2f(r(2, 1), r(2, 2)), atan2f(-r(2, 0), cb), atan2f(r(1, 0), r(0, 0))],
            [atan2f(-r(2, 1), -r(2, 2)), atan2f(-r(2, 0), -cb), atan2f(-r(1, 0), -r(0, 0))],
        )
    } else {
        let t = [atan2f(-r(1, 2), r(1, 1)), atan2f(-r(2, 0), cb), 0.0];
        (t, t)
    };
    let place = |t: [f32; 3]| {
        let mut e = [0.0; 3];
        for (k, &a) in ax.iter().enumerate() {
            e[a] = if odd { -t[k] } else { t[k] };
        }
        e
    };
    let (mut one, mut two) = (place(one), place(two));
    let to = compat.copied().unwrap_or([0.0; 3]);
    if compat.is_some() {
        one = super::euler::compatible(&one, &to);
        two = super::euler::compatible(&two, &to);
    }
    let off = |e: &[f32; 3]| ((e[0] - to[0]).abs() + (e[1] - to[1]).abs()) + (e[2] - to[2]).abs();
    if off(&one) > off(&two) { two } else { one }
}

/// `a @ b` in rows: 32-bit products summed in 64 bits from +0.0, rounded once.
#[inline]
pub(crate) fn mul_rows<const N: usize>(a: &[[f32; N]; N], b: &[[f32; N]; N]) -> [[f32; N]; N] {
    std::array::from_fn(|i| {
        let mut s = [0.0f64; N];
        for k in 0..N {
            for j in 0..N {
                s[j] += f64::from(a[i][k] * b[k][j]);
            }
        }
        s.map(|x| x as f32)
    })
}

/// A 4x4 on a point (w = 1, the translation added last, no divide).
#[inline]
pub(crate) fn point(m: &[[f32; 4]; 4], v: &[f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| {
        let r = &m[i];
        let s = ((0.0 + f64::from(r[0] * v[0])) + f64::from(r[1] * v[1])) + f64::from(r[2] * v[2]);
        (s + f64::from(r[3])) as f32
    })
}

impl<const N: usize> Matrix<N> {
    pub const IDENTITY: Self = {
        let mut m = [[0.0; N]; N];
        let mut i = 0;
        while i < N {
            m[i][i] = 1.0;
            i += 1;
        }
        Matrix(m)
    };

    /// The entries in 64 bits.
    #[inline]
    pub fn to_f64(self) -> [[f64; N]; N] {
        widen(&self.0)
    }

    pub fn from_cols(cols: [Vector<N>; N]) -> Self {
        Matrix(exact::transpose(&cols.map(|c| c.0)))
    }

    pub fn row(&self, i: usize) -> Vector<N> {
        Vector(self.0[i])
    }

    pub fn col(&self, j: usize) -> Vector<N> {
        Vector(std::array::from_fn(|i| self.0[i][j]))
    }

    pub fn set_col(&mut self, j: usize, v: Vector<N>) {
        for (row, x) in self.0.iter_mut().zip(v.0) {
            row[j] = x;
        }
    }

    pub fn diagonal(v: Vector<N>) -> Self {
        Matrix(std::array::from_fn(|i| std::array::from_fn(|j| if i == j { v.0[i] } else { 0.0 })))
    }

    pub fn transposed(self) -> Self {
        Matrix(exact::transpose(&self.0))
    }

    /// Cut or grown to M rows, the new diagonal 1.
    pub fn resized<const M: usize>(self) -> Matrix<M> {
        let mut m = Matrix::<M>::IDENTITY;
        let k = N.min(M);
        for (to, from) in m.0.iter_mut().zip(&self.0).take(k) {
            to[..k].copy_from_slice(&from[..k]);
        }
        m
    }

    pub fn to_2x2(self) -> Matrix2 {
        self.resized()
    }

    pub fn to_3x3(self) -> Matrix3 {
        self.resized()
    }

    pub fn to_4x4(self) -> Matrix4 {
        self.resized()
    }

    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// Whether the columns are unit and square to each other, within 1.5e-5.
    pub fn is_orthogonal(&self) -> bool {
        self.gram_off(true)
    }

    /// Whether the columns are square to each other, within 1.5e-5.
    pub fn is_orthogonal_axis_vectors(&self) -> bool {
        self.gram_off(false)
    }

    fn gram_off(&self, unit: bool) -> bool {
        let m = self.to_f64();
        let g = exact::mm(&exact::transpose(&m), &m);
        (0..N).all(|i| (0..N).all(|j| if i != j { g[i][j].abs() < 1.5e-5 } else { !unit || (g[i][i] - 1.0).abs() < 1.5e-5 }))
    }

    /// In 64 bits.
    pub fn determinant(&self) -> f64 {
        let m = self.to_f64();
        match N {
            2 => m[0][0] * m[1][1] - m[0][1] * m[1][0],
            3 => det3_64(&resized_64(&m)),
            _ => {
                let m: [[f64; 4]; 4] = resized_64(&m);
                (0..4).fold(0.0, |s, j| s + if j % 2 == 0 { m[0][j] } else { -m[0][j] } * det3_64(&minor(&m, 0, j)))
            }
        }
    }

    /// The adjugate. A 3x3's as Blender gives it: the entries written over the matrix one after another, so the later
    /// ones read the earlier results.
    pub fn adjugated(self) -> Self {
        let a = self.to_f64();
        let out: [[f64; N]; N] = match N {
            2 => resized_64(&[[a[1][1], -a[0][1]], [-a[1][0], a[0][0]]]),
            3 => {
                let mut m: D3 = exact::transpose(&resized_64(&a)); // m[col][row]
                m[0][0] = m[1][1] * m[2][2] - m[1][2] * m[2][1];
                m[0][1] = -m[0][1] * m[2][2] + m[0][2] * m[2][1];
                m[0][2] = m[0][1] * m[1][2] - m[0][2] * m[1][1];
                m[1][0] = -m[1][0] * m[2][2] + m[1][2] * m[2][0];
                m[1][1] = m[0][0] * m[2][2] - m[0][2] * m[2][0];
                m[1][2] = -m[0][0] * m[1][2] + m[0][2] * m[1][0];
                m[2][0] = m[1][0] * m[2][1] - m[1][1] * m[2][0];
                m[2][1] = -m[0][0] * m[2][1] + m[0][1] * m[2][0];
                m[2][2] = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                resized_64(&exact::transpose(&m))
            }
            _ => {
                let m: [[f64; 4]; 4] = resized_64(&a);
                let mut adj = [[0.0; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        let d = det3_64(&minor(&m, i, j));
                        adj[j][i] = if (i + j) % 2 == 0 { d } else { -d };
                    }
                }
                resized_64(&adj)
            }
        };
        out.into()
    }

    /// The inverse, None where the 32-bit determinant is 0. Of 3 and 4 rows: the adjugate by cofactors, each entry
    /// divided by the determinant (the first column against the adjugate's first row), all in 32 bits.
    #[inline]
    pub fn inverted(self) -> Option<Self> {
        let (m, singular) = self.inverted_or_nan();
        (!singular).then_some(m)
    }

    /// The inverse and whether there is none (then the entries are what dividing by 0 gives).
    #[inline]
    pub(crate) fn inverted_or_nan(self) -> (Self, bool) {
        let m = &self.0;
        let mut adj = [[0.0f32; N]; N];
        match N {
            2 => {
                let singular = m[0][0] * m[1][1] - m[0][1] * m[1][0] == 0.0;
                return match exact::inv(&self.to_f64()) {
                    Ok(inv) if !singular => (inv.into(), false),
                    _ => (Matrix([[f32::NAN; N]; N]), true),
                };
            }
            3 => {
                for i in 0..3 {
                    for j in 0..3 {
                        let (r0, r1) = (usize::from(i == 0), if i == 2 { 1 } else { 2 });
                        let (c0, c1) = (usize::from(j == 0), if j == 2 { 1 } else { 2 });
                        let d = m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
                        adj[j][i] = if (i + j) % 2 == 0 { d } else { -d };
                    }
                }
            }
            _ => {
                let m4: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| m[i][j]));
                for i in 0..4 {
                    for j in 0..4 {
                        let [a, b, c] = minor(&m4, i, j);
                        let d = (a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1]))
                            + c[0] * (a[1] * b[2] - a[2] * b[1]);
                        adj[j][i] = if (i + j) % 2 == 0 { d } else { -d };
                    }
                }
            }
        }
        let mut det = m[0][0] * adj[0][0];
        for k in 1..N {
            det += m[k][0] * adj[0][k];
        }
        if det == 0.0 {
            return (Matrix([[f32::NAN; N]; N]), true);
        }
        (Matrix(adj.map(|r| r.map(|x| x / det))), false)
    }

    /// The inverse; of a singular matrix the inverse with 1e-8 added to its diagonal, or, still singular, the identity.
    pub fn inverted_safe(self) -> Self {
        self.inverted().unwrap_or_else(|| {
            let mut m = self;
            for i in 0..N {
                m.0[i][i] += 1e-8;
            }
            m.inverted().unwrap_or(Self::IDENTITY)
        })
    }
}

fn resized_64<const N: usize, const M: usize>(m: &[[f64; N]; N]) -> [[f64; M]; M] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j]))
}

/// What a 3x3 and a 4x4 share; each reads the first three rows and columns.
macro_rules! rotations {
    ($t:ty) => {
        impl $t {
            #[inline]
            fn m3(&self) -> M3 {
                std::array::from_fn(|i| std::array::from_fn(|j| self.0[i][j]))
            }

            /// The turn by `angle` (rounded to 32 bits and wrapped) about `axis`; no turn for a zero axis.
            pub fn rotation(angle: f64, axis: Vector3) -> Self {
                Matrix(rotation_m3(&axis.0, angle as f32)).resized()
            }

            /// The turn by `angle` about X, Y or Z.
            pub fn rotation_axis(angle: f64, axis: Axis) -> Self {
                let a = wrap_angle(angle as f32);
                let (s, c) = (sinf(a), cosf(a));
                Matrix(turn3(axis.index(), c, s, -s, 0.0, 1.0)).resized()
            }

            /// Scaled by `factor`, along `axis` only where one is given (a zero one scales nothing).
            pub fn scale(factor: f64, axis: Option<[f64; 3]>) -> Self {
                let eye = widen(&EYE3);
                let m: D3 = match axis {
                    None => eye.map(|r| r.map(|x| x * factor)),
                    Some(n) => {
                        let n = unit_64(n);
                        std::array::from_fn(|i| std::array::from_fn(|j| eye[i][j] + (factor - 1.0) * (n[i] * n[j])))
                    }
                };
                Matrix(narrow(&m)).resized()
            }

            /// Flattened onto the plane square to `axis`.
            pub fn ortho_projection(axis: impl Into<[f64; 3]>) -> Self {
                let n = unit_64(axis.into());
                let m: D3 = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(EYE3[i][j]) - n[i] * n[j]));
                Matrix(narrow(&m)).resized()
            }

            /// The three columns made unit (a 4x4's last row divided by their lengths too).
            #[inline]
            pub fn normalized(self) -> Self {
                Matrix(unit_columns(&self.0))
            }

            #[inline]
            pub fn to_quaternion(&self) -> Quaternion {
                Quaternion(m3_to_quat(&self.m3()))
            }

            /// The angles turning in `order`, the solution nearest `compat` where one is given.
            #[inline]
            pub fn to_euler(&self, order: EulerOrder, compat: Option<Euler>) -> Euler {
                Euler::new(unit_m3_to_euler(&unit_columns(&self.m3()), order, compat.as_ref().map(|e| &e.angles)), order)
            }

            /// The columns' lengths, negative where the matrix mirrors.
            pub fn to_scale(&self) -> Vector3 {
                self.lengths(det3_64(&widen(&self.m3())) < 0.0)
            }

            #[inline]
            fn lengths(&self, mirrored: bool) -> Vector3 {
                let m = &self.0;
                let ln = |j: usize| ((m[0][j] * m[0][j] + m[1][j] * m[1][j]) + m[2][j] * m[2][j]).sqrt();
                Vector(std::array::from_fn(|j| if mirrored { -ln(j) } else { ln(j) }))
            }

            /// Whether the matrix mirrors.
            pub fn is_negative(&self) -> bool {
                det3_64(&widen(&self.m3())) < 0.0
            }

            /// The length of the matrix times the unit diagonal.
            pub fn median_scale(&self) -> f64 {
                let k = 1.0 / 3f64.sqrt();
                exact::norm(&exact::mv(&widen(&self.m3()), &[k; 3]))
            }

            /// Turned by `r` from the left (a 4x4's translation stays).
            pub fn rotate(&mut self, r: impl Into<Rotation>) {
                let m = exact::mm(&r.into().unit_m3(), &widen(&self.m3()));
                for i in 0..3 {
                    for j in 0..3 {
                        self.0[i][j] = m[i][j] as f32;
                    }
                }
            }
        }
    };
}

rotations!(Matrix3);
rotations!(Matrix4);

fn unit_64(n: [f64; 3]) -> [f64; 3] {
    let ln = exact::norm(&n);
    if ln != 0.0 { n.map(|x| x / ln) } else { n }
}

/// The turn by `angle` about `axis`, in 32 bits.
#[inline]
pub(crate) fn rotation_m3(axis: &[f32; 3], angle: f32) -> M3 {
    let n = normalized_32(axis);
    if n == [0.0; 3] {
        return EYE3;
    }
    let a = wrap_angle(angle);
    let (s, c) = (sinf(a), cosf(a));
    let i = 1.0 - c;
    let [x, y, z] = n;
    let nn = |u: f32, v: f32| (u * v) * i;
    let (xs, ys, zs) = (x * s, y * s, z * s);
    [
        [nn(x, x) + c, nn(x, y) - zs, nn(x, z) + ys],
        [nn(x, y) + zs, nn(y, y) + c, nn(y, z) - xs],
        [nn(x, z) - ys, nn(y, z) + xs, nn(z, z) + c],
    ]
}

impl Matrix2 {
    pub fn rotation(angle: f64) -> Self {
        let (s, c) = (angle.sin(), angle.cos());
        [[c, -s], [s, c]].into()
    }
}

impl Matrix4 {
    pub fn from_translation(v: Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.set_translation(v);
        m
    }

    #[inline]
    pub fn translation(&self) -> Vector3 {
        Vector([self.0[0][3], self.0[1][3], self.0[2][3]])
    }

    pub fn set_translation(&mut self, v: Vector3) {
        for i in 0..3 {
            self.0[i][3] = v.0[i];
        }
    }

    /// Scale, then rotation, then translation; a part not given leaves things as they are. The rotation is taken as it
    /// stands: a quaternion or a matrix is not made unit. The scale multiplies in 64 bits before the one rounding.
    pub fn loc_rot_scale(loc: Option<Vector3>, rot: Option<Rotation>, scale: Option<[f64; 3]>) -> Self {
        let mut r = rot.map_or(widen(&EYE3), |r| r.raw_m3());
        if let Some(s) = scale {
            for row in &mut r {
                for j in 0..3 {
                    row[j] *= s[j];
                }
            }
        }
        let mut m: Self = Matrix(narrow(&r)).resized();
        if let Some(v) = loc {
            m.set_translation(v);
        }
        m
    }

    /// Location, rotation and scale (all negative where the matrix mirrors).
    #[inline]
    pub fn decompose(&self) -> (Vector3, Quaternion, Vector3) {
        let m = self.m3();
        (self.translation(), Quaternion(m3_to_quat(&m)), self.lengths(det3_32(&m) < 0.0))
    }
}

impl<const N: usize> Mul for Matrix<N> {
    type Output = Self;
    /// The matrix product (Python's `@`).
    #[inline]
    fn mul(self, o: Self) -> Self {
        Matrix(mul_rows(&self.0, &o.0))
    }
}

impl<const N: usize> MulAssign for Matrix<N> {
    /// The product of the exact 64-bit products, rounded once (as Python's `@=`).
    fn mul_assign(&mut self, o: Self) {
        *self = exact::mm(&self.to_f64(), &o.to_f64()).into();
    }
}

impl<const N: usize> Mul<Vector<N>> for Matrix<N> {
    type Output = Vector<N>;
    /// 32-bit products summed in 64 bits, rounded once.
    #[inline]
    fn mul(self, v: Vector<N>) -> Vector<N> {
        Vector(std::array::from_fn(|i| Vector(self.0[i]).dot(v) as f32))
    }
}

impl Mul<Vector3> for Matrix4 {
    type Output = Vector3;
    /// A point: w = 1, the translation added last, no divide.
    #[inline]
    fn mul(self, v: Vector3) -> Vector3 {
        Vector(point(&self.0, &v.0))
    }
}

/// A row vector times the matrix.
impl<const N: usize> Mul<Matrix<N>> for Vector<N> {
    type Output = Vector<N>;
    fn mul(self, m: Matrix<N>) -> Vector<N> {
        exact::vm(&self.to_f64(), &m.to_f64()).into()
    }
}

/// A row vector (w = 1) times a 4x4, its xyz.
impl Mul<Matrix4> for Vector3 {
    type Output = Vector3;
    fn mul(self, m: Matrix4) -> Vector3 {
        let v: Vector4 = self.to_4d() * m;
        v.to_3d()
    }
}

/// Every entry times `k`, the factor in 64 bits.
impl<const N: usize> Mul<f64> for Matrix<N> {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        self.to_f64().map(|r| r.map(|x| x * k)).into()
    }
}

impl<const N: usize> Add for Matrix<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Matrix(std::array::from_fn(|i| std::array::from_fn(|j| self.0[i][j] + o.0[i][j])))
    }
}

impl<const N: usize> Sub for Matrix<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Matrix(std::array::from_fn(|i| std::array::from_fn(|j| self.0[i][j] - o.0[i][j])))
    }
}
