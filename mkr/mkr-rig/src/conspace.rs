//! The spaces a constraint reads its owner's and its target's matrices in, and the blend of a constraint's result by
//! its influence, as Blender 4.2 has them.
//!
//! A pose bone's spaces ([`convert_bone`]), all for a matrix `M`:
//! - `WORLD`: `A * pose`, `A` the armature object's world matrix;
//! - `POSE`: the armature's space (`pose_bone.matrix`);
//! - `LOCAL_WITH_PARENT`: the bone's rest frame, `rest⁻¹ * pose` (the rest `bone.matrix_local`);
//! - `LOCAL`: the bone's basis space, the inverse of its [`ParentTransform`](crate::bone::ParentTransform);
//! - `LOCAL_OWNER_ORIENT` (a target's only): `LOCAL` turned into the owner bone's rest orientation,
//!   `D * local * D⁻¹` with `D` the rotation of `owner_rest⁻¹ * rest` (of `rest` alone when the owner is an object).
//!
//! Every conversion here goes to the pose space and from it (the same maps as Blender's in exact arithmetic; the
//! rounding differs in the last bits).
//!
//! An object's spaces ([`convert_object`]): `WORLD`, and `LOCAL`, which for a parented object is the space of
//! `parent.matrix_world * matrix_parent_inverse` (for a parent bone too: Blender takes the parent OBJECT's matrix,
//! the armature's, not the bone's), and for an object without parent is the world turned by the object's own
//! rotation (the axes of its `matrix_basis`, each made unit, a negative scale flipping its axis). Between any other two
//! spaces Blender leaves an object's matrix as it is, and so do we. `CUSTOM` space is not implemented (an `Err`).
//!
//! The blend ([`blend`]): after a constraint, Blender mixes the owner's world matrix before it and after it by the
//! influence. The location is interpolated linearly. The 3x3 is split by polar decomposition `M = U P` (`U` the
//! nearest rotation, `P` symmetric: the scale and shear in `U`'s frame), a mirrored `U` taken as `-U` with `-P`; the
//! rotations are slerped as quaternions by the shorter way (linearly, without renormalising, when the quaternions'
//! dot is within 1e-4 of 1), `P` is interpolated entry by entry, and the result is `U(t) P(t)`. An influence of 0
//! leaves the owner as it was (Blender skips the constraint); 1 takes the result as it is.
//!
//! Measured against Blender (tests/data/conspace): bone conversions within 1.1e-6, object conversions and
//! `LOCAL_OWNER_ORIENT` within 5e-7, the blend within 1.2e-6. A matrix with a zero scale has no unique polar rotation:
//! ours completes it by cross products, Blender's SVD by its own choice (untested; may differ).

use anyhow::{Result, bail};

use crate::bone::ParentTransform;
use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4};

/// A constraint's space (Blender's `owner_space` / `target_space`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    World,
    Pose,
    LocalWithParent,
    Local,
    LocalOwnerOrient,
    Custom,
}

impl Space {
    /// From Blender's identifier (`"WORLD"`, `"POSE"`, `"LOCAL_WITH_PARENT"`, `"LOCAL"`, `"LOCAL_OWNER_ORIENT"`,
    /// `"CUSTOM"`).
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "WORLD" => Self::World,
            "POSE" => Self::Pose,
            "LOCAL_WITH_PARENT" => Self::LocalWithParent,
            "LOCAL" => Self::Local,
            "LOCAL_OWNER_ORIENT" => Self::LocalOwnerOrient,
            "CUSTOM" => Self::Custom,
            _ => bail!("constraint space {name:?} is not implemented"),
        })
    }
}

/// What a pose bone's spaces are made of, at one evaluation.
#[derive(Clone, Copy, Debug)]
pub struct BoneSpaces {
    /// The armature object's world matrix.
    pub armature_world: DMat4,
    /// The bone's rest matrix in armature space (`bone.matrix_local`).
    pub rest: DMat4,
    /// The bone's parent transform now (from its rest and its parent's rest and pose matrix).
    pub parent: ParentTransform,
}

/// What an object's `LOCAL` space is made of.
#[derive(Clone, Copy, Debug)]
pub enum ObjectSpaces {
    /// A parented object: `parent.matrix_world * matrix_parent_inverse` (for a bone parent, the armature object's
    /// `matrix_world`, not the bone's).
    Parented(DMat4),
    /// An object without parent: its own `matrix_basis`.
    Free(DMat4),
}

fn custom() -> anyhow::Error {
    anyhow::anyhow!("constraint space CUSTOM is not implemented")
}

/// `m` of a pose bone from space `from` to space `to`. `owner_rest` is the constraint's owner bone's rest matrix,
/// for a target's `LOCAL_OWNER_ORIENT` (`None` when the owner is an object).
pub fn convert_bone(b: &BoneSpaces, owner_rest: Option<&DMat4>, m: &DMat4, from: Space, to: Space) -> Result<DMat4> {
    if from == to {
        return Ok(*m);
    }
    if from == Space::Custom || to == Space::Custom {
        return Err(custom());
    }
    let orient = || {
        let mut d = match owner_rest {
            Some(o) => o.inverse() * b.rest,
            None => b.rest,
        };
        d.w_axis = DVec4::W;
        d
    };
    // To the pose space, then from it.
    let pose = match from {
        Space::World => b.armature_world.inverse() * *m,
        Space::Pose => *m,
        Space::LocalWithParent => b.rest * *m,
        Space::Local => b.parent.apply(m),
        Space::LocalOwnerOrient => {
            let d = orient();
            b.parent.apply(&(d.inverse() * *m * d))
        }
        Space::Custom => unreachable!(),
    };
    Ok(match to {
        Space::World => b.armature_world * pose,
        Space::Pose => pose,
        Space::LocalWithParent => b.rest.inverse() * pose,
        Space::Local => b.parent.inverse().apply(&pose),
        Space::LocalOwnerOrient => {
            let d = orient();
            d * b.parent.inverse().apply(&pose) * d.inverse()
        }
        Space::Custom => unreachable!(),
    })
}

/// `m` of an object from space `from` to space `to` (only `WORLD` and `LOCAL` differ; see the module's comment).
pub fn convert_object(o: &ObjectSpaces, m: &DMat4, from: Space, to: Space) -> Result<DMat4> {
    if from == to {
        return Ok(*m);
    }
    if from == Space::Custom || to == Space::Custom {
        return Err(custom());
    }
    let frame = || match o {
        ObjectSpaces::Parented(p) => *p,
        ObjectSpaces::Free(basis) => {
            let unit = |v: DVec4| {
                let v = v.truncate();
                let len_sq = v.length_squared();
                if len_sq > 1e-35 { (v / len_sq.sqrt()).extend(0.0) } else { DVec4::ZERO }
            };
            DMat4::from_cols(unit(basis.x_axis), unit(basis.y_axis), unit(basis.z_axis), DVec4::W)
        }
    };
    Ok(match (from, to) {
        (Space::World, Space::Local) => frame().inverse() * *m,
        (Space::Local, Space::World) => frame() * *m,
        _ => *m,
    })
}

/// The owner's world matrix after a constraint of this influence: `old` before it, `new` the constraint's result.
pub fn blend(old: &DMat4, new: &DMat4, influence: f64) -> DMat4 {
    if influence <= 0.0 {
        return *old;
    }
    if influence >= 1.0 {
        return *new;
    }
    let t = influence;
    let (ua, pa) = polar(DMat3::from_mat4(*old));
    let (ub, pb) = polar(DMat3::from_mat4(*new));
    let qa = DQuat::from_mat3(&ua);
    let mut qb = DQuat::from_mat3(&ub);
    let mut dot = qa.dot(qb);
    if dot < 0.0 {
        dot = -dot;
        qb = -qb;
    }
    let (wa, wb) = if 1.0 - dot > 1e-4 {
        let angle = dot.acos();
        let s = angle.sin();
        (((1.0 - t) * angle).sin() / s, (t * angle).sin() / s)
    } else {
        (1.0 - t, t)
    };
    let q = qa * wa + qb * wb;
    let p = DMat3::from_cols(
        pa.x_axis * (1.0 - t) + pb.x_axis * t,
        pa.y_axis * (1.0 - t) + pb.y_axis * t,
        pa.z_axis * (1.0 - t) + pb.z_axis * t,
    );
    let mut out = DMat4::from_mat3(quat_mat3(q) * p);
    out.w_axis = (old.w_axis.truncate() * (1.0 - t) + new.w_axis.truncate() * t).extend(1.0);
    out
}

/// The rotation matrix of a quaternion as it is, unnormalised (`2 q q*` terms over a unit diagonal).
fn quat_mat3(q: DQuat) -> DMat3 {
    let (x, y, z, w) = (q.x, q.y, q.z, q.w);
    DMat3::from_cols(
        DVec3::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        DVec3::new(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        DVec3::new(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    )
}

/// `m = U P`: `U` a proper rotation, `P` symmetric (negative definite parts where `m` mirrors). From the
/// eigenvectors `V` and eigenvalues `σ²` of `mᵀm`: `P = V σ Vᵀ`, `U = W Vᵀ` with `W`'s columns `m v / σ` (completed
/// by cross products where `σ` vanishes).
fn polar(m: DMat3) -> (DMat3, DMat3) {
    let (vals, v) = symmetric_eigen(m.transpose() * m);
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
    let vs = [v.col(idx[0]), v.col(idx[1]), v.col(idx[2])];
    let sigma = [vals[idx[0]].max(0.0).sqrt(), vals[idx[1]].max(0.0).sqrt(), vals[idx[2]].max(0.0).sqrt()];
    let tiny = sigma[0] * 1e-12;
    let mut w = [DVec3::ZERO; 3];
    for k in 0..3 {
        if sigma[k] > tiny && sigma[k] > 0.0 {
            w[k] = m * vs[k] / sigma[k];
        }
    }
    if sigma[0] <= 0.0 {
        w[0] = DVec3::X;
    }
    if !(sigma[1] > tiny && sigma[1] > 0.0) {
        w[1] = w[0].any_orthonormal_vector();
    }
    if !(sigma[2] > tiny && sigma[2] > 0.0) {
        w[2] = w[0].cross(w[1]);
    }
    let mut u = DMat3::ZERO;
    let mut p = DMat3::ZERO;
    for k in 0..3 {
        u += outer(w[k], vs[k]);
        p += outer(vs[k], vs[k]) * sigma[k];
    }
    if u.determinant() < 0.0 {
        u = -u;
        p = -p;
    }
    (u, p)
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Eigenvalues and eigenvectors (the columns) of a symmetric 3x3, by Jacobi rotations.
fn symmetric_eigen(s: DMat3) -> ([f64; 3], DMat3) {
    let mut a = s.to_cols_array_2d();
    let mut v = DMat3::IDENTITY.to_cols_array_2d();
    let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off <= scale * 1e-18 || off == 0.0 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            // The turn in the (p, q) plane that zeroes a[p][q].
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (kp, kq) = (a[k][p], a[k][q]);
                a[k][p] = c * kp - s * kq;
                a[k][q] = s * kp + c * kq;
            }
            for k in 0..3 {
                let (pk, qk) = (a[p][k], a[q][k]);
                a[p][k] = c * pk - s * qk;
                a[q][k] = s * pk + c * qk;
            }
            // v holds columns: v[col][row]; the eigenvector columns turn as v J.
            let (vp, vq) = (v[p], v[q]);
            for r in 0..3 {
                v[p][r] = c * vp[r] - s * vq[r];
                v[q][r] = s * vp[r] + c * vq[r];
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], DMat3::from_cols_array_2d(&v))
}

// Blender's own 32-bit arithmetic for the constraint spaces and the blend, bit for bit, found from its numbers alone
// (`tests/data/conspace/bits_*.json`: 8,640 `Object.convert_space` results and 362 constrained bones of armatures near
// the origin, 430 m from it and scaled):
// - an inverse is `bone::inverse_f32`, a product `bone::mul_f32` (pairwise sums);
// - WORLD to POSE is `inverse(armature world) · m`, POSE to WORLD `armature world · m`; LOCAL_WITH_PARENT is
//   `inverse(rest) · m` from POSE, `rest · m` to it; LOCAL is the 32-bit parent transform (`ParentTransform32`) and its
//   inverse (`ParentTransform32::inverse`); every conversion goes through POSE (as Blender's does).
// - a bone's constraints work on `armature world · pose` and give back `inverse(armature world) · result`, both 32-bit
//   products (with an inverse formed once), even when every constraint is muted; a connected bone then gets back the
//   location it had before its constraints;
// - the blend: the 3x3 parts polar-decomposed from Eigen's two-sided Jacobi SVD in 32 bits (`U = W Vᵀ`,
//   `P = (V S) Vᵀ`, 3x3 products summed in order), a mirrored `U` negated with `P`, `U` to a quaternion (columns made
//   unit, then the largest of the four squared terms chosen by sign tests, the quaternion renormalised only when its
//   squared length is 6e-4 or more away from 1), the 32-bit slerp (`acos`, `sin` the C library's), the quaternion's
//   matrix in 64 bits rounded once, `P` and the location as `(1 - t) a + t b`, and `U P` a 3x3 product.

use crate::bone::{ParentTransform32, inverse_f32, mul_f32, quat_as_is_mat3_f32};
use glam::{Mat3, Mat4, Vec3};

/// [`BoneSpaces`] in 32 bits (Blender's float32 numbers).
#[derive(Clone, Copy, Debug)]
pub struct BoneSpaces32 {
    pub armature_world: Mat4,
    /// `inverse_f32(armature_world)`, formed once.
    pub armature_world_inverse: Mat4,
    /// `bone.matrix_local`.
    pub rest: Mat4,
    pub parent: ParentTransform32,
}

impl BoneSpaces32 {
    pub fn new(armature_world: Mat4, rest: Mat4, parent: ParentTransform32) -> Self {
        Self { armature_world, armature_world_inverse: inverse_f32(&armature_world), rest, parent }
    }
}

/// [`convert_bone`] as Blender computes it in 32 bits: bit for bit between WORLD, POSE, LOCAL_WITH_PARENT and LOCAL.
/// `LOCAL_OWNER_ORIENT` follows the same 32-bit products (the orientation `D = inverse(owner_rest) · rest` without its
/// translation, `D · m · inverse(D)`) but is not proved bitwise.
pub fn convert_bone_f32(b: &BoneSpaces32, owner_rest: Option<&Mat4>, m: &Mat4, from: Space, to: Space) -> Result<Mat4> {
    if from == to {
        return Ok(*m);
    }
    if from == Space::Custom || to == Space::Custom {
        return Err(custom());
    }
    let orient = || {
        let mut d = match owner_rest {
            Some(o) => mul_f32(&inverse_f32(o), &b.rest),
            None => b.rest,
        };
        d.w_axis = glam::Vec4::W;
        d
    };
    let pose = match from {
        Space::World => mul_f32(&b.armature_world_inverse, m),
        Space::Pose => *m,
        Space::LocalWithParent => mul_f32(&b.rest, m),
        Space::Local => b.parent.apply(m),
        Space::LocalOwnerOrient => {
            let d = orient();
            b.parent.apply(&mul_f32(&mul_f32(&inverse_f32(&d), m), &d))
        }
        Space::Custom => unreachable!(),
    };
    Ok(match to {
        Space::World => mul_f32(&b.armature_world, &pose),
        Space::Pose => pose,
        Space::LocalWithParent => mul_f32(&inverse_f32(&b.rest), &pose),
        Space::Local => b.parent.inverse().apply(&pose),
        Space::LocalOwnerOrient => {
            let d = orient();
            mul_f32(&mul_f32(&d, &b.parent.inverse().apply(&pose)), &inverse_f32(&d))
        }
        Space::Custom => unreachable!(),
    })
}

/// [`blend`] as Blender computes it in 32 bits, bit for bit.
pub fn blend_f32(old: &Mat4, new: &Mat4, influence: f32) -> Mat4 {
    if influence <= 0.0 {
        return *old;
    }
    if influence >= 1.0 {
        return *new;
    }
    let t = influence;
    let s = 1.0 - t;
    let (mut ua, mut pa) = polar_f32(&Mat3::from_mat4(*old));
    let (mut ub, mut pb) = polar_f32(&Mat3::from_mat4(*new));
    if det3_f32(&ua) < 0.0 {
        ua = ua * -1.0;
        pa = pa * -1.0;
    }
    if det3_f32(&ub) < 0.0 {
        ub = ub * -1.0;
        pb = pb * -1.0;
    }
    let q = slerp_f32(rotation_quat_f32(&ua), rotation_quat_f32(&ub), t);
    let p = Mat3::from_cols(pa.x_axis * s + pb.x_axis * t, pa.y_axis * s + pb.y_axis * t, pa.z_axis * s + pb.z_axis * t);
    let mut out = Mat4::from_mat3(mul3_f32(&quat_as_is_mat3_f32(q), &p));
    out.w_axis = (old.w_axis.truncate() * s + new.w_axis.truncate() * t).extend(1.0);
    out
}

/// `a · b` of 3x3 matrices in 32 bits, each entry's three terms summed in order.
fn mul3_f32(a: &Mat3, b: &Mat3) -> Mat3 {
    let col = |c: Vec3| (a.x_axis * c.x + a.y_axis * c.y) + a.z_axis * c.z;
    Mat3::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis))
}

fn det3_f32(m: &Mat3) -> f32 {
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    a.x * (b.y * c.z - c.y * b.z) - b.x * (a.y * c.z - c.y * a.z) + c.x * (a.y * b.z - b.y * a.z)
}

/// The polar decomposition `m = U P` from the 32-bit SVD `m = W S Vᵀ`: `U = W Vᵀ`, `P = (V S) Vᵀ`.
fn polar_f32(m: &Mat3) -> (Mat3, Mat3) {
    let (w, s, v) = svd3_f32(m);
    let vt = v.transpose();
    (mul3_f32(&w, &vt), mul3_f32(&mul3_f32(&v, &Mat3::from_diagonal(s)), &vt))
}

/// A plane rotation `(c, s)` of the two-sided Jacobi SVD.
#[derive(Clone, Copy)]
struct Turn {
    c: f32,
    s: f32,
}

impl Turn {
    fn transposed(self) -> Self {
        Turn { c: self.c, s: -self.s }
    }

    fn then(self, o: Turn) -> Self {
        Turn { c: self.c * o.c - self.s * o.s, s: self.c * o.s + self.s * o.c }
    }

    /// The turn that makes the symmetric 2x2 `[[x, y], [y, z]]` diagonal (none when `y` is below the smallest normal).
    fn diagonalizing(x: f32, y: f32, z: f32) -> Self {
        let deno = 2.0 * y.abs();
        if deno < f32::MIN_POSITIVE {
            return Turn { c: 1.0, s: 0.0 };
        }
        let tau = (x - z) / deno;
        let w = (tau * tau + 1.0).sqrt();
        let t = if tau > 0.0 { 1.0 / (tau + w) } else { 1.0 / (tau - w) };
        let sign_t = if t > 0.0 { 1.0 } else { -1.0 };
        let n = 1.0 / (t * t + 1.0).sqrt();
        Turn { c: n, s: -sign_t * (y / y.abs()) * t.abs() * n }
    }
}

/// Rows `p` and `q` of `m` (row-major) turned: `(c x + s y, -s x + c y)`.
fn turn_rows(m: &mut [[f32; 3]; 3], p: usize, q: usize, j: Turn) {
    for k in 0..3 {
        let (x, y) = (m[p][k], m[q][k]);
        m[p][k] = j.c * x + j.s * y;
        m[q][k] = -j.s * x + j.c * y;
    }
}

/// Columns `p` and `q` of `m` (row-major) turned by `j` from the right (`m J`).
fn turn_cols(m: &mut [[f32; 3]; 3], p: usize, q: usize, j: Turn) {
    let j = j.transposed();
    for row in m.iter_mut() {
        let (x, y) = (row[p], row[q]);
        row[p] = j.c * x + j.s * y;
        row[q] = -j.s * x + j.c * y;
    }
}

/// The 3x3 SVD `m = W diag(s) Vᵀ` as Eigen's two-sided Jacobi SVD computes it in 32 bits (singular values descending).
fn svd3_f32(m: &Mat3) -> (Mat3, Vec3, Mat3) {
    let cols = m.to_cols_array_2d();
    let scale = cols.iter().flatten().fold(0.0f32, |a, &v| a.max(v.abs()));
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let mut a = [[0.0f32; 3]; 3]; // row-major
    for (c, col) in cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            a[r][c] = v / scale;
        }
    }
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (mut u, mut v) = (id, id);
    let mut max_diag = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
    let mut finished = false;
    while !finished {
        finished = true;
        for p in 1..3 {
            for q in 0..p {
                let threshold = f32::MIN_POSITIVE.max(2.0 * f32::EPSILON * max_diag);
                if a[p][q].abs() > threshold || a[q][p].abs() > threshold {
                    finished = false;
                    // The 2x2 block made symmetric by a first turn, then diagonalised.
                    let mut block = [[a[p][p], a[p][q], 0.0], [a[q][p], a[q][q], 0.0], [0.0; 3]];
                    let (t, d) = (block[0][0] + block[1][1], block[1][0] - block[0][1]);
                    let first = if d.abs() < f32::MIN_POSITIVE {
                        Turn { c: 1.0, s: 0.0 }
                    } else {
                        let ratio = t / d;
                        let h = (1.0 + ratio * ratio).sqrt();
                        Turn { c: ratio / h, s: 1.0 / h }
                    };
                    turn_rows(&mut block, 0, 1, first);
                    let right = Turn::diagonalizing(block[0][0], block[0][1], block[1][1]);
                    let left = first.then(right.transposed());
                    turn_rows(&mut a, p, q, left);
                    turn_cols(&mut u, p, q, left.transposed());
                    turn_cols(&mut a, p, q, right);
                    turn_cols(&mut v, p, q, right);
                    max_diag = max_diag.max(a[p][p].abs().max(a[q][q].abs()));
                }
            }
        }
    }
    let mut s = [0.0f32; 3];
    for i in 0..3 {
        s[i] = a[i][i].abs();
        if a[i][i] < 0.0 {
            for row in u.iter_mut() {
                row[i] = -row[i];
            }
        }
    }
    for x in s.iter_mut() {
        *x *= scale;
    }
    for i in 0..3 {
        let mut pos = i;
        for k in i + 1..3 {
            if s[k] > s[pos] {
                pos = k;
            }
        }
        if s[pos] == 0.0 {
            break;
        }
        if pos != i {
            s.swap(i, pos);
            for row in u.iter_mut().chain(v.iter_mut()) {
                row.swap(i, pos);
            }
        }
    }
    let mat = |r: [[f32; 3]; 3]| Mat3::from_cols_array_2d(&r).transpose();
    (mat(u), Vec3::from_array(s), mat(v))
}

/// A rotation matrix's quaternion `(w, x, y, z)` as Blender forms it in 32 bits (`mat3_to_quat`: the columns made
/// unit first).
pub(crate) fn rotation_quat_f32(u: &Mat3) -> [f32; 4] {
    let unit = |v: Vec3| {
        let d = (v.x * v.x + v.y * v.y) + v.z * v.z;
        if d > 1e-35 { v * (1.0 / d.sqrt()) } else { Vec3::ZERO }
    };
    normalized_quat_f32(&Mat3::from_cols(unit(u.x_axis), unit(u.y_axis), unit(u.z_axis)))
}

/// The quaternion `(w, x, y, z)` of a rotation matrix whose columns are unit, as Blender forms it in 32 bits
/// (`mat3_normalized_to_quat_fast`).
pub(crate) fn normalized_quat_f32(u: &Mat3) -> [f32; 4] {
    let m = u.to_cols_array_2d(); // [column][row]
    let mut q = [0.0f32; 4];
    // The component of the largest magnitude first (from the diagonal's signs), then the rest from the off-diagonal
    // sums and differences; `w` kept non-negative.
    let (big, trace, flip, rest): (usize, f32, bool, [(usize, f32); 3]);
    if m[2][2] < 0.0 {
        if m[0][0] > m[1][1] {
            trace = ((1.0 + m[0][0]) - m[1][1]) - m[2][2];
            big = 1;
            flip = m[1][2] < m[2][1];
            rest = [(0, m[1][2] - m[2][1]), (2, m[0][1] + m[1][0]), (3, m[2][0] + m[0][2])];
        } else {
            trace = ((1.0 - m[0][0]) + m[1][1]) - m[2][2];
            big = 2;
            flip = m[2][0] < m[0][2];
            rest = [(0, m[2][0] - m[0][2]), (1, m[0][1] + m[1][0]), (3, m[1][2] + m[2][1])];
        }
    } else if m[0][0] < -m[1][1] {
        trace = ((1.0 - m[0][0]) - m[1][1]) + m[2][2];
        big = 3;
        flip = m[0][1] < m[1][0];
        rest = [(0, m[0][1] - m[1][0]), (1, m[2][0] + m[0][2]), (2, m[1][2] + m[2][1])];
    } else {
        trace = ((1.0 + m[0][0]) + m[1][1]) + m[2][2];
        big = 0;
        flip = false;
        rest = [(1, m[1][2] - m[2][1]), (2, m[2][0] - m[0][2]), (3, m[0][1] - m[1][0])];
    }
    let mut s = 2.0 * trace.sqrt();
    if flip {
        s = -s;
    }
    q[big] = 0.25 * s;
    let r = 1.0 / s;
    for (i, v) in rest {
        q[i] = v * r;
    }
    if trace == 1.0 && rest.iter().all(|&(i, _)| q[i] == 0.0) {
        q[big] = 1.0;
    }
    let len_sq = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3];
    if (len_sq - 1.0).abs() >= 0.0002 * 3.0 {
        let n = len_sq.sqrt();
        if n != 0.0 {
            let r = 1.0 / n;
            q = q.map(|v| v * r);
        } else {
            q = [0.0, 1.0, 0.0, 0.0];
        }
    }
    q
}

/// The 32-bit slerp the shorter way; within 1e-4 of the same rotation (`1 - |dot|`) the plain weights `1 - t`, `t`.
pub(crate) fn slerp_f32(mut a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let mut cos = ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3];
    if cos < 0.0 {
        cos = -cos;
        a = a.map(|v| -v);
    }
    let (wa, wb) = if 1.0 - cos > 0.0001 {
        let angle = cos.acos();
        let sin = angle.sin();
        (((1.0 - t) * angle).sin() / sin, (t * angle).sin() / sin)
    } else {
        (1.0 - t, t)
    };
    [wa * a[0] + wb * b[0], wa * a[1] + wb * b[1], wa * a[2] + wb * b[2], wa * a[3] + wb * b[3]]
}
