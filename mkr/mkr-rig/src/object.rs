//! An object's world matrix from its channels and its parent (an object or a bone), as Blender gives it before
//! constraints, and a camera's numbers and projection.
//!
//! - The basis (`Object.matrix_basis`) is `T · R · S`: `T` the translation by `location + delta_location`, `S` the
//!   diagonal of `scale ∘ delta_scale` (componentwise), `R = R_delta · R_rot`. Both rotations are read in the object's
//!   `rotation_mode`: an Euler order reads `rotation_euler` and `delta_rotation_euler` in that order; `QUATERNION`
//!   reads both quaternions, each made unit first (a zero quaternion reads as a half turn about X, `(0, 1, 0, 0)`);
//!   `AXIS_ANGLE` reads `rotation_axis_angle` (a zero axis is no rotation) and has no delta rotation.
//! - A parented object's world is `P · matrix_parent_inverse · basis`, `P` what its parent gives ([`Parent`]): an
//!   object's world (`parent_type` `OBJECT`, `ARMATURE`, `LATTICE`); for `BONE`, the armature object's world times the
//!   bone's pose matrix carried to the bone's posed TAIL (the translation plus the pose matrix's Y column times the
//!   bone's rest length: a pose scale stretches the offset), or with `use_relative_parent` the bone's deformation
//!   (`pose_bone.matrix · bone.matrix_local⁻¹`, what an armature does to a vertex it moves) in place of all that.
//! - Not implemented ([`ParentKind::from_blender`] refuses them): vertex parents (`VERTEX`, `VERTEX_3`) and an
//!   `OBJECT` parent that is a curve with `use_path` (the child follows the path). Blender 4.2 has no slow parent.
//!   Rigid bodies, which replace the matrix, are the scene's to refuse.
//!
//! Against Blender's 32-bit numbers (`tests/data/object`): the 64-bit path's world matrices four deep and on bones
//! agree within 5e-6, camera projections and view-projections within 5e-6. The 32-bit path ([`matrix_basis_f32`],
//! [`world_matrix_f32`]) does Blender's own arithmetic and gives its bits: every one of 12,000 random objects (of
//! them 2,000 within a hair of quarter turns), and on the bench every object without constraints on every frame
//! (617 objects, 3101 frames; `bench13_objects_bit_equal`). The write direction, [`apply_world`] (what
//! `Object.matrix_world = M` stores), gives Blender's bits too: every channel of 4,860 recorded placements.

use anyhow::{bail, Result};

use glam::{Mat3, Mat4, Vec3, Vec4};

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4, EulerOrder, RotationMode};

/// An object's transform channels on a frame, Blender's `Object` properties of these names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels {
    pub location: DVec3,
    pub rotation_mode: RotationMode,
    pub rotation_euler: DVec3,
    /// As stored: need not be unit.
    pub rotation_quaternion: DQuat,
    /// Blender's `(angle, x, y, z)`; the axis need not be unit.
    pub rotation_axis_angle: [f64; 4],
    pub scale: DVec3,
    pub delta_location: DVec3,
    pub delta_rotation_euler: DVec3,
    /// As stored: need not be unit.
    pub delta_rotation_quaternion: DQuat,
    pub delta_scale: DVec3,
}

impl Default for Channels {
    /// A new object's channels: no transform, rotation mode `XYZ`.
    fn default() -> Self {
        Self {
            location: DVec3::ZERO,
            rotation_mode: RotationMode::Euler(EulerOrder::Xyz),
            rotation_euler: DVec3::ZERO,
            rotation_quaternion: DQuat::IDENTITY,
            rotation_axis_angle: [0.0, 0.0, 1.0, 0.0],
            scale: DVec3::ONE,
            delta_location: DVec3::ZERO,
            delta_rotation_euler: DVec3::ZERO,
            delta_rotation_quaternion: DQuat::IDENTITY,
            delta_scale: DVec3::ONE,
        }
    }
}

/// The rotation of a quaternion as Blender reads a stored one: made unit first, a zero one a half turn about X.
pub fn quat_mat3(q: DQuat) -> DMat3 {
    let n = q.length();
    let unit = if n == 0.0 { DQuat::from_xyzw(1.0, 0.0, 0.0, 0.0) } else { q / n };
    DMat3::from_quat(unit)
}

/// The rotation by `angle` radians about `axis` (need not be unit; a zero axis is no rotation).
pub fn axis_angle_mat3(axis: DVec3, angle: f64) -> DMat3 {
    let n = axis.length();
    if n == 0.0 {
        return DMat3::IDENTITY;
    }
    DMat3::from_axis_angle(axis / n, angle)
}

/// The object's rotation, its delta rotation and then its rotation (`R_delta · R_rot`).
pub fn rotation_mat3(c: &Channels) -> DMat3 {
    match c.rotation_mode {
        RotationMode::Euler(order) => order.mat3(c.delta_rotation_euler.to_array()) * order.mat3(c.rotation_euler.to_array()),
        RotationMode::Quaternion => quat_mat3(c.delta_rotation_quaternion) * quat_mat3(c.rotation_quaternion),
        RotationMode::AxisAngle => {
            let [angle, x, y, z] = c.rotation_axis_angle;
            axis_angle_mat3(DVec3::new(x, y, z), angle)
        }
    }
}

/// `Object.matrix_basis`: the object's matrix in its parent's frame (after the parent inverse) from its channels.
pub fn matrix_basis(c: &Channels) -> DMat4 {
    let rs = rotation_mat3(c) * DMat3::from_diagonal(c.scale * c.delta_scale);
    DMat4::from_cols(
        rs.x_axis.extend(0.0),
        rs.y_axis.extend(0.0),
        rs.z_axis.extend(0.0),
        (c.location + c.delta_location).extend(1.0),
    )
}

/// How an object hangs from its parent: Blender's `parent_type`, as far as this module implements it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParentKind {
    /// `OBJECT` (but to a curve following its path), `ARMATURE`, `LATTICE`: the parent object's world matrix.
    Object,
    /// `BONE`: a bone of the parent armature (`parent_bone`).
    Bone,
}

impl ParentKind {
    /// The kind of Blender's `parent_type` `name`; `curve_path` says whether the parent object is a curve whose data
    /// has `use_path` (an `OBJECT` child then follows the path: not implemented).
    pub fn from_blender(name: &str, curve_path: bool) -> Result<Self> {
        Ok(match name {
            "OBJECT" if curve_path => bail!("parent_type OBJECT to a curve with use_path (path following) is not implemented"),
            "OBJECT" | "ARMATURE" | "LATTICE" => Self::Object,
            "BONE" => Self::Bone,
            "VERTEX" | "VERTEX_3" => bail!("parent_type {name} (a vertex parent) is not implemented"),
            _ => bail!("parent_type {name:?} is not implemented"),
        })
    }
}

/// The parent bone's numbers on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneParent {
    /// `pose_bone.matrix`: the bone's pose in armature space, after its constraints and IK.
    pub matrix: DMat4,
    /// `bone.length`: the bone's rest length.
    pub length: f64,
    /// `bone.use_relative_parent`: the child moves with the bone's deformation (pose times rest inverse) instead of
    /// sitting at its posed tail.
    pub use_relative_parent: bool,
    /// `bone.matrix_local`: the bone's rest matrix in armature space; read only with `use_relative_parent`.
    pub matrix_local: DMat4,
}

/// What an object's parent gives it on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Parent {
    /// [`ParentKind::Object`]: the parent object's world matrix.
    Object(DMat4),
    /// [`ParentKind::Bone`]: the armature object's world matrix and the bone.
    Bone { armature: DMat4, bone: BoneParent },
}

/// The frame a parent puts its children in (before their `matrix_parent_inverse`).
pub fn parent_matrix(parent: &Parent) -> DMat4 {
    match parent {
        Parent::Object(world) => *world,
        Parent::Bone { armature, bone } if bone.use_relative_parent => *armature * bone.matrix * bone.matrix_local.inverse(),
        Parent::Bone { armature, bone } => {
            let mut at_tail = bone.matrix;
            at_tail.w_axis += bone.matrix.y_axis * bone.length;
            *armature * at_tail
        }
    }
}

/// An object's world matrix before its constraints: its basis, under its parent if it has one.
pub fn world_matrix(basis: &DMat4, parent: Option<(&Parent, &DMat4)>) -> DMat4 {
    match parent {
        None => *basis,
        Some((p, parent_inverse)) => parent_matrix(p) * *parent_inverse * *basis,
    }
}

// Blender's own 32-bit arithmetic, bit for bit (the sign of a zero included). Found from its numbers alone
// (`tests/data/object/bits_*.json`: 12,000 random objects, 2,000 of them within a hair of quarter turns, where the
// order of the arithmetic shows in the last bit of entries that cancel to nearly zero):
// - an Euler rotation is the product `R3 R2 R1` expanded and formed in 64 bits, rounded once to 32 (below);
// - a quaternion is made unit in 32 bits, `n = sqrt(((w² + x²) + y²) + z²)`, `q · (1 / n)`; its matrix is formed in
//   64 bits from `√2 q` (`a b` products of those, the diagonal `(1 - b²) - c²`), rounded once;
// - an axis-angle rotation is all 32-bit: the axis made unit the same way, `s = sinf(angle)`, `c = cosf(angle)`,
//   `t = 1 - c`, each entry `(a_i a_j) t + c` on the diagonal and `(a_i a_j) t ± a_k s` off it;
// - then two full 3x3 products in 32 bits, each entry's three terms summed in order: the delta rotation times the
//   rotation, that times the diagonal matrix of `scale · delta_scale` (its zero terms set the sign of a zero entry);
//   the translation `location + delta_location`;
// - a 4x4 product sums its four terms in pairs, `(a0 b0 + a1 b1) + (a2 b2 + a3 b3)`; a child's world is
//   `(P · parent_inverse) · basis`, the bone parent's `P = armature · T`, `T` the pose matrix with
//   `translation + Y column · length` (32-bit).
// The inputs are Blender's stored float32 numbers (in 64-bit carriers: casting them is exact).

/// `a · b` as Blender forms a 4x4 product in 32 bits.
pub fn mul_f32(a: &Mat4, b: &Mat4) -> Mat4 {
    let col = |c: Vec4| (a.x_axis * c.x + a.y_axis * c.y) + (a.z_axis * c.z + a.w_axis * c.w);
    Mat4::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis), col(b.w_axis))
}

/// `a · b` of 3x3 matrices, each entry's three terms summed in order, 32-bit.
fn mul3_f32(a: &Mat3, b: &Mat3) -> Mat3 {
    let col = |c: Vec3| a.x_axis * c.x + a.y_axis * c.y + a.z_axis * c.z;
    Mat3::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis))
}

/// An Euler rotation as Blender forms it: in 64 bits, rounded once.
///
/// Rename the axes so that the turning order's are x, y, z (angles `a`, `b`, `h` about them). The rotation is then
/// `Rz(h) Ry(b) Rx(a)`, which multiplied out is, with `c_ = cos`, `s_ = sin`:
///   `[cb ch, sb (sa ch) - ca sh, sb (ca ch) + sa sh]`
///   `[cb sh, sb (sa sh) + ca ch, sb (ca sh) - sa ch]`
///   `[-sb,   cb sa,              cb ca]`
/// each product formed as bracketed. An order that is an odd permutation of X, Y, Z mirrors the renaming; it is the
/// same matrix with all three angles negated.
fn euler_mat3_f32(e: DVec3, order: EulerOrder) -> Mat3 {
    let [i, j, k] = order.axes();
    let odd = matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx);
    let angle = |axis: usize| if odd { -e[axis] } else { e[axis] };
    let ((sa, ca), (sb, cb), (sh, ch)) = (angle(i).sin_cos(), angle(j).sin_cos(), angle(k).sin_cos());
    let mut m = [[0.0f64; 3]; 3]; // [row][column]
    m[i][i] = cb * ch;
    m[i][j] = sb * (sa * ch) - ca * sh;
    m[i][k] = sb * (ca * ch) + sa * sh;
    m[j][i] = cb * sh;
    m[j][j] = sb * (sa * sh) + ca * ch;
    m[j][k] = sb * (ca * sh) - sa * ch;
    m[k][i] = -sb;
    m[k][j] = cb * sa;
    m[k][k] = cb * ca;
    let col = |c: usize| Vec3::new(m[0][c] as f32, m[1][c] as f32, m[2][c] as f32);
    Mat3::from_cols(col(0), col(1), col(2))
}

/// A stored quaternion `(w, x, y, z)` made unit as Blender does in 32 bits: `n = sqrt(((w² + x²) + y²) + z²)`,
/// `q · (1 / n)`; a zero one is a half turn about X.
fn unit_quat_f32([w, x, y, z]: [f32; 4]) -> [f32; 4] {
    let n = (((w * w + x * x) + y * y) + z * z).sqrt();
    if n == 0.0 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let r = 1.0 / n;
    [w * r, x * r, y * r, z * r]
}

/// A unit quaternion's rotation as Blender forms it: in 64 bits from `√2 q`, rounded once.
fn unit_quat_mat3_f32(q: [f32; 4]) -> Mat3 {
    let [w, x, y, z] = q.map(|v| f64::from(v) * std::f64::consts::SQRT_2);
    let (wx, wy, wz, xx, xy, xz, yy, yz, zz) = (w * x, w * y, w * z, x * x, x * y, x * z, y * y, y * z, z * z);
    DMat3::from_cols_array(&[
        (1.0 - yy) - zz,
        xy + wz,
        xz - wy,
        xy - wz,
        (1.0 - xx) - zz,
        yz + wx,
        xz + wy,
        yz - wx,
        (1.0 - xx) - yy,
    ])
    .as_mat3()
}

/// A stored quaternion's rotation as Blender forms it: made unit in 32 bits, the matrix in 64, rounded once.
fn quat_mat3_f32(q: DQuat) -> Mat3 {
    unit_quat_mat3_f32(unit_quat_f32([q.w as f32, q.x as f32, q.y as f32, q.z as f32]))
}

/// An axis-angle rotation in 32 bits (a zero axis: none).
fn axis_angle_mat3_f32(aa: [f64; 4]) -> Mat3 {
    let [angle, x, y, z] = aa.map(|v| v as f32);
    let d = (x * x + y * y) + z * z;
    if d == 0.0 {
        return Mat3::IDENTITY;
    }
    let r = 1.0 / d.sqrt();
    let (x, y, z) = (x * r, y * r, z * r);
    let (s, c) = (angle.sin(), angle.cos());
    let t = 1.0 - c;
    let (xy, xz, yz) = ((x * y) * t, (x * z) * t, (y * z) * t);
    Mat3::from_cols(
        Vec3::new((x * x) * t + c, xy + z * s, xz - y * s),
        Vec3::new(xy - z * s, (y * y) * t + c, yz + x * s),
        Vec3::new(xz + y * s, yz - x * s, (z * z) * t + c),
    )
}

/// [`matrix_basis`] as Blender computes it in 32 bits, bit for bit.
pub fn matrix_basis_f32(c: &Channels) -> Mat4 {
    let (delta, rot) = match c.rotation_mode {
        RotationMode::Euler(order) => {
            (euler_mat3_f32(c.delta_rotation_euler, order), euler_mat3_f32(c.rotation_euler, order))
        }
        RotationMode::Quaternion => (quat_mat3_f32(c.delta_rotation_quaternion), quat_mat3_f32(c.rotation_quaternion)),
        RotationMode::AxisAngle => (Mat3::IDENTITY, axis_angle_mat3_f32(c.rotation_axis_angle)),
    };
    let scale = Mat3::from_diagonal(c.scale.as_vec3() * c.delta_scale.as_vec3());
    let m = mul3_f32(&mul3_f32(&delta, &rot), &scale);
    Mat4::from_cols(
        m.x_axis.extend(0.0),
        m.y_axis.extend(0.0),
        m.z_axis.extend(0.0),
        (c.location.as_vec3() + c.delta_location.as_vec3()).extend(1.0),
    )
}

/// [`parent_matrix`] in 32 bits, bit for bit: a bone's tail `armature · T` (`T` the pose matrix with
/// `translation + Y column · length`), with `use_relative_parent` `armature · (pose · inverse_f32(rest))`.
pub fn parent_matrix_f32(parent: &Parent) -> Mat4 {
    match parent {
        Parent::Object(world) => world.as_mat4(),
        Parent::Bone { armature, bone } if bone.use_relative_parent => mul_f32(
            &armature.as_mat4(),
            &mul_f32(&bone.matrix.as_mat4(), &inverse_f32(&bone.matrix_local.as_mat4())),
        ),
        Parent::Bone { armature, bone } => {
            let mut at_tail = bone.matrix.as_mat4();
            at_tail.w_axis += at_tail.y_axis * bone.length as f32;
            mul_f32(&armature.as_mat4(), &at_tail)
        }
    }
}

/// [`world_matrix`] as Blender computes it in 32 bits, bit for bit: `basis` from [`matrix_basis_f32`], the parent's
/// matrices and the parent inverse Blender's float32 numbers (a parent object's world this function's own result).
pub fn world_matrix_f32(basis: &Mat4, parent: Option<(&Parent, &DMat4)>) -> Mat4 {
    match parent {
        None => *basis,
        Some((p, parent_inverse)) => mul_f32(&mul_f32(&parent_matrix_f32(p), &parent_inverse.as_mat4()), basis),
    }
}

/// A 4x4 inverse as Blender forms it in 32 bits, bit for bit (proved on its numbers: `matrix_local` of an object
/// placed at the identity under a parent is that parent's inverse). The block formula: the matrix as four 2x2 blocks,
/// each held column by column (`a` rows 0-1 of columns 0-1, `b` rows 2-3 of columns 0-1, `c` rows 0-1 of columns 2-3,
/// `d` rows 2-3 of columns 2-3); their determinants, two adjugate products, the determinant of the whole from those,
/// and each block of the inverse from them, each sum grouped as below. A singular matrix (determinant exactly 0)
/// inverts to zeros.
pub fn inverse_f32(m: &Mat4) -> Mat4 {
    let (c0, c1, c2, c3) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
    let a = [c0.x, c0.y, c1.x, c1.y];
    let b = [c0.z, c0.w, c1.z, c1.w];
    let c = [c2.x, c2.y, c3.x, c3.y];
    let d = [c2.z, c2.w, c3.z, c3.w];
    let det2 = |x: [f32; 4]| x[3] * x[0] - x[1] * x[2];
    let ab = [a[3] * b[0] - a[1] * b[2], a[3] * b[1] - a[1] * b[3], a[0] * b[2] - a[2] * b[0], a[0] * b[3] - a[2] * b[1]];
    let dc = [d[3] * c[0] - d[1] * c[2], d[3] * c[1] - d[1] * c[3], d[0] * c[2] - d[2] * c[0], d[0] * c[3] - d[2] * c[1]];
    let (det_a, det_b, det_c, det_d) = (det2(a), det2(b), det2(c), det2(d));
    let trace = (dc[0] * ab[0] + dc[1] * ab[2]) + (dc[2] * ab[1] + dc[3] * ab[3]);
    let det = (det_a * det_d + det_b * det_c) - trace;
    if det == 0.0 {
        return Mat4::ZERO;
    }
    let r = 1.0 / det;
    let ia = [
        a[0] * det_d - (b[0] * dc[0] + b[1] * dc[2]),
        a[1] * det_d - (b[0] * dc[1] + b[1] * dc[3]),
        a[2] * det_d - (b[2] * dc[0] + b[3] * dc[2]),
        a[3] * det_d - (b[2] * dc[1] + b[3] * dc[3]),
    ];
    let id = [
        d[0] * det_a - (c[0] * ab[0] + c[1] * ab[2]),
        d[1] * det_a - (c[0] * ab[1] + c[1] * ab[3]),
        d[2] * det_a - (c[2] * ab[0] + c[3] * ab[2]),
        d[3] * det_a - (c[2] * ab[1] + c[3] * ab[3]),
    ];
    let ib = [
        c[0] * det_b - (d[0] * ab[3] - d[1] * ab[2]),
        c[1] * det_b - (d[1] * ab[0] - d[0] * ab[1]),
        c[2] * det_b - (d[2] * ab[3] - d[3] * ab[2]),
        c[3] * det_b - (d[3] * ab[0] - d[2] * ab[1]),
    ];
    let ic = [
        b[0] * det_c - (a[0] * dc[3] - a[1] * dc[2]),
        b[1] * det_c - (a[1] * dc[0] - a[0] * dc[1]),
        b[2] * det_c - (a[2] * dc[3] - a[3] * dc[2]),
        b[3] * det_c - (a[3] * dc[0] - a[2] * dc[1]),
    ];
    let s = |x: [f32; 4]| [x[0] * r, x[1] * -r, x[2] * -r, x[3] * r];
    let (ia, ib, ic, id) = (s(ia), s(ib), s(ic), s(id));
    Mat4::from_cols(
        Vec4::new(ia[3], ia[1], ib[3], ib[1]),
        Vec4::new(ia[2], ia[0], ib[2], ib[0]),
        Vec4::new(ic[3], ic[1], id[3], id[1]),
        Vec4::new(ic[2], ic[0], id[2], id[0]),
    )
}

// The write direction: what Blender stores when `Object.matrix_world = M` is assigned. Found from its numbers alone
// (`tests/data/object/place_*.json`), every stored channel bit-equal:
// - the matrix relative to the parent is `inverse_f32(P · parent_inverse) · M` (`P` as [`parent_matrix_f32`]);
// - its columns made unit (32-bit, as a stored quaternion is: `sqrt((x² + y²) + z²)`, times `1 / n`) give the scale;
//   if the unit columns' triple product `(c0 × c1) · c2` is negative, all three and the scale are negated;
// - the unit columns become a quaternion (32-bit: the largest of `w`, `x`, `y`, `z` from its diagonal sum,
//   `s = 2 sqrt(1 ± m00 ± m11 ± m22)`, the others from sums or differences of opposite entries times `1 / s`;
//   `w ≥ 0`; made unit again only when its squared length is 6e-4 or more off 1);
// - the delta rotation is taken off: `conj(delta) · q` (a 32-bit product), the delta quaternion made unit
//   ([`unit_quat_f32`]), an Euler delta turned to a quaternion in 64 bits from the halved angles;
// - quaternion mode stores that; axis-angle stores `2 acosf(w)` and `(x, y, z) / sinf(acosf(w))` (a sine under 5e-4
//   taken as 1; a zero axis as Y); an Euler order goes through the quaternion's matrix ([`unit_quat_mat3_f32`]) to the
//   two angle triples of that order (atan2f, hypotf; when `hypot` of the first column's first two entries in the
//   order's axes is 3.75e-5 or less, the third angle is 0) and keeps the one with the smaller sum of magnitudes. The
//   previous angles are not consulted (no compatible-Euler step);
// - location: the translation minus `delta_location`; scale: divided by `delta_scale` where that is not 0;
// - `matrix_world` reads `M` itself, `matrix_local` `inverse_f32(P) · M`, `matrix_basis` the new channels'.

/// What `Object.matrix_world = M` leaves, read before the next frame change.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    /// The object's channels: location, the rotation of its mode and scale new, the rest as they were.
    pub channels: Channels,
    pub matrix_basis: Mat4,
    pub matrix_local: Mat4,
    pub matrix_world: Mat4,
}

/// `w x y z` products of 32-bit quaternions, each sum in order.
fn quat_mul_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        ((a[0] * b[0] - a[1] * b[1]) - a[2] * b[2]) - a[3] * b[3],
        ((a[0] * b[1] + a[1] * b[0]) + a[2] * b[3]) - a[3] * b[2],
        ((a[0] * b[2] + a[2] * b[0]) + a[3] * b[1]) - a[1] * b[3],
        ((a[0] * b[3] + a[3] * b[0]) + a[1] * b[2]) - a[2] * b[1],
    ]
}

fn conj([w, x, y, z]: [f32; 4]) -> [f32; 4] {
    [w, -x, -y, -z]
}

/// A rotation matrix (unit columns, not a mirror) to its quaternion, `w ≥ 0`, in 32 bits.
fn mat3_quat_f32(m: &Mat3) -> [f32; 4] {
    let e = |col: usize, row: usize| m.col(col)[row];
    // The largest component comes from the diagonal: `4 q_k² = 1 ± m00 ± m11 ± m22`.
    let (big, trace, sign_from) = if e(2, 2) < 0.0 {
        if e(0, 0) > e(1, 1) {
            (1, ((1.0 + e(0, 0)) - e(1, 1)) - e(2, 2), e(1, 2) < e(2, 1))
        } else {
            (2, ((1.0 - e(0, 0)) + e(1, 1)) - e(2, 2), e(2, 0) < e(0, 2))
        }
    } else if e(0, 0) < -e(1, 1) {
        (3, ((1.0 - e(0, 0)) - e(1, 1)) + e(2, 2), e(0, 1) < e(1, 0))
    } else {
        (0, ((1.0 + e(0, 0)) + e(1, 1)) + e(2, 2), false)
    };
    let mut s = 2.0 * trace.sqrt();
    if sign_from {
        s = -s; // keeps w ≥ 0
    }
    let mut q = [0.0f32; 4];
    q[big] = 0.25 * s;
    let r = 1.0 / s;
    match big {
        0 => {
            q[1] = (e(1, 2) - e(2, 1)) * r;
            q[2] = (e(2, 0) - e(0, 2)) * r;
            q[3] = (e(0, 1) - e(1, 0)) * r;
        }
        1 => {
            q[0] = (e(1, 2) - e(2, 1)) * r;
            q[2] = (e(0, 1) + e(1, 0)) * r;
            q[3] = (e(2, 0) + e(0, 2)) * r;
        }
        2 => {
            q[0] = (e(2, 0) - e(0, 2)) * r;
            q[1] = (e(0, 1) + e(1, 0)) * r;
            q[3] = (e(1, 2) + e(2, 1)) * r;
        }
        _ => {
            q[0] = (e(0, 1) - e(1, 0)) * r;
            q[1] = (e(2, 0) + e(0, 2)) * r;
            q[2] = (e(1, 2) + e(2, 1)) * r;
        }
    }
    if trace == 1.0 && (0..4).all(|k| k == big || q[k] == 0.0) {
        q[big] = 1.0;
    }
    let len2 = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3];
    if (len2 - 1.0).abs() >= 0.0002 * 3.0 {
        q = unit_quat_f32(q);
    }
    q
}

/// An Euler rotation's quaternion as Blender forms it: in 64 bits from the halved 32-bit angles, rounded once.
fn euler_quat_f32(e: DVec3, order: EulerOrder) -> [f32; 4] {
    let [i, j, k] = order.axes();
    let odd = matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx);
    let half = |axis: usize, h: f32| f64::from(e[axis] as f32 * h);
    let (si, ci) = half(i, 0.5).sin_cos();
    let (sj, cj) = half(j, if odd { -0.5 } else { 0.5 }).sin_cos();
    let (sh, ch) = half(k, 0.5).sin_cos();
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    let mut v = [0.0f64; 3];
    v[i] = cj * sc - sj * cs;
    v[j] = cj * ss + sj * cc;
    v[k] = cj * cs - sj * sc;
    let mut q = [(cj * cc + sj * ss) as f32, v[0] as f32, v[1] as f32, v[2] as f32];
    if odd {
        q[j + 1] = -q[j + 1];
    }
    q
}

/// A rotation matrix's Euler angles in `order`, as Blender picks them in 32 bits.
fn mat3_euler_f32(m: &Mat3, order: EulerOrder) -> [f32; 3] {
    let [i, j, k] = order.axes();
    let e = |col: usize, row: usize| m.col(col)[row];
    let cy = e(i, i).hypot(e(i, j));
    let (mut first, mut second) = ([0.0f32; 3], [0.0f32; 3]);
    if cy > 3.75e-5 {
        first[i] = e(j, k).atan2(e(k, k));
        first[j] = (-e(i, k)).atan2(cy);
        first[k] = e(i, j).atan2(e(i, i));
        second[i] = (-e(j, k)).atan2(-e(k, k));
        second[j] = (-e(i, k)).atan2(-cy);
        second[k] = (-e(i, j)).atan2(-e(i, i));
    } else {
        first[i] = (-e(k, j)).atan2(e(j, j));
        first[j] = (-e(i, k)).atan2(cy);
        second = first;
    }
    if matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx) {
        first = first.map(|a| -a);
        second = second.map(|a| -a);
    }
    let size = |a: [f32; 3]| (a[0].abs() + a[1].abs()) + a[2].abs();
    if size(first) > size(second) { second } else { first }
}

/// A unit quaternion's axis and angle, Blender's `(angle, x, y, z)`, in 32 bits.
fn quat_axis_angle_f32(q: [f32; 4]) -> [f32; 4] {
    let half = q[0].acos();
    let mut s = half.sin();
    if s.abs() < 0.0005 {
        s = 1.0;
    }
    let mut axis = [q[1] / s, q[2] / s, q[3] / s];
    if axis == [0.0; 3] {
        axis[1] = 1.0;
    }
    [half * 2.0, axis[0], axis[1], axis[2]]
}

/// `Object.matrix_world = world` as Blender does it in 32 bits, bit for bit: the channels it stores from `world`, the
/// object's `current` channels (its rotation mode, its deltas) and its parent (the parent's matrices and
/// `matrix_parent_inverse` Blender's float32 numbers), and what `matrix_basis`, `matrix_local` and `matrix_world` then
/// read.
pub fn apply_world(world: &Mat4, current: &Channels, parent: Option<(&Parent, &DMat4)>) -> Placed {
    let (relative, matrix_local) = match parent {
        None => (*world, *world),
        Some((p, parent_inverse)) => {
            let pm = parent_matrix_f32(p);
            let frame = mul_f32(&pm, &parent_inverse.as_mat4());
            (mul_f32(&inverse_f32(&frame), world), mul_f32(&inverse_f32(&pm), world))
        }
    };
    // Scale and rotation from the columns.
    let unit = |v: Vec3| {
        let d = (v.x * v.x + v.y * v.y) + v.z * v.z;
        if d > 1e-35 {
            let n = d.sqrt();
            (v * (1.0 / n), n)
        } else {
            (Vec3::ZERO, 0.0)
        }
    };
    let (mut x, mut sx) = unit(relative.x_axis.truncate());
    let (mut y, mut sy) = unit(relative.y_axis.truncate());
    let (mut z, mut sz) = unit(relative.z_axis.truncate());
    let c = Vec3::new(x.y * y.z - x.z * y.y, x.z * y.x - x.x * y.z, x.x * y.y - x.y * y.x);
    if (c.x * z.x + c.y * z.y) + c.z * z.z < 0.0 {
        (x, y, z) = (-x, -y, -z);
        (sx, sy, sz) = (-sx, -sy, -sz);
    }
    let q = mat3_quat_f32(&Mat3::from_cols(x, y, z));

    let mut ch = *current;
    let carry3 = |v: Vec3| v.as_dvec3();
    let dl = current.delta_location.as_vec3();
    ch.location = carry3(relative.w_axis.truncate() - dl);
    let ds = current.delta_scale.as_vec3();
    let over = |s: f32, d: f32| if d != 0.0 { s / d } else { s };
    ch.scale = carry3(Vec3::new(over(sx, ds.x), over(sy, ds.y), over(sz, ds.z)));
    match current.rotation_mode {
        RotationMode::Quaternion => {
            let dq = current.delta_rotation_quaternion;
            let delta = unit_quat_f32([dq.w as f32, dq.x as f32, dq.y as f32, dq.z as f32]);
            let [w, x, y, z] = quat_mul_f32(conj(delta), q);
            ch.rotation_quaternion = DQuat::from_xyzw(x.into(), y.into(), z.into(), w.into());
        }
        RotationMode::AxisAngle => {
            ch.rotation_axis_angle = quat_axis_angle_f32(quat_mul_f32(conj([1.0, 0.0, 0.0, 0.0]), q)).map(f64::from);
        }
        RotationMode::Euler(order) => {
            let r = quat_mul_f32(conj(euler_quat_f32(current.delta_rotation_euler, order)), q);
            ch.rotation_euler = DVec3::from_array(mat3_euler_f32(&unit_quat_mat3_f32(r), order).map(f64::from));
        }
    }
    Placed { channels: ch, matrix_basis: matrix_basis_f32(&ch), matrix_local, matrix_world: *world }
}

/// A camera's `type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraType {
    Perspective,
    Orthographic,
    /// `PANO`: no matrix projects it ([`projection_matrix`] refuses it).
    Panoramic,
}

impl CameraType {
    /// Blender's name (`PERSP`, `ORTHO`, `PANO`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "PERSP" => Self::Perspective,
            "ORTHO" => Self::Orthographic,
            "PANO" => Self::Panoramic,
            _ => bail!("camera type {name:?} is not implemented"),
        })
    }
}

/// A camera's `sensor_fit`: which side of the frame the sensor (and the orthographic scale) spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorFit {
    /// The longer side of the frame (in pixels times pixel aspect; a square frame is fitted horizontally); the sensor
    /// is `sensor_width` either way.
    Auto,
    Horizontal,
    Vertical,
}

impl SensorFit {
    /// Blender's name (`AUTO`, `HORIZONTAL`, `VERTICAL`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "AUTO" => Self::Auto,
            "HORIZONTAL" => Self::Horizontal,
            "VERTICAL" => Self::Vertical,
            _ => bail!("camera sensor fit {name:?} is not implemented"),
        })
    }
}

/// A camera's numbers on a frame, Blender's `Camera` properties of these names (lengths in millimetres for the lens and
/// sensor, shifts in parts of the fitted side, `ortho_scale` and clip distances in metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub kind: CameraType,
    pub lens: f64,
    pub ortho_scale: f64,
    pub sensor_width: f64,
    pub sensor_height: f64,
    pub sensor_fit: SensorFit,
    pub shift_x: f64,
    pub shift_y: f64,
    pub clip_start: f64,
    pub clip_end: f64,
}

/// `Object.calc_matrix_camera(depsgraph, x=width, y=height, scale_x=aspect_x, scale_y=aspect_y)`: the camera's
/// projection (OpenGL clip space, the camera looking down its -Z) for a render of `width` x `height` pixels of
/// aspect `aspect_x` : `aspect_y`.
pub fn projection_matrix(cam: &Camera, width: u32, height: u32, aspect_x: f64, aspect_y: f64) -> Result<DMat4> {
    if cam.kind == CameraType::Panoramic {
        bail!("a panoramic camera's projection is not implemented");
    }
    // the frame's sides in units of a horizontal pixel
    let w = width as f64;
    let h = height as f64 * aspect_y / aspect_x;
    let horizontal = match cam.sensor_fit {
        SensorFit::Horizontal => true,
        SensorFit::Vertical => false,
        SensorFit::Auto => width as f64 * aspect_x >= height as f64 * aspect_y,
    };
    let fitted = if horizontal { w } else { h };
    // the fitted side's extent on the near plane (perspective) or in the world (orthographic)
    let extent = match cam.kind {
        CameraType::Orthographic => cam.ortho_scale,
        _ => {
            let sensor = if cam.sensor_fit == SensorFit::Vertical { cam.sensor_height } else { cam.sensor_width };
            sensor * cam.clip_start / cam.lens
        }
    };
    let unit = extent / fitted;
    // the frame's rectangle, centred, shifted by parts of the fitted side
    let (cx, cy) = (cam.shift_x * fitted * unit, cam.shift_y * fitted * unit);
    let (hx, hy) = (0.5 * w * unit, 0.5 * h * unit);
    let (left, right, bottom, top) = (cx - hx, cx + hx, cy - hy, cy + hy);
    let (n, f) = (cam.clip_start, cam.clip_end);
    let (sx, sy, dz) = (right - left, top - bottom, f - n);
    if sx == 0.0 || sy == 0.0 || dz == 0.0 {
        bail!("a camera with an empty frame or equal clip distances has no projection");
    }
    Ok(match cam.kind {
        CameraType::Orthographic => DMat4::from_cols(
            DVec4::new(2.0 / sx, 0.0, 0.0, 0.0),
            DVec4::new(0.0, 2.0 / sy, 0.0, 0.0),
            DVec4::new(0.0, 0.0, -2.0 / dz, 0.0),
            DVec4::new(-(right + left) / sx, -(top + bottom) / sy, -(f + n) / dz, 1.0),
        ),
        _ => DMat4::from_cols(
            DVec4::new(2.0 * n / sx, 0.0, 0.0, 0.0),
            DVec4::new(0.0, 2.0 * n / sy, 0.0, 0.0),
            DVec4::new((right + left) / sx, (top + bottom) / sy, -(f + n) / dz, -1.0),
            DVec4::new(0.0, 0.0, -2.0 * n * f / dz, 0.0),
        ),
    })
}

/// The view matrix of a camera whose world matrix is `world`: the inverse of that matrix with its axes made unit
/// (a camera's scale does not scale what it sees).
pub fn view_matrix(world: &DMat4) -> DMat4 {
    let unit = DMat4::from_cols(
        world.x_axis.truncate().normalize_or_zero().extend(0.0),
        world.y_axis.truncate().normalize_or_zero().extend(0.0),
        world.z_axis.truncate().normalize_or_zero().extend(0.0),
        world.w_axis,
    );
    unit.inverse()
}
