//! A pose bone's matrix before its constraints, as Blender 4.2's armature evaluation gives it.
//!
//! A bone's channels (location, rotation, scale) make its basis ([`matrix_basis`], `pose_bone.matrix_basis`). Its
//! [`ParentTransform`] carries the basis into armature space: the bone's rest offset from its parent, followed by
//! what the bone takes of the parent's pose (`use_inherit_rotation`, `inherit_scale`, `use_local_location`). That gives
//! `pose_bone.matrix` ([`pose_matrix`]); the same transform inverted gives the basis a wanted pose matrix needs
//! ([`basis_from_pose`]), which the constraints' local spaces use.
//!
//! The parent transform has three parts, applied to a basis `B`:
//! - `linear`: the matrix the basis' rotation and scale are carried by (`linear * B`, then its translation replaced);
//! - `origin`: the map the basis' location (a point) goes through to become the pose matrix's translation;
//! - `axis_scale`: a scale of the result's X, Y and Z axes after that (only `ALIGNED` sets it).
//!
//! What a bone takes of its parent's pose `P` (the parent's rest `R`, the bone's rest offset from it `O`):
//!
//! | inherit_scale | inherits rotation: `linear` | no rotation: `linear` |
//! |---|---|---|
//! | FULL | `P O` | `R` with axes scaled by `P`'s axis lengths, then `O` |
//! | FIX_SHEAR | `P O`, shear then taken out of it, keeping its Y axis and its volume | `R` scaled by `P`'s axis lengths evened to `P`'s volume, then `O` |
//! | ALIGNED | `P` unsheared and normalised, `O`; `P`'s unsheared axis lengths as `axis_scale` | `R O`; `P`'s evened axis lengths as `axis_scale` |
//! | AVERAGE | `P` unsheared and normalised, times the cube root of `P`'s volume, `O` | `R` times that cube root, `O` |
//! | NONE | `P` unsheared and normalised, `O` | `R O` |
//! | NONE_LEGACY | `P` with each axis normalised (shear kept), `O` | `R O` |
//!
//! "Unsheared" keeps the Y axis, makes X and Z perpendicular to it, then turns X and Z in their plane, by the same angle
//! each, until they are perpendicular to each other; a shear of under 1e-4 (the cosine between X and Z) is left as it is
//! (Blender's threshold). Without normalising, the turned axes keep their area (each length times the square root of
//! the sine of their angle). A negative parent scale may leave a mirrored matrix: Blender keeps it, and so do we.
//!
//! The location: with `use_local_location` it goes through `P O` (FULL with rotation: `linear` itself); without it,
//! through the parent pose's axes at the bone's posed rest head (`P`'s 3x3 placed at `P` applied to `O`'s origin). A
//! root bone's `linear` is its rest; its location goes through its rest or, without local location, is only moved to
//! the rest head. A connected bone's location channel is ignored (Blender ignores it in `matrix_basis` too).
//!
//! Not reproduced: the offset a legacy action stride bone adds to unconnected bones (`pose` cyclic offset; zero unless
//! a stride bone is set). After constraints Blender puts a connected bone's head back where it was before them: that
//! is the constraint evaluation's to do, not this module's.
//! Measured against Blender (tests/data/bone, 460 posed bones in chains of up to five): pose matrices, heads and tails
//! within 1.7e-6 of Blender's 32-bit numbers, bases within 4.4e-7; the inverse round-trips to 4e-15, and gives back
//! Blender's basis from Blender's pose matrices within 1.4e-6.

use anyhow::{Result, bail};

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4, EulerOrder, quat_wxyz};

/// How a bone takes its parent's scale (Blender's `Bone.inherit_scale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InheritScale {
    Full,
    FixShear,
    Aligned,
    Average,
    None,
    NoneLegacy,
}

impl InheritScale {
    /// From Blender's identifier (`"FULL"`, `"FIX_SHEAR"`, `"ALIGNED"`, `"AVERAGE"`, `"NONE"`, `"NONE_LEGACY"`).
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "FULL" => Self::Full,
            "FIX_SHEAR" => Self::FixShear,
            "ALIGNED" => Self::Aligned,
            "AVERAGE" => Self::Average,
            "NONE" => Self::None,
            "NONE_LEGACY" => Self::NoneLegacy,
            _ => bail!("bone inherit_scale {name:?} is not implemented"),
        })
    }
}

/// A rotation channel in one of Blender's rotation modes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rotation {
    /// Blender's `(w, x, y, z)`, of any length: normalised for the matrix; all zeros turns 180 degrees about X.
    Quaternion([f64; 4]),
    /// Angles about X, Y and Z, turned in the given order.
    Euler(DVec3, EulerOrder),
    /// Blender's `rotation_axis_angle`: the angle, then the axis (of any length; zero is no rotation).
    AxisAngle(f64, DVec3),
}

impl Rotation {
    /// The channel a `rotation_mode` reads, from the three rotation properties of a bone or object.
    pub fn from_mode(mode: &str, quaternion: [f64; 4], euler: [f64; 3], axis_angle: [f64; 4]) -> Result<Self> {
        Ok(match mode {
            "QUATERNION" => Self::Quaternion(quaternion),
            "AXIS_ANGLE" => Self::AxisAngle(axis_angle[0], DVec3::new(axis_angle[1], axis_angle[2], axis_angle[3])),
            _ => Self::Euler(DVec3::from(euler), EulerOrder::from_blender(mode)?),
        })
    }

    /// The rotation matrix.
    pub fn mat3(&self) -> DMat3 {
        match *self {
            Self::Quaternion(q) => {
                let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                if len == 0.0 {
                    // Blender's normalisation of a zero quaternion gives (0, 1, 0, 0).
                    DMat3::from_quat(DQuat::from_xyzw(1.0, 0.0, 0.0, 0.0))
                } else {
                    DMat3::from_quat(quat_wxyz(q) * (1.0 / len))
                }
            }
            Self::Euler(e, order) => order.mat3(e.to_array()),
            Self::AxisAngle(angle, axis) => {
                // Blender treats an axis of squared length up to 1e-35 as none.
                let len_sq = axis.length_squared();
                if len_sq > 1e-35 { DMat3::from_axis_angle(axis / len_sq.sqrt(), angle) } else { DMat3::IDENTITY }
            }
        }
    }
}

/// A bone's or object's transform channels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels {
    pub location: DVec3,
    pub rotation: Rotation,
    pub scale: DVec3,
}

/// A bone's rest and the settings that shape how it follows its parent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneRest {
    /// The rest matrix in armature space (`bone.matrix_local`).
    pub matrix_local: DMat4,
    pub length: f64,
    /// `use_inherit_rotation`.
    pub inherit_rotation: bool,
    pub inherit_scale: InheritScale,
    /// `use_local_location`.
    pub local_location: bool,
    /// `use_connect`.
    pub connected: bool,
}

/// A bone's parent as the bone sees it: the parent's rest matrix (`matrix_local`) and its pose matrix now.
#[derive(Clone, Copy, Debug)]
pub struct Parent<'a> {
    pub rest: &'a DMat4,
    pub pose: &'a DMat4,
}

/// The map from a bone's basis to its pose matrix (or, [`inverse`](Self::inverse), back): see the module's comment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParentTransform {
    /// What the basis' rotation and scale are carried by.
    pub linear: DMat4,
    /// What the basis' location goes through.
    pub origin: DMat4,
    /// A scale of the result's axes, last.
    pub axis_scale: DVec3,
}

impl ParentTransform {
    /// The transform of a bone with this rest, under this parent (none for a root bone).
    pub fn new(bone: &BoneRest, parent: Option<Parent>) -> Self {
        let rest = &bone.matrix_local;
        let Some(parent) = parent else {
            let origin =
                if bone.local_location { *rest } else { DMat4::from_translation(rest.w_axis.truncate()) };
            return Self { linear: *rest, origin, axis_scale: DVec3::ONE };
        };
        let pose = parent.pose;
        let offset = parent.rest.inverse() * *rest;
        let mut axis_scale = DVec3::ONE;
        let follows_all = bone.inherit_rotation && bone.inherit_scale == InheritScale::Full;
        let linear = if follows_all {
            *pose * offset
        } else {
            let mut carrier = if bone.inherit_rotation { *pose } else { *parent.rest };
            match (bone.inherit_rotation, bone.inherit_scale) {
                (true, InheritScale::Full | InheritScale::FixShear) => {}
                (true, InheritScale::None | InheritScale::Average) => unshear(&mut carrier, true),
                (true, InheritScale::Aligned) => {
                    unshear(&mut carrier, false);
                    axis_scale = normalize_axes(&mut carrier);
                }
                (true, InheritScale::NoneLegacy) => {
                    normalize_axes(&mut carrier);
                }
                (false, InheritScale::Full) => scale_axes(&mut carrier, axis_lengths(pose)),
                (false, InheritScale::FixShear) => scale_axes(&mut carrier, volume_axis_lengths(pose)),
                (false, InheritScale::Aligned) => axis_scale = volume_axis_lengths(pose),
                (false, InheritScale::None | InheritScale::Average | InheritScale::NoneLegacy) => {}
            }
            if bone.inherit_scale == InheritScale::Average {
                let f = det3(pose).abs().cbrt();
                carrier.x_axis *= DVec4::new(f, f, f, 1.0);
                carrier.y_axis *= DVec4::new(f, f, f, 1.0);
                carrier.z_axis *= DVec4::new(f, f, f, 1.0);
            }
            let mut linear = carrier * offset;
            if bone.inherit_scale == InheritScale::FixShear {
                unshear(&mut linear, false);
            }
            linear
        };
        let origin = if !bone.local_location {
            let mut m = DMat4::from_mat3(DMat3::from_mat4(*pose));
            m.w_axis = pose.transform_point3(offset.w_axis.truncate()).extend(1.0);
            m
        } else if follows_all {
            linear
        } else {
            *pose * offset
        };
        Self { linear, origin, axis_scale }
    }

    /// A basis (or any matrix in the bone's local space) to the pose matrix it gives.
    pub fn apply(&self, m: &DMat4) -> DMat4 {
        let mut out = self.linear * *m;
        out.w_axis = self.origin.transform_point3(m.w_axis.truncate()).extend(out.w_axis.w);
        let s = self.axis_scale;
        out.x_axis *= DVec4::new(s.x, s.x, s.x, 1.0);
        out.y_axis *= DVec4::new(s.y, s.y, s.y, 1.0);
        out.z_axis *= DVec4::new(s.z, s.z, s.z, 1.0);
        out
    }

    /// The transform back: its [`apply`](Self::apply) takes a pose matrix to the basis that gives it.
    pub fn inverse(&self) -> Self {
        let inv = |v: f64| if v != 0.0 { 1.0 / v } else { 0.0 };
        Self {
            linear: self.linear.inverse(),
            origin: self.origin.inverse(),
            axis_scale: DVec3::new(inv(self.axis_scale.x), inv(self.axis_scale.y), inv(self.axis_scale.z)),
        }
    }
}

/// A bone's basis from its channels (`pose_bone.matrix_basis`): a connected bone's location is not used.
pub fn matrix_basis(channels: &Channels, connected: bool) -> DMat4 {
    let mut m = DMat4::from_mat3(channels.rotation.mat3() * DMat3::from_diagonal(channels.scale));
    if !connected {
        m.w_axis = channels.location.extend(1.0);
    }
    m
}

/// A bone's pose matrix before constraints (`pose_bone.matrix`, armature space) from its basis.
pub fn pose_matrix(bone: &BoneRest, parent: Option<Parent>, basis: &DMat4) -> DMat4 {
    ParentTransform::new(bone, parent).apply(basis)
}

/// The basis that gives a bone this pose matrix (Blender's pose-to-bone conversion).
pub fn basis_from_pose(bone: &BoneRest, parent: Option<Parent>, pose: &DMat4) -> DMat4 {
    ParentTransform::new(bone, parent).inverse().apply(pose)
}

/// A posed bone's head and tail (armature space): the tail is `length` along the pose matrix's Y axis, scale included.
pub fn head_tail(pose: &DMat4, length: f64) -> (DVec3, DVec3) {
    let head = pose.w_axis.truncate();
    (head, head + pose.y_axis.truncate() * length)
}

fn det3(m: &DMat4) -> f64 {
    DMat3::from_mat4(*m).determinant()
}

fn axis_lengths(m: &DMat4) -> DVec3 {
    DVec3::new(m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length())
}

/// The axis lengths evened so that their product is the matrix's volume (its shear's share spread over the three).
fn volume_axis_lengths(m: &DMat4) -> DVec3 {
    let l = axis_lengths(m);
    let product = l.x * l.y * l.z;
    if product == 0.0 { l } else { l * (det3(m) / product).abs().cbrt() }
}

fn scale_axes(m: &mut DMat4, s: DVec3) {
    m.x_axis = (m.x_axis.truncate() * s.x).extend(m.x_axis.w);
    m.y_axis = (m.y_axis.truncate() * s.y).extend(m.y_axis.w);
    m.z_axis = (m.z_axis.truncate() * s.z).extend(m.z_axis.w);
}

/// A vector made unit, and its length; a vector of squared length up to 1e-35 becomes zero (Blender's cut-off).
fn unit_and_length(v: DVec3) -> (DVec3, f64) {
    let len_sq = v.length_squared();
    if len_sq > 1e-35 {
        let len = len_sq.sqrt();
        (v / len, len)
    } else {
        (DVec3::ZERO, 0.0)
    }
}

/// Each axis made unit; their former lengths.
fn normalize_axes(m: &mut DMat4) -> DVec3 {
    let mut lengths = DVec3::ZERO;
    for (i, col) in [&mut m.x_axis, &mut m.y_axis, &mut m.z_axis].into_iter().enumerate() {
        let (u, len) = unit_and_length(col.truncate());
        let w = if len != 0.0 { col.w / len } else { col.w };
        *col = u.extend(w);
        lengths[i] = len;
    }
    lengths
}

/// Takes the shear out of the 3x3 part keeping the Y axis: X and Z are made perpendicular to Y (keeping the volume),
/// then turned towards or away from each other by the same angle until perpendicular. `normalize` makes all three
/// unit; otherwise X and Z keep the area of the parallelogram they spanned.
fn unshear(m: &mut DMat4, normalize: bool) {
    let mut y = m.y_axis.truncate();
    let mut x = m.x_axis.truncate();
    let mut z = m.z_axis.truncate();
    let y_sq = y.length_squared();
    if y_sq > 0.0 {
        x -= y * (x.dot(y) / y_sq);
        z -= y * (z.dot(y) / y_sq);
        if normalize {
            y /= y_sq.sqrt();
        }
    }
    let (ux, lx) = unit_and_length(x);
    let (uz, lz) = unit_and_length(z);
    let (mut nx, mut nz) = (ux, uz);
    let cos = ux.dot(uz);
    if cos.abs() > 1e-4 && cos.abs() < 1.0 - f32::EPSILON as f64 {
        // The perpendicular pair symmetric about the pair's bisectors: X and Z each turn by half the angle missing.
        let (sum, _) = unit_and_length(ux + uz);
        let (diff, _) = unit_and_length(ux - uz);
        nx = (sum + diff) * std::f64::consts::FRAC_1_SQRT_2;
        nz = (sum - diff) * std::f64::consts::FRAC_1_SQRT_2;
        if !normalize {
            let area = (1.0 - cos * cos).sqrt().sqrt();
            x = nx * (area * lx);
            z = nz * (area * lz);
        }
    }
    if normalize {
        x = nx;
        z = nz;
    }
    m.x_axis = x.extend(m.x_axis.w);
    m.y_axis = y.extend(m.y_axis.w);
    m.z_axis = z.extend(m.z_axis.w);
}

// Blender's own 32-bit arithmetic, bit for bit (the sign of a zero included), found from its numbers alone
// (`tests/data/bone/bits_*.json`: 13,500 random bones in chains 1 to 30 deep, every option, near the origin, 400 m from
// it and within a hair of quarter turns):
// - the basis: the rotation matrix as for an object (a quaternion made unit in 32 bits, its matrix formed in 64 bits and
//   rounded once; an Euler rotation formed in 64 bits and rounded once; an axis-angle all in 32 bits, the sine and
//   cosine the C library's single-precision ones), times the diagonal of the scale as a 3x3 product in 32 bits, each
//   entry's three terms summed in order; the location as it is (none for a connected bone);
// - the rest offset to the parent is NOT `parent_rest⁻¹ rest`: it is formed at each evaluation from the stored 32-bit
//   `bone.matrix` (3x3) and `bone.head`, the parent's length added to the head's Y;
// - 4x4 products sum their four terms in pairs, `(a0 b0 + a1 b1) + (a2 b2 + a3 b3)`; the location goes through its map
//   as a point, `((c0 x + c1 y) + c2 z) + c3`;
// - the parent transform as in the 64-bit path, in 32 bits throughout (lengths `sqrt((x² + y²) + z²)`, a vector made
//   unit by multiplying with `1 / length`, the determinant expanded along the first column, cube roots, arc cosines and
//   sines the C library's single-precision ones; the shear removal turns X by `acos(cos) + (π/2 - acos(cos)) / 2` from
//   Z and rebuilds Z by two cross products);
// - the tail is `head + Y column · length` in 32 bits.
// The inputs are Blender's stored float32 numbers (in 64-bit carriers: casting them is exact).

use glam::{Mat3, Mat4, Vec3, Vec4};

/// A bone's rest as Blender stores it in 32 bits, for the bit-exact path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneRest32 {
    /// `bone.matrix_local`.
    pub matrix_local: Mat4,
    /// `bone.matrix`: the rest rotation relative to the parent.
    pub matrix: Mat3,
    /// `bone.head`: relative to the parent's tail.
    pub head: Vec3,
    pub length: f32,
    pub inherit_rotation: bool,
    pub inherit_scale: InheritScale,
    pub local_location: bool,
    pub connected: bool,
}

impl BoneRest32 {
    /// From the 64-bit rest and the bone's stored `matrix` (3x3, row-major) and `head`.
    pub fn new(rest: &BoneRest, matrix_rows: &[f64; 9], head: [f64; 3]) -> Self {
        let m = matrix_rows.map(|v| v as f32);
        Self {
            matrix_local: rest.matrix_local.as_mat4(),
            matrix: Mat3::from_cols_array(&m).transpose(),
            head: Vec3::new(head[0] as f32, head[1] as f32, head[2] as f32),
            length: rest.length as f32,
            inherit_rotation: rest.inherit_rotation,
            inherit_scale: rest.inherit_scale,
            local_location: rest.local_location,
            connected: rest.connected,
        }
    }
}

/// A bone's parent for the 32-bit path: its rest and its pose matrix now (Blender's float32 numbers).
#[derive(Clone, Copy, Debug)]
pub struct Parent32<'a> {
    pub rest: &'a BoneRest32,
    pub pose: &'a Mat4,
}

/// [`ParentTransform`] in 32 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParentTransform32 {
    pub linear: Mat4,
    pub origin: Mat4,
    pub axis_scale: Vec3,
}

impl ParentTransform32 {
    /// As [`ParentTransform::new`], as Blender computes it in 32 bits.
    pub fn new(bone: &BoneRest32, parent: Option<Parent32>) -> Self {
        let Some(parent) = parent else {
            let rest = bone.matrix_local;
            let origin = if bone.local_location { rest } else { Mat4::from_translation(rest.w_axis.truncate()) };
            return Self { linear: rest, origin, axis_scale: Vec3::ONE };
        };
        let pose = parent.pose;
        let mut offset = Mat4::from_mat3(bone.matrix);
        offset.w_axis = Vec4::new(bone.head.x, bone.head.y + parent.rest.length, bone.head.z, 1.0);
        let mut axis_scale = Vec3::ONE;
        let follows_all = bone.inherit_rotation && bone.inherit_scale == InheritScale::Full;
        let linear = if follows_all {
            mul_f32(pose, &offset)
        } else {
            let mut carrier = if bone.inherit_rotation { *pose } else { parent.rest.matrix_local };
            match (bone.inherit_rotation, bone.inherit_scale) {
                (true, InheritScale::Full | InheritScale::FixShear) => {}
                (true, InheritScale::None | InheritScale::Average) => unshear_f32(&mut carrier, true),
                (true, InheritScale::Aligned) => {
                    unshear_f32(&mut carrier, false);
                    axis_scale = normalize_axes_f32(&mut carrier);
                }
                (true, InheritScale::NoneLegacy) => {
                    normalize_axes_f32(&mut carrier);
                }
                (false, InheritScale::Full) => scale_axes_f32(&mut carrier, axis_lengths_f32(pose)),
                (false, InheritScale::FixShear) => scale_axes_f32(&mut carrier, volume_axis_lengths_f32(pose)),
                (false, InheritScale::Aligned) => axis_scale = volume_axis_lengths_f32(pose),
                (false, InheritScale::None | InheritScale::Average | InheritScale::NoneLegacy) => {}
            }
            if bone.inherit_scale == InheritScale::Average {
                let f = det3_f32(pose).abs().cbrt();
                carrier.x_axis = (carrier.x_axis.truncate() * f).extend(carrier.x_axis.w);
                carrier.y_axis = (carrier.y_axis.truncate() * f).extend(carrier.y_axis.w);
                carrier.z_axis = (carrier.z_axis.truncate() * f).extend(carrier.z_axis.w);
            }
            let mut linear = mul_f32(&carrier, &offset);
            if bone.inherit_scale == InheritScale::FixShear {
                unshear_f32(&mut linear, false);
            }
            linear
        };
        let origin = if !bone.local_location {
            let mut m = Mat4::from_mat3(Mat3::from_mat4(*pose));
            m.w_axis = point_f32(pose, offset.w_axis.truncate()).extend(1.0);
            m
        } else if follows_all {
            linear
        } else {
            mul_f32(pose, &offset)
        };
        Self { linear, origin, axis_scale }
    }

    /// As [`ParentTransform::apply`], in 32 bits.
    pub fn apply(&self, m: &Mat4) -> Mat4 {
        let mut out = mul_f32(&self.linear, m);
        out.w_axis = point_f32(&self.origin, m.w_axis.truncate()).extend(out.w_axis.w);
        scale_axes_f32(&mut out, self.axis_scale);
        out
    }

    /// The transform back, as Blender inverts it in 32 bits ([`inverse_f32`] of `linear` and `origin`, `1 / s` of the
    /// axis scale, 0 for 0): its [`apply`](Self::apply) is Blender's pose-to-bone conversion, bit for bit.
    pub fn inverse(&self) -> Self {
        let inv = |v: f32| if v != 0.0 { 1.0 / v } else { 0.0 };
        Self {
            linear: inverse_f32(&self.linear),
            origin: inverse_f32(&self.origin),
            axis_scale: Vec3::new(inv(self.axis_scale.x), inv(self.axis_scale.y), inv(self.axis_scale.z)),
        }
    }
}

/// [`basis_from_pose`] in 32 bits, bit for bit.
pub fn basis_from_pose_f32(bone: &BoneRest32, parent: Option<Parent32>, pose: &Mat4) -> Mat4 {
    ParentTransform32::new(bone, parent).inverse().apply(pose)
}

/// A 4x4 inverse as Blender's 32-bit one, bit for bit (found from 600 random armature world matrices through
/// `Object.convert_space`): the matrix split into 2x2 blocks, their adjugates and determinants, the determinant of the
/// whole as `(|A||D| + |B||C|) - tr(A#B D#C)`, its reciprocal applied last (Eigen's SSE 4x4 inverse, which Blender's
/// builds use). Each "block" below is four floats: a 2x2 in column order, `(m00, m10, m01, m11)`.
pub fn inverse_f32(m: &Mat4) -> Mat4 {
    type P = [f32; 4];
    let (c0, c1, c2, c3) = (m.x_axis.to_array(), m.y_axis.to_array(), m.z_axis.to_array(), m.w_axis.to_array());
    let pick = |a: &P, b: &P, i: [usize; 4]| -> P { [a[i[0]], a[i[1]], b[i[2]], b[i[3]]] };
    let low = |a: &P, b: &P| -> P { [a[0], a[1], b[0], b[1]] };
    let high = |a: &P, b: &P| -> P { [b[2], b[3], a[2], a[3]] };
    let mul = |a: P, b: P| -> P { [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]] };
    let sub = |a: P, b: P| -> P { [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]] };
    let add = |a: P, b: P| -> P { [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] };
    let lane = |a: P, i: usize| -> P { [a[i]; 4] };
    // The four blocks: rows 0-1 and 2-3 of columns 0-1 (`a`, `b`), of columns 2-3 (`c`, `d`).
    let a = low(&c0, &c1);
    let b = high(&c1, &c0);
    let c = low(&c2, &c3);
    let d = high(&c3, &c2);
    // Adjugate products `a# b` and `d# c`.
    let ab = sub(mul(pick(&a, &a, [3, 3, 0, 0]), b), mul(pick(&a, &a, [1, 1, 2, 2]), pick(&b, &b, [2, 3, 0, 1])));
    let dc = sub(mul(pick(&d, &d, [3, 3, 0, 0]), c), mul(pick(&d, &d, [1, 1, 2, 2]), pick(&c, &c, [2, 3, 0, 1])));
    // Each block's determinant, in lane 0.
    let det2 = |x: &P| {
        let p = mul(pick(x, x, [3, 3, 1, 1]), *x);
        sub(p, high(&p, &p))
    };
    let (da, db, dcc, dd) = (det2(&a), det2(&b), det2(&c), det2(&d));
    let mut t = mul(pick(&dc, &dc, [0, 2, 1, 3]), ab);
    t = add(t, high(&t, &t));
    t = add(t, pick(&t, &t, [1, 0, 0, 0]));
    let det = sub(add(mul(da, dd), mul(db, dcc)), t)[0];
    let r = 1.0 / det;
    let id = sub(
        mul(d, lane(da, 0)),
        add(mul(pick(&c, &c, [0, 0, 2, 2]), low(&ab, &ab)), mul(pick(&c, &c, [1, 1, 3, 3]), high(&ab, &ab))),
    );
    let ia = sub(
        mul(a, lane(dd, 0)),
        add(mul(pick(&b, &b, [0, 0, 2, 2]), low(&dc, &dc)), mul(pick(&b, &b, [1, 1, 3, 3]), high(&dc, &dc))),
    );
    let ib = sub(
        mul(c, lane(db, 0)),
        sub(mul(d, pick(&ab, &ab, [3, 0, 3, 0])), mul(pick(&d, &d, [1, 0, 3, 2]), pick(&ab, &ab, [2, 1, 2, 1]))),
    );
    let ic = sub(
        mul(b, lane(dcc, 0)),
        sub(mul(a, pick(&dc, &dc, [3, 0, 3, 0])), mul(pick(&a, &a, [1, 0, 3, 2]), pick(&dc, &dc, [2, 1, 2, 1]))),
    );
    let rd = [r, -r, -r, r];
    let (ia, ib, ic, id) = (mul(ia, rd), mul(ib, rd), mul(ic, rd), mul(id, rd));
    Mat4::from_cols(
        Vec4::from_array(pick(&ia, &ib, [3, 1, 3, 1])),
        Vec4::from_array(pick(&ia, &ib, [2, 0, 2, 0])),
        Vec4::from_array(pick(&ic, &id, [3, 1, 3, 1])),
        Vec4::from_array(pick(&ic, &id, [2, 0, 2, 0])),
    )
}

/// [`Rotation::mat3`] as Blender forms it (see the comment above [`BoneRest32`]).
pub fn rotation_mat3_f32(rotation: &Rotation) -> Mat3 {
    match *rotation {
        Rotation::Quaternion(q) => quat_mat3_f32(q),
        Rotation::Euler(e, order) => euler_mat3_f32(e, order),
        Rotation::AxisAngle(angle, axis) => axis_angle_mat3_f32(angle as f32, axis.as_vec3()),
    }
}

/// [`matrix_basis`] as Blender computes it in 32 bits.
pub fn matrix_basis_f32(channels: &Channels, connected: bool) -> Mat4 {
    let r = rotation_mat3_f32(&channels.rotation);
    let s = channels.scale.as_vec3();
    // A 3x3 product with the diagonal matrix: each entry `r0 d0 + r1 d1 + r2 d2`, the zero terms included.
    let col = |d: Vec3| (r.x_axis * d.x + r.y_axis * d.y) + r.z_axis * d.z;
    let mut m = Mat4::from_mat3(Mat3::from_cols(
        col(Vec3::new(s.x, 0.0, 0.0)),
        col(Vec3::new(0.0, s.y, 0.0)),
        col(Vec3::new(0.0, 0.0, s.z)),
    ));
    if !connected {
        m.w_axis = channels.location.as_vec3().extend(1.0);
    }
    m
}

/// [`pose_matrix`] as Blender computes it in 32 bits, bit for bit: `basis` from [`matrix_basis_f32`], the parent's pose
/// Blender's float32 numbers (or this function's own result).
pub fn pose_matrix_f32(bone: &BoneRest32, parent: Option<Parent32>, basis: &Mat4) -> Mat4 {
    ParentTransform32::new(bone, parent).apply(basis)
}

/// [`head_tail`] in 32 bits.
pub fn head_tail_f32(pose: &Mat4, length: f32) -> (Vec3, Vec3) {
    let head = pose.w_axis.truncate();
    (head, head + pose.y_axis.truncate() * length)
}

/// `a · b` as Blender forms a 4x4 product in 32 bits: each entry's four terms summed in pairs.
pub fn mul_f32(a: &Mat4, b: &Mat4) -> Mat4 {
    let col = |c: Vec4| (a.x_axis * c.x + a.y_axis * c.y) + (a.z_axis * c.z + a.w_axis * c.w);
    Mat4::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis), col(b.w_axis))
}

/// A point through a 4x4 matrix in 32 bits: `((c0 x + c1 y) + c2 z) + c3`.
pub fn point_f32(m: &Mat4, p: Vec3) -> Vec3 {
    ((m.x_axis.truncate() * p.x + m.y_axis.truncate() * p.y) + m.z_axis.truncate() * p.z) + m.w_axis.truncate()
}

fn dot_f32(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

fn cross_f32(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

fn quat_mat3_f32(q: [f64; 4]) -> Mat3 {
    let [w, x, y, z] = q.map(|v| v as f32);
    let n = (((w * w + x * x) + y * y) + z * z).sqrt();
    let unit = if n == 0.0 {
        [0.0, 1.0, 0.0, 0.0]
    } else {
        let r = 1.0 / n;
        [w * r, x * r, y * r, z * r]
    };
    quat_as_is_mat3_f32(unit)
}

/// The rotation matrix of a quaternion `(w, x, y, z)` taken as it is (not made unit), as Blender forms it: in 64 bits
/// from `√2 q` (the products are the doubled ones of the usual form), rounded once.
pub fn quat_as_is_mat3_f32(q: [f32; 4]) -> Mat3 {
    let [w, x, y, z] = q.map(|v| f64::from(v) * std::f64::consts::SQRT_2);
    let (wx, wy, wz, xx, xy, xz, yy, yz, zz) = (w * x, w * y, w * z, x * x, x * y, x * z, y * y, y * z, z * z);
    DMat3::from_cols(
        DVec3::new((1.0 - yy) - zz, xy + wz, xz - wy),
        DVec3::new(xy - wz, (1.0 - xx) - zz, yz + wx),
        DVec3::new(xz + wy, yz - wx, (1.0 - xx) - yy),
    )
    .as_mat3()
}

/// In 64 bits, rounded once. With the axes renamed so that the turning order's are x, y, z (angles `a`, `b`, `h`), the
/// rotation `Rz(h) Ry(b) Rx(a)` multiplied out, each product bracketed as below; an odd order negates the angles.
fn euler_mat3_f32(e: DVec3, order: EulerOrder) -> Mat3 {
    let [i, j, k] = order.axes();
    let odd = matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx);
    let angle = |axis: usize| if odd { -e[axis] } else { e[axis] };
    let ((sa, ca), (sb, cb), (sh, ch)) = (angle(i).sin_cos(), angle(j).sin_cos(), angle(k).sin_cos());
    let mut cols = [[0.0f64; 3]; 3]; // [column][row]
    cols[i][i] = cb * ch;
    cols[j][i] = sb * (sa * ch) - ca * sh;
    cols[k][i] = sb * (ca * ch) + sa * sh;
    cols[i][j] = cb * sh;
    cols[j][j] = sb * (sa * sh) + ca * ch;
    cols[k][j] = sb * (ca * sh) - sa * ch;
    cols[i][k] = -sb;
    cols[j][k] = cb * sa;
    cols[k][k] = cb * ca;
    DMat3::from_cols_array_2d(&cols).as_mat3()
}

fn axis_angle_mat3_f32(angle: f32, axis: Vec3) -> Mat3 {
    let (u, len) = unit_and_length_f32(axis);
    if len == 0.0 {
        return Mat3::IDENTITY;
    }
    let (s, c) = (angle.sin(), angle.cos());
    let t = 1.0 - c;
    let (x, y, z) = (u.x, u.y, u.z);
    let (xy, xz, yz) = ((x * y) * t, (x * z) * t, (y * z) * t);
    let (sx, sy, sz) = (x * s, y * s, z * s);
    Mat3::from_cols(
        Vec3::new((x * x) * t + c, xy + sz, xz - sy),
        Vec3::new(xy - sz, (y * y) * t + c, yz + sx),
        Vec3::new(xz + sy, yz - sx, (z * z) * t + c),
    )
}

fn unit_and_length_f32(v: Vec3) -> (Vec3, f32) {
    let d = dot_f32(v, v);
    if d > 1e-35 {
        let len = d.sqrt();
        (v * (1.0 / len), len)
    } else {
        (Vec3::ZERO, 0.0)
    }
}

fn det3_f32(m: &Mat4) -> f32 {
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    a.x * (b.y * c.z - c.y * b.z) - b.x * (a.y * c.z - c.y * a.z) + c.x * (a.y * b.z - b.y * a.z)
}

fn axis_lengths_f32(m: &Mat4) -> Vec3 {
    let len = |c: Vec4| dot_f32(c.truncate(), c.truncate()).sqrt();
    Vec3::new(len(m.x_axis), len(m.y_axis), len(m.z_axis))
}

fn volume_axis_lengths_f32(m: &Mat4) -> Vec3 {
    let l = axis_lengths_f32(m);
    let product = (l.x * l.y) * l.z;
    if product == 0.0 { l } else { l * (det3_f32(m) / product).abs().cbrt() }
}

fn scale_axes_f32(m: &mut Mat4, s: Vec3) {
    m.x_axis = (m.x_axis.truncate() * s.x).extend(m.x_axis.w);
    m.y_axis = (m.y_axis.truncate() * s.y).extend(m.y_axis.w);
    m.z_axis = (m.z_axis.truncate() * s.z).extend(m.z_axis.w);
}

fn normalize_axes_f32(m: &mut Mat4) -> Vec3 {
    let mut lengths = Vec3::ZERO;
    for (i, col) in [&mut m.x_axis, &mut m.y_axis, &mut m.z_axis].into_iter().enumerate() {
        let (u, len) = unit_and_length_f32(col.truncate());
        let w = if len != 0.0 { col.w / len } else { col.w };
        *col = u.extend(w);
        lengths[i] = len;
    }
    lengths
}

/// [`unshear`] in Blender's 32-bit steps: X is turned from Z to the angle `θ + (π/2 - θ) / 2` (θ their angle), Z rebuilt
/// perpendicular to it in their plane.
fn unshear_f32(m: &mut Mat4, normalize: bool) {
    let mut y = m.y_axis.truncate();
    let mut x = m.x_axis.truncate();
    let mut z = m.z_axis.truncate();
    let y_sq = dot_f32(y, y);
    if y_sq > 0.0 {
        x += y * (-dot_f32(x, y) / y_sq);
        z += y * (-dot_f32(z, y) / y_sq);
        if normalize {
            y *= 1.0 / y_sq.sqrt();
        }
    }
    let (mut nx, lx) = unit_and_length_f32(x);
    let (mut nz, lz) = unit_and_length_f32(z);
    let cos = dot_f32(nx, nz);
    if cos.abs() > 1e-4 && cos.abs() < 1.0 - f32::EPSILON {
        let angle = cos.acos();
        let target = angle + (std::f32::consts::FRAC_PI_2 - angle) / 2.0;
        nx += nz * -cos;
        nx *= target.sin() / dot_f32(nx, nx).sqrt();
        nx += nz * target.cos();
        nz = unit_and_length_f32(cross_f32(cross_f32(nx, nz), nx)).0;
        if !normalize {
            let f = angle.sin().sqrt();
            x = nx * (f * lx);
            z = nz * (f * lz);
        }
    }
    if normalize {
        x = nx;
        z = nz;
    }
    m.x_axis = x.extend(m.x_axis.w);
    m.y_axis = y.extend(m.y_axis.w);
    m.z_axis = z.extend(m.z_axis.w);
}
