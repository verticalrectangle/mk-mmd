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

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4, quat_wxyz};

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

/// The order of an Euler rotation's turns: `Xyz` turns about X first, then Y, then Z (matrix `Rz Ry Rx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerOrder {
    Xyz,
    Xzy,
    Yxz,
    Yzx,
    Zxy,
    Zyx,
}

impl EulerOrder {
    /// From Blender's identifier (`"XYZ"` ... `"ZYX"`).
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "XYZ" => Self::Xyz,
            "XZY" => Self::Xzy,
            "YXZ" => Self::Yxz,
            "YZX" => Self::Yzx,
            "ZXY" => Self::Zxy,
            "ZYX" => Self::Zyx,
            _ => bail!("Euler order {name:?} is not implemented"),
        })
    }

    /// The rotation of angles `e` (radians about X, Y and Z) in this order.
    pub fn mat3(self, e: DVec3) -> DMat3 {
        let x = DMat3::from_rotation_x(e.x);
        let y = DMat3::from_rotation_y(e.y);
        let z = DMat3::from_rotation_z(e.z);
        match self {
            Self::Xyz => z * y * x,
            Self::Xzy => y * z * x,
            Self::Yxz => z * x * y,
            Self::Yzx => x * z * y,
            Self::Zxy => y * x * z,
            Self::Zyx => x * y * z,
        }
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
            _ => Self::Euler(DVec3::from(euler), EulerOrder::from_name(mode)?),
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
            Self::Euler(e, order) => order.mat3(e),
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
