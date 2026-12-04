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
//! Against Blender's 32-bit numbers (`tests/data/object`): world matrices four deep and on bones agree within 5e-6,
//! camera projections and view-projections within 5e-6 (Blender's float rounding; ours is 64-bit throughout).

use anyhow::{bail, Result};

use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4};

/// The order an Euler rotation turns its axes in: `Xyz` turns about X first, then Y, then Z (`R = Rz · Ry · Rx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerOrder {
    Xyz,
    Xzy,
    Yxz,
    Yzx,
    Zxy,
    Zyx,
}

/// `rotation_mode`: which of an object's rotation channels its matrix reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationMode {
    Quaternion,
    Euler(EulerOrder),
    AxisAngle,
}

impl RotationMode {
    /// Blender's name of a rotation mode (`QUATERNION`, `XYZ` .. `ZYX`, `AXIS_ANGLE`).
    pub fn from_blender(name: &str) -> Result<Self> {
        use EulerOrder::*;
        Ok(match name {
            "QUATERNION" => Self::Quaternion,
            "AXIS_ANGLE" => Self::AxisAngle,
            "XYZ" => Self::Euler(Xyz),
            "XZY" => Self::Euler(Xzy),
            "YXZ" => Self::Euler(Yxz),
            "YZX" => Self::Euler(Yzx),
            "ZXY" => Self::Euler(Zxy),
            "ZYX" => Self::Euler(Zyx),
            _ => bail!("rotation mode {name:?} is not implemented"),
        })
    }
}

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

/// The rotation of Euler angles `e` (radians about X, Y, Z) turned in `order`.
pub fn euler_mat3(e: DVec3, order: EulerOrder) -> DMat3 {
    let (x, y, z) = (DMat3::from_rotation_x(e.x), DMat3::from_rotation_y(e.y), DMat3::from_rotation_z(e.z));
    // the first axis turned is the rightmost factor
    match order {
        EulerOrder::Xyz => z * y * x,
        EulerOrder::Xzy => y * z * x,
        EulerOrder::Yxz => z * x * y,
        EulerOrder::Yzx => x * z * y,
        EulerOrder::Zxy => y * x * z,
        EulerOrder::Zyx => x * y * z,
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
        RotationMode::Euler(order) => euler_mat3(c.delta_rotation_euler, order) * euler_mat3(c.rotation_euler, order),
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
