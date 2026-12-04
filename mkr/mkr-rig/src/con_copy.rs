//! The constraints that copy: Copy Transforms, Copy Rotation, Copy Location and Transformation.
//!
//! Each takes the owner's matrix and the target's matrix ALREADY in the constraint's owner and target spaces and
//! returns the owner's new matrix in owner space, at influence 1 (converting spaces and blending by influence is the
//! caller's). A bone target's `head_tail` moves the target's matrix before it is converted: [`bone_target_at`].
//!
//! The owner's rotation order (what `AUTO` means) is passed as an [`EulerOrder`]: [`EulerOrder::of_rotation_mode`]
//! gives it from the owner's `rotation_mode` (a quaternion or axis-angle owner counts as `XYZ`). Transformation's
//! `from_rotation_mode = AUTO` takes the OWNER's order too, not the target's.
//!
//! Settings are read by their RNA names with the `from_name` functions; a name this module does not know is an
//! `Err` naming it. A target B-Bone followed along its segments (`use_bbone_shape` on a bone of more than one
//! segment) is an `Err`.
//!
//! Behaviour the numbers showed (Blender 4.2.3):
//! - A matrix is split into location, rotation and scale with the rotation's columns the unit columns, all three
//!   negated (rotation and scales) when the 3x3 has a negative determinant.
//! - An Euler triple read from a matrix is, of the two triples that give it, the one of the smaller sum of absolute
//!   angles; read "compatibly" with a previous triple, each candidate is first moved by whole turns towards it and the
//!   nearer one (sum of absolute differences) is kept. Near gimbal lock (`cos` of the middle angle under 3.75e-5) the
//!   last angle is 0.
//! - Copy Rotation reads the owner's Euler triple from its normalized columns WITHOUT removing a negative scale, but
//!   rebuilds the matrix from the split rotation and scale above.
//!
//! Precision: Blender computes in 32-bit floats, this module in 64; over the 502 cases in `tests/data/con_copy` the
//! largest difference from Blender's matrices is 4.7e-6 (Transformation; the others under 1e-6). Where Blender picks between two Euler
//! solutions or wraps an angle by a turn on a comparison, a value exactly at the threshold may go the other way in 64
//! bits (an equivalent Euler triple; it only shows when a channel is then dropped, inverted or offset).
//!
//! In 32 bits: [`copy_transforms_f32`], [`copy_rotation_f32`], [`copy_location_f32`], [`transformation_f32`] and
//! [`bone_target_at_f32`] take and give Blender's own 32-bit matrices and are Blender's numbers bit for bit, every
//! option (26 800 cases in `tests/data/con_copy/bits_*`, the reference scene's settings 2000 each, near the origin and
//! 400 m out).

use anyhow::{bail, Result};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::math::{DMat3, DMat4, DQuat, DVec3, EulerOrder};

// ---------------------------------------------------------------------------------------------------------------
// Settings

/// Copy Transforms' `mix_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformsMix {
    Replace,
    BeforeFull,
    AfterFull,
    Before,
    After,
    BeforeSplit,
    AfterSplit,
}

impl TransformsMix {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "BEFORE_FULL" => Self::BeforeFull,
            "AFTER_FULL" => Self::AfterFull,
            "BEFORE" => Self::Before,
            "AFTER" => Self::After,
            "BEFORE_SPLIT" => Self::BeforeSplit,
            "AFTER_SPLIT" => Self::AfterSplit,
            _ => bail!("Copy Transforms mix_mode '{name}' is not implemented"),
        })
    }
}

/// A Copy Transforms constraint (`head_tail` is [`bone_target_at`]'s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyTransforms {
    pub mix_mode: TransformsMix,
    pub remove_target_shear: bool,
}

/// Copy Rotation's `mix_mode` (its deprecated `use_offset` is only `mix_mode != REPLACE`: read `mix_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationMix {
    Replace,
    Add,
    Before,
    After,
    Offset,
}

impl RotationMix {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "ADD" => Self::Add,
            "BEFORE" => Self::Before,
            "AFTER" => Self::After,
            "OFFSET" => Self::Offset,
            _ => bail!("Copy Rotation mix_mode '{name}' is not implemented"),
        })
    }
}

/// A Copy Rotation constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyRotation {
    /// `use_x`, `use_y`, `use_z`.
    pub use_axis: [bool; 3],
    /// `invert_x`, `invert_y`, `invert_z`.
    pub invert: [bool; 3],
    pub mix_mode: RotationMix,
    /// `euler_order`; `None` is `AUTO`.
    pub euler_order: Option<EulerOrder>,
}

/// A Copy Location constraint (`head_tail` is [`bone_target_at`]'s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyLocation {
    /// `use_x`, `use_y`, `use_z`.
    pub use_axis: [bool; 3],
    /// `invert_x`, `invert_y`, `invert_z`.
    pub invert: [bool; 3],
    pub use_offset: bool,
}

/// Transformation's `map_from` / `map_to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformChannel {
    Location,
    Rotation,
    Scale,
}

impl TransformChannel {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "LOCATION" => Self::Location,
            "ROTATION" => Self::Rotation,
            "SCALE" => Self::Scale,
            _ => bail!("Transformation map '{name}' is not implemented"),
        })
    }
}

/// Transformation's `from_rotation_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FromRotationMode {
    /// `AUTO`: Euler in the owner's order.
    Auto,
    Euler(EulerOrder),
    /// `QUATERNION`: `2 asin` of the quaternion's x, y, z (its `w` made positive).
    Quaternion,
    /// `SWING_TWIST_X` / `Y` / `Z` (0, 1, 2): the twist's angle on its axis, `2 asin` of the swing's other two.
    SwingTwist(usize),
}

impl FromRotationMode {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "AUTO" => Self::Auto,
            "QUATERNION" => Self::Quaternion,
            "SWING_TWIST_X" => Self::SwingTwist(0),
            "SWING_TWIST_Y" => Self::SwingTwist(1),
            "SWING_TWIST_Z" => Self::SwingTwist(2),
            _ => match EulerOrder::from_blender(name) {
                Ok(order) => Self::Euler(order),
                Err(_) => bail!("Transformation from_rotation_mode '{name}' is not implemented"),
            },
        })
    }
}

/// Transformation's `mix_mode` (the location's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocationMix {
    Replace,
    Add,
}

impl LocationMix {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "ADD" => Self::Add,
            _ => bail!("Transformation mix_mode '{name}' is not implemented"),
        })
    }
}

/// Transformation's `mix_mode_rot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformRotationMix {
    Replace,
    Add,
    Before,
    After,
}

impl TransformRotationMix {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "ADD" => Self::Add,
            "BEFORE" => Self::Before,
            "AFTER" => Self::After,
            _ => bail!("Transformation mix_mode_rot '{name}' is not implemented"),
        })
    }
}

/// Transformation's `mix_mode_scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMix {
    Replace,
    Multiply,
}

impl ScaleMix {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "MULTIPLY" => Self::Multiply,
            _ => bail!("Transformation mix_mode_scale '{name}' is not implemented"),
        })
    }
}

/// An axis setting `X` / `Y` / `Z` (Transformation's `map_to_x_from` ..) as 0, 1, 2.
pub fn axis_from_name(name: &str) -> Result<usize> {
    Ok(match name {
        "X" => 0,
        "Y" => 1,
        "Z" => 2,
        _ => bail!("axis '{name}' is not implemented"),
    })
}

/// A Transformation constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transformation {
    pub map_from: TransformChannel,
    /// The source range of `map_from`: `from_min_x/y/z` for `LOCATION`, `from_min_x_rot..` for `ROTATION`,
    /// `from_min_x_scale..` for `SCALE`.
    pub from_min: [f64; 3],
    /// As `from_min`, with `from_max_..`.
    pub from_max: [f64; 3],
    pub from_rotation_mode: FromRotationMode,
    pub map_to: TransformChannel,
    /// The destination range of `map_to`: `to_min_x/y/z`, `to_min_x_rot..` or `to_min_x_scale..`.
    pub to_min: [f64; 3],
    /// As `to_min`, with `to_max_..`.
    pub to_max: [f64; 3],
    /// `map_to_x_from`, `map_to_y_from`, `map_to_z_from` as 0, 1, 2.
    pub map_to_from: [usize; 3],
    /// `to_euler_order`; `None` is `AUTO`.
    pub to_euler_order: Option<EulerOrder>,
    pub mix_mode: LocationMix,
    pub mix_mode_rot: TransformRotationMix,
    pub mix_mode_scale: ScaleMix,
    pub use_motion_extrapolate: bool,
}

// ---------------------------------------------------------------------------------------------------------------
// The constraints

/// A bone target's matrix at `head_tail` along the bone: `head` is the target bone's matrix (armature space, or
/// world: the conversions after it multiply on the left, so the result is the same), `length` the bone's rest
/// length. The translation moves `head_tail * length` along the matrix's Y column (its scale included); the rest is
/// kept. Under 1e-6 the matrix is returned as it is. A B-Bone followed along its segments (`use_bbone_shape` with
/// `bbone_segments > 1`) is an `Err`.
pub fn bone_target_at(
    head: &DMat4,
    length: f64,
    head_tail: f64,
    use_bbone_shape: bool,
    bbone_segments: u32,
) -> Result<DMat4> {
    if use_bbone_shape && bbone_segments > 1 {
        bail!("use_bbone_shape on a target bone of {bbone_segments} B-Bone segments is not implemented");
    }
    let mut m = *head;
    if head_tail >= 1e-6 {
        m.w_axis += head.y_axis * (length * head_tail);
        m.w_axis.w = head.w_axis.w;
    }
    Ok(m)
}

/// Copy Transforms.
pub fn copy_transforms(owner: &DMat4, target: &DMat4, c: &CopyTransforms) -> DMat4 {
    let target = if c.remove_target_shear { unshear_about_y(target, false) } else { *target };
    match c.mix_mode {
        TransformsMix::Replace => target,
        TransformsMix::BeforeFull => target * *owner,
        TransformsMix::AfterFull => *owner * target,
        TransformsMix::Before => compose_aligned(&target, owner),
        TransformsMix::After => compose_aligned(owner, &target),
        TransformsMix::BeforeSplit => compose_split(&target, owner),
        TransformsMix::AfterSplit => compose_split(owner, &target),
    }
}

/// Copy Rotation. `owner_order` is the owner's rotation order ([`EulerOrder::of_rotation_mode`]).
pub fn copy_rotation(owner: &DMat4, target: &DMat4, c: &CopyRotation, owner_order: EulerOrder) -> DMat4 {
    let order = c.euler_order.unwrap_or(owner_order);
    let parts = Trs::of(owner);
    let own = order.angles(&unit_columns(owner));
    let copied = euler_near(&unit_columns(&unshear_about_y(target, true)), &own, order);

    let mut e = copied;
    for axis in 0..3 {
        if !c.use_axis[axis] {
            // A dropped channel keeps the owner's angle when replacing, else is zero (it is added or composed).
            e[axis] = match c.mix_mode {
                RotationMix::Replace | RotationMix::Offset => own[axis],
                _ => 0.0,
            };
            continue;
        }
        if c.mix_mode == RotationMix::Offset {
            // The legacy offset: the triple so far, turned further by the owner's angle on this axis.
            let mut single = [0.0; 3];
            single[axis] = own[axis];
            e = order.angles(&(order.mat3(e) * order.mat3(single)));
        }
        if c.invert[axis] {
            e[axis] = -e[axis];
        }
    }
    if c.mix_mode == RotationMix::Add {
        for (v, o) in e.iter_mut().zip(own) {
            *v += o;
        }
    }
    wrap_towards(&mut e, &own);
    let copied = order.mat3(e);
    let rot = match c.mix_mode {
        RotationMix::Before => copied * parts.rot,
        RotationMix::After => parts.rot * copied,
        RotationMix::Replace | RotationMix::Offset | RotationMix::Add => copied,
    };
    Trs { rot, ..parts }.matrix()
}

/// Copy Location.
pub fn copy_location(owner: &DMat4, target: &DMat4, c: &CopyLocation) -> DMat4 {
    let mut m = *owner;
    for axis in 0..3 {
        if c.use_axis[axis] {
            let v = target.w_axis[axis];
            let v = if c.invert[axis] { -v } else { v };
            m.w_axis[axis] = if c.use_offset { v + owner.w_axis[axis] } else { v };
        }
    }
    m
}

/// Transformation. `owner_order` is the owner's rotation order ([`EulerOrder::of_rotation_mode`]): what `AUTO`
/// means for both `from_rotation_mode` and `to_euler_order`.
pub fn transformation(owner: &DMat4, target: &DMat4, c: &Transformation, owner_order: EulerOrder) -> DMat4 {
    let source: [f64; 3] = match c.map_from {
        TransformChannel::Location => target.w_axis.truncate().to_array(),
        TransformChannel::Rotation => rotation_channels(target, owner_order, c.from_rotation_mode),
        TransformChannel::Scale => {
            // Column lengths, all negative when the matrix is (which axis flips cannot be told).
            let sign = if DMat3::from_mat4(*target).determinant() < 0.0 { -1.0 } else { 1.0 };
            [target.x_axis, target.y_axis, target.z_axis].map(|c| sign * c.truncate().length())
        }
    };
    // Each source channel as a fraction of its range: clamped to it unless extrapolating; an empty range is 0.
    let fraction: [f64; 3] = std::array::from_fn(|i| {
        let (lo, hi) = (c.from_min[i], c.from_max[i]);
        let v = if c.use_motion_extrapolate {
            source[i]
        } else if source[i] < lo {
            lo
        } else if source[i] > hi {
            hi
        } else {
            source[i]
        };
        if hi - lo != 0.0 {
            (v - lo) / (hi - lo)
        } else {
            0.0
        }
    });
    let mapped: [f64; 3] =
        std::array::from_fn(|i| c.to_min[i] + fraction[c.map_to_from[i]] * (c.to_max[i] - c.to_min[i]));

    let mut parts = Trs::of(owner);
    match c.map_to {
        TransformChannel::Location => {
            let v = DVec3::from_array(mapped);
            parts.loc = match c.mix_mode {
                LocationMix::Replace => v,
                LocationMix::Add => parts.loc + v,
            };
        }
        TransformChannel::Scale => {
            let v = DVec3::from_array(mapped);
            parts.scale = match c.mix_mode_scale {
                ScaleMix::Replace => v,
                ScaleMix::Multiply => parts.scale * v,
            };
        }
        TransformChannel::Rotation => {
            let order = c.to_euler_order.unwrap_or(owner_order);
            parts.rot = match c.mix_mode_rot {
                TransformRotationMix::Replace => order.mat3(mapped),
                TransformRotationMix::Before => order.mat3(mapped) * parts.rot,
                TransformRotationMix::After => parts.rot * order.mat3(mapped),
                TransformRotationMix::Add => {
                    let own = order.angles(&unit_columns3(&parts.rot));
                    order.mat3(std::array::from_fn(|i| mapped[i] + own[i]))
                }
            };
        }
    }
    parts.matrix()
}

// ---------------------------------------------------------------------------------------------------------------
// Matrices

/// A matrix's location, rotation and scale (`rot`'s columns are unit and its determinant positive; a negative
/// matrix negates all three scales).
#[derive(Clone, Copy, Debug)]
struct Trs {
    loc: DVec3,
    rot: DMat3,
    scale: DVec3,
}

impl Trs {
    fn of(m: &DMat4) -> Self {
        let cols = [m.x_axis, m.y_axis, m.z_axis].map(|c| unit(c.truncate()));
        let mut rot = DMat3::from_cols(cols[0].0, cols[1].0, cols[2].0);
        let mut scale = DVec3::new(cols[0].1, cols[1].1, cols[2].1);
        if rot.determinant() < 0.0 {
            rot = -rot;
            scale = -scale;
        }
        Self { loc: m.w_axis.truncate(), rot, scale }
    }

    fn matrix(&self) -> DMat4 {
        let s = DMat3::from_diagonal(self.scale);
        let mut m = DMat4::from_mat3(self.rot * s);
        m.w_axis = self.loc.extend(1.0);
        m
    }
}

/// A unit vector and the length; a vector of no length (under 1e-35) gives zero.
fn unit(v: DVec3) -> (DVec3, f64) {
    let len = v.length();
    if len > 1e-35 {
        (v / len, len)
    } else {
        (DVec3::ZERO, 0.0)
    }
}

/// A 4x4's 3x3 with each column made unit (a negative matrix stays negative).
fn unit_columns(m: &DMat4) -> DMat3 {
    unit_columns3(&DMat3::from_mat4(*m))
}

fn unit_columns3(m: &DMat3) -> DMat3 {
    DMat3::from_cols(unit(m.x_axis).0, unit(m.y_axis).0, unit(m.z_axis).0)
}

/// `a` then `b` as a parent and a child that inherits scale aligned: the location is `b`'s through `a`, the
/// rotations compose, the scales multiply per axis.
fn compose_aligned(a: &DMat4, b: &DMat4) -> DMat4 {
    let (ta, tb) = (Trs::of(a), Trs::of(b));
    Trs { loc: a.transform_point3(tb.loc), rot: ta.rot * tb.rot, scale: ta.scale * tb.scale }.matrix()
}

/// `a` and `b` channel by channel: locations add, rotations compose, scales multiply per axis.
fn compose_split(a: &DMat4, b: &DMat4) -> DMat4 {
    let (ta, tb) = (Trs::of(a), Trs::of(b));
    Trs { loc: ta.loc + tb.loc, rot: ta.rot * tb.rot, scale: ta.scale * tb.scale }.matrix()
}

/// The matrix without its shear, the Y column kept: X and Z lose their part along Y; then, if they are still at an
/// angle `phi` to each other that is not right (and neither nearly right nor degenerate), both turn by the same
/// amount in their plane, symmetric about their bisector, to stand square, and keep their area (each length times
/// `sqrt(sin phi)`). With `normalize` all three columns come out unit.
fn unshear_about_y(m: &DMat4, normalize: bool) -> DMat4 {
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
    let (ux, lx) = unit(x);
    let (uz, lz) = unit(z);
    let cos_phi = ux.dot(uz);
    let (mut ux, mut uz) = (ux, uz);
    if cos_phi.abs() > 1e-4 && cos_phi.abs() < 1.0 - f32::EPSILON as f64 {
        let bisector = unit(ux + uz).0;
        let across = unit(ux - uz).0;
        ux = (bisector + across) * std::f64::consts::FRAC_1_SQRT_2;
        uz = unit((bisector - across) * std::f64::consts::FRAC_1_SQRT_2).0;
        if !normalize {
            let keep = cos_phi.acos().sin().sqrt();
            x = ux * (lx * keep);
            z = uz * (lz * keep);
        }
    }
    if normalize {
        x = ux;
        z = uz;
    }
    DMat4::from_cols(x.extend(m.x_axis.w), y.extend(m.y_axis.w), z.extend(m.z_axis.w), m.w_axis)
}

// ---------------------------------------------------------------------------------------------------------------
// Euler angles

fn l1(e: &[f64; 3], to: &[f64; 3]) -> f64 {
    (0..3).map(|i| (e[i] - to[i]).abs()).sum()
}

/// A matrix's triple (unit columns) nearest `near`: both triples moved by whole turns towards it, the nearer kept.
fn euler_near(m: &DMat3, near: &[f64; 3], order: EulerOrder) -> [f64; 3] {
    let (mut one, mut two) = order.pair(m);
    wrap_towards(&mut one, near);
    wrap_towards(&mut two, near);
    if l1(&one, near) > l1(&two, near) {
        two
    } else {
        one
    }
}

/// Each angle more than half a turn from `near` moved by the nearest whole number of turns; then an angle still
/// more than half a turn away while the other two are within a quarter turn moves one more turn.
fn wrap_towards(e: &mut [f64; 3], near: &[f64; 3]) {
    let mut d = [0.0; 3];
    for i in 0..3 {
        d[i] = e[i] - near[i];
        if d[i].abs() > PI {
            // Half turns round away from `near`'s side the same way both ways: |d|/TAU + 0.5, floored.
            let turns = (d[i].abs() / TAU + 0.5).floor();
            e[i] -= d[i].signum() * turns * TAU;
            d[i] = e[i] - near[i];
        }
    }
    for i in 0..3 {
        let others = [(i + 1) % 3, (i + 2) % 3];
        if d[i].abs() > PI && others.iter().all(|&o| d[o].abs() < FRAC_PI_2) {
            e[i] -= d[i].signum() * TAU;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Quaternion channels

/// A matrix's rotation as a unit quaternion of non-negative `w` (the columns made unit, a negative matrix negated).
fn quat_of(m: &DMat4) -> DQuat {
    let mut r = unit_columns(m);
    let det = r.determinant();
    if !det.is_finite() {
        r = DMat3::IDENTITY;
    } else if det < 0.0 {
        r = -r;
    }
    let q = DQuat::from_mat3(&r).normalize();
    if q.w < 0.0 {
        -q
    } else {
        q
    }
}

fn pseudo_angle(v: f64) -> f64 {
    2.0 * v.clamp(-1.0, 1.0).asin()
}

/// The three rotation channels Transformation reads from its target.
fn rotation_channels(m: &DMat4, auto_order: EulerOrder, mode: FromRotationMode) -> [f64; 3] {
    match mode {
        FromRotationMode::Auto => auto_order.angles(&unit_columns(m)),
        FromRotationMode::Euler(order) => order.angles(&unit_columns(m)),
        FromRotationMode::Quaternion => {
            let q = quat_of(m);
            [q.x, q.y, q.z].map(pseudo_angle)
        }
        FromRotationMode::SwingTwist(axis) => {
            // q = swing * twist, the twist about `axis`: its half angle is atan2(q[axis], w).
            let q = quat_of(m);
            let half = q.to_array()[axis].atan2(q.w);
            let twist = DQuat::from_axis_angle(DVec3::AXES[axis], 2.0 * half);
            let swing = q * twist.inverse();
            let mut out = [swing.x, swing.y, swing.z].map(pseudo_angle);
            out[axis] = 2.0 * half;
            out
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// In 32 bits, as Blender computes them, bit for bit (found from Blender's numbers: `tests/data/con_copy/bits_*`).
//
// The same constraints on Blender's own 32-bit matrices (in the constraint's owner and target spaces), each step
// rounded where Blender rounds it: sums of three products left to right, 4x4 products summed in pairs, a vector made
// unit by `1 / sqrt(x x + y y + z z)` (left to right), trigonometry in 32 bits (the C library's single-precision
// functions, which Rust's `f32` methods call), and a rotation matrix of Euler angles formed in 64 bits from the 32-bit
// angles and rounded once.

use glam::{Mat3, Mat4, Vec3, Vec4};

fn dot32(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// A unit vector and the length; under 1e-35 squared, zero.
fn unit32(v: Vec3) -> (Vec3, f32) {
    let d = dot32(v, v);
    if d > 1e-35 {
        let len = d.sqrt();
        (v * (1.0 / len), len)
    } else {
        (Vec3::ZERO, 0.0)
    }
}

fn cross32(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

fn det32(m: &Mat3) -> f32 {
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    a.x * (b.y * c.z - c.y * b.z) - b.x * (a.y * c.z - c.y * a.z) + c.x * (a.y * b.z - b.y * a.z)
}

/// `a b` (3x3): each entry's three products summed left to right.
fn mul3_32(a: &Mat3, b: &Mat3) -> Mat3 {
    let col = |c: Vec3| (a.x_axis * c.x + a.y_axis * c.y) + a.z_axis * c.z;
    Mat3::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis))
}

/// `a b` (4x4): each entry's four products summed in pairs.
fn mul4_32(a: &Mat4, b: &Mat4) -> Mat4 {
    let col = |c: Vec4| (a.x_axis * c.x + a.y_axis * c.y) + (a.z_axis * c.z + a.w_axis * c.w);
    Mat4::from_cols(col(b.x_axis), col(b.y_axis), col(b.z_axis), col(b.w_axis))
}

/// A point through a 4x4: `((c0 x + c1 y) + c2 z) + c3`.
fn point32(m: &Mat4, p: Vec3) -> Vec3 {
    ((m.x_axis.truncate() * p.x + m.y_axis.truncate() * p.y) + m.z_axis.truncate() * p.z) + m.w_axis.truncate()
}

fn unit_columns32(m: &Mat3) -> Mat3 {
    Mat3::from_cols(unit32(m.x_axis).0, unit32(m.y_axis).0, unit32(m.z_axis).0)
}

/// [`Trs`] in 32 bits.
#[derive(Clone, Copy, Debug)]
struct Trs32 {
    loc: Vec3,
    rot: Mat3,
    scale: Vec3,
}

impl Trs32 {
    fn of(m: &Mat4) -> Self {
        let cols = [m.x_axis, m.y_axis, m.z_axis].map(|c| unit32(c.truncate()));
        let mut rot = Mat3::from_cols(cols[0].0, cols[1].0, cols[2].0);
        let mut scale = Vec3::new(cols[0].1, cols[1].1, cols[2].1);
        if det32(&rot) < 0.0 {
            rot = -rot;
            scale = -scale;
        }
        Self { loc: m.w_axis.truncate(), rot, scale }
    }

    fn matrix(&self) -> Mat4 {
        Mat4::from_cols(
            (self.rot.x_axis * self.scale.x).extend(0.0),
            (self.rot.y_axis * self.scale.y).extend(0.0),
            (self.rot.z_axis * self.scale.z).extend(0.0),
            self.loc.extend(1.0),
        )
    }
}

/// [`unshear_about_y`] in 32 bits: X is turned away from Z to the angle `phi + (pi/2 - phi) / 2` in their plane, Z
/// rebuilt square to it there.
fn unshear_about_y32(m: &Mat4, normalize: bool) -> Mat4 {
    let mut y = m.y_axis.truncate();
    let mut x = m.x_axis.truncate();
    let mut z = m.z_axis.truncate();
    let y_sq = dot32(y, y);
    if y_sq > 0.0 {
        x += y * (-dot32(x, y) / y_sq);
        z += y * (-dot32(z, y) / y_sq);
        if normalize {
            y *= 1.0 / y_sq.sqrt();
        }
    }
    let (mut ux, lx) = unit32(x);
    let (mut uz, lz) = unit32(z);
    let cos = dot32(ux, uz);
    if cos.abs() > 1e-4 && cos.abs() < 1.0 - f32::EPSILON {
        let phi = cos.acos();
        let turned = phi + (std::f32::consts::FRAC_PI_2 - phi) / 2.0;
        ux += uz * -cos;
        ux *= turned.sin() / dot32(ux, ux).sqrt();
        ux += uz * turned.cos();
        uz = unit32(cross32(cross32(ux, uz), ux)).0;
        if !normalize {
            let keep = phi.sin().sqrt();
            x = ux * (keep * lx);
            z = uz * (keep * lz);
        }
    }
    if normalize {
        x = ux;
        z = uz;
    }
    Mat4::from_cols(x.extend(m.x_axis.w), y.extend(m.y_axis.w), z.extend(m.z_axis.w), m.w_axis)
}

fn odd(order: EulerOrder) -> bool {
    matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx)
}

/// The rotation of 32-bit angles in `order`: formed in 64 bits, rounded once. With the axes renamed so that the
/// order's are x, y, z (angles `a`, `b`, `h`, all negated for an odd order), `Rz(h) Ry(b) Rx(a)` multiplied out.
fn euler_mat32(e: [f32; 3], order: EulerOrder) -> Mat3 {
    let [i, j, k] = order.axes();
    let sign = if odd(order) { -1.0 } else { 1.0 };
    let angle = |axis: usize| sign * f64::from(e[axis]);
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

/// [`EulerOrder::pair`] in 32 bits.
fn euler_pair32(m: &Mat3, order: EulerOrder) -> ([f32; 3], [f32; 3]) {
    let axes = order.axes();
    let r = |row: usize, col: usize| m.col(axes[col])[axes[row]];
    let cb = r(0, 0).hypot(r(1, 0));
    let (first, second) = if cb > 0.0000375 {
        (
            [r(2, 1).atan2(r(2, 2)), (-r(2, 0)).atan2(cb), r(1, 0).atan2(r(0, 0))],
            [(-r(2, 1)).atan2(-r(2, 2)), (-r(2, 0)).atan2(-cb), (-r(1, 0)).atan2(-r(0, 0))],
        )
    } else {
        let t = [(-r(1, 2)).atan2(r(1, 1)), (-r(2, 0)).atan2(cb), 0.0];
        (t, t)
    };
    let place = |t: [f32; 3]| {
        let mut out = [0.0f32; 3];
        for (n, &axis) in axes.iter().enumerate() {
            out[axis] = if odd(order) { -t[n] } else { t[n] };
        }
        out
    };
    (place(first), place(second))
}

fn l1_32(e: &[f32; 3], to: &[f32; 3]) -> f32 {
    ((e[0] - to[0]).abs() + (e[1] - to[1]).abs()) + (e[2] - to[2]).abs()
}

/// [`EulerOrder::angles`] in 32 bits.
fn euler_of32(m: &Mat3, order: EulerOrder) -> [f32; 3] {
    let (one, two) = euler_pair32(m, order);
    if l1_32(&one, &[0.0; 3]) > l1_32(&two, &[0.0; 3]) { two } else { one }
}

/// [`euler_near`] in 32 bits.
fn euler_near32(m: &Mat3, near: &[f32; 3], order: EulerOrder) -> [f32; 3] {
    let (mut one, mut two) = euler_pair32(m, order);
    wrap_towards32(&mut one, near);
    wrap_towards32(&mut two, near);
    if l1_32(&one, near) > l1_32(&two, near) { two } else { one }
}

/// [`wrap_towards`] in 32 bits (the turn is `2 pi` rounded to 32 bits; the second test compares with 64-bit `pi`).
fn wrap_towards32(e: &mut [f32; 3], near: &[f32; 3]) {
    let half = std::f32::consts::PI;
    let turn = 2.0 * std::f32::consts::PI;
    let mut d = [0.0f32; 3];
    for i in 0..3 {
        d[i] = e[i] - near[i];
        if d[i] > half {
            e[i] -= (d[i] / turn + 0.5).floor() * turn;
            d[i] = e[i] - near[i];
        } else if d[i] < -half {
            e[i] += (-d[i] / turn + 0.5).floor() * turn;
            d[i] = e[i] - near[i];
        }
    }
    for i in 0..3 {
        let others = [(i + 1) % 3, (i + 2) % 3];
        if f64::from(d[i].abs()) > PI && others.iter().all(|&o| f64::from(d[o].abs()) < FRAC_PI_2) {
            if d[i] > 0.0 {
                e[i] -= turn;
            } else {
                e[i] += turn;
            }
        }
    }
}

/// [`bone_target_at`] in 32 bits: the tail is `head + Y length`, the point `(1 - t) head + t tail`.
pub fn bone_target_at_f32(
    head: &Mat4,
    length: f32,
    head_tail: f32,
    use_bbone_shape: bool,
    bbone_segments: u32,
) -> Result<Mat4> {
    if use_bbone_shape && bbone_segments > 1 {
        bail!("use_bbone_shape on a target bone of {bbone_segments} B-Bone segments is not implemented");
    }
    let mut m = *head;
    if head_tail >= 0.000001 {
        let h = head.w_axis.truncate();
        let tail = h + head.y_axis.truncate() * length;
        let loc = h * (1.0 - head_tail) + tail * head_tail;
        m.w_axis = loc.extend(head.w_axis.w);
    }
    Ok(m)
}

/// [`copy_transforms`] in 32 bits.
pub fn copy_transforms_f32(owner: &Mat4, target: &Mat4, c: &CopyTransforms) -> Mat4 {
    let target = if c.remove_target_shear { unshear_about_y32(target, false) } else { *target };
    let aligned = |a: &Mat4, b: &Mat4| {
        let (ta, tb) = (Trs32::of(a), Trs32::of(b));
        Trs32 { loc: point32(a, tb.loc), rot: mul3_32(&ta.rot, &tb.rot), scale: ta.scale * tb.scale }.matrix()
    };
    let split = |a: &Mat4, b: &Mat4| {
        let (ta, tb) = (Trs32::of(a), Trs32::of(b));
        Trs32 { loc: ta.loc + tb.loc, rot: mul3_32(&ta.rot, &tb.rot), scale: ta.scale * tb.scale }.matrix()
    };
    match c.mix_mode {
        TransformsMix::Replace => target,
        TransformsMix::BeforeFull => mul4_32(&target, owner),
        TransformsMix::AfterFull => mul4_32(owner, &target),
        TransformsMix::Before => aligned(&target, owner),
        TransformsMix::After => aligned(owner, &target),
        TransformsMix::BeforeSplit => split(&target, owner),
        TransformsMix::AfterSplit => split(owner, &target),
    }
}

/// [`copy_rotation`] in 32 bits.
pub fn copy_rotation_f32(owner: &Mat4, target: &Mat4, c: &CopyRotation, owner_order: EulerOrder) -> Mat4 {
    let order = c.euler_order.unwrap_or(owner_order);
    let parts = Trs32::of(owner);
    let own = euler_of32(&unit_columns32(&Mat3::from_mat4(*owner)), order);
    let straight = unshear_about_y32(target, true);
    let mut e = euler_near32(&unit_columns32(&Mat3::from_mat4(straight)), &own, order);
    for axis in 0..3 {
        if !c.use_axis[axis] {
            e[axis] = match c.mix_mode {
                RotationMix::Replace | RotationMix::Offset => own[axis],
                _ => 0.0,
            };
            continue;
        }
        if c.mix_mode == RotationMix::Offset {
            let mut single = [0.0f32; 3];
            single[axis] = own[axis];
            let turned = mul3_32(&euler_mat32(e, order), &euler_mat32(single, order));
            e = euler_of32(&unit_columns32(&turned), order);
        }
        if c.invert[axis] {
            e[axis] = -e[axis];
        }
    }
    if c.mix_mode == RotationMix::Add {
        for (v, o) in e.iter_mut().zip(own) {
            *v += o;
        }
    }
    wrap_towards32(&mut e, &own);
    let copied = euler_mat32(e, order);
    let rot = match c.mix_mode {
        RotationMix::Before => mul3_32(&copied, &parts.rot),
        RotationMix::After => mul3_32(&parts.rot, &copied),
        RotationMix::Replace | RotationMix::Offset | RotationMix::Add => copied,
    };
    Trs32 { rot, ..parts }.matrix()
}

/// [`copy_location`] in 32 bits (the offset is added even when off: zero, which turns a -0 into +0).
pub fn copy_location_f32(owner: &Mat4, target: &Mat4, c: &CopyLocation) -> Mat4 {
    let mut m = *owner;
    for axis in 0..3 {
        if c.use_axis[axis] {
            let v = target.w_axis[axis];
            let v = if c.invert[axis] { -v } else { v };
            m.w_axis[axis] = v + if c.use_offset { owner.w_axis[axis] } else { 0.0 };
        }
    }
    m
}

/// A rotation's quaternion `(w, x, y, z)`, `w >= 0`, in 32 bits: from the largest of `w` and the axis parts, read off
/// the (unit-column, made positive) matrix; made unit only when its squared length is off by 6e-4 or more.
fn quat_of32(m: &Mat4) -> [f32; 4] {
    let mut r = unit_columns32(&Mat3::from_mat4(*m));
    let det = det32(&r);
    if !det.is_finite() {
        r = Mat3::IDENTITY;
    } else if det < 0.0 {
        r = -r;
    }
    let a = |col: usize, row: usize| r.col(col)[row];
    let mut q = [0.0f32; 4];
    // The largest part: an axis i (with j, k the next two cyclically) or w.
    let major = if a(2, 2) < 0.0 {
        Some(if a(0, 0) > a(1, 1) { 0 } else { 1 })
    } else if a(0, 0) < -a(1, 1) {
        Some(2)
    } else {
        None
    };
    match major {
        Some(i) => {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let mut t = 1.0f32;
            for n in 0..3 {
                t = if n == i { t + a(n, n) } else { t - a(n, n) };
            }
            let mut s = 2.0 * t.sqrt();
            if a(j, k) < a(k, j) {
                s = -s;
            }
            q[1 + i] = 0.25 * s;
            let inv = 1.0 / s;
            q[0] = (a(j, k) - a(k, j)) * inv;
            q[1 + j] = (a(i, j) + a(j, i)) * inv;
            q[1 + k] = (a(k, i) + a(i, k)) * inv;
            if t == 1.0 && q[0] == 0.0 && q[1 + j] == 0.0 && q[1 + k] == 0.0 {
                q[1 + i] = 1.0;
            }
        }
        None => {
            let t = ((1.0 + a(0, 0)) + a(1, 1)) + a(2, 2);
            let s = 2.0 * t.sqrt();
            q[0] = 0.25 * s;
            let inv = 1.0 / s;
            q[1] = (a(1, 2) - a(2, 1)) * inv;
            q[2] = (a(2, 0) - a(0, 2)) * inv;
            q[3] = (a(0, 1) - a(1, 0)) * inv;
            if t == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[0] = 1.0;
            }
        }
    }
    let len_sq = ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2]) + q[3] * q[3];
    if (f64::from(len_sq) - 1.0).abs() >= f64::from(0.0002f32 * 3.0) {
        let len = len_sq.sqrt();
        if len != 0.0 {
            let inv = 1.0 / len;
            q = q.map(|v| v * inv);
        }
    }
    q
}

fn pseudo_angle32(v: f32) -> f32 {
    2.0 * v.clamp(-1.0, 1.0).asin()
}

/// The quaternion product `a b`, `(w, x, y, z)`, each part's four products summed left to right.
fn quat_mul32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}

/// [`rotation_channels`] in 32 bits.
fn rotation_channels32(m: &Mat4, auto_order: EulerOrder, mode: FromRotationMode) -> [f32; 3] {
    let unit = || unit_columns32(&Mat3::from_mat4(*m));
    match mode {
        FromRotationMode::Auto => euler_of32(&unit(), auto_order),
        FromRotationMode::Euler(order) => euler_of32(&unit(), order),
        FromRotationMode::Quaternion => {
            let q = quat_of32(m);
            [q[1], q[2], q[3]].map(pseudo_angle32)
        }
        FromRotationMode::SwingTwist(axis) => {
            let q = quat_of32(m);
            let half = q[axis + 1].atan2(q[0]);
            let mut inverse_twist = [half.cos(), 0.0, 0.0, 0.0];
            inverse_twist[axis + 1] = -half.sin();
            let swing = quat_mul32(q, inverse_twist);
            let mut out = [swing[1], swing[2], swing[3]].map(pseudo_angle32);
            out[axis] = 2.0 * half;
            out
        }
    }
}

/// [`transformation`] in 32 bits.
pub fn transformation_f32(owner: &Mat4, target: &Mat4, c: &Transformation, owner_order: EulerOrder) -> Mat4 {
    let source: [f32; 3] = match c.map_from {
        TransformChannel::Location => target.w_axis.truncate().to_array(),
        TransformChannel::Rotation => rotation_channels32(target, owner_order, c.from_rotation_mode),
        TransformChannel::Scale => {
            let lengths = [target.x_axis, target.y_axis, target.z_axis].map(|v| dot32(v.truncate(), v.truncate()).sqrt());
            if det32(&Mat3::from_mat4(*target)) < 0.0 { lengths.map(|v| -v) } else { lengths }
        }
    };
    let f = |v: [f64; 3]| v.map(|x| x as f32);
    let (from_min, from_max, to_min, to_max) = (f(c.from_min), f(c.from_max), f(c.to_min), f(c.to_max));
    let fraction: [f32; 3] = std::array::from_fn(|i| {
        let (lo, hi) = (from_min[i], from_max[i]);
        let v = if c.use_motion_extrapolate {
            source[i]
        } else if source[i] < lo {
            lo
        } else if source[i] > hi {
            hi
        } else {
            source[i]
        };
        if hi - lo != 0.0 { (v - lo) / (hi - lo) } else { 0.0 }
    });
    let mapped: [f32; 3] = std::array::from_fn(|i| to_min[i] + fraction[c.map_to_from[i]] * (to_max[i] - to_min[i]));

    let mut parts = Trs32::of(owner);
    match c.map_to {
        TransformChannel::Location => {
            let v = Vec3::from_array(mapped);
            parts.loc = match c.mix_mode {
                LocationMix::Replace => v,
                LocationMix::Add => parts.loc + v,
            };
        }
        TransformChannel::Scale => {
            let v = Vec3::from_array(mapped);
            parts.scale = match c.mix_mode_scale {
                ScaleMix::Replace => v,
                ScaleMix::Multiply => parts.scale * v,
            };
        }
        TransformChannel::Rotation => {
            let order = c.to_euler_order.unwrap_or(owner_order);
            parts.rot = match c.mix_mode_rot {
                TransformRotationMix::Replace => euler_mat32(mapped, order),
                TransformRotationMix::Before => mul3_32(&euler_mat32(mapped, order), &parts.rot),
                TransformRotationMix::After => mul3_32(&parts.rot, &euler_mat32(mapped, order)),
                TransformRotationMix::Add => {
                    let own = euler_of32(&unit_columns32(&parts.rot), order);
                    euler_mat32(std::array::from_fn(|i| mapped[i] + own[i]), order)
                }
            };
        }
    }
    parts.matrix()
}
