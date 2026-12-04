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

use anyhow::{bail, Result};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::math::{DMat3, DMat4, DQuat, DVec3};

/// Below this, `cos` of the middle Euler angle counts as zero (gimbal lock).
const GIMBAL_COS: f64 = 3.75e-5;

// ---------------------------------------------------------------------------------------------------------------
// Settings

/// An Euler rotation order, named as Blender names it: `XYZ` turns about X first, then Y, then Z.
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
    /// `XYZ` .. `ZYX`.
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "XYZ" => Self::Xyz,
            "XZY" => Self::Xzy,
            "YXZ" => Self::Yxz,
            "YZX" => Self::Yzx,
            "ZXY" => Self::Zxy,
            "ZYX" => Self::Zyx,
            _ => bail!("Euler order '{name}' is not implemented"),
        })
    }

    /// A constraint's `euler_order` / `to_euler_order`: `AUTO` (the owner's order) is `None`.
    pub fn setting(name: &str) -> Result<Option<Self>> {
        if name == "AUTO" {
            Ok(None)
        } else {
            Self::from_name(name).map(Some)
        }
    }

    /// The order a constraint uses for an owner of this `rotation_mode`: its own if Euler, `XYZ` for `QUATERNION`
    /// and `AXIS_ANGLE`.
    pub fn of_rotation_mode(mode: &str) -> Result<Self> {
        match mode {
            "QUATERNION" | "AXIS_ANGLE" => Ok(Self::Xyz),
            _ => Self::from_name(mode),
        }
    }

    /// The axes in the order they turn, and whether that order is a cyclic shift of X, Y, Z.
    fn axes(self) -> ([usize; 3], bool) {
        match self {
            Self::Xyz => ([0, 1, 2], true),
            Self::Yzx => ([1, 2, 0], true),
            Self::Zxy => ([2, 0, 1], true),
            Self::Xzy => ([0, 2, 1], false),
            Self::Yxz => ([1, 0, 2], false),
            Self::Zyx => ([2, 1, 0], false),
        }
    }
}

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
            _ => match EulerOrder::from_name(name) {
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
    let own = euler_of(&unit_columns(owner), order);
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
            e = euler_of(&(euler_matrix(&e, order) * euler_matrix(&single, order)), order);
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
    let copied = euler_matrix(&e, order);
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
                TransformRotationMix::Replace => euler_matrix(&mapped, order),
                TransformRotationMix::Before => euler_matrix(&mapped, order) * parts.rot,
                TransformRotationMix::After => parts.rot * euler_matrix(&mapped, order),
                TransformRotationMix::Add => {
                    let own = euler_of(&unit_columns3(&parts.rot), order);
                    euler_matrix(&std::array::from_fn(|i| mapped[i] + own[i]), order)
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

/// The rotation of a triple `e` (`e[0]` about X ..) turning in `order`'s order: `R = R3 * R2 * R1`.
pub(crate) fn euler_matrix(e: &[f64; 3], order: EulerOrder) -> DMat3 {
    let about = |axis: usize| match axis {
        0 => DMat3::from_rotation_x(e[0]),
        1 => DMat3::from_rotation_y(e[1]),
        _ => DMat3::from_rotation_z(e[2]),
    };
    let ([a, b, c], _) = order.axes();
    about(c) * about(b) * about(a)
}

/// The two triples of a rotation matrix (unit columns) in `order`. With the axes `a, b, c` in turning order and
/// `s = +1` for a cyclic order, `-1` else: `R[c][a] = -s sin(tb)`, `R[a][a] = cos(tb) cos(tc)`,
/// `R[b][a] = s cos(tb) sin(tc)`, `R[c][b] = s cos(tb) sin(ta)`, `R[c][c] = cos(tb) cos(ta)` (`R[row][col]`); the
/// second triple is `(ta + pi, pi - tb, tc + pi)`. At gimbal lock `tc = 0` and `ta` comes from the `b` row.
fn euler_pair(m: &DMat3, order: EulerOrder) -> ([f64; 3], [f64; 3]) {
    let ([a, b, c], cyclic) = order.axes();
    let s = if cyclic { 1.0 } else { -1.0 };
    let r = |row: usize, col: usize| m.col(col)[row];
    let cb = r(a, a).hypot(r(b, a));
    let sb = -s * r(c, a);
    let mut one = [0.0; 3];
    let mut two = [0.0; 3];
    if cb > GIMBAL_COS {
        one[a] = (s * r(c, b)).atan2(r(c, c));
        one[b] = sb.atan2(cb);
        one[c] = (s * r(b, a)).atan2(r(a, a));
        two[a] = (-s * r(c, b)).atan2(-r(c, c));
        two[b] = sb.atan2(-cb);
        two[c] = (-s * r(b, a)).atan2(-r(a, a));
    } else {
        one[a] = (-s * r(b, c)).atan2(r(b, b));
        one[b] = sb.atan2(cb);
        two = one;
    }
    (one, two)
}

fn l1(e: &[f64; 3], to: &[f64; 3]) -> f64 {
    (0..3).map(|i| (e[i] - to[i]).abs()).sum()
}

/// A matrix's triple (unit columns): of the two, the one of the smaller angles (the first on a tie).
pub(crate) fn euler_of(m: &DMat3, order: EulerOrder) -> [f64; 3] {
    let (one, two) = euler_pair(m, order);
    if l1(&one, &[0.0; 3]) > l1(&two, &[0.0; 3]) {
        two
    } else {
        one
    }
}

/// A matrix's triple (unit columns) nearest `near`: both triples moved by whole turns towards it, the nearer kept.
fn euler_near(m: &DMat3, near: &[f64; 3], order: EulerOrder) -> [f64; 3] {
    let (mut one, mut two) = euler_pair(m, order);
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
        FromRotationMode::Auto => euler_of(&unit_columns(m), auto_order),
        FromRotationMode::Euler(order) => euler_of(&unit_columns(m), order),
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
