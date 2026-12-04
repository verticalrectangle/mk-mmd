//! Child Of, Limit Location, Limit Scale, Copy Scale and Limit Distance.
//!
//! Each takes the owner's matrix and the target's matrix ALREADY in the constraint's owner and target spaces and
//! returns the owner's new matrix at influence 1 (converting spaces and blending by influence is the caller's,
//! `conspace`). A bone target's `head_tail` (Limit Distance's; Child Of and Copy Scale have none) moves the target's
//! matrix before it is converted: `con_copy::bone_target_at`. Settings are the constraint's RNA properties; enums are
//! read with `from_name`, and a name this module does not know is an `Err` naming it.
//!
//! Behaviour the numbers showed (Blender 4.2.3):
//! - **Child Of's result is the owner's WORLD matrix, whatever its `owner_space`**: Blender converts the owner into
//!   its owner space for the input but does not convert the result back. The influence then blends the owner's world
//!   matrix before it with that result (`conspace::blend`), as for any constraint.
//! - Child Of with every channel on is `target * inverse_matrix * owner`. With any channel off, the target and the
//!   inverse are each split into location, Euler angles and scale (column lengths, never negative; the angles read
//!   from the columns made unit, a reflection included) and rebuilt without the channels that are off (location and
//!   angle 0, scale 1): the target in the TARGET's rotation order, the inverse in the OWNER's (a quaternion or
//!   axis-angle owner or target counts as `XYZ`; for a bone target, its pose bone's rotation mode). Then
//!   `target' * inverse' * owner`, and each location axis that is off is the owner's own, put back. A sheared target
//!   loses its shear in the split.
//! - Child Of's `set_inverse_pending` (a new constraint's, until its first evaluation) sets `inverse_matrix` to the
//!   inverse of the target at whatever evaluation comes first and writes it back: an `Err` here.
//! - Limit Location clamps each translation axis: `min` first, then `max` (so `max` wins when `min > max`). Limit
//!   Scale does the same to each column's length and rescales the column (a negative limit flips it; a column of no
//!   length stays zero). `use_transform_limit` changes nothing at evaluation: the case script flips it on every limit
//!   constraint it records and every owner comes out bit for bit the same.
//! - Copy Scale reads the target's scale as its column lengths (never negative), raises each to `power`, and sets the
//!   owner's column lengths to it on the axes used (`use_offset`: multiplied by the owner's; with `use_add`: the
//!   owner's plus it minus 1; `use_add` alone changes nothing). `use_make_uniform` uses one value on all three axes
//!   whatever the axes used: the cube root of `|det|` of the target's 3x3 when all three axes are used, else of the
//!   product of the used axes' column lengths (1 for none). The owner keeps its directions, a reflection included.
//! - Limit Distance moves the owner's location along the line from the target's to its `distance` when it is
//!   farther (`INSIDE`), nearer (`OUTSIDE`) or either (`ONSURFACE`); an owner exactly at the target stays.
//!   `distance = 0` makes Blender store the current distance at the first evaluation and write it back: an `Err`.
//!
//! Precision: over the 1164 cases in `tests/data/con_more` the largest difference from Blender's matrices is 2.5e-6
//! (Child Of 306 cases, 2.5e-6; Copy Scale 262, 2.0e-6; Limit Distance 220, 1.7e-6; Limit Scale 180, 9.5e-7; Limit
//! Location 196, 7.2e-7). Where Blender picks between the two Euler triples of a rotation (Child Of with a channel
//! off), a rotation exactly at the threshold may go the other way in 64 bits.

use anyhow::{bail, Result};

use crate::con_copy::{euler_matrix, euler_of, EulerOrder};
use crate::math::{DMat3, DMat4, DVec3};

// ---------------------------------------------------------------------------------------------------------------
// Settings

/// A Child Of constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChildOf {
    /// `use_location_x`, `use_location_y`, `use_location_z`.
    pub use_location: [bool; 3],
    /// `use_rotation_x`, `use_rotation_y`, `use_rotation_z`.
    pub use_rotation: [bool; 3],
    /// `use_scale_x`, `use_scale_y`, `use_scale_z`.
    pub use_scale: [bool; 3],
    pub inverse_matrix: DMat4,
    pub set_inverse_pending: bool,
}

/// A Limit Location or Limit Scale constraint (`use_transform_limit` changes nothing at evaluation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// `use_min_x`, `use_min_y`, `use_min_z`.
    pub use_min: [bool; 3],
    /// `use_max_x`, `use_max_y`, `use_max_z`.
    pub use_max: [bool; 3],
    /// `min_x`, `min_y`, `min_z`.
    pub min: [f64; 3],
    /// `max_x`, `max_y`, `max_z`.
    pub max: [f64; 3],
}

/// A Copy Scale constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyScale {
    /// `use_x`, `use_y`, `use_z`.
    pub use_axis: [bool; 3],
    pub power: f64,
    pub use_make_uniform: bool,
    pub use_offset: bool,
    pub use_add: bool,
}

/// Limit Distance's `limit_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitMode {
    Inside,
    Outside,
    OnSurface,
}

impl LimitMode {
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "LIMITDIST_INSIDE" => Self::Inside,
            "LIMITDIST_OUTSIDE" => Self::Outside,
            "LIMITDIST_ONSURFACE" => Self::OnSurface,
            _ => bail!("Limit Distance limit_mode '{name}' is not implemented"),
        })
    }
}

/// A Limit Distance constraint (`head_tail` is `con_copy::bone_target_at`'s; `use_transform_limit` changes nothing at
/// evaluation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitDistance {
    pub distance: f64,
    pub limit_mode: LimitMode,
}

// ---------------------------------------------------------------------------------------------------------------
// The constraints

/// Child Of. The result is the owner's WORLD matrix whatever the constraint's `owner_space` (see the module).
/// `target_order` is the target's rotation order, `owner_order` the owner's ([`EulerOrder::of_rotation_mode`]).
pub fn child_of(
    owner: &DMat4,
    target: &DMat4,
    c: &ChildOf,
    target_order: EulerOrder,
    owner_order: EulerOrder,
) -> Result<DMat4> {
    if c.set_inverse_pending {
        bail!("Child Of set_inverse_pending (an inverse Blender sets at its first evaluation) is not implemented");
    }
    let all = |f: [bool; 3]| f.iter().all(|&b| b);
    if all(c.use_location) && all(c.use_rotation) && all(c.use_scale) {
        return Ok(*target * c.inverse_matrix * *owner);
    }
    let parent = keep_channels(target, c, target_order);
    let inverse = keep_channels(&c.inverse_matrix, c, owner_order);
    let mut out = parent * inverse * *owner;
    for axis in 0..3 {
        if !c.use_location[axis] {
            out.w_axis[axis] = owner.w_axis[axis];
        }
    }
    Ok(out)
}

/// Limit Location.
pub fn limit_location(owner: &DMat4, c: &Limits) -> DMat4 {
    let mut m = *owner;
    for axis in 0..3 {
        m.w_axis[axis] = limit(owner.w_axis[axis], c, axis);
    }
    m
}

/// Limit Scale.
pub fn limit_scale(owner: &DMat4, c: &Limits) -> DMat4 {
    let mut m = *owner;
    for axis in 0..3 {
        let (dir, len) = unit(owner.col(axis).truncate());
        let len = limit(len, c, axis);
        *m.col_mut(axis) = (dir * len).extend(owner.col(axis).w);
    }
    m
}

/// Copy Scale.
pub fn copy_scale(owner: &DMat4, target: &DMat4, c: &CopyScale) -> DMat4 {
    let lengths = |m: &DMat4| [0, 1, 2].map(|i| m.col(i).truncate().length());
    let (mut scale, mut used) = (lengths(target), c.use_axis);
    if c.use_make_uniform {
        let volume = if used.iter().all(|&u| u) {
            DMat3::from_mat4(*target).determinant().abs()
        } else {
            (0..3).filter(|&i| used[i]).map(|i| scale[i]).product()
        };
        scale = [volume.cbrt(); 3];
        used = [true; 3];
    }
    let mut m = *owner;
    for axis in 0..3 {
        if !used[axis] {
            continue;
        }
        let (dir, own) = unit(owner.col(axis).truncate());
        let s = scale[axis].powf(c.power);
        let len = match (c.use_offset, c.use_add) {
            (false, _) => s,
            (true, false) => own * s,
            (true, true) => own + s - 1.0,
        };
        *m.col_mut(axis) = (dir * len).extend(owner.col(axis).w);
    }
    m
}

/// Limit Distance. `distance = 0` (Blender stores the distance of its first evaluation) is an `Err`.
pub fn limit_distance(owner: &DMat4, target: &DMat4, c: &LimitDistance) -> Result<DMat4> {
    if c.distance == 0.0 {
        bail!("Limit Distance distance 0 (Blender sets it at its first evaluation) is not implemented");
    }
    let (from, at) = (target.w_axis.truncate(), owner.w_axis.truncate());
    let (dir, d) = unit(at - from);
    let moves = match c.limit_mode {
        LimitMode::Inside => d > c.distance,
        LimitMode::Outside => d < c.distance,
        LimitMode::OnSurface => true,
    };
    let mut m = *owner;
    if moves && d > 0.0 {
        m.w_axis = (from + dir * c.distance).extend(1.0);
    }
    Ok(m)
}

// ---------------------------------------------------------------------------------------------------------------
// Matrices

/// One limit's axis: raised to `min`, then lowered to `max`, where used.
fn limit(v: f64, c: &Limits, axis: usize) -> f64 {
    let mut v = v;
    if c.use_min[axis] && v < c.min[axis] {
        v = c.min[axis];
    }
    if c.use_max[axis] && v > c.max[axis] {
        v = c.max[axis];
    }
    v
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

/// `m` split into location, Euler angles in `order` and column lengths, rebuilt without Child Of's channels that are
/// off.
fn keep_channels(m: &DMat4, c: &ChildOf, order: EulerOrder) -> DMat4 {
    let cols = [0, 1, 2].map(|i| unit(m.col(i).truncate()));
    let rot = DMat3::from_cols(cols[0].0, cols[1].0, cols[2].0);
    let mut e = euler_of(&rot, order);
    let mut loc = m.w_axis.truncate();
    let mut scale = DVec3::new(cols[0].1, cols[1].1, cols[2].1);
    for axis in 0..3 {
        if !c.use_location[axis] {
            loc[axis] = 0.0;
        }
        if !c.use_rotation[axis] {
            e[axis] = 0.0;
        }
        if !c.use_scale[axis] {
            scale[axis] = 1.0;
        }
    }
    let mut out = DMat4::from_mat3(euler_matrix(&e, order) * DMat3::from_diagonal(scale));
    out.w_axis = loc.extend(1.0);
    out
}
