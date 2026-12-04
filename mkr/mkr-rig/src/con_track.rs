//! The constraints that limit and aim: Limit Rotation, Damped Track, Locked Track, Track To.
//!
//! Each is a pure function of the owner's matrix already in the constraint's owner space, what the constraint reads of
//! its target (a position, or a matrix for Track To's target Z) already in its target space, and the settings; it
//! returns the owner's new matrix in owner space, at influence 1 (the caller converts spaces and blends by influence).
//! Settings are parsed from Blender's names (`TRACK_NEGATIVE_X`, `LOCK_Y`, `UP_Z`, `YXZ`, `AUTO`); any other name is
//! an `Err` naming it.
//!
//! What Blender does, as its numbers show (Blender 4.2.3; `tests/data/con_track/`):
//! - Limit Rotation first takes the shear out of the owner's 3x3 part: Y kept; X and Z made perpendicular to Y, then
//!   turned in that plane by equal and opposite angles to a right angle, their lengths keeping their ratio and the
//!   area they span (the determinant is kept). With no axis limited that is all it does (a mirrored owner stays
//!   mirrored). Otherwise it reads that matrix's Euler angles in the chosen order (AUTO: the owner's own rotation
//!   order, XYZ for a quaternion or axis-angle owner), of the two angle triples the one with the smaller sum of
//!   magnitudes (a mirrored matrix's angles read by the same formulas from its entries), clamps each limited angle
//!   into `[min, max]` the short way round the circle (unchanged inside the range modulo a turn, else moved to the
//!   nearer end; a range of a full turn or more is no limit; `max <= min` gives `min`), or plainly with
//!   `use_legacy_behavior`, and rebuilds a proper rotation with the lengths (a mirror is lost).
//! - The tracking constraints keep the owner's location and the lengths of its columns (Damped Track keeps the whole
//!   3x3 part, turned); Locked Track and Track To lose shear and a negative scale.
//! - Damped Track turns the owner by the smallest rotation taking its track axis onto the direction of the target.
//!   Not continuous straight behind: when the track axis points away from the target (the sine of the angle between
//!   them under 1.2e-7 and the angle over pi - 0.01) it turns half a turn about the axis perpendicular to the track
//!   axis and to the next axis in X, Y, Z, -X, -Y, -Z order (both as the owner's matrix maps them); just off that line
//!   it turns about the axis perpendicular to the track axis and the target, so the result jumps. A target on the
//!   owner's location leaves the owner as it is.
//! - Locked Track keeps the locked axis's direction and turns the track axis toward the target's projection on the
//!   plane across the locked axis; the track axis the same as the locked one leaves the owner as it is. A target on
//!   the locked axis's line (or on the owner's location) makes the frame flat: Blender then leaves the owner as it is
//!   when its 32-bit arithmetic is exact, and otherwise collapses the owner onto its locked axis (the other columns
//!   zero, within rounding), so which happens is rounding; ours does the same with 64-bit rounding. Close to that line
//!   the result swings round with the projection.
//! - Track To points the track axis at the target (+axis toward it; a target on the owner's location points it down
//!   world -Z for a positive axis, +Z for a negative one) and the up axis along the up vector (world Z, or the target's
//!   Z axis with `use_target_z`) projected across the track axis, or world Y when that projection is zero (a target
//!   straight above or below). The up axis the same as the track axis leaves the owner as it is (Blender marks the
//!   constraint invalid).
//!
//! Ours is in 64-bit floats; the cases agree with Blender within 2e-5 (the near-degenerate cases are placed so that
//! Blender's 32-bit rounding does not decide the result).

use anyhow::{bail, Result};

use crate::math::{DMat3, DMat4, DVec3, EulerOrder};

/// Limit Rotation's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimitRotation {
    /// `use_limit_x`, `use_limit_y`, `use_limit_z`.
    pub use_limit: [bool; 3],
    /// `min_x`, `min_y`, `min_z` (radians).
    pub min: [f64; 3],
    /// `max_x`, `max_y`, `max_z` (radians).
    pub max: [f64; 3],
    /// `euler_order`; `None` is AUTO (the owner's own order).
    pub euler_order: Option<EulerOrder>,
    /// `use_legacy_behavior`: clamp the angles plainly, not the short way round the circle.
    pub use_legacy_behavior: bool,
}

/// An angle clamped into `[min, max]` the short way round the circle: unchanged inside the range (taken modulo a turn),
/// otherwise moved to the nearer end, by the smaller step (so the result may differ from `min` or `max` by turns).
fn clamp_angle(a: f64, min: f64, max: f64) -> f64 {
    use std::f64::consts::TAU;
    let width = max - min;
    if width >= TAU {
        return a;
    }
    if width <= 0.0 {
        return min;
    }
    // How far past `min` the angle lies, going up, within a turn.
    let past = (a - min).rem_euclid(TAU);
    if past <= width {
        return a;
    }
    let beyond_max = past - width;
    let before_min = TAU - past;
    if beyond_max < before_min {
        a - beyond_max
    } else {
        a + before_min
    }
}

/// The owner's 3x3 part made orthogonal as Limit Rotation does: Y kept; X and Z made perpendicular to Y (each less
/// its part along Y), then turned in that plane by equal and opposite angles to a right angle (their bisector kept),
/// their lengths keeping their ratio and the area they span (so the determinant is kept). Returns the unit
/// directions (a mirrored matrix stays mirrored) and the lengths; `None` for a flat matrix.
fn orthogonal_keeping_y(m: &DMat3) -> Option<(DMat3, DVec3)> {
    let y = m.y_axis;
    let ly = y.length();
    let yn = normalized(y)?;
    let x = m.x_axis - yn * m.x_axis.dot(yn);
    let z = m.z_axis - yn * m.z_axis.dot(yn);
    let (lx, lz) = (x.length(), z.length());
    let (xn, zn) = (normalized(x)?, normalized(z)?);
    let sin = xn.cross(zn).length();
    let bisector = normalized(xn + zn)?;
    let across = normalized(xn - zn)?;
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let dirs = DMat3::from_cols((bisector + across) * h, yn, (bisector - across) * h);
    let k = sin.sqrt();
    Some((dirs, DVec3::new(lx * k, ly, lz * k)))
}

/// The lengths of a matrix's first three columns.
fn column_lengths(m: &DMat4) -> DVec3 {
    DVec3::new(m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length())
}

/// A matrix from a 3x3 part and a location.
fn with_location(m3: DMat3, loc: DVec3) -> DMat4 {
    DMat4::from_cols(m3.x_axis.extend(0.0), m3.y_axis.extend(0.0), m3.z_axis.extend(0.0), loc.extend(1.0))
}

/// A 3x3 matrix with its columns scaled.
fn scale_cols(m: DMat3, s: DVec3) -> DMat3 {
    DMat3::from_cols(m.x_axis * s.x, m.y_axis * s.y, m.z_axis * s.z)
}

/// Limit Rotation: the owner's matrix with the limited Euler angles of its rotation clamped. `owner_order` is the
/// owner's own rotation order (for AUTO; [`EulerOrder::of_rotation_mode`]). A flat owner matrix (a zero column, or
/// X and Z parallel across Y) is an `Err`.
pub fn limit_rotation(owner: &DMat4, s: &LimitRotation, owner_order: EulerOrder) -> Result<DMat4> {
    let loc = owner.w_axis.truncate();
    let Some((dirs, lengths)) = orthogonal_keeping_y(&DMat3::from_mat4(*owner)) else {
        bail!("Limit Rotation of a flat owner matrix is not implemented");
    };
    if !s.use_limit.contains(&true) {
        // No axis limited: only the shear goes, a mirror stays.
        return Ok(with_location(scale_cols(dirs, lengths), loc));
    }
    // A mirrored matrix's angles are read as they come (the same formulas on its entries) and the rebuilt rotation is
    // proper: the mirror is lost.
    let order = s.euler_order.unwrap_or(owner_order);
    let mut angles = order.angles(&dirs);
    for i in 0..3 {
        if s.use_limit[i] {
            angles[i] = if s.use_legacy_behavior {
                // A plain clamp; with min > max, max wins above it, min below.
                if angles[i] > s.max[i] {
                    s.max[i]
                } else if angles[i] < s.min[i] {
                    s.min[i]
                } else {
                    angles[i]
                }
            } else {
                clamp_angle(angles[i], s.min[i], s.max[i])
            };
        }
    }
    Ok(with_location(scale_cols(order.mat3(angles), lengths), loc))
}

/// A tracking constraint's `track_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackAxis {
    X,
    Y,
    Z,
    NegX,
    NegY,
    NegZ,
}

impl TrackAxis {
    /// From Blender's name (`TRACK_X`, ..., `TRACK_NEGATIVE_Z`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "TRACK_X" => Self::X,
            "TRACK_Y" => Self::Y,
            "TRACK_Z" => Self::Z,
            "TRACK_NEGATIVE_X" => Self::NegX,
            "TRACK_NEGATIVE_Y" => Self::NegY,
            "TRACK_NEGATIVE_Z" => Self::NegZ,
            _ => bail!("track axis {name:?} is not implemented"),
        })
    }

    /// 0 to 5 in the order X, Y, Z, -X, -Y, -Z.
    fn index(self) -> usize {
        self as usize
    }

    /// The axis (0 = X) and its sign.
    fn axis(self) -> (usize, f64) {
        let i = self.index();
        (i % 3, if i < 3 { 1.0 } else { -1.0 })
    }

    fn vector(self) -> DVec3 {
        let (a, sign) = self.axis();
        DVec3::AXES[a] * sign
    }
}

/// Locked Track's `lock_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockAxis {
    X,
    Y,
    Z,
}

impl LockAxis {
    /// From Blender's name (`LOCK_X`, `LOCK_Y`, `LOCK_Z`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "LOCK_X" => Self::X,
            "LOCK_Y" => Self::Y,
            "LOCK_Z" => Self::Z,
            _ => bail!("lock axis {name:?} is not implemented"),
        })
    }
}

/// Track To's `up_axis`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpAxis {
    X,
    Y,
    Z,
}

impl UpAxis {
    /// From Blender's name (`UP_X`, `UP_Y`, `UP_Z`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "UP_X" => Self::X,
            "UP_Y" => Self::Y,
            "UP_Z" => Self::Z,
            _ => bail!("up axis {name:?} is not implemented"),
        })
    }
}

/// Below this, Blender takes a length as zero when it normalizes.
const TINY: f64 = 1e-35;

fn normalized(v: DVec3) -> Option<DVec3> {
    let l = v.length();
    (l > TINY).then(|| v / l)
}

/// The matrix a bone target gives, in its armature's space: the bone's pose matrix moved along the bone by `head_tail`
/// (0 at the head, 1 at the tail). `pose` is the bone's pose matrix (armature space), `length` its rest length.
/// `use_bbone_shape` (following a B-Bone's curve) is not implemented.
pub fn bone_target_matrix(pose: &DMat4, length: f64, head_tail: f64, use_bbone_shape: bool) -> Result<DMat4> {
    if use_bbone_shape {
        bail!("a bone target's use_bbone_shape is not implemented");
    }
    let mut m = *pose;
    // The tail is the head plus the pose matrix's Y column (with its scale) times the rest length.
    m.w_axis += pose.y_axis * (length * head_tail);
    Ok(m)
}

/// Damped Track: the owner turned by the smallest rotation taking its track axis onto the direction of `target` (a
/// position in owner space), its location kept.
pub fn damped_track(owner: &DMat4, target: DVec3, track: TrackAxis) -> DMat4 {
    let loc = owner.w_axis.truncate();
    let m3 = DMat3::from_mat4(*owner);
    let Some(dir) = normalized(target - loc) else {
        return *owner;
    };
    let axis = normalized(m3 * track.vector()).unwrap_or(track.vector());
    let cross = axis.cross(dir);
    let sin = cross.length();
    let angle = sin.atan2(axis.dot(dir));
    let (pivot, angle) = if sin < f32::EPSILON as f64 {
        if angle < std::f64::consts::PI - 0.01 {
            return *owner;
        }
        // Straight behind: half a turn about the axis across the track axis and the next one.
        let next = [TrackAxis::X, TrackAxis::Y, TrackAxis::Z, TrackAxis::NegX, TrackAxis::NegY, TrackAxis::NegZ]
            [(track.index() + 1) % 6];
        match normalized(axis.cross(m3 * next.vector())) {
            Some(p) => (p, std::f64::consts::PI),
            None => return *owner,
        }
    } else {
        (cross / sin, angle)
    };
    with_location(DMat3::from_axis_angle(pivot, angle) * m3, loc)
}

/// The rotation frame with columns `cols[known]` given for two axes and the third their cross product in cyclic order
/// (a right-handed frame when the two are orthonormal), normalized.
fn complete_frame(mut cols: [DVec3; 3], third: usize) -> [DVec3; 3] {
    cols[third] = cols[(third + 1) % 3].cross(cols[(third + 2) % 3]).normalize_or_zero();
    cols
}

/// Locked Track: the owner turned about its locked axis so that its track axis points as nearly as it can at `target`
/// (a position in owner space); its location and the lengths of its columns kept, shear dropped.
pub fn locked_track(owner: &DMat4, target: DVec3, track: TrackAxis, lock: LockAxis) -> DMat4 {
    let (t, sign) = track.axis();
    let l = lock as usize;
    if t == l {
        return *owner;
    }
    let m3 = DMat3::from_mat4(*owner);
    let lock_col = m3.col(l);
    let to = target - owner.w_axis.truncate();
    let ll = lock_col.length_squared();
    let across = if ll > 0.0 { to - lock_col * (to.dot(lock_col) / ll) } else { to };
    let mut cols = [DVec3::ZERO; 3];
    cols[t] = normalized(across).unwrap_or(DVec3::ZERO) * sign;
    cols[l] = normalized(lock_col).unwrap_or(DVec3::ZERO);
    let frame = complete_frame(cols, 3 - t - l);
    let frame = DMat3::from_cols(frame[0], frame[1], frame[2]);
    // The turn is the frame times the inverse of the owner's column directions (so the owner's 3x3 part becomes the
    // frame with the owner's column lengths). A target on the locked axis's line makes the frame flat; Blender then
    // leaves the owner as it is only when the turn's determinant comes out exactly zero (in exact cases), and otherwise
    // applies the flat turn, collapsing the owner onto its locked axis. We do the same in 64-bit floats, so on that
    // line which of the two happens is rounding, as it is in Blender.
    let dirs = DMat3::from_cols(
        normalized(m3.x_axis).unwrap_or(DVec3::ZERO),
        normalized(m3.y_axis).unwrap_or(DVec3::ZERO),
        normalized(m3.z_axis).unwrap_or(DVec3::ZERO),
    );
    let det = dirs.determinant();
    // A flat owner: the adjugate stands in for the inverse.
    let inv = if det != 0.0 { dirs.inverse() } else { adjugate(&dirs) };
    let turn = frame * inv;
    if turn.determinant() == 0.0 {
        return *owner;
    }
    with_location(turn * m3, owner.w_axis.truncate())
}

/// The adjugate of a 3x3 matrix (the inverse times the determinant).
fn adjugate(m: &DMat3) -> DMat3 {
    let [a, b, c] = [m.x_axis, m.y_axis, m.z_axis];
    DMat3::from_cols(b.cross(c), c.cross(a), a.cross(b)).transpose()
}

/// Track To: the owner's track axis pointed at the target and its up axis along the up vector (world Z, or the
/// target's Z axis with `use_target_z`); `target` is the target's matrix in owner space. Location and the lengths of
/// the columns kept, shear dropped.
pub fn track_to(owner: &DMat4, target: &DMat4, track: TrackAxis, up: UpAxis, use_target_z: bool) -> DMat4 {
    let loc = owner.w_axis.truncate();
    let lengths = column_lengths(owner);
    let (t, sign) = track.axis();
    let u = up as usize;
    if t == u {
        // Blender flags the constraint as invalid and skips it.
        return *owner;
    }
    // The track axis's column: toward the target for +axis (the -axis toward it for a negative one).
    let dir = normalized(target.w_axis.truncate() - loc).unwrap_or(DVec3::NEG_Z) * sign;
    let up_vec = if use_target_z { target.z_axis.truncate() } else { DVec3::Z };
    let across = up_vec - dir * up_vec.dot(dir);
    let mut cols = [DVec3::ZERO; 3];
    cols[t] = dir;
    cols[u] = normalized(across).unwrap_or(DVec3::Y);
    let frame = complete_frame(cols, 3 - t - u);
    with_location(scale_cols(DMat3::from_cols(frame[0], frame[1], frame[2]), lengths), loc)
}
