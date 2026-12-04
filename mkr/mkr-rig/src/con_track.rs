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
//! The 64-bit functions agree with Blender within 2e-5 (the near-degenerate cases are placed so that Blender's 32-bit
//! rounding does not decide the result). The `*_f32` functions do Blender's own 32-bit arithmetic and give its bits,
//! degenerate cases included (see the comment above [`limit_rotation_f32`]'s section).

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

// ---------------------------------------------------------------------------------------------------------------------
// The 32-bit path: Blender's own float32 arithmetic, bit for bit, found from its numbers alone
// (`tests/data/con_track/bits_*`: on objects every option of the four constraints near the origin and 400 m out, Limit
// Rotation also within a hair of gimbal lock; on bones the bench's six Limit Rotation settings in LOCAL space and its
// Locked Track TRACK_X LOCK_Y in WORLD space). Inputs and outputs are Blender's stored float32 numbers. The steps, each
// rounded to 32 bits as written:
// - a dot product `(a.x b.x + a.y b.y) + a.z b.z`; a unit vector `v · (1 / √(v·v))`, zero when `v·v <= 1e-35`; a cross
//   product in 32 bits, but Damped Track's first one formed in 64 bits and rounded once;
// - a 3x3 product sums each entry's three terms in order (zero terms included: they set the sign of a zero); a 3x3
//   inverse is the adjugate times `1 / det` (the adjugate alone for a zero determinant);
// - Euler angles from `atan2`/`hypot` in 32 bits, switching to the gimbal-lock form (third angle 0) when the cosine of
//   the middle angle is at or below about 3.75e-5 (not `16 ε`); the rotation of angles in 64 bits, rounded once;
// - Limit Rotation wraps an angle as `((frac(b) - 1/2) · 2π)` in 64 bits, `b = (a / 2π + 1/2)` rounded to 32 bits, and
//   returns the angle plus the wrapped offset of the nearer end;
// - Limit Rotation (when an axis is limited) and Damped Track build their result afresh (fourth row `0 0 0 1`); Locked
//   Track, Track To and Limit Rotation with no axis limited change the owner's 3x3 part in place (its fourth row kept:
//   a bone's matrix in another space can carry `0.99999994` there).

use glam::{Mat3, Mat4, Vec3};

fn dot32(a: Vec3, b: Vec3) -> f32 {
    (a.x * b.x + a.y * b.y) + a.z * b.z
}

/// The unit vector and the length; zero and 0 for a vector too short.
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

/// The cross product formed in 64 bits, rounded once.
fn cross_wide(a: Vec3, b: Vec3) -> Vec3 {
    cross_wide64(a, b).as_vec3()
}

fn cross_wide64(a: Vec3, b: Vec3) -> DVec3 {
    let (a, b) = (a.as_dvec3(), b.as_dvec3());
    DVec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

/// `m · v` of a 3x3 matrix, the terms summed in order.
fn mat3_vec32(m: &Mat3, v: Vec3) -> Vec3 {
    (m.x_axis * v.x + m.y_axis * v.y) + m.z_axis * v.z
}

/// `a · b`, each entry's terms summed in order.
fn mul3_32(a: &Mat3, b: &Mat3) -> Mat3 {
    Mat3::from_cols(mat3_vec32(a, b.x_axis), mat3_vec32(a, b.y_axis), mat3_vec32(a, b.z_axis))
}

/// A 4x4 matrix of a 3x3 part and the location of `like`, its fourth row `(0, 0, 0, 1)` (a matrix built afresh).
fn rebuilt32(m3: Mat3, like: &Mat4) -> Mat4 {
    Mat4::from_cols(m3.x_axis.extend(0.0), m3.y_axis.extend(0.0), m3.z_axis.extend(0.0), like.w_axis.truncate().extend(1.0))
}

/// `like` with its 3x3 part replaced (its fourth row kept: a matrix changed in place).
fn with_location32(m3: Mat3, like: &Mat4) -> Mat4 {
    Mat4::from_cols(
        m3.x_axis.extend(like.x_axis.w),
        m3.y_axis.extend(like.y_axis.w),
        m3.z_axis.extend(like.z_axis.w),
        like.w_axis,
    )
}

fn det3_32(m: &Mat3) -> f32 {
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    a.x * (b.y * c.z - b.z * c.y) - b.x * (a.y * c.z - a.z * c.y) + c.x * (a.y * b.z - a.z * b.y)
}

/// The inverse as the adjugate over the determinant (the adjugate alone when the determinant is zero).
fn inverse3_32(m: &Mat3) -> Mat3 {
    let (a, b, c) = (m.x_axis, m.y_axis, m.z_axis);
    // Columns of the adjugate (entry [col][row]).
    let mut adj = Mat3::from_cols(
        Vec3::new(b.y * c.z - b.z * c.y, -a.y * c.z + a.z * c.y, a.y * b.z - a.z * b.y),
        Vec3::new(-b.x * c.z + b.z * c.x, a.x * c.z - a.z * c.x, -a.x * b.z + a.z * b.x),
        Vec3::new(b.x * c.y - b.y * c.x, -a.x * c.y + a.y * c.x, a.x * b.y - a.y * b.x),
    );
    let det = det3_32(m);
    if det != 0.0 {
        let r = 1.0 / det;
        adj = Mat3::from_cols(adj.x_axis * r, adj.y_axis * r, adj.z_axis * r);
    }
    adj
}

/// The owner's 3x3 part made orthogonal as Limit Rotation does, in 32 bits: Y kept; X and Z less their parts along Y;
/// then, unless they are within 1e-4 of perpendicular (or parallel), X turned in their plane from Z to the angle
/// `θ + (π/2 - θ) / 2` (θ their angle), Z rebuilt perpendicular to it, both scaled to `√sin θ` times their lengths.
fn orthogonal_keeping_y32(m: &Mat3) -> Mat3 {
    let y = m.y_axis;
    let (mut x, mut z) = (m.x_axis, m.z_axis);
    let yy = dot32(y, y);
    if yy > 0.0 {
        x += y * (-dot32(x, y) / yy);
        z += y * (-dot32(z, y) / yy);
    }
    let (mut nx, lx) = unit32(x);
    let (nz, lz) = unit32(z);
    let cos = dot32(nx, nz);
    if cos.abs() > 1e-4 && cos.abs() < 1.0 - f32::EPSILON {
        let angle = cos.acos();
        let turned = angle + (std::f32::consts::FRAC_PI_2 - angle) / 2.0;
        nx += nz * -cos;
        nx *= turned.sin() / dot32(nx, nx).sqrt();
        nx += nz * turned.cos();
        let nz = unit32(cross32(cross32(nx, nz), nx)).0;
        let f = angle.sin().sqrt();
        x = nx * (f * lx);
        z = nz * (f * lz);
    }
    Mat3::from_cols(x, y, z)
}

/// Where Blender's 32-bit Euler reading switches to its gimbal-lock form (the third angle 0): the cosine of the middle
/// angle at or below this. Found from its numbers between 3.7475e-5 and 3.7507e-5 (`bits_limit_object_gimbal_*`),
/// not the `16 ε` of its documentation's form.
const GIMBAL_COS32: f32 = 3.749e-5;

/// Euler angles of a 3x3 matrix in 32 bits: its columns made unit, then as [`EulerOrder::angles`] with `atan2` and
/// `hypot` in 32 bits.
fn euler_angles32(m: &Mat3, order: EulerOrder) -> [f32; 3] {
    let m = Mat3::from_cols(unit32(m.x_axis).0, unit32(m.y_axis).0, unit32(m.z_axis).0);
    let axes = order.axes();
    let r = |row: usize, col: usize| m.col(axes[col])[axes[row]];
    let cb = r(0, 0).hypot(r(1, 0));
    let (first, second) = if cb > GIMBAL_COS32 {
        (
            [r(2, 1).atan2(r(2, 2)), (-r(2, 0)).atan2(cb), r(1, 0).atan2(r(0, 0))],
            [(-r(2, 1)).atan2(-r(2, 2)), (-r(2, 0)).atan2(-cb), (-r(1, 0)).atan2(-r(0, 0))],
        )
    } else {
        let t = [(-r(1, 2)).atan2(r(1, 1)), (-r(2, 0)).atan2(cb), 0.0];
        (t, t)
    };
    let size = |t: &[f32; 3]| (t[0].abs() + t[1].abs()) + t[2].abs();
    let pick = if size(&first) > size(&second) { second } else { first };
    let odd = matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx);
    let mut out = [0.0f32; 3];
    for (k, &axis) in axes.iter().enumerate() {
        out[axis] = if odd { -pick[k] } else { pick[k] };
    }
    out
}

/// The rotation of Euler angles, formed in 64 bits and rounded once. With the axes renamed so that the order's are
/// x, y, z (angles `a`, `b`, `h`; an odd order negates them), `Rz(h) Ry(b) Rx(a)` multiplied out, each product
/// bracketed as written.
fn euler_mat3_32(e: [f32; 3], order: EulerOrder) -> Mat3 {
    let [i, j, k] = order.axes();
    let odd = matches!(order, EulerOrder::Xzy | EulerOrder::Yxz | EulerOrder::Zyx);
    let angle = |axis: usize| if odd { -f64::from(e[axis]) } else { f64::from(e[axis]) };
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

/// An angle wrapped into `[-π, π)` as Blender does it: the angle in turns plus a half, rounded to 32 bits; its
/// fractional part less a half, times 2π in 64 bits, rounded.
fn wrap_angle32(a: f32) -> f32 {
    use std::f64::consts::TAU;
    let b = (f64::from(a) / TAU + 0.5) as f32;
    let frac = b - b.floor();
    ((f64::from(frac) - 0.5) * TAU) as f32
}

/// [`clamp_angle`] in 32 bits: the angle plus the wrapped offset to the nearer end (each end's offset from the angle
/// wrapped by [`wrap_angle32`]).
fn clamp_angle32(a: f32, min: f32, max: f32) -> f32 {
    if max - min >= std::f32::consts::TAU {
        return a;
    }
    if max <= min {
        return min;
    }
    let lo = wrap_angle32(min - a);
    let hi = wrap_angle32(max - a);
    if lo < hi {
        return a + 0.0f32.max(lo).min(hi);
    }
    if hi >= 0.0 || lo <= 0.0 {
        return a;
    }
    if -hi < lo { a + hi } else { a + lo }
}

/// [`limit_rotation`] in Blender's 32-bit arithmetic, bit for bit.
pub fn limit_rotation_f32(owner: &Mat4, s: &LimitRotation, owner_order: EulerOrder) -> Result<Mat4> {
    let ortho = orthogonal_keeping_y32(&Mat3::from_mat4(*owner));
    if !s.use_limit.contains(&true) {
        return Ok(with_location32(ortho, owner));
    }
    let lengths = Vec3::new(
        dot32(ortho.x_axis, ortho.x_axis).sqrt(),
        dot32(ortho.y_axis, ortho.y_axis).sqrt(),
        dot32(ortho.z_axis, ortho.z_axis).sqrt(),
    );
    if lengths.cmpeq(Vec3::ZERO).any() {
        bail!("Limit Rotation of a flat owner matrix is not implemented");
    }
    let order = s.euler_order.unwrap_or(owner_order);
    let mut angles = euler_angles32(&ortho, order);
    for i in 0..3 {
        if s.use_limit[i] {
            let (min, max) = (s.min[i] as f32, s.max[i] as f32);
            angles[i] = if s.use_legacy_behavior {
                if angles[i] > max {
                    max
                } else if angles[i] < min {
                    min
                } else {
                    angles[i]
                }
            } else {
                clamp_angle32(angles[i], min, max)
            };
        }
    }
    let rot = euler_mat3_32(angles, order);
    let scaled = mul3_32(&rot, &Mat3::from_diagonal(lengths));
    Ok(rebuilt32(scaled, owner))
}

fn track_vec32(track: TrackAxis) -> Vec3 {
    track.vector().as_vec3()
}

/// [`damped_track`] in Blender's 32-bit arithmetic, bit for bit.
pub fn damped_track_f32(owner: &Mat4, target: Vec3, track: TrackAxis) -> Mat4 {
    let m3 = Mat3::from_mat4(*owner);
    let (dir, len) = unit32(target - owner.w_axis.truncate());
    if len == 0.0 {
        return *owner;
    }
    let (mut axis, alen) = unit32(mat3_vec32(&m3, track_vec32(track)));
    if alen == 0.0 {
        axis = track_vec32(track);
    }
    let (mut pivot, sin) = unit32(cross_wide(axis, dir));
    let mut angle = dot32(axis, dir).clamp(-1.0, 1.0).acos();
    if sin < f32::EPSILON {
        if f64::from(angle.abs()) < std::f64::consts::PI - f64::from(0.01f32) {
            return *owner;
        }
        angle = std::f32::consts::PI;
        let next = [TrackAxis::X, TrackAxis::Y, TrackAxis::Z, TrackAxis::NegX, TrackAxis::NegY, TrackAxis::NegZ]
            [(track.index() + 1) % 6];
        let (p, plen) = unit32(cross32(axis, mat3_vec32(&m3, track_vec32(next))));
        if plen == 0.0 {
            return *owner;
        }
        pivot = p;
    } else if sin < 0.1 {
        // Near 0 and π the angle from its sine.
        let asin = f64::from(sin.asin());
        angle = if f64::from(angle) > std::f64::consts::FRAC_PI_2 {
            (std::f64::consts::PI - asin) as f32
        } else {
            asin as f32
        };
    }
    let turn = axis_angle_mat3_32(pivot, angle);
    rebuilt32(mul3_32(&turn, &m3), owner)
}

/// The rotation by `angle` about a unit axis in 32 bits.
fn axis_angle_mat3_32(u: Vec3, angle: f32) -> Mat3 {
    let (s, c) = (angle.sin(), angle.cos());
    let t = 1.0 - c;
    let (sx, sy, sz) = (u.x * s, u.y * s, u.z * s);
    let (xy, xz, yz) = ((u.x * u.y) * t, (u.x * u.z) * t, (u.y * u.z) * t);
    let (xx, yy, zz) = ((u.x * u.x) * t, (u.y * u.y) * t, (u.z * u.z) * t);
    Mat3::from_cols(
        Vec3::new(xx + c, xy + sz, xz - sy),
        Vec3::new(xy - sz, yy + c, yz + sx),
        Vec3::new(xz + sy, yz - sx, zz + c),
    )
}

/// [`locked_track`] in Blender's 32-bit arithmetic, bit for bit.
pub fn locked_track_f32(owner: &Mat4, target: Vec3, track: TrackAxis, lock: LockAxis) -> Mat4 {
    let (t, sign) = track.axis();
    let l = lock as usize;
    if t == l {
        return *owner;
    }
    let m3 = Mat3::from_mat4(*owner);
    let lock_col = m3.col(l);
    let to = target - owner.w_axis.truncate();
    let along = lock_col * (dot32(to, lock_col) / dot32(lock_col, lock_col));
    let mut cols = [Vec3::ZERO; 3];
    let across = unit32(to - along).0;
    cols[t] = if sign < 0.0 { -across } else { across };
    cols[l] = unit32(lock_col).0;
    let third = 3 - t - l;
    cols[third] = cross32(cols[(third + 1) % 3], cols[(third + 2) % 3]);
    let frame = Mat3::from_cols(cols[0], cols[1], cols[2]);
    let dirs = Mat3::from_cols(unit32(m3.x_axis).0, unit32(m3.y_axis).0, unit32(m3.z_axis).0);
    let turn = mul3_32(&frame, &inverse3_32(&dirs));
    if det3_32(&turn) == 0.0 {
        return *owner;
    }
    with_location32(mul3_32(&turn, &m3), owner)
}

/// [`track_to`] in Blender's 32-bit arithmetic, bit for bit.
pub fn track_to_f32(owner: &Mat4, target: &Mat4, track: TrackAxis, up: UpAxis, use_target_z: bool) -> Mat4 {
    let (t, sign) = track.axis();
    let u = up as usize;
    if t == u {
        return *owner;
    }
    let m3 = Mat3::from_mat4(*owner);
    let lengths = Vec3::new(dot32(m3.x_axis, m3.x_axis).sqrt(), dot32(m3.y_axis, m3.y_axis).sqrt(), dot32(m3.z_axis, m3.z_axis).sqrt());
    // The direction from the target to the owner, unit; its negation for a positive axis.
    let (mut n, len) = unit32(owner.w_axis.truncate() - target.w_axis.truncate());
    if len == 0.0 {
        n = Vec3::Z;
    }
    if sign > 0.0 {
        n = -n;
    }
    let up_vec = if use_target_z { target.z_axis.truncate() } else { Vec3::Z };
    let along = n * (dot32(up_vec, n) / dot32(n, n));
    let (mut p, plen) = unit32(up_vec - along);
    if plen == 0.0 {
        p = Vec3::Y;
    }
    let right = unit32(cross32(p, n)).0;
    let third = 3 - t - u;
    let mut cols = [Vec3::ZERO; 3];
    cols[t] = n;
    cols[u] = p;
    // The third axis completes a right-handed frame: `p × n` or its negation.
    cols[third] = if (t + 3 - u) % 3 == 1 { right } else { -right };
    let frame = Mat3::from_cols(cols[0], cols[1], cols[2]);
    with_location32(mul3_32(&frame, &Mat3::from_diagonal(lengths)), owner)
}

