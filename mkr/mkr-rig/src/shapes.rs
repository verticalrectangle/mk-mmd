//! Shape key values: their curves and their drivers.
//!
//! What a float property holds on a frame when it is animated or driven, as Blender 4.2's animation system writes it:
//!
//! - an animated shape key block's `value` is its curve's value (evaluated elsewhere) clamped to
//!   `[slider_min, slider_max]` ([`shape_key_value`]; Blender's RNA setter clamps every write, the curve's and the
//!   driver's alike: [`clamp_to_range`] for any property with a hard range, a node socket's `min_value`/`max_value`);
//! - a driven property's value is its driver's ([`evaluate_driver`]): `SCRIPTED`, `AVERAGE`, `SUM`, `MIN`, `MAX` of
//!   variables `SINGLE_PROP` (the value the caller resolved from the path), `TRANSFORMS`, `ROTATION_DIFF`, `LOC_DIFF`
//!   computed here from the targets' matrices ([`Target`]), then the driver curve's Generator if it has one
//!   ([`generator`]; a driver curve with keyframes is evaluated by the curve module at the driver's value).
//!
//! A scripted expression is evaluated by a small parser: numbers, the variables' names, `pi`, `+ - * /`, parentheses,
//! unary signs, `min`, `max`, `abs`, `clamp` (1 or 3 arguments); anything else (attribute access, other names or
//! functions, `**`, comparisons) is an `Err` naming the expression, as is a division by zero (Blender flags the
//! driver invalid).
//!
//! What the cases show of Blender's channels: `SCALE_AVG` is the signed cube root of the matrix's determinant (not
//! the mean of the axes' lengths); a swing-twist mode gives the twist angle on its axis's channel, `2 asin` of the
//! swing quaternion's other components and `2 acos` of its `w` on `ROT_W`; `LOCAL_SPACE` of an object without a
//! parent takes off the rotation of its own channels; `ROTATION_DIFF` takes a bone's armature-space matrix.
//!
//! Where ours differs from Blender: Blender evaluates variables and the driver in 32-bit floats (the expression in
//! 64-bit); we round each variable's and the driver's value to `f32` where Blender stores one, and compute the
//! matrices' decompositions in 64-bit (within 2e-5 of Blender's on the cases).

use crate::math::{DMat3, DMat4, DQuat, DVec3};
use anyhow::{bail, Result};

/// A shape key block's value from its curve's value: clamped to its slider range as Blender's setter does.
pub fn shape_key_value(curve_value: f64, slider_min: f64, slider_max: f64) -> f64 {
    clamp_to_range(curve_value, slider_min, slider_max)
}

/// A value written to a property whose hard range is `[min, max]`, as Blender stores it (a 32-bit float).
pub fn clamp_to_range(value: f64, min: f64, max: f64) -> f64 {
    value.max(min).min(max) as f32 as f64
}

/// A driver curve's Generator modifier (expanded polynomial: `coefficients[i] * x^i`), on the driver's value; when
/// `additive` it adds to `x` (a driver curve without keyframes passes the driver's value on).
pub fn generator(x: f64, coefficients: &[f64], additive: bool) -> f64 {
    let mut value = 0.0;
    let mut power = 1.0;
    for c in coefficients {
        value += c * power;
        power *= x;
    }
    if additive {
        x + value
    } else {
        value
    }
}

/// A driver's type.
#[derive(Clone, Debug, PartialEq)]
pub enum DriverType {
    /// `SCRIPTED` with its expression.
    Scripted(String),
    Average,
    Sum,
    Min,
    Max,
}

impl DriverType {
    /// From Blender's `driver.type` and `driver.expression`.
    pub fn from_blender(kind: &str, expression: &str) -> Result<Self> {
        Ok(match kind {
            "SCRIPTED" => Self::Scripted(expression.to_string()),
            "AVERAGE" => Self::Average,
            "SUM" => Self::Sum,
            "MIN" => Self::Min,
            "MAX" => Self::Max,
            _ => bail!("driver type {kind} not implemented"),
        })
    }
}

/// A Blender rotation mode (an object's or a pose bone's `rotation_mode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RotationMode {
    /// An Euler order: indices of Blender's `XYZ`, `XZY`, `YXZ`, `YZX`, `ZXY`, `ZYX` (0..6).
    Euler(u8),
    Quaternion,
    AxisAngle,
}

const EULER_NAMES: [&str; 6] = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"];

impl RotationMode {
    pub fn from_blender(mode: &str) -> Result<Self> {
        Ok(match mode {
            "QUATERNION" => Self::Quaternion,
            "AXIS_ANGLE" => Self::AxisAngle,
            _ => match EULER_NAMES.iter().position(|n| *n == mode) {
                Some(i) => Self::Euler(i as u8),
                None => bail!("rotation mode {mode} not implemented"),
            },
        })
    }
}

/// A `TRANSFORMS` variable's rotation mode (`DriverTarget.rotation_mode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChannelRotation {
    /// `AUTO`: the target's own Euler order (XYZ if it is not Euler), kept compatible with its Euler angles.
    Auto,
    /// An Euler order (0..6 as [`RotationMode::Euler`]).
    Euler(u8),
    Quaternion,
    /// `SWING_TWIST_X/Y/Z`: axis 0..3.
    SwingTwist(u8),
}

impl ChannelRotation {
    pub fn from_blender(mode: &str) -> Result<Self> {
        Ok(match mode {
            "AUTO" => Self::Auto,
            "QUATERNION" => Self::Quaternion,
            "SWING_TWIST_X" => Self::SwingTwist(0),
            "SWING_TWIST_Y" => Self::SwingTwist(1),
            "SWING_TWIST_Z" => Self::SwingTwist(2),
            _ => match EULER_NAMES.iter().position(|n| *n == mode) {
                Some(i) => Self::Euler(i as u8),
                None => bail!("driver rotation mode {mode} not implemented"),
            },
        })
    }
}

/// A target's space (`DriverTarget.transform_space`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    /// `WORLD_SPACE`.
    World,
    /// `TRANSFORM_SPACE`: the target's own channels.
    Transform,
    /// `LOCAL_SPACE`: as a constraint sees the target in local space.
    Local,
}

impl Space {
    pub fn from_blender(space: &str) -> Result<Self> {
        Ok(match space {
            "WORLD_SPACE" => Self::World,
            "TRANSFORM_SPACE" => Self::Transform,
            "LOCAL_SPACE" => Self::Local,
            _ => bail!("driver target space {space} not implemented"),
        })
    }
}

/// A `TRANSFORMS` variable's channel (`DriverTarget.transform_type`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Channel {
    /// `LOC_X/Y/Z`.
    Location(u8),
    /// `ROT_W` (0), `ROT_X/Y/Z` (1..4).
    Rotation(u8),
    /// `SCALE_X/Y/Z`.
    Scale(u8),
    /// `SCALE_AVG`: the signed cube root of the determinant, as Blender's.
    ScaleAverage,
}

impl Channel {
    pub fn from_blender(kind: &str) -> Result<Self> {
        Ok(match kind {
            "LOC_X" => Self::Location(0),
            "LOC_Y" => Self::Location(1),
            "LOC_Z" => Self::Location(2),
            "ROT_W" => Self::Rotation(0),
            "ROT_X" => Self::Rotation(1),
            "ROT_Y" => Self::Rotation(2),
            "ROT_Z" => Self::Rotation(3),
            "SCALE_X" => Self::Scale(0),
            "SCALE_Y" => Self::Scale(1),
            "SCALE_Z" => Self::Scale(2),
            "SCALE_AVG" => Self::ScaleAverage,
            _ => bail!("driver transform type {kind} not implemented"),
        })
    }
}

/// An object target's state on the frame.
#[derive(Clone, Debug)]
pub struct ObjectTarget {
    /// `matrix_world`.
    pub world: DMat4,
    /// The parent's `matrix_world @ matrix_parent_inverse`, if it has a parent.
    pub parent: Option<DMat4>,
    /// `matrix_basis` (its channels with their deltas).
    pub basis: DMat4,
    /// `location` (without its delta).
    pub location: DVec3,
    pub rotation_mode: RotationMode,
    /// `rotation_euler` (read when `rotation_mode` is Euler).
    pub euler: DVec3,
}

/// A bone target's state on the frame. Bones that do not inherit their parent's rotation and scale fully or that do
/// not use local location are not implemented (`Err`).
#[derive(Clone, Debug)]
pub struct BoneTarget {
    /// The armature object's `matrix_world`.
    pub armature_world: DMat4,
    /// `pose_bone.matrix` (armature space).
    pub pose: DMat4,
    /// `bone.matrix_local`.
    pub rest: DMat4,
    /// The parent's `pose_bone.matrix` and `bone.matrix_local`, if it has a parent.
    pub parent: Option<(DMat4, DMat4)>,
    /// `pose_bone.matrix_basis`.
    pub basis: DMat4,
    /// `pose_bone.location`.
    pub location: DVec3,
    pub rotation_mode: RotationMode,
    /// `pose_bone.rotation_euler`.
    pub euler: DVec3,
    /// `bone.use_inherit_rotation`, `bone.inherit_scale == 'FULL'`, `bone.use_local_location`.
    pub inherits_fully: bool,
}

/// A variable target: an object or a bone.
#[derive(Clone, Debug)]
pub enum Target {
    Object(ObjectTarget),
    Bone(BoneTarget),
}

/// A driver variable.
#[derive(Clone, Debug)]
pub enum VariableKind {
    /// `SINGLE_PROP`: the property's value, resolved by the caller.
    SingleProp(f64),
    /// `TRANSFORMS`.
    Transforms { target: Target, channel: Channel, rotation: ChannelRotation, space: Space },
    /// `ROTATION_DIFF` of two targets.
    RotationDiff(Box<Target>, Box<Target>),
    /// `LOC_DIFF` of two targets, each in its space.
    LocDiff((Box<Target>, Space), (Box<Target>, Space)),
}

#[derive(Clone, Debug)]
pub struct Variable {
    pub name: String,
    pub kind: VariableKind,
}

/// A driver: its type and its variables.
#[derive(Clone, Debug)]
pub struct Driver {
    pub kind: DriverType,
    pub variables: Vec<Variable>,
}

/// The driver's value (a 32-bit float as Blender's), before its driver curve.
pub fn evaluate_driver(driver: &Driver) -> Result<f64> {
    let values = driver.variables.iter().map(variable_value).collect::<Result<Vec<f64>>>()?;
    let value = match &driver.kind {
        DriverType::Average | DriverType::Sum => {
            if values.is_empty() {
                0.0
            } else {
                let sum = values.iter().fold(0.0f32, |s, v| s + *v as f32) as f64;
                if driver.kind == DriverType::Average {
                    sum / values.len() as f64
                } else {
                    sum
                }
            }
        }
        DriverType::Min => values.iter().copied().reduce(f64::min).unwrap_or(0.0),
        DriverType::Max => values.iter().copied().reduce(f64::max).unwrap_or(0.0),
        DriverType::Scripted(expression) => {
            let names: Vec<&str> = driver.variables.iter().map(|v| v.name.as_str()).collect();
            evaluate_expression(expression, &names, &values)?
        }
    };
    Ok(value as f32 as f64)
}

/// A variable's value (a 32-bit float as Blender's).
pub fn variable_value(variable: &Variable) -> Result<f64> {
    let value = match &variable.kind {
        VariableKind::SingleProp(v) => *v,
        VariableKind::Transforms { target, channel, rotation, space } => {
            transform_channel(target, *channel, *rotation, *space)?
        }
        VariableKind::RotationDiff(a, b) => rotation_difference(a, b),
        VariableKind::LocDiff((a, sa), (b, sb)) => (location(a, *sa)? - location(b, *sb)?).length(),
    };
    Ok(value as f32 as f64)
}

/// A target's matrix in a space, as `dvar_eval_transChan` takes it.
pub fn target_matrix(target: &Target, space: Space) -> Result<DMat4> {
    Ok(match (target, space) {
        (Target::Object(o), Space::World) => o.world,
        (Target::Object(o), Space::Transform) => o.basis,
        (Target::Object(o), Space::Local) => object_local(o),
        (Target::Bone(b), Space::World) => b.armature_world * b.pose,
        (Target::Bone(b), Space::Transform) => b.basis,
        (Target::Bone(b), Space::Local) => bone_local(b)?,
    })
}

/// Blender's `BKE_constraint_mat_convertspace` world to local for an object: without a parent it takes off the
/// rotation of its own channels (normalized, without translation).
fn object_local(o: &ObjectTarget) -> DMat4 {
    match o.parent {
        Some(p) => p.inverse() * o.world,
        None => {
            let m = o.basis;
            let diff = DMat4::from_cols(
                m.x_axis.normalize_or_zero(),
                m.y_axis.normalize_or_zero(),
                m.z_axis.normalize_or_zero(),
                glam::DVec4::W,
            );
            diff.inverse() * o.world
        }
    }
}

/// A bone's pose matrix in its local space (`BKE_armature_mat_pose_to_bone`), for a bone that inherits fully.
fn bone_local(b: &BoneTarget) -> Result<DMat4> {
    if !b.inherits_fully {
        bail!("local space of a bone that does not inherit rotation and scale fully not implemented");
    }
    let offset = match b.parent {
        Some((parent_pose, parent_rest)) => parent_pose * parent_rest.inverse() * b.rest,
        None => b.rest,
    };
    Ok(offset.inverse() * b.pose)
}

/// A target's location in a space, as `dvar_eval_locDiff` takes it.
fn location(target: &Target, space: Space) -> Result<DVec3> {
    Ok(match (target, space) {
        (Target::Object(o), Space::Transform) => o.location,
        (Target::Bone(b), Space::Transform) => b.location,
        _ => target_matrix(target, space)?.w_axis.truncate(),
    })
}

/// `ROTATION_DIFF`: the angle between two targets' rotations, a bone's taken in armature space (its pose matrix,
/// as Blender does) and an object's in world space: `2 acos` of the relative rotation's `w`. Blender computes it in
/// 32-bit floats, where `acos` near 1 is ill-conditioned: for two equal or nearly equal rotations Blender's angle is
/// noise up to 1e-3 (0 or 0.00098 for the same rotation); ours is the exact angle.
fn rotation_difference(a: &Target, b: &Target) -> f64 {
    let rotation = |t: &Target| match t {
        Target::Object(o) => mat4_to_quat(&o.world),
        Target::Bone(b) => mat4_to_quat(&b.pose),
    };
    let w = rotation(a).dot(rotation(b));
    let angle = 2.0 * w.clamp(-1.0, 1.0).acos();
    if angle > std::f64::consts::PI {
        std::f64::consts::TAU - angle
    } else {
        angle
    }
}

/// A `TRANSFORMS` variable's value (`dvar_eval_transChan`).
pub fn transform_channel(target: &Target, channel: Channel, rotation: ChannelRotation, space: Space) -> Result<f64> {
    let m = target_matrix(target, space)?;
    let column = |i: u8| m.col(i as usize).truncate();
    Ok(match channel {
        Channel::Location(i) => m.w_axis[i as usize],
        Channel::Scale(i) => column(i).length(),
        Channel::ScaleAverage => {
            DMat3::from_mat4(m).determinant().cbrt()
        }
        Channel::Rotation(c) => {
            let (mode, euler) = match target {
                Target::Object(o) => (o.rotation_mode, o.euler),
                Target::Bone(b) => (b.rotation_mode, b.euler),
            };
            let order = match mode {
                RotationMode::Euler(o) => o,
                _ => 0,
            };
            let mut channels = rotation_channels(&m, order, rotation, c);
            if let (RotationMode::Euler(_), ChannelRotation::Auto) = (mode, rotation) {
                let mut e = [channels[1], channels[2], channels[3]];
                compatible_euler(&mut e, &euler.to_array());
                channels[1..].copy_from_slice(&e);
            }
            channels[c as usize]
        }
    })
}

/// `BKE_driver_target_matrix_to_rot_channels` (`angles` false): `[w, x, y, z]`, Euler angles in `x, y, z`.
fn rotation_channels(m: &DMat4, auto_order: u8, rotation: ChannelRotation, channel: u8) -> [f64; 4] {
    let mut r = [0.0; 4];
    match rotation {
        ChannelRotation::Auto | ChannelRotation::Euler(_) => {
            let order = if let ChannelRotation::Euler(o) = rotation { o } else { auto_order };
            let e = mat4_to_euler(m, order);
            r[1..].copy_from_slice(&e);
        }
        ChannelRotation::Quaternion => {
            let q = mat4_to_quat(m);
            r = [q.w, q.x, q.y, q.z];
        }
        ChannelRotation::SwingTwist(axis) => {
            let q = mat4_to_quat(m);
            let q = [q.w, q.x, q.y, q.z];
            let t = q[axis as usize + 1].atan2(q[0]);
            if channel != axis + 1 {
                let (s, c) = t.sin_cos();
                let mut inv = [c, 0.0, 0.0, 0.0];
                inv[axis as usize + 1] = -s;
                let swing = mul_wxyz(q, inv);
                r = swing;
                r[0] = 2.0 * swing[0].clamp(-1.0, 1.0).acos();
                for v in &mut r[1..] {
                    *v = 2.0 * v.clamp(-1.0, 1.0).asin();
                }
            }
            r[axis as usize + 1] = 2.0 * t;
        }
    }
    r
}

fn mul_wxyz(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}

/// Blender's `mat4_to_quat`: the normalized rotation (negated if the matrix flips), `w >= 0`.
fn mat4_to_quat(m: &DMat4) -> DQuat {
    let mut r = DMat3::from_cols(
        m.x_axis.truncate().normalize_or_zero(),
        m.y_axis.truncate().normalize_or_zero(),
        m.z_axis.truncate().normalize_or_zero(),
    );
    if r.determinant() < 0.0 {
        r = -r;
    }
    let q = DQuat::from_mat3(&r).normalize();
    if q.w < 0.0 {
        -q
    } else {
        q
    }
}

/// Euler angles of a matrix's rotation in an order (0..6 as [`RotationMode::Euler`]). An order `(i, j, k)` (axis `i`
/// turned first) is the XYZ case of the matrix with its axes relabelled `x→i, y→j, z→k`; an odd relabelling mirrors
/// the frame, which turns every angle round. Of the two solutions (`b` and `π - b` for the middle angle) the one with
/// the smaller sum of absolute angles is taken, as Blender takes it.
fn mat4_to_euler(m: &DMat4, order: u8) -> [f64; 3] {
    const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let axes = ORDERS[order as usize];
    let mirrored = !matches!(order, 0 | 3 | 4);
    let unit = [
        m.x_axis.truncate().normalize_or_zero(),
        m.y_axis.truncate().normalize_or_zero(),
        m.z_axis.truncate().normalize_or_zero(),
    ];
    // Row r, column c of the relabelled matrix R = Rz(c) Ry(b) Rx(a).
    let r = |row: usize, col: usize| unit[axes[col]][axes[row]];
    let cos_b = r(0, 0).hypot(r(1, 0));
    let (first, second) = if cos_b > 16.0 * f32::EPSILON as f64 {
        let a = r(2, 1).atan2(r(2, 2));
        let b = (-r(2, 0)).atan2(cos_b);
        let c = r(1, 0).atan2(r(0, 0));
        let a2 = (-r(2, 1)).atan2(-r(2, 2));
        let b2 = (-r(2, 0)).atan2(-cos_b);
        let c2 = (-r(1, 0)).atan2(-r(0, 0));
        ([a, b, c], [a2, b2, c2])
    } else {
        // Gimbal lock: the third angle is folded into the first.
        let e = [(-r(1, 2)).atan2(r(1, 1)), (-r(2, 0)).atan2(cos_b), 0.0];
        (e, e)
    };
    let size = |e: &[f64; 3]| e.iter().map(|v| v.abs()).sum::<f64>();
    let chosen = if size(&first) > size(&second) { second } else { first };
    let sign = if mirrored { -1.0 } else { 1.0 };
    let mut euler = [0.0; 3];
    for (n, axis) in axes.iter().enumerate() {
        euler[*axis] = sign * chosen[n];
    }
    euler
}

/// Euler angles moved by whole turns towards `old` (the target's own angles), as Blender keeps an `AUTO` rotation
/// channel continuous: an angle more than 5.1 radians away moves by the nearest number of turns; then an angle still
/// more than 3.2 away while the other two are within 1.6 moves by one more turn.
fn compatible_euler(euler: &mut [f64; 3], old: &[f64; 3]) {
    let turn = std::f64::consts::TAU;
    for (e, o) in euler.iter_mut().zip(old) {
        let d = *e - o;
        if d.abs() > 5.1 {
            *e -= d.signum() * (d.abs() / turn + 0.5).floor() * turn;
        }
    }
    let d: Vec<f64> = euler.iter().zip(old).map(|(e, o)| e - o).collect();
    for n in 0..3 {
        let others_small = (1..3).all(|s| d[(n + s) % 3].abs() < 1.6);
        if d[n].abs() > 3.2 && others_small {
            euler[n] -= d[n].signum() * turn;
        }
    }
}

/// A scripted expression's value: numbers, the variables (`names` with their `values`), `pi`, `+ - * /`,
/// parentheses, unary signs, `min`, `max`, `abs`, `clamp`. Anything else is an `Err` naming the expression.
pub fn evaluate_expression(expression: &str, names: &[&str], values: &[f64]) -> Result<f64> {
    let mut p = Parser { s: expression.as_bytes(), i: 0, names, values };
    let fail = |why: String| anyhow::anyhow!("driver expression {expression:?} not implemented: {why}");
    let v = p.sum().map_err(fail)?;
    p.skip();
    if p.i != p.s.len() {
        return Err(fail(format!("unexpected {:?}", &expression[p.i..])));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    names: &'a [&'a str],
    values: &'a [f64],
}

type Parsed = std::result::Result<f64, String>;

impl Parser<'_> {
    fn skip(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Parsed {
        let mut v = self.product()?;
        loop {
            if self.eat(b'+') {
                v += self.product()?;
            } else if self.eat(b'-') {
                v -= self.product()?;
            } else {
                return Ok(v);
            }
        }
    }

    fn product(&mut self) -> Parsed {
        let mut v = self.unary()?;
        loop {
            if self.peek() == Some(b'*') {
                if self.s.get(self.i + 1) == Some(&b'*') {
                    return Err("'**'".into());
                }
                self.i += 1;
                v *= self.unary()?;
            } else if self.peek() == Some(b'/') {
                if self.s.get(self.i + 1) == Some(&b'/') {
                    return Err("'//'".into());
                }
                self.i += 1;
                let d = self.unary()?;
                if d == 0.0 {
                    return Err("division by zero".into());
                }
                v /= d;
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Parsed {
        if self.eat(b'-') {
            Ok(-self.unary()?)
        } else if self.eat(b'+') {
            self.unary()
        } else {
            self.atom()
        }
    }

    fn atom(&mut self) -> Parsed {
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let v = self.sum()?;
                if !self.eat(b')') {
                    return Err("missing ')'".into());
                }
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => self.number(),
            Some(c) if c.is_ascii_alphabetic() || c == b'_' || c >= 0x80 => self.name(),
            Some(c) => Err(format!("unexpected {:?}", c as char)),
            None => Err("unexpected end".into()),
        }
    }

    fn number(&mut self) -> Parsed {
        let start = self.i;
        while self.i < self.s.len() && (self.s[self.i].is_ascii_digit() || self.s[self.i] == b'.') {
            self.i += 1;
        }
        if self.i < self.s.len() && matches!(self.s[self.i], b'e' | b'E') {
            self.i += 1;
            if self.i < self.s.len() && matches!(self.s[self.i], b'+' | b'-') {
                self.i += 1;
            }
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).unwrap();
        text.parse().map_err(|_| format!("number {text:?}"))
    }

    fn name(&mut self) -> Parsed {
        let start = self.i;
        while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_' || self.s[self.i] >= 0x80) {
            self.i += 1;
        }
        let name = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "a name".to_string())?;
        if self.peek() == Some(b'.') {
            return Err(format!("attribute access on {name:?}"));
        }
        if self.eat(b'(') {
            let mut args = Vec::new();
            if !self.eat(b')') {
                loop {
                    args.push(self.sum()?);
                    if self.eat(b')') {
                        break;
                    }
                    if !self.eat(b',') {
                        return Err(format!("arguments of {name}"));
                    }
                }
            }
            return match (name, args.as_slice()) {
                ("abs", [x]) => Ok(x.abs()),
                ("min", [_, ..]) => Ok(args.iter().copied().fold(f64::INFINITY, f64::min)),
                ("max", [_, ..]) => Ok(args.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                ("clamp", [x]) => Ok(x.clamp(0.0, 1.0)),
                ("clamp", [x, lo, hi]) => Ok(x.max(*lo).min(*hi)),
                _ => Err(format!("function {name} with {} arguments", args.len())),
            };
        }
        if let Some(k) = self.names.iter().position(|n| *n == name) {
            return Ok(self.values[k]);
        }
        if name == "pi" {
            return Ok(std::f64::consts::PI);
        }
        Err(format!("name {name:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expressions() {
        let v = |e: &str| evaluate_expression(e, &["a", "b"], &[2.0, -3.0]);
        assert_eq!(v("a").unwrap(), 2.0);
        assert_eq!(v("-a * (b + 1) / 4 - -1").unwrap(), 2.0);
        assert_eq!(v("max(a, b, 7) + min(a, b) + abs(b)").unwrap(), 7.0);
        assert_eq!(v("clamp(a) + clamp(b, -1, 5)").unwrap(), 0.0);
        assert_eq!(v("1.5e1").unwrap(), 15.0);
        for bad in ["a.x", "frame", "sin(a)", "a ** 2", "a / (b + 3)", "a +", "a b", "var"] {
            let e = v(bad).unwrap_err().to_string();
            assert!(e.contains(bad), "{e}");
        }
    }
}
