//! The spine's and head's share of a lean and a turn, and small readings of the pose's tables. Grade A for the rotations
//! (Blender's 32-bit quaternions).

use anyhow::Result;
use glam::DVec3;
use mk_base::np::searchsorted_right;
use mk_base::xf::{Quaternion, Vector3};

const LEFT: [f64; 3] = [1.0, 0.0, 0.0];
const BACK: [f64; 3] = [0.0, 1.0, 0.0];
const UP: [f64; 3] = [0.0, 0.0, 1.0];

/// How a head is held, degrees.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    pub roll: f64,
    pub yaw: f64,
    pub pitch: f64,
    /// The share of the chest-to-head rotation the neck carries.
    pub neck: f64,
}

impl Default for Head {
    fn default() -> Self {
        Head { roll: 0.0, yaw: 0.0, pitch: 0.0, neck: 0.4 }
    }
}

/// The rotation each bone adds, in the armature's axes (the model faces -Y), and the composed chain.
#[derive(Clone, Copy, Debug)]
pub struct Spine {
    pub upper_body: Quaternion,
    /// None on a rig without one.
    pub upper_body2: Option<Quaternion>,
    pub neck: Quaternion,
    pub head: Quaternion,
    pub chest_at: Quaternion,
    pub neck_at: Quaternion,
    pub head_at: Quaternion,
}

/// A `lean` and a `turn` (degrees) shared along the spine: `shares` what `upper_body` takes of each, the rest is
/// `upper_body2`'s (without one, `two` false, it takes it all).
pub fn spine(two: bool, lean: f64, turn: f64, head: &Head, shares: (f64, f64)) -> Result<Spine> {
    let q = |axis: [f64; 3], deg: f64| Quaternion::from_axis_angle(Vector3::from(axis), deg.to_radians());
    let (s_lean, s_turn) = if two { shares } else { (1.0, 1.0) };
    let lower = q(UP, turn * s_turn) * q(LEFT, lean * s_lean);
    let upper = two.then(|| q(UP, turn * (1.0 - s_turn)) * q(LEFT, lean * (1.0 - s_lean)));
    let chest = lower * upper.unwrap_or_default();
    let top = q(BACK, head.roll) * q(UP, head.yaw) * q(LEFT, head.pitch);
    let neck = chest.slerp(top, head.neck)?;
    Ok(Spine {
        upper_body: lower,
        upper_body2: upper,
        neck: chest.inverted() * neck,
        head: neck.inverted() * top,
        chest_at: chest,
        neck_at: neck,
        head_at: top,
    })
}

/// The hand's palm normal in the world at rest from its wrist, index and little finger bones' heads: MMD palms face down in
/// the armature's own frame (`up` its z), so a body turned on its back or side keeps them so.
pub fn palm_normal(wrist: Vector3, index: Vector3, little: Vector3, up: Vector3) -> DVec3 {
    super::armtwist::palm_down((index - wrist).cross(little - wrist).normalized().into(), up.into())
}

/// The value at `f` of keys (`frames`, `values`), eased in and out between two (a Bezier key's flat handles), held outside
/// them; `mix(a, b, w)` blends two values.
pub fn eased<V: Copy>(frames: &[f64], values: &[V], f: f64, mix: impl FnOnce(V, V, f64) -> V) -> V {
    let i = searchsorted_right(frames, f);
    if i == 0 {
        return values[0];
    }
    if i == frames.len() {
        return values[i - 1];
    }
    let (a, b) = (frames[i - 1], frames[i]);
    let w = if b > a { ((f - a) / (b - a)).clamp(0.0, 1.0) } else { 1.0 };
    mix(values[i - 1], values[i], w * w * (3.0 - 2.0 * w))
}

/// Radians that turn point `a` about the line from `s` to `w` onto the half-plane of point `b`; 0 where either lies on it.
pub fn swivel(s: Vector3, w: Vector3, a: Vector3, b: Vector3) -> f64 {
    let u = (w - s).normalized();
    let off = |p: Vector3| (p - s) - u * (p - s).dot(u);
    let (a, b) = (off(a), off(b));
    if a.length() > 1e-6 && b.length() > 1e-6 { u.dot(a.cross(b)).atan2(a.dot(b)) } else { 0.0 }
}
