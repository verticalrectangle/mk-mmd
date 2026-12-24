//! Fold shapes a joint angle drives: a rig description's `folds` layer, evaluated on sampled bone rotations.
//!
//! A fold is a shape (a vertex morph a part builder sculpts: the crook of a sleeve bunching, a back pulled into diagonal
//! folds) and a driver that says how much of it a pose shows, from 0 to 1 as an angle of the pose runs from `from` to
//! `to` degrees (eased; `from` may be the larger, for a weight that grows as the angle closes). Grade B.

use crate::nums::{float_or, have, need, unit, vec3};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::pyjson::Repr;
use serde_json::Value;

/// What a fold reads off the pose.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// The angle between the bone's direction (head to tail) and this direction (armature space at rest) carried along by
    /// the reference bone: an elbow's bend, an arm raised from hanging, a lean forward.
    Angle(DVec3),
    /// How far the bone has turned relative to the reference bone about this axis (armature space at rest), signed by
    /// the right hand: a waist twisting.
    Twist(DVec3),
}

#[derive(Clone, Debug)]
pub struct Fold {
    pub morph: String,
    pub bone: String,
    pub reference: String,
    pub kind: Kind,
    pub from: f64,
    pub to: f64,
}

impl Fold {
    /// A fold entry read and checked.
    pub fn read(entry: &Value) -> Result<Fold> {
        let none = Value::Null;
        let morph = entry.get("morph").unwrap_or(&none);
        let bad = || {
            anyhow!("fold {}: needs a morph and a driver of kind ('angle', 'twist') with bone and ref", morph.repr())
        };
        let text = |v: Option<&Value>| v.and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned);
        let d = entry.get("driver").and_then(Value::as_object).ok_or_else(bad)?;
        let kind = d.get("kind").and_then(Value::as_str).filter(|k| ["angle", "twist"].contains(k)).ok_or_else(bad)?;
        let (Some(name), Some(bone), Some(reference)) = (text(entry.get("morph")), text(d.get("bone")), text(d.get("ref")))
        else {
            return Err(bad());
        };
        let key = if kind == "angle" { "dir" } else { "axis" };
        let v = have(d, key).and_then(|v| vec3(v).ok());
        let (from, to) = (float_or(d, "from", 0.0)?, float_or(d, "to", 0.0)?);
        let Some(v) = v.filter(|_| from != to) else {
            bail!("fold {}: driver needs a 3-vector `{key}` and from != to", morph.repr());
        };
        need(d, "from")?;
        need(d, "to")?;
        Ok(Fold { morph: name, bone, reference, kind: if kind == "angle" { Kind::Angle(v) } else { Kind::Twist(v) }, from, to })
    }
}

fn unit_floor(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

/// 0 at `a` degrees, 1 at `b` (either way round), eased between.
pub fn ramp(theta: f64, a: f64, b: f64) -> f64 {
    crate::nums::smooth((theta - a) / (b - a))
}

/// Degrees between the bone's posed direction and `ref_dir` carried by the reference bone (both unit, in the frame of
/// the two rotation deltas).
pub fn angle(bone: &DMat3, reference: &DMat3, bone_dir: DVec3, ref_dir: DVec3) -> f64 {
    let (a, b) = (unit_floor(*bone * bone_dir), unit_floor(*reference * ref_dir));
    a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Signed degrees the bone has turned relative to the reference bone about `axis` (unit, carried by the reference): the
/// twist of the swing-twist split of the relative rotation.
pub fn twist(bone: &DMat3, reference: &DMat3, axis: DVec3) -> f64 {
    let r = reference.transpose() * *bone; // the bone relative to the reference, in the rest frame
    let w = (1.0 + r.x_axis.x + r.y_axis.y + r.z_axis.z).max(0.0);
    let v = DVec3::new(r.y_axis.z - r.z_axis.y, r.z_axis.x - r.x_axis.z, r.x_axis.y - r.y_axis.x);
    (2.0 * v.dot(axis).atan2(w)).to_degrees()
}

/// Every fold morph's weight (0..1) per frame, in the folds' order; folds that share a morph add up, capped at 1.
///
/// `deltas` gives each driving bone's rotation per frame (posed rotation times the rest rotation's inverse, in the world
/// or any one frame), `dirs` each bone's rest direction (armature space, unit); `to_frame` turns armature directions into
/// the frame of the deltas (the armature's world rotation).
pub fn weights<'a>(
    folds: &[Fold],
    deltas: impl Fn(&str) -> Option<&'a [DMat3]>,
    dirs: impl Fn(&str) -> Option<DVec3>,
    to_frame: DMat3,
) -> Result<Vec<(String, Vec<f64>)>> {
    let mut out: Vec<(String, Vec<f64>)> = Vec::new();
    for f in folds {
        let missing = |b: &str| anyhow!("fold {}: no bone {}", f.morph.repr(), b.repr());
        let bone = deltas(&f.bone).ok_or_else(|| missing(&f.bone))?;
        let reference = deltas(&f.reference).ok_or_else(|| missing(&f.reference))?;
        let at = match out.iter().position(|(m, _)| *m == f.morph) {
            Some(i) => i,
            None => {
                out.push((f.morph.clone(), vec![0.0; bone.len()]));
                out.len() - 1
            }
        };
        let w = &mut out[at].1;
        let mut lay = |theta: &dyn Fn(&DMat3, &DMat3) -> f64| {
            for ((w, b), r) in w.iter_mut().zip(bone).zip(reference) {
                *w = (*w + ramp(theta(b, r), f.from, f.to)).min(1.0);
            }
        };
        match f.kind {
            Kind::Angle(dir) => {
                let own = unit(to_frame * dirs(&f.bone).ok_or_else(|| missing(&f.bone))?);
                let dir = unit(to_frame * dir);
                lay(&|b, r| angle(b, r, own, dir));
            }
            Kind::Twist(axis) => {
                let axis = unit(to_frame * axis);
                lay(&|b, r| twist(b, r, axis));
            }
        }
    }
    Ok(out)
}
