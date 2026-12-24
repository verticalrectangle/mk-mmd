//! Keying helpers (`keys`): rotations given in the world's or the armature's axes as a bone's own keys,
//! offsets, morphs, vectors. Every key goes through [`Scene::key_many`].
//!
//! World-axis composition (docs/design.md: Posing): a bone's posed world delta is `D_bone = D_parent q` where q is the
//! rotation it adds in WORLD axes; the bone-local quaternion to key is `B⁻¹ q B` with B the bone's rest rotation (the
//! armature's world rotation included). So a chain such as upper_body, upper_body2, neck, head is keyed exactly from
//! desired world deltas with `q_child = D_parent⁻¹ D_want`. Grade A: the Python's bits.

use crate::rig::{rest, rest_rot};
use anyhow::{Result, ensure};
use mk_base::xf::{Matrix3, Quaternion, Vector3};
use mk_scene::{Data, Interp, KeyOptions, KeyWrite, KeysId, ObjectId, Scene};

/// How a helper's keys go in: the interpolation, and whether they replace the curve's (else those outside their range
/// stay).
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub interp: Interp,
    pub replace: bool,
}

impl How {
    pub const LINEAR: How = How { interp: Interp::Linear, replace: true };
    pub const BEZIER: How = How { interp: Interp::Bezier, replace: true };
    pub const CONSTANT: How = How { interp: Interp::Constant, replace: true };

    /// The same, the curve's keys outside the new ones' range kept.
    pub fn merged(self) -> How {
        How { replace: false, ..self }
    }

    pub fn options(self, group: Option<&str>) -> KeyOptions {
        KeyOptions { interp: self.interp, replace: self.replace, group: group.map(str::to_owned), linear_ends: None }
    }
}

/// Signs flipped so that each quaternion lies on the side of the one before it: smooth interpolation.
pub fn continuous(q: &mut [[f64; 4]]) {
    for i in 1..q.len() {
        let d: f64 = (0..4).fold(0.0, |s, c| s + q[i][c] * q[i - 1][c]);
        if d < 0.0 {
            q[i] = q[i].map(|x| -x);
        }
    }
}

/// One channel an item, `N` curves of `path` keyed together.
fn key_channels<const N: usize>(sc: &mut Scene, owner: Data, path: &str, frames: &[f64], rows: &[[f64; N]], options: &KeyOptions) -> Result<()> {
    ensure!(frames.len() == rows.len(), "{path}: {} frames, {} values", frames.len(), rows.len());
    let cols: [Vec<f64>; N] = std::array::from_fn(|c| rows.iter().map(|r| r[c]).collect());
    let writes: Vec<KeyWrite> = cols
        .iter()
        .zip(0..)
        .map(|(values, index)| KeyWrite { owner, path, index, frames, values, options: options.clone() })
        .collect();
    sc.key_many(&writes).map(drop)
}

/// Bone-local rotation keys (the bone turned to quaternion mode).
pub fn key_bone_quats(sc: &mut Scene, arm: ObjectId, bone: &str, frames: &[f64], quats: &[Quaternion], how: How) -> Result<()> {
    if sc[arm].pose.as_ref().is_some_and(|p| p.bones.iter().any(|b| b.name == bone && b.rotation_mode != "QUATERNION")) {
        sc.set_bone_rotation_mode(arm, bone, "QUATERNION")?;
    }
    let mut q: Vec<[f64; 4]> = quats.iter().map(|q| q.to_f64()).collect();
    continuous(&mut q);
    key_channels(sc, arm.into(), &format!("pose.bones[\"{bone}\"].rotation_quaternion"), frames, &q, &how.options(Some(bone)))
}

/// `B⁻¹ q B` of each rotation.
fn turned_into(b: Matrix3, quats: &[Quaternion]) -> Result<Vec<Quaternion>> {
    let inv = b.inverted().ok_or_else(|| anyhow::anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
    Ok(mk_base::xf::many::map(quats, |q| (inv * q.to_matrix() * b).to_quaternion()))
}

/// Keys from the rotations a bone adds in the WORLD's axes.
pub fn key_bone_world(sc: &mut Scene, arm: ObjectId, bone: &str, frames: &[f64], quats: &[Quaternion], how: How) -> Result<()> {
    let b = rest_rot(sc, arm, bone)?;
    key_bone_quats(sc, arm, bone, frames, &turned_into(b, quats)?, how)
}

/// Keys from the rotations a bone adds in the ARMATURE's axes, wherever it stands or moves.
pub fn key_bone_arm(sc: &mut Scene, arm: ObjectId, bone: &str, frames: &[f64], quats: &[Quaternion], how: How) -> Result<()> {
    let r = rest(sc, arm, bone)?.to_3x3().normalized();
    key_bone_quats(sc, arm, bone, frames, &turned_into(r, quats)?, how)
}

/// Location keys from offsets in the WORLD's axes.
pub fn key_bone_locs(sc: &mut Scene, arm: ObjectId, bone: &str, frames: &[f64], offsets: &[Vector3], how: How) -> Result<()> {
    let b = rest_rot(sc, arm, bone)?.inverted_or_err()?;
    let rows: Vec<[f64; 3]> = offsets.iter().map(|&w| (b * w).to_f64()).collect();
    key_channels(sc, arm.into(), &format!("pose.bones[\"{bone}\"].location"), frames, &rows, &how.options(Some(bone)))
}

/// A world rotation as a bone's own.
pub fn local_q(sc: &mut Scene, arm: ObjectId, bone: &str, q: Quaternion) -> Result<Quaternion> {
    let b = rest_rot(sc, arm, bone)?;
    Ok((b.inverted_or_err()? * q.to_matrix() * b).to_quaternion())
}

/// A world direction or offset in a bone's rest axes.
pub fn local_vec(sc: &mut Scene, arm: ObjectId, bone: &str, v: Vector3) -> Result<Vector3> {
    Ok(rest_rot(sc, arm, bone)?.inverted_or_err()? * v)
}

/// The shape keys of a mesh object.
pub fn shape_keys(sc: &Scene, ob: ObjectId) -> Option<KeysId> {
    let mesh = sc.mesh_of(ob).ok()?;
    sc.find(sc[mesh].shape_keys.as_deref()?)
}

/// A shape key's value on every one of `meshes` that has it: how many were keyed.
pub fn key_morph(sc: &mut Scene, meshes: &[ObjectId], name: &str, frames: &[f64], values: &[f64], how: How) -> Result<usize> {
    let mut owners = Vec::new();
    for &m in meshes {
        if let Some(k) = shape_keys(sc, m)
            && sc[k].blocks.iter().any(|b| b.name == name)
        {
            owners.push(k);
        }
    }
    let path = format!("key_blocks[\"{name}\"].value");
    let writes: Vec<KeyWrite> = owners
        .iter()
        .map(|&k| KeyWrite { owner: k.into(), path: &path, index: 0, frames, values, options: how.options(None) })
        .collect();
    if !writes.is_empty() {
        sc.key_many(&writes)?;
    }
    Ok(owners.len())
}

/// One curve of any datablock (`set_fcurve`, `key_prop`).
pub fn key_prop(sc: &mut Scene, owner: impl Into<Data>, path: &str, index: i32, frames: &[f64], values: &[f64], how: How) -> Result<()> {
    sc.key_many(&[KeyWrite { owner: owner.into(), path, index, frames, values, options: how.options(None) }]).map(drop)
}

/// A vector property's curves, one a component.
pub fn key_vec<const N: usize>(sc: &mut Scene, owner: impl Into<Data>, path: &str, frames: &[f64], rows: &[[f64; N]], how: How) -> Result<()> {
    key_channels(sc, owner.into(), path, frames, rows, &how.options(None))
}

trait Inverse: Sized {
    fn inverted_or_err(self) -> Result<Self>;
}

impl Inverse for Matrix3 {
    fn inverted_or_err(self) -> Result<Self> {
        self.inverted().ok_or_else(|| anyhow::anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
    }
}
