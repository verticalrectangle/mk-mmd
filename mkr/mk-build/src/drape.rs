//! Static drape of a bone chain (a skirt, a coat, a scarf): every bone points along a direction chosen by the author.
//!
//! The pose stage (`[[pose.<cast>.drape]]`) wants, for each bone of a chain from its root, the rotation to key. Rotations
//! are composed in the ARMATURE's axes: bone i ends up with the world delta `D_i = D_(i-1) . q_i` (D_0 the delta of the
//! chain root's parent), so keying `q_i = D_(i-1)^-1 . D_i` puts every bone's own direction wherever D_i takes its rest
//! direction, whatever the bones above did. D_i is the least rotation taking the bone's rest direction onto the wanted
//! one. Within 1e-9 of the Python.

use anyhow::{Result, bail};
use glam::{DMat3, DVec3};

pub fn unit(v: DVec3) -> Result<DVec3> {
    let n = v.length();
    if n < 1e-12 {
        bail!("a direction of zero length");
    }
    Ok(v / n)
}

/// The rotation of least angle taking direction `a` onto direction `b` (a half turn picks an axis perpendicular to `a`).
pub fn min_rotation(a: DVec3, b: DVec3) -> Result<DMat3> {
    let (a, b) = (unit(a)?, unit(b)?);
    let (c, v) = (a.dot(b), a.cross(b));
    let s = v.length();
    if s < 1e-12 {
        if c > 0.0 {
            return Ok(DMat3::IDENTITY);
        }
        let axis = unit(a.cross(if a.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }))?;
        return Ok(DMat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z) * 2.0 - DMat3::IDENTITY);
    }
    let k = DMat3::from_cols(DVec3::new(0.0, v.z, -v.y), DVec3::new(-v.z, 0.0, v.x), DVec3::new(v.y, -v.x, 0.0));
    Ok(DMat3::IDENTITY + k + k * k * ((1.0 - c) / (s * s)))
}

/// The rotation, in armature axes, to key on each bone of a chain so that bone i points along `dirs[i]` (least rotation
/// from `rest_dirs[i]`) whatever the bones above it do, and the composed deltas D_i. `parent` is the world delta of the
/// first bone's parent (the identity for none).
pub fn chain_keys(rest_dirs: &[DVec3], dirs: &[DVec3], parent: DMat3) -> Result<(Vec<DMat3>, Vec<DMat3>)> {
    if rest_dirs.len() != dirs.len() {
        bail!("{} directions for {} bones", dirs.len(), rest_dirs.len());
    }
    let deltas = rest_dirs.iter().zip(dirs).map(|(r, d)| min_rotation(*r, *d)).collect::<Result<Vec<_>>>()?;
    let above = std::iter::once(&parent).chain(&deltas);
    let keys = above.zip(&deltas).map(|(up, d)| up.transpose() * *d).collect();
    Ok((keys, deltas))
}
