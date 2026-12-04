//! The spaces a constraint reads its owner's and its target's matrices in, and the blend of a constraint's result by
//! its influence, as Blender 4.2 has them.
//!
//! A pose bone's spaces ([`convert_bone`]), all for a matrix `M`:
//! - `WORLD`: `A * pose`, `A` the armature object's world matrix;
//! - `POSE`: the armature's space (`pose_bone.matrix`);
//! - `LOCAL_WITH_PARENT`: the bone's rest frame, `rest⁻¹ * pose` (the rest `bone.matrix_local`);
//! - `LOCAL`: the bone's basis space, the inverse of its [`ParentTransform`](crate::bone::ParentTransform);
//! - `LOCAL_OWNER_ORIENT` (a target's only): `LOCAL` turned into the owner bone's rest orientation,
//!   `D * local * D⁻¹` with `D` the rotation of `owner_rest⁻¹ * rest` (of `rest` alone when the owner is an object).
//!
//! Every conversion here goes to the pose space and from it (the same maps as Blender's in exact arithmetic; the
//! rounding differs in the last bits).
//!
//! An object's spaces ([`convert_object`]): `WORLD`, and `LOCAL`, which for a parented object is the space of
//! `parent.matrix_world * matrix_parent_inverse` (for a parent bone too: Blender takes the parent OBJECT's matrix,
//! the armature's, not the bone's), and for an object without parent is the world turned by the object's own
//! rotation (the axes of its `matrix_basis`, each made unit, a negative scale flipping its axis). Between any other two
//! spaces Blender leaves an object's matrix as it is, and so do we. `CUSTOM` space is not implemented (an `Err`).
//!
//! The blend ([`blend`]): after a constraint, Blender mixes the owner's world matrix before it and after it by the
//! influence. The location is interpolated linearly. The 3x3 is split by polar decomposition `M = U P` (`U` the
//! nearest rotation, `P` symmetric: the scale and shear in `U`'s frame), a mirrored `U` taken as `-U` with `-P`; the
//! rotations are slerped as quaternions by the shorter way (linearly, without renormalising, when the quaternions'
//! dot is within 1e-4 of 1), `P` is interpolated entry by entry, and the result is `U(t) P(t)`. An influence of 0
//! leaves the owner as it was (Blender skips the constraint); 1 takes the result as it is.
//!
//! Measured against Blender (tests/data/conspace): bone conversions within 1.1e-6, object conversions and
//! `LOCAL_OWNER_ORIENT` within 5e-7, the blend within 1.2e-6. A matrix with a zero scale has no unique polar rotation:
//! ours completes it by cross products, Blender's SVD by its own choice (untested; may differ).

use anyhow::{Result, bail};

use crate::bone::ParentTransform;
use crate::math::{DMat3, DMat4, DQuat, DVec3, DVec4};

/// A constraint's space (Blender's `owner_space` / `target_space`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    World,
    Pose,
    LocalWithParent,
    Local,
    LocalOwnerOrient,
    Custom,
}

impl Space {
    /// From Blender's identifier (`"WORLD"`, `"POSE"`, `"LOCAL_WITH_PARENT"`, `"LOCAL"`, `"LOCAL_OWNER_ORIENT"`,
    /// `"CUSTOM"`).
    pub fn from_name(name: &str) -> Result<Self> {
        Ok(match name {
            "WORLD" => Self::World,
            "POSE" => Self::Pose,
            "LOCAL_WITH_PARENT" => Self::LocalWithParent,
            "LOCAL" => Self::Local,
            "LOCAL_OWNER_ORIENT" => Self::LocalOwnerOrient,
            "CUSTOM" => Self::Custom,
            _ => bail!("constraint space {name:?} is not implemented"),
        })
    }
}

/// What a pose bone's spaces are made of, at one evaluation.
#[derive(Clone, Copy, Debug)]
pub struct BoneSpaces {
    /// The armature object's world matrix.
    pub armature_world: DMat4,
    /// The bone's rest matrix in armature space (`bone.matrix_local`).
    pub rest: DMat4,
    /// The bone's parent transform now (from its rest and its parent's rest and pose matrix).
    pub parent: ParentTransform,
}

/// What an object's `LOCAL` space is made of.
#[derive(Clone, Copy, Debug)]
pub enum ObjectSpaces {
    /// A parented object: `parent.matrix_world * matrix_parent_inverse` (for a bone parent, the armature object's
    /// `matrix_world`, not the bone's).
    Parented(DMat4),
    /// An object without parent: its own `matrix_basis`.
    Free(DMat4),
}

fn custom() -> anyhow::Error {
    anyhow::anyhow!("constraint space CUSTOM is not implemented")
}

/// `m` of a pose bone from space `from` to space `to`. `owner_rest` is the constraint's owner bone's rest matrix,
/// for a target's `LOCAL_OWNER_ORIENT` (`None` when the owner is an object).
pub fn convert_bone(b: &BoneSpaces, owner_rest: Option<&DMat4>, m: &DMat4, from: Space, to: Space) -> Result<DMat4> {
    if from == to {
        return Ok(*m);
    }
    if from == Space::Custom || to == Space::Custom {
        return Err(custom());
    }
    let orient = || {
        let mut d = match owner_rest {
            Some(o) => o.inverse() * b.rest,
            None => b.rest,
        };
        d.w_axis = DVec4::W;
        d
    };
    // To the pose space, then from it.
    let pose = match from {
        Space::World => b.armature_world.inverse() * *m,
        Space::Pose => *m,
        Space::LocalWithParent => b.rest * *m,
        Space::Local => b.parent.apply(m),
        Space::LocalOwnerOrient => {
            let d = orient();
            b.parent.apply(&(d.inverse() * *m * d))
        }
        Space::Custom => unreachable!(),
    };
    Ok(match to {
        Space::World => b.armature_world * pose,
        Space::Pose => pose,
        Space::LocalWithParent => b.rest.inverse() * pose,
        Space::Local => b.parent.inverse().apply(&pose),
        Space::LocalOwnerOrient => {
            let d = orient();
            d * b.parent.inverse().apply(&pose) * d.inverse()
        }
        Space::Custom => unreachable!(),
    })
}

/// `m` of an object from space `from` to space `to` (only `WORLD` and `LOCAL` differ; see the module's comment).
pub fn convert_object(o: &ObjectSpaces, m: &DMat4, from: Space, to: Space) -> Result<DMat4> {
    if from == to {
        return Ok(*m);
    }
    if from == Space::Custom || to == Space::Custom {
        return Err(custom());
    }
    let frame = || match o {
        ObjectSpaces::Parented(p) => *p,
        ObjectSpaces::Free(basis) => {
            let unit = |v: DVec4| {
                let v = v.truncate();
                let len_sq = v.length_squared();
                if len_sq > 1e-35 { (v / len_sq.sqrt()).extend(0.0) } else { DVec4::ZERO }
            };
            DMat4::from_cols(unit(basis.x_axis), unit(basis.y_axis), unit(basis.z_axis), DVec4::W)
        }
    };
    Ok(match (from, to) {
        (Space::World, Space::Local) => frame().inverse() * *m,
        (Space::Local, Space::World) => frame() * *m,
        _ => *m,
    })
}

/// The owner's world matrix after a constraint of this influence: `old` before it, `new` the constraint's result.
pub fn blend(old: &DMat4, new: &DMat4, influence: f64) -> DMat4 {
    if influence <= 0.0 {
        return *old;
    }
    if influence >= 1.0 {
        return *new;
    }
    let t = influence;
    let (ua, pa) = polar(DMat3::from_mat4(*old));
    let (ub, pb) = polar(DMat3::from_mat4(*new));
    let qa = DQuat::from_mat3(&ua);
    let mut qb = DQuat::from_mat3(&ub);
    let mut dot = qa.dot(qb);
    if dot < 0.0 {
        dot = -dot;
        qb = -qb;
    }
    let (wa, wb) = if 1.0 - dot > 1e-4 {
        let angle = dot.acos();
        let s = angle.sin();
        (((1.0 - t) * angle).sin() / s, (t * angle).sin() / s)
    } else {
        (1.0 - t, t)
    };
    let q = qa * wa + qb * wb;
    let p = DMat3::from_cols(
        pa.x_axis * (1.0 - t) + pb.x_axis * t,
        pa.y_axis * (1.0 - t) + pb.y_axis * t,
        pa.z_axis * (1.0 - t) + pb.z_axis * t,
    );
    let mut out = DMat4::from_mat3(quat_mat3(q) * p);
    out.w_axis = (old.w_axis.truncate() * (1.0 - t) + new.w_axis.truncate() * t).extend(1.0);
    out
}

/// The rotation matrix of a quaternion as it is, unnormalised (`2 q q*` terms over a unit diagonal).
fn quat_mat3(q: DQuat) -> DMat3 {
    let (x, y, z, w) = (q.x, q.y, q.z, q.w);
    DMat3::from_cols(
        DVec3::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        DVec3::new(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        DVec3::new(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    )
}

/// `m = U P`: `U` a proper rotation, `P` symmetric (negative definite parts where `m` mirrors). From the
/// eigenvectors `V` and eigenvalues `σ²` of `mᵀm`: `P = V σ Vᵀ`, `U = W Vᵀ` with `W`'s columns `m v / σ` (completed
/// by cross products where `σ` vanishes).
fn polar(m: DMat3) -> (DMat3, DMat3) {
    let (vals, v) = symmetric_eigen(m.transpose() * m);
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
    let vs = [v.col(idx[0]), v.col(idx[1]), v.col(idx[2])];
    let sigma = [vals[idx[0]].max(0.0).sqrt(), vals[idx[1]].max(0.0).sqrt(), vals[idx[2]].max(0.0).sqrt()];
    let tiny = sigma[0] * 1e-12;
    let mut w = [DVec3::ZERO; 3];
    for k in 0..3 {
        if sigma[k] > tiny && sigma[k] > 0.0 {
            w[k] = m * vs[k] / sigma[k];
        }
    }
    if sigma[0] <= 0.0 {
        w[0] = DVec3::X;
    }
    if !(sigma[1] > tiny && sigma[1] > 0.0) {
        w[1] = w[0].any_orthonormal_vector();
    }
    if !(sigma[2] > tiny && sigma[2] > 0.0) {
        w[2] = w[0].cross(w[1]);
    }
    let mut u = DMat3::ZERO;
    let mut p = DMat3::ZERO;
    for k in 0..3 {
        u += outer(w[k], vs[k]);
        p += outer(vs[k], vs[k]) * sigma[k];
    }
    if u.determinant() < 0.0 {
        u = -u;
        p = -p;
    }
    (u, p)
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Eigenvalues and eigenvectors (the columns) of a symmetric 3x3, by Jacobi rotations.
fn symmetric_eigen(s: DMat3) -> ([f64; 3], DMat3) {
    let mut a = s.to_cols_array_2d();
    let mut v = DMat3::IDENTITY.to_cols_array_2d();
    let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off <= scale * 1e-18 || off == 0.0 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            // The turn in the (p, q) plane that zeroes a[p][q].
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (kp, kq) = (a[k][p], a[k][q]);
                a[k][p] = c * kp - s * kq;
                a[k][q] = s * kp + c * kq;
            }
            for k in 0..3 {
                let (pk, qk) = (a[p][k], a[q][k]);
                a[p][k] = c * pk - s * qk;
                a[q][k] = s * pk + c * qk;
            }
            // v holds columns: v[col][row]; the eigenvector columns turn as v J.
            let (vp, vq) = (v[p], v[q]);
            for r in 0..3 {
                v[p][r] = c * vp[r] - s * vq[r];
                v[q][r] = s * vp[r] + c * vq[r];
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], DMat3::from_cols_array_2d(&v))
}
