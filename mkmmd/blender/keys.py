"""Keying helpers: fast fcurve writes, world-space rotations to bone-local keys, morphs, object properties. Every key
goes through the scene interface's `key` (mkmmd.scn: `sc.key`); the scene is `mkmmd.scn.current()` (the build's
`ctx.sc`, Blender's own scene outside a build).

World-axis composition (docs/design.md: Posing): a bone's posed world delta is D_bone = D_parent . q where q is the
rotation it adds in WORLD axes; the bone-local quaternion to key is B^-1 q B with B the bone's rest rotation (armature
world rotation included). So a chain such as upper_body -> upper_body2 -> neck -> head is keyed exactly from desired
world deltas with q_child = D_parent^-1 . D_want."""
import numpy as np

from .. import scn
from ..scn import _xf32, xf
from ..scn.xf import Matrix, Quaternion, Vector

INTERP = {k: scn.INTERP[k] for k in ("CONSTANT", "LINEAR", "BEZIER")}


def ensure_action(id_data, name=None):
    """`id_data`'s action, made (`<name>_act`, or `name`) and assigned when it has none."""
    return scn.current().make("action", name or f"{id_data.name}_act", owner=id_data)


def set_fcurve(id_data, path, index, frames, values, interp="BEZIER", replace=True, group=None):
    """Write keys (frames, values) to one fcurve in one go (`sc.key`). replace=False merges: existing keys inside the
    new frame range are removed first, keys outside it stay. Returns the F-curve."""
    return scn.current().key(id_data, path, index, frames, values, interp=interp, replace=replace, group=group)


def rest_rot(arm, bone):
    return (scn.current().world(arm).to_3x3() @ arm.data.bones[bone].matrix_local.to_3x3()).normalized()


def local_q(arm, bone, q_world):
    B = rest_rot(arm, bone)
    return (B.inverted() @ q_world.to_matrix() @ B).to_quaternion()


def local_vec(arm, bone, v_world):
    return rest_rot(arm, bone).inverted() @ Vector(v_world)


def continuous(quats):
    """Flip signs so consecutive quaternions (n, 4) stay on one hemisphere (smooth interpolation): each is flipped
    when its dot with the one before (as that one ended up) is negative."""
    q = np.array(quats, float)
    if len(q) < 2:
        return q
    d = np.einsum("ij,ij->i", q[1:], q[:-1])              # each with the one before, both as given
    neg = np.concatenate([[False], d < 0.0])
    # flipped(i) = (flipped(i-1) and d >= 0) or (not flipped(i-1) and d < 0), but never after a d that is 0 or NaN
    # (the product with the one before is then not negative: not flipped)
    reset = np.concatenate([[True], ~(d > 0.0) & ~(d < 0.0)])
    n = np.cumsum(neg)
    base = np.maximum.accumulate(np.where(reset, n, 0))
    flip = ((n - base) % 2).astype(bool)
    q[flip] = -q[flip]
    return q


def bone_quat_writes(arm, bone, frames, quats, interp="LINEAR", replace=True):
    """The `sc.key_many` writes of `key_bone_quats` (the bone's rotation mode set to QUATERNION now)."""
    pb = arm.pose.bones[bone]
    if pb.rotation_mode != "QUATERNION":
        pb.rotation_mode = "QUATERNION"
    q = continuous(quats)
    path = f'pose.bones["{bone}"].rotation_quaternion'
    opt = {"interp": interp, "replace": replace, "group": bone}
    return [(arm, path, c, frames, q[:, c], opt) for c in range(4)]


def key_bone_quats(arm, bone, frames, quats, interp="LINEAR", replace=True):
    """Bone-local rotation keys; quats (n, 4) w x y z (its four curves in one `sc.key_many`)."""
    scn.current().key_many(bone_quat_writes(arm, bone, frames, quats, interp=interp, replace=replace))


def _quats32(qs):
    """(n, 4) float32 of mathutils Quaternions or (n, 4) w x y z (as Quaternion(q) stores them)."""
    if isinstance(qs, np.ndarray):
        return qs.astype(np.float32).reshape(-1, 4)
    return np.array([tuple(q) for q in qs], np.float32).reshape(-1, 4)


def _conj_keys(Ri, R, qs):
    """(Ri @ q.to_matrix() @ R).to_quaternion() of every q, in one array pass (mathutils' bits)."""
    Ri, R = np.array(Ri, np.float32), np.array(R, np.float32)
    q = _quats32(qs)
    return xf.to_quaternion(_xf32.matmul(_xf32.matmul(Ri, xf.quat_to_mat3(q)), R)).astype(float)   # 3x3 products


def key_bone_world(arm, bone, frames, q_worlds, interp="LINEAR", replace=True):
    """Keys from world-axis rotations q (mathutils Quaternions or (n, 4) arrays) added by the bone (see module doc)."""
    B = rest_rot(arm, bone)
    key_bone_quats(arm, bone, frames, _conj_keys(B.inverted(), B, q_worlds), interp=interp, replace=replace)


def key_bone_arm(arm, bone, frames, q_arms, interp="LINEAR", replace=True):
    """Keys from rotations q expressed in the ARMATURE's axes (independent of where the armature is placed or how
    it moves): local = R^-1 q R with R the bone's armature-space rest rotation."""
    R = arm.data.bones[bone].matrix_local.to_3x3().normalized()
    key_bone_quats(arm, bone, frames, _conj_keys(R.inverted(), R, q_arms), interp=interp, replace=replace)


def key_bone_locs(arm, bone, frames, world_offsets, interp="BEZIER", replace=True):
    """Location keys from WORLD offsets (converted to the bone's local axes)."""
    B = np.array(rest_rot(arm, bone).inverted(), np.float32)
    w = (world_offsets if isinstance(world_offsets, np.ndarray) else [tuple(x) for x in world_offsets])
    w = np.asarray(w, np.float32).reshape(-1, 3)
    v = _xf32.matvec(B, w).astype(float)               # B @ Vector(w) of every offset
    path = f'pose.bones["{bone}"].location'
    opt = {"interp": interp, "replace": replace, "group": bone}
    scn.current().key_many([(arm, path, c, frames, v[:, c], opt) for c in range(3)])


def key_morph(meshes, name, frames, values, interp="BEZIER", replace=True):
    """Shape-key values on every mesh that has the key. Returns how many meshes were keyed."""
    opt = {"interp": interp, "replace": replace}
    writes = []                                     # every mesh's curve in one `sc.key_many`
    for m in meshes:
        sk = m.data.shape_keys
        if sk and name in sk.key_blocks:
            writes.append((sk, f'key_blocks["{name}"].value', 0, frames, values, opt))
    if writes:
        scn.current().key_many(writes)
    return len(writes)


def key_prop(id_data, path, frames, values, index=0, interp="BEZIER", replace=True):
    return set_fcurve(id_data, path, index, frames, values, interp=interp, replace=replace)


def key_vec(obj, path, frames, vecs, interp="BEZIER", replace=True):
    v = np.asarray(vecs, float)
    opt = {"interp": interp, "replace": replace}
    scn.current().key_many([(obj, path, c, frames, v[:, c], opt) for c in range(v.shape[1])])


def mat(m):
    """numpy (4, 4) -> Matrix."""
    return Matrix([list(r) for r in np.asarray(m, float)])
