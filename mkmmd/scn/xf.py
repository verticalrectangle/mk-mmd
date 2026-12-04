"""Vectors and matrices for the stages: `from mkmmd.scn import xf`, then `xf.Vector`, `xf.Matrix`, `xf.Quaternion`,
`xf.Euler`, `xf.BVHTree`, `xf.KDTree` (also as `xf.bvhtree.BVHTree`, `xf.kdtree.KDTree`).

Inside Blender these ARE mathutils' own (re-exported untouched: a build through Blender does not change by a bit);
outside it they are `mkmmd.scn._xf`'s, the same names, argument forms and results in 64-bit floats (docs/native_build.md,
"Layer 3"). Both ways it also gives the batched 32-bit forms of mathutils' arithmetic, for walks that do over arrays
what the stages did one value at a time and must keep Blender's bytes:

- `matvec(M, v)`: `Matrix @ Vector` for (..., 4, 4) matrices and (..., 3) points (w = 1, no divide);
- `matmul(A, B)`: `Matrix @ Matrix` for (..., 4, 4) matrices;
- `normalized3(M)`: `Matrix.normalized()` of (..., 3, 3) matrices, column by column;
- `inverted(M)`: `Matrix.inverted()` of (..., 4, 4) or (..., 3, 3) matrices (the adjugate divided by the determinant,
  `mkmmd.scn._xf32`); a singular matrix (determinant 0 in 32 bits, where mathutils raises) comes back as NaN;
- `decompose(M)` -> (loc, quat, scale); `to_quaternion(M3)`; `to_euler(M3, order, compat=None)`;
- quaternions (w, x, y, z): `quat_mul(a, b)` (`a @ b`), `quat_vec(q, v)` (`q @ v`), `quat_normalized`,
  `quat_inverted`, `quat_slerp(a, b, t)`, `quat_to_euler(q, order, compat=None)`, `axis_angle_quat(axis, angle)`
  (`Quaternion(axis, angle)`), `euler_to_quat(e, order)`, `euler_compat(e, old)` (`Euler.make_compatible`);
- vectors: `normalized(v)` (`Vector.normalized()`), `lerp(a, b, t)`, `angle(a, b)`, `rotation_difference(a, b)`;
- `rotation(axis, angle)` (the 3x3 of `Matrix.Rotation(angle, 3|4, axis)`);

float32 in, float32 out (leading dimensions broadcast), bit for bit what mathutils computes; `mkmmd.scn._xf32` has
each form and the cases behind it."""
import numpy as np

from mkmmd.scn import _xf32
from mkmmd.scn._xf_bvh import find_n_many, find_nearest_many, polygons_tree, ray_cast_many  # BVH/KD forms, either backend

try:
    import mathutils as _mathutils
except ImportError:                     # outside Blender
    _mathutils = None

if _mathutils is not None:
    from mathutils import Euler, Matrix, Quaternion, Vector, bvhtree, kdtree
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
    NATIVE = False
else:
    import types as _types

    from mkmmd.scn._xf import Euler, Matrix, Quaternion, Vector
    from mkmmd.scn._xf_bvh import BVHTree, KDTree
    bvhtree = _types.SimpleNamespace(BVHTree=BVHTree)
    kdtree = _types.SimpleNamespace(KDTree=KDTree)
    NATIVE = True

__all__ = ["Vector", "Matrix", "Quaternion", "Euler", "BVHTree", "KDTree", "bvhtree", "kdtree", "NATIVE",
           "matvec", "matmul", "normalized3", "inverted", "normalized", "decompose", "to_quaternion", "to_euler",
           "quat_mul", "quat_vec", "quat_normalized", "quat_inverted", "quat_slerp", "quat_to_euler",
           "axis_angle_quat", "euler_to_quat", "euler_compat", "lerp", "angle", "rotation_difference", "rotation",
           "quat_to_mat3", "quat_angle", "track_quat"]


def inverted(M):
    """(..., 4, 4) or (..., 3, 3) float32 -> float32 inverses, bit for bit mathutils' `Matrix.inverted()`."""
    return _xf32.inverted(M)[0]

_F32 = np.float32


def matvec(M, v):
    """(..., 4, 4) float32 matrices @ (..., 3) float32 points -> (..., 3) float32, as mathutils' Matrix @ Vector."""
    M = np.asarray(M, _F32)
    v = np.asarray(v, _F32)
    p = (M[..., :3, :3] * v[..., None, :]).astype(np.float64)        # each product rounded to 32 bits
    s = (((0.0 + p[..., 0]) + p[..., 1]) + p[..., 2]) + M[..., :3, 3].astype(np.float64)   # from +0.0, as mathutils
    return s.astype(_F32)


def matmul(A, B):
    """(..., 4, 4) @ (..., 4, 4) float32 -> float32, as mathutils' Matrix @ Matrix."""
    A = np.asarray(A, _F32)
    B = np.asarray(B, _F32)
    p = (A[..., :, :, None] * B[..., None, :, :]).astype(np.float64)  # [i, k, j] = A[i, k] * B[k, j] in 32 bits
    s = (((0.0 + p[..., 0, :]) + p[..., 1, :]) + p[..., 2, :]) + p[..., 3, :]          # from +0.0, as mathutils
    return s.astype(_F32)


def normalized3(M):
    """(..., 3, 3) float32 -> float32, each column to unit length as mathutils' Matrix.normalized()."""
    M = np.asarray(M, _F32)
    sq = M * M
    s = (sq[..., 0, :] + sq[..., 1, :]) + sq[..., 2, :]               # per column, in 32 bits
    with np.errstate(divide="ignore"):
        k = np.where(s > _F32(1e-35), _F32(1) / np.sqrt(s), _F32(0)).astype(_F32)
    return (M * k[..., None, :]).astype(_F32)


normalized = _xf32.normalized
decompose = _xf32.decompose
to_quaternion = _xf32.mat3_to_quat
to_euler = _xf32.mat3_to_euler
quat_mul = _xf32.quat_mul
quat_vec = _xf32.quat_vec
quat_normalized = _xf32.quat_normalized
quat_inverted = _xf32.quat_inverted
quat_slerp = _xf32.quat_slerp
quat_to_euler = _xf32.quat_to_euler
axis_angle_quat = _xf32.axis_angle_quat
euler_to_quat = _xf32.euler_to_quat
euler_compat = _xf32.euler_compat
lerp = _xf32.lerp
angle = _xf32.angle
rotation_difference = _xf32.rotation_difference
rotation = _xf32.axis_angle_mat3
quat_to_mat3 = _xf32.quat_to_mat3
quat_angle = _xf32.quat_angle
track_quat = _xf32.track_quat
