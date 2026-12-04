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

float32 in, float32 out, bit for bit what mathutils computes (each product rounded to 32 bits, the products summed in
64 in index order with the translation last, the sum rounded to 32; a column's squared length summed in 32 bits as
(a0 a0 + a1 a1) + a2 a2 and the column scaled by 1 / sqrt of it, a column of squared length at or below 1e-35 zero)."""
import numpy as np

from mkmmd.scn import _xf32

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

    from mkmmd.scn._xf import BVHTree, Euler, KDTree, Matrix, Quaternion, Vector
    bvhtree = _types.SimpleNamespace(BVHTree=BVHTree)
    kdtree = _types.SimpleNamespace(KDTree=KDTree)
    NATIVE = True

__all__ = ["Vector", "Matrix", "Quaternion", "Euler", "BVHTree", "KDTree", "bvhtree", "kdtree", "NATIVE",
           "matvec", "matmul", "normalized3", "inverted"]


def inverted(M):
    """(..., 4, 4) or (..., 3, 3) float32 -> float32 inverses, bit for bit mathutils' `Matrix.inverted()`."""
    return _xf32.inverted(M)[0]

_F32 = np.float32


def matvec(M, v):
    """(..., 4, 4) float32 matrices @ (..., 3) float32 points -> (..., 3) float32, as mathutils' Matrix @ Vector."""
    M = np.asarray(M, _F32)
    v = np.asarray(v, _F32)
    p = (M[..., :3, :3] * v[..., None, :]).astype(np.float64)        # each product rounded to 32 bits
    s = ((p[..., 0] + p[..., 1]) + p[..., 2]) + M[..., :3, 3].astype(np.float64)
    return s.astype(_F32)


def matmul(A, B):
    """(..., 4, 4) @ (..., 4, 4) float32 -> float32, as mathutils' Matrix @ Matrix."""
    A = np.asarray(A, _F32)
    B = np.asarray(B, _F32)
    p = (A[..., :, :, None] * B[..., None, :, :]).astype(np.float64)  # [i, k, j] = A[i, k] * B[k, j] in 32 bits
    s = ((p[..., 0, :] + p[..., 1, :]) + p[..., 2, :]) + p[..., 3, :]
    return s.astype(_F32)


def normalized3(M):
    """(..., 3, 3) float32 -> float32, each column to unit length as mathutils' Matrix.normalized()."""
    M = np.asarray(M, _F32)
    sq = M * M
    s = (sq[..., 0, :] + sq[..., 1, :]) + sq[..., 2, :]               # per column, in 32 bits
    with np.errstate(divide="ignore"):
        k = np.where(s > _F32(1e-35), _F32(1) / np.sqrt(s), _F32(0)).astype(_F32)
    return (M * k[..., None, :]).astype(_F32)
