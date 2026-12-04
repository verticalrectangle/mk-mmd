"""Small matrix and vector products whose bits are the same in every numpy (docs/native_build.md, "Layer 3": the
exactness rule). Blender's numpy (1.24, its own OpenBLAS) computes `@` on small float64 and float32 arrays as the plain
left-to-right sum of the products, ((a0 b0 + a1 b1) + a2 b2) + a3 b3; mk's numpy (2.x) does not (fused and reordered
kernels: measured, 4x4 @ 4x4 equal in 1 of 3,000 cases, (N, 3) @ (3, 3) in 0). Here every product is that plain sum,
built from elementwise multiplies and adds, which IEEE rounds the same in every numpy: in Blender these are Blender's own
`@` to the bit (tests/test_exact.py's recorded cases), and natively the same bits. A path whose float64 product feeds a
cache key (a solver's spec), a stored value or a discrete choice (a grid cell, a threshold, an argmin) uses them.

  mm(a, b)    (..., n, k) @ (..., k, m)           mv(a, v)    (..., n, k) @ (..., k)
  vm(v, a)    (..., k) @ (..., k, m)              dot(u, v)   (..., k) . (..., k)
  norm(a, axis=-1)                                the Euclidean norm, its squares summed in index order
  inv4(a), inv3(a)                                numpy's `np.linalg.inv` as Blender's numpy gives it (see inv)

Arrays keep their dtype (float64 stays float64, float32 float32); broadcasting as numpy's `@` and elementwise ops."""
import numpy as np

__all__ = ["mm", "mv", "vm", "dot", "norm", "inv", "inv3", "inv4"]


def mm(a, b):
    """`a @ b` for (..., n, k) and (..., k, m) arrays: each entry the products summed left to right."""
    a, b = np.asarray(a), np.asarray(b)
    out = a[..., :, 0, None] * b[..., None, 0, :]
    for k in range(1, a.shape[-1]):
        out = out + a[..., :, k, None] * b[..., None, k, :]
    return out


def mv(a, v):
    """`a @ v` for (..., n, k) and (..., k) arrays."""
    a, v = np.asarray(a), np.asarray(v)
    out = a[..., :, 0] * v[..., None, 0]
    for k in range(1, a.shape[-1]):
        out = out + a[..., :, k] * v[..., None, k]
    return out


def vm(v, a):
    """`v @ a` for (..., k) and (..., k, m) arrays."""
    v, a = np.asarray(v), np.asarray(a)
    out = v[..., 0, None] * a[..., 0, :]
    for k in range(1, v.shape[-1]):
        out = out + v[..., k, None] * a[..., k, :]
    return out


def dot(u, v):
    """`u @ v` of (..., k) arrays, row by row."""
    u, v = np.asarray(u), np.asarray(v)
    out = u[..., 0] * v[..., 0]
    for k in range(1, u.shape[-1]):
        out = out + u[..., k] * v[..., k]
    return out


def norm(a, axis=-1):
    """`np.linalg.norm(a, axis=axis)` with the squares summed in index order."""
    a = np.moveaxis(np.asarray(a), axis, -1)
    return np.sqrt(dot(a, a))


def inv(a):
    """`np.linalg.inv(a)` of (..., n, n) float64 arrays as Blender's numpy gives it, bit for bit (LAPACK's solve of
    A X = I as its OpenBLAS orders it, found from recorded cases (tests/test_exact.py), nothing taken from its source):
    LU with partial pivoting (the first row of the largest magnitude in the column), right-looking, each multiplier the
    entry times the reciprocal of its pivot, then each column of the permuted identity solved forward (unit lower) and
    back (upper) with the products subtracted one by one, the back substitution from the last column inward, divided by
    the diagonal. Raises numpy.linalg.LinAlgError on a zero pivot, as numpy does."""
    a = np.array(a, dtype=np.float64, copy=True)
    n = a.shape[-1]
    shape = a.shape
    a = a.reshape(-1, n, n)
    N = len(a)
    rows = np.arange(N)
    perm = np.tile(np.arange(n), (N, 1))
    for k in range(n):
        p = k + np.argmax(np.abs(a[:, k:, k]), axis=1)
        swap = p != k
        if swap.any():
            r = rows[swap]
            a[r, k], a[r, p[swap]] = a[r, p[swap]].copy(), a[r, k].copy()
            perm[r, k], perm[r, p[swap]] = perm[r, p[swap]].copy(), perm[r, k].copy()
        piv = a[:, k, k]
        if (piv == 0.0).any():
            raise np.linalg.LinAlgError("Singular matrix")
        rec = 1.0 / piv
        for i in range(k + 1, n):
            a[:, i, k] = a[:, i, k] * rec
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[:, i, j] = a[:, i, j] - a[:, i, k] * a[:, k, j]
    out = np.empty_like(a)
    for c in range(n):
        y = [None] * n
        for i in range(n):
            s = (perm[:, i] == c).astype(np.float64)
            for t in range(i):
                s = s - a[:, i, t] * y[t]
            y[i] = s
        x = [None] * n
        for i in reversed(range(n)):
            s = y[i]
            for t in reversed(range(i + 1, n)):
                s = s - a[:, i, t] * x[t]
            x[i] = s / a[:, i, i]
        for i in range(n):
            out[:, i, c] = x[i]
    return out.reshape(shape)


def inv4(a):
    """`inv` of (..., 4, 4) arrays."""
    return inv(a)


def inv3(a):
    """`inv` of (..., 3, 3) arrays."""
    return inv(a)
