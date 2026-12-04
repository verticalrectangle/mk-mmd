"""mathutils' 32-bit arithmetic over numpy float32 arrays, bit for bit (found from Blender's numbers:
tests/blender_scn_xf_bits.py records them, tests/test_scn_xf_bits.py replays them). Used by `mkmmd.scn.xf`'s array forms
(the same results in and out of Blender) and by `mkmmd.scn._xf`'s values natively.

Matrices are in mathutils' layout: `M[..., row, col]`. Quaternions are (..., 4) as (w, x, y, z). The sine, cosine,
arc tangent and hypotenuse are the C library's single-precision ones (`sinf`, `cosf`, `atan2f`, `hypotf`), as
Blender calls them: numpy's float32 `sin`/`cos` differ from them on some percent of inputs, a correctly rounded 64-bit
result on about one in a hundred."""
import ctypes
import ctypes.util

import numpy as np

F32 = np.float32
_LIBM = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")


def _libm(name, n):
    f = getattr(_LIBM, name)
    f.restype = ctypes.c_float
    f.argtypes = [ctypes.c_float] * n
    return f


_SINF, _COSF, _ATAN2F, _HYPOTF = _libm("sinf", 1), _libm("cosf", 1), _libm("atan2f", 2), _libm("hypotf", 2)


def _map1(f, a):
    a = np.asarray(a, F32)
    return np.fromiter(map(f, a.ravel().tolist()), F32, a.size).reshape(a.shape)


def _map2(f, a, b):
    a, b = np.broadcast_arrays(np.asarray(a, F32), np.asarray(b, F32))
    return np.fromiter(map(f, a.ravel().tolist(), b.ravel().tolist()), F32, a.size).reshape(a.shape)


def sinf(a):
    return _map1(_SINF, a)


def cosf(a):
    return _map1(_COSF, a)


def atan2f(y, x):
    return _map2(_ATAN2F, y, x)


def hypotf(a, b):
    return _map2(_HYPOTF, a, b)


def normalized(a):
    """Vector.normalized() of float32 vectors (any size): the squared length from the exact (64-bit) products summed
    in 64 bits in index order, then a * (1f / float32(sqrt)); a squared length at or below 1e-35 gives zero
    (3,000 + 3,000 + 3,000 recorded 2D/3D/4D-xyz cases, 100 %)."""
    a = np.asarray(a, F32)
    p = a.astype(np.float64) * a
    s = p[..., 0]
    for k in range(1, a.shape[-1]):
        s = s + p[..., k]
    with np.errstate(divide="ignore"):
        k = np.where(s > 1e-35, F32(1) / np.sqrt(s).astype(F32), F32(0)).astype(F32)
    return (a * k[..., None]).astype(F32)


def _sum32(p, axis):
    """float32 values summed in 32 bits in index order along `axis`."""
    p = np.moveaxis(np.asarray(p, F32), axis, 0)
    s = p[0].copy()
    for k in range(1, len(p)):
        s = s + p[k]
    return s


def normalized_32(a):
    """A vector made unit with its squared length summed in 32 bits ((x x + y y) + z z), then a * (1f / sqrtf): the
    form Quaternion(axis, angle) gives its axis (mathutils' Vector.normalized() is `normalized`)."""
    a = np.asarray(a, F32)
    s = _sum32(a * a, -1)
    with np.errstate(divide="ignore"):
        k = np.where(s > F32(1e-35), F32(1) / np.sqrt(s), F32(0)).astype(F32)
    return (a * k[..., None]).astype(F32)


def unit_columns(M):
    """Matrix.normalized() of (..., 3, 3) float32 (the first three columns over the first three rows of a 4x4 too):
    each column's squared length summed in 32 bits, the column times 1f / sqrtf of it; at or below 1e-35: zero. The
    same columns start to_quaternion, to_euler and decompose."""
    M = np.array(M, F32)
    c = M[..., :3, :3]
    s = _sum32(c * c, -2)
    with np.errstate(divide="ignore"):
        k = np.where(s > F32(1e-35), F32(1) / np.sqrt(s), F32(0)).astype(F32)
    M[..., :3, :3] = c * k[..., None, :]
    return M


def det3(M):
    """The determinant of (..., 3, 3) float32 in 32 bits over the columns a, b, c:
    a.x (b.y c.z - c.y b.z) - b.x (a.y c.z - c.y a.z) + c.x (a.y b.z - b.y a.z)."""
    M = np.asarray(M, F32)
    a, b, c = M[..., :, 0], M[..., :, 1], M[..., :, 2]
    return ((a[..., 0] * (b[..., 1] * c[..., 2] - c[..., 1] * b[..., 2])
             - b[..., 0] * (a[..., 1] * c[..., 2] - c[..., 1] * a[..., 2]))
            + c[..., 0] * (a[..., 1] * b[..., 2] - b[..., 1] * a[..., 2]))


def mat3_to_quat(M):
    """Matrix.to_quaternion() of (..., 3, 3) (or the 3x3 of 4x4) float32 -> (..., 4): the columns made unit
    (`unit_columns`), negated where the 32-bit determinant is negative; with m[c][r] the entry of column c, row r, the
    largest part by the diagonal's signs (m22 < 0: m00 > m11 ? x : y; else m00 < -m11 ? z : w), its trace t from 1 and
    the diagonal left to right, s = 2 sqrtf(t) (negated for x, y, z where the pair that gives w is the wrong way
    round), that part s / 4, the rest the off-diagonal sums and differences times 1f / s; made unit (32-bit squared
    length, times 1f / sqrtf) only where its squared length is off 1 by 6e-4 or more (3,000 recorded: rigid, scaled,
    sheared, mirrored: 100 %; decompose's rotation too)."""
    m = unit_columns(np.asarray(M, F32)[..., :3, :3])
    m = np.where((det3(m) < 0)[..., None, None], -m, m)
    e = lambda c, r: m[..., r, c]                                                          # noqa: E731
    one = F32(1)
    bx = e(2, 2) < 0
    is_x = bx & (e(0, 0) > e(1, 1))
    is_y = bx & ~is_x
    is_z = ~bx & (e(0, 0) < -e(1, 1))
    big = np.select([is_x, is_y, is_z], [1, 2, 3], 0)
    tr = np.select([is_x, is_y, is_z], [((one + e(0, 0)) - e(1, 1)) - e(2, 2), ((one - e(0, 0)) + e(1, 1)) - e(2, 2),
                                        ((one - e(0, 0)) - e(1, 1)) + e(2, 2)], ((one + e(0, 0)) + e(1, 1)) + e(2, 2))
    flip = np.select([is_x, is_y, is_z], [e(1, 2) < e(2, 1), e(2, 0) < e(0, 2), e(0, 1) < e(1, 0)], False)
    # the three other parts: (index, value) per branch
    rest = {1: [(0, e(1, 2) - e(2, 1)), (2, e(0, 1) + e(1, 0)), (3, e(2, 0) + e(0, 2))],
            2: [(0, e(2, 0) - e(0, 2)), (1, e(0, 1) + e(1, 0)), (3, e(1, 2) + e(2, 1))],
            3: [(0, e(0, 1) - e(1, 0)), (1, e(2, 0) + e(0, 2)), (2, e(1, 2) + e(2, 1))],
            0: [(1, e(1, 2) - e(2, 1)), (2, e(2, 0) - e(0, 2)), (3, e(0, 1) - e(1, 0))]}
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (F32(2) * np.sqrt(tr.astype(F32))).astype(F32)
        s = np.where(flip, -s, s)
        r = (one / s).astype(F32)
    q = np.zeros(m.shape[:-2] + (4,), F32)
    allzero = np.ones(m.shape[:-2], bool)
    for b, parts in rest.items():
        sel = big == b
        q[..., b] = np.where(sel, F32(0.25) * s, q[..., b])
        for i, v in parts:
            vi = (v * r).astype(F32)
            q[..., i] = np.where(sel, vi, q[..., i])
            allzero &= ~sel | (vi == 0)
    exact = (tr == one) & allzero
    for b in range(4):
        q[..., b] = np.where(exact & (big == b), one, q[..., b])
    ls = _sum32(q * q, -1)
    fix = np.abs(ls - one) >= F32(0.0002) * F32(3)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.sqrt(ls)
        k = np.where(fix & (n != 0), one / n, one).astype(F32)
    return (q * k[..., None]).astype(F32)


def decompose(M):
    """Matrix.decompose() of (..., 4, 4) float32 -> (location (..., 3), rotation (..., 4), scale (..., 3)): the
    translation; `mat3_to_quat` of the 3x3; the columns' lengths (32-bit squared sums, sqrtf), all negated where the
    3x3's 32-bit determinant is negative (3,000 recorded, 100 %)."""
    M = np.asarray(M, F32)
    c = M[..., :3, :3]
    ln = np.sqrt(_sum32(c * c, -2)).astype(F32)
    sc = np.where((det3(c) < 0)[..., None], -ln, ln)
    return M[..., :3, 3].copy(), mat3_to_quat(c), sc


_AX = {"X": 0, "Y": 1, "Z": 2}
_GIMBAL = F32(3.75e-5)          # the middle angle's cosine at or below this: the gimbal form (Xf bisected 3.75e-5)


def _euler_pair(m, order):
    """The two 32-bit Euler solutions of rotation matrices `m` (..., 3, 3) for `order`, as mathutils forms them: with
    r(a, b) = m[order[a], order[b]], cb = hypotf(r00, r10); above the gimbal line (atan2f(r21, r22), atan2f(-r20, cb),
    atan2f(r10, r00)) and the same with the signs of r21, r22, cb, r10, r00 turned; at or below it one solution
    (atan2f(-r12, r11), atan2f(-r20, cb), 0); an odd order (XZY, YXZ, ZYX) negates the angles."""
    ax = [_AX[c] for c in order]
    r = lambda a, b: m[..., ax[a], ax[b]]                                                   # noqa: E731
    cb = hypotf(r(0, 0), r(1, 0))
    g = cb > _GIMBAL
    one = [np.where(g, atan2f(r(2, 1), r(2, 2)), atan2f(-r(1, 2), r(1, 1))), atan2f(-r(2, 0), cb),
           np.where(g, atan2f(r(1, 0), r(0, 0)), F32(0))]
    two = [np.where(g, atan2f(-r(2, 1), -r(2, 2)), one[0]), np.where(g, atan2f(-r(2, 0), -cb), one[1]),
           np.where(g, atan2f(-r(1, 0), -r(0, 0)), one[2])]
    sg = F32(-1) if order in ("XZY", "YXZ", "ZYX") else F32(1)
    out = []
    for t in (one, two):
        e = np.empty(m.shape[:-2] + (3,), F32)
        for n, a in enumerate(ax):
            e[..., a] = sg * t[n]
        out.append(e)
    return out


def _l1(e, to):
    d = np.abs(e - to)
    return (d[..., 0] + d[..., 1]) + d[..., 2]


def euler_compat(e, old):
    """Euler.make_compatible(old) in 32 bits (6 x 3,000 recorded, 100 %): per angle d = e - old; beyond pi (32-bit) it
    moves by floorf(|d| / 2pi + 0.5) turns towards old (2pi as float32); then an angle still more than pi (64-bit)
    away while both others are within pi/2 (64-bit) of theirs moves one more turn."""
    e = np.array(e, F32)
    old = np.asarray(old, F32)
    e, old = np.broadcast_arrays(e, old)
    e = e.copy()
    d = e - old
    up = d > _PI
    dn = d < -_PI
    n = np.floor(np.abs(d) / _TWO_PI + F32(0.5)).astype(F32)
    e = np.where(up, e - n * _TWO_PI, np.where(dn, e + n * _TWO_PI, e)).astype(F32)
    d = e - old
    ad = np.abs(d.astype(np.float64))
    out = e.copy()
    for i in range(3):
        o1, o2 = (i + 1) % 3, (i + 2) % 3
        move = (ad[..., i] > np.pi) & (ad[..., o1] < np.pi / 2) & (ad[..., o2] < np.pi / 2)
        out[..., i] = np.where(move, np.where(d[..., i] > 0, e[..., i] - _TWO_PI, e[..., i] + _TWO_PI), e[..., i])
    return out


def mat3_to_euler(M, order="XYZ", compat=None, unit=True):
    """Matrix.to_euler(order[, compat]) of (..., 3, 3) float32 -> (..., 3): the columns made unit (`unit_columns`;
    `unit=False` for a matrix that is one already), `_euler_pair`, the solution of the smaller 32-bit sum of absolute
    values (the first on a tie) (6 x 3,000 recorded with gimbal cases, 100 %)."""
    m = np.asarray(M, F32)[..., :3, :3]
    if unit:
        m = unit_columns(m)
    one, two = _euler_pair(m, order)
    if compat is None:
        to = F32(0)
    else:
        to = np.asarray(compat, F32)
        one, two = euler_compat(one, to), euler_compat(two, to)
    return np.where((_l1(one, to) > _l1(two, to))[..., None], two, one)


def quat_normalized(q):
    """Quaternion.normalized(): the 32-bit squared length ((w w + x x) + y y) + z z, q times 1f / sqrtf of it; a zero
    length gives (0, 1, 0, 0) (3,000 recorded, 100 %)."""
    q = np.asarray(q, F32)
    n = np.sqrt(_sum32(q * q, -1))
    with np.errstate(divide="ignore"):
        out = (q * (F32(1) / n)[..., None]).astype(F32)
    return np.where((n == 0)[..., None], np.array([0, 1, 0, 0], F32), out)


def quat_inverted(q):
    """Quaternion.inverted(): the conjugate times 1f / (the 32-bit squared length) (3,000 recorded, 100 %); a zero
    quaternion stays as it is."""
    q = np.asarray(q, F32)
    d = _sum32(q * q, -1)
    with np.errstate(divide="ignore"):
        k = np.where(d == 0, F32(1), F32(1) / d).astype(F32)
    c = q * np.array([1, -1, -1, -1], F32)
    return np.where((d == 0)[..., None], q, c * k[..., None]).astype(F32)


def quat_mul(a, b):
    """Quaternion @ Quaternion, each part summed left to right in 32 bits in the order
    w: a0b0 - a1b1 - a2b2 - a3b3, x: a0b1 + a1b0 + a2b3 - a3b2, y: a0b2 + a2b0 + a3b1 - a1b3,
    z: a0b3 + a3b0 + a1b2 - a2b1 (3,000 + Port6's 4,000 recorded, 100 %)."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    a0, a1, a2, a3 = (a[..., k] for k in range(4))
    b0, b1, b2, b3 = (b[..., k] for k in range(4))
    return np.stack([((a0 * b0 - a1 * b1) - a2 * b2) - a3 * b3, ((a0 * b1 + a1 * b0) + a2 * b3) - a3 * b2,
                     ((a0 * b2 + a2 * b0) + a3 * b1) - a1 * b3, ((a0 * b3 + a3 * b0) + a1 * b2) - a2 * b1], -1)


def quat_vec(q, v):
    """Quaternion @ Vector (3D), in 32 bits without normalising q: t = q (0, v) as
    t0 = (-q1 v0 - q2 v1) - q3 v2, t1 = (q0 v0 + q2 v2) - q3 v1, t2 = (q0 v1 + q3 v0) - q1 v2,
    t3 = (q0 v2 + q1 v1) - q2 v0, then r = t q* as ((t1 q0 - t0 q1) - t2 q3) + t3 q2, ((t2 q0 - t0 q2) - t3 q1) + t1 q3,
    ((t3 q0 - t0 q3) - t1 q2) + t2 q1 (3,000 recorded, unit and not, 100 %)."""
    q = np.asarray(q, F32)
    v = np.asarray(v, F32)
    q0, q1, q2, q3 = (q[..., k] for k in range(4))
    v0, v1, v2 = (v[..., k] for k in range(3))
    t0 = ((-q1) * v0 - q2 * v1) - q3 * v2
    t1 = (q0 * v0 + q2 * v2) - q3 * v1
    t2 = (q0 * v1 + q3 * v0) - q1 * v2
    t3 = (q0 * v2 + q1 * v1) - q2 * v0
    return np.stack([((t1 * q0 - t0 * q1) - t2 * q3) + t3 * q2, ((t2 * q0 - t0 * q2) - t3 * q1) + t1 * q3,
                     ((t3 * q0 - t0 * q3) - t1 * q2) + t2 * q1], -1)


def quat_to_mat3(q):
    """Quaternion.to_matrix() as it is (not made unit): in 64 bits from sqrt(2) q, rounded once (rows layout)."""
    w, x, y, z = (np.asarray(q, F32)[..., k].astype(np.float64) * np.sqrt(2.0) for k in range(4))
    m = np.stack([np.stack([(1.0 - y * y) - z * z, x * y - w * z, x * z + w * y], -1),
                  np.stack([x * y + w * z, (1.0 - x * x) - z * z, y * z - w * x], -1),
                  np.stack([x * z - w * y, y * z + w * x, (1.0 - x * x) - y * y], -1)], -2)
    return m.astype(F32)


def quat_to_euler(q, order="XYZ", compat=None):
    """Quaternion.to_euler(order[, compat]): `quat_normalized`, `quat_to_mat3`, then `mat3_to_euler` without making
    the columns unit (3,000 recorded per order, 100 %)."""
    return mat3_to_euler(quat_to_mat3(quat_normalized(q)), order, compat, unit=False)


_PI = F32(np.pi)
_TWO_PI = F32(2 * np.pi)


def wrap_angle(a):
    """An angle into [-pi, pi) in 32 bits as mathutils wraps it: t = a + pi, (t - 2pi floorf(t / 2pi)) - pi, every
    step rounded to 32 bits (pi and 2pi as float32)."""
    a = np.asarray(a, F32)
    t = a + _PI
    return ((t - _TWO_PI * np.floor(t / _TWO_PI)) - _PI).astype(F32)


def axis_angle_quat(axis, angle):
    """Quaternion(axis, angle): the axis made unit by `normalized_32`, the angle taken as float32 and `wrap_angle`d,
    h = 0.5f a, (cosf h, axis sinf h) with the C library's sinf/cosf (3,000 recorded incl. angles up to 700 rad and
    Port6's 4,000: 100 %)."""
    n = normalized_32(axis)
    h = F32(0.5) * wrap_angle(angle)
    return np.concatenate([cosf(h)[..., None], n * sinf(h)[..., None]], -1).astype(F32)



def _det3(s, r, c):
    """A 3x3 minor's determinant as mathutils forms it: rows `r`, columns `c` of `s` (..., n, n), the expansion
    a1 (b2 c3 - b3 c2) - b1 (a2 c3 - a3 c2) + c1 (a2 b3 - a3 b2) where a, b, c are the minor's rows."""
    (a1, a2, a3), (b1, b2, b3), (c1, c2, c3) = ([s[..., i, j] for j in c] for i in r)
    return (a1 * (b2 * c3 - b3 * c2) - b1 * (a2 * c3 - a3 * c2)) + c1 * (a2 * b3 - a3 * b2)


def adjugate_det(M):
    """(adjugate, determinant) of (..., 3, 3) or (..., 4, 4) float32 matrices as mathutils' inverse forms them: each
    adjugate entry a cofactor (a 2x2 or the 3x3 expansion above), the determinant the first column against the
    adjugate's first row summed left to right."""
    M = np.asarray(M, F32)
    n = M.shape[-1]
    adj = np.empty_like(M)
    idx = range(n)
    for i in idx:
        for j in idx:
            r = [x for x in idx if x != i]
            c = [x for x in idx if x != j]
            if n == 4:
                d = _det3(M, r, c)
            else:
                d = M[..., r[0], c[0]] * M[..., r[1], c[1]] - M[..., r[0], c[1]] * M[..., r[1], c[0]]
            adj[..., j, i] = d if (i + j) % 2 == 0 else -d
    det = M[..., 0, 0] * adj[..., 0, 0]
    for k in range(1, n):
        det = det + M[..., k, 0] * adj[..., 0, k]
    return adj, det


def inverted(M):
    """(..., 3, 3) or (..., 4, 4) float32 -> (inverse float32, singular bool (...)): mathutils' `Matrix.inverted()`
    bit for bit (the adjugate divided entry by entry by the determinant); a singular matrix (determinant 0 in 32 bits)
    gets NaN where mathutils raises."""
    adj, det = adjugate_det(M)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (adj / det[..., None, None]).astype(F32)
    singular = det == 0
    return out, singular


def _sum64(p, axis):
    """Products (float32) summed in 64 bits in index order along `axis`."""
    p = np.moveaxis(np.asarray(p, F32).astype(np.float64), axis, 0)
    s = p[0].copy()
    for k in range(1, len(p)):
        s = s + p[k]
    return s


def matmul(A, B):
    """Any (..., r, k) @ (..., k, c), float32: each product rounded to 32 bits, summed in 64 in index order, rounded."""
    A = np.asarray(A, F32)
    B = np.asarray(B, F32)
    return _sum64(A[..., :, :, None] * B[..., None, :, :], -2).astype(F32)


def matvec(M, v):
    """(..., r, c) @ (..., c) float32, or a 4x4 @ a 3D point (w = 1, the translation added last), as mathutils."""
    M = np.asarray(M, F32)
    v = np.asarray(v, F32)
    if M.shape[-2:] == (4, 4) and v.shape[-1] == 3:
        return (_sum64(M[..., :3, :3] * v[..., None, :], -1) + M[..., :3, 3].astype(np.float64)).astype(F32)
    return _sum64(M * v[..., None, :], -1).astype(F32)


def dot(a, b):
    """Vector.dot: float32 products summed in 64 bits in index order (a 64-bit result)."""
    return _sum64(np.asarray(a, F32) * np.asarray(b, F32), -1)


def cross(a, b):
    """Vector.cross of 3D float32 vectors, in 32 bits."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def length(a):
    """Vector.length: the 64-bit square root of `dot(a, a)`."""
    return np.sqrt(dot(a, a))
