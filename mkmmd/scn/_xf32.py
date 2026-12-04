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


_SINF, _COSF = _libm("sinf", 1), _libm("cosf", 1)
_ATAN2F, _HYPOTF, _ACOSF, _ASINF = _libm("atan2f", 2), _libm("hypotf", 2), _libm("acosf", 1), _libm("asinf", 1)


def _map1(f, a):
    a = np.asarray(a, F32)
    return np.fromiter(map(f, a.ravel().tolist()), F32, a.size).reshape(a.shape)


def _map2(f, a, b):
    a, b = np.broadcast_arrays(np.asarray(a, F32), np.asarray(b, F32))
    return np.fromiter(map(f, a.ravel().tolist(), b.ravel().tolist()), F32, a.size).reshape(a.shape)


def _same_as_libm(np_fn, c_fn, n):
    """Whether numpy's float32 `np_fn` gives the C library's bits (numpy calls libm for arctan2, hypot, arccos and
    arcsin on float32 in the builds seen; its own SIMD sin/cos differ): checked on seeded values at import."""
    r = np.random.default_rng(0)
    args = [(r.normal(size=4000) * np.exp(r.uniform(-12, 12, 4000))).astype(F32) for _ in range(n)]
    if np_fn in (np.arccos, np.arcsin):
        args = [r.uniform(-1, 1, 4000).astype(F32)]
    with np.errstate(all="ignore"):
        got = np_fn(*args)
    want = (_map1 if n == 1 else _map2)(c_fn, *args)
    return bool(np.array_equal(got.view(np.int32), want.view(np.int32)))

# Blender's single-precision sine and cosine on inputs where they are NOT the correctly rounded value (so a different
# C library shows): (input bits, result bits), glibc's as Blender 4.2.3 uses it on the build machine (its Quaternion
# from an axis and an angle: 7,000 recorded cases, 100 %).
_SIN_CHECK = ((0xc01feaa9, 0xbf1979d2), (0x3fa63322, 0x3f76903f), (0x3e437d7d, 0x3e424e0d), (0x3e0f6ab6, 0x3e0ef2cd),
              (0xc03a67aa, 0xbe6877a1), (0xbe7178f6, 0xbe6f3da3))
_COS_CHECK = ((0x3fe6d86c, 0xbe6c1fa0), (0xbf53de3a, 0x3f2d3822), (0x3fe45742, 0xbe58954a), (0x3fb00e2f, 0x3e46c836),
              (0xc010fd66, 0xbf23dfaf), (0xbf9db2f7, 0x3eaa2714))


def _libm_check():
    """Whether this machine's sinf/cosf give Blender's bits on the recorded inputs; if not, warn once: the operations
    through them (Quaternion(axis, angle), Matrix.Rotation, slerp, to_axis_angle, rotation_difference,
    to_track_quat, the rotation-mode changes) are then within one float step of Blender's, not its bits."""
    bits = lambda u: np.array([u], np.uint32).view(F32)[0].item()                       # noqa: E731
    bad = [hex(x) for f, cases in ((_SINF, _SIN_CHECK), (_COSF, _COS_CHECK)) for x, y in cases
           if np.array([f(bits(x))], F32).view(np.uint32)[0] != y]
    if bad:
        import warnings
        warnings.warn(f"mkmmd.scn._xf32: this C library's sinf/cosf differ from Blender's on {len(bad)} of 12 "
                      f"recorded inputs ({', '.join(bad[:3])}...): rotations built from angles are within one float "
                      f"step of Blender's, not its bits", RuntimeWarning, stacklevel=2)
    return not bad


LIBM_IS_BLENDERS = _libm_check()



_MANY = {}      # "sinf" / "cosf" -> the native library's array form, or None (no library: element by element)


def _many(name):
    """`mkr_rig_<name>_many(x, out, n)` of the native library (`mkr-rig`'s `cabi_libm`: the C library's own sinf /
    cosf, the same function as `_LIBM`'s, over an array in one call), or None where it is not loaded (Blender)."""
    if name not in _MANY:
        try:
            from mkmmd.native import rig
            _MANY[name] = rig.lib().bind(f"mkr_rig_{name}_many", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t],
                                         restype=None)
            if getattr(_MANY[name], "__name__", "") == "missing":
                _MANY[name] = None
        except Exception:  # noqa: BLE001  (no library, or one of another interface: element by element)
            _MANY[name] = None
    return _MANY[name]


def _libm_many(name, c_fn, a):
    a = np.asarray(a, F32)
    f = _many(name) if a.size >= 8 else None
    if f is None:
        return _map1(c_fn, a)
    x = np.ascontiguousarray(a)
    out = np.empty_like(x)
    f(x.ctypes.data, out.ctypes.data, x.size)
    return out


def sinf(a):
    """The C library's sinf, element by element."""
    return _libm_many("sinf", _SINF, a)


def cosf(a):
    """The C library's cosf, element by element."""
    return _libm_many("cosf", _COSF, a)


def _fast(np_fn, c_fn, n):
    if _same_as_libm(np_fn, c_fn, n):
        return lambda *a: np.asarray(np_fn(*[np.asarray(x, F32) for x in a]), F32)
    return (lambda a: _map1(c_fn, a)) if n == 1 else (lambda a, b: _map2(c_fn, a, b))


atan2f = _fast(np.arctan2, _ATAN2F, 2)
hypotf = _fast(np.hypot, _HYPOTF, 2)
acosf = _fast(np.arccos, _ACOSF, 1)
asinf = _fast(np.arcsin, _ASINF, 1)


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
    w = M[..., 3:, :3]                                     # a 4x4's 4th row: DIVIDED by the xyz length (28 recorded)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(s[..., None, :] > F32(1e-35), w / np.sqrt(s)[..., None, :], F32(0)).astype(F32)
    M[..., :3, :3] = c * k[..., None, :]
    M[..., 3:, :3] = w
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
    with np.errstate(divide="ignore", invalid="ignore"):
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


def quat_angle(q):
    """Quaternion.angle: 2 acosf(w) of `quat_normalized` (w clamped to [-1, 1]), in 32 bits (3,000 recorded, 100 %)."""
    w = quat_normalized(q)[..., 0]
    return (acosf(np.clip(w, F32(-1), F32(1))) * F32(2)).astype(F32)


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
    q = np.concatenate([cosf(h)[..., None], n * sinf(h)[..., None]], -1).astype(F32)
    return np.where((n == 0).all(-1)[..., None], np.array([1, 0, 0, 0], F32), q)   # no axis (or underflow): identity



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
    """Products (float32) summed in 64 bits in index order along `axis`, from +0.0 (as mathutils: a sum of zeros of
    mixed sign is +0.0, never -0.0; recorded zero-sign cases, PerformKeep's report)."""
    p = np.moveaxis(np.asarray(p, F32).astype(np.float64), axis, 0)
    s = 0.0 + p[0]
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


def dot32(a, b):
    """3D dot product summed in 32 bits: (a0 b0 + a1 b1) + a2 b2."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def lerp(a, b, t):
    """Vector.lerp(other, factor): with s = 1f - t (t as float32), a s + b (1f - s), all in 32 bits (the factor
    for b is 1 - s, not t: 3,000 recorded, t in -0.2..1.2, 100 %; a s + b t gives 77 %)."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    s = (F32(1) - np.asarray(t, F32)).astype(F32)
    u = (F32(1) - s).astype(F32)
    return (a * s[..., None] + b * u[..., None]).astype(F32)


def angle(a, b):
    """Vector.angle(other) of 3D vectors (neither zero): the dot from exact (64-bit) products summed in 64 bits,
    divided by sqrt(|a|^2 |b|^2) in 64 bits (the squares formed the same way), clamped to [-1, 1], rounded to float32,
    acosf (6,000 recorded incl. near-parallel: 100 %)."""
    a = np.asarray(a, F32).astype(np.float64)
    b = np.asarray(b, F32).astype(np.float64)
    d = lambda u, v: (u[..., 0] * v[..., 0] + u[..., 1] * v[..., 1]) + u[..., 2] * v[..., 2]       # noqa: E731
    x = np.clip(d(a, b) / np.sqrt(d(a, a) * d(b, b)), -1.0, 1.0)
    return acosf(x.astype(F32))


def angle_normalized(a, b):
    """The angle between unit vectors in 32 bits: 2 asinf(|a - b| / 2) where the 32-bit dot is >= 0, else
    pi - 2 asinf(|a + b| / 2) (|.| from 32-bit sums, sqrtf)."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    pos = dot32(a, b) >= 0
    dm = np.where(pos[..., None], a - b, a + b).astype(F32)
    r = (F32(2) * asinf(np.sqrt(dot32(dm, dm)) / F32(2))).astype(F32)
    return np.where(pos, r, (F32(np.pi) - r).astype(F32))


def orthogonal(v):
    """Vector.orthogonal() of 3D float32: from the largest |component| (ties to the later axis) the other two summed
    and negated in its place, it copied into the other two."""
    v = np.asarray(v, F32)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    av = np.abs(v)
    cz = (av[..., 2] >= av[..., 0]) & (av[..., 2] >= av[..., 1])
    cy = ~cz & (av[..., 1] >= av[..., 0])
    return np.where(cz[..., None], np.stack([z, z, -(x + y)], -1),
                    np.where(cy[..., None], np.stack([y, -(x + z), y], -1), np.stack([-(y + z), x, x], -1))).astype(F32)


def rotation_difference(a, b):
    """Vector.rotation_difference(other): both made unit by `normalized_32`, the axis their 32-bit cross made unit the
    same way, the angle `angle_normalized`, q = (cosf h, axis sinf h) with h = 0.5f angle. Where the cross's 32-bit
    length is at or below FLT_EPSILON: parallel (32-bit dot > 0) -> identity, else the half turn about the unit
    (`normalized_32`) `orthogonal` of a (3,000 random + 6,000 near-parallel/opposite recorded, 100 %)."""
    an, bn = normalized_32(a), normalized_32(b)
    c = cross(an, bn)
    deg = np.sqrt(dot32(c, c)) <= F32(np.finfo(F32).eps)
    par = deg & (dot32(an, bn) > 0)
    opp = deg & ~par
    ax = np.where(opp[..., None], normalized_32(orthogonal(an)), normalized_32(c))
    h = (F32(0.5) * np.where(opp, F32(np.pi), angle_normalized(an, bn))).astype(F32)
    q = np.concatenate([cosf(h)[..., None], ax * sinf(h)[..., None]], -1).astype(F32)
    return np.where((par | (an == 0).all(-1))[..., None], np.array([1, 0, 0, 0], F32), q)   # a zero: identity


def quat_slerp(a, b, t):
    """Quaternion.slerp(other, factor): c = the 32-bit dot (left to right); c < 0 negates c and the FIRST; where
    c < 0.9999f (1f - 1e-4f; bracketed on 3,000 near cases): w = acosf(c), s = sinf(w), a sinf((1f - t) w) / s +
    b sinf(t w) / s (each a 32-bit quotient), else
    a (1f - t) + b t (9,000 recorded incl. non-unit and nearly equal: 100 %)."""
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    t = np.asarray(t, F32)
    c = (((a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]) + a[..., 3] * b[..., 3]).astype(F32)
    neg = c < 0
    c = np.where(neg, -c, c)
    a = np.where(neg[..., None], -a, a)
    lin = c >= F32(1) - F32(1e-4)
    w = acosf(np.minimum(c, F32(1)))
    s = sinf(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        k1 = (sinf(((F32(1) - t) * w).astype(F32)) / s).astype(F32)
        k2 = (sinf((t * w).astype(F32)) / s).astype(F32)
    k1 = np.where(lin, (F32(1) - t).astype(F32), k1)
    k2 = np.where(lin, t, k2)
    return (a * k1[..., None] + b * k2[..., None]).astype(F32)


def axis_angle_mat3(axis, angle):
    """Matrix.Rotation(angle, 3|4, axis vector) as its 3x3 (rows layout): the axis made unit by `normalized_32`, the
    angle `wrap_angle`d, s = sinf, c = cosf, i = 1f - c; with n_ab = (a b) i the matrix's column-major entries
    [c0] n_xx + c, n_xy + z s, n_xz - y s; [c1] n_xy - z s, n_yy + c, n_yz + x s; [c2] n_xz + y s, n_yz - x s, n_zz + c
    (6,000 recorded, 3x3 and 4x4, angles to 700 rad: 100 %)."""
    n = normalized_32(axis)
    a = wrap_angle(angle)
    s, c = sinf(a), cosf(a)
    i = (F32(1) - c).astype(F32)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    nn = lambda u, v: (u * v) * i                                                          # noqa: E731
    xs, ys, zs = x * s, y * s, z * s
    cols = [[nn(x, x) + c, nn(x, y) + zs, nn(x, z) - ys],
            [nn(x, y) - zs, nn(y, y) + c, nn(y, z) + xs],
            [nn(x, z) + ys, nn(y, z) - xs, nn(z, z) + c]]
    m = np.stack([np.stack([cols[cc][r] for cc in range(3)], -1) for r in range(3)], -2).astype(F32)
    return np.where((n == 0).all(-1)[..., None, None], np.eye(3, dtype=F32), m)     # no axis (or underflow): none


def axis_mat3(i, angle):
    """Matrix.Rotation(angle, 3|4, 'X'|'Y'|'Z') as its 3x3: the angle `wrap_angle`d, cosf/sinf placed as the usual
    right-handed turn about axis i (3 x 3,000 recorded: 100 %)."""
    a = wrap_angle(angle)
    s, c = sinf(a), cosf(a)
    m = np.zeros(np.shape(a) + (3, 3), F32)
    m[..., i, i] = 1
    j, k = (i + 1) % 3, (i + 2) % 3
    m[..., j, j] = c
    m[..., k, k] = c
    m[..., j, k] = -s
    m[..., k, j] = s
    return m


def euler_to_quat(e, order="XYZ"):
    """Euler.to_quaternion() (..., 3) -> (..., 4): in 64 bits (each axis's (cos h, sin h) of the half angle, turned
    on in the order's sequence by the quaternion product), rounded once (exact on every recorded case)."""
    e = np.asarray(e, F32).astype(np.float64)
    q = [np.ones(e.shape[:-1]), np.zeros(e.shape[:-1]), np.zeros(e.shape[:-1]), np.zeros(e.shape[:-1])]
    for ch in order:
        i = _AX[ch]
        h = 0.5 * e[..., i]
        r = [np.cos(h), 0.0, 0.0, 0.0]
        r[1 + i] = np.sin(h)
        aw, ax, ay, az = r
        bw, bx, by, bz = q
        q = [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
             aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]
    return np.stack(q, -1).astype(F32)


def aa_to_quat(aa):
    """A rotation-mode change from axis-angle (angle, x, y, z) to a quaternion: the axis made unit by
    `normalized_32`, h = 0.5f angle (NOT wrapped, unlike Quaternion(axis, angle)), (cosf h, axis sinf h); a zero axis
    gives the identity (Model's 6 recorded cases: 6/6)."""
    aa = np.asarray(aa, F32)
    n = normalized_32(aa[..., 1:])
    h = (F32(0.5) * aa[..., 0]).astype(F32)
    q = np.concatenate([cosf(h)[..., None], n * sinf(h)[..., None]], -1).astype(F32)
    return np.where((n == 0).all(-1)[..., None], np.array([1, 0, 0, 0], F32), q)


def quat_to_aa(q, normalise=True):
    """A quaternion to axis-angle (angle, x, y, z) as Blender's rotation-mode change forms it: `quat_normalized`
    first unless the quaternion comes from an Euler (`normalise=False`), h = acosf(w), angle 2h, axis xyz / sinf(h)
    (32-bit quotients); sinf(h) == 0: (0, 0, 1, 0) (Model's recorded cases: all)."""
    q = np.asarray(q, F32)
    if normalise:
        q = quat_normalized(q)
    h = acosf(np.clip(q[..., 0], F32(-1), F32(1)))
    s = sinf(h)
    with np.errstate(divide="ignore", invalid="ignore"):
        aa = np.concatenate([(h * F32(2))[..., None], q[..., 1:] / s[..., None]], -1).astype(F32)
    return np.where((s == 0)[..., None], np.array([0, 0, 1, 0], F32), aa)


def euler_to_aa(e, order="XYZ"):
    """Euler -> axis-angle on a rotation-mode change: `euler_to_quat`, then `quat_to_aa` without normalising (36/36)."""
    return quat_to_aa(euler_to_quat(e, order), normalise=False)


def aa_to_euler(aa, order="XYZ"):
    """Axis-angle -> Euler on a rotation-mode change: `aa_to_quat`, its matrix (`quat_to_mat3`, not normalised
    again), `mat3_to_euler` without making the columns unit, no compatibility step (36/36)."""
    return mat3_to_euler(quat_to_mat3(aa_to_quat(aa)), order, unit=False)


# --- one value at a time ------------------------------------------------------------------------------------------
# The same forms over Python floats for a single value (the value types' path: no numpy boxing per operation).
# A float32 operation is done in 64 bits and rounded to 32 (exact for + - * / and sqrt of float32 values); `_r` rounds
# (struct's 'f' packing: round to nearest even; a finite value beyond float32 raises OverflowError, which the callers
# turn into the array path). Each `*_s` gives the bits of its array form (tests/test_scn_xf_bits.py checks the value
# types, which take this path, and the array forms on every recorded case).
import math as _m                                                                         # noqa: E402
import struct as _struct                                                                  # noqa: E402

_P1 = _struct.Struct("f")
_INF = float("inf")
_NAN = float("nan")
_T35 = float(F32(1e-35))
_FIX = float(F32(0.0002) * F32(3))
_GIM = float(_GIMBAL)
_PIs = float(_PI)
_TWO_PIs = float(_TWO_PI)


def _r(x):
    return _P1.unpack(_P1.pack(x))[0]


def _sqrt(x):
    return _m.sqrt(x) if x >= 0 else _NAN


def _div(a, b):
    if b == 0:
        return _NAN if a == 0 or a != a else _m.copysign(_INF, a) * _m.copysign(1.0, b)
    return a / b


def _sum(xs):
    """Left to right in 64 bits (not Python's `sum`, which compensates since 3.12)."""
    s = 0.0
    for x in xs:
        s = s + x
    return s


def unit_columns_s(M):
    """`unit_columns` of one 3x3 or 4x4 (nested lists, rows), nested lists back."""
    n = len(M)
    out = [list(row) for row in M]
    for j in range(3):
        a, b, c = M[0][j], M[1][j], M[2][j]
        s = _r(_r(_r(a * a) + _r(b * b)) + _r(c * c))
        if s > _T35:
            ln = _r(_m.sqrt(s))
            k = _r(1.0 / ln)
            out[0][j], out[1][j], out[2][j] = _r(a * k), _r(b * k), _r(c * k)
            if n == 4:
                out[3][j] = _r(M[3][j] / ln)
        else:
            out[0][j] = out[1][j] = out[2][j] = 0.0
            if n == 4:
                out[3][j] = 0.0
    return out


def det3_s(m):
    """`det3` of one 3x3 (rows)."""
    a0, a1, a2 = m[0][0], m[1][0], m[2][0]
    b0, b1, b2 = m[0][1], m[1][1], m[2][1]
    c0, c1, c2 = m[0][2], m[1][2], m[2][2]
    t1 = _r(a0 * _r(_r(b1 * c2) - _r(c1 * b2)))
    t2 = _r(b0 * _r(_r(a1 * c2) - _r(c1 * a2)))
    t3 = _r(c0 * _r(_r(a1 * b2) - _r(b1 * a2)))
    return _r(_r(t1 - t2) + t3)


def mat3_to_quat_s(M):
    """`mat3_to_quat` of one 3x3 (or a 4x4's), rows -> [w, x, y, z]."""
    m = unit_columns_s([list(row[:3]) for row in M[:3]])
    if det3_s(m) < 0:
        m = [[-x for x in row] for row in m]
    e00, e11, e22 = m[0][0], m[1][1], m[2][2]
    e01, e10, e02, e20, e12, e21 = m[1][0], m[0][1], m[2][0], m[0][2], m[2][1], m[1][2]   # e(c, r) = m[r][c]
    if e22 < 0:
        if e00 > e11:
            big, tr, flip = 1, _r(_r(_r(1.0 + e00) - e11) - e22), e12 < e21
            rest = ((0, _r(e12 - e21)), (2, _r(e01 + e10)), (3, _r(e20 + e02)))
        else:
            big, tr, flip = 2, _r(_r(_r(1.0 - e00) + e11) - e22), e20 < e02
            rest = ((0, _r(e20 - e02)), (1, _r(e01 + e10)), (3, _r(e12 + e21)))
    elif e00 < -e11:
        big, tr, flip = 3, _r(_r(_r(1.0 - e00) - e11) + e22), e01 < e10
        rest = ((0, _r(e01 - e10)), (1, _r(e20 + e02)), (2, _r(e12 + e21)))
    else:
        big, tr, flip = 0, _r(_r(_r(1.0 + e00) + e11) + e22), False
        rest = ((1, _r(e12 - e21)), (2, _r(e20 - e02)), (3, _r(e01 - e10)))
    s = 2.0 * _r(_sqrt(tr))
    if flip:
        s = -s
    q = [0.0, 0.0, 0.0, 0.0]
    q[big] = 0.25 * s
    rv = _r(_div(1.0, s))
    zero = True
    for i, v in rest:
        q[i] = _r(v * rv)
        zero = zero and q[i] == 0
    if tr == 1.0 and zero:
        q[big] = 1.0
    ls = _r(_r(_r(_r(q[0] * q[0]) + _r(q[1] * q[1])) + _r(q[2] * q[2])) + _r(q[3] * q[3]))
    if abs(_r(ls - 1.0)) >= _FIX:
        n = _r(_sqrt(ls))
        if n != 0:
            k = _r(1.0 / n)
            q = [_r(x * k) for x in q]
    return q


def len3_s(M):
    """The first three columns' lengths of one 3x3/4x4 (rows), 32-bit squared sums, sqrtf."""
    return [_r(_m.sqrt(_r(_r(_r(M[0][j] * M[0][j]) + _r(M[1][j] * M[1][j])) + _r(M[2][j] * M[2][j]))))
            for j in range(3)]


def decompose_s(M):
    """`decompose` of one 4x4 (rows) -> (loc, quat, scale) lists."""
    m3 = [list(row[:3]) for row in M[:3]]
    ln = len3_s(m3)
    if det3_s(m3) < 0:
        ln = [-x for x in ln]
    return [M[0][3], M[1][3], M[2][3]], mat3_to_quat_s(m3), ln


def _euler_pair_s(m, order):
    ax = [_AX[c] for c in order]
    r = lambda a, b: m[ax[a]][ax[b]]                                                      # noqa: E731
    cb = _HYPOTF(r(0, 0), r(1, 0))
    if cb > _GIM:
        one = [_ATAN2F(r(2, 1), r(2, 2)), _ATAN2F(-r(2, 0), cb), _ATAN2F(r(1, 0), r(0, 0))]
        two = [_ATAN2F(-r(2, 1), -r(2, 2)), _ATAN2F(-r(2, 0), -cb), _ATAN2F(-r(1, 0), -r(0, 0))]
    else:
        one = [_ATAN2F(-r(1, 2), r(1, 1)), _ATAN2F(-r(2, 0), cb), 0.0]
        two = one
    sg = -1.0 if order in ("XZY", "YXZ", "ZYX") else 1.0
    out = []
    for t in (one, two):
        e = [0.0, 0.0, 0.0]
        for n, a in enumerate(ax):
            e[a] = sg * t[n]
        out.append(e)
    return out


def _l1_s(e, to):
    return _r(_r(abs(_r(e[0] - to[0])) + abs(_r(e[1] - to[1]))) + abs(_r(e[2] - to[2])))


def euler_compat_s(e, old):
    """`euler_compat` of one Euler (lists)."""
    e = list(e)
    d = [_r(e[i] - old[i]) for i in range(3)]
    for i in range(3):
        if d[i] > _PIs or d[i] < -_PIs:
            n = _m.floor(_r(_r(abs(d[i]) / _TWO_PIs) + 0.5))
            e[i] = _r(e[i] - _r(n * _TWO_PIs)) if d[i] > 0 else _r(e[i] + _r(n * _TWO_PIs))
    d = [_r(e[i] - old[i]) for i in range(3)]
    out = list(e)
    for i in range(3):
        o1, o2 = (i + 1) % 3, (i + 2) % 3
        if abs(d[i]) > _m.pi and abs(d[o1]) < _m.pi / 2 and abs(d[o2]) < _m.pi / 2:
            out[i] = _r(e[i] - _TWO_PIs) if d[i] > 0 else _r(e[i] + _TWO_PIs)
    return out


def mat3_to_euler_s(M, order="XYZ", compat=None, unit=True):
    """`mat3_to_euler` of one 3x3 (rows) -> [x, y, z]."""
    m = [list(row[:3]) for row in M[:3]]
    if unit:
        m = unit_columns_s(m)
    one, two = _euler_pair_s(m, order)
    if compat is None:
        to = (0.0, 0.0, 0.0)
    else:
        to = [_r(float(x)) for x in compat]
        one, two = euler_compat_s(one, to), euler_compat_s(two, to)
    return two if _l1_s(one, to) > _l1_s(two, to) else one


def quat_normalized_s(q):
    s = _r(_r(_r(_r(q[0] * q[0]) + _r(q[1] * q[1])) + _r(q[2] * q[2])) + _r(q[3] * q[3]))
    n = _r(_m.sqrt(s))
    if n == 0:
        return [0.0, 1.0, 0.0, 0.0]
    k = _r(1.0 / n)
    return [_r(x * k) for x in q]


def quat_inverted_s(q):
    d = _r(_r(_r(_r(q[0] * q[0]) + _r(q[1] * q[1])) + _r(q[2] * q[2])) + _r(q[3] * q[3]))
    if d == 0:
        return list(q)
    k = _r(1.0 / d)
    return [_r(q[0] * k), _r(-q[1] * k), _r(-q[2] * k), _r(-q[3] * k)]


def quat_mul_s(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return [_r(_r(_r(_r(a0 * b0) - _r(a1 * b1)) - _r(a2 * b2)) - _r(a3 * b3)),
            _r(_r(_r(_r(a0 * b1) + _r(a1 * b0)) + _r(a2 * b3)) - _r(a3 * b2)),
            _r(_r(_r(_r(a0 * b2) + _r(a2 * b0)) + _r(a3 * b1)) - _r(a1 * b3)),
            _r(_r(_r(_r(a0 * b3) + _r(a3 * b0)) + _r(a1 * b2)) - _r(a2 * b1))]


def quat_vec_s(q, v):
    q0, q1, q2, q3 = q
    v0, v1, v2 = v
    t0 = _r(_r(_r(-q1 * v0) - _r(q2 * v1)) - _r(q3 * v2))
    t1 = _r(_r(_r(q0 * v0) + _r(q2 * v2)) - _r(q3 * v1))
    t2 = _r(_r(_r(q0 * v1) + _r(q3 * v0)) - _r(q1 * v2))
    t3 = _r(_r(_r(q0 * v2) + _r(q1 * v1)) - _r(q2 * v0))
    return [_r(_r(_r(_r(t1 * q0) - _r(t0 * q1)) - _r(t2 * q3)) + _r(t3 * q2)),
            _r(_r(_r(_r(t2 * q0) - _r(t0 * q2)) - _r(t3 * q1)) + _r(t1 * q3)),
            _r(_r(_r(_r(t3 * q0) - _r(t0 * q3)) - _r(t1 * q2)) + _r(t2 * q1))]


_SQ2 = _m.sqrt(2.0)


def quat_to_mat3_s(q):
    w, x, y, z = (c * _SQ2 for c in q)
    m = [[(1.0 - y * y) - z * z, x * y - w * z, x * z + w * y],
         [x * y + w * z, (1.0 - x * x) - z * z, y * z - w * x],
         [x * z - w * y, y * z + w * x, (1.0 - x * x) - y * y]]
    return [[_r(c) for c in row] for row in m]


def quat_to_euler_s(q, order="XYZ", compat=None):
    return mat3_to_euler_s(quat_to_mat3_s(quat_normalized_s(q)), order, compat, unit=False)


def normalized_s(a):
    """`normalized` of one vector (list)."""
    s = _sum([x * x for x in a])
    if not s > 1e-35:
        return [0.0] * len(a)
    k = _r(1.0 / _r(_m.sqrt(s)))
    return [_r(x * k) for x in a]


def normalized_32_s(a):
    s = _r(a[0] * a[0])
    for x in a[1:]:
        s = _r(s + _r(x * x))
    if not s > _T35:
        return [0.0] * len(a)
    k = _r(1.0 / _r(_m.sqrt(s)))
    return [_r(x * k) for x in a]


def wrap_angle_s(a):
    t = _r(_r(a) + _PIs)
    return _r(_r(t - _r(_TWO_PIs * _m.floor(_r(t / _TWO_PIs)))) - _PIs)


def axis_angle_quat_s(axis, angle):
    n = normalized_32_s(axis)
    if not any(n):
        return [1.0, 0.0, 0.0, 0.0]
    h = 0.5 * wrap_angle_s(angle)
    s = _SINF(h)
    return [_COSF(h), _r(n[0] * s), _r(n[1] * s), _r(n[2] * s)]


_PK = {}


def _rl(xs):
    """Round a list of floats to float32 in one pack/unpack."""
    n = len(xs)
    s = _PK.get(n)
    if s is None:
        s = _PK[n] = _struct.Struct(f"{n}f")
    return s.unpack(s.pack(*xs))


def matmul_s(A, B):
    """`matmul` of one r x k by one k x c (rows)."""
    k, c = len(B), len(B[0])
    p = _rl([A[i][t] * B[t][j] for i in range(len(A)) for j in range(c) for t in range(k)])
    out = _rl([_sum(p[n:n + k]) for n in range(0, len(p), k)])
    return [list(out[i * c:(i + 1) * c]) for i in range(len(A))]


def matvec_s(M, v):
    if len(M) == 4 and len(M[0]) == 4 and len(v) == 3:
        p = _rl([M[i][t] * v[t] for i in range(3) for t in range(3)])
        return list(_rl([(((0.0 + p[3 * i]) + p[3 * i + 1]) + p[3 * i + 2]) + M[i][3] for i in range(3)]))
    k = len(v)
    p = _rl([row[t] * v[t] for row in M for t in range(k)])
    return list(_rl([_sum(p[n:n + k]) for n in range(0, len(p), k)]))


def _cof_plan(n):
    out = []
    for i in range(n):
        for j in range(n):
            out.append((i, j, [x for x in range(n) if x != i], [x for x in range(n) if x != j]))
    return out


_PLAN = {3: _cof_plan(3), 4: _cof_plan(4)}


def inverted_s(M):
    """`inverted` of one 3x3 or 4x4 (rows) -> (inverse rows, singular); each layer of the cofactors rounded at once."""
    n = len(M)
    plan = _PLAN[n]
    if n == 4:
        g = [[[M[i][j] for j in c] for i in r] for _, _, r, c in plan]       # each minor's rows a, b, c
        p = _rl([x for (a, b, c) in g for x in (b[1] * c[2], b[2] * c[1], a[1] * c[2], a[2] * c[1], a[1] * b[2],
                                                 a[2] * b[1])])
        d = _rl([p[6 * q + 2 * t] - p[6 * q + 2 * t + 1] for q in range(16) for t in range(3)])
        t = _rl([x for q, (a, b, c) in enumerate(g) for x in (a[0] * d[3 * q], b[0] * d[3 * q + 1], c[0] * d[3 * q + 2])])
        u = _rl([t[3 * q] - t[3 * q + 1] for q in range(16)])
        dets = _rl([u[q] + t[3 * q + 2] for q in range(16)])
    else:
        p = _rl([x for _, _, r, c in plan for x in (M[r[0]][c[0]] * M[r[1]][c[1]], M[r[0]][c[1]] * M[r[1]][c[0]])])
        dets = _rl([p[2 * q] - p[2 * q + 1] for q in range(9)])
    adj = [[0.0] * n for _ in range(n)]
    for q, (i, j, _, _) in enumerate(plan):
        adj[j][i] = dets[q] if (i + j) % 2 == 0 else -dets[q]
    det = _r(M[0][0] * adj[0][0])
    for k in range(1, n):
        det = _r(det + _r(M[k][0] * adj[0][k]))
    if det == 0:
        return [[_NAN] * n for _ in range(n)], True
    out = _rl([x / det for row in adj for x in row])
    return [list(out[i * n:(i + 1) * n]) for i in range(n)], False


def angle_normalized_s(a, b):
    pos = _r(_r(_r(a[0] * b[0]) + _r(a[1] * b[1])) + _r(a[2] * b[2])) >= 0
    dm = _rl([a[i] - b[i] for i in range(3)] if pos else [a[i] + b[i] for i in range(3)])
    ln = _r(_m.sqrt(_r(_r(_r(dm[0] * dm[0]) + _r(dm[1] * dm[1])) + _r(dm[2] * dm[2]))))
    r = 2.0 * _ASINF(ln / 2.0)
    return r if pos else _r(_PIs - r)


def _orthogonal_s(v):
    x, y, z = v
    ax, ay, az = abs(x), abs(y), abs(z)
    if az >= ax and az >= ay:
        return [z, z, -_r(x + y)]
    if ay >= ax:
        return [y, -_r(x + z), y]
    return [-_r(y + z), x, x]


def rotation_difference_s(a, b):
    """`rotation_difference` of one pair of 3D vectors (lists)."""
    an, bn = normalized_32_s(a), normalized_32_s(b)
    if not any(an):
        return [1.0, 0.0, 0.0, 0.0]
    c = _rl([an[1] * bn[2], an[2] * bn[1], an[2] * bn[0], an[0] * bn[2], an[0] * bn[1], an[1] * bn[0]])
    c = _rl([c[0] - c[1], c[2] - c[3], c[4] - c[5]])
    if _r(_m.sqrt(_r(_r(_r(c[0] * c[0]) + _r(c[1] * c[1])) + _r(c[2] * c[2])))) <= _EPS32:
        if _r(_r(_r(an[0] * bn[0]) + _r(an[1] * bn[1])) + _r(an[2] * bn[2])) > 0:
            return [1.0, 0.0, 0.0, 0.0]
        ax, h = normalized_32_s(_orthogonal_s(an)), 0.5 * _PIs
    else:
        ax, h = normalized_32_s(c), 0.5 * angle_normalized_s(an, bn)
    s = _SINF(h)
    return [_COSF(h), *_rl([ax[0] * s, ax[1] * s, ax[2] * s])]


_EPS32 = float(np.finfo(F32).eps)


def quat_slerp_s(a, b, t):
    """`quat_slerp` of one pair (lists) and one factor."""
    t = _r(t)
    c = _r(_r(_r(_r(a[0] * b[0]) + _r(a[1] * b[1])) + _r(a[2] * b[2])) + _r(a[3] * b[3]))
    if c < 0:
        c, a = -c, [-x for x in a]
    if c >= _LIN32:
        k1, k2 = _r(1.0 - t), t
    else:
        w = _ACOSF(min(c, 1.0))
        s = _SINF(w)
        k1, k2 = _r(_div(_SINF(_r((_r(1.0 - t)) * w)), s)), _r(_div(_SINF(_r(t * w)), s))
    p = _rl([a[i] * k1 for i in range(4)] + [b[i] * k2 for i in range(4)])
    return list(_rl([p[i] + p[4 + i] for i in range(4)]))


_LIN32 = float(F32(1) - F32(1e-4))


def _one(fn_a, fn_s, nd, conv=None):
    """`fn_a` (the array form) taking its single-value path `fn_s` when its leading array arguments have the
    dimensions `nd` (one value each): Python floats instead of numpy per operation (about 10-30x less CPU per call)."""
    k = len(nd)

    def call(*args, **kw):
        a = [np.asarray(x, F32) for x in args[:k]]
        if all(x.ndim == d for x, d in zip(a, nd)):
            try:
                r = fn_s(*[x.tolist() for x in a], *args[k:], **kw)
            except OverflowError:                                   # past float32's range: the array path
                return fn_a(*args, **kw)
            return conv(r) if conv else np.array(r, F32)
        return fn_a(*args, **kw)
    call.__name__, call.__doc__ = fn_a.__name__, fn_a.__doc__
    return call


_tuple = lambda r: tuple(np.array(x, F32) for x in r)                                      # noqa: E731
normalized = _one(normalized, normalized_s, (1,))
normalized_32 = _one(normalized_32, normalized_32_s, (1,))
unit_columns = _one(unit_columns, unit_columns_s, (2,))
mat3_to_quat = _one(mat3_to_quat, mat3_to_quat_s, (2,))
decompose = _one(decompose, decompose_s, (2,), _tuple)
mat3_to_euler = _one(mat3_to_euler, mat3_to_euler_s, (2,))
euler_compat = _one(euler_compat, euler_compat_s, (1, 1))
quat_normalized = _one(quat_normalized, quat_normalized_s, (1,))
quat_inverted = _one(quat_inverted, quat_inverted_s, (1,))
quat_mul = _one(quat_mul, quat_mul_s, (1, 1))
quat_vec = _one(quat_vec, quat_vec_s, (1, 1))
quat_to_mat3 = _one(quat_to_mat3, quat_to_mat3_s, (1,))
quat_to_euler = _one(quat_to_euler, quat_to_euler_s, (1,))
axis_angle_quat = _one(axis_angle_quat, axis_angle_quat_s, (1, 0))
matmul = _one(matmul, matmul_s, (2, 2))
matvec = _one(matvec, matvec_s, (2, 1))
inverted = _one(inverted, inverted_s, (2,), lambda r: (np.array(r[0], F32), np.bool_(r[1])))
_TRACKS = {"X": (0, 1.0), "Y": (1, 1.0), "Z": (2, 1.0), "-X": (0, -1.0), "-Y": (1, -1.0), "-Z": (2, -1.0)}


def track_quat_s(v, track="Z", up="Y", exact_only=False):
    """Vector.to_track_quat(track, up) of one 3D vector (list), mathutils' 32-bit form (r4: 18 pairs x 1,200 recorded
    random and square to the up axis: 100 %): v negated for a negative track, l = sqrtf((x x + y y) + z z),
    co = v_t / l; the arc about the unit (`normalized_32`) cross of the track axis and v, h = 0.5f acosf(co),
    q1 = (cosf h, axis sinf h); its matrix (`quat_to_mat3`), z = its last row, the twist
    g = 0.5f atan2f(z . (track x up), z_up), q2 = (cosf g, v (sinf g / l)) (32-bit quotient, v not unit),
    q = q2 @ q1 (`quat_mul`); an up axis that is the track's own: q1 alone.
    NOT matched: a twist of exactly a half turn (z . (track x up) == 0 with z_up <= 0: directions exactly in the
    track/up plane facing away, exact axes; the way round depends on zeros' signs not found yet) and |v| < 1e-4
    (Blender's answer there is not this form); `exact_only=True` returns None for those."""
    ti, ts = _TRACKS[track]
    ui = _AX[up]
    v = [x * ts for x in v]
    ln = _r(_m.sqrt(_r(_r(_r(v[0] * v[0]) + _r(v[1] * v[1])) + _r(v[2] * v[2]))))
    if ln == 0:
        return [1.0, 0.0, 0.0, 0.0]
    if exact_only and ln < 1e-4:
        return None
    co = _r(v[ti] / ln)
    t = [0.0, 0.0, 0.0]
    t[ti] = 1.0
    c = [_r(t[1] * v[2] - t[2] * v[1]), _r(t[2] * v[0] - t[0] * v[2]), _r(t[0] * v[1] - t[1] * v[0])]
    ax = normalized_32_s(c)
    if exact_only and not any(ax):                       # along the track axis: Blender's fixed axes (not this form)
        return None
    h = 0.5 * _ACOSF(max(-1.0, min(1.0, co)))
    s = _SINF(h)
    q1 = [_COSF(h), _r(ax[0] * s), _r(ax[1] * s), _r(ax[2] * s)]
    if ti == ui:
        return q1
    z = quat_to_mat3_s(q1)[2]
    k = 3 - ti - ui                                       # track x up = +-the third axis
    num = z[k] if (ui - ti) % 3 == 1 else -z[k]
    if exact_only and num == 0 and z[ui] <= 0:
        return None
    g = 0.5 * _ATAN2F(num, z[ui])
    sg = _r(_SINF(g) / ln)
    return quat_mul_s([_COSF(g), _r(v[0] * sg), _r(v[1] * sg), _r(v[2] * sg)], q1)


def track_quat(v, track="Z", up="Y"):
    """Vector.to_track_quat over (..., 3) float32 directions -> (..., 4), vectorised (`track_quat_s`'s form, the same
    bits); the rows that form does not cover (|v| < 1e-4, along the track axis, an exact half-turn twist) go through the
    value type's own answer, so every row equals `Vector(v).to_track_quat(track, up)` natively."""
    ti, ts = _TRACKS[track]
    ui = _AX[up]
    shape = np.shape(v)[:-1]
    v = (np.asarray(v, F32).reshape(-1, 3) * F32(ts)).astype(F32)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    ln = np.sqrt((x * x + y * y) + z * z).astype(F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        co = (v[:, ti] / ln).astype(F32)
    t = np.zeros(3, F32)
    t[ti] = 1
    ax = normalized_32(cross(np.broadcast_to(t, v.shape), v))
    h = (F32(0.5) * acosf(np.clip(co, F32(-1), F32(1)))).astype(F32)
    q1 = np.concatenate([cosf(h)[:, None], ax * sinf(h)[:, None]], -1).astype(F32)
    bad = (ln < F32(1e-4)) | (ax == 0).all(-1)
    if ti == ui:
        q = q1
    else:
        zr = quat_to_mat3(q1)[:, 2, :]
        k = 3 - ti - ui
        num = zr[:, k] if (ui - ti) % 3 == 1 else -zr[:, k]
        bad |= (num == 0) & (zr[:, ui] <= 0)
        g = (F32(0.5) * atan2f(num, zr[:, ui])).astype(F32)
        with np.errstate(divide="ignore", invalid="ignore"):
            sg = (sinf(g) / ln).astype(F32)
        q = quat_mul(np.concatenate([cosf(g)[:, None], v * sg[:, None]], -1).astype(F32), q1)
    if bad.any():
        from mkmmd.scn import _xf                                    # the value type's answer (no import cycle here)
        for i in np.flatnonzero(bad):
            q[i] = _xf.Vector(v[i].astype(np.float64) * ts).to_track_quat(track, up)
    return q.reshape(shape + (4,))


rotation_difference = _one(rotation_difference, rotation_difference_s, (1, 1))
quat_slerp = _one(quat_slerp, quat_slerp_s, (1, 1, 0))
