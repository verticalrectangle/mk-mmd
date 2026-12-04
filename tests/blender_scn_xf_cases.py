"""Records the cases of `mkmmd.scn.xf` from Blender's own mathutils (tests/test_scn_xf.py replays them outside Blender).

    ~/mk-scratch/native/bin/bl -b --factory-startup --python tests/blender_scn_xf_cases.py -- tests/data/scn_xf.json.gz

Seeded: it writes the same cases again. A case is a snippet of Python run with mathutils' names bound to the short names
`V M Q E BVHTree KDTree` and its arguments to `a b c d`; it leaves its result in `r` (or is one expression). The file
holds each snippet once with its argument sets and what Blender answered: a value encoded by `enc` (floats as the
shortest text of Blender's 32-bit value), or the name of the exception raised. `f32` holds the batched 32-bit forms
(`xf.matvec`, `xf.matmul`, `xf.normalized3`) as mathutils computes them, to the bit."""
import gzip
import json
import math
import sys

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

rng = np.random.default_rng(13)
PI2 = math.pi / 2
ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
NS = {"V": Vector, "M": Matrix, "Q": Quaternion, "E": Euler, "BVHTree": BVHTree, "KDTree": KDTree, "math": math,
      "np": np}


def f(x):
    """A float as 7 significant digits of its 32-bit value (Blender's precision; the file's size)."""
    return float(f"{np.float32(x):.7g}")


def L(x):
    """Nested lists of inputs, 6 significant digits each (short, and the same number in both places)."""
    return np.vectorize(lambda v: float(f"{v:.6g}"), otypes=[float])(np.asarray(x, float)).tolist()


def enc(x):
    if isinstance(x, BaseException):
        return {"x": type(x).__name__}
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return {"i": x}
    if isinstance(x, float):
        return f(x) if math.isfinite(x) else {"f": repr(x)}
    if isinstance(x, str):
        return {"s": x}
    if isinstance(x, Vector):
        return {"V": [f(v) for v in x]}
    if isinstance(x, Quaternion):
        return {"Q": [f(v) for v in x]}
    if isinstance(x, Euler):
        return {"E": [f(v) for v in x], "o": x.order}
    if isinstance(x, Matrix):
        return {"M": [[f(v) for v in row] for row in x]}
    if isinstance(x, (tuple, list)):
        return {"t": [enc(v) for v in x]}
    raise TypeError(type(x))


# Run on both sides (the test reads it from the file): find_nearest, with the polygon's index and normal left out
# where several polygons are equally near (a corner or an edge they share), as Blender's pick among them follows its
# tree's traversal, which a plain search does not have.
PRELUDE = '''
def NEAR(t, *args):
    h = t.find_nearest(*args)
    if h[0] is None:
        return h
    near = {x[2] for x in t.find_nearest_range(args[0], h[3] + 1e-5)}
    return h if len(near) == 1 else (h[0], None, None, h[3])
'''
exec(PRELUDE, NS)


CASES = []


def add(code, *argsets):
    """Runs `code` on each argument set (a tuple of plain values) and records the answers."""
    rows = []
    for args in argsets:
        ns = dict(NS, **dict(zip("abcd", args)))
        try:
            if "r =" in code or "\n" in code or ";" in code:
                exec(code, ns)
                r = ns["r"]
            else:
                r = eval(code, ns)
        except Exception as e:                                                     # noqa: BLE001 - a recorded answer
            r = e
        rows.append([*args, enc(r)])
    CASES.append({"c": code, "n": rows})


PENDING = {}


def addn(code, *argsets):
    """`add` held back so a snippet run for several sizes is stored once with all its argument sets (`flush`)."""
    PENDING.setdefault(code, []).extend(argsets)


def flush():
    for code, argsets in PENDING.items():
        add(code, *argsets)
    PENDING.clear()


# inputs --------------------------------------------------------------------------------------------------------------

def vec(n=3, s=1.0):
    return L(rng.normal(size=n) * s)


def unitq():
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def quat():
    return L(unitq())


def rot3():
    w, x, y, z = unitq()
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def m3(neg=False, s=(0.5, 2.0)):
    sc = rng.uniform(*s, size=3)
    if neg:
        sc[rng.integers(3)] *= -1
    return L(rot3() * sc)


def m4(neg=False, s=(0.5, 2.0)):
    m = np.eye(4)
    m[:3, :3] = np.asarray(m3(neg, s))
    m[:3, 3] = rng.normal(size=3) * 3
    return L(m)


def rotm(ax, ang):
    c, s = math.cos(ang), math.sin(ang)
    i, j = [(1, 2), (2, 0), (0, 1)][ax]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def euler_m(order, angles):
    m = np.eye(3)
    for ch, a in zip(order, angles):
        m = rotm("XYZ".index(ch), a) @ m
    return m


N = 6       # random sets per snippet

# Vector ---------------------------------------------------------------------------------------------------------------
add("V()", ())
add("V(a)", ([1.0],), ([1.0, 2.0],), ([1.0, 2.0, 3.0, 4.0, 5.0],), ([],))
add("V(range(3))", ())
add("V(x for x in a)", ([1.5, 2.5, 3.5],))
add("V(E(a))", ([0.1, 0.2, 0.3],))
add("V(Q(a))", ([0.1, 0.2, 0.3, 0.4],))
for n in (2, 3, 4):
    pairs = [(vec(n), vec(n)) for _ in range(4)]
    addn("V(a)+V(b)", *pairs)
    addn("V(a)-V(b)", *pairs)
    addn("V(a)*V(b)", *pairs)
    addn("V(a)@V(b)", *pairs)
    addn("V(a).dot(b)", *pairs)
    addn("V(a).lerp(V(b), c)", *[(x, y, f(rng.uniform(-0.5, 1.5))) for x, y in pairs])
    addn("V(a)*c", *[(x, f(rng.normal())) for x, _ in pairs])
    addn("c*V(a)", *[(x, f(rng.normal())) for x, _ in pairs])
    addn("V(a)/c", *[(x, f(rng.normal())) for x, _ in pairs], (vec(n), 0.0))
    addn("-V(a)", *pairs[:2])
    addn("+V(a)", *pairs[:2])
    addn("V(a).normalized()", *[(x,) for x, _ in pairs], ([0.0] * n,), ([1e-20] * n,),
        *[([s] + [0.0] * (n - 1),) for s in (3e-19, 1e-18, 3e-18, 3.3e-18, 5e-18, 1e-17)])
    addn("v = V(a); v.normalize(); r = v", *[(x,) for x, _ in pairs[:3]], ([0.0] * n,))
    addn("V(a).length", *[(x,) for x, _ in pairs[:3]], ([0.0] * n,))
    addn("V(a).length_squared", *[(x,) for x, _ in pairs[:3]])
    addn("V(a).magnitude", *[(x,) for x, _ in pairs[:2]])
    addn("v = V(a); v.length = b; r = v", *[(x, f(rng.uniform(0.1, 3))) for x, _ in pairs[:3]], ([0.0] * n, 2.0))
    addn("V(a).angle(V(b))", *pairs, (pairs[0][0], pairs[0][0]), (pairs[0][0], L(-np.array(pairs[0][0]))),
        ([0.0] * n, pairs[0][1]))
    addn("V(a).angle(V(b), 7.5)", ([0.0] * n, pairs[0][1]), (pairs[0][1], [0.0] * n))
    addn("V(a).project(V(b))", *pairs[:3])
    addn("V(a).reflect(V(b))", *pairs[:3])
    addn("V(a).orthogonal()", *[(x,) for x, _ in pairs[:3]]) if n == 3 else None
    addn("V(a).slerp(V(b), c)", *[(x, y, f(rng.uniform(0, 1))) for x, y in pairs[:4]],
        ([0.0] * n, pairs[0][1], 0.5))
    addn("V(a).slerp(V(b), c, 9.0)", ([0.0] * n, pairs[0][1], 0.5))
    addn("V(a).to_2d()", pairs[0][:1])
    addn("V(a).to_3d()", pairs[0][:1])
    addn("V(a).to_4d()", pairs[0][:1])
    addn("V(a).resized(5)", pairs[0][:1])
    addn("v = V(a); v.resize_4d(); r = v", pairs[0][:1])
    addn("v = V(a); v.resize_2d(); r = v", pairs[0][:1])
    addn("V(a).to_tuple(2)", pairs[0][:1])
    addn("V(a).to_tuple()", pairs[0][:1])
    addn("v = V(a); v.negate(); r = v", pairs[0][:1])
    addn("v = V(a); v.zero(); r = v", pairs[0][:1])
    addn("V(a)==V(b)", pairs[0], (pairs[0][0], pairs[0][0]))
    addn("V(a)!=V(b)", pairs[0], (pairs[0][0], pairs[0][0]))
    addn("V(a)<V(b)", *pairs[:3])
    addn("V(a)>=V(b)", *pairs[:3], (pairs[0][0], pairs[0][0]))
    addn("V(a)[1]", pairs[0][:1])
    addn("V(a)[-1]", pairs[0][:1])
    addn("V(a)[1:]", pairs[0][:1])
    addn("V(a)[::-1]", pairs[0][:1])
    addn("V(a)[4]", pairs[0][:1])
    addn("v = V(a); v[0:2] = (7.0, 8.0); r = v", pairs[0][:1])
    addn("v = V(a); v[-1] = 9.0; r = v", pairs[0][:1])
    addn("v = V(a); v += V(b); r = v", pairs[0])
    addn("v = V(a); v -= V(b); r = v", pairs[0])
    addn("v = V(a); w = v; v *= 2.0; r = (v is w, v)", pairs[0])
    addn("v = V(a); v /= 4.0; r = v", pairs[0])
    addn("V(a).x", pairs[0][:1])
    addn("V(a).y", pairs[0][:1])
    addn("V(a).z", pairs[0][:1])
    addn("V(a).w", pairs[0][:1])
    addn("V(a).xy", pairs[0][:1])
    addn("V(a).yx", pairs[0][:1])
    addn("V(a).xyz", pairs[0][:1])
    addn("V(a).zyx", pairs[0][:1])
    addn("V(a).xxxx", pairs[0][:1])
    addn("V(a).wx", pairs[0][:1])
    addn("v = V(a); v.yx = (5.0, 6.0); r = v", pairs[0][:1])
    addn("v = V(a); v.xx = (5.0, 6.0); r = v", pairs[0][:1])
    addn("v = V(a); v.x = 5.0; r = v", pairs[0][:1])
    addn("tuple(V(a))", pairs[0][:1])
    addn("len(V(a))", pairs[0][:1])
flush()
add("V(a).cross(V(b))", *[(vec(), vec()) for _ in range(N)], ([1.0, 0, 0], [2.0, 0, 0]), ([1.0, 2.0, 3.0], [1.0, 2.0]))
add("V(a).cross(V(b))", *[(vec(2), vec(2)) for _ in range(4)])
add("V(a).angle_signed(V(b))", *[(vec(2), vec(2)) for _ in range(6)], ([1.0, 0.0], [-1.0, 0.0]), ([0.0, 0.0], [1.0, 0.0]))
add("V(a).angle_signed(V(b), 3.0)", ([0.0, 0.0], [1.0, 0.0]))
AX = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]
odd = AX + [[1.0, 1.0, 0], [0, 1.0, 1.0], [1.0, 0, 1.0], [1.0, 2.0, 3.0], [-3.0, 0.5, 0.25], [1e-4, 0, 1.0],
            [0.0, 1e-4, -1.0], [3.0, -2.0, 1.0], [0.0, 0.0, 0.0]] + [vec() for _ in range(6)]
add("V(a).orthogonal()", *[(x,) for x in odd])
add("V(a).rotation_difference(V(b))", *[(vec(), vec()) for _ in range(N)], *[(x, L(-np.array(x))) for x in odd],
    *[(x, x) for x in odd[:6]], ([0.0, 0, 0], [1.0, 0, 0]), ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]))
add("V(a).rotation_difference(V(b))", *[(x, L(np.array(x) + rng.normal(size=3) * 1e-1)) for x in odd[6:12]])
add("V(a).rotation_difference(V(b))", *[(x, L(-np.array(x) + rng.normal(size=3) * 3e-1)) for x in odd[6:12]])
TRACKS = ("X", "Y", "Z", "-X", "-Y", "-Z")
tq = [vec() for _ in range(4)] + AX + [[1.0, 1.0, 0.0], [0.0, 0.1, 1.0], [0.0, 0.0, 0.0], [0.1, 0.0, -1.0],
                                       [-0.1, 0.07, -1.0], [0.0, 0.0, 5.0], [0.0, -3.0, 0.0],
                                       # in a plane of an axis and world Z: exact half-turn twists, their way round
                                       [0.0, -3.0, 1.5], [0.0, 2.0, -0.5], [1.5, 0.0, -2.0], [-1.2, 0.0, 0.7],
                                       [-0.8, 0.0, -1.1], [0.0, 0.6, 0.9]]
for t in TRACKS:
    for u in ("X", "Y", "Z"):
        add(f"V(a).to_track_quat('{t}', '{u}')", *[(x,) for x in tq])
add("V(a).to_track_quat()", *[(x,) for x in tq[:6]])
for kind in ("E(b)", "Q(b)", "M(b)"):
    args = [(vec(), (vec() if kind == "E(b)" else quat() if kind == "Q(b)" else L(rot3()))) for _ in range(4)]
    add(f"v = V(a); v.rotate({kind}); r = v", *args)
add("v = V(a); v.rotate(M(b)); r = v", (vec(2), L(rotm(2, 0.7)[:2, :2])))
for kind in ("E(b)", "Q(b)", "M(b)"):              # rotations that are not unit: what each normalises
    big = (lambda: L(np.array(quat()) * 2.0)) if kind == "Q(b)" else (lambda: m3()) if kind == "M(b)" else vec
    add(f"v = V(a); v.rotate({kind}); r = v", *[(vec(), big()) for _ in range(2)])
    add(f"e = E(a); e.rotate({kind}); r = e", *[(vec(), big()) for _ in range(2)])
    add(f"q = Q(a); q.rotate({kind}); r = q", *[(quat(), big()) for _ in range(2)])
add("M.LocRotScale(a, Q(b), c)", (vec(), L(np.array(quat()) * 2.0), vec()))
add("V(a)+b", ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]))
add("b+V(a)", ([1.0, 2.0, 3.0], (1.0, 2.0, 3.0)))
add("V(a)+V(b)", ([1.0, 2.0, 3.0], [1.0, 2.0]))
add("V(a)*V(b)", ([1.0, 2.0, 3.0], [1.0, 2.0]))
add("V(a)*M()", ([1.0, 2.0, 3.0],))
add("V(a)*Q()", ([1.0, 2.0, 3.0],))
add("V(a)==a", ([1.0, 2.0, 3.0],))
add("V(a)==1", ([1.0, 2.0, 3.0],))
add("V(a)@V(b)", ([1.0, 2.0, 3.0], [1.0, 2.0]))
add("v = V(a).freeze(); r = (v.is_frozen, hash(v) == hash(V(a).freeze()))", ([1.0, 2.0, 3.0],))
add("v = V(a).freeze(); v.x = 2.0", ([1.0, 2.0, 3.0],))
add("v = V(a).freeze(); v += V(a)", ([1.0, 2.0, 3.0],))
add("v = V(a).freeze(); v.normalize()", ([1.0, 2.0, 3.0],))
add("hash(V(a))", ([1.0, 2.0, 3.0],))
add("v = V(a).freeze(); r = v.copy().is_frozen", ([1.0, 2.0, 3.0],))
add("V(a) in [V(a)]", ([1.0, 2.0, 3.0],))
add("2.0 in V(a)", ([1.0, 2.0, 3.0],))
add("V.Fill(a, 2.5)", (3,))
add("V.Range(1, 7, 2)", ())
add("V.Linspace(1.0, 2.0, 5)", ())
add("V.Repeat(V(a), 5)", ([1.0, 2.0],))

# Matrix ---------------------------------------------------------------------------------------------------------------
add("M()", ())
add("M(a)", ([[1.0, 2.0], [3.0, 4.0]],), ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],), ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],),
    ([[1.0] * 5] * 5,), ([[1.0]],), ([[1.0, 2.0], [3.0]],), ([1.0, 2.0, 3.0],), ([],))
add("M((V(a), V(b), V(a).cross(V(b))))", (vec(), vec()))
add("M.Identity(a)", (2,), (3,), (4,))
add("M.Translation(a)", (vec(),), (vec(2),), (vec(4),))
add("M.Diagonal(a)", (vec(2),), (vec(),), (vec(4),))
for size in (2, 3, 4):
    add(f"M.Rotation(a, {size})", (f(rng.normal()),))
    add(f"M.Rotation(a, {size}, b)", *[(f(rng.normal() * 2), ax) for ax in ("X", "Y", "Z")],
        *[(f(rng.normal() * 2), vec()) for _ in range(3)], (1.0, [0.0, 0.0, 0.0]), (1.0, "W"))
    add(f"M.Scale(a, {size})", (f(rng.normal()),))
    add(f"M.Scale(a, {size}, b)", *[(f(rng.normal()), vec(min(size, 3))) for _ in range(3)])
    add(f"M.OrthoProjection(a, {size})", *[(p,) for p in ("X", "Y", "XY", "XZ", "YZ")], (vec(min(size, 3)),))
add("M.Shear(a, 2, b)", ("X", 0.5), ("Y", -0.25))
add("M.Shear(a, 3, b)", ("XY", (0.5, 0.25)), ("XZ", (0.5, 0.25)), ("YZ", (0.5, 0.25)))
add("M.Shear(a, 4, b)", ("XY", (0.5, 0.25)), ("XZ", (-0.5, 0.25)), ("YZ", (0.5, 1.25)))
add("M.LocRotScale(a, Q(b), c)", *[(vec(), quat(), vec()) for _ in range(3)])
add("M.LocRotScale(a, E(b), c)", (vec(), vec(), vec()))
add("M.LocRotScale(a, M(b), c)", (vec(), m3(), vec()))
add("M.LocRotScale(None, None, c)", (None, None, vec()))
add("M.LocRotScale(a, None, None)", (vec(),))
for shp, gen in (((2, 2), None), ((3, 3), m3), ((4, 4), m4)):
    ms = [gen() if gen else L(rng.normal(size=shp)) for _ in range(6)] + \
         ([gen(neg=True) for _ in range(3)] if gen else [])
    n = shp[0]
    addn("M(a)@M(b)", *[(x, y) for x, y in zip(ms[:4], ms[1:5])])
    addn("M(a)@V(b)", *[(x, vec(n)) for x in ms[:2]])
    addn("V(b)@M(a)", *[(x, vec(n)) for x in ms[:2]])
    addn("M(a)*M(b)", (ms[0], ms[1]))
    addn("M(a)+M(b)", (ms[0], ms[1]))
    addn("M(a)-M(b)", (ms[0], ms[1]))
    addn("M(a)*b", (ms[0], 1.5))
    addn("b*M(a)", (ms[0], 1.5))
    addn("-M(a)", (ms[0],))
    addn("M(a)==M(b)", (ms[0], ms[1]), (ms[0], ms[0]))
    addn("M(a).inverted()", *[(x,) for x in ms[::2]])
    addn("m = M(a); m.invert(); r = m", (ms[0],))
    addn("M(a).inverted_safe()", *[(x,) for x in ms[:3]])
    addn("M(a).determinant()", *[(x,) for x in ms])
    addn("M(a).transposed()", (ms[0],))
    addn("m = M(a); m.transpose(); r = m", (ms[0],))
    addn("M(a).adjugated()", (ms[0],), (ms[1],))
    addn("M(a).normalized()", *[(x,) for x in ms[:4]])
    addn("M(a).to_2x2()", (ms[0],))
    addn("M(a).to_3x3()", (ms[0],))
    addn("M(a).to_4x4()", (ms[0],))
    addn("m = M(a); m.resize_4x4(); r = m", (ms[0],))
    addn("M(a).is_negative", *[(x,) for x in ms])
    addn("M(a).is_orthogonal", (ms[0],), (L(np.eye(n)),))
    addn("M(a).is_orthogonal_axis_vectors", (ms[0],), (L(np.eye(n)),))
    addn("M(a).is_identity", (ms[0],), (L(np.eye(n)),))
    addn("M(a).median_scale", (ms[0],), (ms[-1],))
    addn("m = M(a); m.identity(); r = m", (ms[0],))
    addn("m = M(a); m.zero(); r = m", (ms[0],))
    addn("M(a)[1]", (ms[0],))
    addn("M(a)[-1][0]", (ms[0],))
    addn("M(a)[0:2]", (ms[0],))
    addn("M(a).col[1]", (ms[0],))
    addn("M(a).row[1]", (ms[0],))
    addn("M(a).col[0:2]", (ms[0],))
    addn("len(M(a).col)", (ms[0],))
    addn("tuple(M(a).col[1])", (ms[0],))
    addn("m = M(a); m.col[1] = V(b); r = m", (ms[0], vec(n)))
    addn("m = M(a); m.row[0] = V(b); r = m", (ms[0], vec(n)))
    addn("m = M(a); m[0] = V(b); r = m", (ms[0], vec(n)))
    addn("m = M(a); m[0][1] = 5.0; r = m", (ms[0],))
    addn("m = M(a); m.col[0][1] = 5.0; r = m", (ms[0],))
    addn("m = M(a); c = m.col[0]; c *= 2.0; r = m", (ms[0],))
    addn("m = M(a); m @= M(b); r = m", (ms[0], ms[1]))
    addn("[list(x) for x in M(a)]", (ms[0],))
    addn("np.array(M(a)).tolist()", (ms[0],))
    if n >= 3:
        addn("M(a).to_quaternion()", *[(x,) for x in ms])
        addn("M(a).to_scale()", *[(x,) for x in ms])
        addn("M(a).to_euler()", *[(x,) for x in ms])
        for o in ORDERS:
            addn(f"M(a).to_euler('{o}')", *[(x,) for x in ms[:4]], (ms[-1],))
            addn(f"M(a).to_euler('{o}', E(b))", *[(x, L(rng.normal(size=3) * 4)) for x in ms[:4]])
    if n == 4:
        addn("M(a).decompose()", *[(x,) for x in ms])
        addn("M(a).translation", (ms[0],))
        addn("M(a).to_translation()", (ms[0],))
        addn("m = M(a); m.translation = b; r = m", (ms[0], vec()))
        addn("m = M(a); t = m.translation; m[0][3] = 5.0; r = t", (ms[0],))
        addn("m = M(a); t = m.translation; t.x = 7.0; r = m", (ms[0],))
        addn("m = M(a); m.translation += V(b); r = m", (ms[0], vec()))
        addn("M(a)@V(b)", *[(x, vec()) for x in ms[:4]])
        addn("V(b)@M(a)", *[(x, vec()) for x in ms[:2]])
        proj = L(np.array(ms[0]) + np.array([[0, 0, 0, 0]] * 3 + [[0.3, -0.2, 0.1, 0.5]]))
        addn("M(a)@V(b)", (proj, vec()), (proj, vec(4)))
        addn("M(a).translation", (L(np.eye(3)),))
flush()
add("M(a)@M(b)", (m3(), m4()))
add("M(a)@V(b)", (m3(), vec(2)), (m3(), vec(4)), (L(np.eye(2)), vec()))
add("M(a)@V(b)", ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [1.0, 2.0]), ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0, 3.0]))
add("M(a)@M(b)", ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
add("M(a).transposed()", ([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],))
add("M(a)/2.0", (m3(),))
add("M(a)@Q()", (m3(),))
add("M(a)@b", (m3(), [1.0, 2.0, 3.0]))
add("m = M(a).freeze(); m[0][0] = 3.0", (m3(),))
add("m = M(a).freeze(); r = (m.is_frozen, m.col[0].is_frozen)", (m3(),))
add("m = M(a).freeze(); r = m.col[0]", (m3(),))
add("m = M(a).freeze(); r = m[0].is_frozen", (m3(),))
add("m = M(a).freeze(); r = m.copy().is_frozen", (m3(),))
add("m = M(a); r = (m.is_frozen, m.is_wrapped, m[0].is_wrapped, m.col[0].owner is m, m.translation.owner is m)", (m4(),))
add("m = M(); m.translation.resize_4d()", ())
add("m = M(); m.translation.freeze()", ())
# singular and awkward
sing3 = [[[0.0] * 3] * 3, [[1.0, 0, 0], [0, 0, 0], [0, 0, 1.0]], [[1.0, 2, 3], [4, 5, 6], [7, 8, 9]],
         [[1.0, 2, 3], [2, 4, 6], [1, 1, 1]], [[2.0, 0, 0], [0, 1e-4, 0], [0, 0, 3]], [[1e-9, 0, 0], [0, 1, 0], [0, 0, 1]],
         [[1e-30, 0, 0], [0, 1e-30, 0], [0, 0, 1e-30]], L(np.diag([1e-3, 1e-3, 1e-3])),
         [[0.0, 0, 0], [0, 0, 0], [0, 0, 5.0]]]
sing4 = [L(np.pad(np.array(s), ((0, 1), (0, 1)))) for s in sing3[:4]] + \
        [L(np.block([[np.array(s), np.ones((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])) for s in sing3]
add("M(a).inverted()", *[(s,) for s in sing3 + sing4])
add("M(a).inverted(None)", (sing3[0],))
add("M(a).inverted(M.Identity(3)*2)", (sing3[0],))
# (an exactly singular matrix's 32-bit rounding decides Blender's answer there: only the clear cases are kept)
add("M(a).inverted_safe()", *[(s,) for s in sing3 + sing4[4:]])
add("m = M(a); m.invert_safe(); r = m", (sing3[1],))
add("M(a).determinant()", *[(s,) for s in sing3 + sing4])
add("M(a).normalized()", *[(s,) for s in sing3 + sing4[:4]])
add("M(a).decompose()", *[(s,) for s in sing4[4:] if np.linalg.matrix_rank(np.array(s)[:3, :3]) != 2],
    (L(np.diag([-1.0, -1, -1, 1])),), (L(np.diag([2.0, 3, -1, 1])),))
add("M(a).to_scale()", *[(s,) for s in sing3 if np.linalg.matrix_rank(np.array(s)) != 2],
    (L(np.diag([-1.0, -1, -1])),), (L(np.diag([-1.0, 2, 3])),))
add("M(a).to_quaternion()", *[(s,) for s in sing3 if np.linalg.matrix_rank(np.array(s)) != 2])
# 180 degree turns, axis matrices, the quaternion's sign
turns = [L(rotm(i, math.pi)) for i in range(3)] + \
        [L(rotm(i, a)) for i in range(3) for a in (PI2, -PI2, 3.0, -3.0, 3.1415, -3.1415)] + \
        [L(2 * np.outer(u, u) - np.eye(3)) for u in [np.array(v) / np.linalg.norm(v) for v in
                                                    ([1.0, 1, 0], [1.0, 0, 1], [0, 1.0, 1], [1.0, 1, 1],
                                                     [1.0, -2, 3], [-3.0, 1, 2])]] + \
        [L(np.diag(d)) for d in ([-1.0, -1, 1], [-1.0, 1, -1], [1.0, -1, -1], [-1.0, -1, -1], [1.0, 1, -1])]
add("M(a).to_quaternion()", *[(x,) for x in turns[::2]])
# sheared and singular-ish: which formula and which branch
shear = []
for _ in range(14):
    m = rot3() @ (np.eye(3) + np.triu(rng.normal(size=(3, 3)) * 0.6, 1)) * rng.uniform(0.5, 2, size=3)
    shear.append(L(m))
for ang in (math.pi - 1e-4, math.pi - 1e-3, math.pi - 1e-2, math.pi - 0.1, math.pi - 0.5, 2.0):
    for _ in range(2):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        shear.append(L(Matrix.Rotation(ang, 3, Vector(ax.tolist()))))
add("M(a).to_quaternion()", *[(x,) for x in shear], *[(L(-np.array(x)),) for x in shear[:6]])
add("M(a).to_euler('XYZ')", *[(x,) for x in shear[:12]])
add("M(a).to_euler('ZXY')", *[(x,) for x in shear[12:24]])
for o in ORDERS:
    add(f"M(a).to_euler('{o}')", *[(x,) for x in turns[::3]])
# gimbal poles of each order, and near them
for o in ORDERS:
    pole = []
    for mid in (PI2, -PI2, PI2 - 1e-6, PI2 - 1e-5, -PI2 + 3e-5, PI2 - 1e-4, -PI2 + 3e-4, PI2 - 1e-3, PI2 - 3e-3):
        for _ in range(1):
            a, c = rng.uniform(-3, 3, size=2)
            pole.append(L(euler_m(o, (a, mid, c))))
    add(f"M(a).to_euler('{o}')", *[(x,) for x in pole])
    add(f"M(a).to_euler('{o}', E(b))", *[(x, L(rng.normal(size=3) * 3)) for x in pole[:4]])
    add(f"M(a).to_quaternion()", *[(x,) for x in pole[:3]])
# compat: many near and far references
for o in ORDERS:
    rows = []
    for _ in range(5):
        e = rng.uniform(-math.pi, math.pi, size=3)
        ref = e + rng.choice([-2, -1, 0, 1, 2], size=3) * 2 * math.pi + rng.normal(size=3) * rng.choice([0.1, 1.0, 3.0])
        rows.append((L(euler_m(o, e)), L(ref)))
    add(f"M(a).to_euler('{o}', E(b))", *rows)
    add(f"Q(a).to_euler('{o}', E(b))", *[(quat(), L(rng.normal(size=3) * 5)) for _ in range(4)])

# Quaternion -----------------------------------------------------------------------------------------------------------
qs = [quat() for _ in range(8)]
qn = [L(np.array(q) * rng.uniform(0.3, 3)) for q in qs[:4]]
add("Q()", ())
add("Q(a)", (qs[0],), ([1.0, 0.5, 0.0],), ([0.0, 0.0, 0.0],), ([1.0, 2.0],), ([1.0, 2.0, 3.0, 4.0, 5.0],))
add("Q(a, b)", *[(vec(), f(rng.normal() * 3)) for _ in range(6)], ([0.0, 0.0, 0.0], 1.0), ([1.0, 0.0, 0.0], 0.0),
    ([0.0, 2.0, 0.0], 7.0), ([1.0, 2.0, 3.0, 4.0], 1.0))
add("Q(np.array(a))", (qs[1],))
add("Q(Q(a))", (qs[1],))
add("Q(a)@Q(b)", *zip(qs + qn, (qs + qn)[1:]))
add("Q(a)@V(b)", *[(q, vec()) for q in qs[:4] + qn])
add("Q(a)@V(b)", (qs[0], vec(2)), (qs[0], vec(4)))
add("Q(a)*Q(b)", (qs[0], qs[1]))
add("Q(a)*b", (qs[0], 1.5))
add("b*Q(a)", (qs[0], 1.5))
add("Q(a)+Q(b)", (qs[0], qs[1]))
add("Q(a)-Q(b)", (qs[0], qs[1]))
add("-Q(a)", (qs[0],))
add("Q(a)==Q(b)", (qs[0], qs[1]), (qs[0], qs[0]))
add("Q(a)[1:3]", (qs[0],))
add("Q(a)[0]", (qs[0],))
add("Q(a).w", (qs[0],))
add("Q(a).z", (qs[0],))
add("q = Q(a); q.x = 5.0; r = q", (qs[0],))
add("Q(a).angle", *[(q,) for q in qs + qn], ([-1.0, 0, 0, 0],), ([0.0, 0, 0, 1.0],), ([0.0, 0, 0, 0],),
    ([1.0, 0.2, 0, 0],))
add("Q(a).axis", *[(q,) for q in qs[:4] + qn[:2]], ([1.0, 0, 0, 0],), ([0.0, 0, 0, 0],), ([-1.0, 0, 0, 0],),
    ([1.0, 0.5, 0, 0],), ([0.0, 0.0, 0.0, 2.0],))
add("q = Q(a); q.angle = b; r = q", *[(q, f(rng.normal() * 2)) for q in qs[:2] + qn[:2]], ([1.0, 0, 0, 0], 1.0))
add("q = Q(a); q.axis = b; r = q", *[(q, vec()) for q in qs[:2] + qn[:2]], (qs[0], [0.0, 0, 0]))
add("Q(a).magnitude", (qn[0],))
add("Q(a).normalized()", (qn[0],), ([0.0, 0, 0, 0],), ([1e-30, 0, 0, 0],), ([0.0, 0, 0, 1e-15],))
add("q = Q(a); q.normalize(); r = q", (qn[1],))
add("Q(a).inverted()", (qs[0],), (qn[0],), ([0.0, 0, 0, 0],))
add("q = Q(a); q.invert(); r = q", (qn[1],))
add("Q(a).conjugated()", (qn[0],))
add("q = Q(a); q.conjugate(); r = q", (qn[0],))
add("q = Q(a); q.negate(); r = q", (qn[0],))
add("q = Q(a); q.identity(); r = q", (qn[0],))
add("Q(a).dot(Q(b))", (qn[0], qn[1]))
add("Q(a).cross(Q(b))", (qn[0], qn[1]))
add("Q(a).copy()", (qn[0],))
add("Q(a).to_matrix()", *[(q,) for q in qs[:3] + qn], ([0.0, 0, 0, 0],))
add("Q(a).to_euler()", *[(q,) for q in qs + qn])
for o in ORDERS:
    add(f"Q(a).to_euler('{o}')", *[(q,) for q in qs[:4] + qn[:2]],
        *[(L(np.array(q) * -1),) for q in qs[:2]],
        *[(L(list(Matrix(L(euler_m(o, (0.3, m, -1.2)))).to_quaternion())),) for m in (PI2, -PI2)])
add("Q(a).to_axis_angle()", *[(q,) for q in qs[:3] + qn[:2]], ([1.0, 0, 0, 0],), ([-1.0, 0, 0, 0],), ([0.0, 0, 0, 0],),
    ([0.0, 1.0, 0, 0],))
add("Q(a).to_exponential_map()", *[(q,) for q in qs[:3] + qn[:2]], ([1.0, 0, 0, 0],), ([-1.0, 0, 0, 0],),
    ([-0.5, 0.5, 0.5, 0.5],))
add("Q(a).to_swing_twist(b)", *[(q, ax) for q in qs[:3] + qn[:1] for ax in ("X", "Y", "Z")],
    ([0.0, 1.0, 0.0, 0.0], "Y"), ([0.0, 0.0, 1.0, 0.0], "Y"), ([-0.5, 0.5, 0.5, 0.5], "X"))
add("Q(a).rotation_difference(Q(b))", *zip(qs + qn, (qs + qn)[1:]), (qs[0], qs[0]),
    (qs[0], L(-np.array(qs[0]))))
add("q = Q(a); q.make_compatible(Q(b)); r = q", *zip(qs[:6], qs[1:7]), (qs[0], L(-np.array(qs[0]))))
add("q = Q(a); q.rotate(Q(b)); r = q", *zip(qs[:3], qs[1:4]))
add("q = Q(a); q.rotate(E(b)); r = q", (qs[0], vec()))
add("q = Q(a); q.rotate(M(b)); r = q", (qs[0], L(rot3())), (qn[0], m3()))
sl = [(q1, q2, f(rng.uniform(0, 1))) for q1, q2 in zip(qs, qs[1:])]
near = [(q, L(np.array(q) + rng.normal(size=4) * eps), 0.4) for q in qs[:2] for eps in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)]
add("Q(a).slerp(Q(b), c)", *sl, *[(a_, L(-np.array(b_)), c_) for a_, b_, c_ in sl[:4]],
    *[(a_, b_, f(rng.uniform(-1, 2))) for a_, b_, _ in sl[:4]], *near, (qs[0], qs[0], 0.5),
    (qs[0], L(-np.array(qs[0])), 0.5), (qn[0], qn[1], 0.3), (qn[0], L(-np.array(qn[0]) * 0.7), 0.3),
    ([1.0, 0, 0, 0], [0.0, 1.0, 0, 0], 0.5), ([1.0, 0, 0, 0], [0.0, 0.0, 0, 0], 0.5))
add("Q().slerp(Q(a), b)", *[(q, f(rng.uniform(0, 2))) for q in qs[:4]], (L(-np.array(qs[0])), 0.3))
add("Q(a).freeze().is_frozen", (qs[0],))
add("q = Q(a).freeze(); q.w = 1.0", (qs[0],))

# Euler ----------------------------------------------------------------------------------------------------------------
add("E()", ())
add("E(a)", ([0.1, 0.2, 0.3],), ([0.1, 0.2],), ([0.1, 0.2, 0.3, 0.4],))
add("E(a, b)", *[([0.1, 0.2, 0.3], o) for o in ORDERS], ([0.1, 0.2, 0.3], "XYX"), ([0.1, 0.2, 0.3], "xyz"))
add("E(a, b).order", ([0.1, 0.2, 0.3], "ZXY"))
add("e = E(a); e.order = b; r = e", ([0.1, 0.2, 0.3], "YZX"), ([0.1, 0.2, 0.3], "ABC"))
add("E(a)*2", ([0.1, 0.2, 0.3],))
add("E(a)+E(a)", ([0.1, 0.2, 0.3],))
add("-E(a)", ([0.1, 0.2, 0.3],))
add("E(a)==E(b)", ([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]), ([0.1, 0.2, 0.3], [0.1, 0.2, 0.4]))
add("E(a, 'XYZ')==E(a, 'ZXY')", ([0.1, 0.2, 0.3],))
add("E(a)[0:2]", ([0.1, 0.2, 0.3],))
add("E(a)[2]", ([0.1, 0.2, 0.3],))
add("E(a).z", ([0.1, 0.2, 0.3],))
add("e = E(a); e[1] = 5.0; e.x = 4.0; r = e", ([0.1, 0.2, 0.3],))
add("e = E(a); e.zero(); r = e", ([0.1, 0.2, 0.3],))
add("E(a).copy()", ([0.1, 0.2, 0.3],))
add("E(a).freeze().is_frozen", ([0.1, 0.2, 0.3],))
add("e = E(a).freeze(); e.x = 1.0", ([0.1, 0.2, 0.3],))
es = [L(rng.uniform(-4, 4, size=3)) for _ in range(6)] + [[0.0, PI2, 0.0], [1.0, -PI2, 2.0], [math.pi, 0, math.pi]]
for o in ORDERS:
    add(f"E(a, '{o}').to_matrix()", *[(e,) for e in es])
    add(f"E(a, '{o}').to_quaternion()", *[(e,) for e in es])
    add(f"e = E(a, '{o}'); e.make_compatible(E(b)); r = e",
        *[(L(rng.uniform(-math.pi, math.pi, size=3)), L(rng.normal(size=3) * s)) for s in (0.5, 3, 8, 20)])
    add(f"e = E(a, '{o}'); e.rotate_axis(b, c); r = e", *[(es[i], ax, f(rng.normal())) for i, ax in enumerate("XYZ")])
    add(f"e = E(a, '{o}'); e.rotate(Q(b)); r = e", (es[0], quat()), (es[1], quat()))
    add(f"e = E(a, '{o}'); e.rotate(M(b)); r = e", (es[0], L(rot3())))
    add(f"e = E(a, '{o}'); e.rotate(E(b)); r = e", (es[0], vec()))
mc = []
for _ in range(10):
    a_ = rng.uniform(-math.pi, math.pi, size=3)
    mc.append((L(a_), L(a_ + rng.choice([-1, 0, 1], size=3) * math.pi + rng.normal(size=3) * 0.3
                       + rng.choice([-2, 0, 2], size=3) * math.pi)))
add("e = E(a); e.make_compatible(E(b)); r = e", *mc)
mc2 = []
for d in (3.0, 3.2, 4.0, 5.05, 5.15, 6.3, 9.5):
    for s in (1, -1):
        mc2.append(([0.0, 0.0, 0.0], [s * d, 0.0, 0.0]))
        mc2.append(([0.5, -0.25, 1.0], [0.5 + s * d, -0.25 + s * d, 1.0 - s * d]))
add("e = E(a); e.make_compatible(E(b)); r = e", *mc2)

# BVHTree --------------------------------------------------------------------------------------------------------------
grid = []
for i in range(4):
    for j in range(4):
        grid.append([i * 0.5, j * 0.5, float(np.float32(0.2 * math.sin(i + 2 * j)))])
quads = [[i * 4 + j, (i + 1) * 4 + j, (i + 1) * 4 + j + 1, i * 4 + j + 1] for i in range(3) for j in range(3)]
grid = L(grid)
soup_v = L(rng.normal(size=(30, 3)))
soup_f = [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(10)]
ngon_v = L([[math.cos(t), math.sin(t), 0.1 * math.cos(3 * t)] for t in np.linspace(0, 2 * math.pi, 7)[:-1]]
           + [[2.5, 0, 0], [3.5, 0, 0.3], [3.5, 1, 0], [2.5, 1, 0.3]])
ngon_f = [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9]]
meshes = {"grid": (grid, quads), "soup": (soup_v, soup_f), "ngon": (ngon_v, ngon_f)}
NS["MESH"] = meshes
pts = {"grid": L(rng.uniform([-0.3, -0.3, -0.6], [1.8, 1.8, 0.8], size=(8, 3))) + [[0.5, 0.5, 1.0], [0.75, 0.25, 0.5]],
       "soup": L(rng.normal(size=(8, 3))),
       "ngon": L(rng.uniform([-1.2, -1.2, -0.5], [3.8, 1.2, 0.5], size=(8, 3))) + [[0.0, 0.0, 0.5], [3.0, 0.5, 0.5]]}
for name in meshes:
    add(f"t = BVHTree.FromPolygons(*MESH['{name}']); r = NEAR(t, a)", *[(p,) for p in pts[name]])
    add(f"t = BVHTree.FromPolygons(*MESH['{name}']); r = NEAR(t, a, b)", *[(p, 0.2) for p in pts[name][:6]])
    dirs = [L(rng.normal(size=3)) for _ in pts[name]]
    add(f"t = BVHTree.FromPolygons(*MESH['{name}']); r = t.ray_cast(a, b)",
        *[(p, d) for p, d in zip(pts[name][:6], dirs)],
        *[(p, [0.0, 0.0, -1.0]) for p in pts[name][-6:]], *[(p, [0.0, 0.0, 2.5]) for p in pts[name][:3]])
    add(f"t = BVHTree.FromPolygons(*MESH['{name}']); r = t.ray_cast(a, b, c)",
        *[(p, [0.0, 0.0, -1.0], 0.3) for p in pts[name][:6]])
    add(f"t = BVHTree.FromPolygons(*MESH['{name}']); r = sorted(t.find_nearest_range(a, b), "
        f"key=lambda h: (h[2], round(h[3], 5)))",
        *[(p, 0.6) for p in pts[name][:4]])
add("t = BVHTree.FromPolygons(*MESH['grid'], all_triangles=False); r = NEAR(t, a)", ([0.25, 0.25, 0.5],))
add("t = BVHTree.FromPolygons(a, b, all_triangles=True); r = NEAR(t, c)",
    *[(soup_v, soup_f, p) for p in pts["soup"][:4]])
add("t = BVHTree.FromPolygons(MESH['grid'][0], MESH['grid'][1]); r = t.ray_cast(a, b)",
    ([0.5, 0.5, 1.0], [0.0, 0.0, -1.0]), ([0.5, 0.5, -1.0], [0.0, 0.0, 1.0]), ([0.25, 0.25, 0.0], [0.0, 0.0, -1.0]),
    ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]), ([0.5, 0.25, 1.0], [0.0, 0.0, -1.0]), ([0.5, 0.5, 1.0], [0.0, 0.0, 0.0]))
add("t = BVHTree.FromPolygons(MESH['grid'][0], MESH['grid'][1]); r = NEAR(t, a)",
    ([0.5, 0.5, 1.0],), ([0.5, 0.25, 1.0],), ([0.0, 0.0, 1.0],), ([-1.0, -1.0, 0.0],), ([0.75, 0.75, 0.0],))
# Blender's own triangulation of a quad and its polygon normal
add("t = BVHTree.FromPolygons(a, [[0, 1, 2, 3]]); r = [t.ray_cast(p, (0.0, 0.0, -1.0)) for p in b]",
    ([[0.0, 0, 0], [1.0, 0, 0.5], [1.0, 1, 0], [0.0, 1, 0.5]], [[0.3, 0.6, 2.0], [0.6, 0.3, 2.0], [0.2, 0.2, 2.0]]),
    ([[0.0, 0, 0.5], [1.0, 0, 0], [1.0, 1, 0.5], [0.0, 1, 0]], [[0.3, 0.6, 2.0], [0.6, 0.3, 2.0], [0.2, 0.2, 2.0]]),
    ([[0.0, 0, 0], [2.0, 0, 0], [0.4, 0.4, 0], [0.0, 2, 0]], [[0.3, 0.6, 2.0], [1.0, 0.3, 2.0], [0.6, 0.6, 2.0]]))

# KDTree ---------------------------------------------------------------------------------------------------------------
kp = L(rng.normal(size=(40, 3)))
NS["KP"] = kp
mk = "k = KDTree(len({0})); [k.insert(p, i) for i, p in enumerate({0})]; k.balance(); "
kq = L(rng.normal(size=(8, 3)))
add(mk.format("KP") + "r = k.find(a)", *[(q,) for q in kq])
add(mk.format("KP") + "r = k.find_n(a, b)", *[(q, n) for q, n in zip(kq, (1, 3, 5, 3, 0, 12, 2, 3))])
add(mk.format("KP") + "r = k.find_range(a, b)", *[(q, 0.8) for q in kq[:4]], (kq[0], 0.0))
add(mk.format("KP") + "r = k.find(a, filter=lambda i: i % 2 == 1)", *[(q,) for q in kq[:4]])
add("k = KDTree(3); k.insert((0.0, 0.0, 0.0), 0); r = k.find((1.0, 0.0, 0.0))", ())
add("k = KDTree(1); k.insert((0.0, 0.0, 0.0), 0); k.insert((1.0, 0.0, 0.0), 1)", ())
add("k = KDTree(2); k.insert((0.0, 0.0, 0.0), 5); k.insert((1.0, 0.0, 0.0), 9); k.balance(); r = k.find((0.9, 0.0, 0.0))",
    ())
add("k = KDTree(0); k.balance(); r = k.find((0.9, 0.0, 0.0))", ())
add("k = KDTree(0); k.balance(); r = k.find_n((0.9, 0.0, 0.0), 2)", ())

# the batched 32-bit forms (bit for bit) -------------------------------------------------------------------------------


def f32(x):
    """32-bit values as the shortest text that reads back to the same 32-bit value."""
    a = np.asarray(x, np.float32)
    return np.array([float(str(v)) for v in a.ravel()]).reshape(a.shape).tolist()


mv = [(np.float32(np.array(m4())) * np.float32(rng.uniform(0.1, 30)), np.float32(rng.normal(size=3) * 10))
      for _ in range(24)]
mm = [(np.float32(np.array(m4())), np.float32(np.array(m4()))) for _ in range(12)]
nm = [np.float32(rng.normal(size=(3, 3)) * rng.uniform(1e-3, 100)) for _ in range(12)] + \
     [np.float32(np.diag([1e-17, 1e-20, 0.0])), np.float32(np.diag([2e-19, 1e-19, 5e-19]))]
F32 = {
    "matvec": [[f32(m), f32(v), f32(Matrix(m.tolist()) @ Vector(v.tolist()))] for m, v in mv],
    "matmul": [[f32(a), f32(b), f32(Matrix(a.tolist()) @ Matrix(b.tolist()))] for a, b in mm],
    "normalized3": [[f32(m), f32(Matrix(m.tolist()).normalized())] for m in nm],
}

out = sys.argv[sys.argv.index("--") + 1]
with gzip.open(out, "wt") as fh:
    fh.write('{"cases": [\n')
    fh.write(",\n".join(json.dumps(c, separators=(",", ":")) for c in CASES))
    fh.write('\n],\n"ns": ')
    fh.write(json.dumps({k: NS[k] for k in ("MESH", "KP")}, separators=(",", ":")))
    fh.write(',\n"prelude": ' + json.dumps(PRELUDE))
    fh.write(',\n"f32": ')
    fh.write(json.dumps(F32, separators=(",", ":")))
    fh.write("}\n")
print(f"{sum(len(c['n']) for c in CASES)} cases in {len(CASES)} snippets -> {out}")
