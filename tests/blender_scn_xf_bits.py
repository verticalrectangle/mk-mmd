"""Records mathutils' 32-bit results, to the bit, for the operations native `xf` must reproduce exactly
(tests/test_scn_xf_bits.py replays them):

    ~/mk-scratch/native/bin/bl -b --factory-startup --python tests/blender_scn_xf_bits.py -- tests/data/scn_xf_bits.json.gz

Seeded. Every float is written as the shortest text that reads back to the same 32-bit value. An operation's entry is
{"op": name, "family": family, "in": [...], "out": ...}, grouped per (op, family) as lists to stay small."""
import gzip
import json
import math
import sys

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

rng = np.random.default_rng(29)


def t(x):
    """Shortest exact text of 32-bit values, nested lists."""
    a = np.asarray(x, np.float32)
    return np.array([float(str(v)) for v in a.ravel()]).reshape(a.shape).tolist()


def rot3():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return np.array(Quaternion(q.tolist()).to_matrix())


def m4(kind):
    m = np.eye(4)
    if kind == "rigid":
        m[:3, :3] = rot3()
        m[:3, 3] = rng.normal(size=3) * 2
    elif kind == "scaled":
        m[:3, :3] = rot3() * np.exp(rng.uniform(np.log(0.01), np.log(100), size=3))
        m[:3, 3] = rng.normal(size=3) * 3
    elif kind == "sheared":
        m[:3, :3] = rot3() @ (np.eye(3) + np.triu(rng.normal(size=(3, 3)), 1)) * rng.uniform(0.3, 3, size=3)
        m[:3, 3] = rng.normal(size=3) * 3
    elif kind == "near_singular":
        m[:3, :3] = rot3() * np.array([1.0, rng.uniform(0.5, 2), 10 ** rng.uniform(-5, -3)])[rng.permutation(3)]
        m[:3, 3] = rng.normal(size=3)
    elif kind == "far":
        m[:3, :3] = rot3() * rng.uniform(0.5, 2, size=3)
        m[:3, 3] = rng.uniform(-400, 400, size=3)
    elif kind == "projective":
        m[:3, :3] = rot3() * rng.uniform(0.5, 2, size=3)
        m[:3, 3] = rng.normal(size=3) * 3
        m[3] = np.append(rng.normal(size=3) * 0.2, rng.uniform(0.5, 1.5))
    elif kind == "random":
        m = rng.normal(size=(4, 4))
    return np.float32(m)


FAM4 = ("rigid", "scaled", "sheared", "near_singular", "far", "projective", "random")
OUT = []


def record(op, family, ins, fn):
    rows = []
    for x in ins:
        try:
            r = fn(*x)
            r = t(np.array(r if not isinstance(r, (int, float)) else [r], dtype=np.float64))
        except Exception as e:                                                       # noqa: BLE001 - recorded
            r = type(e).__name__
        rows.append([t(np.asarray(a, np.float64)) if not isinstance(a, str) else a for a in x] + [r])
    OUT.append({"op": op, "family": family, "rows": rows})


M = lambda a: Matrix(np.asarray(a, np.float64).tolist())                                 # noqa: E731
V = lambda a: Vector(np.asarray(a, np.float64).tolist())                                 # noqa: E731
Q = lambda a: Quaternion(np.asarray(a, np.float64).tolist())                             # noqa: E731

n = 18
for fam in FAM4:
    ms = [m4(fam) for _ in range(n)]
    record("inverted4", fam, [(m,) for m in ms], lambda m: list(M(m).inverted()))
    record("inverted_safe4", fam, [(m,) for m in ms[:8]], lambda m: list(M(m).inverted_safe()))
    m3s = [m[:3, :3] for m in ms]
    record("inverted3", fam, [(m,) for m in m3s], lambda m: list(M(m).inverted()))
    record("matmul4", fam, [(a, b) for a, b in zip(ms, ms[1:] + ms[:1])], lambda a, b: list(M(a) @ M(b)))
    vs = [np.float32(rng.normal(size=3) * 3) for _ in ms]
    record("matvec4", fam, list(zip(ms, vs)), lambda a, v: list(M(a) @ V(v)))
    record("matmul3", fam, [(a, b) for a, b in zip(m3s, m3s[1:] + m3s[:1])], lambda a, b: list(M(a) @ M(b)))
    record("matvec3", fam, list(zip(m3s, vs)), lambda a, v: list(M(a) @ V(v)))
    record("to_quaternion", fam, [(m,) for m in m3s[:8]], lambda m: list(M(m).to_quaternion()))
    record("to_euler", fam, [(m,) for m in m3s[:8]], lambda m: list(M(m).to_euler()))
    record("decompose", fam, [(m,) for m in ms[:6]],
           lambda m: [x for part in M(m).decompose() for x in part])
qs = [np.float32(rng.normal(size=4)) for _ in range(40)]
qu = [np.float32(q / np.linalg.norm(q)) for q in qs]
vs = [np.float32(rng.normal(size=3) * 2) for _ in range(40)]
record("quat_mul", "unit", list(zip(qu, qu[1:])), lambda a, b: list(Q(a) @ Q(b)))
record("quat_vec", "unit", list(zip(qu, vs)), lambda a, v: list(Q(a) @ V(v)))
record("quat_to_matrix", "unit", [(q,) for q in qu], lambda q: list(Q(q).to_matrix()))
record("quat_to_matrix", "any", [(q,) for q in qs], lambda q: list(Q(q).to_matrix()))
record("quat_normalized", "any", [(q,) for q in qs], lambda q: list(Q(q).normalized()))
record("quat_inverted", "any", [(q,) for q in qs], lambda q: list(Q(q).inverted()))
record("quat_slerp", "unit", [(a, b, np.float32([rng.uniform()])) for a, b in zip(qu, qu[1:])],
       lambda a, b, f: list(Q(a).slerp(Q(b), float(f[0]))))
record("quat_to_euler", "unit", [(q,) for q in qu], lambda q: list(Q(q).to_euler()))
record("vec_length", "any", [(v,) for v in vs], lambda v: V(v).length)
record("vec_normalized", "any", [(v,) for v in vs], lambda v: list(V(v).normalized()))
record("vec_dot", "any", list(zip(vs, vs[1:])), lambda a, b: V(a).dot(V(b)))
record("vec_cross", "any", list(zip(vs, vs[1:])), lambda a, b: list(V(a).cross(V(b))))
record("vec_add", "any", list(zip(vs, vs[1:])), lambda a, b: list(V(a) + V(b)))
record("vec_lerp", "any", [(a, b, np.float32([rng.uniform()])) for a, b in zip(vs, vs[1:])],
       lambda a, b, f: list(V(a).lerp(V(b), float(f[0]))))
record("vec_scale", "any", [(a, np.float32([rng.normal()])) for a in vs], lambda a, f: list(V(a) * float(f[0])))
record("euler_to_matrix", "XYZ", [(np.float32(rng.uniform(-4, 4, 3)),) for _ in range(40)],
       lambda e: list(Euler(e.tolist()).to_matrix()))
record("euler_to_quaternion", "XYZ", [(np.float32(rng.uniform(-4, 4, 3)),) for _ in range(40)],
       lambda e: list(Euler(e.tolist()).to_quaternion()))
record("translation", "any", [(v,) for v in vs[:20]], lambda v: list(Matrix.Translation(V(v))))
record("rotation", "any", [(np.float32([rng.uniform(-4, 4)]), v) for v in vs[:20]],
       lambda a, v: list(Matrix.Rotation(float(a[0]), 4, V(v))))
record("track_quat", "-Z,Y", [(v,) for v in vs[:30]], lambda v: list(V(v).to_track_quat("-Z", "Y")))
record("rotation_difference", "any", list(zip(vs[:30], vs[1:31])), lambda a, b: list(V(a).rotation_difference(V(b))))

# --- families added by XfKeep (after the ones above, so their rows stay as recorded) ---
ORDERS = ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")


def _compat(e, old):
    e.make_compatible(old)
    return e


for o in ORDERS:
    es = rng.uniform(-4, 4, (24, 3))
    es[:4, 1] = np.pi / 2 * rng.choice([-1, 1], 4) + rng.normal(size=4) * 1e-4        # near the gimbal line
    ms = [np.array(Euler(e.tolist(), o).to_matrix()) * np.exp(rng.uniform(-1, 1, 3)) for e in es]
    old = np.float32(es + rng.integers(-2, 3, (24, 3)) * 2 * np.pi + rng.normal(size=(24, 3)) * 0.5)
    record("to_euler_o", o, [(m,) for m in ms], lambda m: list(M(m).to_euler(o)))
    record("to_euler_c", o, list(zip(ms, old)), lambda m, c: list(M(m).to_euler(o, Euler(c.tolist(), o))))
    qe = [np.array(Euler(e.tolist(), o).to_quaternion()) for e in es[:16]]
    record("quat_to_euler_c", o, list(zip(qe, old[:16])), lambda q, c: list(Q(q).to_euler(o, Euler(c.tolist(), o))))
    record("euler_compat", o, list(zip(np.float32(es[:16]), old[:16])),
           lambda e, c: list(_compat(Euler(e.tolist(), o), Euler(c.tolist(), o))))
axs = [np.float32(rng.normal(size=3) * np.exp(rng.uniform(-2, 2))) for _ in range(30)]
record("quat_axis_angle", "small", [(a, np.float32([rng.uniform(-4, 4)])) for a in axs],
       lambda a, t: list(Quaternion(V(a), float(t[0]))))
record("quat_axis_angle", "large", [(a, np.float32([rng.uniform(-700, 700)])) for a in axs],
       lambda a, t: list(Quaternion(V(a), float(t[0]))))
record("mat_normalized", "4x4", [(m4(k),) for k in FAM4 for _ in range(4)], lambda m: list(M(m).normalized()))
record("vec_normalized", "2d", [(np.float32(rng.normal(size=2) * 3),) for _ in range(20)], lambda v: list(V(v).normalized()))
record("vec_normalized", "4d", [(np.float32(rng.normal(size=4) * 3),) for _ in range(20)], lambda v: list(V(v).normalized()))
near = [np.float32(v + rng.normal(size=3) * 1e-3 * np.linalg.norm(v)) for v in vs[:30]]
record("vec_angle", "any", list(zip(vs[:30], vs[1:31])), lambda a, b: V(a).angle(V(b)))
record("vec_angle", "near", list(zip(vs[:30], near)), lambda a, b: V(a).angle(V(b)))
record("rotation_difference", "near", list(zip(vs[:30], near)), lambda a, b: list(V(a).rotation_difference(V(b))))
record("rotation_difference", "opposite", [(v, np.float32(-v * 1.5)) for v in vs[:20]],
       lambda a, b: list(V(a).rotation_difference(V(b))))
record("rotation_axis", "XYZ", [(np.float32([rng.uniform(-700, 700)]), np.float32([i % 3])) for i in range(30)],
       lambda a, i: list(Matrix.Rotation(float(a[0]), 4, "XYZ"[int(i[0])])))
record("rotation", "large", [(np.float32([rng.uniform(-700, 700)]), v) for v in vs[:20]],
       lambda a, v: list(Matrix.Rotation(float(a[0]), 3, V(v))))
qn2 = [np.float32(q + rng.normal(size=4) * 1e-3) for q in qu[:30]]
record("quat_slerp", "near", [(a, b, np.float32([rng.uniform()])) for a, b in zip(qu, qn2)],
       lambda a, b, f: list(Q(a).slerp(Q(b), float(f[0]))))
record("quat_slerp", "any", [(a, b, np.float32([rng.uniform()])) for a, b in zip(qs, qs[1:])],
       lambda a, b, f: list(Q(a).slerp(Q(b), float(f[0]))))
record("quat_vec", "any", list(zip(qs, vs)), lambda a, v: list(Q(a) @ V(v)))
record("quat_mul", "any", list(zip(qs, qs[1:])), lambda a, b: list(Q(a) @ Q(b)))
record("vec_lerp", "wide", [(a, b, np.float32([rng.uniform(-1, 2)])) for a, b in zip(vs, vs[1:])],
       lambda a, b, f: list(V(a).lerp(V(b), float(f[0]))))

out = sys.argv[sys.argv.index("--") + 1]   # PATH.json.gz -> PATH_mat.json.gz (inverses, products), PATH_ops.json.gz
for o in OUT:                               # 12 rows per (operation, family) are kept (data size; seeded, reproducible)
    o["rows"] = o["rows"][:12]
for part, keep in (("mat", lambda op: op.startswith(("inverted", "mat"))),
                   ("ops", lambda op: not op.startswith(("inverted", "mat")))):
    path = out.replace(".json", f"_{part}.json")
    with gzip.open(path, "wt") as fh:
        fh.write('{"ops": [\n' + ",\n".join(json.dumps(o, separators=(",", ":")) for o in OUT if keep(o["op"]))
                 + "\n]}\n")
    print(sum(len(o["rows"]) for o in OUT if keep(o["op"])), "rows ->", path)
