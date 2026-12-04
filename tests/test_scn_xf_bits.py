"""Native `xf` against mathutils' 32-bit BITS (tests/blender_scn_xf_bits.py records them): every operation made exact
replays every recorded case to the bit (a zero's sign aside), and its array form in `xf` (the same function in and out
of Blender) gives the same bits on the whole family at once."""
import gzip
import json
import pathlib

import numpy as np
import pytest

from mkmmd.scn import _xf as X
from mkmmd.scn import xf

HERE = pathlib.Path(__file__).parent / "data"
OPS = [o for part in ("mat", "ops")
       for o in json.loads(gzip.decompress((HERE / f"scn_xf_bits_{part}.json.gz").read_bytes()))["ops"]]
M = lambda a: X.Matrix(np.asarray(a, np.float64))                                         # noqa: E731
V = lambda a: X.Vector(np.asarray(a, np.float64))                                         # noqa: E731
Q = lambda a: X.Quaternion(np.asarray(a, np.float64))                                     # noqa: E731
E = lambda a, o="XYZ": X.Euler(np.asarray(a, np.float64), o)                              # noqa: E731


def _compat(e, old):
    e.make_compatible(old)
    return e


# op -> (value form (family, *inputs) -> result, array form (family, *stacked inputs) -> stacked results or None)
EXACT = {
    "inverted4": (lambda f, m: list(M(m).inverted()), lambda f, m: xf.inverted(m)),
    "inverted_safe4": (lambda f, m: list(M(m).inverted_safe()), None),
    "inverted3": (lambda f, m: list(M(m).inverted()), lambda f, m: xf.inverted(m)),
    "matmul4": (lambda f, a, b: list(M(a) @ M(b)), lambda f, a, b: xf.matmul(a, b)),
    "matvec4": (lambda f, a, v: list(M(a) @ V(v)), lambda f, a, v: xf.matvec(a, v)),
    "matmul3": (lambda f, a, b: list(M(a) @ M(b)), None),
    "matvec3": (lambda f, a, v: list(M(a) @ V(v)), None),
    "mat_normalized": (lambda f, m: list(M(m).normalized()), None),
    "to_quaternion": (lambda f, m: list(M(m).to_quaternion()), lambda f, m: xf.to_quaternion(m)),
    "to_euler": (lambda f, m: list(M(m).to_euler()), lambda f, m: xf.to_euler(m)),
    "to_euler_o": (lambda f, m: list(M(m).to_euler(f)), lambda f, m: xf.to_euler(m, f)),
    "to_euler_c": (lambda f, m, c: list(M(m).to_euler(f, E(c, f))), lambda f, m, c: xf.to_euler(m, f, c)),
    "decompose": (lambda f, m: [x for p in M(m).decompose() for x in p],
                  lambda f, m: np.concatenate(xf.decompose(m), -1)),
    "quat_mul": (lambda f, a, b: list(Q(a) @ Q(b)), lambda f, a, b: xf.quat_mul(a, b)),
    "quat_vec": (lambda f, a, v: list(Q(a) @ V(v)), lambda f, a, v: xf.quat_vec(a, v)),
    "quat_to_matrix": (lambda f, q: list(Q(q).to_matrix()), None),
    "quat_normalized": (lambda f, q: list(Q(q).normalized()), lambda f, q: xf.quat_normalized(q)),
    "quat_inverted": (lambda f, q: list(Q(q).inverted()), lambda f, q: xf.quat_inverted(q)),
    "quat_slerp": (lambda f, a, b, t: list(Q(a).slerp(Q(b), float(t[0]))),
                   lambda f, a, b, t: xf.quat_slerp(a, b, t[..., 0])),
    "quat_to_euler": (lambda f, q: list(Q(q).to_euler()), lambda f, q: xf.quat_to_euler(q)),
    "quat_to_euler_c": (lambda f, q, c: list(Q(q).to_euler(f, E(c, f))), lambda f, q, c: xf.quat_to_euler(q, f, c)),
    "quat_axis_angle": (lambda f, a, t: list(X.Quaternion(V(a), float(t[0]))),
                        lambda f, a, t: xf.axis_angle_quat(a, t[..., 0])),
    "euler_compat": (lambda f, e, c: list(_compat(E(e, f), E(c, f))), lambda f, e, c: xf.euler_compat(e, c)),
    "euler_to_matrix": (lambda f, e: list(E(e).to_matrix()), None),
    "euler_to_quaternion": (lambda f, e: list(E(e).to_quaternion()), lambda f, e: xf.euler_to_quat(e)),
    "vec_length": (lambda f, v: V(v).length, None),
    "vec_dot": (lambda f, a, b: V(a).dot(V(b)), None),
    "vec_cross": (lambda f, a, b: list(V(a).cross(V(b))), None),
    "vec_add": (lambda f, a, b: list(V(a) + V(b)), None),
    "vec_scale": (lambda f, a, s: list(V(a) * float(s[0])), None),
    "vec_normalized": (lambda f, v: list(V(v).normalized()),       # a 4D value normalises its xyz only, keeps w
                       lambda f, v: np.concatenate([xf.normalized(v[..., :3]), v[..., 3:]], -1) if f == "4d"
                       else xf.normalized(v)),
    "vec_lerp": (lambda f, a, b, t: list(V(a).lerp(V(b), float(t[0]))), lambda f, a, b, t: xf.lerp(a, b, t[..., 0])),
    "vec_angle": (lambda f, a, b: V(a).angle(V(b)), lambda f, a, b: xf.angle(a, b)[..., None]),
    "rotation_difference": (lambda f, a, b: list(V(a).rotation_difference(V(b))),
                            lambda f, a, b: xf.rotation_difference(a, b)),
    "translation": (lambda f, v: list(X.Matrix.Translation(V(v))), None),
    "rotation": (lambda f, a, v: list(X.Matrix.Rotation(float(a[0]), 4 if f == "any" else 3, V(v))),
                 lambda f, a, v: xf.rotation(v, a[..., 0]) if f != "any" else None),
    "rotation_axis": (lambda f, a, i: list(X.Matrix.Rotation(float(a[0]), 4, "XYZ"[int(i[0])])), None),
    "track_quat": (lambda f, v: list(V(v).to_track_quat(*f.split(","))),
                   lambda f, v: xf.track_quat(v, *f.split(","))),
}


def same_bits(got, ref):
    g = np.asarray(got, np.float64).astype(np.float32).reshape(np.shape(ref))
    r = np.asarray(ref, np.float32)
    return bool(np.all((g.view(np.int32) == r.view(np.int32)) | ((g == 0) & (r == 0))))


CASES = [o for o in OPS if o["op"] in EXACT]


@pytest.mark.parametrize("o", CASES, ids=lambda o: f"{o['op']}-{o['family']}")
def test_exact(o):
    fn = EXACT[o["op"]][0]
    bad = [row[:-1] for row in o["rows"] if not isinstance(row[-1], str)
           and not same_bits(fn(o["family"], *[np.array(a) for a in row[:-1]]), row[-1])]
    assert not bad, f"{len(bad)} of {len(o['rows'])}: {bad[:2]}"


@pytest.mark.parametrize("o", [o for o in CASES if EXACT[o["op"]][1] is not None],
                         ids=lambda o: f"{o['op']}-{o['family']}")
def test_array_form(o):
    rows = [r for r in o["rows"] if not isinstance(r[-1], str)]
    got = EXACT[o["op"]][1](o["family"], *[np.array([r[k] for r in rows], np.float32) for k in range(len(rows[0]) - 1)])
    if got is None:
        return
    ref = np.array([np.ravel(r[-1]) for r in rows], np.float32)
    assert same_bits(np.reshape(got, ref.shape), ref)


def test_recorded_ops_covered():
    """Every recorded operation is exact."""
    assert {o["op"] for o in OPS} <= set(EXACT)


def test_zero_signs():
    """Zeros keep mathutils' sign (tests/blender_scn_xf_zeros.py: entries of +0, -0, +-1): sums start from +0.0, so a
    sum of zeros of mixed sign is +0.0. Compared bit for bit, the sign of zero included, value and array forms."""
    exact = lambda got, ref: np.array_equal(np.asarray(got, np.float32).ravel().view(np.int32),      # noqa: E731
                                            np.asarray(ref, np.float32).ravel().view(np.int32))
    f = lambda x: np.array(x, np.float32)                                                    # noqa: E731
    bad = []
    for k, r in enumerate(json.loads(gzip.decompress((HERE / "scn_xf_zeros.json.gz").read_bytes()))):
        a, b, v, p3, q1, q2 = (f(r[n]) for n in ("a", "b", "v", "p3", "q1", "q2"))
        checks = [(list(M(a) @ M(b)), r["mm"]), (list(M(a) @ V(v)), r["mv"]), ([V(v).dot(V(a[0]))], [r["dot"]]),
                  (list(Q(q1) @ Q(q2)), r["qq"]), (list(Q(q1) @ V(p3)), r["qv"]),
                  (xf.quat_mul(q1[None], q2[None]), r["qq"]), (xf.quat_vec(q1[None], p3[None]), r["qv"])]
        if len(a) == 4:
            checks += [(list(M(a) @ V(p3)), r["mp"]), (xf.matvec(a[None], p3[None]), r["mp"]),
                       (xf.matmul(a[None], b[None]), r["mm"])]
        bad += [k for got, ref in checks if not exact(got, ref)]
    assert not bad, bad[:5]
