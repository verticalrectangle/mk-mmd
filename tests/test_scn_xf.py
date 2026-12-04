"""`mkmmd.scn.xf` outside Blender against Blender's own mathutils: every case tests/blender_scn_xf_cases.py recorded
(tests/data/scn_xf.json.gz) replayed with mkmmd.scn._xf. Floats agree within 1e-6 of the value's scale (the largest
magnitude of Blender's answer, at least 1); integers, booleans, types and exceptions exactly; the batched 32-bit
forms bit for bit."""
import gzip
import json
import math
import pathlib

import numpy as np
import pytest

from mkmmd.scn import _xf, _xf_bvh, xf

DATA = json.loads(gzip.decompress((pathlib.Path(__file__).parent / "data" / "scn_xf.json.gz").read_bytes()))
NS = {"V": _xf.Vector, "M": _xf.Matrix, "Q": _xf.Quaternion, "E": _xf.Euler, "BVHTree": _xf_bvh.BVHTree,
      "KDTree": _xf_bvh.KDTree, "math": math, "np": np, **DATA["ns"]}
exec(DATA["prelude"], NS)                                   # helpers the snippets share (tie-aware NEAR)
TYPES = {"V": _xf.Vector, "Q": _xf.Quaternion, "E": _xf.Euler, "M": _xf.Matrix}
REL = 1e-6


def run(code, args):
    ns = dict(NS, **dict(zip("abcd", args)))
    try:
        if "r =" in code or "\n" in code or ";" in code:
            exec(code, ns)
            return ns["r"]
        return eval(code, ns)
    except Exception as e:                                                         # noqa: BLE001 - compared below
        return e


def scale(ref):
    if isinstance(ref, float):
        return abs(ref)
    if isinstance(ref, dict):
        for k in "VQEM":
            if k in ref:
                return float(np.max(np.abs(ref[k]))) if np.size(ref[k]) else 0.0
        if "t" in ref:
            return max([scale(x) for x in ref["t"]], default=0.0)
    return 0.0


def diff(got, ref, tol):
    """None when `got` is Blender's answer `ref`, else what differs."""
    if isinstance(got, BaseException) and not (isinstance(ref, dict) and "x" in ref):
        return f"raised {type(got).__name__}: {got}"
    if isinstance(ref, dict) and "x" in ref:
        return None if type(got).__name__ == ref["x"] else f"expected {ref['x']}, got {got!r}"
    if ref is None or isinstance(ref, bool):
        return None if got is ref or (isinstance(got, (bool, np.bool_)) and got == ref) else f"{got!r} != {ref!r}"
    if isinstance(ref, float):
        if not isinstance(got, (float, int)) or isinstance(got, bool):
            return f"type {type(got).__name__} != float"
        return None if abs(got - ref) <= tol else f"{got!r} != {ref!r}"
    if "i" in ref:
        return None if type(got) is int and got == ref["i"] else f"{got!r} != int {ref['i']}"
    if "f" in ref:
        return None if repr(float(got)) == ref["f"] else f"{got!r} != {ref['f']}"
    if "s" in ref:
        return None if got == ref["s"] else f"{got!r} != {ref['s']!r}"
    if "t" in ref:
        if not isinstance(got, (tuple, list)) or len(got) != len(ref["t"]):
            return f"{got!r} != sequence of {len(ref['t'])}"
        for g, r in zip(got, ref["t"]):
            d = diff(g, r, tol)
            if d:
                return d
        return None
    for k, t in TYPES.items():
        if k in ref:
            if type(got) is not t:
                return f"type {type(got).__name__} != {t.__name__}"
            a, b = np.asarray(got._a), np.asarray(ref[k], float)
            if a.shape != b.shape:
                return f"shape {a.shape} != {b.shape}"
            if k == "E" and got.order != ref["o"]:
                return f"order {got.order} != {ref['o']}"
            err = float(np.max(np.abs(a - b))) if a.size else 0.0
            return None if err <= tol else f"{np.round(a, 7).tolist()} != {b.tolist()} (by {err:.2e})"
    raise AssertionError(f"unknown answer {ref!r}")


@pytest.mark.parametrize("case", DATA["cases"], ids=[c["c"][:60] for c in DATA["cases"]])
def test_case(case):
    bad = []
    for row in case["n"]:
        *args, ref = row
        got = run(case["c"], args)
        d = diff(got, ref, REL * max(1.0, scale(ref)))
        if d:
            bad.append(f"{args}: {d}")
    assert not bad, f"{case['c']}\n" + "\n".join(bad)


def test_f32_forms():
    F = DATA["f32"]
    for name, fn in (("matvec", xf.matvec), ("matmul", xf.matmul)):
        a = np.array([r[0] for r in F[name]], np.float32)
        b = np.array([r[1] for r in F[name]], np.float32)
        want = np.array([r[2] for r in F[name]], np.float32)
        got = fn(a, b)
        assert got.dtype == np.float32 and np.array_equal(got.view(np.uint32), want.view(np.uint32)), name
        assert np.array_equal(fn(a[0], b[0]), want[0])                     # one, unbatched
    m = np.array([r[0] for r in F["normalized3"]], np.float32)
    want = np.array([r[1] for r in F["normalized3"]], np.float32)
    got = xf.normalized3(m)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_views_write_through():
    """Rows, columns, the translation and wrapped storage write through (Blender's owned values)."""
    store = np.eye(4)
    m = _xf.Matrix.wrap(store)
    m.translation.x = 2.0
    m.col[1][2] = 3.0
    m[2][0] = 4.0
    t = m.translation
    store[1, 3] = 5.0
    assert store[0, 3] == 2.0 and store[2, 1] == 3.0 and store[2, 0] == 4.0 and t.y == 5.0
    loc = np.zeros(3)
    v = _xf.Vector.wrap(loc)
    v.z += 1.5
    v += _xf.Vector((1.0, 0.0, 0.0))
    assert loc.tolist() == [1.0, 0.0, 1.5] and v.is_wrapped
    with pytest.raises(TypeError):
        v.freeze()
    a = np.asarray(v)
    a[0] = 9.0                                                                  # np.asarray gives a copy, as Blender's
    assert loc[0] == 1.0


def test_xf_is_native_outside_blender():
    assert xf.NATIVE and xf.Vector is _xf.Vector and xf.bvhtree.BVHTree is _xf_bvh.BVHTree
