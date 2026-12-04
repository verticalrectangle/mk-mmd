"""Native `xf` against mathutils' 32-bit BITS (tests/blender_scn_xf_bits.py records them): the operations made exact
replay every recorded case to the bit (a zero's sign aside); `xf.inverted`, the array form, gives the same bits."""
import json
import pathlib

import numpy as np
import pytest

from mkmmd.scn import _xf as X
from mkmmd.scn import xf

HERE = pathlib.Path(__file__).parent / "data"
OPS = [o for part in ("mat", "ops") for o in json.loads((HERE / f"scn_xf_bits_{part}.json").read_text())["ops"]]
M = lambda a: X.Matrix(np.asarray(a, np.float64))                                         # noqa: E731
V = lambda a: X.Vector(np.asarray(a, np.float64))                                         # noqa: E731
Q = lambda a: X.Quaternion(np.asarray(a, np.float64))                                     # noqa: E731
E = lambda a: X.Euler(np.asarray(a, np.float64))                                          # noqa: E731
EXACT = {
    "inverted4": lambda m: list(M(m).inverted()), "inverted_safe4": lambda m: list(M(m).inverted_safe()),
    "inverted3": lambda m: list(M(m).inverted()), "matmul4": lambda a, b: list(M(a) @ M(b)),
    "matvec4": lambda a, v: list(M(a) @ V(v)), "matmul3": lambda a, b: list(M(a) @ M(b)),
    "matvec3": lambda a, v: list(M(a) @ V(v)), "quat_to_matrix": lambda q: list(Q(q).to_matrix()),
    "vec_length": lambda v: V(v).length, "vec_dot": lambda a, b: V(a).dot(V(b)),
    "vec_cross": lambda a, b: list(V(a).cross(V(b))), "vec_add": lambda a, b: list(V(a) + V(b)),
    "vec_scale": lambda a, f: list(V(a) * float(f[0])), "euler_to_matrix": lambda e: list(E(e).to_matrix()),
    "euler_to_quaternion": lambda e: list(E(e).to_quaternion()),
    "translation": lambda v: list(X.Matrix.Translation(V(v))),
}


def same_bits(got, ref):
    g = np.asarray(got, np.float64).astype(np.float32).reshape(np.shape(ref))
    r = np.asarray(ref, np.float32)
    return bool(np.all((g.view(np.int32) == r.view(np.int32)) | ((g == 0) & (r == 0))))


@pytest.mark.parametrize("o", [o for o in OPS if o["op"] in EXACT], ids=lambda o: f"{o['op']}-{o['family']}")
def test_exact(o):
    fn = EXACT[o["op"]]
    bad = [row[:-1] for row in o["rows"]
           if not isinstance(row[-1], str) and not same_bits(fn(*[np.array(a) for a in row[:-1]]), row[-1])]
    assert not bad, f"{len(bad)} of {len(o['rows'])}: {bad[:2]}"


def test_inverted_array_form():
    for o in OPS:
        if o["op"] in ("inverted4", "inverted3"):
            rows = [r for r in o["rows"] if not isinstance(r[-1], str)]
            got = xf.inverted(np.array([r[0] for r in rows], np.float32))
            assert same_bits(got, np.array([r[1] for r in rows], np.float32)), o["family"]


def test_normalized_nearly():
    """Vector.normalized(): 90 % or more to the bit (the rest one 32-bit step off; the rule is not found yet)."""
    rows = [r for o in OPS if o["op"] == "vec_normalized" for r in o["rows"]]
    hits = sum(same_bits(list(V(a).normalized()), ref) for a, ref in rows)
    assert hits >= 0.9 * len(rows)
