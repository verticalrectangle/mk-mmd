"""Records the SIGNS of zeros mathutils gives (tests/test_scn_xf_bits.py::test_zero_signs replays them): Matrix @
Matrix, Matrix @ Vector (3D, 4D, a 4x4 @ a 3D point), Vector.dot, Quaternion @ Quaternion and @ Vector on seeded
entries drawn from +0, -0 and +-1 (a sum of zeros of mixed sign is where an order shows):

    ~/mk-scratch/native/bin/bl -b --factory-startup --python tests/blender_scn_xf_zeros.py -- tests/data/scn_xf_zeros.json.gz
"""
import gzip
import json
import sys

import numpy as np
from mathutils import Matrix, Quaternion, Vector

rng = np.random.default_rng(5)
out = []
for _ in range(400):
    n = int(rng.choice([3, 4]))
    a = rng.choice([0.0, -0.0, 1.0, -1.0, 2.0], (n, n), p=[.35, .35, .1, .1, .1])
    b = rng.choice([0.0, -0.0, 1.0, -1.0], (n, n), p=[.4, .4, .1, .1])
    v = rng.choice([0.0, -0.0, 1.0], n, p=[.45, .45, .1])
    p3 = rng.choice([0.0, -0.0, 1.0], 3, p=[.45, .45, .1])
    A, B = Matrix(a.tolist()), Matrix(b.tolist())
    rec = {"a": a.tolist(), "b": b.tolist(), "v": v.tolist(), "p3": p3.tolist(),
           "mm": [list(r) for r in A @ B], "mv": list(A @ Vector(v.tolist())),
           "dot": Vector(v.tolist()).dot(Vector(a[0].tolist()))}
    if n == 4:
        rec["mp"] = list(A @ Vector(p3.tolist()))
    q1 = rng.choice([0.0, -0.0, 1.0, -1.0], 4, p=[.4, .4, .1, .1])
    q2 = rng.choice([0.0, -0.0, 1.0, -1.0], 4, p=[.4, .4, .1, .1])
    rec["q1"], rec["q2"] = q1.tolist(), q2.tolist()
    rec["qq"] = list(Quaternion(q1.tolist()) @ Quaternion(q2.tolist()))
    rec["qv"] = list(Quaternion(q1.tolist()) @ Vector(p3.tolist()))
    out.append(rec)
with gzip.open(sys.argv[sys.argv.index("--") + 1], "wt") as fh:
    json.dump(out, fh, separators=(",", ":"))
print("recorded", len(out))
