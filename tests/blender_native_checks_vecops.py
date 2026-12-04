"""Records mathutils' Vector arithmetic on float32 vectors (seeded): the cases tests/test_native_checks.py replays
against the columns of mk's expression namespace (mkmmd.blender.ops_core: Vec). Run in Blender:

    blender -b --factory-startup --python tests/blender_native_checks_vecops.py -- OUT.json

tests/data/native_checks_vecops.json keeps the first 150 cases without `angle` and `norm` (not matched to the bit by
the columns: those forms are evaluated frame by frame)."""
import json
import random
import struct
import sys

from mathutils import Vector

random.seed(7)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


cases = []
for i in range(400):
    s = 10 ** random.uniform(-3, 2)
    a = [f32(random.uniform(-s, s)) for _ in range(3)]
    b = [f32(random.uniform(-s, s)) for _ in range(3)]
    if i % 40 == 0:
        b = [f32(x * 1.0000001) for x in a]      # near-parallel
    if i % 40 == 1:
        b = [f32(-x) for x in a]                 # anti-parallel
    k = random.choice([3.0, 0.1, 7.3, -2.5, 1e-3, 1 / 3])
    va, vb = Vector(a), Vector(b)
    cases.append({"a": a, "b": b, "k": k, "angle": va.angle(vb), "mul": list(va * k), "rmul": list(k * va),
                  "div": list(va / k), "cross": list(va.cross(vb)), "dot": va.dot(vb), "matdot": va @ vb,
                  "len": va.length, "sub": list(va - vb), "add": list(va + vb), "neg": list(-va),
                  "norm": list(va.normalized())})
json.dump(cases, open(sys.argv[-1], "w"))
print("ok", len(cases))
