"""`Ctx.solve_all`'s cache key: the same bytes as the key it had (each array's `tobytes()`), whatever the array's
layout, so every cached solve keeps its key."""
import hashlib

import numpy as np

from mkmmd.blender import build as B


def _old_key(module, code, arrays):
    h = hashlib.sha256()
    h.update(module.encode())
    h.update(code.encode())
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:24]


def test_solve_key_is_the_tobytes_key():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((40, 6, 3))
    cases = {
        "contiguous": x, "strided": x[::3, 1:5:2], "fortran": np.asfortranarray(x[:, 0]), "zero_d": np.array(2.5),
        "empty": np.zeros((0, 3)), "empty_strided": x[:0, ::2], "bool": x[..., 0] > 0, "f32": x.astype(np.float32)[:, ::2],
        "int": rng.integers(-9, 9, (7, 5)).T, "text": np.array('{"a": 1}'), "uint8": np.arange(10, dtype=np.uint8)[::-1],
    }
    for name, a in cases.items():
        assert B._solve_key("m", "c", {"a": a, "b": x}) == _old_key("m", "c", {"a": a, "b": x}), name
    assert B._solve_key("m", "c", cases) == _old_key("m", "c", cases)
