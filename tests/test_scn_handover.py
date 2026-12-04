"""mkmmd.native.scn_handover's custom corner normals as Blender stores and gives them back (two shorts per corner in
its smooth fan's space, mesh_normals.cc): on a seeded bumpy grid of quads."""
import numpy as np

from mkmmd.native import scn_handover as H


def _grid(n=6, seed=5):
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    P = np.c_[x.ravel(), y.ravel(), 0.2 * rng.random(n * n)].astype(np.float32)
    q = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(n - 1) for j in range(n - 1)]
    loops = np.array(q, np.int64).ravel()
    ls = np.arange(0, len(loops), 4)
    return P, ls, np.full(len(ls), 4), loops, rng


def test_custom_normals_come_back_quantized_per_fan():
    """Decoded normals: one per vertex fan, within Blender's storage loss of the custom ones; a custom normal
    equal to the fan's own is that one exactly."""
    P, ls, lt, loops, rng = _grid()
    auto = H._clnor(P, ls, lt, loops, np.zeros((len(P), 3), np.float32), per_corner=False)   # zero: the fan's own
    vn = np.zeros((len(P), 3), np.float32)
    vn[loops] = auto
    custom = vn + rng.normal(0, 0.05, vn.shape).astype(np.float32)
    custom /= np.linalg.norm(custom, axis=1, keepdims=True)
    out = H._clnor(P, ls, lt, loops, custom, per_corner=False)
    for v in range(len(P)):                                   # interior and border vertices: one smooth fan each
        assert (out[loops == v] == out[loops == v][0]).all()
    ang = np.arccos(np.clip(np.sum(out * custom[loops], 1) / np.linalg.norm(out, axis=1), -1, 1))
    assert ang.max() < 1e-3          # the shorts' steps, and beta 0 within acos(1 - 1e-4) of the reference
    same = H._clnor(P, ls, lt, loops, vn, per_corner=False)
    assert np.array_equal(same, auto)
