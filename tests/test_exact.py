"""mkmmd.core.exact against Blender's own numpy, bit for bit: `@` on small float64 and float32 arrays, np.linalg.norm and
np.linalg.inv as Blender's numpy (1.24, its OpenBLAS) computed them on recorded cases (tests/data/exact_blender_numpy.npz,
made by Blender's Python). The same bits in any numpy: a native build keeps Blender's cache keys and stored values."""
from pathlib import Path

import numpy as np
import pytest

from mkmmd.core import exact as EX

Z = np.load(Path(__file__).parent / "data" / "exact_blender_numpy.npz")


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_products_are_blender_s_at_to_the_bit():
    assert same(EX.mm(Z["A4"], Z["B4"]), Z["mm44"])                    # 4x4 @ 4x4, float64
    assert same(EX.mv(Z["R"], Z["v"]), Z["mv"])                         # 3x3 @ 3
    assert same(EX.mv(np.swapaxes(Z["R"], -1, -2), Z["v"]), Z["mvT"])  # R.T @ v
    assert same(EX.vm(Z["v"], Z["R"]), Z["vm"])                         # v @ 3x3
    assert same(EX.dot(Z["v"], Z["R"][:, 0]), Z["dot"])
    assert same(EX.mm(Z["P"][None], Z["R"][:20]), Z["PR"])              # (N, 3) @ (3, 3)
    assert same(EX.mm(Z["P"][None], np.swapaxes(Z["R"][:20], -1, -2)), Z["PRT"])
    assert same(EX.mm(Z["F4"], Z["F4"][::-1]), Z["mm44f"])              # float32 stays float32
    assert same(EX.mv(Z["F4"][:, :3, :3], Z["F3"]), Z["mv4f"])


def test_norms_sum_their_squares_as_blender_s_numpy():
    assert same(EX.norm(Z["v"]), Z["norm1"])
    assert same(EX.norm(Z["R"], axis=-2), Z["norm0"])                   # np.linalg.norm(r, axis=0) of each 3x3


def test_inverse_is_blender_s_np_linalg_inv_to_the_bit():
    assert same(EX.inv(Z["I"]), Z["inv"])                               # random, rigid, rigid from float32
    assert same(EX.inv(Z["I3"]), Z["inv3"])
    assert same(EX.inv4(Z["I"][0]), Z["inv"][0])                        # one matrix, no batch
    with pytest.raises(np.linalg.LinAlgError):
        EX.inv(np.zeros((4, 4)))
