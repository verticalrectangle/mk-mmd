"""Faster forms that must give the slow forms' bits: `core.perform.lowpass` (one column at a time on Python floats,
against the frame-by-frame array loop it replaced) and `scn._xf32.sinf`/`cosf` (the native library's array call,
against the C library called one value at a time through ctypes)."""
import math

import numpy as np
import pytest

from mkmmd.core import perform as PF
from mkmmd.scn import _xf32


def _lowpass_frames(arr, tau_frames):
    """The frame-by-frame form (each step on the whole row of the frame)."""
    arr = np.asarray(arr, float)
    if tau_frames <= 0:
        return arr.copy()
    a = 1.0 - math.exp(-1.0 / tau_frames)
    out = arr.copy()
    for _ in range(2):
        y = out[0].copy()
        for i in range(len(out)):
            y = y + a * (out[i] - y)
            out[i] = y
    return out


@pytest.mark.parametrize("shape", [(3101, 3), (500, 1), (777,), (64, 2, 3), (1, 3)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("tau", [1.5, 3.0, 40.0, 0.3])
def test_lowpass_bits(shape, dtype, tau):
    rng = np.random.default_rng(hash((shape, tau)) % 2**32)
    x = (rng.normal(0, 1, shape) * np.exp(rng.uniform(-8, 8, shape))).astype(dtype)
    got, want = PF.lowpass(x, tau), _lowpass_frames(x, tau)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64))


def _values():
    rng = np.random.default_rng(7)
    special = np.array([0.0, -0.0, 1e-45, -1e-45, 1e-38, 1e-30, 1.0, -1.0, math.pi, -math.pi, 0.5 * math.pi, 700.0,
                        1e4, -1e4, 3.4e38, -3.4e38, np.inf, -np.inf, np.nan], np.float32)
    rand = np.concatenate([rng.uniform(-10, 10, 2000), rng.normal(0, 1, 1000) * np.exp(rng.uniform(-20, 20, 1000)),
                           rng.uniform(-1e6, 1e6, 500)]).astype(np.float32)
    return np.concatenate([special, rand])[:3500].reshape(-1, 7)


@pytest.mark.parametrize("name", ["sinf", "cosf"])
def test_libm_array_call_bits(name):
    if _xf32._many(name) is None:
        pytest.skip("the native library is not loaded")
    x = _values()
    c_fn = {"sinf": _xf32._SINF, "cosf": _xf32._COSF}[name]
    want = _xf32._map1(c_fn, x)
    got = getattr(_xf32, name)(x)
    assert got.dtype == np.float32 and got.shape == x.shape
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
