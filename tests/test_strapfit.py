"""The strap fit's compiled sweeps (mkmmd.solvers.strapfit, used where numba is) give the numpy sweeps' bits
(mkmmd.core.wear: Blender's Python runs those), so a strap is the same with or without numba."""
import numpy as np
import pytest

from mkmmd.core import wear as W

SF = pytest.importorskip("mkmmd.solvers.strapfit")


def _cases(n):
    rng = np.random.default_rng(11)
    for c in range(n):
        m, K = int(rng.integers(4, 40)), int(rng.integers(1, 17))
        t = np.linspace(0, 1, m)
        G = np.stack([np.sin(3 * t + rng.normal()), np.cos(2 * t), t], 1) * 0.3 + rng.normal(size=(m, 3)) * 0.01
        T = np.gradient(G, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        N = rng.normal(size=(m, 3))
        N -= np.einsum("ij,ij->i", N, T)[:, None] * T
        N /= np.linalg.norm(N, axis=1)[:, None]
        F = rng.uniform(-0.02, 0.05, size=(m, 2 * K + 1))
        F[rng.random(F.shape) < 0.2] = -1.0
        if c % 7 == 0:
            F[rng.random(F.shape) < 0.1] = 0.0
        most = np.where(rng.random(m) < 0.3, 0.0, np.inf)
        floor = rng.uniform(-0.01, 0.03, m)
        floor[rng.random(m) < 0.3] = 0.0
        yield G, N, np.cross(T, N), F, most, int(rng.integers(1, 60)), floor


def test_the_compiled_sweeps_give_the_numpy_sweeps_bits():
    for G, N, B, F, most, sweeps, floor in _cases(300):
        side, _h = SF.strap_side(G, N, B, F, 0.005, most, sweeps, 5e-6)
        assert side.tobytes() == W._strap_side_sweeps(G, N, B, F, 0.005, most, sweeps, 5e-6).tobytes()
        h = SF.taut(G, N, floor, 3 * sweeps, 2e-6)
        assert h.tobytes() == W._taut_sweeps(G, N, floor, 3 * sweeps, 2e-6).tobytes()
