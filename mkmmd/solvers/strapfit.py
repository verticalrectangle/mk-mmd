"""Compiled sweeps of the strap fit (mkmmd.core.wear's `_strap_side` and `_taut`): the same arithmetic in the same
order as their numpy forms, so the same bits (numba; core.wear uses these when numba is present, its numpy otherwise).

The numpy forms sum a 3-vector's products left to right (`(a * N).sum(-1)` is `(p0 + p1) + p2` in numpy 1.24 and 2.x),
take `np.maximum`/`np.minimum` as `a >= b or a is NaN ? a : b` and clip as `min(max(x, lo), hi)` with NaN kept;
`np.argmin` is the first least value, a NaN before any number. Every point of one half sweep (odd or even rows)
reads only its neighbours of the other half, so updating it in place is the numpy half sweep's simultaneous update."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def _max(a, b):
    return a if (a >= b or a != a) else b


@njit(cache=True)
def _min(a, b):
    return a if (a <= b or a != a) else b


@njit(cache=True)
def _clip(x, lo, hi):
    if x != x:
        return x
    y = x if x > lo else lo
    return y if y < hi else hi


@njit(cache=True)
def _best(ax, ay, az, bx, by, bz, nx, ny, nz, floor):
    """core.wear._best_height of one point: (h, length)."""
    aa = (ax * nx + ay * ny) + az * nz
    ab = (bx * nx + by * ny) + bz * nz
    ra = math.sqrt(_max(((ax * ax + ay * ay) + az * az) - aa * aa, 0.0))
    rb = math.sqrt(_max(((bx * bx + by * by) + bz * bz) - ab * ab, 0.0))
    h = _max(floor, (aa * rb + ab * ra) / _max(ra + rb, 1e-12))
    u, v = h - aa, h - ab
    return h, math.sqrt(u * u + ra * ra) + math.sqrt(v * v + rb * rb)


@njit(cache=True)
def _amax(moved, x):
    """Python's max(moved, x) with x a numpy max (NaN when any is)."""
    return x if x > moved else moved


@njit(cache=True)
def strap_side(G, N, B, F, step, most, sweeps, tol):
    """core.wear._strap_side's sweeps: (side, h) before the smoothing."""
    m = G.shape[0]
    K = F.shape[1] // 2
    W = 2 * K + 1
    side = np.zeros(m)
    h = np.empty(m)
    for i in range(m):
        h[i] = _max(F[i, K], 0.0)
    h[0] = 0.0
    h[m - 1] = 0.0
    grid = np.empty(W)
    for j in range(W):
        grid[j] = float(j - K) * step
    cost = np.empty(W)
    P0 = np.empty(3)
    P2 = np.empty(3)
    for _ in range(sweeps):
        moved = 0.0
        for start in (1, 2):
            mh = -1.0                      # numpy's max of |nh - h| over the half (NaN when any is)
            ms = -1.0
            nan_h = False
            nan_s = False
            for i in range(start, m - 1, 2):
                for c in range(3):
                    P0[c] = (G[i - 1, c] + side[i - 1] * B[i - 1, c]) + h[i - 1] * N[i - 1, c]
                    P2[c] = (G[i + 1, c] + side[i + 1] * B[i + 1, c]) + h[i + 1] * N[i + 1, c]
                best = 0
                bv = 0.0
                found_nan = False
                for j in range(W):
                    b0 = G[i, 0] + grid[j] * B[i, 0]
                    b1 = G[i, 1] + grid[j] * B[i, 1]
                    b2 = G[i, 2] + grid[j] * B[i, 2]
                    _h, c = _best(P0[0] - b0, P0[1] - b1, P0[2] - b2, P2[0] - b0, P2[1] - b1, P2[2] - b2,
                                  N[i, 0], N[i, 1], N[i, 2], F[i, j])
                    cost[j] = c
                    if not found_nan:
                        if c != c:
                            best, found_nan = j, True
                        elif j == 0 or c < bv:
                            best, bv = j, c
                k = min(max(best, 1), 2 * K - 1)
                c0, c1, c2 = cost[k - 1], cost[k], cost[k + 1]
                bend = (c0 - 2.0 * c1) + c2
                if bend > 1e-12:
                    sub = _clip(0.5 * (c0 - c2) / _max(bend, 1e-12), -0.5, 0.5)
                else:
                    sub = 0.0
                new = _min(side[i] + 0.7 * ((float(k - K) + sub) * step - side[i]), most[i])
                b0 = G[i, 0] + new * B[i, 0]
                b1 = G[i, 1] + new * B[i, 1]
                b2 = G[i, 2] + new * B[i, 2]
                f = _clip(new / step + K, 0.0, 2 * K - 1e-9)
                kf = int(math.floor(f))
                t = f - kf
                fl = F[i, kf] * (1.0 - t) + F[i, kf + 1] * t
                nh, _c = _best(P0[0] - b0, P0[1] - b1, P0[2] - b2, P2[0] - b0, P2[1] - b1, P2[2] - b2,
                               N[i, 0], N[i, 1], N[i, 2], fl)
                dh = abs(nh - h[i])
                ds = abs(new - side[i])
                if dh != dh:
                    nan_h = True
                elif dh > mh:
                    mh = dh
                if ds != ds:
                    nan_s = True
                elif ds > ms:
                    ms = ds
                side[i] = new
                h[i] = nh
            moved = _amax(moved, np.nan if nan_h else mh)
            moved = _amax(moved, np.nan if nan_s else ms)
        if moved < tol:
            break
    return side, h


@njit(cache=True)
def taut(G, N, floor, sweeps, tol):
    """core.wear._taut: the heights h (m,)."""
    m = G.shape[0]
    h = np.empty(m)
    for i in range(m):
        h[i] = _max(floor[i], 0.0)
    h[0] = 0.0
    h[m - 1] = 0.0
    for _ in range(sweeps):
        moved = 0.0
        for start in (1, 2):
            mh = -1.0
            nan_h = False
            for i in range(start, m - 1, 2):
                a0 = (G[i - 1, 0] + h[i - 1] * N[i - 1, 0]) - G[i, 0]
                a1 = (G[i - 1, 1] + h[i - 1] * N[i - 1, 1]) - G[i, 1]
                a2 = (G[i - 1, 2] + h[i - 1] * N[i - 1, 2]) - G[i, 2]
                b0 = (G[i + 1, 0] + h[i + 1] * N[i + 1, 0]) - G[i, 0]
                b1 = (G[i + 1, 1] + h[i + 1] * N[i + 1, 1]) - G[i, 1]
                b2 = (G[i + 1, 2] + h[i + 1] * N[i + 1, 2]) - G[i, 2]
                nh, _c = _best(a0, a1, a2, b0, b1, b2, N[i, 0], N[i, 1], N[i, 2], floor[i])
                dh = abs(nh - h[i])
                if dh != dh:
                    nan_h = True
                elif dh > mh:
                    mh = dh
                h[i] = nh
            moved = _amax(moved, np.nan if nan_h else mh)
        if moved < tol:
            break
    return h
