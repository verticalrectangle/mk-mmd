"""The strap solver (mkmmd.solvers.strap): a band held by a prop, carried by its wearer and hanging between the two; on
the card (mkmmd.solvers.strap_gpu) it follows numpy's."""
import json
import math

import numpy as np
import pytest

from mkmmd.solvers import card
from mkmmd.solvers import strap as ST
from mkmmd.solvers import strap_gpu as SG


def test_a_free_run_hangs_rests_on_her_follows_its_ends_and_settles():
    n, F = 21, 75
    rest = np.stack([np.linspace(0.0, 0.4, n), np.zeros(n), np.ones(n)], 1)      # a level run, 2 cm between points
    kind = np.array([0] + [2] * 12 + [1] * 7 + [0])                              # a button, a free run, on her, a button
    held = np.tile(rest, (F, 1, 1))
    held[30:, :13, 1] += 0.03 * np.minimum((np.arange(30, F)[:, None] - 30) / 6.0, 1.0)   # the first button swings 3 cm
    carried = np.tile(rest, (F, 1, 1))
    faces = np.tile([0.0, 0.0, 1.0], (F, n, 1))
    under = np.full((F, n, 3), np.nan)
    under[:, 5:9] = rest[5:9] - [0.0, 0.0, 0.006]                                # her, 6 mm under the middle of the run
    carried[:, 5:9, 2] += 0.02                                                   # (the way out of her there: up)
    x, facing, rep = ST.simulate(rest, kind, held, carried, faces, faces, under, slack=0.01, standoff=0.004)
    assert np.allclose(x[:, [0, 20]], held[:, [0, 20]]) and np.allclose(x[:, 13:20], rest[13:20])   # where they are taken
    assert np.allclose(np.linalg.norm(facing, axis=2), 1.0)
    assert 0.0015 < 1.0 - x[29, 1:13, 2].min() < 0.03                            # the run hangs, a shallow curve,
    assert x[:, 5:9, 2].min() > 1.0 - 0.006 + 0.004 - 1e-4                       # lies on her, a standoff off,
    assert abs(x[-1, 6, 1] - 0.03 * (1.0 - 6 / 13.0)) < 0.006                    # goes with its end
    assert np.abs(x[-1] - x[-2]).max() < 1e-4                                    # and comes to rest
    assert rep["runs"] == 1 and rep["free"] == 12 and rep["stretch_pct_max"] < 4.0


def _have_solver():
    try:
        card.binary()
        return True
    except RuntimeError:
        return False


def _strap_job(path, at, F=75, fps=30.0):
    """IN.npz of a strap as the build writes it, `at` from the world's origin: a button, a free run that lies on her
    where she is under it, a stretch on her, a second free run and a run across a pin; she turns and leans, the first
    button swings and the pin rises."""
    n = 31
    kind = np.array([0] + [2] * 10 + [1] * 8 + [2] * 10 + [0, 0])
    rest = np.asarray(at, float) + np.stack([np.linspace(0.0, 0.6, n), np.zeros(n), np.ones(n)], 1)
    t = np.arange(F) / fps
    o, z = np.ones(F), np.zeros(F)
    c, s = np.cos(0.3 * np.sin(2.0 * t)), np.sin(0.3 * np.sin(2.0 * t))      # her: a turn about z, then a lean about x
    turn = np.stack([np.stack([c, -s, z], 1), np.stack([s, c, z], 1), np.stack([z, z, o], 1)], 1)
    c, s = np.cos(0.1 * np.sin(3.0 * t)), np.sin(0.1 * np.sin(3.0 * t))
    her = np.stack([np.stack([o, z, z], 1), np.stack([z, c, -s], 1), np.stack([z, s, c], 1)], 1) @ turn
    mid = rest[15]
    carried = np.einsum("fij,nj->fni", her, rest - mid) + mid
    under = np.full((F, n, 3), np.nan)
    under[:, 3:9] = np.einsum("fij,nj->fni", her, rest[3:9] - [0.0, 0.0, 0.006] - mid) + mid   # her, 6 mm under the run
    carried[:, 3:9] = np.einsum("fij,nj->fni", her, rest[3:9] + [0.0, 0.0, 0.02] - mid) + mid   # (the way out of her)
    held = np.tile(rest, (F, 1, 1))
    held[:, 0, 1] += 0.04 * np.sin(math.pi * t)                                         # the first button swings
    held[:, 29:, 2] += 0.05 * np.clip(t - 1.0, 0.0, 1.0)[:, None]                         # the pin rises
    held_n = np.tile([0.0, 0.0, 1.0], (F, n, 1))
    carried_n = np.repeat((her @ [0.0, -1.0, 0.0])[:, None], n, 1)
    spec = {"fps": fps, "substeps": 8, "slack": 0.01, "standoff": 0.004, "settle_s": 0.5}
    np.savez(path, rest=rest, kind=kind, held=held, carried=carried, held_n=held_n, carried_n=carried_n, under=under,
             spec=np.array(json.dumps(spec)))
    return str(path)


# the GPU run takes the GPU lock; it runs where mkr-solve is built (MK_MKR_SOLVE or mkr/target/release/mkr-solve)
@pytest.mark.skipif(not _have_solver(), reason="mkr-solve is not built")
def test_two_straps_in_one_run_on_the_card_follow_numpy(tmp_path):
    jobs = [(_strap_job(tmp_path / "a.in.npz", [0.0, 0.0, 0.0]), tmp_path / "a"),
            (_strap_job(tmp_path / "b.in.npz", [400.0, -250.0, 0.0]), tmp_path / "b")]     # a set far out: 64-bit floats
    assert SG.main([str(a) for inp, out in jobs for a in (inp, f"{out}.gpu.npz")]) == 0
    for inp, out in jobs:
        assert ST.main([inp, f"{out}.cpu.npz"]) == 0
        a, b = np.load(f"{out}.cpu.npz"), np.load(f"{out}.gpu.npz")
        d = np.abs(a["x"].astype(float) - b["x"]) - 2 * np.spacing(np.abs(a["x"]))       # (the files' 32-bit floats)
        assert d.max() < 1e-7, f"points {d.max() * 1000:.4f} mm from numpy's"           # the bench's: 1e-9 m in 64 bits
        na, nb = a["n"].astype(float), b["n"].astype(float)
        ang = np.arctan2(np.linalg.norm(np.cross(na, nb), axis=2), (na * nb).sum(2))
        assert np.degrees(ang).max() < 0.01                                               # the facings
        ra, rb = json.loads(str(a["report"])), json.loads(str(b["report"]))
        assert (ra["engine"], rb["engine"]) == ("numpy", "gpu")
        for k in ("points", "free", "runs", "bow_mm_max", "stretch_pct_max"):
            assert rb[k] == pytest.approx(ra[k], abs=0.011), k
