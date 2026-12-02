"""The cord solver (mkmmd.solvers.cable): a lead hanging from a moving plug swings with it, keeps its length, stays out of
the floor and the body beside it, and a still plug leaves it still; on the card (mkmmd.solvers.cable_gpu) it follows
numpy's."""
import json
import math

import numpy as np
import pytest

from mkmmd.core import cable as CB
from mkmmd.solvers import cable as RC
from mkmmd.solvers import cable_gpu as RG
from mkmmd.solvers import geom
from mkmmd.solvers import strands_gpu

FPS = 30.0


def _swing(plug, leg=True):
    F = len(plug)
    d = np.tile([0.0, -0.3, -1.0], (F, 1))
    shape = CB.hang(plug[0], d[0], 0.0, tail=(-1.0, 1.0))
    shapes = geom.Shapes()
    if leg:                                                        # a shin-sized capsule right beside the drop
        shapes.add("capsule", ("bone", "arm", "leg"), "body", model=0, a=[0.0, 0.0, 0.0], b=[0.0, 0.0, -0.8], R=0.06)
    src_pos = np.tile(np.array([[0.09, 0.02, 0.85]]), (F, 1, 1))
    src_R = np.tile(np.eye(3), (F, 1, 1, 1))
    x, rep = RC.simulate(shape, plug, d, shapes.pack(), src_pos, src_R, 0.0, 0.0032, FPS)
    return x, rep, shapes, src_pos, src_R


def test_a_cord_swings_with_a_bouncing_plug_keeps_its_length_and_stays_out_of_the_floor_and_a_leg():
    t = np.arange(90) / FPS
    plug = np.stack([0.02 * np.sin(math.pi * t), np.zeros(len(t)), 0.9 - 0.035 * np.abs(np.sin(math.pi * t * 127.05 / 60))], 1)
    x, rep, shapes, src_pos, src_R = _swing(plug)
    assert x[:, 0] == pytest.approx(plug)                                      # the plug end is the plug
    mid = x.shape[1] // 3
    assert np.ptp(x[:, mid, 2]) > 0.02 and np.ptp(x[:, mid, 0]) > 0.02          # the hanging cord moves with it
    seg = np.linalg.norm(np.diff(x, axis=1), axis=2)
    assert seg[:, :20].max() < 1.04 * np.median(seg)                           # no bungee: what hangs keeps its length ...
    assert seg.max() < (1.01 + RC.DRAG_AT) * np.median(seg)                    # ... and what lies is never pulled out far
    assert x[..., 2].min() >= 0.0032 - 1e-6                                     # never into the floor
    W = geom.world(shapes.pack(), src_R[0], src_pos[0])
    beyond = np.arange(x.shape[1]) * rep["segment_mm"] / 1000 > RC.ANCHOR_FREE
    for f in range(len(x)):
        pen, _n = geom.penetration(x[f][beyond], np.full(beyond.sum(), 0.0032), W, None)["capsule"]
        assert pen.max() < 1e-3                                                # nor through the leg beside it
    assert np.ptp(x[:, -1], axis=0).max() < 1e-9                               # the far end lies where it lies


def test_a_still_plug_leaves_the_cord_still_once_it_has_settled():
    plug = np.tile([0.0, 0.0, 0.9], (60, 1))
    x, _rep, *_ = _swing(plug, leg=False)
    assert np.abs(x[-1] - x[-30]).max() < 5e-4                                 # no swing left, no creep on the floor


def test_a_plug_that_walks_past_the_cords_slack_drags_its_far_end_and_the_cord_does_not_stretch():
    t = np.arange(120) / FPS
    walk = 1.6 * np.clip((t - 0.5) / 1.5, 0.0, 1.0)                           # 1.6 m away from where the cord lies, in 1.5 s
    plug = np.stack([walk, np.zeros(len(t)), np.full(len(t), 0.9)], 1)
    x, rep, *_ = _swing(plug, leg=False)
    seg = np.linalg.norm(np.diff(x, axis=1), axis=2)
    assert seg.max() < (1.01 + RC.DRAG_AT) * np.median(seg)                    # pinned for good at its far end it stretched
    assert x[-1, -1, 0] - x[0, -1, 0] > 0.3                                      # the far end came along the floor after it
    assert x[..., 2].min() >= 0.0032 - 1e-6


def _have_solver():
    try:
        strands_gpu.binary()
        return True
    except RuntimeError:
        return False


def _cord_job(path, walk, floor_z, radius, F=75):
    """IN.npz of a cord as the build writes it: the plug bounces and walks `walk` metres off over the clip, the prop's
    root turns, a leg (a capsule and a knee sphere) swings beside the drop and a hip box sits behind it."""
    t = np.arange(F) / FPS
    plug = np.stack([0.02 * np.sin(math.pi * t) + walk * np.clip((t - 0.8) / 1.2, 0.0, 1.0), np.zeros(F),
                     floor_z + 0.9 - 0.035 * np.abs(np.sin(math.pi * t * 2.1))], 1)
    half = 0.5 * np.sin(2.0 * t)                                   # the prop's and the leg's turns (half angles)
    turn = np.stack([np.cos(0.2 * half), np.zeros(F), np.zeros(F), np.sin(0.2 * half)], 1)
    swing = np.stack([np.cos(0.4 * half), np.sin(0.4 * half), np.zeros(F), np.zeros(F)], 1)
    hip = np.tile([0.0, 0.12, floor_z + 0.95], (F, 1))
    src_pos = np.stack([plug, plug + [0.0, 0.1, 0.2], np.tile([0.09, 0.02, floor_z + 0.85], (F, 1)), hip], 1)
    src_quat = np.stack([turn, turn, swing, np.tile([1.0, 0.0, 0.0, 0.0], (F, 1))], 1)
    bodies = [{"bone": "leg", "geom": {"kind": "capsule", "a": [0.0, 0.0, 0.0], "b": [0.0, 0.0, -0.8], "R": 0.06}},
              {"bone": "leg", "geom": {"kind": "sphere", "c": [0.0, -0.03, -0.42], "R": 0.07}},
              {"bone": "hips", "geom": {"kind": "box", "M": np.eye(4).tolist(), "half": [0.16, 0.09, 0.12]}}]
    spec = {"sources": [["object", "", "jack"], ["object", "", "prop"], ["bone", "Arm", "leg"], ["bone", "Arm", "hips"]],
            "plug": 0, "dir_src": 1, "dir": [0.0, -0.3, -1.0], "bodies": bodies, "armature": "Arm", "floor_z": floor_z,
            "radius": radius, "fps": FPS, "substeps": 8, "settle_s": 0.5}
    shape = CB.hang(plug[0], np.array([0.0, -0.3, -1.0]) / math.hypot(0.3, 1.0), floor_z, tail=(-1.0, 1.0),
                    radius=radius)
    np.savez(path, shape=shape, src_pos=src_pos, src_quat=src_quat, spec=np.array(json.dumps(spec)))
    return str(path)


# the GPU run takes the GPU lock; it runs where mkr-solve is built (MK_MKR_SOLVE or mkr/target/release/mkr-solve)
@pytest.mark.skipif(not _have_solver(), reason="mkr-solve is not built")
def test_two_cords_in_one_run_on_the_card_follow_numpy(tmp_path):
    jobs = [(_cord_job(tmp_path / "a.in.npz", 1.6, 0.0, 0.0032), tmp_path / "a"),   # dragged off along the floor
            (_cord_job(tmp_path / "b.in.npz", 0.0, -0.35, 0.005), tmp_path / "b")]  # another floor, a thicker cord
    assert RG.main([str(a) for inp, out in jobs for a in (inp, f"{out}.gpu.npz")]) == 0
    for inp, out in jobs:
        assert RC.main([inp, f"{out}.cpu.npz"]) == 0
        a, b = np.load(f"{out}.cpu.npz"), np.load(f"{out}.gpu.npz")
        d = np.linalg.norm(a["x"] - b["x"], axis=2)
        assert d.max() < 1e-5, f"particles {d.max() * 1000:.4f} mm from numpy's"     # the bench's: 0.002 mm
        ra, rb = json.loads(str(a["report"])), json.loads(str(b["report"]))
        assert (ra["engine"], rb["engine"]) == ("numpy", "gpu")
        for k in ("points", "length_m", "segment_mm", "stretch_pct_max", "body_pen_mm_max", "floor_pen_mm_max"):
            assert rb[k] == pytest.approx(ra[k], abs=0.011), k
