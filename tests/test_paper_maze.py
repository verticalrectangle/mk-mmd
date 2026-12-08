"""The paper maze (mkmmd/core/paper_maze.py): what a shot leans on: the pawns run round closed corridors and never
through a partition, the turn lands square and still ON its end, and every thread ends on its pawn while the board
turns under it."""
import math

import numpy as np

from mkmmd.core import paper_maze as PM


def _maze(**kw):
    slots = {"picture": ["a.png"], "count": 8, "face": [0.0, -2.0, 2.5], "control": [0.0, -1.0, 1.8],
             "turn": {"from": 1.0, "to": 3.5667, "axis": [0.0, -0.62, 0.78]}, "step": 12, "step_from": 1.0}
    slots.update(kw)
    o = PM.options(slots)
    return o, PM.layout(o)


def _crosses(p, q, a, b):
    """Do segments pq and ab cross (properly)?"""
    def side(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


def test_the_tracks_close_and_never_run_through_a_partition():
    for seed in (1, 3, 8):
        o, lay = _maze(seed=seed, cells=[12, 14])
        walls = [(np.asarray(a), np.asarray(b)) for a, b in lay["walls"]]
        for T in lay["tracks"]:
            step = np.linalg.norm(np.diff(np.vstack([T, T[:1]]), axis=0), axis=1)
            assert step.max() < 0.1 * o["cell"]                                   # closed, no jump back to the start
            for p, q in zip(T, np.roll(T, -1, axis=0)):
                assert not any(_crosses(p, q, a, b) for a, b in walls)
        on = set(c for L in lay["loops"] for c in L)
        ex, way = lay["exit"]
        assert ex is not None and ex not in on                                    # a way out nobody running reaches
        assert all(c not in on for c, _d in lay["desks"])


def test_the_turn_is_square_and_still_on_its_end_and_fastest_in_its_middle():
    o, _lay = _maze()
    fps, f0 = 60.0, 361
    T = o["turn"]
    last = math.floor(f0 + T["to"] * fps)
    fr = np.arange(math.floor(f0 + T["from"] * fps), last + 3)
    a = PM.turn_angle(o, (fr - f0) / fps)
    assert abs(a[0]) < 1e-9
    assert np.allclose(a[fr >= last], 2 * math.pi, atol=1e-12)                    # square ON `to` and after it
    assert math.degrees(abs(a[fr == last - 1][0] - 2 * math.pi)) < 0.01            # the frame before: still
    v = np.diff(a)
    mid = int(np.argmax(v))
    assert abs(mid - 0.5 * len(v)) < 3 and v.max() < 2.05 * (2 * math.pi) / len(v)


def test_each_thread_ends_on_its_pawn_as_the_board_turns():
    o, lay = _maze()
    g = PM.Grid(1, 361 + 400, 361, 60.0, 12.0, 1.0)
    pawns = PM.pawn_motion(o, lay, g, (0.0, 0.3))
    fr = np.arange(361 + 70, 361 + 200, dtype=float)
    th = PM.thread_keys(o, g, fr, 361, 60.0, pawns)
    R, c = PM.turn_matrix(o, PM.turn_angle(o, (fr - 361) / 60.0))
    held = np.searchsorted(g.frames, fr, side="right") - 1
    for p, (eul, ln, _shown, _knot) in zip(pawns, th):
        rx, ry = eul[:, 0], eul[:, 1]                                             # -Z turned by X then Y
        d = np.stack([-np.sin(ry) * np.cos(rx), np.sin(rx), -np.cos(ry) * np.cos(rx)], 1)
        end = np.asarray(o["control"]) + d * ln[:, None]
        want = np.einsum("nij,nj->ni", R, p["head"][held] - c) + c
        assert np.abs(end - want).max() < 1e-6
    turned = [p["head"][held] for p in pawns]
    assert all(np.ptp(h[:, :2], axis=0).max() > 0.05 for h in turned)             # they do run
