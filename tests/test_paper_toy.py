"""The café table's paper toys (mkmmd/core/paper_toy.py, paper_balloon.py, paper_cup.py and their meshes): what the
other pieces of a video lean on: the opening is a true rectangle, things are there ON their moments on the step grid,
a dropped balloon lies flat."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.props import paper_toy_parts as P
from mkmmd.core import paper_balloon as PB
from mkmmd.core import paper_cup as PU
from mkmmd.core import paper_token as PK
from mkmmd.core import paper_toy as PY


def grid(on=()):
    return PY.Grid(1, 361 + 3000, 361, 60.0, 12.0, 0.0, on)


def at(g, t):
    """The index of the step that shows what is there ON clip second t (Grid.arrive)."""
    f = round(g.frame0 + (g.arrive(t) + PY.EARLY) * g.fps)
    return int(np.searchsorted(g.frames, f, side="right") - 1)


def test_opening_is_a_true_rectangle():
    ow, oh, oz = PY.OPENING
    m = P.box_meshes(1)
    V = m.V[(m.V[:, 1] > PY.FRONT_Y - 1e-6) & (m.V[:, 1] < PY.FRONT_Y + PY.CARD_T + 1e-6)]   # the front's card
    x0, x1, z0, z1 = -ow / 2, ow / 2, oz - oh / 2, oz + oh / 2
    inside = (V[:, 0] > x0 + 1e-9) & (V[:, 0] < x1 - 1e-9) & (V[:, 2] > z0 + 1e-9) & (V[:, 2] < z1 - 1e-9)
    assert not inside.any()                                             # nothing of the card in the opening
    near = (V[:, 0] > x0 - 0.004) & (V[:, 0] < x1 + 0.004) & (V[:, 2] > z0 - 0.004) & (V[:, 2] < z1 + 0.004)
    edge = V[near]
    on_edge = (np.isclose(np.abs(edge[:, 0]), ow / 2, atol=1e-9) | np.isclose(edge[:, 2], z0, atol=1e-9)
               | np.isclose(edge[:, 2], z1, atol=1e-9))
    assert edge.size and on_edge.mean() > 0.3                           # its rim lies on the rectangle, uncut
    for cx in (x0, x1):
        for cz in (z0, z1):
            assert np.min(np.hypot(edge[:, 0] - cx, edge[:, 2] - cz)) < 1e-9   # square corners


def test_cross_is_at_its_key_on_the_step_of_its_moment():
    o = PY.theatre_options({"lift": [[7.5, 0.0], [8.3, 0.04]], "tilt": [[8.55, 0.0], [8.69, 14.0], [8.95, 0.0]],
                            "step": 12, "on": [8.69]})
    g = grid(o["on"])
    loc, turn = PY.cross_motion(o, g, g.times)
    k = at(g, 8.69)
    assert math.degrees(-turn[k]) == pytest.approx(14.0, abs=0.1)      # tilted fully ON 8.69 (left end down)
    assert math.degrees(-turn[k - 1]) < 13.0                           # and not a step before
    assert loc[at(g, 8.0), 2] < loc[at(g, 8.3), 2] == pytest.approx(PY.SIZE[2] + 0.04, abs=1e-6)


def test_balloon_rests_on_its_moment_and_a_dropped_one_lies_flat():
    o = PB.options({"hoist": {"on": 1.17}, "sag": [[2.69, 0.35]], "drop": {"at": 3.28, "land": [0.0, -0.5, -0.3]},
                    "step": 12, "on": [1.17, 2.69, 3.28]})
    g = grid(o["on"])
    mid, eul, _end, thread = PB.motion(o, g, g.times)
    shown = PB.shown(o, g, g.times)
    assert not shown[at(g, 0.5)] and shown[at(g, 1.17)]
    assert np.allclose(mid[at(g, 1.17)], 0.0, atol=0.005)              # at its place ON the hoist's moment
    assert mid[at(g, 2.69), 2] < mid[at(g, 2.69) - 1, 2] - 0.01        # a notch down ON the sag
    k = at(g, 3.28 + 0.6)
    assert np.allclose(mid[k], [0.0, -0.5, -0.3 + PB.CARD + 0.0005], atol=1e-3)
    assert math.degrees(eul[k, 0]) == pytest.approx(-90.0, abs=1.0)  # face up on the table
    assert thread[at(g, 3.2)] and not thread[k]                        # its thread let go
    order = PB.scribble_order(o, 50)
    assert all(a != b for a, b in zip(order, order[1:]))               # never the same drawing twice in a row


def test_coffee_leaps_clear_of_the_rim_on_the_hit_and_is_back_in_by_frame_24():
    o = PU.options({"hold": [[0.0, 3.73]], "held": [0.24, 0.23, 0.19], "leap": 0.03, "step": 12,
                    "step_from": 0.0167, "on": [0.0167, 0.7167]})
    g = grid(o["on"])
    pl = PU.place(o, g, g.times)
    assert pl[at(g, 0.0), 2] == pytest.approx(0.19) and pl[at(g, 0.03), 2] > 0.19 + 0.005   # the jolt ON the hit
    assert np.allclose(pl[at(g, 3.8)], 0.0)                              # on the table from `no`
    for on, p, _turn, _w in PU.drops(o, g, g.times):
        assert not on[at(g, 0.0)] and on[at(g, 0.03)]                    # up ON the hit (frame 1), not before
        assert p[at(g, 0.03), 2] > PU.CUP[2] + 0.02                     # already clear of the rim
        assert max(abs(p[on, 0])) > 0.025                                # out sideways, beside her chin
        assert not on[at(g, 24 / 60.0)]                                  # back in the cup by frame 24


def test_swing_and_hoist_together_are_refused():
    with pytest.raises(PY.ToyError, match="swing or hoist"):
        PB.options({"swing": {"on": 0.73}, "hoist": {"on": 1.17}})


def test_a_booth_leaves_its_clear_opening_clear():
    o = PY.theatre_options({"width": 0.2857, "clear": [0.135, 0.24]})
    lay = PY.layout(o)
    cw, ch, cz = lay["clear"]
    V = np.concatenate([m.V for m in [P.valance_meshes(1, lay)] + [P.curtain_mesh(s, 1, lay) for s in (-1, 1)]])
    assert not ((np.abs(V[:, 0]) < cw / 2) & (np.abs(V[:, 2] - cz) < ch / 2)).any()   # nothing hangs into it
    val = P.valance_meshes(1, lay).V
    ow, oh, oz = lay["hole"]
    assert cz + ch / 2 <= val[:, 2].min() and oz + oh / 2 - val[:, 2].min() <= ch / 10   # just over it, shallow
    front = P.box_meshes(1, lay).V
    assert np.abs(front[:, 0]).max() <= 0.2857 / 2 + 1e-3                # the narrow front
    with pytest.raises(PY.ToyError, match="does not fit"):
        PY.layout(PY.theatre_options({"width": 0.2857, "clear": [0.2, 0.36]}))


def test_a_token_is_hidden_in_her_fist_outside_its_show_window():
    o = PK.options({"show": [[45.3, 46.1]], "hold": [[45.0, 46.2]], "step": 12, "step_from": 0.0167,
                    "held": [[45.2, 0.0, 0.02, -0.16], [45.46, 0.0, 0.0, 0.0], [46.0, 0.0, 0.0, 0.0]],
                    "on": [45.45, 46.0]})
    g = grid(o["on"])
    seen, off = PK.shown(o, g, g.times), PK.place(o, g, g.times)
    assert not seen[at(g, 45.2)] and seen[at(g, 45.46)] and not seen[at(g, 46.1)]
    assert np.allclose(off[at(g, 45.46)], 0.0, atol=1e-6)               # at its place ON 45.46
    P = PK.outline(o)
    assert P[:, 1].min() == pytest.approx(-PK.TIP, abs=1e-4)              # its point down in the pinch


def test_a_window_to_the_clips_end_stays_open_through_its_last_frame():
    g = PY.Grid(1, 361 + 2837, 361, 60.0, 12.0, 0.0167, [45.45, 46.0, 46.6167])   # 47.3 s: frames 0 .. 2837
    cup = PU.options({"hold": [[0.0, 3.73], [46.43, 47.3]], "held": [0.17, 0.15, 0.19], "step": 12})
    assert np.allclose(PU.place(cup, g, g.times)[-1], [0.17, 0.15, 0.19])  # still in her hands on the last frame
    tok = PK.options({"show": [[45.3, 47.3]]})
    assert PK.shown(tok, g, g.times)[-1]


def test_every_scribble_is_a_tangle_of_loops_never_a_zigzag():
    o = PB.options({})
    for k in range(o["variants"]):
        d = np.diff(P.scribble_path(o, k), axis=0)
        turn = np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
        assert abs(turn.sum()) > 6 * 2 * np.pi                            # many full loops, not three strokes
        assert np.all(np.abs(turn) < 1.0)                                  # no corners: no Z, N or W
