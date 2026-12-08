"""The paper sea, its great wave and its pointer-fish, bpy-free (mkmmd.core.paper_sea, paper_great_wave,
paper_pointer_fish and their meshes): the rows never show their ends while they slide and keep out of a board's lane,
the tide lifts the rows one after another and the floor with its own keys, the wave's crest climbs as a chart does and
its curl reaches over a camera in front of it, and each fish breaks the water ON its leap."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.props import paper_great_wave_parts as GWP
from mkmmd.blender.library.props import paper_sea_parts as PSP
from mkmmd.core import paper_great_wave as GW
from mkmmd.core import paper_pointer_fish as PF
from mkmmd.core import paper_sea as PS


def test_rows_cover_the_sea_while_they_slide_and_keep_out_of_the_lane():
    O = PS.options({"width": 6.0, "lanes": [[-1.0, 0.6]]})
    R = PS.rows(O)
    assert all(not (-1.0 < r["y"] < 0.6) for r in R)
    assert [r["height"] for r in R] == sorted(r["height"] for r in R)          # low in front, tall behind
    t = np.linspace(0.0, 10.0, 241)
    m = PS.motion(O, R, t)
    for r in R:
        x = m[r["name"]][0]
        assert np.all(r["half"] - np.abs(x) >= 0.5 * O["width"])               # its ends never come in
    left, right = (m[R[k]["name"]][0] for k in (0, 1))
    assert np.corrcoef(left, right)[0, 1] < 0.9                                # neighbours do not move as one
    mesh = PSP.row(R[0], 3)
    assert mesh.is_closed()


def test_the_tide_lifts_the_rows_one_after_another_and_the_floor_by_its_own_keys():
    O = PS.options({"rows": 3, "level": [[1.0, -1.5], [2.0, 0.0]], "water": [[1.0, -1.0], [1.5, 0.0]],
                    "stagger": 0.1})
    R = PS.rows(O)
    m = PS.motion(O, R, np.array([0.5, 1.5, 2.0, 2.2, 3.0]))
    z = np.array([m[r["name"]][1] for r in R])
    assert np.allclose(z[:, 0], -1.5) and np.allclose(z[:, -1], 0.0)
    assert z[0, 1] > z[1, 1] > z[2, 1]                                         # the front row first
    assert z[0, 2] == pytest.approx(0.0) and z[2, 2] < 0.0 and z[2, 3] == pytest.approx(0.0)
    assert m["floor"][1] == pytest.approx(0.0) and m["floor"][0] == pytest.approx(-1.0)
    with pytest.raises(PS.SeaError):
        PS.options({"level": [[2.0, 0.0], [1.0, 1.0]]})


def test_the_wave_crest_climbs_as_a_chart_and_its_curl_comes_over_the_front():
    O = GW.options({})
    C = GW.chart(O)
    dz = np.diff(C[:, 1])
    assert np.all(np.diff(C[:, 0]) > 0) and C[-1, 1] == pytest.approx(O["height"])
    assert (dz < 0).sum() == len(GW.DIPS) and dz.sum() > 0.7 * O["height"]   # climbing, with its dips
    body = GWP.body(O, 1)
    assert body.is_closed() and body.V[:, 2].max() < O["height"] + 1.2
    m = GW.motion(GW.options({"curl": [[0.0, -170.0], [1.0, 90.0], [2.0, 150.0]]}), np.array([0.0, 1.0, 2.0]))
    _hx, hz = GW.lip_hinge(O)
    reach = GWP.lip(O, 2).V[:, 2].max()
    tip = [(-math.sin(a) * reach, hz + math.cos(a) * reach) for a in m["curl"]]   # Rx(curl) on its far edge
    assert tip[0][0] > 0 and tip[0][1] < hz                                    # folded back down behind the body
    assert tip[1][0] == pytest.approx(-reach, rel=0.01)                        # level: reaching out over the front
    assert tip[2][0] < 0 and tip[2][1] < hz - 0.5 * reach                      # and down in front of it


def test_each_fish_breaks_the_water_on_its_leap_and_waits_under_it():
    O = PF.options({"count": 2, "leaps": [1.0, 1.3, 2.0], "step": 0.0})
    assert PF.deal(O) == [[1.0, 2.0], [1.3]]
    t = np.array([0.9, 1.0, 1.0 + 0.5 * O["time"], 1.0 + O["time"], 1.7])
    x, z, pitch = PF.motion(O, 0, t)
    assert z[0] < 0 and z[1] == pytest.approx(0.0) and z[2] == pytest.approx(O["height"]) and z[4] < 0
    assert pitch[1] > 0 > pitch[3] and x[3] - x[1] == pytest.approx(O["run"])  # nose up out, nose down in
    P = PF.outline(0.3)
    assert P[:, 0].max() == pytest.approx(0.0, abs=1e-9) and P[:, 0].min() == pytest.approx(-0.3, abs=0.01)


def test_the_lip_is_cut_into_separate_claws_each_with_a_drop_off_its_tip():
    for O, edge, spread in ((GW.options({"claws": 6}), None, False),
                            (GW.options({"claws": 7, "reach2": 3.0, "lip_width": 9.0}), 1, True)):
        path = GW.lip_edge(O) if edge is None else GW.lips(O)[edge][2]
        fingers, flung = GW.claws(path, O["claws"], spread=spread)
        assert len(fingers) == len(flung) == O["claws"]
        for a, b in zip(fingers, fingers[1:]):                                 # a gap between neighbours
            assert np.min(np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1))) > 0.02
        for k, (x, z, r) in enumerate(flung):                                  # each drop off its own claw's tip
            d = [np.min(np.hypot(f[:, 0] - x, f[:, 1] - z)) for f in fingers]
            assert min(d) > r and d[k] < 3.0 * r                               # clear of every claw, by its own
    O = GW.options({})
    E = GW.lip_edge(O)
    reach = max(np.hypot(*(f[:, None, :] - E[None, :, :]).transpose(2, 0, 1)).min(axis=1).max()
                for f in GW.claws(E, O["claws"])[0])
    assert reach < 0.25 * O["height"]                                          # claws, not a second wave


def test_a_thinner_crest_fringe_hangs_less_far_in_from_the_same_edge():
    def reach(O):
        F = GW.fringe(GW.crest_path(O), -1, O)
        E = GW.crest_path(O)
        return np.hypot(*(F[:, None, :] - E[None, :, :]).transpose(2, 0, 1)).min(axis=1).max()
    full, thin = reach(GW.options({})), reach(GW.options({"fringe": 0.4}))
    assert thin < 0.5 * full and thin > 0.2 * full
    with pytest.raises(GW.WaveError):
        GW.options({"fringe": 0.0})
