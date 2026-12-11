"""The paper advent tree, bpy-free (mkmmd.core.paper_advent_tree and its meshes): every window lies on its own tier
with its figure's eyes at its middle and the tiers behind clear of the figures in front, no bulb hangs over a window,
a door bursts nine tenths open ON its time and is shut before its latch strains, a bulb is lit from its time on, the
star lands ON its time, and the card and the paper close."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.props import paper_advent_tree_parts as TP
from mkmmd.core import paper_advent_tree as T


def test_windows_sit_on_their_tiers_with_her_eyes_at_their_middles_and_no_bulb_over_them():
    O = T.options({"doors": [{"eyes": 1.33}, {}, {"eyes": 1.05}, {}, {}, {}]})
    lay = T.tiers(O)
    assert [t["y"] for t in lay] == sorted(t["y"] for t in lay)               # each tier further back
    for d in O["doors"]:
        assert T.opening_inside(d, lay)
        x, y, z = T.stand(O, d)
        assert z + d["eyes"] == pytest.approx(d["at"][1] - 0.03)               # her eyes at the window's middle
        assert y > lay[d["tier"]]["y"] + T.CARD                                 # she stands behind her card
    tops = {k: max(d["at"][1] + 0.5 * d["size"][1] for d in O["doors"] if d["tier"] == k) for k in range(3)}
    assert tops[0] <= lay[0]["top"] and tops[1] <= lay[1]["top"]                # the tier in front ends under them
    _swags, bulbs = T.garland(O)
    assert len(bulbs) >= 12
    for bx, bz in bulbs:
        for d in O["doors"]:
            (cx, cz), (w, h) = d["at"], d["size"]
            assert abs(bx - cx) > 0.5 * w or bz - 0.14 > cz + 0.5 * h or bz < cz - 0.5 * h
    with pytest.raises(T.TreeError):
        T.options({"doors": [{"at": [0.0, 3.6]}, {}, {}, {}, {}, {}]})          # a window off its tier
    bad = [{"doors": []}, {"doors": [{"size": [-0.3, 0.46]}, {}, {}, {}, {}, {}]}, {"depth": 0.0},
           {"doors": [{}, {}, {}, {"eyes": 2.2}, {}, {}]}, {"doors": [{"hinge": ""}, {}, {}, {}, {}, {}]}]
    for slots in bad:                                                           # refused, never a default or a clamp
        with pytest.raises(T.TreeError):
            T.options(slots)


def test_a_door_bursts_open_on_its_note_and_rattles_only_while_it_strains():
    O = T.options({"doors": [{}, {"open": 1.1833, "strain": 0.28}, {"open": 2.0, "ease": 0.5}, {}, {}, {}]})
    d = O["doors"][1]
    step = 1.0 / 12.0
    t = np.array([0.5, 0.95, 1.1833 - step, 1.1833, 1.2833, 3.0])
    a = np.degrees(T.door_angle(d, t, 1))
    assert a[0] == 0.0 and 0.0 <= a[1] <= 4.0                                  # shut, then straining in its latch
    assert a[3] >= 0.85 * d["swing"]                                            # nine tenths open ON the note
    assert a[4] > d["swing"]                                                    # swung past, it wobbles back
    assert a[5] == pytest.approx(d["swing"], abs=1.0)
    e = np.degrees(T.door_angle(O["doors"][2], np.array([1.4, 1.75, 2.0]), 2))
    assert e[0] == 0.0 and 0.0 < e[1] < e[2] and e[2] == pytest.approx(O["doors"][2]["swing"])
    assert not T.door_angle(O["doors"][0], np.array([5.0]))[0]                  # a door with no time stays shut


def test_bulbs_light_on_their_times_and_the_star_lands_on_its_own():
    O = T.options({"bulbs": [[4.2166, "love"], [4.7333, "pine"]], "star": {"t": 26.1833, "drop": 0.5, "fall": 1.5}})
    assert list(T.lit(4.2166, [4.2, 4.2166, 9.0])) == [0.0, 1.0, 1.0]
    assert list(T.lit(4.2166, [4.1666, 4.25], 12.0)) == [1.0, 1.0]           # the step held on its frame shows it lit
    assert list(T.lit(4.2166, [4.0833], 12.0)) == [0.0]
    assert O["bulbs"][0] == (4.2166, "love") and O["bulbs"][2] == (None, None)
    z, hidden, _turn = T.star_motion(O, np.array([25.0, 25.7, 26.0, 26.1833, 27.0]))
    assert hidden[0] == 1.0 and hidden[1] == 0.0 and z[1] > z[2] > 0.0
    assert z[3] == 0.0 and z[4] == 0.0
    with pytest.raises(T.TreeError):
        T.options({"bulbs": [[1.0, 2.0]]})
    F = T.options({"flash": [{"t": 2.3666, "rows": [3]}]})
    rows = T.bulb_rows(F)
    low, top = rows.index(3), rows.index(0)
    steps = np.array([2.25, 2.3333, 2.5, 2.6666, 2.75])                        # the step held on 2.3666 is 2.3333
    assert list(T.flashed(F, low, steps)) == [0.0, 1.0, 1.0, 1.0, 0.0]          # lit ON the note, out a third later
    assert not T.flashed(F, top, steps).any() and not T.flashed(O, low, steps).any()


def test_the_card_and_its_paper_are_closed_and_the_doors_turn_on_their_hinges():
    O = T.options({"night": {"stars": 4, "flakes": 3}})
    assert TP.tiers(O, 1).is_closed() and TP.walls(O, 1).is_closed() and TP.garland_off(O, 1).is_closed()
    assert TP.star(O, 1).is_closed() and TP.night(O, 1).is_closed()
    for d in O["doors"]:
        m = TP.door(d, 1, T.MI["door"])
        assert m.is_closed()
        x0, x1 = m.V[:, 0].min(), m.V[:, 0].max()
        assert (x0 > -0.005) if d["hinge"] == "L" else (x1 < 0.005)              # it hangs off its hinge's side
    card = T.card("tree", O, {k: v for k, v in T.ROLES.items()})
    plain = T.options({})
    pc = T.card("tree", plain, dict(T.ROLES))
    lo, hi = np.array(pc["bounds"]["min"]), np.array(pc["bounds"]["max"])
    for m in (TP.tiers(plain, 1), TP.walls(plain, 1), TP.lids(plain), TP.shelves(plain, 1), TP.garland_off(plain, 1)):   # all of it
        assert np.all(m.V.min(0) >= lo - 1e-6) and np.all(m.V.max(0) <= hi + 1e-6)
    names = {a["name"] for a in card["use"]["anchor"]}
    assert {"tip", "stand_top", "window_bottom_middle"} <= names
    assert math.isclose(card["bounds"]["max"][0], 9.0)
    N = T.night_layout(O)
    for x, _y, z, r, *_rest in N["flakes"]:                                    # no snowflake over the tree's outline
        assert T._clear_of_tree(O, x, z, r)
