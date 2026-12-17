"""library:paper_street's layout and motion (mkmmd/core/paper_street.py): the wire's spans, a light's run along it, the
windows' colours on their steps, and the refusals."""
import numpy as np
import pytest

from mkmmd.core import paper_street as ST


def _street(**kw):
    s = {"houses": [{"at": [0.0, 0.0], "lit": [[1.0, "iris"], [2.0, "pine"], [3.0, ""]]},
                    {"at": [8.0, 0.0], "yaw": 90.0}],
         "poles": [[4.0, -1.0]], "wires": [{"stops": ["house:0", "pole:0", "house:1"], "sag": 0.1}],
         "runs": [{"wire": 0, "keys": [[1.0, 0.0], [1.5, 1.0]]}]}
    s.update(kw)
    return ST.options(s)


def test_wire_hangs_through_its_stops_and_sags_between():
    O = _street()
    w = O["wires"][0]
    pts, share = ST.wire_path(w, n=16)
    for stop in w["stops"]:                                    # it passes through every stop
        assert np.min(np.linalg.norm(pts - np.asarray(stop), axis=1)) < 1e-9
    a, b = np.asarray(w["stops"][0]), np.asarray(w["stops"][1])
    mid = pts[8]                                               # the first span's middle dips sag x its length
    assert mid[2] == pytest.approx(0.5 * (a[2] + b[2]) - 0.1 * np.linalg.norm(b - a))
    assert share[0] == 0.0 and share[-1] == pytest.approx(1.0) and np.all(np.diff(share) > 0)
    assert ST.pole_top(O["poles"][0]) == (4.0, -1.0, 3.2 - 0.18)


def test_a_house_turns_with_its_yaw():
    O = _street()
    x, y, z = ST.house_point(O["houses"][1])                   # turned a quarter: its front faces +X
    assert (x, y) == pytest.approx((8.02, 0.0))
    assert z == pytest.approx(2.0 - 0.12)


def test_light_runs_on_steps_and_windows_light_on_theirs():
    O = _street()
    r = O["runs"][0]
    t = np.array([0.95, 1.0, 1.25, 1.5, 1.6])
    pts, shown = ST.run_motion(O, r, t)
    assert list(shown) == [False, True, True, True, False]
    ends = ST.along(O["wires"][0], [0.0, 1.0])
    assert pts[1] == pytest.approx(ends[0]) and pts[3] == pytest.approx(ends[1])
    h = O["houses"][0]
    assert ST.colours(h) == ["iris", "pine"]
    # a time written to four decimals counts as the step it truncates: 1.9999 is not yet 2.0's step, 2.0833 is
    assert list(ST.lit_state(O, h, [0.99, 1.0, 1.9166, 2.0, 2.9166, 3.0])) == [-1, 0, 0, 1, 1, -1]
    assert ST.start(O, 1.0833) == pytest.approx(13.0 / 12.0)


def test_the_street_slides_on_its_steps_and_stops():
    O = _street(slide={"from": 1.0, "to": 2.0, "speed": [-4.0, 0.0]})
    off = ST.slide_offset(O, [0.5, 1.0, 1.5, 2.0, 3.0])
    assert list(off[:, 0]) == pytest.approx([0.0, 0.0, -2.0, -4.0, -4.0], abs=1e-3)
    pts, _ = ST.run_motion(O, O["runs"][0], [1.5])                 # a light rides the slide with its wire
    assert pts[0] == pytest.approx(ST.along(O["wires"][0], [1.0])[0] + [-2.0, 0.0, 0.0], abs=1e-3)


def test_refusals():
    with pytest.raises(ST.StreetError, match="stop"):
        _street(wires=[["house:0", "pole:3"]])
    with pytest.raises(ST.StreetError, match="wire's index"):
        _street(runs=[{"wire": 2, "keys": [[0.0, 0.0], [1.0, 1.0]]}])
    with pytest.raises(ST.StreetError, match="does not fit"):
        _street(houses=[{"at": [0, 0], "window": [1.0, 1.25]}])
    with pytest.raises(ST.StreetError, match="rise"):
        _street(houses=[{"at": [0, 0], "lit": [[2.0, "iris"], [1.0, "pine"]]}])
    with pytest.raises(ST.StreetError, match="unknown"):
        ST.options({"hoses": []})
