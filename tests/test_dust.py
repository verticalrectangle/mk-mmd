"""Dust (mkmmd.core.dust): the entry is checked and its strokes become segments timed by both ends, the floor's map
takes its corners where they are seen, no butt end crosses a cleared band of the floor, thrown specks land ahead of the
stroke and stay, and a breath softens and leaves some of it behind."""
import numpy as np
import pytest

from mkmmd.core import dust as DU
from mkmmd.core import framefx as FX

PALETTE = {"surface": "#faf4ed", "text": "#575279"}


def entry(**kw):
    spec = {"kind": "dust", "from": 1.0, "to": 5.0, "objects": "Her*", "floor": {"at": [0.0, 0.0, 0.0], "size": [4, 4]},
            "strokes": [{"t": [1.0, 1.25, 1.5], "p": [[0, 0], [0.1, 0], [0.2, 0.05]]},
                        {"t": [2.0, 2.5], "p": [[0.2, -0.05], [0, -0.05]], "rule": True}]}
    spec.update(kw)
    out = FX.normalize(spec, PALETTE, "fx")
    out["index"] = 0
    return out


def test_strokes_become_segments_shown_once_both_ends_are_laid():
    fx = entry()
    assert np.asarray(fx["segs"])[:, 4].tolist() == [1.25, 1.5, 2.5]
    assert DU.laid(fx, 1.3).tolist() == [True, False, False]
    assert DU.laid(fx, 2.5).tolist() == [True, True, True]


def test_a_strokes_file_left_unread_and_times_going_back_are_refused():
    with pytest.raises(FX.FxError, match="was not read"):
        entry(strokes="tracks/floor.json")
    with pytest.raises(FX.FxError, match="go back"):
        entry(strokes=[{"t": [2.0, 1.0], "p": [[0, 0], [1, 0]]}])


def test_the_floors_map_takes_its_corners_to_where_they_are_seen():
    src = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]], float)
    dst = np.array([[100, 900], [980, 880], [800, 200], [260, 210]], float)
    H = DU.homography(src, dst)
    q = (H @ np.c_[src, np.ones(4)].T).T
    assert q[:, :2] / q[:, 2:] == pytest.approx(dst)


def test_no_butt_end_crosses_a_cleared_band():
    fx = entry(boards={"width": 0.3, "length": 0.5, "clear": [[-0.5, 0.5]]})
    s = DU.seams(fx)
    across = s[np.isclose(s[:, 1], s[:, 3])]
    assert len(across) and not np.any((across[:, 1] >= -0.5) & (across[:, 1] <= 0.5))


def test_thrown_specks_land_ahead_of_the_stroke_and_stay():
    fx = entry(throw={"every": 1, "reach": 0.05, "life": 0.3, "spread": 0.0})
    early, landed, later = DU.thrown(fx, 1.3), DU.thrown(fx, 1.25 + 0.3), DU.thrown(fx, 4.0)
    assert len(early) == 1 and early[0, 2] > 0.5                  # one in the air just after its segment is laid
    assert landed[0, 2] == 0.0 and landed[0, 0] > 0.1             # landed ahead (+x) of the segment's end
    assert later[0, :2] == pytest.approx(landed[0, :2])           # and stays where it landed
    rule = later[-1]
    assert rule[0] < 0.0                                          # a rule's speck goes its way, toward -x


def test_a_breath_softens_and_leaves_some_behind():
    fx = entry(breaths=[{"t": 3.0, "keep": 0.4}])
    assert DU.softness(fx, 2.0) == (0.0, 0.0)
    peak, after = DU.softness(fx, 3.0)[0], DU.softness(fx, 4.0)[0]
    assert peak == pytest.approx(1.0) and after == pytest.approx(0.4)
