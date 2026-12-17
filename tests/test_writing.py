import numpy as np
import pytest

from mkmmd.core import writing as WT

PAGE = {"center": [0.1, 0.13, 0.002], "normal": [0, 0, 1], "up": [0, 1, 0], "size": [0.2, 0.26]}


def spec(**kw):
    s = {"on": "book:page_R", "marks": [{"t": [1.0, 1.2], "path": [[0.0, 0.0], [0.02, 0.0]]},
                                         {"t": [1.4, 1.6], "path": [[0.02, 0.01], [0.02, 0.03], [0.04, 0.03]]}]}
    s.update(kw)
    return WT.parse(s)


def test_the_tip_is_on_the_paper_along_a_mark_and_lifts_between_marks():
    s = spec()
    uvh = WT.tip_uvh(s, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    assert np.allclose(uvh[[0, 2, 4, 6], 2], 0.0)                         # down at both ends of both marks
    assert np.allclose(uvh[0, :2], [0.0, 0.0]) and np.allclose(uvh[2, :2], [0.02, 0.0])
    assert np.allclose(uvh[1, :2], [0.01, 0.0], atol=1e-9)                 # half way along the line at half time
    assert np.allclose(uvh[5, :2], [0.02, 0.03], atol=1e-9)                # a corner: half the path's length
    assert uvh[3, 2] == pytest.approx(WT.LIFT)                             # up a few millimetres between marks
    before, after = WT.tip_uvh(s, [0.5, 2.5])
    assert before[2] == pytest.approx(WT.LIFT) and after[2] == pytest.approx(WT.LIFT)


def test_marks_ride_the_surface_when_its_prop_moves():
    s = spec()
    uvh = WT.tip_uvh(s, [1.0, 1.0])
    roots = np.tile(np.eye(4), (2, 1, 1))
    roots[1, :3, 3] = [0.05, -0.02, 0.0]
    a, b = WT.to_world(uvh, PAGE, roots)
    assert np.allclose(a, [0.1, 0.13, 0.002]) and np.allclose(b - a, [0.05, -0.02, 0.0])


def test_the_forearm_carries_the_work_and_the_wrist_turns_the_pen_onto_each_point():
    fps = 60.0
    t = np.arange(0, 3, 1 / fps)
    nib = np.c_[0.03 * t + 0.004 * np.sin(2 * np.pi * 6 * t), 0.004 * np.cos(2 * np.pi * 6 * t), np.zeros_like(t)]
    base = WT.heel_path(nib, fps, reach=0.006)
    assert np.linalg.norm(nib - base, axis=1).max() <= 0.006 + 1e-9         # never further than the fingers reach
    jitter = lambda p: np.abs(np.diff(p[:, 1])).sum()                       # noqa: E731
    assert jitter(base) < 0.25 * jitter(nib)                                # the small strokes are not the forearm's
    T = np.eye(4)
    T[:3, 3] = [0.0, -0.02, -0.11]                                          # the wrist 11 cm up the pen, behind it
    R = np.tile(np.eye(3), (len(t), 1, 1))
    G = WT.pen_frames(nib, base, R, T)
    assert np.allclose(G[:, :3, 3], nib)                                    # the nib lands on every point
    turn = np.degrees(np.arccos(np.clip((np.trace(G[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert 0.5 < turn.max() < 8.0                                           # a small turn of the wrist does it


@pytest.mark.parametrize("marks, msg", [
    ([{"t": [1.0, 1.2], "path": [[0, 0]]}, {"t": [1.1, 1.3], "path": [[0, 0]]}], "before the mark before it"),
    ([{"t": [1.2, 1.0], "path": [[0, 0]]}], "before it goes down"),
    ([{"t": [1.0, 1.2], "path": [[0, 0, 0]]}], "[[u, v], ...]"),
    ([{"t": [1.0, 1.2], "path": [[0, 0]], "speed": 2}], "unknown key"),
    ([], "empty"),
])
def test_bad_strokes_are_refused_with_the_reason(marks, msg):
    with pytest.raises(WT.WriteError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        WT.parse({"on": "book:page_R", "marks": marks})


def test_a_drawn_mark_off_the_page_and_a_wrist_out_of_reach_are_found():
    s = spec(marks=[{"t": [0, 1], "path": [[0.0, 0.0]]}, {"t": [1, 2], "path": [[0.2, 0.0]], "lift": 0.03},
                    {"t": [2, 3], "path": [[0.0, 0.0], [0.0, 0.2]]}])
    assert WT.off_surface(s, PAGE["size"]) == (2, [0.0, 0.2])               # the move in the air may leave the page
    assert WT.first_miss([[0.3, 0, 0], [0.6, 0, 0]], [0, 0, 0], 0.55) == (1, 0.6)
    assert WT.mark_at(s, 1.5) == 1 and WT.mark_at(s, 9.0) == 2


def test_the_steadying_hand_lies_on_the_far_corner_on_its_own_side():
    p, d, palm = WT.steady_place(PAGE, "L")
    assert p[0] < PAGE["center"][0] and p[1] > PAGE["center"][1] + 0.03     # her left, the far half
    assert d[1] > 0.9 and np.allclose(palm, [0, 0, -1])                       # fingers away from her, palm down
