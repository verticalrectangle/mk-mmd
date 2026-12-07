"""Line capitals (mkmmd/core/linecaps.py): the alphabet stays on its cap height, a pass lays every stroke behind its
front and has the word whole on the pass's last moment, and a row bent onto an arc keeps its letters' sizes."""
import string

import numpy as np
import pytest

from mkmmd.core import linecaps as LC


def test_every_letter_sits_between_baseline_and_cap_and_inside_its_width():
    for ch in string.ascii_uppercase:
        w, strokes = LC.GLYPHS[ch]
        p = np.concatenate(strokes)
        lo = -0.1 if ch == "Q" else -1e-9          # only Q's tail dips under the baseline
        assert p[:, 1].min() >= lo and p[:, 1].max() <= 1 + 1e-9, ch
        assert p[:, 0].min() >= -1e-9 and p[:, 0].max() <= w + 0.03, ch


@pytest.mark.parametrize("left", [False, True])
def test_a_pass_lays_each_stroke_behind_its_front_and_ends_whole(left):
    words, width = LC.setrow(["MOXIE", "QWERTY"], condense=0.72)
    strokes = [s for w in words for s in w["strokes"]]
    a, b = (width, 0.0) if left else (-0.1, width)
    t0, t1, least = 10.0, 10.5, 1.0 / 60
    pieces = LC.wake(strokes, a, b, t0, t1, least)
    d = np.sign(b - a)
    for pc in pieces:
        assert np.all(np.diff(pc["t"]) >= -1e-12)                 # never laid backwards
        assert np.all(d * np.diff(pc["p"][:, 0]) >= -1e-9)        # runs the front's way
        front = t0 + (pc["p"][:, 0] - a) / ((b - a) / (t1 - t0))
        assert np.all(pc["t"] >= front - least - 1e-9)            # at most a frame ahead of the front (an upright)
        assert np.all(pc["t"] <= front + 1e-9)
    last = max(pc["t"][-1] for pc in pieces)
    assert abs(last - t1) < 1e-9 or left                          # whole on the pass's last moment, not a frame later
    ink = sum(np.hypot(*np.diff(s, axis=0).T).sum() for s in strokes)
    laid = sum(np.hypot(*np.diff(pc["p"], axis=0).T).sum() for pc in pieces)
    assert laid == pytest.approx(ink)                             # nothing lost or doubled in the splitting


def test_a_letter_outside_the_alphabet_is_refused():
    with pytest.raises(LC.LineCapsError, match="word 2: letter 1"):
        LC.setrow(["AB", "4C"])


def test_a_row_on_an_arc_keeps_its_cap_height_and_length():
    words, width = LC.setrow(["HIT"])
    p = np.array([[0.0, 0.0], [0.0, 1.0], [width, 0.0]])
    q = LC.arc_row(p * 0.2, (0.0, 0.0, 5.0), 4.0, (1, 0, 0), (0, 0, -1), centre_x=0.0)
    assert np.linalg.norm(q[1] - q[0]) == pytest.approx(0.2)
    assert np.linalg.norm(q[2] - (0, 0, 5.0)) == pytest.approx(4.0)
    assert q[0] == pytest.approx([0.0, 0.0, 1.0])
