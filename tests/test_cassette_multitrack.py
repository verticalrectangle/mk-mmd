"""The cassette multitrack, bpy-free: the spools turn only inside their windows and hold their angle outside, the
needle rests when they stop, the record light follows `rec`, bad options are refused, its pieces stay on the box."""
import numpy as np
import pytest

from mkmmd.blender.library.props import cassette_multitrack_parts as CP
from mkmmd.core import cassette_multitrack as C


def test_the_spools_turn_inside_their_windows_and_the_light_follows_rec():
    O = C.options({"spin": [[1.0, 2.0]], "rec": [[1.0, 3.0]], "rate": 1.0})
    t = np.arange(0.0, 3.0001, 1.0 / 12.0)
    a = C.spun(O, t)
    inside = (t >= 1.0) & (t < 2.0)
    assert np.all(a[t <= 1.0] == 0.0) and np.ptp(a[t >= 2.0]) == 0.0              # still before, held after
    assert np.all(np.diff(a)[inside[:-1]] < 0.0)                                # turning (clockwise) inside
    assert a[-1] == pytest.approx(-2.0 * np.pi, abs=0.6)                         # about a turn a second
    assert np.all(C.needle(O, t)[~inside] == 0.0)
    assert list(C.lit(O, [0.5, 1.0, 2.9, 3.0])) == [0.0, 1.0, 1.0, 0.0]
    for bad in ({"spin": [[2.0, 1.0]]}, {"faders": [0.5]}, {"rate": -1.0}, {"label": "x"}):
        with pytest.raises(C.MultitrackError):
            C.options(bad)
    w, d, h = C.SIZE
    m = CP.body()
    assert m.V[:, 0].max() <= 0.5 * w + 1e-6 and m.V[:, 1].min() >= -0.5 * d - 1e-6 and m.V[:, 2].min() >= -1e-6
    assert np.abs(CP.spool(True).V[:, :2]).max() < 0.03                       # each spool fits its window


@pytest.mark.parametrize("spin", [True, [[0.5, 1.5], [1.0, 2.5]]])
def test_the_spools_angle_at_a_clip_second_does_not_depend_on_the_pre_roll(spin):
    O = C.options({"spin": spin, "rate": 0.7})
    t = np.arange(0.0, 3.0001, 1.0 / 12.0)
    pre = np.arange(-2.0, 0.0, 1.0 / 12.0)
    assert np.allclose(C.spun(O, t), C.spun(O, np.concatenate([pre, t]))[len(pre):], rtol=0.0, atol=1e-12)


def test_both_spools_and_the_pack_of_tape_stand_on_the_cassette_wells_window_not_inside_it():
    top = CP.well().V[:, 2].max()
    assert top > C.SIZE[2]
    for left in (True, False):
        assert C.SPOOL_Z + CP.spool(left).V[:, 2].min() >= top - 1e-9
