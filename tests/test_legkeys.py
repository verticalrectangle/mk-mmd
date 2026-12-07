"""Keyed legs (mkmmd.core.legkeys): a dancer's feet, hips and pelvis from keys in her frame."""
import math

import numpy as np
import pytest

from mkmmd.core import legkeys as LK


def test_a_foot_lands_on_its_key_and_holds_past_both_ends():
    ts = np.array([0.0, 1.0, 1.5, 2.0, 3.0])
    p = LK.plan(ts, {"L": [[1.0, 0.0, 0.0, 0.0], [2.0, 0.4, 0.5, 0.3, 60.0, 0.0]]})
    foot = p["feet"]["L"]
    assert np.allclose(foot[0], 0.0) and np.allclose(foot[1], 0.0)          # held before the first key
    assert np.allclose(foot[3], [0.4, 0.5, 0.3]) and np.allclose(foot[4], [0.4, 0.5, 0.3])   # on it, then held
    assert 0.0 < foot[2, 2] < 0.3                                           # eased between
    assert math.isclose(p["point"]["L"][3], math.radians(60.0), abs_tol=1e-9)
    assert np.allclose(p["feet"]["R"], 0.0) and np.allclose(p["hips"], 0.0)


def test_columns_left_off_a_key_are_zero_and_the_pelvis_is_in_radians():
    ts = np.array([0.0, 1.0])
    p = LK.plan(ts, {"hips": [[0.0, 0.05]], "pelvis": [[0.0, -8.0, 0.0, 4.0]]})
    assert np.allclose(p["hips"][1], [0.05, 0.0, 0.0])
    assert np.allclose(p["pelvis"][1], np.radians([-8.0, 0.0, 4.0]))


@pytest.mark.parametrize("spec", [{"knee": [[0.0, 1.0]]}, {"L": []}, {"L": [[0.0, 1, 2, 3, 4, 5, 6]]}, [[0.0, 1.0]]])
def test_a_bad_table_is_refused(spec):
    with pytest.raises(ValueError):
        LK.plan(np.array([0.0]), spec)


def test_a_lifted_foot_rides_the_hips_and_a_planted_one_stays():
    share = LK.ride([0.0, LK.RIDE / 2, LK.RIDE, 0.3])
    assert share[0] == 0.0 and math.isclose(share[1], 0.5) and share[2] == 1.0 and share[3] == 1.0
    pointed = math.radians(60.0)                       # a tendu: the ankle up, the pointed toes still on the floor
    assert LK.ride(LK.TOE * math.sin(pointed), pointed) == 0.0
    assert LK.ride(0.0, pointed, lift=0.3) == 1.0      # risen into the air: every foot rides


def test_a_foot_stepping_as_she_sinks_comes_down_onto_the_floor_not_through_it():
    move = LK.ride_move([0.06, 0.3], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.08, 0.08])
    assert math.isclose(move[0, 2], -0.06) and math.isclose(move[1, 2], -0.08)


def test_a_pointed_foot_carries_its_leg_line_on_and_a_half_pointed_one_goes_half_way():
    toe = np.array([0.0, -1.0, 0.0])                    # the toes forward; the leg held out behind and down
    leg = np.array([[0.0, 0.8, -0.6]])
    q = LK.aim(toe, leg, [1.0])[0]
    w, v = q[0], q[1:]
    turned = toe + 2.0 * np.cross(v, np.cross(v, toe) + w * toe)
    assert np.allclose(turned, leg[0] / np.linalg.norm(leg[0]), atol=1e-9)
    half = LK.aim(toe, leg, [0.5])[0]
    assert math.isclose(2.0 * math.acos(half[0]), 0.5 * 2.0 * math.acos(q[0]), rel_tol=1e-9)
