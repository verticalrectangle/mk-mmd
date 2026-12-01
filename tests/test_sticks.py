"""A drummer's sticks from a list of hits (mkmmd/core/sticks.py) and a stepped window drawn ON given moments
(mkmmd/core/stepped.py: phased)."""
import itertools
import math

import numpy as np

from mkmmd.core import stepped as STP
from mkmmd.core import sticks as ST

GRIP_R, TIP_R = [-0.08, 0.12, 0.74], [0.30, -0.02, 0.70]      # the right stick crossed over toward the hat
TARGETS = {"hat": [0.34, -0.03, 0.60], "snare": [0.12, 0.0, 0.55], "cymbal": [-0.33, -0.15, 0.95]}


def test_hats_and_cymbal_go_right_snare_left_and_a_fill_goes_hand_to_hand():
    hits = [(0.0, "hat"), (0.0, "kick"), (0.22, "hat"), (0.44, "hat"), (0.44, "snare"), (1.0, "snare"),
            (1.11, "snare"), (1.22, "snare"), (1.22, "hat"), (1.33, "snare"), (1.5, "cymbal"), (1.5, "hat"),
            (1.8, "hat_open")]
    plan = ST.assign(hits, [(-1.0, 2.0)], fill=0.2)
    assert [t for t, _tg in plan["R"]] == [0.0, 0.22, 0.44, 1.0, 1.22, 1.5, 1.8]
    assert [tg for _t, tg in plan["R"]][-2:] == ["cymbal", "hat_open"]     # an open hat: struck on its lifted top
    assert [t for t, _tg in plan["L"]] == [0.44, 1.11, 1.33]
    assert plan["kick"] == [0.0]
    assert sorted(plan["dropped"]) == [(1.22, "hat"), (1.5, "hat")]       # the hat let go for the fill and the crash


def test_each_tip_is_on_its_target_on_the_hit_and_lifted_between():
    strikes = [(0.0, "hat"), (0.22, "hat"), (0.44, "snare"), (0.66, "hat"), (1.5, "cymbal")]
    p = ST.params({})
    times = np.round(np.arange(-0.5, 2.0, 1 / 60), 6)
    for t, _tg in strikes:
        times = np.append(times, t)
    times = np.unique(times)
    R0 = np.eye(3)
    _locs, rots, tips = ST.goal_path(times, strikes, [], [(-1.0, 2.0)], GRIP_R, TIP_R, [-0.1, 0.18, 0.76], R0,
                                    TARGETS, p)
    for t, tg in strikes:
        j = int(np.argmin(np.abs(times - t)))
        assert np.linalg.norm(tips[j] - np.asarray(TARGETS[tg])) < 1e-6
    j = int(np.argmin(np.abs(times - 0.55)))                   # between the snare and the hat: up off the heads
    assert tips[j][2] > 0.6 + 0.03
    j = int(np.argmin(np.abs(times - 1.2)))                    # a long gap: waiting at the ready height
    assert tips[j][2] > 0.6
    for R in rots[::30]:                                       # the goal turns rigidly (a rotation, no shear)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_a_fill_lifts_each_hand_a_hands_length_while_the_other_strikes_bending_the_wrist():
    hits = [(0.0, "snare"), (0.11, "snare"), (0.22, "snare"), (0.33, "snare"), (0.66, "hat")]
    plan = ST.assign(hits, [(-1.0, 2.0)], fill=0.2)
    assert plan["fills"] == [(0.0, 0.33)] and [t for t, _tg in plan["R"]] == [0.0, 0.22, 0.66]
    p = ST.params({"drop": 16})
    a = math.radians(p["aim"])                                    # the stick out of the fist toward the fingers' way
    across, way = np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])
    grip = np.array([0.02, 0.10, 0.70])
    tip = grip + 0.225 * (math.cos(a) * across + math.sin(a) * way)
    wrist = grip - 0.07 * way + np.array([0.0, 0.0, 0.04])
    R0 = np.stack([across, way, np.cross(across, way)], axis=1)   # the hand's goal: its Y along the hand
    times = np.unique(np.append(np.round(np.arange(-0.3, 0.9, 1 / 60), 6), [0.0, 0.11, 0.22, 0.44, 0.66]))
    locs, rots, tips = ST.goal_path(times, plan["R"], [], [(-1.0, 2.0)], grip, tip, wrist, R0, TARGETS, p,
                                    plan["fills"])
    at = {t: int(np.argmin(np.abs(times - t))) for t in (0.0, 0.11, 0.22, 0.44, 0.66)}
    for t, tg in ((0.0, "snare"), (0.22, "snare"), (0.66, "hat")):
        assert np.linalg.norm(tips[at[t]] - np.asarray(TARGETS[tg])) < 1e-6
    assert tips[at[0.11]][2] > TARGETS["snare"][2] + 0.12          # up a hand's length while the left strikes
    assert tips[at[0.44]][2] > TARGETS["hat"][2] + 0.12            # and up out of the fill until thrown onto the hat
    assert locs[at[0.11]][2] >= locs[at[0.0]][2]                   # the wrist bends: the forearm does not drop
    k = ST.bend_axis(grip, tip, wrist, R0)
    assert abs(abs(float(k @ across)) - 1.0) < 1e-9                # about the hand's own crosswise axis


def test_a_stop_holds_the_sticks_up_and_still_until_they_come_down_on_the_next_hit():
    strikes = [(19.9, "snare"), (20.0, "snare"), (21.34, "snare")]
    p = ST.params({})
    times = np.unique(np.append(np.arange(19.8, 21.5, 1 / 60), [21.34]))
    th, _i0, _i1, _w = ST.lift_curve(times, strikes, [(20.11, 21.1)], [(0.0, 30.0)], p)
    held = th[(times >= 20.115) & (times <= 21.1)]
    assert np.allclose(held, math.radians(p["up"]))
    assert th[int(np.argmin(np.abs(times - 21.34)))] < 1e-6


def test_the_kick_foot_is_down_on_each_kick_and_up_between():
    kicks = [0.0, 0.44, 0.88]
    t = np.array([0.0, 0.27, 0.44, 0.7, 0.88])
    h = ST.foot_lift(t, kicks, [], height=0.045)
    assert abs(h[0]) < 1e-9 and abs(h[2]) < 1e-9 and abs(h[4]) < 1e-9
    assert h[1] > 0.03 and h[3] > 0.03


def test_the_hat_foot_comes_up_before_the_hat_opens_and_down_on_its_close():
    t = np.array([0.80, 0.95, 1.0, 1.2, 1.36, 1.40, 1.5])
    h = ST.hat_lift(t, [(1.0, 1.4)], height=0.025)
    assert abs(h[0]) < 1e-9 and abs(h[-1]) < 1e-9                       # shut outside
    assert abs(h[2] - 0.025) < 1e-9 and abs(h[3] - 0.025) < 1e-9        # up ON the opening and through it
    assert 0.0 < h[1] < 0.025 and 0.0 < h[4] < 0.025                    # on its way up before it, down into its end
    assert abs(h[5]) < 1e-9                                             # down ON the close


def test_phased_steps_draw_a_pose_on_each_moment_and_keep_the_grid_elsewhere():
    assert STP.phased(100, 130, 60, 12) == STP.steps(100, 130, 60, 12) == [100, 105, 110, 115, 120, 125]
    s = STP.phased(100, 140, 60, 12, on=[112, 121.4, 300])
    assert 112 in s and 121 in s
    assert s == [100, 105, 112, 117, 121, 126, 131, 136]       # 110 dropped: 2 frames before 112; 117 .. 121 kept
    gaps = [b - a for a, b in itertools.pairwise(s)]
    assert min(gaps) >= STP.MIN_GAP
    w = STP.normalize([{"from": 0.0, "to": 1.0, "cast": "d", "on": [0.2]}], ["d"], 60, 361)[0]
    assert 373 in w["steps"]
