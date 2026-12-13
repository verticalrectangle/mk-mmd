"""Yarn ([[yarn]], mkmmd.core.yarn): what an entry refuses, the sag and the snaps landing on the pose held on their
time, the ball jerked and springing back, the twang trading sides pose by pose, the thread hanging from the knot to
the ball's side, and the ball paying out (turning, a little smaller) as the ends part."""
import math
import re

import numpy as np
import pytest

from mkmmd.core import yarn as YN

TIE = "guitar:strap_top"
BALL = {"at": {"cast": "friend", "point": [0.0, -0.25, 0.66]}, "size": 0.09}


def entry(**kw):
    return {"name": "yarn", "from": TIE, "ball": BALL, **kw}


@pytest.mark.parametrize("spec, frag", [
    ({"from": TIE, "ball": BALL}, "needs `name`"),
    (entry(ball={"size": 0.09}), "needs `at`"),
    (entry(knot=1), "unknown keys ['knot']"),
    (entry(sag="slack"), "keys [[t, value], ...]"),
    (entry(taut=[{"t": 2.0, "until": 1.0}]), "until = 1 is not after t = 2"),
    (entry(taut=[{"until": 3.0}]), "needs `t`"),
    (entry(bow={"loops": 2}), "unknown keys ['loops']"),
    (entry(**{"from": 3}), "a target"),
    (entry(via=[{"at": [0.0, 1.0, 0.5]}] * 13), "13 points; at most 12"),
])
def test_bad_entries_say_what_is_wrong(spec, frag):
    with pytest.raises(YN.YarnError, match=re.escape(frag)):
        YN.normalize(spec)


def test_a_snap_lands_on_the_pose_held_on_its_time_and_the_sag_eases_back_after_until():
    P = YN.normalize(entry(sag=0.3, taut=[{"t": 1.03, "until": 2.0, "ease": 0.5}]))
    ts = np.arange(0.0, 3.0, 1.0 / 12.0)
    h = YN.sag(P, ts)
    held = YN.held_index(ts, 1.03)                       # the pose shown at 1.0 holds the frame of 1.03
    assert ts[held] == pytest.approx(1.0)
    assert h[held - 1] == pytest.approx(0.3) and h[held] == 0.0
    assert np.all(h[(ts >= 1.0) & (ts < 2.0)] == 0.0)
    after = h[ts >= 2.0]
    assert np.all(np.diff(after) >= -1e-12) and after[-1] == pytest.approx(0.3)


def test_the_snap_jerks_the_ball_toward_the_tie_and_the_thread_whips_the_other_way_each_pose():
    P = YN.normalize(entry(sag=0.3, taut=[{"t": 1.0, "jerk": 0.05}]))
    ts = np.arange(0.0, 2.0, 1.0 / 12.0)
    A = np.tile([0.0, 0.0, 1.1], (len(ts), 1))
    C = np.tile([0.35, -2.25, 0.3], (len(ts), 1))
    res = YN.plan(P, ts, A, C, 12)
    i = YN.held_index(ts, 1.0)
    toward = (A[i] - C[i]) / np.linalg.norm(A[i] - C[i])
    assert (res["ball"][i] - C[i]) @ toward == pytest.approx(0.05, abs=1e-9)    # ON the snap, the full jerk
    assert abs(res["jerk"][i + 3]) < 0.01                                      # and back within a quarter second
    tw = res["twang"][i + 1:i + 5]
    assert np.all(np.sign(tw[:-1]) == -np.sign(tw[1:])) and abs(tw[0]) > abs(tw[-1]) > 0
    assert res["snaps"] == [{"t": 1.0, "pose": 1.0, "took_m": 0.3}]


def test_the_thread_hangs_from_the_knot_to_the_balls_side_as_deep_as_its_sag():
    P = YN.normalize(entry(sag=0.25))
    ts = np.array([0.0])
    A, C = np.array([[0.0, 0.0, 1.1]]), np.array([[0.0, -2.0, 0.3]])
    res = YN.plan(P, ts, A, C)
    pts = res["points"][0]
    assert len(pts) == YN.POINTS and np.allclose(pts[0], A[0])
    assert np.linalg.norm(pts[-1] - C[0]) == pytest.approx(0.045, abs=1e-9)    # on the ball's surface
    mid = 0.5 * (pts[0] + pts[-1])
    assert mid[2] - pts[YN.POINTS // 2][2] == pytest.approx(0.25, abs=0.02)


def test_the_ball_pays_out_as_the_ends_part_turning_and_a_little_smaller():
    P = YN.normalize(entry(sag=0.0, ball={**BALL, "holds": 30.0}))
    ts = np.arange(0.0, 2.0, 1.0 / 12.0)
    A = np.tile([0.0, 0.0, 1.1], (len(ts), 1))
    C = np.tile([0.0, -1.0, 0.3], (len(ts), 1))
    C[:, 1] -= np.linspace(0.0, 6.0, len(ts))                                   # 6 m further apart
    res = YN.plan(P, ts, A, C)
    assert res["paid"][-1] == pytest.approx(res["span"][-1] - res["span"][0], abs=1e-6) and res["paid"][-1] > 5.5
    assert 0.9 < res["radius"][-1] / res["radius"][0] < 0.95
    Rs = res["rot"]                       # each pose turns it on by what it paid, at most SPIN (more strobes on twos)
    steps = [math.acos(np.clip((np.trace(b @ a.T) - 1.0) / 2.0, -1.0, 1.0)) for a, b in zip(Rs, Rs[1:])]
    want = np.minimum(np.abs(np.diff(res["paid"])) / res["radius"][:-1], YN.SPIN)
    assert np.allclose(steps, want, atol=1e-6) and max(steps) == pytest.approx(YN.SPIN)


def test_shows_windows_and_the_meshes():
    P = YN.normalize(entry(shows=[[1.0, 2.0]]))
    assert YN.shown(P, [0.5, 1.0, 1.99, 2.0]).tolist() == [False, True, True, False]
    ball = YN.ball_mesh(0.04)
    assert set(np.unique(np.concatenate([ball.Qm, ball.Tm]))) == {0, 1}
    assert np.abs(np.linalg.norm(ball.V, axis=1) - 1.0).max() < 0.1            # strands lie on the unit sphere
    bow = YN.bow_mesh(P["bow"], 0.002)
    assert bow.nfaces > 0 and np.abs(bow.V).max() < 0.1


def test_the_ball_changes_hands_on_the_pose_held_on_its_key():
    seated, standing = ["cast:a.wrist.L", "cast:a.wrist.R"], ["cast:b.wrist.L", "cast:b.wrist.R"]
    P = YN.normalize(entry(ball={"at": seated, "offset": [0.0, 0.05, 0.02],
                                 "keys": [{"t": 15.8, "at": standing}, {"t": 22.85, "at": seated, "offset": [0, 0, 0]}]}))
    assert P["ball"]["at"] == seated and P["ball"]["keys"][0]["offset"] == [0.0, 0.05, 0.02]   # a key keeps the offset
    ts = np.arange(15.5, 23.0, 1.0 / 12.0)
    rides = YN.ball_rides(P, ts)
    held = YN.held_index(ts, 15.8)                       # the pose at 15.75 holds the cut's first frame
    assert ts[held] == pytest.approx(15.75)
    assert rides[held - 1][0] == seated and rides[held][0] == standing
    assert rides[-1] == (seated, [0.0, 0.0, 0.0])
    with pytest.raises(YN.YarnError, match=re.escape("needs `t`")):
        YN.normalize(entry(ball={"at": seated, "keys": [{"at": standing}]}))


def test_a_hung_bauble_swings_after_its_fist_and_settles_under_it_with_the_cord_ending_in_the_fist():
    P = YN.normalize(entry(ball={**BALL, "shape": "bauble", "size": 0.06}, bow=False))
    ts = np.arange(0.0, 4.0, 1.0 / 60.0)
    C = np.zeros((len(ts), 3))
    C[:, 0] = np.where(ts < 1.0, 0.0, np.minimum((ts - 1.0) / 0.2, 1.0) * 0.3)     # the fist swept 0.3 m aside
    A = C + (0.0, 0.0, 0.6)
    res = YN.plan(P, ts, A, C)
    L = 0.03 * YN.BAUBLE_TOP
    d = res["ball"] - C
    assert np.allclose(np.linalg.norm(d, axis=1), L, atol=1e-6)             # hung by its hook from the fist
    assert np.allclose(res["points"][:, -1], C, atol=1e-9)                 # the cord ends in the fist
    lag = d[(ts > 1.05) & (ts < 1.3), 0]
    assert lag.min() < -0.25 * L                                            # it trails the sweep ...
    assert abs(d[-1, 0]) < 0.02 * L and d[-1, 2] < -0.99 * L                # ... and hangs straight again
    up = res["rot"][:, :, 2]                                                # its cap toward the fist
    assert np.allclose(np.einsum("ij,ij->i", up, -d / L), 1.0, atol=1e-6)
    assert np.allclose(res["radius"], 0.03)                                 # never wound off


def test_beads_swell_one_in_every_few_on_each_pulse_peaking_on_its_time():
    P = YN.normalize(entry(beads={"count": 9, "every": 3, "pulse": [1.0, 2.0], "gain": 0.5}))
    ts = np.arange(0.0, 3.0, 1.0 / 60.0)
    pts = np.linspace((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), YN.POINTS)[None].repeat(len(ts), 0)
    at, scale = YN.beads(P, ts, pts)
    assert at.shape == (len(ts), 9, 3) and np.all(np.diff(at[0, :, 2]) < 0)   # strung along it from the tie
    on1, on2 = np.argmin(abs(ts - 1.0)), np.argmin(abs(ts - 2.0))
    assert np.allclose(scale[on1, [0, 3, 6]], 1.5) and np.allclose(scale[on1, [1, 2, 4]], 1.0, atol=0.01)
    assert np.allclose(scale[on2, [1, 4, 7]], 1.5, atol=0.01)                # the next bead of each three
    assert np.all(scale[np.argmin(abs(ts - 0.8)), :] < 1.001)                 # nothing before the attack


def test_a_bauble_whose_fist_jumps_hangs_still_under_its_new_place():
    P = YN.normalize(entry(ball={**BALL, "shape": "bauble", "size": 0.06}, bow=False))
    ts = np.arange(0.0, 2.0, 1.0 / 60.0)
    C = np.zeros((len(ts), 3))
    C[ts >= 1.0] = (2.0, -0.5, 1.3)                                         # a cut moves her 2.4 m in one frame
    res = YN.plan(P, ts, C + (0.0, 0.0, 0.6), C)
    after = ts >= 1.0
    hang = res["ball"][after] - C[after]
    assert np.allclose(hang, (0.0, 0.0, -0.03 * YN.BAUBLE_TOP), atol=1e-9)   # at rest under it: no phantom swing


def test_a_thread_over_via_points_lies_on_each_and_hangs_its_own_sag_between_and_snaps_taut_all_along():
    """A cord from a finger over a pillow and a sill to a far window: it passes through each via point, every run sags
    by its own keys (none above its chord), the long run keeps most of the points, and a snap straightens every run."""
    P = YN.normalize({"name": "red", "from": TIE, "ball": {"at": [0.0, 60.0, 2.0], "shape": "none"}, "sag": 1.5,
                      "via": [{"at": [0.0, 1.4, 0.6], "sag": 0.05}, {"at": [0.0, 1.8, 1.0], "sag": 0.03}],
                      "taut": [{"t": 1.0, "until": 1.2}]})
    ts = np.arange(0.0, 2.0, 1.0 / 12.0)
    n = len(ts)
    A, V1, V2, C = (np.tile(p, (n, 1)) for p in ([0.3, 0.0, 0.75], [0.0, 1.4, 0.6], [0.0, 1.8, 1.0], [0.0, 60.0, 2.0]))
    res = YN.plan(P, ts, A, C, 12, [V1, V2])
    pts = res["points"]
    assert pts.shape == (n, YN.POINTS, 3)
    ns = YN.shares([float(np.linalg.norm(V1[0] - A[0])), 0.566, float(np.linalg.norm(C[0] - V2[0]))])
    k1, k2 = ns[0], ns[0] + ns[1]
    assert np.allclose(pts[:, 0], A) and np.allclose(pts[:, k1], V1) and np.allclose(pts[:, k2], V2)
    assert np.allclose(pts[:, -1], C) and ns[2] > 25 and min(ns) >= 3
    slack, held = YN.held_index(ts, 0.5), YN.held_index(ts, 1.0)
    mid = pts[slack, (k2 + YN.POINTS - 1) // 2]
    assert 1.0 < float(np.interp(mid[1], [1.8, 60.0], [1.0, 2.0]) - mid[2]) < 1.6       # the long run sags ~1.5 m
    room = pts[slack, k1 // 2]
    assert float(np.interp(room[1], [0.0, 1.4], [0.75, 0.6]) - room[2]) < 0.06          # the pillow run, a few cm
    line = pts[held, k2:]
    chord = np.linspace(V2[0], C[0], len(line))
    assert np.abs(line - chord).max() < 1e-6 and res["sag"][held] == 0.0               # taut: straight all along
    plain = YN.plan(YN.normalize({"name": "red", "from": TIE, "ball": {"at": [0.0, 60.0, 2.0], "shape": "none"}}),
                    ts, A, C)
    assert plain["points"].shape == (n, YN.POINTS, 3)


def test_a_ball_of_yarn_over_a_via_point_takes_its_numbers_from_the_last_run():
    """With a ball of yarn and a via point, the ball is the last run's: the tie walking 1 m off leaves the run from the
    via point to the ball (its span, the ball's size, the side the thread leaves it on: square to the way to the via
    point) as it was, while the whole thread pays out."""
    P = YN.normalize(entry(sag=0.05, ball={**BALL, "shape": "yarn"}, via=[{"at": [0.0, 1.4, 0.6], "sag": 0.05}]))
    ts = np.arange(0.0, 2.0, 1.0 / 12.0)
    n = len(ts)
    A = np.tile([0.3, 0.0, 0.75], (n, 1))
    A[:, 0] += np.linspace(0.0, 1.0, n)
    V, C = np.tile([0.0, 1.4, 0.6], (n, 1)), np.tile([0.0, 3.0, 0.3], (n, 1))
    res = YN.plan(P, ts, A, C, 12, [V])
    assert np.allclose(res["span"], res["span"][0]) and np.allclose(res["radius"], res["radius"][0])
    off = res["points"][:, -1] - res["ball"]
    assert np.allclose(np.linalg.norm(off, axis=1), res["radius"])
    assert np.abs(np.einsum("ij,ij->i", off, V - res["ball"])).max() < 1e-9
    assert np.abs(np.einsum("ij,ij->i", off, A - res["ball"])).min() > 1e-3
    assert res["paid"][-1] > 0.4
