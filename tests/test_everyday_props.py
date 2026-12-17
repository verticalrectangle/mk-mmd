"""The everyday props (mkmmd/core/everyday_props.py) and the sneakers' badge, bpy-free: what a shot relies on."""
import numpy as np

from mkmmd.core import everyday_props as EP
from mkmmd.model.parts import sneakers as SN


def test_the_hat_has_holes_where_ears_go_and_a_lip_round_each():
    o = EP.hat_options({"holes": [[0.06, -0.02, 0.03, 0.02]]})
    brim, wall, top, band, lip = EP.hat_meshes(o)
    cen = top.V[top.Q].mean(1)
    inside = ((cen[:, 0] - 0.06) / 0.03) ** 2 + ((cen[:, 1] + 0.02) / 0.02) ** 2 < 0.8
    assert not inside.any()                                   # nothing of the crown's top over the hole
    r = np.hypot((lip.V[:, 0] - 0.06) / 0.03, (lip.V[:, 1] + 0.02) / 0.02)
    assert abs(np.median(r) - 1.0) < 0.15                      # the lip rings the hole
    card = EP.hat_card("hat", o, EP.HAT_ROLES)
    a = {x["name"]: x["point"] for x in card["use"]["anchor"]}
    assert 0.0 < a["post"][2] < a["crown"][2]                  # a post holds it from inside, under the top
    assert a["ear_0"][:2] == [0.06, -0.02]


def test_a_cut_takes_the_paper_out_of_every_part_it_meets_and_rolls_its_edge():
    cut = [0.12, -0.08, 0.05, 0.03, -0.1, 0.3, -30]               # across the crown's front corner and the brim
    o = EP.hat_options({"holes": [], "cuts": [cut], "crown": "gold"})
    ms = EP.hat_meshes(o)
    brim, wall, top, band = ms[:4]
    for m in (brim, wall, top):
        assert not EP._in_cuts(o, m.V[m.Q].mean(1)).any()        # no paper left inside it
    full = EP.hat_meshes(EP.hat_options({"holes": [], "cuts": [[0.0, 0.0, 0.001, 0.001, 9.0, 9.1]]}))
    assert len(brim.Q) < len(full[0].Q) and len(wall.Q) < len(full[1].Q)   # brim and wall both cut
    lips = ms[4:]
    assert lips and all(set(m.Qm.tolist()) == {EP.HAT_MATS.index("lip")} for m in lips)
    near = EP.hat_options({"cuts": [[*cut[:2], cut[2] + 0.006, cut[3] + 0.006, *cut[4:]]]})
    assert all(EP._in_cuts(near, m.V).mean() > 0.5 for m in lips)  # the lips lie along the cut's edge
    assert set(wall.Qm.tolist()) == set(top.Qm.tolist()) == {EP.hat_mats(o).index("crown")}
    assert set(brim.Qm.tolist()) == {EP.HAT_MATS.index("card")}


def test_a_ball_is_on_its_mark_on_its_moment_then_comes_to_rest_on_the_floor():
    o = EP.ball_options({"throw": {"t": 1.0, "from": [2.0, -1.0, 1.8], "to": [0.1, 0.2, 1.3],
                                   "bounce": [0.5, -0.3, 1.0], "floor": 0.0, "flight": 0.4}})
    pos, _rot, vis = EP.ball_motion(o, np.array([0.5, 0.6, 1.0, 3.0, 4.0]))
    assert not vis[0] and vis[1:].all()                        # hidden until it sets off (t - flight)
    np.testing.assert_allclose(pos[1], [2.0, -1.0, 1.8], atol=1e-9)
    np.testing.assert_allclose(pos[2], [0.1, 0.2, 1.3], atol=1e-9)
    np.testing.assert_allclose(pos[3], pos[4], atol=1e-9)      # still
    assert abs(pos[4][2] - 0.85 * o["radius"]) < 1e-9          # on the floor


def test_a_dropped_bag_lands_on_its_moment_and_lies_on_its_back():
    o = EP.bag_options({"drop": [2.0, 0.8]})
    half = EP.BAG["size"][2] / 2
    t = np.array([2.0 - EP.bag_fall(o) - 0.05, 2.0 - EP.bag_fall(o), 1.9, 2.0, 3.0])
    loc, rx, vis = EP.bag_motion(o, t)
    assert not vis[0] and vis[1:].all()
    assert abs(loc[1, 2] - half - 0.8) < 1e-9                  # it leaves the hand 0.8 m up
    assert loc[2, 2] > half and abs(loc[3, 2] - half) < 1e-9   # still falling a step before, on the floor ON t
    assert rx[4] == 90.0 and abs(loc[4, 2] - 0.03) < 1e-9      # on its back, on its loose straps


def test_fitted_straps_lie_on_the_given_path_as_flat_bands_mirrored_and_apart_from_the_bag():
    path = [[0.07, 0.0, 0.13, 0, 1, 0], [0.064, -0.04, 0.22, 0, 0, 1], [0.064, -0.15, 0.10, 0, -1, 0],
            [0.12, -0.05, 0.04, 1, 0, 0], [0.11, 0.02, -0.10, 1, 0, 0]]
    o = EP.bag_options({"size": 0.8, "strap_path": path, "fit": {"width": 0.03}})
    straps = EP.bag_strap_meshes(o)
    assert len(straps) == 2
    for side, m in zip((1, -1), straps):
        V = m.V
        assert (np.sign(V[:, 0]) == side).all()                        # one per side, mirrored in x
        top = V[np.argmax(V[:, 2])]
        assert abs(top[2] - 0.22) < 0.006 and abs(top[1] + 0.04) < 0.03  # over the given top, not scaled by size
        assert m.volume() < 0.03 * 0.0041 * 1.0 and m.volume() > 0       # a thin band, closed
    # the bag object carries no strap with a fitted path; without one it keeps its tube straps
    assert len(EP.bag_meshes(o)) == 3 and len(EP.bag_meshes(EP.bag_options({}))) == 5
    assert EP.bag_strap_meshes(EP.bag_options({})) == []


def test_the_closet_door_is_shut_then_open_on_its_moment():
    o = EP.closet_options({"open": [5.0, 0.4]})
    a = EP.door_angle(o, np.array([4.0, 4.6, 5.0]))
    assert a[0] == 0.0 and a[1] == 0.0 and abs(a[2] - 100.0) < 1e-9


def test_the_badge_sits_round_and_just_over_the_canvas_where_it_is_asked():
    J, K1, R = 72, 11, 0.05                                    # a straight shaft: u round it from the heel, v up
    th = np.linspace(0.0, 2 * np.pi, J, endpoint=False) + np.pi        # u = 0 at the heel (-y... any start works)
    z = np.linspace(0.0, 0.10, K1)
    P = np.stack([R * np.cos(th)[:, None] * np.ones(K1), R * np.sin(th)[:, None] * np.ones(K1),
                  np.ones(J)[:, None] * z], -1)
    N = P * [1.0, 1.0, 0.0] / R
    uu = np.linspace(0.0, 1.0, J + 1)
    p = SN.badge_patch(P, N, uu, {"at": [0.0, 0.5], "r": [10.0, 0.08], "lift": 0.001}, 1.0)
    rad = np.hypot(p.v[:, 0], p.v[:, 1])
    np.testing.assert_allclose(rad, R + 0.001, atol=2e-4)      # on the canvas, lifted
    mid = p.v.mean(0)
    toe = P[J // 2, 5]                                         # u = 0.5 is the toe
    assert np.linalg.norm(mid[:2] / np.linalg.norm(mid[:2]) - toe[:2] / R) < 0.02 and abs(mid[2] - 0.05) < 2e-3
    assert SN.DEFAULTS["badge"]["enabled"] is False            # off unless asked: the default shoe is unchanged
    assert SN.mat_names(SN.DEFAULTS) == [SN.MAT_UPPER, SN.MAT_SOLE]
