"""The paper room, bpy-free (mkmmd.core.paper_room and its meshes): the panels tile their walls, a panel moves first ON
its time and is out of sight half a second later (a torn one flies outward past the lens), a flap swings up and
outward, the pool of lamp light stays on its panels, the anchors sit where the room is, and the card and its paper
close."""
import numpy as np
import pytest

from mkmmd.blender.library.props import paper_room_parts as RP
from mkmmd.core import paper_room as R


def test_the_panels_tile_each_wall_and_bad_options_are_refused():
    O = R.options({})
    assert not set(R.ROLES) & set(R.DEFAULTS)                          # a colour role never shadows an option
    ps = R.panels(O)
    assert [sum(p["wall"] == w for p in ps) for w in R.WALLS] == [2, 3, 5, 4]
    for w in R.WALLS:
        row = [p for p in ps if p["wall"] == w]
        assert row[0]["u0"] == 0.0 and all(a["u1"] == pytest.approx(b["u0"]) for a, b in zip(row, row[1:]))
        assert row[-1]["u1"] == pytest.approx(O["width"] if w in ("front", "back") else O["depth"])
    back = [p for p in ps if p["wall"] == "back"]
    assert back[2]["window"] and back[2]["width"] == pytest.approx(O["window"]["panel"])
    left = [p for p in ps if p["wall"] == "left"]
    assert all(p["hinge"][0] == pytest.approx(0.5 * O["width"]) for p in left)          # left from inside: the +X wall
    assert left[0]["hinge"][1] > left[-1]["hinge"][1]                                    # numbered left to right
    bad = [{"panels": {"back": 4}}, {"off": {"left": [1.0, 2.0]}}, {"off": {"back": [{"t": 1.0, "tear": True}] + [None] * 4}},
           {"window": {"opening": [0.9, 0.75]}}, {"dress": {"left": [["letters"], [], []]}}, {"size": 3.0},
           {"house": {"at": [0.0, 200.0]}, "sky": True}, {"panels": {"back": 1}}, {"window": False},
           {"panels": {"left": 2.7}}, {"off": {"front": [{"t": 1.0, "tear": "no"}, None]}}, {"sky": {"night": "yes"}},
           {"dress": {"back": [[], [], ["lights"], [], []]}}, {"depth": 1.0, "panels": {"left": 12}, "dress": {"left": [["poster"]] * 12}}]
    for slots in bad:                                                    # refused, never a default or a clamp
        with pytest.raises(R.RoomError):
            R.options(slots)


def test_a_panel_moves_first_on_its_step_and_is_out_of_sight_half_a_second_later():
    O = R.options({"off": {"left": [3.6666, None, None], "front": [{"t": 0.5833, "tear": True}, None]}})
    p = next(q for q in R.panels(O) if q["name"] == "left0")
    t = np.array([3.5833, 3.6666, 3.75, 3.9166, 4.0833, 4.1666, 9.0])
    loc, rot, hidden = R.pose(O, p, t)
    assert np.allclose(loc[0], p["hinge"]) and np.degrees(rot[0, 0]) == 0.0           # still the step before
    assert np.degrees(rot[1, 0]) <= -8.0                                                # tipping ON its step
    assert np.all(np.diff(np.degrees(rot[1:5, 0])) < 0.0)                               # and on outward
    out = (loc[:, 0] - p["hinge"][0])                                                    # the left wall: outward +X
    assert out[4] > 0.05 and list(hidden) == [0, 0, 0, 0, 0, 1, 1]
    still = next(q for q in R.panels(O) if q["name"] == "left1")
    assert not R.pose(O, still, t)[2].any()


def test_a_torn_half_is_flung_at_the_lens_held_a_step_then_sweeps_past_on_every_frame_and_is_gone():
    """What the tear's picture needs frame by frame at 60 fps: a crack ON 35, at the lens 40 .. 44, two different poses
    sweeping on past it on 45 and 46 (keyed off the step grid), gone ON 47; without `crack` at the lens ON its step."""
    O = R.options({"off": {"front": [{"t": 0.5833, "tear": True},
                                     {"t": 1.4166, "tear": True, "crack": False, "sweep": 0.0666}]}})
    torn, other = (next(q for q in R.panels(O) if q["name"] == n) for n in ("front0", "front1"))
    frames = [34, 35, 40, 44, 45, 46, 47, 50]
    loc, rot, hidden = R.pose(O, torn, np.floor(np.array(frames) / 60.0 * 1e4) / 1e4)
    y = loc[:, 1]                                                                       # the lens is on -Y
    assert y[0] == pytest.approx(torn["hinge"][1]) and torn["hinge"][1] - 0.1 < y[1] < y[0]   # a crack ON its step
    assert np.allclose(loc[2], loc[3]) and np.allclose(rot[2], rot[3]) and y[2] < y[1] - 0.2  # held at the lens
    assert y[4] < y[3] and y[5] < y[4] and not np.allclose(rot[4], rot[5])                 # sweeping on, each frame
    assert list(hidden) == [0, 0, 0, 0, 0, 0, 1, 1]
    assert np.allclose(np.array(R.tear_times(O, torn, 60.0)) * 60.0, [45, 46, 47])
    loc1, rot1, hidden1 = R.pose(O, other, np.array([84, 85, 89, 93, 94]) / 60.0 + 1e-5)
    assert np.degrees(rot1[0, 2]) == pytest.approx(other["yaw"])
    assert abs(np.degrees(rot1[1, 2]) - other["yaw"]) > 30.0 and np.allclose(rot1[1], rot1[2])   # flung ON its step
    assert list(hidden1) == [0, 0, 0, 0, 1]
    far = R.options({"off": {"front": [{"t": 0.5833, "tear": True, "across": 0.5}, None]}})
    tf = next(q for q in R.panels(far) if q["name"] == "front0")
    assert R.pose(far, tf, [0.6666])[0][0, 0] < loc[2, 0] - 0.2                          # its torn edge further across
    for bad in ({"left": [{"t": 1.0, "crack": False}, None, None]}, {"front": [{"t": 1.0, "tear": True, "crack": 1}, None]},
                {"front": [{"t": 1.0, "tear": True, "sweep": 2.0}, None]}):
        with pytest.raises(R.RoomError):
            R.options({"off": bad})


def test_a_flap_swings_up_and_outward_and_the_lamp_pool_stays_on_its_panels():
    O = R.options({"off": {"ceiling": [19.4166, 21.3333]}, "glow": True})
    f0, f1 = R.flaps(O)
    sw, _drop, hidden = R.flap_motion(O, f0, np.array([19.3333, 19.4166, 19.6666, 20.5]))
    assert sw[0] == 0.0 and 0.0 < sw[1] < sw[2] and hidden[3] == 1.0
    m = RP.flap(O, f0, 1).rot(ry=60.0)                                                  # Ry(+) lifts the +X flap's edge
    assert m.V[:, 2].max() > 0.5 and m.V[:, 0].max() <= 2.0 * R.CARD                   # inward of its hinge
    for p in R.panels(O):
        for cx, cz, r, _ring in R.glow_discs(O, p):
            q = R.clip_box(R.disc(cx, cz, r), -0.5 * p["width"], 0.5 * p["width"], 0.0, O["height"])
            if q is not None:
                assert q[:, 0].min() >= -0.5 * p["width"] - 1e-9 and q[:, 0].max() <= 0.5 * p["width"] + 1e-9
    assert any(R.glow_discs(O, p) for p in R.panels(O) if p["wall"] == "right")
    assert not any(R.glow_discs(O, p) for p in R.panels(O) if p["wall"] == "left")      # the pool is the lamp's corner


def test_the_card_its_anchors_and_its_paper():
    O = R.options({"sky": True, "house": True})
    c = R.card("room", O, dict(R.ROLES))
    a = {x["name"]: x["point"] for x in c["use"]["anchor"]}
    assert a["seat"] == [0.0, 0.2, 0.5] and a["sill"][2] == pytest.approx(O["window"]["sill"] + 0.02)
    assert a["sill"][1] < R.back_y(O) and a["house_window"][1] == pytest.approx(60.0 - 0.012)
    assert {"wall_front", "left0", "back2", "right3", "ceiling1", "peep"} <= set(a)
    assert set(c["room"]["objects"]) >= {"sky_left", "sky_back", "sky_right", "sky_top", "house", "front0"}
    shade = {k for k in R.objects("room", O) if R.casts_shadow(k)}   # a backdrop 80 m out never shades the room
    assert {"floor", "front0", "ceiling1", "house"} <= shade and not shade & {"sky_top", "sky_back", "night_top"}
    for p in R.panels(O):
        m = RP.panel(O, p, 1)
        assert m.is_closed()
        x0, x1 = m.V[:, 0].min(), m.V[:, 0].max()
        assert x0 > -0.5 * p["width"] - 0.06 and x1 < 0.5 * p["width"] + 0.06            # nothing hangs off its card
        assert m.V[:, 1].max() <= R.CARD + 0.003                                          # all of it inside the wall
    assert RP.floor(O, 1).V[:, 2].max() < 0.003 and RP.house(O, 1).is_closed()


def test_a_time_between_steps_moves_on_the_step_that_holds_it_and_a_shot_may_light_itself():
    O = R.options({"off": {"left": [4.2166, 1.4167, None], "ceiling": [19.45, None]}})   # between steps, a hair up
    left0, left1 = (next(q for q in R.panels(O) if q["name"] == n) for n in ("left0", "left1"))
    steps = np.array([4.0833, 4.1666, 4.25, 1.3333, 1.4166])
    a = np.degrees(R.pose(O, left0, steps)[1][:, 0])
    assert a[0] == 0.0 and a[1] < -8.0 and a[2] < a[1]                         # ON 4.1666, the step holding 4.2166
    assert np.degrees(R.pose(O, left1, steps[3:])[1][:, 0]).tolist()[0] == 0.0
    assert np.degrees(R.pose(O, left1, steps[3:])[1][:, 0])[1] < -8.0           # 1.4167 is the step 17 / 12
    sw = R.flap_motion(O, R.flaps(O)[0], np.array([19.3333, 19.4166]))[0]
    assert sw[0] == 0.0 and sw[1] > 0.0
    r0, r1 = (R.panel_motion(R.options({"off": {"right": [3.0, 3.0, None, None]}}), q, np.array([3.1666]))[1]
              for q in R.panels(R.options({"off": {"right": [3.0, 3.0, None, None]}}))[10:12])
    assert r0[0] != r1[0]                                                       # two panels on one time wobble apart
    from mkmmd.core import palette as PAL
    from mkmmd.core import shotstyle as SS
    pal = PAL.get("rose-pine-dawn")
    plain = SS.normalize_vector({"style": "vector"}, pal, project={})
    assert SS.normalize_vector({"style": "vector", "light": [0.0, 0.0, 1.0]}, pal, project={})["light"] == [0.0, 0.0, 1.0]
    assert plain["light"] == list(SS.VECTOR_LIGHT)
    for bad in ("101", [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 2.0]):
        with pytest.raises(SS.StyleError):
            SS.normalize_vector({"style": "vector", "light": bad}, pal, project={})


def test_a_door_is_notched_out_of_its_panel_and_its_leaf_swings_inward_on_its_keys():
    O = R.options({"panels": {"left": 4}, "door": [{"width": 0.62, "open": [[1.0, 0.0], [1.0833, 1.0]]},
                                                   {"name": "closet", "wall": "back", "width": 0.3}],
                   "dress": {"back": [["photos"], ["lights"], [], ["poster"], []]}})
    assert not set(R.DOOR_ROLES) & set(R.DEFAULTS)
    d = O["doors"][0]
    p = next(q for q in R.panels(O) if R.door_on(O, q) is d)
    assert (p["wall"], p["k"]) == ("left", 3)                          # the left wall's front-most panel
    assert (O["doors"][1]["wall"], O["doors"][1]["panel"]) == ("back", 4)   # the back's last, never the window's
    (x0, z0), (x1, z1) = R.door_opening(d)
    ring = R.door_outline(O, p, d)
    assert [x0, 0.0] in ring.tolist() and [x1, z1] in ring.tolist()
    assert R._area(ring) == pytest.approx(p["width"] * O["height"] - (x1 - x0) * z1)
    assert list(R.door_openness(d, [0.5, 1.0, 1.0833, 2.0])) == [0.0, 0.0, 1.0, 1.0]
    leaf = RP.door_leaf(d, 1)
    lo, hi = leaf.bbox()
    assert hi[0] <= 0.01 and lo[0] == pytest.approx(-(x1 - x0) + 0.01, abs=0.01)   # reaches from a right hinge
    assert R.objects("room", O)["closet"] == "room_closet"
    assert {"door", "closet"} <= {a["name"] for a in R.card("room", O, {})["use"]["anchor"]}
    with pytest.raises(R.RoomError, match="window"):
        R.options({"door": {"wall": "back", "panel": 2, "width": 0.3}})
    with pytest.raises(R.RoomError, match="does not fit"):
        R.options({"door": {"width": 1.2}})
    with pytest.raises(R.RoomError, match="nothing but its door"):
        R.options({"panels": {"left": 4}, "door": {"width": 0.6}, "dress": {"left": [[], [], [], ["poster"]]}})


def test_a_box_round_a_seat_meets_at_its_corners_shows_with_its_wall_and_a_panel_near_its_face_sinks():
    seat = [-0.68, 0.3, 1.13]
    O = R.options({"width": 3.2, "depth": 4.0, "front": -1.6, "panels": {"front": 2, "left": 4, "back": 5, "right": 3},
                   "off": {"left": [3.6666, None, None, None], "right": [1.0, None, None]},
                   "sky": {"front": False, "box": {"at": seat, "half": 2.45, "gone": 9.0}},
                   "glow": {"at": [-1.48, 0.82, 1.0], "on": 2.0, "tops": [[-1.5, -0.3, -0.9, 0.9, 0.74]]}})
    faces = {s: RP.sky_box(O, s).V for s in R.BOX_SIDES}
    for s, V in faces.items():                       # each face 2 half wide, 1.5 half tall, half out from the seat
        span = V.max(axis=0) - V.min(axis=0)
        assert sorted(span) == pytest.approx([0.0, 1.5 * 2.45, 2 * 2.45], abs=0.005)
        assert 0.5 * (V[:, 2].max() + V[:, 2].min()) == pytest.approx(seat[2])
    back_corners = {tuple(np.round(v[:2], 6)) for v in faces["back"]}
    assert {tuple(np.round(v[:2], 6)) for v in faces["left"]} & back_corners           # they meet at the corners
    assert {tuple(np.round(v[:2], 6)) for v in faces["right"]} & back_corners
    t = np.array([90, 215, 220, 534, 540]) / 60.0                   # frames: the builder keys exact frame times
    assert list(R.box_hidden(O, "left", t)) == [1, 1, 0, 0, 1] and list(R.box_hidden(O, "back", t)) == [1] * 5
    assert R.night_gone(O, "left") == 3.6666
    p = next(q for q in R.panels(O) if q["name"] == "left0")      # its face 0.17 m out: it may not tip into it
    loc, rot, hidden = R.pose(O, p, np.array([220, 225, 235, 245, 250]) / 60.0)
    top_out = loc[:, 0] - p["hinge"][0] + O["height"] * np.sin(-rot[:, 0])
    assert top_out.max() < R.box_clearance(O, "left") and loc[3, 2] < -1.0 and hidden[-1] == 1
    pooled = R.pool_panels(O)                         # the lamp's pool, its own objects, out of sight until `on`
    assert pooled and all(f"pool_{p['name']}" in R.objects("room", O) for p in pooled)
    assert RP.skirt(O).V[:, 2].min() < -O["height"] and RP.skirt(O).V[:, 1].max() < O["front"]   # hides the sinking
    assert list(R.pool_hidden(O, np.array([115, 120]) / 60.0)) == [1, 0]
    top = RP.pool_top(O, 0, 1).V                      # the pool on the desk: on its top, inside it
    assert "pool_top0" in R.objects("room", O) and top[:, 2].min() > 0.74 and top[:, 0].max() <= -0.9 + 0.005
    with pytest.raises(R.RoomError):
        R.options({"width": 3.2, "sky": {"box": {"at": seat, "half": 0.6}}})
