"""The quad insert (`[[insert]] shape = "quad"`; mkmmd.core.quad and its hooks in mkmmd.core.transition and
mkmmd.project): a window pinned to four scene points. Its plan (the dive's checks, the plates and points each frame asks
for), the widened view's plate shot, the homography mkr-post maps through, and the dive's end: through a pinhole camera
at the pose the dive keys on its last frame the opening's middle is the frame, pixel for pixel. Fixtures use made-up
shot names; the opening is a toy theatre's from the table's numbers."""
import math

import pytest

from mkmmd.core import palette as PAL
from mkmmd.core import quad as QD
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
DAWN = PAL.get("rose-pine-dawn")
SIZE = (108, 192)
CORNERS = [[-0.15, -0.60, 0.93], [0.15, -0.60, 0.93], [0.15, -0.60, 0.71], [-0.15, -0.60, 0.71]]
DIVE = {"from": 2.0, "to": 4.0, "shot": "n", "shape": "quad", "corners": CORNERS, "out": "dive", "dive": {"dur": 1.0}}


def project(inserts, frame=None):
    n = {"name": "n", "from": 4.0, "to": 6.0, "lens": 50}
    if frame is not None:
        n["frame"] = frame
    data = {"output": [{"name": "9x16", "size": list(SIZE)}],
            "shot": [{"name": "h", "from": 0.0, "to": 4.0}, n], "insert": list(inserts)}
    QD.add_wide_shots(data)
    return data


def plan(*inserts):
    return TR.plan(project(inserts), FPS, F0, DAWN)


def look_at(pos, aim, lens, size, roll=0.0):
    """A pinhole camera (the shots' sensor: 36 mm on the long side) -> world point to (x, y, depth) in px, pixel
    centres on integers."""
    f = QD.unit(QD.sub(aim, pos))
    right = QD.unit(QD.cross(f, [0.0, 0.0, 1.0]))
    up = QD.cross(right, f)
    tx, ty = QD._half_tan(lens, size)

    def project_(p):
        d = QD.sub(p, pos)
        z = QD.dot(d, f)
        x, y = QD.dot(d, right) / z / tx, QD.dot(d, up) / z / ty
        return ((x + 1) / 2 * size[0] - 0.5, (1 - y) / 2 * size[1] - 0.5, z)
    return project_


def uv(h, x, y):
    q = (x, y, 1.0)
    w = sum(h[6 + k] * q[k] for k in range(3))
    return (sum(h[k] * q[k] for k in range(3)) / w, sum(h[3 + k] * q[k] for k in range(3)) / w)


def test_the_widened_view_is_the_shots_camera_with_a_shorter_lens():
    data = project([DIVE], frame={"subject": "cast:x", "fill": 0.5})
    wide = next(s for s in data["shot"] if s["name"] == QD.wide_name("n"))
    s = (0.30 / 0.22) / (SIZE[0] / SIZE[1])                     # the opening's aspect over the frame's
    assert wide["plate"] is True
    assert wide["aspect"]["9x16"]["lens"] == pytest.approx(50 / s)
    assert wide["aspect"]["9x16"]["frame"]["fill"] == pytest.approx(0.5 / s)   # a solved lens: s times shorter


def test_corners_in_a_props_frame_follow_the_prop():
    local = [{"prop": "toy", "point": [x, -0.10, z]} for x, z in ((-0.15, 0.27), (0.15, 0.27), (0.15, 0.05), (-0.15, 0.05))]
    data = project([{**DIVE, "corners": local}])
    data["prop"] = [{"name": "toy", "card": "library:x", "at": [0.0, -0.29, 0.66], "scale": 0.70}]
    QD.add_wide_shots(data)                                     # as the project is read: the props are there
    ins = TR.plan(data, FPS, F0, DAWN)["inserts"][0]
    want = [[-0.105, -0.36, 0.849], [0.105, -0.36, 0.849], [0.105, -0.36, 0.695], [-0.105, -0.36, 0.695]]
    assert ins["corners"] == [pytest.approx(w) for w in want]
    data["prop"][0].update(at=[0.4, 0.2, 0.66], yaw=90)          # moved and turned: the opening goes with it
    ins = TR.plan(data, FPS, F0, DAWN)["inserts"][0]
    assert ins["corners"][0] == pytest.approx([0.4 + 0.07, 0.2 - 0.105, 0.849])
    data["prop"][0]["place"] = {"on": "table"}
    with pytest.raises(TR.TransitionError, match="world points"):
        TR.plan(data, FPS, F0, DAWN)


def test_the_plan_checks_the_dive_against_the_cut():
    with pytest.raises(TR.TransitionError, match="must be that shot"):
        plan({**DIVE, "to": 3.5})                               # no shot starts at `to`
    with pytest.raises(TR.TransitionError, match="crosses itself"):
        plan({**DIVE, "corners": [CORNERS[0], CORNERS[1], CORNERS[3], CORNERS[2]]})
    with pytest.raises(TR.TransitionError, match="host shot's own start"):
        plan({**DIVE, "from": 2.0, "to": 3.0, "shot": "n", "out": "cut", "in": "dive"})


def test_an_entry_on_a_shot_draws_on_its_frames_and_its_plates():
    data = project([{k: v for k, v in DIVE.items() if k not in ("out", "dive")}])     # no dive: a plain window
    data["fx"] = [{"kind": "tint", "from": 1.0, "to": 6.0, "shots": "n", "color": "love"}]
    pl = TR.plan(data, FPS, F0, DAWN)
    fx, ins = pl["fx"][0], pl["inserts"][0]
    assert (fx["f0"], fx["f1"]) == (TR.frame_of(4.0, FPS, F0), TR.frame_of(6.0, FPS, F0))   # n's run of the cut
    assert (fx["plate_f0"], fx["plate_f1"]) == (TR.frame_of(1.0, FPS, F0), TR.frame_of(6.0, FPS, F0))
    dem = TR.demands(pl)
    for f in range(ins["f0"], ins["f1"]):                       # the shot's own plate alone: the effect is drawn on it
        assert {it["shot"] for it in dem[f] if it["kind"] == "plate"} == {"n"}
    data["fx"][0]["shots"] = ["nobody"]
    with pytest.raises(TR.TransitionError, match="nobody"):
        TR.plan(data, FPS, F0, DAWN)


def test_an_opening_of_the_frames_shape_shows_the_shots_own_plate_alone():
    h = 0.20                                                    # a booth's clear opening, exactly the frame's shape
    w = h * SIZE[0] / SIZE[1]
    tall = [[-w / 2, -0.6, 0.9], [w / 2, -0.6, 0.9], [w / 2, -0.6, 0.9 - h], [-w / 2, -0.6, 0.9 - h]]
    data = project([{**DIVE, "corners": tall}])
    assert QD.wide_name("n") not in {s["name"] for s in data["shot"]}      # no widened plate is made or rendered
    pl = TR.plan(data, FPS, F0, DAWN)
    ins = pl["inserts"][0]
    assert ins["wide"] is False and QD.layout_of(ins, SIZE)["s"] == pytest.approx(1.0)
    dem = TR.demands(pl)
    assert all({it["shot"] for it in dem[f] if it["kind"] == "plate"} == {"n"} for f in range(ins["f0"], ins["f1"]))


def test_the_narrow_plate_is_asked_for_on_the_dives_frames_only():
    pl = plan({**DIVE, "front": ["box_valance*"]})
    ins = pl["inserts"][0]
    dem = TR.demands(pl)
    dive = set(QD.dive_frames(ins))
    assert len(dive) == 30 and max(dive) == ins["f1"] - 1
    for f in range(ins["f0"], ins["f1"]):
        shots = {it["shot"] for it in dem[f] if it["kind"] == "plate"}
        assert shots == ({"n__wide", "n"} if f in dive else {"n__wide"})
        assert sorted(it["key"] for it in dem[f] if it["kind"] == "point") == QD.point_keys(ins)
        assert any(it["kind"] == "figure" and it["shot"] == "h" for it in dem[f])


def test_the_homography_takes_a_perspective_view_of_the_opening_to_its_own_coordinates():
    cam = look_at([0.31, -1.4, 1.2], [0.0, -0.6, 0.85], 40.0, SIZE)
    px = [cam(p) for p in CORNERS]
    h = QD.homography([(x + 0.5, y + 0.5) for x, y, _ in px])
    for (x, y, _), want in zip(px, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        assert uv(h, x + 0.5, y + 0.5) == pytest.approx(want, abs=1e-9)
    p = [0.15 * (2 * 0.3 - 1), -0.60, 0.93 - 0.22 * 0.7]          # the opening's (0.3, 0.7), seen in perspective
    x, y, _ = cam(p)
    assert uv(h, x + 0.5, y + 0.5) == pytest.approx((0.3, 0.7), abs=1e-9)
    e = QD.edges([(x + 0.5, y + 0.5) for x, y, _ in px])
    mid = cam([0.0, -0.60, 0.82])
    assert all(a * (mid[0] + 0.5) + b * (mid[1] + 0.5) + c > 0 for a, b, c in e)   # inside every edge


@pytest.mark.parametrize("inset", [0.0, 0.14])
def test_the_dive_ends_with_the_shots_own_frame_as_the_frame(inset):
    pl = plan({**DIVE, "inset": inset})                         # 0.14: the frame lies below a valance that deep
    ins = pl["inserts"][0]
    frames = list(range(ins["f0"], ins["f1"]))
    own = [[0.3, -1.4, 1.1]] * len(frames)
    pos, aim, rolls = QD.dive(pl, "h", SIZE, frames, own, [[0.0, -0.3, 1.0]] * len(frames), [40.0] * len(frames),
                              [0.0] * len(frames))
    assert pos[0] == pytest.approx(own[0], abs=2e-3)             # it sets off gently from the host's own pose
    cam = look_at(pos[-1], aim[-1], 40.0, SIZE)
    h = QD.homography([(x + 0.5, y + 0.5) for x, y, _ in (cam(p) for p in CORNERS)])
    lay = QD.layout_of(ins, SIZE)
    (cu, cv), (hu, hv) = lay["c"], lay["h"]
    for X, Y in [(0, 0), (SIZE[0], 0), (SIZE[0], SIZE[1]), (0, SIZE[1]), (37.5, 101.5)]:
        u, v = uv(h, X, Y)
        nx, ny = ((u - cu) / (2 * hu) + 0.5) * SIZE[0], ((v - cv) / (2 * hv) + 0.5) * SIZE[1]   # the shader's narrow_at
        assert (nx, ny) == pytest.approx((X, Y), abs=1e-6)     # every pixel lands on itself in the shot's frame
        assert v >= inset - 1e-9                                # all of it below the inset
    assert rolls[-1] == pytest.approx(0.0)
    assert math.dist(pos[-1], QD.fill_pose(ins, SIZE, 40.0)[0]) < 1e-9
