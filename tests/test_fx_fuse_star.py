"""Fuses and stars ([[fx]] kinds "fuse" and "star": mkmmd.core.fuse, mkmmd.fuse, mkmmd.core.star, mkmmd.star): what
they refuse, the ember setting off and arriving ON its times and the thread lit behind it cooling to its colour and
holding by its keys, its points asked of the scene, a thread that passes the camera cut where it does, the light drawn
along the projected thread and only there, and the star's pulse peaking ON its times, its size keyed, its long ray."""
import re

import numpy as np
import pytest

from mkmmd import framefx as FF
from mkmmd import fuse as FUF
from mkmmd.core import framefx as FX
from mkmmd.core import fuse as FU
from mkmmd.core import palette as PAL
from mkmmd.core import star as SR
from mkmmd.core import transition as TR
from mkmmd.core import yarn as YN

FPS, F0 = 30, 1
DAWN = PAL.get("rose-pine-dawn")
W, H = 160, 90


def fuse(**kw):
    return {"kind": "fuse", "from": 0.0, "to": 3.0, "legs": [{"yarn": "yarn", "t": [0.5, 1.5]}], **kw}


def star(**kw):
    return {"kind": "star", "from": 0.0, "to": 3.0, **kw}


def plan(*fx):
    data = {"project": {"duration": 4.0}, "output": [{"name": "t", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}], "fx": list(fx)}
    return TR.plan(data, FPS, F0, DAWN)


@pytest.mark.parametrize("spec, frag", [
    (fuse(legs=[]), "legs = [{yarn"),
    (fuse(legs=[{"t": [0.0, 1.0]}]), "give one of `yarn`"),
    (fuse(legs=[{"thread": "strings:nose", "t": [0.0, 1.0]}]), "a part of head, back"),
    (fuse(legs=[{"object": "wire", "t": [0.0, 1.0]}]), "needs its `points`"),
    (fuse(legs=[{"yarn": "y", "t": [2.0, 1.0]}]), "it arrives before it sets off"),
    (fuse(legs=[{"yarn": "y", "t": [0.0, 1.0]}, {"yarn": "y", "t": [0.5, 2.0]}]), "legs run one after another"),
    (fuse(mask="ground"), "needs the figure's `objects`"),
    (star(size=0.0), "size is the side rays' length"),
    (star(long=0.0), "long = 0.0: expected 0.1..10"),
    (star(spikes=6), "unknown keys ['spikes']"),
])
def test_bad_entries_say_what_is_wrong(spec, frag):
    with pytest.raises(FX.FxError, match=re.escape(frag)):
        FX.normalize(spec, DAWN)


def test_the_ember_sets_off_and_arrives_on_its_times_and_the_thread_behind_it_cools_and_holds_by_its_keys():
    fx = FX.normalize(fuse(lit=[[0.0, 1.0], [2.0, 1.0], [3.0, 0.2]], hot=0.2), DAWN)
    leg = fx["legs"][0]
    assert FU.at(leg, 0.49) is None and FU.at(leg, 0.5) == 0.0 and FU.at(leg, 1.5) == 1.0
    assert FU.at(leg, 1.0) == pytest.approx(0.5)
    assert FU.passed(leg, 0.5) == pytest.approx(1.0)
    hot, lit = FU.heat(fx, leg, 0.5, 1.05)                # just behind the ember: hot
    assert hot == pytest.approx(0.75) and lit == 1.0
    assert FU.heat(fx, leg, 0.5, 1.4) == (0.0, 1.0)        # cooled to its colour
    assert FU.heat(fx, leg, 0.9, 1.0) == (0.0, 0.0)        # not reached yet
    assert FU.heat(fx, leg, 0.5, 3.0)[1] == pytest.approx(0.2)
    assert FU.arrival(fx, leg, 1.5) == pytest.approx(1.0) and FU.arrival(fx, leg, 1.9) == 0.0
    back = FX.normalize(fuse(legs=[{"thread": "strings:wrist_L", "t": [0.0, 1.0], "back": True, "span": [0.4, 0.4]}]),
                        DAWN)["legs"][0]
    assert back["object"] == "strings_thread_wrist_L" and FU.still(back)


def test_the_fuse_asks_the_scene_for_every_point_of_every_thread():
    pl = plan(fuse(legs=[{"yarn": "yarn", "t": [0.5, 1.5]}, {"thread": "strings:head", "t": [1.5, 2.0], "back": True}]))
    pts = FX.points(pl["fx"][0])
    assert len(pts) == YN.POINTS + 24
    assert pts[0][0] == "x0f0p0" and "'yarn_thread'" in pts[0][1] and "points[0]" in pts[0][1]
    assert pts[-1][0] == "x0f1p23" and "'strings_thread_head'" in pts[-1][1]


def test_a_thread_that_passes_the_camera_is_cut_where_it_does_and_runs_off_away_from_the_mirrored_point():
    c = np.array([50.0, 50.0])
    P = np.array([[50.0, 50.0], [60.0, 50.0], [30.0, 50.0]])   # the last is behind the camera: mirrored to the left
    D = np.array([2.0, 1.0, -1.0])
    runs = FUF.runs(P, D, np.array([0.0, 0.5, 1.0]), c)
    assert len(runs) == 1
    pts, depths, us = runs[0]
    assert len(pts) == 3 and pts[-1][0] > 500.0               # off to the right, toward where the thread passes
    assert depths[-1] == pytest.approx(FUF.NEAR, abs=1e-3) and 0.5 < us[-1] < 1.0


def test_the_fuse_lights_the_projected_thread_and_nothing_away_from_it():
    pl = plan(fuse(legs=[{"object": "wire", "points": 5, "t": [0.0, 1.0]}], sparks=0.0, glow=2.0))
    ff = FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of=lambda g: None,
                    point_of=lambda key, g: ((20.0 + 30.0 * int(key.rsplit("p", 1)[1]), 45.0), 0.01))
    img = np.full((H, W, 3), 0.1, np.float32)
    half = ff.frame(F0 + 15, img)                           # halfway: lit from x 20 to 80, the ember at 80
    lit = half.mean(-1) - 0.1
    assert lit[45, 30] > 0.2 and lit[45, 78] > 0.3
    assert lit[45, 130] < 0.02 and lit[5, 30] < 0.02         # not yet past the ember, nothing far off the thread
    assert (half >= img - 1e-6).all()                       # on a dark ground it only lightens
    np.testing.assert_array_equal(ff.frame(F0 + 15, img), half)


def test_the_lit_thread_is_its_colour_on_cream_paper_and_glows_on_the_night():
    pl = plan(fuse(legs=[{"object": "wire", "points": 5, "t": [0.0, 1.0]}], sparks=0.0, width=40.0, glow=40.0))
    love = np.asarray(pl["fx"][0]["color"], np.float32)
    ff = FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of=lambda g: None,
                    point_of=lambda key, g: ((20.0 + 30.0 * int(key.rsplit("p", 1)[1]), 45.0), 0.01))
    cream = np.full((H, W, 3), [0.98, 0.96, 0.93], np.float32)
    out = ff.frame(F0 + 15, cream)                      # the stretch at x 30 has cooled to the thread's colour
    assert np.abs(out[45, 30] - love).max() < 0.03      # its colour, never a pale tint of it
    beside = out[45 + 6, 30]
    assert (beside < cream[0, 0] - 0.02).any() and (beside > love).all()   # the glow tints the paper round it
    np.testing.assert_allclose(out[2, 30], cream[2, 30], atol=1e-3)
    night = np.full((H, W, 3), 0.08, np.float32)
    dark = ff.frame(F0 + 15, night)
    assert np.abs(dark[45, 30] - love).max() < 0.03 and (dark[45 + 6, 30] > night[0, 0] + 0.02).all()


def test_a_fuse_in_a_sheets_sticker_sees_its_threads_through_the_plate():
    sheet = {"kind": "sheet", "name": "pair", "from": 0.0, "to": 3.0, "objects": ["Her*"], "shot": "pair_plate",
             "paper": False, "drift": False}
    data = {"project": {"duration": 4.0}, "output": [{"name": "t", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}, {"name": "pair_plate", "plate": True}],
            "fx": [sheet, fuse(sheet="pair")]}
    fx = TR.plan(data, FPS, F0, DAWN)["fx"][1]
    assert FX.points(fx) == []
    own = FX.own_points(fx)
    assert len(own) == YN.POINTS and own[0][0] == "x1f0p0" and {s for _, _, s in own} == {"pair_plate"}
    data["fx"] = [fuse(sheet="nobody")]
    with pytest.raises(TR.TransitionError, match="no sheet of that `name`"):
        TR.plan(data, FPS, F0, DAWN)
    with pytest.raises(FX.FxError, match="takes no `mask`"):
        FX.normalize(fuse(sheet="pair", mask="ground", objects="Her*"), DAWN)


def test_the_stars_pulse_peaks_on_its_times_its_size_is_keyed_and_its_lower_ray_is_long():
    fx = FX.normalize(star(size=[[0.0, 0.1], [2.0, 0.5]], times=[1.0], gain=0.5, twinkle=0.0), DAWN)
    assert SR.pulse(fx, 1.0, [1.0]) == pytest.approx(1.0)
    assert SR.pulse(fx, 0.9, [1.0]) == 0.0 and 0.0 < SR.pulse(fx, 1.3, [1.0]) < 1.0
    assert SR.size(fx, 1.0) == pytest.approx(0.3)
    pl = plan(star(center=[0.5, 0.4], size=0.15, twinkle=0.0, glow=0.0, core=0.02))
    ff = FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of=lambda g: None, point_of=None)
    out = ff.frame(F0 + 10, np.zeros((H, W, 3), np.float32)).mean(-1)
    cx, cy = 0.5 * W - 0.5, 0.4 * H - 0.5
    x = int(round(cx))
    assert out[int(round(cy + 10)), x] > 0.02                # 10 px down: inside the long ray (27 px)
    assert out[int(round(cy - 16)), x] < 0.002               # 16 px up: past the short one (13.5 px)
    assert out[int(round(cy - 8)), x] > 0.01 and out.max() == out[int(cy) - 1:int(cy) + 2, x - 1:x + 2].max()
