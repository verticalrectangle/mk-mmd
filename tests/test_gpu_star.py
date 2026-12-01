"""mkr-post's star (mkmmd.gpufx.star, fx/star.rs) against the CPU path (StarFx._star) on synthetic pictures: a star in
the frame burning past white, one too dim to, one half off the frame's edge, one whose centre is off it, one wholly past
it, one grown past the whole frame, one turned, coloured, twinkling and pulsing, one without a core or a glow, one at a
moving point of the scene, kept to a figure and off it by a mask, and inside a rect; each frame drawn by both and
compared within a level (tests/gpu_fixtures.py). Skipped without the mkr-post binary or a GPU."""
import cv2
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import postgpu as PG
from mkmmd import star as ST
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (144, 256)                         # upright, as a 9:16 output
MOON = PAL.get("rose-pine-moon")


def plan(spec, duration=2.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": [spec]}
    return TR.plan(data, FPS, F0, MOON)


def picture(seed, gain=1.0):
    """Smooth colour noise with hard-edged blocks over it, times `gain` (0.3: a night no star light burns on)."""
    w, h = SIZE
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 2.0)
    t = (t - t.min()) / (t.max() - t.min())
    blocks = (rng.random((h // 6 + 1, w // 6 + 1, 3)) > 0.6).astype(np.float32)
    hard = np.kron(blocks, np.ones((6, 6, 1), np.float32))[:h, :w]
    return np.ascontiguousarray(np.where(hard > 0, 1.0 - t, t) * np.float32(gain), np.float32)


def disc(g):
    """A figure's coverage on frame g, antialiased: a disc walking across."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = w * (0.3 + 0.01 * (g % 30)), h * 0.45, w * 0.3
    return np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def brightest(ffx, fx, f, img):
    """The brightest channel of the picture with the star's light added (StarFx._star's star_light; over 1: it
    burns)."""
    s = float(max(FX.strength(fx, ffx._t(f)), 0.0))
    c, L, light, rays = ffx.star_at(fx, f)
    lit = ST.star_light(ffx.size, c, L, fx["long"], fx["angle"], max(fx["width"] * L, 1.2 * ffx.px), fx["core"] * L,
                        fx["glow"] * L, fx["color"], fx["fringe"], light * s, rays)
    return float((img + lit).max())


def check(gpu, folder, keys, gain=1.0, step=3, **kw):
    """Every `step`th frame of a star entry with `keys` (from 0 to 1 s) drawn by both paths over a picture of its own,
    within a level; with a `mask` its figure is disc(g). The entry, its FrameFx, the frames, and the frames the star
    changed and burned past white."""
    spec = {"kind": "star", "from": 0.0, "to": 1.0, **keys}
    pl = plan(spec)
    fx0 = pl["fx"][0]
    figures = None
    if "mask" in keys:
        figures = {(FX.figure_key(fx0), g): disc(g) for g in range(fx0["f0"], fx0["f1"])}
    ffx = GF.frame_fx(pl["fx"], SIZE, folder, figures=figures, fps=FPS, frame0=F0, hits={}, **kw)
    fx = ffx.fxs[0]
    frames = list(range(fx["f0"], fx["f1"], step))
    changed = burned = 0
    for f in frames:
        img = picture(1000 + f, gain)
        worst, over = gpu.check(ffx, fx, f, img)
        assert worst <= 1 and over == 0, f"star {keys} frame {f}: {worst} levels, {over} pixels off by more than 1"
        changed += int(np.abs(ffx._apply(fx, f, img) - img).max() > 1.0 / 255.0)
        burned += int(FX.strength(fx, ffx._t(f)) > 0 and brightest(ffx, fx, f, img) > 1.0)
    return ffx, fx, frames, changed, burned


@pytest.mark.parametrize("keys", [
    {"center": [0.5, 0.4], "size": 0.15},
    {"center": [0.4, 0.55], "size": [[0.0, 0.05], [1.0, 0.3]], "long": 3.0, "width": 0.06, "fringe": 1.6,
     "angle": 33.0, "color": "#ffc27a", "twinkle": 0.4, "rate": 3.0, "times": [0.2, 0.55], "gain": 1.5, "seed": 5},
    {"center": [0.5, 0.5], "size": 0.2, "core": 0.0, "glow": 0.0, "color": "foam", "angle": -90.0},
    {"center": [0.5, 0.3], "size": [[0.0, 0.3], [1.0, 2.5]], "fringe": 0.9, "strength": [[0.0, 0.4], [1.0, 1.0]]},
])
def test_star_burns_past_white(gpu, tmp_path, keys):
    *_, frames, changed, burned = check(gpu, tmp_path, keys)
    assert changed == len(frames) and burned == len(frames)


def test_star_too_dim_to_burn(gpu, tmp_path):
    *_, frames, changed, burned = check(gpu, tmp_path, {"center": [0.45, 0.55], "size": 0.1, "core": 0.0,
                                                        "strength": 0.2}, gain=0.3)
    assert changed == len(frames) and burned == 0


@pytest.mark.parametrize("keys", [
    {"center": [1.0, 0.3], "size": 0.2, "angle": 20.0},                 # half off the right edge
    {"center": [-0.05, 1.02], "size": 0.3},                             # its centre off the frame, its rays in it
])
def test_star_at_the_frames_edge(gpu, tmp_path, keys):
    ffx, fx, frames, changed, _ = check(gpu, tmp_path, keys)
    assert changed == len(frames)
    x0, y0, x1, y1 = PG.ops(ffx, fx, frames[0])[0]["box"]
    assert (x0 == 0 or y0 == 0 or x1 == SIZE[0] or y1 == SIZE[1]) and x0 < x1 and y0 < y1


def test_star_wholly_past_the_frame(gpu, tmp_path):
    """Nothing of it lands on the picture: an empty box, the picture as it was."""
    ffx, fx, frames, changed, _ = check(gpu, tmp_path, {"center": [3.0, 0.5], "size": 0.05})
    assert changed == 0 and PG.ops(ffx, fx, frames[0])[0]["box"] == [0, 0, 0, 0]


def test_star_at_a_point_of_the_scene(gpu, tmp_path):
    *_, frames, changed, _ = check(gpu, tmp_path, {"center": {"point": "any"}, "size": 0.12},
                                   point_of=lambda k, g: ((40.0 + 1.7 * g, 90.0 - 0.6 * g), None))
    assert changed == len(frames)


@pytest.mark.parametrize("mask", ["figure", "ground"])
def test_star_kept_by_a_mask(gpu, tmp_path, mask):
    ffx, fx, frames, changed, _ = check(gpu, tmp_path, {"center": [0.45, 0.45], "size": 0.3, "mask": mask,
                                                        "objects": "her*"})
    assert changed == len(frames) and PG.ops(ffx, fx, frames[0])[0]["mask"]["ground"] == (mask == "ground")


def test_star_inside_a_rect_and_off(gpu, tmp_path):
    """Limited to a feathered rect (the generic rect ops round it), and keyed off before it comes on: no ops."""
    ffx, fx, frames, changed, _ = check(gpu, tmp_path, {"center": [0.5, 0.5], "size": 0.4, "rect": [0.1, 0.2, 0.7, 0.8],
                                                        "feather": 0.05, "strength": [[0.3, 0.0], [0.6, 1.0]]})
    assert 0 < changed < len(frames)
    ops = PG.ops(ffx, fx, frames[-1])
    assert [o["op"] for o in ops] == ["rect", "star", "rect"] and PG.ops(ffx, fx, frames[0]) == []
