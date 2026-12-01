"""mkr-post's mist (mkmmd.gpufx.mist, fx/mist.rs) against the CPU path (HazeFx._mist) on synthetic pictures: its bloom
screened and added, with and without a knee and a tint, its blurs made small (shrunk by area, blurred with the edge
repeated, enlarged back) and at full size (a radius under a few px), with its diffusion, a strength past 1, kept to a
figure and off it by a mask, and inside a rect; each frame drawn by both and compared within a level
(tests/gpu_fixtures.py). Skipped without the mkr-post binary or a GPU."""
import cv2
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import postgpu as PG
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


def picture(seed):
    """Smooth colour noise with hard-edged blocks over it, and a few small lights near white."""
    w, h = SIZE
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 2.0)
    t = (t - t.min()) / (t.max() - t.min())
    blocks = (rng.random((h // 6 + 1, w // 6 + 1, 3)) > 0.6).astype(np.float32)
    hard = np.kron(blocks, np.ones((6, 6, 1), np.float32))[:h, :w]
    img = np.where(hard > 0, 1.0 - t, t) * np.float32(0.8)
    for x, y in rng.integers(0, (w, h), (6, 2)):
        img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = rng.uniform(0.9, 1.0, 3)
    return np.ascontiguousarray(img, np.float32)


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


def check(gpu, folder, keys, step=3):
    """Every `step`th frame of a mist entry with `keys` (from 0 to 1 s) drawn by both paths over a picture of its own,
    within a level; with a `mask` its figure is disc(g). The entry, its FrameFx, the frames, and the frames the mist
    changed."""
    spec = {"kind": "mist", "from": 0.0, "to": 1.0, **keys}
    pl = plan(spec)
    fx0 = pl["fx"][0]
    figures = None
    if "mask" in keys:
        figures = {(FX.figure_key(fx0), g): disc(g) for g in range(fx0["f0"], fx0["f1"])}
    ffx = GF.frame_fx(pl["fx"], SIZE, folder, figures=figures, fps=FPS, frame0=F0, hits={})
    fx = ffx.fxs[0]
    frames = list(range(fx["f0"], fx["f1"], step))
    changed = 0
    for f in frames:
        img = picture(1000 + f)
        worst, over = gpu.check(ffx, fx, f, img)
        assert worst <= 1 and over == 0, f"mist {keys} frame {f}: {worst} levels, {over} pixels off by more than 1"
        changed += int(np.abs(ffx._apply(fx, f, img) - img).max() > 1.0 / 255.0)
    return ffx, fx, frames, changed


@pytest.mark.parametrize("keys", [
    {},                                                                  # the defaults: screened, a knee, blurs small
    {"blend": "add", "knee": 0.0, "threshold": 0.5, "tint": "gold", "radius": 0.2},
    {"diffuse": 0.4, "radius": 0.035, "tint": "#ffd8e0", "strength": [[0.0, 0.5], [1.0, 1.6]]},
    {"radius": 0.002, "diffuse": 1.0, "threshold": 0.6, "knee": 0.3},    # every blur at full size
])
def test_mist(gpu, tmp_path, keys):
    ffx, fx, frames, changed = check(gpu, tmp_path, keys)
    assert changed == len(frames)
    small = [b["small"] for b in PG.ops(ffx, fx, frames[0])[0]["blurs"]]
    assert all(s is None for s in small) == (keys.get("radius") == 0.002)


@pytest.mark.parametrize("mask", ["figure", "ground"])
def test_mist_kept_by_a_mask(gpu, tmp_path, mask):
    *_, frames, changed = check(gpu, tmp_path, {"mask": mask, "objects": "her*", "radius": 0.05, "diffuse": 0.5})
    assert changed == len(frames)


def test_mist_inside_a_rect_and_off(gpu, tmp_path):
    """Limited to a feathered rect (the generic rect ops round it), and keyed off before it comes on: no ops."""
    ffx, fx, frames, changed = check(gpu, tmp_path, {"rect": [0.1, 0.2, 0.7, 0.8], "feather": 0.05,
                                                     "strength": [[0.3, 0.0], [0.6, 1.0]]})
    assert 0 < changed < len(frames)
    ops = PG.ops(ffx, fx, frames[-1])
    assert [o["op"] for o in ops] == ["rect", "mist", "rect"] and PG.ops(ffx, fx, frames[0]) == []
