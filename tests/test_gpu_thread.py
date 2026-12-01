"""mkr-post's thread against the CPU path (mkmmd.gpufx.thread; mkr-post fx/thread.rs over fx/lines.rs): a thread tied to
a sheet's live sticker on synthetic pictures, its polylines drawn as cv2.polylines draws them, shrunk by area, blurred
and laid as mkmmd.thread.draw does, within a level: one case per path (with and without its shadow, a blurred or a
sharp shadow, a thread under a pixel wide, a wave, a strength under 1, a thread whose box runs off the frame). Skipped
without the mkr-post binary or a GPU."""
import cv2
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import post as P
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (240, 320)
DAWN = PAL.get("rose-pine-dawn")


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def figure():
    w, h = SIZE
    m = np.zeros((h, w), np.float32)
    m[60:160, 50:110] = 1.0
    return m


def picture(seed):
    w, h = SIZE
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 3.0)
    return np.ascontiguousarray((t - t.min()) / (t.max() - t.min()), np.float32)


SHEET = {"kind": "sheet", "name": "her", "from": 1.0, "to": 3.0, "objects": "Rin*", "paper": False, "drift": False,
         "edge": False, "shadow": False, "at": [0.4, 0.6], "height": 0.4, "pivot": "center",
         "keys": [{"t": 1.0}, {"t": 2.0, "dx": 0.2, "turn": 30.0, "ease": "linear"}]}
CASES = {
    "plain": {},
    "no shadow, taut": {"shadow": False, "wave": {"amp": 0.0}, "lag": 0.0},
    "a sharp shadow, a wide thread": {"width": 9.0, "shadow": {"blur": 0.2, "alpha": 0.6}},
    "a soft far shadow": {"shadow": {"blur": 6.0, "offset": [0.02, 0.03], "alpha": 0.5}},
    "under a pixel wide, waving": {"width": 0.4, "wave": {"amp": 0.04, "length": 0.2, "speed": 2.0}},
    "at a strength": {"strength": [[1.0, 0.2], [3.0, 0.9]]},
    "off the frame's side": {"end": [1.3, 0.2], "lag": 0.3},
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_thread_on_the_gpu_is_the_cpus_within_a_level(gpu, tmp_path, name):
    w, h = SIZE
    thread = {"kind": "thread", "from": 1.0, "to": 3.0, "sheet": "her", "at": [80.5 / w, 60.5 / h], "end": [0.5, -0.3],
              "width": 3.0, **CASES[name]}
    data = {"project": {"duration": 4.0}, "output": [{"name": "o", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}], "fx": [SHEET, thread]}
    pl = TR.plan(data, FPS, F0, DAWN)
    key = FX.figure_key(pl["fx"][0])
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, figures={(key, g): figure() for g in range(F0, F0 + 4 * FPS)},
                      fps=FPS, frame0=F0)
    fx = pl["fx"][1]
    moved = 0
    for i, g in enumerate((F0 + 31, F0 + 52, F0 + 77)):
        img = picture(i)
        worst, over = gpu.check(ffx, fx, g, img)
        assert worst <= 1 and over == 0, (name, g, worst, over)
        moved += np.abs(P.to_u8(ffx._apply(fx, g, img)).astype(int) - P.to_u8(img)).max() > 20
    assert moved
