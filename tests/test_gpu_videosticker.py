"""mkr-post's video stickers (fx/vsticker.rs; mkmmd.gpufx.videosticker) against the CPU path (mkmmd.videosticker): a
cutout cut out by its matte, turned, graded, under its rim and shadow, and clip stickers screened, laid over in a rounded
outline under a rim and shadow, and added mirrored and cropped, on tiny synthetic clips, each frame drawn by both and
compared (tests/gpu_fixtures.py): a level or so on average, no edge moved. Skipped without the mkr-post binary or a
GPU."""
import shutil
import subprocess

import gpu_fixtures as GF
import numpy as np
import pytest

from mkmmd import footage as FT
from mkmmd import post as P
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
W, H = 216, 384
CLIP = (160, 120)
DAWN = PAL.get("rose-pine-dawn")

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


def encode(path, frames):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24",
           "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "8", "-g", "12", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def hand(root, n=12):
    """hand.mp4 (colour waves, sharp blocks, a grid; moving with the frame) and its matte hand.matte.mp4: a soft
    ellipse drifting right, cut off by the clip's top border."""
    w, h = CLIP
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(3)
    blocks = np.kron(rng.random((h // 8 + 1, w // 8 + 1, 3)) > 0.6, np.ones((8, 8, 1)))[:h, :w].astype(bool)
    pics, mattes = [], []
    for k in range(n):
        base = np.stack([0.5 + 0.4 * np.sin(xx * 0.07 + yy * 0.05 + c + 0.4 * k) for c in range(3)], -1)
        pic = np.where(np.roll(blocks, k, axis=1), 1.0 - base, base)
        pic[(yy.astype(int) % 17) == 0] = [0.95, 0.9, 0.3]
        pics.append((np.clip(pic, 0, 1) * 255 + 0.5).astype(np.uint8))
        d = np.hypot((xx - 70 - 2 * k) / 50.0, (yy - 40) / 55.0)
        a = (np.clip((1.0 - d) * 12.0, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
        mattes.append(np.dstack([a] * 3))
    encode(root / "hand.mp4", pics)
    encode(root / "hand.matte.mp4", mattes)


def under():
    """What the sticker is laid on: a soft two-way gradient."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.ascontiguousarray(np.stack([0.2 + 0.6 * xx / W, 0.3 + 0.4 * yy / H, 0.6 - 0.3 * xx / W], -1), np.float32)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU((W, H), tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("clips")
    hand(root)
    return root


def compare(gpu, folder, root, fx, times):
    """Each second of `times` drawn by both paths: the mean difference within half a level, and along every edge (the
    pixels whose neighbour differs by more than 30 levels) within 3 (the CPU's own outline moved one pixel is off by 11
    to 38 there; single finer pixels the two fills or the rim's threshold take differently are a few); and the sticker
    changed the picture."""
    pl = TR.plan({"project": {"duration": 3.0}, "output": [{"name": "o", "size": [W, H]}],
                  "shot": [{"name": "a", "from": 0.0, "to": 3.0}], "fx": [{"from": 0.5, "to": 2.5, **fx}]}, FPS, F0,
                 DAWN)
    ffx = GF.frame_fx(pl["fx"], (W, H), folder, fps=FPS, frame0=F0, footage_of=FT.source(root))
    e = ffx.fxs[0]
    img = under()
    for t in times:
        f = FX.frame_of(t, FPS, F0)
        ops = PG.ops(ffx, e, f)
        assert ops, f"{e['kind']} at {t}: left to the CPU or drew nothing"
        got = np.frombuffer(gpu.draw(img, PG.hand(ffx, ops)), np.uint8).reshape(H, W, 3).astype(np.int16)
        want = P.to_u8(ffx._apply(e, f, img)).astype(np.int16)
        mean = float(np.abs(got - want).mean())
        d = np.abs(got - want).max(-1)
        edge = np.zeros(d.shape, bool)
        edge[:, 1:] |= np.abs(want[:, 1:] - want[:, :-1]).max(-1) > 30
        edge[1:] |= np.abs(want[1:] - want[:-1]).max(-1) > 30
        assert np.abs(want - P.to_u8(img)).max() > 40, f"{e['kind']} at {t}: drew nothing"
        assert mean < 0.5 and d[edge].mean() < 3.0, \
            f"{e['kind']} at {t}: mean {mean:.3f}, along its edges {d[edge].mean():.2f} levels"


def test_a_cutout_turned_and_graded_under_its_rim_and_shadow(gpu, tmp_path, clips):
    compare(gpu, tmp_path, clips, {"kind": "cutout", "clip": "hand.mp4", "at": [0.45, 0.5], "size": 0.5,
                                   "keys": [{"t": 0.5, "turn": -20}, {"t": 2.5, "turn": 25}], "extend": False,
                                   "grade": {}, "crop": [0.0, 0.1, 1.0, 1.0]}, (0.9, 1.5, 2.1))


@pytest.mark.parametrize("spec", [
    {"blend": "screen", "shape": "rect", "radius": 0.0, "at": [0.3, 0.24], "size": 0.46, "ratio": 1.15,
     "strength": 0.85, "in": 0.1},
    {"blend": "over", "shape": "rect", "radius": 0.2, "edge": {"color": "#fffaf0", "width": 40},
     "shadow": {"alpha": 0.5}, "keys": [{"t": 0.5, "turn": -10}, {"t": 2.5, "turn": 15}]},
    {"blend": "add", "shape": "circle", "mirror": True, "crop": [0.1, 0.0, 0.8, 1.0], "focus": [0.3, 0.6],
     "size": 0.7},
], ids=["screen", "over", "add"])
def test_a_clip_sticker_by_each_blend(gpu, tmp_path, clips, spec):
    compare(gpu, tmp_path, clips, {"kind": "clip", "clip": "hand.mp4", **spec}, (0.9, 1.5, 2.1))
