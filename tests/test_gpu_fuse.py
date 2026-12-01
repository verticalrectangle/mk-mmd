"""mkr-post's fuse against the CPU path (mkmmd.gpufx.fuse; mkr-post fx/lines.rs, fx/fuse.rs): the masks it draws are
OpenCV's cv2.line and cv2.polylines (LINE_AA, 4 fractional bits) byte for byte for many random segments (thin, thick,
sub-pixel, steep and shallow, far off the frame, overlapping, every byte), and the fuse it lays on synthetic pictures is
FuseFx._fuse's within a level: one case per path of the op and its kernels (glow on and off, embers with and without
sparks, a flare, a still ember breathing, a thread that passes the camera, a mask either way, a strength under 1).
Skipped without the mkr-post binary or a GPU."""
import json

import cv2
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import post as P
from mkmmd.core import framefx as FX
from mkmmd.core import fuse as FU
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (320, 180)
DAWN = PAL.get("rose-pine-dawn")


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def segments(rng, n, size):
    """`n` random cv2.line calls on a mask of `size`: [ax, ay, bx, by (4 fractional bits), byte, thickness]."""
    w, h = size
    out = []
    for _ in range(n):
        kind = rng.integers(0, 5)
        if kind == 0:                                    # anywhere, far off the frame too
            a = rng.uniform([-4 * w, -4 * h], [5 * w, 5 * h])
            b = rng.uniform([-4 * w, -4 * h], [5 * w, 5 * h])
        elif kind == 1:                                  # short, under a pixel
            a = rng.uniform([0, 0], [w, h])
            b = a + rng.normal(0, 0.7, 2)
        elif kind == 2:                                  # nearly level or nearly upright
            a = rng.uniform([0, 0], [w, h])
            d = (rng.normal(0, 40), rng.normal(0, 0.3))
            b = a + (d if rng.random() < 0.5 else d[::-1])
        elif kind == 3:                                  # from inside out across an edge
            a = rng.uniform([0, 0], [w, h])
            b = a + rng.normal(0, 3 * w, 2)
        else:
            a = rng.uniform([-10, -10], [w + 10, h + 10])
            b = rng.uniform([-10, -10], [w + 10, h + 10])
        q = [int(round(v * 16)) for v in (*a, *b)]
        out.append([*q, int(rng.integers(0, 256)), int(rng.choice([1, 1, 1, 2, 3, 4, 5, 6, 7, 9, 12, 20, 33]))])
    return out


def cv2_mask(size, segs, polyline=False):
    m = np.zeros((size[1], size[0]), np.uint8)
    if polyline:
        pts = np.array([s[:2] for s in segs] + [segs[-1][2:4]], np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [pts], False, segs[0][4], segs[0][5], cv2.LINE_AA, 4)
    else:
        for ax, ay, bx, by, v, th in segs:
            cv2.line(m, (ax, ay), (bx, by), v, th, cv2.LINE_AA, 4)
    return m


def plain(masks):
    """A fuse op that shows its first two masks: the first in red, the second in green, over black (no heat, glow,
    embers or mask)."""
    return {"op": "fuse", "masks": masks, "color": [1.0, 0.0, 0.0], "core": [0.0, 1.0, 0.0], "mid": [0.5, 1.0, 0.5],
            "white": float(np.float32(np.float32(1.0 / 255.0) * np.float32(0.6))), "glow": None, "embers": [],
            "flares": [], "strength": 1.0, "mask": None}


def drawn(gpu, masks):
    w, h = gpu.size
    got = np.frombuffer(gpu.draw(np.zeros((h, w, 3), np.float32), [plain(masks)]), np.uint8).reshape(h, w, 3)
    return got[..., 0], got[..., 1]


@pytest.mark.parametrize("seed", range(6))
def test_the_masks_are_cv2_lines_byte_for_byte(gpu, seed):
    rng = np.random.default_rng(seed)
    a, b = segments(rng, 300, SIZE), segments(rng, 300, SIZE)
    red, green = drawn(gpu, [[[*s, 3] for s in a], [[*s, 3] for s in b], []])
    for got, segs in ((red, a), (green, b)):
        want = cv2_mask(SIZE, segs)
        assert np.count_nonzero(want) > 1000
        np.testing.assert_array_equal(got, want)


def test_a_wide_frames_far_off_segments_are_cv2_lines_byte_for_byte(tmp_path):
    """On a frame 3840 px wide a fuse's segments reach 19200 px off it: past 2^14 px an edge only counts by its side."""
    size = (3840, 48)
    g = GF.GPU(size, tmp_path)
    try:
        rng = np.random.default_rng(11)
        segs = segments(rng, 400, size)
        red, _ = drawn(g, [[[*s, 3] for s in segs], [], []])
        want = cv2_mask(size, segs)
        assert max(max(abs(s[0]), abs(s[2])) for s in segs) / 16.0 > 16384
        np.testing.assert_array_equal(red, want)
    finally:
        g.close()


@pytest.mark.parametrize("seed", range(4))
def test_a_polyline_is_cv2_polylines_byte_for_byte(gpu, seed):
    rng = np.random.default_rng(100 + seed)
    w, h = SIZE
    p = rng.uniform([0, 0], [w, h])
    pts = [p]
    for _ in range(160):
        p = p + rng.normal(0, 2.5 if seed % 2 else 9.0, 2)
        pts.append(p)
    q = [[int(round(v * 16)) for v in pt] for pt in pts]
    v, th = int(rng.integers(1, 256)), [1, 3, 6, 13][seed]
    segs = [[*q[i - 1], *q[i], v, th] for i in range(1, len(q))]
    red, _ = drawn(gpu, [[[*s, 3 if i == 0 else 2] for i, s in enumerate(segs)], [], []])
    np.testing.assert_array_equal(red, cv2_mask(SIZE, segs, polyline=True))


# ------------------------------------------------------------------------------------------------ the effect
def plan(*fx):
    data = {"project": {"duration": 4.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 4.0}], "fx": list(fx)}
    return TR.plan(data, FPS, F0, DAWN)


def wire(k, g, n, behind=False):
    """Point k of an n-point wire on frame g: (frame fractions, depth m, frame heights a metre there), swaying; with
    `behind` a straight wire seen through a lens of 300 px whose far end passes behind the camera (depth under 0)."""
    u = k / (n - 1)
    w, h = SIZE
    if behind:
        x, y, z = -0.5 + 1.5 * u + 0.01 * np.sin(0.3 * g), 0.2, 2.0 - 2.4 * u
        f = 300.0
        p = (0.5 * w - 0.5 + f * x / z, 0.5 * h - 0.5 + f * y / z)
        return [(p[0] + 0.5) / w, (p[1] + 0.5) / h], z, f / (abs(z) * h)
    x = 0.08 + 0.84 * u + 0.01 * np.sin(0.3 * g + k)
    y = 0.3 + 0.35 * u * u + 0.02 * np.cos(0.2 * g + 2 * k)
    return [x, y], 2.0 - 1.2 * u, 0.9


def frames(tmp_path, pl, figure=False, behind=False):
    """A FrameFx over plan `pl` with its fuses' point layers on disk for the span (and a figure layer: a disc)."""
    fx = pl["fx"][0]
    for j, leg in enumerate(fx["legs"]):
        n = leg["points"]
        for g in range(F0, F0 + 4 * FPS):
            for k in range(n):
                p, d, m = wire(k, g, n, behind)
                path = tmp_path / TR.point_rel(FU.point_key(fx, j, k), g)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"p": p, "depth": d, "m": m}))
    figures = None
    if figure:
        w, h = SIZE
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        disc = np.clip(50.5 - np.hypot(xx - 0.55 * w, yy - 0.5 * h), 0.0, 1.0)
        figures = {(FX.figure_key(fx), g): disc for g in range(F0, F0 + 4 * FPS)}
    return GF.frame_fx(pl["fx"], SIZE, tmp_path, figures=figures, fps=FPS, frame0=F0)


def picture(seed):
    w, h = SIZE
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 3.0)
    return np.ascontiguousarray((t - t.min()) / (t.max() - t.min()) * 0.8, np.float32)


LEGS = [{"object": "wire", "points": 9, "t": [0.2, 1.2]}, {"object": "wire2", "points": 7, "t": [1.2, 2.0], "back": True}]
CASES = {
    "plain": ({"legs": LEGS}, [10, 25, 37, 50, 62]),
    "no glow, no sparks": ({"legs": LEGS, "glow": 0.0, "sparks": 0.0, "width": 5.0}, [20, 40]),
    "wide glow, many sparks": ({"legs": LEGS, "glow": 25.0, "sparks": 400.0, "ember": 18.0, "hot": 0.6}, [15, 33, 45]),
    "a flare where a leg arrives": ({"legs": LEGS, "flash": 1.5}, [31, 34, 40]),
    "a still ember breathing": ({"legs": [{"object": "wire", "points": 9, "t": [0.2, 2.5], "span": [0.5, 0.5]}],
                                 "breath": 0.8, "lit": [[0.0, 0.3], [2.0, 1.0]]}, [12, 30, 55]),
    "thick near threads": ({"legs": LEGS, "girth": 0.02, "width": 2.0}, [20, 45]),
    "on the figure, at a strength": ({"legs": LEGS, "mask": "figure", "objects": "Rin*",
                                      "strength": [[0.0, 0.3], [2.0, 0.9]]}, [20, 40]),
    "off the figure": ({"legs": LEGS, "mask": "ground", "objects": "Rin*"}, [22, 44]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_fuse_on_the_gpu_is_the_cpus_within_a_level(gpu, tmp_path, name):
    spec, at = CASES[name]
    pl = plan({"kind": "fuse", "from": 0.0, "to": 3.0, **spec})
    ffx = frames(tmp_path, pl, figure=spec.get("mask") is not None)
    fx = pl["fx"][0]
    moved = 0
    for i, f in enumerate(at):
        img = picture(i)
        worst, over = gpu.check(ffx, fx, F0 + f, img)
        assert worst <= 1 and over == 0, (name, f, worst, over)
        moved += np.abs(P.to_u8(ffx._apply(fx, F0 + f, img)).astype(int) - P.to_u8(img)).max() > 20
    assert moved


def test_a_thread_that_passes_the_camera_runs_off_the_frame_on_the_gpu_as_on_the_cpu(gpu, tmp_path):
    pl = plan({"kind": "fuse", "from": 0.0, "to": 3.0, "legs": [{"object": "wire", "points": 9, "t": [0.2, 1.5]}],
               "girth": 0.004})
    ffx = frames(tmp_path, pl, behind=True)
    fx = pl["fx"][0]
    for f in (38, 40, 45):
        lines, _, _, _ = ffx.fuse_marks(fx, F0 + f)
        assert max(max(abs(s[0]), abs(s[2])) for s in lines[0]) / 16.0 > 4 * SIZE[0]   # runs off far past the frame
        worst, over = gpu.check(ffx, fx, F0 + f, picture(f))
        assert worst <= 1 and over == 0
