"""mkr-post's grown keys against the CPU path (mkmmd.gpufx.key; KeyFx._key_grown) on synthetic pictures: a case for
each grown feature (a front that travels from a centre, runs in from an edge or is aimed at a target; blocks read as
4:2:0 video in each space; noise; an ember with blocks and without, round a front's leading edge; a mask's figure and
ground; a burn trail keyed at each frame's own front and noise; a strength under 1), each frame drawn by both and
compared within a level (tests/gpu_fixtures.py); and the IPP cubic resize the noise goes through (fx/key.rs noise_tab,
fx_key.wgsl noise_at) against cv2 itself, number for number. Skipped without the mkr-post binary or a GPU."""
import math

import cv2
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import colorkey as CKF
from mkmmd import gpufx as GFX
from mkmmd.core import colorkey as CK
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (108, 192)                   # a portrait frame, as the project's 1080 x 1920 at a tenth
MOON = PAL.get("rose-pine-moon")
WORST = {}


def plan(*fx, duration=3.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": list(fx)}
    return TR.plan(data, FPS, F0, MOON)


def picture(seed):
    """Smooth colour noise with hard-edged blocks over it, and a band of the key's grey running through it."""
    w, h = SIZE
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 2.0)
    t = (t - t.min()) / (t.max() - t.min())
    blocks = (rng.random((h // 6 + 1, w // 6 + 1, 3)) > 0.6).astype(np.float32)
    hard = np.kron(blocks, np.ones((6, 6, 1), np.float32))[:h, :w]
    pic = np.where(hard > 0, 1.0 - t, t)
    yy = np.arange(h, dtype=np.float32)[:, None, None]
    band = np.abs(yy - h * (0.3 + 0.004 * (seed % 50))) < h * 0.08
    return np.ascontiguousarray(np.where(band, pic * 0.2 + 0.4, pic), np.float32)


def disc(g):
    """A figure's coverage on frame g: an antialiased disc walking across."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, r = w * (0.3 + 0.005 * (g % 60)), h * 0.55, w * 0.3
    return np.clip(r + 0.5 - np.hypot(xx - cx, yy - cy), 0.0, 1.0)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def check(gpu, folder, spec, frames_to, masked=False, **kw):
    """Every frame of `frames_to` drawn by both paths over picture(1000 + frame), within a level; and the effect changed
    the picture on some of them. The largest level difference."""
    pl = plan(spec)
    fx = pl["fx"][0]
    assert CK.grown(fx) and not CK.unported(fx)
    figures = None
    if masked:
        figures = {(FX.figure_key(fx), g): disc(g) for g in range(F0, F0 + 100)}
    ffx = GF.frame_fx(pl["fx"], SIZE, folder, frames={g: picture(g) for g in range(F0, F0 + 100)},
                      figures=figures, fps=FPS, frame0=F0, hits={}, **kw)
    fx = ffx.fxs[0]
    drew, most = 0, 0
    for f in frames_to:
        img = picture(1000 + f)
        worst, over = gpu.check(ffx, fx, f, img)
        assert worst <= 1 and over == 0, f"key frame {f}: {worst} levels, {over} pixels off by more than 1"
        most = max(most, worst)
        drew += int(np.abs(ffx._apply(fx, f, img) - img).max() > 1.0 / 255.0)
    assert drew, "key: changed no frame"
    return most


def frames_of(spec):
    fx = plan(spec)["fx"][0]
    return list(range(fx["f0"], fx["f1"]))


def note(request, worst):
    WORST[request.node.name] = worst
    print(f"\n{request.node.name}: max level difference {worst}")


GREY = "#808080"
EMBER = {"colors": ["gold", "rose", "love"], "width": 0.05, "reach": 0.12, "glow": 0.8}


def key(**kw):
    return {"kind": "key", "from": 0.0, "to": 1.0, "back": "#2a273f", **kw}


def ring(**kw):
    """The project's rings: everything within the front keys (luma, tolerance 1 round the grey), a hard step; `kw`
    over that."""
    return key(**{"color": GREY, "space": "luma", "tolerance": 1.0, "soft": 0.0, "spread": 5.0,
                  "center": [0.35, 0.786], "reach": [[0.0, 0.0], [0.1, 0.05], [0.9, 1.4]], **kw})


@pytest.mark.parametrize("keys", [
    {},                                                                                   # the front alone, per pixel
    {"block": 140.0},                                                                     # in blocks
    {"block": 140.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0, "seed": 1}},   # and noise on them
    {"block": 140.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0}, "ember": EMBER},  # the rings
    {"block": 120.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0}, "ember": {**EMBER, "glow": 1.0},
     "strength": [[0.0, 0.3], [1.0, 1.0]]},                                               # mixed in
])
def test_grown_ring_keys(gpu, tmp_path, request, keys):
    spec = ring(**keys)
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[1::3]))


@pytest.mark.parametrize("keys", [
    {"edge": "top", "reach": [[0.0, 0.0], [1.0, 1.0]], "spread": 3.0},                    # a line in from the top
    {"edge": "right", "reach": [[0.0, 0.1], [1.0, 0.9]], "spread": 4.0, "block": 100.0,
     "noise": {"amount": 0.08, "size": 300.0, "rate": 0.0}},                               # still noise, in blocks
    {"center": [0.2, 0.2], "target": [0.8, 0.9], "angle": 40.0, "reach": [[0.0, 0.0], [1.0, 1.2]], "spread": 6.0,
     "ember": EMBER},                                                                      # a wedge burning at its tip
    {"center": [0.5, 0.1], "target": [0.4, 0.9], "angle": 20.0, "reach": [[0.0, 0.1], [1.0, 1.0]], "spread": 4.0,
     "block": 80.0, "ember": EMBER},
])
def test_grown_fronts(gpu, tmp_path, request, keys):
    spec = key(color=GREY, space="luma", tolerance=0.9, soft=0.0, **keys)
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[1::3]))


@pytest.mark.parametrize("keys", [
    {"space": "rgb", "soft": 0.03, "block": 120.0},                                       # read420: blocks' chroma
    {"space": "rgb", "soft": 0.0, "block": 100.0, "split": 0.03},                          # a hard step, planes apart
    {"space": "chroma", "soft": 0.05, "block": 90.0, "bands": 4, "spill": "gold"},          # a block's colour
    {"space": "rgb", "soft": 0.03, "block": 120.0, "noise": {"amount": 0.03, "size": 240.0, "rate": 8.0},
     "ember": EMBER},
])
def test_grown_blocks_in_each_space(gpu, tmp_path, request, keys):
    spec = key(color="#866bb0", tolerance=0.25, spread=2.5, center=[0.4, 0.5],
               reach=[[0.0, 0.0], [1.0, 1.0]], **keys)
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[1::4]))


def test_a_grown_key_whose_colour_moves_without_a_trail(gpu, tmp_path, request):
    """Each frame's colour goes to mkr-post (KeyFx.key_color): colours that move with no burn's trail are keyed there as
    the CPU keys them."""
    spec = key(color=[{"t": 0.0, "color": "#866bb0"}, {"t": 1.0, "color": "#b06b86"}], space="rgb", soft=0.03,
               block=120.0, tolerance=0.25, spread=2.5, center=[0.4, 0.5], reach=[[0.0, 0.0], [1.0, 1.0]])
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[1::4]))


@pytest.mark.parametrize("keys", [
    {"mask": "figure", "objects": "a*", "block": 100.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0},
     "ember": {**EMBER, "glow": 1.0}},                                                     # the tape: keyed in her alone
    {"mask": "ground", "objects": "a*", "block": 120.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0},
     "ember": EMBER},                                                                      # the house: kept off her
    {"mask": "figure", "objects": "a*", "space": "rgb", "color": "#866bb0", "tolerance": 0.07, "soft": 0.03,
     "spread": 2.5, "block": 120.0, "noise": {"amount": 0.03, "size": 240.0, "rate": 8.0}, "ember": EMBER},
    {"mask": "figure", "objects": "a*", "ember": EMBER},                                   # an ember per pixel
])
def test_grown_keys_with_a_mask(gpu, tmp_path, request, keys):
    spec = ring(**keys)
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[1::4], masked=True))


@pytest.mark.parametrize("keys", [
    {"burn": 3, "fade": 0.7, "block": 120.0, "noise": {"amount": 0.05, "size": 240.0, "rate": 8.0}},
    {"burn": 2, "fade": 0.6, "space": "rgb", "soft": 0.05, "tolerance": 0.3, "block": 100.0, "ember": EMBER},
])
def test_grown_burn_keys_each_frame_before_at_its_own_front(gpu, tmp_path, request, keys):
    spec = ring(**keys)
    note(request, check(gpu, tmp_path, spec, frames_of(spec)[2::4]))


def test_grown_keys_left_to_the_cpu():
    """What mkr-post does not draw of a grown key stays on the CPU, whole: a mend, colours that move under a burn's
    trail, and blocks round a figure a ground mask keeps on a burn's trail frames (own_distance on each of them)."""
    base = plan(ring(block=120.0))["fx"][0]
    assert CK.grown(base) and not CK.unported(base)
    for kw in ({"mend": True, "back": None, "mask": "figure", "objects": "a*"},
               {"color": [{"t": 0.0, "color": "rose"}, {"t": 1.0, "color": "gold"}], "burn": 2},
               {"mask": "ground", "objects": "a*", "space": "rgb", "block": 120.0, "burn": 2}):
        spec = ring(**kw)
        if spec.get("back") is None:
            spec.pop("back")
        fx = plan(spec)["fx"][0]
        assert CK.grown(fx) and CK.unported(fx)


PLUM, KEYED = np.float32([0.24, 0.16, 0.36]), np.float32([0x86, 0x6b, 0xb0]) / np.float32(255.0)


def cutout(g):
    """Frame g as the cut-out look draws a figure over a band of the key colour: picture(1000 + g), the band, the
    figure (disc(g), its own plum) and its shadow cast the look's offset off it, darkening what lies under it."""
    w, h = SIZE
    img = picture(1000 + g)
    img[int(h * 0.42):int(h * 0.7)] = KEYED
    m = disc(g)[..., None]
    dx, dy = int(round(0.005 * h)), int(round(0.008 * h))
    shade = np.zeros_like(m)
    shade[dy:, dx:] = m[:h - dy, :w - dx]
    img = img * (1.0 - 0.35 * shade * (1.0 - m))
    return np.ascontiguousarray(img * (1.0 - m) + PLUM * m, np.float32)


def test_grown_blocks_round_a_kept_figure(gpu, tmp_path):
    """k_border2's key (rgb, blocks, noise, an ember, a ground mask): in the blocks round the figure each pixel is read
    alone (own_distance), the key colour in her shadow keyed, her own colours kept. mkr-post's nearest body pixel is
    an exact Euclidean one where the CPU takes OpenCV's labelled chamfer distance, so a few pixels by her outline may
    differ; everywhere else the frames agree within a level, and the round changes the picture against blocks read
    whole."""
    spec = key(color="#866bb0", tolerance=0.07, soft=0.03, spread=2.5, center=[0.4, 0.55], block=120.0,
               reach=[[0.0, 1.6], [1.0, 1.6]], noise={"amount": 0.03, "rate": 8.0}, ember={"glow": 0.8},
               mask="ground", objects="a*")
    pl = plan(spec)
    fx = pl["fx"][0]
    assert CK.grown(fx) and not CK.unported(fx)
    figures = {(FX.figure_key(fx), g): disc(g) for g in range(F0, F0 + 100)}
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: cutout(g) for g in range(F0, F0 + 100)}, figures=figures,
                      fps=FPS, frame0=F0, hits={})
    fx = ffx.fxs[0]
    n = SIZE[0] * SIZE[1] * 3
    for f in frames_of(spec)[1::6]:
        img = cutout(f)
        worst, over = gpu.check(ffx, fx, f, img)
        assert over <= n // 500, f"key frame {f}: {over} samples off by more than a level ({worst} the most)"
        ops = GFX.key.ops(ffx, fx, f)
        assert ops[0]["grown"]["round"] is not None
        flat = [{**ops[0], "grown": {**ops[0]["grown"], "round": None}}]
        assert gpu.draw(img, GFX.key.ops(ffx, fx, f)) != gpu.draw(img, flat), f"key frame {f}: the round changed nothing"


@pytest.mark.parametrize("n, big", [(48, 83), (83, 143), (45, 90), (31, 75), (12, 21), (5, 7)])
def test_noise_tables_are_ipp_s(n, big):
    """The weights fx/key.rs noise_tab gives the noise's resize are those cv2.resize takes through IPP (an impulse at
    each source px, resized along one side, reads them back): the output's place in float64, 1 + its fraction rounded
    to float32, the cubic at each tap's float32 distance worked out in float64."""
    for i0 in range(n):
        g = np.zeros((4, n), np.float32)
        g[:, i0] = 1.0
        got = cv2.resize(g, (big, 4), interpolation=cv2.INTER_CUBIC)[1]
        for o in range(big):
            xs = (o + 0.5) * (n / big) - 0.5
            s = math.floor(xs)
            d0 = np.float32(np.float32(1.0) + np.float32(xs - s))
            ds = [d0, d0 - np.float32(1), np.float32(2) - d0, np.float32(3) - d0]
            want = 0.0
            for k, d in enumerate(ds):
                if min(max(s - 1 + k, 0), n - 1) == i0:
                    want += float(np.float32(_keys(float(d))))
            assert abs(float(got[o]) - want) <= 2e-7, (n, big, i0, o)


def _keys(d):
    a = -0.75
    d = abs(d)
    if d <= 1.0:
        return (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1
    if d < 2.0:
        return a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a
    return 0.0
