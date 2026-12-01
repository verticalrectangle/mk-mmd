"""mkr-post's sticker sheet (mkmmd.gpufx.sheet: the live figure sticker of a sheet without paper) against the CPU path
on synthetic figures and plates: the figure cut from its plate `shot` or from the picture itself, set in by `at` and
`height` about its `pivot`, moved and scaled by `keys` (shrunk by area under 0.75, turned), its die-cut rim grown round
all of it or round its core opened by `thin` (the thin parts bare), no rim, its shadow, a slap's lift and squash, the
desk's drift, a strength, a `rect`, the figure half off the frame; each frame drawn by both and compared within a level
(tests/gpu_fixtures.py); and what stays on the CPU (paper, hollows, doodles, tapes, scribbles, a table, a peel under
way, a slap's dust, a sheet a trail follows). Skipped without the mkr-post binary or a GPU."""
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import gpufx as GFX
from mkmmd import post as P
from mkmmd import postgpu as PG
from mkmmd import sheet as SHF
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR
from mkmmd.gpufx import sheet as GSH

FPS, F0 = 30, 1
SIZE = (360, 640)               # px = 1/3: thin = 18 is a disc 6 px across, width = 42 a rim of 14 px
MOON = PAL.get("rose-pine-moon")
WORST = {}                      # test id -> the largest level difference it saw (the report: pytest -s)
RIM = {"width": 42, "thin": 18}


def plan(spec, size=SIZE, extra=(), duration=3.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": list(size)}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}, {"name": "p", "plate": True}],
            "fx": [*extra, spec]}
    return TR.plan(data, FPS, F0, MOON)


def picture(seed, size=SIZE):
    """Smooth colour ramps with hard-edged blocks over them (a ground the rim and the shadow show on)."""
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.dstack([0.3 + 0.5 * xx / w, 0.35 + 0.4 * yy / h, 0.5 + 0.3 * np.sin(xx / 17.0 + seed)]).astype(np.float32)
    blocks = (rng.random((h // 9 + 1, w // 9 + 1, 3)) > 0.7).astype(np.float32)
    hard = np.kron(blocks, np.ones((9, 9, 1), np.float32))[:h, :w]
    return np.ascontiguousarray(np.clip(np.where(hard > 0, 1.0 - base, base), 0.0, 1.0), np.float32)


def figure(g, size=SIZE, top=False):
    """The figure on frame `g` (a coverage, soft edged, a pixel or so further right on each frame): a body, a limb wider
    than the rim's disc, an arm and a crooked wire narrower than it, a thread a pixel and a half wide, specks, and a
    notch in the body. `top`: its head out past the frame's top."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (g % 9) * 1.3
    cx, cy = 0.45 * w + dx, (0.12 if top else 0.5) * h

    def blob(x, y, rx, ry):
        d = np.hypot((xx - x) / rx, (yy - y) / ry)
        return np.clip((1.0 - d) * min(rx, ry) + 0.5, 0.0, 1.0)

    def bar(x0, y0, x1, y1, width):
        p, a, b = np.stack([xx, yy], -1), np.array([x0, y0], np.float32), np.array([x1, y1], np.float32)
        u = np.clip(((p - a) @ (b - a)) / float((b - a) @ (b - a)), 0.0, 1.0)
        d = np.linalg.norm(p - (a + u[..., None] * (b - a)), axis=-1)
        return np.clip(0.5 * width - d + 0.5, 0.0, 1.0)
    m = blob(cx, cy, 0.16 * w, 0.17 * h)
    m = np.maximum(m, bar(cx + 0.1 * w, cy + 0.1 * h, cx + 0.3 * w, cy + 0.32 * h, 13.0))          # a limb
    m = np.maximum(m, bar(cx - 0.1 * w, cy, cx - 0.34 * w, cy - 0.12 * h, 4.5))                 # an arm
    m = np.maximum(m, bar(cx - 0.05 * w, cy + 0.14 * h, cx - 0.2 * w, cy + 0.3 * h, 5.5))       # a wire, ...
    m = np.maximum(m, bar(cx - 0.2 * w, cy + 0.3 * h, cx - 0.12 * w, cy + 0.38 * h, 5.5))       # ... crooked
    m = np.maximum(m, bar(cx + 0.02 * w, cy - 0.15 * h, cx + 0.35 * w, cy - 0.4 * h, 1.5))      # a thread
    for k in range(5):                                                                          # specks
        m = np.maximum(m, blob(cx + (0.2 + 0.05 * k) * w, cy - 0.02 * h, 1.6 + 0.4 * k, 1.6 + 0.4 * k))
    m = np.minimum(m, 1.0 - bar(cx - 0.02 * w, cy - 0.1 * h, cx + 0.06 * w, cy + 0.02 * h, 3.0))   # a notch
    return m


def plate(g, size=SIZE):
    """What the plate shot shows on frame `g`: colours across the figure that change from frame to frame."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.ascontiguousarray(np.clip(np.dstack([0.55 + 0.4 * np.sin(xx / 11.0 + g), 0.4 + 0.3 * np.cos(yy / 7.0),
                                                   0.2 + 0.6 * ((xx + yy + 3 * g) % 23 < 9)]), 0.0, 1.0), np.float32)


def sheet(**kw):
    return {"kind": "sheet", "name": "s", "from": 0.0, "to": 2.0, "objects": ["Rin*"], "shot": "p", "paper": False,
            "drift": False, **kw}


def runner(spec, folder, frames, size=SIZE, extra=(), top=False):
    """A FrameFx over `spec` (after the entries `extra`) whose figure layers and plates of `frames` and the span's first
    frame are on disk in `folder`, for both paths to read."""
    pl = plan(spec, size, extra)
    fx = pl["fx"][-1]
    key = FX.figure_key(fx)
    frames = sorted({*frames, fx["f0"]})
    for g in frames:
        GF.save(folder / TR.plate_rel("p", g), plate(g, size))
    ffx = GF.frame_fx(pl["fx"], size, folder, figures={(key, g): figure(g, size, top) for g in frames}, fps=FPS,
                      frame0=F0, hits={}, plate_of=lambda shot, g: P.read(folder / TR.plate_rel(shot, g), size))
    ffx.paths.plan = pl
    return ffx


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def check(gpu, folder, spec, frames=range(F0, F0 + 60, 6), **kw):
    """Each of `frames` drawn by both paths over a picture, within a level, the sticker changing the picture. The
    largest level difference."""
    ffx = runner(spec, folder, frames, **kw)
    fx = ffx.fxs[-1]
    most = 0
    for f in frames:
        img = picture(1000 + f)
        worst, over = gpu.check(ffx, fx, f, img)
        assert worst <= 1 and over == 0, f"frame {f}: {worst} levels, {over} pixels off by more than 1"
        assert np.abs(ffx._apply(fx, f, img) - img).max() > 0.1, f"frame {f}: no sticker"
        most = max(most, worst)
    return most


def note(request, worst):
    WORST[request.node.name] = worst
    print(f"\n{request.node.name}: max level difference {worst}")


# ================================================================================================= what the GPU draws
@pytest.mark.parametrize("spec", [
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM),                                    # the rim round its core
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge={"width": 42, "thin": 6}),              # a disc 2 px across
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge={"width": 42, "thin": 3}),              # under 2 px: round all of it
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge={"width": 42}),                         # no thin: round all of it
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge={"width": 6, "thin": 18}),              # a rim under 3 px: no blur
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=False),                                 # no rim
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM, shadow=False),                     # no shadow
    sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge={"width": 1, "thin": 1, "color": "gold"},
          shadow={"blur": 20.0, "offset": [-0.01, 0.02], "alpha": 0.6}),
], ids=["thin", "thin-small", "thin-under-2px", "round-all", "narrow-rim", "no-rim", "no-shadow", "hairline"])
def test_the_live_sticker(gpu, tmp_path, request, spec):
    note(request, check(gpu, tmp_path, spec))


@pytest.mark.parametrize("keys", [
    [{"t": 0.0, "dx": 0.03, "scale": 0.96}, {"t": 0.8, "dx": 0.01, "scale": 0.99, "ease": "linear"},
     {"t": 2.0, "dx": -0.03, "scale": 1.04, "ease": "linear"}],                                       # pair_skip's drift
    [{"t": 0.0, "scale": 0.5}, {"t": 0.8, "scale": 0.92, "ease": "out"},
     {"t": 1.6, "scale": 1.0, "ease": "out"}, {"t": 2.0, "scale": 2.6, "ease": "in"}],                  # shrunk by area
    [{"t": 0.0, "scale": 1.0}, {"t": 0.8, "dy": -0.03, "scale": 0.85, "ease": "in"},
     {"t": 2.0, "dx": -0.04, "dy": -0.16, "scale": 0.05, "turn": 12, "ease": "linear"}],               # turned, gone
], ids=["drift", "rise", "away"])
def test_keys_move_scale_and_turn_it(gpu, tmp_path, request, keys):
    spec = sheet(at=[0.52, 0.33], pivot=[0.52, 0.3], edge=RIM, keys=keys)
    note(request, check(gpu, tmp_path, spec, frames=range(F0, F0 + 60, 4)))


@pytest.mark.parametrize("spec, top", [
    (sheet(at=[0.95, 0.5], pivot=[0.5, 0.5], edge=RIM), False),                       # half out past the right edge
    (sheet(at=[0.3, 0.92], pivot=[0.5, 0.5], edge=RIM, keys=[{"t": 0.0, "scale": 1.3}]), False),   # and the bottom
    (sheet(edge=RIM), True),                                                           # where its plate has it: cut
    (sheet(at=[0.5, 0.1], pivot="base", height=0.6, edge=RIM), False),               # its box's foot, its height
    (sheet(at=[0.4, 0.5], pivot="center", edge=RIM, keys=[{"t": 0.0, "turn": -20}, {"t": 2.0, "turn": 25}]), False),
], ids=["right", "bottom", "top-of-its-plate", "base-height", "centroid-turning"])
def test_a_figure_off_the_frame_and_other_pivots(gpu, tmp_path, request, spec, top):
    note(request, check(gpu, tmp_path, spec, top=top))


def test_the_figure_cut_from_the_picture_itself(gpu, tmp_path, request):
    """Without a `shot` the figure is the cut's own (`objects` through the shot in the cut), its picture the picture
    as it reaches the sheet."""
    spec = {k: v for k, v in sheet(at=[0.55, 0.5], pivot=[0.5, 0.5], edge=RIM,
                                   keys=[{"t": 0.0, "scale": 0.7}, {"t": 2.0, "scale": 1.1}]).items() if k != "shot"}
    note(request, check(gpu, tmp_path, spec))


@pytest.mark.parametrize("extra", [
    {"drift": {"amount": 0.02, "turn": 2.0, "speed": 0.4}},                            # the desk's drift carries it
    {"strength": [[0.0, 0.2], [2.0, 0.9]]},
    {"slap": {"t": 0.6, "dust": 0}},                                                 # held large, dropped, squashed
    {"rect": [0.1, 0.3, 0.8, 0.75], "feather": 20.0},                                # kept to a part of the frame
], ids=["drift", "strength", "slap", "rect"])
def test_the_desk_a_strength_a_slap_and_a_rect(gpu, tmp_path, request, extra):
    spec = {**sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM), **extra}
    note(request, check(gpu, tmp_path, spec, frames=range(F0, F0 + 60, 3)))


def test_a_peel_draws_on_the_gpu_until_it_starts(gpu, tmp_path, request):
    spec = sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM, peel={"t": 1.0})
    note(request, check(gpu, tmp_path, spec, frames=range(F0, F0 + 30, 5)))
    ffx = runner(spec, tmp_path, (F0 + 30, F0 + 45, F0 + 59))
    assert all(GSH.ops(ffx, ffx.fxs[-1], f) is None for f in (F0 + 30, F0 + 45, F0 + 59))


def test_the_bounds_of_the_bare_parts_are_live_rims():
    """bare's bounds are where live_rim's float32 comparisons of whole px squared flip: r = 3 keeps a core 10 px squared
    (sqrt 9 = 3 is not over 3) and its rim out to 12 (sqrt 12 is 3.46, sqrt 13 3.61); under r = 1 there is no opening."""
    assert GSH.bare(6.0) == {"core": 10, "near": 12}
    assert GSH.bare(2.0) == {"core": 2, "near": 2}
    assert GSH.bare(5.0) == {"core": 7, "near": 9}
    assert GSH.bare(1.99) is None and GSH.bare(0.0) is None
    for thin in (2.0, 2.7, 3.3, 5.0, 6.0, 7.4, 12.0):
        b, r = GSH.bare(thin), 0.5 * thin
        d = np.sqrt(np.arange(400, dtype=np.float32))
        assert all((d[n] > r) == (n >= b["core"]) and (d[n] <= r + 0.5) == (n <= b["near"]) for n in range(400))


def test_the_figure_has_parts_the_rim_leaves_bare():
    """The cases above reach live_rim's opening: with `thin` the rim leaves the arm, the wire, the thread and the specks
    bare, and a disc 6 px across takes more of them than one 2 px across."""
    cov = figure(F0)
    white = (1.0, 1.0, 1.0)
    whole, small, thin = (SHF.live_rim(cov, (white, 14.0), t) for t in (0.0, 2.0, 6.0))
    assert (whole - thin > 0.5).sum() > 8000 and (whole - small > 0.5).sum() > 4000
    assert (small - thin > 0.5).sum() > 4000


# ================================================================================================= what stays on the CPU
@pytest.mark.parametrize("extra", [
    {"paper": {}},
    {"hollows": [{"t": 0.2, "at": [0.3, 0.3], "height": 0.3}]},
    {"doodles": {"count": 3}},
    {"tapes": {"count": 2}},
    {"scribbles": {"count": 2}},
], ids=["paper", "hollows", "doodles", "tapes", "scribbles"])
def test_a_sheet_with_more_than_its_sticker_stays_with_the_cpu(tmp_path, extra):
    spec = {**sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM), **extra}
    ffx = runner(spec, tmp_path, (F0 + 30,))
    fx = ffx.fxs[-1]
    assert all(GSH.ops(ffx, fx, f) is None for f in (F0, F0 + 30))
    assert PG.ops(ffx, fx, F0 + 30) is None


def test_a_slaps_dust_and_a_trail_keep_it_on_the_cpu(tmp_path):
    spec = sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM, slap={"t": 0.6})
    ffx = runner(spec, tmp_path, (F0 + 10, F0 + 20, F0 + 30, F0 + 40))
    fx = ffx.fxs[-1]
    assert GSH.ops(ffx, fx, F0 + 10) is not None                       # held, then falling: no dust yet
    assert GSH.ops(ffx, fx, F0 + 20) is None and GSH.ops(ffx, fx, F0 + 30) is None     # the dust flies
    assert GSH.ops(ffx, fx, F0 + 40) is not None
    trail = {"kind": "trails", "from": 0.0, "to": 2.0, "sheet": "s"}
    ffx = runner(sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM), tmp_path, (F0 + 30,), extra=[trail])
    assert GSH.ops(ffx, ffx.fxs[-1], F0 + 30) is None


def test_a_table_stays_with_the_cpu(tmp_path):
    ffx = runner(sheet(edge=RIM), tmp_path, (F0 + 30,))
    fx = {**ffx.fxs[-1], "clip": "footage/cup.mp4"}
    assert GSH.ops(ffx, fx, F0 + 30) is None


def test_the_op_says_what_mkr_post_needs(tmp_path):
    ffx = runner(sheet(at=[0.5, 0.5], pivot=[0.5, 0.5], edge=RIM, keys=[{"t": 0.0, "scale": 0.5}]), tmp_path, (F0 + 3,))
    fx = ffx.fxs[-1]
    (op,) = GFX.KINDS["sheet"].ops(ffx, fx, F0 + 3)
    assert op["op"] == "sheet" and op["figure"]["plate"].endswith(".png") and op["figure"]["warp"]["shrink"]
    assert op["bare"] == {"core": 10, "near": 12} and op["edge"]["width"] == pytest.approx(14.0)
    assert op["shadow"]["alpha"] == pytest.approx(0.3) and op["strength"] == 1.0
    assert GSH.ops(ffx, {**fx, "strength": [[0.0, 0.0]]}, F0 + 3) == []
