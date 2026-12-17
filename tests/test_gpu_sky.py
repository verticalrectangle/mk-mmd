"""mkr-post's sky (mkmmd.gpufx.sky; fx/sky.rs, fx/clip.rs) against the CPU path (mkmmd.sky.SkyFx) on small synthetic
clips written with ffmpeg: a view that zooms in from far (shrunk by area) through about its own size (bilinear) to
close (bicubic, softened) while it turns, a clip that loops, one that holds its last frame, the true-colour grade's
every step (gain, gamma, saturation, the toe onto the floor; and none of them), a sky faded in by its strength, a
softened grade, the clip's own planes in other formats (4:4:4, 4:2:2, 10 bits, full range, an odd size, BT.601), each
frame drawn by both and compared within a level (tests/gpu_fixtures.py). Skipped without the mkr-post binary or a GPU."""
import shutil
import subprocess

import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import footage as FT
from mkmmd import gpufx as GFX
from mkmmd import postgpu as PG
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
W, H = 216, 384                         # a tall output, its width no multiple of the warps' 16-pixel runs
CLIP = (320, 180)                       # a wide clip: a tall frame shows a narrow or a turned part of it
DAWN = PAL.get("rose-pine-dawn")

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


def pattern(k, size, seed=0):
    """Clip frame k: smooth colour waves moving with k, sharp-edged blocks sliding right and a thin grid over them, so
    sampling between pixels, the chroma's subsampling and the clip's own frames all show."""
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = rng.random(6) * 6.28
    base = np.stack([0.5 + 0.4 * np.sin(xx * 0.05 + yy * 0.03 + phase[c] + 0.3 * k) * np.cos(yy * 0.04 - phase[c + 3])
                     for c in range(3)], -1)
    blocks = rng.random((h // 9 + 1, w // 9 + 1, 3)) > 0.7
    hard = np.roll(np.kron(blocks, np.ones((9, 9, 1)))[:h, :w].astype(bool), 2 * k, axis=1)
    pic = np.where(hard, 1.0 - base, base)
    pic[(yy.astype(int) % 23) == 0] = [0.95, 0.9, 0.2]
    pic[(xx.astype(int) % 31) == 0] = [0.1, 0.15, 0.6]
    return (np.clip(pic, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def write(path, n, size=CLIP, pix="yuv420p", codec="libx264", extra=(), seed=0):
    """A clip of `n` frames of `pattern` at FPS, encoded by ffmpeg's `codec` in pixel format `pix`."""
    w, h = size
    tune = ["-crf", "8", "-g", "12"] if codec == "libx264" else []
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "pipe:0", "-c:v", codec, "-pix_fmt", pix, *tune, *extra, str(path)]
    subprocess.run(cmd, input=b"".join(pattern(k, size, seed).tobytes() for k in range(n)), check=True)
    return path


def plan(sky, duration=3.0):
    data = {"project": {"duration": duration}, "output": [{"name": "o", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": [{"kind": "sky", "from": 0.0, **sky}]}
    return TR.plan(data, FPS, F0, DAWN)


def sky_fx(folder, sky):
    pl = plan(sky)
    return GF.frame_fx(pl["fx"], (W, H), folder, fps=FPS, frame0=F0, footage_of=FT.source(folder))


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU((W, H), tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def under(seed):
    """What the sky is laid over: a flat colour (a faded sky shows it)."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(np.broadcast_to(rng.random(3).astype(np.float32), (H, W, 3)), np.float32)


def check(gpu, folder, sky, frames):
    """Every frame of `frames` drawn by both paths within a level; and the sky changed the picture on some of them."""
    ffx = sky_fx(folder, sky)
    fx = ffx.fxs[0]
    drew = 0
    for f in frames:
        img = under(f)
        worst, over = gpu.check(ffx, fx, f, img)
        assert worst <= 1 and over == 0, f"sky frame {f}: {worst} levels, {over} pixels off by more than 1"
        drew += int(np.abs(ffx._apply(fx, f, img) - img).max() > 1.0 / 255.0)
    assert drew, "sky: changed no frame"
    return ffx


GRADE = {"floor": "#232136", "saturation": 1.3, "gamma": 1.12, "gain": [0.9, 1.0, 1.15]}


def test_a_view_zooming_in_from_far_to_close_while_it_turns(gpu, tmp_path):
    write(tmp_path / "c.mp4", 40)
    view = [{"t": 0.0, "at": [0.5, 0.5], "height": 3.5, "turn": 0.0},            # far: shrunk by area first
            {"t": 0.3, "at": [0.45, 0.55], "height": 2.6, "ease": "linear"},     # a little smaller than it is: bilinear
            {"t": 0.45, "turn": 20.0, "ease": "linear"},
            {"t": 0.8, "at": [0.6, 0.4], "height": 0.12, "turn": -30.0, "ease": "inout"}]    # close: bicubic, soft
    sky = {"to": 1.0, "grade": GRADE, "clips": [{"t": 0.0, "clip": "c.mp4", "view": view}]}
    check(gpu, tmp_path, sky, [F0, F0 + 5, F0 + 9, F0 + 12, F0 + 17, F0 + 21, F0 + 26, F0 + 29])


def test_a_loop_a_hold_at_the_end_and_a_clip_after_another(gpu, tmp_path):
    write(tmp_path / "a.mp4", 10, seed=1)
    write(tmp_path / "b.mp4", 12, seed=2)
    sky = {"to": 2.0, "grade": {"floor": "#232136"},
           "clips": [{"t": 0.0, "clip": "a.mp4", "loop": True, "in": 0.1, "rate": 1.5, "view": {"height": 1.0}},
                     {"t": 1.0, "clip": "b.mp4", "in": 0.2, "view": {"height": 0.9, "at": [0.4, 0.5]}}]}
    ffx = check(gpu, tmp_path, sky, [F0, F0 + 3, F0 + 7, F0 + 12, F0 + 19, F0 + 30, F0 + 31, F0 + 44, F0 + 58])
    seg = ffx.fxs[0]["clips"][1]["layers"][0]
    clip = ffx._sky_layer(ffx.fxs[0], 1, 0)[0]
    assert clip.index(0.95, seg["in"], seg["rate"], seg["loop"]) == clip.count - 1       # held on its last frame


@pytest.mark.parametrize("grade", [
    {"floor": [0.0, 0.0, 0.0]},                                                      # none of the steps
    {"floor": "#232136", "gamma": 0.8},
    {"floor": "text", "saturation": 0.0, "gain": 1.4},
    {"floor": "#232136", "soften": 0.004, "saturation": 1.6},
])
def test_the_true_colour_grade_each_step(gpu, tmp_path, grade):
    write(tmp_path / "c.mp4", 12)
    sky = {"to": 1.0, "grade": grade, "clips": [{"t": 0.0, "clip": "c.mp4", "view": {"height": 0.8, "turn": 5.0}}]}
    check(gpu, tmp_path, sky, [F0 + 2, F0 + 7])


def test_a_sky_faded_in_by_its_strength_and_a_clips_own_grade_over_the_skys(gpu, tmp_path):
    write(tmp_path / "c.mp4", 20)
    sky = {"to": 1.0, "grade": {"floor": "#232136", "gamma": 1.1}, "strength": [[0.0, 0.0], [0.5, 1.0]],
           "clips": [{"t": 0.0, "clip": "c.mp4", "view": {"height": 1.2}, "saturation": 1.4, "gain": [1.0, 0.9, 1.2]}]}
    check(gpu, tmp_path, sky, [F0, F0 + 5, F0 + 11, F0 + 16])


@pytest.mark.parametrize("name, pix, size, codec, extra", [
    ("c.mp4", "yuv444p", CLIP, "libx264", ()), ("c.mp4", "yuv422p", CLIP, "libx264", ()),
    ("c.mp4", "yuv420p10le", CLIP, "libx264", ()), ("c.mp4", "yuvj420p", CLIP, "libx264", ()),
    ("c.mkv", "yuv420p", (161, 91), "ffv1", ()), ("c.mp4", "yuv420p", CLIP, "libx264", ("-colorspace", "bt470bg")),
])
def test_the_clips_own_planes_in_other_formats(gpu, tmp_path, name, pix, size, codec, extra):
    write(tmp_path / name, 6, size=size, pix=pix, codec=codec, extra=extra)
    sky = {"to": 1.0, "grade": {"floor": "#232136"}, "clips": [{"t": 0.0, "clip": name, "view": {"height": 2.5}}]}
    check(gpu, tmp_path, sky, [F0 + 1, F0 + 4])


@pytest.mark.parametrize("melts", [
    {"melt": [{"from": 0.0, "to": 1.0, "dir": "up", "run": "light", "length": 0.45, "level": 0.6,
               "strength": [[0.0, 0.2], [0.5, 1.0]]}]},
    {"melt": [{"from": 0.0, "to": 1.0, "dir": "down", "run": "light", "length": 0.3, "level": 0.45,
               "area": [0.1, 0.2, 0.8, 0.9], "feather": 0.05, "seed": 4}]},
    {"melt": [{"from": 0.0, "to": 1.0, "run": "all", "length": 0.2, "area": [0.0, 0.3, 1.0, 0.7]},
              {"from": 0.2, "to": 1.0, "dir": "up", "run": "light", "length": 0.1, "level": 0.5}]},
    {"layer": [{"from": 0.1, "to": 0.9, "run": "all", "length": 0.3, "strength": [[0.1, 0.0], [0.9, 1.0]]}]},
])
def test_the_melts_of_the_sky_and_of_its_layer(gpu, tmp_path, melts):
    write(tmp_path / "c.mp4", 20)
    sky = {"to": 1.0, "grade": {"floor": "#232136", "saturation": 1.2},
           "clips": [{"t": 0.0, "clip": "c.mp4", "view": {"height": 1.3, "turn": 3.0}, "melt": melts.get("layer")}],
           **({"melt": melts["melt"]} if "melt" in melts else {})}
    check(gpu, tmp_path, sky, [F0, F0 + 4, F0 + 8, F0 + 15, F0 + 25])


def smear_sky(smear, view=None):
    """Two clips, the second smeared in at 0.5 s."""
    return {"to": 1.5, "grade": {"floor": "#232136", "gamma": 1.05},
            "clips": [{"t": 0.0, "clip": "a.mp4", "view": {"height": 1.4, "turn": 2.0}},
                      {"t": 0.5, "clip": "b.mp4", "view": view or {"height": 1.6}, "saturation": 1.2, "smear": smear}]}


@pytest.mark.parametrize("smear", [
    {"dur": 0.4, "block": 24, "flow": {"kind": "drift", "angle": -90, "amount": 10}},
    {"dur": 0.3, "block": 12, "bleed": 0.0, "jump": [0.1, -0.05], "ease": "linear"},
    {"dur": 0.4, "block": 16, "flow": {"kind": "zoom", "amount": 6}, "patch": 0.2},
])
def test_a_smear_along_a_made_up_motion_every_frame_and_out_of_order(gpu, tmp_path, smear):
    write(tmp_path / "a.mp4", 40, seed=3)
    write(tmp_path / "b.mp4", 40, seed=4)
    f0 = F0 + 15
    check(gpu, tmp_path, smear_sky(smear), [f0 - 1, f0, f0 + 1, f0 + 2, f0 + 3, f0 + 6, f0 + 7, f0 + 5, f0 + 11])


def test_a_smear_along_the_new_clips_own_motion_moves_as_the_cpus(gpu, tmp_path):
    """Farneback's flow on the GPU is OpenCV's algorithm in float32, not its bits: the smear's blocks move as the CPU
    path's within a pixel or two of the flow's average, so the pictures differ along a few blocks' edges only."""
    write(tmp_path / "a.mp4", 40, seed=3)
    write(tmp_path / "b.mp4", 40, seed=4)
    ffx = sky_fx(tmp_path, smear_sky({"dur": 0.4, "block": 24, "gain": 2.0}))
    fx = ffx.fxs[0]
    f0 = F0 + 15
    for f in range(f0 - 1, f0 + 13):
        ops = GFX.KINDS["sky"].ops(ffx, fx, f)
        assert ops is not None
        got = np.frombuffer(gpu.draw(under(f), ops), np.uint8).reshape(H, W, 3).astype(np.int16)
        want = GF.P.to_u8(ffx._apply(fx, f, under(f))).astype(np.int16)
        d = np.abs(got - want)
        assert (d > 1).mean() < 0.15 and d.mean() < 3.0, f"frame {f}: {(d > 1).mean():.3f} off, mean {d.mean():.2f}"


@pytest.mark.parametrize("grade", [None, {"lean": 0.2}])
def test_a_grade_by_warmth_is_drawn_from_the_clip_as_opencv_reads_it(gpu, tmp_path, grade):
    """The CPU grades by warmth what OpenCV decodes (swscale's fixed point); mkr-post takes the clip's planes through the
    same matrix in float32, a code value or two from it, and the mix of the two ramps by each pixel's warmth widens that
    to a few levels on a pixel in a hundred: never a step one sees."""
    write(tmp_path / "c.mp4", 20)
    sky = {"to": 1.0, **({} if grade is None else {"grade": grade}),
           "clips": [{"t": 0.0, "clip": "c.mp4", "view": {"height": 1.3, "turn": 3.0}}]}
    ffx = sky_fx(tmp_path, sky)
    fx = ffx.fxs[0]
    for f in (F0, F0 + 9, F0 + 17):
        ops = GF.PG.ops(ffx, fx, f)
        assert ops is not None, "a grade by warmth: left to the CPU"
        got = np.frombuffer(gpu.draw(under(f), GF.PG.hand(ffx, ops)), np.uint8).reshape(H, W, 3).astype(np.int16)
        d = np.abs(got - GF.P.to_u8(ffx._apply(fx, f, under(f))).astype(np.int16))
        assert d.max() <= 12 and (d > 4).mean() < 0.01 and d.mean() < 1.5, \
            f"frame {f}: worst {d.max()}, {(d > 4).mean():.4f} off by more than 4, mean {d.mean():.2f}"


def test_what_stays_on_the_cpu_and_what_draws_nothing(tmp_path):
    write(tmp_path / "c.mp4", 6)
    every = [{"from": 0.0, "to": 1.0, "run": "all", "length": 0.2}]
    for sky, why in (({"to": 1.0, "melt": every, "clips": [{"t": 0.0, "clip": "c.mp4"}]},
                      "a melt of every pixel under a grade by ramps"),
                     ({"to": 1.0, "grade": {"floor": "text"}, "clips": [{"t": 0.0, "paper": True}]}, "the paper")):
        ffx = sky_fx(tmp_path, sky)
        assert GFX.KINDS["sky"].ops(ffx, ffx.fxs[0], F0 + 1) is None, why
    ffx = sky_fx(tmp_path, {"to": 1.0, "grade": {"floor": "text"}, "strength": [[0.0, 0.0], [1.0, 1.0]],
                            "clips": [{"t": 0.0, "clip": "c.mp4"}]})
    assert GFX.KINDS["sky"].ops(ffx, ffx.fxs[0], F0) == []                         # strength 0: nothing drawn


def test_a_game_clip_scaled_nearest_keeps_its_pixels_hard(gpu, tmp_path):
    """`sample = "nearest"` close up: both paths agree, and every pixel of the sky is the clip's pixel it lands on,
    repeated whole (the blocks along a row are runs of one colour, no smoothed edge between them)."""
    write(tmp_path / "c.mp4", 12)
    sky = {"to": 1.0, "sample": "nearest", "grade": {"floor": [0.0, 0.0, 0.0]},
           "clips": [{"t": 0.0, "clip": "c.mp4", "view": {"height": 0.12, "at": [0.4, 0.5]}}]}
    ffx = check(gpu, tmp_path, sky, [F0 + 2, F0 + 7])
    got = np.frombuffer(gpu.draw(under(1), PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 2))), np.uint8)
    rows = got.reshape(H, W, 3).astype(int)[::37]
    for row in rows:                                        # a clip pixel is some 18 frame pixels wide here
        runs = [len(r) for r in np.split(row, np.flatnonzero(np.abs(np.diff(row, axis=0)).max(1) > 0) + 1)]
        assert len(runs) > 3 and min(runs[1:-1]) >= 8
