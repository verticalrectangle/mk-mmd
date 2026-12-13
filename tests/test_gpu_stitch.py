"""What a viewer sees of a stitch (mkr-post alone draws it: core.framefx.native_only): the picture as counted cross-stitch,
what is built (its layer) in full cross and in its own floss, the rest in half stitch in the other floss; the first pass
lays the half stitches, the return pass crosses what is built, and at no coverage the picture is untouched; a small
saturated tone wins its cell in what is built. A disc as the built figure on a flat ground through one plain mkr-post
(tests/gpu_fixtures.py), 12 px cells. Skipped without the binary or a GPU."""
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (216, 216)               # 12 px cells at `cell` 60 (px at 1080 on the short side)
RED, BLUE = (0.9, 0.1, 0.1), (0.1, 0.2, 0.8)


def disc():
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(60.5 - np.hypot(xx - w / 2, yy - h / 2), 0.0, 1.0)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def stitched(gpu, tmp_path, pic, **keys):
    """A draw function (frame -> the picture, int rows of 0..255) of a stitch over `pic`, the disc its built figure."""
    fx = {"kind": "stitch", "from": 0.0, "to": 1.0, "cell": 60, "cloth": "#222222", "full": "Fig*",
          "coverage": [[0.0, 0.0], [0.6, 1.0]], "colors": ["#e01818", "#ffffff"], "half": ["#1830c0", "#20a020"]}
    fx.update(keys)
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}], "fx": [fx]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    key = FX.figure_key({"objects": ["Fig*"]})
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)},
                      figures={(key, g): disc() for g in range(F0, F0 + 30)}, fps=FPS, frame0=F0, hits={})
    e = ffx.fxs[0]

    def draw(g):
        got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, e, g))), np.uint8)
        return got.reshape(SIZE[1], SIZE[0], 3).astype(int)
    return draw, ffx, e


def flat():
    pic = np.broadcast_to(np.asarray(BLUE, np.float32), (SIZE[1], SIZE[0], 3)).copy()
    pic[disc() > 0.5] = RED
    return pic


def test_the_return_pass_crosses_what_is_built_right_behind_the_half_pass_and_no_coverage_leaves_the_picture(
        gpu, tmp_path):
    """Cell (9, 9) is hers, at the start; cell (1, 1) the ground's. Just after the needle sets off her cell has its
    first leg (/) and not its second (\\); a few frames on she is crossed in her red while the half pass is still
    out over the picture (never left half stitched); at the end the ground's cell is still half stitch in its blue,
    the cloth between; at no coverage the picture is as it was."""
    pic = flat()
    draw, ffx, e = stitched(gpu, tmp_path, pic)
    assert (draw(F0) == np.round(pic * 255).astype(np.uint8)).all()
    first, crossed, done = draw(F0 + 2), draw(F0 + 6), draw(F0 + 20)
    back, fwd = (111, 111), (116, 111)                   # (y, x): on her cell's second leg only, on its first only
    assert first[back].max() < 70 and first[fwd][0] > 2 * first[fwd][2] + 40
    assert crossed[back][0] > 2 * crossed[back][2] + 40 and crossed[fwd][0] > 2 * crossed[fwd][2] + 40
    assert done[back][0] > 2 * done[back][2] + 40 and done[fwd][0] > 2 * done[fwd][2] + 40
    gb, gf = (15, 15), (20, 15)                          # the ground's cell: second leg never, first leg in blue
    assert done[gb].max() < 70 and done[gf][2] > done[gf][0] + 40
    with pytest.raises(FX.FxError, match="mkr-post alone"):
        ffx._apply(e, F0 + 9, pic)


def test_a_built_cell_takes_a_built_floss_and_a_small_saturated_tone_wins_its_cell(gpu, tmp_path):
    """Her body green (nearest the ground's floss) is still stitched in her own floss, never green; a red stripe a
    third of a cell wide down column 9 takes column 9's cells, column 10's stay white."""
    pic = np.broadcast_to(np.asarray(BLUE, np.float32), (SIZE[1], SIZE[0], 3)).copy()
    pic[disc() > 0.5] = (0.15, 0.75, 0.2)
    draw, _, _ = stitched(gpu, tmp_path, pic, colors=["#ffffff", "#e01818"])
    got = draw(F0 + 20)
    for y, x in ((116, 111), (116, 135), (92, 99)):      # first legs of three of her cells
        r, g, b = (int(v) for v in got[y, x])
        assert not (g > r + 30 and g > b + 30)
    pic = np.broadcast_to(np.asarray(BLUE, np.float32), (SIZE[1], SIZE[0], 3)).copy()
    pic[disc() > 0.5] = (0.95, 0.95, 0.95)
    pic[:, 108:112][disc()[:, 108:112] > 0.5] = RED
    draw, _, _ = stitched(gpu, tmp_path, pic, colors=["#ffffff", "#e01818"])
    got = draw(F0 + 20)
    assert got[116, 111][0] > 2 * got[116, 111][1] + 30   # column 9: red
    assert got[116, 123].min() > 150                       # column 10: white


def test_slips_carry_the_frame_befores_stitches_in_order_and_a_frame_out_of_order_starts_afresh(gpu, tmp_path):
    """The disc moves 6 px right a frame; every block slips (level 1) with floats and the wash on: in order, frame 13
    carries what frames 10 .. 12 stitched (blocks dragged along the motion), so it differs from frame 13 drawn again
    after a frame out of order (nothing held for it: its own stitches); neither stops mkr-post."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def moved(g):
        pic = np.broadcast_to(np.asarray(BLUE, np.float32), (h, w, 3)).copy()
        pic[np.hypot(xx - 60 - 6 * (g - F0), yy - h / 2) < 40] = RED
        return pic
    fx = {"kind": "stitch", "from": 0.0, "to": 1.0, "cell": 60, "cloth": "#222222", "coverage": 1.0,
          "colors": ["#e01818", "#1830c0"], "slip": {"level": 1.0, "block": 2, "hold": 1},
          "floats": {"times": [0.3, 0.4], "share": 0.5, "length": 4}, "wash": {"level": 0.3}, "light": "#f0e0c0"}
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}], "fx": [fx]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    frames = {g: moved(g) for g in range(F0, F0 + 30)}
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames=frames, fps=FPS, frame0=F0, hits={})
    e = ffx.fxs[0]

    def draw(g):
        got = np.frombuffer(gpu.draw(frames[g], PG.hand(ffx, PG.ops(ffx, e, g))), np.uint8)
        return got.reshape(h, w, 3).astype(int)
    seq = [draw(F0 + k) for k in (10, 11, 12, 13)]
    draw(F0 + 20)
    again = draw(F0 + 13)
    assert np.abs(seq[3] - again).sum() > 0
    assert all(np.abs(a - frames[F0 + k] * 255).sum() > 0 for a, k in zip(seq, (10, 11, 12, 13)))
