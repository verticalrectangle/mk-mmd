"""What a viewer sees of contours (mkr-post alone draws them: core.framefx.native_only): a band leaves a figure's outline on
its hit and travels out at its speed, in its stripes from the outline out, a wider one on an accent, standing where the
speed is 0, never over the figure. A disc as the figure on a flat ground through one plain mkr-post
(tests/gpu_fixtures.py). Skipped without the binary or a GPU."""
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (120, 100)
R = 20.0                        # the disc's radius, px
GROUND = (0.9, 0.0, 0.17)


def disc():
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(R + 0.5 - np.hypot(xx - w / 2, yy - h / 2), 0.0, 1.0)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def test_a_band_leaves_the_outline_on_its_hit_in_its_stripes_and_stands_where_the_speed_is_0(gpu, tmp_path):
    """speed 0.3 frame heights a second (30 px at 100 tall) until 0.5 s, then 0: a band left at 0.1 s is 6 px out at
    0.3 s and 12.5 px out from 0.5 s on, its white stripe inside its green one; one left on an accent is 1.5 times as
    wide, and laid over the older one where it reaches it."""
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
            "fx": [{"kind": "contours", "from": 0.0, "to": 1.0, "objects": "Fig*", "times": [0.1, 0.48],
                    "accents": [0.48], "accent": 1.5, "colors": ["#ffffff", "#00ff00"], "width": 0.08,
                    "speed": [[0.5, 0.3], [0.5333, 0.0]]}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    key = FX.figure_key(pl["fx"][0])
    pic = np.broadcast_to(np.asarray(GROUND, np.float32), (SIZE[1], SIZE[0], 3)).copy()
    pic[disc() > 0.5] = (0.09, 0.07, 0.12)
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)},
                      figures={(key, g): disc() for g in range(F0, F0 + 30)}, fps=FPS, frame0=F0, hits={})
    fx = ffx.fxs[0]

    def row(g):
        """The pixels right of the disc's middle along its row, from its edge out."""
        got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, fx, g))), np.uint8).reshape(SIZE[1], SIZE[0], 3)
        return got[SIZE[1] // 2, SIZE[0] // 2 + int(R):]

    a = row(F0 + 9)                                     # 0.3 s: the first band 6 .. 14 px out
    assert (a[8] == 255).all() and tuple(a[12]) == (0, 255, 0) and a[3][1] == 0 and a[17][1] == 0
    b = row(F0 + 24)                                    # 0.8 s: stood at 12.5 px; the accent's 1.1 px out, 12 wide
    assert (b[15] == 255).all() and tuple(b[19]) == (0, 255, 0)
    assert (b[4] == 255).all() and tuple(b[10]) == (0, 255, 0)
    centre = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, fx, F0 + 24))), np.uint8).reshape(SIZE[1], SIZE[0], 3)
    assert tuple(centre[SIZE[1] // 2, SIZE[0] // 2]) == (23, 18, 31)
    with pytest.raises(FX.FxError, match="mkr-post alone"):
        ffx._apply(fx, F0 + 9, pic)


def test_an_ink_figure_is_the_pictures_own_and_its_band_lies_where_a_layers_would(gpu, tmp_path):
    """No figure layer: `ink` takes her as the picture draws her (a figure another effect laid), the band 6 .. 14 px
    out at 0.3 s as from her layer, her ink untouched."""
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
            "fx": [{"kind": "contours", "from": 0.0, "to": 1.0, "ink": "#17111F", "times": [0.1],
                    "colors": ["#ffffff", "#00ff00"], "width": 0.08, "speed": 0.3}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    pic = np.broadcast_to(np.asarray(GROUND, np.float32), (SIZE[1], SIZE[0], 3)).copy()
    pic[disc() > 0.5] = (0x17 / 255, 0x11 / 255, 0x1F / 255)
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)}, fps=FPS, frame0=F0,
                      hits={})
    got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 9))), np.uint8).reshape(SIZE[1],
                                                                                                       SIZE[0], 3)
    a = got[SIZE[1] // 2, SIZE[0] // 2 + int(R):]
    assert (a[8] == 255).all() and tuple(a[12]) == (0, 255, 0) and a[3][1] == 0 and a[17][1] == 0
    assert tuple(got[SIZE[1] // 2, SIZE[0] // 2]) == (0x17, 0x11, 0x1F)


def test_a_closed_outline_leaves_a_narrow_gap_bare_and_a_band_stays_on_its_own_ground(gpu, tmp_path):
    """Two bars 3 px apart on red, a green panel from x = 63: at its birth the band (0 .. 8 px, white then blue) is
    kept out of the gap between the bars (`close` 3 px closes it) and off the green panel (`ground`)."""
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w]
    bars = (((xx >= 40) & (xx < 48)) | ((xx >= 51) & (xx < 59))) & (yy >= 30) & (yy < 70)
    pic = np.where((xx >= 63)[..., None], np.float32([0.0, 1.0, 0.0]), np.float32(GROUND)).astype(np.float32)
    pic[bars] = (0x17 / 255, 0x11 / 255, 0x1F / 255)
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
            "fx": [{"kind": "contours", "from": 0.0, "to": 1.0, "ink": "#17111F", "times": [0.1],
                    "colors": ["#ffffff", "#0000ff"], "width": 0.08, "speed": 0.3, "close": 0.03, "ground": True}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)}, fps=FPS, frame0=F0,
                      hits={})
    got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 3))), np.uint8).reshape(h, w, 3)
    assert tuple(got[50, 49]) == (230, 0, 43)            # the gap between the bars: closed, bare
    assert (got[50, 61] == 255).all()                    # 2 px right of a bar, on its red: the white stripe
    assert tuple(got[50, 65]) == (0, 255, 0)             # past the panel's edge: the green panel untouched
    assert (got[27, 44] == 255).all()                    # above the bars, on red: the white stripe
