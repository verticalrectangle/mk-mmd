"""The canvas's pixel look (mkmmd.core.pixels, mkmmd.gpufx.pixels and screens, mkr-post fx/pixels.rs) on synthetic
pictures: every cell of the grid one colour, the grid on the frame's corner at two sizes; a flat picture of two colours
with a figure comes out in exactly those two and the outline's; strength 0 leaves the frame's bytes alone; the wall's
counts and tiling. The GPU tests skip without the mkr-post binary or a GPU (tests/gpu_fixtures.py)."""
import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import pixels as PX
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
DAWN = PAL.get("rose-pine-dawn")


def plan(spec, size, duration=1.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": list(size)}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": [spec]}
    return TR.plan(data, FPS, F0, DAWN)


def noise(size, seed):
    """Hard-edged blocks of random colours at a size no grid divides, with noise over them: no two cells alike."""
    w, h = size
    rng = np.random.default_rng(seed)
    blocks = rng.random((h // 7 + 1, w // 7 + 1, 3)).astype(np.float32)
    pic = np.kron(blocks, np.ones((7, 7, 1), np.float32))[:h, :w]
    return np.ascontiguousarray(np.clip(pic + rng.normal(0.0, 0.05, (h, w, 3)), 0.0, 1.0), np.float32)


def disc(size, cx=0.5, cy=0.45, r=0.3):
    """A figure's coverage, antialiased: a disc."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(r * w + 0.5 - np.hypot(xx - cx * w, yy - cy * h), 0.0, 1.0)


def draw(tmp_path, size, spec, img, figure=None):
    """Entry `spec` drawn by mkr-post over `img` on its first frame: (rgb uint8 (h, w, 3), the ops)."""
    pl = plan(spec, size)
    fx0 = pl["fx"][0]
    figures = None if figure is None else {(FX.figure_key(fx0), F0): figure}
    ffx = GF.frame_fx(pl["fx"], size, tmp_path, figures=figures, fps=FPS, frame0=F0)
    fx = ffx.fxs[0]
    ops = PG.ops(ffx, fx, F0)
    gpu = GF.GPU(size, tmp_path)
    try:
        got = np.frombuffer(gpu.draw(img, ops), np.uint8).reshape(size[1], size[0], 3)
    finally:
        gpu.close()
    return got, ops


@pytest.mark.parametrize("size,grid,cell", [((1080, 1920), 4, 4), ((540, 960), 4, 2), ((540, 960), 5, 3),
                                            ((1080, 1920), 6, 6)])
def test_every_cell_is_one_colour_from_the_corner(tmp_path, size, grid, cell):
    assert PX.cell(grid, size) == cell
    got, _ = draw(tmp_path, size, {"kind": "pixels", "from": 0.0, "to": 1.0, "grid": grid}, noise(size, grid))
    w, h = size
    gw, gh = -(-w // cell), -(-h // cell)
    pad = np.zeros((gh * cell, gw * cell, 3), np.int16)
    pad[:h, :w] = got
    blocks = pad.reshape(gh, cell, gw, cell, 3)
    first = blocks[:, :1, :, :1]
    inside = np.ones((gh, cell, gw, cell), bool)
    inside.reshape(gh * cell, gw * cell)[h:, :] = False
    inside.reshape(gh * cell, gw * cell)[:, w:] = False
    assert not ((blocks != first).any(axis=-1) & inside).any(), "a cell of more than one colour"
    # and the cells are the grid's: neighbouring cells differ (the noise has no two alike), so the stairs are on it
    assert (np.abs(np.diff(first[:, 0, :, 0].astype(np.int16), axis=1)).max(axis=-1) > 0).mean() > 0.9


def test_two_flat_colours_stay_two_with_the_outline(tmp_path):
    """A flat `base` ground with a `rose` disc on it (its edge antialiased in both the picture and its layer): out
    comes base, rose and the outline's and shadow's `text`, nothing between them."""
    size = (540, 960)
    base, rose, text = (np.asarray(FX._colour(c, DAWN, c), np.float32) for c in ("base", "rose", "text"))
    m = disc(size)
    img = np.ascontiguousarray(base * (1.0 - m[..., None]) + rose * m[..., None], np.float32)
    got, _ = draw(tmp_path, size, {"kind": "pixels", "from": 0.0, "to": 1.0, "objects": "her*", "shade": "dither"},
                  img, figure=m)
    want = np.round(np.stack([base, rose, text]) * 255.0)
    seen = np.unique(got.reshape(-1, 3), axis=0).astype(np.float32)
    assert len(seen) == 3, f"{len(seen)} colours: {seen.tolist()}"
    assert np.abs(seen[:, None] - want[None]).max(axis=-1).min(axis=1).max() <= 1.0, "a colour not of the three"


def test_strength_zero_leaves_the_frame_alone(tmp_path):
    size = (540, 960)
    img = noise(size, 3)
    got, ops = draw(tmp_path, size, {"kind": "pixels", "from": 0.0, "to": 1.0, "strength": [[0.0, 0.0], [0.5, 1.0]]},
                    img)
    assert ops == []
    from mkmmd import post as P
    assert got.tobytes() == P.to_u8(img).tobytes()


def test_strength_goes_through_coarser_grids():
    fx = {"grid": 4}
    assert [PX.grid_at(fx, s) for s in (0.05, 0.4, 0.7, 1.0)] == [16, 8, 4, 4]
    assert [PX.grid_at({"grid": 12}, s) for s in (0.05, 0.9)] == [16, 12]


@pytest.mark.parametrize("rect", [(0, 0, 270, 480), (10, 30, 226, 330), (0, 0, 300, 200)])
def test_the_wall_doubles_and_tiles_its_rect(rect):
    x0, y0, x1, y1 = rect
    for count in (1, 2, 4, 8, 16):
        tiles = PX.tiles(count, rect)
        assert len(tiles) == count
        cover = np.zeros((y1, x1), int)
        for a, b, c, d in tiles:
            assert c > a and d > b
            cover[b:d, a:c] += 1
        assert (cover[y0:y1, x0:x1] == 1).all(), f"{count}: the tiles overlap or leave a gap"
    assert PX.layout(16, (x1 - x0, y1 - y0)) == (4, 4)

@pytest.mark.parametrize("rect", [(5, 3, 260, 400), (0, 0, 300, 200)])
def test_a_wall_short_of_its_count_keeps_its_sets_shape(rect):
    """One and two sets are not stretched over the rect: every set has the full wall's set's shape (within a cell),
    no larger than twice it, inside its rect, none overlapping; the full wall is edge to edge."""
    x0, y0, x1, y1 = rect
    full = PX.tiles(16, rect, 16)
    fw, fh = (x1 - x0) / 4, (y1 - y0) / 4
    for count in (1, 2, 4, 8):
        tiles = PX.tiles(count, rect, 16)
        cover = np.zeros((y1, x1), int)
        for a, b, c, d in tiles:
            assert x0 <= a < c <= x1 and y0 <= b < d <= y1
            assert abs((c - a) / (d - b) - fw / fh) < 0.03, f"{count}: stretched"
            assert c - a <= 2 * fw + 1
            cover[b:d, a:c] += 1
        assert cover.max() == 1
    assert full == PX.tiles(16, rect)



def test_the_wall_counts_on_its_times():
    pl = plan({"kind": "screens", "from": 0.0, "to": 3.0, "clips": ["a", "b"], "times": [0.5, 1.0, 1.5, 2.0, 2.5]},
              (540, 960), duration=3.0)
    fx = pl["fx"][0]
    assert [PX.count_at(fx, t) for t in (0.2, 0.5, 0.99, 1.0, 2.2, 2.9)] == [0, 1, 1, 2, 8, 16]
    with pytest.raises(Exception, match="each double"):
        plan({"kind": "screens", "from": 0.0, "to": 3.0, "clips": ["a"], "times": [0.5, 1.0], "counts": [1, 3]},
             (540, 960), duration=3.0)
