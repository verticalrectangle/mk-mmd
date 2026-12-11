"""What a viewer sees of a key whose planes drift apart, of a key showing another shot's plate and of a key opening from
a figure's outline (`drift`, `plate`, `outline`: core.framefx.native_only, mkr-post alone draws them, so there is no CPU
path to compare with): each plane of the keyed picture moved by its own offset, the frame's edge repeated; once the drift
has come back to nothing the plate's picture exactly; the ground keyed out to `reach` round the figure, further as the
drift's level steps up. Synthetic pictures through one plain mkr-post (tests/gpu_fixtures.py). Skipped without the
binary or a GPU."""
from pathlib import Path

import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import framefx as FF
from mkmmd import gpufx as GFX
from mkmmd import post as P
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (96, 64)
PX = 4                          # px each plane drifts on the first frame


def plan(fx):
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}, {"name": "p", "plate": True}], "fx": [fx]}
    return TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))


def noise(seed):
    w, h = SIZE
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


def shifted(img, dx, dy):
    """`img` moved (dx, dy) whole px, the edge repeated."""
    h, w = img.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return img[ys][:, xs]


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def frame_fx(pl, folder, plates):
    """A FrameFx over `pl` whose cut frames are noise and whose shot `p` has the plates `plates` ({frame: picture})."""
    folder = Path(folder)
    files = {g: GF.save(folder / f"{g:05d}.png", noise(g)) for g in range(F0, F0 + 30)}
    for g, pic in plates.items():
        GF.save(folder / TR.plate_rel("p", g), pic)
    scratch = folder / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    return FF.FrameFx(pl["fx"], SIZE, fps=FPS, frame0=F0, frame_of=lambda g: P.read(files[g], SIZE),
                      point_of=None, paths=GFX.Paths(files, folder, SIZE, plan=pl, scratch=scratch))


def test_each_plane_moves_by_its_own_offset_and_the_edge_repeats(gpu, tmp_path):
    """Nothing keyed (a hard key of a colour the picture lacks): red moves right, green up, blue left, PX px each (a
    quarter of it times a curve at 2 and a step of 2 passed)."""
    pl = plan({"kind": "key", "from": 0.0, "to": 1.0, "color": "#123456", "tolerance": 0.0, "soft": 0.0,
               "back": "#ffffff", "drift": {"distance": PX / 4 / SIZE[1], "angles": [0, 90, 180], "steps": [0.05],
                                            "step": 2.0, "curve": {"values": [2.0] * 40, "smooth": 0.2}}})
    ffx = frame_fx(pl, tmp_path, {})
    img = noise(7)
    got = np.frombuffer(gpu.draw(img, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 3))), np.uint8).reshape(SIZE[1], SIZE[0], 3)
    want = np.dstack([shifted(img, PX, 0)[..., 0], shifted(img, 0, -PX)[..., 1], shifted(img, -PX, 0)[..., 2]])
    assert int(np.abs(got.astype(int) - P.to_u8(want).astype(int)).max()) <= 1


def test_the_plate_shows_through_apart_then_snaps_to_exactly_its_picture(gpu, tmp_path):
    """Everything keyed onto shot p's plate: on the first frame its planes are apart, once the drift is back to 0 the
    frame is the plate's picture byte for byte; the plan asks mk render for the plate, and the CPU path refuses."""
    pl = plan({"kind": "key", "from": 0.0, "to": 1.0, "color": "#E5002B", "tolerance": 2.0, "soft": 0.0, "plate": "p",
               "drift": {"distance": [[0.0, PX / SIZE[1]], [0.2, 0.0]], "angles": [0, 90, 180]}})
    assert all({"kind": "plate", "shot": "p"} in items for items in TR.demands(pl).values())
    plates = {g: noise(500 + g) for g in range(F0, F0 + 30)}
    ffx = frame_fx(pl, tmp_path, plates)
    fx = ffx.fxs[0]

    def drawn(g):
        raw = gpu.draw(noise(1000 + g), PG.hand(ffx, PG.ops(ffx, fx, g)))
        return np.frombuffer(raw, np.uint8).reshape(SIZE[1], SIZE[0], 3)

    plate = P.to_u8(P.read(tmp_path / TR.plate_rel("p", F0), SIZE))
    apart = drawn(F0)
    assert int(np.abs(apart[..., 0].astype(int) - shifted(plate, PX, 0)[..., 0].astype(int)).max()) <= 1
    assert int(np.abs(apart[..., 1].astype(int) - shifted(plate, 0, -PX)[..., 1].astype(int)).max()) <= 1
    g = F0 + 9
    assert drawn(g).tobytes() == P.to_u8(P.read(tmp_path / TR.plate_rel("p", g), SIZE)).tobytes()
    with pytest.raises(FX.FxError, match="mkr-post alone"):
        ffx._apply(fx, g, noise(3))


def test_an_outline_front_keys_the_ground_out_to_its_reach_round_the_figure_further_as_the_level_steps(gpu, tmp_path):
    """A disc 20 px across the middle on a flat ground: reach 0.1 of the frame's height (6.4 px at 64 tall) keys the
    ground out to it from her outline, never her (her ink is far from the key colour); the drift's step at 0.5 s
    doubles it (12.8 px). Nothing drifts (distance 0)."""
    ground, ink = (0.9, 0.0, 0.17), (0.09, 0.07, 0.12)
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cov = np.clip(10.5 - np.hypot(xx - w / 2, yy - h / 2), 0.0, 1.0)
    pic = np.where((cov > 0.5)[..., None], np.array(ink, np.float32), np.array(ground, np.float32)).astype(np.float32)
    pl = plan({"kind": "key", "from": 0.0, "to": 1.0, "color": list(ground), "tolerance": 0.3, "soft": 0.0,
               "back": "#ffffff", "spread": 200.0, "outline": True, "objects": "Fig*", "reach": 0.1,
               "drift": {"distance": 0.0, "steps": [0.5], "step": 1.0}})
    key = FX.figure_key(pl["fx"][0])
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)},
                      figures={(key, g): cov for g in range(F0, F0 + 30)}, fps=FPS, frame0=F0)

    def row(g):
        """The pixels right of the disc's middle along its row, from its edge out."""
        got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], g))), np.uint8).reshape(h, w, 3)
        return got[h // 2, w // 2 + 10:]

    early, late = row(F0 + 3), row(F0 + 20)
    assert (early[4] == 255).all() and tuple(early[10]) == (230, 0, 43)
    assert (late[10] == 255).all() and tuple(late[16]) == (230, 0, 43)
    assert tuple(late[-12]) == (230, 0, 43)
    mid = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 20))), np.uint8).reshape(h, w, 3)
    assert tuple(mid[h // 2, w // 2]) == (23, 18, 31)


def test_an_outline_of_its_own_patterns_opens_round_one_figure_while_a_ground_mask_keeps_another(gpu, tmp_path):
    """The front runs out from the disc (`outline` patterns of its own) and a ground mask keeps a square of the ground
    near it (`objects`): inside the reach the ground keys but for the square, left as it was."""
    ground, ink = (0.9, 0.0, 0.17), (0.09, 0.07, 0.12)
    w, h = SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cov = np.clip(10.5 - np.hypot(xx - w / 2, yy - h / 2), 0.0, 1.0)
    square = ((xx >= w / 2 - 3) & (xx < w / 2 + 3) & (yy >= h / 2 - 17) & (yy < h / 2 - 12)).astype(np.float32)
    pic = np.where((cov > 0.5)[..., None], np.array(ink, np.float32), np.array(ground, np.float32)).astype(np.float32)
    pl = plan({"kind": "key", "from": 0.0, "to": 1.0, "color": list(ground), "tolerance": 0.3, "soft": 0.0,
               "back": "#ffffff", "spread": 200.0, "outline": ["Disc*"], "mask": "ground", "objects": "Square*",
               "reach": 0.2})
    fx = pl["fx"][0]
    figures = {}
    for g in range(F0, F0 + 30):
        figures[(FX.figure_key({"objects": ["Disc*"]}), g)] = cov
        figures[(FX.figure_key(fx), g)] = square
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in range(F0, F0 + 30)}, figures=figures,
                      fps=FPS, frame0=F0)
    got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 3))), np.uint8).reshape(h, w, 3)
    assert (got[h // 2, w // 2 + 14] == 255).all()                 # the ground 4 px off the disc: keyed
    assert tuple(got[h // 2 - 14, w // 2]) == (230, 0, 43)         # the square's ground, as close: kept
    assert tuple(got[h // 2, w // 2 + 25]) == (230, 0, 43)         # past the reach (12.8 px): not keyed
    assert any(it == {"kind": "figure", "key": FX.figure_key({"objects": ["Disc*"]}), "objects": ["Disc*"],
                      "shot": "a"} for it in TR.demands(pl)[F0 + 3])


def test_a_drift_trail_keeps_the_brightest_of_each_plane_where_it_was_on_the_frames_before(gpu, tmp_path):
    """The planes travel 2 px a frame (60 px a second keyed up from 0, at 30 fps); a trail of one copy a frame back at
    full weight shows each plane as the brighter of where it is (6 px on F0 + 3) and where it was (4 px)."""
    pl = plan({"kind": "key", "from": 0.0, "to": 1.0, "color": "#123456", "tolerance": 0.0, "soft": 0.0,
               "back": "#ffffff", "drift": {"distance": [[0.0, 0.0], [1.0, 60.0 / SIZE[1]]], "angles": [0, 90, 180],
                                            "trail": {"count": 1, "every": 1, "fade": 1.0}}})
    ffx = frame_fx(pl, tmp_path, {})
    img = noise(11)
    got = np.frombuffer(gpu.draw(img, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0 + 3))), np.uint8).reshape(SIZE[1], SIZE[0], 3)

    def planes(px):
        return np.dstack([shifted(img, px, 0)[..., 0], shifted(img, 0, -px)[..., 1], shifted(img, -px, 0)[..., 2]])

    want = np.maximum(planes(6), planes(4))
    assert int(np.abs(got.astype(int) - P.to_u8(want).astype(int)).max()) <= 1
