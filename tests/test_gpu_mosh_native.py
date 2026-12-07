"""What a viewer sees of the mosh fields mkr-post alone draws (core.framefx.native_only: there is no CPU path to compare
with): `clear = "edges"`, a held picture file with its alpha (and of another size, fitted to cover), `clear = "figure"`
and a flow `add`ed to the cut's own motion, each on synthetic pictures moved by a uniform drift of a known number of
pixels a frame, the frames sent in order to one plain mkr-post as mk post sends them (tests/gpu_fixtures.py). Skipped
without the binary or a GPU."""
import numpy as np
import pytest
from PIL import Image

import gpu_fixtures as GF
from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
SIZE = (192, 108)                      # px = 0.1 a px at 1080: a drift of 40 is 4 px, a block of 40 is 4 px
K = 4                                  # px the drift carries a frame
DRIFT = {"kind": "drift", "angle": 0, "amount": 40, "steps": 1, "jitter": 0.0, "stuck": 0.0}


def plan(spec):
    data = {"project": {"duration": 2.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 2.0}], "fx": [spec]}
    return TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))


def picture(seed):
    """Colour noise, every pixel its own: a shift by a pixel shows."""
    return np.random.default_rng(seed).random((SIZE[1], SIZE[0], 3)).astype(np.float32)


def u8(pic):
    return np.round(np.clip(pic, 0.0, 1.0) * 255.0).astype(np.int16)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def run(gpu, ffx, frames, live):
    """The frames drawn in order over the pictures `live(f)` as they reach the mosh: {frame: (h, w, 3) levels}."""
    fx, out = ffx.fxs[0], {}
    for f in frames:
        ops = PG.ops(ffx, fx, f)
        assert ops is not None, f"frame {f}: left to the CPU"
        got = gpu.draw(live(f), PG.hand(ffx, ops))
        out[f] = np.frombuffer(got, np.uint8).reshape(SIZE[1], SIZE[0], 3).astype(np.int16)
    return out


def close(a, b):
    return int(np.abs(a - b).max()) <= 1


def test_edges_drag_the_held_picture_off_and_the_live_frame_shows_in_its_wake(gpu, tmp_path):
    """A drift of K px a frame to the right: after n carries a band n * K wide at the left (trailing) edge is the live
    frame, nothing smeared in from the edge, and the rest is the held picture (the span's first) moved n * K."""
    ffx = GF.frame_fx(plan({"kind": "mosh", "from": 0.1, "to": 1.0, "block": 40, "flow": DRIFT, "clear": "edges"})["fx"],
                      SIZE, tmp_path, fps=FPS, frame0=F0, hits={})
    f0 = ffx.fxs[0]["f0"]
    got = run(gpu, ffx, range(f0, f0 + 6), lambda f: picture(f))
    first = u8(picture(f0))
    for m in (0, 5):                            # the first frame is carried once too
        n = (m + 1) * K
        out, live = got[f0 + m], u8(picture(f0 + m))
        assert close(out[:, :n], live[:, :n]), f"frame {f0 + m}: the wake is not the live frame"
        assert close(out[:, n:], first[:, :-n]), f"frame {f0 + m}: the held picture is not moved {n} px"


def test_a_held_picture_file_is_laid_by_its_alpha_and_carried(gpu, tmp_path):
    """A plate (RGBA PNG of the output's size): its opaque square covers the live frame, its half-alpha square mixes
    half and half, nothing shows where it is transparent; all of it moved K px a frame."""
    w, h = SIZE
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[30:60, 40:70] = (230, 51, 77, 255)
    rgba[30:60, 100:130] = (51, 128, 230, 128)
    path = tmp_path / "plate.png"
    Image.fromarray(rgba, "RGBA").save(path)
    ffx = GF.frame_fx(plan({"kind": "mosh", "from": 0.1, "to": 1.0, "block": 40, "flow": DRIFT, "hold": str(path)})["fx"],
                      SIZE, tmp_path, fps=FPS, frame0=F0, hits={}, sprite_of=lambda refs: list(refs))
    f0 = ffx.fxs[0]["f0"]
    got = run(gpu, ffx, range(f0, f0 + 4), lambda f: picture(f))
    f, n = f0 + 3, 4 * K
    out, live = got[f], picture(f)
    assert close(out[30:60, 40 + n:70 + n], np.broadcast_to(np.int16([230, 51, 77]), (30, 30, 3)))
    a = 128 / 255.0                                                    # the PNG's alpha, 128 of 255
    want = u8(live[30:60, 100 + n:130 + n] * (1.0 - a) + np.float32([51, 128, 230]) / 255.0 * a)
    assert close(out[30:60, 100 + n:130 + n], want), "the half-alpha square is not mixed by its alpha"
    assert close(out[70:, :], u8(live[70:, :])), "the plate's transparent part covers the live frame"
    assert close(out[30:60, 40:40 + n], u8(live[30:60, 40:40 + n])), "the plate did not move"


def test_a_held_picture_file_of_another_size_is_fitted_to_cover_the_output(gpu, tmp_path):
    """A plate of another size is fitted to cover the output about its middle, the overflow cut: twice the output's
    size it is its 2 x 2 area average; four times its width and twice its height the same, its middle half kept; a
    quarter of its height and half its width, two flat halves, it is scaled up 4 x with the halves meeting in the
    frame's middle. Seen on the mosh's first frame, carried K px."""
    w, h = SIZE
    noise = np.random.default_rng(3).integers(0, 256, (2 * h, 4 * w, 3), np.uint8)
    a, b = np.int16([230, 51, 77]), np.int16([51, 128, 230])
    halves = np.zeros((h // 4, w // 2, 3), np.uint8)
    halves[:, :w // 4], halves[:, w // 4:] = a, b

    def area(pic):                                                     # 2 x 2 average
        return pic.astype(np.float64).reshape(pic.shape[0] // 2, 2, pic.shape[1] // 2, 2, 3).mean((1, 3))
    cases = {"twice": (noise[:, :2 * w], area(noise[:, :2 * w])),
             "wide": (noise, area(noise)[:, w // 2:w // 2 + w]),
             "small": (halves, None)}
    for name, (pic, want) in cases.items():
        path = tmp_path / f"{name}.png"
        Image.fromarray(pic, "RGB").save(path)
        spec = {"kind": "mosh", "from": 0.1, "to": 1.0, "block": 40, "flow": DRIFT, "hold": str(path)}
        ffx = GF.frame_fx(plan(spec)["fx"], SIZE, tmp_path / name, fps=FPS, frame0=F0, hits={},
                          sprite_of=lambda refs: list(refs))
        f0 = ffx.fxs[0]["f0"]
        out = run(gpu, ffx, [f0], lambda f: picture(f))[f0][:, K:]
        if want is not None:
            assert close(out, np.round(want[:, :-K]).astype(np.int16)), f"{name}: not fitted to cover"
        else:
            assert close(out[:, :w // 2 - 8 - K], np.broadcast_to(a, (h, w // 2 - 8 - K, 3))), "small: left half"
            assert close(out[:, w // 2 + 8:], np.broadcast_to(b, (h, w // 2 - 8 - K, 3))), "small: right half"


def test_her_figure_sweeps_the_held_picture_away_and_the_flow_carries_the_hole_on(gpu, tmp_path):
    """A figure (a disc) on one frame of the span empties the held picture under it; the drift carries that hole on
    after she is gone: three frames later the live frame shows through it K px a frame further on, and where she
    stood the held picture is back."""
    spec = {"kind": "mosh", "from": 0.1, "to": 1.0, "block": 40, "flow": DRIFT, "clear": "figure", "objects": "Fig*"}
    pl = plan(spec)
    key = FX.figure_key(pl["fx"][0])
    f0 = pl["fx"][0]["f0"]
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]].astype(np.float32)
    disc = np.clip(12.5 - np.hypot(xx - 80, yy - 54), 0.0, 1.0)
    figures = {(key, g): (disc if g == f0 + 2 else np.zeros_like(disc)) for g in range(f0, f0 + 8)}
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, figures=figures, fps=FPS, frame0=F0, hits={})
    got = run(gpu, ffx, range(f0, f0 + 6), lambda f: picture(f))
    out, live, first = got[f0 + 5], u8(picture(f0 + 5)), u8(picture(f0))
    hole = (slice(50, 59), slice(76 + 3 * K, 85 + 3 * K))              # the disc's middle, carried three frames on
    assert close(out[hole], live[hole]), "the swept part does not show the live frame"
    was = (slice(50, 59), slice(68, 76))      # where she stood, left of where the hole has gone: held again, moved 6 K
    assert close(out[was], first[50:59, 68 - 6 * K:76 - 6 * K]), "the held picture did not close over her place"


def test_a_flow_added_to_a_still_shot_drags_the_held_picture_anyway(gpu, tmp_path):
    """On a still shot (the cut's own motion nil) a flow `add`ed after each step of it still moves the held picture
    (the frame before the span) K px a frame, the live frame showing in its wake (`edges`)."""
    still = picture(7)
    frames = {g: still for g in range(F0, F0 + 40)}
    spec = {"kind": "mosh", "from": 0.1, "to": 1.0, "block": 40, "flow": {**DRIFT, "add": True}, "clear": "edges"}
    ffx = GF.frame_fx(plan(spec)["fx"], SIZE, tmp_path, frames=frames, fps=FPS, frame0=F0, hits={})
    f0 = ffx.fxs[0]["f0"]
    got = run(gpu, ffx, range(f0, f0 + 6), lambda f: picture(100 + f))
    m = 5                                       # a step (and the flow after it) on every frame after the first
    out, live, held = got[f0 + m], u8(picture(100 + f0 + m)), u8(still)
    n = m * K
    assert close(out[:, :n], live[:, :n]), "the wake is not the live frame"
    # the cut's own motion between two equal frames is optical flow's nearly nil, not nil: the drag is the shift that
    # brings the held picture back best
    err = {s: float(np.abs(out[:, 40:150] - held[:, 40 - s:150 - s]).mean()) for s in range(0, 2 * n)}
    assert min(err, key=err.get) == n, f"the held picture is moved {min(err, key=err.get)} px, not {n}"
