"""A mosh's `hold` (another picture held: the cut's frame at a second, a picture file laid by its alpha), its `clear`
(the motion drags the held picture off the frame, her figure sweeps it away) and a flow that `add`s to the cut's own
motion: their keys, the frames they read, the CPU's refusal of what mkr-post alone draws (tests/test_gpu_warpfx.py
draws them); and a stack whose copies hang through a stop and never reach back past a cut."""
import numpy as np
import pytest

from mkmmd import framefx as FF
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import stack as SK
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
MOON = PAL.get("rose-pine-moon")
W, H = 96, 64
PX = min(W, H) / 1080.0
BLOCK = 8 / PX                          # 8 px blocks in the test frames


def plan(*fx, duration=2.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": list(fx)}
    return TR.plan(data, FPS, F0, MOON)


def runner(pl, frames):
    return FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of=frames.get, point_of=None,
                      sprite_of=lambda refs: [str(r) for r in refs])


@pytest.mark.parametrize("spec, frag", [
    ({"hold": -1.0}, "hold"),
    ({"hold": "  "}, "hold"),
    ({"clear": "blocks"}, "clear"),
    ({"hold": "plate.jpg"}, "is a PNG"),
    ({"clear": ["edges", "x"]}, "clear"),
    ({"clear": "figure"}, "needs the figure's `objects`"),
    ({"flow": {"kind": "drift", "add": 1}}, "flow add"),
])
def test_bad_holds_and_clears_say_what_is_wrong(spec, frag):
    with pytest.raises(FX.FxError, match=frag):
        FX.normalize({"kind": "mosh", "from": 0.0, "to": 1.0, **spec}, MOON)


def test_a_clear_figure_takes_her_objects_and_reads_her_on_every_frame():
    fx = FX.normalize({"kind": "mosh", "from": 0.0, "to": 1.0, "clear": ["figure", "edges"], "objects": "Rin*",
                       "flow": {"kind": "drift"}}, MOON)
    assert fx["clear"] == ["edges", "figure"] and fx["objects"] == ["Rin*"] and fx["mask"] is None
    pl = plan({"kind": "mosh", "from": 0.0, "to": 1.0, "clear": "figure", "objects": "Rin*", "flow": {"kind": "drift"}})
    e = pl["fx"][0]
    assert FX.uses_figure(e) and FX.sources(e, F0 + 4, F0) == [F0, F0 + 1, F0 + 2, F0 + 3, F0 + 4]


@pytest.mark.parametrize("extra", [{"hold": "plate.png"}, {"clear": "edges"}, {"flow": {"kind": "drift", "add": True}},
                                   {"hold": 0.1, "flow": {"kind": "drift"}}])
def test_the_cpu_refuses_what_mkr_post_alone_draws(extra):
    pl = plan({"kind": "mosh", "from": 0.0, "to": 1.0, "block": BLOCK, **extra})
    img = np.zeros((H, W, 3), np.float32)
    with pytest.raises(FX.FxError, match="mkr-post alone"):
        runner(pl, {F0 + k: img for k in range(-1, 5)}).frame(F0 + 1, img)


def test_a_held_second_is_the_cut_s_frame_there_and_is_read_as_a_source():
    grey, white = np.full((H, W, 3), 0.5, np.float32), np.ones((H, W, 3), np.float32)
    pl = plan({"kind": "mosh", "from": 1.0, "to": 1.5, "block": BLOCK, "hold": 0.2})
    fx = pl["fx"][0]
    assert fx["hold_frame"] == F0 + 6 and FX.sources(fx, fx["f0"] + 2, F0)[0] == F0 + 6
    assert FX.held(fx, F0 + 6) and not FX.held(fx, fx["f0"] - 1)
    frames = {F0 + 6: grey, **{g: white for g in range(fx["f0"] - 1, fx["f0"] + 3)}}
    assert np.allclose(runner(pl, frames).frame(fx["f0"], white), grey)


def test_a_stack_s_copies_hang_through_a_stop_and_never_reach_back_past_since():
    pl = plan({"kind": "stack", "from": 0.0, "to": 2.0, "objects": "Rin*", "count": 2, "delay": 5,
               "hang": [[1.0, 1.5]], "since": 0.5})
    fx = pl["fx"][0]
    a = F0 + 30                                                 # the stop's first frame (1.0 s)
    assert [SK.copy_frame(fx, g, 5) for g in (a - 1, a, a + 7, a + 14)] == [a - 6, a - 5, a - 5, a - 5]
    assert SK.copy_frame(fx, a + 15, 5) == a + 10               # after it, as ever
    s = F0 + 15                                                 # since 0.5 s: no copy before it
    assert SK.copy_frame(fx, s + 2, 5) == s and SK.copy_frame(fx, s + 2, 10) == s and SK.copy_frame(fx, s + 10, 5) == s + 5
    assert SK.copy_frame(fx, a + 3, 0) == a + 3                 # the figure itself is the frame's own
    assert SK.sources(fx, a + 7, F0) == [a - 5, a - 10]
