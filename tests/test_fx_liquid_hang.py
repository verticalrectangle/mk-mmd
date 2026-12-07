"""A liquid's `hang`: its light show stands still through a hit-stop and carries on from where it hung."""
import numpy as np
import pytest

from mkmmd import framefx as FF
from mkmmd.core import fields as CF
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0 = 30, 1
MOON = PAL.get("rose-pine-moon")
W, H = 64, 96


def run(**kw):
    data = {"project": {"duration": 3.0}, "output": [{"name": "t", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 3.0}],
            "fx": [{"kind": "liquid", "from": 0.0, "to": 3.0, "speed": 3.0, **kw}]}
    pl = TR.plan(data, FPS, F0, MOON)
    ffx = FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of=lambda g: None, point_of=None)
    img = np.full((H, W, 3), 0.5, np.float32)
    return lambda g: ffx.frame(g, img)


def test_the_show_hangs_through_its_window_and_goes_on_from_where_it_hung():
    hung, free = run(hang=[[1.0, 1.5]]), run()
    a, b = F0 + 30, F0 + 45                                   # 1.0 s and 1.5 s
    assert np.array_equal(hung(a), hung(a + 7)) and np.array_equal(hung(a), hung(b))
    assert np.array_equal(hung(a), free(a))                   # it hangs where it was
    assert np.array_equal(hung(b + 6), free(a + 6))           # and goes on from there, 0.5 s behind
    assert not np.array_equal(hung(b + 6), hung(b))
    assert CF.clock({"hang": [[1.0, 1.5], [2.0, 2.25]]}, 2.5) == pytest.approx(1.75)


@pytest.mark.parametrize("hang", [[[1.5, 1.0]], [[1.0, 2.0], [1.5, 2.5]], [1.0, 2.0], "1"])
def test_bad_hangs_say_what_is_wrong(hang):
    with pytest.raises(FX.FxError, match="hang"):
        FX.normalize({"kind": "liquid", "from": 0.0, "to": 3.0, "hang": hang}, MOON)
