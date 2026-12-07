"""A record sleeve's hard copy (mkmmd.core.sleeve, mkmmd.gpufx.sleeve, mkr-post fx/sleeve.rs): the entry's checks, the
layers it asks mk render for, its pieces laid on their steps, and on the GPU a figure copied in exactly two inks with its
reflection hanging under the water line. The GPU test skips without the mkr-post binary or a GPU (tests/gpu_fixtures.py)."""
import gpu_fixtures as GF
import numpy as np
import pytest

from mkmmd import postgpu as PG
from mkmmd.core import framefx as FX
from mkmmd.core import palette as PAL
from mkmmd.core import sleeve as SV
from mkmmd.core import transition as TR

FPS, F0 = 60, 1
DAWN = PAL.get("rose-pine-dawn")


def plan(spec, size=(108, 192), duration=2.0):
    data = {"project": {"duration": duration}, "output": [{"name": "t", "size": list(size)}],
            "shot": [{"name": "a", "from": 0.0, "to": duration}], "fx": [spec]}
    return TR.plan(data, FPS, F0, DAWN)


def sleeve(**kw):
    return {"kind": "sleeve", "from": 0.0, "to": 2.0, "objects": "Her*", **kw}


@pytest.mark.parametrize("bad,says", [
    ({"spot": {"color": "love"}}, "one of them"),
    ({"spot": {"objects": "Skirt*", "match": "rose"}}, "one of them"),
    ({"blocks": [{"at": [0.5, 0.5]}]}, "needs `rect`"),
    ({"blocks": [{"rect": [0.1, 0.1, 0.5, 0.5], "keys": [{"rect": [0.2, 0.1, 0.6, 0.5]}]}]}, "has no `t`"),
    ({"rules": [{"from": [0.1, 0.1]}]}, "needs `from` and `to`"),
    ({"reflection": {"line": 1.4}}, "frame fraction"),
    ({"ground": "floor"}, "none of page, picture"),
])
def test_a_wrong_entry_says_what_is_wrong(bad, says):
    with pytest.raises(TR.TransitionError, match=says):
        plan(sleeve(**bad))


def test_it_asks_for_her_layer_the_spot_part_and_its_points():
    pl = plan(sleeve(spot={"objects": "Ribbon*"}, reflection={"line": {"point": "obj('Her').loc"}},
                     blocks=[{"rect": [0.0, 0.0, 0.1, 0.1], "pin": {"point": "bone('head').head"}}]))
    fx = pl["fx"][0]
    items = TR.demands(pl)[fx["f0"] + 3]
    keys = {it["key"] for it in items if it["kind"] == "figure"}
    assert keys == {FX.figure_key(fx), FX.figure_key(SV.spot_figure(fx))}
    assert {(it["key"], it["expr"]) for it in items if it["kind"] == "point"} == {
        ("x0r", "obj('Her').loc"), ("x0b0", "bone('head').head")}


def test_the_pieces_slide_on_their_steps_and_land_on_their_keys():
    fx = plan(sleeve(blocks=[{"rect": [0.0, 0.0, 0.2, 0.2],
                              "keys": [{"t": 1.0, "rect": [0.0, 0.0, 0.2, 0.2]},
                                       {"t": 1.25, "rect": [0.5, 0.0, 0.7, 0.4], "ease": "linear"}]}]))["fx"][0]
    b = fx["blocks"][0]
    at = [SV.values_at(b, SV.stepped(f / FPS, fx["step"]))["at"][0] for f in range(57, 80)]
    assert at[0] == pytest.approx(0.1) and at[-1] == pytest.approx(0.6)      # held before, landed ON 1.25
    moves = [i for i in range(1, len(at)) if at[i] != at[i - 1]]
    assert len(moves) == 3 and all(m % 5 == 3 for m in moves)              # a new place every fifth frame: 12 a second
    assert SV.values_at(b, 1.25)["size"] == pytest.approx([0.2, 0.4])


def disc(size, cx, cy, r):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(r * w + 0.5 - np.hypot(xx - cx * w, yy - cy * h), 0.0, 1.0)


def test_her_copy_is_two_inks_and_hangs_upside_down_under_the_line(tmp_path):
    size = (216, 384)
    w, h = size
    cov = disc(size, 0.5, 0.3, 0.3)
    img = np.empty((h, w, 3), np.float32)
    img[:] = 0.9                                         # a light ground
    img[: int(0.3 * h)] *= np.array([0.95, 0.9, 1.0], np.float32)
    img[int(0.2 * h): int(0.26 * h), :] = 0.15           # a dark band across her: ink
    spec = sleeve(grain=0.0, outline=0.0, light=False,
                  reflection={"line": 0.6, "gap": 0.0, "shift": 0.0, "strips": []})
    pl = plan(spec, size)
    fx0 = pl["fx"][0]
    ffx = GF.frame_fx(pl["fx"], size, tmp_path, figures={(FX.figure_key(fx0), F0): cov}, fps=FPS, frame0=F0)
    ops = PG.ops(ffx, ffx.fxs[0], F0)
    gpu = GF.GPU(size, tmp_path)
    try:
        got = np.frombuffer(gpu.draw(img, ops), np.uint8).reshape(h, w, 3).astype(np.int16)
    finally:
        gpu.close()
    paper, ink = (np.round(np.array(c) * 255) for c in (fx0["paper"], fx0["ink"]))
    inside = disc(size, 0.5, 0.3, 0.28) >= 1.0
    same = np.zeros((h, w), bool)                        # rows whose neighbours above and below are the same tone
    same[1:-1] = (img[2:, :, 0] == img[1:-1, :, 0]) & (img[:-2, :, 0] == img[1:-1, :, 0])
    flat = inside & same
    near = lambda c: np.abs(got - c).max(axis=-1) <= 1
    assert (near(paper) | near(ink))[flat].all(), "a grey inside her copy"
    assert near(ink)[int(0.23 * h), w // 2] and near(paper)[int(0.12 * h), w // 2]
    assert near(paper)[int(0.45 * h), 10], "the page round her"
    # under the line her band hangs mirrored, paler: in the reflection's colour, as far below the line as it is above
    refl = np.round(np.array(fx0["reflection"]["color"]) * 255)
    y = round(2 * (0.6 * h - 0.5) - 0.23 * h)
    assert near(refl)[y, w // 2]
    assert PG.ops(ffx, {**ffx.fxs[0], "strength": [[0.0, 0.0]]}, F0) == []


def test_the_side_away_from_the_light_sinks_into_one_mass(tmp_path):
    size = (216, 384)
    w, h = size
    cov = disc(size, 0.5, 0.4, 0.3)
    img = np.full((h, w, 3), 0.75, np.float32)           # one flat tone, between `level` and the mass's threshold
    pl = plan(sleeve(grain=0.0, outline=0.0), size)       # the light at the frame's left (the default)
    fx0 = pl["fx"][0]
    ffx = GF.frame_fx(pl["fx"], size, tmp_path, figures={(FX.figure_key(fx0), F0): cov}, fps=FPS, frame0=F0)
    gpu = GF.GPU(size, tmp_path)
    try:
        got = np.frombuffer(gpu.draw(img, PG.ops(ffx, ffx.fxs[0], F0)), np.uint8).reshape(h, w, 3).astype(np.int16)
    finally:
        gpu.close()
    paper, ink = (np.round(np.array(c) * 255) for c in (fx0["paper"], fx0["ink"]))
    y, left, right = int(0.4 * h), int(0.2 * w) + 6, int(0.8 * w) - 6
    assert np.abs(got[y, left] - paper).max() <= 1, "the side facing the light stays paper"
    assert np.abs(got[y, right] - ink).max() <= 1, "the side away from it is ink"
