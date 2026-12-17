"""What a viewer sees of the turn, the ruled page and the melt (mkr-post alone draws them), through one plain mkr-post
(tests/gpu_fixtures.py). The turn: a pencil grid on white paper turning into a flat red other look from the frame's
middle: nothing turned at its start, the woken lines near the middle in red with the paper between them still white
while far lines stay pencil, a hard graphite front, all red once closed, and a frame drawn alone the same as in a run;
lines that grow thick alongside themselves and close a shape in its middle.
The ruled page: white paper becomes the page, blue rules and a red margin under a pencil line that stays dark. The melt:
columns slid down by whole pixels on twos, the picture behind above them: inside the film the last frame before the cut,
kept as finished, over the live frames; at the wrap the live frames over frame 0 as finished. Skipped without the binary or a GPU."""
import json

import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import cutfx as CF
from mkmmd import postgpu as PG
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR
from mkmmd.core import turn as TU
from mkmmd.core import wipe as WP

FPS, F0 = 24, 1
SIZE = (240, 240)
RED = (0.85, 0.12, 0.1)


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU(SIZE, tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def pencil():
    """White paper with a grey pencil grid every 24 px, 3 px wide."""
    pic = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    for c in range(10, 240, 24):
        pic[:, c:c + 3] = 0.25
        pic[c:c + 3, :] = 0.25
    return pic


def red():
    pic = np.zeros((SIZE[1], SIZE[0], 3), np.float32)
    pic[...] = RED
    return pic


def turning(tmp_path, pic, **keys):
    fx = {"kind": "turn", "from": 0.0, "to": 2.0, "wake": [{"at": [0.5, 0.5], "t": 0.0, "speed": 0.5}],
          "swell": 0.1, "edge": {"rag": 0.0, "grain": 0.0, "width": 12}}
    fx.update(keys)
    data = {"project": {"duration": 2.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 2.0}], "fx": [fx]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    frames = range(F0, F0 + 48)
    for g in frames:
        GF.save(tmp_path / TR.bare_rel(TU.layer_key(pl["fx"][0]), g), red())
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={g: pic for g in frames}, fps=FPS, frame0=F0, hits={})
    return ffx, ffx.fxs[0], pl


def u8(pic):
    return np.round(pic * 255).astype(int)


def drawn(gpu, ffx, e, pic, g):
    got = np.frombuffer(gpu.draw(pic, PG.hand(ffx, PG.ops(ffx, e, g))), np.uint8)
    return got.reshape(SIZE[1], SIZE[0], 3).astype(int)


def is_red(px):
    return px[0] > 170 and px[1] < 70


def test_turn_wakes_lines_then_swells_and_closes(gpu, tmp_path):
    pic = pencil()
    ffx, e, pl = turning(tmp_path, pic)
    assert pl["fx"] and any(it.get("own") for it in TR.demands(pl)[F0 + 5])        # the other look: own, whole
    first = drawn(gpu, ffx, e, pic, F0)
    assert np.abs(first[:100, :100] - u8(pic)[:100, :100]).max() <= 1               # nothing turned far out yet
    mid = drawn(gpu, ffx, e, pic, F0 + 12)                  # clock 0.5 s: lines within 0.25 frame heights woke
    assert is_red(mid[121, 131])                            # a line pixel near the middle: the other look's colour
    assert (mid[5, 5] == u8(pic)[5, 5]).all()               # far paper untouched
    assert (mid[5, 10] == u8(pic)[5, 10]).all()             # far line still pencil
    late = drawn(gpu, ffx, e, pic, F0 + 30)
    assert is_red(late[120, 120]) and is_red(late[110, 140])    # the swell has closed the middle's shapes
    row = late[120]
    dark = [x for x in range(240) if row[x].max() < 90]     # the front: a graphite edge, not a soft mix
    soft = [x for x in range(240) if not (row[x].max() < 90 or is_red(row[x]) or row[x].min() > 200)]
    assert dark and len(soft) <= 8
    again = drawn(gpu, ffx, e, pic, F0 + 12)
    assert (again == mid).all()                              # nothing carried: drawn alone = drawn in a run


def test_turn_lines_thicken_and_close_from_their_edges(gpu, tmp_path):
    """Two upright lines woken at once grow thick alongside themselves, the same down their whole length (no round
    stain from the wake's point), stay thin for long and close the shape between them in its middle by the close."""
    pic = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    pic[:, 59:62] = 0.25
    pic[:, 179:182] = 0.25
    ffx, e, _ = turning(tmp_path, pic, wake=[{"at": [0.5, 0.5], "t": 0.0, "speed": 20.0}], swell=0.0, close=2.0,
                        fill=0.5, ease=2.0)
    early = drawn(gpu, ffx, e, pic, F0 + 6)                 # a quarter of the way: a hair, in colour
    assert is_red(early[120, 60]) and early[120, 75].min() > 200 and early[120, 120].min() > 200
    mid = drawn(gpu, ffx, e, pic, F0 + 24)                  # half way: a quarter of the fill, 30 px each side
    red_cols = [x for x in range(240) if is_red(mid[120, x])]
    assert red_cols and 20 <= sum(1 for x in red_cols if x < 120) <= 70
    assert mid[120, 120].min() > 200                        # the middle of the shape still the page
    for y in (10, 60, 200, 230):                            # the fronts run alongside the lines, top to bottom
        assert [x for x in range(240) if is_red(mid[y, x])] == red_cols
    late = drawn(gpu, ffx, e, pic, F0 + 46)                 # at the close's door: the shape closed in its middle
    assert is_red(late[120, 120]) and is_red(late[10, 120])


def test_turn_slivers_close_every_gap_by_its_own_size(gpu, tmp_path):
    """With `slivers`, a narrow gap and a wide one between upright lines close by the same share of their own half
    width (a fill far wider than both would shut them at once without it): half way both still show the page in their
    middles; at the close's door only a thin sliver of page is left down the middle of each."""
    pic = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    for x in (19, 59, 199):
        pic[:, x:x + 3] = 0.25
    ffx, e, _ = turning(tmp_path, pic, wake=[{"at": [0.5, 0.5], "t": 0.0, "speed": 20.0}], swell=0.0, close=2.0,
                        fill=2.0, ease=2.0, slivers=True, edge={"rag": 0.0, "grain": 0.0, "width": 2})
    mid = drawn(gpu, ffx, e, pic, F0 + 34)                  # the fill's share 0.5
    assert is_red(mid[120, 25]) and is_red(mid[120, 70])
    assert mid[120, 40].min() > 200 and mid[120, 130].min() > 200
    late = drawn(gpu, ffx, e, pic, F0 + 46)                 # its share 0.92: slivers
    for lo, hi, mid_x, most in ((22, 59, 40, 14), (62, 199, 130, 24)):
        page = [x for x in range(lo, hi) if late[120, x].min() > 200]
        assert mid_x in range(min(page), max(page) + 1) and len(page) <= most, (lo, page)
        assert all(not is_red(late[y, mid_x]) for y in (10, 120, 230))


def test_turn_strokes_colour_a_wide_area_in_and_leave_narrow_ones_to_their_lines(gpu, tmp_path):
    """With `strokes`, a wide area without lines (the right half) is coloured in by strokes as its time passes: early a
    few strokes with the page between them, when its time is up nearly all of it with thin slivers of page left, in
    parallel stripes (a column's page pixels come in short runs); the narrow gaps between close lines (the left half)
    take no strokes, and a source whose `colour` is 0 lays none."""
    pic = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    pic[:, 118:121] = 0.25
    for r in range(8, 240, 16):
        pic[r:r + 2, :118] = 0.25
    keys = dict(swell=0.0, fill=0.0, edge={"rag": 0.0, "grain": 0.0, "width": 0},
                strokes={"pitch": 54.0, "length": 540.0, "far": 90.0, "time": 1.0, "grain": 0.0})
    ffx, e, _ = turning(tmp_path, pic, wake=[{"at": [0.5, 0.5], "t": 0.0, "speed": 20.0}], **keys)
    wide = (slice(20, 220), slice(140, 220))

    def share(img, part):
        return float(np.mean([is_red(px) for px in img[part].reshape(-1, 3)]))

    early = drawn(gpu, ffx, e, pic, F0 + 6)                 # 0.25 s of its second: a few strokes
    late = drawn(gpu, ffx, e, pic, F0 + 30)                 # its time up: all laid, slivers between
    assert 0.02 < share(early, wide) < 0.5
    assert share(late, wide) > 0.8
    page = late[wide].min(axis=2) > 200
    assert 0.003 < page.mean() < 0.15                       # thin slivers of page are left
    narrow = late[20:220, 10:110][pic[20:220, 10:110, 0] == 1.0]   # the page between the close lines (they turn)
    assert np.mean([is_red(px) for px in narrow]) < 0.02            # the narrow gaps: no strokes
    ffx, e, _ = turning(tmp_path, pic, wake=[{"at": [0.5, 0.5], "t": 0.0, "speed": 20.0, "colour": 0.0}], **keys)
    assert share(drawn(gpu, ffx, e, pic, F0 + 30), wide) < 0.02


def test_turn_shows_an_objects_face_whole_from_its_time(gpu, tmp_path):
    """`show`: from its time, what lies on the object's face (a card square to the camera, projected through its box's
    point layers) is the other look whole; before it, and away from it, the pencil."""
    focal, depth, hx, hz = 300.0, 2.0, 0.4, 0.3             # the card: 120 x 90 px in the middle of the frame
    pic = pencil()
    ffx, e, pl = turning(tmp_path, pic, wake=[{"at": [0.0, 0.0], "t": 0.0, "speed": 0.001}],
                         show=[{"on": "card", "from": 0.5, "grow": 8.0}])
    fx = pl["fx"][0]
    for g in range(F0, F0 + 48):
        for k in range(9):                                  # Blender's bound_box order; the ninth a metre up of the first
            c = k % 8
            sx, sy, sz = (1 if c >= 4 else -1), (1 if c in (2, 3, 6, 7) else -1), (1 if c in (1, 2, 5, 6) else -1)
            x, y, z = sx * hx, sz * hz - (1.0 if k == 8 else 0.0), depth - 0.001 * sy
            if k == 8:
                x, y, z = -hx, -hz - 1.0, depth + 0.001
            p = tmp_path / TR.point_rel(TU.show_keys(fx, 0)[k], g)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"p": [(x / z * focal + SIZE[0] / 2) / SIZE[0], (y / z * focal + SIZE[1] / 2)
                                           / SIZE[1]], "depth": z, "m": focal / (z * SIZE[1])}))
    before = drawn(gpu, ffx, e, pic, F0 + 6)
    assert np.abs(before[100:140, 100:140] - u8(pic)[100:140, 100:140]).max() <= 1
    on = drawn(gpu, ffx, e, pic, F0 + 12)
    assert all(is_red(px) for px in on[78:162, 63:177].reshape(-1, 3))     # the face and a px past it, all of it
    assert np.abs(on[:65, :] - u8(pic)[:65, :]).max() <= 1                  # away from it: the pencil
    assert np.abs(on[175:, :] - u8(pic)[175:, :]).max() <= 1


def test_turn_closed_and_pushes(gpu, tmp_path):
    pic = pencil()
    ffx, e, _ = turning(tmp_path, pic, close=1.5, pushes=[0.5, 1.0])
    assert TU.clock(e, 0.4) == 0.0 and TU.clock(e, 0.5) == pytest.approx(0.25) and TU.clock(e, 0.6) == 0.5
    assert TU.clock(e, 0.9) == 0.5 and TU.clock(e, 1.4) == 1.0
    done = drawn(gpu, ffx, e, pic, F0 + 36)
    assert np.abs(done - u8(red())).max() <= 1


def test_ruled_page_lies_under_the_pencil(gpu, tmp_path):
    pic = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    pic[:, 200:203] = 0.1
    fx = {"kind": "ruled", "from": 0.0, "to": 1.0, "spacing": 90, "top": 0.1, "left": 0.2, "width": 12}
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}], "fx": [fx]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={F0: pic}, fps=FPS, frame0=F0, hits={})
    got = drawn(gpu, ffx, ffx.fxs[0], pic, F0)
    page = got[60, 100]                                     # between rules: the page's off-white
    assert 225 < page.min() and page.max() < 255 and page[0] > page[2]
    rule = got[24, 100]                                     # the first rule (0.1 of 240): blue
    assert rule[2] > rule[0] + 15
    margin = got[150, 48]                                   # the margin (0.2 of 240): red
    assert margin[0] > margin[2] + 30
    assert got[24, 201].max() < 40                          # the pencil line stays a pencil line over a rule


def ramp():
    """A green ramp down the frame."""
    pic = np.zeros((SIZE[1], SIZE[0], 3), np.float32)
    pic[:, :, 1] = np.linspace(0.0, 1.0, SIZE[1])[:, None]
    return pic


def slid_over(got, op, top, behind):
    """Every column's top row slid down whole from `top` (u8), `behind` (a test on a pixel) above it."""
    px = op["width"]
    for c, o in enumerate(op["offsets"]):
        x = c * px + px // 2
        if 0 < o < SIZE[1] - 1:
            assert behind(got[o - 1, x]), (c, o, got[o - 1, x])
            assert np.abs(got[o + 1, x] - top[1, x]).max() <= 2, (c, o)


def test_melt_inside_begins_on_its_cut_holding_the_last_frame(gpu, tmp_path):
    """Inside the film the melt begins ON its cut: the last frame before it, kept as mkr-post finished it, slides down
    in columns over the new shot's live frames, on twos, a sliver left on its last frame; no plate is rendered for it."""
    data = {"project": {"duration": 2.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}, {"name": "b", "from": 1.0, "to": 2.0}],
            "transition": [{"at": 1.0, "kind": "melt", "dur": 0.5, "width": 36}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    tr = pl["transitions"][0]
    cut = F0 + 24
    assert (tr["first"], tr["last"], tr["held"], tr["over"]) == (cut, cut + 11, cut - 1, True)
    assert not TR.demands(pl)
    fx = CF.CutFx(pl, tmp_path, SIZE)
    window = range(tr["first"], tr["last"] + 1)
    ops = {g: fx.melt_op(g, {}, drawn=range(F0, F0 + 48)) for g in window}
    assert all(op["held"] == "melt.0" and op["held_frame"] == cut - 1 for op in ops.values())
    px, n = WP.columns(tr, SIZE)
    assert px == 8 and n == 30
    for g in window:                                        # on twos: an odd clip frame holds the even one before it
        if (g - F0) % 2 == 1 and g - 1 >= tr["first"]:
            assert ops[g]["offsets"] == ops[g - 1]["offsets"]
    assert all(b >= a for g in ops if g + 1 in ops for a, b in zip(ops[g]["offsets"], ops[g + 1]["offsets"]))
    assert 0 < min(ops[tr["last"]]["offsets"]) and max(ops[tr["first"]]["offsets"]) < SIZE[1] // 8
    assert min(ops[tr["last"]]["offsets"]) < SIZE[1]        # the slowest column not gone yet on the window's last
    hold = fx.hold_op(cut - 1)
    assert hold == {"op": "hold", "key": "melt.0", "frame": cut - 1} and fx.hold_op(cut) is None
    gpu.draw(ramp(), [hold])                                # the pass draws the frame before the cut: kept
    got = np.frombuffer(gpu.draw(red(), [ops[tr["last"]]]), np.uint8).reshape(SIZE[1], SIZE[0], 3).astype(int)
    slid_over(got, ops[tr["last"]], u8(ramp()), is_red)    # the held still slides over the live frame
    alone = fx.melt_op(tr["last"], {cut - 1: GF.save(tmp_path / "held.png", ramp())})
    assert "held" not in alone and alone["incoming"].endswith("held.png")     # a frame drawn alone: its file


def test_melt_wrap_slides_the_live_frames_off_frame_0_as_finished(gpu, tmp_path):
    """At the wrap the melt ends ON the clip's end: the live frames slide down over frame 0 as the pass finished it,
    every effect of it in it (here the ruled page), and it may overlap a split insert."""
    data = {"project": {"duration": 2.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}, {"name": "b", "from": 1.0, "to": 2.0},
                     {"name": "c", "plate": True}],
            "insert": [{"from": 1.2, "to": 2.0, "shot": "c", "shape": "split"}],
            "fx": [{"kind": "ruled", "from": 0.0, "to": 0.5, "spacing": 90, "top": 0.1, "left": 0.2, "width": 12}],
            "transition": [{"at": 2.0, "kind": "melt", "dur": 0.5}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    tr = pl["transitions"][0]
    assert (tr["held"], tr["over"], tr["last"]) == (F0, False, F0 + 47) and TR.wrap_of(pl) is None
    assert not any(it.get("kind") == "plate" and it["shot"] == "a" for it in TR.demands(pl).get(tr["first"], []))
    paper = np.ones((SIZE[1], SIZE[0], 3), np.float32)
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={F0: paper}, fps=FPS, frame0=F0, hits={})
    fx = CF.CutFx(pl, tmp_path, SIZE)
    first = np.frombuffer(gpu.draw(paper, PG.hand(ffx, PG.ops(ffx, ffx.fxs[0], F0)) + [fx.hold_op(F0)]), np.uint8)
    first = first.reshape(SIZE[1], SIZE[0], 3).astype(int)
    assert first[24, 100][2] > first[24, 100][0] + 15       # frame 0 as finished: the page's blue rule on it
    op = fx.melt_op(tr["last"] - 1, {}, drawn=range(F0, F0 + 48))
    assert op["held_frame"] == F0 and not op["over"]
    got = np.frombuffer(gpu.draw(ramp(), [op]), np.uint8).reshape(SIZE[1], SIZE[0], 3).astype(int)
    slid_over(got, op, u8(ramp()), lambda p: True)
    seen = 0
    for c, o in enumerate(op["offsets"]):                   # above each column: frame 0 as finished, its rule too
        x = c * op["width"] + op["width"] // 2
        assert np.abs(got[:o, x] - first[:o, x]).max(initial=0) <= 1
        seen += o > 30
    assert seen > 3


def test_tube_rows_glow_and_light(gpu, tmp_path):
    """A green screen 80 px tall showing 20 rows over a dark room, her disc beside it: a dark line low in each 4 px row
    on the glass, the glass's green spilling just outside it, and the disc's light half tinted blue by the curve's level
    (none where the curve is 0 with a whole `flicker`), its dark half never lifted."""
    from mkmmd.core import framefx as FX
    from mkmmd.core import tube as TB
    pic = np.full((SIZE[1], SIZE[0], 3), 0.1, np.float32)
    glass = np.zeros((SIZE[1], SIZE[0]), np.float32)
    glass[40:120, 60:180] = 1.0
    pic[40:120, 60:180] = (0.2, 0.9, 0.3)
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    her = (np.hypot(xx - 120, yy - 180) < 30).astype(np.float32)
    pic[(her > 0) & (yy < 180)] = 0.6                         # her light half; the rest of her dark as the room
    data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
            "fx": [{"kind": "tube", "from": 0.0, "to": 1.0, "screen": "glass", "rows": 20, "lines": 0.5, "glow": 1.0,
                    "spread": 0.06, "light": {"objects": "her*", "level": 1.0, "reach": 1.0, "color": "#8080ff",
                                              "flicker": 1.0,
                                              "curve": {"file": "b.json", "path": "screen.bright", "smooth": 0.0}}}]}
    (tmp_path / "b.json").write_text('{"screen": {"bright": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]}}')
    TB.inline(data, tmp_path)
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    e0 = pl["fx"][0]
    figs = {}
    for g in (F0, F0 + 6):
        figs[(FX.figure_key({"objects": ["glass"]}), g)] = glass
        figs[(FX.figure_key({"objects": ["her*"]}), g)] = her
    ffx = GF.frame_fx(pl["fx"], SIZE, tmp_path, frames={F0: pic, F0 + 6: pic}, figures=figs, fps=FPS, frame0=F0,
                      hits={})
    dark = drawn(gpu, ffx, ffx.fxs[0], pic, F0)
    lit = drawn(gpu, ffx, ffx.fxs[0], pic, F0 + 6)
    assert e0["light"]["curve"]["values"][5] == 1.0
    assert dark[43, 100][1] < dark[41, 100][1] - 40          # a row's line (rows 4 px: 40..43) on the glass
    assert dark[36, 100][1] > 40 and dark[36, 100][1] > dark[36, 100][0] + 15    # the green glow just over the glass
    assert dark[230, 5][1] <= 30                              # none far off
    assert np.abs(dark[170, 120] - 153).max() <= 2            # the curve at 0: her unlit
    assert lit[170, 120][2] > lit[170, 120][0] + 30           # at 1: tinted blue
    assert np.abs(lit[190, 120] - 26).max() <= 2              # her darks never lifted


def test_tube_light_from_its_own_place_with_the_glass_out_of_the_frame(gpu, tmp_path):
    """A tube whose light has its own place in the scene (`at`, the screen's middle off to the right of the frame and
    behind the lens) lights her though no glass is in the frame, brightest on her side toward it; without `at` the
    same frame is left as it is; at its default level a lit colour goes at most a fifth of the way to the light's."""
    from mkmmd.core import framefx as FX
    pic = np.full((SIZE[1], SIZE[0], 3), 0.1, np.float32)
    glass = np.zeros((SIZE[1], SIZE[0]), np.float32)
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    her = (np.hypot(xx - 120, yy - 120) < 60).astype(np.float32)
    pic[her > 0] = 0.6
    out = {}
    for name, at, level in (("own", [1.0, 2.0, 0.5], 1.0), ("glass", None, 1.0), ("soft", [1.0, 2.0, 0.5], None)):
        light = {"objects": "her*", "reach": 0.4, "color": "#8080ff", **({"at": at} if at else {}),
                 **({"level": level} if level else {})}
        data = {"project": {"duration": 1.0}, "output": [{"name": "t", "size": list(SIZE)}],
                "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
                "fx": [{"kind": "tube", "from": 0.0, "to": 1.0, "screen": "glass", "light": light}]}
        pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
        folder = tmp_path / name
        figs = {(FX.figure_key({"objects": ["glass"]}), F0): glass, (FX.figure_key({"objects": ["her*"]}), F0): her}
        p = folder / TR.point_rel("x0l", F0)                 # behind the lens, mirrored: it lights from the right
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"p": [-0.4, 0.5], "depth": -0.3, "m": 1.5}')
        ffx = GF.frame_fx(pl["fx"], SIZE, folder, frames={F0: pic}, figures=figs, fps=FPS, frame0=F0, hits={})
        out[name] = drawn(gpu, ffx, ffx.fxs[0], pic, F0)
    lit, none = out["own"], out["glass"]
    assert np.abs(none.astype(int) - u8(pic)).max() <= 2          # no glass, no place: nothing
    blue = np.array([128, 128, 255])
    soft = np.abs(out["soft"].astype(int) - u8(pic)).max(-1)
    assert 0 < soft.max() <= 0.2 * np.abs(blue - 153).max() + 2   # a fifth of the way at most
    assert lit[120, 175][2] > lit[120, 175][0] + 30               # her right side lit blue
    assert lit[120, 175][2] > lit[120, 65][2] + 10                # brighter toward the light than away
    assert np.abs(lit[10, 10].astype(int) - 26).max() <= 2        # off her: untouched
