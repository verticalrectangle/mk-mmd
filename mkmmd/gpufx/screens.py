"""screens on the GPU (mkr-post fx/screens.rs): the wall of toy televisions or roundels, worked out here with
mkmmd.core.pixels (the count on the frame, the tiles over the rect, each set's clip, mirror and landing squash) and each
clip's frame at the wall's `fps` pictures a second (mkmmd.footage.Clip.index; its source as mkmmd.gpufx.sky.source gives
it: mkr-post decodes the clip's own planes itself). Drawn by mkr-post only: there is no CPU path. It keeps itself to its
rect."""
import math

import numpy as np

from .. import footage as FT
from ..core import framefx as FX
from ..core import pixels as PX
from . import pixels as GP
from . import sky as GS

RECT = True                 # the sets are drawn inside the rect's tiles only: no generic rect ops round it
LANDING = {"pop": [], "press": 0.0, "spring": 0.12, "squash": [1.4, 0.55]}


def rect_cells(fx, size, cell):
    """The entry's rect (the whole frame without one) in whole cells (x0, y0, x1, y1), the frame's grid."""
    w, h = size
    x0, y0, x1, y1 = fx["rect"] if fx.get("rect") is not None else (0.0, 0.0, 1.0, 1.0)
    gw, gh = -(-w // cell), -(-h // cell)
    return (int(round(x0 * w / cell)), int(round(y0 * h / cell)), min(int(round(x1 * w / cell)), gw),
            min(int(round(y1 * h / cell)), gh))


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    times = fx["times"]
    if s <= 0.0 or t < times[0]:
        return []
    if ffx.paths is None:
        return None
    if ffx._footage_of is None:
        raise FileNotFoundError(f"fx {fx['index']} (screens): no footage to read")
    count = PX.count_at(fx, t)
    cell = PX.cell(fx["grid"], ffx.size)
    tiles = PX.tiles(count, rect_cells(fx, ffx.size, cell), max(fx["counts"]), square=fx["set"] == "roundel")
    step = math.floor((t - times[0]) * fx["fps"] + 1e-9) / fx["fps"]
    n = len(fx["clips"])
    shown, sets = {}, []
    for i, tile in enumerate(tiles):
        j = i % n
        if j not in shown:
            try:
                clip = ffx._footage_of(fx["clips"][j])
                index = clip.index(step, fx["in"], 1.0, fx["loop"])
            except FT.FootageError as e:
                raise FT.FootageError(f"fx {fx['index']} (screens) clips[{j}]: {e}") from None
            shown[j] = (len(shown), {"source": GS.source(clip), "index": int(index)})
        landed = times[next(q for q, c in enumerate(fx["counts"]) if c > i)]
        sx, sy = PX.squash({**LANDING, "pop": [landed]}, t)
        sets.append({"tile": [int(v) for v in tile], "clip": shown[j][0], "mirror": (i // n) % 2 == 1,
                     "squash": [float(sx), float(sy)], "body": [float(c) for c in fx["bodies"][i % len(fx["bodies"])]]})
    shadow = fx["shadow"]
    fig = GP.figure(ffx, fx, frame) if fx["part"] == "ground" else None
    return [{"op": "screens", "cell": cell, "sets": sets, "clips": [v for _, v in sorted(shown.values(), key=lambda p: p[0])],
             "dither": GP.dither(ffx, fx, frame, hold=False), "figure": fig,
             "set": fx["set"], "ring": [float(c) for c in fx["ring"]],
             "line": [float(c) for c in fx["line"]], "knob": [float(c) for c in fx["knob"]],
             "shadow": None if shadow is None else [[float(c) for c in shadow["color"]], list(shadow["offset"])]}]
