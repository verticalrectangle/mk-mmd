"""pixels on the GPU (mkr-post fx/pixels.rs): the canvas's pixel look, worked out here with mkmmd.core.pixels (the grid
at the strength, the squash and the sparkles of a pop) and the figure's place (a sheet's live sticker carried by that
sheet's own map, SheetFx._figure_map and the desk, as mkmmd.gpufx.sheet lays it; or the cut's own figure layer);
mkr-post samples the cells, outlines, shades, dithers and draws every pixel. Drawn by mkr-post only: there is no CPU
path."""
import math

import numpy as np

from ..core import framefx as FX
from ..core import pixels as PX
from . import figure as GF

PARTS = {None: 0, "figure": 1, "ground": 2}


def sheet_of(ffx, fx):
    """This output's entry of the sheet whose live sticker `fx` takes, by its `name`."""
    for s in ffx.fxs:
        if s["kind"] == "sheet" and s.get("name") == fx["sheet"]:
            if s.get("objects") is None or s.get("clip") is not None:
                raise FX.FxError(f"fx {fx['index']} ({fx['kind']}): sheet {fx['sheet']!r} lays no live sticker of its "
                                 f"own: take a sheet with `objects` and no `clip`")
            return s
    raise FX.FxError(f"fx {fx['index']} ({fx['kind']}): no sheet is named {fx['sheet']!r} (give that sheet `name = ...`)")


def figure(ffx, fx, frame):
    """The figure of entry `fx` on `frame` as fx/figure.rs Cutout takes it (no plate: its picture is the frame's): a
    sheet's live sticker where that sheet lays it, the cut's own figure layer (`objects`), or None."""
    paths = ffx.paths
    if fx.get("sheet") is not None:
        sh = sheet_of(ffx, fx)
        layer = paths.figure(FX.figure_key(sh), frame)
        M, _ = ffx._figure_map(sh, frame, ffx._sheet_state(sh))
        w, h = ffx.size
        return {"layer": str(layer), "plate": None,
                "warp": GF.warp(FX.compose(ffx.desk(sh, ffx._t(frame)), M), (h, w))}
    if fx.get("objects"):
        return {"layer": str(paths.figure(FX.figure_key(fx), frame)), "plate": None, "warp": None}
    return None


def dither(ffx, fx, frame, hold=True):
    """fx/pixels.rs Dither of entry `fx` on `frame`: its ramps' stops (rgb and place), which ramp, the levels, and the
    picture held for its step of `fps` pictures a second (the step's first frame)."""
    r = fx["ramp"]
    stops = {k: [[*map(float, c), float(a)] for c, a in zip(r[k]["colors"], r[k]["at"])] for k in ("cool", "warm")}
    step = ffx.fps / fx["fps"]
    k = math.floor((frame - fx["f0"]) / step + 1e-9)
    first = fx["f0"] + int(math.ceil(k * step - 1e-9))
    return {**stops, "mode": int(r["mode"]), "warmth": float(fx["warmth"]), "lean": float(fx["lean"]),
            "levels": [float(v) for v in fx["levels"]], "hold": [str(fx["index"]), int(first)] if hold else None}


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    if ffx.paths is None:
        return None
    sx, sy = PX.squash(fx, t)
    sparks = [{"at": [float(u), float(v)], "arm": int(arm), "color": [float(c) for c in fx["colors"][k]]}
              for (u, v), arm, k in PX.sparks(fx, t)]
    shadow = fx["shadow"]
    return [{"op": "pixels", "cell": PX.cell(PX.grid_at(fx, s), ffx.size), "figure": figure(ffx, fx, frame),
             "part": PARTS[fx["part"]], "dither": dither(ffx, fx, frame) if fx["ground"] == "dither" else None,
             "shade": fx["shade"] == "dither", "lines": bool(fx["lines"]),
             "outline": None if fx["outline"] is None else [float(c) for c in fx["outline"]],
             "shadow": None if shadow is None else [[float(c) for c in shadow["color"]], list(shadow["offset"])],
             "back": [float(c) for c in fx["back"]], "squash": [float(sx), float(sy)], "sparks": sparks,
             "ink": None if fx["ink"] is None else [float(c) for c in fx["ink"]]}]
