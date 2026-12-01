"""sheet on the GPU (mkr-post fx/sheet.rs): a sticker sheet's live figure sticker (mkmmd.sheet.SheetFx._sheet, laid by
mkmmd.zap.ZapFx._lay_live) over the picture as it reaches the sheet: the figure layer and the picture it is cut from
(its plate `shot`, or the picture itself), the map that lays it (SheetFx._figure_map: set in by `at` and `height` about
its `pivot`, moved by `keys`, lifted and squashed by a slap; the desk's `drift`, SheetFx.desk), its die-cut rim (`edge`;
`thin`: the bounds live_rim's float32 comparisons of OpenCV's exact distances come to), its drop shadow as the slap
lifts it (lift_shadow) and the strength, worked out here with SheetFx's own methods; mkr-post cuts the figure out,
grows its rim, casts its shadow and lays it. Paper, hollows, doodles, tapes and scribbles, a table (`clip`), a peel
from its `t` on, the frames a slap's dust flies on and a sheet that zaps or trails follow stay on the CPU."""
import math

import numpy as np

from .. import sheet as SHF
from ..core import framefx as FX
from ..core import sheet as ST
from . import figure as GF
from .numbers import f32s


def ops(ffx, fx, frame):
    if fx.get("clip") is not None:                       # a table: its clip under it, seen through its view
        return None
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    paths = ffx.paths
    if paths is None or not drawable(ffx, fx, t):
        return None
    st = ffx._sheet_state(fx)
    if fx["objects"] is None or frame < ffx.frame0:      # no live sticker: nothing but the picture
        return []
    layer = paths.figure(FX.figure_key(fx), frame)
    plate = paths.plate(fx["shot"], frame) if fx.get("shot") else None
    if not paths.fits(layer) or (plate is not None and not paths.fits(plate)):
        return None
    M, slap = ffx._figure_map(fx, frame, st)
    w, h = ffx.size
    edge = ffx._sheet_edge(fx)
    shadow = SHF.lift_shadow(ffx._sheet_shadow(fx), slap["lift"])
    return [{"op": "sheet",
             "figure": {"layer": str(layer), "plate": None if plate is None else str(plate),
                        "warp": GF.warp(FX.compose(ffx.desk(fx, t), M), (h, w))},
             "edge": None if edge is None else {"color": f32s(edge[0]), "width": float(edge[1])},
             "bare": None if edge is None else bare(fx["edge"]["thin"] * ffx.px),
             "shadow": None if shadow is None else {"color": f32s(shadow[0]),
                                                    "offset": [float(shadow[1][0]), float(shadow[1][1])],
                                                    "blur": float(shadow[2]), "alpha": float(shadow[3])},
             "strength": s}]


def drawable(ffx, fx, t):
    """Whether sheet `fx` at clip second `t` draws its live sticker alone over the picture (what mkr-post draws): no
    paper, hollows, doodles, tapes or scribbles, no peel under way or over, no slap's dust flying, and no zap or trail
    that keeps what the sheet lays (ZapFx._lay_live)."""
    if fx["paper"] is not None or fx["hollows"]:
        return False
    if any(fx[k] is not None and fx[k]["count"] > 0 for k in ("doodles", "tapes", "scribbles")):
        return False
    if fx["objects"] is not None and ST.peel_progress(fx["peel"], t) is not None:
        return False
    if any(sl["dust"] > 0 and 0.0 <= t - sl["t"] < SHF.DUST_LIFE for sl in fx["slap"]):
        return False
    return not ffx._zaps_of.get(fx["index"]) and fx["index"] not in ffx._live_reach


def bare(thin):
    """live_rim's `thin` (px) as mkr-post opens the figure before its rim is grown: None when the rim is grown round all
    of it (a disc under 2 px), else {core, near}: a pixel of the figure is of its core when no pixel of the ground lies
    under `core` px squared from it, and it keeps its rim when a pixel of the core lies `near` px squared from it at
    most. These are live_rim's float32 comparisons (`> r`, `<= r + 0.5`) of OpenCV's exact distances, each the float32
    square root of a whole number of px squared."""
    r = 0.5 * float(thin)
    if r < 1.0:
        return None
    n = int(math.ceil(r + 0.5)) + 2
    d = np.sqrt(np.arange(n * n, dtype=np.float32))
    return {"core": int(np.argmax(d > r)), "near": int(np.nonzero(d <= r + 0.5)[0][-1])}
