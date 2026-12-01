"""star on the GPU (mkr-post fx/star.rs): the star on the frame (FrameFx.star_at: its centre, its side rays' length, its
light and each ray's length factor) and the entry's keys worked out as StarFx._star hands them to mkmmd.star.star_light
and as star_light works them, every number float32 as numpy rounds it: the box the star is worked out in, each ray's
direction, each of its colour planes' length, the planes' widths at the core, the core's colour, the core's, the glow's
and the box's reach squared, the light times the strength; and its `mask` (FrameFx._masked's figure layer). mkr-post
draws the rays, the core and the glow over the box, the mask, the burn (mkmmd.lasers.burn) and the clip."""
import math

import numpy as np

from .. import lasers as LZ
from .. import star as ST
from ..core import framefx as FX
from ..core import star as SR
from .fields import region
from .numbers import f32, f32s


def ops(ffx, fx, frame):
    strength = float(max(FX.strength(fx, ffx._t(frame)), 0.0))
    if strength <= 0.0:
        return []
    mask = region(ffx, fx, frame)
    if mask is False:
        return None
    c, length, light, rays = ffx.star_at(fx, frame)
    long, fringe = fx["long"], fx["fringe"]
    width, core, glow = max(fx["width"] * length, 1.2 * ffx.px), fx["core"] * length, fx["glow"] * length
    w, h = ffx.size
    reach = max(length * max(long, 1.0) * max(rays) * 1.1, ST.HALO_REACH * glow, 3.0 * core, 4.0)
    x0, x1 = int(max(0, math.floor(c[0] - reach))), int(min(w, math.ceil(c[0] + reach) + 1))
    y0, y1 = int(max(0, math.floor(c[1] - reach))), int(min(h, math.ceil(c[1] + reach) + 1))
    if x1 <= x0 or y1 <= y0:                 # nothing of it on the picture: the burn and the clip alone
        x0 = y0 = x1 = y1 = 0
    a = math.radians(fx["angle"])
    ca, sa = math.cos(a), math.sin(a)
    dirs, lens = [], []
    for k, (dx, dy) in enumerate(SR.RAYS):
        ln = length * (long if k == 2 else 1.0) * rays[k]
        dirs.append(f32s((dx * ca + dy * sa, -dx * sa + dy * ca)))
        lens.append([f32(max(ln * (1.0 + fringe * lk), 1.0)) for _, lk in ST.PLANES])
    col = np.asarray(fx["color"], np.float32)
    return [{"op": "star", "box": [x0, y0, x1, y1], "c": f32s(c), "d": dirs, "len": lens,
             "wide": [f32(max(width * (1.0 + fringe * wk), 0.5)) for wk, _ in ST.PLANES],
             "color": col.tolist(), "hot": (np.float32(0.5) + 0.5 * col).tolist(),
             "core": f32(core * core) if core > 0 else None,
             "glow": f32s((reach * reach, glow * glow, (2.5 * glow) ** 2)) if glow > 0 else None,
             "light": f32(light * strength), "k": f32s((ST.CORE_HOT, ST.HALO, ST.TAPER, LZ.BURN)), "mask": mask}]
