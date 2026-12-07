"""The video stickers on the GPU (mkr-post fx/vsticker.rs): `cutout` and `clip` (mkmmd.videosticker: StickerFx._cutout,
_clip and `lay`). Each frame's numbers are worked out here with the CPU path's own code: where the sticker stands and at
what size (mkmmd.core.videosticker), the clip's frame (and a cutout's matte's) and the part of it shown at the tile's
size (mkmmd.footage.fit_box), the tile's maps into the frame (tile_map, warp_spec; a matte's as mask_cover shrinks it),
the outline (VS.outline, on the 4 x finer grid `cover` fills), the box it all reaches, its rim and shadow; mkr-post
decodes the clip itself (fx/clip.rs, through the matrix OpenCV's decode takes) and draws every pixel.

    cutout(ffx, fx, frame)      the op of cutout `fx` on `frame` ([] where it shows nothing; None: left to the CPU)
    clip(ffx, fx, frame)        the op of clip `fx`
    cpu_frames(ffx, fx)         [(first, past)] frames it is always left to the CPU on (mkmmd.postgpu.cpu_alone)

Left to the CPU: a cutout's `extend` (the matte's borders healed and carried to the picture's edge), a text sticker and
a `negative` face."""
import math

import numpy as np

from .. import footage as FT
from .. import framefx as FF
from .. import videosticker as VSF
from ..core import framefx as FX
from ..core import videosticker as VS
from . import figure as GF
from .numbers import f32, f32s
from .sky import inverse, source

BLENDS = {"over": 0, "screen": 1, "add": 2}         # fx/vsticker.rs `blend`
# The least 8-bit code a cutout's matte keeps (alpha > MATTE_FLOOR as float32 code / 255 compares)
KMIN = next(k for k in range(256) if np.float32(k) / np.float32(255.0) > VSF.MATTE_FLOOR)


def _part(clip, n, crop, size, focus, mirror):
    """Frame `n` of `clip` as Clip.picture fits it into a tile of `size` (w, h) (cover, about `focus`, mirrored), as
    fx/vsticker.rs Part: the part of the frame shown (its `crop` first), in the frame's own px."""
    w, h = clip.size
    X0, Y0, X1, Y1 = 0, 0, w, h
    if crop is not None:
        X0, Y0 = int(round(crop[0] * w)), int(round(crop[1] * h))
        X1, Y1 = min(max(int(round(crop[2] * w)), X0 + 1), w), min(max(int(round(crop[3] * h)), Y0 + 1), h)
    (x0, y0, cw, ch), (sw, sh), _, how = FT.fit_box((X1 - X0, Y1 - Y0), size, "cover", focus, mirror)
    if mirror:                                          # fit_box's part is of the mirrored frame
        x0 = X1 - X0 - x0 - cw
    return {"source": source(clip, opencv=True), "index": int(n),
            "crop": [X0 + x0, Y0 + y0, X0 + x0 + cw, Y0 + y0 + ch], "size": [int(sw), int(sh)],
            "cubic": how == "cubic", "mirror": bool(mirror)}


def _lay(ffx, fx, M, box, tile, scale, s, points, blend, matte):
    """The rest of the op as `lay` lays the tile (`tile` (w, h) px) spread over the box (`box` (w, h) px at rest) and
    carried by `M`, its outline `points` (box px about its middle): the box of the frame it works over, the tile's map
    (and with `matte` the matte's, else the outline on the 4 x finer grid), its rim, shadow and blend; None where it
    falls outside the frame."""
    M = np.asarray(M, np.float64)
    P = np.asarray(points, np.float64) @ M[:, :2].T + M[:, 2]
    edge, shadow = ffx._edge(fx), ffx._shadow(fx)
    ew = 0.0 if edge is None or edge[1] <= 0 else float(edge[1]) * scale
    opaque = blend == "over"
    cast = shadow is not None and shadow[3] > 0 and (opaque or ew > 0)
    pad = ew + ((math.hypot(*shadow[1]) + VSF.REACH * shadow[2]) * scale if cast else 0.0) + VSF.MARGIN
    W, H = ffx.size
    X0, Y0 = max(int(math.floor(P[:, 0].min() - pad)), 0), max(int(math.floor(P[:, 1].min() - pad)), 0)
    X1, Y1 = min(int(math.ceil(P[:, 0].max() + pad)) + 1, W), min(int(math.ceil(P[:, 1].max() + pad)) + 1, H)
    if X1 <= X0 or Y1 <= Y0:
        return None
    tw, th = tile
    A = np.asarray(VSF.tile_map(M, box, (th, tw)), np.float64)
    Mf, shrink = FF.warp_spec(A, (th, tw))
    out = {"rgb": {"m": inverse(Mf), "shrink": None if shrink is None else [int(v) for v in shrink]},
           "mask": None, "polygon": None, "area": [X0, Y0, X1, Y1], "blend": BLENDS[blend],
           "edge": None if ew <= 0 else {"color": [float(c) for c in edge[0]], "width": ew},
           "shadow": GF.shadow(ffx, fx) if cast else None, "scale": float(scale), "strength": float(s)}
    if matte:                                           # mask_cover: shrunk by area first where it is laid smaller
        k = math.sqrt(abs(np.linalg.det(A[:, :2])))
        small = None
        if k < 1.0:
            small = [max(int(round(tw * k)), 1), max(int(round(th * k)), 1)]
            A = A @ np.array([[tw / small[0], 0.0, 0.0], [0.0, th / small[1], 0.0], [0.0, 0.0, 1.0]])
        out["mask"] = {"m": inverse(A), "shrink": small}
    else:                                               # VSF.cover's finer grid, on fillPoly's 1/16 px
        out["polygon"] = [f32s(p) for p in np.rint(((P + 0.5) * VSF.SUPER - 0.5) * 16.0) / 16.0]
    return out


def _grade(g):
    """A cutout's grade as fx/vsticker.rs Grade: VSF.grade's numbers in float32."""
    if g is None:
        return None
    warm = np.float32(1.0) + (np.asarray(VS.WARM, np.float32) - np.float32(1.0)) * np.float32(g["warm"])
    return {"gain": f32(g["gain"]), "saturation": f32(g["saturation"]), "warm": f32s(warm),
            "toward": f32s(np.asarray(g["toward"], np.float32)), "lift": f32(g["lift"]),
            "paper": [f32(VS.PAPER[0]), f32(VS.PAPER[1])]}


def cutout(ffx, fx, frame):
    """Cutout `fx` on `frame` (StickerFx._cutout) as fx/vsticker.rs Vsticker."""
    if fx["extend"] or ffx._footage_of is None:
        return None
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    clip = FF.clip_of(fx, ffx._footage_of)
    held, video = VS.clock(fx, t, ffx.fps)
    c = fx["crop"] or (0.0, 0.0, 1.0, 1.0)
    cw, ch = (c[2] - c[0]) * clip.size[0], (c[3] - c[1]) * clip.size[1]
    at, view = ffx._cutout_at(fx, frame), None
    if fx["at"]["mode"] == "table":
        at, zoom, turn = ffx.table_point(fx["at"]["tr"]["sheet"], fx["at"]["at"], frame)
        view = (zoom, turn)
    M, box, scale = VS.place_cutout(fx, held, ffx.size, cw / ch, at, video, view)
    k = min(scale * box[1], ch) / box[1]
    size = (max(int(round(box[0] * k)), 1), max(int(round(box[1] * k)), 1))
    n = clip.index(video, 0.0, 1.0, fx["loop"])
    part = _part(clip, n, fx["crop"], size, (0.5, 0.5), fx["mirror"])
    corners = np.array([[-box[0], -box[1]], [box[0], -box[1]], [box[0], box[1]], [-box[0], box[1]]]) / 2.0
    rest = _lay(ffx, fx, M, box, size, scale, s, corners, "over", True)
    if rest is None:
        return []
    matte = clip.matte()
    return [{"op": "vsticker", "clip": part, "matte": {"source": source(matte, opencv=True), "index": int(n)},
             "grade": _grade(fx["grade"]), "kmin": int(KMIN), **rest}]


def clip(ffx, fx, frame):
    """Clip `fx` on `frame` (StickerFx._clip) as fx/vsticker.rs Vsticker."""
    if fx["shape"] == "text" or fx["blend"] not in BLENDS or ffx._footage_of is None:
        return None
    M, box, scale, s = ffx.sticker_at(fx, frame)
    if s <= 0.0:
        return []
    c = FF.clip_of(fx, ffx._footage_of)
    size = (max(int(round(box[0] * scale)), 1), max(int(round(box[1] * scale)), 1))
    n = c.index((frame - fx["f0"]) / ffx.fps, fx["in"], fx["rate"], fx["loop"])
    part = _part(c, n, fx["crop"], size, fx["focus"], fx["mirror"])
    points = VS.outline(fx["shape"], box[0], box[1], fx["radius"], VS.STEP / max(scale, 1e-3))
    rest = _lay(ffx, fx, M, box, size, scale, s, points, fx["blend"], False)
    return [] if rest is None else [{"op": "vsticker", "clip": part, **rest}]


def cpu_frames(ffx, fx):
    """[(first, past)]: a cutout's `extend`, a text sticker and a negative face are always the CPU's."""
    if (fx["kind"] == "cutout" and fx["extend"]) or (fx["kind"] == "clip" and (fx["shape"] == "text"
                                                                               or fx["blend"] not in BLENDS)):
        return [(fx["f0"], fx["f1"])]
    return []
