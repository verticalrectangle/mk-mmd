"""fuse on the GPU (mkr-post fx/fuse.rs): the frame's fuse worked out as numbers with the FrameFx methods the CPU path
draws with (FuseFx.fuse_marks, fuse_sparks): each mask's segments as mkmmd.fuse.segment hands them to cv2.line (the cool
and the hot line, the white heat, each ember's sparks), each ember's and flare's centre, blobs' r² and weights in float32
as mkmmd.fuse.blob and fuse_light make them, the glow's sigma and gain, the strength and the mask. mkr-post draws the
masks as OpenCV draws them and works the light out and lays it on the picture as FuseFx._fuse does."""
import numpy as np

from .. import fuse as FUF
from ..core import framefx as FX
from ..core import fuse as FU
from .fields import region
from .numbers import f32, f32s

LINE = 3                    # a cv2.line's round caps (fx/lines.rs Segment): both ends


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0 or all(FU.at(leg, t) is None for leg in fx["legs"]):
        return []
    mask = region(ffx, fx, frame)
    if mask is False:
        return None
    lines, embers, flares, scale = ffx.fuse_marks(fx, frame)
    masks = [[[*seg, LINE] for seg in segs] for segs in lines]
    core = np.asarray(fx["core"], np.float32)
    lights = []
    for j, p, r, k in embers:
        sparks = None
        if fx["sparks"] > 0:
            segs = ffx.fuse_sparks(fx, j, frame)
            if segs:
                sparks = len(masks)
                masks.append([[*seg, LINE] for seg in segs])
        lights.append({"at": f32s(p), "r2": [float(FUF.blob_r2(r)), float(FUF.blob_r2(0.45 * r)),
                                             float(FUF.blob_r2(2.6 * r))],
                       "k": [f32(min(1.0, 1.1 * k)), f32(2.2 * k), f32(0.28 * k)], "sparks": sparks})
    glow = None
    if fx["glow"] > 0 and (lines[0] or lines[1]):          # numpy's glow over a cover with nothing on it is no glow
        sg = fx["glow"] * ffx.px * scale
        glow = {"sigma": sg, "gain": float(FUF.glow_gain(sg, max(fx["width"] * ffx.px * scale, 1.0)))}
    return [{"op": "fuse", "masks": masks, "color": f32s(fx["color"]), "core": f32s(core),
             "mid": [float(v) for v in np.float32(0.5) * core + 0.5],
             "white": float(np.float32(np.float32(1.0 / 255.0) * FUF.WHITE)), "glow": glow, "embers": lights,
             "flares": [{"at": f32s(p), "r2": [float(FUF.blob_r2(rr)), float(FUF.blob_r2(3.0 * rr))],
                         "k": [f32(min(1.0, 1.4 * fl)), f32(0.25 * fl)]} for p, rr, fl in flares],
             "strength": f32(s), "mask": mask}]
