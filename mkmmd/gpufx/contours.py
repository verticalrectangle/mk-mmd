"""contours on the GPU (mkr-post fx/contours.rs): the figure layer of the frame (or the `ink` the picture's figure is
drawn in, and its tolerance) and the bands out on it (mkmmd.core.contours.bands_at, in px), their opacity the strength,
and the stripes' colours. Drawn by mkr-post only: there is no CPU path."""
from ..core import contours as CT
from ..core import framefx as FX
from .numbers import f32, f32s


def ops(ffx, fx, frame):
    paths = ffx.paths
    if paths is None:
        return None
    t = ffx._t(frame)
    s = min(max(FX.strength(fx, t), 0.0), 1.0)
    bands = CT.bands_at(fx, t, ffx._hit_times(fx))
    if s <= 0.0 or not bands:
        return []
    h = ffx.size[1]
    op = {"op": "contours", "figure": None, "ink": None, "colors": [f32s(c) for c in fx["colors"]],
          "bands": [{"r": f32(r * h), "w": f32(w * h), "a": f32(s)} for r, w in bands],
          "close": f32(fx["close"] * h), "ground": bool(fx["ground"]), "gtol": f32(CT.GROUND)}
    if fx["ink"] is not None:
        op["ink"] = {"color": f32s(fx["ink"]["color"]), "tol": f32(fx["ink"]["tolerance"])}
        return [op]
    fig = paths.figure(FX.figure_key(fx), frame)
    if not paths.fits(fig):
        return None
    op["figure"] = str(fig)
    return [op]
