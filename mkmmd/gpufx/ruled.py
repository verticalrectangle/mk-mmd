"""ruled on the GPU (mkr-post fx/ruled.rs): the page under the picture (mkmmd.core.ruled), in px of this output. Drawn
by mkr-post only: there is no CPU path."""
import numpy as np

from ..core import framefx as FX


def f32(v):
    return float(np.float32(v))


def ops(ffx, fx, frame):
    s = float(np.clip(FX.strength(fx, ffx._t(frame)), 0.0, 1.0))
    if s <= 0.0:
        return []
    w, h = ffx.size
    unit = min(w, h) / 1080.0
    return [{"op": "ruled", "mix": f32(s), "paper": [f32(c) for c in fx["paper"][:3]],
             "color": [f32(c) for c in fx["color"][:3]], "rule": [f32(c) for c in fx["rule"][:3]],
             "margin": [f32(c) for c in fx["margin"][:3]], "spacing": f32(fx["spacing"] * unit),
             "top": f32(fx["top"] * h), "left": f32(fx["left"] * w), "width": f32(fx["width"] * unit),
             "seed": int(fx["seed"])}]
