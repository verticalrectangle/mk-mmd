"""tube on the GPU (mkr-post fx/tube.rs): the screen's layer and what its light falls on, the rows, the glow and the
light's level on this frame (mkmmd.core.tube). Drawn by mkr-post only: there is no CPU path."""
import json

import numpy as np

from ..core import framefx as FX
from ..core import transition as TR
from ..core import tube as TB


def f32(v):
    return float(np.float32(v))


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    if ffx.paths is None:
        return None
    w, h = ffx.size
    screen = ffx.paths.figure(FX.figure_key({"objects": fx["screen"]}), frame)
    if not ffx.paths.fits(screen):
        return None
    op = {"op": "tube", "mix": f32(s), "screen": str(screen), "rows": int(fx["rows"]), "lines": f32(fx["lines"]),
          "glow": f32(fx["glow"]), "spread": f32(fx["spread"] * h), "lit": None}
    li = fx["light"]
    if li is not None:
        level = TB.light_level(fx, t, frame - ffx.frame0, ffx.fps)
        if level > 0.0:
            lit = ffx.paths.figure(FX.figure_key({"objects": li["objects"]}), frame)
            if not ffx.paths.fits(lit):
                return None
            op["lit"] = {"figure": str(lit), "color": [f32(c) for c in li["color"][:3]], "level": f32(level),
                         "reach": f32(li["reach"] * h)}
            if li["at"] is not None:                        # its own place: reach in metres at its depth
                p = ffx.paths.src / TR.point_rel(f"x{fx['index']}l", frame)
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    (x, y), z, m = (float(d["p"][0]) * w, float(d["p"][1]) * h), float(d["depth"]), float(d["m"])
                except (OSError, ValueError, KeyError, TypeError) as e:
                    raise FileNotFoundError(f"{p}: the tube's light point is missing (mk build --bake, then mk "
                                            f"render draws it)") from e
                if z < 0:                                   # behind the lens: on its own side of the frame
                    x, y = w - x, h - y
                op["lit"].update(at=[f32(x), f32(y)], reach=f32(li["reach"] * m * h))
    return [op]
