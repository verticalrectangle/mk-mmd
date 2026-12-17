"""turn on the GPU (mkr-post fx/turn.rs): the other look's layer, the turn's clock on this frame, the wake sources in
px (their points through this frame's camera), the sweeps' directions and the front's edge (mkmmd.core.turn). Drawn by
mkr-post only: there is no CPU path."""
import numpy as np

from ..core import framefx as FX
from ..core import transition as TR
from ..core import turn as TU
from . import sky as GS


def f32(v):
    return float(np.float32(v))


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    if ffx.paths is None:
        return None
    other = ffx.paths.src / TR.bare_rel(TU.layer_key(fx), frame)
    if not other.is_file():
        raise FileNotFoundError(f"{other}: the turn's other look is missing (mk render draws it)")
    if not ffx.paths.fits(other):
        return None
    w, h = ffx.size
    unit = min(w, h) / 1080.0
    spans, flat = TU.angles(fx)
    thick = h                                               # px per unit of swell and fill: a frame height, or a metre
    if fx["scale"] is not None:                             # at the scale's point (behind the camera: a frame height)
        _, per_m = ffx._point_of(f"x{fx['index']}s", frame)
        if per_m is not None and np.isfinite(per_m) and per_m > 0.0:
            thick = per_m * h
    sources = []
    for j, (src, (a0, n)) in enumerate(zip(fx["wake"], spans)):
        scale = h                                           # px per unit: a frame height, or a metre at the point
        if src["at"]["mode"] == "point":
            (x, y), per_m = ffx._point_of(f"x{fx['index']}w{j}", frame)
            if per_m is None or not np.isfinite([x, y, per_m]).all() or per_m <= 0.0 or not TU.acts(src, t):
                x, y, per_m = 0.0, 0.0, 0.0             # behind the camera or out of its spans: it wakes nothing here
            scale = per_m * h
        else:
            x, y = src["at"]["at"][0] * w, src["at"]["at"][1] * h
            if not TU.acts(src, t):
                scale = 0.0
        reach = (1.0e9 if src["reach"] is None else src["reach"] * scale) if scale > 0.0 else -1.0
        sources.append({"x": f32(x), "y": f32(y), "t": f32(src["t"]), "speed": f32(src["speed"] * scale),
                        "reach": f32(reach), "spread": f32(np.radians(src["spread"]) * 0.5), "first": a0, "count": n,
                        "swell": f32(src["swell"] * thick), "fill": f32(src["fill"] * thick),
                        "colour": f32(src["colour"])})
    regions = []
    for j, r in enumerate(fx["show"] or []):                # an object's face the other look whole from its time
        if TU.step_time(fx, t) < TU.step_time(fx, r["from"]):
            continue
        m = GS.face_map(ffx, TU.show_keys(fx, j), frame, (1, 1), 0, f"fx {fx['index']} show {j}")
        if m is not None:
            regions.append({"map": [f32(v) for v in m], "grow": f32(r["grow"] * unit)})
    st = fx["strokes"]
    e = fx["edge"]
    return [{"op": "turn", "other": str(other), "mix": f32(s), "clock": f32(TU.clock(fx, t)),
             "closed": TU.closed(fx, t), "rate": f32(fx["rate"]), "ink": [f32(v) for v in fx["ink"]],
             "ease": f32(fx["ease"]),
             "fin": None if fx["close"] is None else f32(TU.clock(fx, fx["close"])), "sources": sources,
             "angles": [f32(a) for a in flat], "step": int(np.floor(TU.step_time(fx, t) * fx["rate"] + 0.5)),
             "seed": int(fx["seed"]), "slivers": bool(fx["slivers"]),
             "cap": f32(min(max([s["fill"] for s in sources] + [1.0]), float(max(w, h)))),
             "strokes": None if st is None else {"pitch": f32(st["pitch"] * unit), "length": f32(st["length"] * unit),
                                                 "far": f32(st["far"] * unit), "grain": f32(st["grain"])},
             "regions": regions,
             "edge": {"color": [f32(c) for c in e["color"][:3]], "width": f32(e["width"] * unit),
                      "grain": f32(e["grain"]), "rag": f32(e["rag"] * unit)}}]
