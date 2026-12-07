"""sleeve on the GPU (mkr-post fx/sleeve.rs): a record sleeve's hard copy (mkmmd.core.sleeve). Each frame's numbers are
worked out here: the figure's layer (and the spot's), the light (its way on screen and the threshold in full shadow),
the water line (a frame fraction, or its {point} as mk render projected it through the camera of the frames), every
block and rule where its keys put it on the pieces' step (about its pin's point), their shadows by their lift, the cut
of the paper's edges (`boil`) and the strength; mkr-post copies the picture hard, hangs the reflection, cuts and lays
the pieces and mixes it in. Drawn by mkr-post only: there is no CPU path."""
import numpy as np

from ..core import framefx as FX
from ..core import sleeve as SV
from .fields import f32


def _rgb(c):
    return [f32(v) for v in c]


def _point(ffx, key, frame):
    (x, y), _ = ffx._point_of(key, frame)
    return float(x), float(y)


def _blocks(ffx, fx, frame, t):
    w, h = ffx.size
    px = ffx.px
    out = []
    for j, b in enumerate(fx["blocks"]):
        v = SV.values_at(b, t)
        if v["alpha"] <= 0.0:
            continue
        ox, oy = (_point(ffx, f"x{fx['index']}b{j}", frame) if b["pin"] is not None else (-0.5, -0.5))
        grow = 1.0 + SV.LIFT_GROW * v["lift"]
        sx, sy, blur = SV.piece_shadow(v["lift"], px)
        a = np.radians(v["angle"])
        out.append({"at": [f32(ox + v["at"][0] * w), f32(oy + v["at"][1] * h)],
                    "half": [f32(0.5 * v["size"][0] * w * grow), f32(0.5 * v["size"][1] * h * grow)],
                    "turn": [f32(np.cos(a)), f32(np.sin(a))], "shadow": [f32(sx), f32(sy), f32(blur)],
                    "color": _rgb(b["color"]), "alpha": f32(v["alpha"]), "over": bool(b["over"]), "seed": j})
    return out


def _rules(ffx, fx, frame, t):
    w, h = ffx.size
    out = []
    for j, r in enumerate(fx["rules"]):
        v = SV.values_at(r, t)
        if v["alpha"] <= 0.0:
            continue
        ox, oy = (_point(ffx, f"x{fx['index']}u{j}", frame) if r["pin"] is not None else (-0.5, -0.5))
        out.append({"a": [f32(ox + v["from"][0] * w), f32(oy + v["from"][1] * h)],
                    "b": [f32(ox + v["to"][0] * w), f32(oy + v["to"][1] * h)],
                    "half": f32(0.5 * v["width"] * ffx.px), "color": _rgb(r["color"]), "alpha": f32(v["alpha"]),
                    "over": bool(r["over"])})
    return out


def _reflection(ffx, fx, frame, t):
    r = fx["reflection"]
    if r is None:
        return None
    w, h = ffx.size
    if r["line"]["mode"] == "point":
        y = _point(ffx, f"x{fx['index']}r", frame)[1]
    else:
        y = SV.line_at(fx, t) * h - 0.5
    lie = SV.lie_at(fx, t)
    scale = 1.0 + (r["flat"] - 1.0) * lie          # standing as a mirror at 1, lying as a floor at `flat`
    return {"line": f32(y), "gap": f32(r["gap"] * h), "shift": f32(r["shift"] * w), "scale": f32(scale),
            "color": _rgb(r["color"]), "rough": f32(r["rough"] * ffx.px),
            "strips": [[f32(a * h), f32(b * h), f32(s * w)] for a, b, s in r["strips"]]}


def _light(fx, t):
    got = SV.light_at(fx, t)
    if got is None or got[2] <= 0.0:
        return None
    frm, height, amount, body = got
    a = np.radians(frm)
    d = np.array([np.cos(a), -np.sin(a), height], float)         # toward the light: screen x right, y down, z to us
    d /= np.linalg.norm(d)
    return {"dir": [f32(v) for v in d], "mass": f32(fx["level"] + amount * (SV.MASS_TOP - fx["level"])),
            "body": f32(body)}


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    if ffx.paths is None:
        return None
    paths, px = ffx.paths, ffx.px
    sp = fx["spot"]
    spot = None
    if sp is not None:
        layer = None if sp["objects"] is None else str(paths.figure(FX.figure_key(SV.spot_figure(fx)), frame))
        spot = {"layer": layer, "match": [_rgb(c) for c in sp["match"] or []], "color": _rgb(sp["color"]),
                "offset": [f32(sp["offset"][0] * px), f32(sp["offset"][1] * px)], "tolerance": f32(sp["tolerance"]),
                "level": f32(sp["level"])}
    tp = SV.stepped(t, fx["step"])
    rsx, rsy, rblur = SV.piece_shadow(SV.RIM_LIFT, px)
    return [{"op": "sleeve", "layer": str(paths.figure(FX.figure_key(fx), frame)),
             "paper": _rgb(fx["paper"]), "ink": _rgb(fx["ink"]), "picture": fx["ground"] == "picture",
             "solid": bool(fx["solid"]), "level": f32(fx["level"]), "adapt": f32(fx["adapt"]),
             "radius": max(1, round(fx["radius"] * px)), "grain": f32(fx["grain"]),
             "outline": f32(fx["outline"] * px), "rim": f32(fx["rim"] * px),
             "rim_shadow": [f32(rsx), f32(rsy), f32(rblur)], "rough": f32(fx["rough"] * px),
             "cut": SV.boil_step(t, fx["boil"]) * 7919 + fx["seed"] * 104729 + fx["index"] * 31,
             "shade": _rgb(fx["shadow"]["color"]), "shade_alpha": f32(fx["shadow"]["alpha"]), "px": f32(px),
             "light": _light(fx, t), "spot": spot, "reflection": _reflection(ffx, fx, frame, t),
             "blocks": _blocks(ffx, fx, frame, tp), "rules": _rules(ffx, fx, frame, tp), "s": f32(s)}]
