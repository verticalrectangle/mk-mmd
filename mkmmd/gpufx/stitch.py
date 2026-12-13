"""stitch on the GPU (mkr-post fx/stitch.rs): the cell in px, the floss and the cloth, the layers of what is kept and
what is bare, and what the frame draws (mkmmd.core.stitch.plan: coverage, the step, the floats out, the slip, the
wash). Drawn by mkr-post only: there is no CPU path."""
from ..core import framefx as FX
from ..core import stitch as SX
from .numbers import f32, f32s


def ops(ffx, fx, frame):
    paths = ffx.paths
    if paths is None:
        return None
    t = ffx._t(frame)
    s = min(max(FX.strength(fx, t), 0.0), 1.0)
    k = frame - ffx.frame0
    p = SX.plan(fx, t, k, ffx.fps)
    if s <= 0.0 or p["coverage"] <= 0.0:
        return []
    w, h = ffx.size
    unit = min(w, h) / 1080.0
    if fx["cell"] * unit < 2.0:
        raise FX.FxError(f"fx {fx['index']} (stitch): cell {fx['cell']} is {fx['cell'] * unit:.2f} px on this "
                         f"{w} x {h} output, under 2 px")
    op = {"op": "stitch", "key": f"stitch{fx['index']}", "frame": int(frame), "mix": f32(s),
          "motion": fx["floats"] is not None or fx["slip"] is not None,
          "cell": f32(fx["cell"] * unit), "colors": [f32s(c) for c in fx["colors"]],
          "half": [f32s(c) for c in fx["half"] or []], "cloth": f32s(fx["cloth"]),
          "light": [f32s(c) for c in fx["light"] or []],
          "ground": None, "keep": None, "bare": None, "seed": (int(fx["seed"]) * 7919 + int(fx["index"])) & 0xFFFFFFFF, "step": p["step"],
          "coverage": f32(p["coverage"]), "start": [f32(fx["start"][0] * w), f32(fx["start"][1] * h)],
          "floats": None, "slip": None, "wash": None, "full": None, "spare": None}
    if fx["ground"] is not None:
        op["ground"] = {"color": f32s(fx["ground"]["color"]), "tol": f32(fx["ground"]["tolerance"])}
    for name in ("keep", "bare", "full"):
        if fx[name]:
            fig = paths.figure(FX.figure_key({"objects": fx[name]}), frame)
            if not paths.fits(fig):
                return None
            op[name] = str(fig)
    if fx["spare"] > 0.0:
        (x, y), _ = ffx._at(fx, frame)
        op["spare"] = [f32(x), f32(y), f32(fx["spare"] * h)]
    f = fx["floats"]
    if f is not None and p["floats"]:
        op["floats"] = {"notes": [[int(j), f32(age), f32(st)] for j, age, st in p["floats"]], "level": f32(p["level"]),
                        "length": f32(f["length"]), "life": f32(f["life"]), "sag": f32(f["sag"]),
                        "share": f32(f["share"]), "dir": int(f["dir"])}
    if fx["slip"] is not None and p["slip"] > 0.0:
        op["slip"] = {"level": f32(p["slip"]), "block": int(fx["slip"]["block"]), "hold": int(fx["slip"]["hold"])}
    if fx["wash"] is not None and p["wash"] > 0.0:
        op["wash"] = {"level": f32(p["wash"]), "angle": f32(fx["wash"]["angle"]), "spread": f32(fx["wash"]["spread"])}
    return [op]
