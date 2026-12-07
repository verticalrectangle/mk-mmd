"""dust on the GPU (mkr-post fx/dust.rs): a floor under a skin of dust that strokes are written in (mkmmd.core.dust).
Each frame's numbers are worked out here: the map from the frame's pixels to the floor (the floor's four corners as mk
render projected them), the strokes laid by now, the boards' seams, the specks thrown and where they are, the breaths'
softening and the strength; mkr-post draws the boards, the dust, the cleared bands and their banked edges and lays it
all on the picture where the figure is not. Drawn by mkr-post only: there is no CPU path."""
import numpy as np

from ..core import dust as DU
from ..core import framefx as FX
from .fields import f32


def _rgb(c):
    return [f32(v) for v in c]


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0:
        return []
    if ffx.paths is None:
        return None
    mid = np.asarray(fx["floor"]["at"][:2], np.float64)
    world = np.asarray([c[:2] for c in DU.corners(fx)], np.float64) - mid
    px = []
    for j in range(4):
        (x, y), _ = ffx._point_of(f"x{fx['index']}c{j}", frame)
        px.append((float(x), float(y)))
    H = DU.homography(world, np.asarray(px))          # floor (about its middle) -> frame pixels
    Hi = np.linalg.inv(H)
    Hi = Hi / Hi[2, 2] if abs(Hi[2, 2]) > 1e-12 else Hi
    segs = np.asarray(fx["segs"], np.float64).reshape(-1, 6)
    segs = segs[DU.laid(fx, t)]
    rel = segs[:, :4] - np.tile(mid, 2)
    lo = rel.reshape(-1, 2).min(0) if len(rel) else np.zeros(2)
    hi = rel.reshape(-1, 2).max(0) if len(rel) else np.zeros(2)
    seams = DU.seams(fx) - np.tile(mid, 2)
    thrown = DU.thrown(fx, t)
    if len(thrown):
        thrown[:, :2] -= mid
    soft, drift = DU.softness(fx, t)
    d, b = fx["dust"], fx["boards"]
    return [{"op": "dust", "layer": str(ffx.paths.figure(FX.figure_key(fx), frame)),
             "inv": [f32(v) for v in Hi.ravel()], "half": [f32(v / 2) for v in fx["floor"]["size"]],
             "segs": [[f32(v) for v in r] + [f32(a), f32(k)] for r, a, k in zip(rel, t - segs[:, 4], segs[:, 5])],
             "lo": [f32(v) for v in lo], "hi": [f32(v) for v in hi],
             "seams": [[f32(v) for v in r] for r in seams],
             "specks": [[f32(v) for v in r] for r in thrown],
             "band": f32(fx["band"]), "bank": f32(fx["bank"]), "ridge": f32(fx["ridge"]),
             "ridge_band": f32(fx["ridge_band"]), "seam": f32(b["seam"]), "dim": f32(b["dim"]),
             "density": f32(d["density"]), "vary": f32(d["vary"]), "drift": f32(d["drift"]), "cell": f32(d["cell"]),
             "speck": [f32(v) for v in d["speck"]], "soft": f32(soft), "blown": f32(drift),
             "paper": _rgb(fx["paper"]), "ink": _rgb(fx["ink"]), "seed": int(fx["seed"]) * 31 + fx["index"],
             "s": f32(s)}]
