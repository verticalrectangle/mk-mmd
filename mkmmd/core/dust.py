"""A floor under a skin of dust that strokes are written in, bpy-free (docs/design.md: Frame effects, Dust):
`[[fx]] kind = "dust"` checked, timed and laid out. mkr-post draws it (fx/dust.rs; mkmmd.gpufx.dust plans each frame):
there is no CPU path, `mk post` on the GPU only.

    dust   a rectangle of the floor (`floor`, world metres on a level plane) drawn over the picture in two inks wherever
           the figure (`objects`, the layer mk render draws beside the frames) is not: boards (`boards`: their seams
           thin ruled lines, their butt ends staggered and kept out of `clear` bands of the floor) under a fine uneven
           speckle of dust (`dust`: drifts, not a screen). `strokes` (world points on the floor, each with the clip
           second it is laid, as mkmmd.core.linecaps lays them in the wake of a pass) are dust CLEARED: a band of bare
           board `band` wide, the dust banked along both its edges as a thin ink line `bank` wide, so letters are
           outline capitals; inside a band there is no speckle and a seam shows crisp. A stroke marked `rule` is one
           firm ridge `ridge` wide with a cleared band `ridge_band` wide above it (toward +y on the floor). Where a
           stroke is laid a few specks are thrown ahead (`throw`) and settle; each of `breaths` softens the banked
           edges and drifts specks over the bands, and leaves a little of that behind. The floor is projected through
           the camera of the shot in the cut on every frame (its four corners are scene points), so it lies on the
           floor as the camera moves. `strength` mixes it over the picture.

The strokes are data: `strokes = "<file>.json"` (project-relative; mkmmd.project reads it into the entry) holding
{"strokes": [{"t": [...], "p": [[x, y(, z)], ...], "rule": false}]} or the same list inline.
"""
import json
import math
from pathlib import Path

import numpy as np

KINDS = ("dust",)
KEYS = {"dust": {"objects", "floor", "strokes", "band", "bank", "ridge", "ridge_band", "dust", "boards", "throw",
                 "breaths", "paper", "ink", "seed"}}
DEFAULTS = {"dust": {"band": 0.017, "bank": 0.0018, "ridge": 0.0042, "ridge_band": 0.008, "dust": {}, "boards": {},
                     "throw": {}, "breaths": [], "paper": "surface", "ink": "text", "seed": 1}}
DUST = {"density": 0.42, "vary": 0.6, "drift": 0.4, "cell": 0.0026, "speck": [0.0005, 0.0011]}
BOARDS = {"width": 0.33, "length": 1.7, "seam": 0.0021, "x0": None, "clear": [], "dim": 0.4}
THROW = {"every": 3, "reach": 0.05, "life": 0.3, "spread": 50.0}
BREATH = {"rise": 0.08, "fall": 0.35, "keep": 0.35, "drift": 0.3}
MOST_STROKES = 4000


def _fx():
    from . import framefx as FX         # framefx imports this module: its helpers are there by the time this runs
    return FX


def _table(v, what, known, defaults):
    FX = _fx()
    if not isinstance(v, dict):
        raise FX.FxError(f"{what} = {v!r}: a table")
    bad = sorted(set(v) - set(known))
    if bad:
        raise FX.FxError(f"{what}: unknown key(s) {', '.join(bad)} (known: {', '.join(sorted(known))})")
    return {**defaults, **v}


def inline(data, root):
    """`strokes = "<file>"` of every dust entry read into the entry (in place), the path taken from the project's root."""
    for fx in data.get("fx") or []:
        if isinstance(fx, dict) and fx.get("kind") in KINDS and isinstance(fx.get("strokes"), str):
            p = Path(fx["strokes"]).expanduser()
            p = p if p.is_absolute() else Path(root) / p
            try:
                doc = json.loads(p.read_text())
            except (OSError, ValueError) as e:
                raise ValueError(f"[[fx]] dust: strokes {fx['strokes']!r}: {e}") from None
            fx["strokes"] = doc["strokes"] if isinstance(doc, dict) else doc


def _strokes(v, what):
    """The strokes as segments: a list of [ax, ay, bx, by, t (when both ends are laid), rule]."""
    FX = _fx()
    if isinstance(v, str):
        raise FX.FxError(f"{what}: strokes {v!r} was not read (a dust entry's strokes file is read by the project)")
    if not isinstance(v, (list, tuple)) or not v or len(v) > MOST_STROKES:
        raise FX.FxError(f"{what}: strokes: a list of {{t, p, rule}}, 1 to {MOST_STROKES}")
    segs = []
    for i, s in enumerate(v):
        if not isinstance(s, dict) or "t" not in s or "p" not in s:
            raise FX.FxError(f"{what}: strokes[{i}]: a table {{t, p, rule}}")
        p = np.asarray(s["p"], np.float64)
        t = np.asarray(s["t"], np.float64)
        if p.ndim != 2 or p.shape[1] < 2 or len(p) != len(t) or len(p) < 2:
            raise FX.FxError(f"{what}: strokes[{i}]: as many times as points, at least two")
        if np.any(np.diff(t) < -1e-9):
            raise FX.FxError(f"{what}: strokes[{i}]: its times go back")
        rule = 1.0 if s.get("rule") else 0.0
        for k in range(len(p) - 1):
            if np.hypot(*(p[k + 1, :2] - p[k, :2])) > 1e-7:
                segs.append([p[k, 0], p[k, 1], p[k + 1, 0], p[k + 1, 1], max(t[k], t[k + 1]), rule])
    return segs


def normalize(spec, out, palette, what):
    """A dust entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    if "objects" not in spec:
        raise FX.FxError(f"{what}: `objects` is required: the figure the dust is kept off (object patterns)")
    objs = [spec["objects"]] if isinstance(spec["objects"], str) else spec["objects"]
    if not isinstance(objs, (list, tuple)) or not objs or not all(isinstance(o, str) and o for o in objs):
        raise FX.FxError(f"{what}: objects = {spec['objects']!r}: object patterns, a list or one")
    out["objects"] = list(objs)
    fl = _table(spec.get("floor"), f"{what} floor", ("at", "size"), {})
    if "at" not in fl or "size" not in fl:
        raise FX.FxError(f"{what}: floor = {{at = [x, y, z], size = [w, d]}}: its middle and size (m, level)")
    at = [FX._num(c, f"{what} floor.at", None, None) for c in fl["at"]]
    size = [FX._num(c, f"{what} floor.size", 0.01, 1000.0) for c in fl["size"]]
    if len(at) != 3 or len(size) != 2:
        raise FX.FxError(f"{what}: floor.at is [x, y, z] and floor.size [w, d]")
    out["floor"] = {"at": at, "size": size}
    out["segs"] = _strokes(spec.get("strokes"), what)
    out.pop("strokes", None)
    for k, lo, hi in (("band", 0.0005, 0.2), ("bank", 0.0001, 0.05), ("ridge", 0.0001, 0.05),
                      ("ridge_band", 0.0, 0.1)):
        out[k] = FX._num(out[k], f"{what} {k}", lo, hi)
    d = _table(out["dust"], f"{what} dust", DUST, DUST)
    out["dust"] = {"density": FX._num(d["density"], f"{what} dust.density", 0.0, 1.0),
                   "vary": FX._num(d["vary"], f"{what} dust.vary", 0.0, 1.0),
                   "drift": FX._num(d["drift"], f"{what} dust.drift", 0.01, 100.0),
                   "cell": FX._num(d["cell"], f"{what} dust.cell", 0.0002, 0.1),
                   "speck": [FX._num(v, f"{what} dust.speck", 0.00005, 0.05) for v in d["speck"]]}
    b = _table(out["boards"], f"{what} boards", BOARDS, BOARDS)
    out["boards"] = {"width": FX._num(b["width"], f"{what} boards.width", 0.02, 10.0),
                     "length": FX._num(b["length"], f"{what} boards.length", 0.1, 100.0),
                     "seam": FX._num(b["seam"], f"{what} boards.seam", 0.0, 0.05),
                     "x0": None if b["x0"] is None else FX._num(b["x0"], f"{what} boards.x0"),
                     "clear": [[FX._num(a, f"{what} boards.clear"), FX._num(c, f"{what} boards.clear")]
                               for a, c in b["clear"]],
                     "dim": FX._num(b["dim"], f"{what} boards.dim", 0.0, 1.0)}
    th = _table(out["throw"], f"{what} throw", THROW, THROW)
    out["throw"] = {"every": FX._num(th["every"], f"{what} throw.every", 0, 1000, integer=True),
                    "reach": FX._num(th["reach"], f"{what} throw.reach", 0.0, 1.0),
                    "life": FX._num(th["life"], f"{what} throw.life", 0.01, 5.0),
                    "spread": FX._num(th["spread"], f"{what} throw.spread", 0.0, 180.0)}
    br = []
    for i, e in enumerate(out["breaths"] if isinstance(out["breaths"], list) else [None]):
        e = {"t": e} if isinstance(e, (int, float)) else e
        e = _table(e, f"{what} breaths[{i}]", ("t", *BREATH), BREATH)
        if "t" not in e:
            raise FX.FxError(f"{what}: breaths[{i}]: its clip second `t`")
        br.append({k: FX._num(e[k], f"{what} breaths[{i}].{k}", 0.0, None) for k in ("t", *BREATH)})
    out["breaths"] = br
    for k in ("paper", "ink"):
        out[k] = FX._colour(out[k], palette, f"{what} {k}")
    out["seed"] = FX._num(out["seed"], f"{what} seed", 0, 1 << 30, integer=True)


def corners(fx):
    """The floor rectangle's corners (world), counter-clockwise from its -x, -y corner."""
    (x, y, z), (w, d) = fx["floor"]["at"], fx["floor"]["size"]
    return [(x - w / 2, y - d / 2, z), (x + w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z), (x - w / 2, y + d / 2, z)]


def point_keys(fx):
    """[(key, expression)]: the floor's four corners (x<i>c0..c3), projected on every frame of the span."""
    return [(f"x{fx['index']}c{j}", f"Vector(({x!r}, {y!r}, {z!r}))") for j, (x, y, z) in enumerate(corners(fx))]


def homography(src, dst):
    """The 3 x 3 map taking the four points `src` to `dst` (each (4, 2)), normalised so that its last entry is 1."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def seams(fx):
    """The boards' seams and butt ends as floor segments (n, 4): seams along y every `width` across the floor, each
    board's butt ends `length` apart, staggered by board, none inside a `clear` band of y (where a row is written: a butt
    end across a row would read as a rule)."""
    b = fx["boards"]
    (x, y, _), (w, d) = fx["floor"]["at"], fx["floor"]["size"]
    x0 = b["x0"] if b["x0"] is not None else x - w / 2
    xs = np.arange(x0 - b["width"] * math.ceil((x0 - (x - w / 2)) / b["width"]), x + w / 2 + 1e-9, b["width"])
    y0, y1 = y - d / 2, y + d / 2
    rng = np.random.default_rng(fx["seed"])
    out = [[sx, y0, sx, y1] for sx in xs]
    for sx in xs[:-1]:
        yy = y0 + rng.uniform(0.0, b["length"]) - b["length"]
        while yy < y1:
            if yy > y0 and not any(a <= yy <= c for a, c in b["clear"]):
                out.append([sx, yy, sx + b["width"], yy])
            yy += b["length"]
    return np.asarray(out, np.float64)


def softness(fx, t):
    """(edge softening 0..1, the share of dust drifted back over the bands) at clip second `t` from the breaths: each
    rises over `rise` s to 1 and falls over `fall` s to its `keep`, which stays."""
    soft = drift = 0.0
    for b in fx["breaths"]:
        u = t - b["t"]
        if u < -b["rise"]:
            continue
        if u < 0:
            v = 1.0 + u / b["rise"] if b["rise"] > 0 else 1.0
        elif u < b["fall"]:
            v = 1.0 - (1.0 - b["keep"]) * u / b["fall"]
        else:
            v = b["keep"]
        soft += v
        drift += v * b["drift"]
    return min(soft, 1.0), min(drift, 1.0)


def laid(fx, t):
    """The segments laid by clip second `t` (a boolean mask over fx["segs"])."""
    return np.asarray(fx["segs"], np.float64).reshape(-1, 6)[:, 4] <= t + 1e-6


def thrown(fx, t):
    """The specks thrown where strokes are laid, at clip second `t`: (n, 3) [x, y, lift 0..1] (lift 1 just thrown, 0
    settled). Every `every`-th segment throws one from its far end, ahead of the stroke's way (or a rule's), `reach` m
    at most, turned a seeded draw within `spread` degrees; it lands over `life` s, easing out, and stays."""
    th = fx["throw"]
    segs = np.asarray(fx["segs"], np.float64).reshape(-1, 6)
    if th["every"] <= 0 or not len(segs):
        return np.zeros((0, 3))
    idx = np.arange(0, len(segs), th["every"])
    s = segs[idx]
    on = s[:, 4] <= t
    idx, s = idx[on], s[on]
    if not len(s):
        return np.zeros((0, 3))
    rng = np.random.default_rng(fx["seed"] * 7919 + 17)
    draws = rng.random((len(segs), 2))[idx]
    way = np.where(s[:, 5] > 0, -1.0, 1.0)            # strokes are laid toward +x, rules toward -x
    a = np.radians((draws[:, 0] * 2 - 1) * th["spread"])
    dist = th["reach"] * (0.35 + 0.65 * draws[:, 1])
    u = np.clip((t - s[:, 4]) / th["life"], 0.0, 1.0)
    go = 1.0 - (1.0 - u) ** 3
    x = s[:, 2] + way * np.cos(a) * dist * go
    y = s[:, 3] + np.sin(a) * dist * go
    return np.stack([x, y, 1.0 - u], 1)
