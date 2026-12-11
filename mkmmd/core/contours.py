"""Contours: bands leaving a figure's outline on the notes and travelling outward as contours of her silhouette, laid
behind her, bpy-free (docs/design.md: Frame effects, Contours): `[[fx]] kind = "contours"` checked and timed. mkr-post
draws it (fx/contours.rs; mkmmd.gpufx.contours plans each frame): there is no CPU path, `mk post` on the GPU only.

On each of its hits (`times` or a `lane`) a band leaves the outline of the figure (`objects`, the layer mk render draws
beside the frames; or with `ink` the picture's own pixels of that colour as they reach the effect: a figure another
effect laid, a collage's or a stack's) and travels out at `speed` frame heights a second (keys over clip seconds: 0 and
it stands), `width` frame heights wide (`accent` times as wide when it leaves on one of the `accents`), painted in its
stripes `colors` from the outline out; it is gone once it is `reach` frame heights out. `shiver` (keys, frame heights)
shakes each band in and out, redrawn `rate` times a second (`seed`). Only where the figure is not: her outline stays as
it is drawn. `close` closes the gaps in her outline narrower than twice it (frame heights) first, so a band does not
fill the gaps between strands of hair; with `ground` a band paints only the ground beside the outline it left (a
panel's own colour: it stays in its panel, and behind what is not that ground, a snow dot)."""
import math

import numpy as np

KINDS = ("contours",)
KEYS = {"contours": {"objects", "ink", "times", "lane", "min_db", "every", "colors", "width", "accents", "accent",
                     "speed", "reach", "shiver", "rate", "seed", "close", "ground"}}
DEFAULTS = {"contours": {"ink": None, "colors": ["#FFFFFF"], "width": 0.012, "accents": [], "accent": 2.0,
                         "speed": 0.25, "reach": 0.6, "shiver": 0.0, "rate": 12.0, "seed": 1, "min_db": None,
                         "every": 1, "close": 0.0, "ground": False}}
GROUND = 0.1                    # with `ground`: the colour distance the ground a band paints may differ by
INK = {"tolerance": 0.12}       # an `ink` figure: her pixels lie within this (RGB distance) of the colour, fading out by
#                                 twice it
BANDS = 32                      # the most bands a frame lays (mkr-post fx/contours.rs), the newest kept


def _fx():
    from . import framefx as FX         # framefx imports this module: its helpers are there by the time this runs
    return FX


def normalize(spec, out, palette, what):
    """A contours entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    if ("objects" in spec) == (spec.get("ink") is not None):
        raise FX.FxError(f"{what}: give the figure whose outline the bands leave: `objects` (object patterns) or `ink` "
                         f"(a colour of the picture), one of them")
    if "objects" in spec:
        objs = [spec["objects"]] if isinstance(spec["objects"], str) else spec["objects"]
        if not isinstance(objs, (list, tuple)) or not objs or not all(isinstance(o, str) and o.strip() for o in objs):
            raise FX.FxError(f"{what}: objects = {spec['objects']!r}: object patterns, a list or one")
        out["objects"] = list(objs)
    else:
        v = out["ink"] if isinstance(out["ink"], dict) else {"color": out["ink"]}
        if set(v) - {"color", "tolerance"} or "color" not in v:
            raise FX.FxError(f"{what}: ink = {out['ink']!r}: a colour or {{color, tolerance}}")
        out["ink"] = {"color": FX._colour(v["color"], palette, f"{what} ink"),
                      "tolerance": FX._num(v.get("tolerance", INK["tolerance"]), f"{what} ink tolerance", 1e-3, 1.0)}
    FX._hits(spec, out, what)
    cols = out["colors"]
    cols = [cols] if isinstance(cols, str) else cols
    if not isinstance(cols, (list, tuple)) or not 1 <= len(cols) <= 4:
        raise FX.FxError(f"{what}: colors = {out['colors']!r}: 1 to 4 colours, a band's stripes from the outline out")
    out["colors"] = [FX._colour(c, palette, f"{what} colors") for c in cols]
    out["width"] = FX._num(out["width"], f"{what} width", 1e-4, 1.0)
    acc = out["accents"]
    if not isinstance(acc, (list, tuple)):
        raise FX.FxError(f"{what}: accents = {acc!r}: a list of clip seconds")
    out["accents"] = sorted(FX._num(t, f"{what} accents") for t in acc)
    out["accent"] = FX._num(out["accent"], f"{what} accent", 0.0, 20.0)
    out["speed"] = FX._keys(out["speed"], f"{what} speed")
    out["reach"] = FX._num(out["reach"], f"{what} reach", 0.0, 4.0)
    out["shiver"] = FX._keys(out["shiver"], f"{what} shiver")
    out["rate"] = FX._num(out["rate"], f"{what} rate", 0.0, 120.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", lo=0, integer=True)
    out["close"] = FX._num(out["close"], f"{what} close", 0.0, 0.2)
    if not isinstance(out["ground"], bool):
        raise FX.FxError(f"{what}: ground = {out['ground']!r}: true or false")


def travelled(keys, a, b):
    """The integral of keys `[[t, v], ...]` (linear between them, held outside) from clip second `a` to `b` (b >= a)."""
    def at(t):
        return _fx().strength({"strength": keys}, t)
    ts = [a] + [t for t, _ in keys if a < t < b] + [b]
    return float(sum((at(t0) + at(t1)) * 0.5 * (t1 - t0) for t0, t1 in zip(ts, ts[1:])))


def bands_at(fx, t, times):
    """[(r, w), ...] frame heights, oldest first: the bands out at clip second `t` (left on `times`, at most BANDS, the
    newest), each `r` out from the outline and `w` wide."""
    FX = _fx()
    out = []
    for j, t0 in enumerate(times):
        if t0 > t + 1e-9:
            break
        r = travelled(fx["speed"], t0, t)
        amp = FX.strength({"strength": fx["shiver"]}, t)
        if amp and fx["rate"] > 0.0:
            step = int(math.floor(t * fx["rate"] + 1e-9))
            r += amp * float(np.random.default_rng([fx["seed"], fx["index"], j, step]).uniform(-1.0, 1.0))
        w = fx["width"] * (fx["accent"] if any(abs(a - t0) < 0.01 for a in fx["accents"]) else 1.0)
        if r <= fx["reach"]:
            out.append((max(r, 0.0), w))
    return out[-BANDS:]
