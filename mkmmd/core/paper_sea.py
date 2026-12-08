"""A sea of cut paper worked as a toy theatre's wave machine (the library prop `paper_sea`, docs/design.md: the
library table), bpy-free: the options, the rows as drawn (before the scissors: mkmmd/blender/library/props/
paper_sea_parts.py cuts them), their motion on the step grid and the card.

Rows of card waves stand across the sea one behind the other along X, each a long strip with a scalloped top and a
band of foam paper glued along its crest, sliding to and fro along X on its own crank as a wave machine's rows do,
the neighbours against each other; the low rows stand in front and the tall ones behind. Under them lies the water's
floor and behind them hangs a back cloth, each one flat colour (by default the key blue `#0099CD`: a frame effect's
`key` can burn footage through both). The whole sea can be cranked up or down (`level`): the rows and the floor rise
out of the stage as a tide, or sink out of sight under the floor for a camera straight above. The root is at the
water's middle, the floor's top at z = 0 when the level is 0; -Y is the front (the low rows), +Y the back."""
import itertools
import math

import numpy as np

DEFAULTS = {"width": 14.0, "rows": 7, "front": -1.6, "back": 3.4, "low": 0.16, "high": 0.62, "period": [0.42, 0.95],
            "slide": 0.32, "crank": [2.4, 3.6], "step": 12.0, "step_from": 0.0, "level": [], "water": None,
            "stagger": 0.05,
            "backdrop": {"y": 9.0, "size": [40.0, 18.0], "z": -2.0}, "floor_size": [40.0, 30.0], "seed": 1,
            "lanes": []}
ROLES = {"wave_light": "foam", "wave_dark": "pine", "wave_back": "pine:text:0.3", "crest": "surface",
         "edge": "overlay", "cloth": "#0099CD", "floor": "#0099CD"}
ROLE_DOCS = {"wave_light": "the light rows' card", "wave_dark": "the dark rows' card",
             "wave_back": "the two rows at the back", "crest": "the foam paper along every crest",
             "edge": "the cut edge of the cards", "cloth": "the back cloth (one flat colour: a key's)",
             "floor": "the water's floor under the rows (one flat colour: a key's)"}
MATS = ("wave_light", "wave_dark", "wave_back", "crest", "edge", "cloth", "floor")
MI = {k: i for i, k in enumerate(MATS)}

CARD = 0.006                    # a row's card
BURY = 0.9                      # a row reaches this far under the floor (a raised row never shows its foot)
FOAM = (0.045, 0.003)           # the foam band: its depth under the crest line, how far in front of the row it is glued
STEP = 0.02                     # the drawn top edge's point spacing


class SeaError(ValueError):
    pass


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not lo <= v <= hi:
        raise SeaError(f"paper_sea: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _keys(v, what):
    if not isinstance(v, (list, tuple)) or not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in v):
        raise SeaError(f"paper_sea: {what} = {v!r}: keys [[t, value], ...] in clip seconds")
    ks = [(_num(t, what), _num(x, what)) for t, x in v]
    if any(b[0] <= a[0] for a, b in itertools.pairwise(ks)):
        raise SeaError(f"paper_sea: {what}: the keys' times rise")
    return ks


def options(slots):
    """The prop's options from its `slots`, checked (docs/design.md: `paper_sea`)."""
    s = dict(slots or {})
    O = {}
    O["width"] = _num(s.get("width", DEFAULTS["width"]), "width", 1.0, 200.0)
    O["rows"] = int(_num(s.get("rows", DEFAULTS["rows"]), "rows", 2, 16))
    O["front"] = _num(s.get("front", DEFAULTS["front"]), "front")
    O["back"] = _num(s.get("back", DEFAULTS["back"]), "back")
    if O["back"] <= O["front"]:
        raise SeaError("paper_sea: back is behind front (a larger y)")
    O["low"] = _num(s.get("low", DEFAULTS["low"]), "low", 0.02, 5.0)
    O["high"] = _num(s.get("high", DEFAULTS["high"]), "high", O["low"], 10.0)
    p = s.get("period", DEFAULTS["period"])
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        raise SeaError(f"paper_sea: period = {p!r}: [front row's, back row's] metres from crest to crest")
    O["period"] = [_num(p[0], "period", 0.05, 20.0), _num(p[1], "period", 0.05, 20.0)]
    O["slide"] = _num(s.get("slide", DEFAULTS["slide"]), "slide", 0.0, 2.0)
    c = s.get("crank", DEFAULTS["crank"])
    if not isinstance(c, (list, tuple)) or len(c) != 2:
        raise SeaError(f"paper_sea: crank = {c!r}: [shortest, longest] seconds a row takes to and fro")
    O["crank"] = [_num(c[0], "crank", 0.2, 60.0), _num(c[1], "crank", 0.2, 60.0)]
    O["step"] = _num(s.get("step", DEFAULTS["step"]), "step", 0.0, 240.0)
    O["step_from"] = _num(s.get("step_from", DEFAULTS["step_from"]), "step_from")
    O["level"] = _keys(s.get("level", DEFAULTS["level"]), "level")
    w = s.get("water", DEFAULTS["water"])
    O["water"] = O["level"] if w is None else _keys(w, "water")
    O["stagger"] = _num(s.get("stagger", DEFAULTS["stagger"]), "stagger", 0.0, 2.0)
    cl = dict(DEFAULTS["backdrop"], **dict(s.get("backdrop", {}) or {}))
    O["cloth"] = {"y": _num(cl["y"], "backdrop.y"), "z": _num(cl["z"], "backdrop.z"),
                  "size": [_num(cl["size"][0], "backdrop.size", 0.1), _num(cl["size"][1], "backdrop.size", 0.1)]}
    fl = s.get("floor_size", DEFAULTS["floor_size"])
    O["floor"] = {"size": [_num(fl[0], "floor_size", 0.1), _num(fl[1], "floor_size", 0.1)]}
    O["seed"] = int(_num(s.get("seed", DEFAULTS["seed"]), "seed"))
    lanes = s.get("lanes", DEFAULTS["lanes"])
    if not isinstance(lanes, (list, tuple)) or not all(isinstance(v, (list, tuple)) and len(v) == 2 for v in lanes):
        raise SeaError(f"paper_sea: lanes = {lanes!r}: [[y0, y1], ...] where no row may stand")
    O["lanes"] = [(_num(a, "lanes"), _num(b, "lanes")) for a, b in lanes]
    return O


# ===================================================================================================================
# the rows
# ===================================================================================================================
def crest_line(x, period, body, crest, skew, hook):
    """The top edge of a row at x: rounded swells `crest` high over a band `body` high, a cusp every `period` (exactly
    periodic: a row slid by a period looks the same), each leaning toward +x by `skew` and its top hooked over by `hook`
    (a share of the crest: the swell's front falls steeper than its back rises, as a breaking wave's)."""
    v = np.mod(np.asarray(x, float) / period, 1.0)
    v = v + skew * np.sin(2.0 * math.pi * v) / (2.0 * math.pi)
    s = np.sin(math.pi * np.clip(v, 0.0, 1.0))
    lift = hook * np.clip(np.sin(2.0 * math.pi * (v - 0.25)), 0.0, None) ** 3
    return body + crest * (s ** 0.65 + lift)


def rows(O):
    """[{name, y, height, period, amp, crank, phase, dir, role, outline (n, 2) of (x, z), foam (m, 2)}], front to back.
    A row is as long as the sea's `width` plus a period and a slide either side, so its ends never come in."""
    rng = np.random.default_rng(O["seed"])
    n = O["rows"]
    ys = np.linspace(O["front"], O["back"], n)
    for a, b in O["lanes"]:                                         # a lane keeps clear of rows: push them out of it
        lo, hi = min(a, b), max(a, b)
        mid = 0.5 * (lo + hi)
        ys = np.where((ys > lo) & (ys < hi), np.where(ys < mid, lo, hi), ys)
    out = []
    for k, y in enumerate(ys):
        u = k / max(n - 1, 1)
        height = O["low"] + (O["high"] - O["low"]) * u ** 1.3
        period = O["period"][0] + (O["period"][1] - O["period"][0]) * u
        crest = 0.42 * height
        body = height - crest
        skew = float(rng.uniform(0.15, 0.35))
        hook = float(rng.uniform(0.12, 0.22))
        amp = O["slide"] * period
        half = period * (math.ceil((0.5 * O["width"] + amp) / period) + 1)
        xs = np.arange(half, -half - 1e-9, -STEP)
        top = np.column_stack([xs, crest_line(xs, period, body, crest, skew, hook)])
        outline = np.vstack([[[-half, -BURY], [half, -BURY]], top])
        foam_top = top[::-1]
        foam = np.vstack([foam_top, np.column_stack([foam_top[::-1, 0], foam_top[::-1, 1] - FOAM[0]])])
        role = "wave_back" if k >= n - 2 else ("wave_dark" if k % 2 else "wave_light")
        out.append({"name": f"row{k + 1}", "y": float(y), "height": float(height), "period": float(period),
                    "amp": float(amp), "crank": float(rng.uniform(*O["crank"])),
                    "phase": float(rng.uniform(0.0, 2.0 * math.pi)), "dir": 1.0 if k % 2 == 0 else -1.0,
                    "role": role, "outline": _ccw(outline), "foam": _ccw(foam), "half": float(half)})
    return out


def _ccw(P):
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return P if area > 0.0 else P[::-1].copy()


# ===================================================================================================================
# the motion
# ===================================================================================================================
def eased(ks, t, default=0.0):
    """The value of keys [(t, v), ...] at times t: smoothstep between neighbours, held outside."""
    t = np.asarray(t, float)
    if not ks:
        return np.full(t.shape, default)
    T = np.array([k[0] for k in ks])
    V = np.array([k[1] for k in ks])
    i = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 1)
    j = np.minimum(i + 1, len(T) - 1)
    span = np.where(j > i, T[j] - T[i], 1.0)
    u = np.clip((t - T[i]) / span, 0.0, 1.0)
    u = u * u * (3.0 - 2.0 * u)
    return np.where(t <= T[0], V[0], np.where(t >= T[-1], V[-1], V[i] + (V[j] - V[i]) * u))


def motion(O, R, times):
    """{row name: (x (n,), z (n,))} and "floor": z (n,), at clip seconds `times`: each row slides `amp` either way on its
    crank, the neighbours against each other; the level's keys lift the rows, row k `stagger` x k s behind the front
    row (a tide comes in from the front), and the water's keys (by default the level's) the floor."""
    t = np.asarray(times, float)
    out = {}
    for k, r in enumerate(R):
        x = r["dir"] * r["amp"] * np.sin(2.0 * math.pi * t / r["crank"] + r["phase"])
        z = eased(O["level"], t - O["stagger"] * k)
        out[r["name"]] = (x, z)
    out["floor"] = eased(O["water"], t)
    return out


def moving(O):
    return O["slide"] > 0.0 or bool(O["level"]) or bool(O["water"])


def objects(name, O):
    ob = {"cloth": f"{name}_cloth", "floor": f"{name}_floor"}
    for k in range(O["rows"]):
        ob[f"row{k + 1}"] = f"{name}_row{k + 1}"
    return ob


def card(name, O, roles, R):
    """The card: use.surface `floor` (the water at level 0) and `cloth`; use.rest `water` (a plane at the water's level
    0); `sea` with each row's y and height, the level keys and the objects."""
    r5 = lambda v: round(float(v), 5)
    fw, fd = O["floor"]["size"]
    cw, ch = O["cloth"]["size"]
    ob = objects(name, O)
    use = {"rest": [{"name": "water", "type": "plane", "center": [0.0, 0.0, 0.0], "size": [r5(fw), r5(fd)]}],
           "surface": [{"name": "cloth", "center": [0.0, r5(O["cloth"]["y"]), r5(O["cloth"]["z"] + 0.5 * ch)],
                        "normal": [0.0, -1.0, 0.0], "up": [0.0, 0.0, 1.0], "size": [r5(cw), r5(ch)]}],
           "look": [{"name": "water", "point": [0.0, 0.0, 0.0]}]}
    half = max(r["half"] for r in R)
    lo = [-max(half, 0.5 * fw), min(O["front"], -0.5 * fd), -BURY]
    hi = [max(half, 0.5 * fw), max(O["cloth"]["y"], 0.5 * fd), O["cloth"]["z"] + ch]
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles), "use": use,
            "sea": {"rows": [{"name": r["name"], "y": r5(r["y"]), "height": r5(r["height"]), "role": r["role"]}
                             for r in R],
                    "level": [list(k) for k in O["level"]], "water": [list(k) for k in O["water"]],
                    "step": O["step"], "step_from": O["step_from"],
                    "objects": ob}}
