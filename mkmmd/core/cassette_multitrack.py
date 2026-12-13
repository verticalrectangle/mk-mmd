"""A small cassette multitrack recorder (the library prop `cassette_multitrack`, docs/design.md: the library table),
bpy-free: the options, the layout, the motion and the card (meshes: mkmmd/blender/library/props/cassette_multitrack_parts.py).

A flat box on its own feet, its origin the middle of its underside, its front edge toward -Y: on its top deck a
cassette well at the back left whose window shows the cassette's two spools (the left with its pack of tape), a needle
meter with no marks at the back right, a row of plain knobs and a row of faders for its four channels, one record
light at the front right. No letters, no maker's shape. The spools turn while `spin` says, the needle trembles with
them, the light is lit while `rec` says; all of it held on `step` poses a second from `step_from`."""
import math

import numpy as np

from . import palette as PL


class MultitrackError(ValueError):
    pass


SIZE = (0.32, 0.24, 0.058)                      # the box: width, depth, height to the deck's top
CHANNELS = 4
DEFAULTS = {"spin": True, "rate": 0.7, "rec": True, "faders": [0.6, 0.45, 0.7, 0.3], "step": 12.0, "step_from": 0.0}
ROLES = {"body": "text:iris:0.35", "deck": "overlay:text:0.35", "well": "text", "spool": "base", "tape": "gold:text:0.6",
         "knob": "surface", "cap": "base", "slot": "text", "meter": "base:gold:0.15", "needle": "text",
         "light": "love", "light_off": "love:text:0.6", "foot": "text"}
ROLE_DOCS = {"body": "the box", "deck": "its top deck", "well": "the cassette well's window", "spool": "the spools",
             "tape": "the pack of tape on the left spool", "knob": "the knobs", "cap": "the faders' caps",
             "slot": "the faders' slots and the spools' spokes", "meter": "the meter's face", "needle": "its needle",
             "light": "the record light lit", "light_off": "the record light out", "foot": "the feet"}
MATS = tuple(ROLES)
MI = {k: i for i, k in enumerate(MATS)}
SPOOLS = ((-0.1, 0.055), (-0.04, 0.055))        # the spools' middles (x, y) on the deck
SPOOL_Z = SIZE[2] + 0.003                       # the spools' undersides: on the cassette well's window (3 mm thick)
METER = (0.085, 0.06)
LIGHT = (0.125, -0.085)


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise MultitrackError(f"cassette_multitrack: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _windows(v, what):
    """True (always), False (never) or [[from, to], ...] clip seconds."""
    if isinstance(v, bool):
        return v
    if not isinstance(v, (list, tuple)) or any(not isinstance(w, (list, tuple)) or len(w) != 2 for w in v):
        raise MultitrackError(f"cassette_multitrack: {what} = {v!r}: true, false or [[from, to], ...]")
    out = [(_num(a, what), _num(b, what)) for a, b in v]
    if any(b <= a for a, b in out):
        raise MultitrackError(f"cassette_multitrack: {what} = {v!r}: each window's `to` after its `from`")
    return out


def options(slots):
    s = dict(slots or {})
    bad = sorted(set(s) - set(DEFAULTS) - set(ROLES) - set(PL.PALETTES["rose-pine-dawn"]))
    if bad:
        raise MultitrackError(f"cassette_multitrack: unknown {bad}; known {sorted(set(DEFAULTS) | set(ROLES))}")
    g = lambda k: s.get(k, DEFAULTS[k])
    f = g("faders")
    if not isinstance(f, (list, tuple)) or len(f) != CHANNELS:
        raise MultitrackError(f"cassette_multitrack: faders = {f!r}: {CHANNELS} levels 0..1")
    return {"spin": _windows(g("spin"), "spin"), "rate": _num(g("rate"), "rate", 0.0, 10.0),
            "rec": _windows(g("rec"), "rec"), "faders": [_num(x, "faders", 0.0, 1.0) for x in f],
            "step": _num(g("step"), "step", 0.0, 240.0), "step_from": _num(g("step_from"), "step_from")}


def _inside(w, t):
    t = np.asarray(t, float)
    if w is True:
        return np.ones(len(t), bool)
    if w is False:
        return np.zeros(len(t), bool)
    m = np.zeros(len(t), bool)
    for a, b in w:
        m |= (t >= a - 1e-6) & (t < b - 1e-6)
    return m


def spun(O, times):
    """The spools' turn (radians, clockwise seen from above) per clip second: `rate` turns a second for each second
    spent inside the `spin` windows since clip second 0 (true: all of them; overlapping windows count once), so the
    angle at a clip second is the same whatever the times sampled before it; they hold their angle outside them."""
    t = np.asarray(times, float)
    w = O["spin"]
    if w is True:
        covered = t
    else:
        covered = np.zeros(t.shape)
        merged = []
        for a, b in sorted(w or []):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            covered += np.clip(t - a, 0.0, b - a)
    return -2.0 * math.pi * O["rate"] * covered


def needle(O, times):
    """The meter's needle (radians from its rest at the left) per time: it rides near the middle while the spools
    turn, trembling, and drops to rest when they stop."""
    t = np.asarray(times, float)
    on = _inside(O["spin"], t).astype(float)
    wob = 0.18 * np.sin(2.0 * math.pi * 1.3 * t) + 0.1 * np.sin(2.0 * math.pi * 3.7 * t + 1.0)
    return -on * (0.75 + wob)


def lit(O, times):
    return _inside(O["rec"], times).astype(float)


def objects(name):
    return {"body": f"{name}_body", "spool_L": f"{name}_spool_L", "spool_R": f"{name}_spool_R",
            "needle": f"{name}_needle", "light": f"{name}_light", "light_off": f"{name}_light_off"}


def card(name, O, roles):
    w, d, h = SIZE
    lo, hi = [-0.5 * w, -0.5 * d, 0.0], [0.5 * w, 0.5 * d, h + 0.02]
    pts = {"light": [LIGHT[0], LIGHT[1], h + 0.006], "spools": [-0.07, SPOOLS[0][1], SPOOL_Z + 0.004],
           "meter": [METER[0], METER[1], h + 0.01]}
    return {"size": [round(b - a, 5) for a, b in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": lo, "max": hi}, "layers": [], "colliders": [], "slots": dict(roles),
            "use": {"look": [{"name": k, "point": v} for k, v in pts.items()],
                    "anchor": [{"name": k, "point": v, "dir": [0.0, 0.0, 1.0]} for k, v in pts.items()]},
            "multitrack": {"objects": objects(name), "spin": O["spin"], "rec": O["rec"]}}
