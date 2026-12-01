"""Fuses, bpy-free (docs/design.md: Frame effects, Fuses and stars): `[[fx]] kind = "fuse"` checked and timed. The
picture work is mkmmd/fuse.py.

An ember runs along threads of the scene, one leg after another: a leg is a thread (a [[yarn]]'s, a marionette's, or
any poly curve) that the ember sets off along from one end ON its `t[0]` and reaches the other ON its `t[1]`, moving on
every frame (the thread itself holds on its poses). Behind it the thread is lit: hot `core` just behind the ember,
cooling over `hot` seconds to `color`, glowing, its light kept by the `lit` keys (it holds, dims or goes dark). Where a
leg's ember arrives it flares (`flash`), and an ember that sits still (a leg whose `span` is one place) breathes.

The thread's line is read from the scene: each of its points is a scene point (point layers, x<i>f<j>p<k>) projected
through the camera of the shot in the cut on every frame of the span, so it is the thread as the frame shows it; the
light is drawn over the picture (kept off a figure with `mask = "ground"` and `objects`: whatever the thread runs
behind in that shot). A fuse in a sheet's live sticker (`sheet`: a plate's figure laid over the picture) sees its
threads through the camera that sticker's figure is read through, and its light goes where the sheet lays the sticker.
"""
import math

import numpy as np

from . import marionette as MR
from . import tween as TW
from . import yarn as YN

KINDS = ("fuse",)
LEG_KEYS = ("yarn", "thread", "object", "points", "t", "back", "span", "ease")
EASES = ("linear", "in", "out", "inout")
KEYS = {"fuse": {"legs", "lit", "color", "core", "width", "girth", "glow", "hot", "ember", "sparks", "flash", "breath",
                 "seed", "mask", "objects", "sheet"}}
DEFAULTS = {"fuse": {"lit": 1.0, "color": "love", "core": "gold", "width": 3.0, "girth": None, "glow": 7.0,
                     "hot": 0.3, "ember": 10.0, "sparks": 60.0, "flash": 1.0, "breath": 0.35, "seed": 1, "mask": None,
                     "sheet": None}}
FLASH = 0.3                  # s a leg's arrival flares for
SPARK_LIFE = (0.12, 0.32)    # s a spark lives
BREATH_RATE = 1.1            # breaths a second of an ember that sits still


def _fx():
    from . import framefx as FX          # framefx imports this module: its helpers are there by the time this runs
    return FX


def _leg(FX, v, j, what):
    w = f"{what} legs[{j}]"
    if not isinstance(v, dict):
        raise FX.FxError(f"{w}: a table {{yarn | thread | object, t = [set off, arrive], back, span, ease}}")
    unknown = sorted(set(v) - set(LEG_KEYS))
    if unknown:
        raise FX.FxError(f"{w}: unknown keys {unknown} (known: {', '.join(LEG_KEYS)})")
    which = [k for k in ("yarn", "thread", "object") if k in v]
    if len(which) != 1:
        raise FX.FxError(f"{w}: give one of `yarn` (a [[yarn]]'s name), `thread` (\"<marionette prop>:<part>\") or "
                         f"`object` (a poly curve's name, with its `points`)")
    k = which[0]
    name = v[k]
    if not isinstance(name, str) or not name:
        raise FX.FxError(f"{w}: {k} = {name!r}: a name")
    if k == "yarn":
        obj, n, girth = f"{name}_thread", YN.POINTS, 2.0 * YN.RADIUS
    elif k == "thread":
        prop, _, part = name.partition(":")
        if not prop or part not in MR.PARTS:
            raise FX.FxError(f"{w}: thread = {name!r}: \"<marionette prop>:<part>\", a part of {', '.join(MR.PARTS)}")
        obj, n, girth = f"{prop}_thread_{part}", MR.THREAD["points"], 2.0 * MR.THREAD["radius"]
    else:
        obj, n, girth = name, None, 0.0
    if "points" in v:
        n = FX._num(v["points"], f"{w} points", 2, 400, integer=True)
    if n is None:
        raise FX.FxError(f"{w}: an `object` needs its `points` (how many its poly curve has)")
    t = v.get("t")
    if not (isinstance(t, (list, tuple)) and len(t) == 2):
        raise FX.FxError(f"{w}: t = {t!r}: [set off, arrive] clip seconds")
    t0, t1 = FX._num(t[0], f"{w} t"), FX._num(t[1], f"{w} t")
    if t1 < t0:
        raise FX.FxError(f"{w}: t = {[t0, t1]}: it arrives before it sets off")
    span = v.get("span", [0.0, 1.0])
    if not (isinstance(span, (list, tuple)) and len(span) == 2):
        raise FX.FxError(f"{w}: span = {span!r}: [from, to] shares of the way along it")
    u0, u1 = FX._num(span[0], f"{w} span", 0.0, 1.0), FX._num(span[1], f"{w} span", 0.0, 1.0)
    if u1 < u0:
        raise FX.FxError(f"{w}: span = {[u0, u1]}: it runs from the first share to the second (`back` turns it round)")
    back = v.get("back", False)
    if not isinstance(back, bool):
        raise FX.FxError(f"{w}: back is true or false")
    ease = v.get("ease", "linear")
    if ease not in EASES:
        raise FX.FxError(f"{w}: ease {ease!r} is none of {', '.join(EASES)}")
    return {"object": obj, "points": int(n), "t": [t0, t1], "back": back, "span": [u0, u1], "ease": ease,
            "girth": girth}


def normalize(spec, out, palette, what):
    """A fuse entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    legs = out.get("legs")
    if not isinstance(legs, list) or not legs:
        raise FX.FxError(f"{what}: legs = [{{yarn = \"<name>\", t = [set off, arrive]}}, ...]: the threads the ember "
                         f"runs along, one after another")
    out["legs"] = [_leg(FX, v, j, what) for j, v in enumerate(legs)]
    for a, b in zip(out["legs"], out["legs"][1:]):
        if b["t"][0] < a["t"][1] - 1e-9:
            raise FX.FxError(f"{what}: legs run one after another: one sets off at {b['t'][0]:g}, before the one before "
                             f"it arrives ({a['t'][1]:g})")
    out["lit"] = FX._keys(out["lit"], f"{what} lit")
    out["color"] = FX._colour(out["color"], palette, f"{what} color")
    out["core"] = FX._colour(out["core"], palette, f"{what} core")
    out["width"] = FX._num(out["width"], f"{what} width", 0.2, 60.0)
    if out["girth"] is not None:                    # the threads' own thickness, metres: else each leg's kind's
        out["girth"] = FX._num(out["girth"], f"{what} girth", 0.0, 1.0)
        for leg in out["legs"]:
            leg["girth"] = out["girth"]
    out["glow"] = FX._num(out["glow"], f"{what} glow", 0.0, 200.0)
    out["hot"] = FX._num(out["hot"], f"{what} hot", 0.0, 30.0)
    out["ember"] = FX._num(out["ember"], f"{what} ember", 0.0, 200.0)
    out["sparks"] = FX._num(out["sparks"], f"{what} sparks", 0.0, 2000.0)
    out["flash"] = FX._num(out["flash"], f"{what} flash", 0.0, 4.0)
    out["breath"] = FX._num(out["breath"], f"{what} breath", 0.0, 1.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", lo=0, integer=True)
    FX._mask(spec, out, what)
    sheet = out.get("sheet")
    if sheet is not None and (not isinstance(sheet, str) or not sheet):
        raise FX.FxError(f"{what}: sheet = {sheet!r}: the `name` of the sheet whose live sticker the threads are in")
    if sheet is not None and out["mask"] is not None:
        raise FX.FxError(f"{what}: a fuse in a sheet's sticker takes no `mask` (the sheet lays the sticker over the "
                         f"picture: the light goes over it)")
    out["through"] = None                  # the camera its sticker's figure is read through: link()


def point_key(fx, j, k):
    return f"x{fx['index']}f{j}p{k}"


def expression(obj, k):
    """The world point of point `k` of the poly curve `obj` as the scene evaluates it on a frame (the `mk q` language)."""
    o = f"bpy.data.objects[{obj!r}].evaluated_get(bpy.context.evaluated_depsgraph_get())"
    return f"(lambda o: o.matrix_world @ Vector(o.data.splines[0].points[{k}].co[:3]))({o})"


def points(fx):
    """[(key, expression)]: every point of every leg's thread (x<i>f<j>p<k>), seen through the shot in the cut; none
    for a fuse in a sheet's sticker (own_points)."""
    if fx.get("sheet") is not None:
        return []
    return [(point_key(fx, j, k), expression(leg["object"], k)) for j, leg in enumerate(fx["legs"])
            for k in range(leg["points"])]


def own_points(fx):
    """[(key, expression, shot)]: for a fuse in a sheet's sticker, every point of every leg's thread seen through the
    camera that sticker's figure is read through on every frame of the span: the sheet's plate `shot` (None: the shot in
    the cut there; link() gives it)."""
    if fx.get("sheet") is None:
        return []
    return [(point_key(fx, j, k), expression(leg["object"], k), fx["through"]) for j, leg in enumerate(fx["legs"])
            for k in range(leg["points"])]


def link(fxs):
    """Each fuse in a sheet's sticker (and its aspect.<output> entries) gets `through`: the plate `shot` of the sheet of
    that `name` (None: the shot in the cut). An FxError when no sheet of that name lays a live sticker of its own."""
    from . import framefx as FX
    for fx in fxs:
        if fx["kind"] not in KINDS or fx.get("sheet") is None:
            continue
        sheet = next((s for s in fxs if s["kind"] == "sheet" and s.get("name") == fx["sheet"]), None)
        if sheet is None or sheet.get("objects") is None or sheet.get("clip") is not None:
            raise FX.FxError(f"fx {fx['index']} (fuse): sheet = {fx['sheet']!r}: no sheet of that `name` lays a live "
                             f"sticker of its own (`objects` and no `clip`) for its threads to be seen in")
        for e in [fx, *fx.get("aspect", {}).values()]:
            e["through"] = sheet.get("shot")


# ================================================================================================= timing
def at(leg, t):
    """How far along its run the ember of `leg` is at clip second `t`: a share 0..1 of the run from where it sets off
    (its `span`, eased), None before it sets off."""
    t0, t1 = leg["t"]
    if t < t0:
        return None
    s = 1.0 if t1 <= t0 else min((t - t0) / (t1 - t0), 1.0)
    e = s if leg["ease"] == "linear" else TW.ease(s, leg["ease"])
    u0, u1 = leg["span"]
    return u0 + (u1 - u0) * e


def passed(leg, u):
    """The clip second the ember of `leg` passed the share `u` of its run (its set-off for what lies before its span's
    start): the inverse of `at`."""
    t0, t1 = leg["t"]
    u0, u1 = leg["span"]
    if u1 <= u0 or t1 <= t0:
        return t0
    e = min(max((u - u0) / (u1 - u0), 0.0), 1.0)
    if leg["ease"] == "in":
        s = math.sqrt(e)
    elif leg["ease"] == "out":
        s = 1.0 - math.sqrt(1.0 - e)
    elif leg["ease"] == "inout":
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mid * mid * (3.0 - 2.0 * mid) < e else (lo, mid)
        s = 0.5 * (lo + hi)
    else:
        s = e
    return t0 + s * (t1 - t0)


def still(leg):
    """Whether the ember of `leg` sits in one place (its span one share): it breathes there from `t[0]` to `t[1]`."""
    return leg["span"][1] - leg["span"][0] < 1e-6


def burning(leg, t):
    """Whether the ember of `leg` is on the thread at `t`: from its set-off to its arrival (a still one to `t[1]`)."""
    return leg["t"][0] <= t <= leg["t"][1]


def heat(fx, leg, u, t):
    """(hot 0..1, light) of the share `u` of a leg's run at `t`: how hot (`core`) the lit thread is there, cooling over
    `hot` seconds since the ember passed it, and how bright (the `lit` keys at `t`, full while hot); (0, 0) where the
    ember has not been."""
    e = at(leg, t)
    if e is None or u > e + 1e-9 or u < leg["span"][0] - 1e-9:
        return 0.0, 0.0
    age = t - passed(leg, u)
    hot = 0.0 if fx["hot"] <= 0 else max(0.0, 1.0 - age / fx["hot"])
    lit = max(_fx().strength({"strength": fx["lit"]}, t), 0.0)
    return hot, max(lit, hot)


def arrival(fx, leg, t):
    """0..1: the flare where a moving leg's ember arrives, from its `t[1]` over FLASH seconds (0 for a still one)."""
    if still(leg):
        return 0.0
    age = t - leg["t"][1]
    if age < 0.0 or age > FLASH:
        return 0.0
    return fx["flash"] * (1.0 - age / FLASH) ** 2


def breath(fx, leg, t):
    """The ember's brightness factor at `t`: 1, and for a still one 1 - breath .. 1 + breath, slowly."""
    if not still(leg):
        return 1.0
    return 1.0 + fx["breath"] * math.sin(2.0 * math.pi * BREATH_RATE * (t - leg["t"][0]))


def sparks(fx, j, frame, fps, frame0):
    """The sparks of leg `j` alive on `frame`: [(spawn frame, vx, vy (frame heights a second, y down), life s,
    brightness)], each thrown off the ember on its spawn frame (seeded by the entry, the leg and that frame)."""
    if fx["sparks"] <= 0:
        return []
    out = []
    back = int(math.ceil(SPARK_LIFE[1] * fps))
    for g in range(frame - back, frame + 1):
        rng = np.random.default_rng([int(fx["seed"]), int(fx["index"]), j, int(g) + 1000000])
        lam = fx["sparks"] / fps
        for _ in range(int(rng.poisson(lam))):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            sp = rng.uniform(0.05, 0.22)
            life = rng.uniform(*SPARK_LIFE)
            if (frame - g) / fps <= life:
                out.append((g, sp * math.cos(ang), sp * math.sin(ang) - 0.08, life, rng.uniform(0.5, 1.0)))
    return out
