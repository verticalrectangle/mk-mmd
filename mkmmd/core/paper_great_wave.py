"""A great wave of cut paper in the manner of the old woodcuts (the library prop `paper_great_wave`, docs/design.md: the
library table), bpy-free: the options, the flats as drawn (before the scissors: mkmmd/blender/library/props/
paper_great_wave_parts.py cuts them), the motion and the card.

Layered flats facing -Y in the x-z plane, the root at the middle of its foot on the water (z = 0): the body (a tall
wave whose crest line climbs from the left as a line on a chart climbs, step by step with dips, to a peak right of the
middle, where it hooks over to the right into a lip with a hollow under it), bands of lighter paper glued on it
echoing the crest line and the hollow, a fringe of foam claws along the crest, the lip's leading edge cut into separate
claws of foam that reach out and curl over, a drop flung off each claw's tip, and the curl: a second lip hinged along X
at the peak that stands up out of the crest, folds back behind it out of sight, or turns forward over the front (`curl`,
degrees) far enough to come down over a camera in front of it, its far edge cut into claws the same way."""
import itertools
import math

import numpy as np

DEFAULTS = {"width": 11.0, "height": 4.6, "peak": 0.18, "reach": 8.0, "reach2": 0.0, "lip_width": 7.0, "rise": [],
            "curl": [], "curl2": [], "lean": [], "facing": 1.0, "claws": 7, "fringe": 1.0,
            "step": 12.0, "step_from": 0.0, "seed": 1}
ROLES = {"body": "pine:text:0.25", "band": "pine", "band2": "foam", "claw": "surface", "lip": "pine:text:0.25",
         "inside": "pine:text:0.45", "edge": "overlay"}
ROLE_DOCS = {"body": "the wave's body (and the curl's front)", "band": "the darker bands echoing the crest line",
             "band2": "the lighter bands", "claw": "the foam: claws along the crest and the lip, the drops",
             "lip": "the curl's front (a flat key colour lets footage burn through what comes over a lens)",
             "inside": "the curl's underside (the hollow, seen from under it)", "edge": "the card's cut edge"}
MATS = ("body", "band", "band2", "claw", "lip", "inside", "edge")
MI = {k: i for i, k in enumerate(MATS)}

BURY = 1.5                      # the body reaches this far under the water (a risen wave never shows its foot)
CARD = 0.008                    # the body's card
LAYER = 0.012                   # each glued layer this much nearer the front than the one under it
CHART = 12                      # the chart line's segments from the left edge to the peak
DIPS = (3, 7, 10)               # segments that go down (a chart's dips)
CLAW = {"depth": 0.42, "band": 0.16, "pitch": 0.34, "hook": 0.07}   # the claws' fringe: how far the fingers hang in,
#                                 the solid band along the edge, a finger's width, how far its tip hooks back
CLAWS = {"root": 0.35, "width": 0.7, "length": (2.2, 3.0), "curl": 100.0, "drop": 0.25}
#                                 the claws at a leading edge, by the pitch between them: how far a finger's root reaches
#                                 back inside the edge (by its width), its width at the root (a gap between neighbours),
#                                 its length (shortest, longest), how far it curls over (degrees), its drop's radius
STEP = 0.02                     # drawn outlines' point spacing


class WaveError(ValueError):
    pass


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not lo <= v <= hi:
        raise WaveError(f"paper_great_wave: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _keys(v, what):
    if not isinstance(v, (list, tuple)) or not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in v):
        raise WaveError(f"paper_great_wave: {what} = {v!r}: keys [[t, value], ...] in clip seconds")
    ks = [(_num(t, what), _num(x, what)) for t, x in v]
    if any(b[0] <= a[0] for a, b in itertools.pairwise(ks)):
        raise WaveError(f"paper_great_wave: {what}: the keys' times rise")
    return ks


def options(slots):
    s = dict(slots or {})
    O = {"width": _num(s.get("width", DEFAULTS["width"]), "width", 2.0, 100.0),
         "height": _num(s.get("height", DEFAULTS["height"]), "height", 0.5, 50.0),
         "peak": _num(s.get("peak", DEFAULTS["peak"]), "peak", -0.3, 0.35),
         "reach": _num(s.get("reach", DEFAULTS["reach"]), "reach", 0.5, 50.0),
         "reach2": _num(s.get("reach2", DEFAULTS["reach2"]), "reach2", 0.0, 50.0),
         "curl2": _keys(s.get("curl2", DEFAULTS["curl2"]), "curl2"),
         "lean": _keys(s.get("lean", DEFAULTS["lean"]), "lean"),
         "facing": math.copysign(1.0, _num(s.get("facing", DEFAULTS["facing"]), "facing", -1.0, 1.0) or 1.0),
         "lip_width": _num(s.get("lip_width", DEFAULTS["lip_width"]), "lip_width", 0.5, 100.0),
         "rise": _keys(s.get("rise", DEFAULTS["rise"]), "rise"),
         "curl": _keys(s.get("curl", DEFAULTS["curl"]), "curl"),
         "step": _num(s.get("step", DEFAULTS["step"]), "step", 0.0, 240.0),
         "step_from": _num(s.get("step_from", DEFAULTS["step_from"]), "step_from"),
         "claws": int(_num(s.get("claws", DEFAULTS["claws"]), "claws", 3, 16)),
         "fringe": _num(s.get("fringe", DEFAULTS["fringe"]), "fringe", 0.1, 1.0),
         "seed": int(_num(s.get("seed", DEFAULTS["seed"]), "seed"))}
    return O


# ===================================================================================================================
# drawings (x across, z up, the wave's own frame)
# ===================================================================================================================
def _ccw(P):
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return P if area > 0.0 else P[::-1].copy()


def _catmull(P, step=STEP):
    """A Catmull-Rom curve through the points P (n, 2), sampled about every `step`."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1:])
    return np.vstack(out)


def _resample(P, step=STEP):
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    s = np.linspace(0.0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.column_stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])])


def chart(O):
    """The crest line as a chart's line: (CHART + 1, 2) points from the left edge up to the peak, each segment straight,
    climbing on the whole with a few dips."""
    W, H = O["width"], O["height"]
    x0, xp = -0.5 * W, O["peak"] * W
    rng = np.random.default_rng(O["seed"])
    rise = np.where(np.isin(np.arange(CHART), DIPS), -0.45, 1.0) * rng.uniform(0.7, 1.3, CHART)
    z = np.r_[0.0, np.cumsum(rise)]
    z = 0.22 * H + (H - 0.22 * H) * (z - z[0]) / (z[-1] - z[0])
    x = x0 + (xp - x0) * (np.arange(CHART + 1) + 0.25 * rng.uniform(-1, 1, CHART + 1) * (np.arange(CHART + 1) > 0)
                         * (np.arange(CHART + 1) < CHART)) / CHART
    return np.column_stack([x, z])


def lip_points(O):
    """The lip from the peak over to its tip and back under it into the hollow (the drawn points, before the curve)."""
    H, xp, s = O["height"], O["peak"] * O["width"], O["height"] / 4.6
    return np.array([[xp, H], [xp + 0.8 * s, H + 0.2 * s], [xp + 1.7 * s, H + 0.05 * s], [xp + 2.4 * s, H - 0.5 * s],
                     [xp + 2.6 * s, H - 1.2 * s], [xp + 2.3 * s, H - 1.55 * s], [xp + 1.9 * s, H - 1.35 * s],
                     [xp + 1.6 * s, H - 1.0 * s]])


def hollow_points(O):
    """From under the lip down the wave's face to its right edge at the water."""
    H, W, xp, s = O["height"], O["width"], O["peak"] * O["width"], O["height"] / 4.6
    return np.array([[xp + 1.6 * s, H - 1.0 * s], [xp + 1.2 * s, H - 1.3 * s], [xp + 1.05 * s, H - 2.0 * s],
                     [xp + 1.3 * s, H - 2.8 * s], [xp + 2.1 * s, H - 3.5 * s], [0.5 * W - 0.4, 0.55 * s],
                     [0.5 * W, 0.35 * s]])


def body_outline(O):
    """The body's outline (counter-clockwise): the chart line up to the peak, the lip, the hollow, the foot."""
    W = O["width"]
    C = _resample(chart(O))
    lip = _catmull(lip_points(O))
    hol = _catmull(hollow_points(O))
    top = np.vstack([C, lip[1:], hol[1:]])
    P = np.vstack([[[-0.5 * W, -BURY]], top, [[0.5 * W, -BURY]]])
    return _ccw(P)


def crest_path(O):
    """The edge the foam fringe hangs from: the chart line's last third and the lip's top (its leading edge has
    claws of its own: `lip_edge`)."""
    C = _resample(chart(O))
    lip = _catmull(lip_points(O)[:3])
    n = len(C)
    return np.vstack([C[int(0.55 * n):], lip[1:]])


def lip_edge(O):
    """The lip's leading edge, from its top over its front to its tip (the way the claws curl)."""
    return _catmull(lip_points(O)[2:6])


def claws(path, n, spread=False):
    """`n` separate claws of foam on a leading edge `path` (m, 2): fingers reaching out of it to the left of the path's
    direction, a gap between neighbours, each tapering to a point and curling over `CLAWS["curl"]` degrees toward the
    path's way (`spread`: away from the edge's middle, as a hand's fingers spread), and a drop flung off each tip.
    ([outline (k, 2) counter-clockwise, ...], [(x, z, radius), ...])."""
    P = _resample(np.asarray(path, float), STEP)
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    pitch = d[-1] / n
    w0 = CLAWS["width"] * pitch
    lo, hi = CLAWS["length"]
    u = np.linspace(0.0, 1.0, 25)
    fingers, flung = [], []
    for k in range(n):
        c = (k + 0.5) * pitch
        b = np.array([np.interp(c, d, P[:, 0]), np.interp(c, d, P[:, 1])])
        t = np.array([np.interp(c, d, T[:, 0]), np.interp(c, d, T[:, 1])])
        t /= np.linalg.norm(t)
        out = np.array([-t[1], t[0]])
        way = (2.0 * c / d[-1] - 1.0) * 0.8 if spread else 1.0     # spread: the middle ones straight, the outer ones
        length = pitch * (lo + (hi - lo) * ((0.618 * k + 0.31) % 1.0))   # curling out, away from their neighbours
        a = math.radians(CLAWS["curl"]) * u ** 1.6
        D = np.cos(a)[:, None] * out + (way * np.sin(a))[:, None] * t
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        mid = b - out * CLAWS["root"] * w0 + np.vstack([[0.0, 0.0], np.cumsum(D[:-1], axis=0) * length / (len(u) - 1)])
        half = (0.5 * w0 * (1.0 - u) ** 0.9)[:, None]
        side = np.column_stack([-D[:, 1], D[:, 0]])
        fingers.append(_ccw(np.vstack([mid - side * half, (mid + side * half)[-2::-1]])))
        r = CLAWS["drop"] * w0
        fling = D[-1] + 3.0 * out                    # flung off the tip and out, clear of the next claw
        tip = mid[-1] + fling / np.linalg.norm(fling) * (r + 0.3 * w0)
        flung.append((float(tip[0]), float(tip[1]), float(r)))
    return fingers, flung


def fringe(path, side, O, depth=None):
    """A fringe of claws along `path` (n, 2): a solid band `band` wide inside it (on the `side`: +1 the left of the
    path's direction, -1 the right) and fingers hanging `depth` further in, each tip hooked back along the path; the
    band and the fingers' depth scaled by the card's `fringe` (1: as drawn, less: a thinner fringe)."""
    k = O.get("fringe", 1.0)
    d = k * (CLAW["depth"] * O["height"] / 4.6 if depth is None else depth)
    sc = O["height"] / 4.6
    b, p, hook = k * CLAW["band"] * sc, CLAW["pitch"] * sc, CLAW["hook"] * sc
    P = _resample(np.asarray(path, float), STEP)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = side * np.column_stack([-T[:, 1], T[:, 0]])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    ph = np.mod(s / p, 1.0)
    finger = np.clip(1.0 - np.abs(2.0 * ph / 0.7 - 1.0), 0.0, 1.0) ** 1.4 * (ph < 0.7)   # a pointed finger, a gap
    taper = np.clip(s / (2 * p), 0.0, 1.0) * np.clip((s[-1] - s) / (2 * p), 0.0, 1.0)
    inner = P + N * (b + d * finger * taper)[:, None] - T * (hook * finger ** 3 * taper)[:, None]
    return _ccw(np.vstack([P, inner[::-1]]))


def bands(O):
    """[(role, path (n, 2), width)]: bands glued on the body echoing the chart line (lower down, shorter) and the
    hollow under the lip."""
    C = _resample(chart(O))
    s = O["height"] / 4.6
    out = []
    for k, (drop, w, role) in enumerate(((0.55, 0.10, "band2"), (1.05, 0.16, "band"), (1.6, 0.09, "band2"),
                                         (2.2, 0.14, "band"))):
        n = len(C)
        seg = C[int(0.06 * k * n):int((0.97 - 0.05 * k) * n)] - [0.0, drop * s]
        out.append((role, seg, w * s))
    H = _catmull(hollow_points(O))[3:-12]
    for k, (off, w, role) in enumerate(((0.28, 0.09, "band2"), (0.6, 0.13, "band"))):
        out.append((role, H + [-off * s, -0.12 * s * (k + 1)], w * s))
    return out


def drops(O):
    """Foam drops flung off the tips of the lip's claws: [(x, z, radius)]."""
    return claws(lip_edge(O), O["claws"])[1]


def _lip_top(x, tw, L):
    return L - 0.2 * np.abs(np.sin(math.pi * x / 1.6)) ** 0.7 - 0.35 * (np.abs(x) / tw) ** 2


def tongue(w0, w1, L, swells):
    """A tongue of card hinged along its bottom edge (z = 0, `w0` wide about x = 0), `L` long, `w1` wide at its far
    edge, its sides bowed out; its far edge rounded over in swells, or straight (where the tip is hinged on)
    (counter-clockwise)."""
    a, b = 0.5 * w0, 0.5 * w1

    def half(z):
        return a + (b - a) * (z / L) ** 1.5 + 0.06 * a * np.sin(math.pi * z / L)
    zc = float(_lip_top(b, b, L)) if swells else L
    z = np.linspace(0.0, zc, max(8, int(zc / (4 * STEP))))
    right = np.column_stack([half(z), z])
    right[-1] = [b, zc]
    left = right[::-1] * [-1.0, 1.0]
    if not swells:
        return _ccw(np.vstack([right, left]))
    x = np.linspace(b, -b, max(8, int(2 * b / STEP)))
    top = np.column_stack([x, _lip_top(x, b, L)])
    return _ccw(np.vstack([right[:-1], top, left[1:-1]]))


def tongue_edge(w1, L, swells):
    """A tongue's far edge as drawn, left to right (n, 2)."""
    b = 0.5 * w1
    x = np.linspace(-b, b, max(8, int(2 * b / STEP)))
    return np.column_stack([x, _lip_top(x, b, L) if swells else np.full(len(x), L)])


def lips(O):
    """The curl's panels: [(name, outline (x, z) in its hinge's frame, its far edge (x, z) left to right, clawed)], the
    lip hinged at the crest and, with `reach2`, its tip hinged on the lip's far edge."""
    W = O["lip_width"]
    if O["reach2"] <= 0.0:
        return [("lip", tongue(W, 0.7 * W, O["reach"], True), tongue_edge(0.7 * W, O["reach"], True), True)]
    return [("lip", tongue(W, 0.85 * W, O["reach"], False), tongue_edge(0.85 * W, O["reach"], False), False),
            ("tip", tongue(0.85 * W, 0.7 * W, O["reach2"], True), tongue_edge(0.7 * W, O["reach2"], True), True)]


def lip_hinge(O):
    """Where the curl's hinge runs (x middle, z) in the wave's frame: under the peak, a little below the crest."""
    return O["peak"] * O["width"] - 0.6 * O["height"] / 4.6, O["height"] - 0.35 * O["height"] / 4.6


# ===================================================================================================================
# motion
# ===================================================================================================================
def eased(ks, t, default=0.0):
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


HIDDEN = -100.0                 # the curl folded back further than this (degrees) is put away (out of sight)


def motion(O, times):
    """{"rise": z (n,), "curl": radians (n,), "curl2": radians (n,), "lean": radians (n,), "away": 0/1 (n,)}: the whole
    wave's height over the water, its lean about X at its foot (positive: toward the front, -Y), the lip's turn about X (positive: over toward the front, -Y), its tip's fold on it (the same way) and
    whether the curl is put away (folded back past `HIDDEN`: behind the body, where its low right side would show it)."""
    deg = eased(O["curl"], times, -170.0)
    return {"rise": eased(O["rise"], times), "curl": np.radians(deg), "curl2": np.radians(eased(O["curl2"], times)),
            "lean": np.radians(eased(O["lean"], times)), "away": (deg < HIDDEN).astype(float)}


def objects(name):
    return {"wave": f"{name}_wave", "body": f"{name}_body", "lip": f"{name}_lip", "tip": f"{name}_tip"}


def card(name, O, roles):
    r5 = lambda v: round(float(v), 5)
    W, H = O["width"], O["height"]
    hx, hz = lip_hinge(O)
    hx *= O["facing"]
    ob = objects(name)
    lo = [-0.5 * W, -O["reach"] - O["reach2"], -BURY]
    hi = [0.5 * W, O["reach"] + O["reach2"], H + O["reach"] + O["reach2"]]
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles),
            "use": {"look": [{"name": "peak", "point": [r5(O["facing"] * O["peak"] * W), 0.0, r5(H)],
                              "object": ob["wave"]},
                             {"name": "hinge", "point": [r5(hx), 0.0, r5(hz)], "object": ob["lip"]}],
                    "anchor": [{"name": "crest", "point": [r5(O["facing"] * O["peak"] * W), 0.0, r5(H)],
                                "dir": [0.0, 0.0, 1.0],
                                "object": ob["wave"]}]},
            "wave": {"width": W, "height": H, "reach": O["reach"], "reach2": O["reach2"], "rise": [list(k) for k in O["rise"]],
                     "curl": [list(k) for k in O["curl"]], "curl2": [list(k) for k in O["curl2"]], "chart": [[r5(O["facing"] * x), r5(z)] for x, z in chart(O)],
                     "facing": O["facing"],
                     "objects": ob}}
