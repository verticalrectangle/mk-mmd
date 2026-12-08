"""A school of flying fish cut from paper in the outline of a mouse pointer (the library prop `paper_pointer_fish`,
docs/design.md: the library table), bpy-free: the options, the outline as drawn, the leaps and the card.

Each fish is an arrow pointer (the arrowhead its body and fins, the notched stem its tail) cut from white card on a
darker card a little larger (its outline), with an eye, flying nose first in the x-z plane (seen from -Y). Waiting, a
fish lies under the water (z < 0) at its spot; on each of its leaps it breaks the water ON the leap's time and flies
an arc `run` metres along X and `height` high, nose along its path, back under in `time` seconds. The leaps are dealt
to the fish in turn."""
import math

import numpy as np

DEFAULTS = {"count": 6, "leaps": [], "spots": [], "run": 1.1, "height": 0.6, "time": 0.55, "size": 0.26, "dir": 1.0,
            "step": 12.0, "step_from": 0.0, "under": 0.45}
ROLES = {"body": "surface", "rim": "text", "eye": "text"}
ROLE_DOCS = {"body": "the pointer's white card", "rim": "the darker card behind it (its outline)", "eye": "the eye"}
MATS = ("body", "rim", "eye")
MI = {k: i for i, k in enumerate(MATS)}

# the arrow pointer as drawn on a screen (pixels, y down, its tip at the origin): the left edge, the notch, the stem,
# the right wing
POINTER = ((0.0, 0.0), (0.0, 16.0), (4.0, 12.2), (7.2, 18.6), (9.7, 17.5), (6.6, 11.3), (11.6, 11.3))
RIM = 0.10                      # the outline card's margin round the white card, a share of the size... in size units
CARD = 0.003
EYE = (0.10, 0.045)             # the eye: back from the nose along the body, its radius (shares of the size)


class FishError(ValueError):
    pass


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not lo <= v <= hi:
        raise FishError(f"paper_pointer_fish: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def options(slots):
    s = dict(slots or {})
    O = {k: _num(s.get(k, DEFAULTS[k]), k, lo) for k, lo in (("run", 0.0), ("height", 0.0), ("time", 0.05),
                                                              ("size", 0.01), ("step", 0.0), ("under", 0.0))}
    O["step_from"] = _num(s.get("step_from", 0.0), "step_from")
    O["count"] = int(_num(s.get("count", DEFAULTS["count"]), "count", 1, 64))
    d = _num(s.get("dir", 1.0), "dir", -1.0, 1.0)
    if d == 0.0:
        raise FishError("paper_pointer_fish: dir is 1 (they fly toward +X) or -1")
    O["dir"] = math.copysign(1.0, d)
    leaps = s.get("leaps", [])
    if not isinstance(leaps, (list, tuple)):
        raise FishError(f"paper_pointer_fish: leaps = {leaps!r}: clip seconds, rising")
    O["leaps"] = [_num(t, "leaps") for t in leaps]
    if any(b <= a for a, b in zip(O["leaps"], O["leaps"][1:])):
        raise FishError("paper_pointer_fish: leaps rise")
    spots = s.get("spots", [])
    if not isinstance(spots, (list, tuple)) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in spots):
        raise FishError(f"paper_pointer_fish: spots = {spots!r}: [[x, y], ...] where each fish leaps from")
    O["spots"] = [(_num(x, "spots"), _num(y, "spots")) for x, y in spots] or \
        [(-1.2 + 0.55 * (k % 5), -0.5 if k % 2 == 0 else -0.85) for k in range(O["count"])]
    return O


def outline(size):
    """The pointer as cut (counter-clockwise (n, 2) of (x, z)), `size` metres from its nose to the end of its tail, its
    nose at the origin pointing +X, the tail behind it along -X (the screen's arrow turned so its middle line is level)."""
    P = np.array(POINTER, float) * [1.0, -1.0]
    tail = 0.5 * (P[3] + P[4])
    a = math.atan2(tail[1], tail[0])
    c, s = math.cos(math.pi - a), math.sin(math.pi - a)
    R = np.array([[c, -s], [s, c]])
    Q = P @ R.T
    Q *= size / np.linalg.norm(R @ tail)
    x, z = Q[:, 0], Q[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))
    return Q if area > 0 else Q[::-1].copy()


def deal(O):
    """[[leap times], ...] for each fish: the leaps dealt in turn."""
    out = [[] for _ in range(O["count"])]
    for i, t in enumerate(O["leaps"]):
        out[i % O["count"]].append(t)
    return out


def motion(O, k, times):
    """Fish k's (x, z, pitch radians) at clip seconds `times`, in the prop's frame: under the water at its spot, then on
    each leap an arc from its spot, breaking the water ON the leap's time."""
    t = np.asarray(times, float)
    sx, _sy = O["spots"][k % len(O["spots"])]
    x = np.full(t.shape, sx - 0.5 * O["dir"] * O["run"])
    z = np.full(t.shape, -O["under"])
    pitch = np.full(t.shape, -0.6)
    for t0 in deal(O)[k]:
        u = (t - t0) / O["time"]
        on = (u >= 0.0) & (u <= 1.0)
        x = np.where(on, sx + O["dir"] * O["run"] * (u - 0.5), x)
        z = np.where(on, 4.0 * O["height"] * u * (1.0 - u), z)
        slope = 4.0 * O["height"] * (1.0 - 2.0 * u) / (O["dir"] * O["run"])
        pitch = np.where(on, np.arctan(slope), pitch)
        after = (u > 1.0) & (u < 1.6)                  # gone under, it slips back to its spot
        x = np.where(after, sx + 0.5 * O["dir"] * O["run"], x)
    return x, z, pitch


def objects(name, O):
    return {f"fish{k + 1}": f"{name}_fish{k + 1}" for k in range(O["count"])}


def card(name, O, roles):
    r5 = lambda v: round(float(v), 5)
    xs = [p[0] for p in O["spots"]]
    ys = [p[1] for p in O["spots"]]
    lo = [min(xs) - O["run"], min(ys) - 0.01, -O["under"] - O["size"]]
    hi = [max(xs) + O["run"], max(ys) + 0.01, O["height"] + O["size"]]
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles), "use": {},
            "fish": {"count": O["count"], "leaps": deal(O), "spots": [list(p) for p in O["spots"]],
                     "objects": objects(name, O)}}
