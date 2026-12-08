"""A dial gauge cut from card (the library prop `paper_gauge`, docs/design.md: the library table), bpy-free: the
options, the outlines as drawn (mkmmd/blender/library/props/paper_car_parts.py cuts them) and the needle's motion.

No letters and no digits: a round face, a rim, ticks, a red zone at the empty end, a stop pin past it, a picture of
what it measures (`icon`: "pump", a fuel pump with its hose and nozzle) and a needle on a brad. Its face is in the x-z
plane looking at -Y, the origin at the needle's pivot (the face's middle), `size` m across. The needle stands at
`level` 1 (full) at `sweep` degrees right of straight up and at 0 (empty) as far left of it, on the pin; `level` is
keyed `[[t, v], ...]`, eased from key to key, held `step` poses a second; a fall that reaches 0 knocks the needle
against the pin: it bounces back `bounce` degrees and settles over three steps."""
import math

import numpy as np

from . import paper_car as PC

MATS = ("face", "rim", "tick", "zone", "picture", "needle", "pin", "brad")
MI = {k: i for i, k in enumerate(MATS)}
ROLES = {"face": "surface", "rim": "love:text:0.25", "tick": "text", "zone": "love", "picture": "text",
         "needle": "love", "pin": "gold", "brad": "gold"}
WHAT = {"face": "the dial's face", "rim": "the rim round it", "tick": "the ticks", "zone": "the zone at empty",
        "picture": "the picture of what it measures", "needle": "the needle", "pin": "the stop pin", "brad": "the pivot"}
ICONS = ("pump",)
TICKS = 5


def options(slots):
    s = dict(slots or {})
    icon = s.get("icon", "pump")
    if icon not in ICONS:
        raise PC.CarError(f"paper_gauge: icon is one of {', '.join(ICONS)} (got {icon!r})")
    size = s.get("size", 0.16)
    sweep = s.get("sweep", 55.0)
    bounce = s.get("bounce", 7.0)
    for k, v, lo, hi in (("size", size, 0.02, 2.0), ("sweep", sweep, 10.0, 80.0), ("bounce", bounce, 0.0, 30.0)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
            raise PC.CarError(f"paper_gauge: {k} is {lo:g} .. {hi:g} (got {v!r})")
    step = s.get("step", 12)
    if not isinstance(step, (int, float)) or isinstance(step, bool) or step < 0:
        raise PC.CarError(f"paper_gauge: step is poses a second, 0 or more (got {step!r})")
    return {"icon": icon, "size": float(size), "sweep": float(sweep), "bounce": float(bounce),
            "level": PC.keys(s.get("level", [[0.0, 1.0]]), "level", 0.0, 1.0), "step": float(step),
            "step_from": float(s.get("step_from", 0.0)), "on": PC._times(s.get("on"), "on")}


def angle(O, level):
    """The needle's angle (degrees, positive to the right of straight up, as seen from the front) at `level`."""
    return O["sweep"] * (2.0 * np.asarray(level, float) - 1.0)


def needle(O, t, arrive=None):
    """The needle's angle on the times t (the steps they show): the keys eased, the pin's knock where a key at 0 is
    reached from above (back `bounce` on the step held on it, then a third of it, then still)."""
    t = np.asarray(t, float)
    arrive = arrive or (lambda x: x - PC.EARLY)
    K = [(arrive(a), v) for a, v in O["level"]]
    a = angle(O, PC.eased(K, t, K[0][1] if K else 1.0))
    per = 1.0 / max(O["step"], 1.0)
    for (t0, v0), (t1, v1) in zip(K, K[1:]):
        if v1 == 0.0 and v0 > 0.0:
            for k, share in enumerate((1.0, 0.35)):
                m = (t >= t1 + k * per) & (t < t1 + (k + 1) * per)
                a[m] += O["bounce"] * share
    return a


# ------------------------------------------------------------------------------------------------------- outlines
# (x, z) in the face's plane, the pivot at the origin; r = size / 2.

def face(O, n=64):
    r = 0.5 * O["size"]
    a = 2 * np.pi * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def ring(O, inner=0.86, n=64):
    """The rim: the band between `inner` of the radius and the edge, as (outer, hole)."""
    r = 0.5 * O["size"]
    a = 2 * np.pi * np.arange(n) / n
    u = np.stack([np.cos(a), np.sin(a)], 1)
    return r * 1.06 * u, r * inner * u


def _arc_band(r0, r1, a0, a1, n=24):
    """A band between radii r0 < r1 from angle a0 to a1 (degrees from straight up, positive to the right)."""
    a = np.radians(np.linspace(a0, a1, n))
    outer = np.stack([r1 * np.sin(a), r1 * np.cos(a)], 1)
    inner = np.stack([r0 * np.sin(a), r0 * np.cos(a)], 1)[::-1]
    return np.vstack([outer, inner])


def zone(O):
    r = 0.5 * O["size"]
    return _arc_band(0.62 * r, 0.80 * r, -O["sweep"] - 2.0, -O["sweep"] + 0.3 * O["sweep"])


def ticks(O):
    """Short bars across the dial's arc, the ends longer."""
    r = 0.5 * O["size"]
    out = []
    for k in range(TICKS):
        a = -O["sweep"] + 2 * O["sweep"] * k / (TICKS - 1)
        r0 = (0.58 if k in (0, TICKS - 1) else 0.66) * r
        w = 1.6 if k in (0, TICKS - 1) else 1.1
        out.append(_arc_band(r0, 0.80 * r, a - w, a + w, n=3))
    return out


def pin(O):
    """The stop pin's place (x, z): just past empty."""
    r = 0.5 * O["size"]
    a = math.radians(-O["sweep"] - 9.0)
    return (0.70 * r * math.sin(a), 0.70 * r * math.cos(a)), 0.045 * r


def needle_outline(O):
    """The needle pointing straight up from the pivot: a tapered blade with a round tail."""
    r = 0.5 * O["size"]
    L, w = 0.76 * r, 0.06 * r
    tail = [(w * 1.4 * math.cos(a), -w * 1.4 * math.sin(a) - 0.05 * r) for a in np.radians(np.linspace(0, 180, 9))]
    return np.array([(w * 0.25, L), (-w * 0.25, L), (-w, 0.0)] + tail[::-1][1:-1] + [(w, 0.0)], float)


def pump(O):
    """The picture of a fuel pump, below the pivot: its body with a window (outline, hole), the hose and the nozzle
    (outline)."""
    r = 0.5 * O["size"]
    s = 0.30 * r
    cx, cz = -0.10 * r, -0.50 * r
    body = np.array([(cx - 0.45 * s, cz - 0.6 * s), (cx + 0.45 * s, cz - 0.6 * s), (cx + 0.45 * s, cz + 0.6 * s),
                     (cx - 0.45 * s, cz + 0.6 * s)])
    window = np.array([(cx - 0.28 * s, cz + 0.12 * s), (cx + 0.28 * s, cz + 0.12 * s), (cx + 0.28 * s, cz + 0.42 * s),
                       (cx - 0.28 * s, cz + 0.42 * s)])
    a = np.radians(np.linspace(180, 0, 10))
    hx, hz = cx + 0.45 * s + 0.22 * s, cz + 0.30 * s
    outer = np.stack([hx + 0.22 * s * np.cos(a) * 1.0, hz + 0.40 * s * np.sin(a)], 1)
    inner = np.stack([hx + 0.12 * s * np.cos(a), hz + 0.30 * s * np.sin(a)], 1)[::-1]
    hose = np.vstack([outer, [(hx + 0.22 * s, cz - 0.25 * s), (hx + 0.12 * s, cz - 0.25 * s)], inner])
    return body, window, hose
