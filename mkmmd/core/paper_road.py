"""A road of paper for the paper theatre (the library prop `paper_road`, docs/design.md: the library table), bpy-free:
the options, the layout and the scenery's crawl.

The road runs along +Y from `start` to `end` (metres; its origin on the floor at the middle of its width, y 0), `lanes`
lanes of `lane` m: a strip of grey card with paper dashes between the lanes, a kerb and a verge of grass paper each
side. At `end` stands the horizon: a flat of sky card and two rows of cut-paper hills in front of it, and between
the hills and the sky a back cloth (`<name>_backcloth`, one flat colour: a key's ground). A queue of card cars (the
`paper_car` saloon) stands nose to tail where `cars` puts them. Along both verges the scenery (trees, poles, bushes on
sticks, cut from paper) stands on a runner `<name>_scenery` that a hand pulls back toward +Y a step at a time
(`crawl = [[t, metres], ...]`: where the runner is from each t on, a jump on the step held on t), so a car that does not
move is seen not to move."""
import math

import numpy as np

from .paper_car import CarError, _times

ROLES = {"road": "overlay:text:0.2", "line": "surface", "kerb": "surface", "grass": "pine:surface:0.25",
         "sky": "surface", "hill_back": "foam:surface:0.35", "hill_front": "pine:surface:0.1",
         "tree": "pine", "trunk": "gold:text:0.45", "pole": "gold:overlay:0.5", "bush": "pine:foam:0.4",
         "backcloth": "foam", "stick": "gold:overlay:0.62",
         "car1": "iris", "car2": "gold", "car3": "foam", "car4": "rose"}
PAINTS = ("car1", "car2", "car3", "car4")
SCENERY = ("tree", "pole", "bush")
CAR_ROLES = ("glass", "tyre", "hub", "trim", "lamp", "brad", "stripe")      # the queue's other paper, the car's own


def _num(s, key, default, lo, hi):
    v = s.get(key, default)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
        raise CarError(f"paper_road: {key} is {lo:g} .. {hi:g} (got {v!r})")
    return float(v)


def options(slots):
    s = dict(slots or {})
    O = {"start": _num(s, "start", -20.0, -500.0, 0.0), "end": _num(s, "end", 60.0, 1.0, 500.0),
         "lanes": int(_num(s, "lanes", 2, 1, 8)), "lane": _num(s, "lane", 1.7, 0.5, 6.0),
         "verge": _num(s, "verge", 3.0, 0.2, 50.0), "spacing": _num(s, "spacing", 3.5, 0.5, 50.0),
         "horizon": _num(s, "horizon", 9.0, 0.5, 100.0), "width": _num(s, "width", 40.0, 2.0, 500.0),
         "scenery_size": _num(s, "scenery_size", 1.0, 0.1, 3.0),
         "step": _num(s, "step", 12, 0, 60), "step_from": float(s.get("step_from", 0.0)),
         "on": _times(s.get("on"), "on"),
         "seed": int(s.get("seed", 1))}
    O["sky_top"] = _num(s, "sky_top", O["horizon"] - 0.5, O["horizon"] - 0.5, 500.0)   # the sky flat's top edge (z)
    if O["end"] <= O["start"]:
        raise CarError("paper_road: end is past start")
    cars = s.get("cars", [])
    if not isinstance(cars, (list, tuple)) or not all(isinstance(c, (list, tuple)) and len(c) == 2 for c in cars):
        raise CarError(f"paper_road: cars is [[x, y], ...] in the road's frame (got {cars!r})")
    O["cars"] = [(float(x), float(y)) for x, y in cars]
    crawl = s.get("crawl", [])
    ok = isinstance(crawl, (list, tuple)) and all(isinstance(k, (list, tuple)) and len(k) == 2 for k in crawl)
    if not ok or any(b[0] <= a[0] for a, b in zip(crawl, crawl[1:])):
        raise CarError(f"paper_road: crawl is [[t, metres], ...] in time order (got {crawl!r})")
    O["crawl"] = [(float(t), float(m)) for t, m in crawl]
    kinds = s.get("scenery", list(SCENERY))
    if not isinstance(kinds, (list, tuple)) or not kinds or any(k not in SCENERY for k in kinds):
        raise CarError(f"paper_road: scenery is a list of {', '.join(SCENERY)} (got {kinds!r})")
    O["scenery"] = list(kinds)
    return O


def half_width(O):
    return 0.5 * O["lanes"] * O["lane"]


def lane_x(O, k):
    """The middle of lane k (0 the leftmost seen from behind: -x)."""
    return -half_width(O) + (k + 0.5) * O["lane"]


def dashes(O, length=0.8, every=2.4):
    """(x, y0, y1) of the dashes between the lanes."""
    out = []
    for k in range(1, O["lanes"]):
        x = -half_width(O) + k * O["lane"]
        y = O["start"] + 0.5
        while y + length < O["end"]:
            out.append((x, y, y + length))
            y += every
    return out


def scenery(O):
    """The pieces on the verges: (kind, x, y, size), the kinds of `scenery` in turn, along both sides every `spacing`,
    from `start` to the horizon and as far again behind `start` (the runner is pulled back toward +Y)."""
    rng = np.random.default_rng(O["seed"])
    hw = half_width(O)
    out = []
    span = O["end"] - O["start"]
    for side in (-1.0, 1.0):
        y = O["start"] - 0.5 * span
        k = 0
        while y < O["end"] - 1.0:
            kind = O["scenery"][(k + (side > 0)) % len(O["scenery"])]
            x = side * (hw + 0.4 + rng.uniform(0.2, 0.75) * O["verge"])
            if kind == "pole":
                x = side * (hw + 0.6)
            out.append((kind, float(x), float(y), float(rng.uniform(0.85, 1.2)) * O["scenery_size"]))
            y += O["spacing"] * rng.uniform(0.7, 1.2)
            k += 1
    return out


def runner(O, t, arrive=None):
    """The runner's y on the times t: each crawl key's metres from the step held on its t, 0 before the first."""
    t = np.asarray(t, float)
    arrive = arrive or (lambda x: x - 0.5 / 60.0)
    y = np.zeros(t.shape)
    for tk, m in O["crawl"]:
        y[t >= arrive(tk)] = m
    return y


def hills(width, height, seed, n=48, bumps=5):
    """A row of rounded hills (x, z) across `width`, base at z 0, as one outline."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-0.5 * width, 0.5 * width, n)
    ph = rng.uniform(0, 2 * math.pi, 3)
    z = height * (0.62 + 0.22 * np.sin(2 * math.pi * bumps * x / width + ph[0])
                  + 0.12 * np.sin(2 * math.pi * 2.3 * bumps * x / width + ph[1]))
    return np.vstack([np.column_stack([x, z]), [(0.5 * width, 0.0), (-0.5 * width, 0.0)]])[::-1].copy()


def tree(size):
    """A lollipop tree: a round crown (x, z) on its trunk (x, z), 2.4 m at size 1."""
    a = 2 * np.pi * np.arange(36) / 36
    r = 0.75 * size * (1 + 0.06 * np.sin(5 * a))
    crown = np.column_stack([r * np.cos(a), 1.6 * size + r * np.sin(a)])
    trunk = np.array([(-0.09, 0.0), (0.09, 0.0), (0.07, 1.1), (-0.07, 1.1)]) * [size, size]
    return crown, trunk


def pole(size):
    """A telegraph pole (x, z) with its cross-arm, 3.4 m at size 1."""
    s = size
    return np.array([(-0.06, 0.0), (0.06, 0.0), (0.05, 2.9), (0.45, 2.9), (0.45, 3.0), (0.05, 3.0), (0.045, 3.4),
                     (-0.045, 3.4), (-0.05, 3.0), (-0.45, 3.0), (-0.45, 2.9), (-0.05, 2.9)]) * s


def bush(size):
    a = np.linspace(0, math.pi, 25)
    r = 0.55 * size * (1 + 0.1 * np.sin(6 * a))
    return np.column_stack([1.4 * r * np.cos(a), 0.8 * r * np.sin(a)])[::-1].copy()


def card(name, O, roles):
    hw = half_width(O)
    return {"size": [2 * hw + 2 * O["verge"], O["end"] - O["start"], O["horizon"]], "origin": "floor_center",
            "front": "-Y", "slots": dict(roles),
            "use": {"look": [{"name": "horizon", "point": [0.0, O["end"], 1.0]}],
                    "anchor": [{"name": f"lane{k}", "point": [round(lane_x(O, k), 4), 0.0, 0.0]}
                               for k in range(O["lanes"])]},
            "road": {"half_width": hw, "start": O["start"], "end": O["end"], "lanes": O["lanes"], "lane": O["lane"],
                     "cars": [list(c) for c in O["cars"]],
                     "objects": {k: f"{name}_{k}" for k in ("road", "queue", "scenery", "horizon", "backcloth")}}}
