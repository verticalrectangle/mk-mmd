"""A small flat token of cut paper held up between finger and thumb (`card = "library:paper_token"`; docs/design.md:
Props), numpy only: the options, the outline, when it is seen and where it is, the card. The meshes are
mkmmd/blender/library/props/paper_toy_parts.py, the Blender side paper_toy.py there; the step grid is
mkmmd.core.paper_toy.Grid, the hold the cup's (mkmmd.core.paper_cup.place).

The token is `shape` (now "heart") of `paper` paper `size` m across, on a card of `rim` paper cut RIM wider round it
(the die-cut's pale rim), curled a little across (`curl`), its face toward -Y. Its frame: the origin at the pinch, the
point where finger and thumb hold it; the token stands above it, its point down in the fingers.

  * `show` [[from, to], ...]: clip seconds it is seen; outside them it is hidden (in her closed fist), on the steps;
  * `hold` [[from, to], ...] and `held` ([dx, dy, dz] or keys [[t, dx, dy, dz], ...]): as the cup's: inside a hold
    window it is `held` from its place. Her hand rides `<name>_token`: `use.anchor` `pinch` (where finger and thumb
    meet), `wrist_L` / `wrist_R` (where that hand's wrist goes for the pinch, fingers up toward it)."""
import math

import numpy as np

from . import paper_cup as PU
from . import paper_toy as PY

SHAPES = ("heart",)
RIM = 0.0025                   # the pale card shows this far round the token
PAPER = 0.0006                 # the token's paper
CARD = 0.0008                  # the rim's card behind it
TIP = 0.003                    # its point sits this far down in the pinch
ROLES = {"paper": "love", "rim": "surface"}
MATS = tuple(ROLES)
# where a wrist goes for the pinch (the token's frame): under it, out to that hand's side and toward her
WRISTS = {"wrist_L": (0.067, 0.037, -0.081), "wrist_R": (-0.067, 0.037, -0.081)}
TOKEN = {"shape": "heart", "size": 0.034, "curl": 0.0015, "show": None, "hold": (), "held": ((0.0, 0.0, 0.0, 0.0),),
         "step": 0.0, "step_from": 0.0, "on": (), "seed": 1}


def _windows(v, what):
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in v):
        raise PY.ToyError(f"{what} = {v!r}: [[from, to], ...] clip seconds")
    ws = tuple((PY.number(a, what), PY.number(b, what)) for a, b in v)
    if any(b <= a for a, b in ws) or any(c[0] < p[1] for p, c in zip(ws, ws[1:])):
        raise PY.ToyError(f"{what} = {v!r}: each window's `to` after its `from`, the windows rising")
    return ws


def options(slots):
    """The token's own slots (TOKEN) checked and filled; colour slots are left to the builder."""
    o = dict(TOKEN)
    w = "paper_token"
    if "shape" in slots:
        if slots["shape"] not in SHAPES:
            raise PY.ToyError(f"{w}: shape = {slots['shape']!r}: one of {list(SHAPES)}")
        o["shape"] = slots["shape"]
    if "size" in slots:
        o["size"] = PY.number(slots["size"], f"{w}: size", 0.005, 0.5)
    if "curl" in slots:
        o["curl"] = PY.number(slots["curl"], f"{w}: curl", 0.0, 0.05)
    if slots.get("show") is not None:
        o["show"] = _windows(slots["show"], f"{w}: show")
    if "hold" in slots:
        o["hold"] = _windows(slots["hold"], f"{w}: hold")
    if "held" in slots:
        hv = slots["held"]
        if isinstance(hv, (list, tuple)) and len(hv) == 3 and all(isinstance(c, (int, float)) for c in hv):
            o["held"] = ((0.0,) + tuple(PY.number(c, f"{w}: held") for c in hv),)
        else:
            o["held"] = PY.keys(hv, f"{w}: held", -2.0, 2.0, width=4)
    return PY.grid_options(o, slots, w)


def outline(o):
    """The token's outline (x, z) in its frame: its point TIP under the pinch."""
    t = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False)
    x = 16.0 * np.sin(t) ** 3
    z = 13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t)
    s = o["size"] / 32.0
    return np.stack([x * s, (z + 17.0) * s - TIP], 1)


def shown(o, grid, t):
    """Is it seen at the clip seconds t: inside a `show` window (each there ON its `from`, gone ON its `to`); all along
    without one."""
    t = np.asarray(t, float)
    if o["show"] is None:
        return np.ones(t.shape, bool)
    on = np.zeros(t.shape, bool)
    for a, b in o["show"]:
        on |= (t >= grid.arrive(a)) & (t < grid.until(b))
    return on


def place(o, grid, t):
    """Its offset from its place (n, 3): `held` inside a `hold` window (the cup's hold)."""
    return PU.place(dict(o, leap=None, jolt=0.0), grid, t)


def card(name, o, roles, objects):
    """The token's card: use.anchor `pinch`, `wrist_L`, `wrist_R`, each riding an empty under `<name>_token`;
    use.look `face`."""
    s = o["size"]
    use = {"anchor": [{"name": "pinch", "point": [0.0, 0.0, 0.0], "object": objects["pinch"], "dir": [0.0, 0.0, 1.0],
                       "normal": [0.0, -1.0, 0.0]}]
           + [{"name": k, "point": list(p), "object": objects[k], "dir": [0.0, 0.0, 1.0], "normal": [0.0, -1.0, 0.0]}
              for k, p in WRISTS.items()],
           "look": [{"name": "face", "point": [0.0, -PAPER, round(0.45 * s, 4)], "object": objects["token"]}]}
    return {"size": [round(s + 2 * RIM, 4), round(PAPER + CARD + o["curl"], 4), round(0.9 * s + 2 * RIM, 4)],
            "origin": "keep", "front": "-Y", "blocks": False, "colliders": [], "slots": dict(roles), "use": use,
            "token": {"shape": o["shape"], "show": None if o["show"] is None else [list(w) for w in o["show"]],
                      "hold": [list(w) for w in o["hold"]], "objects": objects}}
