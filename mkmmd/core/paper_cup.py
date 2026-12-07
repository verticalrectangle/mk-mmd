"""A paper coffee cup whose coffee leaps (`card = "library:paper_coffee_cup"`; docs/design.md: Props), numpy only: the
options, the motion and the card. The meshes are mkmmd/blender/library/props/paper_toy_parts.py, the Blender side
paper_toy.py there; the step grid is mkmmd.core.paper_toy.Grid.

A takeaway cup of pale paper without its lid (a rolled rim, a band of kraft card round its middle, a rose stripe under
the rim), coffee in it with a curl of cream. Its frame: the origin on the table under its middle, +Z up, front -Y.

  * `hold` [[from, to], ...]: clip seconds it is in her hands, `held` from its place on the table: [dx, dy, dz], or keys
    [[t, dx, dy, dz], ...] eased from stop to stop (as perform's `lean`); ON each `to` it stands on the table again (a
    cut takes it there). Her hands ride `<name>_cup` (`use.anchor` `hold_L` and `hold_R` where her palms go);
  * `leap`: a clip second: ON it the cup jerks up `jolt` m and sinks back, and the coffee leaps: three paper drops
    already clear of the rim ON it, fanning out sideways (beside her face, never over it) up to 5 - 7.5 cm over the
    rim, turning, back down into it FLIGHT - EARLY_THROW s after it (a cartoon's loop, held on the step grid)."""
import math

import numpy as np

from . import paper_toy as PY

CUP = (0.029, 0.041, 0.094, 0.0012)    # its foot's and its rim's radius, its height, the paper's thickness
LIP = 0.0016                           # the rolled rim's radius
SLEEVE = (0.026, 0.064, 0.0018)        # the kraft band: from, to (z), thickness
STRIPE = (0.080, 0.0055)               # the stripe under the rim: its middle (z), its height
COFFEE = 0.079                         # the coffee's top
DROP = 0.013                           # a drop's size (tip to middle; about 2.6 cm from tip to round end, 1.6 across)
# each drop: where it leaves the coffee (x, y), its height over the coffee at the top, how far out sideways it is (m,
# + her left: the frame's right from the front), turns a second. Out wide at once, up, back in only as it falls (OUT):
# beside her face, never over it (5 - 7.5 cm over the rim her face is about 6 cm either side: from a lens 0.7 m in
# front at 36 mm a drop 8 - 9 cm out stands clear of her cheek and inside the frame's safe edges).
DROPS = ((-0.010, -0.004, 0.088, -0.090, 1.4), (0.010, -0.006, 0.090, 0.080, -1.1),
         (-0.006, -0.010, 0.066, -0.079, 1.9))
OUT = (0.25, 0.79)                     # of the flight: all the way out sideways by the first, back in from the second
                                       # (on frame 16 still 90 % out: clear of her face as it falls past her chin)
FLIGHT = 0.40                          # s from leaving the coffee to falling back in
EARLY_THROW = 0.09                     # s: thrown this long before the leap, so they are clear of the rim ON it and
                                       # back in 0.31 s after it (hidden by the step after, on a 12/s grid frame 21)
WIDTH = 0.75                           # a drop's narrowest as it turns (of its width): never a sliver edge-on
JOLT = (0.012, 0.09)                   # m the cup jerks up, s it takes to sink back (a time constant)
ROLES = {"cup": "surface", "sleeve": "gold:text:0.25", "stripe": "rose", "coffee": "gold:text:0.6",
         "cream": "gold:surface:0.5", "drop": "gold:text:0.5"}
MATS = tuple(ROLES)

CUP_SLOTS = {"hold": (), "held": ((0.0, 0.0, 0.0, 0.0),), "leap": None, "jolt": JOLT[0], "step": 0.0,
             "step_from": 0.0, "on": (), "seed": 1}


def options(slots):
    """The cup's own slots (CUP_SLOTS) checked and filled; colour slots are left to the builder."""
    o = dict(CUP_SLOTS)
    w = "paper_coffee_cup"
    if "hold" in slots:
        hv = slots["hold"]
        if not isinstance(hv, (list, tuple)) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in hv):
            raise PY.ToyError(f"{w}: hold = {hv!r}: [[from, to], ...] clip seconds")
        ws = tuple((PY.number(a, f"{w}: hold"), PY.number(b, f"{w}: hold")) for a, b in hv)
        if any(b <= a for a, b in ws) or any(c[0] < p[1] for p, c in zip(ws, ws[1:])):
            raise PY.ToyError(f"{w}: hold = {hv!r}: each window's `to` after its `from`, the windows rising")
        o["hold"] = ws
    if "held" in slots:
        hv = slots["held"]
        if isinstance(hv, (list, tuple)) and len(hv) == 3 and all(isinstance(c, (int, float)) for c in hv):
            o["held"] = ((0.0,) + tuple(PY.number(c, f"{w}: held") for c in hv),)
        else:
            o["held"] = PY.keys(hv, f"{w}: held", -2.0, 2.0, width=4)
    if slots.get("leap") is not None:
        o["leap"] = PY.number(slots["leap"], f"{w}: leap")
    if "jolt" in slots:
        o["jolt"] = PY.number(slots["jolt"], f"{w}: jolt", 0.0, 0.1)
    return PY.grid_options(o, slots, w)


def place(o, grid, t):
    """The cup's offset from its place on the table (n, 3) at the clip seconds t: `held` inside a `hold` window, with
    the jolt of the leap."""
    t = np.asarray(t, float)
    out = np.zeros((len(t), 3))
    inside = np.zeros(len(t), bool)
    for a, b in o["hold"]:
        inside |= (t >= grid.arrive(a)) & (t < grid.until(b))
    if inside.any():
        held = np.stack([PY.ease_keys(grid, t, [[k[0], k[1 + c]] for k in o["held"]]) for c in range(3)], 1)
        out[inside] = held[inside]
    if o["leap"] is not None:
        s = t - grid.arrive(o["leap"])
        out[:, 2] += np.where(s >= 0.0, o["jolt"] * np.exp(-np.maximum(s, 0.0) / JOLT[1]), 0.0)
    return out


def drops(o, grid, t):
    """Per drop: (shown (n,), place (n, 3) in the cup's frame, turn about Y (n,), width scale (n,)): thrown ON the
    leap, falling back into the coffee, hidden once it is in."""
    t = np.asarray(t, float)
    out = []
    for k, (x0, y0, hgt, spread, turns) in enumerate(DROPS):
        if o["leap"] is None:
            out.append((np.zeros(len(t), bool), np.zeros((len(t), 3)), np.zeros(len(t)), np.ones(len(t))))
            continue
        s = t - (grid.arrive(o["leap"]) - EARLY_THROW)
        f = np.clip(s / FLIGHT, 0.0, 1.0)
        arc = np.sin(0.5 * math.pi * np.minimum(f / OUT[0], 1.0)) * np.cos(0.5 * math.pi * np.clip(
            (f - OUT[1]) / (1.0 - OUT[1]), 0.0, 1.0))
        p = np.stack([x0 + spread * arc, y0 - 0.015 * arc, COFFEE + 4.0 * hgt * f * (1.0 - f)], 1)
        on = (t >= grid.arrive(o["leap"])) & (s < FLIGHT)       # first seen ON the leap, already clear of the rim
        turn = 2.0 * math.pi * turns * s
        width = np.maximum(WIDTH, np.abs(np.cos(2.0 * math.pi * 0.9 * s + 0.6 * k)))
        out.append((on, p, turn, width))
    return out


def anchor_points():
    """{name: (x, y, z)} in the cup's frame: where her palms go on its sides (`hold_L` at +X, `hold_R`), where her
    wrists go for that (under and behind, toward her), its rim's middle and the coffee's."""
    r0, r1, h, _t = CUP
    zm = 0.5 * (SLEEVE[0] + SLEEVE[1])
    rm = r0 + (r1 - r0) * zm / h + SLEEVE[2]
    return {"hold_L": (round(rm, 4), 0.0, round(zm, 4)), "hold_R": (round(-rm, 4), 0.0, round(zm, 4)),
            "wrist_L": (round(rm + 0.016, 4), 0.045, 0.03), "wrist_R": (round(-rm - 0.016, 4), 0.045, 0.03),
            "rim": (0.0, 0.0, h), "coffee": (0.0, 0.0, COFFEE)}


def card(name, o, roles, objects):
    """The cup's card: use.anchor `hold_L` (+X) and `hold_R` where her palms go on its sides, `wrist_L` and `wrist_R`
    where her wrists go for that, and `rim`, each riding an empty under `<name>_cup`; use.look `coffee`."""
    r1, h = CUP[1], CUP[2]
    pts = anchor_points()
    out = {"hold_L": [1.0, 0.0, 0.0], "hold_R": [-1.0, 0.0, 0.0], "wrist_L": [1.0, 0.0, 0.0],
           "wrist_R": [-1.0, 0.0, 0.0], "rim": [0.0, 0.0, 1.0]}
    use = {"anchor": [{"name": k, "point": list(pts[k]), "object": objects[k], "dir": [0.0, 0.0, 1.0],
                       "normal": n} for k, n in out.items()],
           "look": [{"name": "coffee", "point": list(pts["coffee"]), "object": objects["coffee"]}]}
    return {"size": [round(2 * (r1 + LIP), 4), round(2 * (r1 + LIP), 4), h], "origin": "floor_center", "front": "-Y",
            "colliders": [], "slots": dict(roles), "use": use,
            "cup": {"hold": [list(w) for w in o["hold"]], "leap": o["leap"], "objects": objects}}
