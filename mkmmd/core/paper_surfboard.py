"""A surfboard cut from card (the library prop `paper_surfboard`, docs/design.md: the library table), bpy-free: the
options, the outlines as drawn (before the scissors: mkmmd/blender/library/props/paper_surfboard_parts.py cuts them
and makes the card plates) and the card with its anchors.

A longboard 2.1 m long and 0.54 m wide at the scale of a figure 1.5 m tall, lying flat in its own frame: the bottom at
z = 0, the deck at z = THICK, the nose toward -Y and the squash tail toward +Y, the origin under the middle of the
deck. A stripe of another card is glued down the middle of the deck from near the nose to near the tail; a fin of card
stands under the tail."""
import math

import numpy as np

LENGTH = 2.1                    # nose to tail
WIDTH = 0.54                    # at the widest
THICK = 0.04                    # the card's thickness: the deck's height over the bottom
WIDEST = 0.48                   # where the board is widest, a share of the length from the nose
NOSE_P = 0.45                   # how round the nose is (1: a straight point; smaller is rounder)
TAIL = 0.42                     # the squash tail's width over the widest
TAIL_R = 0.035                  # the radius of the tail's two corners
STRIPE = {"half": 0.045, "from": 0.14, "to": 0.10, "share": 0.45, "thick": 0.0025}   # its half width, its ends in
#                                 from the nose and the tail, at most this share of the board's half width
FIN = {"at": 0.12, "profile": ((0.0, 0.0), (0.05, -0.06), (0.11, -0.13), (0.17, -0.175), (0.205, -0.17),
                               (0.218, -0.12), (0.205, -0.05), (0.21, 0.0)), "thick": 0.008}   # its trailing edge
#                                 `at` from the tail; the profile (along toward the tail, down) from its leading edge
STEP = 0.01                     # the drawn outlines' point spacing

MATS = ("deck", "rail", "bottom", "stripe", "fin")          # material index -> material (= its colour role)
MI = {k: i for i, k in enumerate(MATS)}
ROLES = {"deck": "gold", "rail": "gold:text:0.2", "bottom": "rose", "stripe": "love", "fin": "pine"}
ROLE_DOCS = {"deck": "the deck's card", "rail": "the card's cut edge round the board", "bottom": "the bottom's card",
             "stripe": "the stripe down the middle of the deck", "fin": "the fin under the tail"}

# where things are on it (the prop's frame)
STANCE = (-0.27, 0.29)          # the ankles along the length (front foot toward the nose)
LIE = {"head": -0.55, "hips": 0.08}      # lying along it: the middle of her head and of her hips
UPRIGHT = -0.15                 # stood on its tail, the hand on the rail this far toward the nose from the middle


def options(slots):
    """The prop's options from its `slots`, checked: {fin} (true: the fin under the tail), {stripe_to} (metres from the
    nose tip where the stripe ends; None: near the tail, its full length)."""
    slots = slots or {}
    v = slots.get("fin", True)
    if not isinstance(v, bool):
        raise ValueError(f"paper_surfboard: fin is true or false (got {v!r})")
    to = slots.get("stripe_to")
    lo, hi = STRIPE["from"] + 0.1, LENGTH - STRIPE["to"]
    if to is not None and (isinstance(to, bool) or not isinstance(to, (int, float)) or not lo <= to <= hi):
        raise ValueError(f"paper_surfboard: stripe_to is metres from the nose tip, {lo:.2f} .. {hi:.2f} (got {to!r})")
    return {"fin": v, "stripe_to": None if to is None else float(to)}


def half_width(u):
    """The board's half width at `u` metres from the nose tip (0 .. LENGTH)."""
    s = np.clip(np.asarray(u, float) / LENGTH, 0.0, 1.0)
    front = np.sin(0.5 * math.pi * np.minimum(s, WIDEST) / WIDEST) ** NOSE_P
    t = np.clip((s - WIDEST) / (1.0 - WIDEST), 0.0, 1.0)
    back = 1.0 - (1.0 - TAIL) * t ** 2.0
    return 0.5 * WIDTH * np.where(s <= WIDEST, front, back)


def outline():
    """The board's outline as drawn, counter-clockwise (n, 2) of (x, y) in the prop's frame: a round pointed nose, the
    widest a little ahead of the middle, a squash tail cut straight across with rounded corners."""
    end = 0.5 * WIDTH * TAIL
    u = np.linspace(0.0, LENGTH - TAIL_R, round((LENGTH - TAIL_R) / STEP) + 1)
    right = np.column_stack([half_width(u), u])
    right[-1, 0] = end
    a = np.linspace(0.0, 0.5 * math.pi, 9)[1:]
    corner = np.column_stack([end - TAIL_R + TAIL_R * np.cos(a), LENGTH - TAIL_R + TAIL_R * np.sin(a)])
    half = np.concatenate([right, corner])
    left = half[::-1] * [-1.0, 1.0]
    P = np.concatenate([half, left[1:-1]])
    P[:, 1] -= 0.5 * LENGTH
    return _ccw(P)


def stripe(to=None):
    """The stripe's outline as drawn, counter-clockwise (x, y): down the middle, pointed where the board narrows; from
    near the nose to `to` metres from the nose tip (None: near the tail)."""
    u = np.linspace(STRIPE["from"], LENGTH - STRIPE["to"] if to is None else to, 120)
    hw = np.minimum(STRIPE["half"], STRIPE["share"] * half_width(u))
    hw[0] = hw[-1] = 0.0
    right = np.column_stack([hw, u])
    left = right[::-1] * [-1.0, 1.0]
    P = np.concatenate([right[:-1], left[:-1]])
    P[:, 1] -= 0.5 * LENGTH
    return _ccw(P)


def fin_outline():
    """The fin's outline as drawn (y along the board, z down from the bottom), counter-clockwise."""
    prof = np.asarray(FIN["profile"], float)
    y0 = 0.5 * LENGTH - FIN["at"] - prof[-1, 0]
    return _ccw(np.column_stack([prof[:, 0] + y0, prof[:, 1]]))


def _ccw(P):
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return P if area > 0.0 else P[::-1].copy()


def objects(name):
    """The objects the builder makes: the board (deck, rail, bottom, stripe and fin in one mesh) and the hidden box
    her hair and clothes lie on (the card's collider)."""
    return {"board": f"{name}_board", "col_deck": f"{name}_col_deck"}


COL = {"inset": 0.03, "depth": 0.03, "rnd": 0.01}     # the deck's collider: in from the rail, down from the deck


def collider_box():
    """The deck's collider box: (centre, size) in the prop's frame, its top on the deck, the length of the board's
    middle where it is at least 0.8 of its widest."""
    u = np.linspace(0.0, LENGTH, 421)
    wide = u[half_width(u) >= 0.4 * WIDTH]
    y0, y1 = float(wide[0]) - 0.5 * LENGTH, float(wide[-1]) - 0.5 * LENGTH
    size = (WIDTH * 0.8 - 2.0 * COL["inset"], y1 - y0, COL["depth"])
    return (0.0, 0.5 * (y0 + y1), THICK - 0.5 * COL["depth"]), size


def card(name, O, roles):
    """The card (every point in the prop's frame, the board lying flat, nose -Y):

    - use.feet `deck`: standing on the deck, the front foot toward the nose (her left), the ankles on its middle line;
    - use.rest `deck` (a plane on the deck) and use.anchor `head` and `hips`: lying along it, head toward the nose;
    - use.grip `carry` and use.anchor `carry`: the balance point on the right rail (+X), carried under an arm;
    - use.anchor `tail` (pointing out of the tail): stood upright on its tail, +Y down; use.grip `upright`: one
      hand on the right rail about 1.2 m up from the tail;
    - use.anchor `nose`; use.surface `deck`; use.look `board`."""
    ob = objects(name)
    r5 = lambda v: round(float(v), 5)
    P = outline()
    lo = [P[:, 0].min(), P[:, 1].min(), FIN["profile"][3][1] if O["fin"] else 0.0]
    hi = [P[:, 0].max(), P[:, 1].max(), THICK + STRIPE["thick"]]
    mid = 0.5 * THICK
    w_up = float(half_width(0.5 * LENGTH + UPRIGHT))
    w_mid = float(half_width(0.5 * LENGTH))
    pinch = lambda nm, y, w: {"name": nm, "type": "pinch", "point": [r5(w), r5(y), r5(mid)],
                              "center": [r5(w), r5(y), r5(mid)], "axis": [0.0, 1.0, 0.0], "normal": [1.0, 0.0, 0.0],
                              "dir": [0.0, 1.0, 0.0], "palm": [-1.0, 0.0, 0.0], "width": THICK}
    (cx, cy, cz), size = collider_box()
    use = {"feet": [{"name": "deck", "L": [0.0, STANCE[0], None], "R": [0.0, STANCE[1], None], "floor_z": THICK}],
           "rest": [{"name": "deck", "type": "plane", "center": [0.0, 0.0, THICK], "size": [r5(0.8 * WIDTH),
                                                                                         r5(0.85 * LENGTH)]}],
           "surface": [{"name": "deck", "center": [0.0, 0.0, THICK], "normal": [0.0, 0.0, 1.0], "up": [0.0, -1.0, 0.0],
                        "size": [WIDTH, LENGTH]}],
           "grip": [pinch("carry", 0.0, w_mid), pinch("upright", UPRIGHT, w_up)],
           "anchor": [{"name": "tail", "point": [0.0, r5(0.5 * LENGTH), r5(mid)], "dir": [0.0, 1.0, 0.0]},
                      {"name": "nose", "point": [0.0, r5(-0.5 * LENGTH), r5(mid)], "dir": [0.0, -1.0, 0.0]},
                      {"name": "carry", "point": [r5(w_mid), 0.0, r5(mid)], "dir": [1.0, 0.0, 0.0]},
                      {"name": "head", "point": [0.0, LIE["head"], THICK], "dir": [0.0, 0.0, 1.0]},
                      {"name": "hips", "point": [0.0, LIE["hips"], THICK], "dir": [0.0, 0.0, 1.0]}],
           "look": [{"name": "board", "point": [0.0, 0.0, THICK]}]}
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [],
            "colliders": [{"type": "box", "object": ob["col_deck"], "rnd": COL["rnd"], "tag": name}],
            "slots": dict(roles), "use": use,
            "surfboard": {"length": LENGTH, "width": WIDTH, "thick": THICK, "fin": O["fin"], "objects": ob,
                          "collider": {"center": [r5(cx), r5(cy), r5(cz)], "size": [r5(v) for v in size]}}}
