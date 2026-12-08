"""The paper office's props (`card = "library:paper_pointer"`, `"library:paper_stamp"`, `"library:paper_party_hat"`,
`"library:paper_doll_chain"`; docs/design.md: Props), numpy only: the options, the pieces (card and paper, as the
paper theatre's), the doll chain's motion and the cards. The Blender side is mkmmd/blender/library/props/paper_office.py.

Sized round a figure 1.5 m tall (the paper theatre's):

  * the pointer: a teacher's pointing stick of turned wood, tapering from a rubber-capped butt to its tip, a band of
    tape where the hand holds it, and at its tip a paper star (or a small paper hand, a finger pointing); its frame's
    origin is where the hand holds it, +Z toward the butt, the tip down -Z (use.grip `handle`, a `pen`; use.anchor and
    use.look `tip`);
  * the rubber stamp: a wooden block on a red rubber face with a hanamaru in relief (mirrored, as a stamp's is), a
    turned neck and a ball knob; its origin the middle of its face, +Z up (use.grip `knob`, a `pinch`; use.anchor
    `face`, pointing down);
  * the party hat: a cone of card, rings of a second card round it, a paper pompom on its tip and an elastic under it;
    its origin the middle of its rim, +Z up: `attach` it to a head bone or put it anywhere (use.anchor `rim`, `tip`);
  * the stick mask: a face printed on card, cut round with a rim of white card, on a dowel glued up its back (a stick
    puppet worked from below); its origin the card's middle, its face to -Y (use.anchor `stick`, the stick's end;
    use.look `face`); a project keys its root to bring it up and knock it away;
  * the chain of paper dolls: `count` dolls each side of a middle left empty (where a live figure stands), each a card
    printed with the project's picture (`picture`: a figure front on with its arms out, RGBA, its feet on the bottom
    edge), cut round the figure with a rim of white card, mirrored in turn as a folded chain is (the dolls next to the
    middle mirrored, the next not, ...), hinged at the hands. `open` ([[t, n], ...]): how many are unfolded each side,
    the k-th swinging out about the hand it hangs on as an accordion opens and settling, out ON the moment `open`
    reaches k; `hop` (clip seconds): ON each the whole chain is off the floor (a crouch, a jump of HOP m, a landing
    that squashes it a little); `hats` (a clip second): from it each doll wears a party hat. use.anchor `hand_R`, `hand_L`:
    the free hands of the two end dolls (riding them)."""
import math

import numpy as np

from . import paper_theatre as PT
from . import shell as S

# --- the pointer (its frame: the hand's place at the origin, +Z the butt)
POINTER = {"length": 0.72, "butt": 0.12, "r_butt": 0.0075, "r_tip": 0.0035, "star": 0.045}
POINTER_ROLES = {"wood": "gold:surface:0.35", "cap": "subtle", "tape": "love", "topper": "gold", "topper_ink": "text"}
POINTER_SLOTS = {"tip": "star", "length": POINTER["length"]}
# --- the rubber stamp (its frame: the face's middle at the origin, +Z up)
STAMP = {"block": (0.034, 0.024), "rubber": 0.006, "neck": (0.008, 0.032), "knob": 0.017}   # a round mount
STAMP_ROLES = {"wood": "gold:text:0.35", "rubber": "love:text:0.35", "relief": "love", "knob": "love"}
# --- the party hat (its frame: the rim's middle at the origin, +Z up)
HAT = {"radius": 0.065, "height": 0.16, "pompom": 0.018, "elastic": 0.2}
HAT_ROLES = {"cone": "iris", "stripe": "gold", "pompom": "surface", "elastic": "overlay:text:0.2"}
HAT_SLOTS = {"size": 1.0, "elastic": HAT["elastic"], "on": None, "step": 0.0, "step_from": 0.0}
# --- the star sticker (its frame: its middle at the origin, its face to -Y, +Z up)
STAR = {"radius": 0.028, "rim": 0.0035, "card": 0.0012}
STAR_ROLES = {"star": "gold", "rim": "surface"}
STAR_SLOTS = {"size": STAR["radius"], "on": None, "step": 0.0, "step_from": 0.0}
# --- the doll chain
CHAIN = {"picture": None, "count": 4, "height": 0.75, "middle": 0.7, "open": None, "hop": (), "hats": None,
         "step": 0.0, "step_from": 0.0, "seed": 1, "zigzag": 0.0, "jump": 0.035}
CHAIN_ROLES = {"card_edge": "surface", "cone": "iris", "stripe": "gold", "pompom": "surface"}
SWING = 0.2                      # s a doll takes to swing out (it sets off this long before it is out)
SETTLE = (14.0, 2.4, 0.6)        # its overshoot (deg), how fast it rocks (Hz), s it takes to settle
FOLD_GAP = 0.004                 # the folded dolls' card: each hinge this much further back (y) than the last
HOP = (0.035, 0.3, 0.05)         # how high the chain jumps (m), s off the floor, how much the landing squashes
HAT_SHARE = 0.15                 # a doll's hat: this share of its height tall (0.2 read as a witch's hat)
CARD = 0.002                     # a doll's card
# --- the stick mask (its frame: the card's middle at the origin, its face to -Y, +Z up; the stick down from it)
MASK = {"picture": None, "height": 0.3, "stick": 0.9, "seed": 1}
MASK_ROLES = {"card_edge": "surface", "wood": "gold:surface:0.35"}
MASK_STICK = (0.006, 0.45)       # the dowel's radius, the share of the card's height it runs up its back
MASK_PAD = 0.06                  # the margin round the cropped picture, a share of its height

POINTER_MATS = tuple(POINTER_ROLES)
STAMP_MATS = tuple(STAMP_ROLES)
HAT_MATS = tuple(HAT_ROLES)


class OfficeError(ValueError):
    """A paper office prop's slots the builder cannot use."""


def _num(v, what, lo=None, hi=None):
    try:
        return PT._number(v, what, lo, hi)
    except PT.TheatreError as e:
        raise OfficeError(str(e).replace("paper_theatre: ", "")) from None


def _lathe(profile, seg, mat):
    m = S.lathe(profile, seg=seg, mat=mat)
    return m if m.volume() > 0 else m.flip()


def _panel(outline, thick, mat, r=0.0015):
    m = S.rounded_panel(PT.ccw(np.asarray(outline, float)), thick, r_edge=min(r, 0.45 * thick), mat=mat)
    return m if m.volume() > 0 else m.flip()


def _face_lens(m, at):
    """A panel lying in (x, y) with its face up (+z) stood up facing -y (the lens), moved to `at`."""
    out = m.apply(S.rot_matrix(rx=90.0), at)
    return out if out.volume() > 0 else out.flip()


# ===================================================================================================================
# the pointer
# ===================================================================================================================
def pointer_options(slots):
    o = dict(POINTER_SLOTS)
    if "tip" in slots:
        if slots["tip"] not in ("star", "hand"):
            raise OfficeError(f"paper_pointer: tip = {slots['tip']!r}: \"star\" or \"hand\"")
        o["tip"] = slots["tip"]
    if "length" in slots:
        o["length"] = _num(slots["length"], "paper_pointer: length", 0.3, 1.5)
    return o


def hand_outline(s):
    """A small paper hand pointing down (its fingertip at the origin, `s` long): a palm, the index finger out, the
    other fingers curled under, the thumb along; (x, z)."""
    f = PT.union(PT.oval(0.0, 0.62 * s, 0.24 * s, 0.26 * s), PT.box(-0.07 * s, 0.03 * s, 0.07 * s, 0.5 * s),
                 PT.disc(0.0, 0.07 * s, 0.07 * s), PT.oval(0.2 * s, 0.5 * s, 0.1 * s, 0.17 * s, 30.0),
                 PT.box(-0.25 * s, 0.75 * s, 0.25 * s, 0.98 * s))
    return PT.drawn(f, (-0.4 * s, -0.05 * s), (0.4 * s, 1.05 * s), 0.002 * s / 0.1, 0.003)


def pointer_meshes(o):
    """{"stick": [Mesh], "tip": [Mesh]} in the pointer's frame (materials POINTER_MATS); and the tip's point."""
    m = {r: i for i, r in enumerate(POINTER_MATS)}
    L, butt = o["length"], POINTER["butt"]
    rb, rt = POINTER["r_butt"], POINTER["r_tip"]
    zt = butt - L
    z = np.linspace(zt, butt - 0.012, 30)
    r = rt + (rb - rt) * (z - zt) / (L - 0.012)
    prof = [(0.0, zt - 0.002), (rt * 0.8, zt)] + list(zip(r, z)) + [(0.0, butt - 0.012)]
    stick = [_lathe(prof, 16, m["wood"])]
    stick.append(_lathe([(0.0, butt - 0.014), (rb + 0.0008, butt - 0.014), (rb + 0.0008, butt - 0.002),
                         (rb * 0.6, butt), (0.0, butt)], 16, m["cap"]))
    k = (0.0 - zt) / (L - 0.012)
    rr = rt + (rb - rt) * np.array([k - 0.06 / L, k + 0.08 / L])
    stick.append(_lathe([(0.0, -0.06), (rr[0] + 0.0007, -0.06), (rr[1] + 0.0007, 0.08), (0.0, 0.08)], 16, m["tape"]))
    if o["tip"] == "star":
        R = POINTER["star"]
        P = PT.star_outline(R, PT._rng(1, "pointer star"))
        star = _face_lens(_panel(P, 0.003, m["topper"]), (0.0, 0.0015, zt - 0.6 * R))
        tip = [star]
        point = (0.0, 0.0, zt - 0.6 * R)
    else:
        s = 0.09
        P = hand_outline(s)
        hand = _panel(P, 0.003, m["topper"])               # drawn pointing down, its fingertip at its origin
        hand = hand.apply(S.rot_matrix(rx=90.0), (0.0, 0.0015, zt - 0.95 * s))
        tip = [hand if hand.volume() > 0 else hand.flip()]
        point = (0.0, 0.0, zt - 0.95 * s)
    return {"stick": stick, "tip": tip}, point


def pointer_card(name, o, roles, tip_object):
    L, butt = o["length"], POINTER["butt"]
    _meshes, tip = pointer_meshes(o)
    rb, rt = POINTER["r_butt"], POINTER["r_tip"]
    r4 = lambda v: [round(float(c), 4) for c in v]                                    # noqa: E731
    grip = {"name": "handle", "type": "pen", "point": [0.0, 0.0, 0.0], "length": butt, "tip": 0.0,
            "radius": [[0.0, round(rt + (rb - rt) * (L - butt) / L, 4)], [butt, rb]], "nib_offset": [0.0, 0.0, 0.0]}
    return {"size": [0.1, 0.02, round(L + 0.1, 4)], "origin": "keep", "front": "-Y", "blocks": False, "colliders": [],
            "slots": dict(roles),
            "use": {"grip": [grip],
                    "anchor": [{"name": "tip", "point": r4(tip), "dir": [0.0, 0.0, -1.0], "normal": [0.0, -1.0, 0.0],
                                "object": tip_object}],
                    "look": [{"name": "tip", "point": r4(tip), "object": tip_object},
                             {"name": "butt", "point": [0.0, 0.0, butt]}]},
            "pointer": {"length": L, "tip": r4(tip), "kind": o["tip"]}}


# ===================================================================================================================
# the rubber stamp
# ===================================================================================================================
def stamp_meshes():
    """[Mesh] of the rubber stamp in its frame (materials STAMP_MATS): a round wooden mount with a rolled top edge on a
    red rubber disc, the hanamaru in relief under it (mirrored), a turned neck and a ball knob; (meshes, the knob's
    middle z)."""
    m = {r: i for i, r in enumerate(STAMP_MATS)}
    r, h = STAMP["block"]
    t = STAMP["rubber"]
    from .paper_theatre_office import hanamaru
    f = np.linspace(-0.5 * math.pi, 0.0, 6)               # the rubber's face rolls round into its side
    out = [_lathe([(0.0, 0.0)] + [(r - 0.0045 + 0.003 * math.cos(b), 0.003 + 0.003 * math.sin(b)) for b in f] +
                  [(r - 0.0015, t), (0.0, t)], 40, m["rubber"])]
    a = np.linspace(0.0, 0.5 * math.pi, 7)
    edge = [(r - 0.005 + 0.005 * math.cos(b), t + h - 0.005 + 0.005 * math.sin(b)) for b in a]
    low = [(r - 0.003 + 0.003 * math.cos(b), t + 0.003 + 0.003 * math.sin(b)) for b in f]
    out.append(_lathe([(0.0, t)] + low + [(r + 0.0008, t + 0.5 * h)] + edge + [(0.0, t + h)], 40, m["wood"]))
    P = hanamaru(0.85 * r) * (-1.0, 1.0)                  # mirrored: the stamp prints it the right way round
    path = np.stack([P[:, 0], P[:, 1], np.full(len(P), 0.0)], 1)
    out.append(S.ribbon(path, 0.0022, (0.0, 0.0, -1.0), lift=0.0, thick=0.0008, mat=m["relief"]))
    rn, ln = STAMP["neck"]
    z0 = t + h
    rk = STAMP["knob"]
    out.append(_lathe([(0.0, z0 - 0.001), (rn + 0.006, z0 - 0.001), (rn + 0.004, z0 + 0.004), (rn, z0 + 0.008),
                       (rn * 0.9, z0 + ln - 0.006), (0.0, z0 + ln - 0.006)], 24, m["wood"]))
    a = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 16)
    zc = z0 + ln - 0.006 + rk * 0.85
    out.append(_lathe([(0.0, zc - rk * 0.88)] + [(rk * math.cos(b), zc + rk * math.sin(b)) for b in a[1:-1]] +
                      [(0.0, zc + rk)], 24, m["knob"]))
    return out, zc


def stamp_card(name, roles):
    _o, zc = stamp_meshes()
    rk = STAMP["knob"]
    r, _h = STAMP["block"]
    grip = {"name": "knob", "type": "pinch", "point": [0.0, 0.0, round(zc, 4)], "center": [0.0, 0.0, round(zc, 4)],
            "axis": [1.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "width": round(2 * rk, 4), "span": round(1.6 * rk, 4),
            "length": round(2 * rk, 4)}
    return {"size": [2 * r, 2 * r, round(zc + rk, 4)], "origin": "keep", "front": "-Y", "blocks": False,
            "colliders": [], "slots": dict(roles),
            "use": {"grip": [grip],
                    "anchor": [{"name": "face", "point": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, -1.0],
                                "normal": [0.0, -1.0, 0.0]}],
                    "look": [{"name": "knob", "point": [0.0, 0.0, round(zc, 4)]}],
                    "rest": [{"name": "face", "type": "plane", "center": [0.0, 0.0, 0.0], "radius": r}]},
            "stamp": {"height": round(zc + rk, 4), "knob": round(zc, 4)}}


# ===================================================================================================================
# the party hat
# ===================================================================================================================
def hat_options(slots):
    """The hat's slots: size (a scale), elastic (m it hangs under the rim, 0 none), on (a clip second it is there ON,
    hidden before; absent: all along), step, step_from (the grid `on` lands on)."""
    o = dict(HAT_SLOTS)
    if "size" in slots:
        o["size"] = _num(slots["size"], "paper_party_hat: size", 0.1, 5.0)
    if "elastic" in slots:
        o["elastic"] = _num(slots["elastic"], "paper_party_hat: elastic", 0.0, 1.0)
    if slots.get("on") is not None:
        o["on"] = _num(slots["on"], "paper_party_hat: on")
    if "step" in slots:
        o["step"] = _num(slots["step"], "paper_party_hat: step", 0.0, 240.0)
    if "step_from" in slots:
        o["step_from"] = _num(slots["step_from"], "paper_party_hat: step_from")
    return o


def hat_shown(o, t):
    """Is the hat there at t: from `on` (on its steps), all along without it."""
    t = np.asarray(t, float)
    return np.ones(t.shape, bool) if o["on"] is None else t >= _land(o, o["on"])


def hat_meshes(size=1.0, elastic=HAT["elastic"], mats=None):
    """[Mesh] of the party hat in its frame (its rim's middle at the origin): the cone, two rings of the stripe's card,
    the pompom, the elastic hanging `elastic` m under the rim (0: none). `mats`: {cone, stripe, pompom, elastic} material
    indices (HAT_MATS by default)."""
    m = mats or {r: i for i, r in enumerate(HAT_MATS)}
    R, H, rp = HAT["radius"] * size, HAT["height"] * size, HAT["pompom"] * size
    t = 0.0016 * size
    out = [_lathe([(0.0, H - 2 * t), (R - t, 0.0), (R + 0.5 * t, 0.0), (0.0, H)], 40, m["cone"])]
    for u in (0.22, 0.55):
        z = u * H
        rr = R * (1.0 - u) + 0.0012 * size
        a = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        ring = np.stack([rr * np.cos(a), rr * np.sin(a), np.full(48, z)], 1)
        out.append(S.sweep(ring, S.rrect(0.0012 * size, 0.018 * size, 0.0005 * size, 1), up=(0.0, 0.0, 1.0),
                           closed=True, mat=m["stripe"]).weld())
    b = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 25)
    fringe = rp * (1.0 + 0.12 * np.cos(10 * b))
    out.append(_lathe([(0.0, H - 0.4 * rp)] + [(f * math.cos(x), H + 0.6 * rp + f * math.sin(x))
                                                for f, x in zip(fringe[1:-1], b[1:-1])] + [(0.0, H + 1.6 * rp)], 24,
                      m["pompom"]))
    if elastic > 0.0 and "elastic" in m:
        s = np.linspace(-1.0, 1.0, 31)
        path = np.stack([R * 0.92 * s, -0.01 * size * (1 - s * s), -elastic * (1.0 - s * s) + 0.004], 1)
        out.append(S.tube(path, 0.0012 * size, sides=6, mat=m["elastic"]))
    return out


def hat_card(name, o, roles):
    H = HAT["height"] * o["size"]
    R = HAT["radius"] * o["size"]
    return {"size": [2 * R, 2 * R, round(H + 2 * HAT["pompom"] * o["size"], 4)], "origin": "keep", "front": "-Y",
            "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"anchor": [{"name": "rim", "point": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, 1.0],
                                "normal": [0.0, -1.0, 0.0]},
                               {"name": "tip", "point": [0.0, 0.0, round(H, 4)], "dir": [0.0, 0.0, 1.0],
                                "normal": [0.0, -1.0, 0.0]}],
                    "look": [{"name": "tip", "point": [0.0, 0.0, round(H, 4)]}]},
            "hat": {"size": o["size"], "height": round(H, 4), "radius": round(R, 4), "elastic": o["elastic"]}}


# ===================================================================================================================
# the star sticker
# ===================================================================================================================
def star_options(slots):
    """The star sticker's slots: size (its points' radius, m), on (a clip second it is there ON, hidden before; absent:
    all along), step, step_from (the grid `on` lands on)."""
    o = dict(STAR_SLOTS)
    if "size" in slots:
        o["size"] = _num(slots["size"], "paper_star_sticker: size", 0.005, 0.5)
    if slots.get("on") is not None:
        o["on"] = _num(slots["on"], "paper_star_sticker: on")
    if "step" in slots:
        o["step"] = _num(slots["step"], "paper_star_sticker: step", 0.0, 240.0)
    if "step_from" in slots:
        o["step_from"] = _num(slots["step_from"], "paper_star_sticker: step_from")
    return o


def star_meshes(o, seed=1):
    """{"star": [Mesh], "rim": [Mesh]}: a five-pointed star of gold paper cut by hand, its face to -Y, on a card cut
    STAR["rim"] wider round it (the sticker's die-cut rim) just behind it; its middle at the origin."""
    R, w, c = o["size"], STAR["rim"] * o["size"] / STAR["radius"], STAR["card"]
    star = PT.star_outline(R, PT._rng(seed, "star sticker"))
    rim = PT.star_outline(R + w, PT._rng(seed, "star sticker"), ratio=(0.46 * R + w) / (R + w))
    return {"star": [_face_lens(_panel(star, c, 0), (0.0, -0.5 * c, 0.0))],
            "rim": [_face_lens(_panel(rim, c, 1), (0.0, 0.5 * c, 0.0))]}


def star_card(name, o, roles):
    R = o["size"] + STAR["rim"] * o["size"] / STAR["radius"]
    return {"size": [round(2 * R, 4), round(2 * STAR["card"], 4), round(2 * R, 4)], "origin": "keep", "front": "-Y",
            "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"anchor": [{"name": "back", "point": [0.0, round(STAR["card"], 4), 0.0], "dir": [0.0, 0.0, 1.0],
                                "normal": [0.0, -1.0, 0.0]}],
                    "look": [{"name": "face", "point": [0.0, round(-STAR["card"], 4), 0.0]}]},
            "star": {"size": o["size"], "on": o["on"]}}


# ===================================================================================================================
# the doll chain
# ===================================================================================================================
def chain_options(slots):
    """The chain's own slots (CHAIN) checked and filled; colour slots are left to the builder."""
    o = dict(CHAIN)
    if slots.get("picture") is not None:
        if not isinstance(slots["picture"], str):
            raise OfficeError(f"paper_doll_chain: picture = {slots['picture']!r}: a picture file's path")
        o["picture"] = slots["picture"]
    if "count" in slots:
        c = slots["count"]
        if isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 12:
            raise OfficeError(f"paper_doll_chain: count = {c!r}: a whole number 1 .. 12")
        o["count"] = c
    for k, lo, hi in (("height", 0.1, 3.0), ("middle", 0.0, 3.0), ("step", 0.0, 240.0), ("zigzag", 0.0, 60.0),
                      ("jump", 0.0, 0.5)):
        if k in slots:
            o[k] = _num(slots[k], f"paper_doll_chain: {k}", lo, hi)
    if "step_from" in slots:
        o["step_from"] = _num(slots["step_from"], "paper_doll_chain: step_from")
    if "seed" in slots:
        o["seed"] = int(slots["seed"])
    op = slots.get("open")
    if op is not None:
        if isinstance(op, (int, float)) and not isinstance(op, bool):
            op = [[0.0, op]]
        if not isinstance(op, (list, tuple)) or not op or \
                not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in op):
            raise OfficeError(f"paper_doll_chain: open = {slots['open']!r}: [[clip second, dolls a side], ...]")
        op = tuple((_num(t, "paper_doll_chain: open"), _num(n, "paper_doll_chain: open", 0.0, o["count"]))
                   for t, n in op)
        if any(b[0] <= a[0] for a, b in zip(op, op[1:])):
            raise OfficeError(f"paper_doll_chain: open = {slots['open']!r}: the times must rise")
        o["open"] = op
    h = slots.get("hop", ())
    if isinstance(h, (int, float)) and not isinstance(h, bool):
        h = [h]
    o["hop"] = tuple(_num(v, "paper_doll_chain: hop") for v in h)
    if slots.get("hats") is not None:
        o["hats"] = _num(slots["hats"], "paper_doll_chain: hats")
    return o


def _land(o, t):
    """When what lands on clip second t must be there on the chain's steps (paper_theatre_pond.land)."""
    from .paper_theatre_pond import land
    return land(o, t)


def _dt(o):
    return 1.0 / (o["step"] if o["step"] > 0.0 else 12.0)


def figure(alpha, height):
    """What the chain needs of its picture (alpha (h, w), row 0 the top, the feet on the bottom edge): (metres a pixel,
    the axis column, the hands (x, z) left and right in metres about the axis, the head's top (x, z)). The hands are
    the figure's outermost points left and right; the head's top the lowest of the tops within 2 % of the width of its
    axis (the crown between whatever stands up off the head, such as ears or a bow)."""
    A = np.asarray(alpha, float) > 0.5
    rows = np.flatnonzero(A.any(1))
    cols = np.flatnonzero(A.any(0))
    if not len(rows):
        raise OfficeError("paper_doll_chain: the picture has no figure (its alpha is empty)")
    h = A.shape[0]
    mpp = height / (h - rows[0])
    c0, c1 = cols[0], cols[-1]
    axis = 0.5 * (c0 + c1)

    def at(c):
        r = np.flatnonzero(A[:, c])
        return ((c - axis) * mpp, (h - 0.5 * (r[0] + r[-1])) * mpp)
    near = np.arange(int(axis - 0.02 * (c1 - c0)), int(axis + 0.02 * (c1 - c0)) + 1)
    tops = [np.flatnonzero(A[:, c])[0] if A[:, c].any() else 0 for c in near]
    j = int(np.argmax(tops))
    head = ((near[j] - axis) * mpp, (h - tops[j]) * mpp)
    return mpp, axis, (at(c0), at(c1)), head


def mirrored(p):
    """Is the doll at place p (1, 2, ... out from the middle, either side) the picture mirrored: next to the middle it
    is, the next not, ... (a folded chain)."""
    return p % 2 == 1


def doll_frame(hands, mirror):
    """(the shift taking a doll's points about its axis to its own frame, whose origin is the hand it hangs on and +x
    toward its free hand; the free hand's x there; the two hands' mean height) of a doll on the right side (+x)."""
    (xl, zl), (xr, zr) = hands
    if mirror:
        xl, xr = -xr, -xl
    return -xl, xr - xl, 0.5 * (zl + zr)


def unfold_times(o):
    """The clip second each doll k (1 .. count) is out ON: where `open` reaches k (None: it never is; `open` absent:
    every doll out all along, -inf)."""
    op = o["open"]
    out = []
    for k in range(1, o["count"] + 1):
        if op is None:
            out.append(-math.inf)
            continue
        when = None
        if op[0][1] >= k:
            when = -math.inf
        for (t0, n0), (t1, n1) in zip(op, op[1:]):
            if when is None and n0 < k <= n1:
                when = t0 + (k - n0) / (n1 - n0) * (t1 - t0)
        out.append(when)
    return out


def hinge_angles(o, t):
    """Each doll's turn about the hand it hangs on at t, one side (+x; the other side mirrors it), radians (count, n),
    each relative to the doll it hangs on: folded ±pi (in turn: an accordion) until it swings out over SWING s (in
    front of the middle, toward the lens) to the open zigzag, ON its time out, then a rock that settles. Open, the dolls
    stand at -zigzag, +zigzag, -zigzag, ... to the chain's line (the first toward the lens): a folded strip standing."""
    t = np.asarray(t, float)
    out = []
    zig = math.radians(o["zigzag"])
    for k, when in enumerate(unfold_times(o), start=1):
        fold = -math.pi if k % 2 == 1 else math.pi
        rest = -zig if k == 1 else (2.0 * zig if k % 2 == 0 else -2.0 * zig)
        if when is None:
            out.append(np.full(t.shape, fold))
            continue
        if when == -math.inf:
            out.append(np.full(t.shape, rest))
            continue
        on = _land(o, when)
        u = PT.smoothstep((t - (on - SWING)) / SWING)
        a = fold + (rest - fold) * u
        a = a + np.where(t >= on, PT.settle(t, on, math.radians(SETTLE[0]) * (1 if fold < 0 else -1), SETTLE[1],
                                            SETTLE[2], math.pi), 0.0)
        out.append(a)
    return np.array(out)


def hop(o, t):
    """(height off the floor, squash: scale along z) of the whole chain at t: for each `hop` time a crouch a step
    before it leaves the floor, off it a step before the time (so it is in the air ON it), up `jump` m and down in
    HOP[1] s, the landing squashing it HOP[2] and settling."""
    t = np.asarray(t, float)
    z = np.zeros(t.shape)
    sq = np.ones(t.shape)
    d = _dt(o)
    for h in o["hop"]:
        on = _land(o, h)
        a = on - d
        u = (t - a) / HOP[1]
        air = (u >= 0.0) & (u < 1.0)
        z = np.where(air, o["jump"] * 4.0 * u * (1.0 - u), z)
        pre = (t >= a - d) & (t < a)
        sq = np.where(pre, 1.0 - 0.6 * HOP[2], sq)
        land = a + HOP[1]
        sq = sq - np.where(t >= land, HOP[2] * np.exp(-(t - land) / 0.08) * np.cos(2 * math.pi * 2.5 * (t - land)), 0.0)
    return z, sq


def doll_shown(o, t):
    """Is each doll (count, n) seen at t: from half way through its swing out (SWING / 2 s before it is out: turned
    toward the lens, edge on) on; before that it lies folded across the one it hangs on (over the figure in the
    middle, for the first) and is not drawn (no doubled prints, nothing laid over her)."""
    t = np.asarray(t, float)
    out = []
    for when in unfold_times(o):
        if when is None:
            out.append(np.zeros(t.shape, bool))
        elif when == -math.inf:
            out.append(np.ones(t.shape, bool))
        else:
            out.append(t >= _land(o, when) - 0.5 * SWING)
    return np.array(out)


def hats_on(o, t):
    """Do the dolls wear their hats at t: from `hats` on (on the chain's steps)."""
    t = np.asarray(t, float)
    if o["hats"] is None:
        return np.zeros(t.shape, bool)
    return t >= _land(o, o["hats"])


def chain_card(name, o, roles, hands, z_hand, ends, objects):
    """The chain's card: use.anchor `hand_R`, `hand_L` (the end dolls' free hands, riding their empties, where they are
    when the chain is open) and `hold_R`, `hold_L` (the first dolls' inner hands, where the figure in the middle holds
    them, riding the chain's body), use.look `middle`, and `chain` (the numbers, the times, the objects)."""
    w = [doll_frame(hands, mirrored(p))[1] for p in range(1, o["count"] + 1)]
    zig = math.radians(o["zigzag"])
    reach = 0.5 * o["middle"] + float(sum(w)) * math.cos(zig)
    y_end = sum(-v * math.sin(zig) if p % 2 == 1 else 0.0 for p, v in enumerate(w, start=1)) + FOLD_GAP * o["count"]
    r4 = lambda v: [round(float(c), 4) for c in v]                                    # noqa: E731
    body = objects.get("body")
    anchor = [{"name": "hand_R", "point": r4((reach, y_end, z_hand)), "dir": [1.0, 0.0, 0.0],
               "normal": [0.0, -1.0, 0.0], "object": ends[0]},
              {"name": "hand_L", "point": r4((-reach, y_end, z_hand)), "dir": [-1.0, 0.0, 0.0],
               "normal": [0.0, -1.0, 0.0], "object": ends[1]},
              {"name": "hold_R", "point": r4((0.5 * o["middle"], 0.0, z_hand)), "dir": [-1.0, 0.0, 0.0],
               "normal": [0.0, -1.0, 0.0], "object": body},
              {"name": "hold_L", "point": r4((-0.5 * o["middle"], 0.0, z_hand)), "dir": [1.0, 0.0, 0.0],
               "normal": [0.0, -1.0, 0.0], "object": body}]
    times = unfold_times(o)
    return {"size": [round(2 * reach, 4), 0.05, round(o["height"] * (1 + HAT_SHARE), 4)], "origin": "floor_center",
            "front": "-Y", "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"anchor": anchor, "look": [{"name": "middle", "point": [0.0, 0.0, round(z_hand, 4)]}]},
            "chain": {"count": o["count"], "height": o["height"], "middle": o["middle"], "reach": round(reach, 4),
                      "zigzag": o["zigzag"], "widths": [round(float(v), 4) for v in w],
                      "out": [None if v is None else (None if v == -math.inf else round(v, 4)) for v in times],
                      "hop": list(o["hop"]), "hats": o["hats"], "objects": objects}}


# ===================================================================================================================
# the stick mask
# ===================================================================================================================
def mask_options(slots):
    """The stick mask's own slots (MASK) checked and filled; colour slots are left to the builder."""
    o = dict(MASK)
    p = slots.get("picture")
    if not isinstance(p, str) or not p:
        raise OfficeError(f"paper_stick_mask: picture = {p!r}: a picture file's path (a face, RGBA)")
    o["picture"] = p
    for k, lo, hi in (("height", 0.05, 2.0), ("stick", 0.0, 3.0)):
        if k in slots:
            o[k] = _num(slots[k], f"paper_stick_mask: {k}", lo, hi)
    if "seed" in slots:
        o["seed"] = int(slots["seed"])
    return o


def mask_picture(rgba):
    """The picture cropped to its figure (alpha over 0.5) with a margin of MASK_PAD of its height all round, so the
    card's rim of white card runs round the whole face (rows from the top); and the margin in pixels."""
    P = np.asarray(rgba, float)
    A = P[..., 3] > 0.5
    rows, cols = np.flatnonzero(A.any(1)), np.flatnonzero(A.any(0))
    if not len(rows):
        raise OfficeError("paper_stick_mask: the picture has no figure (its alpha is empty)")
    P = P[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    pad = max(2, int(round(MASK_PAD * P.shape[0])))
    return np.pad(P, ((pad, pad), (pad, pad), (0, 0))), pad


def mask_frame(shape, pad, height):
    """(metres a pixel, the axis column, the lift taking the card's bottom edge (z 0 of card_outline) to its frame):
    the figure (the picture less its margin `pad`) `height` m tall, the origin at the middle of the picture."""
    h, w = shape[:2]
    mpp = height / max(1, h - 2 * pad)
    return mpp, 0.5 * (w - 1), -0.5 * h * mpp


def stick_meshes(o, mat):
    """The dowel glued up the card's back (+y), from its bottom end (the hand's) up MASK_STICK[1] of the card's height
    past the card's bottom, in the mask's frame (the card's middle at the origin)."""
    r, share = MASK_STICK
    z0 = -0.5 * o["height"] - o["stick"]
    z1 = -0.5 * o["height"] + share * o["height"]
    prof = [(0.0, z0), (r, z0 + 0.002)] + [(r, z) for z in np.linspace(z0 + 0.004, z1 - 0.004, 12)] + \
        [(0.7 * r, z1), (0.0, z1)]
    return [_lathe(prof, 12, mat).apply(np.eye(3), (0.0, CARD + r, 0.0))]


def mask_card(name, o, roles, width):
    """The mask's card: use.look `face` (the card's middle), use.anchor `stick` (the stick's bottom end, where a hand
    holds it), and `mask` (its numbers)."""
    z0 = round(-0.5 * o["height"] - o["stick"], 4)
    return {"size": [round(width, 4), round(2 * (CARD + MASK_STICK[0]), 4), round(o["height"] + o["stick"], 4)],
            "origin": "keep", "front": "-Y", "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"anchor": [{"name": "stick", "point": [0.0, round(CARD + MASK_STICK[0], 4), z0],
                                "dir": [0.0, 0.0, -1.0], "normal": [0.0, -1.0, 0.0]}],
                    "look": [{"name": "face", "point": [0.0, 0.0, 0.0]}]},
            "mask": {"height": o["height"], "stick": o["stick"], "width": round(width, 4), "picture": o["picture"],
                     "objects": [f"{name}_card", f"{name}_stick"]}}
