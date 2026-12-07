"""A child's card theatre on a café table and its control cross (`card = "library:paper_toy_theatre"`; docs/design.md:
Props), numpy only: the numbers, the options, the cross's motion (lifted off the roof, tilted, rocked), its four threads
down through a slot in the roof, the card; and the step grid every paper toy of
this family keys on (this one, `paper_speech_balloon` in mkmmd/core/paper_balloon.py, `paper_coffee_cup` in
mkmmd/core/paper_cup.py). The meshes are mkmmd/blender/library/props/paper_toy_parts.py, the Blender side
paper_toy.py there.

The theatre's frame: its origin on the table under the middle of its base, its front (the opening) toward -Y, +X the
right as the lens sees it. A box of card 0.42 x 0.20 x 0.34: the front a proscenium (a low pediment over the roof with
a gilt medallion, a gilt band round the opening, a panel on each pillar), its opening 0.30 x 0.22 a true rectangle cut
clean (the picture of the stage inside is laid into it: `use.surface` `opening` and `picture`); behind the front a
scalloped valance hanging in front of the picture's top edge and two pleated curtains drawn back to the pillars; the
inside empty and light. The roof is open in the middle (a slot 0.18 x 0.12 under the cross, for the threads and the
fingertips that work them); its back edge is a straight paper edge a finger can hook over (`use.rest` `roof_back`).
The cross: two coffee stirrers crossed and tied, 0.14 across, lying over the slot; a thread knotted under each of its
four ends runs straight down through the slot into the box, behind the picture (where the picture's own threads come
out of its top edge, under the valance). Options `width` (0.42) and `clear` ([w, h]: a booth laid round a clear
opening of that size, see `layout`). `[[prop]] scale` scales all of it: its anchors, its colliders and every
distance below (they are in this frame).

The cross moves by its keys (`[[t, value], ...]`, eased from stop to stop as perform's `lean` is, mkmmd.core.perform.
eased_keys): `lift` metres above its place on the roof, `tilt` degrees it tips about the stirrer along Y (positive: its
end at the frame's left dips), `rock` degrees it swings sideways from a point `pivot` m above it, where the hands hold it
(positive: toward the frame's left, its left end rising as a swung control's does). A key's time is when the pose is
there: on the step grid, the step held on that moment's frame shows it."""
import math

import numpy as np

from . import stepped as ST
from .perform import eased_keys

EARLY = 0.01                   # s: what lands on a moment is there this much before the step held on its frame

# --- the theatre (metres, its frame)
SIZE = (0.42, 0.20, 0.34)      # width, depth, height to the roof
OPENING = (0.30, 0.22, 0.16)   # the opening's width, height and the height of its middle
FRONT_Y = -0.10                # the front's face
CARD_T = 0.003                 # the box's card
PAPER_T = 0.0012               # paper pieces (valance, curtains, trim)
PEDIMENT = (0.185, 0.021)      # the gable over the roof: its half width at the roof, its rise at the middle (1.5 cm at
#                                scale 0.7: it leaves her collar clear)
TRIM = (0.003, 0.016)          # the gilt band round the opening: from this far outside the opening to this far
VALANCE = (0.026, 0.010, 5)    # the scallops' lowest point and their cusps under the opening's top; how many (with its
#                                fringe its lowest point stays under a seventh of the opening's height: 0.0314)
CURTAIN = (0.118, 0.141, 0.12, 0.172, 4)   # a curtain's inner edge at its top and at the tie (|x|), the tie's height,
#                                            its outer edge (|x|, behind the pillar), its accordion folds
PICTURE_Y = -0.082             # where the picture of the stage stands: behind the valance and the curtains
PICTURE = (0.34, 0.26)         # the picture's size there (it overscans the opening, seen from the side too)
SLOT = (0.09, -0.06, 0.06)     # the open slot in the roof: its half width, its front and back (y); the stirrer along Y
#                                (0.14) lies across it, its ends on the roof
THREAD_END = 0.27              # the threads run straight down to this height inside (the picture's top edge is 0.29)
REST = (0.0, 0.0)              # where the cross lies on the roof (its middle, over the slot)
STIRRER = (0.14, 0.0065, 0.0016)   # a coffee stirrer at the toy's scale: length, width, thickness
KNOT = (0.062, 0.050)          # a thread is knotted this far out from the crossing: on the hand bar, on the other
HANDS = 0.034                  # where her fingers hold the hand bar, this far out from the crossing
# her hands: where her fingertips hold the hand bar, in the cross's frame (each an empty riding it, `<name>_<key>`); and
# where her wrists rest, in the theatre's frame: on the roof's back edge, as low as a wrist can lie there, her fingers
# reaching forward and down to the cross (they lift with it, the wrists stay down: the hands stay under her chin)
HOLDS = {"hand_L": (HANDS, 0.0, 2.0 * 0.0016), "hand_R": (-HANDS, 0.0, 2.0 * 0.0016)}
WRISTS = {"wrist_L": (0.086, 0.11, 0.366), "wrist_R": (-0.086, 0.11, 0.366)}
PIVOT = 0.08                   # m over the cross: the point a rock swings it about (her wrists)
THREAD_R = 0.0008              # the threads' radius (1.6 mm thick)

# the four threads: where each is knotted under the cross (her left at +X, her right at -X, the head's at the front end
# of the stirrer along Y, the back's at its back end); each runs straight down from there into the box
THREADS = {"head": (0.0, -KNOT[1]), "back": (0.0, KNOT[1]), "L": (KNOT[0], 0.0), "R": (-KNOT[0], 0.0)}

ROLES = {"front": "love", "box": "love:text:0.3", "trim": "gold", "panel": "rose", "valance": "pine",
         "fringe": "gold", "curtain": "rose:love:0.3", "inside": "surface", "medal": "gold", "star": "surface",
         "wood": "gold:base:0.66", "thread": "text"}
MATS = tuple(ROLES)

THEATRE = {"lift": (), "tilt": (), "rock": (), "pivot": PIVOT, "thread_r": THREAD_R, "width": SIZE[0], "clear": None,
           "step": 0.0, "step_from": 0.0, "on": (), "seed": 1}
FRINGE = 0.0035                # the valance's gilt fringe shows this far under its scallops
TASSEL = (0.0026, 0.0042, 0.0055)   # a gilt drop at each cusp: half width, half height, its middle under the cusp
SILL = 0.04                    # a booth's clear opening stands this high over the base
SIDE = 0.012                   # a booth's curtains show this much beside its clear opening, in the hole


class ToyError(ValueError):
    """A paper toy's slots the builder cannot use."""


# ===================================================================================================================
# options
# ===================================================================================================================
def number(v, what, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ToyError(f"{what} = {v!r}: a number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ToyError(f"{what} = {v!r}: between {lo} and {hi}")
    return float(v)


def times(v, what):
    """A clip second or a list of them, rising."""
    v = [v] if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if not isinstance(v, (list, tuple)):
        raise ToyError(f"{what} = {v!r}: a clip second or a list of them")
    out = tuple(number(x, what) for x in v)
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ToyError(f"{what} = {list(v)!r}: rising clip seconds")
    return out


def keys(v, what, lo=None, hi=None, width=2):
    """[[t, value], ...] (`width` - 1 values a key), the times rising."""
    if not isinstance(v, (list, tuple)) or not all(isinstance(k, (list, tuple)) and len(k) == width for k in v):
        raise ToyError(f"{what} = {v!r}: [[t, " + ", ".join(["value"] * (width - 1)) + "], ...]")
    out = tuple((number(k[0], what),) + tuple(number(x, what, lo, hi) for x in k[1:]) for k in v)
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise ToyError(f"{what}: the keys' times rise")
    return out


def grid_options(o, slots, what):
    """`step`, `step_from` and `on` (clip seconds the grid is re-phased at, as [[stepped]] `on` is) into `o`."""
    if "step" in slots:
        o["step"] = number(slots["step"], f"{what}: step", 0.0, 240.0)
    if "step_from" in slots:
        o["step_from"] = number(slots["step_from"], f"{what}: step_from")
    if "on" in slots:
        o["on"] = times(slots["on"], f"{what}: on")
    if "seed" in slots:
        o["seed"] = int(number(slots["seed"], f"{what}: seed"))
    return o


def theatre_options(slots):
    """The theatre's own slots (THEATRE) checked and filled; colour slots are left to the builder."""
    o = dict(THEATRE)
    for k in ("lift", "tilt", "rock"):
        if k in slots:
            o[k] = keys(slots[k], f"paper_toy_theatre: {k}", *({"lift": (0.0, 0.6)}.get(k, (-60.0, 60.0))))
    if "pivot" in slots:
        o["pivot"] = number(slots["pivot"], "paper_toy_theatre: pivot", 0.0, 1.0)
    if "thread_r" in slots:
        o["thread_r"] = number(slots["thread_r"], "paper_toy_theatre: thread_r", 0.0002, 0.005)
    if "width" in slots:
        o["width"] = number(slots["width"], "paper_toy_theatre: width", 0.1, 1.0)
    if slots.get("clear") is not None:
        c = slots["clear"]
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            raise ToyError(f"paper_toy_theatre: clear = {c!r}: [w, h], the clear opening (the theatre's metres)")
        o["clear"] = tuple(number(v, "paper_toy_theatre: clear", 0.02, 0.4) for v in c)
    return grid_options(o, slots, "paper_toy_theatre")


def layout(o):
    """The theatre's measures (its frame) from its options: `width`; `hole` (the opening cut in the front: w, h, the
    height of its middle); `clear` (w, h, z: the clear rectangle a picture fills, or None); `valance` (its scallops'
    lowest point and cusps under the hole's top, how many); `curtain` (the inner edge's x at the top and at the tie,
    the tie's height, the outer edge, the folds, the paper gathered, whether the inner edge swags in); `pediment`;
    `medal` (radius, the height of its middle); `star` (radius). Without `clear`: the 15:11 theatre (OPENING,
    VALANCE, CURTAIN). With `clear` [w, h]: a booth laid round that rectangle: the curtains' inner edges straight down
    its sides, the valance's lowest point (its fringe and drops) just over its top and at most a tenth of its height
    under the hole's top, the hole round them both, standing SILL over the base. A front too small for it is refused."""
    width, h = o["width"], SIZE[2]
    k = min(1.0, width / SIZE[0])
    ped = (PEDIMENT[0] * width / SIZE[0], PEDIMENT[1])
    if o["clear"] is None:
        hole, clear, val, cur = OPENING, None, VALANCE, CURTAIN + (1.06, True)
    else:
        cw, ch = o["clear"]
        drop = min(0.09 * ch, 0.03)                    # the valance's lowest point under the hole's top
        low = drop - FRINGE
        hw, hh = cw / 2 + SIDE, ch + drop + 0.001
        hole, clear = (2 * hw, hh, SILL + hh / 2), (cw, ch, SILL + ch / 2)
        val = (low, 0.4 * low, max(2, int(round((2 * hw + 0.03) / 0.06))))
        x_in = cw / 2 + 0.0025                            # its tie band stays outside the clear opening too
        cur = (x_in, x_in, SILL + 0.4 * ch, hw + 0.022, 3, 1.25, False)
    r = 0.017 * k
    zc = max(h - 0.012, hole[2] + hole[1] / 2 + TRIM[1] + r + 0.002)
    if hole[0] / 2 + TRIM[1] + 0.006 > width / 2 or cur[3] + 0.003 > width / 2 - CARD_T:
        raise ToyError(f"paper_toy_theatre: width = {width:g} is too narrow for its opening ({hole[0]:.3f} wide)")
    if hole[2] - hole[1] / 2 - TRIM[1] < 0.005 or zc + r > h + ped[1] * (1.0 - r / ped[0]) - 0.0005:
        raise ToyError(f"paper_toy_theatre: the opening ({hole[1]:.3f} high) does not fit the front ({h:g} high)")
    return {"width": width, "hole": hole, "clear": clear, "valance": val, "curtain": cur, "pediment": ped,
            "medal": (r, zc), "star": 0.011 * k,
            "thread_end": THREAD_END if clear is None else hole[2] + hole[1] / 2 - 0.004}


# ===================================================================================================================
# the step grid
# ===================================================================================================================
class Grid:
    """The frames a paper toy is keyed on: every frame (`step` 0, LINEAR), or `step` poses a second on a grid through
    clip second `step_from`, re-phased at each of `on` (a pose ON it, then every fps / step frames after it, as
    [[stepped]] `on` does: mkmmd.core.stepped.phased), each keyed CONSTANT half a frame before its frame. `keys` (Blender
    frames to key), `times` (the clip second each step shows), `interp`, `arrive(t)` (when what is there ON clip
    second t must be there: a hair before the step held on t's frame, floor(t x fps); a step that starts on the frame t
    rounds to, as an `on` moment's does, is that step)."""

    def __init__(self, frame_start, frame_end, frame0, fps, step=0.0, step_from=0.0, on=()):
        self.frame0, self.fps, self.step, self.frame_end = float(frame0), float(fps), float(step), int(frame_end)
        if step <= 0.0:
            f = np.arange(frame_start, frame_end + 1, dtype=float)
            self.frames, self.keys, self.interp = f, f, "LINEAR"
        else:
            if step > fps:
                raise ToyError(f"step = {step:g} poses a second is more than the scene's {fps:g} frames")
            period = fps / step
            origin = int(round(frame0 + step_from * fps))
            lo = int(round(origin - (math.ceil((origin - frame_start) / period) + 1) * period))
            marks = [frame0 + t * fps for t in on] + [origin]
            g = np.array(ST.phased(lo, int(frame_end) + 2, fps, step, marks), float)
            first = g[g <= frame_start].max()
            g = np.concatenate([[first], g[(g > frame_start) & (g <= frame_end)]])
            self.frames = g
            self.keys = g - 0.5
            self.keys[0] = frame_start - 0.5
            self.interp = "CONSTANT"
        self.times = (self.frames - self.frame0) / self.fps

    def frame_of(self, t):
        return math.floor(self.frame0 + t * self.fps + 1e-6)

    def arrive(self, t):
        f = self.frame_of(t)
        if self.step > 0.0:
            r = int(round(self.frame0 + t * self.fps))
            if r in self.frames:
                f = r
            held = self.frames[self.frames <= f]
            f = held.max() if len(held) else f
        return (f - self.frame0) / self.fps - EARLY

    def until(self, t):
        """When a window ending at clip second t closes: arrive(t), never (inf) for a t past the scene's last frame, so
        a window to the clip's end stays open through its last frame (the loop's wrap)."""
        return math.inf if self.frame_of(t) > self.frame_end else self.arrive(t)


def ease_keys(grid, t, ks):
    """eased_keys over the clip seconds t of keys whose times are moved onto the grid (each there ON its moment)."""
    if not ks:
        return np.zeros(len(np.atleast_1d(t)))
    return eased_keys(t, [[grid.arrive(k[0]), k[1]] for k in ks])


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def rot_y(b, v):
    """Vectors v (3,) turned by the angles b (n,) about Y: (n, 3)."""
    c, s = np.cos(b), np.sin(b)
    return np.stack([v[0] * c + v[2] * s, np.full(len(b), v[1]), -v[0] * s + v[2] * c], 1)


def aim(p, q):
    """XYZ Euler angles (n, 3) that turn -Z toward q - p (rows), and the distances (n,)."""
    d = np.asarray(q, float) - np.asarray(p, float)
    n = np.linalg.norm(d, axis=-1)
    u = d / np.maximum(n, 1e-12)[..., None]
    a = np.arcsin(np.clip(u[..., 1], -1.0, 1.0))
    b = np.arctan2(-u[..., 0], -u[..., 2])
    return np.stack([a, b, np.zeros_like(a)], -1), n


# ===================================================================================================================
# the cross and its threads
# ===================================================================================================================
def rest_point():
    return np.array([REST[0], REST[1], SIZE[2]])


def cross_motion(o, grid, t):
    """(the cross's place (n, 3), its turn about Y (n,)) in the theatre's frame at the clip seconds t: lifted, rocked
    about the point `pivot` over it, tilted about its own middle."""
    t = np.asarray(t, float)
    lift = ease_keys(grid, t, o["lift"])
    tilt = np.radians(ease_keys(grid, t, o["tilt"]))
    rock = np.radians(ease_keys(grid, t, o["rock"]))
    h = o["pivot"]
    base = rest_point()[None] + np.stack([np.zeros(len(t)), np.zeros(len(t)), lift], 1)
    loc = base + np.stack([-h * np.sin(rock), np.zeros(len(t)), h - h * np.cos(rock)], 1)
    return loc, rock - tilt


def knots(loc, turn):
    """{thread: (n, 3)} where each thread is tied under the cross."""
    return {k: loc + rot_y(turn, np.array([kx, ky, -0.0002])) for k, (kx, ky) in THREADS.items()}


def thread_ends(o):
    """{thread: (3,)} where each thread ends inside the box: straight under its knot as the cross lies, behind the
    valance (never down into a booth's clear opening)."""
    z = layout(o)["thread_end"]
    return {k: np.array([REST[0] + kx, REST[1] + ky, z]) for k, (kx, ky) in THREADS.items()}


def threads(o, grid, t):
    """{thread: (euler (n, 3), length (n,), knot (n, 3))}: each thread an object at its knot whose -Z runs down
    through the slot to its end inside."""
    loc, turn = cross_motion(o, grid, t)
    K, E = knots(loc, turn), thread_ends(o)
    out = {}
    for k in THREADS:
        e, n = aim(K[k], E[k][None])
        out[k] = (e, n, K[k])
    return out


# ===================================================================================================================
# the card
# ===================================================================================================================
def card(name, o, roles, objects, colliders):
    """The theatre's card: use.anchor the opening's corners (`opening_tl`, `_tr`, `_bl`, `_br`, on the front's face)
    and the picture's (`picture_tl`, `_tr`, `_bl`, `_br`: the clear rectangle a picture fills, on its plane),
    `roof` (the middle of the roof), `cross_rest` (where the cross lies), `slot` (the middle of the roof's open slot),
    `cross` and her hands' places on the cross (`hand_L` at +X and `hand_R` where her fingertips hold the hand bar,
    `wrist_L` and `wrist_R` where her wrists rest on the roof's back edge for that; the hands ride empties under
    `<name>_cross`, the wrists stay with the theatre); use.surface
    `opening` (the opening on the front's face) and `picture` (where a picture of the stage stands, behind the valance
    and the curtains, overscanning the opening); use.rest `roof_back` (the roof's back edge, for fingers hooked over
    it); use.look `opening`, `cross`."""
    lay = layout(o)
    w, d, h = lay["width"], SIZE[1], SIZE[2]
    ow, oh, oz = lay["hole"]
    pw, ph, pz = lay["clear"] or (PICTURE[0], PICTURE[1], oz)
    y = FRONT_Y
    corners = {"opening_tl": (-ow / 2, y, oz + oh / 2), "opening_tr": (ow / 2, y, oz + oh / 2),
               "opening_bl": (-ow / 2, y, oz - oh / 2), "opening_br": (ow / 2, y, oz - oh / 2),
               "picture_tl": (-pw / 2, PICTURE_Y, pz + ph / 2), "picture_tr": (pw / 2, PICTURE_Y, pz + ph / 2),
               "picture_bl": (-pw / 2, PICTURE_Y, pz - ph / 2), "picture_br": (pw / 2, PICTURE_Y, pz - ph / 2)}
    cross = objects["cross"]
    rest = rest_point()
    anchors = [{"name": k, "point": [round(v, 4) for v in p], "dir": [0.0, -1.0, 0.0], "normal": [0.0, -1.0, 0.0]}
               for k, p in corners.items()]
    anchors += [{"name": "roof", "point": [0.0, 0.0, h], "dir": [0.0, -1.0, 0.0], "normal": [0.0, 0.0, 1.0]},
                {"name": "cross_rest", "point": [REST[0], REST[1], h], "dir": [1.0, 0.0, 0.0],
                 "normal": [0.0, 0.0, 1.0]},
                {"name": "slot", "point": [0.0, round(0.5 * (SLOT[1] + SLOT[2]), 4), h], "dir": [1.0, 0.0, 0.0],
                 "normal": [0.0, 0.0, 1.0]},
                {"name": "cross", "point": [REST[0], REST[1], h], "object": cross, "dir": [1.0, 0.0, 0.0],
                 "normal": [0.0, 0.0, 1.0]}]
    anchors += [{"name": k, "point": [round(float(v), 4) for v in rest + np.array(off)], "object": objects[k],
                 "dir": [1.0 if off[0] > 0 else -1.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]} for k, off in HOLDS.items()]
    anchors += [{"name": k, "point": list(p), "dir": [0.0, -1.0, 0.0], "normal": [0.0, 0.0, 1.0]}
                for k, p in WRISTS.items()]
    use = {"anchor": anchors,
           "surface": [{"name": "opening", "center": [0.0, y, oz], "normal": [0.0, -1.0, 0.0], "up": [0.0, 0.0, 1.0],
                        "size": [ow, oh]},
                       {"name": "picture", "center": [0.0, PICTURE_Y, round(pz, 4)], "normal": [0.0, -1.0, 0.0],
                        "up": [0.0, 0.0, 1.0], "size": [round(pw, 4), round(ph, 4)]}],
           "rest": [{"name": "roof_back", "type": "edge", "a": [-w / 2, y + d, h], "b": [w / 2, y + d, h],
                     "normal": [0.0, 0.0, 1.0]}],
           "look": [{"name": "opening", "point": [0.0, y, oz]},
                    {"name": "cross", "point": [REST[0], REST[1], h], "object": cross}]}
    return {"size": [w, d, round(h + PEDIMENT[1], 4)], "origin": "floor_center", "front": "-Y", "slots": dict(roles),
            "use": use, "colliders": colliders,
            "toy": {"lift": [list(k) for k in o["lift"]], "tilt": [list(k) for k in o["tilt"]],
                    "rock": [list(k) for k in o["rock"]], "objects": objects}}
