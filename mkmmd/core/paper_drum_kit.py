"""The paper drum kit (`card = "library:paper_drum_kit"`; docs/design.md: Props), numpy only: the options, the layout,
the pieces (card and paper, as the paper theatre's things are), the struck motion and the card. The Blender side is
mkmmd/blender/library/props/paper_drum_kit.py; a flat piece is a paper_theatre Plate (scissor-cut, rolled, meshed there
by paper_theatre_parts.plate_mesh), a rolled or bent piece a shell Mesh made here.

A small toy kit sized for a seated figure 1.4 to 1.5 m tall (short arms: everything a stick tip strikes within about
0.55 m of her shoulders), the kin of the paper café's chair and table. Its frame: origin on the floor under the middle of
the footprint (about 1.03 m across x by 0.81 m along y, the stool included), front -Y; the drummer sits on the stool at +Y
facing -Y, her left +X. A right-handed kit:

  * the stool: a round seat of card (a domed paper top, a band of card round its edge) on three bent strips of card
    joined by a ring;
  * the kick: a band of card rolled into a drum lying along y, a paper head glued on each end and a contrasting hoop
    band round each, brass split pins round the shell, two card spurs; its batter head looks at her (+Y). Its pedal
    under her right foot: a card base, a footboard hinged at its heel with a paper strap from its toe over the cam, two
    card posts holding the axle and the beater (a rolled paper shaft and a felt ball);
  * the snare: a shallow drum of card (heads, hoops, pins) in the basket of a stand of a rolled paper tube on three
    card legs, in front of her a little to her left, between her knees;
  * the hi-hat at her left: two discs of gold card with a slight bow and pencil lathe rings (the lower one bell down),
    on a tube on three legs, its footboard under her left foot;
  * one cymbal on a stand at her right front, tilted toward her;
  * two sticks of rolled paper, each its own object with its origin at its grip.

Slots (besides the colour roles): `kick`, `snare`, `hat`, `cymbal` (clip seconds of the hits), `open` ([[from, to], ...]
clip seconds the hat is open: its top lifted, closed on the lower one outside them), `step` (12) and `step_from` (0.0),
`seed`. The struck motion is keyed at build, each part ON its hit, never after it: the beater in (from BEATER[2] degrees
back) and the footboard down ON a kick, the batter head giving; the beater back up between kicks and lifting further back
before the next one (it sets off early); the snare head giving ON its hit and the drum shivering; the closed hat tipping
ON a hat hit and settling; the cymbal tipping ON its hit, its struck edge down, and swinging back, damped. Poses are held
on a step grid re-phased at every hit (`grid`: mkmmd.core.stepped.phased), so each hit is drawn ON its own frame."""
import math
from collections import namedtuple

import numpy as np

from . import paper_cafe as PC
from . import paper_theatre as PT
from . import shell as S
from . import stepped as ST

ROLES = {"kick_shell": "love", "snare_shell": "foam", "hoop": "gold", "head": "base", "cymbal_card": "gold:base:0.3",
         "cymbal_line": "gold:text:0.55", "stand": "iris", "leg": "pine", "pedal": "overlay:text:0.25",
         "stool": "pine:text:0.2", "seat": "rose", "stick": "gold:surface:0.55", "beater": "love:base:0.35",
         "brad": "gold"}
MATS = tuple(ROLES)
OPTIONS = {"kick": (), "snare": (), "hat": (), "cymbal": (), "open": (), "step": 12.0, "step_from": 0.0, "seed": 1}

# ---------------------------------------------------------------------------------------------------------- the layout
# Laid out round the drummer with the stool at y = 0.27, then the frame moved OFF_Y so its origin is under the middle of
# the footprint.
OFF_Y = -0.037
STOOL = (0.0, 0.27 + OFF_Y, 0.42, 0.14, 0.155)   # the seat's centre x, y, its top, its radius, the legs' spread
HIP = (0.0, STOOL[1] + 0.03, STOOL[2] + 0.075)   # her hips over the seat (as paper_cafe's chair: 7.5 cm over it)
KICK = (-0.07, -0.135 + OFF_Y, 0.21, 0.22)       # its axis' x, the batter head's plane (y), the shell's radius, depth
HOOP = (0.025, 0.007)                            # a hoop band: its width, its card
SHELL_T = 0.004                                  # a shell's card
HEAD_T = 0.0015                                  # a head's paper
KICK_Z = KICK[2] + 0.004 + 0.5 * HOOP[1]         # the kick rests on its hoops
BOARD = (0.23, 0.072, 0.006)                     # a footboard: length, width, card
PEDAL = (0.115 + OFF_Y, 0.022, 16.0, 11.6)       # the kick pedal: its heel's hinge (y, z), the board up and down (deg)
AXLE = (KICK[1] + 0.045, 0.135)                  # the beater's axle (y, z)
BEATER = (0.11, 0.018, 40.0, 6.0)                # the shaft to the ball's middle, the ball's radius, how far back it
#                                                  rests from the head (deg) and how much further it lifts before a kick
CAM_R = 0.024                                    # the cam the strap runs over
SNARE = (0.12, -0.04 + OFF_Y, 0.56, 0.15, 0.06)  # the strike point x, y (3.5 cm toward her from the middle), the head's
#                                                  top, its radius, the shell's depth
HAT = (0.30, -0.03 + OFF_Y, 0.76, 0.14, 0.03)    # the strike point x, y, z, the cymbals' radius, the open lift
HAT_BOARD = (0.23, 0.035, 0.024, 6.0)            # the hat's footboard: length, toe off the stand, hinge z, closed (deg)
CYMBAL = (-0.30, -0.12 + OFF_Y, 0.92, 0.16, 15.0)  # the strike point x, y, z, radius, tilt toward her (deg)
CARD_T = 0.0025                                  # a cymbal's card
BOW = {"hat": 0.012, "cymbal": 0.014}            # how far a cymbal's rim falls below its bell's foot
BELL = (0.2, 0.012)                              # a bell: its share of the radius, its height
STICK = (0.30, 0.075, 0.006)                     # a stick: length, its grip from the butt, radius
HOLD = 0.09                                      # the part of a stick a fist may hold
HOVER = 0.10                                     # a stick's tip over its anchor at rest
READY = {"L": ((0.25, 0.12 + OFF_Y), 0.715), "R": ((0.08, 0.10 + OFF_Y), 0.82)}   # where her fists are ready (xy, z)
HUB_Z = {"snare": 0.15, "hat": 0.13, "cymbal": 0.15}   # where a stand's legs meet its tube
SPREAD = 0.135                                   # a stand's legs on the floor, from its tube
LEGS = {"snare": (90.0, 190.0, 310.0), "hat": (65.0, 185.0, 305.0), "cymbal": (60.0, 180.0, 300.0),
        "stool": (90.0, 210.0, 330.0)}           # the azimuths of the legs (deg from +X)

# ---------------------------------------------------------------------------------------------------------- the motion
RETURN = 0.045                 # s: the beater's way back up from the head
LEAD = 0.15                    # s before a kick the beater starts lifting further back
GIVE = {"kick": (0.9, 0.06, 6.0), "snare": (0.9, 0.05, 7.0)}   # a head's dome given ON the hit (share), decay (s), Hz
DOME = {"kick": 0.004, "snare": 0.003}           # a head's dome at rest (m)
SHIVER = (0.8, 0.12, 11.0, 0.0012)               # the snare's shiver: deg, decay (s), Hz, and its dip (m)
HAT_TIP = (3.5, 0.1, 3.5)      # deg ON a hat hit (the pair when closed, the top alone when open), decay (s), Hz
CYMBAL_TIP = (10.0, 0.3, 1.5)  # deg ON a cymbal hit (the struck edge down), decay (s), Hz: still in about 0.8 s
EPS = 1e-6

Part = namedtuple("Part", "key parent loc rot pieces pins card")   # an object: its name after `<name>_`, its parent's
#   key (None: the root), location and XYZ Euler (rad) at rest, its pieces (Mesh or Plate) and split pins ((point,
#   normal)) in its own frame, and whether it is flat card (form-exempt)


class KitError(ValueError):
    """paper_drum_kit's slots the builder cannot use."""


def _times(v, what):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, (list, tuple)):
        raise KitError(f"paper_drum_kit: {what} = {v!r}: a clip second or a list of them")
    return tuple(sorted(PT._number(x, f"paper_drum_kit: {what}") for x in v))


def options(slots):
    """The kit's own slots (OPTIONS) checked and filled; colour slots are left to the builder."""
    o = dict(OPTIONS)
    for k in ("kick", "snare", "hat", "cymbal"):
        o[k] = _times(slots.get(k, ()), k)
    w = slots.get("open", ())
    if not isinstance(w, (list, tuple)) or not all(isinstance(x, (list, tuple)) and len(x) == 2 for x in w):
        raise KitError(f"paper_drum_kit: open = {w!r}: a list of [from, to] clip seconds")
    ws = sorted((PT._number(a, "paper_drum_kit: open"), PT._number(b, "paper_drum_kit: open")) for a, b in w)
    if any(b <= a for a, b in ws) or any(c[0] < p[1] for p, c in zip(ws, ws[1:])):
        raise KitError(f"paper_drum_kit: open = {w!r}: each window's `to` after its `from`, the windows apart")
    o["open"] = tuple(ws)
    for k in ("step", "step_from"):
        if k in slots:
            o[k] = PT._number(slots[k], f"paper_drum_kit: {k}", 0.0 if k == "step" else None,
                              240.0 if k == "step" else None)
    if "seed" in slots:
        o["seed"] = int(slots["seed"])
    return o


# ======================================================================================================== geometry help
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _yaw(d):
    """The turn about Z (rad) that takes +Y to the horizontal direction d."""
    return math.atan2(-float(d[0]), float(d[1]))


def _euler(axis):
    """XYZ Euler (rad) of a turn that takes +Z to the unit `axis` (no roll about it)."""
    a = _unit(axis)
    p = math.acos(max(-1.0, min(1.0, float(a[2]))))
    return (p, 0.0, math.atan2(float(a[0]), -float(a[1])) if math.hypot(a[0], a[1]) > 1e-9 else 0.0)


def _R(rot):
    """The 3x3 matrix of an XYZ Euler (rad)."""
    return S.rot_matrix(*(math.degrees(v) for v in rot))


def _local(p, loc, rot):
    """A point of the parent's frame in the frame of an object at loc, rot."""
    return _R(rot).T @ (np.asarray(p, float) - np.asarray(loc, float))


def _solid(m):
    return m if m.volume() > 0 else m.flip()


def _circle(r, z, n=72):
    a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)


def _band(r, z0, z1, thick, mat, n=72):
    """A band of card rolled into a ring about +Z: its middle at radius r, from z0 to z1."""
    return _solid(S.sweep(_circle(r, 0.5 * (z0 + z1), n), S.rrect(thick, z1 - z0, 0.4 * thick, 2), up=(0, 0, 1),
                          closed=True, mat=mat).weld())


def _head(r, dome, mat):
    """A paper head: a disc on z = 0 domed up by `dome`."""
    return _solid(S.rounded_panel(S.ellipse(r, r, 72), HEAD_T, r_edge=0.0006, n=2, dome=dome, mat=mat))


def _tube(p0, p1, r, mat, sides=12):
    return _solid(S.tube(np.array([p0, p1], float), r, sides=sides, mat=mat))


def _strip(points, up, mat, width=0.024, thick=0.006, n=12):
    """A strip of card bent through the points (paper_cafe's), its broad face square to `up`."""
    return _solid(PC._strip(PC._curve(points, n), up, mat, width=width, thick=thick))


def _ball(c, r, mat, seg=20):
    a = np.linspace(0.0, math.pi, 10)
    return _solid(S.lathe(np.stack([r * np.sin(a), -r * np.cos(a)], 1), seg=seg, mat=mat).moved(c))


def bow(kind, r):
    """A cymbal's top face (z) at radius r from its middle: the bell over the foot of the bell (z = 0), the bow falling to
    -BOW at the rim."""
    R = HAT[3] if kind == "hat" else CYMBAL[3]
    rb, hb = BELL[0] * R, BELL[1]
    r = np.asarray(r, float)
    bell = hb * np.clip(1.0 - (r / rb) ** 2, 0.0, 1.0) ** 0.7
    fall = -BOW[kind] * np.clip((r - rb) / (R - rb), 0.0, 1.0) ** 1.4
    return np.where(r < rb, bell, fall)


def cymbal_mesh(kind, mat, line):
    """A disc of gold card with a slight bow and its bell up, pencil lathe rings on its face; its origin on the axis at
    the bell's foot."""
    R = HAT[3] if kind == "hat" else CYMBAL[3]
    r = np.concatenate([np.linspace(0.0, BELL[0] * R, 7), np.linspace(BELL[0] * R, R, 15)[1:]])
    z = bow(kind, r)
    prof = [(float(a), float(b) - CARD_T) for a, b in zip(r, z)]
    prof += [(R + 0.5 * CARD_T, float(z[-1]) - 0.5 * CARD_T)]
    prof += [(float(a), float(b)) for a, b in zip(r[::-1], z[::-1])]
    disc = _solid(S.lathe(np.array(prof), seg=72, mat=mat))
    rings = []
    for f in (0.32, 0.45, 0.58, 0.7, 0.81, 0.9):
        rr = f * R
        lift = float(bow(kind, rr)) + 0.0005
        rings.append(_solid(S.sweep(_circle(rr, lift, 96), S.rrect(0.0012, 0.0004, 0.00015, 1), up=(0.0, 0.0, 1.0),
                                    closed=True, mat=line).weld()))
    return S.merge([disc] + rings)


def pin(mat):
    """A brass split pin's domed head on a surface at the origin (its face along +z), the shank into it."""
    prof = [(0.0, -0.006), (0.0012, -0.006), (0.0012, -0.0003), (0.0045, -0.0003)]
    prof += [(0.0045 * math.cos(a), 0.0022 * math.sin(a)) for a in np.linspace(0.0, 0.5 * math.pi, 7)[:-1]]
    return _solid(S.lathe(np.array(prof + [(0.0, 0.0022)]), seg=16, mat=mat))


def _legs(kind, c, top, mat, spread=SPREAD):
    """A stand's three legs of card: from its hub on the tube down and out to the floor."""
    out = []
    for az in LEGS[kind]:
        a = math.radians(az)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        p0 = np.array([c[0], c[1], top]) + 0.012 * d
        p2 = np.array([c[0], c[1], 0.004]) + spread * d
        p1 = 0.5 * (p0 + p2) + np.array([0.0, 0.0, 0.012]) + 0.01 * d
        out.append(_strip([p0, p1, p2], np.cross(d, (0.0, 0.0, 1.0)), mat, width=0.016, thick=0.005))
    return out


def _board_plate(length, width, role):
    """A footboard of card, hinged at its heel at the origin, lying along -y from it (its top at z = BOARD[2])."""
    P = S.rrect(width, length + 0.012, 0.02, 4) + (0.0, 0.006 - 0.5 * length)
    R = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))        # plate (x, y, z) -> (x, z, -y): faces up
    return PT._plate(role, P, -BOARD[2], BOARD[2], PT.SNIP_FINE, frame=(R, (0.0, 0.0, 0.0)))


def _flat(outline, z, role, thick=0.004):
    """A flat piece of card lying on z (its top at z + thick): `outline` (x, y) in the object's frame."""
    P = np.asarray(outline, float)
    R = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    return PT._plate(role, P, -thick, thick, PT.SNIP_FINE, frame=(R, (0.0, 0.0, z)))


# ============================================================================================================ layout
def hat_layout():
    """The hi-hat: (middle (x, y), the top cymbal's foot z when closed, the bottom's foot z, unit d toward her)."""
    sx, sy, sz, R, _lift = HAT
    d = _unit([HIP[0] - sx, HIP[1] - sy])
    c = np.array([sx, sy]) - (R - 0.04) * d
    top = sz - float(bow("hat", R - 0.04))
    bottom = top - 2.0 * (BOW["hat"] + CARD_T)
    return c, top, bottom, d


def cymbal_layout():
    """The cymbal: (its pivot (the bell's foot, 3d), yaw (rad), unit n its face's normal, unit e in its face toward her)."""
    sx, sy, sz, R, tilt = CYMBAL
    d = _unit([HIP[0] - sx, HIP[1] - sy])
    t = math.radians(tilt)
    n = np.array([d[0] * math.sin(t), d[1] * math.sin(t), math.cos(t)])
    e = np.array([d[0] * math.cos(t), d[1] * math.cos(t), -math.sin(t)])
    c = np.array([sx, sy, sz]) - (R - 0.05) * e - float(bow("cymbal", R - 0.05)) * n
    return c, _yaw(d), n, e


def snare_centre():
    """The snare's middle (x, y): 3.5 cm from its strike point away from her."""
    s = np.array([SNARE[0], SNARE[1]])
    return s - 0.035 * _unit([HIP[0] - s[0], HIP[1] - s[1]])


def beater_hit():
    """The beater's angle about the axle (rad, + toward the head) when its ball meets the batter head."""
    return math.asin((AXLE[0] - KICK[1] - BEATER[1]) / BEATER[0])


def hat_board_layout():
    """The hat's footboard: (its hinge (x, y, z), unit u from the stand toward her, yaw (rad))."""
    c, _t, _b, _d = hat_layout()
    u = _unit([HIP[0] + 0.075 - c[0], HIP[1] - c[1]])
    toe = c + HAT_BOARD[1] * u
    hinge = toe + HAT_BOARD[0] * math.cos(math.radians(HAT_BOARD[3])) * u
    return np.array([hinge[0], hinge[1], HAT_BOARD[2]]), u, _yaw(u)


def hat_open_deg():
    """The hat's footboard up (open): its toe the lift higher than closed."""
    L, _toe, _z, closed = HAT_BOARD
    return math.degrees(math.asin(math.sin(math.radians(closed)) + HAT[4] / L))


def ball_point(hinge, yaw, deg, along=0.14):
    """The ball-of-foot point on a footboard (its top, `along` from the hinge toward the toe) at `deg` up."""
    p = np.array([0.0, -along * math.cos(math.radians(deg)), along * math.sin(math.radians(deg))])
    p = p + BOARD[2] * np.array([0.0, math.sin(math.radians(deg)), math.cos(math.radians(deg))])
    return np.asarray(hinge, float) + _R((0.0, 0.0, yaw)) @ p


def anchors():
    """{name: (point, unit dir, unit normal, object key)} in the kit's frame, at rest."""
    c, top, _b, d = hat_layout()
    hat = np.array([HAT[0], HAT[1], HAT[2]])
    snare = np.array([SNARE[0], SNARE[1], SNARE[2] + HEAD_T + DOME["snare"] * (1.0 - (0.035 / SNARE[3]) ** 2)])
    cy, _yaw_c, n, _e = cymbal_layout()
    cym = np.array([CYMBAL[0], CYMBAL[1], CYMBAL[2]])
    a = beater_hit()
    kick = np.array([KICK[0], AXLE[0] - BEATER[0] * math.sin(a) - BEATER[1], AXLE[1] + BEATER[0] * math.cos(a)])
    hinge = (KICK[0], PEDAL[0], PEDAL[1])
    hb, _u, hyaw = hat_board_layout()
    down = np.array([0.0, 0.0, -1.0])
    return {"kick": (kick, np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), "kick_head"),
            "snare": (snare, down, np.array([0.0, 0.0, 1.0]), "snare_head"),
            "hat": (hat, down, np.array([0.0, 0.0, 1.0]), "hat_top"),
            "hat_open": (hat + np.array([0.0, 0.0, HAT[4]]), down, np.array([0.0, 0.0, 1.0]), "hat_top"),
            "cymbal": (cym, -n, n, "cymbal"),
            "kick_pedal": (ball_point(hinge, 0.0, PEDAL[2]), down, np.array([0.0, 0.0, 1.0]), "footboard"),
            "hat_pedal": (ball_point(hb, hyaw, HAT_BOARD[3]), down, np.array([0.0, 0.0, 1.0]), "hat_board")}


def sticks():
    """{"L", "R": (grip, unit axis toward the tip, tip)} at rest: the left tip HOVER over the snare's anchor, the right
    tip HOVER over the hat's (crossed over the left), each grip on the horizontal circle round its tip nearest READY,
    at READY's height."""
    A = anchors()
    out = {}
    L = STICK[0] - STICK[1]
    for side, key in (("L", "snare"), ("R", "hat")):
        tip = A[key][0] + np.array([0.0, 0.0, HOVER])
        (rx, ry), rz = READY[side]
        dz = rz - tip[2]
        h = math.sqrt(max(L * L - dz * dz, 0.0))
        dxy = _unit([rx - tip[0], ry - tip[1]])
        grip = np.array([tip[0] + h * dxy[0], tip[1] + h * dxy[1], rz])
        out[side] = (grip, _unit(tip - grip), tip)
    return out


# ============================================================================================================ pieces
def stick_mesh(mat):
    """A stick of rolled paper along +z, its grip at the origin: the butt at -STICK[1], a bead at the tip."""
    L, g, r = STICK
    tip = L - g
    prof = [(0.0, -g), (r - 0.0008, -g), (r, -g + 0.0015), (r, 0.10), (0.62 * r, tip - 0.024), (0.4 * r, tip - 0.011)]
    prof += [(0.0045 * math.sin(a), tip - 0.0055 - 0.0055 * math.cos(a)) for a in np.linspace(0.35, math.pi, 8)]
    return _solid(S.lathe(np.array(prof[:-1] + [(0.0, tip)]), seg=16, mat=mat))


def parts():
    """The kit's objects in build order (a parent before its children), each a Part in its own frame."""
    m = {r: i for i, r in enumerate(MATS)}
    out = []
    # --- the stool
    sx, sy, top, sr, spread = STOOL
    body = [_band(sr + 0.003, top - 0.04, top - 0.005, 0.006, m["stool"]).moved((sx, sy, 0.0))]
    for az in LEGS["stool"]:
        a = math.radians(az)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        p0 = np.array([sx, sy, top - 0.03]) + (sr - 0.03) * d
        p2 = np.array([sx, sy, 0.004]) + spread * d
        p1 = 0.5 * (p0 + p2) + 0.012 * d
        body.append(_strip([p0, p1, p2], d, m["stool"], width=0.03, thick=0.007))
    ring = _circle(0.5 * (sr - 0.03 + spread) + 0.004, 0.0, 64) + (sx, sy, 0.19)
    body.append(_solid(S.sweep(ring, S.rrect(0.006, 0.018, 0.0025, 2), up=(0, 0, 1), closed=True,
                               mat=m["stool"]).weld()))
    out.append(Part("stool", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), body, [], False))
    seat = _solid(S.rounded_panel(S.ellipse(sr, sr, 72), 0.012, r_edge=0.004, dome=0.006, mat=m["seat"]))
    out.append(Part("seat", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [seat.moved((sx, sy, top - 0.012))], [], True))
    # --- the kick, built standing (its batter head on z = 0, the shell down to -depth) and laid along y
    kx, ky, kr, depth = KICK
    lay = (-0.5 * math.pi, 0.0, 0.0)                                    # +z (the batter head's normal) -> +y
    shell = [_band(kr - 0.5 * SHELL_T, -depth, 0.0, SHELL_T, m["kick_shell"], 96)]
    for z0, z1 in ((-0.004 - HOOP[0] + 0.006, 0.006), (-depth - 0.006, -depth + HOOP[0] - 0.006 + 0.004)):
        shell.append(_band(kr + 0.004, z0, z1, HOOP[1], m["hoop"], 96))
    shell.append(_head(kr + 0.001, DOME["kick"], m["head"]).apply(S.rot_matrix(rx=180.0), (0.0, 0.0, -depth)))
    pins = []
    for k in range(8):
        a = 2.0 * math.pi * (k + 0.5) / 8
        nrm = np.array([math.cos(a), math.sin(a), 0.0])
        for z in (-0.045, -depth + 0.045):
            pins.append((kr * nrm + (0.0, 0.0, z), nrm))
    R = _R(lay)
    kick = [p.apply(R) for p in shell]
    kick_pins = [(R @ p, R @ n) for p, n in pins]
    for s in (1.0, -1.0):                                               # two spurs of card at the front
        p0 = np.array([s * 0.15, -depth + 0.06, -0.14])
        p2 = np.array([s * 0.255, -depth + 0.03, -KICK_Z + 0.004])
        kick.append(_strip([p0, 0.5 * (p0 + p2) + (s * 0.012, 0.0, 0.0), p2], (0.0, 1.0, 0.0), m["leg"], width=0.022))
    out.append(Part("kick", None, (kx, ky, KICK_Z), (0.0, 0.0, 0.0), kick, kick_pins, False))
    head = _head(kr + 0.001, DOME["kick"], m["head"]).apply(R)          # the batter head: its dome along +y
    out.append(Part("kick_head", None, (kx, ky, KICK_Z), (0.0, 0.0, 0.0), [head], [], False))
    # --- the kick pedal: its frame (card), the beater on the axle, the footboard hinged at its heel
    hy, hz, up, _down = PEDAL
    ay, az = AXLE
    frame = [_flat(S.rrect(0.085, PEDAL[0] + 0.03 - (ky - 0.012), 0.012, 3) + (0.0, 0.5 * (PEDAL[0] + 0.03 + ky - 0.012)),
                   0.0, "pedal")]
    frame.append(_flat(S.rrect(0.07, 0.03, 0.008, 3) + (0.0, PEDAL[0] + 0.005), 0.004, "pedal", thick=hz - 0.008))
    for s in (1.0, -1.0):                                               # the posts, on edge
        x = s * 0.036
        frame.append(_strip([(x, ay - 0.015, 0.006), (x, ay - 0.004, 0.5 * az), (x, ay, az + 0.012)],
                            (1.0, 0.0, 0.0), m["leg"], width=0.02, thick=0.005))
    frame.append(_tube((-0.042, ay, az), (0.042, ay, az), 0.0035, m["stand"]))
    frame.append(_tube((-0.04, ky - 0.004, 0.012), (-0.04, ay - 0.012, 0.012), 0.004, m["stand"]))   # the clamp's
    frame.append(_tube((0.04, ky - 0.004, 0.012), (0.04, ay - 0.012, 0.012), 0.004, m["stand"]))     # rods
    frame_pins = [((s * 0.0435, ay, az), (s, 0.0, 0.0)) for s in (1.0, -1.0)]
    out.append(Part("pedal", None, (kx, 0.0, 0.0), (0.0, 0.0, 0.0), frame, frame_pins, True))
    rest = beater_hit() - math.radians(BEATER[2])
    L, br = BEATER[0], BEATER[1]
    beater = [_tube((0.0, 0.0, -0.006), (0.0, 0.0, L), 0.003, m["stand"]), _ball((0.0, 0.0, L), br, m["beater"]),
              _tube((-0.012, 0.0, 0.0), (0.012, 0.0, 0.0), 0.008, m["leg"])]
    cam = S.rounded_panel(S.ellipse(CAM_R, CAM_R, 40), 0.004, r_edge=0.0012, n=2, mat=m["pedal"]).rot(ry=90.0)
    beater.append(_solid(cam.moved((0.013, 0.0, 0.0))))
    out.append(Part("beater", None, (kx, ay, az), (rest, 0.0, 0.0), beater, [((0.019, 0.0, 0.0), (1.0, 0.0, 0.0))],
                    False))
    board = [_board_plate(BOARD[0], BOARD[1], "pedal"), _tube((-0.03, 0.004, 0.004), (0.03, 0.004, 0.004), 0.005,
                                                              m["stand"])]
    rot_b = (-math.radians(up), 0.0, 0.0)
    toe = np.array([0.012, -BOARD[0] + 0.012, BOARD[2]])
    cam_front = _local((kx + 0.012, ay - CAM_R, az), (kx, hy, hz), rot_b)
    board.append(_strip([toe, 0.5 * (toe + cam_front), cam_front], (0.0, 1.0, 0.0), m["beater"], width=0.008,
                        thick=0.0015, n=4))
    out.append(Part("footboard", None, (kx, hy, hz), rot_b, board, [((0.033, 0.004, 0.004), (1.0, 0.0, 0.0))], True))
    # --- the snare (its origin on its head's middle) in the basket of its stand
    (nx, ny), (nz, nr, nd) = snare_centre(), SNARE[2:]
    sn = [_band(nr - 0.5 * SHELL_T, -nd, 0.0, SHELL_T, m["snare_shell"], 96)]
    sn.append(_band(nr + 0.004, -0.004 - HOOP[0] + 0.01, 0.005, HOOP[1], m["hoop"], 96))
    sn.append(_band(nr + 0.004, -nd - 0.005, -nd + HOOP[0] - 0.01 + 0.004, HOOP[1], m["hoop"], 96))
    sn.append(_head(nr + 0.001, 0.0015, m["head"]).apply(S.rot_matrix(rx=180.0), (0.0, 0.0, -nd)))
    sn_pins = []
    for k in range(6):
        a = 2.0 * math.pi * (k + 0.5) / 6
        nrm = np.array([math.cos(a), math.sin(a), 0.0])
        sn_pins.append((nr * nrm + (0.0, 0.0, -0.5 * nd), nrm))
    out.append(Part("snare", None, (nx, ny, nz), (0.0, 0.0, 0.0), sn, sn_pins, False))
    out.append(Part("snare_head", "snare", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [_head(nr + 0.001, DOME["snare"], m["head"])],
                    [], False))
    zb = nz - nd - 0.006
    stand = [_tube((nx, ny, HUB_Z["snare"] - 0.02), (nx, ny, zb - 0.03), 0.009, m["stand"])]
    for az_ in (40.0, 160.0, 280.0):
        a = math.radians(az_)
        d = np.array([math.cos(a), math.sin(a), 0.0])
        c0 = np.array([nx, ny, zb - 0.03])
        stand.append(_strip([c0 + 0.005 * d, c0 + 0.07 * d + (0.0, 0.0, 0.012), c0 + (nr - 0.02) * d + (0.0, 0.0, 0.03),
                             c0 + (nr + 0.003) * d + (0.0, 0.0, 0.05)], np.cross(d, (0.0, 0.0, 1.0)), m["leg"],
                            width=0.014, thick=0.005))
    stand += _legs("snare", (nx, ny), HUB_Z["snare"], m["leg"])
    stand.append(_ball((nx, ny, HUB_Z["snare"]), 0.016, m["stand"]))
    out.append(Part("snare_stand", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), stand, [], False))
    # --- the hi-hat: the stand, the bottom cymbal (bell down), the top one on its rod, the pedal
    c, ztop, zbot, d = hat_layout()
    yaw_h = _yaw(d)
    hs = [_tube((c[0], c[1], HUB_Z["hat"] - 0.02), (c[0], c[1], zbot - BELL[1] - 0.008), 0.009, m["stand"])]
    hs.append(_solid(S.lathe(np.array([(0.0, -0.012), (0.012, -0.012), (0.014, -0.006), (0.011, 0.0), (0.0, 0.0)]),
                             seg=24, mat=m["beater"]).moved((c[0], c[1], zbot - BELL[1] - 0.002))))   # the felt cup
    hs += _legs("hat", c, HUB_Z["hat"], m["leg"])
    hs.append(_ball((c[0], c[1], HUB_Z["hat"]), 0.016, m["stand"]))
    out.append(Part("hat_stand", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), hs, [], False))
    bottom = cymbal_mesh("hat", m["cymbal_card"], m["cymbal_line"]).apply(S.rot_matrix(rx=180.0))
    out.append(Part("hat_bottom", None, (c[0], c[1], zbot), (0.0, 0.0, yaw_h), [bottom], [], False))
    top_m = [cymbal_mesh("hat", m["cymbal_card"], m["cymbal_line"]),
             _tube((0.0, 0.0, -0.05), (0.0, 0.0, BELL[1] + 0.004), 0.0028, m["stand"])]
    out.append(Part("hat_top", "hat_bottom", (0.0, 0.0, ztop - zbot), (0.0, 0.0, 0.0), top_m,
                    [((0.0, 0.0, BELL[1] + 0.004), (0.0, 0.0, 1.0))], False))
    hinge, u, yaw_b = hat_board_layout()
    hp = [_flat(S.rrect(0.075, HAT_BOARD[0] + 0.05, 0.012, 3) + (0.0, -0.5 * HAT_BOARD[0] + 0.01), 0.0, "pedal")]
    hp.append(_flat(S.rrect(0.065, 0.03, 0.008, 3) + (0.0, 0.006), 0.004, "pedal", thick=HAT_BOARD[2] - 0.008))
    out.append(Part("hat_pedal", None, (hinge[0], hinge[1], 0.0), (0.0, 0.0, yaw_b), hp, [], True))
    rot_hb = (-math.radians(HAT_BOARD[3]), 0.0, yaw_b)
    hb = [_board_plate(HAT_BOARD[0], 0.068, "pedal"), _tube((-0.028, 0.004, 0.004), (0.028, 0.004, 0.004), 0.005,
                                                            m["stand"])]
    toe = np.array([0.0, -HAT_BOARD[0] + 0.012, BOARD[2]])
    rod = _local((c[0], c[1], HUB_Z["hat"] + 0.03), hinge, rot_hb)
    hb.append(_strip([toe, 0.5 * (toe + rod), rod], (1.0, 0.0, 0.0), m["beater"], width=0.008, thick=0.0015, n=4))
    out.append(Part("hat_board", None, tuple(hinge), rot_hb, hb, [((0.031, 0.004, 0.004), (1.0, 0.0, 0.0))], True))
    # --- the cymbal on its stand
    cp, yaw_c, n, _e = cymbal_layout()
    tilt = math.radians(CYMBAL[4])
    pivot = cp - 0.02 * np.array([0.0, 0.0, 1.0])
    cs = [_tube((cp[0], cp[1], HUB_Z["cymbal"] - 0.02), pivot - (0.0, 0.0, 0.012), 0.009, m["stand"])]
    ax = _R((0.0, 0.0, yaw_c)) @ np.array([1.0, 0.0, 0.0])
    cs.append(_tube(pivot - 0.016 * ax, pivot + 0.016 * ax, 0.0085, m["stand"]))   # the tilter's knuckle
    cs += _legs("cymbal", cp, HUB_Z["cymbal"], m["leg"])
    cs.append(_ball((cp[0], cp[1], HUB_Z["cymbal"]), 0.016, m["stand"]))
    out.append(Part("cymbal_stand", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), cs,
                    [(pivot + 0.016 * ax, ax), (pivot - 0.016 * ax, -ax)], False))
    cym = [cymbal_mesh("cymbal", m["cymbal_card"], m["cymbal_line"]),
           _tube((0.0, 0.0, -0.024), (0.0, 0.0, BELL[1] + 0.006), 0.0028, m["stand"])]
    out.append(Part("cymbal", None, tuple(cp), (-tilt, 0.0, yaw_c), cym,
                    [((0.0, 0.0, BELL[1] + 0.006), (0.0, 0.0, 1.0))], False))
    # --- the sticks, each on its grip
    for side, (grip, axis, _tip) in sticks().items():
        out.append(Part(f"stick_{side}", None, tuple(grip), _euler(axis), [stick_mesh(m["stick"])], [], False))
    return out


def footprint(ps=None):
    """(lo, hi) of every piece's points (x, y, z) in the kit's frame, at rest (plates by their outlines)."""
    ps = parts() if ps is None else ps
    keys = {p.key: p for p in ps}
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for p in ps:
        M = np.eye(4)
        q = p
        while q is not None:                                              # the part's frame in the kit's
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _R(q.rot), q.loc
            M = T @ M
            q = keys[q.parent] if q.parent else None
        for x in p.pieces:
            if isinstance(x, PT.Plate):
                R, t = x.frame
                V = np.column_stack([x.outline[:, 0], np.full(len(x.outline), x.y), x.outline[:, 1]]) @ np.asarray(R).T + t
            else:
                V = x.V
            W = V @ M[:3, :3].T + M[:3, 3]
            lo, hi = np.minimum(lo, W.min(0)), np.maximum(hi, W.max(0))
    return lo, hi


# ============================================================================================================ motion
def _on(times, fps):
    """Clip seconds as their frames' times (a hit is drawn ON the frame nearest it), sorted."""
    return np.sort(np.round(np.asarray(times, float) * fps) / fps)


def _since(t, hits):
    """(time since the last hit at or before each t, time until the next one after it); inf where there is none."""
    t = np.asarray(t, float)
    h = np.asarray(hits, float)
    if not len(h):
        return np.full(t.shape, np.inf), np.full(t.shape, np.inf)
    i = np.searchsorted(h, t + EPS, side="right")
    since = np.where(i > 0, t - h[np.maximum(i - 1, 0)], np.inf)
    until = np.where(i < len(h), h[np.minimum(i, len(h) - 1)] - t, np.inf)
    return since, until


def _rings(t, hits, amp, decay, hz, phases=None):
    """The sum over the hits of amp e^(-u / decay) cos(2 pi hz u + phase), u the time since each (0 before it)."""
    t = np.asarray(t, float)
    out = np.zeros(t.shape)
    for k, h in enumerate(hits):
        u = t - h
        on = u > -EPS
        ph = 0.0 if phases is None else phases[k]
        out += np.where(on, amp * np.exp(-np.maximum(u, 0.0) / decay) * np.cos(2.0 * math.pi * hz * u + ph), 0.0)
    return out


def open_at(opts, t, fps):
    """1 where the hat is open at clip seconds t (from each window's `from` frame to the frame before its `to`), else 0."""
    t = np.asarray(t, float)
    out = np.zeros(t.shape)
    for a, b in opts["open"]:
        (a, b) = _on([a, b], fps)
        out = np.where((t > a - EPS) & (t < b - EPS), 1.0, out)
    return out


def motion(opts, t, fps):
    """The kit's channels at clip seconds t (each hit snapped to its frame at `fps`): {
      beater       its angle about the axle (rad, Euler x): in ON each kick, BEATER[2] deg back after it, lifting
                   BEATER[3] further back in the LEAD s before the next
      footboard    the kick's footboard (Euler x, rad: -its angle up), down ON a kick, up with the beater
      kick_head    the batter head's scale along its normal (its dome given ON a kick)
      snare_head   the snare head's scale along its normal; snare_rx, snare_ry, snare_z: the drum's shiver
      hat_lift     the top hat's lift off the bottom one (m); hat_tip (the closed pair, rad), hat_top_tip (the open top)
      hat_board    the hat's footboard (Euler x, rad)
      cymbal       the cymbal's Euler x (rad): its tilt toward her and its tip ON a hit, swinging back}"""
    t = np.asarray(t, float)
    out = {}
    kicks = _on(opts["kick"], fps)
    since, until = _since(t, kicks)
    back = BEATER[2] * (1.0 - np.exp(-since / RETURN))
    w = np.clip(1.0 - until / LEAD, 0.0, 1.0)
    ang = np.where(since < EPS, 0.0, back + BEATER[3] * w * w * (3.0 - 2.0 * w))
    out["beater"] = beater_hit() - np.radians(ang)
    up, down = PEDAL[2], PEDAL[3]
    out["footboard"] = -np.radians(down + (up - down) * ang / BEATER[2])
    a, dk, hz = GIVE["kick"]
    out["kick_head"] = 1.0 - _rings(t, kicks, a, dk, hz)
    snares = _on(opts["snare"], fps)
    a, dk, hz = GIVE["snare"]
    out["snare_head"] = 1.0 - _rings(t, snares, a, dk, hz)
    rng = np.random.default_rng(int(opts["seed"]) + 211)
    deg, dk, hz, dip = SHIVER
    ph = rng.uniform(-0.8, 0.8, (2, len(snares)))
    sg = rng.choice([-1.0, 1.0], (2, len(snares)))
    out["snare_rx"] = sum(_rings(t, [h], math.radians(deg) * s, dk, hz, [p]) for h, s, p in zip(snares, sg[0], ph[0])) \
        if len(snares) else np.zeros(t.shape)
    out["snare_ry"] = sum(_rings(t, [h], math.radians(deg) * s, dk, 1.3 * hz, [p]) for h, s, p in
                          zip(snares, sg[1], ph[1])) if len(snares) else np.zeros(t.shape)
    out["snare_z"] = -_rings(t, snares, dip, 0.04, 0.0)
    op = open_at(opts, t, fps)
    out["hat_lift"] = HAT[4] * op
    hats = _on(opts["hat"], fps)
    shut = [h for h in hats if open_at(opts, [h], fps)[0] < 0.5]
    loose = [h for h in hats if open_at(opts, [h], fps)[0] >= 0.5]
    deg, dk, hz = HAT_TIP
    out["hat_tip"] = _rings(t, shut, math.radians(deg), dk, hz)
    out["hat_top_tip"] = _rings(t, loose, math.radians(deg), dk, hz)
    out["hat_board"] = -np.radians(HAT_BOARD[3] + (hat_open_deg() - HAT_BOARD[3]) * op)
    deg, dk, hz = CYMBAL_TIP
    out["cymbal"] = -np.radians(CYMBAL[4]) - _rings(t, _on(opts["cymbal"], fps), math.radians(deg), dk, hz)
    return out


def grid(frame_start, frame_end, frame0, fps, opts):
    """(frames to key, the clip second each shows, interpolation) of the kit's motion: with `step` poses a second the
    steps of a grid from `step_from` re-phased ON every hit and every edge of an `open` window (stepped.phased), each
    keyed CONSTANT half a frame before its frame (as paper_theatre.key_times), the first key holding the step the scene
    starts in; every frame, LINEAR, with `step` 0."""
    step = opts["step"]
    if step <= 0.0:
        f = np.arange(frame_start, frame_end + 1, dtype=float)
        return f, (f - frame0) / fps, "LINEAR"
    if step > fps:
        raise KitError(f"paper_drum_kit: step = {step:g} poses a second is more than the scene's {fps:g} frames")
    period = fps / step
    origin = frame0 + opts["step_from"] * fps
    f0 = min(int(round(origin + math.floor((frame_start - origin) / period) * period)), int(frame_start))
    moments = [*opts["kick"], *opts["snare"], *opts["hat"], *opts["cymbal"], *(x for w in opts["open"] for x in w)]
    on = [frame0 + int(round(x * fps)) for x in moments]
    g = np.array(ST.phased(f0, int(frame_end) + 1, fps, step, on), float)
    first = g[g <= frame_start].max()
    g = np.concatenate([[first], g[g > frame_start]])
    keys = g - 0.5
    keys[0] = frame_start - 0.5
    return keys, (g - frame0) / fps, "CONSTANT"


# ============================================================================================================== card
def _r(v):
    return [round(float(x), 4) for x in v]


def card(name, roles, opts, colliders, size):
    """The kit's card: use.sit `seat`, use.feet `pedals`, use.anchor (kick, snare, hat, hat_open: the hat's point with
    its top lifted open, cymbal, kick_pedal, hat_pedal), use.grip `stick_L` / `stick_R` (type "hold"), use.look (snare,
    hat, cymbal, kick)."""
    A = anchors()
    anchor = [{"name": k, "point": _r(p), "dir": _r(d), "normal": _r(n), "object": f"{name}_{o}"}
              for k, (p, d, n, o) in A.items()]
    grips = []
    for side, (grip, axis, tip) in sticks().items():
        grips.append({"name": f"stick_{side}", "type": "hold", "center": _r(grip), "axis": _r(axis),
                      "length": HOLD, "radius": STICK[2], "tip": _r(tip), "object": f"{name}_stick_{side}"})
    c, ztop, _zb, _d = hat_layout()
    cp, _y, _n, _e = cymbal_layout()
    use = {"sit": [{"name": "seat", "hip": _r(HIP), "facing": [0, -1, 0], "seat_z": STOOL[2], "floor_z": 0.0,
                    "pelvis_deg": 6.0, "back_deg": 0.0}],
           "feet": [{"name": "pedals", "L": _r(A["hat_pedal"][0]), "R": _r(A["kick_pedal"][0]), "floor_z": 0.0}],
           "anchor": anchor, "grip": grips,
           "look": [{"name": "snare", "point": _r((*snare_centre(), SNARE[2])), "object": f"{name}_snare_head"},
                    {"name": "hat", "point": _r((c[0], c[1], ztop + BELL[1])), "object": f"{name}_hat_top"},
                    {"name": "cymbal", "point": _r(cp), "object": f"{name}_cymbal"},
                    {"name": "kick", "point": _r((KICK[0], KICK[1], KICK_Z)), "object": f"{name}_kick_head"}]}
    return {"size": _r(size), "origin": "floor_center", "front": "-Y", "slots": dict(roles), "use": use,
            "colliders": colliders, "hits": {k: list(opts[k]) for k in ("kick", "snare", "hat", "cymbal")},
            "open": [list(w) for w in opts["open"]]}
