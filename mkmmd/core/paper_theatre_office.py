"""The paper theatre's office (`[[set]] kind = "paper_theatre"` key `office`; docs/design.md: Sets), numpy only: the
option, the drawing of every piece, where everything stands, how what moves moves, and what it adds to the card.
mkmmd/core/paper_theatre.py hands a theatre with `office` over to `scene` and `motion` here; a theatre without it never
comes here and is built as it always was.

The theatre dressed as a little office-classroom of construction paper and card at the scale of a figure 1.5 m tall
(frame as in paper_theatre: she stands at the origin facing -Y; the floor's top is z = 0; stage left is -X as the lens
sees it). The hills, the grass, the sun and the hanging pieces are gone:

  * a plain back wall of card (WALL_Y; `wall` over a `wall_low` dado and its `rail`) standing taller than the opening, so
    nothing but wall is behind her head from in front; a window cut in it at stage right over the desk (WINDOW), its
    frame and sill in `rail`, its opening a flat card of one colour (`pane`, the object `<name>_pane`) a key burns
    footage into; bunting in two swags across the wall's top (`flag`, `flag2`, `flag3` on a cord between brass pins);
    a small framed picture on the wall at stage left (`frame`, a gold `star` on the frame's corner): the picture a
    file the project gives (`office.picture`, printed on the card), else a plain card (`pic`);
  * the flip chart at stage left (EASEL, turned toward the middle): an easel of card strips, a board and a pad of
    sheets on it; `flip` (clip seconds): ON each the top sheet goes over the top, bending as paper does in four poses
    held on the set's steps (lifted, rising, over the top, hanging behind). The sheet under the first is the list:
    three ink boxes one above another, a doodle beside each (a briefcase, a dancing shoe, a party hat: no letters,
    no digits); `tick` (clip seconds, one a box): a red-pen check mark is in its box ON its time, drawn in two strokes
    (the short one a step before); `easel` ([[t, x, y, yaw], ...]): the flip chart moved (cheated between shots) to
    (x, y), turned yaw degrees, ON the frame of each t, held until the next (before the first: EASEL's place); its
    sheets, checks and use points go with it;
  * the desk at stage right, its front to the lens (DESK; its top at DESK_Z: a figure 1.5 m tall works at it standing),
    and on it a pile of papers, an out-tray, a stamp pad, a pencil cup with yellow pencils, an apple, a composition
    book (its marbled cover cut paper blots in two tones), a toy telephone; `stamp` (clip seconds): ON each the top
    paper of the pile takes a mark (a hanamaru: a red-pen spiral of three turns ringed by petal loops) and over the
    next SLIDE s slides off into the out-tray, the pile a sheet lower;
  * the wall chart between the flip chart and the window (CHART): squared paper and a zigzag line in red pen; `line`
    ([[t, v], ...]): ON each time the line's end has climbed to v (0 the sheet's bottom, 1 its top; more than 1 it
    runs on up the wall past the top of the room), each step drawn over the two steps before its time;
  * `party` ({at, fall}): ON `at` balloons on their threads, paper streamers and a row of flags have come down from
    the flies (they set off `fall` s before) and a cake of three card tiers with one candle stands on the desk; the
    balloons bob on after they stop.

Everything is held on the set's `step` grid; what lands on a moment is there on the step held on its frame
(paper_theatre_pond.land), what travels sets off early."""
import functools
import math
from collections import namedtuple

import numpy as np

from . import paper_theatre as PT
from . import paper_theatre_pond as PP
from . import shell as S

# --- where everything stands (the set's frame, metres)
WALL_Y = 0.95                   # the back wall's face
WALL_T = 0.02                   # its card
WALL_X = 1.62                   # its half width: just inside the backdrop's straight sides
WALL_RISE = 0.4                 # it stands this far over the opening's top: past the top of the room from in front
DADO = (0.62, 0.035)            # the dado's top, the rail's height
WINDOW = (0.84, 1.3, 1.12, 1.96)   # x0, x1, z0, z1 of the opening: over the desk, clear of her head from in front
WIN_FRAME = 0.045               # the window frame's width round the opening
PANE_BACK = 0.03                # the pane stands this far behind the wall's back
BUNTING = ((-1.55, 0.0, 1.55), 2.74, 0.11, 0.15)   # the pins' x, their height, a swag's sag, the flags' spacing
FLAG = (0.1, 0.14)              # a flag's width and length
PICTURE = (-0.46, 1.98, 0.27, 0.34)   # its middle x, z, the print's width and height (portrait)
PIC_FRAME = 0.04                # the frame's width
EASEL = (-0.75, 0.35, 15.0, 10.0)   # x, y, turned toward the middle (deg), leaning back (deg)
BOARD = (0.66, 0.86, 1.66, 0.016)   # the board's width, its bottom and top along the easel, its card
SHEET = (0.6, 0.78, 0.0012, 0.004)  # a sheet's width, length, card, the gap between sheets in the pad
HINGE_UP = 0.02                 # the pad's binding over the board's top
BOXES = (-0.14, (0.2, 0.39, 0.58), 0.1)   # the list's boxes: x, their middles down from the binding, their side
DOODLE_X = 0.1                  # the doodles' middle x
DESK = (0.8, 0.3, 0.56, 0.23)   # its middle x, y, half width, half depth
DESK_Z = 0.72                   # its top: a figure 1.5 m tall stamps standing (her wrist about 0.12 over it)
PILE = (0.7, 0.32, 0.2, 0.26, 8)   # x, y, a paper's width and length, the papers under the ones that are stamped
PAPER_T = 0.003                 # a paper of the pile (thick enough to read as a sheet)
TRAY = (0.42, 0.27, 0.13, 0.16, 0.035)   # x, y, inner half width and depth, its wall's height
PAD = (0.95, 0.13, 0.065, 0.045, 0.014)  # the stamp pad: x, y, half width and depth, its height
CUP = (1.03, 0.46, 0.042, 0.11)          # the pencil cup: x, y, radius, height
APPLE = (1.24, 0.18, 0.042)              # x, y, radius
BOOK = (1.08, 0.21, 0.075, 0.1, 18.0)    # x, y, half width, half length, turned (deg)
PHONE = (1.22, 0.42)                     # the toy telephone: x, y
CAKE_AT = (0.895, 0.45)                  # where the cake lands on the desk
CHART = (0.36, 0.74, 1.26, 1.8)          # x0, x1, z0, z1 of the squared paper on the wall
CHART_SQ = 0.05                          # its squares
LINE_W = 0.012                           # the red line's width
LINE_N = 240                             # points along it (a flipbook's vertex count)
FLY_Z = 1.0                              # the party's batten stands this far over the opening's top
SLIDE = 0.3                              # s a stamped paper takes to slide into the tray
DRAW = 2                                 # steps a chart segment takes to draw
FALL = 0.45                              # s the party takes to come down (it sets off this long before `at`)
BALLOONS = ((-0.93, -0.55, 2.02, "balloon"), (-1.02, 0.05, 2.3, "balloon2"), (-0.9, 0.45, 2.5, "balloon3"),
            (0.93, -0.55, 2.26, "balloon4"), (1.0, 0.05, 2.04, "balloon5"))   # x, y, the top's z, role: inside the
#                                     curtains seen from the house, outside where her strings are
BALLOON = (0.17, 0.22)                   # its width and height
STREAMERS = ((-0.88, -0.62, 2.0, "balloon2"), (-1.08, -0.3, 1.82, "balloon4"), (0.88, -0.64, 2.08, "balloon3"),
             (1.08, -0.32, 1.78, "balloon"))   # x, y, the bottom's z, role: outside where her strings are
BATTENS = (-0.55, 0.05, 0.45)            # the party's battens' y (the cake hangs from the last, over the desk)
PARTY_FLAGS = (1.15, -0.66, 2.62)        # half span, y, the cord's height at its ends (over her head)
BOB = (0.018, 1.7)                       # the balloons' bob: m up and down, s a bob

OFFICE = {"flip": (), "tick": (), "stamp": (), "line": None, "party": None, "picture": None, "easel": None}
PARTY = {"at": None, "fall": FALL}

Office = namedtuple("Office", "sheets ticks papers line party picture pane")
Sheet = namedtuple("Sheet", "name mesh local flips offset")   # local: (n, 3) (x, s, o) of its vertices
Paper = namedtuple("Paper", "name mesh mark rest tray")
Party = namedtuple("Party", "streamers flags cake")


def _err(msg):
    return PT.TheatreError(f"paper_theatre: {msg}")


def _times(v, what):
    if v is None:
        return ()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, (list, tuple)):
        raise _err(f"office.{what} = {v!r}: a clip second or a list of them")
    out = tuple(PT._number(x, f"office.{what}") for x in v)
    if any(b <= a for a, b in zip(out, out[1:])):
        raise _err(f"office.{what} = {v!r}: the times must rise")
    return out


def check(v):
    """`office`: true or a table {flip, tick, stamp, line, party, picture} (None or false: no office). flip, tick,
    stamp: clip seconds rising (tick: three at most, one a box, and only with a flip: the list is the sheet under the
    first); line: [[t, v], ...] (v 0 .. 6); party: a clip second or {at, fall}; picture: a picture file (project-relative,
    absolute or ~/...) printed in the frame."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise _err(f"office = {v!r}: true or a table of {sorted(OFFICE)}")
    bad = sorted(set(v) - set(OFFICE))
    if bad:
        raise _err(f"office: unknown keys {bad} (known: {sorted(OFFICE)})")
    o = dict(OFFICE, **v)
    for k in ("flip", "tick", "stamp"):
        o[k] = _times(o[k], k)
    if len(o["tick"]) > len(BOXES[1]):
        raise _err(f"office.tick: {len(o['tick'])} ticks, the list has {len(BOXES[1])} boxes")
    if o["tick"] and not o["flip"]:
        raise _err("office.tick: the list is the sheet under the first: give a `flip` to show it")
    ln = o["line"]
    if ln is not None:
        if not isinstance(ln, (list, tuple)) or len(ln) < 2 or \
                not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in ln):
            raise _err(f"office.line = {ln!r}: a list of two or more [clip second, height] pairs")
        ln = tuple((PT._number(t, "office.line"), PT._number(x, "office.line", 0.0, 6.0)) for t, x in ln)
        if any(b[0] <= a[0] for a, b in zip(ln, ln[1:])):
            raise _err(f"office.line = {o['line']!r}: the times must rise")
        o["line"] = ln
    p = o["party"]
    if p is not None:
        if isinstance(p, (int, float)) and not isinstance(p, bool):
            p = {"at": p}
        if not isinstance(p, dict) or set(p) - set(PARTY) or "at" not in p:
            raise _err(f"office.party = {o['party']!r}: a clip second or a table {{at, fall}}")
        p = dict(PARTY, **p)
        o["party"] = {"at": PT._number(p["at"], "office.party.at"),
                      "fall": PT._number(p["fall"], "office.party.fall", 0.1, 2.0)}
    if o["picture"] is not None and not isinstance(o["picture"], str):
        raise _err(f"office.picture = {o['picture']!r}: a picture file's path")
    e = o["easel"]
    if e is not None:
        if not isinstance(e, (list, tuple)) or not e or \
                not all(isinstance(k, (list, tuple)) and len(k) in (4, 5) for k in e):
            raise _err(f"office.easel = {e!r}: a list of [clip second, x, y, yaw] or [clip second, x, y, yaw, z] "
                       f"places")
        e = tuple((PT._number(k[0], "office.easel"), PT._number(k[1], "office.easel x", -1.6, 1.6),
                   PT._number(k[2], "office.easel y", -0.6, 0.9), PT._number(k[3], "office.easel yaw", -180.0, 180.0),
                   PT._number(k[4] if len(k) == 5 else 0.0, "office.easel z", -0.6, 0.3))
                  for k in e)
        if any(b[0] <= a[0] for a, b in zip(e, e[1:])):
            raise _err(f"office.easel = {o['easel']!r}: the times must rise")
        o["easel"] = e
    return o


def easel_place(o, t):
    """(x, y, yaw degrees, z) of the flip chart at clip second t (`o` the office's options): the last `easel` key at
    or before t, else EASEL's place (z 0: on the floor; below it, its feet sunk out of sight behind a desk)."""
    place = EASEL[:3] + (0.0,)
    for k in o.get("easel") or ():
        if k[0] <= t:
            place = k[1:]
    return tuple(float(v) for v in place)


def easel_frames(o, frame0, fps):
    """[(frame, x, y, yaw degrees, z), ...]: the flip chart's place keyed from each `easel` key's own frame (frame0 +
    floor(t x fps): it jumps on the cut it is cheated for, not on the set's step before it), the first (frame None)
    EASEL's."""
    out = [(None,) + tuple(EASEL[:3]) + (0.0,)]
    for t, x, y, a, z in o.get("easel") or ():
        out.append((frame0 + math.floor(t * fps + 1e-6), x, y, a, z))
    return out


# ===================================================================================================================
# drawing helpers: plates and pen lines
# ===================================================================================================================
def _rect(x0, z0, x1, z1, step=0.05):
    return PT.ccw(PT.densify(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]), step))


def _rrect(cx, cz, hw, hh, r, n=6):
    """A rounded rectangle about (cx, cz), counter-clockwise."""
    pts = []
    for (sx, sz), a0 in (((1, 1), 0.0), ((-1, 1), 90.0), ((-1, -1), 180.0), ((1, -1), 270.0)):
        a = np.radians(a0 + np.linspace(0.0, 90.0, n))
        pts += list(zip(cx + sx * (hw - r) + r * np.cos(a), cz + sz * (hh - r) + r * np.sin(a)))
    return PT.ccw(np.array(pts))


LYING = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))     # a plate lying flat, its face up (its outline x, y)
SIDE = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))      # standing across the stage, its x along +y


def _turn_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _mi(role):
    return PT.MATS.index(role)


def _wobble(P, rng, amp=0.0012):
    """A hand's wobble on a drawn line (n, 2)."""
    P = np.asarray(P, float)
    n = len(P)
    k = np.arange(n) / max(n - 1, 1)
    a, b = rng.uniform(0, 2 * math.pi, 2)
    return P + amp * np.stack([np.sin(2 * math.pi * 1.3 * k + a), np.sin(2 * math.pi * 1.7 * k + b)], 1)


def _dense(P, step=0.004, closed=False):
    P = np.asarray(P, float)
    if closed:
        P = np.vstack([P, P[:1]])
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(int(math.ceil(np.linalg.norm(b - a) / step)), 1)
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def _arc(cx, cz, r, a0, a1, n=24, rz=None):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(a), cz + (r if rz is None else rz) * np.sin(a)], 1)


def _pen(lines, width, role, lift=0.0006, thick=0.0005):
    """Pen lines drawn on a sheet in its own (x, s) coordinates (s down from the binding) as Meshes in (x, s, o): each
    a ribbon on the sheet's face (o = 0), `lift` off it."""
    out = []
    for L in lines:
        P = _dense(L)
        path = np.stack([P[:, 0], P[:, 1], np.zeros(len(P))], 1)
        out.append(S.ribbon(path, width, (0.0, 0.0, 1.0), lift=lift, thick=thick, mat=_mi(role)))
    return out


# ===================================================================================================================
# the doodles (drawn in (x, z) about their middle, z up; a sheet takes them with s = -z)
# ===================================================================================================================
def briefcase():
    """A briefcase: its body, the flap's line, the clasp, the handle."""
    body = _rrect(0.0, -0.01, 0.075, 0.05, 0.012)
    flap = np.array([[-0.075, 0.012], [0.075, 0.012]])
    clasp = _rrect(0.0, 0.012, 0.012, 0.01, 0.003)
    handle = np.vstack([[[-0.028, 0.04]], _arc(0.0, 0.052, 0.028, 180.0, 0.0, 14, 0.022), [[0.028, 0.04]]])
    return [np.vstack([body, body[:1]]), flap, np.vstack([clasp, clasp[:1]]), handle]


def shoe():
    """A dancing shoe in profile, its toe to the left: the sole and the heel, the vamp, a strap and a bow."""
    sole = np.array([[-0.075, -0.035], [-0.04, -0.045], [0.0, -0.04], [0.035, -0.02], [0.05, 0.0], [0.07, 0.005],
                     [0.072, -0.05], [0.06, -0.05], [0.058, -0.01], [0.04, -0.012]])
    top = np.array([[0.072, 0.005], [0.068, 0.035], [0.04, 0.03], [0.0, 0.0], [-0.04, -0.01], [-0.07, -0.02],
                    [-0.078, -0.03], [-0.075, -0.035]])
    strap = np.array([[0.028, 0.022], [0.0, 0.045], [-0.01, 0.038]])
    bow = np.vstack([_arc(-0.022, 0.006, 0.011, 0.0, 360.0, 16), _arc(-0.0, 0.006, 0.011, 180.0, 540.0, 16)])
    return [np.vstack([sole, top]), strap, bow]


def party_hat():
    """A party hat: a cone, two stripes, the pompom on its tip, the brim's scallops."""
    cone = np.array([[-0.05, -0.05], [0.0, 0.055], [0.05, -0.05]])
    s1 = np.array([[-0.033, -0.014], [0.018, 0.016]])
    s2 = np.array([[-0.044, -0.036], [0.034, 0.006]])
    pom = _arc(0.0, 0.068, 0.013, 0.0, 360.0, 18)
    brim = np.concatenate([_arc(-0.05 + 0.0125 + 0.025 * k, -0.05, 0.0125, 180.0, 360.0, 8) for k in range(4)])
    return [np.vstack([cone, cone[:1]]), s1, s2, pom, brim]


def check_mark(cx, cz, size):
    """A check mark over a box about (cx, cz): (its short stroke, its long stroke), z up."""
    a = np.array([cx - 0.42 * size, cz + 0.05 * size])
    b = np.array([cx - 0.08 * size, cz - 0.38 * size])
    c = np.array([cx + 0.6 * size, cz + 0.62 * size])
    bend = 0.5 * (b + c) + np.array([-0.04, 0.03]) * size
    long = np.array([b, bend, c])
    return np.array([a, 0.5 * (a + b) + np.array([0.0, -0.02]) * size, b]), long


def hanamaru(r=0.075, turns=3.0, petals=8):
    """A hanamaru about the origin, `r` its outer reach: a spiral of `turns` turns drawn out from the middle that runs on
    into a ring of `petals` petal loops (an epitrochoid), one stroke of a pen."""
    a = np.linspace(0.0, 2.0 * math.pi * turns, int(90 * turns))
    rs = 0.12 * r + 0.42 * r * a / a[-1]
    spiral = np.stack([rs * np.cos(a), rs * np.sin(a)], 1)
    R, k = 0.7 * r, 0.3 * r
    b = np.linspace(0.0, 2.0 * math.pi, 64 * petals)
    ring = np.stack([R * np.cos(b) + k * np.cos((petals + 1) * b), R * np.sin(b) + k * np.sin((petals + 1) * b)], 1)
    join = np.array([spiral[-1], ring[0]])
    return np.vstack([spiral, join[1:], ring])


# ===================================================================================================================
# the flip chart's sheets: a grid that bends
# ===================================================================================================================
def _grid_slab(w, L, s0, thick, mat, nx=10, ns=40):
    """A sheet as a closed slab of a grid in (x, s, o): x across, s down from the binding (s0 .. L), its face at o = 0
    and its back at -thick; fine along s so it bends."""
    xs = np.linspace(-0.5 * w, 0.5 * w, nx + 1)
    ss = np.linspace(s0, L, ns + 1)
    X, Sg = np.meshgrid(xs, ss)
    n = X.size
    front = np.stack([X.ravel(), Sg.ravel(), np.zeros(n)], 1)
    back = front - (0.0, 0.0, thick)
    V = np.vstack([front, back])
    idx = np.arange(n).reshape(ns + 1, nx + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    Qf = np.stack([a, b, c, d], -1).reshape(-1, 4)
    Qb = Qf[:, ::-1] + n
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])
    nxt = np.roll(ring, -1)
    Qw = np.stack([ring, nxt, nxt + n, ring + n], 1)
    m = S.Mesh(V, np.vstack([Qf, Qb, Qw]), mat=mat)
    return m if m.volume() > 0 else m.flip()


POSES = 5                         # 0 hanging in front, 1 lifted, 2 rising, 3 over the top, 4 hanging behind


def bend_angles(pose, s, L, r):
    """The sheet's direction at each s (radians from straight down the board toward its front) in `pose`; `r` the
    radius it turns over the binding on (its lap round the board's top)."""
    s = np.asarray(s, float)
    u = np.clip(s / L, 0.0, 1.0)
    over = np.clip(s / (math.pi * r), 0.0, 1.0)
    if pose == 0:
        return np.zeros(s.shape)
    if pose == 1:
        return np.radians(18.0 + 80.0 * u ** 1.3)
    if pose == 2:
        return np.radians(100.0 + 95.0 * u ** 1.2)
    if pose == 3:                     # standing up over the top, its free end curling back (clear of the wall behind)
        return np.radians(172.0 + 40.0 * u ** 2.0)
    return np.radians(180.0 + 180.0 * over)


def bend(local, pose, L, r, lap):
    """Vertices (x, s, o) of a sheet as it lies in `pose`, in the easel's frame (x across, y back, z up): hung from its
    binding at the board's top, `lap` m in front of the board. The board leans back EASEL[3]; a pose bends the sheet's
    middle line by `bend_angles` and keeps each point its offset o off it."""
    local = np.asarray(local, float)
    lean = math.radians(EASEL[3])
    up = np.array([math.sin(lean), math.cos(lean)])          # (y, z) along the board
    nrm = np.array([-math.cos(lean), math.sin(lean)])        # the board's front (toward -y)
    top = BOARD[2] + HINGE_UP
    hinge = top * up + lap * nrm
    ss = np.linspace(0.0, L + 0.002, 600)
    phi = bend_angles(pose, ss, L, r)
    d = np.cos(phi)[:, None] * (-up) + np.sin(phi)[:, None] * nrm
    m = np.cos(phi)[:, None] * nrm + np.sin(phi)[:, None] * up
    ds = np.diff(ss)
    C = np.vstack([[0.0, 0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * ds[:, None], 0)]) + hinge
    s = np.clip(local[:, 1], 0.0, L)
    cy, cz = np.interp(s, ss, C[:, 0]), np.interp(s, ss, C[:, 1])
    my, mz = np.interp(s, ss, m[:, 0]), np.interp(s, ss, m[:, 1])
    o = local[:, 2]
    return np.stack([local[:, 0], cy + o * my, cz + o * mz], 1)


def _sheets(seed, flips):
    """The pad's sheets: sheet1 on top (the cover) .. sheet<n+1> (n flips), each a Sheet whose mesh is in (x, s, o); the
    list is on sheet2."""
    w, L, thick, gap = SHEET
    rng = PT._rng(seed, "office", "sheets")
    n = len(flips) + 1
    out = []
    for k in range(n):
        meshes = [_grid_slab(w, L, 0.0, thick, _mi("sheet"))]
        if k == 1:
            bx, mids, side = BOXES
            lines = []
            for j, sm in enumerate(mids):
                h = 0.5 * side
                box = _wobble(np.array([[bx - h, -sm - h], [bx + h, -sm - h], [bx + h, -sm + h], [bx - h, -sm + h],
                                        [bx - h, -sm - h - 0.004]]), rng, 0.001)
                lines.append(box)
                for d in (briefcase, shoe, party_hat)[j]():
                    lines.append(_wobble(d + (DOODLE_X + 0.04, -sm), rng, 0.0008))
            meshes += _pen([np.stack([p[:, 0], -p[:, 1]], 1) for p in lines], 0.0045, "ink")
        mesh = S.merge(meshes)
        out.append(Sheet(f"sheet{k + 1}", mesh, mesh.V.copy(), k < len(flips), gap * (n - k)))
    return out


def _ticks(seed, sheet):
    """The list's check marks, two strokes a box (`tick<k>a`, `tick<k>b`), in (x, s, o) on the list sheet."""
    bx, mids, side = BOXES
    out = []
    for j, sm in enumerate(mids):
        a, b = check_mark(bx, -sm, side)
        for nm, L in (("a", a), ("b", b)):
            m = S.merge(_pen([np.stack([L[:, 0], -L[:, 1]], 1)], 0.011, "red", lift=0.0012, thick=0.0006))
            out.append(Sheet(f"tick{j + 1}{nm}", m, m.V.copy(), sheet.flips, sheet.offset))
    return out


def lap_radius(sheet):
    """The radius a flipped sheet laps over the board's top on: round the board and the sheets under it, each sheet
    flipped later a little further behind the one before."""
    k = int("".join(c for c in sheet.name if c.isdigit())[:1] or 1)
    return 0.5 * (BOARD[3] + sheet.offset) + 0.006 + 0.0025 * k


# ===================================================================================================================
# the statics
# ===================================================================================================================
def _wall(height):
    """The back wall: its card with the window cut in it, the dado, its rail, the window's frame and sill, its stands."""
    top = height + WALL_RISE
    x0, x1, z0, z1 = WINDOW
    win = _rect(x0, z0, x1, z1, 0.04)
    y = WALL_Y
    plates = [PT._plate("wall", PT.densify(np.array([[-WALL_X, 0.0], [WALL_X, 0.0], [WALL_X, top], [-WALL_X, top]]),
                                           0.25), y, WALL_T, PT.SNIP_BIG, holes=(win,))._replace(spacing=0.08)]
    dado, rail = DADO
    plates.append(PT._plate("wall_low", _rect(-WALL_X, 0.0, WALL_X, dado, 0.2), y - PT.PAPER - 0.001, PT.PAPER,
                            PT.SNIP))
    plates.append(PT._plate("rail", _rect(-WALL_X, dado - 0.5 * rail, WALL_X, dado + 0.5 * rail, 0.2),
                            y - 2 * PT.PAPER - 0.002, PT.PAPER, PT.SNIP))
    f = WIN_FRAME
    plates.append(PT._plate("rail", _rect(x0 - f, z0 - f, x1 + f, z1 + f, 0.04), y - 0.008 - 0.001, 0.008, PT.SNIP,
                            holes=(win,)))
    mx = 0.5 * (x0 + x1)                                    # the mullion and the transom: a window, not a hole
    plates.append(PT._plate("rail", _rect(mx - 0.012, z0, mx + 0.012, z1, 0.05), y - 0.006, 0.005, PT.SNIP))
    sx = 0.5 * (x1 - x0) + f + 0.03
    plates.append(PT._plate("rail", PT.densify(np.array([[-sx, y - 0.06], [sx, y - 0.06], [sx, y + 0.002],
                                                         [-sx, y + 0.002]]), 0.1), 0.0, 0.014, PT.SNIP,
                            frame=(LYING, (mx, 0.0, z0 - f + 0.004))))
    for x in (-1.4, -0.4, 0.4, 1.4):
        plates.append(PT._stand(x, y + WALL_T, 0.55 * top, 0.5))
    return PT.Part("wall", plates, [], [], {})


def _pane(height):
    """The window's opening: one flat card of one colour behind the hole (a key burns footage into it)."""
    x0, x1, z0, z1 = WINDOW
    m = 0.12
    return PT.Part("pane", [PT._plate("pane", _rect(x0 - m, z0 - m, x1 + m, z1 + m, 0.1),
                                      WALL_Y + WALL_T + PANE_BACK, 0.006, None)], [], [], {})


def _bunting(seed):
    """Bunting in swags across the wall's top: a cord sagging between brass pins and paper flags folded over it."""
    pins, z, sag, gap = BUNTING
    y = WALL_Y - 0.03
    rng = PT._rng(seed, "office", "bunting")
    plates, cords, k = [], [], 0
    roles = ("flag", "flag2", "flag3")
    for a, b in zip(pins[:-1], pins[1:]):
        x = np.linspace(a, b, 61)
        u = (x - a) / (b - a)
        cz = z - 4.0 * sag * u * (1.0 - u)
        cords.append((np.stack([x, np.full(len(x), y), cz], 1), 0.0022, "cardboard"))
        n = int((b - a) / gap)
        for j in range(n):
            xc = a + (j + 0.5) * (b - a) / n
            uc = (xc - a) / (b - a)
            zc = z - 4.0 * sag * uc * (1.0 - uc)
            slope = math.atan(4.0 * sag * (2.0 * uc - 1.0) / (b - a))
            w, L = FLAG
            tri = PT.ccw(PT.densify(np.array([[-0.5 * w, 0.0], [0.5 * w, 0.0], [0.0, -L]]), 0.03))
            g = slope + math.radians(float(rng.uniform(-4.0, 4.0)))
            R = ((math.cos(g), 0.0, -math.sin(g)), (0.0, 1.0, 0.0), (math.sin(g), 0.0, math.cos(g)))
            plates.append(PT._plate(roles[k % 3], tri, 0.0012 + 0.0006 * (k % 2), PT.PAPER * 0.6, PT.SNIP_FINE,
                                    frame=(R, (xc, y, zc - 0.004))))
            k += 1
    brads = [(x, z, WALL_Y - 0.004, WALL_Y + WALL_T) for x in pins]
    return PT.Part("bunting", plates, [], brads, {"cords": cords})


def star_plate(cx, cz, R, y, role, seed, key):
    return PT._plate(role, PT.star_outline(R, PT._rng(seed, "office", key)) + (cx, cz), y, PT.PAPER, PT.SNIP_FINE)


def _frame(seed, printed):
    """The framed picture on the wall: a card frame round it, a gold star on its upper right corner, a nail's string;
    without a picture file a plain card in it (`pic`)."""
    cx, cz, w, h = PICTURE
    f = PIC_FRAME
    y = WALL_Y - 0.004
    inner = _rect(cx - 0.5 * w, cz - 0.5 * h, cx + 0.5 * w, cz + 0.5 * h, 0.04)
    plates = [PT._plate("frame", _rect(cx - 0.5 * w - f, cz - 0.5 * h - f, cx + 0.5 * w + f, cz + 0.5 * h + f, 0.04),
                        y - 0.012, 0.012, PT.SNIP, holes=(inner,))]
    if not printed:
        plates.append(PT._plate("pic", inner, y - 0.006, 0.004, PT.SNIP))
    plates.append(star_plate(cx + 0.5 * w + 0.5 * f, cz + 0.5 * h + 0.5 * f, 0.055, y - 0.012 - 0.006, "star", seed,
                             "frame star"))
    nail = (cx, cz + 0.5 * h + f + 0.1)
    tubes = [((cx - 0.5 * w, y - 0.012, cz + 0.5 * h + f), (nail[0], y - 0.004, nail[1]), PT.THREAD_R, "thread"),
             ((cx + 0.5 * w, y - 0.012, cz + 0.5 * h + f), (nail[0], y - 0.004, nail[1]), PT.THREAD_R, "thread")]
    return PT.Part("picture_frame", plates, tubes, [(nail[0], nail[1], y - 0.008, WALL_Y + WALL_T)], {})


def picture_plate():
    """Where the picture is printed: a plate in the set's frame (its outline the print's rectangle)."""
    cx, cz, w, h = PICTURE
    return PT._plate("pic", _rect(cx - 0.5 * w, cz - 0.5 * h, cx + 0.5 * w, cz + 0.5 * h, 0.03), WALL_Y - 0.01, 0.004,
                     None)


def _on_board(mesh, front):
    """A rounded_panel (outline (x, along), its face at z = thickness) stood on the easel's board: x across, its outline's
    y up the board, its face `front` m in front of the board's face (its back toward the board)."""
    lean = math.radians(EASEL[3])
    up = np.array([0.0, math.sin(lean), math.cos(lean)])
    nrm = np.array([0.0, -math.cos(lean), math.sin(lean)])
    thick = float(mesh.V[:, 2].max())
    M = np.stack([np.array([1.0, 0.0, 0.0]), up, nrm], 1)        # det +1: the panel keeps its winding
    m = mesh.apply(M, (front - thick) * nrm)
    return m if m.volume() > 0 else m.flip()


def _easel():
    """The flip chart's easel in its own frame (x across, y back, z up; placed and turned by EASEL): two front legs and
    a back leg of card strips behind the board, the board leaning back on them, a ledge along its foot, the pad's
    backing and its binding over the board's top."""
    lean = math.radians(EASEL[3])
    up = np.array([0.0, math.sin(lean), math.cos(lean)])
    nrm = np.array([0.0, -math.cos(lean), math.sin(lean)])
    bw, b0, b1, bt = BOARD
    wood = _mi("easel")

    def strip(a, b, w=0.028, t=0.008, face=nrm):
        m = S.sweep(np.array([a, b], float), S.rrect(t, w, 0.003, 2), up=face, mat=wood)
        return m if m.volume() > 0 else m.flip()
    meshes = []
    for sx in (-1.0, 1.0):                                  # the front legs, just outside the sheets, behind the board
        foot = np.array([sx * 0.36, 0.0, 0.0])
        head = sx * 0.3 * np.array([1.0, 0.0, 0.0]) + 1.76 / up[2] * up
        meshes.append(strip(foot - (bt + 0.006) * nrm, head - (bt + 0.006) * nrm, face=-nrm))
    meshes.append(strip(1.76 / up[2] * up - 0.06 * nrm, (0.0, 0.72, 0.0), face=(1.0, 0.0, 0.0)))   # the back leg
    board = S.rounded_panel(np.array([[-0.5 * bw, b0], [0.5 * bw, b0], [0.5 * bw, b1], [-0.5 * bw, b1]]), bt,
                            r_edge=0.004, mat=wood)
    meshes.append(_on_board(board, 0.0))
    w, L, _thick, _gap = SHEET
    backing = S.rounded_panel(np.array([[-0.5 * w, b1 + HINGE_UP - L], [0.5 * w, b1 + HINGE_UP - L],
                                        [0.5 * w, b1 + HINGE_UP], [-0.5 * w, b1 + HINGE_UP]]), 0.003, r_edge=0.001,
                              mat=_mi("sheet"))
    meshes.append(_on_board(backing, 0.003))
    ledge = S.rounded_panel(np.array([[-0.5 * bw - 0.02, -0.05], [0.5 * bw + 0.02, -0.05], [0.5 * bw + 0.02, 0.0],
                                      [-0.5 * bw - 0.02, 0.0]]), 0.012, r_edge=0.003, mat=wood)
    lv = ledge.V                                            # lying along the board's foot, sticking out in front
    ledge = S.Mesh(np.outer(lv[:, 0], (1.0, 0.0, 0.0)) + np.outer(-lv[:, 1], nrm) + np.outer(lv[:, 2] - 0.012, up) +
                   (b0 - 0.005) * up, ledge.Q, ledge.T, ledge.Qm, ledge.Tm)
    meshes.append(ledge if ledge.volume() > 0 else ledge.flip())
    hinge = up * (b1 + HINGE_UP) + 0.006 * nrm
    meshes.append(S.tube(np.array([hinge - (0.5 * w + 0.02, 0, 0), hinge + (0.5 * w + 0.02, 0, 0)]), 0.011, sides=12,
                         mat=_mi("clip")))
    return meshes


def _desk(seed):
    """The desk at stage right, its front to the lens: a front panel of card (a drawer pencilled on it, two brass
    knobs), its top, its sides; on it the pile under the stamped papers, the out-tray, the stamp pad, the pencil cup
    and its pencils, the apple, the composition book and the toy telephone. In the set's frame."""
    rng = PT._rng(seed, "office", "desk")
    x, y, hw, hd = DESK
    z = DESK_Z
    plates = [PT._plate("desk", _rect(x - hw, 0.0, x + hw, z - 0.02, 0.1), y - hd, 0.012, PT.SNIP_BIG)]
    plates.append(PT._plate("desk_top", PT.densify(np.array([[x - hw - 0.02, y - hd - 0.025], [x + hw + 0.02,
                                                                                               y - hd - 0.025],
                                                             [x + hw + 0.02, y + hd], [x - hw - 0.02, y + hd]]), 0.1),
                            0.0, 0.022, PT.SNIP, frame=(LYING, (0.0, 0.0, z))))
    for sx in (-1.0, 1.0):
        side = PT.densify(np.array([[y - hd, 0.0], [y + hd, 0.0], [y + hd, z - 0.022], [y - hd, z - 0.022]]), 0.1)
        plates.append(PT._plate("desk", side, -0.006, 0.012, PT.SNIP, frame=(SIDE, (x + sx * (hw - 0.01), 0.0, 0.0))))
    strips = []
    yf = y - hd - 0.0005
    for (a, b) in (((x - 0.3, z - 0.07), (x + 0.3, z - 0.07)), ((x - 0.3, z - 0.2), (x + 0.3, z - 0.2)),
                   ((x - 0.3, z - 0.07), (x - 0.3, z - 0.2)), ((x + 0.3, z - 0.07), (x + 0.3, z - 0.2))):
        p = np.stack([np.linspace(a[0], b[0], 20), np.full(20, yf), np.linspace(a[1], b[1], 20)], 1)
        strips.append(("ink", p, (0.0, -1.0, 0.0), 0.005, 0.0003))
    brads = [(x + dx, z - 0.135, yf - 0.002, y - hd + 0.012) for dx in (-0.12, 0.12)]
    meshes = []
    # the pile under the papers that are stamped
    px, py, pw, pl, n = PILE
    for k in range(n):
        R = _turn_z(float(rng.uniform(-3.0, 3.0)))
        sheet = PT._plate("paper", _rect(-0.5 * pw, -0.5 * pl, 0.5 * pw, 0.5 * pl, 0.05), 0.0, PAPER_T * 0.9, None,
                          frame=(R @ np.array(LYING), (px + float(rng.uniform(-0.004, 0.004)),
                                                       py + float(rng.uniform(-0.004, 0.004)), z + (k + 1) * PAPER_T)))
        plates.append(sheet)
    # the out-tray: a card base and its wall bent round it
    tx, ty, thw, thd, th = TRAY
    base = S.rounded_panel(_rrect(0.0, 0.0, thw + 0.01, thd + 0.01, 0.012), 0.006, r_edge=0.002, mat=_mi("tray"))
    meshes.append(base.moved((tx, ty, z)))
    ring = _rrect(0.0, 0.0, thw + 0.006, thd + 0.006, 0.012, 8)
    path = np.stack([ring[:, 0] + tx, ring[:, 1] + ty, np.full(len(ring), z + 0.006 + 0.5 * th)], 1)
    meshes.append(S.sweep(path, S.rrect(0.005, th, 0.002, 2), up=(0.0, 0.0, 1.0), closed=True, mat=_mi("tray")).weld())
    # the stamp pad: a tin and its inked pad
    ax, ay, ahw, ahd, ah = PAD
    tin = S.rounded_panel(_rrect(0.0, 0.0, ahw, ahd, 0.012), ah, r_edge=0.003, mat=_mi("inkpad"))
    meshes.append(tin.moved((ax, ay, z)))
    ink = S.rounded_panel(_rrect(0.0, 0.0, ahw - 0.01, ahd - 0.01, 0.008), 0.002, r_edge=0.0008, mat=_mi("inkpad_ink"))
    meshes.append(ink.moved((ax, ay, z + ah - 0.0005)))
    # the pencil cup and its pencils
    cx, cy, cr, ch = CUP
    cup = S.lathe([(0.0, 0.0), (cr, 0.0), (cr + 0.002, 0.004), (cr + 0.004, ch), (cr - 0.002, ch + 0.002),
                   (cr - 0.004, ch - 0.004), (cr - 0.004, 0.006), (0.0, 0.006)], seg=40, mat=_mi("pencil_cup"))
    meshes.append((cup if cup.volume() > 0 else cup.flip()).moved((cx, cy, z)))
    band = np.stack([(cr + 0.0045) * np.cos(np.linspace(0, 2 * math.pi, 40, endpoint=False)) + cx,
                     (cr + 0.0045) * np.sin(np.linspace(0, 2 * math.pi, 40, endpoint=False)) + cy,
                     np.full(40, z + 0.7 * ch)], 1)
    meshes.append(S.sweep(band, S.rrect(0.0015, 0.014, 0.0006, 1), up=(0, 0, 1), closed=True,
                          mat=_mi("star")).weld())
    for k, (dx, dy, tilt, turn, length) in enumerate(((-0.012, 0.008, 9.0, 30.0, 0.2), (0.014, -0.006, 12.0, 160.0, 0.18),
                                                      (0.002, 0.016, 6.0, 260.0, 0.21))):
        meshes += pencil(length, (cx + dx, cy + dy, z + 0.008), tilt, turn)
    # the apple
    ax, ay, ar = APPLE
    prof = [(0.0, 0.006), (0.35 * ar, 0.0), (0.8 * ar, 0.12 * ar), (ar, 0.6 * ar), (0.95 * ar, 1.15 * ar),
            (0.7 * ar, 1.55 * ar), (0.3 * ar, 1.6 * ar), (0.0, 1.45 * ar)]
    apple = S.lathe(prof, seg=36, mat=_mi("apple"))
    meshes.append((apple if apple.volume() > 0 else apple.flip()).moved((ax, ay, z)))
    meshes.append(S.tube(np.array([[ax, ay, z + 1.4 * ar], [ax + 0.004, ay, z + 1.85 * ar]]), 0.0028, sides=8,
                         mat=_mi("stem")))
    leaf = S.rounded_panel(PT.ccw(np.stack([0.026 * np.cos(np.linspace(0, 2 * math.pi, 24, endpoint=False)),
                                            0.011 * np.sin(np.linspace(0, 2 * math.pi, 24, endpoint=False))], 1)),
                           0.0015, r_edge=0.0006, mat=_mi("leaf"))
    leaf = leaf.apply(S.rot_matrix(rx=-60.0, rz=20.0), (ax + 0.022, ay - 0.004, z + 1.7 * ar))
    meshes.append(leaf if leaf.volume() > 0 else leaf.flip())
    # the composition book: its cover marbled with blots of two tones, its label, the tape down its spine
    bx, by, bhw, bhl, bturn = BOOK
    R = _turn_z(bturn)
    zb = z + 0.016
    plates.append(PT._plate("book", _rect(-bhw, -bhl, bhw, bhl, 0.04), 0.0, 0.016, None,
                            frame=(R @ np.array(LYING), (bx, by, zb))))
    brng = PT._rng(seed, "office", "marble")
    for j in range(34):
        cxj, cyj = brng.uniform(-bhw + 0.01, bhw - 0.008), brng.uniform(-bhl + 0.01, bhl - 0.01)
        if abs(cyj - 0.035) < 0.024 and abs(cxj) < 0.045:
            continue
        r = float(brng.uniform(0.004, 0.011))
        blot = PT.ccw(np.stack([cxj + r * (1 + 0.3 * np.sin(3 * np.linspace(0, 2 * math.pi, 14, endpoint=False) + j))
                                * np.cos(np.linspace(0, 2 * math.pi, 14, endpoint=False)),
                                cyj + r * 0.8 * np.sin(np.linspace(0, 2 * math.pi, 14, endpoint=False))], 1))
        plates.append(PT._plate("book_mottle" if j % 3 else "book_label", blot, -0.0004 - 0.0004 * (j % 2), 0.0004,
                                None, frame=(R @ np.array(LYING), (bx, by, zb))))
    plates.append(PT._plate("book_label", _rect(-0.042, 0.015, 0.042, 0.055, 0.02), -0.0012, 0.0006, None,
                            frame=(R @ np.array(LYING), (bx, by, zb))))
    plates.append(PT._plate("book_spine", _rect(-bhw - 0.002, -bhl - 0.001, -bhw + 0.018, bhl + 0.001, 0.04),
                            -0.0012, 0.0006, None, frame=(R @ np.array(LYING), (bx, by, zb))))
    meshes += telephone(PHONE[0], PHONE[1], z)
    return PT.Part("desk", plates, [], brads, {"strips": strips, "meshes": meshes})


def pencil(length, foot, tilt, turn):
    """A yellow pencil standing point down in its cup: a hexagonal barrel, the ferrule and the eraser on top; `foot` its
    lower end, leaning `tilt` degrees toward `turn`."""
    a, b = math.radians(tilt), math.radians(turn)
    d = np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)])
    f = np.asarray(foot, float)
    r = 0.0055
    p0, p1 = f + 0.02 * d, f + (length - 0.024) * d
    return [S.tube(np.array([p0, p1]), r, sides=6, mat=_mi("pencil")),
            S.tube(np.array([p1, p1 + 0.008 * d]), r * 1.02, sides=12, mat=_mi("ferrule")),
            S.tube(np.array([p1 + 0.008 * d, p1 + 0.018 * d]), r * 0.98, sides=12, mat=_mi("eraser"))]


def telephone(x, y, z):
    """A toy telephone on the desk at (x, y), facing the lens: a body of a rounded wedge's profile across x, a dial of
    card with its finger holes on its front, the handset across its top on two prongs."""
    prof = PT.ccw(np.array([[-0.07, 0.0], [0.07, 0.0], [0.055, 0.06], [-0.035, 0.07], [-0.06, 0.05]]))   # (y, z)
    panel = S.rounded_panel(prof, 0.14, r_edge=0.012, mat=_mi("phone"))
    V = panel.V                                             # (y, z, across) -> (x, y, z): a cyclic turn keeps winding
    panel = S.Mesh(np.stack([V[:, 2] - 0.07 + x, V[:, 0] + y, V[:, 1] + z], 1), panel.Q, panel.T, panel.Qm, panel.Tm)
    out = [panel if panel.volume() > 0 else panel.flip()]
    dial = S.rounded_panel(S.ellipse(0.033, 0.033, 40), 0.005, r_edge=0.002, mat=_mi("phone2"))
    holes = [S.rounded_panel(S.ellipse(0.0055, 0.0055, 14), 0.0015, r_edge=0.0006, mat=_mi("ink")).moved(
        (0.022 * math.cos(math.radians(a)), 0.022 * math.sin(math.radians(a)), 0.005)) for a in range(-60, 241, 30)]
    d = S.merge([dial] + holes).apply(S.rot_matrix(rx=79.0), (x, y - 0.0675, z + 0.034))   # its face to the lens
    out.append(d if d.volume() > 0 else d.flip())
    t = np.linspace(-1.0, 1.0, 21)
    path = np.stack([x + 0.085 * t, np.full(21, y + 0.005), z + 0.094 + 0.012 * (1.0 - t * t)], 1)
    out.append(S.tube(path, 0.011, sides=12, mat=_mi("phone"), aspect=1.25))
    for sx in (-1.0, 1.0):
        cup = S.lathe([(0.0, 0.0), (0.022, 0.0), (0.024, 0.014), (0.016, 0.02), (0.0, 0.02)], seg=24, mat=_mi("phone"))
        out.append((cup if cup.volume() > 0 else cup.flip()).moved((x + sx * 0.085, y + 0.005, z + 0.072)))
        out.append(S.tube(np.array([[x + sx * 0.05, y + 0.005, z + 0.064], [x + sx * 0.05, y + 0.005, z + 0.09]]),
                          0.005, sides=8, mat=_mi("phone2")))
    return out


def _chart(seed):
    """The wall chart: a sheet of squared paper pinned to the wall, its squares pencilled in pale ink and its two axes
    in ink."""
    x0, x1, z0, z1 = CHART
    y = WALL_Y - 0.004
    plates = [PT._plate("chart", _rect(x0, z0, x1, z1, 0.04), y - 0.002, 0.002, PT.SNIP)]
    strips = []
    yf = y - 0.0025
    for xg in np.arange(x0 + CHART_SQ, x1 - 0.005, CHART_SQ):
        strips.append(("grid", np.stack([np.full(12, xg), np.full(12, yf), np.linspace(z0 + 0.004, z1 - 0.004, 12)],
                                        1), (0.0, -1.0, 0.0), 0.0014, 0.0002))
    for zg in np.arange(z0 + CHART_SQ, z1 - 0.005, CHART_SQ):
        strips.append(("grid", np.stack([np.linspace(x0 + 0.004, x1 - 0.004, 12), np.full(12, yf), np.full(12, zg)],
                                        1), (0.0, -1.0, 0.0), 0.0014, 0.0002))
    ax = x0 + 0.03
    strips.append(("ink", np.stack([np.full(12, ax), np.full(12, yf - 0.0003), np.linspace(z0 + 0.02, z1 - 0.02, 12)],
                                   1), (0.0, -1.0, 0.0), 0.004, 0.0003))
    strips.append(("ink", np.stack([np.linspace(ax, x1 - 0.02, 12), np.full(12, yf - 0.0003), np.full(12, z0 + 0.03)],
                                   1), (0.0, -1.0, 0.0), 0.004, 0.0003))
    brads = [(x, z1 - 0.018, y - 0.004, WALL_Y + WALL_T) for x in (x0 + 0.02, x1 - 0.02)]
    return PT.Part("chart", plates, [], brads, {"strips": strips})


def _flies(height):
    za = height + FLY_Z
    return PT.Part("flies", [], [((-1.5, y, za), (1.5, y, za), PT.BATTEN_R, "cardboard") for y in BATTENS], [], {})


# ===================================================================================================================
# the party's pieces
# ===================================================================================================================
def balloon_part(name, role, seed):
    """A paper balloon hung by its top (the part's origin): an oval body, a sheen, the knot under it and a curl of
    string below; (Part, its width and height to the string's end)."""
    w, h = BALLOON
    rng = PT._rng(seed, "office", name)
    a = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    body = PT.ccw(np.stack([0.5 * w * np.cos(a) * (1.0 - 0.12 * np.sin(a)), -0.5 * h + 0.5 * h * np.sin(a)], 1))
    knot = PT.ccw(np.array([[-0.012, -h - 0.016], [0.012, -h - 0.016], [0.0, -h + 0.004]]))
    sheen = PT.ccw(np.stack([-0.22 * w + 0.018 * np.cos(a), -0.3 * h + 0.032 * np.sin(a)], 1))
    plates = [PT._plate(role, body, -0.5 * PT.PAPER, PT.PAPER, PT.SNIP_FINE),
              PT._plate(role, knot, -0.5 * PT.PAPER, PT.PAPER, PT.SNIP_FINE),
              PT._plate("sheen", sheen, -0.5 * PT.PAPER - 0.0012, 0.0008, PT.SNIP_FINE)]
    s = np.linspace(0.0, 1.0, 40)
    curl = np.stack([0.014 * np.sin(2.0 * math.pi * 2.2 * s + float(rng.uniform(0, 6))), np.zeros(40),
                     -h - 0.016 - 0.22 * s], 1)
    m = S.tube(curl, PT.THREAD_R * 1.2, sides=6, mat=_mi("thread"))
    return PT.Part(name, plates, [], [], {"meshes": [m]}), (w, h + 0.24)


def streamer_part(name, role, seed, length=2.4):
    """A paper streamer: a strip 5 cm wide twisting down from out of sight, its bottom end at the origin."""
    rng = PT._rng(seed, "office", name)
    s = np.linspace(0.0, 1.0, 160)
    z = s * length
    turns = float(rng.uniform(5.0, 7.0))
    ph = float(rng.uniform(0, 2 * math.pi))
    path = np.stack([0.025 * np.sin(2 * math.pi * 0.8 * s + ph), 0.012 * np.cos(2 * math.pi * 0.6 * s), z], 1)
    ang = 2.0 * math.pi * turns * s + ph
    N = np.stack([np.cos(ang), np.sin(ang), np.zeros(160)], 1)
    m = S.ribbon(path, 0.05, N, thick=0.0008, mat=_mi(role))
    return PT.Part(name, [], [], [], {"meshes": [m]})


def flags_part(seed):
    """The party's row of flags on a cord across the front, lowered on two threads (its origin the cord's middle)."""
    hs, _y, _z = PARTY_FLAGS
    rng = PT._rng(seed, "office", "party flags")
    x = np.linspace(-hs, hs, 81)
    sag = 0.08
    cz = -sag * (1.0 - (x / hs) ** 2)
    roles = ("balloon", "balloon2", "balloon3", "balloon4", "balloon5")
    plates = []
    n = 15
    for k in range(n):
        xc = -hs + (k + 0.5) * 2 * hs / n
        zc = -sag * (1.0 - (xc / hs) ** 2)
        tri = PT.ccw(np.array([[-0.055, 0.0], [0.055, 0.0], [0.0, -0.13]]))
        g = math.radians(float(rng.uniform(-5.0, 5.0)))
        R = ((math.cos(g), 0.0, -math.sin(g)), (0.0, 1.0, 0.0), (math.sin(g), 0.0, math.cos(g)))
        plates.append(PT._plate(roles[k % 5], PT.densify(tri, 0.03), 0.0012, PT.PAPER * 0.6, PT.SNIP_FINE,
                                frame=(R, (xc, 0.0, zc - 0.003))))
    cord = (np.stack([x, np.zeros(81), cz], 1), 0.002, "cardboard")
    tubes = [((sx * hs, 0.0, 0.0), (sx * hs, 0.0, 2.2), PT.THREAD_R, "thread") for sx in (-1.0, 1.0)]
    return PT.Part("party_flags", plates, tubes, [], {"cords": [cord]})


def cake_part():
    """The cake: three tiers of card, iced, one candle with its flame, hung by its candle's wick on a thread (the
    part's origin the bottom's middle)."""
    out, z = [], 0.0
    for k, (r, h, role) in enumerate(((0.085, 0.055, "cake2"), (0.064, 0.045, "cake3"), (0.044, 0.04, "cake2"))):
        tier = S.lathe([(0.0, 0.0), (r, 0.0), (r, h - 0.006), (r - 0.004, h), (0.0, h)], seg=40, mat=_mi(role))
        out.append((tier if tier.volume() > 0 else tier.flip()).moved((0.0, 0.0, z)))
        a = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
        drip = np.stack([(r + 0.0012) * np.cos(a), (r + 0.0012) * np.sin(a), z + h - 0.008 + 0.004 * np.cos(9 * a)], 1)
        out.append(S.sweep(drip, S.rrect(0.0015, 0.012, 0.0006, 1), up=(0, 0, 1), closed=True, mat=_mi("cake")).weld())
        icing = S.lathe([(0.0, h - 0.001), (r - 0.002, h - 0.001), (r - 0.003, h + 0.003), (0.0, h + 0.003)], seg=40,
                        mat=_mi("cake"))
        out.append((icing if icing.volume() > 0 else icing.flip()).moved((0.0, 0.0, z)))
        z += h
    out.append(S.tube(np.array([[0.0, 0.0, z], [0.0, 0.0, z + 0.06]]), 0.006, sides=10, mat=_mi("candle")))
    flame = S.lathe([(0.0, 0.0), (0.007, 0.008), (0.006, 0.016), (0.0, 0.028)], seg=16, mat=_mi("flame"))
    out.append((flame if flame.volume() > 0 else flame.flip()).moved((0.0, 0.0, z + 0.064)))
    return PT.Part("cake", [], [], [], {"meshes": out}), z + 0.092


# ===================================================================================================================
# the stamped papers and the chart's line
# ===================================================================================================================
def paper_mesh():
    _x, _y, pw, pl, _n = PILE
    m = S.rounded_panel(_rrect(0.0, 0.0, 0.5 * pw, 0.5 * pl, 0.003), PAPER_T * 0.9, r_edge=0.0008,
                        mat=_mi("paper"))
    return m


def mark_mesh():
    """The hanamaru on a paper (in the paper's frame, on its face)."""
    P = hanamaru(0.07)
    path = np.stack([P[:, 0], P[:, 1] + 0.02, np.full(len(P), PAPER_T * 0.9)], 1)
    return S.ribbon(path, 0.004, (0.0, 0.0, 1.0), lift=0.0004, thick=0.0004, mat=_mi("red"))


def _papers(flen):
    """The papers that are stamped, the first on top: Paper(name, mesh, mark, rest (x, y, z), tray (x, y, z))."""
    px, py, _pw, _pl, n0 = PILE
    tx, ty = TRAY[:2]
    out = []
    for k in range(flen):
        rest = (px, py, DESK_Z + (n0 + flen - k) * PAPER_T)
        tray = (tx, ty, DESK_Z + 0.006 + k * PAPER_T)
        out.append(Paper(f"paper{k + 1}", paper_mesh(), mark_mesh(), rest, tray))
    return out


def line_points(keys):
    """The chart line's corners in the set's frame (x, z): a short history rising to the first key's height, then for
    each later key a dip and a climb to its height (a zigzag); and for each key the index of its corner."""
    x0, x1, z0, z1 = CHART
    H = z1 - z0
    v0 = keys[0][1]
    xa, xh = x0 + 0.045, x0 + 0.36 * (x1 - x0)
    hist = [(xa, 0.08), (xa + 0.25 * (xh - xa), 0.16), (xa + 0.45 * (xh - xa), 0.12),
            (xa + 0.7 * (xh - xa), 0.5 * (0.12 + v0) + 0.04), (xa + 0.82 * (xh - xa), 0.5 * (0.12 + v0) - 0.03),
            (xh, v0)]
    pts = [(x, z0 + v * H) for x, v in hist]
    corner = [len(pts) - 1]
    K = len(keys)
    dx = (x1 - 0.03 - xh) / max(K - 1, 1)
    for k in range(1, K):
        xa_, xb = xh + (k - 1) * dx, xh + k * dx
        vp, v = keys[k - 1][1], keys[k][1]
        pts.append((xa_ + 0.45 * (xb - xa_), z0 + (vp - 0.05) * H))
        pts.append((xb, z0 + v * H))
        corner.append(len(pts) - 1)
    return np.array(pts), corner


def line_path(keys, p):
    """The line drawn up to `p` (0 .. len(keys) - 1 segments since the first key, fractional: the segment being drawn
    partly) resampled to LINE_N points by length along it, in the set's frame (x, y, z)."""
    P, corner = line_points(keys)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    k = int(math.floor(p))
    f = p - k
    end = cum[corner[min(k, len(corner) - 1)]]
    if k < len(corner) - 1:
        end = end + f * (cum[corner[k + 1]] - end)
    end = max(end, 0.002)
    q = np.linspace(0.0, end, LINE_N)
    y = WALL_Y - 0.004 - 0.002 - 0.0015
    return np.stack([np.interp(q, cum, P[:, 0]), np.full(LINE_N, y), np.interp(q, cum, P[:, 1])], 1)


def line_mesh(keys, p):
    return S.ribbon(line_path(keys, p), LINE_W, (0.0, -1.0, 0.0), lift=0.0, thick=0.0008, mat=_mi("red"))


# ===================================================================================================================
# the layout
# ===================================================================================================================
def scene(opts):
    """(Layout, Office) of a theatre with `office`: paper_theatre's layout with the office's statics in place of the
    grass, the hills, the sun and the battens (the backdrop plain), the party's balloons and cake for its hanging
    pieces, and the Office (the sheets, the ticks, the papers, the line, the party's other pieces, the picture)."""
    o = opts["office"]
    party = o["party"] is not None
    return _scene(opts["width"], opts["height"], opts["depth"], opts["seed"], len(o["flip"]), len(o["stamp"]),
                  o["line"], party, o["picture"])


@functools.lru_cache(maxsize=4)
def _scene(width, height, depth, seed, nflip, nstamp, line, party, picture):
    base = PT.layout(width, height, depth, seed)
    H = float(height)
    statics = []
    for p in base.statics:
        if p.name in ("sky", "floor"):                     # plain: no pencil lines, no sun's circle
            p = p._replace(special={k: v for k, v in p.special.items() if not k.startswith("pencil")})
        if p.name in ("floor", "base", "sky"):
            statics.append(p)
    statics += [_wall(H), _pane(H), _bunting(seed), _frame(seed, picture is not None), _chart(seed), _desk(seed)]
    ex, ey, eyaw, _lean = EASEL
    statics.append(PT.Part("easel", [], [], [], {"meshes": _easel(), "yaw": eyaw}, (ex, ey, 0.0)))
    flips = tuple(range(nflip))
    sheets = _sheets(seed, flips)
    ticks = _ticks(seed, sheets[1]) if len(sheets) > 1 else []
    papers = _papers(nstamp)
    hangs, pp = [], None
    if party:
        statics.append(_flies(H))
        za = H + FLY_Z
        ys = BATTENS
        for k, (x, y, ztop, role) in enumerate(BALLOONS):
            nm = f"balloon{k + 1}"
            part, size = balloon_part(nm, role, seed)
            yb = min(ys, key=lambda v: abs(v - y))
            r = PT._rng(seed, "office", "hang", nm)
            length = za - ztop
            period = 2.0 * math.pi * math.sqrt((length + 0.5 * size[1]) / PT.G)
            hangs.append(PT.Hang(nm, "balloon", ys.index(yb), (float(x), float(yb), float(za)), float(length), size,
                                 part, float(period), float(r.uniform(0, 2 * math.pi)), float(r.uniform(3.5, 6.5)),
                                 float(r.uniform(0, 2 * math.pi)), float(r.uniform(0.8, 1.2)), k))
        cake, ch = cake_part()
        cx, cy = CAKE_AT
        hangs.append(PT.Hang("cake", "cake", ys.index(cy), (cx, cy, za), float(za - DESK_Z - ch), (0.18, ch),
                             PT.Part("cake", [], [], [], {"meshes": [m.moved((0.0, 0.0, -ch))
                                                                     for m in cake.special["meshes"]]}),
                             1.0, 0.0, 5.0, 0.0, 0.0, len(BALLOONS)))
        streamers = []
        for k, (x, y, zb, role) in enumerate(STREAMERS):
            part = streamer_part(f"streamer{k + 1}", role, seed)
            streamers.append(part._replace(at=(float(x), float(y), float(zb))))
        statics += streamers
        hs, fy, fz = PARTY_FLAGS
        flags = flags_part(seed)._replace(at=(0.0, fy, fz))
        statics.append(flags)
        pp = Party(tuple(s.name for s in streamers), flags.name, (cx, cy))
    lay = base._replace(statics=statics, hangs=hangs, sun=None)
    printed = None if picture is None else picture_plate()
    return lay, Office(sheets, ticks, papers, line, pp, printed, "pane")


# ===================================================================================================================
# motion (clip seconds t, arrays)
# ===================================================================================================================
def _dt(opts):
    """A step of the set's grid (1/12 s without `step`)."""
    return 1.0 / (opts["step"] if opts["step"] > 0.0 else 12.0)


def flip_pose(opts, t_flip, t):
    """The pose (0 .. 4) at t of a sheet flipped ON t_flip: lifted two steps before, rising one step before, over the
    top ON its time, hanging behind a step after."""
    t = np.asarray(t, float)
    out = np.zeros(t.shape, int)
    d = _dt(opts)
    on = PP.land(opts, t_flip)
    for k, a in enumerate((on - 2 * d, on - d, on, on + d)):
        out = np.where(t >= a, k + 1, out)
    return out


def tick_shown(opts, t_tick, t):
    """(the short stroke shown, the long stroke shown) of a check mark ON t_tick: the short a step before."""
    t = np.asarray(t, float)
    on = PP.land(opts, t_tick)
    return t >= on - _dt(opts), t >= on


def paper_place(opts, office, k, t):
    """The k-th stamped paper at t: (x, y, z, turn) on the pile until its stamp, then sliding into the tray over SLIDE
    s (lifted a little as it goes, turning a few degrees and back), in the tray after; and its mark shown from its
    stamp."""
    t = np.asarray(t, float)
    p = office.papers[k]
    t0 = PP.land(opts, opts["office"]["stamp"][k])
    u = np.clip((t - t0) / SLIDE, 0.0, 1.0)
    e = PT.smoothstep(u)
    a, b = np.asarray(p.rest), np.asarray(p.tray)
    pos = a[None] + e[:, None] * (b - a)[None]
    pos[:, 2] += 0.03 * np.sin(math.pi * u)
    turn = math.radians(9.0) * np.sin(math.pi * u) * (1 if k % 2 else -1)
    return pos[:, 0], pos[:, 1], pos[:, 2], turn, t >= t0


def line_progress(opts, keys, t):
    """How much of the chart's line is drawn at t: the segments since the first key, each drawn over DRAW steps and
    whole ON its key's time."""
    t = np.asarray(t, float)
    d = DRAW * _dt(opts)
    out = np.zeros(t.shape)
    for tk, _v in keys[1:]:
        on = PP.land(opts, tk)
        out += np.clip((t - (on - d)) / d, 0.0, 1.0)
    return np.round(out, 3)


def party_drop(opts, t, height, bounce=0.03):
    """How far over its place a party piece is at t: `height` until it sets off `fall` s before `at`, falling faster
    until it is there ON `at`, a small bounce after; and whether it is still out of sight (before it sets off)."""
    t = np.asarray(t, float)
    pa = opts["office"]["party"]
    on = PP.land(opts, pa["at"])
    a = on - pa["fall"]
    u = np.clip((t - a) / pa["fall"], 0.0, 1.0)
    z = height * (1.0 - u * u) + np.abs(PT.settle(t, on, bounce, 2.6, 0.8))
    return z, t < a


def motion(opts, lay, office, t):
    """Every keyed value at the clip seconds t of a theatre with `office` (on the set's steps): ([Channel], {object:
    hidden}, {flipbook: (states, index)}). The sheets flip, the ticks show, the stamped papers slide into the tray and
    show their marks, the chart's line draws on (a flipbook of how much is drawn), the party comes down: the balloons
    and the cake on their threads, the streamers and the flags."""
    t = np.asarray(t, float)
    Ch = PT.Channel
    o = opts["office"]
    ch, hidden, flips = [], {}, {}
    for k, sh in enumerate(office.sheets):
        if sh.flips:
            pose = flip_pose(opts, o["flip"][k], t)
            states = sorted(set(pose.tolist()))
            flips[sh.name] = (states, np.array([states.index(v) for v in pose]))
    for tk in office.ticks:
        if "sheet2" in flips:
            flips[tk.name] = flips["sheet2"]
    for j, tt in enumerate(o["tick"]):
        a, b = tick_shown(opts, tt, t)
        hidden[f"tick{j + 1}a"] = ~a
        hidden[f"tick{j + 1}b"] = ~b
    for j in range(len(o["tick"]), len(BOXES[1])):
        if office.ticks:
            hidden[f"tick{j + 1}a"] = np.ones(t.shape, bool)
            hidden[f"tick{j + 1}b"] = np.ones(t.shape, bool)
    for k, p in enumerate(office.papers):
        x, y, z, turn, marked = paper_place(opts, office, k, t)
        ch += [Ch(p.name, "location", 0, x), Ch(p.name, "location", 1, y), Ch(p.name, "location", 2, z),
               Ch(p.name, "rotation_euler", 2, turn)]
        hidden[f"mark{k + 1}"] = ~marked
    if o["line"] is not None:
        prog = line_progress(opts, o["line"], t)
        states = sorted(set(prog.tolist()))
        flips["line"] = (states, np.array([states.index(v) for v in prog]))
    if office.party is not None:
        on = PP.land(opts, o["party"]["at"])
        for h in lay.hangs:
            if h.kind == "cake":                            # down onto the desk on its thread, there ON `at`
                drop, gone = party_drop(opts, t, h.length - 0.05, bounce=0.012)
                length = h.length - drop
                ch += [Ch(h.name, "location", 2, -length), Ch(h.name + "_thread", "scale", 2, length)]
            else:                                           # wound up out of sight, let down, bobbing on after
                drop, gone = party_drop(opts, t, h.length - 0.05, bounce=0.05)
                env = PT.smoothstep((t - on) / 0.6) * (t >= on)
                length = h.length - drop + BOB[0] * env * np.sin(2.0 * math.pi * (t - on) / BOB[1] + h.phase)
                side, fb, twist = PT.amplitudes(opts, h)
                w = 2.0 * math.pi / h.period
                ch += [Ch(h.name + "_hang", "rotation_euler", 1, side * env * np.sin(w * (t - on) + h.phase)),
                       Ch(h.name + "_hang", "rotation_euler", 0, fb * env * np.sin(w * (t - on) + h.phase + 1.9)),
                       Ch(h.name, "location", 2, -length),
                       Ch(h.name, "rotation_euler", 2, twist * env * np.sin(2 * math.pi * t / h.twist_period)),
                       Ch(h.name + "_thread", "scale", 2, length)]
            hidden[h.name] = gone
            hidden[h.name + "_thread"] = gone
        statics = {p.name: p for p in lay.statics}
        for nm in office.party.streamers + (office.party.flags,):
            z, gone = party_drop(opts, t, 2.4)
            ch.append(Ch(nm, "location", 2, statics[nm].at[2] + z))
            hidden[nm] = gone
    return ch, hidden, flips


def sheet_positions(sheet, pose):
    """A sheet's (or a tick's) vertices in `pose`, in the easel's frame."""
    return bend(sheet.local, pose, SHEET[1], lap_radius(sheet), sheet.offset)


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, lay, office):
    out = PT.objects(name, lay)
    out += [f"{name}_{s.name}" for s in office.sheets + office.ticks]
    for p in office.papers:
        out += [f"{name}_{p.name}", f"{name}_mark{p.name[5:]}"]
    if office.line is not None:
        out.append(f"{name}_line")
    if office.picture is not None:
        out.append(f"{name}_picture")
    out += [f"{name}_easel_{k}" for k in easel_marks()]
    return out


def easel_marks():
    """{name: point in the easel's frame}: the pad's middle (`flip`) and the list's boxes (`box1` .. `box3`), the use
    points that go with the flip chart (each an empty `<name>_easel_<name>` under the easel)."""
    lean = math.radians(EASEL[3])
    up = np.array([0.0, math.sin(lean), math.cos(lean)])
    nrm = np.array([0.0, -math.cos(lean), math.sin(lean)])
    top = BOARD[2] + HINGE_UP
    out = {"flip": up * (top - 0.5 * SHEET[1]) + 0.01 * nrm}
    for j, sm in enumerate(BOXES[1]):
        out[f"box{j + 1}"] = np.array([BOXES[0], 0.0, 0.0]) + up * (top - sm) + 0.012 * nrm
    return out


def easel_point(p):
    """A point (x, y, z) in the easel's frame in the set's."""
    ex, ey, yaw, _l = EASEL
    return tuple(float(v) for v in _turn_z(yaw) @ np.asarray(p, float) + (ex, ey, 0.0))


def card_extra(name, opts, lay, office):
    """What the office adds to the card: use.look `window` (the opening's middle), `picture`, `chart`, `chart_top` (the
    sheet's top middle), `flip` (the pad's middle), `box1` .. `box3` (the list's boxes; these two ride the flip chart's
    empties, wherever `easel` moves it), `desk` (its top's middle), `pile` (the top of the pile where a stamp comes
    down), `pad` (the stamp pad's top), `tray`, `cake`; and the `theatre` entry `office` (its times and where its pieces
    stand)."""
    x0, x1, z0, z1 = WINDOW
    cx, cz = PICTURE[:2]
    c0, c1, cz0, cz1 = CHART
    marks = [{"name": k, "point": [round(v, 4) for v in easel_point(p)], "object": f"{name}_easel_{k}"}
             for k, p in easel_marks().items()]
    px, py, _pw, _pl, n0 = PILE
    pile_z = DESK_Z + (n0 + len(office.papers)) * PAPER_T
    r4 = lambda v: [round(float(c), 4) for c in v]                                    # noqa: E731
    look = [{"name": "window", "point": r4((0.5 * (x0 + x1), WALL_Y, 0.5 * (z0 + z1)))},
            {"name": "picture", "point": r4((cx, WALL_Y, cz))},
            {"name": "chart", "point": r4((0.5 * (c0 + c1), WALL_Y, 0.5 * (cz0 + cz1)))},
            {"name": "chart_top", "point": r4((0.5 * (c0 + c1), WALL_Y, cz1))}] + marks + [
            {"name": "desk", "point": r4((DESK[0], DESK[1], DESK_Z))},
            {"name": "pile", "point": r4((px, py, pile_z))},
            {"name": "pad", "point": r4((PAD[0], PAD[1], DESK_Z + PAD[4]))},
            {"name": "tray", "point": r4((TRAY[0], TRAY[1], DESK_Z + 0.006))}]
    if office.party is not None:
        look.append({"name": "cake", "point": r4((CAKE_AT[0], CAKE_AT[1], DESK_Z + 0.1)), "object": f"{name}_cake"})
    o = opts["office"]
    info = {"office": {"flip": list(o["flip"]), "tick": list(o["tick"]), "stamp": list(o["stamp"]),
                       "line": None if o["line"] is None else [list(k) for k in o["line"]],
                       "party": o["party"], "picture": o["picture"], "wall_y": WALL_Y, "window": list(WINDOW),
                       "chart": list(CHART), "desk": {"at": [DESK[0], DESK[1]], "top": DESK_Z, "pile_top":
                                                      round(pile_z, 4)},
                       "easel": list(EASEL), "easel_keys": None if o["easel"] is None else [list(k) for k in o["easel"]],
                       "pane": f"{name}_pane"}}
    return look, info
