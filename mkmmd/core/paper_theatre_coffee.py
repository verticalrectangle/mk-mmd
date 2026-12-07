"""The paper café dressed as a coffee house of wood, brick and rusty iron (`[[set]] kind = "paper_theatre"`, key
`cafe.coffee`; docs/design.md: Sets), numpy only: the option, the drawing of every piece, where everything stands, how
the paper audience and its penlights move, and what it adds to the card. paper_theatre_cafe hands a café with `coffee`
over to `scene_of`, `motion`, `objects` and `card_extra` here; a café without it never comes here and is built as it
always was.

The set's frame is the theatre's: she sits at the origin facing -Y (+X her left, frame right from the front), the
floor's top is z = 0. The café's wall, window, skyline, bunting, plant, sky border, hole and lamps are gone (the hole's
pieces are made and hidden: `hole` and `slap` are refused); in their place, laid out for 9:16 frames in front of her
(nothing but brick round her head from close in front, the top middle over her head plain brick, the frame's right edge
left to what reads under a phone app's buttons):

  * the floor laid with boards of paper along Y (`plank`, `plank2`, `plank3`, staggered joints, the dark `floor` card
    showing in the seams);
  * a brick wall across the stage at WALL_Y: a card of mortar (`mortar`) with every brick a piece of paper glued on in
    running bond (`brick`, a few `brick2` and `brick3`);
  * a tall window in it at frame left (WINDOW): a grid of iron (`iron`) flecked with rust (`rust`), a soldier course of
    bricks over it, a board sill, and behind it one flat card, the object `<name>_pane` (`glass`), for a key to burn a
    street into; a potted plant hung on cords in front of its upper half (`pot`, `leaf`, `leaf2`);
  * a rusty iron beam overhead across the room (`rust`, `iron`, rivets), over every frame's top, and two bare bulbs on
    cords from it (`bulb` in an iron socket, two discs of paper light behind each, `glow`, `glow2`): one high at the
    left of her head, one at the right, swinging a little as the theatre's pieces do;
  * at frame right a chalkboard in a board frame (`board`, `board_chalk`: drawings, never a letter) and over it a shelf
    of cups on iron brackets (`cup`, `cup2`, `cup3`);
  * her little table (`table`: a round top of wood paper on three iron legs, its top TABLE[0] up and 2 TABLE[1]
    across; the toy theatre and her cup are props laid on it);
  * the paper audience: little tables (`tables`) with a cup each and two flat paper dolls at each, one at its side
    toward the room's middle, one behind it further out (`doll`, `doll2`, `doll_hair`, `doll_face`, `doll_ink`), each on
    a flat chair of board paper, its head in profile turned to her (plain paper, one dot of an eye). A doll's arms are
    objects on its shoulders (`<name>_doll<i>_arm_L`, `_arm_R`, their length seen from the front their scale z), and in
    each fist a paper penlight, `<name>_doll<i>_light_L` / `_R` (a handle, a thin tube in `light` (foam), `light2`
    (gold) or `light3` (iris, one), a rim of its `halo` paper and a softer one of `haze` round it), off and hidden
    until `raise`. `raise` ([on, up] clip seconds, or on alone: up RAISE after it): the lights come on in the fists ON
    on and rise past the lens to be up ON up; then each move of `sway` ([[t, move], ...] or [t, move, amount], move one
    of "left", "right", "up", "down", amount 0 .. 1 of its lean and hop): each pair of lights, its two arms nearly
    meeting over the doll's head, leans INWARD of its doll and rocks in arcs to that pose ON t (left and right toward
    that side of the frame, up overhead with a hop in the chair, down back to the middle with a dip and a bounce);
    `lower`: they sink past the lens and are off ON it. Before `raise` the dolls sit still.

Everything moving is held on the set's `step` grid; what lands on a moment is there on the step held on its frame
(paper_theatre_pond.land), what travels sets off early."""
import math
from collections import namedtuple

import numpy as np

from . import paper_cafe as CF
from . import paper_theatre as PT
from . import paper_theatre_pond as PP
from . import shell as S

# --- where everything stands (the set's frame, metres)
WALL_Y = 1.05                   # the brick wall's face
WALL_T = 0.02                   # its card
WALL_X = 1.65                   # its half width
WALL_TOP = 3.5                  # its top
BRICK = (0.25, 0.085, 0.016)    # a brick's length and height, the mortar between
BRICK_UP = 0.006                # the bricks' face stands this far in front of the mortar's
WINDOW = (-1.32, -0.62, 0.52, 2.5)  # the tall window's opening: x0, x1, sill, head (frame left from the front: a
#                                     9:16 frame's right edge lies under a phone app's buttons)
IRON = (0.045, 0.022, 2, 6)     # its iron frame's width, a bar's width, panes across and up
SILL = (0.06, 0.02)             # the sill board's depth out of the wall and its thickness
PANE_BACK = 0.06                # the pane's card this far behind the wall's face
BEAM = (0.42, 2.9, 0.2, 0.035)  # the beam's face (y), its middle's height, its depth (face height), its flanges'
BULBS = ((-0.42, 1.0), (0.45, 0.85))   # x on the beam, the cord's length: one at the left over her ears' height (in a
#                                        medium's top left corner), one higher at the right
BULB = (0.018, 0.04, 0.042, 0.11)   # the socket's radius and height, the bulb's radius and height
GLOW = (0.085, 0.055)          # the paper light round a bulb: its outer disc's radius, its inner one's
BULB_SWING = 0.5               # the bulbs' share of the theatre's `swing`
PLANT = (-0.64, 0.72, 0.3)     # the hanging plant: x, y, its cords' length (in front of the window's upper half)
BOARD = (0.62, 1.26, 0.9, 1.56, 0.04)   # the chalkboard: x0, x1, z0, z1, its frame's width (frame right)
SHELF = (0.62, 1.24, 1.84, 0.13)   # the shelf: x0, x1, its top's height, its depth
TABLE = (0.66, 0.3, 0.035)      # her table: its top's height, its radius, its top's card
TABLE_LEGS = (0.24, 0.27)       # its legs: at this radius under the top, splaying out to this one at the floor
AUD_TABLE = (CF.TOP_Z, 0.2)     # an audience table: its top's height and radius
DOLL_AT = ((0.2, 0.18), (-0.06, 0.27))   # its two dolls from the table's middle (x toward the room's middle, y back):
#                                           one at its inner side, one behind it a little further out
DOLL_SCALE = 1.05
SHOULDER = (0.11, 0.37)         # a doll's shoulder from its seat line's middle (x out, z up), at scale 1
NECK = 0.46                     # the top of a doll's sweater, where its neck goes up into its head (scale 1)
ARM = (0.29, 0.026, 0.026)      # an arm's length, its half width, its fist's radius (scale 1)
PEN = (0.05, 0.21, 0.0035, 0.004, (0.003, 0.006))   # a penlight past the fist: its handle's length, the tube's, the
#                                    tube's and the handle's half widths, its two rims of paper glow round the tube
LIGHTS = ("light", "light2", "light2", "light3")   # each doll's one penlight in turn: foam, gold, one iris
TRAVEL = 0.25                   # s a swing takes to arrive (it lands ON its time)
SINK = 0.5                      # s the lights take to sink at `lower`
RAISE = 0.3                     # s they take to rise when `raise` gives no time they are up by
LEAN = {"raised": 0.0, "down": 0.0, "left": -17.2, "right": 17.2}   # degrees the light leans to frame right of its
#                                                                     middle (it is held in the doll's inner hand)
CENTRE = 0.3                    # degrees its middle leans toward the room's middle
UP = (0.0, 0.03)                # "up": its lean inward (degrees), the hop in the chair (m)
REST = 177.0                    # degrees from straight up an arm hangs at rest (a hair out from the body)
BOUNCE = (0.015, 3.0, 3.0, 0.5)    # the "down"'s bounce: the dip (m), the light's wobble (degrees), Hz, s to settle
FLAT = 0.15                     # an arm's least length on its way up or down past the lens (foreshortened, 0 .. 1)
TURN = 0.4                      # the share of a rise or a sink the arm takes coming toward the lens (hanging), the rest
#                                 going up (or the other way round for a sink)
MOVES = ("left", "right", "up", "down")
SHORT = 0.35                    # a light seen shorter than this (on its way past the lens) is hidden for that step
COLUMN = (-0.61, -0.51, 0.15, 2.86)   # the rusted iron column at the window's right edge: its front flange from x0 to
#                                       x1, how far in front of the wall, its height (up to the beam)
COFFEE = {"table": (0.0, -0.5), "tables": ((-0.8, 0.6), (0.8, 0.6)), "bulbs": BULBS, "raise": None, "sway": (),
          "lower": None}
LYING = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))    # a plate lying flat, its face up
SIDE = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))     # a plate standing across the wall, its x along +y

Doll = namedtuple("Doll", "name at body arms lights shoulders fist inward roles")   # at: its seat line's middle;
#   arms, lights: {side: Part}; shoulders {side: (x, y, z)} in the doll's frame; fist: the light's origin in its arm's
#   frame; inward: +1 facing (and leaning) toward +x, -1 toward -x; roles {side: the light's role}
Coffee = namedtuple("Coffee", "dolls tables")


def _err(msg):
    return PT.TheatreError(f"paper_theatre: cafe.coffee: {msg}")


def _xy(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise _err(f"{what} = {v!r}: [x, y]")
    return (PT._number(v[0], f"cafe.coffee.{what}"), PT._number(v[1], f"cafe.coffee.{what}"))


def check(v):
    """`cafe.coffee`: true or a table {table, tables, bulbs, raise, sway, lower} (COFFEE); None or false: none. `raise`:
    a clip second (the lights on; up RAISE after it) or [on, up]; `sway`: [[t, move], ...] or [t, move, amount]
    (amount 0 .. 1 of the move's lean and hop, 1 if absent)."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise _err(f"{v!r}: true or a table of {sorted(COFFEE)}")
    bad = sorted(set(v) - set(COFFEE))
    if bad:
        raise _err(f"unknown keys {bad} (known: {sorted(COFFEE)})")
    o = dict(COFFEE, **v)
    o["table"] = None if o["table"] is False else _xy(o["table"], "table")
    if not isinstance(o["tables"], (list, tuple)):
        raise _err(f"tables = {o['tables']!r}: a list of [x, y]")
    o["tables"] = tuple(_xy(t, "tables") for t in o["tables"])
    if not isinstance(o["bulbs"], (list, tuple)):
        raise _err(f"bulbs = {o['bulbs']!r}: a list of [x, cord length]")
    bulbs = []
    for b in o["bulbs"]:
        x, length = _xy(b, "bulbs")
        if not (abs(x) <= WALL_X - 0.1 and 0.1 <= length <= BEAM[1] - 0.3):
            raise _err(f"bulbs: {list(b)}: x within {WALL_X - 0.1:g} of the middle, a cord of 0.1 .. "
                       f"{BEAM[1] - 0.3:g} m")
        bulbs.append((x, length))
    o["bulbs"] = tuple(bulbs)
    r = o["raise"]
    if r is not None:
        if isinstance(r, (list, tuple)):
            if len(r) != 2:
                raise _err(f"raise = {r!r}: a clip second or [on, up]")
            on, up = (PT._number(x, "cafe.coffee.raise") for x in r)
        else:
            on = PT._number(r, "cafe.coffee.raise")
            up = on + RAISE
        if up <= on:
            raise _err(f"raise = {r!r}: the lights are up after they come on")
        o["raise"] = (on, up)
    o["lower"] = None if o["lower"] is None else PT._number(o["lower"], "cafe.coffee.lower")
    sway = []
    for s in o["sway"]:
        if not isinstance(s, (list, tuple)) or len(s) not in (2, 3) or s[1] not in MOVES:
            raise _err(f"sway: {s!r}: [clip second, one of {list(MOVES)}] or [clip second, move, amount]")
        amount = PT._number(s[2], "cafe.coffee.sway amount", 0.0, 1.0) if len(s) == 3 else 1.0
        sway.append((PT._number(s[0], "cafe.coffee.sway"), str(s[1]), amount))
    times = [s[0] for s in sway]
    if times != sorted(times) or len(set(times)) != len(times):
        raise _err("sway: the moves' times rising")
    if sway and (o["raise"] is None or sway[0][0] <= o["raise"][1]):
        raise _err("sway: the lights are up (`raise`) before the first move")
    if o["lower"] is not None and (o["raise"] is None or o["lower"] <= max([o["raise"][1]] + times)):
        raise _err("lower: after `raise` and the last move")
    o["sway"] = tuple(sway)
    return o


def layout_key(coffee):
    """What of `cafe.coffee` the layout depends on (hashable, for the cache), or None without it."""
    if coffee is None:
        return None
    return (coffee["table"], coffee["tables"], coffee["bulbs"])


# ===================================================================================================================
# drawings
# ===================================================================================================================
def _rect(x0, z0, x1, z1, step=0.05):
    return PT.densify(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float), step)


def brick_courses(seed):
    """[(role, x0, z0, x1, z1)] of the wall's bricks in running bond, none over the window, its soldier course or its
    sill; a brick at the window's sides cut to it."""
    L, H, m = BRICK
    x0w, x1w, sill, head = WINDOW
    fw = IRON[0]
    rng = PT._rng(seed, "bricks")
    gap_lo, gap_hi = x0w - fw - m, x1w + fw + m
    top_hole = head + fw + 0.2 + m                         # over the soldier course
    out = []
    n = int(WALL_TOP / (H + m))
    for row in range(n):
        z0 = m + row * (H + m)
        z1 = z0 + H
        off = -WALL_X - (0.5 * (L + m) if row % 2 else 0.0)
        x = off
        while x < WALL_X:
            a, b = max(x, -WALL_X), min(x + L, WALL_X)
            x += L + m
            if b - a < 0.05:
                continue
            if z1 > sill - fw - 0.03 and z0 < top_hole and b > gap_lo and a < gap_hi:
                if a < gap_lo:
                    b = gap_lo - m
                elif b > gap_hi:
                    a = gap_hi + m
                else:
                    continue
                if b - a < 0.04:
                    continue
            r = float(rng.uniform())
            role = "brick" if r < 0.72 else ("brick2" if r < 0.9 else "brick3")
            out.append((role, a, z0, b, z1))
    return out


def _brick(role, a, z0, b, z1, y, rng):
    """One brick of paper: its rectangle a hair uneven (corners nudged, a little turned)."""
    P = np.array([[a, z0], [b, z0], [b, z1], [a, z1]], float) + rng.uniform(-0.002, 0.002, (4, 2))
    c = P.mean(0)
    g = math.radians(float(rng.uniform(-0.5, 0.5)))
    Rm = np.array([[math.cos(g), -math.sin(g)], [math.sin(g), math.cos(g)]])
    return PT._plate(role, PT.densify((P - c) @ Rm.T + c, 0.03), y, PT.PAPER, PT.SNIP)


def _wall(seed):
    """The brick wall: the mortar's card (the window cut in it), every brick a paper on it, the soldier course over the
    window and the stands behind."""
    x0w, x1w, sill, head = WINDOW
    fw = IRON[0]
    y = WALL_Y
    hole = _rect(x0w - 0.002, sill, x1w + 0.002, head, 0.05)
    plates = [PT._plate("mortar", _rect(-WALL_X, 0.0, WALL_X, WALL_TOP, 0.25), y, WALL_T, PT.SNIP_BIG,
                        holes=(hole,))._replace(spacing=0.1)]
    rng = PT._rng(seed, "brick shapes")
    yb = y - BRICK_UP
    for role, a, z0, b, z1 in brick_courses(seed):
        plates.append(_brick(role, a, z0, b, z1, yb, rng))
    L, H, m = BRICK                                      # the soldier course: bricks on end over the window's head
    z0 = head + fw + m
    n = max(int(round((x1w - x0w + 2 * fw) / (H + m))), 3)
    w = (x1w - x0w + 2 * fw + 2 * m) / n
    for k in range(n):
        a = x0w - fw - m + k * w
        plates.append(_brick("brick2" if k % 3 else "brick3", a + 0.5 * m, z0, a + w - 0.5 * m, z0 + 0.2, yb, rng))
    for x in (-1.3, -0.4, 0.4, 1.4):
        plates.append(PT._stand(x, y + WALL_T, 0.5 * WALL_TOP, 0.6))
    return PT.Part("brick_wall", plates, [], [], {})


def _rust_on(bars, rng, y, count):
    """Flecks of rust on iron bars [(x0, z0, x1, z1)]: blots of a few ovals, each inside its bar."""
    out = []
    for _ in range(count):
        x0, z0, x1, z1 = bars[int(rng.integers(len(bars)))]
        w, h = x1 - x0, z1 - z0
        cx, cz = float(rng.uniform(x0, x1)), float(rng.uniform(z0, z1))
        a = 0.5 * min(w, h)
        long = float(rng.uniform(1.8, 4.5)) * a
        aa, bb = (long, 0.75 * a) if w > h else (0.75 * a, long)
        f = PT.inter(PT.union(PT.oval(cx, cz, aa, bb), PT.oval(cx + 0.4 * aa, cz + 0.3 * bb, 0.6 * aa, 0.6 * bb)),
                     PT.box(x0 + 0.002, z0 + 0.002, x1 - 0.002, z1 - 0.002))
        lo, hi = (cx - 1.6 * aa, cz - 1.6 * bb), (cx + 1.6 * aa, cz + 1.6 * bb)
        P = PT.drawn(f, lo, hi, 0.0012, 0.003)
        if len(P) >= 6:
            out.append(PT._plate("rust", P, y, PT.PAPER * 0.5, PT.SNIP_FINE))
    return out


def window_panes():
    """The window's panes [(x0, z0, x1, z1)] inside its iron (IRON: panes across and up)."""
    x0, x1, sill, head = WINDOW
    fw, bw, nx, nz = IRON
    w = (x1 - x0 - (nx - 1) * bw) / nx
    h = (head - sill - (nz - 1) * bw) / nz
    return [(x0 + i * (w + bw), sill + j * (h + bw), x0 + i * (w + bw) + w, sill + j * (h + bw) + h)
            for j in range(nz) for i in range(nx)]


def _window(seed):
    """The tall window: its iron frame and bars (one plate, the panes cut out of it) flecked with rust, the sill board
    and its iron brackets; the pane (`pane`) is a Part of its own."""
    x0, x1, sill, head = WINDOW
    fw, bw, nx, nz = IRON
    y = WALL_Y - 0.01
    holes = tuple(_rect(a, b, c, d, 0.05) for a, b, c, d in window_panes())
    plates = [PT._plate("iron", _rect(x0 - fw, sill - fw, x1 + fw, head + fw, 0.1), y, 0.008, PT.SNIP,
                        holes=holes)._replace(spacing=0.012)]
    bars = [(x0 - fw, sill - fw, x0, head + fw), (x1, sill - fw, x1 + fw, head + fw), (x0, head, x1, head + fw),
            (x0, sill - fw, x1, sill)]
    ps = window_panes()
    for j in range(nz - 1):
        a = ps[j * nx]
        bars.append((x0, a[3], x1, a[3] + bw))
    for i in range(nx - 1):
        a = ps[i]
        bars.append((a[2], sill, a[2] + bw, head))
    plates += _rust_on(bars, PT._rng(seed, "window rust"), y - 0.0015 - PT.PAPER * 0.5, 70)
    sd, st = SILL
    sx0, sx1 = x0 - fw - 0.04, x1 + fw + 0.04
    plates.append(PT._plate("plank", _rect(sx0, WALL_Y - sd, sx1, WALL_Y, 0.1), 0.0, st, PT.SNIP,
                            frame=(LYING, (0.0, 0.0, sill - fw))))
    plates.append(PT._plate("plank3", _rect(sx0, sill - fw - st, sx1, sill - fw, 0.1), WALL_Y - sd - 0.002, 0.003,
                            PT.SNIP))
    return PT.Part("window", plates, [], [], {})


def _column(seed):
    """The rusted iron I-column at the window's right edge, floor to beam (COLUMN): its front flange in `rust` flecked
    with bare `iron` and two rows of rivets, the web behind it toward the wall, a base plate and a cap."""
    x0, x1, off, top = COLUMN
    y = WALL_Y - off
    xc = 0.5 * (x0 + x1)
    rng = PT._rng(seed, "column")
    plates = [PT._plate("rust", _rect(x0, 0.0, x1, top, 0.2), y, 0.01, PT.SNIP)]
    plates += [p._replace(role="rust_dark") for p in _rust_on([(x0, 0.06, x1, top - 0.08)], rng, y - 0.0015, 16)]
    plates += [p._replace(role="iron") for p in _rust_on([(x0, 0.06, x1, top - 0.08)], rng, y - 0.0025, 4)]
    plates.append(PT._plate("iron", PT.densify(np.array([[0.0, 0.0], [off, 0.0], [off, top], [0.0, top]]), 0.2),
                            -0.004, 0.008, None, frame=(SIDE, (xc, y, 0.0))))
    for z0, z1, grow in ((0.0, 0.06, 0.045), (top - 0.09, top, 0.05)):
        plates.append(PT._plate("iron", _rect(x0 - grow, z0, x1 + grow, z1, 0.05), y - 0.012, 0.012, PT.SNIP))
    for zr in np.arange(0.22, top - 0.15, 0.3):
        for xr in (x0 + 0.018, x1 - 0.018):
            plates.append(PT._plate("iron", PT.drawn(PT.disc(xr, zr, 0.0075), (xr - 0.012, zr - 0.012),
                                                     (xr + 0.012, zr + 0.012), 0.001, 0.002), y - 0.004, 0.003, None))
    return PT.Part("column", plates, [], [], {})


def _pane():
    """The flat card behind the window's opening: one colour, an object of its own (a key burns footage into it)."""
    x0, x1, sill, head = WINDOW
    P = _rect(x0 - 0.15, sill - 0.15, x1 + 0.15, head + 0.15, 0.1)
    return PT.Part("pane", [PT._plate("glass", P, WALL_Y + WALL_T + PANE_BACK, 0.004, None)], [], [], {})


def _boards(seed, floor):
    """Boards of paper laid along Y over the floor's card, from its front edge to the wall, a seam between each two and
    staggered joints; the floor's own `floor` card shows in the seams."""
    rng = PT._rng(seed, "boards")
    x0f, x1f, y0f, _y1f = floor
    width, seam = 0.15, 0.006
    y0, y1 = y0f + 0.02, WALL_Y
    plates = []
    n = int(2 * 1.62 / width)
    for k in range(n):
        xa = -1.62 + k * width + 0.5 * seam
        xb = xa + width - seam
        lo = y0 if max(abs(xa), abs(xb)) < 1.44 else max(y0, PT.SKY_FRONT)
        joints = [lo]
        y = lo + float(rng.uniform(0.3, 1.1))
        while y < y1 - 0.25:
            joints.append(y)
            y += float(rng.uniform(0.8, 1.4))
        joints.append(y1)
        for a, b in zip(joints, joints[1:]):
            role = ("plank", "plank2", "plank3")[int(rng.integers(3))]
            P = np.array([[xa, a + 0.5 * seam], [xb, a + 0.5 * seam], [xb, b - 0.5 * seam], [xa, b - 0.5 * seam]])
            P = P + rng.uniform(-0.0015, 0.0015, P.shape)
            plates.append(PT._plate(role, PT.densify(P, 0.06), -PT.PAPER, PT.PAPER, PT.SNIP, frame=(LYING, (0, 0, 0))))
    return PT.Part("boards", plates, [], [], {})


def _beam(seed):
    """The rusty iron beam across the room overhead: its face (`rust`), its flanges (`iron`) and a row of rivets."""
    y, zc, h, fl = BEAM
    rng = PT._rng(seed, "beam")
    x = WALL_X + 0.1
    plates = [PT._plate("rust", _rect(-x, zc - 0.5 * h, x, zc + 0.5 * h, 0.2), y, 0.01, PT.SNIP_BIG)]
    for z0 in (zc - 0.5 * h - 0.004, zc + 0.5 * h - fl + 0.004):
        plates.append(PT._plate("iron", _rect(-x, z0, x, z0 + fl, 0.2), y - 0.006, 0.004, PT.SNIP))
    bars = [(-x, zc - 0.5 * h + fl, x, zc + 0.5 * h - fl)]
    plates += [p._replace(role="iron") for p in _rust_on(bars, rng, y - 0.002, 10)]
    for xr in np.arange(-x + 0.1, x, 0.16):
        for zr in (zc - 0.5 * h + 0.5 * fl, zc + 0.5 * h - 0.5 * fl):
            plates.append(PT._plate("rust", PT.drawn(PT.disc(xr, zr, 0.007), (xr - 0.01, zr - 0.01),
                                                     (xr + 0.01, zr + 0.01), 0.001, 0.002), y - 0.0105, 0.002, None))
    return PT.Part("beam", plates, [], [], {})


def _chalkboard(seed):
    """The chalkboard at frame left: its board, its frame of board paper, drawings in chalk (a cup with steam and a
    heart, a coffee bean, a sprig, a ring of dots), never a letter."""
    from . import paper_theatre_cafe as PC
    x0, x1, z0, z1, fw = BOARD
    y = WALL_Y - 0.012
    rng = PT._rng(seed, "chalkboard")
    plates = [PT._plate("board", _rect(x0 + 0.01, z0 + 0.01, x1 - 0.01, z1 - 0.01, 0.05), y, 0.006, PT.SNIP),
              PT._plate("plank3", _rect(x0, z0, x1, z1, 0.05), y - 0.008, 0.008, PT.SNIP,
                        holes=(_rect(x0 + fw, z0 + fw, x1 - fw, z1 - fw, 0.05),))]
    cx, cz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
    strips = PC._doodle(cx - 0.1, cz + 0.02, y, rng)
    face = y - 0.0005

    def chalk(pts):
        p = np.asarray(pts, float) + rng.normal(0.0, 0.0012, (len(pts), 2))
        return ("board_chalk", np.stack([p[:, 0], np.full(len(p), face), p[:, 1]], 1), (0.0, -1.0, 0.0), 0.008,
                0.0003)
    t = np.linspace(0.0, 2.0 * math.pi, 40)
    bx, bz = cx + 0.17, cz + 0.16                        # a coffee bean, its crease
    strips.append(chalk(np.stack([bx + 0.045 * np.cos(t), bz + 0.03 * np.sin(t)], 1)))
    s = np.linspace(-1.0, 1.0, 16)
    strips.append(chalk(np.stack([bx + 0.04 * s, bz + 0.008 * np.sin(math.pi * s)], 1)))
    sx, sz = cx + 0.17, cz - 0.16                        # a sprig: a stem and four leaves
    s = np.linspace(0.0, 1.0, 14)
    strips.append(chalk(np.stack([sx - 0.02 + 0.04 * s, sz - 0.08 + 0.17 * s], 1)))
    for k, side in enumerate((-1.0, 1.0, -1.0, 1.0)):
        u = 0.25 + 0.2 * k
        px, pz = sx - 0.02 + 0.04 * u, sz - 0.08 + 0.17 * u
        a = np.linspace(0.0, math.pi, 10)
        leaf = np.stack([px + side * (0.05 * np.sin(a) ** 0.6 * (1 - np.cos(a)) * 0.6), pz + 0.03 * (1 - np.cos(a))], 1)
        strips.append(chalk(leaf))
    for k in range(18):                                  # a ring of dots round the board's edge
        a = 2.0 * math.pi * k / 18
        px, pz = cx + 0.25 * math.cos(a) * (x1 - x0) / 0.62, cz + 0.33 * math.sin(a) * (z1 - z0) / 0.72
        strips.append(chalk(np.array([[px - 0.004, pz], [px + 0.004, pz]])))
    return PT.Part("chalkboard", plates, [], [((x0 + x1) / 2, z1 + 0.1, y - 0.012, WALL_Y + WALL_T)],
                   {"strips": strips})


def _shelf(seed):
    """The shelf over the chalkboard: a board on two iron brackets, cups on it."""
    from . import paper_theatre_cafe as PC
    x0, x1, zs, depth = SHELF
    y = WALL_Y
    plates = [PT._plate("plank", _rect(x0, y - depth, x1, y, 0.1), 0.0, 0.016, PT.SNIP, frame=(LYING, (0.0, 0.0, zs))),
              PT._plate("plank3", _rect(x0, zs - 0.016, x1, zs, 0.1), y - depth - 0.002, 0.003, PT.SNIP)]
    for xb in (x0 + 0.07, x1 - 0.07):
        tri = PT.ccw(PT.densify(np.array([[-0.11, zs - 0.016], [0.0, zs - 0.016], [0.0, zs - 0.14],
                                          [-0.012, zs - 0.14], [-0.098, zs - 0.028]]), 0.01))
        plates.append(PT._plate("iron", tri, -0.004, 0.008, None, frame=(SIDE, (xb, y, 0.0))))
    rng = PT._rng(seed, "shelf cups")
    x = x0 + 0.06
    k = 0
    while x < x1 - 0.06:
        w, h = float(rng.uniform(0.055, 0.075)), float(rng.uniform(0.06, 0.09))
        P, handle = PC.mug_drawing(w, h, saucer=False)
        role = ("cup", "cup2", "cup3")[k % 3]
        yc = y - 0.06 - 0.004 * (k % 2)
        plates.append(PT._plate(role, handle + (x + 0.5 * w, zs), yc + 0.0015, PT.PAPER * 0.6, PT.SNIP_FINE))
        plates.append(PT._plate(role, P + (x + 0.5 * w, zs), yc, PT.PAPER * 0.6, PT.SNIP_FINE))
        x += w + float(rng.uniform(0.035, 0.06)) + 0.03
        k += 1
    return PT.Part("shelf", plates, [], [], {})


def _flecked(path, r, rng, sides=6):
    """A rod of rusted iron along `path`: runs of `rust` and flecks of bare `iron` (a closed tube each)."""
    P = np.asarray(path, float)
    roles = rng.choice(np.array(["rust", "rust_dark", "iron"]), size=len(P) - 1, p=(0.62, 0.3, 0.08))
    out, i = [], 0
    while i < len(P) - 1:
        j = i + 1
        while j < len(P) - 1 and roles[j] == roles[i]:
            j += 1
        out.append(S.tube(P[i:j + 1], r, sides=sides, mat=PT.MATS.index(str(roles[i]))))
        i = j
    return out


def _legs(R0, R1, z1, angles, rng, r=0.009):
    """Rusted iron legs from under a round top (radius R0, height z1) splaying to R1 on the floor, and a foot ring
    joining them low down: shell Meshes."""
    out = []
    s = np.linspace(0.0, 1.0, 13)[:, None]
    for a in angles:
        c, sn = math.cos(a), math.sin(a)
        out += _flecked(np.array([R0 * c, R0 * sn, z1]) + s * np.array([(R1 - R0) * c, (R1 - R0) * sn, -z1]), r, rng)
    zf = 0.12                                            # the foot ring, through the legs where they are this high
    Rf = R1 + (R0 - R1) * zf / z1
    t = np.linspace(0.0, 2.0 * math.pi, 49)
    out += _flecked(np.stack([Rf * np.cos(t), Rf * np.sin(t), np.full(49, zf)], 1), 0.006, rng)
    return out


def _round_table(name, x, y, z, radius, rng, cup=True, legs=(TABLE_LEGS[0], TABLE_LEGS[1])):
    """A little round table: its top of wood paper (a disc of card with a board-coloured edge, a band of darker wood
    round it, a few lines of grain) on three iron legs that splay out, a ring of iron under the top; on an audience's
    table a paper cup, on hers (`cup` false) the ring a cup has left on its half toward the lens instead."""
    from . import paper_theatre_cafe as PC
    a = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    top = PT._plate("plank2", np.stack([radius * np.cos(a), radius * np.sin(a)], 1), 0.0, TABLE[2], PT.SNIP,
                    frame=(LYING, (0.0, 0.0, z)), edge="plank3")
    angles = [math.radians(d) for d in ((30.0, 150.0, 270.0) if cup else (60.0, 120.0, 270.0))]   # hers: two
#                                                         at the back wide of her knees, one in front
    R0, R1 = (legs[0] * radius / TABLE[1], legs[1] * radius / TABLE[1])
    meshes = _legs(R0, R1, z - TABLE[2], angles, rng)
    ring = np.stack([0.72 * R0 * np.cos(a), 0.72 * R0 * np.sin(a), np.full(96, z - TABLE[2] - 0.12)], 1)
    meshes += _flecked(np.vstack([ring, ring[:1]]), 0.006, rng)
    tubes = []
    up = (0.0, 0.0, 1.0)
    t = np.linspace(0.0, 2.0 * math.pi, 160)
    band = radius - 0.016                                # the band of darker wood round the top's edge
    strips = [("plank3", np.stack([band * np.cos(t), band * np.sin(t), np.full(160, z)], 1), up, 0.012, 0.0004)]
    for k in range(7):                                   # grain across the top: long waves, a knot on one
        v = -0.8 * radius + k * 1.6 * radius / 6.0 + float(rng.uniform(-0.012, 0.012))
        half = math.sqrt(max(band ** 2 - v ** 2, 0.0)) - 0.03
        if half < 0.04:
            continue
        u = np.linspace(-half, half, 60)
        w = v + 0.006 * np.sin(u / radius * float(rng.uniform(4.0, 7.0)) + float(rng.uniform(0.0, 6.3)))
        strips.append(("plank3", np.stack([u, w, np.full(60, z)], 1), up, 0.0028, 0.0004))
    kx, ky = 0.35 * radius, -0.05 * radius
    strips.append(("plank3", np.stack([kx + 0.03 * np.cos(t), ky + 0.011 * np.sin(t), np.full(160, z)], 1), up, 0.0028,
                   0.0004))
    plates = [top]
    if cup:
        w, h = float(rng.uniform(0.06, 0.075)), float(rng.uniform(0.06, 0.08))
        P, handle = PC.mug_drawing(w, h, saucer=True)
        dx = float(rng.uniform(-0.06, 0.06))
        plates.append(PT._plate("cup", handle + (dx, z + 0.002), -0.05 + 0.0015, PT.PAPER * 0.6, PT.SNIP_FINE))
        plates.append(PT._plate("cup", P + (dx, z + 0.002), -0.05, PT.PAPER * 0.6, PT.SNIP_FINE))
    else:                                                # a cup's ring: not quite closed, heavier on one side
        s = np.linspace(0.3, 2.0 * math.pi - 0.2, 120)
        cx, cy = 0.42 * radius, -0.55 * radius
        r = 0.036 + 0.0015 * np.sin(3.0 * s)
        strips.append(("stain", np.stack([cx + r * np.cos(s), cy + r * np.sin(s), np.full(120, z)], 1), up, 0.0045,
                       0.0006))
    return PT.Part(name, plates, tubes, [], {"meshes": meshes, "strips": strips}, (float(x), float(y), 0.0))


# --- the audience
HAIRS = ("bob", "long", "bun", "beret")


def _mirror(f, sign):
    """The field f, mirrored left to right when sign < 0."""
    return f if sign > 0 else (lambda X, Z: f(-X, Z))


def profile_head(kind, c, r):
    """A doll's head in profile facing +x about its middle (0, c), radius r: (head field: the skull, a nose and a
    chin; hair field over its back and top in style `kind`; the eye's middle)."""
    head = PT.union(PT.disc(0.0, c, r), PT.oval(0.92 * r, c - 0.14 * r, 0.22 * r, 0.16 * r, -20.0),
                    PT.oval(0.5 * r, c - 0.7 * r, 0.34 * r, 0.27 * r))
    skull = PT.disc(-0.08 * r, c + 0.07 * r, 1.12 * r)
    cap = PT.inter(skull, PT.union(PT.above(c + 0.3 * r), PT.box(-3.0 * r, c - 0.8 * r, 0.12 * r, c + 3.0 * r)))
    if kind == "long":
        hair = PT.union(cap, PT.box(-1.06 * r, c - 2.3 * r, -0.08 * r, c),
                        PT.oval(-0.57 * r, c - 2.3 * r, 0.49 * r, 0.22 * r))
    elif kind == "bun":
        hair = PT.union(PT.inter(skull, PT.union(PT.above(c + 0.3 * r),
                                                 PT.box(-3.0 * r, c - 0.35 * r, 0.12 * r, c + 3.0 * r))),
                        PT.disc(-0.82 * r, c + 0.62 * r, 0.42 * r))
    elif kind == "beret":
        hair = PT.union(cap, PT.oval(0.08 * r, c + 0.86 * r, 1.12 * r, 0.36 * r, -12.0))
    else:                                                # a bob: to the jaw at the back
        hair = cap
    return head, hair, (0.42 * r, c + 0.1 * r)


def doll_parts(name, kind, scale, swap, inward, roles):
    """A flat paper doll, seated, facing -y in its own frame (its seat line's middle at the origin), its head in
    profile turned to `inward` (+1: toward +x): (body Part: a flat chair of board paper behind it, its legs, a sweater
    with its neck, the head (plain paper, one dot of an eye) and its hair; {side: arm Part}, {side: light Part},
    {side: shoulder}, the fist's place in its arm's frame). An arm hangs from its shoulder in its own frame (the
    shoulder at the origin, hanging down -z): a sleeve and a fist; its light (the penlight in that fist, along the arm
    past it) in a frame of its own at the fist: a handle, the thin tube in `roles[side]`, a rim of glow round it in
    the tube's `halo` paper and a softer one in `haze`."""
    s = float(scale)
    body_role = "doll2" if swap else "doll"
    sc = lambda P: P * s       # noqa: E731
    seat = CF.SEAT_Z + 0.004
    chair = PT.union(PT.box(-0.13, -0.035, 0.13, 0.0), PT.box(-0.125, -seat, -0.1, -0.02),
                     PT.box(0.1, -seat, 0.125, -0.02), PT.box(-0.125, 0.0, -0.1, 0.3), PT.box(0.1, 0.0, 0.125, 0.3),
                     PT.box(-0.125, 0.27, 0.125, 0.31))
    legs = PT.union(PT.box(-0.07, -0.38, -0.02, 0.0), PT.box(0.02, -0.38, 0.07, 0.0),
                    PT.oval(-0.045 + 0.02 * inward, -0.39, 0.045, 0.018),
                    PT.oval(0.045 + 0.02 * inward, -0.39, 0.045, 0.018))
    body = PT.union(PT.shape(np.array([[-0.13, -0.03], [0.13, -0.03], [0.15, 0.36], [-0.15, 0.36]])),
                    PT.oval(0.0, 0.36, 0.15, 0.05), PT.box(-0.03, 0.34, 0.03, NECK + 0.04))
    plates = [PT._plate("plank3", PT.drawn(chair, (-0.16, -seat - 0.02), (0.16, 0.34), 0.003, 0.006), 0.008, 0.004,
                        PT.SNIP),
              PT._plate("doll_ink", sc(PT.drawn(legs, (-0.12, -0.43), (0.12, 0.02), 0.003, 0.005)), 0.004, 0.003,
                        PT.SNIP),
              PT._plate(body_role, sc(PT.drawn(body, (-0.2, -0.05), (0.2, NECK + 0.07), 0.004, 0.006)), 0.0, 0.003,
                        PT.SNIP)]
    r, c = 0.1, NECK + 0.12
    head, hair, eye = profile_head(kind, c, r)
    lo, hi = (-0.25, c - 0.35), (0.25, c + 0.25)
    plates += [PT._plate("doll_face", sc(PT.drawn(_mirror(head, inward), lo, hi, 0.002, 0.004)), -0.008,
                         PT.PAPER * 0.6, PT.SNIP_FINE),
               PT._plate("doll_hair", sc(PT.drawn(_mirror(hair, inward), lo, hi, 0.002, 0.004)), -0.011,
                         PT.PAPER * 0.6, PT.SNIP_FINE)]
    ex, ez = inward * eye[0], eye[1]
    plates.append(PT._plate("doll_ink", sc(PT.drawn(PT.disc(ex, ez, 0.011), (ex - 0.02, ez - 0.02),
                                                    (ex + 0.02, ez + 0.02), 0.0008, 0.0015)), -0.0135, 0.0016, None))
    L, hw, fr = ARM
    sleeve = PT.union(PT.box(-hw, -L, hw, 0.0), PT.disc(0.0, 0.0, hw))
    zf = -L - 0.6 * fr                                   # the fist's middle in the arm's frame
    fist = PT.disc(0.0, zf, fr)
    hl, tl, tw, hdw, (rim1, rim2) = PEN
    handle = PT.box(-hdw, -hl, hdw, 0.5 * fr)
    tube = PT.union(PT.box(-tw, -hl - tl, tw, -hl), PT.disc(0.0, -hl - tl, tw))
    alo, ahi = (-0.06, zf - 0.04), (0.06, 0.04)
    llo, lhi = (-0.05, -hl - tl - 0.05), (0.05, fr + 0.02)
    arms, lights, shoulders = {}, {}, {}
    sx, sz = SHOULDER
    for side in ("L", "R"):
        sg = 1.0 if side == "L" else -1.0               # +X is the doll's left
        k = roles[side][len("light"):] if side in roles else None
        arms[side] = PT.Part(f"{name}_arm_{side}", [
            PT._plate(body_role, sc(PT.drawn(sleeve, alo, ahi, 0.002, 0.004)), -0.0015, 0.0025, PT.SNIP),
            PT._plate("doll_face", sc(PT.drawn(fist, alo, ahi, 0.0015, 0.003)), -0.0025, PT.PAPER * 0.5,
                      PT.SNIP_FINE)], [], [], {})
        if k is not None:                                # the light is held in one hand only
            lights[side] = PT.Part(f"{name}_light_{side}", [
            PT._plate("haze", sc(PT.drawn(PT.grow(tube, rim1 + rim2), llo, lhi, 0.0012, 0.0025)), -0.002,
                      PT.PAPER * 0.25, PT.SNIP_FINE),
            PT._plate(f"halo{k}", sc(PT.drawn(PT.grow(tube, rim1), llo, lhi, 0.0012, 0.0025)), -0.0032,
                      PT.PAPER * 0.25, PT.SNIP_FINE),
            PT._plate("iron", sc(PT.drawn(handle, llo, lhi, 0.0008, 0.0015)), -0.0047, 0.0015, None),
            PT._plate(roles[side], sc(PT.drawn(tube, llo, lhi, 0.0008, 0.0015)), -0.0047, 0.0015, None)], [], [], {})
        shoulders[side] = (sg * sx * s, -0.002, sz * s)
    return PT.Part(name, plates, [], [], {}), arms, lights, shoulders, (0.0, 0.0, zf * s)


def dolls(seed, tables):
    """The audience: two dolls at each of `tables` (DOLL_AT: one at its side toward the room's middle, one behind it),
    their heads turned to the middle, each holding one light in its inner hand: foam, gold, gold, iris (LIGHTS)."""
    out = []
    rng = PT._rng(seed, "dolls")
    hairs = [HAIRS[i] for i in rng.permutation(len(HAIRS))]
    k = 0
    for tx, ty in tables:
        inward = 1.0 if tx < 0.0 else -1.0
        for dx, dy in DOLL_AT:
            name = f"doll{k + 1}"
            r = PT._rng(seed, "doll", k)
            roles = {"L" if inward > 0 else "R": LIGHTS[k % len(LIGHTS)]}
            body, arms, lights, sh, fist = doll_parts(name, hairs[k % len(hairs)],
                                                      DOLL_SCALE * float(r.uniform(0.97, 1.03)), k % 2 == 1, inward,
                                                      roles)
            at = (float(tx + inward * dx), float(ty + dy), CF.SEAT_Z + 0.004)
            out.append(Doll(name, at, body, arms, lights, sh, fist, inward, roles))
            k += 1
    return out


# --- the bulbs and the plant
def bulb_meshes():
    """A bare bulb in its piece's frame (the cord's end at the origin, hanging down -z): an iron socket over a paper
    bulb (lathed)."""
    rs, hs, rb, hb = BULB
    sock = [(0.0, 0.0), (0.6 * rs, 0.0), (rs, -0.008), (rs, -hs), (0.0, -hs)]
    q = np.linspace(0.0, math.pi, 16)
    prof = [(0.0, -hs + 0.002)]
    for u in q[1:-1]:                                    # a pear: narrow at the socket, round below
        z = -hs - 0.5 * hb * (1.0 - math.cos(u))
        r = rb * math.sin(u) ** 0.8 * (0.62 + 0.38 * (1.0 - math.cos(u)) / 2.0)
        prof.append((max(r, 0.004), z))
    prof.append((0.0, -hs - hb))
    out = []
    for P, role in ((sock, "iron"), (prof, "bulb")):
        m = S.lathe(np.array(P, float), seg=24, mat=PT.MATS.index(role))
        out.append(m if m.volume() > 0 else m.flip())
    return out


def _glow_plates():
    """The paper light behind a bulb, in the bulb's piece frame: two discs of pale paper, the smaller one warmer."""
    R0, R1 = GLOW
    zc = -BULB[1] - 0.55 * BULB[3]
    out = []
    for k, (role, R) in enumerate((("glow", R0), ("glow2", R1))):
        P = PT.drawn(PT.disc(0.0, zc, R), (-R - 0.01, zc - R - 0.01), (R + 0.01, zc + R + 0.01), 0.002, 0.004)
        out.append(PT._plate(role, P, 0.05 - 0.004 * k, PT.PAPER * 0.6, PT.SNIP_FINE))
    return out


def hangs(seed, bulbs):
    """The bulbs on their cords and the hanging plant, hung from the beam's underside: Hangs."""
    y, zc, h, _fl = BEAM
    out = []
    anchor_z = zc - 0.5 * h - 0.002
    for k, (x, length) in enumerate(bulbs):
        r = PT._rng(seed, "bulb", k)
        part = PT.Part(f"bulb{k + 1}", _glow_plates(), [], [], {"meshes": bulb_meshes()})
        size = (2 * GLOW[0], BULB[1] + BULB[3])
        period = 2.0 * math.pi * math.sqrt((length + 0.5 * size[1]) / PT.G)
        out.append(PT.Hang(f"bulb{k + 1}", "bulb", -1, (float(x), float(y + 0.1), anchor_z), float(length), size, part,
                           float(period), float(r.uniform(0, 2 * math.pi)), float(r.uniform(*PT.TWIST_PERIOD)),
                           float(r.uniform(0, 2 * math.pi)), BULB_SWING, k))
    x, py, length = PLANT
    r = PT._rng(seed, "plant")
    period = 2.0 * math.pi * math.sqrt((length + 0.2) / PT.G)
    out.append(PT.Hang("plant", "plant", -1, (float(x), float(py), anchor_z), float(length), (0.4, 0.5),
                       plant_part(seed), float(period), float(r.uniform(0, 2 * math.pi)),
                       float(r.uniform(*PT.TWIST_PERIOD)), float(r.uniform(0, 2 * math.pi)), 0.4, len(bulbs)))
    return out


def plant_part(seed):
    """The hanging plant in its piece's frame (the cord's end at the origin): three cords of a sling down to a pot,
    leaves standing out of it and strands of leaves trailing down over its sides."""
    from . import paper_theatre_cafe as PC
    rng = PT._rng(seed, "plant leaves")
    zt = -0.18                                           # the pot's rim
    pot = PT.ccw(np.array([[-0.085, zt - 0.14], [0.085, zt - 0.14], [0.11, zt], [-0.11, zt]]))
    rim = PT.ccw(np.array([[-0.12, zt - 0.03], [0.12, zt - 0.03], [0.12, zt + 0.012], [-0.12, zt + 0.012]]))
    plates = [PT._plate("pot", PT.densify(pot, 0.03), 0.0, PT.PAPER, PT.SNIP),
              PT._plate("pot", PT.densify(rim, 0.03), -0.001 - PT.PAPER, PT.PAPER, PT.SNIP)]
    strips = []
    for k in range(7):                                   # leaves standing out of the pot
        turn = -70.0 + 140.0 * k / 6.0 + float(rng.uniform(-8.0, 8.0))
        b = math.radians(turn)
        L = float(rng.uniform(0.11, 0.16))
        at = np.array([0.0, zt]) + float(rng.uniform(0.04, 0.1)) * np.array([math.sin(b), math.cos(b)])
        plates.append(PT._plate("leaf" if k % 2 else "leaf2", PC.leaf_outline(L, 0.45 * L, turn, at),
                                0.004 + 0.0012 * (k % 3), PT.PAPER * 0.6, PT.SNIP_FINE))
    for k, (x0, drop) in enumerate(((-0.1, 0.42), (0.1, 0.32), (-0.04, 0.24), (0.06, 0.46))):   # trailing strands
        n = int(drop / 0.07)
        for j in range(n):
            z = zt - 0.02 - j * 0.07
            x = x0 * (1.0 + 0.4 * j / n) + 0.012 * math.sin(2.1 * j + k)
            turn = 180.0 + (35.0 if j % 2 else -35.0) + float(rng.uniform(-10.0, 10.0))
            L = 0.075 * (1.0 - 0.35 * j / n)
            plates.append(PT._plate("leaf" if (j + k) % 2 else "leaf2", PC.leaf_outline(L, 0.5 * L, turn, (x, z)),
                                    -0.004 - 0.001 * (j % 3), PT.PAPER * 0.6, PT.SNIP_FINE))
        p = np.array([[x0 * (1.0 + 0.4 * j / n) + 0.012 * math.sin(2.1 * j + k), 0.0, zt - 0.02 - j * 0.07]
                      for j in range(n)])
        if len(p) > 1:
            strips.append(("leaf", p, (0.0, -1.0, 0.0), 0.004, 0.0))
    tubes = [((0.0, 0.0, 0.0), (sx * 0.1, 0.0, zt + 0.012), PT.THREAD_R, "thread") for sx in (-1.0, 1.0)]
    tubes.append(((0.0, 0.0, 0.0), (0.0, 0.03, zt + 0.012), PT.THREAD_R, "thread"))
    return PT.Part("plant", plates, tubes, [], {"strips": strips})


def scene_of(base, seed, key):
    """(statics, hangs, Coffee) of a café with `coffee` (`key`: layout_key's): the theatre's floor and base, the boards,
    the brick wall, the window, its pane, the beam, the chalkboard, the shelf, her table and the audience's tables; the
    bulbs and the plant; the dolls."""
    table, tables, bulbs = key
    statics = [p for p in base.statics if p.name in ("floor", "base")]
    statics += [_boards(seed, base.floor), _wall(seed), _window(seed), _pane(), _column(seed), _beam(seed),
                _chalkboard(seed), _shelf(seed)]
    if table is not None:
        statics.append(_round_table("table", table[0], table[1], TABLE[0], TABLE[1], PT._rng(seed, "table"),
                                    cup=False))
    for k, (x, y) in enumerate(tables):
        statics.append(_round_table(f"table{k + 1}", x, y, AUD_TABLE[0], AUD_TABLE[1], PT._rng(seed, "aud table", k)))
    return statics, hangs(seed, bulbs), Coffee(dolls(seed, tables), len(tables))


# ===================================================================================================================
# motion (clip seconds t, arrays)
# ===================================================================================================================
Move = namedtuple("Move", "t0 t1 a b flip bounce")   # from pose a (set off at t0) to pose b (there ON t1); flip: past
#                                                      the lens; bounce: a "down"'s landing


def pose(name, amount=1.0):
    """A pose of a light: (raised, its lean to frame right of its middle (degrees), how far its middle leans inward
    (degrees), the hop in the chair (m)); `amount` of a move's lean and hop."""
    if name == "rest":
        return (False, 0.0, 0.0, 0.0)
    if name == "up":
        return (True, 0.0, CENTRE + amount * (UP[0] - CENTRE), amount * UP[1])
    return (True, amount * LEAN[name], CENTRE, 0.0)


def moves(opts):
    """[Move]: the rise (from the step held on `raise`'s on, up ON its up), each move of `sway` (setting off up to TRAVEL
    before its time, never before the step the last one landed on has been shown), the sink (up to SINK before
    `lower`); every landing ON its time, on the step held on its frame."""
    c = opts["cafe"]["coffee"]
    if c["raise"] is None:
        return []
    on, up = (PP.land(opts, t) for t in c["raise"])
    out = [Move(on, up, pose("rest"), pose("raised"), True, False)]
    prev, cur = up, pose("raised")
    for t, name, amount in c["sway"]:
        t1 = PP.land(opts, t)
        nxt = pose(name, amount)
        out.append(Move(max(t1 - TRAVEL, prev + PP.EARLY), t1, cur, nxt, False, name == "down"))
        prev, cur = t1, nxt
    if c["lower"] is not None:
        t1 = PP.land(opts, c["lower"])
        out.append(Move(max(t1 - SINK, prev + PP.EARLY), t1, cur, pose("rest"), True, False))
    return out


def hand(inward):
    """The side of a doll's arm that holds its light: the inner one (its left, +x, for a doll leaning toward +x)."""
    return "L" if inward > 0 else "R"


def arm_angles(opts, inward, t):
    """At the clip seconds t, for the light-holding arm of a doll leaning `inward` (+1 toward +x): (its direction,
    degrees from straight up toward +x; its length seen from the front, 0 .. 1; the hop in the chair; whether it is up
    (False while it hangs)). An arc between two raised poses turns the arm on the shoulder; the rise and the sink
    swing it past the lens (TURN of the move hanging and shortening to FLAT, the rest up and long again, or the other way
    round); a "down" lands with a dip and the light's wobble."""
    t = np.asarray(t, float)
    rest = REST if inward > 0 else -REST

    def angle(p):
        raised, lean, centre, _hop = p
        return inward * centre + lean if raised else rest
    ang = np.full(t.shape, rest)
    length = np.ones(t.shape)
    hop = np.zeros(t.shape)
    up = np.zeros(t.shape, bool)
    for mv in moves(opts):
        a, b = angle(mv.a), angle(mv.b)
        u = PT.smoothstep((t - mv.t0) / max(mv.t1 - mv.t0, 1e-6))
        on = t >= mv.t0
        if mv.flip:
            sa = TURN if not mv.a[0] else 1.0 - TURN   # the share of the move on its first side of the lens
            first = u < sa
            ang = np.where(on, np.where(first, a, b), ang)
            seen = np.where(first, np.cos(0.5 * math.pi * u / sa), np.sin(0.5 * math.pi * (u - sa) / (1.0 - sa)))
            length = np.where(on, np.maximum(seen, FLAT), length)
            up = np.where(on, np.where(first, mv.a[0], mv.b[0]), up)
        else:
            ang = np.where(on, a + u * (b - a), ang)
            up = np.where(on, True, up)
        hop = np.where(on, mv.a[3] + u * (mv.b[3] - mv.a[3]), hop)
        if mv.bounce:
            dip, wobble, hz, secs = BOUNCE
            hop = hop + PT.settle(t, mv.t1, -dip, hz, secs)
            ang = ang - inward * PT.settle(t, mv.t1, wobble, hz, secs)
    return ang, length, hop, up.astype(bool)


def lit(opts, t):
    """Whether the lights are on: from the step held on `raise`'s on to the one held on `lower`."""
    t = np.asarray(t, float)
    c = opts["cafe"]["coffee"]
    if c["raise"] is None:
        return np.zeros(t.shape, bool)
    on = t >= PP.land(opts, c["raise"][0])
    if c["lower"] is not None:
        on &= t < PP.land(opts, c["lower"])
    return on


def motion(opts, lay, coffee, t, ch, hidden):
    """The coffee house's keys added to the café's (paper_theatre.Channel, the set's steps): each doll's hop on its
    seat, its light-holding arm's turn on its shoulder and its length seen from the front (scale z), the other arm
    hanging; its light shown while it is on, up (never while the arm hangs: never under the table's edge) and seen
    longer than SHORT."""
    t = np.asarray(t, float)
    on = lit(opts, t)
    for d in coffee.dolls:
        ang, length, hop, up = arm_angles(opts, d.inward, t)
        ch.append(PT.Channel(d.name, "location", 2, d.at[2] + hop))
        h = hand(d.inward)
        for side in ("L", "R"):
            a = ang if side == h else np.full(t.shape, REST if side == "L" else -REST)
            ch.append(PT.Channel(f"{d.name}_arm_{side}", "rotation_euler", 1, np.radians(a) + math.pi))
            ch.append(PT.Channel(f"{d.name}_arm_{side}", "scale", 2, length if side == h else np.ones(t.shape)))
        hidden[f"{d.name}_light_{h}"] = ~(on & up & (length >= SHORT))
    return ch, hidden


def tips(opts, d, t):
    """(n, 3): where the tip of a doll's light is at the clip seconds t, in the set's frame."""
    ang, length, hop, _up = arm_angles(opts, d.inward, t)
    L, _hw, fr = ARM
    s = -d.fist[2] / (L + 0.6 * fr)
    reach = (-d.fist[2] + (PEN[0] + PEN[1] + PEN[2]) * s) * length
    sx, sy, sz = d.shoulders[hand(d.inward)]
    a = np.radians(ang)
    return np.stack([d.at[0] + sx + reach * np.sin(a), np.full(a.shape, d.at[1] + sy),
                     d.at[2] + hop + sz + reach * np.cos(a)], 1)


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, coffee):
    out = []
    for d in coffee.dolls:
        out += [f"{name}_{d.name}", f"{name}_{d.name}_arm_L", f"{name}_{d.name}_arm_R"]
        out += [f"{name}_{d.name}_light_{side}" for side in d.lights]
    return out


def card_extra(name, opts, coffee):
    """use.look `window` (the window's middle), `table` (her table's top), `audience1` .. (each audience table's top)
    and the `cafe.coffee` entry: the wall, the window and its pane's object, the beam, the bulbs, her table, the
    audience's tables, the dolls (each one's seat line, which way it looks, its lights' roles, where its silhouette
    begins toward the middle) and the times."""
    c = opts["cafe"]["coffee"]
    x0, x1, sill, head = WINDOW
    look = [{"name": "window", "point": [round(0.5 * (x0 + x1), 4), WALL_Y, round(0.5 * (sill + head), 4)]}]
    if c["table"] is not None:
        look.append({"name": "table", "point": [c["table"][0], c["table"][1], TABLE[0]]})
    for k, (x, y) in enumerate(c["tables"]):
        look.append({"name": f"audience{k + 1}", "point": [x, y, AUD_TABLE[0]]})
    info = {"wall": WALL_Y, "window": {"x": [x0, x1], "sill": sill, "head": head, "pane": f"{name}_pane"},
            "beam": {"y": BEAM[0], "z": BEAM[1]}, "bulbs": [list(b) for b in c["bulbs"]],
            "table": None if c["table"] is None else {"at": list(c["table"]), "top": TABLE[0], "across": 2 * TABLE[1]},
            "tables": [list(t) for t in c["tables"]],
            "dolls": [{"name": d.name, "seat": [round(v, 4) for v in d.at], "looks": "+x" if d.inward > 0 else "-x",
                       "lights": dict(d.roles), "inner_edge": round(inner_edge(d), 4)} for d in coffee.dolls],
            "raise": c["raise"], "sway": [list(s) for s in c["sway"]], "lower": c["lower"]}
    return look, info


def inner_edge(d):
    """|x| where a doll's silhouette at rest (its body, chair, legs, head and arms hanging) begins toward the room's
    middle."""
    xs = []
    for p in d.body.plates:
        xs.append(d.at[0] + p.outline[:, 0])
    for side in ("L", "R"):
        sx = d.shoulders[side][0]
        for p in d.arms[side].plates:              # hanging: the outline as drawn, turned REST from straight down
            a = math.radians(180.0 - REST) * (1.0 if side == "L" else -1.0)
            x, z = p.outline[:, 0], p.outline[:, 1]
            xs.append(d.at[0] + sx + x * math.cos(a) - z * math.sin(a))
    return float(np.abs(np.concatenate(xs)).min())
