"""The paper theatre's farm (`[[set]] kind = "paper_theatre"` key `farm`; docs/design.md: Sets), numpy only: the option,
the drawing of every piece, where everything stands, how what moves moves, and what it adds to the card.
mkmmd/core/paper_theatre.py hands a theatre with `farm` over to `scene` and `motion` here; a theatre without it never
comes here and is built as it always was.

The theatre dressed as a little farm at night, construction paper and card at the scale of a figure 1.5 m tall (frame
as in paper_theatre: she stands at the origin facing -Y, or lies on her back along X; the floor's top is z = 0). The
grass, the hills, the clouds and the sun of the plain theatre are gone:

  * the lawn: the floor's paper (`lawn`), plain from straight above but for a few daisies and tufts of blades lying flat
    on it (LAWN_BITS, off where she stands and lies), so a colour key can turn the sheet into real grass; rows of cut
    paper grass stand across the stage on flaps folded back along the floor, two low ones in front of where she lies
    (FRONT_ROWS: from a camera low in front her profile reads over them) and two taller ones behind (BACK_ROWS), each
    rocking on its own period (a shape key `flex`: the tips lean, the foot stays);
  * three flats of rolling hills behind her (HILLS), each its own paper, with fields glued on in a patchwork of strips
    (`field`) along their slopes; the back flat rises high at the left, where the sun hides;
  * the farm on the hills (each piece a flat on a folded stand, its foot behind the flat in front of it): a gambrel barn
    (`barn`, its roof `roof`, white trims and braced doors `barn_trim`) with one hayloft window cut out of it, behind
    which a slip of dark and gold paper (`window`, `window_lit`) slides across as the window lights (`window`, a keyed
    number 0 .. 1); a silo with a dome and hoops; a wind pump on a lattice tower (`pump`) whose wheel (`wheel`) turns;
    a lone tree (`canopy`, `trunk`); a white rail fence (`fence`) along the front hill;
  * the backdrop is plain plum night paper (`night`, no pinholes, no pencil: one colour for a key), standing
    paper_theatre_pond.SKY_TOP over the opening so a low camera under the valance sees night, never over it; the stars
    and the crescent moon with its rabbit (FARM_HANGS) hang on threads from two battens FLY_UP over the opening
    (out of sight from a low camera), still at rest; `fly` winds them up out of the picture and drops them back in,
    settled and still again FLY_SETTLE s after their threads catch;
  * the sun on a card stick behind the back hill at the left (SUN), with a tab of card on its stick for a hand
    (`<name>_tab`, its origin the pinch); down behind the hill until it pops up over it ON `sun.pops`, its rays
    spinning and settling into `sun_rpm`; from `sun.sets` it sinks back over SUN_SET s;
  * `slider`: a slot on a card bracket that overhangs the opening's left edge in front of the curtain, pinned to the left
    pillar with brass split pins (the pillar's paper), plain ticks beside the slot, and a paper knob riding in it: a
    keyed number 0 (top) .. 1 (bottom), keyed on every frame (a hand drags it), `obj('<name>_slider_knob').loc` its
    middle. Its x and z span are settable: they go by the tightest camera that must show it whole.

Everything else is held on the set's `step` grid; what lands on a moment is there on the step held on its frame
(paper_theatre_pond.land), what travels sets off early."""
import functools
import math
from collections import namedtuple

import numpy as np

from . import paper_theatre as PT
from . import paper_theatre_pond as PP

# --- where everything stands (the set's frame, metres)
FRONT_ROWS = ((-0.745, 0.014, (0.028, 0.058)), (-0.67, 0.018, (0.032, 0.064)))   # y, the band, the blades' heights:
#                                     in front of where she lies (her body |y + 0.35| < 0.2), low: a camera 0.55 m up
#                                     and 4.2 m out sees her profile over them
BACK_ROWS = ((0.2, 0.024, (0.055, 0.11)), (0.32, 0.03, (0.07, 0.135)))   # behind her (and behind her feet at the mic)
ROW_X = 1.28                    # the rows' half length: under the pillars seen from in front
SWAY = (0.010, 0.016)           # how far a front row's and a back row's blade tips lean either way (m)
SWAY_PERIOD = (2.1, 3.3)        # s, each row its own
HILLS = (("hills1", "hill1", 0.62, 0.19, ((-0.98, 0.12, 0.62), (0.15, 0.07, 0.7), (1.12, 0.13, 0.6)), (0.35, 0.35)),
         ("hills2", "hill2", 1.16, 0.44, ((-0.62, 0.18, 0.75), (0.48, 0.22, 0.8), (1.5, 0.12, 0.5)), (0.35, 0.35)),
         ("hills3", "hill3", 1.72, 0.74, ((-1.62, 1.1, 1.0), (0.15, 0.2, 0.9), (1.32, 0.26, 0.7)), (0.0, 0.35)))
#                                     name, role, y of its face, base height, humps (centre, height, half width), the
#                                     run (m) over which each end slopes down to the floor (the back flat's left end
#                                     stands high against the backdrop's side: the sun hides behind it)
FIELD_BANDS = ((0.025, 0.1), (0.15, 0.24), (0.29, 0.4))   # the patchwork's strips: their top and bottom under the ridge
FIELD_SEAM = 0.007              # the hill's paper shows this much round each field
BARN = {"x": -0.44, "y": 0.86, "width": 0.52, "eave": 0.4, "knee": (0.2, 0.56), "ridge": 0.7,
        "door": (0.12, 0.08, 0.32), "window": (0.0, 0.48, 0.09, 0.1)}   # door: a leaf's width, its foot, its top;
#                                     window: x, z, width, height. Left of her at the mic (the bracket left of it), from
#                                     low in front right of where she lies, under the diagonal from the sun to her face
SILO = {"x": 0.62, "y": 1.27, "radius": 0.11, "height": 1.05, "dome": 0.1}
PUMP = {"x": 0.84, "y": 1.45, "height": 1.3, "foot": 0.14, "top": 0.03, "wheel": 0.17, "blades": 12}
TREE = {"x": -0.72, "y": 1.6, "height": 1.28, "crown": 0.26}
FENCE = {"x": (-1.45, -0.74), "y": 0.665, "post": 0.13, "rails": (0.05, 0.11)}   # along the front hill's ridge
LAWN_BITS = (("daisy", -0.36, 0.08), ("daisy", 0.26, 0.1), ("daisy", -1.02, -0.34), ("daisy", 1.0, -0.43),
             ("daisy", 1.1, 0.02), ("daisy", -1.1, 0.06), ("tuft", -0.72, 0.1), ("tuft", 0.62, 0.07),
             ("tuft", -1.16, -0.56), ("tuft", 1.16, -0.62), ("tuft", 0.4, 0.17))   # kind, x, y: around her, not under
FLY_UP = 1.6                    # the battens stand this far over the opening: a camera low in front sees under them
ROWS_Y = (0.86, 1.3)            # the battens' y
FARM_HANGS = (("moon", "moon", 1, 0.5, 2.25, 0.2), ("star1", "star", 1, -0.74, 1.9, 0.085),
              ("star2", "star", 0, -0.36, 1.22, 0.06), ("star3", "star", 0, 0.38, 1.62, 0.065),
              ("star4", "star", 1, -0.45, 3.05, 0.09), ("star5", "star", 0, 0.78, 2.62, 0.075))
#                                     name, kind, batten (0 front), x, the thread's end z, size (a star's radius, the
#                                     moon's): near her head from close in front, never behind her face, clear of the
#                                     space over her head where her control and threads are
SUN = {"x": -1.3, "y": 1.88, "r": 0.19, "up": 3.15, "below": 0.07, "stick": 2.9, "tab": 0.52}
#                                     its pin's x, y, the face's radius, the pin's height up, how far the rays' top
#                                     stays under the back hill's ridge when down, the stick's length under the pin,
#                                     how far under the pin the tab is
TAB = (0.17, 0.07)              # the sun's tab: how far it sticks out left of the stick, how wide
SUN_POP = PP.SUN_POP            # s it takes to pop up
SUN_SET = 0.8                   # s it takes to sink from `sun.sets`
WHEEL_RPM = 10.0                # the wind pump's wheel (5 degrees a step at 12 poses a second: plainly turning)
WINDOW_SLIDE = 0.012            # the lit paper lies this far beside the dark on the slip
FLY_OUT = 0.32                  # s the pieces take to be wound up out of sight
FLY_SETTLE = 0.6                # s the swing and the twist the catch gives them take to die away
FLY_BOUNCE = (0.045, 3.2, 0.5)  # the drop's catch: m it bounces, Hz, s to settle
SWING_IN = 2.5                  # s the hanging pieces take to start swinging from still (frame 0 with `fly`)
SLIDER = {"x": -0.55, "z": (0.87, 1.45), "knob": 0.062}   # the knob's middle x, the slot's span, the knob's height:
#                                     at the tightest framing (she 0.5 of a 9:16 frame's height from 5 m, lens 60)
#                                     the knob is 10 % of the width in from the left edge, the slot 38 % .. 62 % of
#                                     the height, the knob 2.5 % of it
SLIDER_W = 0.13                 # the slot plate's width
SLIDER_Y = PT.YP - 0.012        # the bracket's face: in front of the proscenium's face and its trim

FARM = {"window": None, "sun": None, "fly": None, "slider": None}
SUN_KEYS = {"pops": None, "sets": None}
SLIDER_KEYS = {"keys": None, "x": SLIDER["x"], "z": SLIDER["z"], "knob": SLIDER["knob"]}

Row = namedtuple("Row", "name role y part amp period phase top")
Farm = namedtuple("Farm", "rows window window_at window_shift wheel_at sun_up sun_down sun_x tab_at slider knob_at "
                          "knob_travel sun_hide")


def _err(msg):
    return PT.TheatreError(f"paper_theatre: {msg}")


def _keys(v, what, lo=0.0, hi=1.0):
    """[[t, v], ...]: clip seconds rising, values within lo .. hi."""
    if not isinstance(v, (list, tuple)) or not v or not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in v):
        raise _err(f"{what} = {v!r}: a list of [clip second, value] pairs")
    out = [(PT._number(t, what), PT._number(x, what, lo, hi)) for t, x in v]
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise _err(f"{what} = {v!r}: the times must rise")
    return tuple(out)


def check(v):
    """`farm`: true or a table {window, sun, fly, slider} (None or false: no farm). window: [[t, v], ...] (0 dark ..
    1 lit; absent: dark); sun: a clip second it pops up ON, or {pops, sets} (absent: up all along); fly: [out, in]
    clip seconds (or out alone: they stay up); slider: [[t, v], ...] (0 top .. 1 bottom), true, or {keys, x, z,
    knob} (its place: the knob's middle x, the slot's [z0, z1], the knob's height)."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise _err(f"farm = {v!r}: true or a table of {sorted(FARM)}")
    bad = sorted(set(v) - set(FARM))
    if bad:
        raise _err(f"farm: unknown keys {bad} (known: {sorted(FARM)})")
    o = dict(FARM, **v)
    o["window"] = None if o["window"] is None else _keys(o["window"], "farm.window")
    s = o["sun"]
    if s is not None:
        if isinstance(s, (int, float)) and not isinstance(s, bool):
            s = {"pops": s}
        if not isinstance(s, dict) or set(s) - set(SUN_KEYS):
            raise _err(f"farm.sun = {o['sun']!r}: a clip second or a table of {sorted(SUN_KEYS)}")
        s = dict(SUN_KEYS, **s)
        s = {k: None if s[k] is None else PT._number(s[k], f"farm.sun.{k}") for k in SUN_KEYS}
        if s["pops"] is not None and s["sets"] is not None and s["sets"] <= s["pops"]:
            raise _err(f"farm.sun: it sets after it pops up (sets {s['sets']:g} <= pops {s['pops']:g})")
        o["sun"] = s
    f = o["fly"]
    if f is not None:
        if isinstance(f, (int, float)) and not isinstance(f, bool):
            f = [f]
        if not isinstance(f, (list, tuple)) or len(f) not in (1, 2):
            raise _err(f"farm.fly = {o['fly']!r}: [out, in] clip seconds (or out alone)")
        f = [PT._number(x, "farm.fly") for x in f]
        if len(f) == 2 and f[1] <= f[0] + FLY_OUT:
            raise _err(f"farm.fly = {o['fly']!r}: they drop back in after they are wound up ({FLY_OUT:g} s)")
        o["fly"] = (f[0], f[1] if len(f) == 2 else None)
    sl = o["slider"]
    if sl is not None and sl is not False:
        if sl is True:
            sl = {}
        elif isinstance(sl, (list, tuple)):
            sl = {"keys": sl}
        if not isinstance(sl, dict) or set(sl) - set(SLIDER_KEYS):
            raise _err(f"farm.slider = {o['slider']!r}: [[t, v], ...], true or a table of {sorted(SLIDER_KEYS)}")
        sl = dict(SLIDER_KEYS, **sl)
        sl["keys"] = None if sl["keys"] is None else _keys(sl["keys"], "farm.slider")
        sl["x"] = PT._number(sl["x"], "farm.slider.x", -1.4, -0.2)
        z = sl["z"]
        if not isinstance(z, (list, tuple)) or len(z) != 2:
            raise _err(f"farm.slider.z = {z!r}: [bottom, top] of the slot (m over the stage)")
        z0, z1 = (PT._number(x, "farm.slider.z", 0.15, 3.0) for x in z)
        sl["knob"] = PT._number(sl["knob"], "farm.slider.knob", 0.03, 0.15)
        if z1 - z0 < 2.5 * sl["knob"]:
            raise _err(f"farm.slider.z = {list(z)!r}: the slot must run at least 2.5 knobs ({2.5 * sl['knob']:.3f} m)")
        sl["z"] = (z0, z1)
        o["slider"] = sl
    else:
        o["slider"] = None
    return o


# ===================================================================================================================
# drawings (each in its own frame, metres)
# ===================================================================================================================
def hill_outline(x0, x1, humps, base, foot):
    """A flat of hills from x0 to x1 standing on z = 0: PT.ridge over it, each end sloping to the floor over its `foot`
    run (0: that end stands full height)."""
    x = np.linspace(x1, x0, max(int((x1 - x0) / 0.01), 8))
    k = np.ones(len(x))
    if foot[0] > 0.0:
        k = np.minimum(k, 0.06 + 0.94 * PT.smoothstep((x - x0) / foot[0]))
    if foot[1] > 0.0:
        k = np.minimum(k, 0.06 + 0.94 * PT.smoothstep((x1 - x) / foot[1]))
    z = PT.ridge(x, humps, base) * k
    return PT.ccw(np.vstack([[[x0, 0.0], [x1, 0.0]], np.stack([x, z], 1)]))


def hill_height(P, x):
    """The top of the hill outline P (as hill_outline draws it) at x."""
    top = P[P[:, 1] > 1e-9]
    order = np.argsort(top[:, 0])
    return np.interp(x, top[order, 0], top[order, 1])


def field_plates(P, y, rng):
    """The patchwork glued on a hill flat (its outline P, its face at y): strips along its slopes (FIELD_BANDS under
    the ridge, tilting a little), each cut across into fields; every other field (a checker across the strips) a
    piece of `field` paper, the hill's paper showing FIELD_SEAM round it."""
    x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
    out = []
    for j, (d0, d1) in enumerate(FIELD_BANDS):
        cuts = [x0 + 0.04]
        while cuts[-1] < x1 - 0.2:
            cuts.append(cuts[-1] + float(rng.uniform(0.22, 0.48)))
        cuts[-1] = x1 - 0.04
        for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
            if (j + k) % 2:
                continue
            xs = np.linspace(a + FIELD_SEAM, b - FIELD_SEAM, max(int((b - a) / 0.02), 4))
            tilt = float(rng.uniform(-0.05, 0.05)) * (xs - 0.5 * (a + b))
            h = hill_height(P, xs)
            top = h - d0 - FIELD_SEAM + tilt
            bot = np.maximum(h - d1 + FIELD_SEAM + tilt, 0.02)
            if np.any(top - bot < 0.02):
                continue
            Q = np.vstack([np.stack([xs, bot], 1), np.stack([xs, top], 1)[::-1]])
            out.append(PT._plate("field", PT.densify(Q, 0.02), y - 0.0012 - 0.0025, 0.0025, PT.SNIP))
    return out


def gambrel():
    """The barn's front, its foot's middle at the origin: (the wall and the gable's outline, the roof line from the
    left eave over the ridge to the right eave)."""
    w, e, (kx, kz), r = 0.5 * BARN["width"], BARN["eave"], BARN["knee"], BARN["ridge"]
    line = np.array([[-w, e], [-kx, kz], [0.0, r], [kx, kz], [w, e]])
    return PT.ccw(np.vstack([[[-w, 0.0], [w, 0.0]], line[::-1]])), line


def roof_outline(line, out=0.05, under=0.012, eaves=0.055):
    """The roof: a band of card along the roof line, `out` over it and `under` it (lapping the wall), running past the
    eaves by `eaves` along the lower slopes."""
    L = np.array(line, float)
    L[0] += (L[0] - L[1]) / np.linalg.norm(L[0] - L[1]) * eaves
    L[-1] += (L[-1] - L[-2]) / np.linalg.norm(L[-1] - L[-2]) * eaves
    n = []
    for i in range(len(L)):
        a = L[max(i - 1, 0)]
        b = L[min(i + 1, len(L) - 1)]
        d = (b - a) / np.linalg.norm(b - a)
        n.append(np.array([-d[1], d[0]]))
    n = np.array(n)
    for i in range(1, len(L) - 1):                       # mitred at the knees and the ridge
        d0 = (L[i] - L[i - 1]) / np.linalg.norm(L[i] - L[i - 1])
        d1 = (L[i + 1] - L[i]) / np.linalg.norm(L[i + 1] - L[i])
        m = np.array([-d0[1], d0[0]]) + np.array([-d1[1], d1[0]])
        m /= np.linalg.norm(m)
        n[i] = m / max(float(m @ np.array([-d0[1], d0[0]])), 0.5)
    return PT.ccw(PT.densify(np.vstack([L + out * n, (L - under * n)[::-1]]), 0.02))


def _bar(a, b, w):
    """A straight strip w wide from a to b (x, z)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]]) * 0.5 * w
    return PT.ccw(np.array([a - n, b - n, b + n, a + n]))


def _frame_strips(x0, z0, x1, z1, w, cross=True):
    """A rectangle of trim strips w wide inside x0..x1, z0..z1 (four sides, and an X brace across it)."""
    out = [_bar((x0, z0 + 0.5 * w), (x1, z0 + 0.5 * w), w), _bar((x0, z1 - 0.5 * w), (x1, z1 - 0.5 * w), w),
           _bar((x0 + 0.5 * w, z0), (x0 + 0.5 * w, z1), w), _bar((x1 - 0.5 * w, z0), (x1 - 0.5 * w, z1), w)]
    if cross:
        out += [_bar((x0 + w, z0 + w), (x1 - w, z1 - w), 0.8 * w), _bar((x0 + w, z1 - w), (x1 - w, z0 + w), 0.8 * w)]
    return out


def barn_parts():
    """The barn (its foot's middle at the origin, its face at y = 0): the wall with the window cut out, the roof, the
    trims (corner boards, the braced double door, the hayloft door round the window, the gable's edge); and the
    window's slip behind the wall (its own Part: dark paper over the hole, the lit paper beside it toward +x), its
    rest x and how far it slides to light the window."""
    wall, line = gambrel()
    wx, wz, ww, wh = BARN["window"]
    hole = PT.ccw(np.array([[wx - 0.5 * ww, wz - 0.5 * wh], [wx + 0.5 * ww, wz - 0.5 * wh],
                            [wx + 0.5 * ww, wz + 0.5 * wh], [wx - 0.5 * ww, wz + 0.5 * wh]]))
    plates = [PT._plate("barn", PT.densify(wall, 0.04), 0.0, PT.PAPER, PT.SNIP_BIG,
                        holes=[PT.densify(hole, 0.01)])._replace(spacing=PT.SNIP_BIG[2])]   # its fill as fine as its cut
    plates.append(PT._plate("roof", roof_outline(line), -0.0012 - PT.PAPER, PT.PAPER, PT.SNIP))
    y = -0.0008 - 0.0025
    w, e = 0.5 * BARN["width"], BARN["eave"]
    dw, d0, d1 = BARN["door"]
    strips = [_bar((-w + 0.014, 0.0), (-w + 0.014, e - 0.01), 0.028), _bar((w - 0.014, 0.0), (w - 0.014, e - 0.01), 0.028)]
    strips += _frame_strips(-dw, d0, 0.0, d1, 0.018) + _frame_strips(0.0, d0, dw, d1, 0.018)
    m = 0.022                                              # the hayloft door's frame round the window
    strips += _frame_strips(wx - 0.5 * ww - m, wz - 0.5 * wh - m, wx + 0.5 * ww + m, wz + 0.5 * wh + m, m, cross=False)
    plates += [PT._plate("barn_trim", PT.densify(s, 0.02), y, 0.0025, PT.SNIP_FINE) for s in strips]
    shift = ww + WINDOW_SLIDE + 0.01
    dark = np.array([[-0.5 * ww - 0.012, -0.5 * wh - 0.012], [0.5 * ww + 0.006, -0.5 * wh - 0.012],
                     [0.5 * ww + 0.006, 0.5 * wh + 0.012], [-0.5 * ww - 0.012, 0.5 * wh + 0.012]])
    lit = dark + (shift, 0.0)
    slip = PT.Part("window", [PT._plate("window", PT.densify(dark, 0.02), 0.0, 0.002, None),
                              PT._plate("window_lit", PT.densify(lit, 0.02), 0.0, 0.002, None)], [], [], {})
    return plates, slip, shift


def silo_plates():
    """The silo (its foot's middle at the origin, its face at y = 0): a column of paper with a dome of the roof's
    paper and three white hoops."""
    r, h, d = SILO["radius"], SILO["height"], SILO["dome"]
    body = PT.box(-r, 0.0, r, h)
    P = PT.drawn(body, (-r - 0.05, -0.05), (r + 0.05, h + 0.05), 0.004, 0.01)
    dome = PT.inter(PT.oval(0.0, h, r + 0.012, d + 0.02), PT.above(h - 0.02))
    D = PT.drawn(dome, (-r - 0.05, h - 0.05), (r + 0.05, h + d + 0.05), 0.002, 0.006)
    plates = [PT._plate("silo", P, 0.0, PT.PAPER, PT.SNIP), PT._plate("roof", D, -0.0012 - PT.PAPER, PT.PAPER, PT.SNIP)]
    for z in (0.42 * h, 0.62 * h, 0.82 * h):
        plates.append(PT._plate("barn_trim", PT.densify(_bar((-r + 0.004, z), (r - 0.004, z), 0.014), 0.02),
                                -0.0008 - 0.0025, 0.0025, PT.SNIP_FINE))
    return plates


def pump_drawing():
    """The wind pump's lattice tower about x = 0 standing on z = 0, its head at PUMP height: (outline, holes: the
    triangles cut out between the braces of each panel, a knife's cut)."""
    h, w0, w1 = PUMP["height"], PUMP["foot"], PUMP["top"]

    def w(z):
        return w0 + (w1 - w0) * min(z, h) / h
    head = [(w1 + 0.012, h - 0.02), (w1 + 0.012, h + 0.03), (0.012, h + 0.03), (0.012, h + 0.06)]
    right = [(w(z), z) for z in np.linspace(0.0, h - 0.02, 24)] + head
    P = np.array(right + [(-x, z) for x, z in right[::-1]])
    outline = PT.ccw(PT.densify(P, 0.02))
    holes, leg = [], 0.012
    zs = np.linspace(0.04, h - 0.1, 7)
    for za, zc in zip(zs[:-1], zs[1:]):
        wa, wc = w(za) - leg, w(zc) - leg
        c = np.array([0.0, 0.5 * (za + zc)])
        quad = [np.array(p) for p in ((-wa, za + 0.006), (wa, za + 0.006), (wc, zc - 0.006), (-wc, zc - 0.006))]
        for q0, q1 in zip(quad, quad[1:] + quad[:1]):
            tri = np.array([q0, q1, c])
            m = tri.mean(0)
            tri = m + (tri - m) * 0.6
            if min(float(np.linalg.norm(tri[i] - tri[i - 1])) for i in range(3)) > 0.016:
                holes.append(PT.ccw(PT.densify(PT.ccw(tri), 0.004)))
    return outline, holes


def pump_plates():
    """The tower and its tail vane (a rod out to the right from the head and a vane on it), in `pump`."""
    outline, holes = pump_drawing()
    h = PUMP["height"]
    vane = PT.union(PT.box(0.0, h + 0.012, 0.26, h + 0.03),
                    PT.shape(np.array([[0.2, h - 0.05], [0.36, h - 0.02], [0.36, h + 0.1], [0.2, h + 0.07]])))
    V = PT.drawn(vane, (-0.02, h - 0.1), (0.4, h + 0.15), 0.002, 0.005)
    return [PT._plate("pump", outline, 0.0, PT.PAPER, None, holes=holes)._replace(spacing=0.02),
            PT._plate("pump", V, 0.006, PT.PAPER, PT.SNIP_FINE)]


def wheel_plates():
    """The wheel about its hub (the origin, its face to -y): PUMP blades, each a sail widening outward with sky
    between them, inside a rim; a hub disc; it turns about y."""
    R, n = PUMP["wheel"], PUMP["blades"]
    blades = []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        rot = np.array([[c, -s], [s, c]])
        q = np.array([[0.03, -0.008], [R, -0.026], [R, 0.026], [0.03, 0.008]]) @ rot.T
        blades.append(PT.shape(q))
    ring = PT.minus(PT.disc(0.0, 0.0, R + 0.004), PT.disc(0.0, 0.0, R - 0.01))
    f = PT.union(*blades, ring, PT.disc(0.0, 0.0, 0.04))
    lo, hi = (-R - 0.03, -R - 0.03), (R + 0.03, R + 0.03)
    P, holes = with_holes(f, lo, hi, 0.0018, 0.004)
    return [PT._plate("wheel", P, 0.0, PT.PAPER, None, holes=holes)], (0.0, 0.0, -0.0006, 0.0065)


def with_holes(field, lo, hi, px, step):
    """A drawing with holes in it (a wheel's gaps, a bracket's open frame): (its outline, the holes), every loop
    marching squares finds, the largest the outline and the others inside it its holes, each counter-clockwise."""
    loops = PP.drawn_all(field, lo, hi, px, step)
    k = int(np.argmax([abs(PT.polygon_area(L)) for L in loops]))
    P = loops[k]
    return P, [L for i, L in enumerate(loops) if i != k and PT.inside(np.array([PT.centroid(L)]), P)[0]]


def tree_plates(rng):
    """The lone tree (its foot's middle at the origin, its face at y = 0): a trunk forking into two boughs, a crown of
    puffs over it (`canopy`), the trunk glued behind."""
    h, r = TREE["height"], TREE["crown"]
    cz = h - r
    trunk = PT.union(PT.shape(np.array([[-0.045, 0.0], [0.045, 0.0], [0.022, cz], [-0.022, cz]])),
                     PT.shape(np.array([[-0.012, 0.45 * cz], [0.012, 0.47 * cz], [0.17, cz + 0.05], [0.15, cz + 0.07]])),
                     PT.shape(np.array([[-0.01, 0.55 * cz], [0.012, 0.53 * cz], [-0.14, cz + 0.08], [-0.16, cz + 0.06]])))
    T = PT.drawn(trunk, (-0.25, -0.05), (0.25, cz + 0.15), 0.002, 0.006)
    puffs = [PT.disc(0.0, cz, 0.78 * r)]
    for k in range(7):
        a = 2.0 * math.pi * k / 7 + float(rng.uniform(-0.2, 0.2)) + 0.25
        puffs.append(PT.disc(0.62 * r * math.cos(a), cz + 0.55 * r * math.sin(a), r * float(rng.uniform(0.36, 0.46))))
    crown = PT.inter(PT.union(*puffs), PT.above(cz - 0.72 * r))
    C = PT.drawn(crown, (-1.4 * r, cz - 1.4 * r), (1.4 * r, cz + 1.4 * r), 0.004, 0.008)
    return [PT._plate("trunk", T, 0.004, PT.PAPER, PT.SNIP), PT._plate("canopy", C, 0.0, PT.PAPER, PT.SNIP)]


def fence_plate(ridge):
    """A rail fence along the front hill's ridge (`ridge(x)` its height), standing on the floor behind it: posts every
    0.15 m rising FENCE post over the ridge, two rails following it; one piece of paper."""
    x0, x1 = FENCE["x"]
    posts = np.arange(x0, x1 + 1e-6, 0.15)
    parts = []
    for x in posts:
        top = float(ridge(np.array([x]))[0]) + FENCE["post"]
        parts.append(PT.shape(np.array([[x - 0.011, 0.0], [x + 0.011, 0.0], [x + 0.011, top - 0.008], [x, top + 0.004],
                                        [x - 0.011, top - 0.008]])))
    xs = np.linspace(x0, x1, 40)
    for dz in FENCE["rails"]:
        zr = ridge(xs) + dz
        parts.append(PT.shape(np.vstack([np.stack([xs, zr - 0.009], 1), np.stack([xs, zr + 0.009], 1)[::-1]])))
    f = PT.union(*parts)
    lo, hi = (x0 - 0.05, -0.02), (x1 + 0.05, float(ridge(xs).max()) + FENCE["post"] + 0.05)
    return PT.drawn(f, lo, hi, 0.003, 0.006)


def daisy_plates(x, y, rng):
    """A daisy lying flat on the lawn at (x, y): white petals, a gold middle."""
    r = float(rng.uniform(0.03, 0.04))
    petals, eye = PT.flower_fields(r, 8, rng)
    lo, hi = (-1.3 * r, -1.3 * r), (1.3 * r, 1.3 * r)
    flat = (((1, 0, 0), (0, 0, 1), (0, -1, 0)), (float(x), float(y), 0.0))     # lying on the floor, its face up
    return [PT._plate("daisy", PT.drawn(petals, lo, hi, 0.0012, 0.003), -0.0026, 0.0024, PT.SNIP_FINE, frame=flat),
            PT._plate("daisy_eye", PT.drawn(eye, lo, hi, 0.001, 0.003), -0.0042, 0.0014, PT.SNIP_FINE, frame=flat)]


def tuft_plate(x, y, rng):
    """A tuft of three blades lying flat on the lawn at (x, y), in the back rows' paper, each tip left blunt by the
    scissors (as PT.grass_outline's)."""
    flat = (((1, 0, 0), (0, 0, 1), (0, -1, 0)), (float(x), float(y), 0.0))
    turn = float(rng.uniform(0, math.pi))
    blades = []
    for a in (-0.45, 0.0, 0.5):
        L = float(rng.uniform(0.07, 0.11))
        t = turn + a
        d, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        blades.append(PT.shape(np.array([-0.012 * n, 0.012 * n, L * d + 0.003 * n, L * d - 0.003 * n])))
    f = PT.union(*blades, PT.disc(0.0, 0.0, 0.018))        # the blades' roots glued in one piece
    P = PT.drawn(f, (-0.13, -0.13), (0.13, 0.13), 0.0012, 0.003)
    return PT._plate("blade2", P, -0.0026, 0.0024, PT.SNIP_FINE, frame=flat)


def row_outline(x0, x1, rng, band, blade):
    """A row of grass from x0 to x1 standing on z = 0, as PT.grass_outline cuts it (a band, blades along its top, each
    tip left blunt) but leaning at most a third of a blade's width, so two leaning blades never cross: low and close
    as these rows are, the plain theatre's lean could cross them."""
    tips, x = [], x1
    while x > x0 + 0.02:
        w = float(rng.uniform(0.028, 0.055))
        xl = max(x - w, x0)
        tip, top = 0.5 * (x + xl) + float(rng.uniform(-0.3, 0.3)) * w, band + float(rng.uniform(*blade))
        tips += [(x, band), (tip + 0.0025, top), (tip - 0.0025, top - 0.002)]
        x = xl
    return PT.ccw(PT.densify(np.array([(x0, 0.0), (x1, 0.0)] + tips + [(x0, band)]), 0.01))


def row_part(name, role, y, band, blades, rng):
    """A row of cut grass standing across the stage at y on a flap folded back along the floor (the grass's own
    paper): `row_outline` over |x| < ROW_X."""
    P = row_outline(-ROW_X, ROW_X, rng, band, blades)
    flat = (((1, 0, 0), (0, 0, 1), (0, -1, 0)), (0.0, 0.0, PT.PAPER))
    flap = PT._plate(role, PT.densify(np.array([[-ROW_X, y + PT.PAPER], [ROW_X, y + PT.PAPER], [ROW_X, y + 0.03],
                                                 [-ROW_X, y + 0.03]]), 0.3), 0.0, PT.PAPER, PT.SNIP, frame=flat)
    return PT.Part(name, [PT._plate(role, P, y, PT.PAPER, PT.SNIP_FINE), flap], [], [], {}), float(P[:, 1].max())


def sun_parts():
    """The sun on its card stick (its pin at the origin of each part): (the face with its features and the stick, the
    rays, the tab: a card tab glued across the stick SUN tab under the pin, sticking out left with a finger hole, its
    own Part whose origin is its outer end, the pinch)."""
    r = SUN["r"]
    face, rays, eyes, smile, cheeks = PT.sun_fields(r)
    slo, shi = (-2.0 * r, -2.0 * r), (2.0 * r, 2.0 * r)
    ry = -0.0015 - PT.PAPER
    fy = ry - 0.0005 - PT.PAPER
    dy = fy - 0.001 - 0.0025
    sun = [PT._plate("sun", PT.drawn(face, slo, shi, 0.003, 0.006), fy, PT.PAPER, PT.SNIP)]
    sun += [PT._plate(role, L, dy, 0.0025, PT.SNIP_FINE)
            for role, f in (("ink", eyes), ("ink", smile), ("cheek", cheeks)) for L in PP.drawn_all(f, slo, shi, 0.0015)]
    stick = np.array([[-0.02, -SUN["stick"]], [0.02, -SUN["stick"]], [0.02, 0.0], [-0.02, 0.0]])
    sun.append(PT._plate("cardboard", PT.densify(stick, 0.1), 0.0, 0.006, None))
    tw, th = TAB
    strip = PT.union(PT.box(-tw, -0.5 * th, 0.03, 0.5 * th), PT.disc(-tw, 0.0, 0.5 * th))
    T = PT.drawn(strip, (-tw - 0.06, -0.06), (0.06, 0.06), 0.0015, 0.004)
    hole = PP.circle(-tw + 0.004, 0.0, 0.016, 0.003)
    tab = PT.Part("tab", [PT._plate("tab", T + (tw, 0.0), -0.0024 - 0.0022, 0.0022, PT.SNIP, holes=[hole + (tw, 0.0)])],
                  [], [], {})
    return (PT.Part("sun", sun, [], [(0.0, 0.0, fy - 0.0006, 0.0065)], {}),
            PT.Part("sun_rays", [PT._plate("sun_rays", PT.resample(rays, 0.006), ry, PT.PAPER, PT.SNIP)], [], [], {}),
            tab)


def slider_parts(sl, width):
    """The slider (`farm.slider`): (the bracket with the slot, its ticks and its split pins, in the set's frame; the
    knob, its middle at its origin). The bracket is the pillar's paper: an open frame of card from 8 cm onto the left
    pillar's face out over the opening's edge to the slot plate, two arms with a scroll under the lower, pinned to the
    pillar and to the plate with brass split pins."""
    hw = 0.5 * width
    x, (z0, z1), k = sl["x"], sl["z"], sl["knob"]
    xa, xb = x - 0.5 * SLIDER_W, x + 0.5 * SLIDER_W
    xp = -hw - 0.08                                        # onto the pillar
    plate = PT.box(xa, z0 - 0.07, xb, z1 + 0.07)
    arms = [PT.box(xp, z1 - 0.02, xa + 0.02, z1 + 0.06), PT.box(xp, z0 - 0.06, xa + 0.02, z0 + 0.02)]
    pad = PT.box(xp, z0 - 0.06, xp + 0.07, z1 + 0.06)
    scroll = PT.minus(PT.oval(0.5 * (xp + xa), z0 - 0.06, 0.5 * (xa - xp), 0.09), PT.above(z0 - 0.06),
                      PT.oval(0.5 * (xp + xa), z0 - 0.06, 0.5 * (xa - xp) - 0.05, 0.05))
    f = PT.union(plate, pad, *arms, scroll)
    lo, hi = (xp - 0.05, z0 - 0.22), (xb + 0.05, z1 + 0.12)
    P, holes = with_holes(f, lo, hi, 0.003, 0.008)              # its open frame between the arms, the scroll's eye
    y0 = SLIDER_Y
    plates = [PT._plate("proscenium", P, y0, 0.012, PT.SNIP, holes=holes)._replace(spacing=PT.SNIP[2])]
    groove = PT.ccw(PT.densify(np.array([[x - 0.011, z0], [x + 0.011, z0], [x + 0.011, z1], [x - 0.011, z1]]), 0.02))
    plates.append(PT._plate("slider", groove, y0 - 0.0012 - 0.0025, 0.0025, None))
    for z in np.linspace(z0 + 0.5 * k, z1 - 0.5 * k, 5):
        for side in (-1.0, 1.0):
            a = x + side * 0.026
            tick = PT.ccw(np.array([[min(a, a + side * 0.028), z - 0.004], [max(a, a + side * 0.028), z - 0.004],
                                    [max(a, a + side * 0.028), z + 0.004], [min(a, a + side * 0.028), z + 0.004]]))
            plates.append(PT._plate("slider", tick, y0 - 0.0012 - 0.0025, 0.0025, None))
    brads = [(xp + 0.035, z1 + 0.02, y0 - 0.0006, y0 + 0.012 + PT.CARD + 0.002),
             (xp + 0.035, z0 - 0.02, y0 - 0.0006, y0 + 0.012 + PT.CARD + 0.002),
             (xa + 0.0, z1 + 0.02, y0 - 0.0006, y0 + 0.0125), (xa + 0.0, z0 - 0.02, y0 - 0.0006, y0 + 0.0125)]
    bracket = PT.Part("slider", plates, [], brads, {})
    kw = 0.075
    body = PT.union(PT.box(-0.5 * kw + 0.012, -0.5 * k, 0.5 * kw - 0.012, 0.5 * k),
                    PT.box(-0.5 * kw, -0.5 * k + 0.012, 0.5 * kw, 0.5 * k - 0.012),
                    *[PT.disc(sx * (0.5 * kw - 0.012), sz * (0.5 * k - 0.012), 0.012) for sx in (-1, 1) for sz in (-1, 1)])
    K = PT.drawn(body, (-kw, -k), (kw, k), 0.0012, 0.003)
    grip = PT.ccw(np.array([[-0.5 * kw + 0.012, -0.003], [0.5 * kw - 0.012, -0.003], [0.5 * kw - 0.012, 0.003],
                            [-0.5 * kw + 0.012, 0.003]]))
    knob = PT.Part("slider_knob", [PT._plate("slider_knob", K, -0.003 - 0.004, 0.004, PT.SNIP_FINE),
                                   PT._plate("slider", grip, -0.003 - 0.004 - 0.0016, 0.0012, None)], [], [], {})
    return bracket, knob


# ===================================================================================================================
# the layout
# ===================================================================================================================
def scene(opts):
    """(Layout, Farm) of a theatre with `farm`: paper_theatre's layout with the farm's statics in place of the grass,
    the hills, the sun and the battens (the floor is the lawn, the backdrop plain night), the stars and the moon for its
    hanging pieces, and the Farm (the rows, the window's slip, the wheel, the sun on its stick, the slider)."""
    sl = opts["farm"]["slider"]
    place = None if sl is None else (sl["x"], tuple(sl["z"]), sl["knob"])
    return _scene(opts["width"], opts["height"], opts["depth"], opts["seed"], place)


@functools.lru_cache(maxsize=4)
def _scene(width, height, depth, seed, slider):
    base = PT.layout(width, height, depth, seed)
    rng = lambda *k: PT._rng(seed, "farm", *k)        # noqa: E731
    H = float(height)
    a, R, D, yf, S = base.sky
    statics = []
    for p in base.statics:
        if p.name == "floor":                              # the lawn: no pencil on it (a key takes the sheet whole)
            p = p._replace(plates=[p.plates[0]._replace(role="lawn")],
                           special={"corrugated": p.special["corrugated"]})
        elif p.name == "sky":                              # plain night paper, standing high for a low camera
            top = H + PP.SKY_TOP
            sheet = PT.densify(np.array([[-S, 0.0], [S, 0.0], [S, top], [-S, top]]), 0.25)
            stands = [PT._stand(x, D + PT.SKY_CARD, 0.5 * top, 0.55) for x in (-0.6 * a, 0.0, 0.6 * a)]
            p = PT.Part("sky", [PT._plate("night", sheet, 0.0, PT.SKY_CARD, PT.SNIP_BIG)] + stands, [], [],
                        {"bend": base.sky})
        elif p.name != "base":
            continue
        statics.append(p)

    # the lawn's bits lying on it, the rows of grass
    bits = []
    for k, (kind, x, y) in enumerate(LAWN_BITS):
        r = rng("bit", k)
        bits += daisy_plates(x, y, r) if kind == "daisy" else [tuft_plate(x, y, r)]
    statics.append(PT.Part("lawn_bits", bits, [], [], {}))
    rows = []
    for k, (y, band, blades) in enumerate(FRONT_ROWS + BACK_ROWS):
        front = k < len(FRONT_ROWS)
        nm, role = f"grass{k + 1}", ("blade" if front else "blade2")
        r = rng("row", k)
        part, top = row_part(nm, role, y, band, blades, r)
        statics.append(part)
        rows.append(Row(nm, role, y, part, SWAY[0 if front else 1], float(r.uniform(*SWAY_PERIOD)),
                        float(r.uniform(0, 2 * math.pi)), top))

    # the hills, their fields; the farm on them
    ridges = {}
    for name, role, y, base_z, humps, foot in HILLS:
        hx = float(PT.sky_side(y + 0.05, base.sky)) - 0.02
        P = hill_outline(-hx, hx, humps, base_z, foot)
        ridges[name] = P
        plates = [PT._plate(role, P, y, 0.008, PT.SNIP_BIG)] + field_plates(P, y, rng("fields", name))
        for x in (-0.55 * hx, 0.0, 0.55 * hx):
            plates.append(PT._stand(x, y + 0.008, 0.7 * float(hill_height(P, np.array([x]))[0]), 0.28))
        statics.append(PT.Part(name, plates, [], [], {}))
    barn, slip, shift = barn_parts()
    bx, by = BARN["x"], BARN["y"]
    statics.append(PT.Part("barn", barn + [PT._stand(0.0, PT.PAPER, 0.5 * BARN["eave"], 0.25)], [], [], {},
                           (bx, by, 0.0)))
    wx, wz = BARN["window"][:2]
    window_at = (bx + wx, by + PT.PAPER + 0.0015, wz)
    statics.append(slip._replace(at=window_at))
    statics.append(PT.Part("silo", silo_plates() + [PT._stand(0.0, PT.PAPER, 0.5 * SILO["height"], 0.25)], [], [], {},
                           (SILO["x"], SILO["y"], 0.0)))
    statics.append(PT.Part("pump", pump_plates() + [PT._stand(0.0, PT.PAPER, 0.5 * PUMP["height"], 0.3)], [], [], {},
                           (PUMP["x"], PUMP["y"], 0.0)))
    wheel, pin = wheel_plates()
    wheel_at = (PUMP["x"], PUMP["y"] - 0.004, PUMP["height"] + 0.02)
    statics.append(PT.Part("wheel", wheel, [], [pin], {}, wheel_at))
    statics.append(PT.Part("tree", tree_plates(rng("tree")) + [PT._stand(0.0, 0.004 + PT.PAPER, 0.4, 0.25)], [], [],
                           {}, (TREE["x"], TREE["y"], 0.0)))
    front_hill = ridges["hills1"]
    F = fence_plate(lambda x: hill_height(front_hill, x))
    statics.append(PT.Part("fence", [PT._plate("fence", F, FENCE["y"], PT.PAPER, PT.SNIP_FINE)] +
                           [PT._stand(x, FENCE["y"] + PT.PAPER, 0.15, 0.15) for x in np.linspace(*FENCE["x"], 3)],
                           [], [], {}))

    # the sun on its stick behind the back hill, down behind it at first
    back = ridges["hills3"]
    sx = SUN["x"]
    rr = 1.7 * SUN["r"]                                    # the rays' reach: the pin as high as their disc stays under
    xs = np.linspace(sx - rr, sx + rr, 41)                 # the ridge
    hide = float(np.min(hill_height(back, xs) - np.sqrt(np.maximum(rr * rr - (xs - sx) ** 2, 0.0))))
    up, down = SUN["up"], hide - SUN["below"]
    sun, rays, tab = sun_parts()
    sun_at = (sx, SUN["y"], up)
    tab_at = (sx - TAB[0], SUN["y"], up - SUN["tab"])
    statics += [sun._replace(at=sun_at), rays._replace(at=sun_at), tab._replace(at=tab_at)]

    # the battens, high, and the stars and the moon hanging from them
    za = H + FLY_UP
    tubes, tapes = [], []
    for k, y in enumerate(ROWS_Y):
        end = float(PT.sky_side(y, base.sky)) - 0.002
        tubes.append(((-end, y, za), (end, y, za), PT.BATTEN_R, "cardboard"))
        for sgn in (-1.0, 1.0):
            s = PT._arc_at(sgn * end, y, base.sky)
            x_, y_, nx, ny = (float(v[0]) for v in PT.sky_plan(np.array([s]), base.sky))
            t = PT.tape_outline(0.045, 0.085, rng("batten tape", k, sgn))
            Rm = ((-ny, -nx, 0.0), (nx, -ny, 0.0), (0.0, 0.0, 1.0))
            tapes.append(PT._plate("tape", t, -0.0015 - PT.TAPE[2], PT.TAPE[2], None, frame=(Rm, (x_, y_, za))))
    hangs = []
    for k, (name, kind, row, x, end, size) in enumerate(FARM_HANGS):
        r = PT._rng(seed, "hang", name)
        plates, (pw, ph) = PT._hang_part(name, kind, size, r)
        plates = [p._replace(role="star") if p.role == "star2" else p for p in plates]
        y = ROWS_Y[row]
        length = za - end
        period = 2.0 * math.pi * math.sqrt((length + 0.5 * ph) / PT.G)
        hangs.append(PT.Hang(name, kind, row, (float(x), float(y), float(za)), float(length), (pw, ph),
                             PT.Part(name, plates, [], [], {}), float(period), float(r.uniform(0, 2 * math.pi)),
                             float(r.uniform(*PT.TWIST_PERIOD)), float(r.uniform(0, 2 * math.pi)),
                             float(r.uniform(0.8, 1.2)), k))
        tubes.append(((x - 0.018, y, za), (x + 0.018, y, za), PT.BATTEN_R + 0.0015, "tape"))
    statics.append(PT.Part("flies", tapes, tubes, [], {}))

    knob_at = travel = None
    if slider is not None:
        sl = {"x": slider[0], "z": slider[1], "knob": slider[2]}
        bracket, knob = slider_parts(sl, width)
        z0, z1 = slider[1]
        travel = (z1 - 0.5 * slider[2], z0 + 0.5 * slider[2])
        knob_at = (slider[0], SLIDER_Y, travel[0])
        statics += [bracket, knob._replace(at=knob_at)]
    lay = base._replace(statics=statics, hangs=hangs, sun=sun_at, anchor=float(za), rows=ROWS_Y)
    return lay, Farm(rows, slip, window_at, shift, wheel_at, up, down, sx, tab_at, slider, knob_at, travel, hide)


# ===================================================================================================================
# motion (clip seconds t, arrays)
# ===================================================================================================================
def keyed(keys, t, opts=None):
    """A keyed number [[t, v], ...] at t: linear between its keys, held before the first and after the last. With the
    set's `opts`, each key lands ON its time (paper_theatre_pond.land: there on the step held on its frame)."""
    t = np.asarray(t, float)
    ts = np.array([k[0] for k in keys], float)
    if opts is not None:
        ts = np.array([PP.land(opts, x) for x in ts])
        ts = np.maximum.accumulate(ts + np.arange(len(ts)) * 1e-6)
    return np.interp(t, ts, np.array([k[1] for k in keys], float))


def window_light(opts, t):
    """How lit the barn's window is (0 dark .. 1 lit) at t, its keys landing ON their times; dark without them."""
    w = opts["farm"]["window"]
    return np.zeros(np.shape(t)) if w is None else np.clip(keyed(w, t, opts), 0.0, 1.0)


def slider_value(opts, t):
    """Where the slider's knob is (0 top .. 1 bottom) at t: its keys, linear on every frame (a hand drags it)."""
    sl = opts["farm"]["slider"]
    if sl is None or sl["keys"] is None:
        return np.zeros(np.shape(t))
    return np.clip(keyed(sl["keys"], t), 0.0, 1.0)


def sun_height(opts, farm, t):
    """The sun's pin height and its rays' extra spin at t: up all along without `sun.pops`; with it down behind the
    back hill until it pops up ON its time (SUN_POP s to come up, a bounce, the rays spinning a turn and a quarter and
    settling, as paper_theatre_pond.sun_height); from `sun.sets` it sinks back down over SUN_SET s."""
    t = np.asarray(t, float)
    up, down = farm.sun_up, farm.sun_down
    z, spin = np.full(t.shape, up), np.zeros(t.shape)
    s = opts["farm"]["sun"] or {}
    if s.get("pops") is not None:
        t1 = PP.land(opts, s["pops"])
        t0 = t1 - SUN_POP
        u = np.clip((t - t0) / SUN_POP, 0.0, 1.0)
        z = np.where(t < t0, down, np.where(t < t1, down + (up - down) * u ** 0.7,
                                            up + 0.5 * PT.settle(t, t1, 0.12, 2.6, 0.9)))
        spin = np.where(t >= t1, 2.0 * math.pi * PP.SUN_SPIN[0] * (1.0 - np.exp(-np.maximum(t - t1, 0.0) /
                                                                                  PP.SUN_SPIN[1])), 0.0)
    if s.get("sets") is not None:
        t2 = PP.land(opts, s["sets"])
        u = PT.smoothstep((t - t2) / SUN_SET)
        z = np.where(t >= t2, z + (down - z) * u, z)
    return z, spin


def fly(opts, h, t):
    """A hanging piece's thread length at t with `fly` = (out, in): as it hangs until `out`, then wound up to its batten
    in FLY_OUT s (fast off the mark, as a hand yanks the thread); from `in` let go to fall its thread's length and
    caught with a bounce that settles in FLY_BOUNCE s. (lengths, up out of sight (bool), the catch's time or None)."""
    t = np.asarray(t, float)
    L, w = h.length, PT.YOYO["wound"]
    out_t, in_t = opts["farm"]["fly"]
    a = PP.land(opts, out_t)
    u = np.clip((t - a) / FLY_OUT, 0.0, 1.0)
    length = np.where(t < a, L, L - (L - w) * (1.0 - (1.0 - u) ** 2))
    gone = t >= a + FLY_OUT
    catch = None
    if in_t is not None:
        b = PP.land(opts, in_t)
        g = PT.YOYO["g"]
        fall = math.sqrt(2.0 * (L - w) / g)
        catch = b + fall
        v = np.where(t < catch, w + 0.5 * g * np.maximum(t - b, 0.0) ** 2, L)
        bounce = PT.settle(t, catch, FLY_BOUNCE[0], FLY_BOUNCE[1], FLY_BOUNCE[2])
        length = np.where(t >= b, np.minimum(v, L) + bounce, length)
        gone = gone & (t < b)
    return length, gone, catch


def motion(opts, lay, farm, t):
    """Every keyed value at the clip seconds t of a theatre with `farm` (on the set's steps): ([Channel], {object:
    hidden}, {}). The rows sway (their shape key `flex`), the window's slip slides, the wheel and the sun's rays turn,
    the sun and its tab pop up (and set), the stars and the moon hang, swing a little, fly out and drop back in. The
    slider's knob is keyed on every frame: `slider_channels`."""
    t = np.asarray(t, float)
    Ch = PT.Channel
    ch, hidden = [], {}
    for r in farm.rows:
        ch.append(Ch(r.name, "shape:flex", 0, np.sin(2.0 * math.pi * t / r.period + r.phase)))
    light = window_light(opts, t)
    ch.append(Ch("window", "location", 0, farm.window_at[0] - farm.window_shift * light))
    ch.append(Ch("wheel", "rotation_euler", 1, 2.0 * math.pi * WHEEL_RPM / 60.0 * t))
    z, spin = sun_height(opts, farm, t)
    for nm in ("sun", "sun_rays"):
        ch.append(Ch(nm, "location", 2, z))
    ch.append(Ch("tab", "location", 2, z - SUN["tab"]))
    ch.append(Ch("sun_rays", "rotation_euler", 1, 2.0 * math.pi * opts["sun_rpm"] / 60.0 * t + spin))
    f = opts["farm"]["fly"]
    for h in lay.hangs:
        side, fb, twist = PT.amplitudes(opts, h)
        if f is None:
            length, env, after = np.full(t.shape, h.length), np.ones(t.shape), None
        else:
            length, gone, catch = fly(opts, h, t)
            env = PT.smoothstep(t / SWING_IN) * (t < PP.land(opts, f[0]))
            after = None if catch is None else np.where(t >= catch, 1.0, 0.0)
            if gone.any():
                hidden[h.name] = gone
                hidden[h.name + "_thread"] = gone
        w = 2.0 * math.pi / h.period
        s = side * env * np.sin(w * t + h.phase)
        b = fb * env * np.sin(w * t + h.phase + 1.9)
        tw = twist * env * np.sin(2.0 * math.pi * t / h.twist_period + h.twist_phase)
        if after is not None:                              # caught: a swing and a twist that die away
            s = s + after * PT.settle(t, catch, side, 1.0 / h.period, FLY_SETTLE)
            tw = tw + after * PT.settle(t, catch, 0.6 * twist, 1.0 / h.twist_period * 4.0, FLY_SETTLE)
        ch.append(Ch(h.name + "_hang", "rotation_euler", 1, s))
        ch.append(Ch(h.name + "_hang", "rotation_euler", 0, b))
        ch.append(Ch(h.name, "location", 2, -length))
        ch.append(Ch(h.name, "rotation_euler", 2, tw))
        ch.append(Ch(h.name + "_thread", "scale", 2, length))
    return ch, hidden, {}


def slider_channels(opts, farm, t):
    """The slider's knob at the clip seconds t (every frame, LINEAR): [Channel] of its height, or [] without it."""
    if farm.slider is None:
        return []
    v = slider_value(opts, t)
    top, bottom = farm.knob_travel
    return [PT.Channel("slider_knob", "location", 2, top + (bottom - top) * v)]


def sway_offsets(row, V):
    """The `flex` shape key of a row of grass at value 1: each vertex (V (n, 3) in the row's frame) moved along x by
    the row's sway, nothing at the foot and all of it at the tallest tip (the flap on the floor stays)."""
    V = np.asarray(V, float)
    u = np.clip(V[:, 2] / max(row.top, 1e-6), 0.0, 1.0) ** 1.5
    out = np.zeros(V.shape)
    out[:, 0] = row.amp * u
    return out


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, lay, farm):
    return PT.objects(name, lay)


def card_extra(name, opts, lay, farm):
    """What the farm adds to the card: use.look `tab` (the sun's tab's end, riding `<name>_tab`: a hand's point),
    `slider` (the knob's middle, riding `<name>_slider_knob`), `window` (the barn's window), `barn`, `silo`, `pump`,
    `tree`, and the `theatre` entry `farm` (its times and where its pieces stand)."""
    bx, by = BARN["x"], BARN["y"]
    wx, wz = BARN["window"][:2]
    look = [{"name": "tab", "point": [round(v, 4) for v in farm.tab_at], "object": f"{name}_tab"},
            {"name": "window", "point": [round(bx + wx, 4), round(by, 4), round(wz, 4)]},
            {"name": "barn", "point": [bx, by, round(0.5 * BARN["ridge"], 4)]},
            {"name": "silo", "point": [SILO["x"], SILO["y"], round(0.6 * SILO["height"], 4)]},
            {"name": "pump", "point": [round(v, 4) for v in farm.wheel_at]},
            {"name": "tree", "point": [TREE["x"], TREE["y"], round(TREE["height"] - TREE["crown"], 4)]}]
    if farm.slider is not None:
        look.append({"name": "slider", "point": [round(v, 4) for v in farm.knob_at], "object": f"{name}_slider_knob"})
    f = opts["farm"]
    info = {"farm": {"window": None if f["window"] is None else [list(k) for k in f["window"]],
                     "sun": f["sun"], "fly": None if f["fly"] is None else list(f["fly"]),
                     "sun_up": round(farm.sun_up, 3), "sun_down": round(farm.sun_down, 3),
                     "rows": [round(r.y, 3) for r in farm.rows],
                     "hills": [{"name": n, "y": y} for n, _r, y, _b, _h, _f in HILLS],
                     "slider": None if farm.slider is None else {
                         "x": farm.slider[0], "z": list(farm.slider[1]), "knob": farm.slider[2],
                         "keys": None if f["slider"]["keys"] is None else [list(k) for k in f["slider"]["keys"]]}}}
    return look, info
