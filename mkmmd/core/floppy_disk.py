"""A 3.5-inch floppy disk (the library prop `floppy_disk`, docs/design.md: the library table), bpy-free: the options,
the layout, the label's doodle, the motion and the card (meshes: mkmmd/blender/library/props/floppy_disk_parts.py).

Its origin the disk's middle, flat, the label's side up (+Z), the shutter's edge (the edge that goes into a drive
first) toward +Y. The shell with one corner cut, the metal shutter over the leading edge on both faces (its window
over the media when it slides open), the label on the top face's trailing half with a small drawn doodle (a grinning
little horned monster in a few pen strokes: no letters, no digits), the hub and the two corner windows underneath.
The shutter slides open while `shutter` says, held on `step` poses a second from `step_from`."""
import math

import numpy as np

from . import palette as PL


class DiskError(ValueError):
    pass


class BoxError(ValueError):
    pass


SIZE = (0.090, 0.094, 0.0033)                   # width (x), length (y, the shutter's edge at +y), thickness
R_CORNER = 0.003
CHAMFER = 0.005                                 # the cut corner at (+x, +y)
SHUTTER = (0.004, 0.050, 0.033)                 # its middle x, its width, its length in from the leading edge
SHUTTER_OPEN = 0.0165                           # how far it slides (toward -x) to open
WINDOW = (0.0095, 0.022)                        # its window's width and length (the slot the head reads through)
WINDOW_Y = SIZE[1] / 2 - 0.0105                 # the window's middle, y
MEDIA_X = SHUTTER[0] - SHUTTER_OPEN             # the media's opening under it, x: the window lies over it when open
LABEL = (0.0, -0.0205, 0.068, 0.049)            # the label's middle x, y, width, length on the top face
HUB = (0.0, -0.002, 0.0125)                     # the metal hub underneath: x, y, radius
CORNER_HOLES = ((-0.0385, -0.0405), (0.0385, -0.0405))   # write-protect and density windows (x, y), 4 mm squares
PEN = 0.0009                                    # the doodle's pen width


def doodle():
    """The doodle's strokes: [(points (n, 2) in the label's plane, metres from the label's middle, closed)]: a round
    head, two curling horns, eyes (one cocked brow), a wide grin with teeth, two stubby arms waving."""
    cx, cy = -0.012, -0.002                    # the monster sits left of the label's middle
    out = []
    a = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    r = 0.0105 * (1.0 + 0.04 * np.sin(3.0 * a + 0.7))                     # a hand-drawn head, a little lumpy
    out.append((np.stack([cx + 1.08 * r * np.cos(a), cy + 0.92 * r * np.sin(a)], 1), True))
    for s in (-1.0, 1.0):                                                   # horns: out, up, the tips curling in
        t = np.linspace(0.0, 1.0, 9)
        hx = cx + s * (0.0055 + 0.0055 * t - 0.002 * t ** 3)
        hy = cy + 0.0085 + 0.0085 * np.sin(0.5 * math.pi * t)
        out.append((np.stack([hx, hy], 1), False))
        out.append((np.array([[hx[-1], hy[-1]], [cx + s * 0.0040, cy + 0.0093]]), False))   # its inner edge back
    for s in (-1.0, 1.0):                                                   # eyes: small closed loops
        e = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        out.append((np.stack([cx + s * 0.0038 + 0.0011 * np.cos(e), cy + 0.0022 + 0.0014 * np.sin(e)], 1), True))
    out.append((np.array([[cx - 0.0062, cy + 0.0052], [cx - 0.0022, cy + 0.0044]]), False))    # a cocked brow
    g = np.linspace(-1.0, 1.0, 15)                                                            # the grin
    out.append((np.stack([cx + 0.0068 * g, cy - 0.0030 - 0.0042 * (1.0 - g ** 2) + 0.0010 * g], 1), False))
    out.append((np.array([[cx - 0.0068, cy - 0.0040], [cx + 0.0068, cy - 0.0020]]), False))    # its top lip
    for u in (-0.4, 0.0, 0.4):                                                                # three teeth
        x = cx + 0.0068 * u
        y0 = cy - 0.0030 + 0.0010 * u
        out.append((np.array([[x, y0], [x + 0.0004, y0 - 0.0022]]), False))
    for s in (-1.0, 1.0):                                                   # stubby arms, waving
        out.append((np.array([[cx + s * 0.0108, cy - 0.0030], [cx + s * 0.0150, cy + 0.0010],
                              [cx + s * 0.0162, cy + 0.0045]]), False))
    return out


DEFAULTS = {"shutter": False, "doodle": True, "step": 12.0, "step_from": 0.0}
ROLES = {"body": "iris", "label": "surface", "metal": "muted:overlay:0.35", "ink": "text", "hub": "overlay:text:0.35",
         "media": "text:gold:0.3"}
ROLE_DOCS = {"body": "the shell", "label": "the label", "metal": "the metal shutter", "ink": "the doodle's pen",
             "hub": "the hub and the corner windows' insides", "media": "the media under the shutter's window"}
MATS = tuple(ROLES)
MI = {k: i for i, k in enumerate(MATS)}

# ------------------------------------------------------------------------------------------- the box of disks
BOX = (0.33, 0.20, 0.118)                       # a shoebox: length (x), width (y), height
BOX_WALL = 0.003
LID = (0.338, 0.208, 0.036)                     # the lid over it: length, width, its skirt's depth
LID_UP = (0.0, 0.07, 0.16, -32.0)               # the lid lifted (lid = 1): moved x, y (back), z, tipped about x (deg)
COLUMNS = (-0.105, 0.0, 0.105)                  # the disks stand in three columns across the box (x), each a row
ROW_SPAN = 0.16                                 # front to back (y), labels toward the front (-y), the shutter's edge on
ROW_LEAN = 10.0                                 # the floor, each leaning back this many degrees, as a row does
BOX_DEFAULTS = {"count": 24, "pick": 9, "lid": [], "rise": [], "gone": False, "step": 12.0, "step_from": 0.0}
BOX_ROLES = {"box": "gold:base:0.62", "cover": "gold:base:0.55", "inside": "gold:text:0.25",
             "disks": ["pine:base:0.25", "muted", "foam:base:0.2", "rose:base:0.2", "subtle", "gold:base:0.3"],
             "label": "surface", "metal": "muted:overlay:0.35", "ink": "text", "hub": "overlay:text:0.35",
             "media": "text:gold:0.3", "body": "iris"}
BOX_ROLE_DOCS = {"box": "the shoebox", "cover": "its lid", "inside": "inside it", "disks": "the row's shells, in turn",
                 "label": "every label", "metal": "every shutter", "ink": "the named disk's doodle",
                 "hub": "the hubs", "media": "the media", "body": "the named disk's shell (the coloured one)"}
BOX_MATS = ("box", "cover", "inside", "label", "metal", "ink", "hub", "media", "body") + \
    tuple(f"disks{i}" for i in range(len(BOX_ROLES["disks"])))
BOX_MI = {k: i for i, k in enumerate(BOX_MATS)}


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise DiskError(f"floppy_disk: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def windows(v, what, err=DiskError):
    """True (always), False (never) or [[from, to], ...] clip seconds."""
    if isinstance(v, bool):
        return v
    if not isinstance(v, (list, tuple)) or any(not isinstance(w, (list, tuple)) or len(w) != 2 for w in v):
        raise err(f"{what} = {v!r}: true, false or [[from, to], ...]")
    out = []
    for a, b in v:
        for x in (a, b):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise err(f"{what} = {v!r}: clip seconds")
        if b <= a:
            raise err(f"{what} = {v!r}: each window's `to` after its `from`")
        out.append((float(a), float(b)))
    return out


def options(slots):
    s = dict(slots or {})
    bad = sorted(set(s) - set(DEFAULTS) - set(ROLES) - set(PL.PALETTES["rose-pine-dawn"]))
    if bad:
        raise DiskError(f"floppy_disk: unknown {bad}; known {sorted(set(DEFAULTS) | set(ROLES))}")
    g = lambda k: s.get(k, DEFAULTS[k])
    if not isinstance(g("doodle"), bool):
        raise DiskError(f"floppy_disk: doodle = {g('doodle')!r}: true or false")
    return {"shutter": windows(g("shutter"), "floppy_disk: shutter"), "doodle": g("doodle"),
            "step": _num(g("step"), "step", 0.0, 240.0), "step_from": _num(g("step_from"), "step_from")}


def snap(O, t):
    if O["step"] <= 0.0:
        return float(t)
    return O["step_from"] + math.floor((float(t) - O["step_from"]) * O["step"] + 2e-3) / O["step"]


def opened(O, times):
    """The shutter's slide (0 shut .. 1 open) per time: open from the step that holds a window's `from` to the one
    that holds its `to` (a step at least)."""
    t = np.asarray(times, float)
    w = O["shutter"]
    if w is True:
        return np.ones(len(t))
    m = np.zeros(len(t), bool)
    one = 1.0 / O["step"] if O["step"] > 0.0 else 1.0 / 12.0
    for a, b in w or ():
        a0 = snap(O, a)
        b0 = max(snap(O, b), a0 + one)
        m |= (t >= a0 - 1e-6) & (t < b0 - 1e-6)
    return m.astype(float)


def outline(n_corner=6):
    """The shell's outline (CCW, (n, 2)): a rounded rectangle with the (+x, +y) corner cut."""
    w, h = SIZE[0] / 2, SIZE[1] / 2
    r, c = R_CORNER, CHAMFER
    pts = []

    def arc(cx, cy, a0, a1):
        for a in np.linspace(a0, a1, n_corner):
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    arc(-w + r, -h + r, math.pi, 1.5 * math.pi)
    arc(w - r, -h + r, 1.5 * math.pi, 2.0 * math.pi)
    pts += [(w, h - c), (w - c, h)]
    arc(-w + r, h - r, 0.5 * math.pi, math.pi)
    return np.array(pts)


def anchors():
    w, L, th = SIZE
    return {"thumb": ([0.0, -0.036, th / 2], [0.0, 0.0, 1.0]), "finger": ([0.0, -0.036, -th / 2], [0.0, 0.0, -1.0]),
            "lead": ([0.0, L / 2, 0.0], [0.0, 1.0, 0.0]), "trail": ([0.0, -L / 2, 0.0], [0.0, -1.0, 0.0]),
            "label": ([LABEL[0], LABEL[1], th / 2], [0.0, 0.0, 1.0])}


def grip():
    w, L, th = SIZE
    return {"name": "edge", "type": "pinch", "width": th, "span": 0.02, "length": 0.03,
            "center": [0.0, round(-L / 2 + 0.01, 5), 0.0], "axis": [1.0, 0.0, 0.0], "normal": [0.0, -1.0, 0.0]}


def objects(name):
    return {"body": f"{name}_body", "shutter": f"{name}_shutter", "label": f"{name}_label"}


def card(name, O, roles):
    w, L, th = SIZE
    lo, hi = [-w / 2 - SHUTTER_OPEN, -L / 2, -th / 2 - 0.0005], [w / 2, L / 2, th / 2 + 0.0005]
    A = anchors()
    return {"size": [round(b - a, 5) for a, b in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": lo, "max": hi}, "layers": [], "colliders": [], "slots": dict(roles),
            "use": {"anchor": [{"name": k, "point": p, "dir": d} for k, (p, d) in A.items()],
                    "look": [{"name": "label", "point": A["label"][0]}], "grip": [grip()]},
            "disk": {"objects": objects(name), "shutter": O["shutter"]}}


# ------------------------------------------------------------------------------------------------- the box of disks
def _box_num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise BoxError(f"disk_box: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _keys(v, what, lo, hi):
    if not isinstance(v, (list, tuple)) or any(not isinstance(k, (list, tuple)) or len(k) != 2 for k in v):
        raise BoxError(f"disk_box: {what} = {v!r}: [[t, value], ...] clip seconds rising")
    out = [(_box_num(t, what), _box_num(x, what, lo, hi)) for t, x in v]
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise BoxError(f"disk_box: {what} = {v!r}: the seconds rising")
    return out


def box_options(slots):
    s = dict(slots or {})
    known = set(BOX_DEFAULTS) | set(BOX_ROLES)
    bad = sorted(set(s) - known - set(PL.PALETTES["rose-pine-dawn"]))
    if bad:
        raise BoxError(f"disk_box: unknown {bad}; known {sorted(known)}")
    g = lambda k: s.get(k, BOX_DEFAULTS[k])
    n = int(_box_num(g("count"), "count", 1, 36))
    if float(g("count")) != n:
        raise BoxError(f"disk_box: count = {g('count')!r}: a whole number 1 .. 36")
    pick = g("pick")
    if pick is not False:
        pick = int(_box_num(pick, "pick", 0, n - 1))
        if float(g("pick")) != pick:
            raise BoxError(f"disk_box: pick = {g('pick')!r}: a whole number 0 .. {n - 1} or false")
    gone = g("gone")
    if gone is not False:
        gone = _box_num(gone, "gone")
    disks = s.get("disks", BOX_ROLES["disks"])
    if not isinstance(disks, (list, tuple)) or not disks:
        raise BoxError(f"disk_box: disks = {disks!r}: a list of colours")
    return {"count": n, "pick": pick, "lid": _keys(g("lid"), "lid", 0.0, 1.0),
            "rise": _keys(g("rise"), "rise", 0.0, 0.3), "gone": gone,
            "step": _box_num(g("step"), "step", 0.0, 240.0), "step_from": _box_num(g("step_from"), "step_from")}


def _held(O, keys, times):
    """`keys` [[t, v], ...] read at each time's step start (linear between keys, held before the first and after the
    last): the value ON the step that holds a key's second is that key's."""
    t = np.asarray(times, float)
    if not keys:
        return np.zeros(len(t))
    ts = np.array([snap(O, k[0]) for k in keys])
    vs = np.array([k[1] for k in keys])
    return np.interp(t, ts, vs)


def lid_up(O, times):
    return _held(O, O["lid"], times)


def risen(O, times):
    return _held(O, O["rise"], times)


def taken(O, times):
    t = np.asarray(times, float)
    if O["gone"] is False:
        return np.zeros(len(t))
    return (t >= snap(O, O["gone"]) - 1e-6).astype(float)


STAND = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])   # a disk standing: label -y, lead down


def disk_at(i, count):
    """(R, t): disk i's frame (floppy_disk's: label +z, lead +y) standing in the box: column i // per (per = the count
    over the three columns, rounded up) from -x, row i % per from the front; its label toward the front (-y), its
    leading edge on the floor, leaning back (its top toward +y) by ROW_LEAN."""
    per = -(-count // len(COLUMNS))
    c, r = divmod(i, per)
    a = math.radians(ROW_LEAN)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), math.sin(a)], [0.0, -math.sin(a), math.cos(a)]])
    R = Rx @ STAND
    h = SIZE[1] / 2
    pitch = ROW_SPAN / max(per, 1)
    y = -ROW_SPAN / 2 + 0.006 + (r + 0.5) * pitch
    return R, np.array([COLUMNS[c], y + h * math.sin(a), BOX_WALL + h * math.cos(a) + 0.0003])


def box_anchors(O):
    out = {"lid": ([0.0, 0.0, BOX[2] + 0.002], [0.0, 0.0, 1.0]),
           "side_l": ([-BOX[0] / 2 - 0.004, 0.0, BOX[2] * 0.55], [-1.0, 0.0, 0.0]),
           "side_r": ([BOX[0] / 2 + 0.004, 0.0, BOX[2] * 0.55], [1.0, 0.0, 0.0]),
           "front": ([0.0, -BOX[1] / 2 - 0.004, BOX[2] * 0.55], [0.0, -1.0, 0.0])}
    if O["pick"] is not False:
        R, t = disk_at(O["pick"], O["count"])
        out["pick"] = (R @ np.array([0.0, -SIZE[1] / 2, 0.0]) + t, R @ np.array([0.0, -1.0, 0.0]))
        out["pick_label"] = (R @ np.array([LABEL[0], LABEL[1], SIZE[2] / 2]) + t, R @ np.array([0.0, 0.0, 1.0]))
    return {k: ([round(float(x), 5) for x in p], [round(float(x), 5) for x in d]) for k, (p, d) in out.items()}


def box_objects(name):
    return {"box": f"{name}_box", "lid": f"{name}_lid", "disks": f"{name}_disks", "pick": f"{name}_pick"}


def box_card(name, O, roles):
    lo, hi = [-LID[0] / 2, -LID[1] / 2, 0.0], [LID[0] / 2, LID[1] / 2, BOX[2] + 0.002]
    A = box_anchors(O)
    return {"size": [round(b - a, 5) for a, b in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": lo, "max": hi}, "layers": [], "colliders": [],
            "slots": {k: v for k, v in roles.items() if k != "disks"},
            "use": {"anchor": [{"name": k, "point": p, "dir": d} for k, (p, d) in A.items()],
                    "look": [{"name": k, "point": A[k][0]} for k in ("lid", "pick") if k in A],
                    "rest": [{"name": "top", "type": "plane", "center": [0.0, 0.0, BOX[2] + 0.002],
                              "size": [LID[0], LID[1]]}]},
            "diskbox": {"objects": box_objects(name), "pick": O["pick"], "gone": O["gone"]}}
