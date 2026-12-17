"""A beige desktop computer of about 1994 (the library prop `desktop_computer`, docs/design.md: the library table),
bpy-free: the options, the layout, the motion and the card (meshes: mkmmd/blender/library/props/desktop_computer_parts.py).

A flat desktop case on the desk, its origin the middle of its underside, its front toward -Y; on it a 14-inch picture
tube monitor on a tilt-and-swivel foot (its gently curved glass face its own object, `<name>_screen`, in a key colour
a clip is keyed into, a small power light on the bezel's chin); on the case's front a 3.5-inch drive (its slot, an
eject button, a light that blinks on keys), a blank 5.25-inch bay, a power button that goes in on a key, its light,
and vents; at the back a card's telephone socket (for the wire); in front of it a 101-key keyboard on a coiled cable,
every cap blank, a key going down for a step on a key. No letters, no digits, no maker's shape anywhere.

All of it is held on `step` poses a second from `step_from` (a key goes down ON the step that holds its moment)."""
import math

import numpy as np

from . import floppy_disk as FD
from . import palette as PL


class ComputerError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------- the case
CASE = (0.42, 0.40, 0.14)                       # width, depth, height (its feet included)
FRONT = -0.206                                  # the front panel's face (the case's sheet ends at -0.20)
BACK = 0.20
FEET = 0.008
POWER = (-0.16, 0.068)                          # the power button's middle (x, z) on the front, a rounded square
POWER_SIZE = 0.022
POWER_TRAVEL = 0.004                            # how far it goes in on a key
POWER_LIGHT = (-0.16, 0.104)
VENTS = (-0.118, -0.022, 0.034, 0.108, 6)       # x0, x1, z0, z1, slots: the front grille's thin horizontal slots
VENT_H = 0.0016                                 # a slot's height: thin, so a pencil draws it as one stroke from afar
BAY = (0.118, 0.106, 0.146, 0.041)              # the blank 5.25-inch bay cover: x, z, width, height
DRIVE = (0.118, 0.053, 0.102, 0.026)            # the 3.5-inch drive's bezel: x, z, width, height
SLOT = (0.112, 0.0575, 0.094, 0.0045)           # its slot's mouth: x, z, width, height
DRIVE_LIGHT = (0.079, 0.0455)
EJECT = (0.155, 0.0455, 0.013, 0.0055)          # the eject button: x, z, width, height
EJECT_OUT = 0.003                               # how far it pops out when a disk clicks home
PHONE = (-0.12, 0.05)                           # the modem card's telephone socket on the back (x, z)
DISK_HOME = FD.SIZE[1] / 2 + 0.004              # a disk home: its middle this far in from the front's face
DISK_CLICK = 0.008                              # the last of its way in, done in one step (the click)
DISK_START = 0.038                              # how far its leading edge is in when the drive takes it (`insert`'s from)

# ------------------------------------------------------------------------------------------------------- the monitor
FOOT = (0.0, 0.015, 0.105, 0.025)               # the tilt-and-swivel foot: x, y, radius, height (on the case's top)
PIVOT = (0.0, 0.015, CASE[2] + FOOT[3])         # the monitor turns about this point (tilt about X, swivel about Z)
BEZEL = (0.36, 0.345, -0.175, CASE[2] + 0.03)   # width, height, the bezel's front y, its bottom z (at tilt 0)
HOOD = (0.27, 0.25, 0.205)                      # the tube's housing at its back: width, height, its back y
SCREEN = (0.272, 0.204)                         # the glass face seen from the front: width, height (4:3)
SCREEN_Z = 0.352                                # its middle's height at tilt 0
SCREEN_Y = -0.172                               # its middle's front (the glass's crown, 3 mm behind the bezel's face)
SCREEN_R = 1.1                                  # the face's sphere: a gentle curve (13 mm deep at its corners)
MON_LIGHT = (0.118, 0.187)                      # the monitor's power light and button on the chin (x, z)
MON_BUTTON = (0.145, 0.187)

# ------------------------------------------------------------------------------------------------------ the keyboard
U = 0.01905                                     # a key's pitch
KBD = (0.46, 0.19)                              # width, depth
KBD_AT = (0.0, -0.36, 0.0)                      # its middle on the desk (x, y) and its yaw, by default
SLOPE = 6.0                                     # degrees: the key field rises toward the back
FLOOR0 = 0.019                                  # the key well's floor at the field's front edge (y = -KBD[1] / 2)
CAP_H = 0.0085                                  # a cap's height over its skirt's bottom
CAP_LIFT = 0.0035                               # its skirt's bottom over the well's floor
TRAVEL = 0.0035                                 # a key's way down
LIVE = ("up", "down", "left", "right", "ctrl_l", "mod_l", "alt_l", "space", "shift_l")
DARK = {"esc", "tab", "caps", "shift_l", "shift_r", "ctrl_l", "mod_l", "alt_l", "alt_r", "mod_r", "menu", "ctrl_r",
        "back", "enter", "up", "down", "left", "right", "ins", "home", "pgup", "del", "end", "pgdn", "prt", "scr",
        "pause", "num", "kp_div", "kp_mul", "kp_sub", "kp_add", "kp_enter"}


def _row(names_widths, x0, row):
    out, x = [], x0
    for nm, w in names_widths:
        if nm is not None:
            out.append((nm, x + 0.5 * w, row, w, 1.0))
        x += w
    return out


def key_layout():
    """[(name, column middle, row middle, width, height)] in key units: x from the field's left edge, row 0 the space
    bar's (rows grow away from the typist; the function row is row 5.5). A 1994 layout: the main block, the six keys
    and the arrows, the number pad."""
    k = []
    f = [("esc", 1)] + [(None, 1)] + [(f"f{i}", 1) for i in range(1, 5)] + [(None, 0.5)] + \
        [(f"f{i}", 1) for i in range(5, 9)] + [(None, 0.5)] + [(f"f{i}", 1) for i in range(9, 13)]
    k += _row(f, 0.0, 5.5)
    k += _row([(f"n{i}", 1) for i in range(13)] + [("back", 2)], 0.0, 4)
    k += _row([("tab", 1.5)] + [(f"q{i}", 1) for i in range(12)] + [("bslash", 1.5)], 0.0, 3)
    k += _row([("caps", 1.75)] + [(f"a{i}", 1) for i in range(11)] + [("enter", 2.25)], 0.0, 2)
    k += _row([("shift_l", 2.25)] + [(f"z{i}", 1) for i in range(10)] + [("shift_r", 2.75)], 0.0, 1)
    k += _row([("ctrl_l", 1.25), ("mod_l", 1.25), ("alt_l", 1.25), ("space", 6.25), ("alt_r", 1.25), ("mod_r", 1.25),
               ("menu", 1.25), ("ctrl_r", 1.25)], 0.0, 0)
    n0 = 15.25
    k += _row([("prt", 1), ("scr", 1), ("pause", 1)], n0, 5.5)
    k += _row([("ins", 1), ("home", 1), ("pgup", 1)], n0, 4)
    k += _row([("del", 1), ("end", 1), ("pgdn", 1)], n0, 3)
    k += _row([(None, 1), ("up", 1)], n0, 1)
    k += _row([("left", 1), ("down", 1), ("right", 1)], n0, 0)
    p0 = 18.5
    k += _row([("num", 1), ("kp_div", 1), ("kp_mul", 1), ("kp_sub", 1)], p0, 4)
    k += _row([(f"kp{i}", 1) for i in (7, 8, 9)], p0, 3)
    k += _row([(f"kp{i}", 1) for i in (4, 5, 6)], p0, 2)
    k += _row([(f"kp{i}", 1) for i in (1, 2, 3)], p0, 1)
    k += _row([("kp0", 2), ("kp_dot", 1)], p0, 0)
    k.append(("kp_add", p0 + 3.5, 2.5, 1.0, 2.0))
    k.append(("kp_enter", p0 + 3.5, 0.5, 1.0, 2.0))
    return k


FIELD_W = 22.5                                  # the field's width in keys
FIELD_Y0 = -KBD[1] / 2 + 0.024                  # the space row's near edge, keyboard frame


def key_frame():
    """{name: (x, y, w, h)} metres in the keyboard's flat field: x across from the keyboard's middle, y along the slope
    from the keyboard's middle (before the slope), w and h a cap's footprint pitch."""
    out = {}
    for nm, cx, r, w, h in key_layout():
        out[nm] = ((cx - 0.5 * FIELD_W) * U, FIELD_Y0 + (r + 0.5) * U, w * U, h * U)
    return out


KEYS = key_frame()
for _n in LIVE:
    assert _n in KEYS


def key_tiles():
    """{name: 0..3}: which of four materials a cap takes, by its row's and its place in the row's parity, so that no two
    caps side by side or one behind the other share one: a line drawing outlines every cap (a material's edge is a line)
    and a cut-out cuts each cap on its own."""
    rows = {}
    for nm, cx, r, w, h in key_layout():                # a tall cap belongs to its lower row
        rows.setdefault(int(math.floor(r - 0.5 * (h - 1.0))), []).append((cx, nm))
    out = {}
    for r, caps in rows.items():
        for i, (_, nm) in enumerate(sorted(caps)):
            out[nm] = 2 * (r % 2) + i % 2
    return out


TILES = key_tiles()


def floor_z(y):
    """The key well's floor under a point y of the keyboard frame (its rise toward the back)."""
    return FLOOR0 + (np.asarray(y, float) + KBD[1] / 2) * math.tan(math.radians(SLOPE))


def key_rest(nm):
    """(the cap's skirt middle, the key's up) in the keyboard frame: the cap stands on the sloping floor, square to it."""
    x, y, _, _ = KEYS[nm]
    a = math.radians(SLOPE)
    up = np.array([0.0, -math.sin(a), math.cos(a)])
    base = np.array([x, y, float(floor_z(y))]) + CAP_LIFT * up
    return base, up


def key_top(nm):
    base, up = key_rest(nm)
    return base + CAP_H * up, up


# ----------------------------------------------------------------------------------------------------------- options
DEFAULTS = {"on": True, "power": [], "press": [], "hold": {}, "drive": False, "insert": False, "tilt": 0.0,
            "swivel": 0.0, "keyboard": list(KBD_AT), "step": 12.0, "step_from": 0.0}
ROLES = {"case": "overlay:gold:0.14", "panel": "overlay:gold:0.08", "trim": "overlay:subtle:0.22",
         "vent": "text:overlay:0.45", "slot": "text:overlay:0.3", "bezel": "overlay:gold:0.1",
         "glass": "text:iris:0.25", "screen": "#20c84a", "keys": "overlay:gold:0.05", "keys_dark": "overlay:subtle:0.3",
         "light": "foam:pine:0.3", "drive_light": "gold", "light_off": "overlay:text:0.35", "cable": "overlay:subtle:0.35",
         "foot": "overlay:text:0.25", "disk": "iris", "disk_label": "surface", "disk_shutter": "muted:overlay:0.35",
         "disk_ink": "text", "disk_hub": "overlay:text:0.35", "disk_media": "text:gold:0.3"}
ROLE_DOCS = {"case": "the case's cover and the monitor's housing (the beige)", "panel": "the case's front panel",
             "trim": "the bay cover, the drive's bezel, the buttons", "vent": "inside the vents",
             "slot": "inside the drive's slot and the socket", "bezel": "the monitor's bezel and foot",
             "glass": "the screen while it is off", "screen": "the screen while it is on: the key colour a clip is keyed into",
             "keys": "the letter keys' caps", "keys_dark": "the modifier keys, the arrows and the side keys",
             "light": "a power light lit", "drive_light": "the drive's light lit", "light_off": "a light out",
             "cable": "the keyboard's coiled cable", "foot": "the rubber feet", "disk": "the disk in the drive (`insert`)",
             "disk_label": "its label", "disk_shutter": "its shutter", "disk_ink": "its doodle",
             "disk_hub": "its hub", "disk_media": "its media under the shutter"}
KEY_MATS = tuple(f"{k}_{i}" for k in ("keys", "keys_dark") for i in (1, 2, 3))   # the caps' other three materials
MATS = tuple(ROLES) + KEY_MATS
MI = {k: i for i, k in enumerate(MATS)}
DISK_ROLES = {"body": "disk", "label": "disk_label", "metal": "disk_shutter", "ink": "disk_ink", "hub": "disk_hub",
              "media": "disk_media"}


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ComputerError(f"desktop_computer: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _windows(v, what):
    """True (always), False (never) or [[from, to], ...] clip seconds."""
    if isinstance(v, bool):
        return v
    if not isinstance(v, (list, tuple)) or any(not isinstance(w, (list, tuple)) or len(w) != 2 for w in v):
        raise ComputerError(f"desktop_computer: {what} = {v!r}: true, false or [[from, to], ...]")
    out = [(_num(a, what), _num(b, what)) for a, b in v]
    if any(b <= a for a, b in out):
        raise ComputerError(f"desktop_computer: {what} = {v!r}: each window's `to` after its `from`")
    return out


def options(slots):
    s = dict(slots or {})
    bad = sorted(set(s) - set(DEFAULTS) - set(ROLES) - set(PL.PALETTES["rose-pine-dawn"]))
    if bad:
        raise ComputerError(f"desktop_computer: unknown {bad}; known {sorted(set(DEFAULTS) | set(ROLES))}")
    g = lambda k: s.get(k, DEFAULTS[k])
    step = _num(g("step"), "step", 0.0, 240.0)
    on = g("on")
    if not isinstance(on, bool):
        on = _num(on, "on")
    power = g("power")
    power = [power] if isinstance(power, (int, float)) and not isinstance(power, bool) else power
    if not isinstance(power, (list, tuple)):
        raise ComputerError(f"desktop_computer: power = {power!r}: a clip second or a list of them")
    press = g("press")
    if not isinstance(press, (list, tuple)):
        raise ComputerError(f"desktop_computer: press = {press!r}: [[t, key], [t, key, hold], ...]")
    taps = []
    for p in press:
        if not isinstance(p, (list, tuple)) or len(p) not in (2, 3) or p[1] not in LIVE:
            raise ComputerError(f"desktop_computer: press entry {p!r}: [t, key] or [t, key, hold seconds], key one of "
                                f"{list(LIVE)}")
        taps.append((_num(p[0], "press"), p[1], _num(p[2], "press hold", 0.0) if len(p) == 3 else 0.0))
    hold = g("hold")
    if not isinstance(hold, dict) or any(k not in LIVE for k in hold):
        raise ComputerError(f"desktop_computer: hold = {hold!r}: {{key = [[from, to], ...]}}, keys {list(LIVE)}")
    hold = {k: _windows(v, f"hold.{k}") for k, v in hold.items()}
    ins = g("insert")
    if ins is not False:
        if not isinstance(ins, (list, tuple)) or len(ins) != 2:
            raise ComputerError(f"desktop_computer: insert = {ins!r}: [from, home] clip seconds, or false")
        ins = (_num(ins[0], "insert"), _num(ins[1], "insert"))
        if ins[1] <= ins[0]:
            raise ComputerError(f"desktop_computer: insert = {list(ins)!r}: home after from")
    kb = g("keyboard")
    if not isinstance(kb, (list, tuple)) or len(kb) != 3:
        raise ComputerError(f"desktop_computer: keyboard = {kb!r}: [x, y, yaw degrees] of its middle on the desk")
    return {"on": on, "power": [_num(t, "power") for t in power], "taps": taps, "hold": hold,
            "drive": _windows(g("drive"), "drive"), "insert": ins, "tilt": _num(g("tilt"), "tilt", -15.0, 20.0),
            "swivel": _num(g("swivel"), "swivel", -60.0, 60.0), "keyboard": [_num(v, "keyboard") for v in kb],
            "step": step, "step_from": _num(g("step_from"), "step_from")}


# ------------------------------------------------------------------------------------------------------------ motion
def snap(O, t):
    """The start of the step that holds clip second t (t itself without steps). A time written as its frame's second
    truncated to four decimals (frame 905: 15.0833) is a little under its step's start: it counts as on it."""
    if O["step"] <= 0.0:
        return float(t)
    return O["step_from"] + math.floor((float(t) - O["step_from"]) * O["step"] + 2e-3) / O["step"]


def _one(O):
    return 1.0 / O["step"] if O["step"] > 0.0 else 1.0 / 12.0


def _inside(O, windows, times):
    """Whether each time lies inside one of the windows, their ends moved to the starts of the steps that hold them and
    each at least a step long (so a tap shorter than a step still shows for one)."""
    t = np.asarray(times, float)
    if windows is True:
        return np.ones(len(t), bool)
    m = np.zeros(len(t), bool)
    for a, b in windows or ():
        a0 = snap(O, a)
        b0 = max(snap(O, b), a0 + _one(O))
        m |= (t >= a0 - 1e-6) & (t < b0 - 1e-6)
    return m


def down(O, key, times):
    """1.0 where `key` is down at each time (a tap: the step that holds it, or its hold), else 0.0."""
    w = [(t, t + h) for t, k, h in O["taps"] if k == key] + list(O["hold"].get(key) or [])
    return _inside(O, w, times).astype(float)


def pressed(O):
    """The live keys some `press` or `hold` takes down."""
    return [k for k in LIVE if any(k == p[1] for p in O["taps"]) or O["hold"].get(k)]


def power_in(O, times):
    return _inside(O, [(t, t) for t in O["power"]], times).astype(float)


def screen_on(O, times):
    t = np.asarray(times, float)
    if isinstance(O["on"], bool):
        return np.full(len(t), float(O["on"]))
    return (t >= snap(O, O["on"]) - 1e-6).astype(float)


def drive_lit(O, times):
    return _inside(O, O["drive"], times).astype(float)


def disk_in(O, times):
    """How far the disk's middle is inside the front's face (metres; its leading edge DISK_START in at `insert`'s from,
    DISK_HOME at home), and whether it is there: it slides in at an even speed, held on steps, and the last DISK_CLICK
    goes in the step that holds `home`."""
    t = np.asarray(times, float)
    if O["insert"] is False:
        return np.zeros(len(t)), np.zeros(len(t), bool)
    a, b = snap(O, O["insert"][0]), snap(O, O["insert"][1])
    d0 = DISK_START - FD.SIZE[1] / 2
    u = np.clip((t - a) / max(b - a, 1e-9), 0.0, 1.0)
    d = d0 + u * (DISK_HOME - DISK_CLICK - d0)
    d = np.where(t >= b - 1e-6, DISK_HOME, d)
    return d, t >= a - 1e-6


def eject_out(O, times):
    t = np.asarray(times, float)
    if O["insert"] is False:
        return np.zeros(len(t))
    return (t >= snap(O, O["insert"][1]) - 1e-6).astype(float)


# ------------------------------------------------------------------------------------------------------------- frames
def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def monitor_xf(O):
    """(R, t): the monitor's frame (built upright, facing -Y) into the prop's: tilted about X by `tilt` (its face up for
    a positive tilt) and swivelled about Z by `swivel`, both about PIVOT."""
    R = _rz(O["swivel"]) @ _rx(-O["tilt"])
    p = np.array(PIVOT)
    return R, p - R @ p


def keyboard_xf(O):
    x, y, yaw = O["keyboard"]
    return _rz(yaw), np.array([x, y, 0.0])


def _apply(xf, p):
    R, t = xf
    return R @ np.asarray(p, float) + t


def screen_frame(O):
    """The screen's middle (on the glass's crown), its outward normal and its up, in the prop's frame."""
    R, t = monitor_xf(O)
    return R @ np.array([0.0, SCREEN_Y, SCREEN_Z]) + t, R @ np.array([0.0, -1.0, 0.0]), R @ np.array([0.0, 0.0, 1.0])


def material_roles(roles):
    """{material: colour} of every material: the caps' extra materials take their role's colour."""
    return {k: roles[k.rsplit("_", 1)[0]] if k in KEY_MATS else roles[k] for k in MATS}


def objects(name):
    out = {"case": f"{name}_case", "monitor": f"{name}_monitor", "screen": f"{name}_screen", "glass": f"{name}_glass",
           "keyboard": f"{name}_keyboard", "keys": f"{name}_keys", "cable": f"{name}_cable",
           "power": f"{name}_power", "eject": f"{name}_eject", "disk": f"{name}_disk"}
    for k in ("power", "drive", "monitor"):
        out[f"{k}_light"], out[f"{k}_light_off"] = f"{name}_{k}_light", f"{name}_{k}_light_off"
    for k in LIVE:
        out[f"key_{k}"] = f"{name}_key_{k}"
    return out


def anchors(O):
    """{name: (point, dir)} in the prop's frame."""
    kb = keyboard_xf(O)
    out = {"power": ([POWER[0], FRONT - 0.003, POWER[1]], [0.0, -1.0, 0.0]),
           "power_light": ([POWER_LIGHT[0], FRONT, POWER_LIGHT[1]], [0.0, -1.0, 0.0]),
           "slot": ([SLOT[0], FRONT, SLOT[1]], [0.0, 1.0, 0.0]),
           "slot_home": ([SLOT[0], FRONT + DISK_HOME, SLOT[1]], [0.0, 1.0, 0.0]),
           "drive_light": ([DRIVE_LIGHT[0], FRONT, DRIVE_LIGHT[1]], [0.0, -1.0, 0.0]),
           "eject": ([EJECT[0], FRONT - 0.002, EJECT[1]], [0.0, -1.0, 0.0]),
           "phone": ([PHONE[0], BACK + 0.008, PHONE[1]], [0.0, 1.0, 0.0])}
    c, n, _ = screen_frame(O)
    out["screen"] = (c, n)
    R, t = monitor_xf(O)
    out["monitor_light"] = (R @ np.array([MON_LIGHT[0], BEZEL[2], MON_LIGHT[1]]) + t, R @ np.array([0.0, -1.0, 0.0]))
    for k in LIVE:
        p, up = key_top(k)
        out[f"key_{k}"] = (_apply(kb, p), kb[0] @ up)
    return {k: ([round(float(x), 5) for x in p], [round(float(x), 5) for x in d]) for k, (p, d) in out.items()}


def card(name, O, roles):
    A = anchors(O)
    c, n, up = screen_frame(O)
    kb = keyboard_xf(O)
    corners = [_apply(kb, [sx * KBD[0] / 2, sy * KBD[1] / 2, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
    lo = np.minimum.reduce([np.array([-CASE[0] / 2, FRONT - 0.005, 0.0])] + corners)
    hi = np.maximum.reduce([np.array([CASE[0] / 2, BACK + 0.012, BEZEL[3] + BEZEL[1] + 0.01])] + corners)
    lo, hi = [round(float(v), 5) for v in lo], [round(float(v), 5) for v in hi]
    looks = ["screen", "slot", "power", "key_space", "key_up"]
    return {"size": [round(b - a, 5) for a, b in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": lo, "max": hi}, "layers": [], "colliders": [], "slots": dict(roles),
            "use": {"anchor": [{"name": k, "point": p, "dir": d} for k, (p, d) in A.items()],
                    "look": [{"name": k, "point": A[k][0]} for k in looks],
                    "surface": [{"name": "screen", "center": [round(float(v), 5) for v in c],
                                 "normal": [round(float(v), 5) for v in n], "up": [round(float(v), 5) for v in up],
                                 "size": list(SCREEN)}],
                    "rest": [{"name": "desk", "type": "plane", "center": [0.0, 0.0, 0.0], "size": [0.5, 0.75]}]},
            "computer": {"objects": objects(name), "live": list(LIVE), "on": O["on"], "insert": O["insert"]}}
