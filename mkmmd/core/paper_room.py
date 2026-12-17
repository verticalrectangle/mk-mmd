"""A room box of card whose walls and ceiling come off panel by panel (the library prop `paper_room`, docs/design.md: the
library table), bpy-free: the options, the layout, the drawings of what hangs on the walls (before the scissors:
mkmmd/blender/library/props/paper_room_parts.py cuts them), the motion and the card.

The prop's root is the middle of the floor (z = 0) under the room's x middle; the room runs x from -width/2 to
width/2 and y from `front` to `front + depth`, `height` high. Walls are named as one sees them standing inside facing
the front wall (-Y): `left` is the +X wall, `right` the -X wall, `back` the +Y wall. Each wall is a row of card
panels, numbered left to right as one sees them from inside facing that wall; the ceiling is two flaps hinged on the
side walls' top edges (`ceiling[0]` on the left wall). A panel carries what hangs on it (cut-paper pictures, photos, an
embroidery hoop, a shelf, fairy lights on nails: pictures only, never a letter). Given a time, a panel comes off ON the
step that holds it: it tips outward on its lower edge with a card's wobble and falls out of sight within half a second;
a front panel may be torn off toward the lens instead; a flap swings up and outward and falls away. The floor stays.
Opt-in: a lamp's amber pool on the walls round a point, backdrops round the box for footage, a far cut-paper house
with one lit window. Everything that moves is held on `step` poses a second from `step_from`, as the paper theatre
holds its own."""
import math

import numpy as np

from . import palette as PL


class RoomError(ValueError):
    pass


CARD = 0.012                    # the walls' card
PAPER = 0.002                   # glued papers
FALL = 0.5                      # a panel is out of sight this long after the step that holds its time
STEP_DEFAULT = 12.0
WALLS = ("front", "left", "back", "right")
ITEMS = ("poster", "photo", "photos", "hoop", "shelf", "lights")
PICTURES = ("hills", "moon", "pines", "sun")
DEFAULTS = {"width": 2.6, "depth": 3.0, "height": 2.5, "front": -1.2, "panels": None, "off": None, "dress": None,
            "window": None, "peep": None, "seat": [0.0, 0.2, 0.5], "glow": None, "sky": None, "house": None,
            "door": None, "step": STEP_DEFAULT, "step_from": 0.0, "seed": 1}
PANELS = {"front": 2, "left": 3, "back": 5, "right": 4}
DRESS = {"front": [[], []],
         "left": [["poster"], ["hoop", "photos"], ["lights", "poster"]],
         "back": [["photos"], ["lights"], [], ["poster"], ["shelf"]],
         "right": [["poster"], ["lights", "photo"], ["shelf"], ["hoop"]]}
WINDOW_DEFAULTS = {"panel": 0.68, "opening": [0.5, 0.75], "sill": 0.95, "blind": 0.42}
PEEP_DEFAULTS = {"z": 1.15, "size": [0.5, 0.44], "frame": 0.015, "rings": None}
GLOW_DEFAULTS = {"at": [-1.0, 1.55, 0.85], "radius": 0.95, "on": None, "tops": None}
SKY_DEFAULTS = {"distance": 80.0, "height": 70.0, "below": 200.0, "front": True, "night": True, "box": None}
BOX_DEFAULTS = {"at": None, "half": 2.4, "gone": None}
BOX_SIDES = ("left", "back", "right")    # the box's faces: one behind each of these walls (the front is the lens's)
SINK_MARGIN = 0.05                       # metres a sinking panel keeps from its side's box face
HOUSE_DEFAULTS = {"at": [-5.0, 60.0], "height": 3.4, "window": 2.0, "open": None, "rings": None}
DOOR_DEFAULTS = {"name": "door", "wall": "left", "panel": None, "width": 0.8, "height": 2.0, "at": 0.0, "hinge": "right",
                 "open": None, "swing": 100.0}
DOOR_ROLES = {"leaf": "gold:text:0.5", "knob": "gold:surface:0.3"}      # their materials follow MATS, with a door only
DOOR_ROLE_DOCS = {"leaf": "the door's leaf", "knob": "its knobs"}
ROLES = {"card": "text:iris:0.3", "card2": "text:iris:0.22", "outer": "text", "edge": "overlay:text:0.4",
         "floor": "gold:text:0.62", "floor2": "gold:text:0.72", "flap": "text:iris:0.18", "frame": "overlay:text:0.25",
         "sill": "overlay:text:0.35", "blind": "gold:surface:0.35", "paper": "base", "paper2": "foam:text:0.35",
         "paper3": "pine:text:0.3", "paper4": "iris", "paper5": "rose:gold:0.4", "photo": "surface",
         "photo2": "foam:text:0.2", "hoop": "gold:text:0.45", "cloth": "base", "floss": "foam", "floss2": "gold",
         "shelf": "gold:text:0.5", "book": "pine:text:0.25", "book2": "iris:text:0.2", "nail": "muted",
         "wire": "text", "bulb": "gold:surface:0.45", "tape": "base:gold:0.2", "pool": "gold:surface:0.25",
         "pool2": "gold:text:0.3", "pool3": "gold:text:0.62", "key": "#20c84a", "night": "text:iris:0.12",
         "house_wall": "overlay:text:0.55", "roof": "text:iris:0.35", "lit": "gold:surface:0.3",
         "halo": "gold:text:0.7", "halo2": "text:gold:0.12"}
ROLE_DOCS = {"card": "the walls' inside", "card2": "every other panel's inside (the panels read apart)",
             "outer": "the walls' and flaps' outside", "edge": "the card's cut edge", "floor": "the floor",
             "floor2": "the floor's board strips", "flap": "the ceiling flaps' inside",
             "frame": "the windows' frames", "sill": "the window sill", "blind": "the back window's blind",
             "paper": "pictures' ground paper", "paper2": "pictures' second paper", "paper3": "pictures' third paper",
             "paper4": "pictures' fourth paper", "paper5": "pictures' sun and warm pieces", "photo": "photos' border",
             "photo2": "photos' print", "hoop": "the embroidery hoop's wood", "cloth": "the hoop's cloth",
             "floss": "the hoop's stitched flower", "floss2": "its middle", "shelf": "the shelf and its brackets",
             "book": "books", "book2": "every other book", "nail": "the fairy lights' nails",
             "wire": "the fairy lights' wire", "bulb": "the fairy lights' bulbs (lit)", "tape": "the tape on pictures",
             "pool": "the lamp's pool, middle", "pool2": "the pool's second ring", "pool3": "the pool's outer ring",
             "key": "the backdrops round the box (a key colour footage replaces)", "night": "the backdrop before the front",
             "house_wall": "the far house's walls", "roof": "its roof and chimney", "lit": "its lit window",
             "halo": "the inner band of light round a window seen from outside", "halo2": "the outer band"}
MATS = tuple(ROLES)
MI = {k: i for i, k in enumerate(MATS)}


# ===================================================================================================================
# options
# ===================================================================================================================
def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise RoomError(f"paper_room: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _vec(v, n, what):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise RoomError(f"paper_room: {what} = {v!r}: {n} numbers")
    return [_num(x, what) for x in v]


def _table(v, defaults, what):
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict):
        raise RoomError(f"paper_room: {what} = {v!r}: true or a table")
    bad = sorted(set(v) - set(defaults))
    if bad:
        raise RoomError(f"paper_room: {what}: unknown {bad}; known {sorted(defaults)}")
    return {**defaults, **v}


def _off(v, counts):
    """{wall: [entry, ...]} for the four walls and `ceiling`, an entry None (stays), a clip second or {t, tear, crack,
    sweep}."""
    v = {} if v is None else v
    if not isinstance(v, dict):
        raise RoomError(f"paper_room: off = {v!r}: a table of walls")
    want = {**counts, "ceiling": 2}
    bad = sorted(set(v) - set(want))
    if bad:
        raise RoomError(f"paper_room: off: unknown walls {bad}; known {sorted(want)}")
    out = {}
    for w, n in want.items():
        e = v.get(w, [None] * n)
        if not isinstance(e, (list, tuple)) or len(e) != n:
            raise RoomError(f"paper_room: off.{w}: {n} entries (a time, {{t, tear}} or nothing), one a panel")
        row = []
        for k, x in enumerate(e):
            if x is None or x is False:
                row.append(None)
                continue
            x = {"t": x} if not isinstance(x, dict) else dict(x)
            unknown = sorted(set(x) - {"t", "tear", "crack", "sweep", "across"})
            if unknown or "t" not in x:
                raise RoomError(f"paper_room: off.{w}[{k}] = {x!r}: a clip second or {{t, tear, crack, sweep, across}}")
            tear = x.get("tear", False)
            if not isinstance(tear, bool):
                raise RoomError(f"paper_room: off.{w}[{k}].tear = {tear!r}: true or false")
            if tear and w != "front":
                raise RoomError(f"paper_room: off.{w}[{k}]: only a front panel is torn toward the lens")
            if not tear and set(x) & {"crack", "sweep", "across"}:
                raise RoomError(f"paper_room: off.{w}[{k}]: `crack`, `sweep` and `across` belong to a torn panel "
                                f"(tear = true)")
            crack = x.get("crack", True)
            if not isinstance(crack, bool):
                raise RoomError(f"paper_room: off.{w}[{k}].crack = {crack!r}: true or false")
            row.append({"t": _num(x["t"], f"off.{w}[{k}].t"), "tear": tear, "crack": crack,
                        "sweep": _num(x.get("sweep", SWEEP), f"off.{w}[{k}].sweep", 0.0, 0.5),
                        "across": _num(x.get("across", ACROSS), f"off.{w}[{k}].across", -1.0, 2.0)})
        out[w] = row
    return out


def _dress(v, counts):
    v = {} if v is None else v
    if not isinstance(v, dict) or sorted(set(v) - set(WALLS)):
        raise RoomError(f"paper_room: dress = {v!r}: a table of walls {list(WALLS)}")
    out = {}
    for w in WALLS:
        rows = v.get(w)
        if rows is None:
            rows = DRESS[w] if counts[w] == PANELS[w] else [[] for _ in range(counts[w])]
        if not isinstance(rows, (list, tuple)) or len(rows) != counts[w]:
            raise RoomError(f"paper_room: dress.{w}: {counts[w]} lists of {list(ITEMS)}, one a panel")
        for k, r in enumerate(rows):
            if not isinstance(r, (list, tuple)) or any(i not in ITEMS for i in r):
                raise RoomError(f"paper_room: dress.{w}: {r!r}: a list of {list(ITEMS)}")
            if w == "back" and k == counts["back"] // 2 and r:
                raise RoomError(f"paper_room: dress.back[{k}] = {r!r}: the window panel carries nothing but its window")
        out[w] = [list(r) for r in rows]
    return out


def _doors(v, O):
    """The doors (a table or a list of them; none without): each its `name` (its object `<room>_<name>`, its anchor),
    its wall, its panel (default a side wall's front-most, the back's last: never the window's), its opening's width
    and height, its middle's offset along the panel, the hinge's side as seen from inside, the openness keys and the
    swing at full openness (degrees, inward)."""
    if v is None:
        return []
    out = []
    for d in (v if isinstance(v, (list, tuple)) else [v]):
        d = _door(d, O)
        if any(e["name"] == d["name"] or (e["wall"], e["panel"]) == (d["wall"], d["panel"]) for e in out):
            raise RoomError(f"paper_room: door {d['name']!r}: a name and a panel of its own")
        out.append(d)
    return out


def _door(v, O):
    d = _table(v, DOOR_DEFAULTS, "door")
    if not isinstance(d["name"], str) or not d["name"].isidentifier():
        raise RoomError(f"paper_room: door.name = {d['name']!r}: a plain name (letters, digits, _)")
    if d["wall"] not in WALLS:
        raise RoomError(f"paper_room: door.wall = {d['wall']!r}: one of {list(WALLS)}")
    n = O["panels"][d["wall"]]
    first = {"front": 0, "left": n - 1, "right": 0, "back": n - 1}[d["wall"]]
    k = first if d["panel"] is None else d["panel"]
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < n or (d["wall"] == "back" and k == n // 2):
        raise RoomError(f"paper_room: door.panel = {k!r}: a panel of the {d['wall']} wall, 0 to {n - 1}, not the "
                        f"window's")
    d["panel"] = k
    if d["hinge"] not in ("left", "right"):
        raise RoomError(f"paper_room: door.hinge = {d['hinge']!r}: \"left\" or \"right\" as seen from inside")
    d["width"] = _num(d["width"], "door.width", 0.2, 3.0)
    d["height"] = _num(d["height"], "door.height", 0.3, O["height"] - 0.1)
    d["at"] = _num(d["at"], "door.at")
    d["swing"] = _num(d["swing"], "door.swing", 0.0, 170.0)
    pw = widths(O, d["wall"])[k]
    if abs(d["at"]) + 0.5 * d["width"] > 0.5 * pw - 0.05:
        raise RoomError(f"paper_room: door: {d['width']:g} m wide at {d['at']:g} does not fit its panel ({pw:.2f} m) "
                        f"with 5 cm of card either side")
    keys = d["open"] or []
    if not isinstance(keys, (list, tuple)) or any(not isinstance(q, (list, tuple)) or len(q) != 2 for q in keys):
        raise RoomError(f"paper_room: door.open = {d['open']!r}: [[t, openness 0..1], ...]")
    d["open"] = sorted((_num(t, "door.open t"), _num(x, "door.open openness", 0.0, 1.0)) for t, x in keys)
    return d


def options(slots):
    s = dict(slots or {})
    known = set(DEFAULTS) | set(ROLES) | set(DOOR_ROLES)
    bad = sorted(set(s) - known - set(PL.PALETTES["rose-pine-dawn"]))     # the build hands the palette's slots in too
    if bad:
        raise RoomError(f"paper_room: unknown {bad}; known {sorted(known)}")
    g = lambda k: s.get(k, DEFAULTS[k])
    counts = dict(PANELS)
    p = g("panels")
    if p is not None:
        if not isinstance(p, dict) or sorted(set(p) - set(WALLS)):
            raise RoomError(f"paper_room: panels = {p!r}: a table of walls {list(WALLS)}")
        for w, n in p.items():
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 12:
                raise RoomError(f"paper_room: panels.{w} = {n!r}: a whole number of panels, 1 to 12")
            counts[w] = n
    if counts["back"] % 2 == 0 or counts["back"] < 3:
        raise RoomError(f"paper_room: panels.back = {counts['back']}: an odd number from 3, the middle one the window")
    O = {"width": _num(g("width"), "width", 1.0, 20.0), "depth": _num(g("depth"), "depth", 1.0, 20.0),
         "height": _num(g("height"), "height", 1.0, 10.0), "front": _num(g("front"), "front", -20.0, 20.0),
         "panels": counts, "step": _num(g("step"), "step", 0.0, 240.0), "step_from": _num(g("step_from"), "step_from"),
         "seed": int(_num(g("seed"), "seed")), "seat": _vec(g("seat"), 3, "seat")}
    O["off"] = _off(g("off"), counts)
    O["dress"] = _dress(g("dress"), counts)
    if g("window") is False:
        raise RoomError("paper_room: window = false: the back wall's middle panel is always the window")
    win = _table(True if g("window") is None else g("window"), WINDOW_DEFAULTS, "window")
    win["panel"] = _num(win["panel"], "window.panel", 0.3, O["width"] - 0.2 * (counts["back"] - 1))
    win["opening"] = _vec(win["opening"], 2, "window.opening")
    win["sill"] = _num(win["sill"], "window.sill", 0.1, O["height"] - 0.3)
    win["blind"] = _num(win["blind"], "window.blind", 0.0, 1.0)
    w, h = win["opening"]
    if not (0.1 <= w <= win["panel"] - 0.1 and 0.1 <= h and win["sill"] + h <= O["height"] - 0.1):
        raise RoomError(f"paper_room: window.opening {win['opening']} does not fit its panel ({win['panel']:g} wide) "
                        f"over the sill at {win['sill']:g} with 5 cm of card round it")
    O["window"] = win
    peep = _table(True if g("peep") is None else g("peep"), PEEP_DEFAULTS, "peep")
    if peep is not None:
        peep["z"] = _num(peep["z"], "peep.z", 0.1, O["height"])
        peep["size"] = _vec(peep["size"], 2, "peep.size")
        peep["frame"] = _num(peep["frame"], "peep.frame", 0.005, 0.1)
        if peep["rings"] is not None:
            r = _vec(peep["rings"], 2, "peep.rings")
            if not 0.0 < r[0] < r[1] <= 0.5:
                raise RoomError(f"paper_room: peep.rings = {r}: how far the inner and the outer band reach beyond the "
                                f"window's frame, rising, at most 0.5 m")
            peep["rings"] = r
        pw, ph = peep["size"]
        if counts["front"] != 2 or not (0.1 <= pw <= O["width"] - 0.2 and peep["z"] - 0.5 * ph > 0.05
                                        and peep["z"] + 0.5 * ph < O["height"] - 0.05):
            raise RoomError(f"paper_room: peep {peep}: a window in the middle of a front wall of two panels, inside "
                            f"the wall with 5 cm of card round it")
    O["peep"] = peep
    glow = _table(g("glow"), GLOW_DEFAULTS, "glow")
    if glow is not None:
        glow["at"] = _vec(glow["at"], 3, "glow.at")
        glow["radius"] = _num(glow["radius"], "glow.radius", 0.05, 10.0)
        if glow["on"] is not None:
            glow["on"] = _num(glow["on"], "glow.on")
        tops = []
        for k, r in enumerate(glow["tops"] or []):
            x0, y0, x1, y1, z = _vec(r, 5, f"glow.tops[{k}]")
            if not (x0 < x1 and y0 < y1):
                raise RoomError(f"paper_room: glow.tops[{k}] = {r}: [x0, y0, x1, y1, z], x0 < x1 and y0 < y1")
            tops.append([x0, y0, x1, y1, z])
        if tops and glow["on"] is None:
            raise RoomError("paper_room: glow.tops needs glow.on (the pool on a top is its own object)")
        glow["tops"] = tops
    O["glow"] = glow
    sky = _table(g("sky"), SKY_DEFAULTS, "sky")
    if sky is not None:
        for k in ("distance", "height", "below"):
            sky[k] = _num(sky[k], f"sky.{k}", 1.0, 2000.0)
        for k in ("front", "night"):
            if not isinstance(sky[k], bool):
                raise RoomError(f"paper_room: sky.{k} = {sky[k]!r}: true or false")
        box = _table(sky["box"], BOX_DEFAULTS, "sky.box")
        if box is not None:
            if box["at"] is None:
                raise RoomError("paper_room: sky.box needs `at`: the point the box is round (the room's own frame)")
            box["at"] = _vec(box["at"], 3, "sky.box.at")
            box["half"] = _num(box["half"], "sky.box.half", 0.5, 50.0)
            if box["gone"] is not None:
                box["gone"] = _num(box["gone"], "sky.box.gone")
            for side in BOX_SIDES:
                if box_clearance(O, side, box) <= 0.0:
                    raise RoomError(f"paper_room: sky.box {box['at']} half {box['half']}: its {side} face is inside "
                                    f"the room")
        sky["box"] = box
    O["sky"] = sky
    house = _table(g("house"), HOUSE_DEFAULTS, "house")
    if house is not None:
        house["at"] = _vec(house["at"], 2, "house.at")
        house["height"] = _num(house["height"], "house.height", 0.5, 50.0)
        house["window"] = _num(house["window"], "house.window", 0.2, house["height"] * 0.7)
        keys = house["open"] or []
        if not isinstance(keys, (list, tuple)) or any(not isinstance(k, (list, tuple)) or len(k) != 2 for k in keys):
            raise RoomError(f"paper_room: house.open = {house['open']!r}: [[t, openness 0..1], ...]")
        house["open"] = sorted((_num(t, "house.open t"), _num(v, "house.open openness", 0.0, 1.0)) for t, v in keys)
        if house["rings"] is not None:
            house["rings"] = _vec(house["rings"], 2, "house.rings")
            if not 0.0 < house["rings"][0] < house["rings"][1] <= 0.25 * house["height"]:
                raise RoomError(f"paper_room: house.rings = {house['rings']}: how far the inner and the outer band "
                                f"reach beyond its window, rising, at most a quarter of its height")
        if sky is not None and house["at"][1] >= O["front"] + O["depth"] + sky["distance"]:
            raise RoomError(f"paper_room: house.at {house['at']}: behind the back backdrop")
    O["house"] = house
    O["doors"] = _doors(g("door"), O)
    for p in panels(O):                                   # what hangs on a panel fits it, above the floor
        if door_on(O, p) is not None and O["dress"][p["wall"]][p["k"]]:
            raise RoomError(f"paper_room: dress.{p['wall']}[{p['k']}] = {O['dress'][p['wall']][p['k']]!r}: the door's "
                            f"panel carries nothing but its door")
        for kind, _x, z, size, _s in items(O, p):
            if not 0.08 <= size <= p["width"] - 0.02 or (kind != "lights" and z - 0.5 * ITEM_TALL[kind](size) < 0.05):
                raise RoomError(f"paper_room: dress.{p['wall']}[{p['k']}]: {kind} does not fit its panel "
                                f"({p['width']:.2f} m wide, {O['height']:g} high)")
    return O


# ===================================================================================================================
# layout
# ===================================================================================================================
def back_y(O):
    return O["front"] + O["depth"]


def widths(O, wall):
    """Each panel's width along its wall, left to right from inside."""
    n = O["panels"][wall]
    L = O["width"] if wall in ("front", "back") else O["depth"]
    if wall == "back":
        w = (L - O["window"]["panel"]) / (n - 1)
        return [O["window"]["panel"] if k == n // 2 else w for k in range(n)]
    return [L / n] * n


WALL_YAW = {"back": 0.0, "front": 180.0, "left": -90.0, "right": 90.0}


def wall_frame(O, wall):
    """(origin, along, out): the wall's inside face's lower left corner as seen from inside, the unit vector along it to
    the right, the outward normal."""
    W, y0, y1 = O["width"], O["front"], back_y(O)
    return {"back": ((-0.5 * W, y1, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            "front": ((0.5 * W, y0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
            "left": ((0.5 * W, y1, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
            "right": ((-0.5 * W, y0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))}[wall]


def panels(O):
    """Every wall panel: {wall, k, name, u0, u1 (along its wall from the inside's left), hinge (world point: the middle
    of its lower edge on the inside face), yaw (degrees: the canonical panel, outward +Y, turned onto its wall), off}."""
    out = []
    for wall in WALLS:
        o, a, _n = wall_frame(O, wall)
        u = 0.0
        for k, w in enumerate(widths(O, wall)):
            m = u + 0.5 * w
            out.append({"wall": wall, "k": k, "name": f"{wall}{k}", "u0": u, "u1": u + w, "width": w,
                        "hinge": (o[0] + a[0] * m, o[1] + a[1] * m, 0.0), "yaw": WALL_YAW[wall],
                        "off": O["off"][wall][k], "window": wall == "back" and k == O["panels"]["back"] // 2})
            u += w
    return out


def to_world(O, p, x, z, y=0.0):
    """A point of a panel's canonical frame (x along it from its middle, z up, y outward) in the room."""
    c, s = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
    hx, hy, hz = p["hinge"]
    return (hx + c * x - s * y, hy + s * x + c * y, hz + z)


def flaps(O):
    """The ceiling's two flaps: {k, name, hinge (world: the middle of its hinge line on the wall's top), side (+1 on
    the left wall at +X, -1 on the right), span (how far it reaches in), off}."""
    W, H = O["width"], O["height"]
    ym = O["front"] + 0.5 * O["depth"]
    return [{"k": k, "name": f"ceiling{k}", "hinge": (sd * 0.5 * W, ym, H), "side": sd, "span": 0.5 * W,
             "off": O["off"]["ceiling"][k]} for k, sd in enumerate((1.0, -1.0))]


def peep_outline(O, p):
    """The front panel's outline in its canonical frame (x from its middle, z up), the peep window's half notched out
    of its edge at the wall's middle."""
    w, H = p["width"], O["height"]
    box = [[-0.5 * w, 0.0], [0.5 * w, 0.0], [0.5 * w, H], [-0.5 * w, H]]
    if O["peep"] is None or p["wall"] != "front":
        return np.array(box)
    pw, ph = O["peep"]["size"]
    z0, z1 = O["peep"]["z"] - 0.5 * ph, O["peep"]["z"] + 0.5 * ph
    if p["k"] == 0:                      # left from inside: its right edge (x = +w/2) is the wall's middle
        e, i = 0.5 * w, 0.5 * w - 0.5 * pw
        return np.array([[-0.5 * w, 0.0], [e, 0.0], [e, z0], [i, z0], [i, z1], [e, z1], [e, H], [-0.5 * w, H]])
    e, i = -0.5 * w, -0.5 * w + 0.5 * pw
    return np.array([[e, 0.0], [0.5 * w, 0.0], [0.5 * w, H], [e, H], [e, z1], [i, z1], [i, z0], [e, z0]])


def door_on(O, p):
    """The door in panel `p` (None)."""
    return next((d for d in O.get("doors", ()) if p["wall"] == d["wall"] and p["k"] == d["panel"]), None)


def door_opening(d):
    """Door `d`'s opening in its panel's canonical frame: [[x0, 0], [x1, height]]."""
    return [[d["at"] - 0.5 * d["width"], 0.0], [d["at"] + 0.5 * d["width"], d["height"]]]


def door_outline(O, p, d):
    """Door `d`'s panel's outline in its canonical frame: the opening notched up out of its lower edge."""
    w, H = p["width"], O["height"]
    (x0, _z0), (x1, z1) = door_opening(d)
    return np.array([[-0.5 * w, 0.0], [x0, 0.0], [x0, z1], [x1, z1], [x1, 0.0], [0.5 * w, 0.0], [0.5 * w, H],
                     [-0.5 * w, H]])


def door_openness(d, times):
    """Door `d` per time, 0 shut .. 1 open as far as `swing`: its `open` keys, linear between (a bang is two keys a
    step apart; shut without any)."""
    keys = d["open"]
    t = np.asarray(times, float)
    if not keys:
        return np.zeros(len(t))
    return np.interp(t, np.array([k[0] for k in keys]), np.array([k[1] for k in keys]))


def window_opening(O, p):
    """The back window's opening in its panel's canonical frame: [[x0, z0], [x1, z1]]."""
    w, h = O["window"]["opening"]
    s = O["window"]["sill"]
    return [[-0.5 * w, s], [0.5 * w, s + h]]


def glow_discs(O, p):
    """The lamp's pool on panel `p`: [(cx, cz, r, ring)] in its canonical frame, ring 0 the middle; the discs before
    clipping to the panel."""
    if O["glow"] is None:
        return []
    o, a, n = wall_frame(O, p["wall"])
    g = np.asarray(O["glow"]["at"])
    d = float(np.dot(np.asarray(n), np.asarray(o) - g))                  # the point's distance in from the wall
    out = []
    for ring, f in enumerate((0.38, 0.66, 1.0)):
        r2 = (f * O["glow"]["radius"]) ** 2 - d * d
        if d < 0.0 or r2 <= 0.0004:
            continue
        u = float(np.dot(np.asarray(a), g - np.asarray(o)))
        out.append((u - 0.5 * (p["u0"] + p["u1"]), float(g[2]), math.sqrt(r2), ring))
    return out


def clip_convex(poly, region):
    """A convex polygon clipped to a convex region given counter-clockwise (Sutherland-Hodgman); None when nothing is
    left."""
    P = [tuple(q) for q in poly]
    R_ = np.asarray(region, float)
    for i in range(len(R_)):
        a, b = R_[i], R_[(i + 1) % len(R_)]
        side = lambda q: (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        Q = []
        for j in range(len(P)):
            p, q = P[j - 1], P[j]
            sp, sq = side(p), side(q)
            if (sp >= 0.0) != (sq >= 0.0):
                t = sp / (sp - sq)
                Q.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            if sq >= 0.0:
                Q.append(q)
        P = Q
        if not P:
            return None
    return np.array(P) if len(P) >= 3 and abs(_area(np.array(P))) > 1e-6 else None


def bands(x0, z0, x1, z1, reach):
    """The band round a window's rectangle out to `reach` beyond it: four strips (bottom and top the full width)."""
    r = reach
    return [np.array(q, float) for q in (
        [[x0 - r, z0 - r], [x1 + r, z0 - r], [x1 + r, z0], [x0 - r, z0]],
        [[x0 - r, z1], [x1 + r, z1], [x1 + r, z1 + r], [x0 - r, z1 + r]],
        [[x0 - r, z0], [x0, z0], [x0, z1], [x0 - r, z1]],
        [[x1, z0], [x1 + r, z0], [x1 + r, z1], [x1, z1]])]


def clip_box(poly, x0, x1, z0, z1):
    """A convex polygon clipped to a box (Sutherland-Hodgman); None when nothing is left."""
    P = [tuple(q) for q in poly]
    for axis, lim, keep_lo in ((0, x0, False), (0, x1, True), (1, z0, False), (1, z1, True)):
        if not P:
            return None
        Q = []
        for i in range(len(P)):
            a, b = P[i - 1], P[i]
            ina = a[axis] <= lim if keep_lo else a[axis] >= lim
            inb = b[axis] <= lim if keep_lo else b[axis] >= lim
            if ina != inb:
                t = (lim - a[axis]) / (b[axis] - a[axis])
                Q.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if inb:
                Q.append(b)
        P = Q
    return np.array(P) if len(P) >= 3 and abs(_area(np.array(P))) > 1e-6 else None


def _area(P):
    x, z = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def disc(cx, cz, r, n=28):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cz + r * np.sin(a)])


def items(O, p):
    """What hangs on panel `p`: [(kind, x, z, size, seed)] in its canonical frame (x from its middle, z up; size the
    item's width), placed down the panel clear of its window and of the panel's edges."""
    if p["window"] or (p["wall"] == "front" and p["k"] >= len(O["dress"]["front"])):
        return []                                           # the window panel carries nothing but its window
    kinds = O["dress"][p["wall"]][p["k"]]
    w, H = p["width"], O["height"]
    rng = np.random.default_rng(O["seed"] * 7919 + hash_name(p["name"]))
    out, z_top = [], H - 0.12
    for j, kind in enumerate(kinds):
        if kind == "lights":
            out.append(("lights", 0.0, H - 0.1, w - 0.08, int(rng.integers(1 << 30))))
            z_top = H - 0.32
            continue
        size = {"poster": min(0.5, w - 0.16), "photo": 0.13, "photos": min(0.36, w - 0.14), "hoop": min(0.3, w - 0.16),
                "shelf": min(0.62, w - 0.1)}[kind]
        tall = ITEM_TALL[kind](size)
        zc = z_top - 0.5 * tall - 0.06 * j
        if kind == "shelf":
            zc = min(zc, 1.55)
        x = float(rng.uniform(-0.04, 0.04)) * (w - size > 0.12)
        out.append((kind, x, zc, size, int(rng.integers(1 << 30))))
        z_top = zc - 0.5 * tall - 0.1
    return out


ITEM_TALL = {"poster": lambda s: 1.35 * s, "photo": lambda s: 0.17, "photos": lambda s: 0.24, "hoop": lambda s: s,
             "shelf": lambda s: 0.32}


def hash_name(s):
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % 1000003
    return h


def picture(kind, w, h, seed):
    """A cut-paper picture of `kind` on a ground w x h centred on 0: [(outline, role)] back to front (no letters)."""
    rng = np.random.default_rng(seed)
    parts = [(np.array([[-0.5 * w, -0.5 * h], [0.5 * w, -0.5 * h], [0.5 * w, 0.5 * h], [-0.5 * w, 0.5 * h]]), "paper")]
    inset = 0.08 * w
    x0, x1, z0, z1 = -0.5 * w + inset, 0.5 * w - inset, -0.5 * h + inset, 0.5 * h - inset
    parts.append((np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]), "paper4" if kind == "moon" else "paper2"))
    if kind in ("hills", "sun", "moon"):
        r = (0.16 + 0.04 * rng.random()) * w
        cx = x0 + (0.35 + 0.3 * rng.random()) * (x1 - x0)
        parts.append((disc(cx, z0 + 0.62 * (z1 - z0), r, 24), "paper" if kind == "moon" else "paper5"))
    roles = ("paper3", "card2") if kind == "moon" else ("paper4", "paper3")
    for layer, role in enumerate(roles):
        n = 9
        xs = np.linspace(x0, x1, n)
        base = z0 + (0.28 - 0.12 * layer) * (z1 - z0)
        top = base + (0.12 + 0.1 * rng.random(n)) * (z1 - z0)
        if kind == "pines":                                  # each tree its own triangle, on a strip of ground
            parts.append((np.array([[x0, z0], [x1, z0], [x1, base], [x0, base]]), role))
            for k in range(4 + layer):
                a = x0 + (k + 0.5) * (x1 - x0) / (4 + layer)
                t = 0.86 * (x1 - x0) / (4 + layer)
                parts.append((np.array([[a - 0.5 * t, base - 0.01 * h], [a + 0.5 * t, base - 0.01 * h],
                                        [a, base + (0.35 + 0.15 * rng.random()) * (z1 - z0)]]), role))
        else:
            parts.append((np.array([[x0, z0], [x1, z0]] + [[x, t] for x, t in zip(xs[::-1], top[::-1])]), role))
    return parts


# ===================================================================================================================
# motion
# ===================================================================================================================
def start(O, t):
    """The clip second motion keyed on `t` starts: the step of the `step` grid from `step_from` that holds `t` (a time
    written to four decimals, truncated or a hair rounded up, counts as its own step), as the paper theatre's `held`
    snaps its ends; `t` itself with no grid."""
    step, s0 = O["step"], O["step_from"]
    return t if step <= 0.0 else s0 + math.floor((t - s0) * step + 1e-3) / step


def _since(O, t_on, times):
    """(seconds since the step that holds `t_on`, steps since it, on) per time."""
    t = np.asarray(times, float)
    tau = t - start(O, t_on) + 1.5e-4                  # a step's time written truncated to four decimals is that step
    on = tau >= 0.0
    k = np.round(tau * O["step"]) if O["step"] > 0.0 else tau * 12.0
    return np.where(on, tau, 0.0), np.where(on, k, -1.0), on


def panel_motion(O, p, times):
    """(tip, roll, yaw, out, drop, slide, hidden) per time, in the panel's canonical frame: `tip` degrees outward about
    its lower edge, `roll` and `yaw` its card's wobble (degrees, its own by the panel's name), `out` / `drop` / `slide`
    metres outward, down and along it; `hidden` 1 once it is out of sight. Its first pose of motion is the step that
    holds its time. A torn front panel turns about its outer edge instead (counted in steps from the step that holds its
    time): with `crack` it parts by a crack ON its step and is flung at the lens the next, without it is flung at the
    lens ON its step; held there a step, it sweeps past the lens over `sweep` seconds, a pose on every frame (the
    builder keys those frames: `tear_times`), and is gone after."""
    t = np.asarray(times, float)
    n = len(t)
    z = np.zeros(n)
    tip, roll, yaw, out, drop, slide, hidden = z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    off = p["off"]
    if off is None:
        return tip, roll, yaw, out, drop, slide, hidden
    s, k, on = _since(O, off["t"], t)
    if off["tear"]:
        side = 1.0 if p["k"] == 0 else -1.0                 # which way its outer edge lies along the wall
        f, gone = tear_phase(O, off, s)
        pose_ = np.array([np.interp(f, TEAR_F, TEAR_POSE[:, j]) for j in range(6)])
        yaw[:] = np.where(on, side * pose_[0], 0.0)
        tip[:] = np.where(on, pose_[1], 0.0)
        roll[:] = np.where(on, side * pose_[2], 0.0)
        out[:] = np.where(on, pose_[3], 0.0)
        drop[:] = np.where(on, pose_[4], 0.0)
        slide[:] = np.where(on, side * off["across"] * pose_[5], 0.0)    # across the seam: its torn edge over the picture
        hidden[:] = (on & gone).astype(float)
        return tip, roll, yaw, out, drop, slide, hidden
    rng = np.random.default_rng(O["seed"] * 7919 + hash_name(p["name"]))
    ph, fr, a = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(2.0, 2.8), rng.uniform(5.0, 8.0)
    f = np.clip(s / 0.42, 0.0, 1.0)
    tip[:] = np.where(on, 11.0 + 124.0 * f ** 1.6, 0.0)
    roll[:] = np.where(on, a * np.sin(2.0 * np.pi * fr * s + ph) * np.exp(-2.5 * s), 0.0)
    yaw[:] = np.where(on, 5.0 * np.sin(2.0 * np.pi * 0.7 * fr * s + 0.6 + ph) * (1.0 - 0.8 * f), 0.0)
    out[:] = np.where(on, 0.5 * np.maximum(0.0, s - 0.12), 0.0)
    drop[:] = np.where(on, 7.0 * np.maximum(0.0, s - 0.18) ** 2, 0.0)
    hidden[:] = (on & (s >= FALL - 2e-6)).astype(float)
    c = sink_clearance(O, p)
    if c is not None:                   # a box face close behind its wall: it tips only as far as the face allows and
        H = O["height"]                 # sinks below the floor instead, gone by the same time
        tip[:] = np.minimum(tip, math.degrees(math.asin(max(0.0, c - SINK_MARGIN) / H)))
        out[:] = 0.0
        drop[:] = np.where(on, (H + 0.1) * f ** 2, 0.0)
    return tip, roll, yaw, out, drop, slide, hidden


def box_clearance(O, side, box=None):
    """Metres from `side`'s wall out to its box face (sky.box)."""
    box = box if box is not None else O["sky"]["box"]
    (x, y, _z), h, W = box["at"], box["half"], O["width"]
    return {"left": x + h - 0.5 * W, "right": h - x - 0.5 * W, "back": y + h - back_y(O)}[side]


def sink_clearance(O, p):
    """The clearance to its box face of a panel that would reach it as it tips (None: it falls as ever)."""
    if O["sky"] is None or O["sky"]["box"] is None or p["wall"] not in BOX_SIDES:
        return None
    c = box_clearance(O, p["wall"])
    return c if c < O["height"] + 0.5 else None


# A torn front panel's poses along its tear: f 0 parted by a crack, 1 flung at the lens (turned about its outer edge,
# tipped and lifted toward the lens, its torn edge across the picture), 2 past the lens; the sweep runs from 1 to 2.
# Columns: yaw and tip (degrees), roll (degrees), out, drop (metres), slide (a share of its entry's `across`: how far
# along the wall its torn edge comes across the seam at the lens, which is where the lens stands from the seam).
TEAR_F = np.array([0.0, 1.0, 2.0])
TEAR_POSE = np.array([[4.0, 3.0, 0.0, 0.02, 0.0, 0.0],
                      [40.0, 20.0, 6.0, 0.0, -0.4, 1.0],
                      [65.0, 20.0, 25.0, 0.6, -1.4, 2.5]])
SWEEP = 1.0 / 30.0             # seconds a torn panel takes to sweep past the lens (two frames at 60)
ACROSS = 0.12                  # metres a torn panel's edge comes across the seam at the lens


def tear_phase(O, off, s):
    """(pose f per time, gone per time) of a torn panel `s` seconds after the step that holds its time: 0 ON a crack
    step, 1 the step it is at the lens, 4/3 .. 2 over its sweep (the first sweep frame already on its way), gone at the
    sweep's end."""
    s = np.asarray(s, float)
    step = 1.0 / (O["step"] if O["step"] > 0.0 else 12.0)
    lens = step if off["crack"] else 0.0
    t_sweep = lens + step
    t_gone = t_sweep + off["sweep"]
    u = np.clip((s - t_sweep) / max(off["sweep"], 1e-9), 0.0, 1.0)
    f = np.where(s < lens - 1e-6, 0.0, np.where(s < t_sweep - 1e-6, 1.0, 4.0 / 3.0 + 2.0 / 3.0 * u))
    return f, s >= t_gone - 1e-6


def tear_times(O, p, fps):
    """The clip seconds a torn panel needs keyed beyond the step grid: every frame of its sweep and the frame it is
    gone on (frame times, the clip's frame 0 at second 0)."""
    off = p["off"]
    if off is None or not off["tear"]:
        return []
    step = 1.0 / (O["step"] if O["step"] > 0.0 else 12.0)
    t0 = start(O, off["t"]) + (step if off["crack"] else 0.0) + step
    f0 = int(round(t0 * fps))
    n = int(math.ceil(off["sweep"] * fps - 1e-6))
    return [(f0 + i) / fps for i in range(n + 1)]


def flap_motion(O, f, times):
    """(swing degrees up and outward about its hinge, drop metres, hidden) per time: it lifts ON the step that holds
    its time, swings past upright and falls away out of sight within about half a second more."""
    t = np.asarray(times, float)
    swing, drop, hidden = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
    if f["off"] is None:
        return swing, drop, hidden
    s, _k, on = _since(O, f["off"]["t"], t)
    g = np.clip(s / 0.5, 0.0, 1.0)
    swing[:] = np.where(on, 14.0 + 166.0 * g ** 1.3 + 4.0 * np.sin(2.0 * np.pi * 2.2 * s) * np.exp(-3.0 * s), 0.0)
    drop[:] = np.where(on, 9.0 * np.maximum(0.0, s - 0.35) ** 2, 0.0)
    hidden[:] = (on & (s >= 0.75 - 2e-6)).astype(float)
    return swing, drop, hidden


def pose(O, p, times):
    """(location (n, 3), rotation_euler (n, 3) radians) of panel `p`'s object (origin at its hinge, its canonical mesh
    outward +Y turned by its yaw) per time."""
    tip, roll, yaw, out, drop, slide, hidden = panel_motion(O, p, times)
    n = len(tip)
    piv = np.zeros((n, 3))
    if p["off"] is not None and p["off"]["tear"]:
        piv[:, 0] = (-0.5 if p["k"] == 0 else 0.5) * p["width"]     # its outer edge
    loc = np.zeros((n, 3))
    rot = np.zeros((n, 3))
    c, s = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
    for i in range(n):
        # the canonical frame: tip about X is outward for negative angles (+Z toward +Y)
        R = _rot(-tip[i], roll[i], yaw[i])
        q = piv[i] - R @ piv[i] + np.array([slide[i], out[i], -drop[i]])
        hx, hy, hz = p["hinge"]
        loc[i] = (hx + c * q[0] - s * q[1], hy + s * q[0] + c * q[1], hz + q[2])
        rot[i] = (math.radians(-tip[i]), math.radians(roll[i]), math.radians(p["yaw"] + yaw[i]))
    return loc, rot, hidden


def _rot(rx, ry, rz):
    a, b, c = math.radians(rx), math.radians(ry), math.radians(rz)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, O):
    ob = {"floor": f"{name}_floor"}
    for p in panels(O):
        ob[p["name"]] = f"{name}_{p['name']}"
    for f in flaps(O):
        ob[f["name"]] = f"{name}_{f['name']}"
    if O["sky"] is not None:
        for side in ("left", "back", "right", "top") + (("front",) if O["sky"]["front"] else ()):
            ob[f"sky_{side}"] = f"{name}_sky_{side}"
        if O["sky"]["night"]:
            for side in SIDES:
                ob[f"night_{side}"] = f"{name}_night_{side}"
        if O["sky"]["box"] is not None:
            for side in BOX_SIDES:
                ob[f"box_{side}"] = f"{name}_box_{side}"
            ob["skirt"] = f"{name}_skirt"
    if O["glow"] is not None and O["glow"]["on"] is not None:
        for p in pool_panels(O):
            ob[f"pool_{p['name']}"] = f"{name}_pool_{p['name']}"
        for k in range(len(O["glow"]["tops"])):
            ob[f"pool_top{k}"] = f"{name}_pool_top{k}"
    if O["house"] is not None:
        ob["house"] = f"{name}_house"
        ob["house_window"] = f"{name}_house_window"
        ob["house_leaf_L"] = f"{name}_house_leaf_L"
        ob["house_leaf_R"] = f"{name}_house_leaf_R"
    for d in O.get("doors", ()):
        ob[d["name"]] = f"{name}_{d['name']}"
    return ob


SIDES = {"left": "left", "back": "back", "right": "right", "top": "ceiling"}   # a backdrop's side: the wall it is behind

def casts_shadow(key):
    """Whether object `key` of `objects` casts the vector look's shadow: every card but the backdrops (`sky_*` and
    `night_*`), scenery tens of metres out round the box that would put the whole room in shadow under any light."""
    return not key.startswith(("sky_", "night_", "box_", "pool_", "skirt"))



def night_gone(O, side):
    """The clip second the night card before `side`'s backdrop goes: its wall's first panel's time (None: it stays)."""
    ts = [e["t"] for e in O["off"][SIDES[side]] if e is not None]
    return min(ts) if ts else None


def box_hidden(O, side, times):
    """1 where `side`'s box face is out of sight: before its wall's first panel's step and from the box's `gone`."""
    t = np.asarray(times, float) + 1e-6
    ts = [e["t"] for e in O["off"][side] if e is not None]
    h = t < start(O, min(ts)) if ts else np.ones(len(t), bool)
    if O["sky"]["box"]["gone"] is not None:
        h |= t >= start(O, O["sky"]["box"]["gone"])
    return h.astype(float)


def pool_panels(O):
    """The panels the lamp's pool lies on (never the window's or a door's): some disc of it left on the card."""
    out = []
    for p in panels(O):
        if p["window"] or door_on(O, p) is not None:
            continue
        w = p["width"]
        if any(clip_box(disc(cx, cz, r, 40), -0.5 * w + 0.004, 0.5 * w - 0.004, 0.004, O["height"] - 0.004) is not None
               for cx, cz, r, _ring in glow_discs(O, p)):
            out.append(p)
    return out


def top_discs(O, k):
    """The lamp's pool on top `k` (glow.tops: a level rectangle, a desk's top): [(cx, cy, r, ring)] clipped to it, in
    the room's frame: where the pool's three spheres round `at` meet the top's level."""
    x0, y0, x1, y1, z = O["glow"]["tops"][k]
    g = np.asarray(O["glow"]["at"])
    out = []
    for ring, f in enumerate((0.38, 0.66, 1.0)):
        r2 = (f * O["glow"]["radius"]) ** 2 - (g[2] - z) ** 2
        if r2 <= 0.0004:
            continue
        q = clip_box(disc(float(g[0]), float(g[1]), math.sqrt(r2), 40), x0, x1, y0, y1)
        if q is not None:
            out.append((q, ring))
    return out


def pool_hidden(O, times):
    """1 where the lamp's pool is out of sight: before `glow.on`'s step (its panel hides it with itself)."""
    return (np.asarray(times, float) + 1e-6 < start(O, O["glow"]["on"])).astype(float)


LEAF_SWING = 115.0              # degrees a casement leaf turns outward when open


def house_openness(O, times):
    """The far house's casement per time, 0 shut .. 1 open: its `open` keys eased between (shut without any)."""
    keys = O["house"]["open"]
    t = np.asarray(times, float)
    if not keys:
        return np.zeros(len(t))
    ts, vs = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    v = np.interp(t, ts, vs)
    return v * v * (3.0 - 2.0 * v)                                     # leaves ease out and settle


def sill(O):
    return (0.0, back_y(O) - 0.07, O["window"]["sill"] + 0.02)


def house_window(O):
    h = O["house"]
    return (h["at"][0], h["at"][1] - 0.012, h["window"])           # its front card's face is at y = at[1]


def card(name, O, roles):
    r5 = lambda v: round(float(v), 5)
    W, H, y0, y1 = O["width"], O["height"], O["front"], back_y(O)
    lo, hi = [-0.5 * W - 0.1, y0 - 0.1, -0.05], [0.5 * W + 0.1, y1 + 0.1, H + 0.1]
    if O["sky"] is not None:
        d = O["sky"]["distance"]
        lo = [-0.5 * W - d, y0 - (d if O["sky"]["front"] else 0.1), -O["sky"]["below"]]
        hi = [0.5 * W + d, y1 + d, O["sky"]["height"]]
    if O["house"] is not None:                            # the far house inside them, sky or none
        hx, hy = O["house"]["at"]
        hh = O["house"]["height"]
        lo = [min(lo[0], hx - 0.6 * hh), min(lo[1], hy - 0.4 * hh), lo[2]]
        hi = [max(hi[0], hx + 0.6 * hh), max(hi[1], hy + 0.3), max(hi[2], 1.1 * hh)]
    anchors, looks = [], []

    def add(nm, pt, dr):
        pt = [r5(v) for v in pt]
        anchors.append({"name": nm, "point": pt, "dir": [float(v) for v in dr]})
        looks.append({"name": nm, "point": pt})

    add("seat", O["seat"], (0.0, -1.0, 0.0))
    add("sill", sill(O), (0.0, 1.0, 0.0))
    if O["peep"] is not None:
        add("peep", (0.0, y0, O["peep"]["z"]), (0.0, -1.0, 0.0))
    for wall in WALLS:
        o, a, n = wall_frame(O, wall)
        L = sum(widths(O, wall))
        add(f"wall_{wall}", (o[0] + a[0] * 0.5 * L, o[1] + a[1] * 0.5 * L, 0.5 * H), tuple(-v for v in n))
    for p in panels(O):
        add(p["name"], to_world(O, p, 0.0, 0.5 * H), tuple(-v for v in wall_frame(O, p["wall"])[2]))
    for f in flaps(O):
        add(f["name"], (f["hinge"][0] - f["side"] * 0.5 * f["span"], f["hinge"][1], H), (0.0, 0.0, -1.0))
    if O["house"] is not None:
        add("house_window", house_window(O), (0.0, -1.0, 0.0))
    for d in O.get("doors", ()):
        p = next(q for q in panels(O) if door_on(O, q) is d)
        add(d["name"], to_world(O, p, d["at"], 0.5 * d["height"], -0.02), tuple(-v for v in wall_frame(O, p["wall"])[2]))
    ob = objects(name, O)
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles), "use": {"look": looks, "anchor": anchors},
            "room": {"width": W, "depth": O["depth"], "height": H, "front": y0,
                     "panels": [{"name": p["name"], "wall": p["wall"], "off": p["off"], "object": ob[p["name"]]}
                                for p in panels(O)],
                     "flaps": [{"name": f["name"], "off": f["off"], "object": ob[f["name"]]} for f in flaps(O)],
                     "objects": ob}}
