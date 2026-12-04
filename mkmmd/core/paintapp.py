"""The toy paint app, bpy-free (docs/design.md: Frame effects, Toy paint app): the `[[fx]]` kind `paintapp` checked,
timed and laid out here; mkmmd/paintapp.py draws it.

A children's paint program "editing" the video live over the finished pictures: its chrome (a canvas border, a chunky
toolbar of six tools and a palette strip, laid out per output), a cursor (a hand or a pencil) gliding between keyed
points and the places it acts on and clicking there with a squash, and its tools:

    stamps    on each hit a sprite (registry slugs, files, globs or tags; googly `eyes` too) is stamped where the cursor
              clicks, popping in with an overshoot and a burst of sparkles; it stays, fades after its `life`, scrolls
    bucket    on each hit the picture's colour region round a point is flooded with a colour that spreads out from the
              point; the region is found again on every frame, so the paint keeps to it as the picture moves
    eraser    a transition across a cut: the outgoing picture, held with its paint, is rubbed out stroke by stroke
              (`wipe`) or blown into confetti (`confetti`), revealing the incoming shot under it
    undo      the last stamp or fill still on the canvas is taken back, its pop or its spread played in reverse

On its way the cursor picks a tool on the toolbar before it uses it, and a colour on the strip before a fill, when there
is time. Lengths are shares of the frame's short side and points [x, y] fractions of the frame (0, 0 the top left)
unless said otherwise; times are clip seconds. Everything is a function of the clip second, the output's size and the
seed, so a frame comes out the same in any order, in mk look and mk post. Flash-safe: a fill spreads over at least
MIN_GROW s, an eraser takes at least MIN_ERASE s, and no more than FLASHES fills landing or leaving and erasers starting
fall in any second.
"""
import math

import numpy as np

from . import eyes as EY
from . import lanes as LN
from . import mandala as MD
from . import tween as TW

KINDS = ("paintapp",)
TOOLS = ("pencil", "crayon", "stamp", "bucket", "eraser", "undo")    # the toolbar, in order
SIDES = ("left", "right", "top", "bottom")      # where the toolbar stands
CURSORS = ("hand", "pencil")
MODES = ("confetti", "wipe", "boom", "sweep", "van", "mixer")   # how an eraser takes the picture away (the last four: `grid`)
GRID_MODES = ("boom", "sweep", "van", "mixer")
HELD_MODES = ("boom", "van", "mixer")             # the grid's erasers that carry the frame before them away in blocks
MAX_STAYS = 40                                    # a firecracker's stamps that fly and stay, at most
CLEAR = {"radius": 0.14, "soft": 2.0}             # a `clear` point's radius (frame widths) and its soft ring (radii)
SWATCHES = ("love", "rose", "gold", "pine", "foam", "iris", "text", "base")   # the palette strip by default
FILLS = ("gold", "love", "foam", "iris", "rose", "pine")                       # a bucket's colours, fill by fill
ACCENTS = ("love", "gold", "rose", "pine", "foam", "iris")                     # sparkles, the backs of the confetti
ART = ("base", "surface", "text", "subtle", "hl_high") + ACCENTS                # the slots the app's art is drawn in
TOOL_OF = {"stamp": "stamp", "fill": "bucket", "erase": "eraser"}               # the tool an action needs in hand
HITS = ("times", "lane", "min_db", "every")
MAX_SWATCHES = 12
CURSOR = {"kind": "hand", "size": 0.1, "keys": None, "travel": 0.3}
STAMPS = {"sprites": None, "size": 0.16, "at": None, "angle": 12.0, "life": None, "fade": 0.25, "scroll": [0.0, 0.0],
          "pop": 0.3, "sparkle": True, "edge": {"color": "#ffffff", "width": 8.0},
          "shadow": {"color": "text", "offset": [0.004, 0.008], "blur": 6.0, "alpha": 0.3}}
BUCKET = {"at": None, "color": list(FILLS), "tolerance": 0.1, "grow": 0.3, "life": None, "fade": 0.3, "opacity": 1.0}
ERASER = {"at": None, "dur": 0.5, "mode": "confetti", "center": [0.5, 0.5], "pieces": 14, "width": 0.3, "fuse": 0.32,
          "chrome": False, "to": None, "blocks": 14, "dir": "left", "stays": 0, "clear": None, "grow": None}
UNDO = {"back": 0.3}
# the pixel style (`grid`): its own keys, and those it adds to the stamps' and the bucket's
GRID_KEYS = {"grid", "chrome", "chart", "pencil", "brush", "van", "picture"}
GRID_TOOLS = ("pencil", "brush", "bucket", "stamp", "eraser", "firecracker", "van", "mixer", "undo")   # the column
SHAPES = ("star", "hanamaru", "heart", "check", "footprint", "arrow")      # drawn stamps
STROKES = ("star", "spiral", "heart", "circle", "check", "hanamaru")       # a pencil's shapes
PATTERNS = ("flat", "checks", "stripes", "dots", "bricks", "stars")        # a fill's patterns (fx_paintapp.wgsl's order)
BRUSHES = ("stars", "bubbles", "drip")
DIRS = ("left", "right")
STAMP_GRID = {"shape", "color", "double", "turn", "lit"}
TURNS = {"right": 0.0, "up": 90.0, "left": 180.0, "down": 270.0}   # a drawn stamp's `turn` by name (an arrow's way)
BUCKET_GRID = {"pattern", "ground", "cells"}
CHROME = {"in": None, "out": None, "enter": "pop", "leave": "cut", "move": 0.3}
CHART = {"slots": 12, "times": [], "shape": "star", "color": "gold"}
PENCIL = {"shape": None, "points": None, "at": [0.5, 0.5], "size": 0.3, "t": None, "dur": 0.8, "color": "text",
          "width": 1.5, "wobble": 0.04, "seed": 0, "angle": 0.0}
BRUSH = {"at": None, "kind": "stars", "from": None, "to": None, "life": 0.6, "color": list(ACCENTS), "sheet": None}
VAN = {"at": None, "dur": 0.6, "dir": "left", "chrome": False}
KEYS = {"paintapp": {"toolbar", "scale", "border", "panel", "ink", "swatches", "ui", "cursor", "stamps", "bucket",
                     "eraser", "undo", "seed"} | GRID_KEYS}
DEFAULTS = {"paintapp": {"toolbar": "auto", "scale": 1.0, "border": "gold:base:0.45", "panel": "surface", "ink": "text",
                         "swatches": list(SWATCHES), "ui": True, "cursor": {}, "stamps": None, "bucket": None,
                         "eraser": None, "undo": None, "seed": 1, "grid": None, "chrome": None, "chart": None,
                         "pencil": None, "brush": None, "van": None, "picture": None}}
# the chrome, px at 1080 on the short side (times `scale`): the canvas's margin where no panel stands, the gap round a
# panel, a button's side, the room between buttons and round them in their panel, a swatch's width and the room between
# and round them, the radius of the canvas's corners and its outline's width
UI = {"margin": 22.0, "gap": 16.0, "button": 104.0, "spacing": 12.0, "pad": 14.0, "swatch": 58.0, "swatch_gap": 14.0,
      "strip_pad": 12.0, "corner": 30.0, "outline": 7.0}
TALL = 1.2                       # a frame this much taller than wide stands its toolbar at the bottom by default
HOME = (0.8, 0.75)               # where the cursor rests at the span's start, canvas fractions
ARC = 0.12                       # how far the cursor's way bows out of the straight line, shares of its length
PICK = 0.7                       # seconds the cursor needs between two clicks to pick a tool or a colour on its way
PRESS, RELEASE, BOUNCE = 0.05, 0.22, 0.3   # a click: pressed down over PRESS s, springing back over RELEASE s, past rest
RIPPLE = 0.35                    # seconds a click's ring spreads and fades
POP_OVER = 0.15                  # a stamp's pop overshoots its size by this share
SETTLE = 18.0                    # degrees a stamp turns as it lands, settling to its angle
SPARKLE, SPARKLES = 0.45, 6      # seconds a stamp's sparkles fly, and how many
MIN_GROW, MIN_ERASE = 0.1, 0.2   # seconds: the fastest a fill may spread and an eraser take the picture (flash-safe)
FLASHES = 3                      # the most fills landing or leaving and erasers starting in any second (flash-safe)
JITTER = 0.28                    # how far a confetti cut's inner corner strays, shares of a cell
SPLIT = 0.35                     # the share of the confetti's cells cut in two triangles
WAVE, LAG = 0.42, 0.06           # the confetti's pieces leave over the first WAVE of the eraser, nearest the centre first
LIFT = 0.18                      # a piece grows this much as it lifts off
UP, GRAVITY = 0.55, 2.6          # a piece's kick up (shares of its speed) and the fall (short sides per dur squared)
SHRINK = 0.38                    # the pieces shrink away over the last SHRINK of the eraser
OVERLAP = 0.7                    # a wipe's strokes lie this share of its width apart
SCRUB = (0.6, 0.13)              # and scrub up and down as they go: a wiggle this many widths long, this many high
_POP_C = TW.back_coeff(POP_OVER)
_R2 = (0.7548776662466927, 0.5698402909980532)   # the plastic constant's sequence: stamps spread without bunching


def _pop(u):
    """0 -> 1 eased out, overshooting POP_OVER before it settles (TW.pop with its coefficient worked out once)."""
    u = TW.clamp01(u)
    return 1.0 + (_POP_C + 1.0) * (u - 1.0) ** 3 + _POP_C * (u - 1.0) ** 2


# ================================================================================================= the entries
def normalize(spec, out, palette, what):
    """The paint app's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    from . import framefx as FX          # framefx imports this module; its helpers are all there by the time this runs
    side = out["toolbar"]
    if side != "auto" and side not in SIDES:
        raise FX.FxError(f"{what}: toolbar {side!r} is none of auto, {', '.join(SIDES)} (the side it stands on)")
    out["scale"] = FX._num(out["scale"], f"{what} scale", 0.25, 4.0)
    for k in ("border", "panel", "ink"):
        out[k] = FX._colour(out[k], palette, f"{what} {k}")
    out["swatches"] = FX._colours(out["swatches"], palette, f"{what} swatches")
    if len(out["swatches"]) > MAX_SWATCHES:
        raise FX.FxError(f"{what}: swatches: at most {MAX_SWATCHES} colours on the strip")
    if not isinstance(out["ui"], bool):
        raise FX.FxError(f"{what}: ui is true or false (false: the cursor and the paint without the app's chrome)")
    out["seed"] = FX._num(out["seed"], f"{what} seed", lo=0, integer=True)
    out["art"] = {s: FX._colour(s, palette, f"{what} art") for s in ART}
    out["cursor"] = _cursor(FX, out["cursor"], what)
    grid = out["grid"]
    if grid is None:
        given = sorted(k for k in GRID_KEYS - {"grid"} if out[k] is not None)
        sub = [f"stamps {k}" for k in sorted(STAMP_GRID) if k in (out["stamps"] or {})]
        sub += [f"bucket {k}" for k in sorted(BUCKET_GRID) if k in (out["bucket"] or {})]
        if given or sub:
            raise FX.FxError(f"{what}: {', '.join(given + sub)} belong to the pixel style: give `grid` (a canvas pixel's "
                             f"size, px at 1080 on the short side)")
    else:
        out["grid"] = FX._num(grid, f"{what} grid", 1, 32, integer=True)
    st = dict(out["stamps"] or {})
    st_grid = {k: st.pop(k) for k in list(st) if k in STAMP_GRID}
    bu = dict(out["bucket"] or {})
    bu_grid = {k: bu.pop(k) for k in list(bu) if k in BUCKET_GRID}
    out["stamps"] = None if out["stamps"] is None else _stamps(FX, st, palette, what, shapes="shape" in st_grid)
    out["bucket"] = None if out["bucket"] is None else _bucket(FX, bu, palette, what)
    if grid is not None and out["van"] is not None:
        vans = out["van"] if isinstance(out["van"], (list, tuple)) else [out["van"]]
        for v in vans:
            _table(FX, v, VAN, f"{what} van")
        es = out["eraser"] if isinstance(out["eraser"], (list, tuple)) else [] if out["eraser"] is None else [out["eraser"]]
        out["eraser"] = list(es) + [{**VAN, **v, "mode": "van"} for v in vans]
    out["eraser"] = _erasers(FX, out["eraser"], out, what)
    out["undo"] = None if out["undo"] is None else _undo(FX, out["undo"], what)
    if out["undo"] is not None and out["stamps"] is None and out["bucket"] is None:
        raise FX.FxError(f"{what}: undo takes back stamps and fills: give `stamps` or `bucket`")
    if grid is not None:
        _grid(FX, out, palette, what, st_grid, bu_grid)
    elif any(e["mode"] in GRID_MODES for e in out["eraser"]):
        raise FX.FxError(f"{what}: eraser modes {', '.join(GRID_MODES)} belong to the pixel style: give `grid`")


def _table(FX, v, known, what):
    if not isinstance(v, dict):
        raise FX.FxError(f"{what} = {v!r}: expected a table of {sorted(known)}")
    extra = sorted(set(v) - set(known))
    if extra:
        raise FX.FxError(f"{what}: unknown keys {extra} (known: {sorted(known)})")


def _bool(FX, v, what):
    if not isinstance(v, bool):
        raise FX.FxError(f"{what} is true or false")
    return v


def _life(FX, v, what):
    return None if v is None else FX._num(v, what, lo=1e-3)


def _when(FX, v, what):
    """A tool's hits: `times` (clip seconds) or a `lane` of the [audio] hits file (`min_db`, `every`), as a zoom's."""
    out = {"times": None, "lane": None, "min_db": None, "every": 1}
    FX._hits(v, out, what)
    return out


def _spots(FX, v, what, points=False):
    """One point or a list of them: [x, y] frame fractions, or with `points` {point = "<expression>"} too -> a list of
    [x, y] (or of FX._center's {mode, ...} with `points`)."""
    one = isinstance(v, dict) or (isinstance(v, (list, tuple)) and len(v) == 2 and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))
    items = [v] if one else v
    if not isinstance(items, (list, tuple)) or not items:
        kinds = '[x, y] or {point = "<expression>"}' if points else "[x, y]"
        raise FX.FxError(f"{what} = {v!r}: expected {kinds} (frame fractions), or a list of them")
    if points:
        return [FX._center(p, what) for p in items]
    return [FX._pair(p, what) for p in items]


def _cursor(FX, v, what):
    """`cursor`: false (none), true or {kind, size, keys, travel} -> CURSOR's keys filled in, its `keys` [{t, at, click}]
    sorted by `t`; None for none."""
    if v is False or v is None:
        return None
    w = f"{what} cursor"
    v = {} if v is True else v
    _table(FX, v, CURSOR, w)
    c = {**CURSOR, **v}
    if c["kind"] not in CURSORS:
        raise FX.FxError(f"{w}: kind {c['kind']!r} is none of {', '.join(CURSORS)}")
    out = {"kind": c["kind"], "size": FX._num(c["size"], f"{w} size", 0.02, 0.5),
           "travel": FX._num(c["travel"], f"{w} travel", 0.05, 2.0), "keys": []}
    keys = c["keys"] or []
    if not isinstance(keys, (list, tuple)) or not all(isinstance(k, dict) for k in keys):
        raise FX.FxError(f"{w}: keys = {keys!r}: expected [{{t, at, click}}, ...]")
    for k in keys:
        _table(FX, k, ("t", "at", "click", "tool"), f"{w} keys")
        if k.get("tool") is not None and k["tool"] not in GRID_TOOLS:
            raise FX.FxError(f"{w} keys: tool {k['tool']!r} is none of {', '.join(GRID_TOOLS)} (the pixel style's)")
        if "t" not in k or "at" not in k:
            raise FX.FxError(f"{w} keys: {k!r}: `t` (clip seconds) and `at` ([x, y] frame fractions) are required")
        out["keys"].append({"t": FX._num(k["t"], f"{w} keys t"), "at": FX._pair(k["at"], f"{w} keys at"),
                            "click": _bool(FX, k.get("click", False), f"{w} keys click"), "tool": k.get("tool")})
    out["keys"].sort(key=lambda k: k["t"])
    if any(a["t"] == b["t"] for a, b in zip(out["keys"], out["keys"][1:])):
        raise FX.FxError(f"{w} keys: two keys at the same second")
    return out


def _stamps(FX, v, palette, what, shapes=False):
    """`stamps`: the sprites stamped on each hit, where, how large, how they land and how long they stay (`shapes`: the
    pixel style's drawn shapes stand for the sprites)."""
    w = f"{what} stamps"
    _table(FX, v, set(STAMPS) | set(HITS) | set(EY.KEYS), w)
    s = {**STAMPS, **v}
    if s["sprites"] is None and not shapes:
        raise FX.FxError(f"{w}: `sprites` is required: registry slugs, files, globs or {{tag = ...}}, one or a list")
    out = {"refs": None if s["sprites"] is None else MD._refs(FX, s["sprites"], w),
           "size": FX._num(s["size"], f"{w} size", 0.01, 1.0),
           "at": None if s["at"] is None else _spots(FX, s["at"], f"{w} at"),
           "angle": FX._num(s["angle"], f"{w} angle", 0.0, 180.0),
           "life": _life(FX, s["life"], f"{w} life"),
           "fade": FX._num(s["fade"], f"{w} fade", lo=0.0),
           "scroll": FX._pair(s["scroll"], f"{w} scroll"),
           "pop": FX._num(s["pop"], f"{w} pop", 0.0, 2.0),
           "sparkle": _bool(FX, s["sparkle"], f"{w} sparkle"),
           "edge": MD._edge(FX, None if s["edge"] is False else s["edge"], palette, w),
           "shadow": None if s["shadow"] is None or s["shadow"] is False else FX._shadow(s["shadow"], palette, w),
           "face": EY.face(v, w)}
    out.update(_when(FX, v, w))
    return out


def _bucket(FX, v, palette, what):
    """`bucket`: on each hit the colour region round a point flooded, spreading out from it."""
    w = f"{what} bucket"
    _table(FX, v, set(BUCKET) | set(HITS), w)
    b = {**BUCKET, **v}
    if b["at"] is None:
        raise FX.FxError(f"{w}: `at` is required: the point a fill floods round, [x, y] of the frame or "
                         f"{{point = \"<expression>\"}}, or a list of them used in turn")
    out = {"at": _spots(FX, b["at"], f"{w} at", points=True),
           "color": FX._colours(b["color"], palette, f"{w} color"),
           "tolerance": FX._num(b["tolerance"], f"{w} tolerance", 0.005, 1.0),
           "grow": FX._num(b["grow"], f"{w} grow", MIN_GROW, 10.0),
           "life": _life(FX, b["life"], f"{w} life"),
           "fade": FX._num(b["fade"], f"{w} fade", lo=0.0),
           "opacity": FX._num(b["opacity"], f"{w} opacity", 0.0, 1.0)}
    out.update(_when(FX, v, w))
    return out


def _erasers(FX, v, fx, what):
    """`eraser`: a table or a list of them, each {at, dur, mode, center, pieces, width} -> sorted by `at`, none
    overlapping, each inside the span."""
    if v is None:
        return []
    items = [v] if isinstance(v, dict) else v
    if not isinstance(items, (list, tuple)) or not items or not all(isinstance(e, dict) for e in items):
        raise FX.FxError(f"{what}: eraser = {v!r}: expected {{at, dur, mode, ...}} or a list of them")
    out = []
    for e in items:
        w = f"{what} eraser"
        _table(FX, e, ERASER, w)
        e = {**ERASER, **e}
        if e["at"] is None:
            raise FX.FxError(f"{w}: `at` is required: the clip second of the cut it reveals")
        if e["mode"] not in MODES:
            raise FX.FxError(f"{w}: mode {e['mode']!r} is none of {', '.join(MODES)}")
        if e["to"] is not None:
            e["dur"] = FX._num(e["to"], f"{w} to") - FX._num(e["at"], f"{w} at")
        if e["dir"] not in DIRS:
            raise FX.FxError(f"{w}: dir {e['dir']!r} is none of {', '.join(DIRS)}")
        c = e["center"]
        if isinstance(c, dict) and e["mode"] != "mixer":
            raise FX.FxError(f"{w}: center = {c!r}: a scene point is the mixer's seam alone; give [x, y]")
        seam = FX._center(c, f"{w} center")
        n = {"at": FX._num(e["at"], f"{w} at"), "dur": FX._num(e["dur"], f"{w} dur", MIN_ERASE, 10.0),
             "mode": e["mode"], "center": seam["at"] if seam["mode"] == "frame" else [0.5, 0.5], "seam": seam,
             "pieces": FX._num(e["pieces"], f"{w} pieces", 3, 40, integer=True),
             "width": FX._num(e["width"], f"{w} width", 0.05, 1.0),
             "fuse": FX._num(e["fuse"], f"{w} fuse", 0.0, 5.0), "chrome": _bool(FX, e["chrome"], f"{w} chrome"),
             "blocks": FX._num(e["blocks"], f"{w} blocks", 2, 64, integer=True), "dir": e["dir"],
             "stays": FX._num(e["stays"], f"{w} stays", 0, MAX_STAYS, integer=True), "clear": _clear(FX, e["clear"], w),
             "grow": None if e["grow"] is None else FX._num(e["grow"], f"{w} grow", 0.02, 10.0)}
        if n["stays"] and n["mode"] != "boom":
            raise FX.FxError(f"{w}: stays: the stamps a firecracker leaves; mode {n['mode']!r} has none")
        if n["clear"] is not None and n["mode"] not in ("boom", "mixer"):
            raise FX.FxError(f"{w}: clear keeps a firecracker's blocks and stays or a mixer's last blocks off a point; "
                             f"mode {n['mode']!r} has none")
        if n["grow"] is not None and n["mode"] != "mixer":
            raise FX.FxError(f"{w}: grow: the time a mixer takes to reach the frame's far corner; mode {n['mode']!r}")
        if not (fx["from"] <= n["at"] and n["at"] + n["dur"] <= fx["to"] + 1e-9):
            raise FX.FxError(f"{w}: {n['at']:g} .. {n['at'] + n['dur']:g} s runs outside the span "
                             f"({fx['from']:g} .. {fx['to']:g})")
        out.append(n)
    out.sort(key=lambda e: e["at"])
    for a, b in zip(out, out[1:]):
        if a["at"] + a["dur"] > b["at"] + 1e-9:
            raise FX.FxError(f"{what}: the erasers at {a['at']:g} and {b['at']:g} s overlap")
    return out


def _undo(FX, v, what):
    w = f"{what} undo"
    _table(FX, v, set(UNDO) | set(HITS), w)
    out = {"back": FX._num(v.get("back", UNDO["back"]), f"{w} back", 0.05, 5.0)}
    out.update(_when(FX, v, w))
    return out


# ================================================================================================= what it reads
def on_frame(t, fps, frame0):
    """The frame an eraser at clip second `t` lands ON: the one whose time holds `t` (a moment half way through a frame
    is that frame's, never the next), a time written truncated to four decimals (1.7166 for frame 103) its own frame."""
    return int(math.floor(float(t) * fps + 0.01)) + int(frame0)


def timed(fx, fps, frame0):
    """Each eraser's frames worked out at `fps` from `frame0`, in place: its first `frame` and how many, `frames` (at
    least 2). They lie inside the span, and the frame before the first, the picture it holds, inside the clip."""
    from . import framefx as FX
    for e in fx["eraser"]:
        if e["mode"] in GRID_MODES:       # the pixel style's: ON the frame that holds its moment, its `at` that frame's
            e["frame"] = on_frame(e["at"], fps, frame0)
            e["at"] = (e["frame"] - frame0) / float(fps)
        else:                             # the CPU style's, as finished videos have them
            e["frame"] = FX.frame_of(e["at"], fps, frame0)
        e["frames"] = max(int(round(e["dur"] * fps)), 2)
        if e["frame"] - 1 < frame0:
            raise FX.FxError(f"fx {fx['index']} (paintapp): the eraser at {e['at']:g} s has no frame before it to hold")
        last = e["frame"] + e["frames"] - 1
        if e["frame"] < fx["f0"] or last >= fx["f1"]:
            raise FX.FxError(f"fx {fx['index']} (paintapp): the eraser's frames {e['frame']}..{last} run outside the "
                             f"span ({fx['f0']}..{fx['f1'] - 1})")
        if e["mode"] in HELD_MODES and e["frame"] - 1 < fx["f0"]:
            raise FX.FxError(f"fx {fx['index']} (paintapp): the {e['mode']} at {e['at']:g} s holds the frame before it "
                             f"as the app drew it: begin the span a frame earlier at least")


def eraser_at(fx, frame):
    """The eraser at work on `frame` (an entry of fx["eraser"]) or None."""
    for e in fx["eraser"]:
        if e["frame"] <= frame < e["frame"] + e["frames"]:
            return e
    return None


def sources(fx, frame):
    """The frames of the cut a paint app reads at `frame`: the frame before an eraser at work, the picture it holds
    (none in the pixel style: mkr-post holds what it drew on that frame)."""
    e = eraser_at(fx, frame)
    return [] if e is None or fx["grid"] is not None else [e["frame"] - 1]


def holds(fx):
    """Whether it holds a frame of the cut from before as it reached it (an eraser's; in the pixel style mkr-post
    holds it)."""
    return bool(fx["eraser"]) and fx["grid"] is None


def points(fx, key):
    """[(key, expression)]: the scene points it reads through the shot in the cut, its bucket's {point} seeds
    (`<key>b<j>`), its wacky brushes' points (`<key>w<j>`; a brush riding a sheet's sticker: own_points) and its mixers'
    seams (`<key>e<j>`, j the eraser's place)."""
    out = [] if fx["bucket"] is None else [(f"{key}b{j}", p["expr"]) for j, p in enumerate(fx["bucket"]["at"])
                                           if p["mode"] == "point"]
    out += [(f"{key}e{j}", e["seam"]["expr"]) for j, e in enumerate(fx.get("eraser") or [])
            if e.get("seam", {}).get("mode") == "point"]
    out += [(f"{key}c{j}", e["clear"]["expr"]) for j, e in enumerate(fx.get("eraser") or [])
            if e.get("clear") is not None]
    return out + [(f"{key}w{j}", b["at"]["expr"]) for j, b in enumerate(fx.get("brush") or [])
                  if b["at"]["mode"] == "point" and b.get("sheet") is None]

def _clear(FX, v, w):
    """An eraser's `clear`: {point = "<expression>", radius, soft} (radius a share of the frame's width, CLEAR's; soft
    how many radii out what stays lands half as dense) or None."""
    if v is None:
        return None
    if not isinstance(v, dict) or not isinstance(v.get("point"), str) or set(v) - {"point", "radius", "soft"}:
        raise FX.FxError(f"{w}: clear = {v!r}: expected {{point = \"<expression>\", radius, soft}}")
    return {"expr": v["point"], "radius": FX._num(v.get("radius", CLEAR["radius"]), f"{w} clear radius", 0.01, 0.5),
            "soft": FX._num(v.get("soft", CLEAR["soft"]), f"{w} clear soft", 1.0, 4.0)}



def own_points(fx, key):
    """[(key, expression, shot)]: a wacky brush riding a sheet's live sticker (`sheet`) sees its point through the
    camera that sticker's figure is read through (`through`, link's: the sheet's plate `shot`; None the shot in the
    cut) on every frame of the span, `<key>w<j>`."""
    return [(f"{key}w{j}", b["at"]["expr"], b["through"]) for j, b in enumerate(fx.get("brush") or [])
            if b["at"]["mode"] == "point" and b.get("sheet") is not None]


def own_frames(fx, key, fps, frame0):
    """The frames a brush riding a sheet's sticker (own_points' `key`) reads its point on: its `from` .. `to`, inside
    the span (its trail reads back no further than its `from`), so its plate is drawn on those frames only."""
    j = int(key.rsplit("w", 1)[1])
    b = fx["brush"][j]
    a = max(int(math.floor(b["from"] * fps + 0.01)) + int(frame0), fx["f0"])
    z = min(int(math.floor(b["to"] * fps + 0.01)) + int(frame0) + 1, fx["f1"])
    return range(a, max(a, z))


def link(fxs):
    """Each wacky brush with `sheet` gets `through`: the plate `shot` of the sheet of that `name`. An FxError when no
    sheet of that name lays a live sticker of its own."""
    from . import framefx as FX
    for fx in fxs:
        if fx["kind"] not in KINDS:
            continue
        for b in fx.get("brush") or []:
            if b.get("sheet") is None:
                continue
            sheet = next((s for s in fxs if s["kind"] == "sheet" and s.get("name") == b["sheet"]), None)
            if sheet is None or sheet.get("objects") is None or sheet.get("clip") is not None:
                raise FX.FxError(f"fx {fx['index']} (paintapp) brush: sheet = {b['sheet']!r}: no sheet of that `name` "
                                 f"lays a live sticker of its own (`objects` and no `clip`) for its point to ride")
            b["through"] = sheet.get("shot")


def tool_times(fx, hits):
    """{"stamps", "bucket", "undo": [clip seconds]}: each tool's `times`, or its lane's hits inside the span from `hits`
    (the [audio] hits file, {lane: [...]}; None: a lane is an FxError that says to write it)."""
    from . import framefx as FX
    out = {}
    for name in ("stamps", "bucket", "undo"):
        tool = fx[name]
        if tool is None:
            out[name] = []
        elif tool["times"] is not None:
            out[name] = [t for t in tool["times"] if fx["from"] <= t < fx["to"]]
        else:
            if hits is None:
                raise FX.FxError(f"fx {fx.get('index')} (paintapp) {name}: lane {tool['lane']!r} needs the [audio] "
                                 f"hits file (`mk timeline hits` writes it)")
            try:
                out[name] = LN.pick(hits, tool["lane"], tool["min_db"], tool["every"], fx["from"], fx["to"])
            except LN.LaneError as e:
                raise FX.FxError(f"fx {fx.get('index')} (paintapp) {name}: {e}") from None
    return out


# ================================================================================================= what happens
def history(fx, times):
    """What the app does, from its tools' clip seconds (`times`, tool_times'; the erasers' are their own): {items,
    actions}. `items`, the stamps and fills in the order they land, each {kind ("stamp" or "fill"), j (its number), t,
    end, how}: on the canvas from `t`; `end` the clip second it leaves (None: it stays), `how` "undo" (taken back in
    reverse from `end`), "erase" (rubbed out with the picture by the eraser that starts at `end`) or "fade" (its `life`
    over: gone at `end`, fading out before). An undo takes back the last stamp or fill still on the canvas (none: it
    clicks for nothing). `actions`, every click a tool makes, {t, kind ("stamp", "fill", "erase", "undo"), j}, in time
    order (at one second an eraser first, then what lands, then an undo)."""
    ev = [(e["at"] + (e["dur"] if e["mode"] == "sweep" else 0.0), 0, "erase", k) for k, e in enumerate(fx["eraser"])]
    for name, kind in (("stamps", "stamp"), ("bucket", "fill"), ("undo", "undo")):
        ev += [(t, 2 if kind == "undo" else 1, kind, j) for j, t in enumerate(times.get(name) or [])]
    ev.sort()
    items, on = [], []
    for t, _, kind, j in ev:
        for it in [x for x in on if x["life"] is not None and x["life"] <= t]:
            it.update(end=it["life"], how="fade")
            on.remove(it)
        if kind == "erase":
            for it in on:
                it.update(end=t, how="erase")
            on = []
        elif kind == "undo":
            if on:
                on.pop().update(end=t, how="undo")
        else:
            life = fx["stamps" if kind == "stamp" else "bucket"]["life"]
            it = {"kind": kind, "j": j, "t": t, "end": None, "how": None, "life": None if life is None else t + life}
            items.append(it)
            on.append(it)
    for it in on:
        if it["life"] is not None:
            it.update(end=it["life"], how="fade")
    for it in items:
        del it["life"]
    return {"items": items, "actions": [{"t": t, "kind": kind, "j": j} for t, _, kind, j in ev]}


def swatch_of(fx, colour):
    """The swatch of the strip that is `colour` (rgb), or None."""
    for i, c in enumerate(fx["swatches"]):
        if all(abs(a - b) < 1e-4 for a, b in zip(c, colour)):
            return i
    return None


def fill_colour(fx, j):
    """Fill j's colour: the bucket's `color` list read fill by fill, round and round."""
    cs = fx["bucket"]["color"]
    return cs[j % len(cs)]


def clicks(fx, hist):
    """The cursor's clicks and what the app shows picked: (clicks, tools, picked). `clicks` [{t, on}] in time order, `on`
    ("stamp", j), ("fill", j), ("erase", k), ("undo", j), ("tool", name), ("swatch", i) or ("key", k) (a cursor key with
    `click`; the others are stops it passes without one). Before an action whose tool is not in hand (and with the chrome
    shown) the cursor clicks the tool's button, and before a fill whose colour is a swatch not picked, the swatch, each
    when PICK s since the click before allow it, evenly between them; else the tool or the colour simply changes as the
    action comes. `tools` [(t, tool)] and `picked` [(t, swatch)]: the tool in hand (the pencil at first) and the swatch
    picked (the first) from each time on."""
    tool, swatch = "pencil", 0
    tools, picked, out = [(-math.inf, tool)], [(-math.inf, swatch)], []
    prev = fx["from"]
    for a in hist["actions"]:
        need = TOOL_OF.get(a["kind"])
        want = swatch_of(fx, fill_colour(fx, a["j"])) if a["kind"] == "fill" else None
        picks = []
        if fx["ui"] and need is not None and need != tool:
            picks.append(("tool", need))
        if fx["ui"] and want is not None and want != swatch:
            picks.append(("swatch", want))
        picks = picks[:max(int((a["t"] - prev) // PICK), 0)]
        for i, p in enumerate(picks):
            tp = prev + (a["t"] - prev) * (i + 1) / (len(picks) + 1)
            out.append({"t": tp, "on": p})
            if p[0] == "tool":
                tool = p[1]
                tools.append((tp, tool))
            else:
                swatch = p[1]
                picked.append((tp, swatch))
        if need is not None and need != tool:
            tool = need
            tools.append((a["t"], tool))
        if want is not None and want != swatch:
            swatch = want
            picked.append((a["t"], swatch))
        out.append({"t": a["t"], "on": (a["kind"], a["j"])})
        prev = a["t"] + (fx["eraser"][a["j"]]["dur"] if a["kind"] == "erase" else 0.0)
    if fx["cursor"] is not None:
        out += [{"t": k["t"], "on": ("key", i)} for i, k in enumerate(fx["cursor"]["keys"])]
    out.sort(key=lambda c: c["t"])
    return out, tools, picked


def in_force(timeline, t):
    """The value of a [(t, value), ...] timeline (in time order) at clip second `t`: the last one from at or before it."""
    v = timeline[0][1]
    for tt, x in timeline:
        if tt > t:
            break
        v = x
    return v


# ================================================================================================= the chrome
def side_of(fx, size):
    """The side the toolbar stands on in a frame of `size` (w, h): `toolbar`, or by default the bottom of a frame TALL
    times taller than wide and the left of any other."""
    if fx["toolbar"] != "auto":
        return fx["toolbar"]
    return "bottom" if size[1] > TALL * size[0] else "left"


def _run(lo, hi, length, count, item, gap, pad):
    """Items along a panel centred in lo..hi: (panel start, panel end, [item starts], item size, scale), the panel
    shrunk to fit."""
    s = min(1.0, (hi - lo) / length) if length > 0 else 1.0
    a = 0.5 * (lo + hi) - 0.5 * length * s
    return a, a + length * s, [a + (pad + i * (item + gap)) * s for i in range(count)], item * s, s


def layout(fx, size):
    """The app's chrome in a frame of `size` (w, h): {side, unit (px per px at 1080 on the short side, times `scale`),
    short, size, canvas (x0, y0, x1, y1), corner and outline (the canvas's corners' radius and its line's width), toolbar
    (its panel's box), buttons [(tool, box)], strip (the palette panel's box), swatches [(cx, cy, r)], home (where the
    cursor rests at first)}. Boxes are px from the frame's top left corner (its edges at 0 and w, 0 and h); points (the
    swatches' middles, home) are px with pixel middles at whole numbers, as every point of the effects is. The toolbar
    stands on its side, the palette strip along the bottom (beside the toolbar when it stands at the top or the bottom),
    a panel too long for its side shrunk to fit; the canvas is what they leave inside a border all round."""
    w, h = float(size[0]), float(size[1])
    k = min(w, h) / 1080.0 * fx["scale"]
    B, S, P, G, M = (UI[n] * k for n in ("button", "spacing", "pad", "gap", "margin"))
    D, DG, DP = (UI[n] * k for n in ("swatch", "swatch_gap", "strip_pad"))
    T, st = B + 2.0 * P, D + 2.0 * DP
    side = side_of(fx, size)
    if side in ("left", "right"):
        tb = (G, G + T) if side == "left" else (w - G - T, w - G)
        sp = (h - G - st, h - G)
        canvas = (G + T + G if side == "left" else M, M, w - M if side == "left" else w - G - T - G, sp[0] - G)
        tb_along, sp_along = (canvas[1], canvas[3]), (canvas[0], canvas[2])
    else:
        if side == "bottom":
            tb = (h - G - T, h - G)
            sp = (tb[0] - G - st, tb[0] - G)
            canvas = (M, M, w - M, sp[0] - G)
        else:
            tb = (G, G + T)
            sp = (tb[1] + G, tb[1] + G + st)
            canvas = (M, sp[1] + G, w - M, h - M)
        tb_along = sp_along = (canvas[0], canvas[2])
    n = len(fx["swatches"])
    a0, a1, starts, b, s = _run(tb_along[0], tb_along[1], 6 * B + 5 * S + 2 * P, 6, B, S, P)
    mid = 0.5 * (tb[0] + tb[1])
    across = (mid - 0.5 * T * s, mid + 0.5 * T * s)
    c0, c1 = mid - 0.5 * b, mid + 0.5 * b
    vertical = side in ("left", "right")
    toolbar = (across[0], a0, across[1], a1) if vertical else (a0, across[0], a1, across[1])
    buttons = [(tool, (c0, y, c1, y + b) if vertical else (y, c0, y + b, c1)) for tool, y in zip(TOOLS, starts)]
    q0, q1, sw, d, ss = _run(sp_along[0], sp_along[1], n * D + (n - 1) * DG + 2.0 * DP, n, D, DG, DP)
    smid = 0.5 * (sp[0] + sp[1])
    strip = (q0, smid - 0.5 * st * ss, q1, smid + 0.5 * st * ss)
    swatches = [(x + 0.5 * d - 0.5, smid - 0.5, 0.5 * d) for x in sw]
    x0, y0, x1, y1 = canvas
    return {"side": side, "unit": k, "short": min(w, h), "size": (w, h), "canvas": canvas,
            "corner": UI["corner"] * k, "outline": UI["outline"] * k, "toolbar": toolbar, "buttons": buttons,
            "strip": strip, "swatches": swatches,
            "home": (x0 + HOME[0] * (x1 - x0) - 0.5, y0 + HOME[1] * (y1 - y0) - 0.5)}


def button_of(lay, tool):
    """The middle (x, y) px of `tool`'s button (pixel middles at whole numbers)."""
    for t, (x0, y0, x1, y1) in lay["buttons"]:
        if t == tool:
            return 0.5 * (x0 + x1) - 0.5, 0.5 * (y0 + y1) - 0.5
    raise KeyError(tool)


# ================================================================================================= the cursor
def _arc(a, b, u, bend):
    """The point `u` of the way from `a` to `b` along a quadratic curve bowed `bend` of its length to one side."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    cx, cy = 0.5 * (ax + bx) - bend * dy, 0.5 * (ay + by) + bend * dx
    v = 1.0 - u
    return v * v * ax + 2.0 * v * u * cx + u * u * bx, v * v * ay + 2.0 * v * u * cy + u * u * by


def glide(stops, t, travel):
    """The cursor's place at clip second `t` going from stop to stop ([(t, (x, y)), ...] in time order): it waits at a
    stop until `travel` s (at most 0.8 of the time between them) before the next, then glides there on a gentle arc,
    eased in and out, arriving on time, each leg bowing the other way; before the first stop it is at it, after the last
    it stays. None without stops."""
    if not stops:
        return None
    if t <= stops[0][0]:
        return stops[0][1]
    for i in range(len(stops) - 1):
        (ta, pa), (tb, pb) = stops[i], stops[i + 1]
        if t < tb:
            d = min(travel, 0.8 * (tb - ta))
            if d <= 0.0 or t <= tb - d:
                return pa
            return _arc(pa, pb, TW.ease((t - (tb - d)) / d, "inout"), ARC if i % 2 == 0 else -ARC)
    return stops[-1][1]


def press(times, t):
    """How far the cursor is pressed down at clip second `t` by its clicks at `times`: 0 at rest, 1 fully, negative
    springing back past rest. It presses down over PRESS s before a click and springs back over RELEASE s after it."""
    p = 0.0
    for c in times:
        a = t - c
        if -PRESS <= a < 0.0:
            q = TW.ease((a + PRESS) / PRESS, "out")
        elif 0.0 <= a < RELEASE:
            q = 1.0 - TW.pop(a / RELEASE, BOUNCE)
        else:
            continue
        if abs(q) > abs(p):
            p = q
    return p


def ripples(times, t):
    """The rings of the clicks at `times` spreading at clip second `t`: [0..1 of the way through each]."""
    return [(t - c) / RIPPLE for c in times if 0.0 <= t - c < RIPPLE]


# ================================================================================================= stamps and fills
def stamp_spot(fx, lay, j):
    """Where stamp j lands, px: entry j of `at` round and round, or spread over the canvas (the plastic constant's
    low-discrepancy sequence from the seed: the stamps never bunch), at least half a stamp inside it."""
    st, (w, h) = fx["stamps"], lay["size"]
    if st["at"] is not None:
        x, y = st["at"][j % len(st["at"])]
        return x * w - 0.5, y * h - 0.5
    x0, y0, x1, y1 = lay["canvas"]
    r = 0.5 * st["size"] * lay["short"]
    xa, xb = (x0 + r, x1 - r) if x1 - x0 > 2.0 * r else (0.5 * (x0 + x1),) * 2
    ya, yb = (y0 + r, y1 - r) if y1 - y0 > 2.0 * r else (0.5 * (y0 + y1),) * 2
    n = j + 1 + 29 * fx["seed"]
    u, v = (0.5 + _R2[0] * n) % 1.0, (0.5 + _R2[1] * n) % 1.0
    return xa + u * (xb - xa) - 0.5, ya + v * (yb - ya) - 0.5


def stamp_angle(fx, j):
    """Stamp j's angle, degrees counter-clockwise: within `angle` either way (seeded)."""
    rng = np.random.default_rng([fx["seed"], fx["index"], 3, j])
    return float(rng.uniform(-1.0, 1.0)) * fx["stamps"]["angle"]


def stamp_pick(fx, j, n):
    """Which of `n` sprites stamp j shows: dealt shuffled (by the seed), every one before any comes again."""
    rng = np.random.default_rng([fx["seed"], fx["index"], 5, j // n])
    return int(rng.permutation(n)[j % n])


def stamp_state(fx, it, t):
    """(scale, turn, alpha, age) of a stamp at clip second `t` on the live canvas: its pop (from nothing, overshooting
    POP_OVER), the turn it settles from (degrees), its opacity as it fades, the seconds since it landed; None when it is
    not on it (before it lands, after it is erased or has faded, once it is taken back: its pop played in reverse)."""
    st = fx["stamps"]
    age = t - it["t"]
    if age < 0.0:
        return None
    k = 1.0
    if it["end"] is not None and t >= it["end"]:
        if it["how"] != "undo":
            return None
        b = (t - it["end"]) / fx["undo"]["back"]
        if b >= 1.0:
            return None
        k = _pop(1.0 - b)
    u = age / st["pop"] if st["pop"] > 0.0 else 1.0
    alpha = 1.0
    if it["how"] == "fade" and st["fade"] > 0.0:
        alpha = TW.clamp01((it["end"] - t) / st["fade"])
    return _pop(u) * k, SETTLE * (1.0 - TW.ease(u, "out")), alpha, age


def fill_state(fx, it, t):
    """(spread, alpha) of a fill at clip second `t`: how far out it has spread (0 its point .. 1 its whole region),
    eased out over `grow`, and its opacity; None when it is not on the canvas (a fill taken back draws back into its
    point over the undo's `back`)."""
    bu = fx["bucket"]
    age = t - it["t"]
    if age < 0.0:
        return None
    spread = TW.ease(age / bu["grow"], "out")
    alpha = bu["opacity"]
    if it["end"] is not None and t >= it["end"]:
        if it["how"] != "undo":
            return None
        b = (t - it["end"]) / fx["undo"]["back"]
        if b >= 1.0:
            return None
        spread *= 1.0 - TW.ease(b, "in")
    elif it["how"] == "fade" and bu["fade"] > 0.0:
        alpha *= TW.clamp01((it["end"] - t) / bu["fade"])
    return spread, alpha


def sparkles(fx, j, age):
    """The sparkles round stamp j `age` s after it lands: [(dx, dy, size, angle, accent, alpha)], the offset from its
    middle and the size in shares of the stamp's size, the angle in degrees, the accent an index into ACCENTS; none
    after SPARKLE."""
    if age < 0.0 or age >= SPARKLE or not fx["stamps"]["sparkle"]:
        return []
    u = age / SPARKLE
    rng = np.random.default_rng([fx["seed"], fx["index"], 11, j])
    a0 = rng.uniform(0.0, 2.0 * math.pi)
    jit, far, big, k0 = (rng.uniform(-0.3, 0.3, SPARKLES), rng.uniform(0.8, 1.2, SPARKLES),
                         rng.uniform(0.75, 1.3, SPARKLES), int(rng.integers(len(ACCENTS))))
    out = []
    for i in range(SPARKLES):
        a = a0 + 2.0 * math.pi * i / SPARKLES + jit[i]
        r = (0.45 + 0.45 * TW.ease(u, "out")) * far[i]
        size = 0.14 * big[i] * math.sin(math.pi * min(1.0, 0.15 + u))
        out.append((r * math.cos(a), -r * math.sin(a), size, 90.0 * u, (k0 + i) % len(ACCENTS),
                    1.0 - TW.ease(u, "in")))
    return out


# ================================================================================================= the eraser
def wipe_path(size, width):
    """The way an eraser `width` px wide rubs out a frame of `size` (w, h): strokes along its long side, back and
    forth from edge to edge, each scrubbing up and down as it goes (SCRUB), OVERLAP of the width apart and joined by a
    half turn past the edge, so that its round end covers the frame's edges and it leaves nothing: (n, 2) px points
    (pixel middles at whole numbers)."""
    w, h = float(size[0]), float(size[1])
    across = w >= h
    L, S = (w, h) if across else (h, w)
    n = max(int(math.ceil(S / (OVERLAP * width))), 1)
    gap, wave, amp = S / n, SCRUB[0] * width, SCRUB[1] * width
    xs = np.linspace(0.0, L, max(int(math.ceil(8.0 * L / wave)), 2))
    pts = []
    for i in range(n):
        line = np.stack([xs, (i + 0.5) * gap + amp * np.sin(2.0 * math.pi * xs / wave + i)], 1)
        line = line if i % 2 == 0 else line[::-1]
        if pts:                                                         # the half turn from the last stroke's end
            a, b = pts[-1][-1], line[0]
            c, r = 0.5 * (a + b), 0.5 * float(np.hypot(*(b - a)))
            out = 1.0 if a[0] > 0.5 * L else -1.0
            th = np.linspace(0.0, math.pi, 12)[1:-1]
            pts.append(np.stack([c[0] + out * r * np.sin(th), c[1] - r * np.cos(th)], 1))
        pts.append(line)
    p = np.concatenate(pts) - 0.5
    return p if across else p[:, ::-1].copy()


def _lengths(path):
    seg = np.hypot(*np.diff(path, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(seg)])


def along(path, u):
    """The point `u` (0..1) of the way along the polyline `path`, by length."""
    cum = _lengths(path)
    s = TW.clamp01(u) * cum[-1]
    i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(path) - 2)
    i = max(i, 0)
    seg = cum[i + 1] - cum[i]
    f = 0.0 if seg <= 0.0 else (s - cum[i]) / seg
    return tuple(path[i] + (path[i + 1] - path[i]) * f)


def upto(path, u):
    """The polyline `path` from its start to `u` (0..1) of the way along it: (m, 2) points, ending on along(path, u)."""
    cum = _lengths(path)
    s = TW.clamp01(u) * cum[-1]
    keep = path[cum < s]
    return np.vstack([keep, np.asarray(along(path, u))[None]]) if len(keep) else np.asarray([path[0]])


def confetti(size, pieces, seed, key=()):
    """The pieces an eraser blows a frame of `size` (w, h) into: a grid of about `pieces` cells along its short side,
    every inner corner strayed JITTER of a cell and every cell a quad or, SPLIT of them, two triangles cut along a
    diagonal (seeded by `seed` and `key`): [(k, 2) polygons], in px from the frame's top left corner (its edges at 0, w
    and 0, h), that tile the frame exactly."""
    w, h = float(size[0]), float(size[1])
    c = min(w, h) / pieces
    nx, ny = max(int(round(w / c)), 1), max(int(round(h / c)), 1)
    V = np.stack(np.meshgrid(np.linspace(0.0, w, nx + 1), np.linspace(0.0, h, ny + 1)), -1)
    rng = np.random.default_rng([seed, 17, *key])
    J = rng.uniform(-JITTER, JITTER, V.shape) * np.array([w / nx, h / ny])
    J[0, :, 1] = J[-1, :, 1] = 0.0
    J[:, 0, 0] = J[:, -1, 0] = 0.0
    V = V + J
    cut, diag = rng.random((ny, nx)) < SPLIT, rng.random((ny, nx)) < 0.5
    out = []
    for j in range(ny):
        for i in range(nx):
            a, b, c2, d = V[j, i], V[j, i + 1], V[j + 1, i + 1], V[j + 1, i]
            if not cut[j, i]:
                out.append(np.array([a, b, c2, d]))
            elif diag[j, i]:
                out += [np.array([a, b, c2]), np.array([a, c2, d])]
            else:
                out += [np.array([a, b, d]), np.array([b, c2, d])]
    return out


def flights(polys, centre, size, dur, seed, key=()):
    """How each confetti piece flies when the eraser blows the frame from `centre` (px) over `dur` s: [{c (its middle,
    px), t0 (s after the eraser starts that it leaves: the nearer the centre the sooner, all within WAVE of the way),
    v (px/s: out from the centre and kicked up), spin (degrees/s), flip (radians/s: it flutters, showing its back),
    back (an index into ACCENTS: its back's colour)}]."""
    short = float(min(size))
    C = np.array([p.mean(0) for p in polys])
    off = C - np.asarray(centre, float)
    d = np.hypot(off[:, 0], off[:, 1])
    far = max(float(d.max()), 1.0)
    rng = np.random.default_rng([seed, 23, *key])
    n = len(polys)
    turn = rng.uniform(-0.4, 0.4, n) + np.where(d < 1e-6, rng.uniform(0.0, 2.0 * math.pi, n), 0.0)
    base = np.arctan2(off[:, 1], np.where(d < 1e-6, 1.0, off[:, 0]))
    ang = base + turn
    speed = rng.uniform(0.9, 1.8, n) * short / dur
    t0 = (WAVE * d / far + rng.uniform(0.0, LAG, n)) * dur
    spin = rng.uniform(180.0, 540.0, n) * rng.choice([-1.0, 1.0], n)
    flip = rng.uniform(5.0, 10.0, n)
    back = rng.integers(len(ACCENTS), size=n)
    return [{"c": (float(C[i, 0]), float(C[i, 1])), "t0": float(t0[i]),
             "v": (float(speed[i] * math.cos(ang[i])), float(speed[i] * math.sin(ang[i]) - UP * speed[i])),
             "spin": float(spin[i]), "flip": float(flip[i]), "back": int(back[i])} for i in range(n)]


def flight_pose(fl, s, u, short, dur):
    """Where a confetti piece is `s` s after it left, `u` (0..1) of the way through the eraser: (middle (x, y) px,
    angle (degrees counter-clockwise), x scale, y scale, back (whether its back shows)), its scales growing LIFT as it
    lifts off, its width fluttering with its flip and both shrinking to nothing over the eraser's last SHRINK; None
    before it leaves or once it is gone."""
    if s < 0.0:
        return None
    g = 1.0 - TW.ease(TW.clamp01((u - (1.0 - SHRINK)) / SHRINK), "in")
    if g <= 0.0:
        return None
    lift = 1.0 + LIFT * TW.ease(min(s / 0.08, 1.0), "out")
    x = fl["c"][0] + fl["v"][0] * s
    y = fl["c"][1] + fl["v"][1] * s + 0.5 * GRAVITY * short / (dur * dur) * s * s
    f = math.cos(fl["flip"] * s)
    return (x, y), fl["spin"] * s, lift * g * f, lift * g, f < 0.0


# ================================================================================================= flash-safe
def flash_check(fx, hist):
    """An FxError when more than FLASHES big changes of the picture fall in any second: fills landing, fills leaving
    (taken back or faded out) and erasers starting (WCAG's general flash threshold, three a second)."""
    from . import framefx as FX
    ts = [e["at"] for e in fx["eraser"]]
    for it in hist["items"]:
        if it["kind"] == "fill":
            ts.append(it["t"])
            if it["how"] in ("undo", "fade"):
                ts.append(it["end"])
    ts.sort()
    for i, t in enumerate(ts):
        n = sum(1 for x in ts[i:] if x < t + 1.0)
        if n > FLASHES:
            raise FX.FxError(f"fx {fx.get('index')} (paintapp): {n} fills and erasers within a second from {t:g} s: "
                             f"at most {FLASHES} big changes of the picture a second (flash-safe)")


# ================================================================================================= the pixel style
# `grid = N`: everything the app draws is pixel art on a grid of cells of N px at 1080 on the short side, from the
# frame's top left corner, drawn by mkr-post (mkmmd.gpufx.paintgrid plans it). What it adds: the chrome of a toy paint
# program of about 1990 (a column or a row of nine big tool buttons, a tray for the tool's options under the canvas, a
# strip of swatches, a border with a dithered inner shade), a sticker chart in the tray, a white glove for a cursor
# that carries the tool in hand, drawn stamps and stamps that double, patterned fills, a firecracker that blows the
# picture out toward the lens, an eraser that sweeps the canvas clean, a moving van that drives the picture off, a
# pencil whose lines wobble, wacky brushes that trail a scene point, and the picture drawn back into the canvas.
PIX = ("base", "surface", "overlay", "muted", "subtle", "text") + ACCENTS      # the slots its art is drawn in
ENTERS = ("pop", "slide", "cut")
SAFE = (0.09, 0.78, 0.86)        # 9:16's safe area: what a tool does lies below 9 %, above 78 % and left of 86 %
DOUBLE_IN = 0.15                 # seconds a doubling's new copies fly out of their parents, landing ON its time
PICTURE_EASE = 0.25              # seconds a `picture` key eases into the next (at most half the time between them)


def cell_of(grid, size):
    """A canvas pixel's side in px in a frame of `size` (w, h): `grid` px at 1080 on the short side, at least 1 (the
    grid rule shared with the `pixels` look)."""
    return max(1, int(math.floor(grid * min(size) / 1080.0 + 0.5)))


def _times(FX, v, what):
    if not isinstance(v, (list, tuple)):
        raise FX.FxError(f"{what} = {v!r}: expected a list of clip seconds")
    return sorted(FX._num(t, what) for t in v)


def _grid(FX, out, palette, what, st_grid, bu_grid):
    """The pixel style's keys checked and filled in, in place (`st_grid`, `bu_grid`: the keys it adds to the stamps'
    and the bucket's tables)."""
    out["pix"] = {s: FX._colour(s, palette, f"{what} art") for s in PIX}
    c = out["chrome"]
    if c is False or not out["ui"]:
        out["chrome"] = None
    else:
        c = {} if c is None or c is True else c
        _table(FX, c, CHROME, f"{what} chrome")
        c = {**CHROME, **c}
        for k in ("enter", "leave"):
            if c[k] not in ENTERS:
                raise FX.FxError(f"{what} chrome: {k} {c[k]!r} is none of {', '.join(ENTERS)}")
        out["chrome"] = {"in": None if c["in"] is None else FX._num(c["in"], f"{what} chrome in"),
                         "out": None if c["out"] is None else FX._num(c["out"], f"{what} chrome out"),
                         "enter": c["enter"], "leave": c["leave"], "move": FX._num(c["move"], f"{what} chrome move",
                                                                                  0.05, 2.0)}
    if out["toolbar"] not in ("auto", "left", "bottom"):
        raise FX.FxError(f"{what}: toolbar {out['toolbar']!r}: the pixel style stands its tools on the left or along "
                         f"the bottom (auto: the left)")
    if out["chart"] is not None:
        w = f"{what} chart"
        _table(FX, out["chart"], CHART, w)
        ch = {**CHART, **out["chart"]}
        if ch["shape"] not in SHAPES:
            raise FX.FxError(f"{w}: shape {ch['shape']!r} is none of {', '.join(SHAPES)}")
        n = FX._num(ch["slots"], f"{w} slots", 1, 24, integer=True)
        ts = _times(FX, ch["times"], f"{w} times")
        if len(ts) > n:
            raise FX.FxError(f"{w}: {len(ts)} times for {n} slots")
        out["chart"] = {"slots": n, "times": ts, "shape": ch["shape"], "color": FX._colour(ch["color"], palette, w)}
    if out["stamps"] is not None:
        w = f"{what} stamps"
        sh = st_grid.get("shape")
        shapes = None if sh is None else [sh] if isinstance(sh, str) else list(sh)
        if shapes is not None and (not shapes or any(s not in SHAPES for s in shapes)):
            raise FX.FxError(f"{w}: shape = {sh!r}: one of {', '.join(SHAPES)}, or a list of them")
        if shapes is not None and out["stamps"]["refs"] is not None:
            raise FX.FxError(f"{w}: give `sprites` or `shape`, not both")
        d = st_grid.get("double")
        if d is not None:
            _table(FX, d, ("times",), f"{w} double")
            d = {"times": _times(FX, d.get("times") or [], f"{w} double times")}
            if not d["times"] or len(d["times"]) > 8:
                raise FX.FxError(f"{w} double: 1 to 8 `times` (the copies double ON each)")
        tn = st_grid.get("turn", 0.0)
        tn = [tn] if isinstance(tn, (str, int, float)) else list(tn)
        if not tn or any(not (t in TURNS or (isinstance(t, (int, float)) and not isinstance(t, bool))) for t in tn):
            raise FX.FxError(f"{w}: turn = {st_grid.get('turn')!r}: degrees counter-clockwise or one of "
                             f"{', '.join(TURNS)}, or a list of them (stamp by stamp, in turn)")
        lit = st_grid.get("lit")
        out["stamps"].update(shape=shapes, color=FX._colours(st_grid.get("color", "gold"), palette, f"{w} color"),
                             double=d, turn=[float(TURNS.get(t, t)) for t in tn],
                             lit=None if lit is None else FX._num(lit, f"{w} lit", 0.02, 30.0))
    if out["bucket"] is not None:
        w = f"{what} bucket"
        p = bu_grid.get("pattern", "flat")
        if p not in PATTERNS:
            raise FX.FxError(f"{w}: pattern {p!r} is none of {', '.join(PATTERNS)}")
        out["bucket"].update(pattern=p, ground=FX._colour(bu_grid.get("ground", "base"), palette, f"{w} ground"),
                             cells=FX._num(bu_grid.get("cells", 2), f"{w} cells", 1, 16, integer=True))
    out["pencil"] = [_pencil(FX, p, palette, f"{what} pencil") for p in _list(FX, out["pencil"], f"{what} pencil")]
    out["brush"] = [_brush(FX, b, out, palette, f"{what} brush") for b in _list(FX, out["brush"], f"{what} brush")]
    out["van"] = None
    pic = out["picture"]
    if pic is not None:
        if not isinstance(pic, (list, tuple)) or not pic or not all(isinstance(k, (list, tuple)) and len(k) == 2
                                                                   for k in pic):
            raise FX.FxError(f"{what}: picture = {pic!r}: expected [[t, scale], ...]")
        keys = sorted((FX._num(t, f"{what} picture"), FX._num(s, f"{what} picture scale", 0.1, 1.0)) for t, s in pic)
        out["picture"] = keys


def _list(FX, v, what):
    if v is None:
        return []
    items = [v] if isinstance(v, dict) else v
    if not isinstance(items, (list, tuple)) or not all(isinstance(x, dict) for x in items):
        raise FX.FxError(f"{what} = {v!r}: expected a table or a list of them")
    return items


def _pencil(FX, v, palette, w):
    _table(FX, v, PENCIL, w)
    p = {**PENCIL, **v}
    if (p["shape"] is None) == (p["points"] is None):
        raise FX.FxError(f"{w}: give a `shape` ({', '.join(STROKES)}) or `points` ([[x, y], ...] frame fractions)")
    if p["shape"] is not None and p["shape"] not in STROKES:
        raise FX.FxError(f"{w}: shape {p['shape']!r} is none of {', '.join(STROKES)}")
    if p["t"] is None:
        raise FX.FxError(f"{w}: `t` (the clip second the line starts) is required")
    pts = None if p["points"] is None else [FX._pair(q, f"{w} points") for q in p["points"]]
    if pts is not None and len(pts) < 2:
        raise FX.FxError(f"{w}: points: at least two")
    return {"shape": p["shape"], "points": pts, "at": FX._pair(p["at"], f"{w} at"),
            "size": FX._num(p["size"], f"{w} size", 0.02, 1.5), "t": FX._num(p["t"], f"{w} t"),
            "dur": FX._num(p["dur"], f"{w} dur", 0.05, 20.0), "color": FX._colour(p["color"], palette, w),
            "width": FX._num(p["width"], f"{w} width", 0.5, 12.0), "wobble": FX._num(p["wobble"], f"{w} wobble", 0.0, 0.3),
            "seed": FX._num(p["seed"], f"{w} seed", lo=0, integer=True), "angle": FX._num(p["angle"], f"{w} angle")}


def _brush(FX, v, fx, palette, w):
    _table(FX, v, BRUSH, w)
    b = {**BRUSH, **v}
    if b["at"] is None:
        raise FX.FxError(f"{w}: `at` is required: {{point = \"<expression>\"}} (a scene point) or [x, y]")
    if b["kind"] not in BRUSHES:
        raise FX.FxError(f"{w}: kind {b['kind']!r} is none of {', '.join(BRUSHES)}")
    a = FX._num(fx["from"] if b["from"] is None else b["from"], f"{w} from")
    z = FX._num(fx["to"] if b["to"] is None else b["to"], f"{w} to")
    if b["sheet"] is not None and (not isinstance(b["sheet"], str) or b["at"] is None or not isinstance(b["at"], dict)):
        raise FX.FxError(f"{w}: sheet = {b['sheet']!r}: the name of the sheet whose live sticker the point rides "
                         f"(with at = {{point = ...}})")
    return {"at": FX._center(b["at"], f"{w} at"), "kind": b["kind"], "from": a, "to": z, "sheet": b["sheet"],
            "life": FX._num(b["life"], f"{w} life", 0.05, 5.0), "color": FX._colours(b["color"], palette, w)}


# ---------------------------------------------------------------------------------------------------- its layout
def _snap(x, c):
    return float(round(x / c) * c)


def grid_layout(fx, size):
    """The pixel style's chrome in a frame of `size` (w, h), every edge on the grid: {side ("left" or "bottom"), cell,
    unit (px per px at 1080 on the short side), size, canvas (x0, y0, x1, y1), bar (the top bar), tools [(tool, box)]
    (the column's or the row's buttons, GRID_TOOLS's order), tray (the options' panel under the canvas), swatches
    [box], slots [(cx, cy)] and slot (the chart's stickers' middles and side), home (where the glove rests)}. With the
    tools on the left the canvas runs from below the bar down to SAFE's 78 % (9:16) with the tray and the strip under
    it; along the bottom the canvas runs to the tray, the strip and a row of tools under it."""
    w, h = float(size[0]), float(size[1])
    c = cell_of(fx["grid"], size)
    k = min(w, h) / 1080.0
    m = _snap(16 * k, c) or c
    side = "bottom" if fx["toolbar"] == "bottom" else "left"
    bar = (0.0, 0.0, w, _snap(max(SAFE[0] * h - 3 * m, 56 * k), c))
    tall = h > TALL * w
    n = len(GRID_TOOLS)
    sw_h = _snap(64 * k, c)
    tray_h = _snap(150 * k, c)
    if side == "left":
        col = _snap(150 * k, c)
        y1 = _snap(SAFE[1] * h, c) if tall else _snap(h - 2 * m - tray_h - sw_h - m, c)
        canvas = (col + m, bar[3] + m, w - m, y1)
        tray = (canvas[0], y1 + m, w - m, y1 + m + tray_h)
        strip = (canvas[0], tray[3] + m, w - m, tray[3] + m + sw_h)
        b = min(col - 2 * m, (h - bar[3] - 2 * m - (n - 1) * m) / n)
        b = float(int(b / c) * c)
        gap = float(int(((strip[3] - bar[3] - m) - n * b) / max(n - 1, 1) / c) * c)
        gap = max(min(gap, 4 * m), c)
        x0 = _snap(0.5 * (col + m) - 0.5 * b, c)
        tools = [(t, (x0, bar[3] + m + i * (b + gap), x0 + b, bar[3] + m + i * (b + gap) + b))
                 for i, t in enumerate(GRID_TOOLS)]
    else:
        b = float(int(min((w - 2 * m - (n - 1) * c * 2) / n, 120 * k) / c) * c)
        gap = max(float(int((w - 2 * m - n * b) / max(n - 1, 1) / c) * c), 2.0 * c)
        row = (h - m - b, h - m)
        strip = (m, row[0] - m - sw_h, w - m, row[0] - m)
        y1 = strip[1] - 2 * m - tray_h
        if tall:                                     # what a tool does stays above the safe area's floor
            y1 = min(y1, _snap(SAFE[1] * h, c))
        canvas = (m, bar[3] + m, w - m, y1)
        tray = (m, y1 + m, w - m, strip[1] - m)
        x0 = _snap(0.5 * w - 0.5 * (n * b + (n - 1) * gap), c)
        tools = [(t, (x0 + i * (b + gap), row[0], x0 + i * (b + gap) + b, row[1])) for i, t in enumerate(GRID_TOOLS)]
    sn = lambda box: tuple(_snap(v, c) for v in box)                                  # noqa: E731
    canvas, tray, strip = sn(canvas), sn(tray), sn(strip)
    tools = [(t, sn(box)) for t, box in tools]
    ns = len(fx["swatches"])
    sw = float(int(min((strip[2] - strip[0] - 2 * m) / ns - c, sw_h * 1.6) / c) * c)
    sx = _snap(0.5 * (strip[0] + strip[2]) - 0.5 * (ns * (sw + c) - c), c)
    swatches = [(sx + i * (sw + c), strip[1] + c, sx + i * (sw + c) + sw, strip[3] - c) for i in range(ns)]
    slots, slot = [], 0.0
    if fx["chart"] is not None:
        ns = fx["chart"]["slots"]
        room = tray[2] - tray[0] - 2 * m
        per = min(room / ns, tray[3] - tray[1] - 2 * m)
        slot = float(int(per * 0.86 / c) * c)
        x = 0.5 * (tray[0] + tray[2]) - 0.5 * per * (ns - 1)
        cy = 0.5 * (tray[1] + tray[3])
        slots = [(_snap(x + i * per, c), _snap(cy, c)) for i in range(ns)]
    x0, y0, x1, y1 = canvas
    return {"side": side, "cell": c, "unit": k, "size": (w, h), "canvas": canvas, "bar": bar, "tools": tools,
            "tray": tray, "strip": strip, "swatches": swatches, "slots": slots, "slot": slot, "button": b,
            "home": (_snap(x0 + 0.78 * (x1 - x0), c), _snap(y0 + 0.82 * (y1 - y0), c))}


def chrome_in(fx, t):
    """How far the chrome is in at clip second `t`: 0 (gone) .. 1 (in place), past 1 as it pops; None when it is not
    shown at all. It arrives ON `in` (popping or sliding over `move` s before it) and leaves from `out`; a firecracker
    with `chrome = true` takes it away with the picture ON its `at`."""
    ch = fx["chrome"]
    if ch is None:
        return None
    a = fx["from"] if ch["in"] is None else ch["in"]
    z = chrome_out(fx)
    if z is not None and t >= z:
        if ch["leave"] == "cut":
            return 0.0
        u = (t - z) / ch["move"]
        return 0.0 if u >= 1.0 else 1.0 - TW.ease(u, "in")
    if ch["in"] is None or t >= a:
        return 1.0
    u = (t - (a - ch["move"])) / ch["move"]
    if u <= 0.0 or ch["enter"] == "cut":
        return 0.0
    return _pop(u) if ch["enter"] == "pop" else TW.ease(u, "out")


def chrome_out(fx):
    """The clip second the chrome leaves: its `out`, or a firecracker's or a van's with `chrome = true` before it; None
    when it stays."""
    z = fx["chrome"]["out"]
    for e in fx["eraser"]:
        if e["chrome"] and e["mode"] in ("boom", "van") and (z is None or e["at"] < z):
            z = e["at"]
    return z


def picture_scale(fx, t):
    """The picture's scale at clip second `t` from `picture`'s keys: each held until PICTURE_EASE s (at most half the
    time between them) before the next, then eased into it, arriving ON its time; 1 without keys."""
    keys = fx.get("picture")
    if not keys:
        return 1.0
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, a), (tb, b) in zip(keys, keys[1:]):
        if t < tb:
            d = min(PICTURE_EASE, 0.5 * (tb - ta))
            if t <= tb - d:
                return a
            return a + (b - a) * TW.ease((t - (tb - d)) / d, "inout")
    return keys[-1][1]


# ---------------------------------------------------------------------------------------------------- doubling
def tiling(n, rect):
    """How `n` (a power of two) copies tile `rect` (x0, y0, x1, y1) edge to edge: (cols, rows), both powers of two,
    the cells as near square as they can be."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    best = None
    k = n.bit_length() - 1
    for a in range(k + 1):
        cols, rows = 1 << a, 1 << (k - a)
        r = abs(math.log((w / cols) / (h / rows)))
        if best is None or r < best[0]:
            best = (r, cols, rows)
    return best[1], best[2]


def doubling(times, rect, spot):
    """A stamp that doubles ON each of `times`: (cols, rows, order, origin). The last count, 2 ** len(times), tiles
    `rect` in cols x rows cells; `order` [(col, row) offsets] lists the copies in the order they come, so that the first
    2 ** k of them are where the tiling will have them after the k-th time and spread evenly over it (each doubling
    halves the step along the axis with more cells to go); `origin` the cell nearest `spot` (px), the first copy's."""
    n = 1 << len(times)
    cols, rows = tiling(n, rect)
    order = [(0, 0)]
    sx, sy = cols, rows
    while len(order) < n:
        if sx >= sy and sx > 1:
            sx //= 2
            order += [((a + sx) % cols, b) for a, b in order]
        else:
            sy //= 2
            order += [(a, (b + sy) % rows) for a, b in order]
    cw, chh = (rect[2] - rect[0]) / cols, (rect[3] - rect[1]) / rows
    oc = int(min(max((spot[0] - rect[0]) // cw, 0), cols - 1))
    orow = int(min(max((spot[1] - rect[1]) // chh, 0), rows - 1))
    return cols, rows, order, (oc, orow)


def copies_at(times, t):
    """How many copies a doubling stamp shows at clip second `t` (1 before its first time) and how far the newest
    have flown out of their parents (0..1, ON the time 1)."""
    k = sum(1 for x in times if x <= t)
    nxt = times[k] if k < len(times) else None
    if nxt is not None and t > nxt - DOUBLE_IN:
        return 1 << (k + 1), TW.ease((t - (nxt - DOUBLE_IN)) / DOUBLE_IN, "out")
    return 1 << k, 1.0


# ---------------------------------------------------------------------------------------------------- strokes
def stroke(shape, n=160):
    """A pencil's shape as one line, (m, 2) points about the origin, about 1 across, y down: `star` five points in one
    stroke, `spiral` three turns out from the middle, `heart`, `circle`, `check`, `hanamaru` (a spiral of three turns
    and a ring of five petal loops round it, drawn on in one go)."""
    if shape == "star":
        a = -0.5 * math.pi + np.arange(6) * 4.0 * math.pi / 5.0
        corners = 0.5 * np.stack([np.cos(a), np.sin(a)], 1)
        return _densify(corners, n)
    if shape == "circle":
        a = np.linspace(-0.5 * math.pi, 1.55 * math.pi, n)
        return 0.5 * np.stack([np.cos(a), np.sin(a)], 1)
    if shape == "spiral":
        u = np.linspace(0.0, 1.0, n)
        a = u * 3.0 * 2.0 * math.pi
        return 0.5 * u[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
    if shape == "heart":
        a = np.linspace(0.0, 2.0 * math.pi, n)
        x = 16 * np.sin(a) ** 3
        y = -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))
        return np.stack([x, y + 2.5], 1) / 34.0
    if shape == "check":
        return _densify(np.array([[-0.45, 0.0], [-0.15, 0.35], [0.45, -0.4]]), n)
    if shape == "hanamaru":
        u = np.linspace(0.0, 1.0, n)
        a = u * 3.0 * 2.0 * math.pi
        spiral = 0.27 * u[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
        b = np.linspace(0.0, 2.0 * math.pi, 2 * n)
        r = 0.36 + 0.14 * np.abs(np.sin(2.5 * b))            # five petals: the ring scalloped out and back
        ring = np.stack([r * np.cos(b + a[-1]), r * np.sin(b + a[-1])], 1)
        return np.vstack([spiral, ring])
    raise ValueError(shape)


def _densify(p, n):
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])], 1)


def wobble(path, amount, seed):
    """`path` (m, 2) wobbled as a small child's mouse line wobbles: a slow wander across it, a few waves of random
    length and phase along it, `amount` its size in the path's units; fixed by `seed` (it does not boil)."""
    if amount <= 0.0 or len(path) < 3:
        return path
    rng = np.random.default_rng([seed, 41])
    d = np.gradient(path, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)[:, None]
    s = _lengths(path)
    s = s / max(s[-1], 1e-9)
    off = np.zeros(len(path))
    for f, a in ((rng.uniform(1.5, 3.0), 1.0), (rng.uniform(5.0, 9.0), 0.45), (rng.uniform(14.0, 22.0), 0.2)):
        off += a * np.sin(2.0 * math.pi * f * s + rng.uniform(0.0, 2.0 * math.pi))
    along_ = np.sin(2.0 * math.pi * rng.uniform(2.0, 4.0) * s + rng.uniform(0.0, 6.3)) * 0.4
    return path + amount * (off[:, None] * nrm + along_[:, None] * d / np.maximum(
        np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None])


# ---------------------------------------------------------------------------------------------------- drawn shapes
def outline(shape, n=40):
    """A drawn stamp's outline about the origin, about 1 across, y down: [(k, 2) polygons] (a footprint is two: the
    sole and the heel); `hanamaru` is a line (stroke), not a polygon."""
    if shape == "star":
        a = -0.5 * math.pi + np.arange(10) * math.pi / 5.0
        r = np.where(np.arange(10) % 2 == 0, 0.5, 0.21)
        return [np.stack([r * np.cos(a), r * np.sin(a) + 0.03], 1)]
    if shape == "heart":
        return [stroke("heart", n)[:-1] * 1.15]
    if shape == "check":
        return [np.array([[-0.5, -0.02], [-0.3, -0.2], [-0.13, 0.03], [0.32, -0.5], [0.5, -0.32], [-0.13, 0.42]])]
    if shape == "arrow":
        return [np.array([[-0.5, -0.14], [0.08, -0.14], [0.08, -0.4], [0.5, 0.0], [0.08, 0.4], [0.08, 0.14],
                          [-0.5, 0.14]])]
    if shape == "footprint":
        a = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        sole = np.stack([0.21 * np.cos(a) + 0.02 * np.sin(a) ** 2, 0.3 * np.sin(a) - 0.17], 1)
        heel = np.stack([0.15 * np.cos(a), 0.15 * np.sin(a) + 0.33], 1)
        return [sole, heel]
    raise ValueError(shape)
