"""The canvas's pixel look, bpy-free (docs/design.md: Frame effects, Pixels and screens): `[[fx]] kind = "pixels"` and
`kind = "screens"` checked and timed. mkr-post draws them (fx/pixels.rs, fx/screens.rs; mkmmd.gpufx.pixels, screens):
there is no CPU path, `mk post --gpu` only.

    pixels   the picture redrawn on a grid of canvas pixels (`grid` px at 1080 on the frame's short side, from its
             top-left corner), every cell one flat colour: the most common of its samples, never their mean. Its figure
             (a `sheet`'s live sticker, or the cut's own shot's `objects`) wears a canvas pixel of `outline` and a
             checker drop `shadow`; its shade stays its second tone or a checker with its lit tone (`shade`); `lines`
             between its parts. The ground is kept, or (`ground = "dither"`) the palette's `ramp` in ordered dither at
             `fps` pictures a second. ON each `pop` the figure is a stamp landing: pressed flat and wide (`press` s
             before the time, flattest ON it), springing to its height within `spring` s, sparkles thrown off it.
             `mask` keeps the figure or the ground as it was; `strength` below 1 is a coarser grid (16, then 8 canvas
             px, then `grid`), never a mix.
    screens  a wall of toy televisions on the same grid: ON `times[0]` one set pops in inside the entry's `rect` (the
             whole frame without one), and ON each later time the count is `counts`' next (1, 2, 4, 8, 16), the sets
             tiling the rect (the columns or the rows doubled in turn, the rect's long side first) so the last fills it
             edge to edge, each new set landing as a stamp does; each set shows a clip of `clips` (dealt in order,
             mirrored on the second round) in the palette's dither at `fps` pictures a second. With `mask = "ground"`
             the figure (`sheet` or `objects`) stays in front. `set = "roundel"` draws each set as a round badge
             instead (a disc in its colour, a `ring` round it, an upright window showing the clip).
"""
import math

KINDS = ("pixels", "screens")
_DITHER = {"ramp", "warmth", "lean", "levels", "fps"}
_FIGURE = {"sheet", "objects", "mask"}
KEYS = {"pixels": {"grid", "ground", "shade", "lines", "outline", "shadow", "pop", "press", "spring", "squash",
                   "sparkles", "colors", "ink"} | _DITHER | _FIGURE,
        "screens": {"grid", "clips", "times", "counts", "in", "loop", "set", "bodies", "ring", "line", "knob", "shadow"}
        | _DITHER | _FIGURE}
_DITHER_DEFAULTS = {"ramp": "warmth", "warmth": 2.2, "lean": 0.0, "levels": [0.04, 0.96], "fps": 12.0}
DEFAULTS = {"pixels": {"grid": 4, "ground": "keep", "shade": "tone", "lines": False, "outline": "text", "ink": "text",
                       "shadow": {"color": "text", "offset": [2, 2]}, "pop": [], "press": 0.05, "spring": 0.12,
                       "squash": [1.4, 0.55], "sparkles": 12, "colors": ["gold", "surface"], "sheet": None,
                       "mask": None, **_DITHER_DEFAULTS},
            "screens": {"grid": 4, "counts": [1, 2, 4, 8, 16], "in": 0.0, "loop": True, "set": "tv",
                        "bodies": ["rose", "pine", "iris", "gold", "foam", "love"], "ring": "base", "line": "text",
                        "knob": "surface",
                        "shadow": {"color": "text", "offset": [1, 1]}, "sheet": None, "mask": None,
                        **_DITHER_DEFAULTS}}
GROUNDS = ("keep", "dither")
SETS = ("tv", "roundel")    # a toy television; a round badge with an upright window
SHADES = ("tone", "dither")
RAMP_NAMES = ("cool", "warm", "warmth")
MASKS = ("figure", "ground")
COARSE = (16, 8)            # canvas px of the grids a strength below 1 goes through, coarsest first
SPARK_LIFE = 0.45           # s a pop's sparkles fly
SPARK_REACH = (1.05, 1.7)   # where they fly: from and to, in half the figure's box from its middle


def _fx():
    from . import framefx as FX          # framefx imports this module: its helpers are there by the time this runs
    return FX


def _ramps(v, palette, what):
    """`ramp`: "cool", "warm" (mkmmd.core.table.RAMPS'), "warmth" (each cell's warmth picks between the two) or a
    ramp of its own (2 to 8 colours dark to light, or [[u, colour], ...]): {mode, cool, warm} each ramp {colors, at}."""
    from . import table as TB
    FX = _fx()
    cool = TB._ramp_by(FX, TB.RAMPS["cool"], palette, what, "cool")
    warm = TB._ramp_by(FX, TB.RAMPS["warm"], palette, what, "warm")
    if isinstance(v, str):
        if v not in RAMP_NAMES:
            raise FX.FxError(f"{what}: ramp {v!r} is none of {', '.join(RAMP_NAMES)}, nor a ramp of colours")
        return {"mode": RAMP_NAMES.index(v), "cool": cool, "warm": warm}
    return {"mode": 0, "cool": TB._ramp_by(FX, v, palette, what, "ramp"), "warm": warm}


def _figure(spec, out, what, masks):
    """The figure an entry keeps or redraws: a sheet's live sticker (`sheet`: its `name`) or the cut's own shot's
    (`objects`); `mask` one of `masks` (None: the whole picture) needs one of them."""
    FX = _fx()
    if out["sheet"] is not None and "objects" in spec:
        raise FX.FxError(f"{what}: the figure is a sheet's live sticker (`sheet`) or the cut's own (`objects`), not both")
    if out["sheet"] is not None and (not isinstance(out["sheet"], str) or not out["sheet"].strip()):
        raise FX.FxError(f"{what}: sheet = {out['sheet']!r}: the `name` of a sheet with a live sticker")
    part = out["mask"]
    if part is not None and part not in masks:
        raise FX.FxError(f"{what}: mask {part!r} is none of {', '.join(masks)}")
    if "objects" in spec:
        objs = [spec["objects"]] if isinstance(spec["objects"], str) else spec["objects"]
        if not isinstance(objs, (list, tuple)) or not objs or not all(isinstance(p, str) and p.strip() for p in objs):
            raise FX.FxError(f"{what}: objects = {spec['objects']!r}: expected object patterns, a list or one")
        out["objects"] = list(objs)
    elif part is not None and out["sheet"] is None:
        raise FX.FxError(f"{what}: a `mask` needs the figure: a `sheet`'s live sticker or the cut's own `objects`")
    out["part"] = part
    # the cut's own figure layer is drawn for an entry with a mask (core.framefx.uses_figure): one with `objects`
    out["mask"] = (part or "figure") if "objects" in spec else None


def _dither(out, palette, what):
    FX = _fx()
    out["ramp"] = _ramps(out["ramp"], palette, what)
    out["warmth"] = FX._num(out["warmth"], f"{what} warmth", 0.0, 20.0)
    out["lean"] = FX._num(out["lean"], f"{what} lean", -1.0, 1.0)
    lo, hi = FX._pair(out["levels"], f"{what} levels")
    if not 0.0 <= lo < hi <= 1.0:
        raise FX.FxError(f"{what}: levels = {out['levels']!r}: [lo, hi] of the luma, 0 <= lo < hi <= 1")
    out["levels"] = [lo, hi]
    out["fps"] = FX._num(out["fps"], f"{what} fps", 1.0, 240.0)


def _shadow(v, palette, what):
    """`shadow`: false, or {color, offset: [dx, dy] canvas pixels} over the default."""
    FX = _fx()
    if v is False or v is None:
        return None
    if not isinstance(v, dict):
        raise FX.FxError(f"{what}: shadow = {v!r}: false, or {{color, offset = [dx, dy]}} (canvas pixels)")
    d = {"color": "text", "offset": [2, 2], **v}
    off = [FX._num(x, f"{what} shadow offset", -16, 16, integer=True) for x in FX._pair(d["offset"], f"{what} shadow")]
    return {"color": FX._colour(d["color"], palette, f"{what} shadow color"), "offset": [int(x) for x in off]}


def _times(v, what, name):
    FX = _fx()
    if not isinstance(v, (list, tuple)):
        raise FX.FxError(f"{what}: {name} = {v!r}: a list of clip seconds")
    got = [FX._num(t, f"{what} {name}") for t in v]
    if any(b <= a for a, b in zip(got, got[1:])):
        raise FX.FxError(f"{what}: {name} = {v!r}: rising")
    return got


def normalize(spec, out, palette, what):
    """A pixels or screens entry's own keys checked and filled in, in place (`out` has the kind's defaults under
    `spec`)."""
    FX = _fx()
    out["grid"] = FX._num(out["grid"], f"{what} grid", 1, 64, integer=True)
    out["back"] = FX._colour("base", palette, f"{what} back")     # the ground where none is to be read
    _dither(out, palette, what)
    if out["kind"] == "pixels":
        _figure(spec, out, what, MASKS)
        if out["ground"] not in GROUNDS:
            raise FX.FxError(f"{what}: ground {out['ground']!r} is none of {', '.join(GROUNDS)}")
        if out["shade"] not in SHADES:
            raise FX.FxError(f"{what}: shade {out['shade']!r} is none of {', '.join(SHADES)}")
        if not isinstance(out["lines"], bool):
            raise FX.FxError(f"{what}: lines is true or false (a canvas pixel of outline between her parts)")
        out["outline"] = None if out["outline"] is False else FX._colour(out["outline"], palette, f"{what} outline")
        out["ink"] = None if out["ink"] is False else FX._colour(out["ink"], palette, f"{what} ink")
        out["shadow"] = _shadow(out["shadow"], palette, what)
        out["pop"] = _times(out["pop"], what, "pop")
        out["press"] = FX._num(out["press"], f"{what} press", 0.0, 2.0)
        out["spring"] = FX._num(out["spring"], f"{what} spring", 1.0 / 240.0, 2.0)
        sx, sy = FX._pair(out["squash"], f"{what} squash")
        if not (sx > 0 and 0 < sy <= 1.5):
            raise FX.FxError(f"{what}: squash = {out['squash']!r}: [wider, flatter] at the stamp's press, e.g. [1.4, 0.55]")
        out["squash"] = [sx, sy]
        out["sparkles"] = FX._num(out["sparkles"], f"{what} sparkles", 0, 64, integer=True)
        cols = out["colors"] if isinstance(out["colors"], (list, tuple)) else [out["colors"]]
        if not cols:
            raise FX.FxError(f"{what}: colors: the sparkles' colours, one or more")
        out["colors"] = [FX._colour(c, palette, f"{what} colors") for c in cols]
        return
    _figure(spec, out, what, ("ground",))
    clips = spec.get("clips")
    if not isinstance(clips, (list, tuple)) or not clips or not all(isinstance(c, str) and c.strip() for c in clips):
        raise FX.FxError(f"{what}: clips = {clips!r}: the clips the sets show, slugs or files, one or more")
    out["clips"] = list(clips)
    if "times" not in spec:
        raise FX.FxError(f"{what}: times: when the sets land, ON each the count is `counts`' next")
    out["times"] = _times(out["times"], what, "times")
    counts = out["counts"]
    if not isinstance(counts, (list, tuple)) or not all(isinstance(c, int) and not isinstance(c, bool) for c in counts):
        raise FX.FxError(f"{what}: counts = {counts!r}: whole numbers, each double the one before")
    if not counts or counts[0] != 1 or any(b != 2 * a for a, b in zip(counts, counts[1:])) or counts[-1] > 64:
        raise FX.FxError(f"{what}: counts = {counts!r}: 1, 2, 4, ... each double the one before (64 at most)")
    if len(out["times"]) != len(counts):
        raise FX.FxError(f"{what}: {len(out['times'])} times for {len(counts)} counts: one time a count")
    out["counts"] = list(counts)
    out["in"] = FX._num(out["in"], f"{what} in", 0.0)
    if not isinstance(out["loop"], bool):
        raise FX.FxError(f"{what}: loop is true or false")
    bodies = out["bodies"] if isinstance(out["bodies"], (list, tuple)) else [out["bodies"]]
    if not bodies:
        raise FX.FxError(f"{what}: bodies: the sets' colours, one or more")
    out["bodies"] = [FX._colour(c, palette, f"{what} bodies") for c in bodies]
    out["line"] = FX._colour(out["line"], palette, f"{what} line")
    if out["set"] not in SETS:
        raise FX.FxError(f"{what}: set {out['set']!r} is none of {', '.join(SETS)}")
    if out["set"] == "tv" and "ring" in spec:
        raise FX.FxError(f"{what}: ring: a roundel's (`set = \"roundel\"`), a television has none")
    if out["set"] == "roundel" and "knob" in spec:
        raise FX.FxError(f"{what}: knob: a television's, a roundel (`set = \"roundel\"`) has none")
    out["ring"] = FX._colour(out["ring"], palette, f"{what} ring")
    out["knob"] = FX._colour(out["knob"], palette, f"{what} knob")
    out["shadow"] = _shadow(out["shadow"], palette, what)


# ---------------------------------------------------------------- shared rules
def cell(grid, size):
    """A canvas pixel of `grid` px at 1080 on the short side, in px of a frame of `size` (w, h): at least 1, a half
    rounded up (grid 5 at 540 wide is 3 px, not Python's even 2)."""
    return max(1, int(math.floor(grid * min(size) / 1080.0 + 0.5)))


def grid_at(fx, s):
    """The grid (canvas px at 1080) the pixel look is drawn on at strength `s` (0 < s): COARSE's grids on the way in,
    each a third of the way, then the entry's own (never finer than it)."""
    steps = [g for g in COARSE if g > fx["grid"]] + [fx["grid"]]
    k = min(int(s * len(steps)), len(steps) - 1) if s < 1.0 else len(steps) - 1
    return steps[k]


def squash(fx, t):
    """(x, y) the figure is squashed by at clip second `t` (1, 1 at rest): flattest from `press` s before a pop ON it,
    springing back to its height over `spring` s with a little overshoot."""
    sx0, sy0 = fx["squash"]
    for p in fx["pop"]:
        if p - fx["press"] <= t < p:
            return sx0, sy0
        if p <= t < p + fx["spring"]:
            u = (t - p) / fx["spring"]
            k = math.cos(1.5 * math.pi * u) * (1.0 - u) ** 2
            return 1.0 + (sx0 - 1.0) * k, 1.0 + (sy0 - 1.0) * k
    return 1.0, 1.0


def sparks(fx, t):
    """The sparkles thrown off the figure at `t`: [(u, v) in half its box from its middle, arm (cells: 0 a dot),
    colour index], from `press` s before each pop for SPARK_LIFE s, on a ring flying out and easing, the last third
    blinking."""
    n = fx["sparkles"]
    out = []
    for i, p in enumerate(fx["pop"]):
        age = t - (p - fx["press"])
        if n == 0 or not 0.0 <= age < SPARK_LIFE:
            continue
        u = age / SPARK_LIFE
        if u > 2.0 / 3.0 and int(age * 30.0) % 2 == 1:
            continue
        r = SPARK_REACH[0] + (SPARK_REACH[1] - SPARK_REACH[0]) * (1.0 - (1.0 - u) ** 3)
        for k in range(n):
            a = 2.0 * math.pi * (k + 0.5 * (i % 2)) / n + 0.35 * math.sin(7.3 * k + 1.7 * i)
            rk = r * (1.0 + 0.12 * math.sin(3.1 * k + i))
            out.append(((rk * math.cos(a), -abs(rk * math.sin(a)) if k % 3 else rk * math.sin(a)),
                        (3, 2, 0)[k % 3], k % len(fx["colors"])))
    return out


def layout(count, rect_px):
    """(columns, rows) of `count` sets over a rect of `rect_px` (w, h): from one, each doubling doubles the columns or
    the rows in turn, the rect's long side first, so a square count fills it n x n."""
    cols = rows = 1
    wide = rect_px[0] >= rect_px[1]
    k = 0
    while cols * rows < count:
        if (k % 2 == 0) == wide:
            cols *= 2
        else:
            rows *= 2
        k += 1
    return cols, rows


SET_GROW = 2.0      # a set of a wall short of its full count, at most this many times a full wall's set across


def tiles(count, rect_cells, most=None, square=False):
    """The tiles (cells: x0, y0, x1, y1) of `count` sets over the rect `rect_cells` (x0, y0, x1, y1), row by row: the
    rect cut into layout(count)'s columns and rows at whole cells. With `most` (the wall's full count) every set keeps
    the shape of a full wall's set (never stretched): as large as its place allows, at most SET_GROW times that set,
    in the middle of its place; the full wall is edge to edge. A `square` set (a roundel) is the largest square of a
    full wall's tile, its tile short of the full count square."""
    x0, y0, x1, y1 = rect_cells
    cols, rows = layout(count, (x1 - x0, y1 - y0))
    xs = [x0 + (x1 - x0) * i // cols for i in range(cols + 1)]
    ys = [y0 + (y1 - y0) * j // rows for j in range(rows + 1)]
    out = [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for j in range(rows) for i in range(cols)][:count]
    if most is None or count >= most:
        return out
    fc, fr = layout(most, (x1 - x0, y1 - y0))
    fw, fh = (x1 - x0) / fc, (y1 - y0) / fr
    if square:
        fw = fh = min(fw, fh)
    sized = []
    for a, b, c, d in out:
        k = min((c - a) / fw, (d - b) / fh, SET_GROW)
        sw, sh = max(int(round(fw * k)), 1), max(int(round(fh * k)), 1)
        sx, sy = a + (c - a - sw) // 2, b + (d - b - sh) // 2
        sized.append((sx, sy, sx + sw, sy + sh))
    return sized


def count_at(fx, t):
    """How many sets a screens entry shows at clip second `t`: `counts`' entry of the last of its `times` at or
    before it (0 before the first)."""
    k = sum(1 for at in fx["times"] if at <= t)
    return fx["counts"][k - 1] if k else 0
