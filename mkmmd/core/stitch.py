"""Stitch: the finished picture as counted cross-stitch on cloth, bpy-free (docs/design.md: Frame effects, Stitch):
`[[fx]] kind = "stitch"` checked and timed. mkr-post draws it (fx/stitch.rs; mkmmd.gpufx.stitch plans each frame):
there is no CPU path, `mk post` on the GPU only.

The frame is cut into square cells `cell` px (at 1080 on the short side) on a grid of the cloth's holes; each cell's
colour is the picture's there drawn to the nearest of the floss `colors` (2 to 16), stitched as an X of two thread
strokes; where the picture is the `ground` colour, or the layer of `bare` objects covers the cell, the cloth shows
(an even-weave in `cloth`, its holes at the cells' corners). What `keep` names is never stitched: its own pixels are
laid over the cells as one couched thread with its shadow on the cloth. The cells' small irregularities are drawn
anew on each step (`rate` a second from the clip's first frame, `seed`): a held pose is still, a new one newly
stitched. `coverage` (keys) is how much of it is stitched, in a needle's order: row by row away from `start`, each
row from the start's column out; under the cells not stitched the picture is left as it is.

`floats` (the smear): on each of its `times` (the notes, each with its strength) runs of cells along a row let go into
one long loose stitch, anchored where the picture's colour changes along the row, trailing the other way from the
cell's own motion (the library's optical flow on the frames, `dir` where nothing moves), sagging and casting a soft
shadow on the cloth, for `life` seconds; their share and length rise with `level` (keys, times a per-frame `curve`).
`slip` (the mosh): blocks of `block` cells keep the stitches they had and are dragged whole, a cell at a time, along
the picture's motion (the same flow), each block slipping or not for `hold` steps at a time, more of them as `level`
rises. `wash`: light from `angle` and a `level` (keys) bleach the floss toward the cloth from that side, the cells
thinning to single strokes, then to bare cloth."""
import math

KINDS = ("stitch",)
KEYS = {"stitch": {"cell", "colors", "half", "cloth", "ground", "bare", "keep", "full", "rate", "seed", "coverage",
                   "start", "floats", "slip", "wash", "spare", "center", "light"}}
DEFAULTS = {"stitch": {"cell": 12.0, "half": None, "cloth": "base", "ground": None, "bare": None, "keep": None,
                       "full": None, "rate": 12.0, "seed": 1, "coverage": 1.0, "start": [0.5, 0.5], "floats": None,
                       "slip": None, "wash": None, "spare": 0.0, "light": None}}
GROUND = {"tolerance": 0.08}    # a `ground`'s colour distance (RGB over sqrt 3) a cell's colour may lie within
FLOATS = {"level": 1.0, "curve": None, "length": 10.0, "life": 0.5, "sag": 0.8, "share": 0.08, "dir": -1}
SLIP = {"level": 0.0, "block": 3, "hold": 2}
WASH = {"level": 0.0, "angle": 0.0, "spread": 0.6}
CURVE = {"smooth": 0.05}
COLORS = 16                     # the most floss colours (mkr-post fx/stitch.rs), and of the half stitch's own
HALF = 8
LIGHT = 4                       # the most stops of the wash's light
LIVE = 8                        # the most notes whose floats a frame draws, the newest


def _fx():
    from . import framefx as FX         # framefx imports this module: its helpers are there by the time this runs
    return FX


def _patterns(v, what):
    FX = _fx()
    objs = [v] if isinstance(v, str) else v
    if not isinstance(objs, (list, tuple)) or not objs or not all(isinstance(o, str) and o.strip() for o in objs):
        raise FX.FxError(f"{what} = {v!r}: object patterns, a list or one")
    return list(objs)


def _table(v, defaults, what, extra=()):
    FX = _fx()
    v = {} if v is True else v
    if not isinstance(v, dict) or set(v) - set(defaults) - set(extra):
        raise FX.FxError(f"{what} = {v!r}: expected a table of {', '.join(sorted(set(defaults) | set(extra)))}")
    return {**defaults, **v}


def _curve(c, what):
    FX = _fx()
    if c is None:
        return None
    if not isinstance(c, dict) or set(c) - {"file", "path", "smooth", "values"}:
        raise FX.FxError(f"{what} = {c!r}: expected {{file, path, smooth}} (a project JSON file and the dotted path of "
                         f"its list of one number a clip frame)")
    vals = c.get("values")
    if not (isinstance(vals, (list, tuple)) and vals and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals)):
        src = f"{c.get('path')!r} in {c.get('file')!r}" if "file" in c else "values"
        raise FX.FxError(f"{what}: {src} is not a list of numbers (one a clip frame)")
    return {"values": [float(x) for x in vals],
            "smooth": FX._num(c.get("smooth", CURVE["smooth"]), f"{what} smooth", 0.0, 10.0)}


def normalize(spec, out, palette, what):
    """A stitch entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    if "colors" not in spec:
        raise FX.FxError(f"{what}: give the floss `colors` (2 to {COLORS} colours: the palette's slots)")
    cols = FX._colours(out["colors"], palette, f"{what} colors")
    if not 2 <= len(cols) <= COLORS:
        raise FX.FxError(f"{what}: colors: {len(cols)} colours, 2 to {COLORS}")
    out["colors"] = cols
    if out["half"] is not None:
        half = FX._colours(out["half"], palette, f"{what} half")
        if len(half) > HALF:
            raise FX.FxError(f"{what}: half: {len(half)} colours, at most {HALF}")
        out["half"] = half
    out["cloth"] = FX._colour(out["cloth"], palette, f"{what} cloth")
    if out["half"] is not None and not out["full"]:
        raise FX.FxError(f"{what}: half: the half stitch's floss needs `full` (the objects in full cross)")
    if out["light"] is not None and out["wash"] is None:
        raise FX.FxError(f"{what}: light: the light is the wash's: give a `wash`")
    if out["light"] is not None:
        out["light"] = FX._colours(out["light"], palette, f"{what} light")
        if len(out["light"]) > LIGHT:
            raise FX.FxError(f"{what}: light: {len(out['light'])} stops, at most {LIGHT} (the dawn's colours toward "
                             f"the sunlit cloth)")
    out["cell"] = FX._num(out["cell"], f"{what} cell", 4.0, 64.0)
    g = out["ground"]
    if g is not None:
        g = g if isinstance(g, dict) else {"color": g}
        if set(g) - {"color", "tolerance"} or "color" not in g:
            raise FX.FxError(f"{what}: ground = {out['ground']!r}: a colour or {{color, tolerance}}")
        out["ground"] = {"color": FX._colour(g["color"], palette, f"{what} ground"),
                         "tolerance": FX._num(g.get("tolerance", GROUND["tolerance"]), f"{what} ground tolerance",
                                              0.0, 1.0)}
    for k in ("bare", "keep", "full"):
        if out[k] is not None:
            out[k] = _patterns(out[k], f"{what} {k}")
    out["rate"] = FX._num(out["rate"], f"{what} rate", 0.5, 120.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", lo=0, integer=True)
    out["coverage"] = FX._keys(out["coverage"], f"{what} coverage")
    out["start"] = [FX._num(x, f"{what} start", 0.0, 1.0) for x in FX._pair(out["start"], f"{what} start")]
    out["spare"] = FX._num(out["spare"], f"{what} spare", 0.0, 1.0)
    if out["spare"] > 0.0:
        if spec.get("center") is None:
            raise FX.FxError(f"{what}: spare = {out['spare']}: give the point it spares, `center` ([x, y] or "
                             f"{{point = \"<expression>\"}})")
        out["center"] = FX._center(spec["center"], f"{what} center")
    else:
        out.pop("center", None)
    if out["floats"] is not None:
        f = _table(out["floats"], FLOATS, f"{what} floats", ("times",))
        times = f.get("times")
        if not isinstance(times, (list, tuple)) or not times:
            raise FX.FxError(f"{what}: floats times: the notes, clip seconds or [t, strength] pairs")
        notes = []
        for n in times:
            if isinstance(n, (list, tuple)) and len(n) != 2:
                raise FX.FxError(f"{what}: floats times: {n!r}: a clip second or [t, strength]")
            t, s = (n[0], n[1]) if isinstance(n, (list, tuple)) else (n, 1.0)
            notes.append([FX._num(t, f"{what} floats times"), FX._num(s, f"{what} floats strength", 0.0, 4.0)])
        out["floats"] = {"times": sorted(notes), "level": FX._keys(f["level"], f"{what} floats level"),
                         "curve": _curve(f["curve"], f"{what} floats curve"),
                         "length": FX._num(f["length"], f"{what} floats length", 1.0, 80.0),
                         "life": FX._num(f["life"], f"{what} floats life", 0.01, 10.0),
                         "sag": FX._num(f["sag"], f"{what} floats sag", 0.0, 8.0),
                         "share": FX._num(f["share"], f"{what} floats share", 0.0, 1.0),
                         "dir": FX._num(f["dir"], f"{what} floats dir", -1, 1, integer=True)}
        if out["floats"]["dir"] == 0:
            raise FX.FxError(f"{what}: floats dir: -1 (to the left) or 1 (to the right)")
    if out["slip"] is not None:
        s = _table(out["slip"], SLIP, f"{what} slip")
        out["slip"] = {"level": FX._keys(s["level"], f"{what} slip level"),
                       "block": FX._num(s["block"], f"{what} slip block", 1, 16, integer=True),
                       "hold": FX._num(s["hold"], f"{what} slip hold", 1, 120, integer=True)}
    if out["wash"] is not None:
        w = _table(out["wash"], WASH, f"{what} wash")
        out["wash"] = {"level": FX._keys(w["level"], f"{what} wash level"),
                       "angle": FX._num(w["angle"], f"{what} wash angle"),
                       "spread": FX._num(w["spread"], f"{what} wash spread", 0.0, 4.0)}


def inline(data, root):
    """The `floats.curve` file of every stitch entry read into it (in place, its `values`), the path taken from the
    project's root; a file or a path that is not there leaves it out, and the check names it."""
    import json
    from pathlib import Path
    for fx in data.get("fx") or []:
        c = fx.get("floats") if isinstance(fx, dict) and fx.get("kind") in KINDS else None
        c = c.get("curve") if isinstance(c, dict) else None
        if not isinstance(c, dict) or not isinstance(c.get("file"), str) or not isinstance(c.get("path"), str):
            continue
        p = Path(c["file"]).expanduser()
        try:
            v = json.loads((p if p.is_absolute() else Path(root) / p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for k in c["path"].split("."):
            v = v.get(k) if isinstance(v, dict) else None
        c["values"] = v


def figures(fx):
    """The layers a stitch reads besides the picture: its `keep`, `bare` and `full` objects' ({objects}, as a
    collage's figure is named for its layer)."""
    return [{"objects": fx[k]} for k in ("keep", "bare", "full") if fx.get(k)]


def _at(keys, t):
    return _fx().strength({"strength": keys}, t)


def float_level(f, t, k, fps):
    """The floats' level at clip second `t`, clip frame `k`: the keys there times the curve's smoothed value (the
    nearest end outside it)."""
    level = _at(f["level"], t)
    c = f["curve"]
    if c is not None:
        from .colorkey import curve_levels
        lv = curve_levels(c, fps)
        level *= float(lv[min(max(int(k), 0), len(lv) - 1)])
    return max(level, 0.0)


def plan(fx, t, k, fps):
    """What a stitch draws at clip second `t`, clip frame `k`: {coverage, step, level (the floats'), floats [[note,
    age s, strength], ...] (the notes whose floats are out, newest last), slip, wash} (levels 0..1)."""
    step = int(math.floor(k * fx["rate"] / fps + 1e-9))
    out = {"coverage": min(max(_at(fx["coverage"], t), 0.0), 1.0), "step": step, "level": 0.0, "floats": [],
           "slip": 0.0, "wash": 0.0}
    f = fx["floats"]
    if f is not None:
        out["level"] = float_level(f, t, k, fps)
        live = [[j, t - t0, s] for j, (t0, s) in enumerate(f["times"]) if t0 <= t + 1e-9 and t - t0 < f["life"]]
        out["floats"] = live[-LIVE:] if out["level"] > 0.0 else []
    if fx["slip"] is not None:
        out["slip"] = min(max(_at(fx["slip"]["level"], t), 0.0), 1.0)
    if fx["wash"] is not None:
        out["wash"] = min(max(_at(fx["wash"]["level"], t), 0.0), 1.0)
    return out
