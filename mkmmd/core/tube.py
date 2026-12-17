"""The tube: a picture on a screen in the scene seen as a picture tube at close range, and the light it throws, bpy-free
(docs/design.md: Frame effects, The tube): `[[fx]] kind = "tube"` checked and timed. mkr-post draws it (fx/tube.rs;
mkmmd.gpufx.tube plans each frame): there is no CPU path.

Over the screen's own coverage (`screen`: object patterns, the layer mk render draws beside the frames) the picture as it
reaches the effect (a clip keyed into the glass, its pixels left crisp) gets a faint dark line under each of its `rows`
picture rows (`lines`: how dark), counted down the screen's height on this frame, and round the glass a soft glow of its
own colours (`glow`: how strong; `spread`: how far, frame heights). With `light` the screen lights what `objects` covers
(her face and hands): tinted toward `color` at most `level` of the way (keys, 0 .. 1; a dark is never lifted), moved by
`flicker` of it by a per-frame `curve` (a project JSON file and the dotted path of its list of one number a clip frame:
a game's brightness), falling off with the distance from the screen's middle over `reach` frame heights."""
KINDS = ("tube",)
KEYS = {"tube": {"screen", "rows", "lines", "glow", "spread", "light", "seed"}}
DEFAULTS = {"tube": {"rows": 200, "lines": 0.22, "glow": 0.35, "spread": 0.05, "light": None, "seed": 1}}
LIGHT = {"objects": None, "color": "#9cc0ff", "level": 0.2, "curve": None, "flicker": 0.08, "reach": 0.6, "at": None}


def _fx():
    from . import framefx as FX
    return FX


def normalize(spec, out, palette, what):
    """A tube entry's own keys checked and filled in, in place."""
    FX = _fx()
    from . import stitch as SX
    if "screen" not in spec:
        raise FX.FxError(f"{what}: give `screen`, the object patterns of the glass the picture is on")
    out["screen"] = SX._patterns(out["screen"], f"{what} screen")
    out["rows"] = FX._num(out["rows"], f"{what} rows", 1, 4096, integer=True)
    out["lines"] = FX._num(out["lines"], f"{what} lines", 0.0, 1.0)
    out["glow"] = FX._num(out["glow"], f"{what} glow", 0.0, 4.0)
    out["spread"] = FX._num(out["spread"], f"{what} spread", 0.0, 1.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", 0, 2 ** 31 - 1, integer=True)
    li = out["light"]
    if li is None:
        return
    if not isinstance(li, dict):
        raise FX.FxError(f"{what}: light = {li!r}: expected {{objects, color, level, curve, reach}}")
    extra = sorted(set(li) - set(LIGHT))
    if extra:
        raise FX.FxError(f"{what} light: unknown {extra} (known: {sorted(LIGHT)})")
    li = {**LIGHT, **li}
    if li["objects"] is None:
        raise FX.FxError(f"{what} light: give `objects`, the patterns of what the screen lights (her face, her hands)")
    out["light"] = {"objects": SX._patterns(li["objects"], f"{what} light objects"),
                    "color": FX._colour(li["color"], palette, f"{what} light color"),
                    "level": FX._keys(li["level"], f"{what} light level"),
                    "curve": SX._curve(li["curve"], f"{what} light curve"),
                    "flicker": FX._num(li["flicker"], f"{what} light flicker", 0.0, 1.0),
                    "reach": FX._num(li["reach"], f"{what} light reach", 0.01, 10.0),
                    "at": None if li["at"] is None else _at(li["at"], f"{what} light at")}


def _at(v, what):
    """The light's own place in the scene: a world point [x, y, z] or {point = "<mk q expression>"}."""
    from .turn import _point
    at = _point(v.get("point") if isinstance(v, dict) and set(v) == {"point"} else v, what)
    if at["mode"] != "point":
        raise _fx().FxError(f"{what} = {v!r}: a world point [x, y, z] or {{point = \"<mk q expression>\"}} (the "
                            f"screen's middle)")
    return at


def points(fx):
    """[(key, expression)]: the light's own place (x<i>l), seen through the camera of the shot in the cut."""
    li = fx.get("light")
    return [] if li is None or li["at"] is None else [(f"x{fx['index']}l", li["at"]["expr"])]


def figures(fx):
    """The layers a tube reads besides the picture: the screen's, and what its light falls on ({objects})."""
    out = [{"objects": fx["screen"]}]
    if fx["light"] is not None:
        out.append({"objects": fx["light"]["objects"]})
    return out


def light_level(fx, t, k, fps):
    """The light's level at clip second `t`, clip frame `k` (the most share of the way a lit colour is tinted toward the
    light's, 0 .. 1): its keys, moved by the curve's smoothed value there by `flicker` of it (1 - flicker at 0)."""
    li = fx["light"]
    level = _fx().strength({"strength": li["level"]}, t)
    if li["curve"] is not None:
        from .colorkey import curve_levels
        lv = curve_levels(li["curve"], fps)
        level *= 1.0 - li["flicker"] + li["flicker"] * float(lv[min(max(int(k), 0), len(lv) - 1)])
    return min(max(level, 0.0), 1.0)


def inline(data, root):
    """The `light.curve` file of every tube entry read into it (in place, its `values`), as a stitch's floats curve."""
    import json
    from pathlib import Path
    for fx in data.get("fx") or []:
        c = fx.get("light") if isinstance(fx, dict) and fx.get("kind") in KINDS else None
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
