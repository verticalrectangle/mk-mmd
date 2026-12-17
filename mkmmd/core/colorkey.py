"""Colour keys pushed too far, bpy-free (docs/design.md: Frame effects, Keys pushed too far): `[[fx]] kind = "key"`
checked and timed. The picture work is mkmmd/colorkey.py.

A colour of the picture (`color`, by default the palette's `base`) is keyed out and what lies behind shows through: a
video (`clip`, fitted to cover the frame, mkmmd.footage, or seen through a `view` and given a true-colour `grade`), a
flat colour (`back`), the cut's own frame `delay` frames before, or a named sky's picture (`sky`: that sky is then
drawn through its keys alone). The key is meant to be pushed past clean: a pixel is keyed fully within `tolerance` of
the colour, not at all past `tolerance` + `soft` (the distance measured in RGB, in the chroma plane alone or in
brightness alone: `space`), and each of the red, green and blue planes keys at its own tolerance (`split`), so the
edge of the key comes apart into colour fringes; `bands` crushes the matte into that many hard steps, `gain` pushes the
planes of what shows through, `spill` stains what is left near the key in a colour, and `burn` keeps the key of the
frames before, fading, so moving edges smear into one another. The tolerance moves with its keys (`[[t, v], ...]`, as
a `strength`), with a stem's loudness (`follow`, the song's voice pouring the world in while it sings) and on the hits
(`pump` on a `lane`, dying away over `decay`), and with a `spread` it is lower the further a pixel lies past the key's
front, so the key opens out from there: from a `center` (a scene point too) or an `edge` of the frame, the front
`reach` (keys over clip seconds) away from it, or along a wedge `angle` degrees wide aimed at a `target`, its tip
`reach` of the way there. `color` itself may move: keys over clip seconds that step on their second or `travel` to it,
and a colour `pick`ed from the picture under a point at a second. `block` reads the key in blocks as a keyer reads
4:2:0 video, `noise` shakes its tolerance a few times a second and `ember` burns the pixels just short of keying in
the palette's warm colours. A `mask` keeps it off the figure (`ground`) or on it alone (`figure`). With a `drift` the
key's three planes drift apart: each of red, green and blue is read and laid from its own place, `distance` frame
heights away along its own way (three ways 120 degrees apart, turning by `turn`), the distance scaled by a per-frame
curve of the project (`curve`) and stepped up on given seconds (`steps`). What shows through may also be another shot
of the project on the same frame (`plate`, its plate as mk render draws it). Both are drawn by mkr-post alone."""
import math

import numpy as np

KINDS = ("key",)
SPACES = ("rgb", "chroma", "luma")               # how far a pixel is from the key colour: all of it, its hue and
#                                                  saturation alone (BT.709 Cb Cr), its brightness alone
SOURCES = ("clip", "back", "delay", "sky", "mend", "plate")   # what shows through: a video, a flat colour, the cut's
#                                                  frame before, a named sky's picture, the picture mended across the
#                                                  figure, another shot of the project on the same frame (its plate)
EDGES = ("top", "bottom", "left", "right")       # the frame's edges a front may run in from
FOLLOW = {"stem": "vocals", "amount": 0.2, "smooth": 0.12, "range": 24.0, "timeline": "audio/timeline.json"}
SPILL = {"amount": 0.5, "reach": 0.15}
NOISE = {"amount": 0.05, "size": 24.0, "rate": 6.0, "seed": 1}
EMBER = {"colors": ["gold", "rose", "love"], "width": 0.012, "reach": 0.12, "glow": 0.6}   # a thin burning edge
DRIFT = {"distance": 0.02, "turn": 0.0, "angles": [90.0, 210.0, 330.0], "curve": None, "steps": [], "step": 0.25,
         "trail": None}
DRIFT_TRAIL = {"count": 6, "every": 2, "fade": 0.8}   # a drift's trail: copies, frames between them, each one's weight
CURVE = {"smooth": 0.1}                          # the seconds a drift's curve is smoothed over (a Gaussian's sigma)
PICK = {"size": 9.0}                             # px at 1080: the patch a colour is picked as the median of
ATTACK = 0.02                                    # seconds a pump rises over on its hit (then exp(-age / decay))
SAMPLES = ("smooth", "nearest")                   # how a clip is scaled into the frame (`sample`)
KEYS = {"key": {"color", "space", "tolerance", "soft", "split", "bands", "burn", "fade", "clip", "in", "rate", "loop",
                "focus", "mirror", "back", "delay", "gain", "spill", "follow", "pump", "decay", "times", "lane",
                "min_db", "every", "mask", "objects", "center", "spread", "edge", "target", "angle", "reach", "block",
                "noise", "ember", "sky", "view", "grade", "mend", "plate", "drift", "outline", "sample", "on", "grow"}}
DEFAULTS = {"key": {"color": "base", "space": "rgb", "tolerance": 0.15, "soft": 0.1, "split": 0.0, "bands": 0,
                    "burn": 0, "fade": 0.7, "in": 0.0, "rate": 1.0, "loop": False, "focus": [0.5, 0.5],
                    "mirror": False, "back": None, "delay": 0, "gain": [1.0, 1.0, 1.0], "spill": None,
                    "follow": None, "pump": 0.0, "decay": 0.25, "min_db": None, "every": 1, "mask": None,
                    "center": None, "spread": 0.0, "edge": None, "target": None, "angle": 30.0, "reach": None,
                    "block": 0.0, "noise": None, "ember": None, "sky": None, "view": None, "grade": None,
                    "mend": None, "plate": None, "drift": None, "outline": None, "sample": "smooth", "on": None,
                    "grow": 0.0}}
GROWN = ("edge", "target", "reach", "noise", "ember", "sky", "view", "grade", "mend", "outline")   # what FrameFx._key
#                                                                                    does not draw
UNPORTED = ("mend",)                              # what of a grown key mkr-post does not draw (mkmmd.gpufx.key)


def _fx():
    from . import framefx as FX          # framefx imports this module: its helpers are there by the time this runs
    return FX


def normalize(spec, out, palette, what):
    """A key's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    out["color"], out["colors"] = _color(FX, out["color"], palette, what, out)
    if out["space"] not in SPACES:
        raise FX.FxError(f"{what}: space {out['space']!r} is none of {', '.join(SPACES)}")
    out["tolerance"] = FX._keys(out["tolerance"], f"{what} tolerance")
    out["soft"] = FX._num(out["soft"], f"{what} soft", 0.0, 2.0)
    out["spread"] = FX._num(out["spread"], f"{what} spread", 0.0, 200.0)
    if out["sample"] not in SAMPLES:
        raise FX.FxError(f"{what}: sample = {out['sample']!r}: one of {', '.join(map(repr, SAMPLES))} (how its clip is "
                         f"scaled: smooth, or each pixel the clip's nearest, a game's pixels kept hard)")
    _front(FX, spec, out, what)
    s = out["split"]
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        s = FX._num(s, f"{what} split", -1.0, 1.0)
        out["split"] = [s, 0.0, -s]                   # red keys wider, blue narrower: the fringes run red, white, blue
    elif isinstance(s, (list, tuple)) and len(s) == 3:
        out["split"] = [FX._num(x, f"{what} split", -1.0, 1.0) for x in s]
    else:
        raise FX.FxError(f"{what}: split = {s!r}: expected a number or [red, green, blue] tolerance offsets")
    out["bands"] = FX._num(out["bands"], f"{what} bands", 0, 64, integer=True)
    out["burn"] = FX._num(out["burn"], f"{what} burn", 0, 60, integer=True)
    out["fade"] = FX._num(out["fade"], f"{what} fade", 0.0, 1.0)
    given = [k for k in SOURCES if spec.get(k) not in (None, 0)]
    if len(given) != 1:
        raise FX.FxError(f"{what}: give one of `clip` (a video), `back` (a colour), `delay` (frames before), `sky` (a "
                         f"sky's name), `mend` (true: the picture mended across the figure) or `plate` (a shot's name: "
                         f"its picture on the same frame) for what shows through "
                         f"the key{'' if not given else ', not ' + ' and '.join(given)}")
    out["source"] = given[0]
    if out["source"] == "clip":
        FX._clip_keys(out, what)
        _seen(FX, spec, out, palette, what)
    else:
        loose = sorted(k for k in ("in", "rate", "loop", "focus", "mirror", "view", "grade", "on") if k in spec)
        if loose:
            raise FX.FxError(f"{what}: {', '.join(loose)} are a clip's: give the `clip` or none of them")
    if out["source"] == "back":
        out["back"] = FX._colour(out["back"], palette, f"{what} back")
    if out["source"] == "delay":
        out["delay"] = FX._num(out["delay"], f"{what} delay", 1, 600, integer=True)
    if out["source"] == "sky" and (not isinstance(out["sky"], str) or not out["sky"].strip()):
        raise FX.FxError(f"{what}: sky = {out['sky']!r}: the `name` of a `kind = \"sky\"` entry")
    if out["source"] == "plate" and (not isinstance(out["plate"], str) or not out["plate"].strip()):
        raise FX.FxError(f"{what}: plate = {out['plate']!r}: the name of a [[shot]] (its picture on the same frame)")
    g = out["gain"]
    if not (isinstance(g, (list, tuple)) and len(g) == 3):
        raise FX.FxError(f"{what}: gain = {g!r}: expected [red, green, blue] multipliers")
    out["gain"] = [FX._num(x, f"{what} gain", 0.0, 8.0) for x in g]
    out["spill"] = _spill(FX, out["spill"], palette, what)
    out["follow"] = _follow(FX, out["follow"], what)
    out["pump"] = FX._num(out["pump"], f"{what} pump", -2.0, 2.0)
    out["decay"] = FX._num(out["decay"], f"{what} decay", 0.01, 10.0)
    FX._hits(spec, out, what, required=False)
    hits = bool(out.get("times")) or out.get("lane") is not None
    if out["pump"] != 0.0 and not hits:
        raise FX.FxError(f"{what}: a pump widens the key on the hits: give `times` or a `lane`")
    if out["pump"] == 0.0 and hits:
        raise FX.FxError(f"{what}: hits (`times`, `lane`) pump the key: give the `pump` (tolerance added on a hit)")
    FX._mask(spec, out, what, also=out["outline"] is True)   # an outline front of `objects` reads their layer too
    if out["source"] == "mend" and (out["mend"] is not True or out["mask"] != "figure"):
        raise FX.FxError(f"{what}: mend = true fills the figure in from round it (a wire taken out): give mask = "
                         f"\"figure\" and its `objects`")
    out["block"] = FX._num(out["block"], f"{what} block", 0.0, 256.0)
    out["noise"] = _noise(FX, out["noise"], what)
    out["ember"] = _ember(FX, out["ember"], palette, what)
    out["drift"] = _drift(FX, out["drift"], what)
    if out["outline"] is not None and out["ember"] is not None:
        raise FX.FxError(f"{what}: an outline front opens round the figure, an ember burns round a hole: one or the other")
    if out["drift"] is not None and out["ember"] is not None:
        raise FX.FxError(f"{what}: a drift moves the planes apart and an ember burns round the hole: one or the other")
    if out["source"] == "mend" and (out["drift"] is not None or out["outline"] is not None):
        raise FX.FxError(f"{what}: a mend is drawn on the CPU, a drift and an outline front by mkr-post alone: one or "
                         f"the other")


def _front(FX, spec, out, what):
    """The key's front: with a `spread` the tolerance falls by it for every frame height a pixel lies past the front, a
    ring `reach` (keys, frame heights) round the `center`, a line `reach` in from an `edge`, a wedge `angle` degrees
    wide from the centre toward a `target`, its tip `reach` (keys, a share of the way) along it, or with `outline` the
    outline of a figure (`true`: the key's `objects`; or object patterns of its own, so a `mask` may keep the key off
    another figure): a pixel `reach` (keys, frame heights; times a drift's level) or nearer to her keys, the front
    running out round her as her contours do (mkr-post alone)."""
    lone = [k for k in ("center", "edge", "target", "reach", "angle", "outline") if k in spec]
    if out["spread"] <= 0.0:
        if lone:
            raise FX.FxError(f"{what}: {lone[0]} is where a key with a `spread` opens from: give the spread (tolerance "
                             f"lost for every frame height past its front)")
        return
    if out["outline"] is not None:
        o = out["outline"]
        o = [o] if isinstance(o, str) else o
        if not (o is True or (isinstance(o, (list, tuple)) and o and all(isinstance(p, str) and p.strip() for p in o))):
            raise FX.FxError(f"{what}: outline = {out['outline']!r}: true (the figure of `objects`) or object patterns "
                             f"of its own: the front runs out from that figure's outline")
        out["outline"] = True if o is True else list(o)
        both = [k for k in ("center", "edge", "target", "angle") if k in spec]
        if both:
            raise FX.FxError(f"{what}: an outline front runs out from the figure: leave out {both[0]}")
        out["reach"] = None if out["reach"] is None else FX._keys(out["reach"], f"{what} reach")
        return
    if out["edge"] is not None:
        if out["edge"] not in EDGES:
            raise FX.FxError(f"{what}: edge {out['edge']!r} is none of {', '.join(EDGES)}")
        both = [k for k in ("center", "target") if k in spec]
        if both:
            raise FX.FxError(f"{what}: a front runs in from an `edge` or opens from a `center`: leave out {both[0]}")
    else:                                            # the key opens from a point: tolerance lost with the distance
        out["center"] = FX._center([0.5, 0.5] if out["center"] is None else out["center"], f"{what} center")
    if out["target"] is not None:
        out["target"] = FX._center(out["target"], f"{what} target")
        out["angle"] = FX._num(out["angle"], f"{what} angle", 0.5, 179.0)
    elif "angle" in spec:
        raise FX.FxError(f"{what}: angle is a wedge's, aimed at a `target`: give the target")
    out["reach"] = None if out["reach"] is None else FX._keys(out["reach"], f"{what} reach")


def _seen(FX, spec, out, palette, what):
    """A key's clip seen through a `view` (a table's camera, keys over clip seconds) and given a true-colour `grade`
    (mkmmd.core.table.true_grade: the clip's own colours, its darkest lifted to a floor)."""
    from . import onquad as OQ
    from . import table as TB
    out["on"] = OQ.normalize(out["on"], what)
    out["grow"] = FX._num(out["grow"], f"{what} grow", 0.0, 32.0)    # px at 1080 the matte reaches past its colour
    if out["on"] is not None:
        both = [k for k in ("focus", "mirror", "view") if k in spec]
        if both:
            raise FX.FxError(f"{what}: {', '.join(both)}: `on` lays the clip on its object in the frame: leave them out")
    if out["view"] is not None:
        both = [k for k in ("focus", "mirror") if k in spec]
        if both:
            raise FX.FxError(f"{what}: {', '.join(both)}: a `view` places the clip in the frame: leave them out")
        out["view"] = TB._view(FX, out["view"], what)
    if out["grade"] is not None:
        if not isinstance(out["grade"], dict):
            raise FX.FxError(f"{what}: grade = {out['grade']!r}: a table of a true-colour grade's keys (floor, "
                             f"saturation, gamma, gain)")
        out["grade"] = TB.true_grade(FX, out["grade"], palette, f"{what} grade")


def _color(FX, v, palette, what, out):
    """`color`: (a colour, None), or (None, keys): a pick `{pick, at, size}` alone, or `[{t, color | pick, at, size,
    travel}, ...]` over clip seconds, each held from its `t` until the next, which steps in on its own `t` or, with a
    `travel` (s), sets off that long before it and arrives on it. A pick is the median of a `size` px (at 1080) patch
    of the picture at clip second `at` as it reached the key (the key's `t`, or the span's first second; inside the
    span) under a point, `[x, y]` of the frame or `{point = "<expression>"}`."""
    if isinstance(v, dict):
        v = [{"t": out["from"], **v}]
    elif not (isinstance(v, (list, tuple)) and v and all(isinstance(k, dict) for k in v)):
        return FX._colour(v, palette, f"{what} color"), None
    keys = []
    for k in v:
        extra = sorted(set(k) - {"t", "color", "pick", "at", "size", "travel"})
        if extra:
            raise FX.FxError(f"{what}: color: unknown keys {extra} (known: t, color, pick, at, size, travel)")
        if "t" not in k:
            raise FX.FxError(f"{what}: color: {k!r} has no `t` (clip seconds)")
        if ("color" in k) == ("pick" in k):
            raise FX.FxError(f"{what}: color: a key is a `color` or a `pick` from the picture, one of them")
        t = FX._num(k["t"], f"{what} color t")
        key = {"t": t, "color": None, "pick": None, "at": None, "size": None,
               "travel": FX._num(k.get("travel", 0.0), f"{what} color travel", 0.0, 60.0)}
        if "color" in k:
            lone = sorted(x for x in ("at", "size") if x in k)
            if lone:
                raise FX.FxError(f"{what}: color: {', '.join(lone)} are a pick's")
            key["color"] = FX._colour(k["color"], palette, f"{what} color")
        else:
            key["pick"] = FX._center(k["pick"], f"{what} color pick")
            at = FX._num(k.get("at", max(t, out["from"])), f"{what} color at")
            if not out["from"] - 1e-9 <= at < out["to"]:
                raise FX.FxError(f"{what}: color: a pick reads the cut's frame at {at:g}, outside the key's span "
                                 f"({out['from']:g}..{out['to']:g}): give an `at` inside it")
            key["at"] = at
            key["size"] = FX._num(k.get("size", PICK["size"]), f"{what} color size", 1.0, 200.0)
        keys.append(key)
    keys.sort(key=lambda k: k["t"])
    if any(a["t"] == b["t"] for a, b in zip(keys, keys[1:])):
        raise FX.FxError(f"{what}: color: two keys at the same second")
    return None, keys


def _noise(FX, v, what):
    """`noise`: true or {amount, size, rate, seed}: smooth noise of `size` px cells (at 1080) adds up to `amount` to the
    tolerance, redrawn `rate` times a second."""
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict) or set(v) - set(NOISE):
        raise FX.FxError(f"{what}: noise = {v!r}: expected true or {{{', '.join(NOISE)}}}")
    f = {**NOISE, **v}
    return {"amount": FX._num(f["amount"], f"{what} noise amount", 0.0, 2.0),
            "size": FX._num(f["size"], f"{what} noise size", 1.0, 2000.0),
            "rate": FX._num(f["rate"], f"{what} noise rate", 0.0, 60.0),
            "seed": FX._num(f["seed"], f"{what} noise seed", lo=0, integer=True)}


def _ember(FX, v, palette, what):
    """`ember`: true or {colors, width, reach, glow}: the pixels within `reach` (a colour distance) of keying and within
    `width` frame heights of the hole burn, `colors` running out from the hole (`gold`, `rose`, `love`), their light
    spilling round them by `glow`."""
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict) or set(v) - set(EMBER):
        raise FX.FxError(f"{what}: ember = {v!r}: expected true or {{{', '.join(EMBER)}}}")
    f = {**EMBER, **v}
    cols = f["colors"]
    if isinstance(cols, str) or not isinstance(cols, (list, tuple)) or not 1 <= len(cols) <= 4:
        raise FX.FxError(f"{what}: ember colors = {cols!r}: 1 to 4 colours, the one nearest the hole first")
    return {"colors": [FX._colour(c, palette, f"{what} ember colors") for c in cols],
            "width": FX._num(f["width"], f"{what} ember width", 1e-4, 1.0),
            "reach": FX._num(f["reach"], f"{what} ember reach", 1e-3, 2.0),
            "glow": FX._num(f["glow"], f"{what} ember glow", 0.0, 4.0)}


def _drift(FX, v, what):
    """`drift`: true or {distance, turn, angles, curve, steps, step}: each plane read and laid `distance` (frame heights;
    a number or keys over clip seconds) away along its own way, `angles` (red, green, blue: degrees counter-clockwise
    from the frame's right) turned `turn` degrees (keys too), the distance times the level of a per-frame `curve`
    (`{file, path, smooth}`: the list of one number a clip frame at `path`, dotted, in the project's JSON `file`, read
    into the entry as `values` when the project is loaded (inline); or `{values, smooth}`; smoothed over `smooth` s;
    1 without) plus `step` for each of the clip seconds `steps` passed (a level stepped up there and held)."""
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict) or set(v) - set(DRIFT):
        raise FX.FxError(f"{what}: drift = {v!r}: expected true or {{{', '.join(DRIFT)}}}")
    f = {**DRIFT, **v}
    dist = FX._keys(f["distance"], f"{what} drift distance")
    if any(not 0.0 <= x <= 1.0 for _, x in dist):
        raise FX.FxError(f"{what}: drift distance: frame heights, 0..1")
    a = f["angles"]
    if not (isinstance(a, (list, tuple)) and len(a) == 3):
        raise FX.FxError(f"{what}: drift angles = {a!r}: expected [red, green, blue] degrees")
    st = f["steps"]
    if not isinstance(st, (list, tuple)):
        raise FX.FxError(f"{what}: drift steps = {st!r}: a list of clip seconds")
    c = f["curve"]
    if c is not None:
        if not isinstance(c, dict) or set(c) - {"file", "path", "smooth", "values"}:
            raise FX.FxError(f"{what}: drift curve = {c!r}: expected {{file, path, smooth}} (a project JSON file and "
                             f"the dotted path of its list of one number a clip frame) or {{values, smooth}}")
        vals = c.get("values")
        if not (isinstance(vals, (list, tuple)) and vals and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals)):
            src = f"{c.get('path')!r} in {c.get('file')!r}" if "file" in c else "values"
            raise FX.FxError(f"{what}: drift curve: {src} is not a list of numbers (one a clip frame)")
        c = {"values": [float(x) for x in vals],
             "smooth": FX._num(c.get("smooth", CURVE["smooth"]), f"{what} drift curve smooth", 0.0, 10.0)}
    tr = f["trail"]
    if tr is not None and tr is not False:
        tr = {} if tr is True else tr
        if not isinstance(tr, dict) or set(tr) - set(DRIFT_TRAIL):
            raise FX.FxError(f"{what}: drift trail = {f['trail']!r}: expected true or {{count, every, fade}}")
        tr = {**DRIFT_TRAIL, **tr}
        tr = {"count": FX._num(tr["count"], f"{what} drift trail count", 1, 16, integer=True),
              "every": FX._num(tr["every"], f"{what} drift trail every", 1, 30, integer=True),
              "fade": FX._num(tr["fade"], f"{what} drift trail fade", 0.0, 1.0)}
    else:
        tr = None
    return {"distance": dist, "turn": FX._keys(f["turn"], f"{what} drift turn"),
            "angles": [FX._num(x, f"{what} drift angles") for x in a], "curve": c,
            "steps": sorted(FX._num(x, f"{what} drift steps") for x in st),
            "step": FX._num(f["step"], f"{what} drift step", -10.0, 10.0), "trail": tr}


def inline(data, root):
    """The `drift.curve` file of every key read into the entry (in place, its `values`), the path taken from the
    project's root; a file or a path that is not there leaves it out, and the check names it."""
    import json
    from pathlib import Path
    for fx in data.get("fx") or []:
        c = fx.get("drift") if isinstance(fx, dict) and fx.get("kind") in KINDS else None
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


def curve_levels(curve, fps):
    """A drift curve's values smoothed by a Gaussian of its `smooth` s at `fps` (the ends repeated), kept in it."""
    memo = curve.get("levels")
    if memo is not None and memo[0] == fps:
        return memo[1]
    x = np.asarray(curve["values"], np.float64)
    sigma = curve["smooth"] * fps
    if sigma > 0.25:
        r = int(math.ceil(3.0 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        x = np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), mode="valid")
    curve["levels"] = (fps, x)
    return x


def drift_level(fx, t, k, fps):
    """A drifting key's level at clip second `t`, clip frame `k`: its curve's value there (the nearest end outside it;
    1 without a curve) plus `step` for each of its `steps` passed."""
    d = fx["drift"]
    level = 1.0
    if d["curve"] is not None:
        lv = curve_levels(d["curve"], fps)
        level = float(lv[min(max(int(k), 0), len(lv) - 1)])
    return level + d["step"] * sum(1 for s in d["steps"] if s <= t + 1e-9)


def drift_at(fx, t, k, height, fps):
    """[[dx, dy], ...] px (x right, y down) each plane of a drifting key is moved by at clip second `t`, clip frame `k`
    (drift_level there), on a frame `height` px tall."""
    FX = _fx()
    d = fx["drift"]
    r = FX.strength({"strength": d["distance"]}, t) * drift_level(fx, t, k, fps) * height
    turn = FX.strength({"strength": d["turn"]}, t)
    return [[r * math.cos(math.radians(a + turn)), -r * math.sin(math.radians(a + turn))] for a in d["angles"]]


def _spill(FX, v, palette, what):
    """`spill`: a colour, or {color, amount, reach}: what is left of the picture near the key stained toward the
    colour, by `amount` (0.5) where it all but keys, fading out `reach` (0.15) further from the key colour."""
    if v is None:
        return None
    if not isinstance(v, dict):
        v = {"color": v}
    extra = sorted(set(v) - {"color", "amount", "reach"})
    if extra or "color" not in v:
        raise FX.FxError(f"{what}: spill = {v!r}: expected a colour or {{color, amount, reach}}")
    f = {**SPILL, **v}
    return {"color": FX._colour(f["color"], palette, f"{what} spill"),
            "amount": FX._num(f["amount"], f"{what} spill amount", 0.0, 1.0),
            "reach": FX._num(f["reach"], f"{what} spill reach", 0.001, 2.0)}


def _follow(FX, v, what):
    """`follow`: {stem, amount, smooth, range, timeline}: the tolerance grows by `amount` times the stem's loudness,
    0 at `range` dB under its loud passages, 1 at them, smoothed over `smooth` s (mkmmd.core.framefx.STEMS: the stems
    cached when `timeline` was analysed)."""
    if v is None:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise FX.FxError(f"{what}: follow = {v!r}: expected true or {{stem, amount, smooth, range, timeline}}")
    extra = sorted(set(v) - set(FOLLOW))
    if extra:
        raise FX.FxError(f"{what}: follow: unknown keys {extra} (known: {sorted(FOLLOW)})")
    f = {**FOLLOW, **v}
    if f["stem"] not in FX.STEMS:
        raise FX.FxError(f"{what}: follow stem {f['stem']!r} is none of {', '.join(FX.STEMS)}")
    if not isinstance(f["timeline"], str) or not f["timeline"].strip():
        raise FX.FxError(f"{what}: follow timeline is the timeline file whose stems it reads")
    return {"stem": f["stem"], "timeline": f["timeline"],
            "amount": FX._num(f["amount"], f"{what} follow amount", -2.0, 2.0),
            "smooth": FX._num(f["smooth"], f"{what} follow smooth", 0.0, 5.0),
            "range": FX._num(f["range"], f"{what} follow range", 1.0, 80.0)}


def sources(fx, frame):
    """The cut's frames a key reads at `frame`: those its `burn` keys again (the trail), the frame before that shows
    through with a `delay`, and the frames the colours it keys `frame` by are picked from (picks)."""
    out = [frame - j for j in range(1, fx["burn"] + 1)]
    if fx["source"] == "delay" and frame - fx["delay"] not in out:
        out.append(frame - fx["delay"])
    return out + [g for g in picks(fx, frame) if g not in out]


def picks(fx, frame):
    """The frames the colours a key keys `frame` by are picked from: color_at's keys there (the one it holds and the
    next one travelling to it), as mkmmd.core.framefx.plan times them; none without a pick."""
    keys = fx["colors"] or []
    if not keys:
        return []
    j = max((i for i, k in enumerate(keys) if k["tf"] <= frame), default=0)
    used = [j] + ([j + 1] if j + 1 < len(keys) and keys[j + 1]["travel"] > 0.0 and keys[j + 1]["go"] < frame else [])
    return list(dict.fromkeys(keys[i]["frame"] for i in used if keys[i]["frame"] is not None))


def levels(samples, rate, pre, t0, t1, fps, smooth, range_db):
    """0..1 loudness of a stem on each frame from clip second `t0` up to `t1` (int(round((t1 - t0) * fps)) frames; frame
    i at t0 + i / fps): the RMS over the frame's own 1 / fps s in dB, smoothed by a Gaussian of `smooth` s, 1 at the
    span's loud passages (its 95th percentile) and 0 `range_db` under them. `samples` (mono) start `pre` s before clip
    second 0, at `rate` per second."""
    x = np.asarray(samples, np.float64)
    n = max(int(round((t1 - t0) * fps)), 1)
    half = 0.5 / fps
    t = t0 + np.arange(n) / fps
    a = np.clip(np.round((pre + t - half) * rate).astype(np.int64), 0, len(x))
    b = np.clip(np.round((pre + t + half) * rate).astype(np.int64), 0, len(x))
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    ms = (c[b] - c[a]) / np.maximum(b - a, 1)
    db = 10.0 * np.log10(ms + 1e-12)
    sigma = smooth * fps
    if sigma > 0.25:
        r = int(math.ceil(3.0 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        db = np.convolve(np.pad(db, r, mode="edge"), k / k.sum(), mode="valid")
    hi = float(np.percentile(db, 95.0))
    return np.clip((db - (hi - range_db)) / range_db, 0.0, 1.0)


def tolerance(fx, t, level=0.0, times=()):
    """A key's tolerance at clip second `t`: its keys there, plus `follow.amount` x the stem's `level` (0..1, levels)
    and `pump` x the hits' punch (each rising over ATTACK s and dying as exp(-age / decay), the strongest counting)."""
    FX = _fx()
    keys = fx["tolerance"]
    v = FX.strength({"strength": keys}, t)
    if fx["follow"] is not None:
        v += fx["follow"]["amount"] * float(level)
    if fx["pump"] and times:
        v += fx["pump"] * float(FX.punch(t, times, ATTACK, fx["decay"]))
    return float(v)


def grown(fx):
    """Whether a key uses what FrameFx._key does not draw (GROWN, a `block`, a colour that moves or is picked): such an
    entry is drawn by KeyFx._key_grown, whole."""
    return any(fx.get(k) is not None for k in GROWN) or fx["block"] > 0.0 or fx["colors"] is not None


def unported(fx):
    """Whether a key uses what mkr-post does not draw (UNPORTED: a mend; a clip's view without its true-colour grade or
    a grade without a view, which read the clip as OpenCV decodes it or fit it to cover; colours that move under a
    `burn` trail, whose frames the CPU keys each by its own colour; blocks round a figure its `ground` mask keeps, read
    pixel by pixel there by mkmmd.colorkey.own_distance, on the frames of a `burn` trail): such an entry is drawn on the
    CPU (mkmmd.gpufx.key leaves it there, as it leaves a sky mkmmd.gpufx.sky does not draw), never differently on the
    GPU. A picked colour, or colours that move without a trail, go to mkr-post as each frame's colour (KeyFx.key_color,
    a pick read once off the picture as it reached the key)."""
    return (any(fx.get(k) is not None for k in UNPORTED)
            or (fx["colors"] is not None and len(fx["colors"]) > 1 and fx["burn"] > 0)
            or (fx.get("on") is None and (fx.get("view") is None) != (fx.get("grade") is None))
            or (fx["block"] > 0.0 and fx["mask"] == "ground" and fx["space"] != "luma" and fx["burn"] > 0))


def points(fx):
    """[(key, expression)]: a key's scene points besides its `center` (mkmmd.core.framefx.points' x<i>): its wedge's
    `target` (x<i>a) and the points its colours are picked under (x<i>p<j>)."""
    from . import onquad as OQ
    out = OQ.points(fx)
    t = fx.get("target")
    if isinstance(t, dict) and t["mode"] == "point":
        out.append((f"x{fx['index']}a", t["expr"]))
    for j, k in enumerate(fx.get("colors") or ()):
        if k["pick"] is not None and k["pick"]["mode"] == "point":
            out.append((f"x{fx['index']}p{j}", k["pick"]["expr"]))
    return out


def outline_figure(fx):
    """The figure a key's outline front runs out from ({objects}, as a collage's figure is named for its layer), or
    None without one: the key's own `objects` with `outline = true`, else the outline's own patterns."""
    o = fx.get("outline")
    if o is None:
        return None
    return {"objects": list(fx["objects"]) if o is True else list(o)}


def bare(fx):
    """(key, object patterns) of the bare layer a key's `mend` reads on its frames and its trail's, or None without a
    mend: bare/<key>/, the shot in the cut rendered with the figure's objects hidden (from the camera and from the
    shadows). The figure is seen where the cut's frame differs from it; keys that mend the same objects share it."""
    if fx["source"] != "mend":
        return None
    return "m" + _fx().figure_key(fx)[1:], list(fx["objects"])


def color_at(fx, t, rgb_of):
    """A key's colour at clip second `t` ([r, g, b]): its `color`, or its keys' (`rgb_of(j)`, key j's colour: a pick
    is read from the picture by the caller): each held from its `t`, the next arriving on its own `t`, from where it
    sets off `travel` s before (not before the key it leaves), straight across."""
    keys = fx["colors"]
    if keys is None:
        return list(fx["color"])
    j = 0
    for i, k in enumerate(keys):
        if k["t"] <= t + 1e-9:
            j = i
    c = np.asarray(rgb_of(j), np.float64)
    if j + 1 < len(keys) and keys[j + 1]["travel"] > 0.0 and t >= keys[0]["t"] - 1e-9:
        n = keys[j + 1]
        start = max(n["t"] - n["travel"], keys[j]["t"])
        if t > start and n["t"] > start:
            u = min((t - start) / (n["t"] - start), 1.0)
            c = c + (np.asarray(rgb_of(j + 1), np.float64) - c) * u
    return [float(x) for x in c]


def reach_at(fx, t):
    """How far a key's front has come at clip second `t`: its `reach` keys there (frame heights from its centre or
    edge, or the share of the way to its target), 0 without."""
    if fx.get("reach") is None:
        return 0.0
    return float(_fx().strength({"strength": fx["reach"]}, t))


def noise_step(fx, t):
    """Which drawing of its `noise` a key shows at clip second `t` (redrawn `rate` times a second; 0 for a still one)."""
    n = fx["noise"]
    return 0 if n is None or n["rate"] <= 0.0 else int(math.floor(t * n["rate"] + 1e-9))
