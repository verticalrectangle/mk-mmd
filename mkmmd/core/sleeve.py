"""A record sleeve's hard copy, bpy-free (docs/design.md: Frame effects, Sleeves): `[[fx]] kind = "sleeve"` checked,
timed and laid out. mkr-post draws it (fx/sleeve.rs; mkmmd.gpufx.sleeve plans each frame): there is no CPU path,
`mk post` on the GPU only.

    sleeve   the picture as a sleeve printed in two inks. The ground is the page (`paper`) or the picture itself
             (`ground = "picture"`); the figure (`objects`, the layer mk render draws beside the frames) is a hard copy
             of her own picture: lights to the paper, darks to the `ink`, no greys between. Under `level` all is ink;
             a `light` from one side sinks the side of her away from it into one mass of ink (her silhouette raised
             into a relief and lit); over that a threshold that follows the picture's own mean round each pixel
             (`adapt` of the way, over `radius`) keeps the eyes, the line of the nose and the mouth. A copier's grain
             (`grain`) lives only along the border of the two inks, a thin ink `outline` runs round her and a margin of
             paper (`rim`), cut by wandering scissors, lifts her off what lies under her. `solid = true` prints her as
             one flat silhouette of ink. A `spot` prints one part (its own `objects`, or the picture's colours near
             `match`) flat in a second ink, a few pixels out of register. A `reflection` hangs her upside down under a
             water line (a frame fraction, keys, or a {point}), paler, shifted, broken by torn strips, and lies down
             flat as `lie` keys go to 1. `blocks` are rectangles and strips of cut paper (frame fractions, or about a
             {point}), their edges cut by wandering scissors again `boil` times a second, each lifted off the sheet
             and shadowing it; `rules` thin ruled lines. Blocks and rules take `keys`, eased between and laid on `step`
             poses a second: pieces that slide and are laid again by hand. `strength` mixes it over the picture.
"""
import itertools
import math

KINDS = ("sleeve",)
KEYS = {"sleeve": {"objects", "paper", "ink", "ground", "solid", "level", "adapt", "radius", "grain", "outline", "rim",
                   "light", "spot", "reflection", "blocks", "rules", "step", "boil", "rough", "shadow", "seed"}}
DEFAULTS = {"sleeve": {"paper": "surface", "ink": "text", "ground": "page", "solid": False, "level": 0.58,
                       "adapt": 0.5, "radius": 24.0, "grain": 1.4, "outline": 2.0, "rim": 0.0, "light": {},
                       "spot": None, "reflection": None, "blocks": [], "rules": [], "step": 12.0, "boil": 8.0,
                       "rough": 1.6, "shadow": {"color": "text", "alpha": 0.3}, "seed": 1}}
GROUNDS = ("page", "picture")
LIGHT = {"from": 180.0, "height": 0.45, "amount": 0.75, "body": 0.08}
MASS_TOP = 0.92        # the threshold in full shadow at `amount` 1: all but the lightest paper of her sinks into the ink
SPOT = {"color": "love", "offset": [3.0, -2.0], "tolerance": 0.14, "level": 0.42}
REFLECTION = {"line": 0.62, "gap": 0.012, "shift": 0.03, "color": "text:surface:0.4", "lie": 0.0, "flat": 0.3,
              "strips": [[0.05, 0.012, 0.014], [0.13, 0.02, -0.02]], "rough": 3.0}
BLOCK = {"color": "text", "angle": 0.0, "lift": 3.0, "over": False, "alpha": 1.0}
RULE = {"color": "text", "width": 3.0, "over": False, "alpha": 1.0}
MOST = 24                                                  # blocks, rules or strips an entry may have, each
SHADOW_OFFSET = (0.45, 0.72)       # a piece's shadow at its `lift` 3: (dx, dy) in px at 1080 per px of lift, down right
#                                    (the cut-out look's piece shadow: 0.45 of the figure's [0.005, 0.008] frame heights)
SHADOW_BLUR = 0.75                 # px at 1080 of the shadow's soft edge per px of lift
LIFT_GROW = 0.004                  # a lifted piece grows by this share of its size per px of lift (it nears the lens)
RIM_LIFT = 3.0                     # her rim lies as a piece does: lifted this many px, its shadow a piece's


def _fx():
    from . import (
        framefx as FX,  # framefx imports this module: its helpers are there by the time this runs
    )
    return FX


def _objects(v, what):
    FX = _fx()
    objs = [v] if isinstance(v, str) else v
    if not isinstance(objs, (list, tuple)) or not objs or not all(isinstance(p, str) and p.strip() for p in objs):
        raise FX.FxError(f"{what}: objects = {v!r}: expected object patterns (`name*`, `@collection`, `prop:key`), a "
                         f"list or one")
    return list(objs)


def _table(v, what, known):
    FX = _fx()
    if not isinstance(v, dict):
        raise FX.FxError(f"{what} = {v!r}: expected a table of {', '.join(sorted(known))}")
    extra = sorted(set(v) - set(known))
    if extra:
        raise FX.FxError(f"{what}: unknown keys {extra} (known: {sorted(known)})")
    return v


def _rect_to(v, what):
    """`rect` [x0, y0, x1, y1] (frame fractions; about a pin, offsets from it) -> (at, size)."""
    FX = _fx()
    if not (isinstance(v, (list, tuple)) and len(v) == 4):
        raise FX.FxError(f"{what}: rect = {v!r}: expected [x0, y0, x1, y1] (frame fractions, 0, 0 the top left)")
    x0, y0, x1, y1 = (FX._num(x, f"{what} rect") for x in v)
    if x1 <= x0 or y1 <= y0:
        raise FX.FxError(f"{what}: rect = {list(v)}: x1 must be right of x0 and y1 below y0")
    return [0.5 * (x0 + x1), 0.5 * (y0 + y1)], [x1 - x0, y1 - y0]


def _piece_values(d, what, kind, need):
    """A block's or a rule's (or one of its keys') own values, checked: {channel: value} of what it gives."""
    FX = _fx()
    out = {}
    if kind == "block":
        if "rect" in d:
            if "at" in d or "size" in d:
                raise FX.FxError(f"{what}: give `rect`, or `at` and `size`, not both")
            out["at"], out["size"] = _rect_to(d["rect"], what)
        else:
            if "at" in d:
                out["at"] = FX._pair(d["at"], f"{what} at")
            if "size" in d:
                out["size"] = FX._pair(d["size"], f"{what} size")
                if min(out["size"]) <= 0:
                    raise FX.FxError(f"{what}: size = {d['size']!r}: [width, height] in frame fractions, both positive")
        if need and ("at" not in out or "size" not in out):
            raise FX.FxError(f"{what}: a block needs `rect` [x0, y0, x1, y1], or `at` [x, y] and `size` [w, h] (frame "
                             f"fractions)")
        if "angle" in d:
            out["angle"] = FX._num(d["angle"], f"{what} angle", -180.0, 180.0)
        if "lift" in d:
            out["lift"] = FX._num(d["lift"], f"{what} lift", 0.0, 400.0)
    else:
        for k in ("from", "to"):
            if k in d:
                out[k] = FX._pair(d[k], f"{what} {k}")
            elif need:
                raise FX.FxError(f"{what}: a rule needs `from` and `to` ([x, y] frame fractions)")
        if "width" in d:
            out["width"] = FX._num(d["width"], f"{what} width", 0.25, 60.0)
    if "alpha" in d:
        out["alpha"] = FX._num(d["alpha"], f"{what} alpha", 0.0, 1.0)
    return out


def _piece(v, palette, what, kind):
    """A block or a rule: its values at rest, its colour, whether it lies over the figure, the point it is pinned
    about, and its keys ({t, ease, values}, sorted; a value a key leaves out stays as the key before left it)."""
    FX = _fx()
    base = BLOCK if kind == "block" else RULE
    own = {"color", "over", "pin", "keys"} | ({"rect", "at", "size", "angle", "lift", "alpha"} if kind == "block"
                                               else {"from", "to", "width", "alpha"})
    d = _table(v, what, own)
    vals = {**{k: base[k] for k in base if k not in ("color", "over")}, **_piece_values(d, what, kind, True)}
    out = {"values": vals, "color": FX._colour(d.get("color", base["color"]), palette, f"{what} color")}
    if not isinstance(d.get("over", False), bool):
        raise FX.FxError(f"{what}: over is true (laid over the figure) or false (on the page under her)")
    out["over"] = bool(d.get("over", False))
    pin = d.get("pin")
    if pin is not None:
        if not isinstance(pin, dict):
            raise FX.FxError(f"{what}: pin = {pin!r}: {{point = \"<expression>\"}}, a scene point the place is about")
        out["pin"] = FX._center(pin, f"{what} pin")
    else:
        out["pin"] = None
    keys = d.get("keys") or []
    if not isinstance(keys, (list, tuple)) or not all(isinstance(k, dict) for k in keys):
        raise FX.FxError(f"{what}: keys = {keys!r}: expected [{{t, ...}}, ...]")
    known = own - {"color", "over", "pin", "keys"} | {"t", "ease"}
    got = []
    for k in keys:
        _table(k, f"{what} keys", known)
        if "t" not in k:
            raise FX.FxError(f"{what} keys: {k!r} has no `t` (clip seconds)")
        ease = k.get("ease", "inout")
        if ease not in FX.MOVE_EASES:
            raise FX.FxError(f"{what} keys: ease {ease!r} is none of {', '.join(FX.MOVE_EASES)}")
        got.append({"t": FX._num(k["t"], f"{what} keys t"), "ease": ease,
                    "values": _piece_values(k, f"{what} keys", kind, False)})
    got.sort(key=lambda k: k["t"])
    if any(a["t"] == b["t"] for a, b in itertools.pairwise(got)):
        raise FX.FxError(f"{what} keys: two keys at the same second")
    last = dict(vals)
    for k in got:                                          # each key whole: what it leaves out stays as it was
        last = {**last, **k["values"]}
        k["values"] = dict(last)
    out["keys"] = got
    return out


def _light(v, what):
    """`light = {from, height, amount, body}` with LIGHT's defaults (`from` and `amount` a number or [[t, v], ...]);
    false: none (no mass: the threshold alone)."""
    FX = _fx()
    if v is None or v is False:
        return None
    d = {**LIGHT, **_table(v, what, set(LIGHT))}
    out = {"from": FX._keys(d["from"], f"{what} from"), "amount": FX._keys(d["amount"], f"{what} amount"),
           "height": FX._num(d["height"], f"{what} height", 0.0, 4.0),
           "body": FX._num(d["body"], f"{what} body", 0.01, 1.0)}
    if not all(0.0 <= a <= 1.0 for _, a in out["amount"]):
        raise FX.FxError(f"{what}: amount = {d['amount']!r}: 0 (no mass) .. 1 (all but her lightest paper in shadow)")
    return out


def _reflection(v, palette, what):
    FX = _fx()
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    d = {**REFLECTION, **_table(v, what, set(REFLECTION))}
    line = d["line"]
    if isinstance(line, dict):
        line = FX._center(line, f"{what} line")
    else:
        line = {"mode": "frame", "keys": FX._keys(line, f"{what} line")}
        if not all(0.0 <= v <= 1.0 for _, v in line["keys"]):
            raise FX.FxError(f"{what}: line = {d['line']!r}: a frame fraction (0 the top), keys of them, or "
                             f"{{point = \"<expression>\"}}")
    strips = d["strips"]
    if not isinstance(strips, (list, tuple)) or len(strips) > MOST or not all(
            isinstance(s, (list, tuple)) and len(s) == 3 for s in strips):
        raise FX.FxError(f"{what}: strips = {strips!r}: [[below, height, shift], ...] (frame heights below the line, "
                         f"its height, its shift in frame widths)")
    out_strips = []
    for s in strips:
        b, hgt, sh = (FX._num(x, f"{what} strips") for x in s)
        if b < 0 or hgt <= 0:
            raise FX.FxError(f"{what}: strips: {list(s)}: below at least 0, height more than 0 (frame heights)")
        out_strips.append([b, hgt, sh])
    return {"line": line, "gap": FX._num(d["gap"], f"{what} gap", 0.0, 0.5),
            "shift": FX._num(d["shift"], f"{what} shift", -0.5, 0.5),
            "color": FX._colour(d["color"], palette, f"{what} color"),
            "lie": FX._keys(d["lie"], f"{what} lie"), "flat": FX._num(d["flat"], f"{what} flat", 0.02, 1.0),
            "strips": out_strips, "rough": FX._num(d["rough"], f"{what} rough", 0.0, 40.0)}


def _spot(v, palette, what):
    FX = _fx()
    if v is None or v is False:
        return None
    d = _table(v, what, {"objects", "match", "color", "offset", "tolerance", "level"})
    if ("objects" in d) == ("match" in d):
        raise FX.FxError(f"{what}: the part is its own `objects` (a layer mk render draws) or the picture's colours "
                         f"near `match` (a colour or a list), one of them")
    out = {"color": FX._colour(d.get("color", SPOT["color"]), palette, f"{what} color"),
           "offset": FX._pair(d.get("offset", SPOT["offset"]), f"{what} offset"),
           "tolerance": FX._num(d.get("tolerance", SPOT["tolerance"]), f"{what} tolerance", 0.01, 1.0),
           "level": FX._num(d.get("level", SPOT["level"]), f"{what} level", 0.0, 1.0),
           "objects": None, "match": None}
    if "objects" in d:
        out["objects"] = _objects(d["objects"], f"{what}")
    else:
        m = d["match"]
        m = [m] if isinstance(m, str) else m
        if not isinstance(m, (list, tuple)) or not m or len(m) > 8:
            raise FX.FxError(f"{what}: match = {d['match']!r}: a colour or a list of up to 8")
        out["match"] = [FX._colour(c, palette, f"{what} match") for c in m]
    return out


def normalize(spec, out, palette, what):
    """A sleeve entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    if "objects" not in spec:
        raise FX.FxError(f"{what}: `objects` is required: the figure printed as a hard copy (object patterns)")
    out["objects"] = _objects(spec["objects"], what)
    for k in ("paper", "ink"):
        out[k] = FX._colour(out[k], palette, f"{what} {k}")
    if out["ground"] not in GROUNDS:
        raise FX.FxError(f"{what}: ground {out['ground']!r} is none of {', '.join(GROUNDS)} (the page, or the picture "
                         f"behind her as it reached the effect)")
    if not isinstance(out["solid"], bool):
        raise FX.FxError(f"{what}: solid is true (one flat silhouette of ink) or false (a hard copy of her picture)")
    out["level"] = FX._num(out["level"], f"{what} level", 0.02, 0.98)
    out["adapt"] = FX._num(out["adapt"], f"{what} adapt", 0.0, 0.95)
    out["radius"] = FX._num(out["radius"], f"{what} radius", 2.0, 120.0)
    out["grain"] = FX._num(out["grain"], f"{what} grain", 0.0, 8.0)
    out["outline"] = FX._num(out["outline"], f"{what} outline", 0.0, 12.0)
    out["rim"] = FX._num(out["rim"], f"{what} rim", 0.0, 40.0)
    out["step"] = FX._num(out["step"], f"{what} step", 0.0, 240.0)
    out["boil"] = FX._num(out["boil"], f"{what} boil", 0.0, 120.0)
    out["rough"] = FX._num(out["rough"], f"{what} rough", 0.0, 40.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", 0, 1 << 30, integer=True)
    sh = _table(out["shadow"], f"{what} shadow", {"color", "alpha"})
    out["shadow"] = {"color": FX._colour(sh.get("color", "text"), palette, f"{what} shadow color"),
                     "alpha": FX._num(sh.get("alpha", 0.3), f"{what} shadow alpha", 0.0, 1.0)}
    out["light"] = _light(out["light"], f"{what} light")
    out["spot"] = _spot(out["spot"], palette, f"{what} spot")
    out["reflection"] = _reflection(out["reflection"], palette, f"{what} reflection")
    for k, kind in (("blocks", "block"), ("rules", "rule")):
        items = out[k]
        if not isinstance(items, (list, tuple)) or len(items) > MOST:
            raise FX.FxError(f"{what}: {k} = {items!r}: a list of tables, at most {MOST}")
        out[k] = [_piece(v, palette, f"{what} {k}[{i}]", kind) for i, v in enumerate(items)]


# ---------------------------------------------------------------- shared rules
def point_keys(fx):
    """[(key, expression)]: the scene points a sleeve reads on its frames: its reflection's {point} line (x<i>r), the
    pins of its blocks (x<i>b<j>) and rules (x<i>u<j>)."""
    base = f"x{fx['index']}"
    out = []
    r = fx["reflection"]
    if r is not None and r["line"]["mode"] == "point":
        out.append((f"{base}r", r["line"]["expr"]))
    for tag, k in (("b", "blocks"), ("u", "rules")):
        out += [(f"{base}{tag}{j}", p["pin"]["expr"]) for j, p in enumerate(fx[k]) if p["pin"] is not None]
    return out


def spot_figure(fx):
    """The figure a sleeve's spot is printed on when it is its own objects (an entry-like {objects, shot}), else None."""
    sp = fx.get("spot")
    if sp is None or sp["objects"] is None:
        return None
    return {"objects": sp["objects"], "shot": None}


def stepped(t, step):
    """Clip second `t` on the pieces' poses: the start of its step of `step` a second (0: every frame its own)."""
    if step <= 0:
        return t
    return math.floor(t * step + 1e-6) / step


def boil_step(t, boil):
    """The number of the cut the paper's edges show at clip second `t` (cut again `boil` times a second; 0: one cut)."""
    return 0 if boil <= 0 else math.floor(t * boil + 1e-6)


def values_at(piece, t):
    """A block's or a rule's values at clip second `t` (already stepped): its keys eased between (each key's `ease`
    into it), held before the first and after the last; its values at rest without keys."""
    keys = piece["keys"]
    if not keys:
        return dict(piece["values"])
    if t <= keys[0]["t"]:
        return dict(keys[0]["values"])
    for a, b in itertools.pairwise(keys):
        if t < b["t"]:
            u = _fx()._ease((t - a["t"]) / (b["t"] - a["t"]), b["ease"])
            out = {}
            for k, va in a["values"].items():
                vb = b["values"][k]
                if isinstance(va, list):
                    out[k] = [x + (y - x) * u for x, y in zip(va, vb)]
                else:
                    out[k] = va + (vb - va) * u
            return out
    return dict(keys[-1]["values"])


def _keyed(keys, t):
    """[[t, v], ...] at clip second `t`: linear between the keys, held outside them."""
    return _fx().strength({"strength": keys}, t)


def lie_at(fx, t):
    """How far the reflection has lain down at clip second `t` (0 standing as a mirror, 1 flat as a floor)."""
    return min(max(_keyed(fx["reflection"]["lie"], t), 0.0), 1.0)


def line_at(fx, t):
    """The water line at clip second `t` as a frame fraction (0 the top), when it is one (not a {point})."""
    return _keyed(fx["reflection"]["line"]["keys"], t)


def _held(keys, t):
    """[[t, v], ...] at clip second `t` as steps: the value of the last key at or before it (the first key's before)."""
    v = keys[0][1]
    for k, x in keys:
        if k <= t + 1e-9:
            v = x
    return v


def light_at(fx, t):
    """(the way to the light on screen, degrees counter-clockwise from the frame's right; its height; the amount of
    ink in shadow; the relief's reach, a share of her height) at clip second `t`, or None without a light. Its keys are
    steps: the light holds, and is the next key's ON that key's second (put it on the first frame of a slide)."""
    lt = fx["light"]
    if lt is None:
        return None
    return _held(lt["from"], t), lt["height"], min(max(_held(lt["amount"], t), 0.0), 1.0), lt["body"]


def piece_shadow(lift, px):
    """(dx, dy, blur) px of a piece's shadow lifted `lift` px at 1080, on a frame of `px` (short side / 1080)."""
    k = lift / 3.0
    return (3.0 * SHADOW_OFFSET[0] * k * px, 3.0 * SHADOW_OFFSET[1] * k * px,
            max(0.75, SHADOW_BLUR * lift) * px)
