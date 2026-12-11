"""A tree-shaped advent calendar of cut paper (the library prop `paper_advent_tree`, docs/design.md: the library table),
bpy-free: the options, the drawings (before the scissors: mkmmd/blender/library/props/paper_advent_tree_parts.py cuts
them), the motion and the card.

The prop stands facing -Y, its root at the middle of the tree's foot on the ground (z = 0), the bottom tier's card front
at y = 0. Three tiers of card, each `depth` further back than the one under it (so the figures behind the upper ones
stand clear of those in front: the tree is compact enough for six faces to read in a view of all of it), bough teeth
on their sides, bough peaks and snow scallops along their top edges; a trunk in a snow bank. Six openings, one over two over three, each with a paper frame and a door hinged on one
side (a little cut-paper picture on its front, never a digit) that bursts or eases open on its time and wobbles; behind
each a lit back wall and a shelf for a figure, set so her eyes (`eyes` m over her feet) are at its middle. A
garland of paper bulbs swags across the tiers in a zigzag (each bulb lights on its own time in its own colour, and
stays lit), fairy lights along the tiers' edges come on together, a gold paper star comes down onto the socket on the
tip. Opt-in `night`: a plum paper backdrop with paper stars and a moon, a snow ground, snow drifts, paper snowflakes
hanging on threads beside and behind the tree, bobbing and turning. Everything that moves is held on `step` poses a
second from `step_from`, as the paper theatre holds its own."""
import math

import numpy as np

from . import palette as PL


class TreeError(ValueError):
    pass


CARD = 0.012                    # the tiers' card
PAPER = 0.002                   # glued papers
STAND = 0.36                    # a figure's standing point behind her tier's card (y)
SHELF_DEPTH = (0.03, 0.55)      # a shelf's plank behind her tier's card (y)
BACK = 0.64                     # each window's lit back wall behind its tier's card (y)
STEP_DEFAULT = 12.0
BULB_STEP = 0.15                # the garland's bulbs this far apart along it
NOTCH = 0.06                    # how far a bough tooth's notch cuts in from the tier's straight side
PICTURES = ("bell", "holly", "heart", "star", "bauble", "flake")
DOORS = ("top", "middle_left", "middle_right", "bottom_left", "bottom_middle", "bottom_right")
TIER_OF = (2, 1, 1, 0, 0, 0)

DEFAULTS = {"height": 3.8, "width": 2.4, "depth": 0.72, "feet": None, "doors": None, "bulbs": None, "lights": None,
            "light_colors": ["love", "gold", "foam", "rose", "iris", "pine"], "star": None, "star_size": 0.6,
            "flicker": None, "flash": None, "night": None, "step": STEP_DEFAULT, "step_from": 0.0, "seed": 1}
DOOR_DEFAULTS = {"eyes": 1.33, "hinge": None, "swing": 100.0, "open": None, "ease": 0.0, "strain": 0.0,
                 "picture": None, "at": None, "size": None}
NIGHT_DEFAULTS = {"width": 18.0, "height": 13.0, "back": 3.6, "front": 9.0, "stars": 90, "flakes": 36, "moon": None,
                  "seed": 1}
FLAKE_SIZES = (0.06, 0.1, 0.15)  # a snowflake's radius: three sizes
ROLES = {"tree": "pine", "tree2": "pine:text:0.3", "snow": "surface", "snow_shade": "overlay", "trunk": "gold:text:0.45",
         "frame": "gold", "door": "love", "door2": "pine:foam:0.35", "door_back": "surface:love:0.15",
         "picture": "gold", "picture2": "surface", "inside": "gold:surface:0.65", "shelf": "gold:overlay:0.62",
         "cord": "pine:text:0.45", "bulb_off": "overlay:text:0.35", "cap": "gold:text:0.35", "gilt": "gold",
         "gilt2": "gold:surface:0.45", "rim": "surface", "socket": "gold:text:0.3", "thread": "text", "sky": "text:iris:0.2",
         "sky_star": "gold", "sky_star2": "surface:gold:0.2", "moon": "gold:surface:0.3", "ground": "surface",
         "drift": "overlay", "drift2": "base", "flake": "surface", "flake2": "base", "edge": "overlay"}
ROLE_DOCS = {"tree": "the tiers' card", "tree2": "the bough teeth's darker paper", "snow": "the snow scallops, the bank",
             "snow_shade": "the bank's shaded layer", "trunk": "the trunk", "frame": "the windows' frames",
             "door": "the doors' fronts (top, middle right, bottom middle and right)",
             "door2": "the left column's door fronts (middle left, bottom left)",
             "door_back": "the doors' backs", "picture": "the doors' cut-paper pictures",
             "picture2": "the pictures' second paper", "inside": "the windows' lit back walls",
             "shelf": "the shelves", "cord": "the garland's cord", "bulb_off": "a bulb or a light not lit",
             "cap": "the bulbs' caps", "gilt": "the star", "gilt2": "the star's middle layer",
             "rim": "the pale card the star is glued on (a rim round it that reads on a busy picture)",
             "socket": "the star's socket on the tip", "thread": "the snowflakes' threads",
             "sky": "the night's backdrop", "sky_star": "its paper stars", "sky_star2": "its small stars",
             "moon": "its moon", "ground": "the snow ground", "drift": "the near snow drift",
             "drift2": "the far drifts", "flake": "the snowflakes", "flake2": "every fourth snowflake (a warmer white)",
             "edge": "the card's cut edge"}
MATS = tuple(ROLES)
MI = {k: i for i, k in enumerate(MATS)}


# ===================================================================================================================
# options
# ===================================================================================================================
def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise TreeError(f"paper_advent_tree: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _time(v, what):
    return None if v is None else _num(v, what)


def _pair(v, what, lo=0.05, hi=50.0):
    """[a, b]: a size's both in lo..hi, anything else's in -hi..hi."""
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise TreeError(f"paper_advent_tree: {what} = {v!r}: [a, b]")
    low = lo if what.endswith("size") else -hi
    return (_num(v[0], what, low, hi), _num(v[1], what, low, hi))


def _door(k, d, H, W):
    if not isinstance(d, dict):
        raise TreeError(f"paper_advent_tree: doors[{k}] = {d!r}: a table")
    bad = sorted(set(d) - set(DOOR_DEFAULTS))
    if bad:
        raise TreeError(f"paper_advent_tree: doors[{k}]: unknown {bad}; known {sorted(DOOR_DEFAULTS)}")
    s = {**DOOR_DEFAULTS, **d}
    at = default_openings(H, W)[k] if s["at"] is None else _pair(s["at"], f"doors[{k}].at")
    size = (0.44, 0.46) if s["size"] is None else _pair(s["size"], f"doors[{k}].size")
    hinge = ("R" if at[0] > 0.01 else "L") if s["hinge"] is None else s["hinge"]
    if hinge not in ("L", "R"):
        raise TreeError(f"paper_advent_tree: doors[{k}].hinge = {hinge!r}: \"L\" or \"R\" (the side it turns on, "
                        "as seen from the front)")
    pic = PICTURES[k % len(PICTURES)] if s["picture"] is None else s["picture"]
    if pic not in PICTURES:
        raise TreeError(f"paper_advent_tree: doors[{k}].picture = {pic!r}: one of {list(PICTURES)}")
    eyes = _num(s["eyes"], f"doors[{k}].eyes", 0.4, 2.2)
    if at[1] - 0.03 - eyes < 0.0:
        raise TreeError(f"paper_advent_tree: doors[{k}]: eyes = {eyes:g} m over her feet cannot be 3 cm under a window "
                        f"whose middle is {at[1]:g} m up (her feet would be under the ground): a smaller `eyes` or a "
                        "higher window (a taller tree)")
    return {"name": DOORS[k], "tier": TIER_OF[k], "at": at, "size": size, "hinge": hinge, "picture": pic,
            "eyes": eyes,
            "swing": _num(s["swing"], f"doors[{k}].swing", 10.0, 170.0), "open": _time(s["open"], f"doors[{k}].open"),
            "ease": _num(s["ease"], f"doors[{k}].ease", 0.0, 5.0), "strain": _num(s["strain"], f"doors[{k}].strain", 0.0, 5.0)}


def _bulbs(v, n):
    """[(t or None, colour or None)] * n: `bulbs` as [[t, colour], ...] in the garland's order (from the top), the rest
    never lit."""
    out = [(None, None)] * n
    if v is None:
        return out
    if not isinstance(v, (list, tuple)) or len(v) > n:
        raise TreeError(f"paper_advent_tree: bulbs: a list of at most {n} [t, colour] pairs (the garland's bulbs, top "
                        "first)")
    for k, b in enumerate(v):
        if b is None:
            continue
        if not isinstance(b, (list, tuple)) or len(b) != 2 or not isinstance(b[1], str):
            raise TreeError(f"paper_advent_tree: bulbs[{k}] = {b!r}: [t, colour] (a clip second or null, a palette "
                            "slot, #hex or \"a:b:t\" mix)")
        out[k] = (_time(b[0], f"bulbs[{k}]"), b[1])
    return out


def _star(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = {"t": v}
    if not isinstance(v, dict) or "t" not in v or set(v) - {"t", "drop", "fall"}:
        raise TreeError(f"paper_advent_tree: star = {v!r}: a clip second or {{t, drop = 0.5, fall = 1.5}}")
    return {"t": _num(v["t"], "star.t"), "drop": _num(v.get("drop", 0.5), "star.drop", 0.0, 10.0),
            "fall": _num(v.get("fall", 1.5), "star.fall", 0.0, 20.0)}


def _flash(v):
    """`flash`: None or [{t, rows, hold = 0.3333}]: the bulbs of those garland rows (0 top .. 3 bottom) flash, lit with
    their glows from the step that holds `t` for `hold` s, then back to what they were (a bulb lit later still lights
    on its own time)."""
    if v is None:
        return None
    if not isinstance(v, (list, tuple)):
        raise TreeError(f"paper_advent_tree: flash = {v!r}: a list of {{t, rows, hold}}")
    out = []
    for k, f in enumerate(v):
        if not isinstance(f, dict) or "t" not in f or "rows" not in f or set(f) - {"t", "rows", "hold"}:
            raise TreeError(f"paper_advent_tree: flash[{k}] = {f!r}: {{t, rows = [0..3, ...], hold = 0.3333}}")
        rows = f["rows"]
        if not isinstance(rows, (list, tuple)) or not rows or not all(isinstance(r, int) and 0 <= r <= 3 for r in rows):
            raise TreeError(f"paper_advent_tree: flash[{k}].rows = {rows!r}: garland rows 0 (top) .. 3 (bottom)")
        out.append({"t": _num(f["t"], f"flash[{k}].t"), "rows": tuple(rows),
                    "hold": _num(f.get("hold", 0.3333), f"flash[{k}].hold", 0.0, 10.0)})
    return tuple(out)


def _lights(v):
    """`lights`: None (never lit), a clip second (every tier's together) or [bottom, middle, top] (null: never)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        if len(v) != 3:
            raise TreeError(f"paper_advent_tree: lights = {v!r}: a clip second or [bottom, middle, top] clip seconds")
        return tuple(_time(t, "lights") for t in v)
    t = _time(v, "lights")
    return (t, t, t)


def _feet(v):
    """`feet`: None, or [middle, top]: each upper tier's foot (m; null: its own), cut higher so that from a camera in
    front no window of the tier in front shows its card behind (a silhouette shot's windows stay clean holes)."""
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise TreeError(f"paper_advent_tree: feet = {v!r}: [middle tier's foot, top tier's foot] (m, or null)")
    return tuple(None if f is None else _num(f, "feet", 0.0, 30.0) for f in v)


def _night(v):
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict) or set(v) - set(NIGHT_DEFAULTS):
        raise TreeError(f"paper_advent_tree: night = {v!r}: true or a table of {sorted(NIGHT_DEFAULTS)}")
    s = {**NIGHT_DEFAULTS, **v}
    return {"width": _num(s["width"], "night.width", 4.0, 200.0), "height": _num(s["height"], "night.height", 3.0, 100.0),
            "back": _num(s["back"], "night.back", 1.0, 50.0), "front": _num(s["front"], "night.front", 1.0, 100.0),
            "stars": int(_num(s["stars"], "night.stars", 0, 400)), "flakes": int(_num(s["flakes"], "night.flakes", 0, 200)),
            "moon": None if s["moon"] is None else _moon(s["moon"]), "seed": int(_num(s["seed"], "night.seed"))}


def _moon(v):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise TreeError(f"paper_advent_tree: night.moon = {v!r}: [x, z, radius]")
    return (_num(v[0], "night.moon"), _num(v[1], "night.moon"), _num(v[2], "night.moon", 0.05, 10.0))


def options(slots):
    s = dict(slots or {})
    known = set(DEFAULTS) | set(ROLES)
    bad = sorted(set(s) - known - set(PL.PALETTES["rose-pine-dawn"]))     # the build hands the palette's slots in too
    if bad:
        raise TreeError(f"paper_advent_tree: unknown {bad}; known {sorted(known)}")
    H = _num(s.get("height", DEFAULTS["height"]), "height", 2.0, 30.0)
    W = _num(s.get("width", DEFAULTS["width"]), "width", 1.0, 30.0)
    doors = s.get("doors")
    doors = [{}] * 6 if doors is None else doors
    if not isinstance(doors, (list, tuple)) or len(doors) != 6:
        raise TreeError("paper_advent_tree: doors: six tables (top, middle left, middle right, bottom left, bottom "
                        "middle, bottom right, as seen from the front)")
    flick = s.get("flicker")
    if flick is not None:
        flick = _pair(flick, "flicker", -1e9, 1e9)
    lights = s.get("light_colors", DEFAULTS["light_colors"])
    if not isinstance(lights, (list, tuple)) or not lights or not all(isinstance(c, str) for c in lights):
        raise TreeError(f"paper_advent_tree: light_colors = {lights!r}: a list of colours")
    O = {"height": H, "width": W, "depth": _num(s.get("depth", DEFAULTS["depth"]), "depth", 0.3, 5.0),
         "feet": _feet(s.get("feet")), "doors": [_door(k, d, H, W) for k, d in enumerate(doors)],
         "bulbs": s.get("bulbs"), "lights": _lights(s.get("lights")),
         "light_colors": list(lights), "star": _star(s.get("star")),
         "star_size": _num(s.get("star_size", DEFAULTS["star_size"]), "star_size", 0.1, 5.0),
         "flicker": flick, "flash": _flash(s.get("flash")), "night": _night(s.get("night")),
         "step": _num(s.get("step", DEFAULTS["step"]), "step", 0.0, 240.0),
         "step_from": _num(s.get("step_from", DEFAULTS["step_from"]), "step_from"),
         "seed": int(_num(s.get("seed", DEFAULTS["seed"]), "seed"))}
    lay = tiers(O)
    for k, foot in enumerate(O["feet"] or (None, None)):
        if foot is not None and not lay[k]["base"] + 0.2 < foot < lay[k]["top"]:
            raise TreeError(f"paper_advent_tree: feet[{k}] = {foot:g}: the {('middle', 'top')[k]} tier's foot must be "
                            f"under the top edge of the tier in front ({lay[k]['top']:.3f}), or a gap shows between them")
    O["garland"] = len(garland(O)[1])
    O["bulbs"] = _bulbs(O["bulbs"], O["garland"])
    lay = tiers(O)
    for d in O["doors"]:
        if not opening_inside(d, lay):
            raise TreeError(f"paper_advent_tree: the {d['name']} opening (at {d['at']}, size {d['size']}) is not inside "
                            f"its tier's card with a margin")
    return O


# ===================================================================================================================
# drawings (x across, z up)
# ===================================================================================================================
def default_openings(H, W):
    """The windows' middles [(x, z)] * 6 for a tree `H` tall and `W` wide at its foot."""
    zb, zm, zt = 0.368 * H, 0.534 * H, 0.7 * H
    return [(0.0, zt), (-0.1375 * W, zm), (0.1375 * W, zm), (-0.25 * W, zb), (0.0, zb), (0.25 * W, zb)]


def tiers(O):
    """[{base, half, top, top_half, apex, y}] bottom first: each tier a card from its foot `base` (half width `half`)
    up to its top edge at `top` (half width `top_half`; bough peaks rise over it where no window of the tier behind is
    over them), the top tier to its `apex`; each tier `depth` further back than the one under it (its card's front at
    `y`), so the figures behind it stand clear of those in front."""
    H, W, D = O["height"], O["width"], O["depth"]
    T = [{"base": 0.066 * H, "half": 0.5 * W, "top": 0.448 * H, "top_half": 0.422 * W, "apex": None, "y": 0.0},
         {"base": 0.395 * H, "half": 0.42 * W, "top": 0.616 * H, "top_half": 0.29 * W, "apex": None, "y": D},
         {"base": 0.558 * H, "half": 0.3 * W, "top": H, "top_half": 0.0, "apex": H, "y": 2.0 * D}]
    for k, foot in enumerate(O.get("feet") or (None, None)):      # an upper tier's foot cut higher (same slope)
        if foot is not None:
            t = T[k + 1]
            t["half"] = float(half_at(t, foot))
            t["base"] = float(foot)
    return T


def half_at(t, z):
    """A tier's half width at height z (its straight sides, the bough teeth left out)."""
    return t["half"] + (t["top_half"] - t["half"]) * (np.asarray(z, float) - t["base"]) / (t["top"] - t["base"])


def opening_outline(d, grow=0.0, n=6):
    """A window's outline (a rectangle with round corners), `grow` m larger all round, CCW."""
    (cx, cz), (w, h) = d["at"], d["size"]
    w, h = 0.5 * w + grow, 0.5 * h + grow
    r = min(0.06, 0.4 * min(w, h)) + 0.5 * grow
    pts = []
    for (sx, sz, a0) in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)):
        ox, oz = cx + sx * (w - r), cz + sz * (h - r)
        for a in np.radians(np.linspace(a0, a0 + 90.0, n)):
            pts.append((ox + r * math.cos(a), oz + r * math.sin(a)))
    return np.array(pts)


def opening_inside(d, lay, margin=0.06):
    """Whether door d's frame (`margin` round its window) lies on its own tier's card: over the tier in front of it,
    under its own top edge, clear of the bough teeth's notches."""
    t = lay[d["tier"]]
    P = opening_outline(d, margin)
    floor = lay[d["tier"] - 1]["top"] - 0.03 if d["tier"] else t["base"] + 0.2
    if P[:, 1].min() < floor or P[:, 1].max() > t["top"] - (0.0 if t["apex"] is None else 0.0):
        return False
    return bool(np.all(np.abs(P[:, 0]) <= half_at(t, P[:, 1]) - NOTCH))


def top_edge(O, k):
    """Tier k's top edge from right to left (x, z): level at `top`, a bough peak 0.09 m higher every 0.2 m where no
    window of the tier behind (nor its frame) is over it."""
    lay = tiers(O)
    t = lay[k]
    hw = t["top_half"]
    behind = [d for d in O["doors"] if d["tier"] == k + 1]
    xs = np.linspace(hw, -hw, max(3, int(round(2.0 * hw / 0.1))) + 1)
    out = []
    for j, x in enumerate(xs):
        free = all(abs(x - d["at"][0]) > 0.5 * d["size"][0] + 0.12 for d in behind)
        out.append((float(x), t["top"] + (0.09 if (free and j % 2 == 1) else 0.0)))
    return out


def tier_outline(O, k, teeth=3):
    """Tier k's card as drawn (CCW): its foot a little arched with drooping bough tips at the corners, each side stepped
    out in `teeth` bough teeth (a notch in, a tip out and drooping), its top edge with bough peaks (the top tier: its
    point)."""
    t = tiers(O)[k]
    b, h = t["base"], t["half"]
    pts = [(-h - 0.05, b - 0.03)]
    for u in np.linspace(-1.0, 1.0, 9)[1:-1]:
        pts.append((u * h, b + 0.03 * (1.0 - u * u)))
    pts.append((h + 0.05, b - 0.03))
    right = []
    for z in np.linspace(b, t["top"], teeth + 1)[1:-1]:
        right += [(float(half_at(t, z)) - NOTCH, z), (float(half_at(t, z)) + 0.03, z - 0.04)]
    if t["apex"] is None:
        top = top_edge(O, k)
        return np.array(pts + right + top + [(-x, z) for x, z in reversed(right)])
    return np.array(pts + right + [(0.0, t["apex"])] + [(-x, z) for x, z in reversed(right)])


def snow_cap(O, k, seed):
    """The snow glued along tier k's top edge (CCW): following its peaks, scallops hanging 0.07 m under it (the top
    tier: a cap on its point)."""
    t = tiers(O)[k]
    if t["apex"] is not None:
        a = t["apex"]
        z0 = a - 0.32
        hw = float(half_at(t, z0))
        low = [(x, z0 + 0.03 * math.cos(9.0 * x)) for x in np.linspace(-hw, hw, 9)]
        return np.array(low + [(0.0, a + 0.01)])
    top = top_edge(O, k)
    rng = np.random.default_rng(seed)
    upper = [(x, z + 0.01) for x, z in top]                        # right to left
    xs = np.array([x for x, _ in top])
    lowx = np.linspace(xs[-1], xs[0], 4 * len(xs))
    low = [(float(x), float(np.interp(x, xs[::-1], [z for _, z in top][::-1])) - 0.045
            - 0.03 * abs(math.sin(9.0 * x + rng.uniform(0.0, 0.3)))) for x in lowx]
    return np.array(low + upper)


def bank(O):
    """The snow bank round the trunk (CCW): a lumpy mound across the bottom tier's foot."""
    h = 0.5 * O["width"] * 0.95
    xs = np.linspace(h, -h, 25)
    top = [(x, 0.06 + 0.26 * (1.0 - (x / h) ** 2) ** 0.6 + 0.02 * math.sin(9.0 * x)) for x in xs]
    return np.array([(-h - 0.06, -0.05), (h + 0.06, -0.05)] + top)


def stand(O, d):
    """A door's standing point (x, y, z): her feet on its shelf `STAND` behind her tier's card, her eyes (`eyes` over
    her feet) 3 cm under the window's middle."""
    cx, cz = d["at"]
    return (cx, tiers(O)[d["tier"]]["y"] + STAND, cz - 0.03 - d["eyes"])


def _swag(p0, p1, sag, n=24):
    u = np.linspace(0.0, 1.0, n)
    x = p0[0] + (p1[0] - p0[0]) * u
    z = p0[1] + (p1[1] - p0[1]) * u - sag * 4.0 * u * (1.0 - u)
    return np.column_stack([x, z])


def _garland(O):
    """(swags, bulbs, rows): the garland's cord as swags [(tier, path (m, 2) x-z)] zigzagging down the tree: across the top
    tier over its window, draped along the middle and the bottom tiers' top edges, and across the bottom tier under its
    windows, each swag from the side the last one ended; and the bulbs (x, z) hanging from it every `BULB_STEP` m,
    top first, but none over a window or its frame (a bulb never hangs in front of a face)."""
    lay = tiers(O)
    D = O["doors"]
    rows = [(2, max(d["at"][1] + 0.5 * d["size"][1] for d in D if d["tier"] == 2) + 0.24),
            (1, lay[1]["top"] + 0.03), (0, lay[0]["top"] + 0.03),
            (0, min(d["at"][1] - 0.5 * d["size"][1] for d in D if d["tier"] == 0) - 0.12)]
    swags, side = [], -1.0
    for ti, z in rows:
        hw = float(half_at(lay[ti], min(z, lay[ti]["top"]))) - 0.03
        n = max(1, int(round(2.0 * hw / 0.4)))
        xs = np.linspace(side * hw, -side * hw, n + 1)
        path = np.concatenate([_swag((a, z), (b, z), 0.05)[(0 if j == 0 else 1):] for j, (a, b) in
                               enumerate(zip(xs[:-1], xs[1:]))])
        swags.append((ti, path))
        side = -side
    pts, rows = [], []
    for row, (_ti, s_) in enumerate(swags):
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(s_, axis=0), axis=1))])
        n = max(1, int(seg[-1] / BULB_STEP))
        for u in (np.arange(n) + 0.5) / n:
            at = u * seg[-1]
            x, z = float(np.interp(at, seg, s_[:, 0])), float(np.interp(at, seg, s_[:, 1])) - 0.02
            clear = all(abs(x - d["at"][0]) > 0.5 * d["size"][0] + 0.07
                        or not (d["at"][1] - 0.5 * d["size"][1] - 0.05 < z
                                and z - 0.14 < d["at"][1] + 0.5 * d["size"][1] + 0.05) for d in D)
            if clear:
                pts.append((x, z))
                rows.append(row)
    return swags, np.array(pts).reshape(-1, 2), rows


def garland(O):
    """(swags, bulbs): see `_garland`."""
    swags, pts, _rows = _garland(O)
    return swags, pts


def bulb_rows(O):
    """Each garland bulb's row, top first: the swag it hangs from (0 over the top window, 1 along the middle tier's top
    edge, 2 along the bottom tier's top edge, 3 under the bottom windows)."""
    return _garland(O)[2]


def front_y(O, x, z):
    """y just in front of the frontmost card at (x, z) (the tier whose card is there, the nearest one)."""
    y = None
    for k, t in enumerate(tiers(O)):
        top = t["top"] + 0.1
        if t["base"] - 0.05 <= z <= top and abs(x) <= float(half_at(t, min(max(z, t["base"]), t["top"]))) + 0.08:
            y = t["y"] if y is None else min(y, t["y"])
    return (0.0 if y is None else y) - 0.012


LIGHTS_PER_SIDE = (4, 3, 4)


def light_points(O, per=LIGHTS_PER_SIDE):
    """The fairy lights along the tiers' sides (x, z): `per` a side, bottom tier first, left side then right."""
    out = []
    lay = tiers(O)
    for k, (t, n) in enumerate(zip(lay, per)):
        # the bottom tier's on its upper half: a view of the whole tree crops its foot's corners
        lo = t["base"] + 0.55 * (t["top"] - t["base"]) if k == 0 else lay[k - 1]["top"] + 0.12
        hi = t["top"] - (0.08 if t["apex"] is None else 0.45)
        for s in (-1.0, 1.0):
            for z in np.linspace(lo, hi, n):
                out.append((s * (float(half_at(t, z)) - 0.1), float(z)))
    return np.array(out)


def tip(O):
    return (0.0, tiers(O)[2]["y"] - PAPER, O["height"])


def star_rest(O):
    """The star's middle when it sits on the socket."""
    return (0.0, tiers(O)[2]["y"] - 0.03, O["height"] + 0.42 * O["star_size"])


def star_outline(r, inner=0.45, n=5, rot=90.0):
    a = np.radians(rot + np.arange(2 * n) * 180.0 / n)
    rr = np.where(np.arange(2 * n) % 2 == 0, r, r * inner)
    return np.column_stack([rr * np.cos(a), rr * np.sin(a)])


def flake_outline(r, rot=0.0):
    """A cut-paper snowflake: six long arms with a short one between each two (24 points)."""
    a = np.radians(rot + np.arange(24) * 15.0)
    rr = np.tile([r, 0.32 * r, 0.55 * r, 0.32 * r], 6)
    return np.column_stack([rr * np.cos(a), rr * np.sin(a)])


def picture(kind, cx, cz, s):
    """A door's cut-paper picture: [(role, outline (m, 2))] in x-z, `s` m across, round (cx, cz); never a digit."""
    def circ(x, z, r, n=20):
        a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        return np.column_stack([cx + x + r * np.cos(a), cz + z + r * np.sin(a)])
    h = 0.5 * s
    if kind == "star":
        return [("picture", star_outline(h) + (cx, cz))]
    if kind == "heart":
        t = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        x = 16 * np.sin(t) ** 3
        z = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return [("picture", np.column_stack([cx + h * x / 17.0, cz + h * z / 17.0])[::-1])]
    if kind == "bauble":
        cap = np.array([[-0.18, 0.0], [0.18, 0.0], [0.18, 0.16], [-0.18, 0.16]]) * h + (cx, cz + 0.62 * h)
        return [("picture", circ(0.0, -0.12 * h, 0.72 * h, 28)), ("picture2", cap)]
    if kind == "bell":
        z = np.linspace(-0.75, 0.7, 12)
        right = np.column_stack([(0.16 + 0.52 * ((0.7 - z) / 1.45) ** 1.6) * h, z * h])
        lip = np.array([[0.8, -0.86], [0.8, -0.75]]) * h
        P = np.vstack([lip, right, (right * (-1, 1))[::-1], (lip * (-1, 1))[::-1]])
        return [("picture", P + (cx, cz)), ("picture2", circ(0.0, -0.95 * h, 0.14 * h, 12))]
    if kind == "flake":
        return [("picture2", flake_outline(h) + (cx, cz))]
    # holly: two leaves (pine paper on the door) and three berries
    def leaf(ang):
        u = np.linspace(0.0, 1.0, 9)
        w = 0.28 * np.sin(np.pi * u) + 0.06 * np.sin(np.pi * u) * np.cos(6.0 * np.pi * u)
        P = np.vstack([np.column_stack([u, w]), np.column_stack([u[::-1], -w[::-1]])[1:-1]]) * 0.95 * h
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        return P @ np.array([[c, s_], [-s_, c]]) + (cx, cz - 0.1 * h)
    return [("picture2", leaf(25.0)), ("picture2", leaf(155.0)[::-1]),
            ("picture", circ(-0.12 * h, -0.02 * h, 0.13 * h, 12)), ("picture", circ(0.12 * h, -0.02 * h, 0.13 * h, 12)),
            ("picture", circ(0.0, 0.14 * h, 0.13 * h, 12))]


def _clear_of_tree(O, x, z, margin):
    """Whether (x, z) seen from the front is `margin` clear of the tree's outline and of the star's path over its tip."""
    lay = tiers(O)
    H = O["height"]
    if abs(x) < 0.5 * O["star_size"] + 0.2 + margin and z > H - 0.35:
        return False
    for t in lay:
        top = t["top"] + 0.12
        if t["base"] - 0.1 - margin <= z <= top + margin and abs(x) < float(half_at(t, min(max(z, t["base"]),
                                                                                          t["top"]))) + margin:
            return False
    return True


def night_layout(O):
    """The night's pieces: {sky: (x0, x1, z0, z1, y), ground: (x0, x1, y0, y1), stars: [(x, z, r, rot, role)],
    moon: (x, z, r), drifts: [(role, y, outline)], flakes: [(x, y, z, r, rot, role, top, bob, period, phase, twist,
    period2, phase2)]}. Two thirds of the stars and every snowflake are round the tree (within twice its width and
    up to 1.5 times its height), where a view of the whole tree sees them; none behind the star's path, no snowflake
    over the tree's outline (so never over a window), the snowflakes at depths from just in front of the tree to the
    backdrop."""
    N = O["night"]
    W, Hn, yb = N["width"], N["height"], N["back"]
    rng = np.random.default_rng(1000 + N["seed"])
    H, Wt = O["height"], O["width"]
    stars = []
    tries = 0
    while len(stars) < N["stars"] and tries < 20000:
        tries += 1
        near = len(stars) < (2 * N["stars"]) // 3
        x = rng.uniform(-Wt, Wt) if near else rng.uniform(-0.5 * W, 0.5 * W)
        z = rng.uniform(0.35 * H, 1.5 * H) if near else rng.uniform(0.25 * Hn, Hn - 0.3)
        if abs(x) < 0.5 * O["star_size"] + 0.3 and z > H - 0.35:          # behind the star's path
            continue
        size = rng.random()
        r = 0.09 + 0.05 * rng.random() if size < 0.25 else (0.05 + 0.02 * rng.random() if size < 0.6 else
                                                               0.025 + 0.01 * rng.random())
        stars.append((float(x), float(z), float(r), float(rng.uniform(0, 72)), "sky_star" if size < 0.4 else "sky_star2"))
    moon = N["moon"] or (-0.5 * Wt, 1.22 * H, 0.32)
    drifts = []
    for k, (role, y, hgt) in enumerate((("drift2", yb - 0.15, 1.5), ("drift2", yb - 0.9, 1.0), ("drift", 1.6, 0.6))):
        xs = np.linspace(0.5 * W, -0.5 * W, 60)
        ph = rng.uniform(0, 6.28, 3)
        z = hgt * (0.55 + 0.25 * np.sin(0.7 * xs + ph[0]) + 0.15 * np.sin(1.9 * xs + ph[1])
                   + 0.05 * np.sin(4.3 * xs + ph[2]))
        drifts.append((role, float(y), np.vstack([[(-0.5 * W, -0.05), (0.5 * W, -0.05)], np.column_stack([xs, z])])))
    flakes, tries = [], 0
    while len(flakes) < N["flakes"] and tries < 20000:
        tries += 1
        y = rng.uniform(-0.4, yb - 0.4)
        spread = 1.0 + 0.12 * (y + 0.4)                   # deeper, a little wider: a view from the front widens there
        x, z = rng.uniform(-0.95 * Wt * spread, 0.95 * Wt * spread), rng.uniform(0.5, 1.45 * H)
        r = FLAKE_SIZES[len(flakes) % 3]
        if not _clear_of_tree(O, x, z, r + 0.12):
            continue
        if any((x - f[0]) ** 2 + (z - f[2]) ** 2 < (0.25 + r + f[3]) ** 2 for f in flakes):
            continue
        if (x - moon[0]) ** 2 + (z - moon[1]) ** 2 < (moon[2] + r + 0.1) ** 2:
            continue
        flakes.append((float(x), float(y), float(z), r, float(rng.uniform(0, 30)),
                       "flake" if len(flakes) % 4 else "flake2", float(Hn + 3.0),
                       float(rng.uniform(0.02, 0.045)), float(rng.uniform(1.6, 3.0)), float(rng.uniform(0, 6.28)),
                       float(rng.uniform(15.0, 35.0)), float(rng.uniform(3.0, 5.5)), float(rng.uniform(0, 6.28))))
    return {"sky": (-0.5 * W, 0.5 * W, -0.3, Hn, yb), "ground": (-0.5 * W, 0.5 * W, -N["front"], yb + 0.05),
            "stars": stars, "moon": moon, "drifts": drifts, "flakes": flakes}


# ===================================================================================================================
# motion
# ===================================================================================================================
def _hash(a, b):
    v = math.sin(a * 12.9898 + b * 78.233) * 43758.5453
    return v - math.floor(v)


def door_angle(d, times, k=0, step=STEP_DEFAULT):
    """How far door d is open (radians, 0 shut) at clip seconds `times`. Bursting (`ease` 0): it starts a step before
    `open` and is nine tenths open ON it, swings past (about an eighth), and wobbles back on its hinge; easing: it opens
    over the `ease` seconds before `open` and wobbles a little. Over `strain` seconds before it starts it rattles in its
    latch (up to 4 degrees, a different amount on each step)."""
    t = np.asarray(times, float)
    A = math.radians(d["swing"])
    out = np.zeros(t.shape)
    if d["open"] is None:
        return out
    tau = t - d["open"]
    lead = 1.0 / (step if step > 0 else STEP_DEFAULT)
    if d["ease"] <= 0.0:
        u = np.clip(tau + lead, 0.0, None)
        ang = A * (1.0 - np.exp(-u / 0.09) * np.cos(2.0 * np.pi * u / 0.36))
        start = -lead
    else:
        e = d["ease"]
        u = np.clip((tau + e) / e, 0.0, 1.0)
        after = np.clip(tau, 0.0, None)
        ang = A * (u * u * (3.0 - 2.0 * u)) + A * 0.08 * np.exp(-after / 0.25) * np.sin(2.0 * np.pi * after / 0.35)
        start = -e
    out = np.where(tau >= start, ang, 0.0)
    if d["strain"] > 0.0:
        rattle = np.array([math.radians(4.0) * _hash(round(v * 120.0), k + 1) for v in t])
        out = np.where((tau >= start - d["strain"]) & (tau < start), rattle, out)
    return out


def lit(t_on, times, step=0.0):
    """1 where a bulb lit at `t_on` shows lit, else 0: on keys at the steps of a `step` grid (each held a 1/step s),
    from the step held on its time's frame (the step at or just before it); on every frame (step 0) from its time."""
    t = np.asarray(times, float)
    if t_on is None:
        return np.zeros(t.shape)
    held = 1.0 / step if step > 0.0 else 0.0
    return (t + held > t_on + 1e-6).astype(float) if held else (t >= t_on - 1e-6).astype(float)


def flashed(O, k, times):
    """1 where bulb k shows lit by a `flash` (on a step grid: from the step held on its time, for `hold` s), else 0."""
    t = np.asarray(times, float)
    out = np.zeros(t.shape)
    if O["flash"] is None:
        return out
    row = bulb_rows(O)[k]
    held = 1.0 / O["step"] if O["step"] > 0.0 else 0.0
    for f in O["flash"]:
        if row in f["rows"]:
            out = np.maximum(out, ((t + held > f["t"] + 1e-6) & (t < f["t"] + f["hold"])).astype(float))
    return out


def flicker(O, k, times):
    """1 where lit bulb k's glow is out for a step inside `flicker` (about a third of the steps), else 0."""
    t = np.asarray(times, float)
    if O["flicker"] is None:
        return np.zeros(t.shape)
    a, b = O["flicker"]
    return np.array([float(a <= v < b and _hash(round(v * 120.0), 31 + k) < 0.33) for v in t])


def star_motion(O, times):
    """(z over its rest (n,), hidden (n,), turn about y radians (n,)): carried down `fall` m over `drop` s, slowing
    into the socket ON `t` (a hand sets it), then rocking a little as it settles; hidden before it is carried in."""
    t = np.asarray(times, float)
    S = O["star"]
    if S is None:
        return np.zeros(t.shape), np.ones(t.shape), np.zeros(t.shape)
    tau = t - S["t"]
    u = np.clip(1.0 + tau / S["drop"], 0.0, 1.0) if S["drop"] > 0 else (tau >= 0).astype(float)
    z = S["fall"] * (1.0 - u) ** 2
    after = np.clip(tau, 0.0, None)
    turn = np.where(tau > 0, math.radians(6.0) * np.exp(-after / 0.3) * np.sin(2.0 * np.pi * after / 0.4), 0.0)
    hidden = (tau < -S["drop"] - 1e-6).astype(float)
    return z, hidden, turn


def flake_motion(f, times):
    """(z offset (n,), turn about z radians (n,)) of a hanging snowflake: it bobs on its thread and turns on it."""
    t = np.asarray(times, float)
    _x, _y, _z, _r, _rot, _role, _top, bob, per, ph, tw, per2, ph2 = f
    return bob * np.sin(2.0 * np.pi * t / per + ph), np.radians(tw) * np.sin(2.0 * np.pi * t / per2 + ph2)


def objects(name, O):
    ob = {"tiers": f"{name}_tiers", "walls": f"{name}_walls", "lids": f"{name}_lids", "garland": f"{name}_garland",
          "star": f"{name}_star"}
    for k in range(3):
        ob[f"lights{k}"] = f"{name}_lights{k}"
    if any(stand(O, d)[2] > 0.005 for d in O["doors"]):
        ob["shelves"] = f"{name}_shelves"
    for k, d in enumerate(O["doors"]):
        ob[f"door_{d['name']}"] = f"{name}_door_{d['name']}"
    for k in range(O["garland"]):
        ob[f"bulb{k}"] = f"{name}_bulb{k}"
        ob[f"glow{k}"] = f"{name}_glow{k}"
    if O["night"] is not None:
        ob["night"] = f"{name}_night"
        for k in range(len(night_layout(O)["flakes"])):
            ob[f"flake{k}"] = f"{name}_flake{k}"
            ob[f"thread_flake{k}"] = f"{name}_thread_flake{k}"
    return ob


def card(name, O, roles):
    r5 = lambda v: round(float(v), 5)
    H, W = O["height"], O["width"]
    ob = objects(name, O)
    lo = [-0.5 * W - 0.2, -0.16, -0.06]                     # the snow bank is the front-most thing
    hi = [0.5 * W + 0.2, 2.0 * O["depth"] + BACK + CARD + 0.02, H + O["star_size"]]   # the top tier's back wall
    if O["night"] is not None:
        N = night_layout(O)
        lo = [N["sky"][0], N["ground"][2], -0.3]
        hi = [N["sky"][1], max(N["sky"][4] + 0.02, hi[1]), max(N["sky"][3], hi[2])]
    looks, anchors = [], []
    for d in O["doors"]:
        cx, cz = d["at"]
        p = stand(O, d)
        looks.append({"name": f"window_{d['name']}", "point": [r5(cx), r5(tiers(O)[d["tier"]]["y"]), r5(cz)]})
        anchors.append({"name": f"stand_{d['name']}", "point": [r5(v) for v in p], "dir": [0.0, -1.0, 0.0]})
        anchors.append({"name": f"window_{d['name']}", "point": [r5(cx), r5(tiers(O)[d["tier"]]["y"]), r5(cz)],
                        "dir": [0.0, -1.0, 0.0]})
    tp = tip(O)
    looks.append({"name": "tip", "point": [r5(v) for v in tp]})
    anchors.append({"name": "tip", "point": [r5(v) for v in tp], "dir": [0.0, 0.0, 1.0]})
    looks.append({"name": "star", "point": [r5(v) for v in star_rest(O)], "object": ob["star"]})
    _cord, bulbs = garland(O)
    return {"size": [r5(h - l) for l, h in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles), "use": {"look": looks, "anchor": anchors},
            "tree": {"height": H, "width": W,
                     "doors": [{"name": d["name"], "at": [r5(v) for v in d["at"]], "size": [r5(v) for v in d["size"]],
                                "hinge": d["hinge"], "open": d["open"], "stand": [r5(v) for v in stand(O, d)],
                                "picture": d["picture"]} for d in O["doors"]],
                     "bulbs": [[r5(x), r5(z), t] for (x, z), (t, _c) in zip(bulbs, O["bulbs"])],
                     "star": O["star"], "lights": O["lights"], "objects": ob}}
