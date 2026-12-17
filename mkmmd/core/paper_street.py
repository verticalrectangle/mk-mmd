"""A neighbourhood of small cut-paper houses on a dark ground (the library prop `paper_street`, docs/design.md: the
library table), bpy-free: the options, the layout, the wires' sagging spans, the lights that run along them and the
windows' colours over time (mkmmd/blender/library/props/paper_street.py builds the meshes and keys them).

The prop's root is the ground's middle at z = 0. Each house is a closed box of card with a gable roof, its front facing
-Y before its `yaw`, one window in its front that is dark until a key lights it in a colour (a palette slot or a hex,
ON the step that holds the key's time; an empty colour puts it out again). Telephone poles stand where `poles` says.
A wire runs through its stops (a pole's top, a house's front under the eave, or a point) in spans that each sag at
their middle by `sag` of their length; a light runs along it on keys of the share of its length it has reached. Every
motion is held on `step` poses a second from `step_from`, as the paper theatre holds its own."""
import math

import numpy as np

from . import palette as PL


class StreetError(ValueError):
    pass


CARD = 0.02                     # the houses' card
STEP_DEFAULT = 12.0
DEFAULTS = {"ground": [40.0, 40.0], "backdrop": None, "slide": None, "houses": [], "poles": [], "wires": [], "runs": [], "pole_height": 3.2,
            "wire_radius": 0.012, "sag": 0.05, "light_size": 0.22, "step": STEP_DEFAULT, "step_from": 0.0, "seed": 1}
HOUSE_DEFAULTS = {"at": [0.0, 0.0], "yaw": 0.0, "size": [2.4, 2.2, 2.0], "roof": 1.1, "window": [0.0, 1.25],
                  "pane": [0.5, 0.55], "lit": []}
WIRE_DEFAULTS = {"stops": [], "sag": None}
RUN_DEFAULTS = {"wire": 0, "keys": [], "size": None}
ROLES = {"land": "text:iris:0.12", "wall": "overlay:text:0.55", "wall2": "rose:text:0.55", "side": "text:iris:0.4",
         "roof": "text:iris:0.3", "roof2": "pine:text:0.45", "pane": "text:iris:0.18", "frame": "overlay:text:0.3",
         "pole": "gold:text:0.45", "wire": "text:iris:0.2", "light": "gold:surface:0.2", "key": "#20c84a"}
ROLE_DOCS = {"land": "the dark ground", "wall": "the houses' fronts and backs", "wall2": "every other house's",
             "side": "the houses' side walls", "roof": "the roofs", "roof2": "every other house's roof",
             "pane": "a window while it is dark", "frame": "the windows' frames", "pole": "the poles and crossbars",
             "wire": "the wires", "light": "a running light",
             "key": "the backdrop (a key colour footage replaces)"}
MATS = tuple(ROLES)
MI = {k: i for i, k in enumerate(MATS)}


# ===================================================================================================================
# options
# ===================================================================================================================
def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise StreetError(f"paper_street: {what} = {v!r}: a number from {lo:g} to {hi:g}")
    return float(v)


def _vec(v, n, what, lo=-math.inf, hi=math.inf):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise StreetError(f"paper_street: {what} = {v!r}: {n} numbers")
    return [_num(x, what, lo, hi) for x in v]


def _table(v, defaults, what):
    if not isinstance(v, dict):
        raise StreetError(f"paper_street: {what} = {v!r}: a table of {sorted(defaults)}")
    bad = sorted(set(v) - set(defaults))
    if bad:
        raise StreetError(f"paper_street: {what}: unknown {bad}; known {sorted(defaults)}")
    return {**defaults, **v}


def _list(v, what):
    if not isinstance(v, (list, tuple)):
        raise StreetError(f"paper_street: {what} = {v!r}: a list")
    return list(v)


def options(slots):
    s = dict(slots or {})
    known = set(DEFAULTS) | set(ROLES)
    bad = sorted(set(s) - known - set(PL.PALETTES["rose-pine-dawn"]))     # the build hands the palette's slots in too
    if bad:
        raise StreetError(f"paper_street: unknown {bad}; known {sorted(known)}")
    g = lambda k: s.get(k, DEFAULTS[k])
    O = {"pole_height": _num(g("pole_height"), "pole_height", 0.5, 30.0),
         "wire_radius": _num(g("wire_radius"), "wire_radius", 0.001, 0.2),
         "sag": _num(g("sag"), "sag", 0.0, 0.5), "light_size": _num(g("light_size"), "light_size", 0.01, 5.0),
         "step": _num(g("step"), "step", 0.0, 240.0), "step_from": _num(g("step_from"), "step_from"),
         "seed": int(_num(g("seed"), "seed"))}
    gr = g("ground")
    O["ground"] = None if gr is False else _vec(gr, 2, "ground", 0.1, 5000.0)
    bd = g("backdrop")
    O["backdrop"] = None if bd is None or bd is False else _vec(bd, 3, "backdrop", 0.1, 5000.0)
    sl = g("slide")
    if sl is not None:
        sl = _table(sl, {"from": 0.0, "to": None, "speed": [0.0, 0.0]}, "slide")
        sl = {"from": _num(sl["from"], "slide.from"), "speed": _vec(sl["speed"], 2, "slide.speed", -100.0, 100.0),
              "to": None if sl["to"] is None else _num(sl["to"], "slide.to")}
        if sl["to"] is not None and sl["to"] <= sl["from"]:
            raise StreetError(f"paper_street: slide: `to` {sl['to']:g} after `from` {sl['from']:g}")
    O["slide"] = sl
    O["houses"] = []
    for k, h in enumerate(_list(g("houses"), "houses")):
        h = _table(h, HOUSE_DEFAULTS, f"houses[{k}]")
        w, d, e = _vec(h["size"], 3, f"houses[{k}].size", 0.2, 50.0)
        win = _vec(h["window"], 2, f"houses[{k}].window")
        pane = _vec(h["pane"], 2, f"houses[{k}].pane", 0.05, 10.0)
        if abs(win[0]) + 0.5 * pane[0] > 0.5 * w - 0.05 or win[1] - 0.5 * pane[1] < 0.05 \
                or win[1] + 0.5 * pane[1] > e - 0.05:
            raise StreetError(f"paper_street: houses[{k}]: its window {pane} at {win} does not fit its front "
                              f"({w:g} wide, {e:g} to the eave) with 5 cm of card round it")
        lit = []
        for j, key in enumerate(_list(h["lit"], f"houses[{k}].lit")):
            if not isinstance(key, (list, tuple)) or len(key) != 2 or not isinstance(key[1], str):
                raise StreetError(f"paper_street: houses[{k}].lit[{j}] = {key!r}: [t, colour] (a slot, a hex or \"\" "
                                  f"for dark)")
            lit.append((_num(key[0], f"houses[{k}].lit[{j}] t"), key[1]))
        if any(b[0] <= a[0] for a, b in zip(lit, lit[1:])):
            raise StreetError(f"paper_street: houses[{k}].lit: the keys' times rise")
        O["houses"].append({"at": _vec(h["at"], 2, f"houses[{k}].at"), "yaw": _num(h["yaw"], f"houses[{k}].yaw"),
                            "size": [w, d, e], "roof": _num(h["roof"], f"houses[{k}].roof", 0.0, 50.0),
                            "window": win, "pane": pane, "lit": lit})
    O["poles"] = []
    for k, p in enumerate(_list(g("poles"), "poles")):
        if isinstance(p, dict):
            p = _table(p, {"at": None, "height": O["pole_height"]}, f"poles[{k}]")
            O["poles"].append({"at": _vec(p["at"], 2, f"poles[{k}].at"),
                               "height": _num(p["height"], f"poles[{k}].height", 0.5, 30.0)})
        else:
            O["poles"].append({"at": _vec(p, 2, f"poles[{k}]"), "height": O["pole_height"]})
    O["wires"] = []
    for k, wv in enumerate(_list(g("wires"), "wires")):
        wv = _table({"stops": wv} if isinstance(wv, (list, tuple)) else wv, WIRE_DEFAULTS, f"wires[{k}]")
        stops = [stop_point(O, st, f"wires[{k}]") for st in _list(wv["stops"], f"wires[{k}].stops")]
        if len(stops) < 2:
            raise StreetError(f"paper_street: wires[{k}]: at least two stops (\"pole:<k>\", \"house:<k>\", [x, y, z])")
        sag = O["sag"] if wv["sag"] is None else _num(wv["sag"], f"wires[{k}].sag", 0.0, 0.5)
        O["wires"].append({"stops": stops, "sag": sag})
    O["runs"] = []
    for k, r in enumerate(_list(g("runs"), "runs")):
        r = _table(r, RUN_DEFAULTS, f"runs[{k}]")
        wi = r["wire"]
        if isinstance(wi, bool) or not isinstance(wi, int) or not 0 <= wi < len(O["wires"]):
            raise StreetError(f"paper_street: runs[{k}].wire = {wi!r}: a wire's index, 0 to {len(O['wires']) - 1}")
        keys = sorted((_num(t, f"runs[{k}].keys t"), _num(v, f"runs[{k}].keys share", 0.0, 1.0))
                      for t, v in (_vec(kv, 2, f"runs[{k}].keys[]") for kv in _list(r["keys"], f"runs[{k}].keys")))
        if len(keys) < 2:
            raise StreetError(f"paper_street: runs[{k}].keys: at least two [t, share of the wire 0..1]")
        size = O["light_size"] if r["size"] is None else _num(r["size"], f"runs[{k}].size", 0.01, 5.0)
        O["runs"].append({"wire": wi, "keys": keys, "size": size})
    return O


def stop_point(O, st, what):
    """A wire's stop as a world point: `"pole:<k>"` a pole's crossbar, `"house:<k>"` a house's front under its eave
    above its window, or [x, y, z]."""
    if isinstance(st, str) and ":" in st:
        kind, _, i = st.partition(":")
        seq = {"pole": O["poles"], "house": O["houses"]}.get(kind)
        if seq is None or not i.isdigit() or int(i) >= len(seq):
            raise StreetError(f"paper_street: {what}: stop {st!r}: \"pole:<k>\" or \"house:<k>\" of one there is")
        return pole_top(seq[int(i)]) if kind == "pole" else house_point(seq[int(i)])
    return tuple(_vec(st, 3, f"{what} stop"))


# ===================================================================================================================
# layout
# ===================================================================================================================
def house_frame(h):
    """(origin, R): a house's own frame (x along its front, y back from it, z up; its front's middle at the ground)."""
    c, s = math.cos(math.radians(h["yaw"])), math.sin(math.radians(h["yaw"]))
    return np.array([h["at"][0], h["at"][1], 0.0]), np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def house_world(h, p):
    o, R = house_frame(h)
    return tuple(float(v) for v in o + R @ np.asarray(p, float))


def house_point(h):
    """Where a wire meets a house: on its front, above its window, just under the eave."""
    return house_world(h, (h["window"][0], -0.02, h["size"][2] - 0.12))


def window_point(h):
    return house_world(h, (h["window"][0], -0.02, h["window"][1]))


def pole_top(p):
    """A pole's crossbar middle, where its wires hang."""
    return (p["at"][0], p["at"][1], p["height"] - 0.18)


def span(a, b, sag, n=16):
    """The wire from `a` to `b` as a hanging line: n + 1 points, dipping `sag` of its length at its middle (a
    parabola, a hanging wire's shape at these sags)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = np.linspace(0.0, 1.0, n + 1)[:, None]
    pts = a + (b - a) * u
    pts[:, 2] -= sag * float(np.linalg.norm(b - a)) * 4.0 * (u[:, 0] * (1.0 - u[:, 0]))
    return pts


def wire_path(w, n=16):
    """A wire's whole line through its stops: (points (m, 3), the share of its length at each point 0..1)."""
    S = w["stops"]
    pts = np.concatenate([span(S[i], S[i + 1], w["sag"], n)[(1 if i else 0):] for i in range(len(S) - 1)])
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, d / max(d[-1], 1e-9)


def along(w, share):
    """The point `share` (0..1) of a wire's length along it, per share."""
    pts, s = wire_path(w)
    share = np.clip(np.asarray(share, float), 0.0, 1.0)
    return np.column_stack([np.interp(share, s, pts[:, j]) for j in range(3)])


# ===================================================================================================================
# motion
# ===================================================================================================================
def start(O, t):
    """The clip second motion keyed on `t` starts: the step of the `step` grid from `step_from` that holds `t` (a time
    written to four decimals counts as its own step); `t` itself with no grid."""
    step, s0 = O["step"], O["step_from"]
    return t if step <= 0.0 else s0 + math.floor((t - s0) * step + 1e-3) / step


def run_motion(O, r, times):
    """(points (n, 3), shown (n,)) of a running light per time: its share of the wire eased linearly between its
    keys (each ON the step that holds it), shown from its first key's step to its last's."""
    t = np.asarray(times, float)
    ts = np.array([start(O, k[0]) for k in r["keys"]])
    vs = np.array([k[1] for k in r["keys"]])
    shown = (t + 1.5e-4 >= ts[0]) & (t <= ts[-1] + 1e-3)
    return along(O["wires"][r["wire"]], np.interp(t, ts, vs)) + slide_offset(O, t), shown


def slide_offset(O, times):
    """(n, 3): how far everything but the backdrop has slid per time: `speed` m/s along the ground from the step that
    holds `from` until `to` (on for ever without it), none before."""
    t = np.asarray(times, float)
    out = np.zeros((len(t), 3))
    s = O["slide"]
    if s is None:
        return out
    t0 = start(O, s["from"])
    dt = np.clip(t + 1.5e-4 - t0, 0.0, None)
    if s["to"] is not None:
        dt = np.minimum(dt, start(O, s["to"]) - t0)
    out[:, 0], out[:, 1] = s["speed"][0] * dt, s["speed"][1] * dt
    return out


def colours(h):
    """The window's colours in order of first use (the dark one, "", never among them)."""
    out = []
    for _t, c in h["lit"]:
        if c and c not in out:
            out.append(c)
    return out


def lit_state(O, h, times):
    """The index into `colours(h)` the window shows per time (-1 dark): each key's colour from the step that holds
    it."""
    t = np.asarray(times, float) + 1.5e-4
    cs = colours(h)
    out = np.full(len(t), -1)
    for tk, c in h["lit"]:
        out = np.where(t >= start(O, tk), cs.index(c) if c else -1, out)
    return out


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, O):
    ob = {"ground": f"{name}_ground", "poles": f"{name}_poles", "backdrop": f"{name}_backdrop"}
    for k, h in enumerate(O["houses"]):
        ob[f"house{k}"] = f"{name}_house{k}"
        for j, _c in enumerate(colours(h)):
            ob[f"house{k}_lit{j}"] = f"{name}_house{k}_lit{j}"
    for k in range(len(O["wires"])):
        ob[f"wire{k}"] = f"{name}_wire{k}"
    for k in range(len(O["runs"])):
        ob[f"run{k}"] = f"{name}_run{k}"
    return ob


def bounds(O):
    pts = [[0.0, 0.0, 0.0]]
    if O["ground"] is not None:
        gw, gd = O["ground"]
        pts += [[-0.5 * gw, -0.5 * gd, 0.0], [0.5 * gw, 0.5 * gd, 0.0]]
    if O["backdrop"] is not None:
        y, bw, bh = O["backdrop"]
        pts += [[-0.5 * bw, y, -1.0], [0.5 * bw, y, bh - 1.0]]
    for h in O["houses"]:
        w, d, e = h["size"]
        for x in (-0.5 * w - 0.2, 0.5 * w + 0.2):
            for y in (-0.2, d + 0.2):
                pts.append(house_world(h, (x, y, e + h["roof"] + 0.1)))
    for p in O["poles"]:
        pts.append([p["at"][0], p["at"][1], p["height"]])
    for w in O["wires"]:
        pts += [list(v) for v in wire_path(w)[0]]
    P = np.asarray(pts, float)
    s = O["slide"]
    if s is not None:                                     # everything it slides through (a minute without a `to`)
        span = (s["to"] if s["to"] is not None else s["from"] + 60.0) - s["from"]
        P = np.vstack([P, P + np.array([s["speed"][0] * span, s["speed"][1] * span, 0.0])])
    return P.min(axis=0), P.max(axis=0)


def card(name, O, roles):
    r5 = lambda v: round(float(v), 5)
    lo, hi = bounds(O)
    anchors, looks = [], []

    def add(nm, pt, dr):
        pt = [r5(v) for v in pt]
        anchors.append({"name": nm, "point": pt, "dir": [float(v) for v in dr]})
        looks.append({"name": nm, "point": pt})

    for k, h in enumerate(O["houses"]):
        c, s = math.cos(math.radians(h["yaw"])), math.sin(math.radians(h["yaw"]))
        add(f"house{k}", house_point(h), (s, -c, 0.0))
        add(f"window{k}", window_point(h), (s, -c, 0.0))
    for k, p in enumerate(O["poles"]):
        add(f"pole{k}", pole_top(p), (0.0, 0.0, 1.0))
    return {"size": [r5(b - a) for a, b in zip(lo, hi)], "origin": "keep", "front": "-Y", "blocks": False,
            "bounds": {"min": [r5(v) for v in lo], "max": [r5(v) for v in hi]}, "layers": [], "colliders": [],
            "slots": dict(roles), "use": {"look": looks, "anchor": anchors},
            "street": {"houses": len(O["houses"]), "poles": len(O["poles"]), "wires": len(O["wires"]),
                       "objects": objects(name, O)}}
