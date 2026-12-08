"""The paper maze (`card = "library:paper_maze"`; docs/design.md: Props), numpy only: the options, the plan (a grid of
cells, two closed loops of corridor, the rest grown as branches that end in dead ends with little desks, one way out
in the border nobody reaches), the partitions (each straight run of wall one strip of paper folded accordion-wise),
the pawns' run round the loops on the step grid, the turn of the board about an axis, the threads to the control and
the bait hung from it, and the card. The Blender side is mkmmd/blender/library/props/paper_maze.py.

The prop's frame: the board's top at z 0, its middle at the origin, the cells along +x and +y."""
import math

import numpy as np

from .paper_toy import Grid, aim

__all__ = ["MazeError", "MAZE", "ROLES", "MATS", "options", "layout", "turn_angle", "turn_matrix", "thread_shown", "run_clock", "jerk_amount", "control_at", "shadow_motion",
           "pawn_motion", "thread_keys", "bait_motion", "card", "Grid"]


class MazeError(ValueError):
    pass


MAZE = {"cells": (10, 10), "cell": 0.5, "wall": 0.18, "fold": 0.03, "thick": 0.004, "seed": 1, "desks": True,
        "picture": (), "count": 8, "height": 0.36, "face": None, "lean": 1.0, "speed": 1.6, "heads": "left",
        "step": 12.0, "step_from": 0.0, "on": (), "run": None, "control": None, "thread_r": 0.0005, "turn": None,
        "bait": None, "loops": None, "clear": None, "flat": False, "laps": None, "jerk": None, "halt": (),
        "shadow": None}
ROLES = {"board": "foam:base:0.5", "tile": "foam:base:0.58", "panel": "base", "rail": "subtle:base:0.35",
         "desk": "gold:base:0.45", "screen": "pine", "track": "pine:text:0.4", "card_edge": "surface",
         "thread": "text", "carrot": "gold", "leaf": "pine", "shade": "pine:base:0.45"}
MATS = ["board", "tile", "panel", "rail", "desk", "screen", "track", "card_edge", "thread", "carrot", "leaf", "shade"]
RAIL = 0.22                  # the top band of a partition, a share of its height
TRACK_W = 0.012              # the slot the pawns ride, m
POSES = {1: (0,), 2: (0, 1), 3: (0, 1, 2, 1)}     # the pictures shown on successive steps
TURN_DEFAULT = {"turns": 1.0, "pivot": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0)}
BAIT_DEFAULT = {"size": 0.22, "swing": 3.0, "period": 1.6}
JERK_DEFAULT = {"lift": 0.03, "pull": 0.08, "back": 0.25}
SHADOW_DEFAULT = {"height": 1.2, "out": None}
SHADOW_Z = 0.002             # a shadow lies this far over the board by default (over its tiles and tracks)


# ===================================================================================================================
# options
# ===================================================================================================================
def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise MazeError(f"paper_maze: {what} = {v!r}: a number {lo:g} .. {hi:g}")
    return float(v)


def _vec(v, what, n=3):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise MazeError(f"paper_maze: {what} = {v!r}: {n} numbers")
    return tuple(_num(c, what) for c in v)


def _window(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise MazeError(f"paper_maze: {what} = {v!r}: [from, to] clip seconds")
    a, b = _num(v[0], what), _num(v[1], what)
    if b <= a:
        raise MazeError(f"paper_maze: {what} = {v!r}: `to` must come after `from`")
    return a, b


def options(slots):
    """The maze's own slots (MAZE) checked and filled; colour slots are left to the builder."""
    o = dict(MAZE)
    if "cells" in slots:
        c = slots["cells"]
        if not isinstance(c, (list, tuple)) or len(c) != 2 or not all(
                isinstance(k, int) and not isinstance(k, bool) and 6 <= k <= 40 for k in c):
            raise MazeError(f"paper_maze: cells = {c!r}: [across, deep], whole numbers 6 .. 40")
        o["cells"] = tuple(c)
    for k, lo, hi in (("cell", 0.05, 5.0), ("wall", 0.01, 3.0), ("fold", 0.0, 0.5), ("thick", 0.0005, 0.05),
                      ("height", 0.02, 3.0), ("lean", 0.0, 1.0), ("speed", 0.0, 50.0), ("step", 0.0, 240.0),
                      ("thread_r", 0.0002, 0.02)):
        if k in slots:
            o[k] = _num(slots[k], k, lo, hi)
    if "step_from" in slots:
        o["step_from"] = _num(slots["step_from"], "step_from")
    if "on" in slots:
        on = slots["on"]
        on = [on] if isinstance(on, (int, float)) and not isinstance(on, bool) else on
        o["on"] = tuple(_num(t, "on") for t in on)
    if "seed" in slots:
        o["seed"] = int(slots["seed"])
    for k in ("desks", "flat"):
        if k in slots:
            o[k] = bool(slots[k])
    if "count" in slots:
        c = slots["count"]
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 24:
            raise MazeError(f"paper_maze: count = {c!r}: a whole number 0 .. 24")
        o["count"] = c
    p = slots.get("picture", ())
    p = [p] if isinstance(p, str) else p
    if not isinstance(p, (list, tuple)) or not all(isinstance(s, str) and s for s in p) or len(p) > 3:
        raise MazeError(f"paper_maze: picture = {slots.get('picture')!r}: one to three picture files (a figure's "
                        "poses, RGBA, its feet on the bottom edge, all of one size)")
    o["picture"] = tuple(p)
    if o["count"] and not o["picture"]:
        raise MazeError("paper_maze: give `picture` (the pawns' poses) or `count = 0`")
    if slots.get("heads", "left") not in ("left", "right"):
        raise MazeError(f"paper_maze: heads = {slots['heads']!r}: \"left\" or \"right\" (the way the figure in the "
                        "picture runs)")
    o["heads"] = slots.get("heads", "left")
    for k in ("face", "control"):
        if slots.get(k) is not None:
            o[k] = _vec(slots[k], k)
    if slots.get("run") is not None:
        o["run"] = _window(slots["run"], "run")
    t = slots.get("turn")
    if t is not None:
        if not isinstance(t, dict) or "from" not in t or "to" not in t:
            raise MazeError(f"paper_maze: turn = {t!r}: {{from, to, turns = 1, pivot, axis}}")
        tt = dict(TURN_DEFAULT)
        tt["from"], tt["to"] = _window([t["from"], t["to"]], "turn")
        if "turns" in t:
            tt["turns"] = _num(t["turns"], "turn.turns", -20.0, 20.0)
        for k in ("pivot", "axis"):
            if k in t:
                tt[k] = _vec(t[k], f"turn.{k}")
        a = np.asarray(tt["axis"], float)
        if np.linalg.norm(a) < 1e-9:
            raise MazeError("paper_maze: turn.axis is zero")
        tt["axis"] = tuple(float(v) for v in a / np.linalg.norm(a))
        o["turn"] = tt
    b = slots.get("bait")
    if b is not None:
        if not isinstance(b, dict) or "at" not in b:
            raise MazeError(f"paper_maze: bait = {b!r}: {{at, size = 0.22, swing = 3, period = 1.6}}")
        if o["control"] is None:
            raise MazeError("paper_maze: the bait hangs from `control`: give it")
        bb = dict(BAIT_DEFAULT)
        bb["at"] = _vec(b["at"], "bait.at")
        for k, lo, hi in (("size", 0.01, 3.0), ("swing", 0.0, 45.0), ("period", 0.1, 20.0)):
            if k in b:
                bb[k] = _num(b[k], f"bait.{k}", lo, hi)
        o["bait"] = bb
    lp = slots.get("loops")
    if lp is not None:
        nx, ny = o["cells"]
        ok = isinstance(lp, (list, tuple)) and len(lp) == 2 and all(
            isinstance(r, (list, tuple)) and len(r) == 4 and all(isinstance(v, int) and not isinstance(v, bool)
                                                                for v in r) for r in lp)
        if not ok or not all(0 <= r[0] and r[0] + 1 < r[2] < nx and 0 <= r[1] and r[1] + 1 < r[3] < ny for r in lp):
            raise MazeError(f"paper_maze: loops = {lp!r}: two rectangles of cells [x0, y0, x1, y1], each at least "
                            "3 x 3, inside `cells`")
        o["loops"] = tuple(tuple(r) for r in lp)
    cl = slots.get("clear")
    if cl is not None:
        if not isinstance(cl, dict) or "at" not in cl or o["face"] is None:
            raise MazeError(f"paper_maze: clear = {cl!r}: {{at, radius = 0.16}} (with `face`, the lens it is kept "
                            "clear from)")
        o["clear"] = {"at": _vec(cl["at"], "clear.at"), "radius": _num(cl.get("radius", 0.16), "clear.radius",
                                                                      0.0, 5.0)}
    if slots.get("laps") is not None:
        o["laps"] = _num(slots["laps"], "laps", 0.0, 20.0)
    j = slots.get("jerk")
    if j is not None:
        if not isinstance(j, dict) or not isinstance(j.get("times"), (list, tuple)) or o["control"] is None:
            raise MazeError(f"paper_maze: jerk = {j!r}: {{times = [clip seconds], lift = 0.03, pull = 0.08, "
                            "back = 0.25}} (with `control`)")
        jj = dict(JERK_DEFAULT)
        jj["times"] = tuple(sorted(_num(t, "jerk.times") for t in j["times"]))
        for k, lo, hi in (("lift", 0.0, 2.0), ("pull", 0.0, 2.0), ("back", 0.02, 10.0)):
            if k in j:
                jj[k] = _num(j[k], f"jerk.{k}", lo, hi)
        o["jerk"] = jj
    h = slots.get("halt", ())
    if not isinstance(h, (list, tuple)):
        raise MazeError(f"paper_maze: halt = {h!r}: [[from, to], ...] clip seconds the pawns stand still")
    o["halt"] = tuple(_window(w, "halt") for w in h)
    sh = slots.get("shadow")
    if sh is not None:
        if not isinstance(sh, dict) or not isinstance(sh.get("picture"), str) or not isinstance(sh.get("steps"),
                                                                                                (list, tuple)):
            raise MazeError(f"paper_maze: shadow = {sh!r}: {{picture, height = 1.2, steps = [[t, x, y, deg], ...], "
                            "out}}")
        ss = dict(SHADOW_DEFAULT)
        ss["picture"] = sh["picture"]
        if "height" in sh:
            ss["height"] = _num(sh["height"], "shadow.height", 0.02, 20.0)
        st = [_vec(k, "shadow.steps", 4) for k in sh["steps"]]
        if not st or any(b[0] <= a[0] for a, b in zip(st, st[1:])):
            raise MazeError(f"paper_maze: shadow.steps = {sh['steps']!r}: [[t, x, y, deg], ...], the times rising")
        ss["steps"] = tuple(st)
        if sh.get("out") is not None:
            ss["out"] = _num(sh["out"], "shadow.out")
        ss["z"] = _num(sh.get("z", SHADOW_Z), "shadow.z", 0.0, 5.0)
        o["shadow"] = ss
    if o["run"] is None and o["turn"] is not None:
        o["run"] = (o["turn"]["from"], o["turn"]["to"])
    return o


# ===================================================================================================================
# the plan
# ===================================================================================================================
def _ring(x0, y0, x1, y1):
    """The cells round a rectangle of cells, counter-clockwise from its lower left corner."""
    P = [(x, y0) for x in range(x0, x1 + 1)] + [(x1, y) for y in range(y0 + 1, y1 + 1)]
    P += [(x, y1) for x in range(x1 - 1, x0 - 1, -1)] + [(x0, y) for y in range(y1 - 1, y0, -1)]
    return P


def _bump(P, k, n, taken, nx, ny):
    """The loop P with its cells k and k + 1 (on a straight side) pushed one cell along n, or None."""
    a, b = P[k], P[(k + 1) % len(P)]
    a2, b2 = (a[0] + n[0], a[1] + n[1]), (b[0] + n[0], b[1] + n[1])
    for c in (a2, b2):
        if not (0 <= c[0] < nx and 0 <= c[1] < ny) or c in taken:
            return None
    return P[:k + 1] + [a2, b2] + P[k + 1:]


def _loops(nx, ny, rng, rects=None):
    """Two closed loops of cells, each a rectangle's ring (`rects`, or by default two round the board's middle, one
    inside the other) with a bay or two pushed out of it or into it."""
    if rects is None:
        cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
        a = max(1, min(nx, ny) // 10)
        b = max(a + 2, min(nx, ny) // 4)
        rects = [(int(math.floor(cx - a)), int(math.floor(cy - a)), int(math.ceil(cx + a)), int(math.ceil(cy + a))),
                 (int(math.floor(cx - b)), int(math.floor(cy - b)), int(math.ceil(cx + b)), int(math.ceil(cy + b)))]
    loops = [_ring(*r) for r in rects]
    for i in range(2):
        taken = set(c for L in loops for c in L)
        inner = set()
        x0, y0, x1, y1 = rects[i]
        for x in range(x0 + 1, x1):
            for y in range(y0 + 1, y1):
                inner.add((x, y))
        for _ in range(2):
            P = loops[i]
            opts = []
            for k in range(len(P)):
                a, b = P[k], P[(k + 1) % len(P)]
                before, after = P[k - 1], P[(k + 2) % len(P)]
                d = (b[0] - a[0], b[1] - a[1])
                if (a[0] - before[0], a[1] - before[1]) != d or (after[0] - b[0], after[1] - b[1]) != d:
                    continue                                  # only the middle of a straight side
                for n in ((-d[1], d[0]), (d[1], -d[0])):      # out of the ring or into it
                    Q = _bump(P, k, n, taken | (inner if n == (-d[1], d[0]) else set()), nx, ny)
                    if Q is not None:
                        opts.append(Q)
            if not opts:
                break
            loops[i] = opts[int(rng.integers(len(opts)))]
            taken = set(c for L in loops for c in L)
    return loops


def _nbrs(c, nx, ny):
    x, y = c
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        q = (x + d[0], y + d[1])
        if 0 <= q[0] < nx and 0 <= q[1] < ny:
            yield q


def _runs(segs):
    """Collinear unit segments ((line, a) per unit from a to a + 1) merged into runs {line: [(a0, a1), ...]}."""
    out = {}
    for line, a in sorted(segs):
        rs = out.setdefault(line, [])
        if rs and rs[-1][1] == a:
            rs[-1] = (rs[-1][0], a + 1)
        else:
            rs.append((a, a + 1))
    return out


def cell_xy(o, c):
    nx, ny = o["cells"]
    return np.array([(c[0] - 0.5 * (nx - 1)) * o["cell"], (c[1] - 0.5 * (ny - 1)) * o["cell"]])


def layout(o):
    """The plan: `loops` (two closed lists of cells), `links` (open passages, pairs of cells), `walls` (straight runs
    as ((x0, y0), (x1, y1)) in metres), `desks` ((cell, the way its opening faces)), `exit` (the border cell whose
    outer wall is open, and that way), `tracks` (each loop's path through its cells' middles, corners rounded, closed:
    (m, 2) metres) and their `lengths`."""
    nx, ny = o["cells"]
    rng = np.random.default_rng(o["seed"])
    loops = _loops(nx, ny, rng, o["loops"])
    links = set()
    for L in loops:
        for k in range(len(L)):
            links.add(frozenset((L[k], L[(k + 1) % len(L)])))
    on_loop = set(c for L in loops for c in L)
    seen = set(on_loop)
    rest = [(x, y) for x in range(nx) for y in range(ny) if (x, y) not in seen]
    while rest:                                     # branches grown from the loops: few openings, many dead ends
        cand = [c for c in rest if any(q in seen for q in _nbrs(c, nx, ny))]
        off = [c for c in cand if any(q in seen and q not in on_loop for q in _nbrs(c, nx, ny))]
        pool = off if off and rng.random() < 0.9 else cand
        c = pool[int(rng.integers(len(pool)))]
        vs = [q for q in _nbrs(c, nx, ny) if q in seen]
        nl = [q for q in vs if q not in on_loop]
        q = (nl or vs)[int(rng.integers(len(nl or vs)))]
        links.add(frozenset((c, q)))
        seen.add(c)
        rest.remove(c)
    deg = {}
    for ln in links:
        for c in ln:
            deg[c] = deg.get(c, 0) + 1
    ends = [c for c in sorted(deg) if c not in on_loop and deg[c] == 1]
    border = [c for c in ends if c[0] in (0, nx - 1) or c[1] in (0, ny - 1)]
    far = lambda c: min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in on_loop)          # noqa: E731
    ex = max(border, key=far) if border else None
    exit_dir = None
    if ex is not None:
        exit_dir = (-1, 0) if ex[0] == 0 else (1, 0) if ex[0] == nx - 1 else (0, -1) if ex[1] == 0 else (0, 1)
    desks = []
    for c in ends:
        if c == ex:
            continue
        (q,) = [q for q in _nbrs(c, nx, ny) if frozenset((c, q)) in links]
        desks.append((c, (q[0] - c[0], q[1] - c[1])))
    hs, vs = [], []                                  # unit wall segments: horizontal (y line, x) and vertical (x, y)
    for x in range(nx):
        for y in range(ny):
            if y + 1 < ny and frozenset(((x, y), (x, y + 1))) not in links:
                hs.append((y + 1, x))
            if x + 1 < nx and frozenset(((x, y), (x + 1, y))) not in links:
                vs.append((x + 1, y))
    for x in range(nx):
        if not (ex == (x, 0) and exit_dir == (0, -1)):
            hs.append((0, x))
        if not (ex == (x, ny - 1) and exit_dir == (0, 1)):
            hs.append((ny, x))
    for y in range(ny):
        if not (ex == (0, y) and exit_dir == (-1, 0)):
            vs.append((0, y))
        if not (ex == (nx - 1, y) and exit_dir == (1, 0)):
            vs.append((nx, y))
    c = o["cell"]
    ox, oy = -0.5 * nx * c, -0.5 * ny * c
    walls = []
    for line, rs in sorted(_runs(hs).items()):
        walls += [((ox + a * c, oy + line * c), (ox + b * c, oy + line * c)) for a, b in rs]
    for line, rs in sorted(_runs(vs).items()):
        walls += [((ox + line * c, oy + a * c), (ox + line * c, oy + b * c)) for a, b in rs]
    tracks = [_track(o, L) for L in loops]
    lengths = [float(np.linalg.norm(np.diff(np.vstack([T, T[:1]]), axis=0), axis=1).sum()) for T in tracks]
    return {"loops": loops, "links": links, "walls": walls, "desks": desks, "exit": (ex, exit_dir),
            "tracks": tracks, "lengths": lengths}


def _track(o, cells):
    """A loop's path through its cells' middles, its corners rounded to a third of a cell, densely resampled."""
    from .shell import fillet
    P = np.array([cell_xy(o, c) for c in cells])
    a, b = P - np.roll(P, 1, axis=0), np.roll(P, -1, axis=0) - P
    keep = np.flatnonzero(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-9)     # the corners only
    Q = fillet(P[keep], 0.34 * o["cell"], n=6, closed=True)
    seg = np.linalg.norm(np.diff(np.vstack([Q, Q[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    m = max(16, int(s[-1] / (0.02 * o["cell"])))
    u = np.linspace(0.0, s[-1], m, endpoint=False)
    Qc = np.vstack([Q, Q[:1]])
    return np.stack([np.interp(u, s, Qc[:, 0]), np.interp(u, s, Qc[:, 1])], 1)


def fold_strip(o, p0, p1):
    """A straight run of partition as the folded strip's middle line (m, 2): two panels a cell, folded `fold` m deep
    either way in turn, its ends on the run's ends."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    n = max(2, 2 * int(round(L / o["cell"])))
    d = (p1 - p0) / L
    side = np.array([-d[1], d[0]])
    k = np.arange(n + 1)
    off = np.where((k == 0) | (k == n), 0.0, 0.5 * o["fold"] * np.where(k % 2 == 1, 1.0, -1.0))
    return p0[None] + (k / n)[:, None] * (p1 - p0)[None] + off[:, None] * side[None]


# ===================================================================================================================
# the turn
# ===================================================================================================================
def turn_angle(o, t):
    """The board's turn (radians) at clip seconds t: 0 before `from`, `turns` x 2 pi from `to` on, slow at both ends
    and fastest in the middle (twice the mean speed), its speed easing in and out to nothing (u - sin(2 pi u) / 2 pi)."""
    T = o["turn"]
    t = np.asarray(t, float)
    if T is None:
        return np.zeros_like(t)
    u = np.clip((t - T["from"]) / (T["to"] - T["from"]), 0.0, 1.0)
    return 2.0 * math.pi * T["turns"] * (u - np.sin(2.0 * math.pi * u) / (2.0 * math.pi))


def _rodrigues(axis, a):
    k = np.asarray(axis, float)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    a = np.asarray(a, float)[..., None, None]
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def turn_matrix(o, theta):
    """(R (n, 3, 3), c (3,)) so that a board point p is at R @ (p - c) + c."""
    T = o["turn"] or TURN_DEFAULT
    return _rodrigues(T["axis"], theta), np.asarray(T["pivot"], float)


def axis_frame(o):
    """The turn's pivot frame: (XYZ euler of the rotation taking +Z to the axis, the pivot)."""
    T = o["turn"] or TURN_DEFAULT
    z = np.asarray(T["axis"], float)
    x = np.cross([0.0, 1.0, 0.0], z) if abs(z[1]) < 0.9 else np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return euler_xyz(np.stack([x, y, z], 1)), np.asarray(T["pivot"], float)


def euler_xyz(R):
    """XYZ Euler angles of rotation matrices (..., 3, 3) (R = Rz Ry Rx)."""
    R = np.asarray(R, float)
    ry = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    rx = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    rz = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([rx, ry, rz], -1)


# ===================================================================================================================
# the pawns
# ===================================================================================================================
def _poses(o, n_steps, phase):
    seq = POSES[len(o["picture"])]
    return np.array([seq[(i + phase) % len(seq)] for i in range(n_steps)], int)


def pawn_places(o, lay):
    """Each pawn's (loop, start along it in m, way round: +1 counter-clockwise, -1 clockwise): the pawns shared by
    the loops' lengths, evenly spaced, the second loop run the other way."""
    rng = np.random.default_rng(o["seed"] + 7)
    L = lay["lengths"]
    n0 = int(round(o["count"] * L[0] / (L[0] + L[1])))
    out = []
    for i, n in enumerate((n0, o["count"] - n0)):
        for j in range(n):
            s = (j + 0.25 * float(rng.uniform(-1.0, 1.0))) * L[i] / max(n, 1)
            out.append((i, s, 1.0 if i == 0 else -1.0))
    return out


def _at(track, s):
    """Point (n, 2) and unit tangent (n, 2) at arc lengths s along the closed track."""
    Q = np.vstack([track, track[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.mod(s, cum[-1])
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = (s - cum[i]) / seg[i]
    P = Q[i] + f[:, None] * (Q[i + 1] - Q[i])
    D = (Q[i + 1] - Q[i]) / seg[i][:, None]
    return P, D


def _billboard(o, P3):
    """Each card's frame (n, 3, 3), its columns the card's x (the picture's right), y (behind it), z (its up), at
    points P3 (n, 3) on the board at rest: turned and leaned back toward `face` by `lean`, or (`flat`, or no `face`)
    lying on the board face up, its up away from the face's foot (+y without a face)."""
    n = len(P3)
    Z = np.array([0.0, 0.0, 1.0])
    if o["flat"] or o["face"] is None:
        up = np.tile([0.0, 1.0, 0.0], (n, 1))
        if o["face"] is not None:
            up = P3 - np.asarray(o["face"], float)[None]
            up[:, 2] = 0.0
            up /= np.maximum(np.linalg.norm(up, axis=1), 1e-9)[:, None]
        y = np.tile(-Z, (n, 1))
        x = np.cross(y, up)
        return np.stack([x, y, up], 2)
    f = np.asarray(o["face"], float)[None] - P3
    f /= np.linalg.norm(f, axis=1)[:, None]
    h = f.copy()
    h[:, 2] = 0.0
    h /= np.maximum(np.linalg.norm(h, axis=1), 1e-9)[:, None]
    nrm = (1.0 - o["lean"]) * h + o["lean"] * f
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    up = Z[None] - (nrm @ Z)[:, None] * nrm
    up /= np.linalg.norm(up, axis=1)[:, None]
    y = -nrm
    x = np.cross(y, up)
    return np.stack([x, y, up], 2)


def pawn_motion(o, lay, grid, head):
    """Per pawn on the grid's steps (in the board's frame, at rest): `loc` (n, 3) (the card's foot), `euler` (n, 3),
    `pose` (n,) the picture shown, `mirror` (n,) whether it is shown mirrored (so the figure runs the way it goes as
    the face sees it), `head` (n, 3) where its thread is tied (`head` = (x, z) on the card). Still outside `run`."""
    t = grid.times
    run = o["run"]
    tt = run_clock(o, grid, t)
    out = []
    for k, (i, s0, way) in enumerate(pawn_places(o, lay)):
        v = o["speed"] if o["laps"] is None else o["laps"] * lay["lengths"][i]
        s = s0 + way * v * tt
        P, D = _at(lay["tracks"][i], s)
        D = D * way
        P3 = np.concatenate([P, np.zeros((len(P), 1))], 1)
        R = _billboard(o, P3)
        across = np.einsum("ni,ni->n", np.concatenate([D, np.zeros((len(D), 1))], 1), R[:, :, 0])
        heads_right = o["heads"] == "right"
        mirror = np.zeros(len(t), bool)
        cur = bool(across[0] < 0.0) if heads_right else bool(across[0] > 0.0)
        for j, a in enumerate(across):
            if abs(a) > 0.2:
                cur = (a < 0.0) if heads_right else (a > 0.0)
            mirror[j] = cur
        pose = _poses(o, len(t), k)
        moving = np.ones(len(t), bool) if run is None else (t >= run[0]) & (t < run[1])
        for a, b in o["halt"]:
            moving &= ~((t >= grid.arrive(a)) & (t < grid.arrive(b)))
        pose = np.where(moving, pose, 0)
        held = np.maximum.accumulate(np.where(moving, np.arange(len(t)), 0))
        pose = np.where(moving, pose, pose[held])
        lift = np.zeros((len(t), 3))
        if o["flat"] or o["face"] is None:
            lift[:, 2] = 0.003
        hx, hz = head
        hd = np.where(mirror, -hx, hx)
        H = P3 + lift + R[:, :, 0] * hd[:, None] + R[:, :, 2] * hz
        out.append({"loc": P3 + lift, "euler": euler_xyz(R), "pose": pose, "mirror": mirror, "head": H,
                    "loop": i, "way": way})
    return out


def thread_keys(o, grid, frames, frame0, fps, pawns):
    """Each pawn's thread on `frames` (Blender frames, every frame while the board turns): (euler (n, 3), length (n,),
    shown (n,), knot (n, 3)): from the control (its knot, lifted by the jerks) down to where it is tied on the pawn,
    carried by the turn, hidden while it would cross the `clear` ball."""
    if o["control"] is None:
        return []
    t = (np.asarray(frames, float) - frame0) / fps
    R, piv = turn_matrix(o, turn_angle(o, t))
    held = np.searchsorted(grid.frames, frames, side="right") - 1
    held = np.clip(held, 0, len(grid.frames) - 1)
    c = control_at(o, grid)[held]
    out = []
    for p in pawns:
        H = p["head"][held]
        W = np.einsum("nij,nj->ni", R, H - piv) + piv
        e, n = aim(c, W)
        out.append((e, n, thread_shown(o, frames, frame0, fps, W, c), c))
    return out


def run_clock(o, grid, t):
    """The pawns' own clock at clip seconds t (on the grid's steps): seconds run since `run` began (or `step_from`),
    standing still outside `run` and through each `halt` window."""
    run = o["run"]
    t0 = o["step_from"] if run is None else run[0]
    t = np.asarray(t, float)
    tt = t if run is None else np.clip(t, run[0], run[1])
    clock = tt - t0
    for a, b in o["halt"]:
        a, b = grid.arrive(a), grid.arrive(b)
        clock = clock - np.clip(tt - a, 0.0, b - a)
    return clock


def jerk_amount(o, grid, t):
    """How far up (0 .. 1 of the jerk) the control is at clip seconds t: all the way ON each of `jerk.times` (on the
    step held then), sinking back eased over `back` s."""
    j = o["jerk"]
    t = np.asarray(t, float)
    a = np.zeros_like(t)
    if j is None:
        return a
    for tj in j["times"]:
        x = (t - grid.arrive(tj)) / j["back"]
        u = np.clip(x, 0.0, 1.0)
        a = np.maximum(a, np.where(x >= 0.0, 1.0 - u * u * (3.0 - 2.0 * u), 0.0))
    return a


def control_at(o, grid):
    """The control point on each of the grid's steps (n, 3): `control`, lifted `jerk.lift` m by each jerk."""
    c = np.tile(np.asarray(o["control"], float), (len(grid.times), 1))
    if o["jerk"] is not None:
        c[:, 2] += o["jerk"]["lift"] * jerk_amount(o, grid, grid.times)
    return c


def thread_shown(o, frames, frame0, fps, ends, knots=None):
    """Is a thread seen on each of `frames`: not while, from the `face` (the lens), it passes in front of the `clear`
    ball (a face), sampled along its length; `ends` (n, 3) its end on each frame, `knots` (n, 3) its knot (default
    the control)."""
    n = len(frames)
    if o["clear"] is None:
        return np.ones(n, bool)
    L = np.asarray(o["face"], float)
    c = np.asarray(o["clear"]["at"], float) - L
    dist = float(np.linalg.norm(c))
    a = c / dist
    r = o["clear"]["radius"]
    u = np.linspace(0.0, 1.0, 48)[None, :, None]
    k = (np.asarray(o["control"], float)[None] if knots is None else np.asarray(knots, float))[:, None]
    X = k + u * (np.asarray(ends, float)[:, None] - k) - L                       # (n, 48, 3) from the lens
    s = X @ a
    perp = np.linalg.norm(X - s[..., None] * a, axis=-1)
    hit = (s > 0.0) & (s < dist) & (perp < r * s / dist)
    return ~hit.any(1)


def bait_motion(o, grid):
    """The bait on the grid's steps: (its hang point's offset from rest (n, 3), its card's euler (n, 3)); it swings
    `swing` degrees either way about the control, a period of `period` s, its card turned to `face`."""
    b = o["bait"]
    c0 = np.asarray(o["control"], float)
    at = np.asarray(b["at"], float)
    t = grid.times
    ang = math.radians(b["swing"]) * np.sin(2.0 * math.pi * (t - o["step_from"]) / b["period"])
    d = at - c0
    side = np.cross(d, [0.0, 0.0, 1.0]) if o["face"] is None else np.cross(d, np.asarray(o["face"], float) - at)
    nside = np.linalg.norm(side)
    side = side / nside if nside > 1e-9 else np.array([1.0, 0.0, 0.0])
    R = _rodrigues(side, ang)
    c = control_at(o, grid)
    P = np.einsum("nij,j->ni", R, d) + c
    if o["jerk"] is not None:                       # its thread pulled up through the control's eye
        P[:, 2] += o["jerk"]["pull"] * jerk_amount(o, grid, t)
    Rb = _billboard(dict(o, lean=1.0, flat=False), P[:1])[0]
    return P, np.tile(euler_xyz(Rb), (len(t), 1)), c


def shadow_motion(o, grid):
    """The shadow on the grid's steps, in the board's frame: (its middle (n, 3), its euler (n, 3), shown (n,)). Each
    of `steps` [t, x, y, deg] puts it ON t where it lies on the board at rest at (x, y), its head toward `deg` (from +y,
    counter-clockwise), held to the next; hidden before the first and from `out`. With `face` and `turn` it is laid
    where the face sees that place on the turned board (on the ray from the face), its heading turned back with it."""
    sh = o["shadow"]
    t = grid.times
    st = np.asarray(sh["steps"], float)
    on = np.array([grid.arrive(k) for k in st[:, 0]])
    idx = np.searchsorted(on, t, side="right") - 1
    end = math.inf if sh["out"] is None else grid.until(sh["out"])
    shown = (idx >= 0) & (t < end)
    i = np.clip(idx, 0, len(st) - 1)
    z0 = sh.get("z", SHADOW_Z)
    p = np.stack([st[i, 1], st[i, 2], np.full(len(t), z0)], 1)
    yaw = np.radians(st[i, 3])
    if o["face"] is not None and o["turn"] is not None:
        theta = turn_angle(o, t)
        L = np.asarray(o["face"], float)
        R, _piv = turn_matrix(o, -theta)
        d = np.einsum("nij,nj->ni", R, p - L)
        p = L[None] + ((z0 - L[2]) / d[:, 2])[:, None] * d
        yaw = yaw - theta
    z = np.zeros(len(t))
    return p, np.stack([z, z, yaw], 1), shown


# ===================================================================================================================
# the card
# ===================================================================================================================
def card(name, o, roles, lay, objects):
    """The maze's card: its size, use.look `board` (its middle), `bait` (the bait's rest), `control`, and `maze` (the
    plan's numbers, the objects)."""
    nx, ny = o["cells"]
    c = o["cell"]
    r4 = lambda v: [round(float(x), 4) for x in v]                                    # noqa: E731
    look = [{"name": "board", "point": [0.0, 0.0, 0.0]}]
    if o["bait"] is not None:
        look.append({"name": "bait", "point": r4(o["bait"]["at"]), "object": objects.get("bait")})
    if o["control"] is not None:
        look.append({"name": "control", "point": r4(o["control"])})
    ex, way = lay["exit"]
    return {"size": [round(nx * c + 0.2 * c, 4), round(ny * c + 0.2 * c, 4), round(o["wall"], 4)],
            "origin": "floor_center", "front": "-Y", "blocks": False, "colliders": [], "slots": dict(roles),
            "use": {"look": look},
            "maze": {"cells": list(o["cells"]), "cell": c, "seed": o["seed"], "loops": [len(L) for L in lay["loops"]],
                     "lengths": [round(v, 3) for v in lay["lengths"]], "desks": len(lay["desks"]),
                     "exit": None if ex is None else [list(ex), list(way)], "pawns": o["count"],
                     "speed": o["speed"], "turn": o["turn"], "objects": objects}}
