"""A cut-paper speech balloon hung on a thread (`card = "library:paper_speech_balloon"`; docs/design.md: Props), numpy
only: the options, the motion and the card. The meshes are mkmmd/blender/library/props/paper_toy_parts.py, the
Blender side paper_toy.py there; the step grid is mkmmd.core.paper_toy.Grid.

A blank balloon of pale paper on a card cut a little wider behind it (its outline), a tail toward whoever speaks, and in
its middle a scribble of ink that is drawn again `scribble` times a second (never twice the same in a row, never a
letter: a tangle of loops). It hangs from its top on a thread `high` m long, the thread's top fixed over it. Its frame:
the origin at its middle where it rests, its face toward -Y, +Z up.

Its moves, each with a clip second it lands ON (on the step held on that moment's frame), set off early so as to be
there then:
  * `swing` {on, side = -1, reach = 0.6, dur = 0.42, out, out_dur = 0.45}: swung in on its thread from the side `side`
    (-1 the frame's left) where it hung `reach` m off its place, at rest ON `on` (it arrives still moving, runs a
    little past and settles back), and with `out` drawn back out the same way, gone ON `out`;
  * `hoist` {on, depth = 0.35, dur = 0.35}: hoisted from `depth` m below, there ON `on` (a little bob past it);
  * `sag` [[t, value], ...]: values 0..1 it has sagged to ON each t (a notch: it drops, rolls toward its tail's side and
    tips forward, with a small bounce);
  * `drop` {at, land = [dx, dy, dz], fall = 0.45}: ON `at` the thread lets go (it whips up out of the picture) and the
    balloon falls, fluttering, to lie flat, face up, `land` from its place (the table's top under it), ON `at + fall`;
    the scribble stops there;
  * `gone`: a clip second from which it is not there.
Before its first move it is not there (`swing`, `hoist`), or there all along."""
import math

import numpy as np

from . import paper_theatre as PT
from . import paper_toy as PY
from .stepped import steps

SIZE = (0.12, 0.68)            # width, height / width
TAIL = (0.45, -1.0)            # the tail's direction from the middle (x right, z up as the lens sees it)
HIGH = 1.2                     # m of thread from its top to where the thread hangs from
CARD = 0.0011                  # the card behind (its outline)
PAPER = 0.0006                 # the face paper
RIM = 0.0028                   # the card shows this far round the face
SAG = (0.05, 16.0, 9.0)        # at sag 1: m lower, degrees rolled toward the tail's side, degrees tipped forward
ARRIVE = (0.35, 2.2, 7.5)      # share of its mean speed it still has ON arrival; its settle's Hz; how fast it dies (/s)
NOTCH = (0.25, 3.0, 9.0)       # a sag notch's bounce: share past, Hz, decay
WHIP = 0.2                     # s the let-go thread takes to whip up out of the picture
SCRIBBLE = (8.0, 6)            # redraws a second, drawings it has
ROLES = {"face": "surface", "card": "text", "ink": "text", "thread": "text"}
MATS = tuple(ROLES)

BALLOON = {"size": SIZE[0], "aspect": SIZE[1], "tail": TAIL, "high": HIGH, "thread_r": PY.THREAD_R, "swing": None,
           "hoist": None, "sag": (), "drop": None, "gone": None, "scribble": SCRIBBLE[0], "variants": SCRIBBLE[1],
           "step": 0.0, "step_from": 0.0, "on": (), "seed": 1}
SWING = {"on": None, "side": -1.0, "reach": 0.6, "dur": 0.42, "out": None, "out_dur": 0.45}
HOIST = {"on": None, "depth": 0.35, "dur": 0.35}
DROP = {"at": None, "land": None, "fall": 0.45}


def _table(v, defaults, what, need):
    if not isinstance(v, dict):
        raise PY.ToyError(f"paper_speech_balloon: {what} = {v!r}: a table {{{', '.join(defaults)}}}")
    bad = [k for k in v if k not in defaults]
    if bad:
        raise PY.ToyError(f"paper_speech_balloon: {what}: unknown {bad} (known: {list(defaults)})")
    o = dict(defaults)
    for k, x in v.items():
        if k == "land":
            if not isinstance(x, (list, tuple)) or len(x) != 3:
                raise PY.ToyError(f"paper_speech_balloon: {what}.land = {x!r}: [dx, dy, dz] from its place")
            o[k] = tuple(PY.number(c, f"paper_speech_balloon: {what}.land") for c in x)
        else:
            o[k] = PY.number(x, f"paper_speech_balloon: {what}.{k}")
    for k in need:
        if o[k] is None:
            raise PY.ToyError(f"paper_speech_balloon: {what} needs `{k}`")
    return o


def options(slots):
    """The balloon's own slots (BALLOON) checked and filled; colour slots are left to the builder."""
    o = dict(BALLOON)
    w = "paper_speech_balloon"
    if "size" in slots:
        o["size"] = PY.number(slots["size"], f"{w}: size", 0.02, 1.0)
    if "aspect" in slots:
        o["aspect"] = PY.number(slots["aspect"], f"{w}: aspect", 0.3, 1.5)
    if "tail" in slots:
        t = slots["tail"]
        if not isinstance(t, (list, tuple)) or len(t) != 2 or math.hypot(*[PY.number(c, f"{w}: tail") for c in t]) == 0:
            raise PY.ToyError(f"{w}: tail = {t!r}: [x, z], the way the tail points (x right, z up)")
        o["tail"] = (float(t[0]), float(t[1]))
    if "high" in slots:
        o["high"] = PY.number(slots["high"], f"{w}: high", 0.1, 10.0)
    if "thread_r" in slots:
        o["thread_r"] = PY.number(slots["thread_r"], f"{w}: thread_r", 0.0002, 0.005)
    if "swing" in slots:
        o["swing"] = _table(slots["swing"], SWING, "swing", ("on",))
        if o["swing"]["side"] not in (-1.0, 1.0):
            raise PY.ToyError(f"{w}: swing.side = {o['swing']['side']!r}: -1 (from the frame's left) or 1")
        if o["swing"]["out"] is not None and o["swing"]["out"] - o["swing"]["out_dur"] <= o["swing"]["on"]:
            raise PY.ToyError(f"{w}: swing.out: drawn out after it came in (out - out_dur after on)")
    if "hoist" in slots:
        o["hoist"] = _table(slots["hoist"], HOIST, "hoist", ("on",))
    if o["swing"] is not None and o["hoist"] is not None:
        raise PY.ToyError(f"{w}: swing or hoist, not both")
    if "sag" in slots:
        o["sag"] = PY.keys(slots["sag"], f"{w}: sag", 0.0, 1.0)
    if "drop" in slots:
        o["drop"] = _table(slots["drop"], DROP, "drop", ("at", "land"))
    if slots.get("gone") is not None:
        o["gone"] = PY.number(slots["gone"], f"{w}: gone")
    if "scribble" in slots:
        o["scribble"] = PY.number(slots["scribble"], f"{w}: scribble", 0.0, 60.0)
    if "variants" in slots:
        o["variants"] = int(PY.number(slots["variants"], f"{w}: variants", 2, 24))
    return PY.grid_options(o, slots, w)


def height(o):
    return o["size"] * o["aspect"]


def arrival(t, a0, a1, x0, share=ARRIVE[0], hz=ARRIVE[1], decay=ARRIVE[2]):
    """An offset that waits at x0, comes in from a0 and is 0 ON a1 still moving (`share` of its mean speed), runs past
    and settles: 0 at a1 exactly."""
    t = np.asarray(t, float)
    dur = max(a1 - a0, 1e-6)
    v1 = -x0 / dur * share
    u = np.clip((t - a0) / dur, 0.0, 1.0)
    h00, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - u ** 2
    before = h00 * x0 + h11 * dur * v1
    w = 2.0 * math.pi * hz
    s = np.maximum(t - a1, 0.0)
    after = v1 / w * np.exp(-decay * s) * np.sin(w * s)
    return np.where(t < a1, before, after)


def shown(o, grid, t):
    """Is it there at the clip seconds t."""
    t = np.asarray(t, float)
    on = np.ones(t.shape, bool)
    move = o["swing"] or o["hoist"]
    if move is not None:
        on &= t >= grid.arrive(move["on"]) - move["dur"]
    if o["swing"] is not None and o["swing"]["out"] is not None:
        on &= t < grid.until(o["swing"]["out"])
    if o["gone"] is not None:
        on &= t < grid.until(o["gone"])
    return on


def sag(o, grid, t):
    """The sag 0..1 (a little past it in each notch's bounce) at the clip seconds t."""
    t = np.asarray(t, float)
    out, prev = np.zeros(t.shape), 0.0
    past, hz, decay = NOTCH
    for tk, v in o["sag"]:
        a = grid.arrive(tk)
        s = t - a
        bump = 1.0 + past * np.exp(-decay * np.maximum(s, 0.0)) * np.sin(2.0 * math.pi * hz * np.maximum(s, 0.0))
        out += np.where(s >= 0.0, (v - prev) * bump, 0.0)
        prev = v
    return out


def _hang(o, grid, t):
    """(middle (n, 3), euler (n, 3)) hanging on the thread: swung or hoisted in, sagged."""
    t = np.asarray(t, float)
    h = height(o)
    L = o["high"] + 0.5 * h                       # from where the thread hangs to its middle
    n = len(t)
    theta, dz = np.zeros(n), np.zeros(n)
    sw, ho = o["swing"], o["hoist"]
    if sw is not None:
        th0 = sw["side"] * math.asin(min(sw["reach"] / L, 0.95))
        a1 = grid.arrive(sw["on"])
        theta = arrival(t, a1 - sw["dur"], a1, th0)
        if sw["out"] is not None:
            b1 = grid.arrive(sw["out"])
            theta = np.where(t >= b1 - sw["out_dur"], th0 * PY.smooth((t - b1 + sw["out_dur"]) / sw["out_dur"]), theta)
    if ho is not None:
        a1 = grid.arrive(ho["on"])
        dz = arrival(t, a1 - ho["dur"], a1, -ho["depth"])
    S = sag(o, grid, t)
    tail = 1.0 if o["tail"][0] >= 0.0 else -1.0
    mid = np.stack([L * np.sin(theta), np.zeros(n), L - L * np.cos(theta) + dz - SAG[0] * S], 1)
    eul = np.stack([np.radians(SAG[2]) * S, -theta + tail * np.radians(SAG[1]) * S, np.zeros(n)], 1)
    return mid, eul


def motion(o, grid, t):
    """(middle (n, 3), euler (n, 3), the thread's lower end (n, 3), thread shown (n,)) at the clip seconds t, in the
    balloon's frame: hanging, or after `drop` falling and lying flat."""
    t = np.asarray(t, float)
    h = height(o)
    mid, eul = _hang(o, grid, t)
    top = np.array([0.0, 0.0, 0.5 * h + o["high"]])
    end = mid + _turn(eul, np.array([0.0, 0.0, 0.5 * h]))
    thread_on = shown(o, grid, t)
    dr = o["drop"]
    if dr is not None:
        a = grid.arrive(dr["at"])
        m0, e0 = _hang(o, grid, np.array([a]))
        land = np.array(dr["land"]) + (0.0, 0.0, CARD + 0.0005)
        s = t - a
        u = np.clip(s / dr["fall"], 0.0, 1.0)
        out = -1.0 if o["tail"][0] >= 0.0 else 1.0    # it flutters out away from whoever it is for (its tail's side)
        p = m0 + (land - m0) * np.stack([u * (2 - u), u * (2 - u), u ** 1.7], 1)
        p[:, 0] += out * 0.05 * np.sin(math.pi * u)
        k = PY.smooth(u)
        flutter = (1.0 - u)
        rx = e0[0, 0] + (-0.5 * math.pi - e0[0, 0]) * k + 0.45 * np.sin(3.0 * math.pi * u) * flutter
        ry = e0[0, 1] * (1.0 - k) + 0.3 * np.sin(2.0 * math.pi * u) * flutter
        rz = out * 0.35 * k
        settle = np.where(s > dr["fall"], 0.12 * np.exp(-14.0 * (s - dr["fall"])) *
                          np.sin(2.0 * math.pi * 4.0 * (s - dr["fall"])), 0.0)
        fell = np.stack([rx + settle, ry, rz], 1)
        d = s >= 0.0
        mid = np.where(d[:, None], p, mid)
        eul = np.where(d[:, None], fell, eul)
        let = PY.smooth(s / WHIP)
        loose = m0[0] + _turn(e0, np.array([0.0, 0.0, 0.5 * h]))[0]
        end = np.where(d[:, None], loose + (top - loose) * let[:, None], end)
        thread_on &= ~(s >= WHIP)
    return mid, eul, end, thread_on


def _turn(eul, v):
    """v (3,) turned by the XYZ Euler angles (n, 3): (n, 3)."""
    x, y, z = eul[:, 0], eul[:, 1], eul[:, 2]
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    a = np.stack([v[0] * np.ones_like(x), v[1] * cx - v[2] * sx, v[1] * sx + v[2] * cx], 1)
    b = np.stack([a[:, 0] * cy + a[:, 2] * sy, a[:, 1], -a[:, 0] * sy + a[:, 2] * cy], 1)
    return np.stack([b[:, 0] * cz - b[:, 1] * sz, b[:, 0] * sz + b[:, 1] * cz, b[:, 2]], 1)


def scribble_order(o, n_draws):
    """The drawing shown at each redraw: never the same twice in a row."""
    rng = PT._rng(o["seed"], "scribble order")
    out = [int(rng.integers(o["variants"]))]
    for _ in range(n_draws - 1):
        k = int(rng.integers(o["variants"] - 1))
        out.append(k if k < out[-1] else k + 1)
    return out


def scribble_frames(o, grid, frame_start, frame_end):
    """(Blender frames, the drawing shown from each): redrawn `scribble` times a second from its first frame (or the
    scene's), held from the drop's landing on."""
    f0, fps = grid.frame0, grid.fps
    move = o["swing"] or o["hoist"]
    first = frame_start if move is None else max(frame_start, f0 + (grid.arrive(move["on"]) - move["dur"]) * fps)
    first = int(math.floor(first))
    stop = frame_end
    if o["drop"] is not None:
        stop = min(frame_end, grid.frame_of(o["drop"]["at"] + o["drop"]["fall"]))
    if o["scribble"] <= 0.0:
        frames = [first]
    else:
        frames = steps(first, int(stop) + 1, fps, o["scribble"])
    return np.array(frames, float), scribble_order(o, len(frames))


def card(name, o, roles, objects):
    """The balloon's card: use.anchor `top` (where the thread is tied, riding `<name>_balloon`) and `face` (its middle,
    riding it), use.look `face`."""
    h = height(o)
    obj = objects["balloon"]
    use = {"anchor": [{"name": "top", "point": [0.0, 0.0, round(0.5 * h, 4)], "object": objects["top"],
                       "dir": [0.0, 0.0, 1.0],
                       "normal": [0.0, -1.0, 0.0]},
                      {"name": "face", "point": [0.0, -CARD, 0.0], "object": obj, "dir": [0.0, 0.0, 1.0],
                       "normal": [0.0, -1.0, 0.0]}],
           "look": [{"name": "face", "point": [0.0, 0.0, 0.0], "object": obj}]}
    return {"size": [round(o["size"], 4), round(CARD + PAPER, 4), round(h, 4)], "origin": "keep", "front": "-Y",
            "blocks": False, "colliders": [], "slots": dict(roles), "use": use,
            "balloon": {k: o[k] for k in ("swing", "hoist", "drop", "gone")} | {"sag": [list(k) for k in o["sag"]],
                                                                               "objects": objects}}
