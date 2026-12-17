"""Keys pressed by a hand's fingers (docs/design.md: Hands, `presses`): a typist's or a player's fingertips going down on
the keys they rest on and back up, each ON the step that holds its moment, so a picture drawn a few times a second still
shows every press. bpy-free and numpy-free: the pose stage keys the fingers from `finger_keys`, the tests read it alone.

`presses = {down = [[finger, t, until], ...], depth = 0.008, deg, steps = {fps = 12, from = 0.0}}` on a hand table:
`finger` one of mkmmd.core.bonemap.FINGERS, `t` and `until` clip seconds (the finger goes down at `t` and comes back up at
`until`); `depth` metres a pressed fingertip goes toward the palm's side, straight (neither toward the wrist nor away:
`press_curls` solves the knuckle's and the middle joint's turns for it from the finger's own lengths, the last joint
following the middle one by COUPLE); `deg` instead gives the extra curl of the three joints outright ([a, b, c] for
every finger, or {finger: [a, b, c]}); the thumb, whose bend does not go toward the palm's side, takes DEG_THUMB unless
`deg` names it; `steps` the grid the presses land on (the `[[stepped]]` window's)."""

import math

from . import bonemap
from . import fingers as FG

KEYS = ("down", "depth", "deg", "steps")
STEP_KEYS = ("fps", "from")
DEG_THUMB = (8.0, 12.0, 10.0)
DEPTH = 0.008                 # metres: a key's travel and the hover above it
COUPLE = 0.67                 # the last joint bends this share of the middle one's change (the tendons couple them)
LENGTHS = {f: (0.045, 0.026, 0.022) for f in bonemap.FINGERS}    # a finger's three bones when the hand gives none
FPS = 12.0
EPS = 1e-6


class PressError(ValueError):
    """A `presses` table the build cannot use: an unknown key or finger, a release before its press, a bad grid."""


def _triple(v, where):
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(isinstance(x, (int, float)) for x in v):
        raise PressError(f"{where}: expected [a, b, c] degrees")
    return tuple(float(x) for x in v)


def normalize(spec, where="presses"):
    """{"down": [(finger, t, until)] sorted by t, "deg": {finger: (a, b, c)}, "fps", "from"} of a `presses` table."""
    if not isinstance(spec, dict):
        raise PressError(f"{where}: expected a table {{down, deg, steps}}")
    bad = sorted(set(spec) - set(KEYS))
    if bad:
        raise PressError(f"{where}: unknown key {bad[0]!r} (known: {', '.join(KEYS)})")
    deg = {"thumb": DEG_THUMB}
    d = spec.get("deg")
    if isinstance(d, dict):
        for f, v in d.items():
            if f not in bonemap.FINGERS:
                raise PressError(f"{where}.deg: unknown finger {f!r} (known: {', '.join(bonemap.FINGERS)})")
            deg[f] = _triple(v, f"{where}.deg.{f}")
    elif d is not None:
        deg = {f: _triple(d, f"{where}.deg") for f in bonemap.FINGERS}
    depth = spec.get("depth", DEPTH)
    if not isinstance(depth, (int, float)) or not 0 < depth < 0.05:
        raise PressError(f"{where}.depth: metres, above 0 and under 0.05")
    st = spec.get("steps") or {}
    if not isinstance(st, dict) or set(st) - set(STEP_KEYS):
        raise PressError(f"{where}.steps: expected {{fps, from}}")
    fps, t0 = float(st.get("fps", FPS)), float(st.get("from", 0.0))
    if fps <= 0:
        raise PressError(f"{where}.steps.fps: must be above 0")
    down = []
    for i, e in enumerate(spec.get("down") or []):
        if not isinstance(e, (list, tuple)) or len(e) != 3:
            raise PressError(f"{where}.down[{i}]: expected [finger, t, until]")
        f, a, b = e
        if f not in bonemap.FINGERS:
            raise PressError(f"{where}.down[{i}]: unknown finger {f!r} (known: {', '.join(bonemap.FINGERS)})")
        if not float(b) > float(a):
            raise PressError(f"{where}.down[{i}]: the release ({float(b):g}) must come after the press ({float(a):g})")
        down.append((f, float(a), float(b)))
    down.sort(key=lambda e: (e[1], e[0]))
    return {"down": down, "deg": deg, "depth": float(depth), "fps": fps, "from": t0}


def _tip(lengths, a, b, c):
    """The fingertip in the finger's own plane from its knuckle: x along the straight finger, y toward the palm's side."""
    x = y = th = 0.0
    for L, d in zip(lengths, (a, b, c)):
        th += math.radians(d)
        x += L * math.cos(th)
        y += L * math.sin(th)
    return x, y


def press_curls(curls, lengths, depth=DEPTH):
    """(da, db, dc) degrees: the turns of a finger's three joints, from its curls (a, b, c), that bring its tip `depth`
    metres toward the palm's side and no nearer the wrist or further: the knuckle and the middle joint solved (Newton
    steps of at most 5 degrees on the two-by-two Jacobian), the last joint following the middle one by COUPLE. A finger
    nearly straight cannot keep its reach exactly (its middle joint runs out of bend to give back): it gets as near as
    its joints allow, a little short and a millimetre back."""
    a0, b0, c0 = (float(v) for v in curls)
    x0, y0 = _tip(lengths, a0, b0, c0)
    goal = (x0, y0 + depth)
    da = db = 0.0
    for _ in range(60):
        x, y = _tip(lengths, a0 + da, b0 + db, c0 + COUPLE * db)
        rx, ry = goal[0] - x, goal[1] - y
        if rx * rx + ry * ry < 1e-14:
            break
        h = 0.01
        xa, ya = _tip(lengths, a0 + da + h, b0 + db, c0 + COUPLE * db)
        xb, yb = _tip(lengths, a0 + da, b0 + db + h, c0 + COUPLE * (db + h))
        j = ((xa - x) / h, (ya - y) / h), ((xb - x) / h, (yb - y) / h)       # columns: d tip / d a, d tip / d b
        lam = 1e-9
        m11 = j[0][0] ** 2 + j[0][1] ** 2 + lam
        m22 = j[1][0] ** 2 + j[1][1] ** 2 + lam
        m12 = j[0][0] * j[1][0] + j[0][1] * j[1][1]
        g1 = j[0][0] * rx + j[0][1] * ry
        g2 = j[1][0] * rx + j[1][1] * ry
        det = m11 * m22 - m12 * m12
        sa, sb = (m22 * g1 - m12 * g2) / det, (m11 * g2 - m12 * g1) / det
        f = min(1.0, 5.0 / max(abs(sa), abs(sb), 1e-12))     # at most 5 degrees a step: the near-straight finger
        da += f * sa
        db += f * sb
    return da, db, COUPLE * db


def step_of(t, fps, t0):
    """The index of the step that holds clip second `t` on the grid of `fps` steps a second from `t0`."""
    return int(math.floor((t - t0) * fps + EPS))


def spans(n):
    """{finger: [(k0, k1)]}: the steps each finger is down, from k0 (the step holding the press) up to k1 (the step
    holding the release, where it is up again). A press shorter than a step is held one step. A finger released and
    pressed again on the same step (or pressed again before its release) lifts for the one step before the next press;
    with no step between the two presses to lift in, it stays down through both. `n` is a `normalize`d table."""
    out = {}
    for f, a, b in n["down"]:
        k0 = step_of(a, n["fps"], n["from"])
        k1 = max(step_of(b, n["fps"], n["from"]), k0 + 1)
        cur = out.setdefault(f, [])
        if cur and k0 <= cur[-1][1]:
            p0, p1 = cur[-1]
            if k0 - 1 > p0:
                cur[-1] = (p0, k0 - 1)
            else:
                cur[-1] = (p0, max(p1, k1))
                continue
        cur.append((k0, k1))
    return out


def finger_keys(base, spec, where="presses", lengths=None):
    """[(t, fingers table)] in time order: the hand's shape `base` (a preset or a table, mkmmd.core.fingers.curls) with
    the fingers down on each step curled `deg` further, keyed ON the step each change lands on and, so that whatever
    eases between keys cannot start early, the shape before the change again on the step before it. `lengths`
    {finger: (three bone lengths)} is the hand's own (default LENGTHS). Raises PressError for a base whose thumb is
    solved per hand (`thumb_mode`): a pressed thumb needs its curls."""
    n = normalize(spec, where)
    try:
        if FG.thumb_mode(base) is not None:
            raise PressError(f"{where}: the hand's fingers solve the thumb ({FG.thumb_mode(base)!r}): give it curls")
        curls = FG.curls(base)
    except ValueError as e:
        raise PressError(f"{where}: fingers: {e}") from None
    spread = float(base.get("spread", 0.0)) if isinstance(base, dict) else 0.0
    sp = spans(n)
    lengths = lengths or {}
    turn = {f: n["deg"].get(f) or press_curls(curls[f], lengths.get(f, LENGTHS[f]), n["depth"]) for f in sp}
    marks = sorted({k for s in sp.values() for span in s for k in span})

    def shape(k):
        down = {f for f, s in sp.items() if any(k0 <= k < k1 for k0, k1 in s)}
        out = {f: [c + (turn[f][i] if f in down else 0.0) for i, c in enumerate(curls[f])] for f in bonemap.FINGERS}
        out["spread"] = spread
        return out

    keys = {}
    for k in marks:
        keys[k] = shape(k)
        if k - 1 not in keys and k - 1 not in marks:
            keys[k - 1] = shape(k - 1)
    return [(n["from"] + k / n["fps"], keys[k]) for k in sorted(keys)]


def check_keys(base, spec, keys, where="presses"):
    """Raise PressError for a `presses` table the build cannot use, or for a key of the hand's `keys` that changes its
    fingers between the first and the last of the presses' keys (from the step before the first press to the last
    release): the presses curl the hand's own `fingers`, so a hand changes its shape (a pinch, a fist) only before
    or after them."""
    fk = finger_keys(base, spec, where)
    if not fk:
        return
    a, b = fk[0][0], fk[-1][0]
    for k in keys:
        if k.get("fingers") and a - EPS <= float(k["t"]) <= b + EPS:
            raise PressError(f"{where}: a key at {float(k['t']):g} s changes the fingers between the presses' first and "
                             f"last keys ({a:g} to {b:g} s): give the hand's shape before or after them")
