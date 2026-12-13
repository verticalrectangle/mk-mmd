"""Yarn, bpy-free (docs/design.md: Yarn): a thread of yarn between two figures, tied in a bow at one end (its tie) and
wound on a ball at the other, which a figure holds. mkmmd/blender/build/yarn.py builds its objects and keys them.

The thread runs from the tie (`from`: a target, a bone's point or a prop's use point) to where it leaves the ball's side.
It hangs in a parabola under gravity as deep as the `sag` keys say (metres at its middle, eased keys), or straight while
it is taut: ON each `taut` time it snaps straight, twangs (a whip across it in the plane it sagged in, the other way on
each pose, dying away) and jerks the ball toward the tie (a spring back, a little past), and it stays straight until
`until`, where the keyed sag eases back in. The ball pays out what the thread needs as the ends part and takes it back
as they close: it turns by the length paid out over its radius (its surface going off with the thread) and loses the
volume of the yarn it gave (`holds` metres on a full ball). Everything is worked out at the times of the poses the
stage keys (the set's `step` grid, or every frame), so it holds on twos with the set and the cast; a moment lands on
the pose held on its frame.

The ball is a sphere of yarn of unit radius with strands wound round it (a second material), the bow two loops, two
tails and a knot of yarn about a ring tied round what it is tied to, all made here as meshes (`ball_mesh`,
`bow_mesh`)."""
import math

import numpy as np

from . import marionette as MR
from . import perform as PF
from . import shell as S

KEYS = ("name", "from", "ball", "bow", "color", "wind", "radius", "width", "sag", "taut", "step", "step_from", "shows",
        "seed", "beads", "bud", "via")
VIA_KEYS = ("at", "sag")
BALL_KEYS = ("at", "offset", "size", "holds", "keys", "shape", "damp", "face")
BALL_KEY_KEYS = ("t", "at", "offset")
BOW_KEYS = ("size", "turn", "at", "wrap", "wrap_at")
BEAD_KEYS = ("count", "size", "from", "to", "every", "pulse", "gain", "attack", "decay")
BUD_KEYS = ("size", "at")
SHAPES = ("yarn", "bauble", "none")   # a ball of yarn; a bauble hung by its hook from the fist; no ball (a cord's end)
TAUT_KEYS = ("t", "until", "ease", "jerk", "twang")
POINTS = 40                  # the thread's points, the tie first and the ball's last (a fuse reads them: mkmmd.core.fuse)
MAX_VIA = (POINTS - 1) // 3 - 1  # `via` points at most: each of the thread's runs keeps at least 3 intervals
RADIUS = 0.002               # m: the yarn's radius (4 mm thick: soft yarn, a line in a medium shot)
BALL = 0.09                  # m: the ball's diameter
HOLDS = 30.0                 # m of yarn a full ball holds: paying out 6 m leaves it about 7 % smaller across
LEAST = 0.3                  # the ball keeps at least this share of its volume
SAG = 0.12                   # m: the sag at the thread's middle without `sag` keys
JERK = 0.03                  # m: how far a snap jerks the ball toward the tie
JERK_DECAY, JERK_PERIOD = 0.10, 0.40   # s: the ball's spring back after a jerk (it goes a little past its rest)
TWANG = 0.35                 # the whip across a snapped thread, as a share of the sag it took up (at most a tenth of its span)
TWANG_DECAY = 0.11           # s
EASE = 0.5                   # s a slackening after `until` eases in over
BOW = 0.08                   # m: the bow across its loops (a bow at a guitar's horn in a close frame: 11 % of its width)
BOW_AT = (0.0, -0.03, 0.0)   # m: the knot from the tie point, in the tie's frame: in front of a guitar's body at its horn
WRAP = (0.016, 0.016)        # m: the ring tied round what the tie is on (across, through): a strap button's post
WRAP_AT = (0.0, 0.0, 0.004)  # m: its middle from the tie point, in the tie's frame (round the post, out of the horn)
STRANDS = 9                  # the strands wound round the ball
SPIN = math.radians(70.0)    # the most the ball turns in one pose: faster, on twos it reads as turning back
BAUBLE_TOP = 1.5             # the bauble's hook top above its middle, in its radii: where the fist holds it
DAMP = 0.12                  # the bauble's swing: its damping ratio (a hung ball swings on a few times)
BEADS = {"count": 12, "size": 0.012, "from": 0.12, "to": 0.94, "every": 3, "gain": 0.7, "attack": 0.04, "decay": 0.3}
BUD = 0.016                  # m: an earbud across


class YarnError(ValueError):
    """A [[yarn]] entry the build cannot use."""


def _num(v, what, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise YarnError(f"{what} = {v!r}: expected a number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise YarnError(f"{what} = {v!r}: expected {lo:g}..{hi:g}" if hi is not None else f"{what} = {v!r}: at least {lo:g}")
    return float(v)


def _vec(v, what, n=3):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise YarnError(f"{what} = {v!r}: expected [{', '.join('xyz'[:n])}]")
    return [_num(x, what) for x in v]


def _keys(v, what, lo, hi):
    """`[[t, v], ...]` (or a number: held all through) -> sorted keys."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return [[0.0, _num(v, what, lo, hi)]]
    if not isinstance(v, list) or not v or not all(isinstance(k, (list, tuple)) and len(k) == 2 for k in v):
        raise YarnError(f"{what}: keys [[t, value], ...] (clip seconds) or a number")
    out = sorted([[_num(t, f"{what} t"), _num(x, what, lo, hi)] for t, x in v], key=lambda k: k[0])
    return out


def _table(v, what, keys):
    if not isinstance(v, dict):
        raise YarnError(f"{what}: expected a table {{{', '.join(keys)}}}")
    unknown = sorted(set(v) - set(keys))
    if unknown:
        raise YarnError(f"{what}: unknown keys {unknown} (known: {', '.join(keys)})")
    return v


def _target(v, what):
    """A build target (docs/design.md: Targets), checked for its form only: the stage resolves it."""
    if isinstance(v, str) and v:
        return v
    if isinstance(v, dict) and any(k in v for k in ("cast", "prop", "path")):
        return dict(v)
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return [float(x) for x in v]
    raise YarnError(f"{what} = {v!r}: a target: \"<prop>:<use point>\", \"cast:<name>.<bone>\", "
                    f"{{cast, bone, point}}, {{prop, point}} or [x, y, z]")


def _ats(at, what):
    """A target or a list of up to four (their middle) -> [targets]."""
    many = isinstance(at, list) and 1 <= len(at) <= 4 and all(not isinstance(x, (int, float)) for x in at)
    return [_target(x, what) for x in at] if many else [_target(at, what)]


def normalize(spec, index=0):
    """A [[yarn]] entry checked and filled: {name, from, ball {at: [targets], offset, size, holds, keys [{t, at,
    offset}]}, bow (or None), color, wind, radius, width (keys or None), sag (keys), taut [{t, until, ease, jerk,
    twang}], step, step_from, shows ([[from, to]] or None), seed}."""
    where = f"yarn {index}"
    _table(spec, where, KEYS)
    name = spec.get("name")
    if not isinstance(name, str) or not name:
        raise YarnError(f"{where}: needs `name` (its objects' prefix)")
    where = f"yarn {name!r}"
    if "from" not in spec or "ball" not in spec:
        raise YarnError(f"{where}: needs `from` (where it is tied: a target) and `ball` ({{at, size}}: the ball it is "
                        f"wound on, at a target or between two)")
    P = {"name": name, "from": _target(spec["from"], f"{where} from")}
    b = _table(spec["ball"], f"{where} ball", BALL_KEYS)
    if "at" not in b:
        raise YarnError(f"{where} ball: needs `at` (a target, or a list of targets: their middle)")
    offset = _vec(b.get("offset", [0.0, 0.0, 0.0]), f"{where} ball.offset")
    P["ball"] = {"at": _ats(b["at"], f"{where} ball.at"), "offset": offset,
                 "size": _num(b.get("size", BALL), f"{where} ball.size", 0.01, 1.0),
                 "holds": _num(b.get("holds", HOLDS), f"{where} ball.holds", 0.5, 1e4), "keys": [],
                 "shape": b.get("shape", "yarn"), "damp": _num(b.get("damp", DAMP), f"{where} ball.damp", 0.0, 2.0),
                 "face": _vec(b.get("face", [0.0, -1.0, 0.0]), f"{where} ball.face")}
    if P["ball"]["shape"] not in SHAPES:
        raise YarnError(f"{where} ball.shape = {P['ball']['shape']!r}: one of {', '.join(SHAPES)}")
    if math.hypot(*P["ball"]["face"]) < 1e-6:
        raise YarnError(f"{where} ball.face: a direction (the way the bauble's ring faces), not zero")
    keys = b.get("keys", [])
    if not isinstance(keys, list):
        raise YarnError(f"{where} ball.keys: [{{t, at, offset}}, ...]: from each `t` on, the ball rides that `at`")
    for i, k in enumerate(keys):
        k = _table(k, f"{where} ball.keys[{i}]", BALL_KEY_KEYS)
        if "t" not in k or "at" not in k:
            raise YarnError(f"{where} ball.keys[{i}]: needs `t` (the clip second it changes hands on) and `at`")
        P["ball"]["keys"].append({"t": _num(k["t"], f"{where} ball.keys[{i}].t"),
                                  "at": _ats(k["at"], f"{where} ball.keys[{i}].at"),
                                  "offset": _vec(k.get("offset", offset), f"{where} ball.keys[{i}].offset")})
    P["ball"]["keys"].sort(key=lambda k: k["t"])
    bow = spec.get("bow", {})
    if bow is False:
        P["bow"] = None
    else:
        bow = _table(bow, f"{where} bow", BOW_KEYS)
        wrap = bow.get("wrap", list(WRAP))
        P["bow"] = {"size": _num(bow.get("size", BOW), f"{where} bow.size", 0.005, 1.0),
                    "turn": _vec(bow.get("turn", [0.0, 0.0, 0.0]), f"{where} bow.turn"),
                    "at": _vec(bow.get("at", list(BOW_AT)), f"{where} bow.at"),
                    "wrap": None if wrap is False else _vec(wrap, f"{where} bow.wrap", 2),
                    "wrap_at": _vec(bow.get("wrap_at", list(WRAP_AT)), f"{where} bow.wrap_at")}
    for k in ("color", "wind"):
        c = spec.get(k, "love" if k == "color" else None)
        if c is not None and not isinstance(c, str):
            raise YarnError(f"{where} {k} = {c!r}: a palette slot, \"slot:slot:t\" or \"#hex\"")
        P[k] = c
    if P["wind"] is None:
        P["wind"] = f"{P['color']}:text:0.3" if not P["color"].startswith("#") else P["color"]
    P["radius"] = _num(spec.get("radius", RADIUS), f"{where} radius", 0.0002, 0.02)
    P["width"] = _keys(spec["width"], f"{where} width", 0.0002, 0.02) if "width" in spec else None
    P["sag"] = _keys(spec.get("sag", SAG), f"{where} sag", 0.0, 50.0)
    taut = spec.get("taut", [])
    if not isinstance(taut, list):
        raise YarnError(f"{where} taut: a list of clip seconds or of tables {{t, until, ease, jerk, twang}}")
    events = []
    for i, e in enumerate(taut):
        e = {"t": e} if isinstance(e, (int, float)) and not isinstance(e, bool) else _table(e, f"{where} taut[{i}]",
                                                                                              TAUT_KEYS)
        if "t" not in e:
            raise YarnError(f"{where} taut[{i}]: needs `t` (the clip second it snaps taut on)")
        t = _num(e["t"], f"{where} taut[{i}].t")
        until = _num(e["until"], f"{where} taut[{i}].until") if e.get("until") is not None else math.inf
        if until <= t:
            raise YarnError(f"{where} taut[{i}]: until = {until:g} is not after t = {t:g}")
        events.append({"t": t, "until": until, "ease": _num(e.get("ease", EASE), f"{where} taut[{i}].ease", 0.0, 30.0),
                       "jerk": _num(e.get("jerk", JERK), f"{where} taut[{i}].jerk", 0.0, 1.0),
                       "twang": _num(e.get("twang", 1.0), f"{where} taut[{i}].twang", 0.0, 4.0)})
    events.sort(key=lambda e: e["t"])
    for a, b2 in zip(events, events[1:]):
        if b2["t"] < a["until"]:
            a["until"] = b2["t"]                  # a snap while taut ends the one before
    P["taut"] = events
    P["step"] = _num(spec.get("step", 0.0), f"{where} step", 0.0, 240.0)
    P["step_from"] = _num(spec.get("step_from", 0.0), f"{where} step_from")
    shows = spec.get("shows")
    if shows is not None:
        if not isinstance(shows, list) or not shows or not all(isinstance(w, (list, tuple)) and len(w) == 2 for w in shows):
            raise YarnError(f"{where} shows: [[from, to], ...] clip seconds")
        shows = sorted([[_num(a, f"{where} shows"), _num(b2, f"{where} shows")] for a, b2 in shows])
        if any(b2 <= a for a, b2 in shows):
            raise YarnError(f"{where} shows: each window's `to` after its `from`")
    P["shows"] = shows
    P["seed"] = int(_num(spec.get("seed", 1), f"{where} seed", 0, 1e9))
    P["beads"] = _beads(spec["beads"], f"{where} beads") if spec.get("beads") is not None else None
    if spec.get("bud") is not None:
        bud = _table(spec["bud"], f"{where} bud", BUD_KEYS)
        P["bud"] = {"size": _num(bud.get("size", BUD), f"{where} bud.size", 0.003, 0.2),
                    "at": _vec(bud.get("at", [0.0, 0.0, 0.0]), f"{where} bud.at")}
    else:
        P["bud"] = None

    via = spec.get("via", [])
    if not isinstance(via, list):
        raise YarnError(f"{where} via: [{{at, sag}}, ...]: points the thread lies over on its way from the tie")
    if len(via) > MAX_VIA:
        raise YarnError(f"{where} via: {len(via)} points; at most {MAX_VIA} (each run of the thread keeps 3 of its "
                        f"{POINTS - 1} intervals)")
    P["via"] = []
    for i, v in enumerate(via):
        v = _table(v, f"{where} via[{i}]", VIA_KEYS)
        if "at" not in v:
            raise YarnError(f"{where} via[{i}]: needs `at` (a target the thread lies over)")
        P["via"].append({"at": _target(v["at"], f"{where} via[{i}].at"),
                         "sag": _keys(v["sag"], f"{where} via[{i}].sag", 0.0, 50.0) if "sag" in v else P["sag"]})
    return P


def _beads(v, where):
    """The beads strung on the thread (`beads`): {count, size, from, to, every, pulse [t, ...], gain, attack, decay}."""
    v = _table(v, where, BEAD_KEYS)
    B = {"count": int(_num(v.get("count", BEADS["count"]), f"{where}.count", 1, 200)),
         "size": _num(v.get("size", BEADS["size"]), f"{where}.size", 0.001, 0.2),
         "from": _num(v.get("from", BEADS["from"]), f"{where}.from", 0.0, 1.0),
         "to": _num(v.get("to", BEADS["to"]), f"{where}.to", 0.0, 1.0),
         "every": int(_num(v.get("every", BEADS["every"]), f"{where}.every", 1, 200)),
         "gain": _num(v.get("gain", BEADS["gain"]), f"{where}.gain", 0.0, 10.0),
         "attack": _num(v.get("attack", BEADS["attack"]), f"{where}.attack", 0.0, 2.0),
         "decay": _num(v.get("decay", BEADS["decay"]), f"{where}.decay", 0.01, 10.0)}
    if B["to"] < B["from"]:
        raise YarnError(f"{where}: to = {B['to']:g} before from = {B['from']:g} (shares of the thread from the tie)")
    pulse = v.get("pulse", [])
    if not isinstance(pulse, list):
        raise YarnError(f"{where}.pulse: [t, ...] clip seconds (one bead in `every` swells ON each)")
    B["pulse"] = sorted(_num(t, f"{where}.pulse") for t in pulse)
    return B


def names(P):
    """{part: object name} of a yarn's objects (beads `<name>_bead<k>`, k from 0 at the tie's end)."""
    n = P["name"]
    out = {"root": n, "thread": f"{n}_thread", "ball": f"{n}_ball", "bow": f"{n}_bow"}
    if P.get("bud"):
        out["bud"] = f"{n}_bud"
    for k in range((P.get("beads") or {}).get("count", 0)):
        out[f"bead{k}"] = f"{n}_bead{k}"
    return out


def materials(P):
    """{role: material name}: the yarn (the thread, the ball, the bow) and the strands wound on the ball."""
    return {"yarn": f"{P['name']}_yarn", "wind": f"{P['name']}_wind"}


# ================================================================================================= the motion
def held_index(ts, t):
    """The index into the poses' times `ts` (sorted) of the pose held on clip second `t`: the last at or before it."""
    return int(np.clip(np.searchsorted(np.asarray(ts, float), t + 1e-9, side="right") - 1, 0, len(ts) - 1))


def sag(P, ts, keys=None):
    """(n,) the sag (m at the thread's middle) at the poses' times `ts`: the eased `sag` keys (or `keys`: a `via`
    segment's), 0 while a snap holds it taut (from the pose held on its `t` to its `until`), eased back in over its
    `ease` after that."""
    ts = np.asarray(ts, float)
    h = PF.eased_keys(ts, P["sag"] if keys is None else keys)
    for e in P["taut"]:
        t0 = ts[held_index(ts, e["t"])]
        on = (ts >= t0 - 1e-9) & (ts < e["until"])
        h[on] = 0.0
        if math.isfinite(e["until"]):
            after = ts >= e["until"]
            u = PF.smooth((ts[after] - e["until"]) / e["ease"]) if e["ease"] > 0 else np.ones(int(after.sum()))
            h[after] *= u
    return np.maximum(h, 0.0)


def snaps(P, ts, h):
    """[(index of the pose held on the snap, event, the sag it took up)] of the `taut` events inside `ts`."""
    out = []
    for e in P["taut"]:
        if e["t"] < ts[0] - 1e-9 or e["t"] > ts[-1] + 1e-9:
            continue
        i = held_index(ts, e["t"])
        before = float(h[i - 1]) if i > 0 else 0.0
        out.append((i, e, before))
    return out


def jerk(ts, snaps_, step):
    """(n,) how far the ball is pulled toward the tie at the poses' times: each snap's `jerk` on the pose held on it,
    springing back (a little past) after."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for i, e, _ in snaps_:
        tau = ts - ts[i]
        live = tau >= -1e-9
        out[live] += e["jerk"] * np.exp(-tau[live] / JERK_DECAY) * np.cos(2.0 * math.pi * tau[live] / JERK_PERIOD)
    return out


def twang(ts, snaps_, spans, step):
    """(n,) the whip across the thread at the poses' times (m at its middle, along the way it sagged): each snap's
    share of the sag it took up (TWANG x `twang`, at most a tenth of the span), the other way on each pose after it
    (on twos a vibration is two poses that trade places), dying away over TWANG_DECAY."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for i, e, before in snaps_:
        a0 = min(TWANG * e["twang"] * before, 0.1 * float(spans[i]))
        if a0 <= 0.0:
            continue
        for j in range(i, len(ts)):
            tau = ts[j] - ts[i]
            amp = a0 * math.exp(-tau / TWANG_DECAY)
            if amp < 1e-4:
                break
            out[j] += amp * (-1.0 if (j - i) % 2 else 1.0) * (0.0 if j == i else 1.0)
    return out


def _unit(v, fallback=(1.0, 0.0, 0.0)):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.asarray(fallback, float)


def length_of(span, h):
    """The thread's own length over a chord `span` with a sag `h` at its middle (a parabola: d + 8 h^2 / 3 d)."""
    return span + 8.0 * h * h / (3.0 * max(span, 1e-6))


def hangs(A, B, h, whip, n=POINTS):
    """(F, n, 3) the threads from A to B [F, 3] with a sag `h` [F] (m at the middle, along gravity square to the chord:
    MR.sags) and a whip `whip` [F] (m at the middle, the same way: + down) over each, and the unit vectors [F, 3] the
    sags go. Row by row the bits of one thread at a time (3-vector dots as `a @ b`: MR._dot)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = B - A
    dist = np.sqrt(MR._dot(d, d))
    c = MR._units(d, (1.0, 0.0, 0.0))
    g = MR._units(np.array([0.0, 0.0, -1.0]) + c[:, 2:3] * c, (1.0, 0.0, 0.0))     # gravity square to the chord
    P = MR.sags(A, B, dist + 8.0 * h * h / (3.0 * np.maximum(dist, 1e-6)), n, side=(1.0, 0.0, 0.0))   # length_of
    u = np.linspace(0.0, 1.0, n)[:, None]
    return P + 4.0 * u * (1.0 - u) * np.asarray(whip, float)[:, None, None] * g[:, None, :], g


def shares(spans, n=POINTS):
    """The thread's `n - 1` intervals shared out over its segments of chords `spans` (m): as the square root of each
    chord, at least 3 each (a short run over a pillow keeps a curve, a long one out of the window its smoothness)."""
    w = np.sqrt(np.maximum(np.asarray(spans, float), 1e-6))
    k = len(w)
    out = 3 + np.floor((n - 1 - 3 * k) * w / w.sum()).astype(int)
    out[np.argmax(w)] += n - 1 - int(out.sum())
    return [int(x) for x in out]


def chain(P, ts, ends, h_last, tw_last, step):
    """(F, POINTS, 3) the thread over its `via` points: `ends` [tie, via..., where it ends] (each [F, 3]); the segments
    before the last hang by their own `via` sags (snapped taut with the rest of it), each with its own twang; the last
    is the thread's own (`h_last`, `tw_last`). Returns (points, the segments' lengths summed [F])."""
    spans = [np.sqrt(MR._dot(b - a, b - a)) for a, b in zip(ends, ends[1:])]
    ns = shares([float(s[0]) for s in spans])
    parts, total = [], np.zeros(len(ts))
    for i, (a, b) in enumerate(zip(ends, ends[1:])):
        if i < len(ends) - 2:
            h = sag(P, ts, P["via"][i]["sag"])
            tw = twang(ts, snaps(P, ts, h), spans[i], step)
        else:
            h, tw = h_last, tw_last
        pts, _ = hangs(a, b, h, tw, ns[i] + 1)
        parts.append(pts if i == 0 else pts[:, 1:])
        total += spans[i] + 8.0 * h * h / (3.0 * np.maximum(spans[i], 1e-6))
    return np.concatenate(parts, axis=1), total

def ball_sides(C, toward):
    """[F, 3] the unit vectors from the balls' middles `C` [F, 3] to where the thread leaves them: square to the way the
    thread goes (to `toward` [F, 3]), on the upper side (yarn comes off the top of a ball held in the paws)."""
    d = MR._units(np.asarray(toward, float) - np.asarray(C, float), (0.0, -1.0, 0.0))
    up = np.array([0.0, 0.0, 1.0])
    s = up - MR._dot(up, d)[:, None] * d
    flat = np.sqrt(MR._dot(s, s)) < 1e-6
    if flat.any():
        s[flat] = np.array([1.0, 0.0, 0.0]) - d[flat, 0:1] * d[flat]
    return MR._units(s, (1.0, 0.0, 0.0))


def _rot(axis, ang):
    """3x3 rotation by `ang` radians about the unit `axis` (Rodrigues)."""
    x, y, z = axis
    c, s, C = math.cos(ang), math.sin(ang), 1.0 - math.cos(ang)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def quats(Rs):
    """(n, 4) quaternions (w, x, y, z) of rotation matrices (n, 3, 3), each on the side of the one before (no flips)."""
    R = np.asarray(Rs, float)
    q = np.empty((len(R), 4))
    tr = (R[:, 0, 0] + R[:, 1, 1]) + R[:, 2, 2]
    a = tr > 0
    b = ~a & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    c = ~a & ~b & (R[:, 1, 1] > R[:, 2, 2])
    for k, m in ((-1, a), (0, b), (1, c), (2, ~a & ~b & ~c)):
        if not m.any():
            continue
        M = R[m]
        if k < 0:
            s = np.sqrt(tr[m] + 1.0) * 2.0
            q[m] = np.stack([0.25 * s, (M[:, 2, 1] - M[:, 1, 2]) / s, (M[:, 0, 2] - M[:, 2, 0]) / s,
                             (M[:, 1, 0] - M[:, 0, 1]) / s], 1)
            continue
        i, j = (k + 1) % 3, (k + 2) % 3                  # the largest diagonal entry k: q[1 + k] = s / 4
        lo, hi = min(i, j), max(i, j)                     # 1 + R[k, k] - the other two in index order (`quat`'s)
        s = np.sqrt(((1.0 + M[:, k, k]) - M[:, lo, lo]) - M[:, hi, hi]) * 2.0
        q[m, 0] = (M[:, j, i] - M[:, i, j]) / s
        q[m, 1 + k] = 0.25 * s
        q[m, 1 + i] = (M[:, i, k] + M[:, k, i]) / s
        q[m, 1 + j] = (M[:, j, k] + M[:, k, j]) / s
    q = q / np.sqrt(((q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1]) + q[:, 2] * q[:, 2]) + q[:, 3] * q[:, 3])[:, None]
    dots = ((q[1:, 0] * q[:-1, 0] + q[1:, 1] * q[:-1, 1]) + q[1:, 2] * q[:-1, 2]) + q[1:, 3] * q[:-1, 3]
    flip = np.concatenate([[False], np.logical_xor.accumulate(dots < 0.0)])   # each against the one before as flipped
    q[flip] = -q[flip]
    return q


def _unit3(x, y, z, fallback):
    """`_unit` of one 3-vector as floats."""
    n = math.sqrt((x * x + y * y) + z * z)
    return (x / n, y / n, z / n) if n > 1e-9 else fallback


JUMP_SPEED = 7.0            # m/s: a fist that moves faster than this between two poses (and further than the rod) jumped


def swing(ts, pivot, length, damp=DAMP, g=9.81):
    """(n, 3) the middle of a ball hung `length` m under a moving `pivot` (n, 3) at the times `ts`: a damped pendulum
    (damping ratio `damp`) driven by the pivot's motion, hanging straight down at rest on the first pose. Integrated
    in substeps of at most 1/240 s, the pivot moved linearly between poses (position-based: the rod is a constraint).
    A pivot that jumps between two poses (a cut that moves her, a change of hands: further than the rod and faster
    than JUMP_SPEED) re-hangs the ball at rest under its new place: no swing is carried across the jump."""
    ts = np.asarray(ts, float)
    pv = np.asarray(pivot, float)
    n = len(ts)
    out = np.empty((n, 3))
    if n == 0:
        return out
    L = max(float(length), 1e-4)
    c = 2.0 * damp * math.sqrt(g / L)               # 1/s: the damping of its velocity
    hang = np.array((0.0, 0.0, -L))
    p = pv[0] + hang
    v = np.zeros(3)
    out[0] = p
    for i in range(1, n):
        dt = ts[i] - ts[i - 1]
        step = pv[i] - pv[i - 1]
        far = math.sqrt(float(step @ step))
        if far > L and far > JUMP_SPEED * dt:
            p, v = pv[i] + hang, np.zeros(3)
            out[i] = p
            continue
        k = max(1, int(math.ceil(dt * 240.0 - 1e-9)))
        hs = dt / k
        for j in range(1, k + 1):
            q = pv[i - 1] + (pv[i] - pv[i - 1]) * (j / k)
            new = p + (v * (1.0 - c * hs)) * hs + np.array((0.0, 0.0, -g)) * hs * hs
            d = new - q
            new = q + d * (L / max(math.sqrt(float(d @ d)), 1e-9))
            v = (new - p) / max(hs, 1e-9)
            p = new
        out[i] = p
    return out


def hung_rot(ball, pivot, face):
    """(n, 3, 3) a hung bauble's turn: its +z (cap and hook) toward the pivot, its -y (the ring) as near `face` as
    that leaves it."""
    u = MR._units(np.asarray(pivot, float) - np.asarray(ball, float), (0.0, 0.0, 1.0))
    f = np.asarray(face, float) / np.linalg.norm(face)
    fr = f[None, :] - (u @ f)[:, None] * u
    bad = np.linalg.norm(fr, axis=1) < 1e-6
    fr[bad] = np.cross(u[bad], (1.0, 0.0, 0.0))
    fr = MR._units(fr, (0.0, -1.0, 0.0))
    x = np.cross(-fr, u)
    return np.stack([x, -fr, u], axis=2)


def _hung(P, ts, A, C, h, sn, step, V=()):
    """plan() of a cord whose end is held in the fist at `C` (shape `bauble`: the bauble hangs from it by its hook and
    swings, `none`: the cord's end alone): the cord runs to the fist, the bauble keeps its size and pays nothing out.
    `V`: the `via` points' places, the cord running from A over them."""
    n = len(ts)
    r0 = 0.5 * P["ball"]["size"]
    d = (V[-1] if len(V) else A) - C
    span = np.sqrt(np.einsum("ij,ij->i", d, d))
    length = span + 8.0 * h * h / (3.0 * np.maximum(span, 1e-6))
    if P["ball"]["shape"] == "bauble":
        ball = swing(ts, C, r0 * BAUBLE_TOP, P["ball"]["damp"])
        rot = hung_rot(ball, C, P["ball"]["face"])
    else:
        ball = C.copy()
        rot = np.repeat(np.eye(3)[None], n, 0)
    tw = twang(ts, sn, span, step)
    if len(V):
        pts, length = chain(P, ts, [A, *V, C], h, tw, step)
    else:
        pts, _ = hangs(A, C, h, tw)
    return {"points": pts, "ball": ball, "radius": np.full(n, r0), "rot": rot, "sag": h, "span": span,
            "length": length, "jerk": np.zeros(n), "twang": tw, "paid": length - length[0],
            "snaps": [{"t": e["t"], "pose": float(ts[i]), "took_m": round(b, 3)} for i, e, b in sn]}


def beads(P, ts, points):
    """The beads strung on the thread at the poses' times `ts`: (n, count, 3) their middles, spread evenly from `from`
    to `to` of the thread's points `points` (n, POINTS, 3) from the tie, and (n, count) their scale: 1, swelling to
    1 + gain ON each `pulse` time for one bead in `every` (the next one on each pulse: bead k on pulse j when
    (k - j) % every == 0), up over `attack` s before it and dying over `decay` s after."""
    B = P["beads"]
    ts = np.asarray(ts, float)
    pts = np.asarray(points, float)
    m = pts.shape[1]
    u = np.linspace(B["from"], B["to"], B["count"]) * (m - 1)
    i0 = np.minimum(np.floor(u).astype(int), m - 2)
    w = (u - i0)[None, :, None]
    at = pts[:, i0] * (1.0 - w) + pts[:, i0 + 1] * w
    scale = np.ones((len(ts), B["count"]))
    k = np.arange(B["count"])
    for j, tp in enumerate(B["pulse"]):
        dt = ts - tp
        env = np.where(dt < 0.0, np.clip(1.0 + dt / max(B["attack"], 1e-6), 0.0, 1.0) ** 2, np.exp(-dt / B["decay"]))
        sel = (k - j) % B["every"] == 0
        scale[:, sel] += B["gain"] * env[:, None]
    return at, scale


def plan(P, ts, A, C, step=0.0, vias=()):
    """The yarn at the poses' times `ts` (clip seconds, sorted) from the tie's world point `A` (n, 3) and the ball's
    resting middle `C` (n, 3) there: {points (n, POINTS, 3), ball (n, 3), radius (n,), rot (n, 3, 3), sag, span,
    length, jerk, twang, paid (m paid out since the first pose: + unwound), snaps [{t, pose, took_m}]}. The ball's
    turn and size run pose after pose (each pose's size moves where the thread leaves it); the rest is array forms.
    `vias`: the places (each (n, 3)) of the `via` points the thread lies over from the tie: the ball's numbers are then
    the last run's (from the last via point), `length` the whole thread's."""
    ts = np.asarray(ts, float)
    A, C = np.asarray(A, float), np.asarray(C, float)
    vias = [np.asarray(v, float) for v in vias]
    n = len(ts)
    h = sag(P, ts)
    sn = snaps(P, ts, h)
    if P["ball"]["shape"] != "yarn":
        return _hung(P, ts, A, C, h, sn, step, vias)
    A0, A = A, (vias[-1] if vias else A)
    r0 = 0.5 * P["ball"]["size"]
    jk = jerk(ts, sn, step)
    toward = MR._units(A - C, (0.0, 1.0, 0.0))
    ball = C + jk[:, None] * toward
    side = ball_sides(ball, A)
    rad = np.empty(n)
    rot = np.empty((n, 3, 3))
    span = np.empty(n)
    length = np.empty(n)
    holds = P["ball"]["holds"]
    R = np.eye(3)
    r = r0
    first = last = None
    for i, ((a0, a1, a2), (c0, c1, c2), (s0, s1, s2), tw_, hi) in enumerate(
            zip(A.tolist(), ball.tolist(), side.tolist(), toward.tolist(), h.tolist())):
        x, y, z = a0 - (c0 + r * s0), a1 - (c1 + r * s1), a2 - (c2 + r * s2)     # A - T, T where the thread leaves
        d = math.sqrt((x * x + y * y) + z * z)
        span[i] = d
        L = length_of(d, hi)
        if first is None:
            first = last = L
        paid = L - first
        V = max(1.0 - max(paid, 0.0) / holds, LEAST)
        r_new = r0 * V ** (1.0 / 3.0)
        dL = L - last
        if abs(dL) > 1e-9:                         # the ball turns its surface off with the yarn it pays out
            u0, u1, u2 = _unit3(x, y, z, tuple(tw_))
            axis = _unit3(s1 * u2 - s2 * u1, s2 * u0 - s0 * u2, s0 * u1 - s1 * u0, (1.0, 0.0, 0.0))
            R = _rot(axis, min(max(dL / max(r, 1e-6), -SPIN), SPIN)) @ R
        last, r = L, r_new
        rad[i], rot[i], length[i] = r, R, L
    tw = twang(ts, sn, span, step)
    end = ball + rad[:, None] * ball_sides(ball, A)
    if vias:
        pts, length = chain(P, ts, [A0, *vias, end], h, tw, step)
    else:
        pts, _ = hangs(A, end, h, tw)
    return {"points": pts, "ball": ball, "radius": rad, "rot": rot, "sag": h, "span": span, "length": length,
            "jerk": jk, "twang": tw, "paid": length - length[0],
            "snaps": [{"t": e["t"], "pose": float(ts[i]), "took_m": round(b, 3)} for i, e, b in sn]}


def shown(P, ts):
    """(n,) bool: the yarn is drawn at the times `ts` (inside a `shows` window; everywhere without one)."""
    ts = np.asarray(ts, float)
    if not P["shows"]:
        return np.ones(len(ts), bool)
    out = np.zeros(len(ts), bool)
    for a, b in P["shows"]:
        out |= (ts >= a - 1e-9) & (ts < b - 1e-9)
    return out


def ball_rides(P, ts):
    """[([targets], offset)] the ball rides at each of the poses' times `ts` (sorted): its own `at` and `offset`, and
    from the pose held on each of its `keys`' `t` on, the key's (the member that holds it changes on a cut)."""
    ts = np.asarray(ts, float)
    out = [(P["ball"]["at"], P["ball"]["offset"])] * len(ts)
    for k in P["ball"]["keys"]:
        if k["t"] > ts[-1] + 1e-9:
            continue
        for i in range(held_index(ts, k["t"]), len(ts)):
            out[i] = (k["at"], k["offset"])
    return out


# ================================================================================================= the meshes
def _sphere(seg=28, rings=14, mat=0):
    """A sphere of radius 1 (a lathe of a half circle about z)."""
    a = np.linspace(-0.5 * math.pi, 0.5 * math.pi, rings + 1)
    prof = np.stack([np.cos(a), np.sin(a)], 1)
    prof[0, 0] = prof[-1, 0] = 0.0
    return S.lathe([(float(x), float(z)) for x, z in prof], seg=seg, mat=mat)


def ball_mesh(radius_yarn, seed=1, strands=STRANDS):
    """The ball at radius 1 (the stage scales it): a sphere of the yarn (material 0) with `strands` strands of yarn
    (material 1) wound round it on great circles at random tilts, lying on it, each `radius_yarn` thick (in units of
    the ball's radius)."""
    rng = np.random.default_rng(seed)
    parts = [_sphere(mat=0)]
    for k in range(strands):
        axis = _unit(rng.normal(size=3))
        e1 = _unit(np.cross(axis, (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (1.0, 0.0, 0.0)))
        e2 = np.cross(axis, e1)
        a = np.linspace(0.0, 2.0 * math.pi, 49)[:-1]
        R = 1.0 + 0.4 * radius_yarn
        path = R * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
        parts.append(S.tube(path, radius_yarn, sides=6, caps=(False, False), closed=True, mat=1))
    return S.merge(parts)


def _loop(size, side):
    """A bow's loop: a teardrop of yarn from the knot out to `side` (+1 its frame's +x, -1 -x), in the face plane (x, z)."""
    a = np.linspace(0.0, 2.0 * math.pi, 33)[:-1]
    w, hgt = 0.5 * size, 0.28 * size
    x = side * (0.5 * w * (1.0 - np.cos(a)))
    z = hgt * np.sin(a) * (0.35 + 0.65 * (1.0 - np.cos(a)) / 2.0) + 0.06 * size * (1.0 - np.cos(a)) / 2.0
    y = -0.15 * size * (1.0 - np.cos(a)) / 2.0 * 0.3
    return np.stack([x, y, z], 1)


def _tail(size, side):
    """A tail of the bow: from the knot down and out, a little wave in it."""
    s = np.linspace(0.0, 1.0, 12)
    x = side * (0.18 * size * s + 0.03 * size * np.sin(math.pi * s * 2.0))
    z = -0.55 * size * s
    y = -0.02 * size * s
    return np.stack([x, y, z], 1)


def bow_mesh(bow, radius):
    """The bow in the tie's frame (x across the face it is on, -y out of it, z up along what it is tied to): a ring of
    yarn round what the tie is on (`wrap`: an ellipse across and through in the frame's x, y, its middle at `wrap_at`),
    and at `at` (the knot: the thread starts there) two loops, two tails and a knot, the yarn running from the ring's
    nearest side to the knot."""
    parts = []
    at = np.asarray(bow["at"], float)
    if bow["wrap"] is not None:
        a = np.linspace(0.0, 2.0 * math.pi, 41)[:-1]
        wx, wy = 0.5 * bow["wrap"][0] + radius, 0.5 * bow["wrap"][1] + radius
        ring = np.stack([wx * np.cos(a), wy * np.sin(a), np.zeros_like(a)], 1) + np.asarray(bow["wrap_at"], float)
        parts.append(S.tube(ring, radius, sides=6, caps=(False, False), closed=True))
        near = ring[int(np.argmin(np.linalg.norm(ring - at, axis=1)))]
        if np.linalg.norm(near - at) > 2.0 * radius:
            parts.append(S.tube(np.linspace(near, at, 6), radius, sides=6, caps=(True, True)))
    size = bow["size"]
    for side in (1.0, -1.0):
        parts.append(S.tube(_loop(size, side) + at, radius, sides=6, caps=(False, False), closed=True))
        parts.append(S.tube(_tail(size, side) + at, radius, sides=6, caps=(True, True)))
    k = max(1.8 * radius, 0.07 * size)            # the knot: the loops' middle reads at any size
    knot = _sphere(seg=10, rings=6)
    knot.V = knot.V * np.array([k * 1.3, k, k]) + at
    parts.append(knot)
    return S.merge(parts)


def bauble_mesh():
    """A bauble at radius 1 (the stage scales it), its middle at the origin: a plain ball (material 0) with a ring
    standing proud on its front (-y) face (material 1, a wheel's ring), a cap on top (material 0) and the hook's loop
    over it up to BAUBLE_TOP (material 0), the loop in the x-z plane."""
    parts = [_sphere(mat=0)]
    a = 0.45                                           # the ring's radius on the face
    parts.append(S.tube(S.torus_path(a, n=40, plane="xz", center=(0.0, -math.sqrt(1.0 - a * a) - 0.02, 0.0)), 0.06,
                        sides=8, caps=(False, False), closed=True, mat=1, up=(0.0, 1.0, 0.0)))
    cap = S.lathe([(0.0, 0.9), (0.3, 0.9), (0.3, 1.12), (0.22, 1.18), (0.0, 1.18)], seg=20, mat=0)
    parts.append(cap)
    hook = 0.5 * (BAUBLE_TOP - 1.18) - 0.035          # the loop's radius: from the cap's top to the hook's top
    parts.append(S.tube(S.torus_path(hook, n=24, plane="xz", center=(0.0, 0.0, 1.18 + hook + 0.035)), 0.035,
                        sides=6, caps=(False, False), closed=True, mat=0, up=(0.0, 1.0, 0.0)))
    return S.merge(parts)


def bead_mesh(size):
    """A bead (a little bulb) `size` m across, its middle at the origin."""
    m = _sphere(seg=12, rings=6, mat=0)
    m.V = m.V * (0.5 * size)
    return m


def bud_mesh(size):
    """An earbud `size` m across at the tie (its frame: x across, -y out of what it is on, z up): a squat bud with a
    stem going down out of it."""
    b = _sphere(seg=14, rings=7, mat=0)
    b.V = b.V * np.array([0.5, 0.42, 0.5]) * size
    stem = S.tube(np.array([[0.0, 0.0, -0.3 * size], [0.0, 0.0, -1.1 * size]]), 0.16 * size, sides=8, mat=0,
                  up=(1.0, 0.0, 0.0))
    return S.merge([b, stem])
