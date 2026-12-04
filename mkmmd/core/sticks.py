"""A drummer's sticks from a list of hits, bpy-free (docs/design.md: Perform, Sticks): `[perform.<cast>] sticks` plays a
drum kit prop hit for hit. Each hit of the list is given to a hand (the hats and the cymbal to the right, the snare to
the left, a run of fast snare hits to both in turn), and each hand's stick is carried from drum to drum so that its tip
is ON the struck point at the hit's time, lifted before it and coming off after it; the kick's hits lift and drop the
right foot, and the other foot lets the hat's pedal up while the kit's hat is open. A stick is held as a drummer holds
one (a matched grip): out of the fist between thumb and index, turned `aim` degrees from straight across the fingers
toward the fingers' way, so a stroke is the wrist bending the hand up and down about its own crosswise axis (which the
arm rig follows freely; a stick straight across the fist would need the forearm to roll, which its twist limit stops).
The build (mkmmd/blender/build/sticks.py) keys the hands' IK goals from `goal_path` and the feet from `foot_lift` and
`hat_lift`.

Hits are `(t, lane)`: lanes `snare`, `tom` (played on the snare), `hat`, `hat_open`, `cymbal` for the sticks and `kick`
for the foot; anything else (a hi-hat pedal's chick) is not played by a stick. All maths in the kit's frame (Z up)."""
import json
import math

import numpy as np

KEYS = ("prop", "hits", "from", "to", "loop", "hold", "lift", "rise", "ready", "up", "drop", "fill", "long", "prep",
        "foot", "kick", "hat", "inset", "aim", "fill_lift", "grips", "targets")
TARGET = {"snare": "snare", "tom": "snare", "hat": "hat", "hat_open": "hat_open", "cymbal": "cymbal"}   # an open hat
#                                                is struck on its top cymbal, lifted off the bottom one
RIGHT = ("hat", "hat_open", "cymbal")           # the right hand keeps the hats and the cymbal, the left the snare
DEFAULTS = {"lift": 34.0, "rise": 0.035, "ready": 16.0, "up": 58.0, "drop": 6.0, "fill": 0.2, "long": 0.9,
            "prep": 0.3, "foot": "R", "kick": 0.045, "hat": 0.025, "inset": 0.012, "aim": 50.0, "fill_lift": 45.0}
FALL = 0.12                                     # s: a fill's stroke thrown down onto its hit over at most this, and up
#                                                 off the hit before it as fast
HAT_EASE = 0.08                                 # s: the hat foot's way up before an open window and down onto its end
GRIPS = {"L": "stick_L", "R": "stick_R"}
BEAT = 0.44                                     # s: the gap a full stroke's lift is measured against
MERGE = 0.06                                    # s: one hand's hits closer than this are one stroke (a flam, a double)


class SticksError(ValueError):
    """A `sticks` table the build cannot play: an unknown key, a hits file without hits, a bad window."""


def params(spec):
    """The numbers of a `sticks` table with their defaults."""
    unknown = sorted(set(spec) - set(KEYS))
    if unknown:
        raise SticksError(f"unknown keys {unknown} (known: {', '.join(KEYS)})")
    out = dict(DEFAULTS)
    out.update({k: spec[k] for k in DEFAULTS if k in spec})
    if out["foot"] not in ("L", "R"):
        raise SticksError(f"foot = {out['foot']!r}: \"L\" or \"R\", the foot on the kick's pedal")
    return out


def read_hits(source, base=None):
    """[(t, lane)] sorted, from a hits file (a path: JSON with `hits` = [{t, lane}], as a measured drums file has) or a
    table {lane: [t, ...]}. `base` is the folder a relative path is read from."""
    if isinstance(source, str):
        path = source if base is None or source.startswith(("/", "~")) else f"{base}/{source}"
        import os
        with open(os.path.expanduser(path)) as f:
            data = json.load(f)
        rows = data.get("hits") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            raise SticksError(f"hits = {source!r}: the file has no `hits` list of {{t, lane}}")
        out = [(float(r["t"]), str(r["lane"])) for r in rows]
    elif isinstance(source, dict):
        out = [(float(t), str(lane)) for lane, ts in source.items() for t in ts]
    else:
        raise SticksError(f"hits = {source!r}: a hits file (JSON with `hits` = [{{t, lane}}]) or {{lane = [t, ...]}}")
    return sorted(out)


def windows(specs):
    """[(from, to)] of the tables (clip seconds; default the whole clip)."""
    out = []
    for sp in specs:
        a, b = float(sp.get("from", -1e9)), float(sp.get("to", 1e9))
        if b <= a:
            raise SticksError(f"from = {a:g}, to = {b:g}: `to` after `from`")
        out.append((a, b))
    return out


def looped(hits, loop):
    """The hits and, for a looping clip `loop` seconds long, the same hits `loop` earlier (the pre-roll replays the
    clip's end, so the pose on the last frame goes on into frame 0)."""
    if not loop:
        return list(hits)
    return sorted(list(hits) + [(t - float(loop), lane) for t, lane in hits])


def assign(hits, wins, fill=0.2):
    """{"L": [(t, target)], "R": [(t, target)], "kick": [t], "dropped": [(t, lane)], "fills": [(first, last)]}: the hits
    inside the windows given to the hands. The hats and the cymbal are the right hand's and the snare the left's; a run of
    snare hits each within `fill` s of the one before is a fill (its first and last hit in `fills`), played hand to hand
    from the right, and a hat struck while the right hand is in the fill (or with the cymbal at the same moment) is
    dropped, as a drummer lets the hat go for a fill or a crash."""
    inside = [(t, lane) for t, lane in hits if any(a <= t <= b for a, b in wins)]
    snares = [t for t, lane in inside if TARGET.get(lane) == "snare"]
    fills, run = [], [snares[0]] if snares else []
    for t in snares[1:]:
        if t - run[-1] <= fill:
            run.append(t)
        else:
            if len(run) >= 3:
                fills.append(run)
            run = [t]
    if len(run) >= 3:
        fills.append(run)
    who, busy = {}, []
    for run_ in fills:
        for k, t in enumerate(run_):
            who[round(t, 4)] = "R" if k % 2 == 0 else "L"
        busy.append((run_[0] - 0.12, run_[-1] + 0.05))
    out = {"L": [], "R": [], "kick": [], "dropped": [], "fills": [(run_[0], run_[-1]) for run_ in fills]}
    cym = [t for t, lane in inside if lane == "cymbal"]
    for t, lane in inside:
        if lane == "kick":
            out["kick"].append(t)
        elif lane not in TARGET:
            out["dropped"].append((t, lane))
        elif TARGET[lane] == "snare":
            out[who.get(round(t, 4), "L")].append((t, "snare"))
        elif lane in ("hat", "hat_open") and (any(a <= t <= b for a, b in busy) or any(abs(t - c) < 0.03 for c in cym)):
            out["dropped"].append((t, lane))
        else:
            out["R"].append((t, TARGET[lane]))
    for side in ("L", "R"):                               # two hits of one hand closer than a stroke can be: the first
        keep = []
        for t, tg in out[side]:
            if keep and t - keep[-1][0] < MERGE:
                out["dropped"].append((t, tg))
                continue
            keep.append((t, tg))
        out[side] = keep
    return out


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _stroke(v, peak):
    """A stroke between two hits, v = 0 .. 1: off the head after the first (quick), up to `peak` past the middle, and
    falling faster and faster onto the next (a stick thrown down and let rebound)."""
    return peak * np.sin(math.pi * np.clip(v, 0.0, 1.0) ** 1.6)


def lift_curve(times, strikes, holds, wins, p, fills=()):
    """(theta radians, station index from, station index to, blend) per time for one hand: `strikes` [(t, target)] of
    the hand in time order, `holds` [(t0, t1)] the stops (the stick up and still from t0, ON it, until it comes down
    onto the next hit), `wins` the playing windows, `fills` [(first, last)] the fills' runs (`assign`): a stroke onto a
    hit of a fill goes up `fill_lift` degrees at once off the hit before (or `prep` s before it after a long gap), stays
    up and is thrown down onto it over its last FALL s, so the hand is up while the other one strikes; so does a stroke
    off a fill's hit onto one within `long` s (both sticks up out of the fill). Station indices index `strikes`; outside
    the windows the hand waits at its first or last strike's station at the ready height."""
    t = np.asarray(times, float)
    n = len(t)
    th = np.full(n, math.radians(p["ready"]))
    i0 = np.zeros(n, int)
    i1 = np.zeros(n, int)
    w = np.ones(n)
    if not strikes:
        return th, i0, i1, w
    ts = np.array([s[0] for s in strikes])
    lift, ready, up = math.radians(p["lift"]), math.radians(p["ready"]), math.radians(p["up"])
    long_, prep, flift = float(p["long"]), float(p["prep"]), math.radians(p["fill_lift"])
    for j in range(n):
        x = t[j]
        k = int(np.searchsorted(ts, x, side="right")) - 1       # the last strike at or before x
        if k < 0:                                                 # before the first: a prep stroke from the ready height
            i0[j] = i1[j] = 0
            u = (x - (ts[0] - prep)) / prep
            th[j] = ready if u <= 0.0 else (1.0 - u) * ready + _stroke(u, lift * 0.75)
            continue
        if k == len(ts) - 1:                                      # after the last: a rebound to the ready height
            i0[j] = i1[j] = k
            th[j] = ready * float(_smooth((x - ts[k]) / 0.25))
            continue
        a, b = ts[k], ts[k + 1]
        i0[j], i1[j] = k, k + 1
        hold = next(((h0, h1) for h0, h1 in holds if a < h0 < b), None)
        if hold is not None:                                      # up ON the stop, still, then down onto the next hit
            h0, h1 = hold
            down = min(max(h1, h0 + 0.05), b - 0.12)
            if x <= h0:
                v = (x - a) / max(h0 - a, 1e-6)
                th[j] = up * float(_smooth(v)) ** 0.8
                w[j] = 0.0
            elif x <= down:
                th[j], w[j] = up, 0.0
            else:
                v = (x - down) / max(b - down, 1e-6)
                th[j] = up * (1.0 - v * v)
                w[j] = float(_smooth((v - 0.1) / 0.6))
            continue
        g = b - a
        v = (x - a) / g
        into = any(f0 - 1e-6 <= b <= f1 + 1e-6 for f0, f1 in fills)
        if into or (g <= long_ and any(f0 - 1e-6 <= a <= f1 + 1e-6 for f0, f1 in fills)):   # onto or off a fill's hit
            f = min(0.5 * g, FALL)
            go = a if g <= long_ else b - prep
            rise_ = math.sin(0.5 * math.pi * min(max((x - go) / f, 0.0), 1.0))
            fall = math.sin(0.5 * math.pi * min(max((b - x) / f, 0.0), 1.0))
            if g <= long_:
                th[j] = flift * rise_ * fall
                w[j] = float(_smooth((v - 0.12) / 0.62))
            elif x < go:
                th[j] = ready * float(_smooth((x - a) / 0.25))
                w[j] = float(_smooth((x - a - 0.25) / max(go - a - 0.25, 1e-6)))
            else:
                th[j] = (ready + (flift - ready) * rise_) * fall
                w[j] = 1.0
            continue
        if g <= long_:                                            # one stroke from hit to hit
            peak = lift * float(np.clip(g / BEAT, 0.42, 1.25))
            th[j] = _stroke(v, peak)
            w[j] = float(_smooth((v - 0.12) / 0.62))
        else:                                                     # off, wait at the ready height, a prep stroke down
            if x < a + 0.25:
                th[j] = ready * float(_smooth((x - a) / 0.25))
                w[j] = 0.0
            elif x < b - prep:
                th[j] = ready
                w[j] = float(_smooth((x - a - 0.25) / max(g - 0.25 - prep, 1e-6)))
            else:
                u = (x - (b - prep)) / prep
                th[j] = (1.0 - u) * ready + _stroke(u, lift * 0.75)
                w[j] = 1.0
    inside = np.zeros(n, bool)
    for a, b in wins:
        inside |= (t >= a - 0.6) & (t <= b + 0.6)
    th = np.where(inside, th, ready)
    return th, i0, i1, w


def foot_lift(times, kicks, holds, height=0.045, long_=0.9):
    """The kick foot's lift (metres) per time: down ON each kick, coming up off the pedal after it, up highest just
    before the next and dropping onto it; between kicks further apart than `long_` s it rests a third of the way up and
    lifts for the next over its last 0.25 s; still through the stops."""
    t = np.asarray(times, float)
    out = np.full(len(t), height / 3.0)
    if not len(kicks):
        return out
    ks = np.asarray(sorted(kicks), float)
    rest = height / 3.0
    for j, x in enumerate(t):
        k = int(np.searchsorted(ks, x, side="right")) - 1
        if k < 0 or k == len(ks) - 1:
            base = ks[0] if k < 0 else ks[-1]
            d = abs(x - base)
            out[j] = rest * float(_smooth(d / 0.25))
            continue
        a, b = ks[k], ks[k + 1]
        g = b - a
        v = (x - a) / g
        if g <= long_ and not any(a < h0 < b for h0, _h1 in holds):
            out[j] = height * min(1.0, g / BEAT) * math.sin(math.pi * v ** 1.5)
        elif x < b - 0.25:                                        # a long gap or a stop: resting on the board
            out[j] = rest * float(_smooth((x - a) / 0.25))
        else:
            u = (x - (b - 0.25)) / 0.25
            out[j] = (1.0 - u) * rest + height * math.sin(math.pi * u ** 1.5)
    return out


def hat_lift(times, opens, height=0.025, ease=HAT_EASE):
    """The hat foot's lift (metres) per time: `opens` [(from, to)] the windows the hat is open (the kit's `open`). The
    foot comes up `height` over the `ease` s before each window opens (the pedal let up as the open hit lands) and stays
    up through it, and comes down over the `ease` s before its end, ON it (the foot closing the hat on the chick)."""
    t = np.asarray(times, float)
    out = np.zeros(len(t))
    for a, b in opens:
        a, b = float(a), float(b)
        e = max(min(float(ease), 0.5 * (b - a)), 1e-6)
        up = _smooth((t - (a - e)) / e)
        down = 1.0 - _smooth((t - (b - e)) / e)
        out = np.maximum(out, height * np.where(t < b, np.minimum(up, down), 0.0))
    return out


def _rot(axis, ang):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _flat(v):
    h = np.array([v[0], v[1], 0.0])
    return h / max(float(np.linalg.norm(h)), 1e-9)


def bend_axis(grip, tip, goal_loc, goal_rot):
    """The unit axis the hand bends about at the wrist, in the frame of the points: its own crosswise axis, the stick's
    direction less its share along the hand (`goal_rot`'s Y, a bone's length), signed so that a turn by + about it
    lifts the tip. A stick lying along the hand bends about the horizontal square to it."""
    g0, t0 = np.asarray(grip, float), np.asarray(tip, float)
    a0 = (t0 - g0) / float(np.linalg.norm(t0 - g0))
    y = np.asarray(goal_rot, float)[:, 1]
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    k = a0 - float(a0 @ y) * y
    if float(np.linalg.norm(k)) < 0.2:
        k = np.cross(_flat(a0), [0.0, 0.0, 1.0])
    k = k / float(np.linalg.norm(k))
    return k if float(np.cross(k, t0 - np.asarray(goal_loc, float))[2]) >= 0.0 else -k


def stations(grip, tip, targets, drop, axis=None):
    """{target: (grip point, yaw)}: where a hand holds its stick to strike each target. The stick turns about the
    vertical from its rest heading to the heading from a point a stick's length behind the fist at rest (where the
    forearm swings it from) to the target, and pitches `drop` radians further down than at rest about `axis` (the
    hand's bend, `bend_axis`; default the horizontal square to the stick); the fist stands where that stick's tip is ON
    the target's point. A target at the rest tip keeps the rest heading."""
    g0, t0 = np.asarray(grip, float), np.asarray(tip, float)
    L = float(np.linalg.norm(t0 - g0))
    a0 = (t0 - g0) / L
    h0 = _flat(a0)
    k = np.cross(h0, [0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, float)
    pivot = g0 - L * h0
    out = {}
    for name, pt in targets.items():
        P = np.asarray(pt, float)
        d = _flat(P - pivot)
        yaw = math.atan2(h0[0] * d[1] - h0[1] * d[0], float(h0 @ d))
        a_hit = _rot([0.0, 0.0, 1.0], yaw) @ _rot(k, -drop) @ a0
        out[name] = (P - L * a_hit, yaw)
    return out


def goal_path(times, strikes, holds, wins, grip, tip, goal_loc, goal_rot, targets, p, fills=()):
    """The hand's IK goal per time in the kit's frame: (locations (n, 3), rotations (n, 3, 3), stick tips (n, 3)).
    `grip`, `tip`: the stick's grip and tip at rest (the pose's grip holds it there); `goal_loc`, `goal_rot`: the goal
    at rest (the wrist); `targets` {name: point}; `fills` the fills' runs (`assign`). The fist moves from station to
    station (`stations`) and the hand bends at the wrist by the lift (`lift_curve`) about its own crosswise axis
    (`bend_axis`), the wrist rising `rise` m with a full lift: the forearm stays where it is while the stick goes up."""
    g0, t0 = np.asarray(grip, float), np.asarray(tip, float)
    loc0, R0 = np.asarray(goal_loc, float), np.asarray(goal_rot, float)
    k = bend_axis(g0, t0, loc0, R0)
    drop = math.radians(p["drop"]) if strikes else 0.0
    st = stations(g0, t0, {n: targets[n] for n in {s[1] for s in strikes}} if strikes else {}, drop, k)
    th, i0, i1, w = lift_curve(times, strikes, holds, wins, p, fills)
    lift = math.radians(p["lift"])
    n = len(th)
    locs, rots, tips = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3))
    Rd, off, reach = _rot(k, -drop), loc0 - g0, t0 - loc0
    turns = {}                       # (turn about z, bend) -> the frame's products: the same bits as made again
    for j in range(n):
        if strikes:
            ga, ya = st[strikes[i0[j]][1]]
            gb, yb = st[strikes[i1[j]][1]]
        else:
            ga, ya, gb, yb = g0, 0.0, g0, 0.0
        G = (1.0 - w[j]) * ga + w[j] * gb
        az, ab = float((1.0 - w[j]) * ya + w[j] * yb), float(th[j]) - drop
        key = (az.hex(), ab.hex())
        if key not in turns:
            Rz = _rot([0.0, 0.0, 1.0], az)
            Rot = Rz @ _rot(k, ab)
            turns[key] = (Rz @ Rd @ off, Rot @ R0, Rot @ reach)
        A, RR, T = turns[key]
        W = G + A + np.array([0.0, 0.0, float(p["rise"]) * float(th[j]) / lift])
        locs[j] = W
        rots[j] = RR
        tips[j] = W + T
    return locs, rots, tips
