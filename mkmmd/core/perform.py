"""Performance curves (pure numpy; run in Blender and in the CLI): easing, followers, gaze event envelopes, blink
schedules, breathing / sway / nod, beat bob. Times are clip seconds unless a name says frames.

Reference numbers (people at rest, tracked in reference clips): blink ~0.157 s; blinks every ~3-6 s when talking or
looking around, 5-20 s apart when concentrating; breathing ~16 / min; head nod ~0.5 deg; torso sway ~0.4 deg."""
import math
import random

import numpy as np

from . import armreach as AR

BLINK_S = 0.157


def smooth(x):
    """Smoothstep on [0, 1], clamped (scalar or array)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def lowpass(arr, tau_frames):
    """Critically damped follow (two cascaded exponentials), forward in time, along axis 0."""
    arr = np.asarray(arr, float)
    if tau_frames <= 0:
        return arr.copy()
    a = 1.0 - math.exp(-1.0 / tau_frames)
    out = arr.copy()
    if not out.size:
        return out
    cols = out.reshape(len(out), -1)            # each column on its own (the same float64 operations, in order)
    for j in range(cols.shape[1]):
        x = cols[:, j].tolist()
        for _ in range(2):
            y = x[0]
            for i, v in enumerate(x):
                y = y + a * (v - y)
                x[i] = y
        cols[:, j] = x
    return out


def envelope(t, t_on, t_hold, t_back, rise, fall=None):
    """0 -> 1 -> 0: rises over `rise` s from t_on, holds until t_hold, returns by t_back (array or scalar t)."""
    fall = fall if fall is not None else max(t_back - t_hold, 1e-3)
    return smooth((np.asarray(t, float) - t_on) / max(rise, 1e-3)) * (1.0 - smooth((np.asarray(t, float) - t_hold) / fall))


def curves(keys):
    """`keys` as a list of curves: keys [[t, v], ...] are one curve, a list of such key lists several (a project's own
    `crouch` and the one a move adds to it, mkmmd.core.moves.join_legs); none for no keys."""
    if not keys:
        return []
    first = keys[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        return [list(c) for c in keys if c]
    return [list(keys)]


def _flow(keys):
    """One curve's keys, sorted, and the rate it passes each at (per second): zero at the first and the last key, at a key
    where it turns round and at the ends of a hold (two keys of one value); at a key it only passes on its way up or
    down, the rate that keeps it rising or falling all the way without overshooting a key (a monotone cubic's)."""
    ks = sorted((float(t), float(v)) for t, v in keys)
    t, v = np.array([k[0] for k in ks]), np.array([k[1] for k in ks])
    m = np.zeros(len(ks))
    h = np.diff(t)
    d = np.diff(v) / np.maximum(h, 1e-6)
    for k in range(1, len(ks) - 1):
        if h[k - 1] > 1e-6 and h[k] > 1e-6 and d[k - 1] * d[k] > 0.0:
            w1, w2 = 2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    return t, v, m


def eased_keys(ts, keys):
    """Values over time from keys [[t, v], ...]: eased from each stop to the next, held before the first key and after
    the last; zeros without keys. A key the curve only passes on its way (rising through it, or falling) is passed
    without stopping, so a lean keyed 2, 5, 9, 15 degrees is one lean with its pace set by the keys, not three pushes;
    it stops where it turns round and at both ends of a hold (two keys of one value), and never goes beyond a key
    (`_flow`). Two keys are a smoothstep. A list of such key lists (`curves`) is the sum of their curves."""
    ts = np.asarray(ts, float)
    cs = curves(keys)
    if not cs:
        return np.zeros(len(ts))
    if len(cs) > 1:
        return sum(eased_keys(ts, c) for c in cs)
    t, v, m = _flow(cs[0])
    out = np.full(len(ts), v[0])
    for k in range(len(t) - 1):
        on = ts >= t[k]
        h = max(t[k + 1] - t[k], 1e-6)
        u = np.clip((ts[on] - t[k]) / h, 0.0, 1.0)
        out[on] = ((2 * u ** 3 - 3 * u ** 2 + 1) * v[k] + (u ** 3 - 2 * u ** 2 + u) * h * m[k]
                   + (3 * u ** 2 - 2 * u ** 3) * v[k + 1] + (u ** 3 - u ** 2) * h * m[k + 1])
    return out


def lids_floor(ts, lids):
    """The lids' base lowering 0..1 over time from `lids`: a number (the same all through), or keys [[t, v], ...] eased
    as `eased_keys` eases them (heavy lids that sink in a doze and open at a start). Raises ValueError on a value
    outside 0..1."""
    keys = [[0.0, lids]] if isinstance(lids, (int, float)) and not isinstance(lids, bool) else lids
    try:
        vals = [float(v) for _, v in keys]
    except (TypeError, ValueError):
        raise ValueError(f"{lids!r}: a number 0..1, or keys [[t, value], ...]") from None
    if not vals or min(vals) < 0.0 or max(vals) > 1.0:
        raise ValueError(f"{lids!r}: the lids' lowering is 0 (open) to 1 (shut), a number or keys [[t, value], ...]")
    return eased_keys(ts, keys)


class GazeEvents:
    """Look-at events [(t_on, t_hold_end, t_back, target_index, rise_s)] over an idle target. weights(t) -> (E, F)."""

    def __init__(self, events):
        self.events = sorted(events, key=lambda e: e[0])

    def weights(self, ts):
        ts = np.asarray(ts, float)
        W = np.zeros((len(self.events), len(ts)))
        for i, (t_on, t_hold, t_back, _tgt, rise) in enumerate(self.events):
            W[i] = envelope(ts, t_on, t_hold, t_back, rise)
        total = W.sum(0)
        over = total > 1.0
        W[:, over] /= total[over]
        return W


def glance_weights(ts, glances):
    """(G, F) weights of eye-only glances [(t_on, dur, rise, fall)]: a smooth rise over `rise` s from t_on, held for `dur`
    s, a smooth fall over `fall` s. Where glances overlap their weights are scaled to add up to one."""
    ts = np.asarray(ts, float)
    W = np.zeros((len(glances), len(ts)))
    for i, (t_on, dur, rise, fall) in enumerate(glances):
        W[i] = envelope(ts, t_on, t_on + dur, t_on + dur + fall, rise, fall)
    total = W.sum(0)
    over = total > 1.0
    W[:, over] /= total[over]
    return W


def blink_schedule(t0, t1, per_min=15.0, seed=0, extra=(), avoid=(), min_gap=1.2, jitter=0.45, dur=BLINK_S):
    """[(t, duration)] between t0 and t1: `extra` blinks (t, dur) at chosen moments (gaze shifts, startles), then
    natural blinks `dur` s long with mean interval 60/per_min s (+- jitter share), at least min_gap s from any other,
    never inside an `avoid` interval (t_a, t_b)."""
    rnd = random.Random(seed)
    out = [(float(t), float(d)) for t, d in extra]
    mean = 60.0 / max(per_min, 1e-3)
    t = t0 - rnd.uniform(0, mean)
    while t < t1:
        t += mean * rnd.uniform(1.0 - jitter, 1.0 + jitter)
        if t < t0 or t > t1:
            continue
        if any(abs(t - b) < min_gap for b, _ in out) or any(a <= t <= b for a, b in avoid):
            continue
        out.append((t, dur))
    return sorted(out)


def blink_curve(ts, blinks):
    """Lid closure 0..1 per time for a blink list (fast close, short hold, slower open)."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for bt, d in blinks:
        u = (ts - bt) / d
        m = (u >= -0.01) & (u <= 1.0)
        if not m.any():
            continue
        uu = u[m]
        v = np.where(uu < 0.4, smooth(uu / 0.4), np.where(uu < 0.55, 1.0, 1.0 - smooth((uu - 0.55) / 0.45)))
        out[m] = np.maximum(out[m], v)
    return out


def breathing(ts, per_min=16.5, deg=0.6, phase=0.0):
    """Chest pitch (rad) for breathing."""
    return math.radians(deg) * np.sin(2 * math.pi * np.asarray(ts, float) * per_min / 60.0 + phase)


def sway(ts, period=2.5, deg=0.37, phase=0.8):
    return math.radians(deg) * np.sin(2 * math.pi * np.asarray(ts, float) / period + phase)


def rock(ts, period=4.0, deg=3.0, phase=0.0):
    """Slow sideways rock (rad, + toward the model's left): `deg` * sin(2 pi t / `period` + `phase`) of clip time, so it is
    the same sway at whatever time a clip is cut (keyed tilts only cover their own span)."""
    return math.radians(deg) * np.sin(2 * math.pi * np.asarray(ts, float) / period + phase)


def beat_pulse(ts, beats, attack=0.06, decay=0.22, accent=None):
    """A pulse on each beat (0..1 times the beat's `accent` weight): a quick rise ending on the beat, an exponential fall
    after it. Overlapping pulses take the larger."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for i, b in enumerate(beats):
        a = 1.0 if accent is None else float(accent[i])
        u = ts - b
        m = (u > -attack) & (u < decay * 4)
        if not m.any():
            continue
        uu = u[m]
        shape = smooth((uu + attack) / attack) * np.exp(-np.maximum(uu, 0.0) / decay)
        out[m] = np.maximum(out[m], a * shape)
    return out


def beat_bob(ts, beats, deg=1.5, attack=0.06, decay=0.22, accent=None):
    """Head nod (rad) on the beats: a quick dip after each beat, easing back; accent (per beat weight) scales it."""
    return math.radians(deg) * beat_pulse(ts, beats, attack, decay, accent)


# ---------------------------------------------------------------- groove
GROOVE = {"every": 2, "shift": 0.03, "dip": 0.018, "light": 0.6, "soft": 8.0, "roll": 4.0, "yaw": 3.0, "still": 0.8,
          "heel": 7.0, "lean": 1.0, "nod": 1.5, "vary": 0.25, "first": "L", "seed": 1, "ease": 0.4, "downbeat_accent": 1.3}
GROOVE_KEYS = tuple(GROOVE) + ("from", "to", "timeline", "beats")
GROOVE_XFER = (0.45, 0.3, 0.9)        # a change of the standing leg takes this share of the time to the next change, and
                                      # no less / no more than these seconds: a slow sway is a slow change of leg
GROOVE_ZETA = 0.62        # the weight's damping: under 1, so it runs a little past the leg and settles back
GROOVE_LAGS = (0.03, 0.06, 0.11)      # s: the pelvis turns, the chest answers, the head follows: each a little later
GROOVE_KNEE = (0.42, 0.3, 0.42)       # the knees give over this share of the time since the last beat (at most [1] s) and
                                      # come back up over the rest of the time to the next (at most [2] s)
GROOVE_POP = 0.15         # the hip goes this share further out over the standing leg as its knee gives


def _spring(ts, times, values, omega, zeta):
    """A damped spring following a target that steps to `values[k]` at `times[k]` (0 before the first), at the times
    `ts` (ascending): x'' = omega^2 (target - x) - 2 zeta omega x', integrated on a 4 ms step."""
    ts = np.asarray(ts, float)
    h = 0.004
    grid = np.arange(ts[0] - 2.0, ts[-1] + h, h)
    target = np.zeros(len(grid))
    for t, v in zip(times, values):
        target[grid >= t] = v
    x, v, out = 0.0, 0.0, np.empty(len(grid))
    for i, g in enumerate(target):                              # semi-implicit Euler: stable at this step
        v += h * (omega * omega * (g - x) - 2.0 * zeta * omega * v)
        x += h * v
        out[i] = x
    return np.interp(ts, grid, out)


def _wander(ts, rng, n=3):
    """A slow wander in about -1..1: a few sines of 5 to 11 s with random phases (posture never holds still)."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for _ in range(n):
        out += np.sin(2.0 * np.pi * ts / rng.uniform(5.0, 11.0) + rng.uniform(0.0, 2.0 * np.pi))
    return out / n * 1.6


def _knee_wave(ts, beats, amps):
    """The beat in the knees over `ts`: `amps[k]` on beat k, where they are bent the most, and 0 where the legs are as
    straight as they get, between two beats. A body let down onto each beat and coming back up the way a weight on a
    spring does, a little faster down than up (GROOVE_KNEE), with no corner in it and never above where she stands;
    beats far apart leave her standing in between."""
    share, fall_max, rise_max = GROOVE_KNEE
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for k, (b, a) in enumerate(zip(beats, amps)):
        fall = min(share * (b - beats[k - 1]), fall_max) if k else fall_max
        rise = min((1.0 - share) * (beats[k + 1] - b), rise_max) if k + 1 < len(beats) else rise_max
        x = ts - b
        for m, span in (((x > -fall) & (x <= 0.0), fall), ((x > 0.0) & (x < rise), rise)):
            out[m] = np.maximum(out[m], a * (0.5 + 0.5 * np.cos(np.pi * x[m] / span)))
    return out


def leg_reach(hip, knee, ankle, steps=301):
    """(bends, reach): how far a leg's ankle is from its hip (`reach`, (N,) m, falling) with its knee bent by `bends`
    ((N,) rad, 0 to 150 degrees) from the rest pose it was modelled in, the knee a hinge about the skeleton's left axis
    (x); `hip`, `knee`, `ankle` are the rest joints (armature axes). A leg modelled a little knock-kneed or bent is at
    its longest as modelled: an IK knee only bends from there, so that, and not thigh + shin, is what the leg reaches."""
    hip, knee, ankle = (np.asarray(v, float) for v in (hip, knee, ankle))
    bends = np.radians(np.linspace(0.0, 150.0, steps))
    shin = ankle - knee
    best = None
    for way in (1.0, -1.0):                                      # the way that shortens the leg is the knee's
        c, s = np.cos(bends), way * np.sin(bends)
        turned = np.stack([np.full(steps, shin[0]), c * shin[1] - s * shin[2], s * shin[1] + c * shin[2]], 1)
        d = np.linalg.norm(knee + turned - hip, axis=1)
        if best is None or d[steps // 10] < best[steps // 10]:
            best = d
    return bends, np.minimum.accumulate(best)


def groove(ts, beats, accent=None, spine=0.5, **table):
    """A standing body in time with the music, as a person stands in it and not as a buoy bobs: ONE motion of the weight
    from one foot to the other, with the beat in the knees, in place of a sway and a bounce laid over each other.

    The weight changes foot every `every` beats (2: on 1 and 3; on the accented beats where `accent` marks any), `first`
    the first foot it goes to. It is a sprung mass: it sets off before the beat, arrives on it, runs a little past the
    leg and settles (`_spring`), over a time that goes with the sway's own (GROOVE_XFER: a slow sway changes leg slowly),
    each change a little different in reach and timing (`vary`, drawn from `seed`). Everything else hangs on that one
    curve w (-1: all on her right foot, +1: all on her left), each part of her a little later than the one below it
    (GROOVE_LAGS):

      side   the hips go `shift` m toward the standing leg
      roll   the pelvis tilts: the standing hip up, the free one dropped (`roll` degrees)
      yaw    and turns: the free hip comes forward (`yaw` degrees)
      tilt   the chest leans back the other way, the share `still` of what would keep her head where it was (a singer
             at a mic: her hips move under a head that hardly does); `spine` is the height of her head over her hips
      turn   the shoulders turn a little against the pelvis
      head_tilt  the head rights itself, late
      heel   the free foot's heel comes off the floor (`heel` degrees about its toes) as the weight leaves it, and a
             little more each time the standing knee gives: the free knee goes soft
    On every beat (weighted by `accent`, per beat) the knees give: the hips are let down `dip` m onto the beat and come
    back up before the next (`_knee_wave`: a wave under where she stands, not a pulse), in full on the beats her weight
    lands on and the share `light` of it on the others; the hip goes a little further out with it (GROOVE_POP), the chest
    curls `lean` degrees and the head nods `nod` degrees after it. Under it all her posture wanders slowly. Her knees
    are never locked while she grooves: `soft` is the least bend (degrees) of the straighter one, which the build keeps
    by lowering her hips (it has her legs). `from`, `to` (clip seconds) window it, eased over `ease` s. Returns {"w",
    "side", "dip" (m, >= 0), "roll", "yaw", "tilt", "turn", "lean", "nod", "head_tilt" (rad, the build's signs: roll +
    drops her left hip, yaw / turn / tilt + toward her left, lean / nod + forward), "heel": {"L", "R"} (rad), "soft"
    (rad), "win" (0..1: how much of her is in it)} over `ts`."""
    p = {**GROOVE, **{k: v for k, v in table.items() if v is not None}}
    ts = np.asarray(ts, float)
    beats = np.asarray(sorted(float(b) for b in beats), float)
    acc = np.ones(len(beats)) if accent is None else np.asarray(accent, float)
    lo, hi = float(p.get("from", -1e9)), float(p.get("to", 1e9))
    ease = max(float(p["ease"]), 1e-3)
    win = smooth((ts - lo) / ease + 1.0) * smooth((hi - ts) / ease + 1.0)
    inside = (beats >= lo - 1e-6) & (beats <= hi + 1e-6)
    beats, acc = beats[inside], acc[inside]
    rng = np.random.default_rng([int(p["seed"]), 4099])
    vary = float(p["vary"])
    every = max(int(p["every"]), 1)
    zero = np.zeros(len(ts))
    if not len(beats):
        return {"w": zero, "side": zero, "dip": zero, "roll": zero, "yaw": zero, "tilt": zero, "turn": zero, "lean": zero,
                "nod": zero, "head_tilt": zero, "heel": {"L": zero, "R": zero}, "soft": zero, "win": zero}
    # ---- the weight: a sprung change of leg, landing on every `every`-th beat (the accented ones, where there are any)
    first = int(np.argmax([acc[o::every].mean() for o in range(min(every, len(beats)))]))
    change = beats[first::every]
    gap = float(np.median(np.diff(change))) if len(change) > 1 else 1.0
    share, x_lo, x_hi = GROOVE_XFER
    xfer = min(max(share * gap, x_lo), x_hi, 0.8 * gap)
    omega = 3.2 / xfer                                          # at the leg about 0.9 xfer after it sets off
    sign = 1.0 if p["first"] == "L" else -1.0
    values = [sign * (-1.0) ** k * (1.0 + vary * rng.uniform(-0.3, 0.3)) for k in range(len(change))]
    starts = [t - 0.95 * xfer + vary * rng.uniform(-0.04, 0.04) for t in change]     # on the leg by the beat
    w_of = lambda lag: _spring(ts - lag, starts, values, omega, GROOVE_ZETA)      # noqa: E731
    w = w_of(0.0)
    w_pelvis, w_chest, w_head = (w_of(lag) for lag in GROOVE_LAGS)
    # ---- the beat in the knees: let down onto each beat and back up, deepest where the weight lands
    landing = np.zeros(len(beats), bool)
    landing[first::every] = True
    amps = acc * (1.0 + vary * rng.uniform(-0.4, 0.4, len(beats))) * np.where(landing, 1.0, float(p["light"]))
    k_hips, k_chest, k_head = (_knee_wave(ts - lag, beats, amps) for lag in (0.0, 0.045, 0.10))
    pop = 1.0 + GROOVE_POP * np.minimum(k_hips, 1.5)            # the hip pushed out as the knee under it gives
    drift_side, drift_turn = _wander(ts, rng), _wander(ts, rng)
    shift = float(p["shift"])
    side = shift * (w * pop + 0.3 * vary * drift_side)          # her stance wanders a little under the sway
    tilt = -float(p["still"]) * np.arctan2(shift * w_chest, max(float(spine), 0.1))
    yaw = math.radians(float(p["yaw"])) * w_pelvis
    heel = math.radians(float(p["heel"])) * (0.75 + 0.5 * np.minimum(k_hips, 1.0))
    out = {"w": w, "side": side, "dip": float(p["dip"]) * k_hips,
           "roll": -math.radians(float(p["roll"])) * w_pelvis * pop, "yaw": yaw,
           "tilt": tilt,
           "turn": -0.4 * math.radians(float(p["yaw"])) * w_chest + math.radians(3.2 * vary) * drift_turn,
           "lean": math.radians(float(p["lean"])) * k_chest, "nod": math.radians(float(p["nod"])) * k_head,
           "head_tilt": 0.9 * float(p["still"]) * np.arctan2(shift * w_head, max(float(spine), 0.1)),
           "heel": {"L": heel * smooth((-w - 0.25) / 0.6), "R": heel * smooth((w - 0.25) / 0.6)},
           "soft": np.full(len(ts), math.radians(float(p["soft"]))), "win": np.ones(len(ts))}
    return {k: ({s: a * win for s, a in v.items()} if isinstance(v, dict) else v * win) for k, v in out.items()}


def tap(ts, beats, lift=0.16, accent=None):
    """A finger tap landing on each beat (0..1 times the beat's `accent` weight): the finger rises over the first 55 % of
    the `lift` seconds before the beat and falls, faster and faster, onto it (the strike is the fastest moment, on the
    beat); it rests from the beat to the next rise. Overlapping taps take the larger."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    lift = float(lift)
    up = 0.55 * lift
    down = lift - up
    for i, b in enumerate(beats):
        a = 1.0 if accent is None else float(accent[i])
        u = ts - (float(b) - lift)
        m = (u > 0.0) & (u < lift)
        if not m.any():
            continue
        uu = u[m]
        shape = np.where(uu < up, smooth(uu / up), 1.0 - ((uu - up) / down) ** 2)
        out[m] = np.maximum(out[m], a * shape)
    return out


def startles(ts, times, deg=4.5, tau=0.35):
    """Backward jolt (rad) at given times: fast rise, exponential settle."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    for s in times:
        m = ts >= s - 0.06
        out[m] += np.exp(-np.maximum(ts[m] - s, 0.0) / tau) * smooth((ts[m] - s) / 0.06 + 1.0)
    return math.radians(deg) * out


SQUASH = {"depth": 0.1, "stretch": 0.05, "attack": 0.04, "rebound": 0.14}
SQUASH_KEYS = ("lane", "min_db", "every", "from", "to", "hits") + tuple(SQUASH)


def squash(ts, hits, depth=0.1, stretch=0.05, attack=0.04, rebound=0.14):
    """A cartoon squash and stretch of a whole body on each of `hits` (clip seconds): (F,) the scale of its height over
    `ts`, 1 at rest (the body keeps its volume: its width and depth scale by 1 / sqrt of it). Over `attack` s it squashes
    to 1 - `depth` on the hit, then springs back up past 1 to 1 + `stretch` `rebound` s after the hit and settles: a
    damped spring let go at rest at the squash (`depth` e^-u/tau (cos wu + sin wu / (w tau)), w = pi / rebound, tau =
    rebound / ln(depth / stretch)). The hits' springs add up where they overlap."""
    ts = np.asarray(ts, float)
    depth, stretch, attack, rebound = float(depth), float(stretch), float(attack), float(rebound)
    if not 0.0 < depth < 0.6 or not 0.0 < stretch < depth or attack <= 0.0 or rebound <= 0.0:
        raise ValueError("depth within 0..0.6, stretch above 0 and under depth, attack and rebound above 0")
    w = math.pi / rebound
    tau = rebound / math.log(depth / stretch)
    out = np.zeros(len(ts))
    for h in hits:
        u = ts - float(h)
        before = (u > -attack) & (u < 0.0)
        out[before] -= depth * smooth((u[before] + attack) / attack)
        after = (u >= 0.0) & (u < 8.0 * tau)
        ua = u[after]
        out[after] -= depth * np.exp(-ua / tau) * (np.cos(w * ua) + np.sin(w * ua) / (w * tau))
    return 1.0 + out


def drift(n, seed=11, tau_frames=40, scale=(0.02, 0.01, 0.015)):
    """Slow random wander (n, 3) (m) for gaze targets: attention is never perfectly still."""
    rng = np.random.default_rng(seed)
    return lowpass(rng.normal(0, 1, (n, 3)), tau_frames) * np.asarray(scale)


def keys_from_points(points, fps, frame0):
    """[(t, v)] -> [(frame, v)]."""
    return [(frame0 + t * fps, v) for t, v in points]


HEAD_LIMITS = {"yaw": 75.0, "up": 35.0, "down": 45.0}      # deg: head + neck together, comfortable human range


def yaw_elevation(f, u, d):
    """Angles (rad) that take the head's forward f (unit, perpendicular to its up u) to look along d: yaw about u
    (positive toward u x f, the character's left for a -Y facing, Z up model) and elevation above the plane normal to
    u (positive up)."""
    f, u, d = (np.asarray(v, float) for v in (f, u, d))
    d = d / (np.linalg.norm(d) + 1e-12)
    dh = d - d.dot(u) * u
    yaw = math.atan2(float(np.cross(f, dh).dot(u)), float(f.dot(dh))) if np.linalg.norm(dh) > 1e-9 else 0.0
    elev = math.asin(float(np.clip(d.dot(u), -1.0, 1.0)))
    return yaw, elev


def clamp_look(f, u, d, share, limits=None):
    """Where the head should aim for a look along d: None when `share` of the turn from its forward f (unit,
    perpendicular to its up u) stays inside the head's range {yaw, up, down} (deg; defaults HEAD_LIMITS), so the
    look is used as it is; otherwise the unit direction with yaw and elevation clipped so that it does. The head
    still turns by the minimal rotation toward it; the eyes take what is left, up to their own maximum."""
    if share <= 0:
        return None
    lim = dict(HEAD_LIMITS, **(limits or {}))
    yaw, elev = yaw_elevation(f, u, d)
    y_max = math.radians(lim["yaw"]) / share
    e_lo, e_hi = -math.radians(lim["down"]) / share, math.radians(lim["up"]) / share
    if abs(yaw) <= y_max and e_lo <= elev <= e_hi:
        return None
    y, e = float(np.clip(yaw, -y_max, y_max)), float(np.clip(elev, e_lo, e_hi))
    f, u = np.asarray(f, float), np.asarray(u, float)
    out = math.cos(e) * (math.cos(y) * f + math.sin(y) * np.cross(u, f)) + math.sin(e) * u
    return tuple(out / np.linalg.norm(out))


def look_may_clamp(f, u, d, share, limits=None, margin=1e-6):
    """Over frames (f, u, d (F, 3), share (F,)): False where `clamp_look` surely returns None (the look inside the
    head's range by more than `margin` rad), so only the other frames need it (its exact per-frame answer)."""
    f, u, d, share = (np.asarray(v, float) for v in (f, u, d, share))
    lim = dict(HEAD_LIMITS, **(limits or {}))
    d = d / (np.sqrt((d * d).sum(-1)) + 1e-12)[:, None]
    du = (d * u).sum(-1)
    dh = d - du[:, None] * u
    yaw = np.arctan2((np.cross(f, dh) * u).sum(-1), (f * dh).sum(-1))
    pole = np.sqrt((dh * dh).sum(-1)) < 1e-3                     # straight along u: left to clamp_look itself
    elev = np.arcsin(np.clip(du, -1.0, 1.0))
    s = np.where(share > 0, share, 1.0)
    y_max = math.radians(lim["yaw"]) / s
    e_lo, e_hi = -math.radians(lim["down"]) / s, math.radians(lim["up"]) / s
    inside = (np.abs(yaw) <= y_max - margin) & (elev >= e_lo + margin) & (elev <= e_hi - margin) & ~pole
    return (share > 0) & ~inside


# ------------------------------------------------------------------------------ the whole body: turning round, airborne
TURN_LEAD = 0.05                 # s: the chest turns this far ahead of the hips, and unwinds as they arrive ...
CHEST_MAX = math.radians(30.0)   # ... by at most about this much (the spine's twist)
TURN_LIFT = 0.045                # m: a stepping foot's lift halfway through its step
TURN_DIP = 0.02                  # m: the hips sink this much while the feet step (the knees give)
TURN_STEPS = ((0.0, 0.58), (0.42, 1.0))     # shares of a turn's span: the first foot's step, then the other's ...
ROLL = 0.15                      # ... each rolling off and setting down, unmoved, over this share of its step: one foot
#                                  is always down, and a foot down never slides
TWIST_MAX = math.radians(35.0)   # a foot turns at most this far from the hips: farther, it swivels on its ankle
TURN_KEYS = ("t", "deg", "dur", "first", "lift", "dip", "move")
AIR = {"tuck": 0.24, "back": 0.10, "first": "L", "share": 0.7, "lag": 0.06, "rise": 0.14, "extend": 0.22, "point": 30.0}
AIR_KEYS = ("from", "to") + tuple(AIR) + ("kicks",)
KICKS = {"knee": 10.0, "hip": 2.0, "foot": 15.0, "period": 3.0, "every": 0, "wander": 0.3, "seed": 0, "ease": 1.0}
KICKS_KEYS = tuple(KICKS) + ("beats", "timeline")
KICK_HIP_LEAD = 0.15             # cycles: a kicking thigh swings ahead of its knee (a wave down the leg, not a piston) ...
KICK_FOOT_LAG = 0.1              # ... and the foot points after the knee has straightened, trailing it
KICK_DRIFT = 0.2                 # cycles per unit of `wander`: how far the legs drift from taking turns exactly
WANDER_MAX = 0.6                 # more, and a leg drifting from its turn could kick backward for a moment
KICK_KNEE_MIN = math.radians(5.0)   # the straightest a kicking knee gets: from a straight tuck the kicks bend it first
WOBBLE = ((1.618, 0.5), (2.718, 0.3), (4.236, 0.2))   # (period in leg cycles, weight): the wander's slow sines
SPIN = {"spot": True, "windup": 20.0, "overshoot": 8.0, "twist": 35.0, "neck": 70.0, "whip": 0.3, "lift": 0.1}
SPIN_KEYS = ("from", "to", "deg", "foot") + tuple(SPIN)
SPIN_TWIST_MAX = 50.0            # deg: the most `twist` may be (a spine twists 60 at most: joint_limits' spine_twist) ...
SPIN_NECK_MAX = 80.0             # ... and `neck` (85: its neck_twist; the gaze's head_limits yaw, 75, clips it first)
SPIN_LAG = 0.12                  # s: the hips trail the chest by this much (at most 8 % of the spin)
SPIN_EASE = (0.45, 0.2)          # s, share of the spin: the wind-up and the settle back each take the shorter of these
SPIN_WHIP = 0.25                 # the head's whip takes at most this share of the turn
SPIN_SOFT = math.radians(20.0)   # the head eases into the end of the neck's range, and onto a spot, over this much
SPIN_OWN = 0.25                  # s: a spin takes the head from the gaze over this much before it and gives it back after
SPIN_LIFT = 0.15                 # s: on the ground the other foot lifts off, and the heel, over this much as the hips go
SPIN_LAND = 0.2                  # s: and they come down over the last this much, once the body has settled
RELEVE = math.radians(20.0)      # on the ground the foot turned on rises onto its toes: the heel this far up
SPIN_TUCK = 0.5                  # the other foot comes this share of the way in toward the one turned on
EYE_LEAD = 0.07                  # s: the eyes lead the head, as they lead a gaze
ALOFT = 0.02                     # m: a body `rise` lifts more than this is off the ground


def aloft(ts, air=None, rise=None):
    """Where the body is off the ground, (F,) bools over `ts`: inside an `air` span (a table {from, to} or a list of them)
    or lifted more than ALOFT by the `rise` keys."""
    ts = np.asarray(ts, float)
    up = np.zeros(len(ts), bool)
    for sp in air if isinstance(air, list) else [air] if air else []:
        if isinstance(sp, dict) and "from" in sp and "to" in sp:
            up |= (ts >= float(sp["from"])) & (ts <= float(sp["to"]))
    if rise:
        up |= eased_keys(ts, rise) > ALOFT
    return up


def eased_rate(ts, keys):
    """The rate of `eased_keys` (per second): zero before the first key, after the last and at every stop."""
    ts = np.asarray(ts, float)
    out = np.zeros(len(ts))
    t, v, m = _flow(keys)
    for k in range(len(t) - 1):
        on = (ts >= t[k]) & (ts < t[k + 1])
        h = max(t[k + 1] - t[k], 1e-6)
        u = (ts[on] - t[k]) / h
        out[on] = ((6 * u ** 2 - 6 * u) * (v[k] - v[k + 1]) / h + (3 * u ** 2 - 4 * u + 1) * m[k]
                   + (3 * u ** 2 - 2 * u) * m[k + 1])
    return out


def _smax(a, b, k):
    """The larger of a and b, eased over a band k wide where they meet (exact outside it, never below either)."""
    return np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0.0) ** 2 / (4.0 * k)


def _smin(a, b, k):
    return -_smax(-a, -b, k)


def spin_curves(ts, sp, ground=False, where="spin"):
    """One spin {from, to, deg, spot, windup, overshoot, twist, neck, whip} (defaults SPIN) of a dancer, not of a figure
    on a turntable: the turns of her hips, chest, head and eyes about the vertical, relative to where she faced before it,
    rad, + toward her left. From `from` she winds up `windup` degrees the other way, turns `deg` and `overshoot` degrees
    past it, and settles back by `to` (by SPIN_LAND earlier on the `ground`, so the feet come down on a body at rest),
    each eased (SPIN_EASE); the chest leads and the hips trail it by SPIN_LAG, so the spine twists with the speed, by
    `twist` degrees at most. With `spot` the head holds where she faced (a dancer's spot: the camera in front of her) while
    the neck lets it, `neck` degrees at most, then whips round in `whip` s (SPIN_WHIP of the turn at most) ahead of the
    chest, as far ahead as the neck lets it, onto the next spot (every full turn, then where she ends facing) and holds
    it as the chest comes round under it; without, it leads the chest by the speed, `neck` at most. The eyes lead the
    head by EYE_LEAD. Returns {"hips", "chest", "head", "eye": (F,) rad, "phases": {"windup", "turn", "settle": the
    hips' (t, t), "whips": [t, ...], "land": t}}. Raises ValueError for a bad spin."""
    ts = np.asarray(ts, float)
    t0, t1 = _spin_span(sp, where)
    c = dict(SPIN, **{k: v for k, v in sp.items() if k in SPIN})
    deg = float(sp["deg"])
    windup, over, twist, neck, whip = (float(c[k]) for k in ("windup", "overshoot", "twist", "neck", "whip"))
    if not isinstance(c["spot"], bool):
        raise ValueError(f"{where}: spot is true or false, not {c['spot']!r}")
    if deg == 0 or windup < 0 or over < 0 or whip <= 0 or not 0 < twist <= SPIN_TWIST_MAX or not 0 < neck <= SPIN_NECK_MAX:
        raise ValueError(f"{where}: deg not 0, windup and overshoot not negative, whip positive, twist within "
                         f"0..{SPIN_TWIST_MAX:g} and neck within 0..{SPIN_NECK_MAX:g} degrees")
    lag = min(SPIN_LAG, 0.08 * (t1 - t0))
    end = t1 - lag - (SPIN_LAND if ground else 0.0)              # the chest has settled; the hips a lag later
    ease = min(SPIN_EASE[0], SPIN_EASE[1] * (end - t0))
    up, back = (ease if windup else 0.0), (ease if over else 0.0)
    if end - t0 - up - back < 0.2:
        raise ValueError(f"{where}: {t1 - t0:g} s is too short a spin (from before to, the turn itself 0.2 s at least)")
    whip = min(whip, SPIN_WHIP * (end - t0 - up - back))
    sign, D = math.copysign(1.0, deg), math.radians(abs(deg))
    keys = [(t0, 0.0)] + ([(t0 + up, -math.radians(windup))] if up else []) + [(end - back, D + math.radians(over))]
    keys += [(end, D)] if back else []
    T, N = math.radians(twist), math.radians(neck)

    def chest(t):
        return eased_keys(t - lag, keys) + T * np.tanh((eased_keys(t, keys) - eased_keys(t - lag, keys)) / T)

    spots = [2.0 * math.pi * k for k in range(int(math.floor(D / (2.0 * math.pi) + 1e-9)) + 1)]
    spots += [D] if D - spots[-1] > 1e-6 else []
    whips, after = [], t0
    if c["spot"]:
        tf = np.arange(t0, t1, 0.002)
        cf = chest(tf)
        for k in range(len(spots) - 1):                          # the head whips as the neck runs out of turn
            hold = min(N - 0.5 * SPIN_SOFT, 0.5 * (spots[k + 1] - spots[k]))
            past = np.nonzero((cf - spots[k] >= hold) & (tf >= after))[0]
            whips.append(float(tf[past[0]]) if len(past) else max(after, end - back - whip))
            after = whips[-1] + whip

    def head(t):
        ch = chest(t)
        if not c["spot"]:
            return ch + N * np.tanh(lag * eased_rate(t, keys) / N)

        def on(s):                                               # the spot, as far as the neck lets the head hold it
            return _smin(_smax(np.full(len(t), s), ch - N, SPIN_SOFT), ch + N, SPIN_SOFT)
        out = on(spots[0])
        for k, tw in enumerate(whips):
            out = out + smooth((t - tw) / whip) * (on(spots[k + 1]) - on(spots[k]))
        return out

    return {"hips": sign * eased_keys(ts - lag, keys), "chest": sign * chest(ts), "head": sign * head(ts),
            "eye": sign * head(ts + EYE_LEAD),
            "phases": {"windup": (t0 + lag, t0 + lag + up), "turn": (t0 + lag + up, end + lag - back),
                       "settle": (end + lag - back, end + lag), "whips": whips, "land": t1 - SPIN_LAND}}


def turn_dur(deg):
    """Seconds a brisk turn on the spot takes: 0.2 s and 0.11 s per 100 degrees (145 degrees: 0.36 s)."""
    return 0.2 + 0.0011 * abs(float(deg))


def _side(v, where):
    if v not in ("L", "R"):
        raise ValueError(f"{where}: \"L\" or \"R\", not {v!r}")
    return v


def _rot(ang, v):
    """Floor vectors v (2,) or (k, 2) turned by `ang` (rad or (k,) rad, + toward the left: x left, y behind)."""
    c, s, v = np.cos(ang), np.sin(ang), np.asarray(v, float)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def turn_plan(ts, turns, feet, spins=(), aloft=None, toes=None, legs=None):
    """Turning round as a person does, not as a statue on a turntable: stepping round on the spot (`turns`) and spinning
    (`spins`), one after the other in time order. `turns` [{t, deg, dur, first, lift, dip, move}]: from `t` the body
    turns `deg` degrees toward its left (negative: its right) over `dur` seconds (default `turn_dur`), and travels `move`
    [x, y] metres meanwhile (in the character's frame before its first turn: x its left, y behind). The chest leads the
    hips by TURN_LEAD (at most about CHEST_MAX ahead) and unwinds as they arrive; the foot `first` steps over the first
    TURN_STEPS share of the span and the other foot over the second (by default the order that keeps the feet further
    apart: turning about a point in front of the ankles or behind them, one order sets a foot down where the other still
    stands), each rolling off and setting down over ROLL of its step and lifted `lift` metres (TURN_LIFT) between, set
    down where the turned (and moved) stance puts it; a foot never turns more than TWIST_MAX from the hips (planted, it
    swivels on its ankle); the hips sink `dip` metres (TURN_DIP) meanwhile. `feet` {side: (x, y)} are the ankles' floor
    positions relative to the point the body turns about, in that frame.
    `spins` [{from, to, deg, spot, windup, overshoot, twist, neck, whip, foot, lift}] turn the hips, chest, head and eyes
    as `spin_curves` does. One all in the air (`aloft`, (F,) bools: where the body is off the ground) turns about the
    point turned about, the legs going round with the hips. One on the ground turns about the toe point of the foot `foot`
    (default the side it turns toward), `toes` {side: (x, y, up)} its floor offset from the ankle in that frame and the
    ankle's height over it (without, about the ankle): the weight goes over that foot as she winds up, the other foot
    stays down until the hips set off and then lifts `lift` m (SPIN["lift"]), drawn SPIN_TUCK of the way in and under the
    hips, while the foot turned on rises onto its toes, the heel RELEVE up about them (the body rising with it and the
    hips coming over them, sinking as far as `legs` {side: {"hip": the hip joint from the ankle as she stands}} need for
    that leg to stay no straighter than it stands), and turns on them with the hips; both come down where the turned
    stance puts them over the last SPIN_LAND s, the body at rest.
    Returns {"yaw": the hips' turn (F,) rad, "shift": the point's travel (F, 2) m, "chest": the chest's lead on top of the
    turn (F,) rad, "dip": (F,) m, "feet": {side: (F, 2) floor positions}, "lift": {side: (F,) m}, "foot_yaw": {side:
    (F,) rad}, "pitch": {side: (F,) the heel's lift about the toe point, rad}, "hips": the hips' shift (F, 2) m (x its
    left, y behind), "look", "eye": the head's and the eyes' turn from the hips (F,) rad, "own": how much a spin has the
    head (F,) 0..1, "gap": the least distance between the ankles during the step turns, m (inf with one foot), "spins": [a
    report per spin]}, positions and foot yaws in that frame. Raises ValueError for a bad or overlapping turn."""
    ts = np.asarray(ts, float)
    n = len(ts)
    out = {"yaw": np.zeros(n), "shift": np.zeros((n, 2)), "chest": np.zeros(n), "dip": np.zeros(n), "feet": {}, "lift": {},
           "foot_yaw": {}, "pitch": {}, "hips": np.zeros((n, 2)), "look": np.zeros(n), "eye": np.zeros(n), "own": np.zeros(n),
           "gap": math.inf, "spins": []}
    state = {}                                                   # side: [offset in the body's frame, yaw, neutral yaw]
    for s, (x, y) in feet.items():
        _side(s, "turn feet")
        state[s] = [np.array([float(x), float(y)]), 0.0, 0.0]
        out["feet"][s] = np.tile([float(x), float(y)], (n, 1))
        out["lift"][s], out["foot_yaw"][s], out["pitch"][s] = np.zeros(n), np.zeros(n), np.zeros(n)
    body, shift, end = 0.0, np.zeros(2), -math.inf
    events = [(tr["t"] if isinstance(tr, dict) and "t" in tr else 0.0, i, tr, None) for i, tr in enumerate(turns)]
    events += [(sp["from"] if isinstance(sp, dict) and "from" in sp else 0.0, i, None, sp) for i, sp in enumerate(spins)]
    for _t, i, tr, sp in sorted(events, key=lambda e: (float(e[0]), e[2] is None, e[1])):
        if sp is not None:
            where = f"spin {i}"
            t0, t1 = _spin_span(sp, where)
            if t0 < end - 1e-6:
                raise ValueError(f"{where} at {t0:g} s starts before the turn before it ends ({end:g} s)")
            end = t1
            body, shift = _spin(ts, sp, where, state, body, shift, out, aloft, toes, legs)
            continue
        where = f"turn {i}"
        if not isinstance(tr, dict) or "t" not in tr or "deg" not in tr or set(tr) - set(TURN_KEYS):
            raise ValueError(f"{where}: expected {{{', '.join(TURN_KEYS)}}} with t and deg")
        t0, th = float(tr["t"]), math.radians(float(tr["deg"]))
        dur = float(tr.get("dur", turn_dur(tr["deg"])))
        lift, dip = float(tr.get("lift", TURN_LIFT)), float(tr.get("dip", TURN_DIP))
        move = np.asarray(tr.get("move", (0.0, 0.0)), float)
        if dur <= 0 or lift < 0 or dip < 0 or move.shape != (2,):
            raise ValueError(f"{where}: dur must be positive, lift and dip not negative, move [x, y] metres")
        if t0 < end - 1e-6:
            raise ValueError(f"{where} at {t0:g} s starts before the turn before it ends ({end:g} s)")
        end = t0 + dur
        lead = min(TURN_LEAD, dur / 3.0)
        m = ts >= t0
        tm = ts[m]
        go = smooth((tm - t0 - lead) / (dur - lead))
        hips = body + th * go
        out["yaw"][m] = hips
        out["shift"][m] = shift + go[:, None] * move
        ahead = th * (smooth((tm - t0) / (dur - lead)) - go)
        out["chest"][m] = CHEST_MAX * np.tanh(ahead / CHEST_MAX)
        out["dip"] += dip * np.sin(np.pi * np.clip((ts - t0) / dur, 0.0, 1.0))

        def steps(first):
            """{side: (positions, lift, yaw)} over tm with the foot `first` stepping first."""
            got = {}
            for s, (local, yaw0, neutral) in state.items():
                k0, k1 = TURN_STEPS[0] if s == first else TURN_STEPS[1]
                s0, s1 = t0 + k0 * dur, t0 + k1 * dur
                u = np.clip((tm - s0) / (s1 - s0), 0.0, 1.0)
                w = smooth(np.clip((u - ROLL) / (1.0 - 2.0 * ROLL), 0.0, 1.0))      # its way, off the ground
                ang = body + th * w
                c, sn = np.cos(ang), np.sin(ang)
                pos = shift + w[:, None] * move + np.stack([c * local[0] - sn * local[1], sn * local[0] + c * local[1]], 1)
                want = np.where(tm < s0, yaw0, yaw0 + (body + th + neutral - yaw0) * w)
                got[s] = (pos, lift * np.where((w > 0.0) & (w < 1.0), np.sin(np.pi * w), 0.0),
                          np.clip(want, hips + neutral - TWIST_MAX, hips + neutral + TWIST_MAX))
            return got

        def gap(got):
            return float(np.linalg.norm(got["L"][0] - got["R"][0], axis=1).min()) if len(got) == 2 and len(tm) else math.inf

        if "first" in tr:
            got = steps(_side(tr["first"], f"{where} first"))
        else:                                                    # the order that keeps the feet furthest apart
            got = max((steps(s) for s in ("L", "R")), key=gap)
        out["gap"] = min(out["gap"], gap(got))
        for s, (pos, up, yaw) in got.items():
            out["feet"][s][m], out["lift"][s][m], out["foot_yaw"][s][m] = pos, up, yaw
            state[s][1] = body + th + state[s][2]
        body, shift = body + th, shift + move
    return out


def _spin_span(sp, where):
    """A spin's (from, to), clip seconds, after checking its keys."""
    if not isinstance(sp, dict) or not {"from", "to", "deg"} <= set(sp) or set(sp) - set(SPIN_KEYS):
        raise ValueError(f"{where}: expected {{{', '.join(SPIN_KEYS)}}} with from, to and deg")
    return float(sp["from"]), float(sp["to"])


def _spin(ts, sp, where, state, body, shift, out, aloft, toes, legs):
    """turn_plan's spin `sp`, from the body's turn `body` and the point turned about at `shift` (its feet in `state`):
    keys `out` from its start on and returns the turn and the point after it."""
    t0, t1 = _spin_span(sp, where)
    inside = (ts >= t0) & (ts <= t1)
    up = aloft is not None and bool(inside.any()) and bool(np.asarray(aloft, bool)[inside].all())
    if aloft is not None and not up and bool(np.asarray(aloft, bool)[inside].any()):
        raise ValueError(f"{where} ({t0:g}-{t1:g} s) is partly in the air: a spin turns all in the air or all on the "
                         f"ground")
    cur = spin_curves(ts, sp, ground=not up, where=where)
    deg = math.radians(float(sp["deg"]))
    m = ts >= t0
    tm, hips = ts[m], cur["hips"][m]
    out["yaw"][m] = body + hips
    out["chest"][m] = (cur["chest"] - cur["hips"])[m]
    out["look"][m] = (cur["head"] - cur["hips"])[m]
    out["eye"][m] = (cur["eye"] - cur["hips"])[m]
    out["own"] = np.maximum(out["own"], smooth((ts - t0) / SPIN_OWN + 1.0) * (1.0 - smooth((ts - t1) / SPIN_OWN)))
    info = {"from": t0, "to": t1, "deg": float(sp["deg"]), "air": up, "foot": None,
            "whips": [round(t, 3) for t in cur["phases"]["whips"]],
            "twist_deg": round(float(np.degrees(np.abs(cur["chest"] - cur["hips"]).max())), 1),
            "neck_deg": round(float(np.degrees(np.abs(cur["head"] - cur["chest"]).max())), 1)}
    out["spins"].append(info)
    if up:                                                       # the legs go round with the hips
        if "foot" in sp:
            raise ValueError(f"{where}: foot: she is in the air all through it, with no foot on the ground to turn on")
        for s, (local, _yaw, neutral) in state.items():
            out["feet"][s][m] = shift + _rot(body + hips, local)
            out["foot_yaw"][s][m] = body + hips + neutral
            out["lift"][s][m] = out["pitch"][s][m] = 0.0
            state[s][1] = body + deg + neutral
        return body + deg, shift
    sup = _side(sp.get("foot", "L" if deg > 0 else "R"), f"{where} foot")
    lift = float(sp.get("lift", SPIN["lift"]))
    if sup not in state or lift < 0:
        raise ValueError(f"{where}: on the ground she turns on a foot, here {sup} (its leg IK), and lifts the other "
                         f"`lift` m, not negative")
    info["foot"] = sup
    ph = cur["phases"]
    t_off, t_land = ph["turn"][0], ph["land"]
    local, _yaw, neutral = state[sup]
    tx, ty, rise = (float(v) for v in (toes or {}).get(sup, (0.0, 0.0, 0.0)))
    toe = local + _rot(neutral, (tx, ty))                        # the point she turns on, in the body's frame ...
    pivot = shift + _rot(body, toe)                              # ... and on the floor: it never moves
    root = pivot - _rot(body + hips, toe)
    out["shift"][m] = root
    length = math.hypot(tx, ty)                                  # the toe point to the ankle
    heel = np.array([-tx, -ty]) / length if length > 1e-9 else np.zeros(2)
    rising, coming = smooth((tm - t_off) / SPIN_LIFT), smooth((tm - t_land) / SPIN_LAND)
    pitch = (RELEVE if length > 1e-9 else 0.0) * rising * (1.0 - coming)   # up on its toes
    back = length * np.cos(pitch) - rise * np.sin(pitch)        # the ankle behind the toe point, and over it
    over = length * np.sin(pitch) + rise * np.cos(pitch)
    swivel = hips * rising                                       # flat on the floor until the heel rises, then round
    out["feet"][sup][m] = pivot + _rot(body + neutral + swivel, back[:, None] * heel)
    out["foot_yaw"][sup][m] = body + neutral + swivel
    out["lift"][sup][m], out["pitch"][sup][m] = over - rise, pitch
    out["dip"][m] -= over - rise                                 # the body rises with the heel
    weight = smooth((tm - t0) / max(t_off - t0, 1e-6)) * (1.0 - coming)
    out["hips"][m] += np.stack([toe[0] * weight, toe[1] * rising * (1.0 - coming)], 1)   # over the foot, then its toes
    leg = (legs or {}).get(sup)
    if leg is not None:                                          # that leg no straighter than it stands: the hips sink
        hip = np.asarray(leg["hip"], float)
        ankle = toe + _rot(neutral + swivel - hips, back[:, None] * heel)      # both in the body's frame
        flat = np.linalg.norm(local + hip[:2] + out["hips"][m] - ankle, axis=1)
        out["dip"][m] += np.maximum(hip[2] - np.sqrt(np.maximum(hip @ hip - flat ** 2, 0.0)), 0.0)
    for s, (other, _y, neu) in state.items():
        if s == sup:
            continue
        tuck = other + np.array([SPIN_TUCK * (local[0] - other[0]), toe[1]])     # in under the hips
        u_off, u_on = (tm - t_off) / SPIN_LIFT, (tm - t_land) / SPIN_LAND
        off = smooth((u_off - ROLL) / (1.0 - 2.0 * ROLL))        # its way, off the ground
        on = smooth((u_on - ROLL) / (1.0 - 2.0 * ROLL))
        planted = shift + _rot(body, other)
        carried = root + _rot(body + hips, tuck + on[:, None] * (other - tuck))
        out["feet"][s][m] = planted + off[:, None] * (carried - planted)
        out["foot_yaw"][s][m] = body + neu + off * hips
        out["lift"][s][m], out["pitch"][s][m] = lift * smooth(u_off) * (1.0 - smooth(u_on)), 0.0
    for s in state:
        state[s][1] = body + deg + state[s][2]
    return body + deg, pivot - _rot(body + deg, toe)


def air_plan(ts, spans, legs=None):
    """The legs of a body in the air (a jump, a blast, a float): each span {from, to, tuck, back, first, share, lag, rise,
    extend, point, kicks} runs from take-off `from` to landing `to` (clip seconds). Over `rise` s the feet come up toward
    the hips by `tuck` metres and back by `back` (the knees bend and come forward), the foot `first` ahead and the other
    `lag` s later, by `share` of it; the toes point down by `point` degrees; over the last `extend` s the legs reach down
    again, so the feet are back under the hips at the landing. Defaults AIR. `kicks` (true or a table: `air_kicks`) kicks
    the tucked legs lazily while they hold, from when both are tucked until they set off to land; it needs `legs` (see
    `air_kicks`). Returns ({side: (F, 3) offsets (x its left, y behind, z up) m}, {side: (F,) the toes' pitch down, rad},
    [a report per span that kicks]); overlapping spans take the larger tuck and add their kicks. Raises ValueError for a
    bad span."""
    ts = np.asarray(ts, float)
    off = {s: np.zeros((len(ts), 3)) for s in ("L", "R")}
    pitch = {s: np.zeros(len(ts)) for s in ("L", "R")}
    kick_off = {s: np.zeros((len(ts), 3)) for s in ("L", "R")}
    kick_pitch = {s: np.zeros(len(ts)) for s in ("L", "R")}
    reports = []
    for i, sp in enumerate(spans):
        where = f"air {i}"
        if not isinstance(sp, dict) or "from" not in sp or "to" not in sp or set(sp) - set(AIR_KEYS):
            raise ValueError(f"{where}: expected {{{', '.join(AIR_KEYS)}}} with from and to")
        c = dict(AIR, **{k: v for k, v in sp.items() if k in AIR})
        t0, t1 = float(sp["from"]), float(sp["to"])
        first = _side(c["first"], f"{where} first")
        rise, extend, share, lag = (float(c[k]) for k in ("rise", "extend", "share", "lag"))
        if t1 <= t0 or rise <= 0 or extend <= 0 or lag < 0 or not 0.0 <= share <= 1.0:
            raise ValueError(f"{where}: from before to, rise and extend positive, lag not negative, share within 0..1")
        down = 1.0 - smooth((ts - (t1 - extend)) / extend)
        tucked = {}
        for s in ("L", "R"):
            k, late = (1.0, 0.0) if s == first else (share, lag)
            e = smooth((ts - t0 - late) / rise) * down * k
            v = np.stack([np.zeros(len(ts)), float(c["back"]) * e, float(c["tuck"]) * e], 1)
            off[s] = np.where(np.abs(v) > np.abs(off[s]), v, off[s])
            pitch[s] = np.maximum(pitch[s], math.radians(float(c["point"])) * e)
            tucked[s] = (0.0, float(c["back"]) * k, float(c["tuck"]) * k)
        kicks = kicks_spec(sp.get("kicks"), f"{where} kicks")
        if kicks is not None:
            if legs is None:
                raise ValueError(f"{where} kicks: the legs (hip joints, thigh and shin lengths) are needed to kick")
            o, p, rep = air_kicks(ts, t0 + rise + lag, t1 - extend, kicks, legs, tucked, first, f"{where} kicks")
            for s in ("L", "R"):
                kick_off[s] += o[s]
                kick_pitch[s] += p[s]
            reports.append(rep)
    return ({s: off[s] + kick_off[s] for s in ("L", "R")}, {s: pitch[s] + kick_pitch[s] for s in ("L", "R")}, reports)


def kicks_spec(v, where="kicks"):
    """An air span's `kicks`: None when it is missing or false, the defaults for true, else the table, checked."""
    if v is None or v is False:
        return None
    if v is True:
        return {}
    if not isinstance(v, dict) or set(v) - set(KICKS_KEYS):
        raise ValueError(f"{where}: true or {{{', '.join(KICKS_KEYS)}}}, not {v!r}")
    return dict(v)


def kick_beats(beats, downbeats=(), every=1):
    """Every `every`-th of `beats` (clip seconds), counted from the beat nearest the first downbeat (from the first beat
    without downbeats): where a float's kicks land, on the strong beats of the bar."""
    bs = np.sort(np.asarray(list(beats), float))
    every = int(every)
    if every < 1:
        raise ValueError(f"kicks every {every} beats: a count of beats, 1 or more")
    if not len(bs):
        return []
    i0 = int(np.argmin(np.abs(bs - float(downbeats[0])))) if len(downbeats) else 0
    return [float(b) for i, b in enumerate(bs) if (i - i0) % every == 0]


def leg_angles(p, thigh, shin):
    """(the thigh's angle forward of straight down, the knee's bend), radians, of a leg whose ankle is at p = (forward,
    up) metres from its hip joint, the knee bending backward; a point out of reach straightens it."""
    f, u = float(p[0]), float(p[1])
    d = min(math.hypot(f, u), thigh + shin)
    knee = math.acos(float(np.clip((d * d - thigh * thigh - shin * shin) / (2.0 * thigh * shin), -1.0, 1.0)))
    return math.atan2(f, -u) + math.atan2(shin * math.sin(knee), thigh + shin * math.cos(knee)), knee


def leg_ankle(phi, knee, thigh, shin):
    """The ankle (forward, up) from the hip joint of a leg whose thigh is `phi` forward of straight down and whose knee is
    bent `knee` (radians, scalars or arrays): the inverse of leg_angles."""
    return (thigh * np.sin(phi) + shin * np.sin(phi - knee), -thigh * np.cos(phi) - shin * np.cos(phi - knee))


def _wobble(ts, cycle, phases):
    """A slow irregular signal within -1..1: the WOBBLE sines, periods in units of `cycle` seconds, at `phases`."""
    ts = np.asarray(ts, float)
    return sum(c * np.sin(2.0 * math.pi * ts / (cycle * r) + p) for (r, c), p in zip(WOBBLE, phases))


def _wobble_area(ts, cycle, phases):
    """An antiderivative of _wobble over time (seconds)."""
    ts = np.asarray(ts, float)
    return sum(-c * cycle * r / (2.0 * math.pi) * np.cos(2.0 * math.pi * ts / (cycle * r) + p)
               for (r, c), p in zip(WOBBLE, phases))


def air_kicks(ts, t0, t1, spec, legs, tucked, first="L", where="kicks"):
    """Lazy kicks of legs floating in the air (treading water, dangling weightless) from t0 (both legs tucked) to t1
    (they set off to reach down for the landing). The legs take turns: each knee straightens and bends again by `knee`
    degrees either side of its tucked bend, the thigh swinging `hip` degrees forward and back a little ahead of it
    (KICK_HIP_LEAD) and the foot pointing and flexing against the shin by `foot` degrees a little after it
    (KICK_FOOT_LAG), so each kick runs down the leg. A leg kicks every `period` s, the foot `first` first; with `beats`
    (clip seconds) its knee is straightest on every `every`-th of them at or after t0 instead, the legs taking turns
    (`kick_beats` picks a timeline's). `wander` (0..WANDER_MAX) makes them irregular, smoothly and seeded by `seed`: each
    kick's size and, off the beats, its pace vary by up to that share, the legs drifting a little from taking turns
    exactly (KICK_DRIFT). The kicks ease in over `ease` s from t0 and out by t1. A knee never straightens past
    KICK_KNEE_MIN: from a tuck too straight for its kick it bends further on average. Defaults KICKS.
    `legs` {side: {"hip": (x, y, z) the hip joint from the ankle's place at the base pose, "thigh", "shin": lengths}} and
    `tucked` {side: the ankle's air offset while the legs hold} are metres in the character's axes (x its left, y behind,
    z up); the bends are turned into ankle positions in each leg's side-on plane, which the leg IK bends back into them.
    Returns ({side: (F, 3) ankle offsets on top of `tucked`}, {side: (F,) the foot's pitch down on top of the air's,
    rad}, a report). Raises ValueError for a bad table or too few beats."""
    c = dict(KICKS, **spec)
    knee, hip, foot = (math.radians(float(c[k])) for k in ("knee", "hip", "foot"))
    period, wander, ease, every = float(c["period"]), float(c["wander"]), float(c["ease"]), int(c["every"])
    if min(knee, hip, foot) < 0 or period <= 0 or ease <= 0 or every < 0 or not 0.0 <= wander <= WANDER_MAX:
        raise ValueError(f"{where}: knee, hip and foot not negative, period and ease positive, every a count of beats, "
                         f"wander within 0..{WANDER_MAX:g}")
    ts = np.asarray(ts, float)
    n = len(ts)
    off = {s: np.zeros((n, 3)) for s in ("L", "R")}
    pitch = {s: np.zeros(n) for s in ("L", "R")}
    report = {"from": round(float(t0), 3), "to": round(float(t1), 3)}
    if t1 <= t0:
        report["kicks"] = {"L": 0, "R": 0}
        return off, pitch, report
    ease = min(ease, 0.5 * (t1 - t0))
    w = smooth((ts - t0) / ease) * (1.0 - smooth((ts - (t1 - ease)) / ease))
    rnd = random.Random(int(c["seed"]))
    ph = {k: [rnd.uniform(0.0, 2.0 * math.pi) for _ in WOBBLE] for k in ("pace", "drift", "L", "R")}
    other = "R" if first == "L" else "L"
    beats = c.get("beats")
    if beats is not None:
        if not isinstance(beats, (list, tuple, np.ndarray)):
            raise ValueError(f"{where}: beats = [t, ...], clip seconds, not {beats!r}")
        lands = np.unique(np.asarray(beats, float))
        lands = lands[lands >= t0 - 1e-9][::max(every, 1)]
        if len(lands) < 2 or lands[1] > t1:
            raise ValueError(f"{where}: fewer than two beats to kick on between {t0:g} and {t1:g} s")
        k = np.interp(ts, lands, np.arange(len(lands), dtype=float))
        k = np.where(ts < lands[0], (ts - lands[0]) / (lands[1] - lands[0]), k)
        k = np.where(ts > lands[-1], len(lands) - 1 + (ts - lands[-1]) / (lands[-1] - lands[-2]), k)
        cycle, drift = 2.0 * float(np.mean(np.diff(lands))), 0.0
        report["on"] = "beats"
    elif every:
        raise ValueError(f"{where}: every {every} beats needs the beats (a timeline's, see kick_beats)")
    else:
        cycle = period
        pace = _wobble_area(ts, period, ph["pace"]) - _wobble_area(t0, period, ph["pace"])
        k = -0.5 + 2.0 / period * (ts - t0 + wander * pace)
        drift = 2.0 * math.pi * KICK_DRIFT * wander * _wobble(ts, period, ph["drift"])
        report["on"] = "period"
    report["cycle_s"] = round(cycle, 3)
    theta = {first: math.pi * k, other: math.pi * (k - 1.0) + drift}
    report.update(kicks={}, landings={}, tuck_knee_deg={}, knee_deg={}, foot_mm={})
    for s in ("L", "R"):
        lg = legs[s]
        a, b = float(lg["thigh"]), float(lg["shin"])
        hy, hz = float(lg["hip"][1]), float(lg["hip"][2])
        ty, tz = float(tucked[s][1]), float(tucked[s][2])
        phi, bend = leg_angles((hy - ty, tz - hz), a, b)          # the tucked ankle from the hip: (forward, up)
        amp = w * (1.0 + wander * _wobble(ts, cycle, ph[s]))
        th = theta[s]
        dk = -knee * amp * np.cos(th) + w * max(0.0, knee * (1.0 + wander) + KICK_KNEE_MIN - bend)
        dh = hip * amp * np.cos(th + 2.0 * math.pi * KICK_HIP_LEAD)
        dr = foot * amp * np.cos(th - 2.0 * math.pi * KICK_FOOT_LAG)
        f0, u0 = leg_ankle(phi, bend, a, b)
        f1, u1 = leg_ankle(phi + dh, bend + dk, a, b)
        off[s] = np.stack([np.zeros(n), f0 - f1, u1 - u0], 1)
        pitch[s] = dk - dh + dr                                   # the shin's turn back, and the foot's own on it
        turn = np.floor(th / (2.0 * math.pi))
        at = [float(ts[j]) for j in np.nonzero(np.diff(turn) > 0)[0] + 1 if w[j] >= 0.5]
        report["kicks"][s] = len(at)
        report["landings"][s] = [round(x, 2) for x in at]
        report["tuck_knee_deg"][s] = round(math.degrees(bend), 1)
        live = w > 0
        report["knee_deg"][s] = [round(math.degrees(bend + float(x)), 1) for x in (dk[live].min(), dk[live].max())] \
            if live.any() else [round(math.degrees(bend), 1)] * 2
        report["foot_mm"][s] = round(float(np.linalg.norm(off[s], axis=1).max()) * 1000, 1)
    return off, pitch, report


# ------------------------------------------------------------------------------ walking, hopping, tumbling
WALK = {"stride": 0.55, "first": "L", "lift": 0.07, "dip": 0.015, "slide": 0.0, "roll": 0.15, "hop": 0.0, "arms": 0.0,
        "cross": 0.0, "sway": 0.0, "twist": 5.0, "list": 2.5}
WALK_KEYS = ("steps", "hops") + tuple(WALK)
HOP_KEYS = ("from", "to", "move", "height")
TUMBLE_KEYS = ("from", "to", "deg", "axis")
TUMBLE_AXES = ("flip", "cartwheel", "twist")   # about the character's left axis (heels over head), its forward axis and
#                                                its long axis (turning over), each as the turns before it left her
GRAVITY = 9.81
FIRST_SWING = 0.35                        # s: the swing of a step from a stand (the first, or one after a pause)
WALK_PAUSE = 1.2                          # s: a step longer than this after the last (or a landing) is from a stand
ARMS_SETTLE = 0.25                        # s: the arms' swing dies away over this once the feet have stopped
WALK_CHEST = (0.6, 0.5)                   # the chest turns against the pelvis's twist by this share of it, and tilts
#                                           against its list by that share (the shoulders level the hips out)


def _hops(spec):
    out = []
    for i, h in enumerate(spec.get("hops") or []):
        if not isinstance(h, dict) or "from" not in h or "to" not in h or set(h) - set(HOP_KEYS):
            raise ValueError(f"hops[{i}]: expected {{{', '.join(HOP_KEYS)}}} with from and to")
        t0, t1 = float(h["from"]), float(h["to"])
        move = h.get("move")
        if t1 <= t0 or (move is not None and np.asarray(move, float).shape != (2,)):
            raise ValueError(f"hops[{i}]: from before to, move [x, y] metres (its left, behind)")
        out.append({"from": t0, "to": t1, "move": None if move is None else np.asarray(move, float),
                    "height": h.get("height")})
    return sorted(out, key=lambda h: h["from"])


def walk_plan(ts, spec, feet):
    """Walking, a step on each of `steps` (clip seconds: when each foot comes down, alternating from `first`), and
    hopping, both feet off the ground over each of `hops` [{from, to, move, height}]. In the character's frame (x its
    left, y behind, so forward is -y): a step sets its foot down `stride` m ahead of the other foot, on its own side of
    the body (where `feet` {side: (x, y)}, the ankles' floor positions at rest relative to the root, put it) or, with
    `cross`, that share of the way in to the body's centre line (1: on it, a catwalk; up to 1.5: across it); the foot
    rolls off the ground `roll` of the step's time after the other foot came down, swings through `lift` m high and comes
    down on the step; the body moves straight, at a steady pace, so that it is midway between the feet each time one
    comes down, and the hips dip `dip` m as it does. A step more than WALK_PAUSE s after the one before starts from a
    stand, as the first does: the body waits where it stood and the foot swings over the last FIRST_SWING s, so a pose
    between two walks holds still. `sway` (m) carries the hips over the foot that is down, out and back
    while the other one swings (the strut's hips). A hop lifts the body off its feet from `from` to `to` on a
    parabola `height` m high (default: what the flight time gives under gravity, g T^2 / 8; `hop` sets one height for
    every hop) and carries it `move` [x, y] (default: a stride forward); the feet land a quarter stride either side of
    the body, the one that was ahead ahead, and the next step goes on from there. `slide` (0..1) puts the walk on a
    treadmill: the body goes 1 - slide of the way, the feet down slide back under it (1: the body stays, a running man).
    `arms` (m) swings each hand forward of its place and back behind it while the feet move: furthest forward as the
    other side's foot comes down, furthest back as its own does, eased between (a pendulum's wave), at its place when
    a hop lands; it dies away over ARMS_SETTLE s once the feet stop, so a hand posed between two walks is where its
    pose put it ("swing": {side: (F,)} the hand's forward offset, which `swing_arm` turns into the arm's swing; 0:
    none; "swinging": (F,) 0..1, how much the arms are the walk's: 1 through a walk, easing in and out with it, 0
    without `arms`). The body walks too: the pelvis turns `twist` degrees about the upright so that the hip of the foot
    coming down is forward, and lists `list` degrees so that the hip of the leg off the ground hangs lower (most at the
    middle of the other leg's stance); the chest turns and tilts against it (WALK_CHEST), so the shoulders go with the
    arms and the head stays level. Both come and go with the arms' swing.
    Returns {"shift": the root's travel (F, 2), "height": (F,), "feet": {side: (F, 2) the foot's floor position relative
    to the root}, "lift": {side: (F,)}, "dip": (F,), "sway": (F,) the hips' offset toward the left, "air": [(from, to)]
    the hops' flights, "swing", "swinging", "twist" and "list": the pelvis's turn toward the left and its roll about the
    axis behind her (F,) rad, "chest": {"turn", "tilt"} the chest's own toward the left (F,) rad, "steps", "hops"}.
    Raises ValueError for steps out of order or inside a hop."""
    ts = np.asarray(ts, float)
    o = dict(WALK, **{k: v for k, v in spec.items() if k in WALK})
    bad = sorted(set(spec) - set(WALK_KEYS))
    if bad:
        raise ValueError(f"unknown key(s) {bad} (known: {', '.join(WALK_KEYS)})")
    first = _side(o["first"], "walk first")
    stride, lift, dip, slide, roll = (float(o[k]) for k in ("stride", "lift", "dip", "slide", "roll"))
    cross, sway = float(o["cross"]), float(o["sway"])
    if stride < 0 or lift < 0 or dip < 0 or not 0.0 <= slide <= 1.0 or not 0.0 <= roll < 1.0:
        raise ValueError("stride, lift and dip not negative, slide within 0..1, roll within 0..1")
    if not 0.0 <= cross <= 1.5 or sway < 0:
        raise ValueError("cross within 0..1.5 (1: the feet on the centre line), sway not negative")
    steps = sorted(float(t) for t in (spec.get("steps") or []))
    if any(b - a < 1e-6 for a, b in zip(steps, steps[1:])):
        raise ValueError("two steps at one time: each step is one foot coming down")
    hops = _hops(spec)
    for h in hops:
        if any(h["from"] < t < h["to"] for t in steps):
            raise ValueError(f"a step inside the hop {h['from']:g}..{h['to']:g} s: the feet are off the ground then")
    for a, b in zip(hops, hops[1:]):
        if b["from"] < a["to"]:
            raise ValueError(f"the hop at {b['from']:g} s starts before the hop before it lands ({a['to']:g} s)")
    fwd, lat = np.array([0.0, -1.0]), {s: np.array([float(feet[s][0]), 0.0]) for s in feet}
    pos = {s: np.array([float(feet[s][0]), float(feet[s][1])]) for s in feet}
    body = np.zeros(2)
    keys = []                                        # (t, body position) of the body's path
    swings = {s: [] for s in feet}                   # (t0, t1, from, to, arc)
    dips, air, stance = [], [], []                   # stance: (t0, t1, side) a foot carries the body while the other swings
    events = [("step", t, None) for t in steps] + [("hop", h["from"], h) for h in hops]
    events.sort(key=lambda e: e[1])
    side, last = first, None
    for kind, t, h in events:
        if kind == "step":
            if side not in pos:                      # one leg only: it steps every time
                side = next(iter(pos))
            other = next((s for s in pos if s != side), side)
            stood = last is None or t - last > WALK_PAUSE    # from a stand: the first step, or one after a pause
            t0 = t - FIRST_SWING if stood else last + roll * (t - last)
            if stood:
                keys.append((t0, body.copy()))       # the body waits where it stood until the foot lifts
            ahead = max(float(pos[s] @ fwd) for s in pos)
            new = np.array([body[0], 0.0]) + lat[side] * (1.0 - cross) + fwd * (ahead + stride)   # a stride past the foot ahead
            stance.append((t0 if stood else last, t, other))
            swings[side].append((t0, t, pos[side].copy(), new, True))
            pos[side] = new
            body = np.array([body[0], 0.5 * (pos[side][1] + pos[other][1])])         # midway between the feet
            keys.append((t, body.copy()))
            dips.append(t)
            last, side = t, other
        else:
            t0, t1 = h["from"], h["to"]
            keys.append((t0, body.copy()))
            move = h["move"] if h["move"] is not None else fwd * stride
            body = body + move
            front = max(pos, key=lambda s: float(pos[s] @ fwd))
            for s in pos:
                sign = 1.0 if s == front or len(pos) == 1 else -1.0
                new = body + lat[s] + fwd * (0.25 * stride * sign)
                swings[s].append((t0, t1, pos[s].copy(), new, False))
                pos[s] = new
            keys.append((t1, body.copy()))
            air.append((t0, t1, h["height"]))
            last = t1
            side = next((s for s in pos if s != front), front)       # the foot behind steps next
    n = len(ts)
    if keys:
        kt = np.array([k[0] for k in keys])
        kp = np.array([k[1] for k in keys])
        path = np.stack([np.interp(ts, kt, kp[:, 0]), np.interp(ts, kt, kp[:, 1])], 1)
    else:
        path = np.zeros((n, 2))
    height = np.zeros(n)
    for t0, t1, hh in air:
        T = t1 - t0
        H = float(hh) if hh is not None else (float(o["hop"]) or GRAVITY * T * T / 8.0)
        u = np.clip((ts - t0) / T, 0.0, 1.0)
        height = np.maximum(height, 4.0 * H * u * (1.0 - u))
    out_feet, out_lift = {}, {}
    for s in pos:
        p = np.tile(np.array([float(feet[s][0]), float(feet[s][1])]), (n, 1))
        up = np.zeros(n)
        for t0, t1, a, b, arc in swings[s]:
            u = np.clip((ts - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
            w = smooth(u)
            moving = ts >= t0
            p[moving] = a + (b - a) * w[moving, None]
            if arc:
                up = np.maximum(up, lift * np.sin(np.pi * u) * ((u > 0) & (u < 1)))
        out_feet[s] = p - path                                    # relative to the body, whatever the treadmill does
        out_lift[s] = up
    sag = np.zeros(n)
    for t in dips:
        sag = np.maximum(sag, dip * np.exp(-((ts - t) / 0.08) ** 2))
    hips = np.zeros(n)                                            # over the foot that is down, out and back
    if sway > 0:
        for t0, t1, s in stance:
            u = (ts - t0) / max(t1 - t0, 1e-6)
            inside = (u > 0.0) & (u < 1.0)
            hips[inside] = sway * math.copysign(1.0, lat[s][0] or 1.0) * np.sin(np.pi * u[inside])
    runs = []                                                     # the walks: swings less than two settles apart run on
    for t0, t1 in sorted((a, b) for s in swings for a, b, *_ in swings[s]):
        if runs and t0 <= runs[-1][1] + 2.0 * ARMS_SETTLE:
            runs[-1][1] = max(runs[-1][1], t1)
        else:
            runs.append([t0, t1])
    moving = np.zeros(n)                                          # the arms swing over a walk, coming and going smoothly
    for t0, t1 in runs:
        moving = np.maximum(moving, smooth((ts - t0) / ARMS_SETTLE) * (1.0 - smooth((ts - t1) / ARMS_SETTLE)))
    lands = sorted({(t1, t0, s if arc else "") for s in swings for t0, t1, _, _, arc in swings[s]})
    waves = {}                                                    # each hand is furthest forward as the other side's
    for s in out_feet:                                            # foot comes down, furthest back as its own does
        pts, last = [], None                                      # (t, where the hand is: -1 back .. 1 forward)
        for t1, t0, who in lands:
            if not who or len(out_feet) == 1:                     # a hop's landing: the hands at their places
                pts.append((t1, 0.0))
            else:
                if last is None or t1 - last > WALK_PAUSE:        # a step from a stand: from its place
                    pts.append((t0, 0.0))
                pts.append((t1, 1.0 if who != s else -1.0))
            last = t1
        wave = np.zeros(n)
        for (ta, va), (tb, vb) in zip(pts, pts[1:]):
            inside = (ts >= ta) & (ts <= tb)
            wave[inside] = va + (vb - va) * smooth((ts[inside] - ta) / max(tb - ta, 1e-9))
        if pts:
            wave[ts > pts[-1][0]] = pts[-1][1]
        waves[s] = moving * wave
    arms = float(o["arms"])
    swing = {s: arms * waves[s] if arms > 0 else np.zeros(n) for s in out_feet}
    gait = waves.get("L", np.zeros(n))                            # 1 as the right foot comes down in front, -1 as the left
    weight = np.zeros(n)                                          # 1 with all her weight on the left foot, -1 on the right
    for t0, t1, s in stance:
        u = (ts - t0) / max(t1 - t0, 1e-6)
        inside = (u > 0.0) & (u < 1.0)
        weight[inside] = math.copysign(1.0, lat[s][0] or 1.0) * np.sin(np.pi * u[inside])
    weight = weight * moving
    twist, lst = math.radians(float(o["twist"])), math.radians(float(o["list"]))
    if twist < 0 or lst < 0:
        raise ValueError("twist and list not negative (degrees)")
    return {"shift": (1.0 - slide) * path, "height": height, "feet": out_feet, "lift": out_lift, "dip": sag,
            "sway": hips, "air": [(a, b) for a, b, _ in air], "swing": swing, "steps": len(steps), "hops": len(hops),
            "swinging": moving if arms > 0 else np.zeros(n),
            "twist": twist * gait, "list": -lst * weight,
            "chest": {"turn": -WALK_CHEST[0] * twist * gait, "tilt": WALK_CHEST[1] * lst * weight}}


SWING_FLEX = (0.9, 0.4)       # the elbow folds by this share of the arm's swing as the hand comes forward, and opens by
#                               that share of it as the hand goes back
SWING_BEND = math.radians(8.0)   # ... but never straighter than this (or than the arm hangs)
SWING_LOOSE = (0.06, math.radians(5.0))   # ... the fold this many seconds behind the swing (the forearm trails the upper
#                               arm), its two shares meeting over this much swing about the hang (no kink as it passes)
SWING_ELBOW = (0.4, 1.0, 0.6)  # a walking arm's elbow points behind her: the way to its pole from the shoulder (out,
#                               behind, below), so its fold lifts the forearm forward instead of across her body
SWING_AHEAD = 0.08            # ... and it hangs this share of its length ahead of its place: the upper arm about
#                               upright with the elbow behind it, the forearm forward of it
SWING_IN = (0.15, 0.08)       # the hand comes in toward the body's middle by this share of its way forward, and goes out
#                               by that share of its way back
SWING_LAG = 0.05              # s: the hand turns this long after the forearm (a loose wrist trails behind it)
SWING_HANGS = (0.5, 0.9)      # an arm swings fully when its wrist is this far under its shoulder, a share of the way
#                               between them (0.9: within 26 degrees of straight down), and not at all above the first


def _quat(axis, angle):
    """(w, x, y, z) of a turn by `angle` radians about the unit `axis`."""
    return np.concatenate([[math.cos(0.5 * angle)], math.sin(0.5 * angle) * np.asarray(axis, float)])


def _qmul(a, b):
    """The turn b, then the turn a (w, x, y, z)."""
    aw, av, bw, bv = a[0], a[1:], b[0], b[1:]
    return np.concatenate([[aw * bw - av @ bv], aw * bv + bw * av + np.cross(av, bv)])


def _turned(v, axis, angle):
    """`v` turned by `angle` radians about the unit `axis`."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * (v @ axis) * (1.0 - c)


def swing_arm(ts, shoulder, wrist, pole, swing, upper, fore, fwd, left, inner, walking):
    """A walking arm: the wrist's places `wrist` (F, 3) swung like a pendulum from the arm's joint `shoulder` (3,) by
    walk_plan's `swing` (F,: metres the hand is forward of its place), instead of slid. The hand goes round the shoulder
    by the angle that carries it that far forward; the elbow folds as it comes forward and opens as it goes back
    (SWING_FLEX, for an arm of segments `upper` and `fore` m), a moment after the swing (SWING_LOOSE), so the hand rises
    in front and the forearm trails the upper arm; it comes in toward the body's middle in front and goes out behind
    (SWING_IN; `inner` +1 for the left arm, -1 for the right); and an arm that does not hang (a hand on a hip, at the
    chest, raised) is left where its pose put it (SWING_HANGS). While it is the walk's (`walking` (F,) 0..1, the plan's
    "swinging") a hanging arm's elbow points behind her (SWING_ELBOW) whatever pole its pose gave it (`pole` (F, 3):
    the pose stage's holds the elbow out to the side, where the fold would sweep the forearm across her body and back:
    a stiff sideways flap seen from the front); the pole goes round the shoulder with the arm. `fwd` and `left` are the
    character's unit axes in the frame of the points. Returns (wrist places (F, 3), poles (F, 3), turns (F, 4)):
    `turns` are quaternions (w, x, y, z) to turn the hand's pose by, the forearm's own turn from where it hung (its
    elbow where the pose's pole puts it, mkmmd.core.armreach.pole_elbow) SWING_LAG s ago, so the wrist stays as the
    pose has it and trails a little."""
    ts, swing = np.asarray(ts, float), np.asarray(swing, float)
    n = len(ts)
    S, W, P = np.asarray(shoulder, float), np.asarray(wrist, float).reshape(n, 3), np.asarray(pole, float).reshape(n, 3)
    fwd, left = np.asarray(fwd, float), np.asarray(left, float)
    up = np.cross(fwd, left)
    v0 = W - S
    L0 = np.clip(np.linalg.norm(v0, axis=1), abs(upper - fore) + 1e-6, upper + fore - 1e-9)
    hangs = smooth((-(v0 @ up) / L0 - SWING_HANGS[0]) / (SWING_HANGS[1] - SWING_HANGS[0]))
    w = swing * hangs
    th = np.arcsin(np.clip(w / L0, -0.95, 0.95))                   # the arm's angle about the shoulder, forward +
    bend = lambda L: np.arccos(np.clip((L * L - upper * upper - fore * fore) / (2.0 * upper * fore), -1.0, 1.0))
    e0 = bend(L0)                                                  # the elbow's bend as the arm hangs (0: straight)
    thl = np.interp(ts - SWING_LOOSE[0], ts, th)                   # the fold follows the swing
    soft = np.sqrt(thl * thl + SWING_LOOSE[1] ** 2) - SWING_LOOSE[1]   # |thl|, rounded where the arm passes its hang
    e = e0 + 0.5 * (SWING_FLEX[0] + SWING_FLEX[1]) * thl + 0.5 * (SWING_FLEX[0] - SWING_FLEX[1]) * soft
    e = np.clip(e, np.minimum(e0, SWING_BEND), math.radians(150.0))
    L = np.sqrt(upper * upper + fore * fore + 2.0 * upper * fore * np.cos(e))
    axis = np.cross(fwd, up)                                       # turning about it by +th carries down toward fwd
    side = -inner * left * (SWING_IN[0] * np.maximum(w, 0.0) - SWING_IN[1] * np.maximum(-w, 0.0))[:, None]
    far = np.linalg.norm(P - S, axis=1)                            # the walking arm's pole: behind her, as far off
    back = inner * SWING_ELBOW[0] * left - SWING_ELBOW[1] * fwd - SWING_ELBOW[2] * up
    g = (hangs * np.clip(np.asarray(walking, float), 0.0, 1.0))[:, None]
    way = (1.0 - g) * (P - S) / np.maximum(far, 1e-9)[:, None] + g * back / np.linalg.norm(back)
    Pw = S + far[:, None] * way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    th = th + g[:, 0] * math.asin(SWING_AHEAD)                     # ... and the arm hangs a little ahead
    at, poles, turns = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 4))
    for i in range(n):
        at[i] = S + _turned(v0[i] / L0[i], axis, th[i]) * L[i] + side[i]
        poles[i] = S + _turned(Pw[i] - S, axis, th[i])
        hung = W[i] - AR.pole_elbow(S, W[i], upper, fore, P[i])    # the forearm as it hung, and as it is now
        now = at[i] - AR.pole_elbow(S, at[i], upper, fore, poles[i])
        a, b = _turned(hung / np.linalg.norm(hung), axis, th[i]), now / np.linalg.norm(now)
        x = np.cross(a, b)                                         # the arm's swing, then what the elbow's fold adds
        sx = float(np.linalg.norm(x))
        more = _quat(x / sx, math.atan2(sx, float(a @ b))) if sx > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])
        turns[i] = _qmul(more, _quat(axis, th[i]))
        if i and turns[i] @ turns[i - 1] < 0:
            turns[i] = -turns[i]
    late = np.stack([np.interp(ts - SWING_LAG, ts, turns[:, c]) for c in range(4)], 1)
    return at, poles, late / np.linalg.norm(late, axis=1)[:, None]


def tumble_plan(ts, tumbles):
    """Turns of the whole body in the air about its hips: each {from, to, deg, axis} turns it `deg` degrees (360: heels
    over head and round) over from..to, eased in and out, about its left axis (`flip`; positive: head forward), its
    forward axis (`cartwheel`; positive: toward its left) or its long axis (`twist`; positive: its front toward its left),
    the turns adding up and holding after. Returns {axis: (F,) rad}; `tumble_rotations` composes them. Raises ValueError
    for a bad or overlapping tumble."""
    ts = np.asarray(ts, float)
    out = {a: np.zeros(len(ts)) for a in TUMBLE_AXES}
    end = {a: -math.inf for a in TUMBLE_AXES}
    for i, tb in enumerate(sorted(tumbles, key=lambda x: float(x["from"]) if isinstance(x, dict) and "from" in x else 0)):
        if not isinstance(tb, dict) or not {"from", "to", "deg"} <= set(tb) or set(tb) - set(TUMBLE_KEYS):
            raise ValueError(f"tumble {i}: expected {{{', '.join(TUMBLE_KEYS)}}} with from, to and deg")
        axis = tb.get("axis", "flip")
        if axis not in TUMBLE_AXES:
            raise ValueError(f"tumble {i}: axis is \"flip\", \"cartwheel\" or \"twist\", not {axis!r}")
        t0, t1 = float(tb["from"]), float(tb["to"])
        if t1 <= t0:
            raise ValueError(f"tumble {i}: from before to")
        if t0 < end[axis] - 1e-6:
            raise ValueError(f"tumble {i} at {t0:g} s starts before the {axis} before it ends ({end[axis]:g} s)")
        end[axis] = t1
        out[axis] += math.radians(float(tb["deg"])) * smooth((ts - t0) / (t1 - t0))
    return out


def tumble_rotations(turns):
    """The body's turn (F, 3, 3) in its own rest frame (x its left, y behind it, z up) from tumble_plan's angles: the
    flip about its left axis, then the cartwheel about its forward axis as the flip left it, then the twist about its
    long axis as both left it (Rx(flip) Ry(cartwheel) Rz(twist)). Flipped onto her back (flip -90), a cartwheel turns her
    flat about the vertical and a twist of 180 rolls her over onto her front."""
    f, c, w = (np.asarray(turns.get(a, 0.0), float) for a in TUMBLE_AXES)
    f, c, w = np.broadcast_arrays(f, c, w)
    n = f.shape[0] if f.ndim else 1
    f, c, w = (np.reshape(a, n) for a in (f, c, w))
    out = np.tile(np.eye(3), (n, 1, 1))
    for a, i, j in ((f, 1, 2), (c, 2, 0), (w, 0, 1)):     # about x (y -> z), y (z -> x), z (x -> y): right-handed
        R = np.tile(np.eye(3), (n, 1, 1))
        R[:, i, i], R[:, j, j], R[:, i, j], R[:, j, i] = np.cos(a), np.cos(a), -np.sin(a), np.sin(a)
        out = out @ R
    return out
