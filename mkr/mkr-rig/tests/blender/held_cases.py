"""Stepped-hold cases for mkr-rig's `held` module: the stepped stage's own `hold_all` (mkmmd/blender/build/stepped.py,
imported from this worktree) run in Blender on synthetic curves.

Run: bl -b --factory-startup --python held_cases.py -- OUTDIR
     bl -b --factory-startup --python held_cases.py -- --bench N   (times hold_all on N curves of the bench's shape)

Seeded: writes the same cases again. Each OUTDIR/<group>.json is {"cases": [case, ...]}, a case being
{"name", "extrapolation", "smoothing", "discrete", "integer", "windows": [{"from", "to", "steps"}], "before": keys, "after": keys},
keys being rows [frame, value, left_x, left_y, right_x, right_y, interpolation, left_type, right_type, easing, back,
amplitude, period] (Blender's codes: interpolation CONSTANT 0, LINEAR 1, BEZIER 2; handle types FREE 0, AUTO 1,
VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4) as Blender stores them before and after `hold_all(fc, windows)`. A strip clock
case also has "strip": [frame_start, frame_end, action_frame_start, action_frame_end] and its "before" is the clock
`_clock` keyed.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py held` after it.
"""

import json
import os
import random
import sys
import time

import bpy

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, WT)
from mkmmd.blender.build import stepped  # noqa: E402
from mkmmd.core import stepped as STP  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:]
rng = random.Random(20261204)

INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}
HANDLE = {"FREE": 0, "AUTO": 1, "VECTOR": 2, "ALIGNED": 3, "AUTO_CLAMPED": 4}
HANDLE_TYPES = list(HANDLE)
EASING = {"AUTO": 0, "EASE_IN": 1, "EASE_OUT": 2, "EASE_IN_OUT": 3}

obj = bpy.data.objects.new("probe", None)
bpy.context.scene.collection.objects.link(obj)
obj.animation_data_create()
action = bpy.data.actions.new("probe")
obj.animation_data.action = action


def rows(fc):
    out = []
    for kp in fc.keyframe_points:
        out.append([kp.co[0], kp.co[1], kp.handle_left[0], kp.handle_left[1], kp.handle_right[0], kp.handle_right[1],
                    INTERP[kp.interpolation], HANDLE[kp.handle_left_type], HANDLE[kp.handle_right_type],
                    EASING[kp.easing], kp.back, kp.amplitude, kp.period])
    return out


def clear():
    for fc in list(action.fcurves):
        action.fcurves.remove(fc)


def build(xs, ys, interps, types, extrapolation, path="location", index=0, smoothing=None):
    """A curve written as the stage and `keys.set_fcurve` write one; handles of FREE and ALIGNED keys set off the key."""
    fc = action.fcurves.new(path, index=index)
    kp = fc.keyframe_points
    kp.add(len(xs))
    for k, p in enumerate(kp):
        p.co = (xs[k], ys[k])
        p.interpolation = interps[k]
        p.handle_left_type, p.handle_right_type = types[k]
        p.handle_left = (xs[k] - rng.uniform(0.2, 3.0), ys[k] + rng.uniform(-2.0, 2.0))
        p.handle_right = (xs[k] + rng.uniform(0.2, 3.0), ys[k] + rng.uniform(-2.0, 2.0))
        p.back, p.amplitude, p.period = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
        p.easing = rng.choice(list(EASING))
    fc.extrapolation = extrapolation
    if smoothing is not None:
        fc.auto_smoothing = smoothing
    fc.update()
    return fc


def window(f0, f1, on=()):
    return {"from": f0, "to": f1, "steps": STP.phased(f0, f1, 60.0, rng.choice([12.0, 12.0, 24.0, 7.0]), on)}


def case(name, fc, windows, discrete=False, integer=False):
    before = rows(fc)
    stepped.hold_all(fc, windows)
    return {"name": name, "extrapolation": fc.extrapolation, "smoothing": fc.auto_smoothing, "discrete": discrete,
            "integer": integer,
            "windows": [{"from": w["from"], "to": w["to"], "steps": list(map(float, w["steps"]))} for w in windows],
            "before": before, "after": rows(fc)}


def random_curve(n, interp_pool, type_pool, half=False, start=None):
    x = float(start if start is not None else rng.randint(-5, 20))
    xs = []
    for _ in range(n):
        xs.append(x)
        x += rng.choice([1.0, 2.0, 3.0, 5.0, 8.0, 15.0]) if not half else rng.choice([0.5, 1.5, 2.5, 3.7, 6.25, 11.0])
    amp = rng.choice([0.01, 1.0, 5.0, 40.0])
    ys = [rng.uniform(-amp, amp) for _ in range(n)]
    if rng.random() < 0.2:  # a flat stretch
        a = rng.randrange(n)
        for k in range(a, min(n, a + 3)):
            ys[k] = ys[a]
    interps = [rng.choice(interp_pool) for _ in range(n)]
    types = [(rng.choice(type_pool), rng.choice(type_pool)) for _ in range(n)]
    return xs, ys, interps, types


def windows_for(xs):
    """Windows at awkward places relative to keys `xs`: a list of window lists."""
    lo, hi = int(xs[0]), int(xs[-1]) + 1
    out = []
    k = rng.randrange(len(xs))
    out.append([window(int(round(xs[k])), int(round(xs[k])) + rng.randint(3, 30))])          # starting on a key
    if k + 1 < len(xs) and xs[k + 1] - xs[k] > 3:
        a = int(xs[k]) + 1
        out.append([window(a, max(a + 1, int(xs[k + 1])))])                                 # between two keys
    out.append([window(lo - rng.randint(2, 10), lo + rng.randint(2, 20))])                   # over the first key
    out.append([window(hi - rng.randint(2, 20), hi + rng.randint(2, 10))])                   # over the last key
    a = rng.randint(lo, hi)
    b = a + rng.randint(3, 25)
    out.append([window(a, b), window(b, b + rng.randint(3, 25))])                           # two touching
    a = rng.randint(lo - 5, hi)
    b = a + rng.randint(5, 20)
    c = b + rng.randint(8, 30)
    out.append([window(a, b), window(c, c + rng.randint(3, 25))])                           # two apart
    out.append([window(hi + 20, hi + 40)])                                                  # past every key
    out.append([window(lo, hi + 1, on=[rng.uniform(lo, hi), rng.uniform(lo, hi)])])        # re-phased, the whole curve
    return out


def groups():
    g = {}
    for interp_pool, label in [(["CONSTANT"], "constant"), (["LINEAR"], "linear"), (["BEZIER"], "bezier"),
                               (["CONSTANT", "LINEAR", "BEZIER"], "mixed"), (["CONSTANT", "LINEAR"], "steps")]:
        cases = []
        for c in range(6):
            half = c % 2 == 1
            n = rng.choice([1, 2, 3, 5, 9, 14])
            type_pool = HANDLE_TYPES if c >= 2 else ["AUTO_CLAMPED"]
            xs, ys, interps, types = random_curve(n, interp_pool, type_pool, half=half)
            for e, ext in enumerate(["CONSTANT", "LINEAR"]):
                for wi, ws in enumerate(windows_for(xs)):
                    clear()
                    # The build's curves: CONT_ACCEL, AUTO_CLAMPED (c 0); every handle type without smoothing (c 1 to 4);
                    # CONT_ACCEL with mixed types (c 5: `handles` refuses it).
                    fc = build(xs, ys, interps, types, ext, smoothing="CONT_ACCEL" if c in (0, 5) else "NONE")
                    cases.append(case(f"{label}_{c}_{ext.lower()}_{wi}", fc, ws))
        g[label] = cases

    # Integer and boolean properties: their curves round (and hold) their values.
    cases = []
    for path, discrete in [("hide_render", True), ("pass_index", False)]:
        for c in range(4):
            clear()
            x = float(rng.randint(1, 5))
            for k in range(rng.randint(2, 7)):
                setattr(obj, path, (k % 2 == 0) if discrete else rng.randint(0, 9))
                obj.keyframe_insert(path, frame=x)
                x += rng.randint(1, 9)
            fc = action.fcurves.find(path)
            fc.extrapolation = rng.choice(["CONSTANT", "LINEAR"])
            for kp in fc.keyframe_points:
                kp.interpolation = rng.choice(list(INTERP))
                if not discrete:
                    kp.co[1] += rng.uniform(-0.6, 0.6)
            fc.update()
            xs = [kp.co[0] for kp in fc.keyframe_points]
            ws = rng.choice(windows_for(xs))
            cases.append(case(f"{path}_{c}", fc, ws, discrete=discrete, integer=True))
    g["typed"] = cases

    # A long linear curve (the bench's kind): a key a frame, three windows.
    cases = []
    for c in range(3):
        clear()
        n = 200
        xs = [1.0 + k for k in range(n)]
        ys = [rng.uniform(-3, 3) for _ in range(n)]
        fc = build(xs, ys, ["LINEAR"] * n, [("AUTO_CLAMPED", "AUTO_CLAMPED")] * n, "CONSTANT")
        ws = [window(10, 50), window(50, 90), window(130, 190)] if c == 0 else \
            [window(5 + 7 * c, 60), window(80, 120 + c), window(150, 205)]
        cases.append(case(f"dense_{c}", fc, ws))
    g["dense"] = cases

    # NLA strips' clocks: the strip's time keyed by `_clock`, held in the windows over it.
    cases = []
    for c in range(4):
        clear()
        act = bpy.data.actions.new(f"motion{c}")
        fcm = act.fcurves.new("location", index=1)
        fcm.keyframe_points.insert(1.0, 0.0)
        fcm.keyframe_points.insert(rng.uniform(30, 90), 1.0)
        ob = bpy.data.objects.new(f"strip_owner{c}", None)
        bpy.context.scene.collection.objects.link(ob)
        ob.animation_data_create()
        tr = ob.animation_data.nla_tracks.new()
        start = rng.choice([1.0, 7.0, 12.5])
        s = tr.strips.new(f"s{c}", int(start), act)
        s.frame_start_ui = start
        s.scale = rng.choice([1.0, 1.0, 0.75])
        clock = stepped._clock(s)
        a = int(s.frame_start) + rng.randint(-5, 10)
        ws = [window(a, a + rng.randint(10, 30))]
        if c % 2:
            b = ws[0]["to"] + rng.randint(0, 10)
            ws.append(window(b, b + rng.randint(5, 20)))
        ca = case(f"strip_clock_{c}", clock, ws)
        ca["strip"] = [s.frame_start, s.frame_end, s.action_frame_start, s.action_frame_end]
        cases.append(ca)
    g["clock"] = cases
    return g


def bench(n):
    """hold_all on `n` curves of 30 keys (a key every 10 frames; one in ten Bezier) with two windows, timed."""
    clear()
    curves = []
    for c in range(n):
        fc = action.fcurves.new(f'["p{c}"]', index=0)
        kp = fc.keyframe_points
        kp.add(30)
        co = []
        for k in range(30):
            co += [1.0 + 10.0 * k, float(__import__("math").sin(0.37 * c + 0.5 * k) * (1 + c % 7))]
        kp.foreach_set("co", co)
        kp.foreach_set("interpolation", [2 if c % 10 == 0 else 1] * 30)
        fc.update()
        curves.append(fc)
    ws = [{"from": 40, "to": 100, "steps": STP.steps(40, 100, 60.0, 12.0)},
          {"from": 150, "to": 230, "steps": STP.steps(150, 230, 60.0, 12.0)}]
    t = time.perf_counter()
    for fc in curves:
        stepped.hold_all(fc, ws)
    dt = time.perf_counter() - t
    print(f"held bench: hold_all on {n} curves of 30 keys, 2 windows: {dt:.3f} s ({dt / n * 1e3:.3f} ms a curve)")


if ARGS and ARGS[0] == "--bench":
    bench(int(ARGS[1]))
else:
    out = ARGS[0]
    os.makedirs(out, exist_ok=True)
    for name, cases in groups().items():
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump({"cases": cases}, f, separators=(",", ":"))
        print(name, len(cases), "cases")
