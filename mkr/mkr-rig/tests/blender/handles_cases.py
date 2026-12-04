"""Bezier handle cases for mkr-rig's `handles` module: what Blender's `FCurve.update()` does to keys and handles.

Run: bl -b --factory-startup --python handles_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/<family>_<k>.json (under 300 KB) is {"cases": [case, ...]}:
{"name", "family", "method": "add"|"insert", "smoothing": FCurve.auto_smoothing, "extrapolation",
 "mods": [{"type", ...settings}, ...] (the curve's modifiers in order),
 "in": the curve just before `update()`, in Blender's key order: {"f", "v": frames and values, "lt", "rt": handle
       types (RNA: FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4), "ip": interpolations (CONSTANT 0, LINEAR 1,
       BEZIER 2), "lx", "ly", "rx", "ry": the stored handles},
 "out": the same after `update()`}.
Numbers are Blender's 32-bit floats written in their shortest form (read them back through f32).

Curves are built as mk's `keys.set_fcurve` builds them (`fcurves.new`, `keyframe_points.add`, `foreach_set` of `co`,
`interpolation` and for Bezier keys both handle types AUTO_CLAMPED, then `update()`), or by `keyframe_points.insert`,
or with other handle types and stored handles set before the update.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py handles` after it.
"""

import json
import os
import random
import sys

import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)

TYPES = ["FREE", "AUTO", "VECTOR", "ALIGNED", "AUTO_CLAMPED"]
T = {t: i for i, t in enumerate(TYPES)}
IP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}
AC = "AUTO_CLAMPED"

obj = bpy.data.objects.new("probe", None)
bpy.context.scene.collection.objects.link(obj)
obj.animation_data_create()
action = bpy.data.actions.new("probe")
obj.animation_data.action = action

# What a new curve gets in the Blender mk starts (the user's preferences; the factory settings say the same).
NEW_SMOOTHING = bpy.context.preferences.edit.fcurve_new_auto_smoothing
print("fcurve_new_auto_smoothing", NEW_SMOOTHING)


def f32(x):
    return float(np.float32(x))


def short(a):
    return [float(str(np.float32(x))) for x in a]


def state(fc):
    kp = fc.keyframe_points
    n = len(kp)

    def get(attr, k, dtype):
        a = np.empty(n * k, dtype)
        kp.foreach_get(attr, a)
        return a

    co = get("co", 2, np.float32)
    hl = get("handle_left", 2, np.float32)
    hr = get("handle_right", 2, np.float32)
    return {"f": short(co[0::2]), "v": short(co[1::2]),
            "lt": get("handle_left_type", 1, np.int32).tolist(), "rt": get("handle_right_type", 1, np.int32).tolist(),
            "ip": get("interpolation", 1, np.int32).tolist(),
            "lx": short(hl[0::2]), "ly": short(hl[1::2]), "rx": short(hr[0::2]), "ry": short(hr[1::2])}


def new_curve(smoothing=None, extrapolation=None, mods=()):
    for fc in list(action.fcurves):
        action.fcurves.remove(fc)
    fc = action.fcurves.new("location", index=0)
    if smoothing is not None:
        fc.auto_smoothing = smoothing
    if extrapolation is not None:
        fc.extrapolation = extrapolation
    for m in mods:
        md = fc.modifiers.new(m["type"])
        for k, v in m.items():
            if k != "type":
                setattr(md, k, v)
    return fc


def modifiers(fc):
    """The curve's modifiers as they are (Blender refuses a Cycles modifier anywhere but first)."""
    out = []
    for m in fc.modifiers:
        d = {"type": m.type, "mute": m.mute, "active": m.active, "use_restricted_range": m.use_restricted_range,
             "use_influence": m.use_influence, "influence": m.influence}
        if m.type == "CYCLES":
            d.update(mode_before=m.mode_before, mode_after=m.mode_after, cycles_before=m.cycles_before,
                     cycles_after=m.cycles_after)
        out.append(d)
    return out


def finish(name, family, fc, method, mods):
    before = state(fc)
    fc.update()
    return {"name": name, "family": family, "method": method, "smoothing": fc.auto_smoothing,
            "extrapolation": fc.extrapolation, "mods": modifiers(fc), "in": before, "out": state(fc)}


def set_fcurve(name, family, frames, values, interp="BEZIER", extrapolation=None):
    """mk's keys.set_fcurve, on a new curve."""
    fc = new_curve(extrapolation=extrapolation)
    frames = np.asarray(frames, float)
    values = np.asarray(values, float)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(len(frames))
    co = np.empty(2 * len(frames))
    co[0::2], co[1::2] = frames, values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", [IP[interp]] * len(frames))
    if interp == "BEZIER":
        fc.keyframe_points.foreach_set("handle_left_type", [4] * len(frames))
        fc.keyframe_points.foreach_set("handle_right_type", [4] * len(frames))
    return finish(name, family, fc, "add", [])


def build(name, family, keys, smoothing, extrapolation="CONSTANT", types=None, interps=None, pre=None, mods=(),
          method="add"):
    """A curve with the given keys (in writing order), types, interpolations and stored handles, then update()."""
    n = len(keys)
    types = types or [(AC, AC)] * n
    interps = interps or ["BEZIER"] * n
    fc = new_curve(smoothing, extrapolation, mods)
    if method == "add":
        fc.keyframe_points.add(n)
        fc.keyframe_points.foreach_set("co", [c for k in keys for c in k])
        fc.keyframe_points.foreach_set("interpolation", [IP[i] for i in interps])
        fc.keyframe_points.foreach_set("handle_left_type", [T[t[0]] for t in types])
        fc.keyframe_points.foreach_set("handle_right_type", [T[t[1]] for t in types])
        if pre:
            for kp, h in zip(fc.keyframe_points, pre):
                if h is not None:
                    kp.handle_left = h[:2]
                    kp.handle_right = h[2:]
    else:
        for j, (x, y) in enumerate(keys):
            kp = fc.keyframe_points.insert(x, y, options={"FAST"})
            kp.handle_left_type, kp.handle_right_type = types[j]
            kp.interpolation = interps[j]
            if pre and pre[j] is not None:
                kp.handle_left = pre[j][:2]
                kp.handle_right = pre[j][2:]
    return finish(name, family, fc, method, mods)


# ---- the frames and values a build writes ----------------------------------------------------------------------

def frames_of(kind, n):
    x = float(rng.randint(-50, 300)) if kind in ("int", "huge") else rng.uniform(-50, 3000)
    xs = []
    for _ in range(n):
        xs.append(x)
        if kind == "int":
            x += rng.choice([1, 1, 1, 2, 3, 5, 10])
        elif kind == "frac":
            x += rng.uniform(0.02, 3.0)
        elif kind == "tiny":  # 1e-3 apart merges; 0.011 apart stays
            x += rng.choice([0.001, 0.004, 0.011, 0.02, 0.5, 1.0])
        elif kind == "huge":
            x += rng.choice([100.0, 250.0, 500.0, 1.0])
        else:
            x += rng.choice([0.011, 1.0, 7.5, 300.0, 0.05, 2.0])
    return xs


def values_of(kind, xs):
    out = []
    for x in xs:
        if kind == "smooth":
            y = 3.0 * np.sin(x * 0.1)
        elif kind == "steep":
            y = rng.choice([0.0, 10.0, -10.0, 5.0]) + rng.uniform(-0.01, 0.01)
        elif kind == "flat":
            y = 1.0 if rng.random() < 0.7 else 1.0 + rng.uniform(-1, 1)
        elif kind == "repeat":
            y = rng.choice([0.0, 0.5, 1.0])
        elif kind == "big":
            y = rng.uniform(-1e6, 1e6)
        elif kind == "small":
            y = rng.uniform(-1e-6, 1e-6)
        elif kind == "monotone":
            y = (out[-1] if out else 0.0) + rng.choice([0.0, rng.uniform(0, 1e-3), rng.uniform(0.01, 3), 50.0])
        else:
            y = rng.uniform(-1, 1)
        out.append(y)
    return out


FRAME_KINDS = ["int", "frac", "tiny", "huge", "mixed"]
VALUE_KINDS = ["smooth", "steep", "flat", "repeat", "big", "small", "monotone", "noise"]

groups = {}

# The build: set_fcurve's curves.
cases = []
for i in range(160):
    n = rng.choice([2, 2, 3, 4, 5, 8, 12, 30, 30, 60, 120, 250])
    fk, vk = FRAME_KINDS[i % 5], VALUE_KINDS[(i // 5) % len(VALUE_KINDS)]
    xs = frames_of(fk, n)
    ys = values_of(vk, xs)
    if i % 7 == 3:  # written out of frame order
        perm = list(range(n))
        rng.shuffle(perm)
        xs, ys = [xs[j] for j in perm], [ys[j] for j in perm]
    ext = "LINEAR" if i % 6 == 5 else None
    interp = "BEZIER" if i % 10 else rng.choice(["LINEAR", "CONSTANT"])
    cases.append(set_fcurve(f"build_{fk}_{vk}_{i}", "build", xs, ys, interp, ext))
groups["build"] = cases

# The build's curves made by keyframe_points.insert (FAST) instead, then update().
cases = []
for i in range(40):
    n = rng.choice([2, 3, 5, 12, 30, 60])
    fk, vk = FRAME_KINDS[i % 5], VALUE_KINDS[(i // 5) % len(VALUE_KINDS)]
    xs = frames_of(fk, n)
    ys = values_of(vk, xs)
    keys = [(x, y) for x, y in zip(xs, ys)]
    rng.shuffle(keys)
    cases.append(build(f"insert_{fk}_{vk}_{i}", "insert", keys, NEW_SMOOTHING, method="insert"))
groups["insert"] = cases

# Long curves (thousands of keys), one a file.
for i, (n, fk, vk) in enumerate([(2500, "int", "noise"), (2000, "frac", "steep"), (1500, "mixed", "monotone")]):
    xs = frames_of(fk, n)
    groups[f"long{i}"] = [set_fcurve(f"long_{fk}_{vk}_{i}", "build", xs, values_of(vk, xs))]


# ---- every handle type ---------------------------------------------------------------------------------------

def stored(xs, ys, j, rng, odd=True):
    gl = xs[j] - xs[j - 1] if j > 0 else 2.0
    gr = xs[j + 1] - xs[j] if j + 1 < len(xs) else 2.0
    u = rng.random()
    if odd and u < 0.08:  # at the key: length 0
        return [xs[j], ys[j], xs[j], ys[j]]
    if odd and u < 0.2:  # either handle possibly on the wrong side
        return [xs[j] + rng.uniform(-0.5, 0.5) * gl, ys[j] + rng.uniform(-3, 3),
                xs[j] + rng.uniform(-0.5, 0.5) * gr, ys[j] + rng.uniform(-3, 3)]
    return [xs[j] - rng.uniform(0.05, 1.4) * gl, ys[j] + rng.uniform(-3, 3),
            xs[j] + rng.uniform(0.05, 1.4) * gr, ys[j] + rng.uniform(-3, 3)]


def random_keys(n):
    x = rng.uniform(-10, 10)
    xs = []
    for _ in range(n):
        xs.append(f32(x))
        x += rng.choice([rng.uniform(0.02, 1), rng.uniform(1, 10), rng.uniform(0.011, 40)])
    vs = rng.choice([1.0, 1.0, 1e-6, 1e6])
    ys = [f32((rng.uniform(-5, 5) if rng.random() < 0.7 else 0.0) * vs) for _ in range(n)]
    return xs, ys


CYCLES = {"type": "CYCLES"}


def cyc_variants():
    return rng.choice([
        [CYCLES], [CYCLES], [{"type": "CYCLES", "mode_before": "REPEAT_OFFSET", "mode_after": "REPEAT_OFFSET"}],
        [{"type": "CYCLES", "mode_before": "MIRROR"}], [{"type": "CYCLES", "cycles_after": 2}],
        [{"type": "CYCLES", "use_restricted_range": True, "frame_start": 0.0, "frame_end": 10.0}],
        [{"type": "CYCLES", "mute": True}], [{"type": "CYCLES", "active": False}],
        [{"type": "CYCLES", "use_influence": True, "influence": 1.0}],
        [{"type": "NOISE"}, CYCLES], [CYCLES, {"type": "NOISE", "strength": 0.0}],
    ])


for smoothing, family, count in [("NONE", "none", 360), ("CONT_ACCEL", "accel_mixed", 60)]:
    cases = []
    for i in range(count):
        n = rng.choice([1, 2, 2, 3, 4, 5, 6, 8])
        xs, ys = random_keys(n)
        pool = TYPES if i % 4 else rng.choice([["AUTO", AC], ["AUTO", AC, "VECTOR"], ["FREE", "ALIGNED", AC]])
        types = [(rng.choice(pool), rng.choice(pool)) for _ in range(n)]
        pre = [[f32(v) for v in stored(xs, ys, j, rng)] for j in range(n)]
        interps = [rng.choice(["BEZIER", "BEZIER", "LINEAR", "CONSTANT"]) for _ in range(n)]
        mods = cyc_variants() if rng.random() < 0.3 else []
        cases.append(build(f"{family}_{i}", family, list(zip(xs, ys)), smoothing, rng.choice(["CONSTANT", "LINEAR"]),
                           types, interps, pre, mods))
    groups[family] = cases

# Continuous acceleration, all AUTO or all AUTO_CLAMPED: awkward gaps and values, both ends, cyclic.
cases = []
for i in range(220):
    n = rng.choice([2, 3, 4, 6, 9, 15, 40])
    t = AC if i % 3 else "AUTO"
    if i % 2:
        xs, ys = random_keys(n)
    else:
        xs = frames_of(rng.choice(FRAME_KINDS), n)
        ys = values_of(rng.choice(VALUE_KINDS), xs)
        xs, ys = [f32(x) for x in xs], [f32(y) for y in ys]
    mods = cyc_variants() if i % 4 == 1 else []
    pre = [[f32(v) for v in stored(xs, ys, j, rng, odd=False)] for j in range(n)] if i % 5 == 0 else None
    interps = [rng.choice(["BEZIER", "LINEAR", "CONSTANT"]) for _ in range(n)] if i % 7 == 0 else None
    cases.append(build(f"accel_{t.lower()}_{i}", "accel", list(zip(xs, ys)), "CONT_ACCEL",
                       rng.choice(["CONSTANT", "LINEAR"]), [(t, t)] * n, interps, pre, mods))
groups["accel"] = cases

# The keys themselves: written out of order, on one frame, a hair apart, in runs; with stored handles that move.
cases = []
for i in range(90):
    base = rng.choice([0.0, 2.0, 2.5, 13.0, 1001.0, -7.25, 2999.0])
    xs = [base + rng.choice([-3.0, -1.0, 1.0, 3.0, 4.0])]
    for _ in range(rng.randint(2, 7)):
        xs.append(xs[-1] + rng.choice([0.0, 1e-6, 1e-3, 0.004, 0.006, 0.0099, 0.01, 0.0101, 0.011, 0.1, 1.0]))
    xs += [base + rng.choice([-1.0, 1.0]) * rng.uniform(0, 0.02) for _ in range(rng.randint(0, 3))]
    if rng.random() < 0.3:  # whole frames among them
        xs.append(float(round(base)))
    xs = [f32(x) for x in xs]
    if rng.random() < 0.6:
        rng.shuffle(xs)
    n = len(xs)
    ys = [f32(rng.uniform(-3, 3)) for _ in range(n)]
    smoothing = rng.choice(["NONE", "CONT_ACCEL"])
    pool = [AC] if smoothing == "CONT_ACCEL" else TYPES
    types = [(rng.choice(pool), rng.choice(pool)) for _ in range(n)]
    interps = [rng.choice(["BEZIER", "LINEAR", "CONSTANT"]) for _ in range(n)]
    pre = [[f32(v) for v in (xs[j] - rng.uniform(0.001, 0.5), ys[j] + rng.uniform(-1, 1),
                             xs[j] + rng.uniform(0.001, 0.5), ys[j] + rng.uniform(-1, 1))] for j in range(n)]
    cases.append(build(f"keys_{i}", "keys", list(zip(xs, ys)), smoothing, rng.choice(["CONSTANT", "LINEAR"]),
                       types, interps, pre))
groups["keys"] = cases

# End keys at large and fractional frames (Blender's 32-bit order of operations shows in a handle's last bit): the
# first and last keys of curves near frames 600.5 and 1358, spans tiny to hundreds of frames, every automatic and
# vector type and ALIGNED, both smoothings, both extrapolations, some cyclic; handles at the key as a stage writes them.
cases = []
for i in range(320):
    n = rng.choice([2, 2, 3, 3, 4, 6])
    x = rng.choice([600.5, 1358.0, 1358.6666, 600.5 - rng.uniform(0, 1500), rng.uniform(-3000, 3000),
                    float(rng.randint(-2000, 2000)) + rng.choice([0.0, 0.5, 0.25, 0.75])])
    xs = []
    for _ in range(n):
        xs.append(f32(x))
        x += rng.choice([rng.uniform(0.011, 0.1), rng.uniform(0.5, 5.0), rng.uniform(10, 1500), float(rng.randint(1, 900)),
                         rng.randint(1, 50) + 0.5, 1.0 / 3.0 * rng.randint(1, 3000)])
    if rng.random() < 0.5:  # the window's closing key last
        shift = 600.5 - xs[-1]
        xs = [f32(v + shift) for v in xs]
    ys = [f32(rng.uniform(-3, 3) * rng.choice([1.0, 1.0, 1e-3, 1e3])) for _ in range(n)]
    smoothing = rng.choice(["NONE", "CONT_ACCEL"])
    t = rng.choice(["AUTO", AC, AC, "VECTOR", "ALIGNED"])
    if smoothing == "CONT_ACCEL" and t not in ("AUTO", AC):
        smoothing = "NONE"
    if smoothing == "NONE" and i % 3 == 0:
        types = [(rng.choice(["AUTO", AC, "VECTOR", "ALIGNED"]), rng.choice(["AUTO", AC, "VECTOR", "ALIGNED"]))
                 for _ in range(n)]
    else:
        types = [(t, t)] * n
    pre = [[xs[j], ys[j], xs[j], ys[j]] for j in range(n)]
    mods = [CYCLES] if rng.random() < 0.15 else []
    cases.append(build(f"ends_{i}", "ends", list(zip(xs, ys)), smoothing, rng.choice(["CONSTANT", "LINEAR"]), types,
                       None, pre, mods))
groups["ends"] = cases

for name, cs in groups.items():
    part, size = [], 0
    k = 0
    for c in cs + [None]:
        s = len(json.dumps(c, separators=(",", ":"))) if c is not None else 0
        if c is None or (part and size + s > 280_000):
            path = os.path.join(OUT, f"{name}_{k}.json")
            with open(path, "w") as f:
                json.dump({"cases": part}, f, separators=(",", ":"))
            print(path, len(part), os.path.getsize(path))
            part, size, k = [], 0, k + 1
        if c is not None:
            part.append(c)
            size += s
