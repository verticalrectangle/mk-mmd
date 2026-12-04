"""Animation curve cases for mkr-rig's `fcurve` module, from Blender's own `FCurve.evaluate`.

Run: bl -b --factory-startup --python fcurve_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/<group>.json is {"cases": [case, ...]}, a case being
{"name", "extrapolation": "CONSTANT"|"LINEAR", "discrete": bool, "integer": bool,
 "keys": [[frame, value, left_x, left_y, right_x, right_y, interpolation], ...],
 "frames": [...], "values": [...]} with the keys as Blender stores them (handles after its own recalculation) and
`values[i] = fcurve.evaluate(frames[i])`.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py fcurve` after it.
"""

import json
import os
import random
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)

HANDLE_TYPES = ["AUTO", "AUTO_CLAMPED", "VECTOR", "ALIGNED", "FREE"]
INTERPOLATIONS = ["CONSTANT", "LINEAR", "BEZIER"]

obj = bpy.data.objects.new("probe", None)
bpy.context.scene.collection.objects.link(obj)
obj.animation_data_create()
action = bpy.data.actions.new("probe")
obj.animation_data.action = action


def f32(x):
    import struct

    return struct.unpack("<f", struct.pack("<f", x))[0]


def record(name, fc, frames, discrete=False, integer=False):
    keys = []
    for kp in fc.keyframe_points:
        keys.append([kp.co[0], kp.co[1], kp.handle_left[0], kp.handle_left[1],
                     kp.handle_right[0], kp.handle_right[1], kp.interpolation])
    frames = [f32(f) for f in frames]
    values = [fc.evaluate(f) for f in frames]
    return {"name": name, "extrapolation": fc.extrapolation, "discrete": discrete, "integer": integer,
            "keys": keys, "frames": frames, "values": values}


def probe_frames(fc, step=0.25, extra=40):
    xs = [kp.co[0] for kp in fc.keyframe_points]
    lo, hi = min(xs) - 3.0, max(xs) + 3.0
    frames = []
    f = lo
    while f <= hi:
        frames.append(f)
        f += step
    for x in xs:  # on a key, within and just outside Blender's 1e-4 "on a key" threshold
        frames += [x, x - 5e-5, x + 5e-5, x - 3e-4, x + 3e-4, x + 1e-3]
    frames += [rng.uniform(lo, hi) for _ in range(extra)]
    return sorted(frames)


def new_curve(path="location", index=0):
    for fc in list(action.fcurves):
        action.fcurves.remove(fc)
    return action.fcurves.new(path, index=index)


def build(frames, values, interps, handle_types, extrapolation, free_handles=None):
    """A curve with the keys given; `free_handles[i]` = ((lx, ly), (rx, ry)) offsets set after Blender's update."""
    fc = new_curve()
    fc.keyframe_points.add(len(frames))
    for kp, x, y, ip, (hl, hr) in zip(fc.keyframe_points, frames, values, interps, handle_types):
        kp.co = (x, y)
        kp.interpolation = ip
        kp.handle_left_type = hl
        kp.handle_right_type = hr
    fc.extrapolation = extrapolation
    fc.update()
    if free_handles:
        for kp, fh in zip(fc.keyframe_points, free_handles):
            if fh is None:
                continue
            (lx, ly), (rx, ry) = fh
            if lx is not None:
                kp.handle_left = (kp.co[0] + lx, kp.co[1] + ly)
            if rx is not None:
                kp.handle_right = (kp.co[0] + rx, kp.co[1] + ry)
        fc.update()
    return fc


def random_keys(n, fractional, scale):
    xs, x = [], rng.uniform(-10, 10)
    if not fractional:
        x = float(round(x))
    for _ in range(n):
        xs.append(x)
        step = rng.uniform(0.3, 6.0) if fractional else float(rng.randint(1, 6))
        x += step
    ys = [rng.uniform(-scale, scale) for _ in range(n)]
    return xs, ys


def random_curve(n, fractional, scale, overlap):
    xs, ys = random_keys(n, fractional, scale)
    interps = [rng.choice(INTERPOLATIONS) for _ in range(n)]
    types = [(rng.choice(HANDLE_TYPES), rng.choice(HANDLE_TYPES)) for _ in range(n)]
    free = []
    for i in range(n):
        hl, hr = types[i]
        left = right = (None, None)
        reach = 2.5 if overlap else 0.8  # handle length in time against the gap to the neighbour
        if hl in ("FREE", "ALIGNED") and rng.random() < 0.8:
            gap = xs[i] - xs[i - 1] if i > 0 else 2.0
            left = (-rng.uniform(0.05, reach) * gap, rng.uniform(-scale, scale))
        if hr in ("FREE", "ALIGNED") and rng.random() < 0.8:
            gap = xs[i + 1] - xs[i] if i + 1 < n else 2.0
            right = (rng.uniform(0.05, reach) * gap, rng.uniform(-scale, scale))
        free.append((left, right))
    ext = rng.choice(["CONSTANT", "LINEAR"])
    return build(xs, ys, interps, types, ext, free)


groups = {}

# Mixed curves: random interpolation per key, every handle type, both extrapolations.
cases = []
for i in range(14):
    fc = random_curve(rng.randint(3, 9), fractional=(i % 2 == 1), scale=rng.choice([1.0, 5.0, 300.0]), overlap=False)
    cases.append(record(f"mixed_{i}", fc, probe_frames(fc)))
groups["mixed"] = cases

# Handles longer than the segment: Blender's correction of overlapping handles.
cases = []
for i in range(14):
    fc = random_curve(rng.randint(2, 7), fractional=(i % 2 == 1), scale=rng.choice([1.0, 10.0]), overlap=True)
    for kp in fc.keyframe_points:
        kp.interpolation = "BEZIER"
    cases.append(record(f"overlap_{i}", fc, probe_frames(fc)))
groups["overlap"] = cases

# Free handles pointing the wrong way in time (a right handle before its key, a left after).
cases = []
for i in range(8):
    xs, ys = random_keys(rng.randint(2, 5), fractional=True, scale=3.0)
    n = len(xs)
    free = []
    for j in range(n):
        free.append(((rng.uniform(-0.5, 1.5), rng.uniform(-3, 3)), (rng.uniform(-1.5, 0.5), rng.uniform(-3, 3))))
    fc = build(xs, ys, ["BEZIER"] * n, [("FREE", "FREE")] * n, rng.choice(["CONSTANT", "LINEAR"]), free)
    cases.append(record(f"backward_{i}", fc, probe_frames(fc)))
groups["backward"] = cases

# One and two keys, each interpolation and extrapolation; flat Bezier segments.
cases = []
for ip in INTERPOLATIONS:
    for ext in ["CONSTANT", "LINEAR"]:
        for ht in ["AUTO_CLAMPED", "FREE", "VECTOR"]:
            fh = [((-1.0, 0.7), (1.5, -0.4))] if ht == "FREE" else None
            fc = build([3.5], [2.0], [ip], [(ht, ht)], ext, fh)
            cases.append(record(f"one_{ip}_{ext}_{ht}", fc, probe_frames(fc, extra=5)))
            fh2 = [((-1.0, 0.7), (1.5, -0.4)), ((-0.6, 1.2), (2.0, 0.5))] if ht == "FREE" else None
            fc = build([1.0, 4.25], [-1.0, 3.0], [ip, ip], [(ht, ht)] * 2, ext, fh2)
            cases.append(record(f"two_{ip}_{ext}_{ht}", fc, probe_frames(fc, extra=10)))
fc = build([0.0, 5.0, 9.0], [1.5, 1.5, 1.5], ["BEZIER"] * 3, [("AUTO_CLAMPED", "AUTO_CLAMPED")] * 3, "LINEAR")
cases.append(record("flat_bezier", fc, probe_frames(fc)))
fc = build([0.0, 2.0, 2.00015, 6.0], [0.0, 1.0, -1.0, 2.0], ["CONSTANT", "LINEAR", "LINEAR", "BEZIER"],
           [("AUTO", "AUTO")] * 4, "LINEAR")
cases.append(record("close_keys", fc, probe_frames(fc)))
groups["small"] = cases

# Keyed every frame, linear and constant (the bench's common case).
cases = []
for ip in ["LINEAR", "CONSTANT"]:
    n = 120
    xs = [float(1 + k) for k in range(n)]
    ys = [rng.uniform(-2, 2) for _ in range(n)]
    fc = build(xs, ys, [ip] * n, [("AUTO_CLAMPED", "AUTO_CLAMPED")] * n, "CONSTANT")
    frames = [1.0 - 2.0 + 0.5 * k for k in range(2 * n + 8)]
    cases.append(record(f"every_frame_{ip}", fc, frames))
groups["dense"] = cases

# Boolean and integer properties: Blender keys them as discrete and/or integer valued curves.
cases = []
for path, discrete in [("hide_render", True), ("pass_index", False)]:
    for c in range(3):
        for fc in list(action.fcurves):
            action.fcurves.remove(fc)
        n = rng.randint(2, 6)
        x = 1.0
        for k in range(n):
            setattr(obj, path, (k % 2 == 0) if discrete else rng.randint(0, 9))
            obj.keyframe_insert(path, frame=x)
            x += rng.randint(1, 4)
        fc = action.fcurves.find(path)
        fc.extrapolation = rng.choice(["CONSTANT", "LINEAR"])
        for kp in fc.keyframe_points:
            kp.interpolation = rng.choice(INTERPOLATIONS)
            if not discrete:
                kp.co[1] += rng.uniform(-0.6, 0.6)  # keys need not hold whole numbers
        fc.update()
        cases.append(record(f"{path}_{c}", fc, probe_frames(fc), discrete=discrete, integer=True))
groups["typed"] = cases

# Segments at high frame numbers, where a 32-bit frame's step (6e-5 at 1000, 1e-3 at 10,000, 8e-3 at 100,000) is
# coarse: Blender forms the time cubic in 32-bit floats. Short and long, steep and flat, every handle type. Its own
# generator, so the groups above stay as they were.
hrng = random.Random(20261205)
cases = []
for base in [1000.0, 10000.0, 100000.0]:
    for i in range(10):
        n = hrng.randint(2, 6)
        long = i % 2 == 1
        x = base + hrng.uniform(-40.0, 40.0)
        if i % 3 == 0:
            x = float(round(x))
        xs = []
        for _ in range(n):
            xs.append(x)
            x += hrng.uniform(10.0, 80.0) if long else hrng.uniform(0.6, 4.0)
        steep = i % 4 < 2
        amp = hrng.choice([5.0, 50.0]) if steep else hrng.choice([0.01, 0.3])
        ys = [hrng.uniform(-amp, amp) for _ in range(n)]
        interps = ["BEZIER" if hrng.random() < 0.8 else hrng.choice(["LINEAR", "CONSTANT"]) for _ in range(n)]
        if i < 4:
            types = [("AUTO_CLAMPED", "AUTO_CLAMPED")] * n
        else:
            types = [(hrng.choice(HANDLE_TYPES), hrng.choice(HANDLE_TYPES)) for _ in range(n)]
        free = []
        for j in range(n):
            hl, hr = types[j]
            left = right = (None, None)
            if hl in ("FREE", "ALIGNED"):
                gap = xs[j] - xs[j - 1] if j > 0 else 2.0
                left = (-hrng.uniform(0.05, 1.5) * gap, hrng.uniform(-amp, amp))
            if hr in ("FREE", "ALIGNED"):
                gap = xs[j + 1] - xs[j] if j + 1 < n else 2.0
                right = (hrng.uniform(0.05, 1.5) * gap, hrng.uniform(-amp, amp))
            free.append((left, right))
        fc = build(xs, ys, interps, types, hrng.choice(["CONSTANT", "LINEAR"]), free)
        frames = []
        for a, b in zip(xs, xs[1:]):
            frames += [hrng.uniform(a, b) for _ in range(14)]
            frames += [float(f) for f in range(int(a) + 1, int(b) + 1)][:20]  # whole frames, as a scene plays
        for x in xs:
            frames += [x, x - 3e-4 * base / 1000.0, x + 3e-4 * base / 1000.0]
        frames += [xs[0] - hrng.uniform(0.5, 5.0), xs[-1] + hrng.uniform(0.5, 5.0)]
        cases.append(record(f"high_{int(base)}_{i}", fc, sorted(frames)))
groups["high"] = cases


def f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", x))[0]


# Bit equality: Blender's value as float32 bits, for each interpolation alone and mixed, keys at whole and fractional
# frames (near 0 and near 1000), values small and large, both extrapolations, at whole, quarter and random frames
# and beyond both ends. Its own generator.
brng = random.Random(20261206)
cases = []
for kind in ["LINEAR", "CONSTANT", "BEZIER", "MIXED"]:
    for i in range(12):
        n = brng.randint(2, 5)
        whole = i % 2 == 0
        x = (1000.0 if i % 4 >= 2 else 1.0) + (0.0 if whole else brng.uniform(0.0, 1.0))
        xs = []
        for _ in range(n):
            xs.append(f32(x))
            x += float(brng.randint(1, 30)) if whole else brng.uniform(0.7, 30.0)
        amp = brng.choice([0.2, 3.0, 80.0])
        ys = [f32(brng.uniform(-amp, amp)) for _ in range(n)]
        if i % 6 == 5:
            ys[0] = 0.0
        interps = [brng.choice(INTERPOLATIONS) if kind == "MIXED" else kind for _ in range(n)]
        types = [(brng.choice(HANDLE_TYPES[:3]), brng.choice(HANDLE_TYPES[:3])) for _ in range(n)]
        fc = build(xs, ys, interps, types, "LINEAR" if i % 3 != 0 else "CONSTANT")
        lo, hi = xs[0], xs[-1]
        frames = [float(f) for f in range(int(lo), int(hi) + 2)][:60]
        frames += [lo + 0.25 * k for k in range(int(min(hi - lo, 15.0) * 4))]
        frames += [brng.uniform(lo, hi) for _ in range(30)]
        frames += [lo - brng.uniform(0.1, 20.0) for _ in range(4)] + [hi + brng.uniform(0.1, 20.0) for _ in range(4)]
        c = record(f"bits_{kind.lower()}_{i}", fc, sorted(frames))
        c["bits"] = [f32_bits(v) for v in c["values"]]
        cases.append(c)
groups["bits"] = cases

for name, cs in groups.items():
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump({"cases": cs}, f, separators=(",", ":"))
    print(name, len(cs), os.path.getsize(os.path.join(OUT, f"{name}.json")))
