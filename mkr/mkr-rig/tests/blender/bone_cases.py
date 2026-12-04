"""Cases for mkr-rig's `bone` module: pose bone matrices before constraints, as Blender 4.2 evaluates them.

    bl -b --factory-startup --python bone_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/rig_<n>.json is one armature of chains of three to five bones (random
rests, rolled, offset from or connected to their parents; every inherit_scale mode with inherit rotation and local
location on and off) and several poses (every rotation mode, unnormalised quaternions, non-uniform and negative
scales): per bone its rest (`bones`), and per pose its channels and the matrix_basis, matrix, head and tail Blender
evaluates.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py bone` after it.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
INHERIT = ["FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY"]
ROTATION = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"]


def num(x):
    return float("%.9g" % x)


def rows(m):
    return [num(x) for row in m for x in row]


def vec(v):
    return [num(x) for x in v]


def direction(rng):
    while True:
        v = Vector([rng.uniform(-1, 1) for _ in range(3)])
        if 0.2 < v.length <= 1:
            return v.normalized()


def build(rng, name, chains):
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    arm = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    combos = [(s, r, l) for s in INHERIT for r in (True, False) for l in (True, False)]
    rng.shuffle(combos)
    k = 0
    for c in range(chains):
        parent = None
        for i in range(rng.randint(3, 5)):
            eb = arm.edit_bones.new(f"b{c}_{i}")
            connect = parent is not None and rng.random() < 0.3
            if parent is None:
                eb.head = Vector([rng.uniform(-2, 2) for _ in range(3)])
            elif connect:
                eb.head = parent.tail
            elif rng.random() < 0.5:
                eb.head = parent.tail + direction(rng) * rng.uniform(0.2, 1.0)
            else:
                eb.head = parent.head + direction(rng) * rng.uniform(0.2, 1.0)
            eb.tail = eb.head + direction(rng) * rng.uniform(0.3, 1.6)
            eb.roll = rng.uniform(-math.pi, math.pi)
            if parent is not None:
                eb.parent = parent
                eb.use_connect = connect
            s, r, l = combos[k % len(combos)]
            k += 1
            eb.inherit_scale = s
            eb.use_inherit_rotation = r
            eb.use_local_location = l
            parent = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def order(ob):
    """The bones, each after its parent."""
    out, seen = [], set()
    todo = list(ob.data.bones)
    while todo:
        rest = []
        for b in todo:
            if b.parent is None or b.parent.name in seen:
                out.append(b)
                seen.add(b.name)
            else:
                rest.append(b)
        todo = rest
    return out


def scale(rng, p):
    if p == 3:
        s = rng.uniform(0.4, 1.8) * rng.choice((-1, 1))
        return [s, s, s]
    return [rng.uniform(0.4, 1.8) * (-1 if rng.random() < 0.25 else 1) for _ in range(3)]


def pose(rng, ob, bones, p):
    for j, b in enumerate(bones):
        pb = ob.pose.bones[b.name]
        pb.rotation_mode = ROTATION[(j + p) % len(ROTATION)]
        pb.location = [rng.uniform(-1, 1) for _ in range(3)]
        q = [rng.uniform(-1, 1) for _ in range(4)]
        n = math.sqrt(sum(x * x for x in q)) / rng.uniform(0.5, 2.0)
        pb.rotation_quaternion = [x / n for x in q]
        pb.rotation_euler = [rng.uniform(-4, 4) for _ in range(3)]
        pb.rotation_axis_angle = [rng.uniform(-7, 7)] + [rng.uniform(-2, 2) for _ in range(3)]
        pb.scale = scale(rng, p)
    if p == 1:
        # Awkward values: a zero quaternion, a zero axis, half turns, a parent mirrored on every axis.
        roots = [b for b in bones if b.parent is None]
        a, b, c, d = (ob.pose.bones[x.name] for x in roots[:4])
        a.rotation_mode = "QUATERNION"
        a.rotation_quaternion = (0, 0, 0, 0)
        b.rotation_mode = "AXIS_ANGLE"
        b.rotation_axis_angle = (1.0, 0, 0, 0)
        c.rotation_mode = "XYZ"
        c.rotation_euler = (math.pi, 0, math.pi / 2)
        d.rotation_mode = "QUATERNION"
        d.rotation_quaternion = (0, 0.6, 0, 0.8)
        d.scale = (-1, -1, -1)


def record(rng, name, chains, poses):
    ob = build(rng, name, chains)
    bones = order(ob)
    index = {b.name: i for i, b in enumerate(bones)}
    data = {
        "bones": [
            {
                "name": b.name,
                "parent": index[b.parent.name] if b.parent else None,
                "matrix_local": rows(b.matrix_local),
                "length": num(b.length),
                "use_inherit_rotation": b.use_inherit_rotation,
                "inherit_scale": b.inherit_scale,
                "use_local_location": b.use_local_location,
                "use_connect": b.use_connect,
            }
            for b in bones
        ],
        "poses": [],
    }
    for p in range(poses):
        pose(rng, ob, bones, p)
        bpy.context.view_layer.update()
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        out = {"channels": [], "matrix_basis": [], "matrix": [], "head": [], "tail": []}
        for b in bones:
            pb = ob.pose.bones[b.name]
            out["channels"].append(
                {
                    "rotation_mode": pb.rotation_mode,
                    "location": vec(pb.location),
                    "rotation_quaternion": vec(pb.rotation_quaternion),
                    "rotation_euler": vec(pb.rotation_euler),
                    "rotation_axis_angle": vec(pb.rotation_axis_angle),
                    "scale": vec(pb.scale),
                }
            )
            e = ev.pose.bones[b.name]
            out["matrix_basis"].append(rows(e.matrix_basis))
            out["matrix"].append(rows(e.matrix))
            out["head"].append(vec(e.head))
            out["tail"].append(vec(e.tail))
        data["poses"].append(out)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))


rng = random.Random(4231)
record(rng, "rig_0", 14, 4)

# Bit-exact families (bits_<family>_<k>.json): Blender's float32 numbers as their bits (little-endian float32, hex), so
# the 32-bit path can be held to bit equality. Each file is one armature of chains 1 to 30 bones deep, bones parents
# first. Per bone (arrays of ints): parent (-1: root), mode (index in ROTATION), inherit (index in INHERIT), flags
# (1: inherit rotation, 2: local location, 4: connected). Float arrays (hex), per bone in this order:
#   matrix (bone.matrix, 3x3 row-major, 9), head (bone.head, 3), length (1), local (bone.matrix_local, 16),
#   location (3), rotation (4: the quaternion (w, x, y, z), the Euler angles and 0, or the axis-angle (angle, x, y, z)),
#   scale (3), pose (pose_bone.matrix, 16), tail (pose_bone.tail, 3).

BITS_PER_FILE = 500


def hexf(values):
    import numpy as np

    return np.asarray(values, dtype="<f4").tobytes().hex()


def quarter_dir(brng):
    v = Vector((0, 0, 0))
    v[brng.randrange(3)] = brng.choice((-1, 1))
    return (v + Vector([brng.uniform(-1e-4, 1e-4) for _ in range(3)])).normalized()


def bits_file(brng, family, k):
    far = family.endswith("_far")
    quarter = family.endswith("_quarter")
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    arm = bpy.data.armatures.new(f"bits_{family}_{k}")
    ob = bpy.data.objects.new(arm.name, arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    dirf = (lambda: quarter_dir(brng)) if quarter else (lambda: direction(brng))
    names, c = [], 0
    while len(names) < BITS_PER_FILE:
        depth = min(brng.randint(1, 30), BITS_PER_FILE - len(names))
        parent = None
        for i in range(depth):
            eb = arm.edit_bones.new(f"c{c}_{i}")
            connect = parent is not None and (family == "connected" and brng.random() < 0.6)
            if parent is None:
                reach = 400.0 if far else 2.0
                eb.head = Vector([brng.uniform(-reach, reach) for _ in range(3)])
            elif connect:
                eb.head = parent.tail
            else:
                eb.head = parent.tail + dirf() * brng.uniform(0.05, 1.0)
            eb.tail = eb.head + dirf() * brng.uniform(0.05, 1.5)
            eb.roll = (brng.randrange(4) * math.pi / 2 + brng.uniform(-1e-4, 1e-4)) if quarter else brng.uniform(-math.pi, math.pi)
            if parent is not None:
                eb.parent = parent
                eb.use_connect = connect
            if family == "scale_modes":
                eb.inherit_scale = brng.choice(INHERIT)
            elif family == "hinge":
                eb.inherit_scale = brng.choice(INHERIT)
                eb.use_inherit_rotation = False
            elif family == "no_local_location":
                eb.use_local_location = False
            names.append(eb.name)
            parent = eb
        c += 1
    bpy.ops.object.mode_set(mode="OBJECT")
    mode = {"euler": None, "axis_angle": "AXIS_ANGLE"}.get(family, "QUATERNION")
    scaled = family not in ("full", "full_far", "full_quarter")
    for j, name in enumerate(names):
        pb = ob.pose.bones[name]
        pb.rotation_mode = mode or ROTATION[1 + j % 6]
        reach = 3.0 if far else 1.0
        pb.location = [brng.uniform(-reach, reach) for _ in range(3)]
        if quarter:
            axis = Vector((0, 0, 0))
            axis[brng.randrange(3)] = 1
            q = Quaternion(axis, brng.randrange(4) * math.pi / 2)
            pb.rotation_quaternion = [x + brng.uniform(-1e-3, 1e-3) for x in q]
        else:
            pb.rotation_quaternion = [brng.uniform(-1, 1) for _ in range(4)]
        pb.rotation_euler = [brng.uniform(-4, 4) for _ in range(3)]
        pb.rotation_axis_angle = [brng.uniform(-7, 7)] + [brng.uniform(-1, 1) for _ in range(3)]
        if scaled or brng.random() < 0.3:
            pb.scale = [brng.uniform(0.5, 1.6) * (-1 if brng.random() < 0.15 else 1) for _ in range(3)]
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    index = {n: i for i, n in enumerate(names)}
    floats = []
    out = {"parent": [], "mode": [], "inherit": [], "flags": []}
    for name in names:
        b = ob.data.bones[name]
        pb = ob.pose.bones[name]
        e = ev.pose.bones[name]
        out["parent"].append(index[b.parent.name] if b.parent else -1)
        out["mode"].append(ROTATION.index(pb.rotation_mode))
        out["inherit"].append(INHERIT.index(b.inherit_scale))
        out["flags"].append(int(b.use_inherit_rotation) | 2 * int(b.use_local_location) | 4 * int(b.use_connect))
        if pb.rotation_mode == "QUATERNION":
            rot = list(pb.rotation_quaternion)
        elif pb.rotation_mode == "AXIS_ANGLE":
            rot = list(pb.rotation_axis_angle)
        else:
            rot = list(pb.rotation_euler) + [0.0]
        floats += [x for row in b.matrix for x in row] + list(b.head) + [b.length]
        floats += [x for row in b.matrix_local for x in row]
        floats += list(pb.location) + rot + list(pb.scale)
        floats += [x for row in e.matrix for x in row] + list(e.tail)
    out["floats"] = hexf(floats)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"bits_{family}_{k}.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))


BITS_FAMILIES = ["full", "full_far", "full_quarter", "euler", "axis_angle", "scale_modes", "hinge",
                 "no_local_location", "connected"]
brng = random.Random(77)
for family in BITS_FAMILIES:
    for k in range(3):
        bits_file(brng, family, k)
record(rng, "rig_1", 12, 4)
