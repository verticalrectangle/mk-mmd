"""Cases for mkr-rig's `bone` module: pose bone matrices before constraints, as Blender 4.2 evaluates them.

    bl -b --factory-startup --python bone_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/rig_<n>.json is one armature of chains of three to five bones (random
rests, rolled, offset from or connected to their parents; every inherit_scale mode with inherit rotation and local
location on and off) and several poses (every rotation mode, unnormalised quaternions, non-uniform and negative
scales): per bone its rest (`bones`), and per pose its channels and the matrix_basis, matrix, head and tail Blender
evaluates.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Vector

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
record(rng, "rig_1", 12, 4)
