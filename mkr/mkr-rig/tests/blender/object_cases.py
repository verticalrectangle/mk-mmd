"""Cases for mkr-rig's `object` module, recorded from Blender 4.2 (seeded: writes the same cases again).

    bl -b --factory-startup --python object_cases.py -- OUTDIR

Writes OUTDIR/hierarchy.json (empties and other objects three and four deep, every rotation mode, negative and
non-uniform scales, delta transforms, non-identity parent inverses, OBJECT / ARMATURE / LATTICE parenting),
OUTDIR/bones.json (objects parented to bones of posed, scaled armatures of several bone lengths, relative parenting,
a constrained bone) and OUTDIR/cameras.json (`Object.calc_matrix_camera` of perspective and orthographic cameras
for three render sizes and two pixel aspects). Each object holds its channels, its parent's name, `parent_type`,
`parent_bone`, `matrix_parent_inverse`, and Blender's `matrix_basis` and `matrix_world` after `view_layer.update()`;
objects come parents first.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Matrix, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
MODES = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"]
rng = random.Random(20261204)


def rows(m):
    return [x for row in m for x in row]


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)


def link(o):
    bpy.context.scene.collection.objects.link(o)
    return o


def signed(lo, hi, p_neg):
    v = rng.uniform(lo, hi)
    return -v if rng.random() < p_neg else v


def random_euler():
    e = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
    r = rng.random()
    if r < 0.15:
        e[rng.randrange(3)] = math.pi          # a half turn
    elif r < 0.3:
        e[1] = math.pi / 2                       # gimbal lock of the middle axis (of XYZ)
    return e


def random_quat():
    s = rng.uniform(0.3, 2.0)                    # unnormalised on purpose
    return [s * rng.uniform(-1, 1) for _ in range(4)]


def random_affine():
    while True:
        m = Matrix([[rng.uniform(-1, 1) + (0.8 if i == j else 0.0) for j in range(3)] for i in range(3)])
        if abs(m.determinant()) > 0.25:
            break
    m = m.to_4x4()
    m.translation = Vector([rng.uniform(-2, 2) for _ in range(3)])
    return m


def randomise(o, mode, deltas=True):
    o.rotation_mode = mode
    o.location = [rng.uniform(-3, 3) for _ in range(3)]
    o.rotation_euler = random_euler()
    o.rotation_quaternion = random_quat()
    o.rotation_axis_angle = [rng.uniform(-2 * math.pi, 2 * math.pi)] + [rng.uniform(-1.5, 1.5) for _ in range(3)]
    o.scale = [signed(0.3, 2.0, 0.25) for _ in range(3)]
    if deltas:
        o.delta_location = [rng.uniform(-1, 1) for _ in range(3)]
        o.delta_rotation_euler = random_euler()
        o.delta_rotation_quaternion = random_quat()
        o.delta_scale = [signed(0.5, 1.5, 0.15) for _ in range(3)]


def parent(o, p, ptype="OBJECT", bone="", inverse=True):
    o.parent = p
    o.parent_type = ptype
    if ptype == "BONE":
        o.parent_bone = bone
    o.matrix_parent_inverse = random_affine() if inverse else Matrix.Identity(4)


def record(objs, depsgraph):
    out = []
    for o in objs:
        e = o.evaluated_get(depsgraph)
        out.append({
            "name": o.name,
            "type": o.type,
            "location": list(o.location),
            "rotation_mode": o.rotation_mode,
            "rotation_euler": list(o.rotation_euler),
            "rotation_quaternion": list(o.rotation_quaternion),
            "rotation_axis_angle": list(o.rotation_axis_angle),
            "scale": list(o.scale),
            "delta_location": list(o.delta_location),
            "delta_rotation_euler": list(o.delta_rotation_euler),
            "delta_rotation_quaternion": list(o.delta_rotation_quaternion),
            "delta_scale": list(o.delta_scale),
            "parent": o.parent.name if o.parent else None,
            "parent_type": o.parent_type,
            "parent_bone": o.parent_bone,
            "matrix_parent_inverse": rows(o.matrix_parent_inverse),
            "matrix_basis": rows(e.matrix_basis),
            "matrix_world": rows(e.matrix_world),
        })
    return out


def write(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(data, f, separators=(",", ":"))


def hierarchy():
    clear()
    objs = []
    k = 0

    def make(kind, mode, deltas):
        nonlocal k
        k += 1
        data = None
        if kind == "ARMATURE":
            data = bpy.data.armatures.new(f"arm{k}")
        elif kind == "LATTICE":
            data = bpy.data.lattices.new(f"lat{k}")
        elif kind == "MESH":
            data = bpy.data.meshes.new(f"mesh{k}")
        o = link(bpy.data.objects.new(f"ob{k:03d}", data))
        randomise(o, mode, deltas)
        objs.append(o)
        return o

    for c in range(24):
        root_kind = ["EMPTY", "EMPTY", "MESH", "ARMATURE", "LATTICE", "EMPTY"][c % 6]
        root = make(root_kind, MODES[c % 8], c % 3 != 0)
        if c % 4 == 0:
            root.rotation_quaternion = [0.0, 0.0, 0.0, 0.0] if root.rotation_mode == "QUATERNION" else root.rotation_quaternion
        ptype = {"ARMATURE": "ARMATURE", "LATTICE": "LATTICE"}.get(root_kind, "OBJECT")
        mid = make("EMPTY", MODES[(c + 3) % 8], c % 2 == 0)
        parent(mid, root, ptype if c % 12 < 6 else "OBJECT", inverse=c % 5 != 0)
        leaf = make("EMPTY", MODES[(c + 5) % 8], True)
        parent(leaf, mid, inverse=True)
        if c % 3 == 0:
            leaf2 = make("MESH", MODES[(c + 1) % 8], c % 2 == 1)
            parent(leaf2, leaf, inverse=c % 2 == 0)
        if c % 8 == 7:
            leaf.rotation_mode = "AXIS_ANGLE"
            leaf.rotation_axis_angle = [1.3, 0.0, 0.0, 0.0]          # a zero axis
    bpy.context.view_layer.update()
    return {"objects": record(objs, bpy.context.evaluated_depsgraph_get())}


def bones():
    clear()
    objs = []
    rigs = {}
    holder = link(bpy.data.objects.new("holder", None))
    randomise(holder, "XYZ")
    objs.append(holder)
    for a in range(3):
        arm = bpy.data.armatures.new(f"rig{a}")
        rig = link(bpy.data.objects.new(f"rig{a}", arm))
        randomise(rig, ["XYZ", "QUATERNION", "ZXY"][a], deltas=a == 2)
        if a == 0:
            rig.scale = (1.0, 1.0, 1.0)
        if a == 2:
            parent(rig, holder)
        objs.append(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        lengths = [0.3, 1.0, 2.5, 0.7, 1.6]
        prev = None
        for i, length in enumerate(lengths):
            b = arm.edit_bones.new(f"b{i}")
            b.head = prev.tail if prev is not None and i != 4 else Vector([rng.uniform(-1, 1) for _ in range(3)])
            d = Vector([rng.uniform(-1, 1) for _ in range(3)]).normalized()
            b.tail = b.head + d * length
            b.roll = rng.uniform(-math.pi, math.pi)
            if prev is not None:
                b.parent = arm.edit_bones["b0"] if i == 4 else prev
                b.use_connect = i != 4 and i % 2 == 1
            prev = b
        bpy.ops.object.mode_set(mode="OBJECT")
        arm.bones["b2"].use_relative_parent = True
        arm.bones["b4"].use_relative_parent = a == 1
        for i, pb in enumerate(rig.pose.bones):
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Vector(random_quat()).normalized() if i % 2 else random_quat()
            pb.location = [rng.uniform(-0.5, 0.5) for _ in range(3)]
            pb.scale = [signed(0.5, 1.8, 0.0) for _ in range(3)]
        rig.pose.bones["b3"].scale[0] *= -1
        for name in ("b1", "b2"):
            con = rig.pose.bones[name].constraints.new("LIMIT_ROTATION")
            con.use_limit_x = con.use_limit_z = True
            con.max_x = con.max_z = 0.2
            con.owner_space = "LOCAL"
            con.influence = 0.6
        for i, b in enumerate(arm.bones):
            for j in range(2):
                ch = link(bpy.data.objects.new(f"{rig.name}_{b.name}_{j}", None))
                randomise(ch, MODES[(i * 2 + j + a) % 8], deltas=j == 1)
                parent(ch, rig, "BONE", b.name, inverse=(i + j) % 3 != 0)
                objs.append(ch)
                if j == 1 and i % 2 == 0:
                    gc = link(bpy.data.objects.new(f"{ch.name}_gc", None))
                    randomise(gc, MODES[(i + a + 3) % 8])
                    parent(gc, ch)
                    objs.append(gc)
        rigs[rig.name] = rig
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = {"objects": record(objs, dg), "bones": {}}
    for name, rig in rigs.items():
        e = rig.evaluated_get(dg)
        out["bones"][name] = {
            pb.name: {
                "length": pb.bone.length,
                "use_relative_parent": pb.bone.use_relative_parent,
                "matrix": rows(pb.matrix),
                "matrix_local": rows(pb.bone.matrix_local),
            }
            for pb in e.pose.bones
        }
    return out


def cameras():
    clear()
    dg_objs = []
    for c in range(18):
        cam = bpy.data.cameras.new(f"cam{c}")
        cam.type = "ORTHO" if c % 3 == 2 else "PERSP"
        cam.sensor_fit = ["AUTO", "HORIZONTAL", "VERTICAL"][c % 3 if c % 2 else (c // 2) % 3]
        cam.lens = rng.uniform(12, 200)
        cam.ortho_scale = rng.uniform(1, 30)
        cam.sensor_width = rng.uniform(12, 50)
        cam.sensor_height = rng.uniform(10, 40)
        cam.shift_x = rng.uniform(-0.8, 0.8)
        cam.shift_y = rng.uniform(-0.8, 0.8)
        cam.clip_start = rng.uniform(0.01, 2)
        cam.clip_end = rng.uniform(20, 2000)
        o = link(bpy.data.objects.new(f"camob{c}", cam))
        randomise(o, MODES[c % 8], deltas=c % 2 == 0)
        dg_objs.append(o)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in dg_objs:
        e = o.evaluated_get(dg)
        cam = e.data
        projections = []
        for x, y in ((1920, 1080), (720, 1280), (1024, 1024)):
            for sx, sy in ((1.0, 1.0), (1.0, 1.5)):
                p = e.calc_matrix_camera(dg, x=x, y=y, scale_x=sx, scale_y=sy)
                vp = p @ e.matrix_world.normalized().inverted()
                projections.append({"x": x, "y": y, "scale_x": sx, "scale_y": sy,
                                    "matrix": rows(p), "view_projection": rows(vp)})
        out.append({
            "name": o.name, "type": cam.type, "lens": cam.lens, "ortho_scale": cam.ortho_scale,
            "sensor_width": cam.sensor_width, "sensor_height": cam.sensor_height, "sensor_fit": cam.sensor_fit,
            "shift_x": cam.shift_x, "shift_y": cam.shift_y, "clip_start": cam.clip_start, "clip_end": cam.clip_end,
            "matrix_world": rows(e.matrix_world), "projections": projections,
        })
    return {"cameras": out}


write("hierarchy.json", hierarchy())
write("bones.json", bones())
write("cameras.json", cameras())
