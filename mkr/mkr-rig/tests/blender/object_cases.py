"""Cases for mkr-rig's `object` module, recorded from Blender 4.2 (seeded: writes the same cases again).

    bl -b --factory-startup --python object_cases.py -- OUTDIR [forward|place]

Writes OUTDIR/hierarchy.json (empties and other objects three and four deep, every rotation mode, negative and
non-uniform scales, delta transforms, non-identity parent inverses, OBJECT / ARMATURE / LATTICE parenting),
OUTDIR/bones.json (objects parented to bones of posed, scaled armatures of several bone lengths, relative parenting,
a constrained bone) and OUTDIR/cameras.json (`Object.calc_matrix_camera` of perspective and orthographic cameras
for three render sizes and two pixel aspects). Each object holds its channels, its parent's name, `parent_type`,
`parent_bone`, `matrix_parent_inverse`, and Blender's `matrix_basis` and `matrix_world` after `view_layer.update()`;
objects come parents first. Then the bit-exact files (`bits_*`: forward, float32 bits) and the place files
(`place_*`: what `matrix_world = M` stores). Families after OUTDIR (`forward`, `place`) write only those.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py object` after it.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Euler, Matrix, Vector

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


# Bit-exact families: Blender's float32 numbers as their bits (little-endian float32 as hex), so a 32-bit path can be
# held to bit equality. Each file is a scene of its own, objects parents first:
#   mode[i] (index into MODES), parent[i] (index or -1), bone[i] (index into the file's bones or -1: a BONE parent),
#   channels: 30 floats an object (location 3, rotation_euler 3, rotation_quaternion 4, rotation_axis_angle 4,
#   scale 3, delta_location 3, delta_rotation_euler 3, delta_rotation_quaternion 4, delta_scale 3),
#   parent_inverse and world: 16 floats an object (row-major);
#   bones (bone files): pose (pose_bone.matrix, 16), length (1), local (bone.matrix_local, 16).

brng = random.Random(4242)
CHUNK = 500


def hexf(values):
    import numpy as np
    return np.asarray(values, dtype="<f4").tobytes().hex()


def bits_randomise(o, mode, far, deltas):
    o.rotation_mode = mode
    reach = 500.0 if far else 3.0
    o.location = [brng.uniform(-reach, reach) for _ in range(3)]
    e = [brng.uniform(-math.pi, math.pi) for _ in range(3)]
    if brng.random() < 0.1:
        e[brng.randrange(3)] = brng.choice([math.pi, -math.pi / 2, math.pi / 2])
    o.rotation_euler = e
    o.rotation_quaternion = [brng.uniform(-1.5, 1.5) for _ in range(4)]
    o.rotation_axis_angle = [brng.uniform(-7, 7)] + [brng.uniform(-1.5, 1.5) for _ in range(3)]
    o.scale = [brng.uniform(0.2, 3.0) * (-1 if brng.random() < 0.2 else 1) for _ in range(3)]
    if brng.random() < 0.2:
        o.scale = [brng.uniform(0.2, 3.0)] * 3
    if deltas:
        o.delta_location = [brng.uniform(-reach / 3, reach / 3) for _ in range(3)]
        o.delta_rotation_euler = [brng.uniform(-math.pi, math.pi) for _ in range(3)]
        o.delta_rotation_quaternion = [brng.uniform(-1.5, 1.5) for _ in range(4)]
        o.delta_scale = [brng.uniform(0.3, 2.0) * (-1 if brng.random() < 0.1 else 1) for _ in range(3)]


def bits_inverse(far):
    reach = 300.0 if far else 2.0
    r = brng.random()
    if r < 0.15:
        return Matrix.Identity(4)
    if r < 0.45:                                 # an inverse as Blender makes one: of a parent's world
        w = Matrix.LocRotScale(Vector([brng.uniform(-reach, reach) for _ in range(3)]),
                               Euler([brng.uniform(-3, 3) for _ in range(3)]),
                               Vector([brng.uniform(0.3, 2) for _ in range(3)]))
        return w.inverted()
    while True:
        m = Matrix([[brng.uniform(-1, 1) + (0.8 if i == j else 0.0) for j in range(3)] for i in range(3)])
        if abs(m.determinant()) > 0.25:
            break
    m = m.to_4x4()
    m.translation = Vector([brng.uniform(-reach, reach) for _ in range(3)])
    return m


def bits_record(objs, parents, bones_of, bone_rows, dg):
    out = {
        "mode": [MODES.index(o.rotation_mode) for o in objs],
        "parent": parents,
        "bone": bones_of,
        "channels": hexf([x for o in objs for x in (
            *o.location, *o.rotation_euler, *o.rotation_quaternion, *o.rotation_axis_angle, *o.scale,
            *o.delta_location, *o.delta_rotation_euler, *o.delta_rotation_quaternion, *o.delta_scale)]),
        "parent_inverse": hexf([x for o in objs for x in rows(o.matrix_parent_inverse)]),
        "world": hexf([x for o in objs for x in rows(o.evaluated_get(dg).matrix_world)]),
    }
    if bone_rows:
        out["bones"] = {
            "pose": hexf([x for b in bone_rows for x in rows(b.matrix)]),
            "length": hexf([b.bone.length for b in bone_rows]),
            "local": hexf([x for b in bone_rows for x in rows(b.bone.matrix_local)]),
        }
    return out


def bits_family(name, files, depth, far):
    """`files` scenes of chains `depth` deep (1: unparented objects), CHUNK objects a file."""
    for k in range(files):
        clear()
        objs, parents = [], []
        while len(objs) + depth <= CHUNK:
            up = -1
            for d in range(depth):
                o = link(bpy.data.objects.new(f"o{len(objs)}", None))
                bits_randomise(o, MODES[len(objs) % 8], far, brng.random() < 0.6)
                if up >= 0:
                    o.parent = objs[up]
                    o.matrix_parent_inverse = bits_inverse(far)
                parents.append(up)
                up = len(objs)
                objs.append(o)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        write(f"bits_{name}_{k}.json", bits_record(objs, parents, [-1] * len(objs), [], dg))

def near_angle():
    eps = brng.choice([0.0, 1.0, 1.0, 1.0]) * brng.choice([1e-6, 1e-4, 1e-2]) * brng.uniform(-1, 1)
    return brng.randrange(-4, 5) * math.pi / 2 + eps


def bits_near_axes(files):
    """Rotations within a hair of quarter turns: entries that cancel to nearly zero, where the order of Blender's
    arithmetic shows in the last bit."""
    for k in range(files):
        clear()
        objs = []
        while len(objs) < CHUNK:
            o = link(bpy.data.objects.new(f"n{len(objs)}", None))
            bits_randomise(o, MODES[len(objs) % 8], False, False)
            e = Euler([near_angle() for _ in range(3)])
            o.rotation_euler = e
            q = e.to_quaternion() * brng.choice([1.0, brng.uniform(0.5, 2.0)])
            if brng.random() < 0.3:
                q[brng.randrange(4)] = brng.uniform(-1e-3, 1e-3)
            o.rotation_quaternion = q
            axis = Vector([brng.choice([0.0, brng.uniform(-1e-3, 1e-3)]) for _ in range(3)])
            axis[brng.randrange(3)] = brng.choice([-1.0, 1.0]) * brng.uniform(0.5, 2)
            o.rotation_axis_angle = [near_angle()] + list(axis)
            if brng.random() < 0.4:
                o.delta_rotation_euler = Euler([near_angle() for _ in range(3)])
                o.delta_rotation_quaternion = Euler([near_angle() for _ in range(3)]).to_quaternion()
            objs.append(o)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        write(f"bits_near_axes_{k}.json", bits_record(objs, [-1] * len(objs), [-1] * len(objs), [], dg))



def bits_bones(files):
    for k in range(files):
        clear()
        objs, parents, bones_of, rigs = [], [], [], []
        for a in range(8):
            far = a % 2 == 1
            arm = bpy.data.armatures.new(f"rig{a}")
            rig = link(bpy.data.objects.new(f"rig{a}", arm))
            bits_randomise(rig, MODES[a % 8], far, a % 3 == 0)
            bpy.context.view_layer.objects.active = rig
            bpy.ops.object.mode_set(mode="EDIT")
            prev = None
            for i in range(6):
                b = arm.edit_bones.new(f"b{i}")
                b.head = prev.tail if prev is not None and i % 3 else Vector([brng.uniform(-2, 2) for _ in range(3)])
                b.tail = b.head + Vector([brng.uniform(-1, 1) for _ in range(3)]).normalized() * brng.uniform(0.05, 3)
                b.roll = brng.uniform(-math.pi, math.pi)
                if prev is not None:
                    b.parent = prev
                    b.use_connect = i % 3 != 0
                prev = b
            bpy.ops.object.mode_set(mode="OBJECT")
            for pb in rig.pose.bones:
                pb.rotation_quaternion = [brng.uniform(-1, 1) for _ in range(4)]
                pb.location = [brng.uniform(-0.5, 0.5) for _ in range(3)]
                pb.scale = [brng.uniform(0.4, 2.0) * (-1 if brng.random() < 0.1 else 1) for _ in range(3)]
            rigs.append(rig)
            parents.append(-1)
            bones_of.append(-1)
            objs.append(rig)
        while len(objs) < CHUNK:
            j = brng.randrange(6 * len(rigs))
            a = j // 6
            o = link(bpy.data.objects.new(f"c{len(objs)}", None))
            bits_randomise(o, MODES[len(objs) % 8], a % 2 == 1, brng.random() < 0.5)
            o.parent = rigs[a]
            o.parent_type = "BONE"
            o.parent_bone = f"b{j % 6}"
            o.matrix_parent_inverse = bits_inverse(a % 2 == 1)
            parents.append(a)
            bones_of.append(j)
            objs.append(o)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        bone_rows = [pb for rig in rigs for pb in rig.evaluated_get(dg).pose.bones]
        write(f"bits_bone_{k}.json", bits_record(objs, parents, bones_of, bone_rows, dg))


# Place families: what Blender stores when `matrix_world = M` is assigned (the write direction), as float32 bits.
# Each file: mode[i], kind[i] (0 no parent, 1 an object, 2 a bone, 3 a bone with use_relative_parent),
#   before / after: the 30 channels (as in the bits files) before and right after the assignment,
#   M, parent_world (the parent object's or armature's matrix_world; zeros without a parent), parent_inverse,
#   and what reads right after: basis (matrix_basis), local (matrix_local), world (matrix_world): 16 floats each;
#   bone files also pose (pose_bone.matrix), length (bone.length), rest (bone.matrix_local).

prng = random.Random(777)
PLACE_CHUNK = 220


def chan(o):
    return [*o.location, *o.rotation_euler, *o.rotation_quaternion, *o.rotation_axis_angle, *o.scale,
            *o.delta_location, *o.delta_rotation_euler, *o.delta_rotation_quaternion, *o.delta_scale]


def place_matrix(far, shear=0.25):
    reach = 400.0 if far else 3.0
    r = prng.random()
    if r < shear:
        m = Matrix([[prng.uniform(-1.5, 1.5) + (1.0 if i == j else 0.0) for j in range(3)] for i in range(3)])
    else:
        if r < shear + 0.15:
            e = Euler([prng.randrange(-4, 5) * math.pi / 2 + prng.choice([0.0, 1e-5, -1e-3, 1e-2]) for _ in range(3)])
        else:
            e = Euler([prng.uniform(-math.pi, math.pi) for _ in range(3)])
        s = [prng.uniform(0.3, 2.5)] * 3 if prng.random() < 0.25 else [prng.uniform(0.3, 2.5) for _ in range(3)]
        q = prng.random()
        if q < 0.2:
            s[prng.randrange(3)] *= -1                     # a mirror
        elif q < 0.3:
            i = prng.randrange(3)
            s[i] *= -1
            s[(i + 1) % 3] *= -1                           # two flips: a turn
        m = e.to_matrix() @ Matrix.Diagonal(s)
    m = m.to_4x4()
    m.translation = Vector([prng.uniform(-reach, reach) for _ in range(3)])
    return m


def place_channels(o, far):
    o.rotation_mode = MODES[prng.randrange(8)]
    reach = 400.0 if far else 3.0
    o.location = [prng.uniform(-reach, reach) for _ in range(3)]
    o.rotation_euler = [prng.uniform(-7, 7) for _ in range(3)]
    o.rotation_quaternion = [prng.uniform(-1, 1) for _ in range(4)]
    o.rotation_axis_angle = [prng.uniform(-7, 7)] + [prng.uniform(-1, 1) for _ in range(3)]
    o.scale = [prng.uniform(0.5, 2) for _ in range(3)]
    if prng.random() < 0.5:
        o.delta_location = [prng.uniform(-reach / 3, reach / 3) for _ in range(3)]
        o.delta_rotation_euler = [prng.uniform(-math.pi, math.pi) for _ in range(3)]
        o.delta_rotation_quaternion = [prng.uniform(-1, 1) for _ in range(4)]
        o.delta_scale = [prng.uniform(0.3, 2.0) * (-1 if prng.random() < 0.15 else 1) for _ in range(3)]


def place_inverse_matrix(p, far):
    r = prng.random()
    if r < 0.2:
        return Matrix.Identity(4)
    if r < 0.5:
        return p.inverted()
    while True:
        m = Matrix([[prng.uniform(-1, 1) + (0.8 if i == j else 0.0) for j in range(3)] for i in range(3)])
        if abs(m.determinant()) > 0.25:
            break
    m = m.to_4x4()
    m.translation = Vector([prng.uniform(-1, 1) * (300.0 if far else 2.0) for _ in range(3)])
    return m


def place_parent(far):
    """An empty whose world is scaled, often sheared (a rotated child of a non-uniformly scaled one), maybe mirrored."""
    reach = 400.0 if far else 3.0
    top = link(bpy.data.objects.new("top", None))
    top.location = [prng.uniform(-reach, reach) for _ in range(3)]
    top.rotation_euler = [prng.uniform(-3, 3) for _ in range(3)]
    top.scale = [prng.uniform(0.3, 2.5) * (-1 if prng.random() < 0.2 else 1) for _ in range(3)]
    if prng.random() < 0.4:
        return top
    mid = link(bpy.data.objects.new("mid", None))
    mid.parent = top
    mid.location = [prng.uniform(-3, 3) for _ in range(3)]
    mid.rotation_euler = [prng.uniform(-3, 3) for _ in range(3)]
    mid.scale = [prng.uniform(0.5, 2) for _ in range(3)]
    return mid


def place_record(cases, extra):
    out = {"mode": [], "kind": [], "before": [], "M": [], "parent_world": [], "parent_inverse": [],
           "after": [], "basis": [], "local": [], "world": []}
    for o, kind, before, M in cases:
        out["mode"].append(MODES.index(o.rotation_mode))
        out["kind"].append(kind)
        out["before"] += before
        out["M"] += rows(M)
        out["parent_world"] += rows(o.parent.matrix_world) if o.parent else [0.0] * 16
        out["parent_inverse"] += rows(o.matrix_parent_inverse)
        out["after"] += chan(o)
        out["basis"] += rows(o.matrix_basis)
        out["local"] += rows(o.matrix_local)
        out["world"] += rows(o.matrix_world)
    for key in list(out):
        if key not in ("mode", "kind"):
            out[key] = hexf(out[key])
    out.update({k: hexf(v) for k, v in extra.items()})
    return out


def place_assign(objs, far, identity=False):
    bpy.context.view_layer.update()
    cases = []
    for o, kind in objs:
        before = chan(o)
        M = Matrix.Identity(4) if identity else place_matrix(far)
        o.matrix_world = M
        cases.append((o, kind, before, M))
    return cases


def place_free(name, files, far):
    for k in range(files):
        clear()
        objs = []
        for i in range(PLACE_CHUNK):
            o = link(bpy.data.objects.new(f"p{i}", None))
            place_channels(o, far)
            objs.append((o, 0))
        write(f"place_{name}_{k}.json", place_record(place_assign(objs, far), {}))


def place_gimbal(name, files):
    """Euler objects given matrices whose middle angle (in the object's order) is a quarter turn off by 10^-8 to
    10^-2: where the decomposition gives up the third angle."""
    for k in range(files):
        clear()
        cases = []
        objs = []
        for i in range(PLACE_CHUNK):
            o = link(bpy.data.objects.new(f"p{i}", None))
            place_channels(o, False)
            o.rotation_mode = MODES[1 + prng.randrange(6)]
            if prng.random() < 0.7:
                o.delta_rotation_euler = (0.0, 0.0, 0.0)
            e = [prng.uniform(-math.pi, math.pi) for _ in range(3)]
            off = 10 ** prng.uniform(-8, -2) if prng.random() < 0.5 else prng.uniform(3.6e-5, 3.9e-5)
            e["XYZ".index(o.rotation_mode[1])] = prng.choice([1, -1]) * math.pi / 2 + prng.choice([1, -1]) * off
            M = (Euler(e, o.rotation_mode).to_matrix() @ Matrix.Diagonal([prng.uniform(0.5, 2) for _ in range(3)])).to_4x4()
            M.translation = Vector([prng.uniform(-3, 3) for _ in range(3)])
            objs.append((o, M))
        bpy.context.view_layer.update()
        for o, M in objs:
            before = chan(o)
            o.matrix_world = M
            cases.append((o, 0, before, M))
        write(f"place_{name}_{k}.json", place_record(cases, {}))


def place_object(name, files, far, identity=False):
    """Children of scaled, sheared parents; `identity`: M and the parent inverse the identity, so that matrix_local
    is the parent's inverse as Blender forms it."""
    for k in range(files):
        clear()
        objs = []
        for i in range(PLACE_CHUNK):
            p = place_parent(far)
            o = link(bpy.data.objects.new(f"p{i}", None))
            place_channels(o, far)
            o.parent = p
            bpy.context.view_layer.update()
            o.matrix_parent_inverse = Matrix.Identity(4) if identity else place_inverse_matrix(p.matrix_world, far)
            objs.append((o, 1))
        write(f"place_{name}_{k}.json", place_record(place_assign(objs, far, identity), {}))


def place_bone(name, files, far):
    for k in range(files):
        clear()
        rigs = []
        for a in range(6):
            arm = bpy.data.armatures.new(f"rig{a}")
            rig = link(bpy.data.objects.new(f"rig{a}", arm))
            rig.location = [prng.uniform(-1, 1) * (400.0 if far else 3.0) for _ in range(3)]
            rig.rotation_euler = [prng.uniform(-3, 3) for _ in range(3)]
            rig.scale = [prng.uniform(0.4, 2) * (-1 if prng.random() < 0.15 else 1) for _ in range(3)]
            bpy.context.view_layer.objects.active = rig
            bpy.ops.object.mode_set(mode="EDIT")
            prev = None
            for i in range(6):
                b = arm.edit_bones.new(f"b{i}")
                b.head = prev.tail if prev is not None and i % 3 else Vector([prng.uniform(-2, 2) for _ in range(3)])
                b.tail = b.head + Vector([prng.uniform(-1, 1) for _ in range(3)]).normalized() * prng.uniform(0.05, 3)
                b.roll = prng.uniform(-math.pi, math.pi)
                if prev is not None:
                    b.parent = prev
                    b.use_connect = i % 3 != 0
                prev = b
            bpy.ops.object.mode_set(mode="OBJECT")
            for i, b in enumerate(arm.bones):
                b.use_relative_parent = i % 2 == 1
            for pb in rig.pose.bones:
                pb.rotation_quaternion = [prng.uniform(-1, 1) for _ in range(4)]
                pb.location = [prng.uniform(-0.5, 0.5) for _ in range(3)]
                pb.scale = [prng.uniform(0.4, 2.0) * (-1 if prng.random() < 0.1 else 1) for _ in range(3)]
            rigs.append(rig)
        objs = []
        for i in range(PLACE_CHUNK - 40):                  # bone files carry 33 floats more an object
            rig = rigs[prng.randrange(len(rigs))]
            bone = rig.data.bones[prng.randrange(6)]
            o = link(bpy.data.objects.new(f"p{i}", None))
            place_channels(o, far)
            o.parent = rig
            o.parent_type = "BONE"
            o.parent_bone = bone.name
            o.matrix_parent_inverse = place_inverse_matrix(Matrix.Identity(4), far)
            objs.append((o, 3 if bone.use_relative_parent else 2))
        # The poses first: asking for the depsgraph after the assignments would evaluate them away.
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        pose, length, rest = [], [], []
        for o, _ in objs:
            pb = o.parent.evaluated_get(dg).pose.bones[o.parent_bone]
            pose += rows(pb.matrix)
            length.append(pb.bone.length)
            rest += rows(pb.bone.matrix_local)
        cases = place_assign(objs, far)
        write(f"place_{name}_{k}.json", place_record(cases, {"pose": pose, "length": length, "rest": rest}))


FAMILIES = sys.argv[sys.argv.index("--") + 2:]
if not FAMILIES or "forward" in FAMILIES:
    write("hierarchy.json", hierarchy())
    write("bones.json", bones())
    write("cameras.json", cameras())
    bits_family("unparented", 4, 1, False)
    bits_family("unparented_far", 4, 1, True)
    bits_family("one_deep", 4, 2, False)
    bits_family("three_deep", 4, 3, False)
    bits_family("three_deep_far", 4, 3, True)
    bits_bones(4)
    bits_near_axes(4)
if not FAMILIES or "place" in FAMILIES:
    place_free("free", 2, False)
    place_free("free_far", 2, True)
    place_gimbal("gimbal", 2)
    place_object("inverse", 2, False, identity=True)
    place_object("inverse_far", 1, True, identity=True)
    place_object("object", 3, False)
    place_object("object_far", 3, True)
    place_bone("bone", 3, False)
    place_bone("bone_far", 2, True)
