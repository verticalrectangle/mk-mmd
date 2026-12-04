"""Cases for mkr-rig's `conspace` module: constraint spaces and the influence blend, as Blender 4.2 computes them.

    bl -b --factory-startup --python conspace_cases.py -- OUTDIR

Seeded: writes the same cases again.
- convert_<rig>.json: `Object.convert_space` of random matrices for every pose bone of an armature (posed at random,
  every inherit_scale mode, the armature's world scaled non-uniformly or sheared) between every pair of WORLD, POSE,
  LOCAL_WITH_PARENT and LOCAL; each bone's rest and its parent's evaluated pose.
- objects.json: `Object.convert_space` between WORLD and LOCAL for objects without parent (rotated, mirrored), with
  an object parent and with a bone parent.
- owner_orient.json: a target bone's LOCAL_OWNER_ORIENT space, measured through Copy Transforms constraints (owner a
  bone in each owner space, or an object).
- blend.json: Copy Transforms in world space at influences 0, 0.3, 0.5, 0.8 and 1 between objects whose world
  matrices differ by turns of 100 to 179 degrees, non-uniform scale, shear and mirroring (and by turns small enough
  for the quaternions' linear path); and between bones of a sheared armature.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py conspace` after it.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
INHERIT = ["FULL", "FIX_SHEAR", "ALIGNED", "AVERAGE", "NONE", "NONE_LEGACY"]
SPACES = ["WORLD", "POSE", "LOCAL_WITH_PARENT", "LOCAL"]
INFLUENCES = [0.0, 0.3, 0.5, 0.8, 1.0]


def num(x):
    return float("%.9g" % x)


def rows(m):
    return [num(x) for row in m for x in row]


def direction(rng):
    while True:
        v = Vector([rng.uniform(-1, 1) for _ in range(3)])
        if 0.2 < v.length <= 1:
            return v.normalized()


def rotation(rng):
    return Quaternion([rng.gauss(0, 1) for _ in range(4)]).normalized().to_matrix()


def affine(rng, mirror=False):
    """A random matrix with turn, non-uniform scale and shear."""
    s = [rng.uniform(0.5, 1.8) for _ in range(3)]
    if mirror:
        s[rng.randrange(3)] *= -1
    m = (rotation(rng) @ Matrix.Diagonal(s) @ rotation(rng)).to_4x4()
    m.translation = Vector([rng.uniform(-2, 2) for _ in range(3)])
    return m


def stretch(rng, mirror=False):
    """A symmetric 3x3: non-uniform scale along turned axes (a shear in the frame of the turn applied after it)."""
    q = rotation(rng)
    s = [rng.uniform(0.5, 1.8) for _ in range(3)]
    if mirror:
        s[rng.randrange(3)] *= -1
    return q @ Matrix.Diagonal(s) @ q.transposed()


def clear():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def rig(rng, name, chains, extra=()):
    arm = bpy.data.armatures.new(name)
    ob = link(bpy.data.objects.new(name, arm))
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(o == ob)
    bpy.ops.object.mode_set(mode="EDIT")
    k = 0
    for c in range(chains):
        parent = None
        for i in range(rng.randint(3, 4)):
            eb = arm.edit_bones.new(f"b{c}_{i}")
            connect = parent is not None and rng.random() < 0.3
            if parent is None:
                eb.head = Vector([rng.uniform(-2, 2) for _ in range(3)])
            elif connect:
                eb.head = parent.tail
            else:
                eb.head = parent.tail + direction(rng) * rng.uniform(0.2, 1.0)
            eb.tail = eb.head + direction(rng) * rng.uniform(0.3, 1.6)
            eb.roll = rng.uniform(-math.pi, math.pi)
            if parent is not None:
                eb.parent = parent
                eb.use_connect = connect
            eb.inherit_scale = INHERIT[k % 6]
            eb.use_inherit_rotation = k % 7 != 3
            eb.use_local_location = k % 5 != 2
            k += 1
            parent = eb
    for bone_name, parent_name in extra:
        eb = arm.edit_bones.new(bone_name)
        eb.head = Vector([rng.uniform(-2, 2) for _ in range(3)])
        eb.tail = eb.head + direction(rng) * rng.uniform(0.3, 1.6)
        eb.roll = rng.uniform(-math.pi, math.pi)
        if parent_name:
            eb.parent = arm.edit_bones[parent_name]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = [rng.uniform(-1, 1) for _ in range(3)]
        pb.rotation_quaternion = Quaternion([rng.gauss(0, 1) for _ in range(4)]).normalized()
        pb.scale = [rng.uniform(0.5, 1.6) * (-1 if rng.random() < 0.2 else 1) for _ in range(3)]
    return ob


def bone_record(ev, name):
    b = ev.data.bones[name]
    return {
        "name": name,
        "matrix_local": rows(b.matrix_local),
        "length": num(b.length),
        "use_inherit_rotation": b.use_inherit_rotation,
        "inherit_scale": b.inherit_scale,
        "use_local_location": b.use_local_location,
        "use_connect": b.use_connect,
        "parent": b.parent.name if b.parent else None,
        "parent_matrix_local": rows(b.parent.matrix_local) if b.parent else None,
        "parent_matrix": rows(ev.pose.bones[b.parent.name].matrix) if b.parent else None,
        "matrix": rows(ev.pose.bones[name].matrix),
    }


def evaluated(ob):
    bpy.context.view_layer.update()
    return ob.evaluated_get(bpy.context.evaluated_depsgraph_get())


def write(name, data):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(data, f, separators=(",", ":"))


def convert_cases(rng, name, world_of):
    clear()
    ob = rig(rng, name, 3)
    world_of(ob)
    ev = evaluated(ob)
    records = []
    for pb in ev.pose.bones:
        for f in SPACES:
            for t in SPACES:
                m = affine(rng)
                out = ev.convert_space(pose_bone=pb, matrix=m, from_space=f, to_space=t)
                records.append({"bone": pb.name, "from": f, "to": t, "matrix": rows(m), "result": rows(out)})
    write(
        f"convert_{name}.json",
        {
            "armature_world": rows(ev.matrix_world),
            "bones": [bone_record(ev, pb.name) for pb in ev.pose.bones],
            "conversions": records,
        },
    )


def scaled_world(ob):
    ob.location = (0.5, -1.0, 2.0)
    ob.rotation_euler = (0.4, -1.1, 2.3)
    ob.scale = (1.3, 0.7, 1.1)


def sheared_world(ob):
    hub = link(bpy.data.objects.new("hub", None))
    hub.location = (-1.0, 0.3, 0.2)
    hub.rotation_euler = (1.2, 0.3, -0.7)
    hub.scale = (0.6, 1.5, -1.2)
    ob.parent = hub
    ob.rotation_euler = (0.3, 0.9, -0.4)
    ob.location = (0.2, 0.1, -0.5)


def object_cases(rng):
    clear()
    arm = rig(rng, "rig", 2)
    scaled_world(arm)
    objects = []
    for i, (mode, mirror) in enumerate([("XYZ", False), ("QUATERNION", True), ("ZXY", True)]):
        o = link(bpy.data.objects.new(f"free{i}", None))
        o.rotation_mode = mode
        o.location = [rng.uniform(-2, 2) for _ in range(3)]
        o.rotation_euler = [rng.uniform(-3, 3) for _ in range(3)]
        o.rotation_quaternion = Quaternion([rng.gauss(0, 1) for _ in range(4)])
        o.scale = [rng.uniform(0.5, 1.8) * (-1 if mirror and k == i % 3 else 1) for k in range(3)]
        o.delta_rotation_euler = [rng.uniform(-1, 1) for _ in range(3)]
        objects.append(o)
    parent = link(bpy.data.objects.new("parent", None))
    parent.location = (1.0, 2.0, -0.5)
    parent.rotation_euler = (0.7, -0.2, 1.9)
    parent.scale = (1.4, 0.6, -0.9)
    child = link(bpy.data.objects.new("child", None))
    child.parent = parent
    child.matrix_parent_inverse = affine(rng)
    child.rotation_euler = (0.3, 0.4, 0.5)
    objects.append(child)
    bone_child = link(bpy.data.objects.new("bone_child", None))
    bone_child.parent = arm
    bone_child.parent_type = "BONE"
    bone_child.parent_bone = arm.data.bones[2].name
    bone_child.matrix_parent_inverse = affine(rng)
    objects.append(bone_child)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    records = []
    for o in objects:
        e = o.evaluated_get(dg)
        conversions = []
        for f, t in [("WORLD", "LOCAL"), ("LOCAL", "WORLD")] * 3:
            m = affine(rng, mirror=rng.random() < 0.3)
            out = e.convert_space(matrix=m, from_space=f, to_space=t)
            conversions.append({"from": f, "to": t, "matrix": rows(m), "result": rows(out)})
        records.append(
            {
                "name": o.name,
                "matrix_basis": rows(e.matrix_basis),
                "parent_matrix_world": rows(e.parent.matrix_world) if e.parent else None,
                "matrix_parent_inverse": rows(e.matrix_parent_inverse) if e.parent else None,
                "conversions": conversions,
            }
        )
    write("objects.json", {"objects": records})


def owner_orient_cases(rng):
    clear()
    spaces = SPACES
    owners = [(f"own{i}", "b0_1" if i % 2 else None) for i in range(len(spaces))]
    ob = rig(rng, "rig", 2, extra=owners)
    scaled_world(ob)
    targets = ["b1_2", "b0_2", "b1_0", "b0_0"]
    for (owner, _), space, target in zip(owners, spaces, targets):
        c = ob.pose.bones[owner].constraints.new("COPY_TRANSFORMS")
        c.target = ob
        c.subtarget = target
        c.target_space = "LOCAL_OWNER_ORIENT"
        c.owner_space = space
    free = link(bpy.data.objects.new("own_object", None))
    c = free.constraints.new("COPY_TRANSFORMS")
    c.target = ob
    c.subtarget = "b1_1"
    c.target_space = "LOCAL_OWNER_ORIENT"
    c.owner_space = "WORLD"
    ev = evaluated(ob)
    owner_records = []
    for (owner, _), space, target in zip(owners, spaces, targets):
        owner_records.append({"owner": bone_record(ev, owner), "owner_space": space, "target": bone_record(ev, target)})
    write(
        "owner_orient.json",
        {
            "armature_world": rows(ev.matrix_world),
            "bone_owners": owner_records,
            "object_owner": {
                "target": bone_record(ev, "b1_1"),
                "target_space": c.target_space,
                "matrix_world": rows(free.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world),
            },
        },
    )


def blend_cases(rng):
    clear()
    # (turn between owner and target in degrees, owner mirrored, target mirrored)
    pairs = [(100, False, False), (135, False, False), (170, False, False), (179, False, False), (150, False, True),
             (120, True, False), (160, True, True), (0.3, False, False), (1.2, False, False), (0, False, True),
             (95, False, False), (200, False, False)]
    hub = link(bpy.data.objects.new("hub", None))
    owners = []
    for k, (degrees, mirror_a, mirror_b) in enumerate(pairs):
        ra = rotation(rng)
        rb = ra @ Matrix.Rotation(math.radians(degrees), 3, direction(rng))
        mats = []
        for r, mirror in [(ra, mirror_a), (rb, mirror_b)]:
            m = (r @ stretch(rng, mirror)).to_4x4()
            m.translation = Vector([rng.uniform(-2, 2) for _ in range(3)])
            mats.append(m)
        a = link(bpy.data.objects.new(f"own{k}", None))
        b = link(bpy.data.objects.new(f"tgt{k}", None))
        for o, m in [(a, mats[0]), (b, mats[1])]:
            o.parent = hub
            o.matrix_parent_inverse = m
        c = a.constraints.new("COPY_TRANSFORMS")
        c.target = b
        owners.append((a, b, c))
    # Bones of a sheared armature: the blend is in world space.
    ob = rig(rng, "rig", 0, extra=[(f"bown{k}", None) for k in range(3)] + [(f"btgt{k}", None) for k in range(3)])
    sheared_world(ob)
    bone_cons = []
    for k in range(3):
        pb = ob.pose.bones[f"btgt{k}"]
        pb.rotation_quaternion = Quaternion(direction(rng), math.radians(110 + 25 * k)) @ Quaternion(pb.rotation_quaternion)
        c = ob.pose.bones[f"bown{k}"].constraints.new("COPY_TRANSFORMS")
        c.target = ob
        c.subtarget = f"btgt{k}"
        bone_cons.append(c)
    objects = [{"name": a.name, "target": b.name, "results": []} for a, b, _ in owners]
    bones = [{"owner": f"bown{k}", "target": f"btgt{k}", "results": []} for k in range(3)]
    for t in INFLUENCES:
        for _, _, c in owners:
            c.influence = t
        for c in bone_cons:
            c.influence = t
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for rec, (a, b, _) in zip(objects, owners):
            rec["new"] = rows(b.evaluated_get(dg).matrix_world)
            rec["results"].append(rows(a.evaluated_get(dg).matrix_world))
        ev = ob.evaluated_get(dg)
        for rec in bones:
            rec["new"] = rows(ev.pose.bones[rec["target"]].matrix)
            rec["results"].append(rows(ev.pose.bones[rec["owner"]].matrix))
    write(
        "blend.json",
        {"influences": INFLUENCES, "objects": objects, "armature_world": rows(ob.evaluated_get(dg).matrix_world), "bones": bones},
    )




# Bit-exact families (bits_<family>_<k>.json): Blender's float32 numbers as their bits (little-endian float32, hex).
# Each file is one armature (world matrix `world`, 16) of random chains, quaternion bones, every inherit_scale mode now
# and then. Per bone (ints): parent (-1: root), inherit (index in INHERIT), flags (1: inherit rotation, 2: local
# location, 4: connected), kind (0: no constraint; 1: a muted Damped Track; 2: Copy Transforms WORLD to WORLD from
# the bone `target` at influence `influence`; 3: Copy Transforms POSE to POSE, influence 1), target (bone index or -1).
# Floats per bone (`bones`, hex): matrix (9), head (3), length (1), local (16), location (3), quaternion (4), scale (3),
# influence (1), pose (16, `pose_bone.matrix` evaluated). Conversions (`conversions`, ints `conv_bone`, `conv_from`,
# `conv_to` as indices in SPACES; floats `conv` hex: the input matrix (16) and Blender's `Object.convert_space` result
# (16)).

BITS_BONES = 80


def hexf(values):
    import numpy as np

    return np.asarray(values, dtype="<f4").tobytes().hex()


def bits_file(brng, family, k):
    clear()
    far = family == "far"
    arm = bpy.data.armatures.new(f"bits_{family}_{k}")
    ob = link(bpy.data.objects.new(arm.name, arm))
    ob.location = [brng.uniform(-430, 430) if far else brng.uniform(-2, 2) for _ in range(3)]
    ob.rotation_euler = [brng.uniform(-math.pi, math.pi) for _ in range(3)]
    if family == "scaled":
        ob.scale = [brng.uniform(0.5, 1.6) * (-1 if brng.random() < 0.2 else 1) for _ in range(3)]
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(o == ob)
    bpy.ops.object.mode_set(mode="EDIT")
    names = []
    while len(names) < BITS_BONES:
        parent = None
        for i in range(min(brng.randint(1, 8), BITS_BONES - len(names))):
            eb = arm.edit_bones.new(f"b{len(names)}")
            if parent is None:
                eb.head = Vector([brng.uniform(-2, 2) for _ in range(3)])
            else:
                eb.head = parent.tail + direction(brng) * brng.uniform(0.05, 1.0)
            eb.tail = eb.head + direction(brng) * brng.uniform(0.05, 1.5)
            eb.roll = brng.uniform(-math.pi, math.pi)
            if parent is not None:
                eb.parent = parent
                eb.use_connect = brng.random() < 0.1
            if brng.random() < 0.2:
                eb.inherit_scale = brng.choice(INHERIT)
                eb.use_inherit_rotation = brng.random() < 0.7
                eb.use_local_location = brng.random() < 0.7
            names.append(eb.name)
            parent = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    kinds, targets, influences = [], [], []
    for j, name in enumerate(names):
        pb = ob.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        pb.location = [brng.uniform(-1, 1) for _ in range(3)]
        pb.rotation_quaternion = [brng.uniform(-1, 1) for _ in range(4)]
        if brng.random() < 0.3:
            pb.scale = [brng.uniform(0.5, 1.6) * (-1 if brng.random() < 0.15 else 1) for _ in range(3)]
        kind = brng.choice((0, 0, 1, 2, 3)) if j >= 10 else 0
        target, inf = -1, 1.0
        if kind == 1:
            c = pb.constraints.new("DAMPED_TRACK")
            c.target = ob
            c.subtarget = names[brng.randrange(j)]
            c.mute = True
        elif kind in (2, 3):
            target = brng.randrange(j)
            # The target must not depend on the owner: take a bone that is not a descendant (bones come parents first,
            # so an earlier bone is never one).
            c = pb.constraints.new("COPY_TRANSFORMS")
            c.target = ob
            c.subtarget = names[target]
            if kind == 2:
                inf = brng.choice((0.3, 0.5, 0.7, brng.uniform(0.01, 0.99)))
            else:
                c.target_space = "POSE"
                c.owner_space = "POSE"
            c.influence = inf
            inf = c.influence
        kinds.append(kind)
        targets.append(target)
        influences.append(inf)
    ev = evaluated(ob)
    index = {n: i for i, n in enumerate(names)}
    floats = []
    out = {"world": hexf(rows(ev.matrix_world)), "parent": [], "inherit": [], "flags": [], "kind": kinds, "target": targets}
    for j, name in enumerate(names):
        b = ob.data.bones[name]
        pb = ob.pose.bones[name]
        out["parent"].append(index[b.parent.name] if b.parent else -1)
        out["inherit"].append(INHERIT.index(b.inherit_scale))
        out["flags"].append(int(b.use_inherit_rotation) | 2 * int(b.use_local_location) | 4 * int(b.use_connect))
        floats += [x for row in b.matrix for x in row] + list(b.head) + [b.length]
        floats += [x for row in b.matrix_local for x in row]
        floats += list(pb.location) + list(pb.rotation_quaternion) + list(pb.scale) + [influences[j]]
        floats += [x for row in ev.pose.bones[name].matrix for x in row]
    out["bones"] = hexf(floats)
    conv, cb, cf, ct = [], [], [], []
    reach = 430.0 if far else 3.0
    for j, name in enumerate(names):
        for f in SPACES:
            for t in SPACES:
                if f == t:
                    continue
                m = affine(brng)
                m.translation = Vector([brng.uniform(-reach, reach) for _ in range(3)])
                r = ev.convert_space(pose_bone=ev.pose.bones[name], matrix=m, from_space=f, to_space=t)
                conv += [x for row in m for x in row] + [x for row in r for x in row]
                cb.append(j)
                cf.append(SPACES.index(f))
                ct.append(SPACES.index(t))
    out.update(conv_bone=cb, conv_from=cf, conv_to=ct, conv=hexf(conv))
    write(f"bits_{family}_{k}.json", out)


rng = random.Random(9172)
convert_cases(rng, "scaled", scaled_world)
convert_cases(rng, "sheared", sheared_world)
object_cases(rng)
owner_orient_cases(rng)
blend_cases(rng)
brng = random.Random(31)
for family in ("near", "far", "scaled"):
    for k in range(3):
        bits_file(brng, family, k)
