"""Cases for `mkr-rig`'s `con_copy` module (Copy Transforms, Copy Rotation, Copy Location, Transformation).

Run: bl -b --factory-startup --python con_copy_cases.py -- OUTDIR

Writes OUTDIR/{copy_transforms,copy_rotation,copy_location,transformation,bones}.json. Each case holds the
constraint's settings by their RNA names, the owner's `rotation_mode`, the owner's and the target's matrices in the
constraint's owner and target spaces before it acts (a bone target's at its head, with `target_bone` giving its length
and `head_tail`), and the owner's matrix in owner space after it, at influence 1. Matrices are 16 numbers, row-major.

Object cases: owner and target spaces WORLD, random transforms (angles past 180 degrees, non-uniform and negative
scale, some under a parent that shears them) over every option. Bone cases: the settings and spaces of the
constraints on the reference scene's bones, with the matrices converted by `Object.convert_space`. Seeded.

Also the bit-exact files `bits_<family>_<k>.json` (Blender's float32 numbers; layout at their section below):
`*_bench*` the reference scene's settings, `*_modes` / `cl_bones` every other option. `-- OUTDIR bits` writes those
alone.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py con_copy` after it.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)

EULERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]
ROT_MODES = EULERS + ["QUATERNION"]


def rows(m):
    return [float("%.9g" % x) for r in m for x in r]


def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)


def rand_scale():
    if rng.random() < 0.25:
        s = rng.uniform(0.4, 1.8)
        return Vector((s, s, s)) * (-1 if rng.random() < 0.3 else 1)
    return Vector([rng.uniform(0.4, 1.8) * (-1 if rng.random() < 0.2 else 1) for _ in range(3)])


def rand_quat():
    r = rng.random()
    if r < 0.08:  # half turns
        return Quaternion(rng.choice([(0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]))
    q = Quaternion([rng.gauss(0, 1) for _ in range(4)])
    q.normalize()
    return q


def randomize(ob, modes=ROT_MODES):
    ob.rotation_mode = rng.choice(modes)
    ob.location = [rng.uniform(-3, 3) for _ in range(3)]
    if ob.rotation_mode == "QUATERNION":
        ob.rotation_quaternion = rand_quat()
    else:
        ob.rotation_euler = [rng.uniform(-2 * math.pi, 2 * math.pi) for _ in range(3)]
    ob.scale = rand_scale()


def empty(name, shear):
    ob = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(ob)
    randomize(ob)
    if shear:
        p = bpy.data.objects.new(name + "_p", None)
        bpy.context.scene.collection.objects.link(p)
        randomize(p, EULERS)
        p.scale = Vector([rng.uniform(0.4, 2.0) for _ in range(3)])
        ob.parent = p
    return ob


def settings_of(con, names):
    out = {}
    for n in names:
        v = getattr(con, n)
        out[n] = float("%.9g" % v) if isinstance(v, float) else v
    return out


AXES3 = ["x", "y", "z"]
SETTINGS = {
    "COPY_TRANSFORMS": ["mix_mode", "remove_target_shear", "head_tail", "use_bbone_shape"],
    "COPY_ROTATION": ["mix_mode", "euler_order"] + ["use_" + a for a in AXES3] + ["invert_" + a for a in AXES3],
    "COPY_LOCATION": ["use_offset", "head_tail", "use_bbone_shape"]
    + ["use_" + a for a in AXES3]
    + ["invert_" + a for a in AXES3],
    "TRANSFORM": [
        "map_from", "map_to", "from_rotation_mode", "to_euler_order", "mix_mode", "mix_mode_rot", "mix_mode_scale",
        "use_motion_extrapolate", "map_to_x_from", "map_to_y_from", "map_to_z_from",
    ]
    + [f"{e}_{m}_{a}{s}" for e in ("from", "to") for m in ("min", "max") for a in AXES3 for s in ("", "_rot", "_scale")],
}


def set_random(con):
    t = con.type
    if t == "COPY_TRANSFORMS":
        con.mix_mode = rng.choice(["REPLACE", "BEFORE_FULL", "AFTER_FULL", "BEFORE", "AFTER", "BEFORE_SPLIT", "AFTER_SPLIT"])
        con.remove_target_shear = rng.random() < 0.5
    elif t == "COPY_ROTATION":
        con.mix_mode = rng.choice(["REPLACE", "ADD", "BEFORE", "AFTER", "OFFSET"])
        con.euler_order = rng.choice(["AUTO"] + EULERS)
        for a in AXES3:
            setattr(con, "use_" + a, rng.random() < 0.8)
            setattr(con, "invert_" + a, rng.random() < 0.3)
    elif t == "COPY_LOCATION":
        con.use_offset = rng.random() < 0.5
        for a in AXES3:
            setattr(con, "use_" + a, rng.random() < 0.8)
            setattr(con, "invert_" + a, rng.random() < 0.3)
    elif t == "TRANSFORM":
        con.map_from = rng.choice(["LOCATION", "ROTATION", "SCALE"])
        con.map_to = rng.choice(["LOCATION", "ROTATION", "SCALE"])
        con.from_rotation_mode = rng.choice(
            ["AUTO"] + EULERS + ["QUATERNION", "SWING_TWIST_X", "SWING_TWIST_Y", "SWING_TWIST_Z"]
        )
        con.to_euler_order = rng.choice(["AUTO"] + EULERS)
        con.mix_mode = rng.choice(["REPLACE", "ADD"])
        con.mix_mode_rot = rng.choice(["REPLACE", "ADD", "BEFORE", "AFTER"])
        con.mix_mode_scale = rng.choice(["REPLACE", "MULTIPLY"])
        con.use_motion_extrapolate = rng.random() < 0.5
        for a in AXES3:
            setattr(con, f"map_to_{a}_from", rng.choice(["X", "Y", "Z"]))
        for end in ("from", "to"):
            for a in AXES3:
                for suffix, lo, hi in (("", -3.0, 3.0), ("_rot", -math.pi, math.pi), ("_scale", 0.2, 2.0)):
                    r = rng.random()
                    if r < 0.1:  # an empty range
                        v = rng.uniform(lo, hi)
                        mn, mx = v, v
                    elif r < 0.2:  # reversed
                        mx, mn = sorted([rng.uniform(lo, hi), rng.uniform(lo, hi)])
                    else:
                        mn, mx = sorted([rng.uniform(lo, hi), rng.uniform(lo, hi)])
                    setattr(con, f"{end}_min_{a}{suffix}", mn)
                    setattr(con, f"{end}_max_{a}{suffix}", mx)


def update():
    bpy.context.view_layer.update()


# --------------------------------------------------------------------------------------------------------------
# Object cases: world to world.


def object_cases(ctype, n, fixed=None):
    clear_scene()
    pairs = []
    for i in range(n):
        owner = empty(f"own{i}", rng.random() < 0.25)
        target = empty(f"tar{i}", rng.random() < 0.35)
        con = owner.constraints.new(ctype)
        con.target = target
        set_random(con)
        for k, v in (fixed or {}).items():
            setattr(con, k, v)
        con.mute = True
        pairs.append((owner, target, con))
    update()
    before = [(o.matrix_world.copy(), t.matrix_world.copy()) for o, t, _ in pairs]
    for _, _, c in pairs:
        c.mute = False
    update()
    cases = []
    for i, ((o, t, c), (om, tm)) in enumerate(zip(pairs, before)):
        cases.append(
            dict(
                name=f"{ctype.lower()}_{i}",
                type=ctype,
                settings=settings_of(c, SETTINGS[ctype]),
                owner_space="WORLD",
                target_space="WORLD",
                owner_rotation_mode=o.rotation_mode,
                owner=rows(om),
                target=rows(tm),
                target_bone=None,
                expected=rows(o.matrix_world),
            )
        )
    return cases


# --------------------------------------------------------------------------------------------------------------
# Bone cases: the reference scene's settings and spaces.

PI = math.pi
BENCH_TRANSFORM = [
    # (from_rotation_mode, to range +-, reversed)
    ("XYZ", PI / 2, False),
    ("XYZ", PI / 4, False),
    ("XYZ", 3 * PI / 4, False),
    ("XYZ", PI, False),
    ("XYZ", 0.6 * PI, False),
    ("ZYX", PI, True),
]


def bench_constraint(pb, kind, arm, empty_target, rest):
    if kind.startswith("TRANSFORM"):
        mode, half, rev = BENCH_TRANSFORM[int(kind.split(":")[1])]
        c = pb.constraints.new("TRANSFORM")
        c.target, c.subtarget = arm, rest
        c.owner_space = c.target_space = "LOCAL"
        c.map_from = c.map_to = "ROTATION"
        c.from_rotation_mode = mode
        c.to_euler_order = "XYZ"
        c.mix_mode, c.mix_mode_rot, c.mix_mode_scale = "ADD", "AFTER", "REPLACE"
        c.use_motion_extrapolate = True
        for a in AXES3:
            setattr(c, f"from_min_{a}_rot", -PI)
            setattr(c, f"from_max_{a}_rot", PI)
            setattr(c, f"to_min_{a}_rot", half if rev else -half)
            setattr(c, f"to_max_{a}_rot", -half if rev else half)
        return c
    if kind == "COPY_TRANSFORMS":
        c = pb.constraints.new("COPY_TRANSFORMS")
        c.target, c.subtarget = arm, rest
        c.owner_space = c.target_space = "POSE"
        return c
    if kind == "COPY_ROTATION":
        c = pb.constraints.new("COPY_ROTATION")
        c.target = empty_target
        return c
    if kind == "COPY_LOCATION":
        c = pb.constraints.new("COPY_LOCATION")
        c.target, c.subtarget = arm, rest
        c.head_tail = 1.0
        return c
    # Not the scene's: head_tail along the bone, with every mix of Copy Transforms, in pose and world space.
    if kind == "COPY_TRANSFORMS_HT":
        c = pb.constraints.new("COPY_TRANSFORMS")
        c.target, c.subtarget = arm, rest
        c.owner_space = c.target_space = rng.choice(["POSE", "WORLD"])
        set_random(c)
        c.head_tail = rng.uniform(0.0, 1.0)
        return c
    if kind == "COPY_LOCATION_HT":
        c = pb.constraints.new("COPY_LOCATION")
        c.target, c.subtarget = arm, rest
        c.owner_space = c.target_space = rng.choice(["POSE", "WORLD"])
        set_random(c)
        c.head_tail = rng.uniform(0.0, 1.0)
        return c
    raise ValueError(kind)


def bone_cases():
    clear_scene()
    kinds = (
        [f"TRANSFORM:{i}" for i in range(len(BENCH_TRANSFORM)) for _ in range(4)]
        + ["COPY_TRANSFORMS"] * 10
        + ["COPY_ROTATION"] * 10
        + ["COPY_LOCATION"] * 10
        + ["COPY_TRANSFORMS_HT"] * 10
        + ["COPY_LOCATION_HT"] * 8
    )
    data = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("rig", data)
    bpy.context.scene.collection.objects.link(arm)
    arm.rotation_mode = "XYZ"
    arm.location = (0.4, -1.2, 0.7)
    arm.rotation_euler = (0.3, -0.5, 2.1)
    arm.scale = (1.1, 0.9, 1.3)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")

    def rand_bone(name, parent=None):
        b = data.edit_bones.new(name)
        b.head = Vector([rng.uniform(-1, 1) for _ in range(3)])
        b.tail = b.head + Vector([rng.gauss(0, 1) for _ in range(3)]).normalized() * rng.uniform(0.05, 0.6)
        b.roll = rng.uniform(-PI, PI)
        b.parent = parent
        return b

    names = []
    for i, _ in enumerate(kinds):
        par = rand_bone(f"par{i}")
        rand_bone(f"own{i}", par)
        tpar = rand_bone(f"tpar{i}")
        rand_bone(f"tar{i}", tpar)
        names.append((f"own{i}", f"tar{i}"))
    bpy.ops.object.mode_set(mode="OBJECT")

    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = [rng.uniform(-0.5, 0.5) for _ in range(3)]
        pb.rotation_quaternion = rand_quat()
        pb.scale = [rng.uniform(0.6, 1.5) for _ in range(3)] if rng.random() < 0.5 else (1, 1, 1)

    tgt_empty = bpy.data.objects.new("aim", None)
    bpy.context.scene.collection.objects.link(tgt_empty)
    randomize(tgt_empty, ["QUATERNION"])

    cons = []
    for kind, (own, tar) in zip(kinds, names):
        c = bench_constraint(arm.pose.bones[own], kind, arm, tgt_empty, tar)
        c.mute = True
        cons.append(c)

    def state():
        update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = arm.evaluated_get(dg)
        return ev, {pb.name: pb.matrix.copy() for pb in ev.pose.bones}

    ev, before = state()
    inputs = []
    for c, (own, tar) in zip(cons, names):
        opb, tpb = ev.pose.bones[own], ev.pose.bones[tar]
        o_in = ev.convert_space(pose_bone=opb, matrix=before[own], from_space="POSE", to_space=c.owner_space)
        if c.target.type == "ARMATURE":
            t_in = ev.convert_space(pose_bone=tpb, matrix=before[tar], from_space="POSE", to_space=c.target_space)
            bone = dict(length=float("%.9g" % tpb.bone.length), bbone_segments=tpb.bone.bbone_segments)
        else:
            t_in = tgt_empty.matrix_world.copy()
            bone = None
        inputs.append((o_in.copy(), t_in.copy(), bone))
    for c in cons:
        c.mute = False
    ev, after = state()
    cases = []
    for i, (c, (own, tar), (o_in, t_in, bone)) in enumerate(zip(cons, names, inputs)):
        opb = ev.pose.bones[own]
        out = ev.convert_space(pose_bone=opb, matrix=after[own], from_space="POSE", to_space=c.owner_space)
        cases.append(
            dict(
                name=f"bone_{kinds[i].lower().replace(':', '_')}_{i}",
                type=c.type,
                settings=settings_of(c, SETTINGS[c.type]),
                owner_space=c.owner_space,
                target_space=c.target_space,
                owner_rotation_mode=opb.rotation_mode,
                owner=rows(o_in),
                target=rows(t_in),
                target_bone=bone,
                expected=rows(out),
            )
        )
    return cases


def write(name, cases):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump({"cases": cases}, f, separators=(",", ":"))
    print(name, len(cases))


BITS_ONLY = sys.argv[-1] == "bits"  # `-- OUTDIR bits`: the bit-exact files alone
if not BITS_ONLY:
    write("copy_transforms", object_cases("COPY_TRANSFORMS", 70))
    write("copy_rotation", object_cases("COPY_ROTATION", 90))
    write("copy_location", object_cases("COPY_LOCATION", 50))
    write("transformation", object_cases("TRANSFORM", 120))
    write("bones", bone_cases())
    # Every rotation source mode, into every channel.
    write("transformation_rotation", object_cases("TRANSFORM", 100, {"map_from": "ROTATION"}))


# --------------------------------------------------------------------------------------------------------------
# Bit-exact families: bits_<family>_<k>.json, Blender's float32 numbers as their bits (little-endian float32, hex).
#
# Object owners and targets, owner and target spaces WORLD at influence 1: the matrices the constraint reads and
# writes are then the objects' own `matrix_world`, bit for bit (a bone's constraint in another space reads the same
# maths on the matrices converted to that space). `n` cases; per case (or once, when the same for all): `modes` (the
# owner's rotation_mode), `settings` (the constraint's settings as a comma-separated string, see SETTINGS_KEYS[type]),
# `ranges` (hex, Transformation only: from_min, from_max, to_min, to_max of the mapped channels, 3 each); `data` (hex): the owner's matrix before, the
# target's, the owner's after, each its first three rows (12 numbers, row-major; the last row is 0 0 0 1).
# Copy Location from a bone (`bone`: true): `data` is the owner's matrix (12), the armature's world matrix (12), the
# target bone's `pose_bone.matrix` (12), its length (1), `head_tail` (1) and the owner's after (12).

import numpy as np  # noqa: E402

brng = random.Random(4242)


def hexf(values):
    return np.asarray(values, dtype="<f4").tobytes().hex()


def rows12(m):
    assert tuple(m[3]) == (0.0, 0.0, 0.0, 1.0)
    return [x for r in list(m)[:3] for x in r]


def bits_scale(bench):
    if bench:
        if brng.random() < 0.5:
            return Vector((1, 1, 1))
        return Vector([brng.uniform(0.7, 1.3) for _ in range(3)])
    if brng.random() < 0.25:
        s = brng.uniform(0.4, 1.8)
        return Vector((s, s, s)) * (-1 if brng.random() < 0.3 else 1)
    return Vector([brng.uniform(0.4, 1.8) * (-1 if brng.random() < 0.2 else 1) for _ in range(3)])


def bits_quat():
    if brng.random() < 0.05:
        return Quaternion(brng.choice([(0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 0, 0)]))
    q = Quaternion([brng.gauss(0, 1) for _ in range(4)])
    q.normalize()
    return q


def bits_empty(name, mode, far, bench, shear):
    ob = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(ob)
    reach = 430.0 if far else 2.0
    ob.rotation_mode = mode
    ob.location = [brng.uniform(-reach, reach) for _ in range(3)]
    if mode == "QUATERNION":
        ob.rotation_quaternion = bits_quat()
    else:
        ob.rotation_euler = [brng.uniform(-2 * math.pi, 2 * math.pi) for _ in range(3)]
    ob.scale = bits_scale(bench)
    if shear:
        p = bpy.data.objects.new(name + "_p", None)
        bpy.context.scene.collection.objects.link(p)
        p.rotation_euler = [brng.uniform(-math.pi, math.pi) for _ in range(3)]
        p.scale = Vector([brng.uniform(0.4, 2.0) for _ in range(3)])
        ob.parent = p
    return ob


def flags3(con, prefix):
    return "".join("1" if getattr(con, prefix + a) else "0" for a in AXES3)


SETTINGS_KEYS = {
    "COPY_TRANSFORMS": "mix_mode,remove_target_shear",
    "COPY_ROTATION": "mix_mode,euler_order,use_xyz,invert_xyz",
    "COPY_LOCATION": "use_xyz,invert_xyz,use_offset",
    "TRANSFORM": "map_from,map_to,from_rotation_mode,to_euler_order,mix_mode,mix_mode_rot,mix_mode_scale,"
    "use_motion_extrapolate,map_to_x_from,map_to_y_from,map_to_z_from",
}


def settings_string(con):
    t = con.type
    if t == "COPY_TRANSFORMS":
        return f"{con.mix_mode},{int(con.remove_target_shear)}"
    if t == "COPY_ROTATION":
        return f"{con.mix_mode},{con.euler_order},{flags3(con, 'use_')},{flags3(con, 'invert_')}"
    if t == "COPY_LOCATION":
        return f"{flags3(con, 'use_')},{flags3(con, 'invert_')},{int(con.use_offset)}"
    return ",".join(
        [con.map_from, con.map_to, con.from_rotation_mode, con.to_euler_order, con.mix_mode, con.mix_mode_rot,
         con.mix_mode_scale, str(int(con.use_motion_extrapolate)), con.map_to_x_from, con.map_to_y_from,
         con.map_to_z_from]
    )


def transform_ranges(con):
    suffix = {"LOCATION": "", "ROTATION": "_rot", "SCALE": "_scale"}
    out = []
    for end, ch in (("from", con.map_from), ("to", con.map_to)):
        for m in ("min", "max"):
            out += [getattr(con, f"{end}_{m}_{a}{suffix[ch]}") for a in AXES3]
    return out


def set_bench_transform(c, variant):
    mode, half, rev = BENCH_TRANSFORM[variant]
    c.map_from = c.map_to = "ROTATION"
    c.from_rotation_mode = mode
    c.to_euler_order = "XYZ"
    c.mix_mode, c.mix_mode_rot, c.mix_mode_scale = "ADD", "AFTER", "REPLACE"
    c.use_motion_extrapolate = True
    for a in AXES3:
        setattr(c, f"from_min_{a}_rot", -PI)
        setattr(c, f"from_max_{a}_rot", PI)
        setattr(c, f"to_min_{a}_rot", half if rev else -half)
        setattr(c, f"to_max_{a}_rot", -half if rev else half)


def set_random_bits(con):
    """`set_random` with this section's own generator, so the files above stay as they were."""
    global rng
    saved, rng = rng, brng
    try:
        set_random(con)
    finally:
        rng = saved


def bits_objects(family, k, ctype, n, far, bench, setup):
    clear_scene()
    pairs = []
    for i in range(n):
        mode = "QUATERNION" if bench else brng.choice(ROT_MODES)
        shear = not bench and brng.random() < 0.25
        owner = bits_empty(f"o{i}", mode, far, bench, shear)
        target = bits_empty(f"t{i}", "QUATERNION" if bench else brng.choice(ROT_MODES), far, bench,
                            not bench and brng.random() < 0.35)
        con = owner.constraints.new(ctype)
        con.target = target
        setup(con)
        con.mute = True
        pairs.append((owner, target, con))
    update()
    before = [(rows12(o.matrix_world), rows12(t.matrix_world)) for o, t, _ in pairs]
    for _, _, c in pairs:
        c.mute = False
    update()
    data, ranges = [], []
    for (o, t, c), (om, tm) in zip(pairs, before):
        data += om + tm + rows12(o.matrix_world)
        if ctype == "TRANSFORM":
            ranges += transform_ranges(c)
    out = {
        "family": family,
        "type": ctype,
        "modes": [o.rotation_mode for o, _, _ in pairs],
        "settings": [settings_string(c) for _, _, c in pairs],
        "data": hexf(data),
    }
    if ranges:
        out["ranges"] = ranges
    write_bits(f"bits_{family}_{k}", out)


def bits_location_from_bones(family, k, n, far, bench):
    clear_scene()
    data_arm = bpy.data.armatures.new(f"bits_{family}_{k}")
    arm = bpy.data.objects.new(data_arm.name, data_arm)
    bpy.context.scene.collection.objects.link(arm)
    reach = 430.0 if far else 2.0
    arm.location = [brng.uniform(-reach, reach) for _ in range(3)]
    arm.rotation_euler = [brng.uniform(-PI, PI) for _ in range(3)]
    if not bench:
        arm.scale = [brng.uniform(0.5, 1.6) for _ in range(3)]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for i in range(n):
        b = data_arm.edit_bones.new(f"b{i}")
        b.head = Vector([brng.uniform(-1, 1) for _ in range(3)])
        b.tail = b.head + Vector([brng.gauss(0, 1) for _ in range(3)]).normalized() * brng.uniform(0.03, 0.6)
        b.roll = brng.uniform(-PI, PI)
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.location = [brng.uniform(-0.5, 0.5) for _ in range(3)]
        pb.rotation_quaternion = bits_quat()
        if not bench and brng.random() < 0.5:
            pb.scale = [brng.uniform(0.6, 1.5) for _ in range(3)]
    pairs = []
    for i in range(n):
        owner = bits_empty(f"o{i}", "QUATERNION" if bench else brng.choice(ROT_MODES), far, bench, False)
        con = owner.constraints.new("COPY_LOCATION")
        con.target, con.subtarget = arm, f"b{i}"
        if bench:
            con.head_tail = 1.0
        else:
            set_random_bits(con)
            con.head_tail = brng.choice([0.0, 1.0, brng.uniform(0, 1), brng.uniform(0, 1)])
        con.mute = True
        pairs.append((owner, con))
    update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = arm.evaluated_get(dg)
    world = rows12(ev.matrix_world)
    before = []
    for i, (o, c) in enumerate(pairs):
        pb = ev.pose.bones[f"b{i}"]
        before.append(rows12(o.matrix_world) + world + rows12(pb.matrix) + [pb.bone.length, c.head_tail])
    for _, c in pairs:
        c.mute = False
    update()
    data = []
    for (o, c), b in zip(pairs, before):
        data += b + rows12(o.matrix_world)
    out = {
        "family": family,
        "type": "COPY_LOCATION",
        "bone": True,
        "modes": [o.rotation_mode for o, _ in pairs],
        "settings": [settings_string(c) for _, c in pairs],
        "data": hexf(data),
    }
    write_bits(f"bits_{family}_{k}", out)


def write_bits(name, data):
    """`modes` and `settings` the same for every case are written once (a string), `ranges` once (12 numbers)."""
    n = len(data["modes"])
    data["n"] = n
    for key in ("modes", "settings"):
        if len(set(data[key])) == 1:
            data[key] = data[key][0]
    if "ranges" in data:
        r = data["ranges"]
        if all(r[i * 12 : i * 12 + 12] == r[:12] for i in range(n)):
            r = r[:12]
        data["ranges"] = hexf(r)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(name, n, os.path.getsize(path))


def fixed_ct(c):
    c.mix_mode = "REPLACE"


def fixed_cr(c):
    pass  # REPLACE, AUTO, every axis, no inversion: the defaults


# The scene's own settings: 1000 cases near the origin and 1000 400 m out each.
BENCH_N = 1000
for far, k in ((False, 0), (True, 1)):
    bits_objects("ct_bench", k, "COPY_TRANSFORMS", BENCH_N, far, True, fixed_ct)
    bits_objects("cr_bench", k, "COPY_ROTATION", BENCH_N, far, True, fixed_cr)
    for v in range(len(BENCH_TRANSFORM)):
        bits_objects(f"tr_bench{v}", k, "TRANSFORM", BENCH_N, far, True, lambda c, v=v: set_bench_transform(c, v))
    for j in range(2):
        bits_location_from_bones("cl_bench", 2 * k + j, 500, far, True)
# Every other option.
MODES_N = 700
for far, k in ((False, 0), (True, 1)):
    bits_objects("ct_modes", k, "COPY_TRANSFORMS", MODES_N, far, False, set_random_bits)
    bits_objects("cr_modes", k, "COPY_ROTATION", MODES_N, far, False, set_random_bits)
    bits_objects("cl_modes", k, "COPY_LOCATION", MODES_N, far, False, set_random_bits)
    bits_objects("tr_modes", k, "TRANSFORM", 500, far, False, set_random_bits)
    bits_location_from_bones("cl_bones", k, 500, far, False)
