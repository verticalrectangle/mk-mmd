"""Cases for `mkr-rig`'s `con_more` module (Child Of, Limit Location, Limit Scale, Copy Scale, Limit Distance).

Run: bl -b --factory-startup --python con_more_cases.py -- OUTDIR

Writes OUTDIR/<name>.json, each {"cases": [...]}. A case holds the constraint's settings by their RNA names, the owner's
and the target's `rotation_mode` (a bone target's: its pose bone's), the owner's and the target's matrices in the
constraint's owner and target spaces before it acts (a bone target's at its head, with `target_bone` giving its length),
and the owner's matrix in owner space after it, at influence 1. Matrices are 16 numbers, row-major.

Object cases: random spaces (WORLD, LOCAL), random transforms (angles past 180 degrees, non-uniform and negative scale,
some under a parent that shears them), targets objects or bones of a posed armature, every setting random. Bone cases:
the same on pose bones of a sheared armature, every owner and target space, matrices converted by
`Object.convert_space`. Survey cases: exactly the settings the library and the scenes make (`specs/survey.md`). Seeded.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py con_more` after it.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261205)

EULERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]
ROT_MODES = EULERS + ["QUATERNION", "AXIS_ANGLE"]
AXES3 = ["x", "y", "z"]
OBJECT_SPACES = ["WORLD", "LOCAL"]
BONE_OWNER_SPACES = ["WORLD", "POSE", "LOCAL_WITH_PARENT", "LOCAL"]

LIMIT = (
    [f"use_{e}_{a}" for e in ("min", "max") for a in AXES3]
    + [f"{e}_{a}" for e in ("min", "max") for a in AXES3]
    + ["use_transform_limit"]
)
SETTINGS = {
    "CHILD_OF": [f"use_{k}_{a}" for k in ("location", "rotation", "scale") for a in AXES3]
    + ["inverse_matrix", "set_inverse_pending"],
    "LIMIT_LOCATION": LIMIT,
    "LIMIT_SCALE": LIMIT,
    "COPY_SCALE": ["use_x", "use_y", "use_z", "power", "use_make_uniform", "use_offset", "use_add"],
    "LIMIT_DISTANCE": ["distance", "limit_mode", "use_transform_limit", "head_tail", "use_bbone_shape"],
}
HAS_TARGET = {"CHILD_OF", "COPY_SCALE", "LIMIT_DISTANCE"}


def rows(m):
    return [float("%.9g" % x) for r in m for x in r]


def settings_of(con):
    out = {}
    for n in SETTINGS[con.type]:
        v = getattr(con, n)
        if isinstance(v, float):
            v = float("%.9g" % v)
        elif isinstance(v, Matrix):
            v = rows(v)
        out[n] = v
    return out


def rand_scale():
    if rng.random() < 0.25:
        s = rng.uniform(0.4, 1.8)
        return Vector((s, s, s)) * (-1 if rng.random() < 0.3 else 1)
    return Vector([rng.uniform(0.4, 1.8) * (-1 if rng.random() < 0.2 else 1) for _ in range(3)])


def rand_quat():
    if rng.random() < 0.08:  # half turns
        return Quaternion(rng.choice([(0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]))
    q = Quaternion([rng.gauss(0, 1) for _ in range(4)])
    q.normalize()
    return q


def rand_matrix():
    return Matrix.LocRotScale(Vector([rng.uniform(-3, 3) for _ in range(3)]), rand_quat(), rand_scale())


def randomize(ob, modes=ROT_MODES):
    ob.rotation_mode = rng.choice(modes)
    ob.location = [rng.uniform(-3, 3) for _ in range(3)]
    if ob.rotation_mode == "QUATERNION":
        ob.rotation_quaternion = rand_quat()
    elif ob.rotation_mode == "AXIS_ANGLE":
        ob.rotation_axis_angle = [rng.uniform(-2 * math.pi, 2 * math.pi)] + [rng.gauss(0, 1) for _ in range(3)]
    else:
        ob.rotation_euler = [rng.uniform(-2 * math.pi, 2 * math.pi) for _ in range(3)]
    ob.scale = rand_scale()


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def empty(name, shear):
    ob = link(bpy.data.objects.new(name, None))
    randomize(ob)
    if shear:
        p = link(bpy.data.objects.new(name + "_p", None))
        randomize(p, EULERS)
        p.scale = Vector([rng.uniform(0.4, 2.0) for _ in range(3)])
        ob.parent = p
    return ob


def rand_limits(con, lo, hi):
    for a in AXES3:
        for end in ("min", "max"):
            setattr(con, f"use_{end}_{a}", rng.random() < 0.5)
        r = rng.random()
        mn, mx = sorted([rng.uniform(lo, hi), rng.uniform(lo, hi)])
        if r < 0.12:  # crossed: min above max
            mn, mx = mx, mn
        elif r < 0.2:  # one value
            mx = mn
        setattr(con, f"min_{a}", mn)
        setattr(con, f"max_{a}", mx)
    con.use_transform_limit = rng.random() < 0.5


def set_random(con):
    t = con.type
    if t == "CHILD_OF":
        r = rng.random()
        for k in ("location", "rotation", "scale"):
            for a in AXES3:
                setattr(con, f"use_{k}_{a}", True if r < 0.2 else rng.random() < 0.6)
        con.inverse_matrix = Matrix.Identity(4) if rng.random() < 0.3 else rand_matrix()
    elif t == "LIMIT_LOCATION":
        rand_limits(con, -3.0, 3.0)
    elif t == "LIMIT_SCALE":
        rand_limits(con, -1.0, 2.0)
    elif t == "COPY_SCALE":
        for a in AXES3:
            setattr(con, "use_" + a, rng.random() < 0.75)
        r = rng.random()
        con.power = 1.0 if r < 0.4 else rng.choice([0.0, -1.0, 0.5, 2.0, rng.uniform(-2.0, 3.0)])
        con.use_make_uniform = rng.random() < 0.35
        con.use_offset = rng.random() < 0.5
        con.use_add = rng.random() < 0.4
    elif t == "LIMIT_DISTANCE":
        con.limit_mode = rng.choice(["LIMITDIST_INSIDE", "LIMITDIST_OUTSIDE", "LIMITDIST_ONSURFACE"])
        con.distance = rng.uniform(0.3, 6.0)
        con.use_transform_limit = rng.random() < 0.5


def update():
    bpy.context.view_layer.update()


def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    for a in list(bpy.data.armatures):
        bpy.data.armatures.remove(a)


# --------------------------------------------------------------------------------------------------------------
# An armature of random posed bones, sheared by its object's non-uniform scale and a rotated parent.


def rig(name, n_chains):
    data = bpy.data.armatures.new(name)
    arm = link(bpy.data.objects.new(name, data))
    arm.rotation_mode = "XYZ"
    arm.location = (0.4, -1.2, 0.7)
    arm.rotation_euler = (0.3, -0.5, 2.1)
    arm.scale = (1.1, 0.9, 1.3)
    p = link(bpy.data.objects.new(name + "_p", None))
    p.rotation_euler = (0.7, 0.2, -0.4)
    p.scale = (1.4, 0.8, 1.1)
    arm.parent = p
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")

    def bone(bname, parent=None):
        b = data.edit_bones.new(bname)
        b.head = Vector([rng.uniform(-1, 1) for _ in range(3)])
        b.tail = b.head + Vector([rng.gauss(0, 1) for _ in range(3)]).normalized() * rng.uniform(0.05, 0.8)
        b.roll = rng.uniform(-math.pi, math.pi)
        b.parent = parent
        return b

    chains = []
    for i in range(n_chains):
        par = bone(f"p{i}")
        bone(f"b{i}", par)
        chains.append(f"b{i}")
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = rng.choice(ROT_MODES)
        pb.location = [rng.uniform(-0.5, 0.5) for _ in range(3)]
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = rand_quat()
        elif pb.rotation_mode == "AXIS_ANGLE":
            pb.rotation_axis_angle = [rng.uniform(-math.pi, math.pi)] + [rng.gauss(0, 1) for _ in range(3)]
        else:
            pb.rotation_euler = [rng.uniform(-math.pi, math.pi) for _ in range(3)]
        r = rng.random()
        if r < 0.4:
            pb.scale = [rng.uniform(0.6, 1.5) for _ in range(3)]
        elif r < 0.55:
            pb.scale = [rng.uniform(0.6, 1.5) * (-1 if rng.random() < 0.4 else 1) for _ in range(3)]
    return arm, chains


# --------------------------------------------------------------------------------------------------------------
# Generic case recording: owners (objects or pose bones) with one constraint each, muted while the inputs are read.


class Slot:
    """One owner and its constraint: `owner` an object, or (armature, bone name)."""

    def __init__(self, owner, con, target_bone=None):
        self.owner, self.con, self.target_bone = owner, con, target_bone


def evaluated(ob):
    return ob.evaluated_get(bpy.context.evaluated_depsgraph_get())


def owner_matrix(s, space=None):
    """The owner's matrix in `space` (the constraint's owner space by default), as the depsgraph has it now."""
    space = space or s.con.owner_space
    if isinstance(s.owner, tuple):
        arm, name = s.owner
        ev = evaluated(arm)
        pb = ev.pose.bones[name]
        return ev.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space=space).copy()
    ob = evaluated(s.owner)
    return ob.convert_space(matrix=ob.matrix_world, from_space="WORLD", to_space=space).copy()


def target_info(s):
    c = s.con
    if c.type not in HAS_TARGET:
        return None, None, None
    tg = c.target
    if tg.type == "ARMATURE" and c.subtarget:
        ev = evaluated(tg)
        pb = ev.pose.bones[c.subtarget]
        m = ev.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space=c.target_space).copy()
        bone = dict(length=float("%.9g" % pb.bone.length), bbone_segments=pb.bone.bbone_segments)
        return m, bone, pb.rotation_mode
    ev = evaluated(tg)
    m = ev.convert_space(matrix=ev.matrix_world, from_space="WORLD", to_space=c.target_space).copy()
    return m, None, tg.rotation_mode


def owner_mode(s):
    if isinstance(s.owner, tuple):
        arm, name = s.owner
        return arm.pose.bones[name].rotation_mode
    return s.owner.rotation_mode


def record(prefix, slots):
    for s in slots:
        s.con.mute = True
    update()
    inputs = [(owner_matrix(s), owner_matrix(s, "WORLD")) + target_info(s) for s in slots]
    for s in slots:
        s.con.mute = False
    update()
    after = [(owner_matrix(s), owner_matrix(s, "WORLD")) for s in slots]
    # `use_transform_limit` only limits the transform tools: flipped, every owner comes out bit for bit the same.
    limits = [s for s in slots if hasattr(s.con, "use_transform_limit")]
    for s in limits:
        s.con.use_transform_limit = not s.con.use_transform_limit
    update()
    for s, (m, _) in zip(slots, after):
        if s in limits and owner_matrix(s) != m:
            raise AssertionError(f"use_transform_limit changed {s.con.type} on {s.con.id_data.name}")
    for s in limits:
        s.con.use_transform_limit = not s.con.use_transform_limit
    if limits:
        print(prefix, "use_transform_limit flipped on", len(limits), "constraints: no owner changed")
    cases = []
    for i, (s, (o_in, o_world, t_in, bone, t_mode), (o_out, w_out)) in enumerate(zip(slots, inputs, after)):
        c = s.con
        cases.append(
            dict(
                name=f"{prefix}_{i}",
                type=c.type,
                settings=settings_of(c),
                owner_space=c.owner_space,
                target_space=c.target_space if c.type in HAS_TARGET else None,
                owner_rotation_mode=owner_mode(s),
                target_rotation_mode=t_mode,
                owner=rows(o_in),
                target=rows(t_in) if t_in is not None else None,
                target_bone=bone,
                expected=rows(o_out),
                # Child Of in another owner space: the world matrices too (its result is the world matrix).
                owner_world=rows(o_world) if c.type == "CHILD_OF" and c.owner_space != "WORLD" else None,
                expected_world=rows(w_out) if c.type == "CHILD_OF" and c.owner_space != "WORLD" else None,
            )
        )
    return cases


def pick_target(con, arm, bones, i):
    """An object target or a bone of `arm` (half each)."""
    if con.type not in HAS_TARGET:
        return
    if rng.random() < 0.5:
        con.target = empty(f"tar{i}", rng.random() < 0.35)
        con.target_space = rng.choice(OBJECT_SPACES)
    else:
        con.target, con.subtarget = arm, rng.choice(bones)
        con.target_space = rng.choice(BONE_OWNER_SPACES)
        if con.type == "LIMIT_DISTANCE":
            con.head_tail = rng.choice([0.0, 1.0, rng.uniform(0.0, 1.0)])


def object_cases(ctype, n, fixed=None):
    clear_scene()
    arm, bones = rig("tr", 12)
    slots = []
    for i in range(n):
        owner = empty(f"own{i}", rng.random() < 0.3)
        con = owner.constraints.new(ctype)
        con.owner_space = rng.choice(OBJECT_SPACES)
        pick_target(con, arm, bones, i)
        set_random(con)
        for k, v in (fixed or {}).items():
            setattr(con, k, v)
        slots.append(Slot(owner, con))
    return record(f"{ctype.lower()}_object", slots)


def bone_cases(ctype, n):
    clear_scene()
    arm, bones = rig("rg", n + 8)
    slots = []
    for i in range(n):
        name = bones[i]
        con = arm.pose.bones[name].constraints.new(ctype)
        con.owner_space = rng.choice(BONE_OWNER_SPACES)
        if ctype in HAS_TARGET:
            if rng.random() < 0.7:
                con.target, con.subtarget = arm, rng.choice(bones[n:])
                con.target_space = rng.choice(BONE_OWNER_SPACES)
                if ctype == "LIMIT_DISTANCE":
                    con.head_tail = rng.choice([0.0, 1.0, rng.uniform(0.0, 1.0)])
            else:
                con.target = empty(f"tar{i}", rng.random() < 0.35)
                con.target_space = "WORLD"
        set_random(con)
        slots.append(Slot((arm, name), con))
    return record(f"{ctype.lower()}_bone", slots)


# --------------------------------------------------------------------------------------------------------------
# What the library and the scenes make (specs/survey.md, "Constraint settings not in the bench").


def survey_cases():
    clear_scene()
    arm, bones = rig("sv", 10)
    slots = []
    # Child Of, world to world, an object on a bone or an object: all channels, and the library's ride (no scale,
    # an identity inverse), and an inverse set from the target's matrix as Set Inverse leaves it.
    for i in range(36):
        owner = empty(f"cho{i}", rng.random() < 0.3)
        con = owner.constraints.new("CHILD_OF")
        if i % 2:
            con.target, con.subtarget = arm, rng.choice(bones)
        else:
            con.target = empty(f"chot{i}", rng.random() < 0.35)
        kind = i % 6 // 2
        if kind == 1:
            con.use_scale_x = con.use_scale_y = con.use_scale_z = False
        con.inverse_matrix = Matrix.Identity(4)
        if kind == 2:
            con.inverse_matrix = rand_matrix()
        slots.append(Slot(owner, con))
    # Limit Location in the owner's local space, after a Copy Location with offset (a prop riding a target).
    for i in range(16):
        owner = empty(f"llo{i}", rng.random() < 0.7)
        cl = owner.constraints.new("COPY_LOCATION")
        cl.target, cl.use_offset = empty(f"llt{i}", False), True
        cl.use_x = cl.use_y = rng.random() < 0.3
        con = owner.constraints.new("LIMIT_LOCATION")
        con.owner_space = "LOCAL"
        for a in rng.sample(AXES3, rng.randint(1, 3)):
            lo = rng.uniform(-1.0, 0.5)
            setattr(con, f"use_min_{a}", True)
            setattr(con, f"use_max_{a}", True)
            setattr(con, f"min_{a}", lo)
            setattr(con, f"max_{a}", lo + rng.uniform(0.0, 1.5))
        slots.append(Slot(owner, con))
    # Copy Scale with offset from a parented root (its scale and its parent's), world to world.
    for i in range(12):
        owner = empty(f"cso{i}", rng.random() < 0.5)
        root = empty(f"csr{i}", True)
        con = owner.constraints.new("COPY_SCALE")
        con.target, con.use_offset = root, True
        slots.append(Slot(owner, con))
    return record("survey", slots)


def write(name, cases):
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump({"cases": cases}, f, separators=(",", ":"))
    print(name, len(cases), os.path.getsize(path))


write("child_of_objects", object_cases("CHILD_OF", 160))
write("child_of_bones", bone_cases("CHILD_OF", 100))
write("limit_location_objects", object_cases("LIMIT_LOCATION", 120))
write("limit_location_bones", bone_cases("LIMIT_LOCATION", 60))
write("limit_scale_objects", object_cases("LIMIT_SCALE", 120))
write("limit_scale_bones", bone_cases("LIMIT_SCALE", 60))
write("copy_scale_objects", object_cases("COPY_SCALE", 160))
write("copy_scale_bones", bone_cases("COPY_SCALE", 80))
write("limit_distance_objects", object_cases("LIMIT_DISTANCE", 140))
write("limit_distance_bones", bone_cases("LIMIT_DISTANCE", 80))
write("survey", survey_cases())
# Every channel of a Child Of off; Copy Scale made uniform from no axis.
write(
    "edges",
    object_cases("CHILD_OF", 10, {f"use_{k}_{a}": False for k in ("location", "rotation", "scale") for a in AXES3})
    + object_cases("COPY_SCALE", 10, {"use_make_uniform": True, "use_x": False, "use_y": False, "use_z": False}),
)
