"""Cases for mkr-rig's `con_track` module (Limit Rotation, Damped Track, Locked Track, Track To) from Blender's own
evaluation.

Run: bl -b --factory-startup --python con_track_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/<group>.json is {"cases": [case, ...]}. A case holds the owner's
matrix in the constraint's owner space before the constraint ("owner", the constraint muted) and after it ("expect"),
16 numbers in row-major order, the constraint's settings as Blender names them ("settings") and what the constraint
reads of its target:
- object cases: the owner is an object (sometimes under a parent with a non-uniform scale, so sheared; sometimes
  negatively scaled), owner and target spaces WORLD, influence 1; "target" is the target's world matrix.
- "bone_target" (tracking cases whose target is a bone with a head_tail): the armature's world matrix, the bone's
  pose matrix and rest length, and the head_tail, besides the resulting world matrix in "target".
- bone owner cases: Limit Rotation in LOCAL owner space with the bench's settings, the matrices being the bone's
  local-space matrices from `Object.convert_space`; Locked Track and Damped Track in WORLD space on a bone, the
  matrices being the armature's world matrix times the bone's pose matrix.
"owner_rotation_mode" is the owner's rotation mode (Limit Rotation's AUTO order).
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Quaternion, Vector

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)
scene = bpy.context.scene
view_layer = bpy.context.view_layer

EULERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]
TRACKS = ["TRACK_X", "TRACK_Y", "TRACK_Z", "TRACK_NEGATIVE_X", "TRACK_NEGATIVE_Y", "TRACK_NEGATIVE_Z"]
TRACK_VEC = {
    "TRACK_X": (1, 0, 0), "TRACK_Y": (0, 1, 0), "TRACK_Z": (0, 0, 1),
    "TRACK_NEGATIVE_X": (-1, 0, 0), "TRACK_NEGATIVE_Y": (0, -1, 0), "TRACK_NEGATIVE_Z": (0, 0, -1),
}
LOCKS = ["LOCK_X", "LOCK_Y", "LOCK_Z"]
LOCK_VEC = {"LOCK_X": (1, 0, 0), "LOCK_Y": (0, 1, 0), "LOCK_Z": (0, 0, 1)}
UPS = ["UP_X", "UP_Y", "UP_Z"]
TRACKTO_TRACKS = ["TRACK_X", "TRACK_Y", "TRACK_Z", "TRACK_NEGATIVE_X", "TRACK_NEGATIVE_Y", "TRACK_NEGATIVE_Z"]


def rows(m):
    return [x for row in m for x in row]


def link(ob):
    scene.collection.objects.link(ob)
    return ob


parent = link(bpy.data.objects.new("parent", None))
owner = link(bpy.data.objects.new("owner", None))
target = link(bpy.data.objects.new("target", None))

rig = link(bpy.data.objects.new("rig", bpy.data.armatures.new("rig")))
view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
eb = rig.data.edit_bones
root = eb.new("root")
root.head, root.tail = (0, 0, 0), (0, 1, 0)
mid = eb.new("mid")
mid.head, mid.tail, mid.roll, mid.parent = (0, 1, 0), (0.3, 1.8, 0.4), 0.7, root
tip = eb.new("tip")
tip.head, tip.tail, tip.roll, tip.parent = (0.3, 1.8, 0.4), (0.2, 2.9, 0.1), -1.2, mid
bpy.ops.object.mode_set(mode="OBJECT")
for pb in rig.pose.bones:
    pb.rotation_mode = "QUATERNION"


def rand_unit():
    while True:
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        if 0.05 < v.length <= 1:
            return v.normalized()


def rand_scale(neg=0.15):
    if rng.random() < 0.3:
        s = rng.uniform(0.4, 2.0)
        v = [s, s, s]
    else:
        v = [rng.uniform(0.3, 2.5) for _ in range(3)]
    return [(-x if rng.random() < neg else x) for x in v]


def rand_loc(r=3.0):
    return [rng.uniform(-r, r) for _ in range(3)]


def set_rotation(ob, mode=None, wide=False):
    ob.rotation_mode = mode or rng.choice(EULERS + ["QUATERNION"])
    lim = 3 * math.pi if wide else math.pi
    if ob.rotation_mode == "QUATERNION":
        ob.rotation_quaternion = Quaternion(rand_unit(), rng.uniform(-math.pi, math.pi))
    elif ob.rotation_mode == "AXIS_ANGLE":
        ob.rotation_axis_angle = [rng.uniform(-lim, lim)] + list(rand_unit())
    else:
        ob.rotation_euler = [rng.uniform(-lim, lim) for _ in range(3)]


def place_owner(shear_p=0.3, neg=0.15, mode=None, wide=False):
    owner.location = rand_loc()
    set_rotation(owner, mode, wide)
    owner.scale = rand_scale(neg)
    if rng.random() < shear_p:
        owner.parent = parent
        parent.location = rand_loc()
        set_rotation(parent)
        parent.scale = rand_scale(0.2)
    else:
        owner.parent = None


def place_target():
    target.location = rand_loc()
    set_rotation(target)
    target.scale = rand_scale(0.1)


def pose_rig(scale_p=0.4):
    rig.location = rand_loc()
    set_rotation(rig)
    rig.scale = rand_scale(0.1)
    for pb in rig.pose.bones:
        pb.rotation_quaternion = Quaternion(rand_unit(), rng.uniform(-math.pi, math.pi))
        pb.location = rand_loc(0.3) if rng.random() < 0.3 else (0, 0, 0)
        pb.scale = rand_scale(0.1) if rng.random() < scale_p else (1, 1, 1)


def clear_constraints():
    for ob in (owner,):
        while ob.constraints:
            ob.constraints.remove(ob.constraints[0])
    for pb in rig.pose.bones:
        while pb.constraints:
            pb.constraints.remove(pb.constraints[0])


def axis_world(m, v):
    return (m.to_3x3() @ Vector(v)).normalized()


def run(con, get):
    """The owner's matrix with the constraint muted and with it on."""
    con.mute = True
    view_layer.update()
    before = get()
    con.mute = False
    view_layer.update()
    return before, get()


def exact_place(ob):
    """An unrotated placement whose numbers are exact in 32-bit floats (dyadic location, scales of +-1/2, 1, 2), so
    that a target can be put exactly on the owner's degenerate direction with every step of Blender's 32-bit
    arithmetic exact: there Blender's result is not continuous, and a target merely near it makes Blender's result
    rounding noise."""
    ob.parent = None
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = (0, 0, 0)
    ob.location = [rng.randint(-24, 24) / 8 for _ in range(3)]
    ob.scale = [rng.choice([0.5, 1, 2]) * rng.choice([1, 1, -1]) for _ in range(3)]


def target_point_mode(m_in, axis, mode):
    """Where to put the target round an owner whose matrix is m_in; axis is the degenerate direction."""
    loc = m_in.to_translation()
    d = rng.uniform(0.3, 4.0)
    if mode == "random":
        return loc + rand_unit() * d
    if mode == "coincident":
        return loc.copy()
    if mode == "along":  # axis is exactly a world axis: change one coordinate only, by a power of two
        axis = Vector([round(c) for c in axis])
        assert axis.length == 1, axis
        return loc + axis * rng.choice([0.5, 1, 2, 4])
    if mode == "near_along":  # far enough off it that Blender's 32-bit rounding does not swamp the offset
        perp = axis.cross(rand_unit()).normalized()
        return loc + axis * d + perp * d * 10 ** rng.uniform(-1.2, -0.5)
    raise ValueError(mode)


groups = {}


def add(group, case):
    groups.setdefault(group, []).append(case)


def tracking_settings(kind):
    if kind == "DAMPED_TRACK":
        return {"track_axis": rng.choice(TRACKS)}
    if kind == "LOCKED_TRACK":
        return {"track_axis": rng.choice(TRACKS), "lock_axis": rng.choice(LOCKS)}
    return {"track_axis": rng.choice(TRACKTO_TRACKS), "up_axis": rng.choice(UPS),
            "use_target_z": rng.random() < 0.5}


def special_axis(kind, s, m_in, tgt_m):
    """The direction where the constraint is degenerate, and its mode name."""
    if kind == "DAMPED_TRACK":  # straight behind
        return -axis_world(m_in, TRACK_VEC[s["track_axis"]])
    if kind == "LOCKED_TRACK":  # along the locked axis
        return axis_world(m_in, LOCK_VEC[s["lock_axis"]]) * rng.choice([1, -1])
    # Track To: straight along the up vector
    up = tgt_m.col[2].to_3d().normalized() if s["use_target_z"] else Vector((0, 0, 1))
    return up * rng.choice([1, -1])


def object_tracking(kind, n):
    for i in range(n):
        clear_constraints()
        place_owner()
        place_target()
        s = tracking_settings(kind)
        con = owner.constraints.new(kind)
        for k, v in s.items():
            setattr(con, k, v)
        mode = rng.choice(["random"] * 5 + ["coincident", "along", "along", "near_along", "near_along"])
        bone_target = None
        if kind != "TRACK_TO" and rng.random() < 0.2:
            pose_rig()
            con.target = rig
            con.subtarget = rng.choice(["root", "mid", "tip"])
            con.head_tail = rng.choice([0.0, 1.0, rng.uniform(0, 1)])
            mode = "random"
        else:
            con.target = target
        # Locked Track with the target on the owner's location: Blender's result is rounding (left as it is or
        # collapsed onto the locked axis) unless every step is exact.
        if mode == "along" or (mode == "coincident" and kind == "LOCKED_TRACK"):
            exact_place(owner)
            exact_place(target)
        con.mute = True
        view_layer.update()
        m_in = owner.matrix_world.copy()
        if mode != "random":
            special = special_axis(kind, s, m_in, target.matrix_world)
            target.location = target_point_mode(m_in, special, mode)
        before, after = run(con, lambda: owner.matrix_world.copy())
        if con.subtarget:
            pb = rig.pose.bones[con.subtarget]
            tm = rig.matrix_world @ pb.matrix
            tm.translation = rig.matrix_world @ pb.head.lerp(pb.tail, con.head_tail)
            bone_target = {"armature": rows(rig.matrix_world), "pose": rows(pb.matrix), "length": pb.bone.length,
                           "head_tail": con.head_tail}
        else:
            tm = target.matrix_world.copy()
        case = {"name": f"{kind.lower()}_{i}_{mode}", "settings": s, "owner": rows(before), "target": rows(tm),
                "expect": rows(after)}
        if bone_target:
            case["bone_target"] = bone_target
        add(kind.lower(), case)


def bone_tracking(kind, n, settings):
    """A tracking constraint on a bone in world space (the bench's Locked Track; Damped Track)."""
    for i in range(n):
        clear_constraints()
        pose_rig(scale_p=0.2)
        place_target()
        pb = rig.pose.bones[rng.choice(["mid", "tip"])]
        con = pb.constraints.new(kind)
        s = dict(settings)
        for k, v in s.items():
            setattr(con, k, v)
        con.target = target
        con.mute = True
        view_layer.update()
        m_in = rig.matrix_world @ pb.matrix
        mode = rng.choice(["random"] * 6 + ["near_along"])
        if mode != "random":
            special = special_axis(kind, s, m_in, target.matrix_world)
            target.location = target_point_mode(m_in, special, mode)
        before, after = run(con, lambda: rig.matrix_world @ pb.matrix)
        add(kind.lower() + "_bone", {"name": f"{kind.lower()}_bone_{i}_{mode}", "settings": s, "owner": rows(before),
                                     "target": rows(target.matrix_world), "expect": rows(after)})


def rand_limits():
    regime = rng.choice(["normal", "normal", "normal", "wide", "inverted", "equal", "beyond", "half"])
    if regime == "normal":
        a, b = sorted(rng.uniform(-math.pi, math.pi) for _ in range(2))
    elif regime == "wide":
        a = rng.uniform(-4, 0)
        b = a + rng.uniform(2 * math.pi, 9)
    elif regime == "inverted":
        b, a = sorted(rng.uniform(-math.pi, math.pi) for _ in range(2))
    elif regime == "equal":
        a = b = rng.uniform(-math.pi, math.pi)
    elif regime == "beyond":
        a = rng.uniform(-7, 7)
        b = a + rng.uniform(0.1, 5)
    else:
        a, b = rng.uniform(-0.5, 0.5), math.pi
    return a, b


def limit_settings():
    s = {"euler_order": rng.choice(["AUTO"] * 3 + EULERS), "use_legacy_behavior": rng.random() < 0.25}
    for ax in "xyz":
        s["use_limit_" + ax] = rng.random() < 0.6
        s["min_" + ax], s["max_" + ax] = rand_limits()
    if rng.random() < 0.05:
        for ax in "xyz":
            s["use_limit_" + ax] = False
    return s


def set_limit(con, s):
    for k, v in s.items():
        setattr(con, k, v)
    return {k: getattr(con, k) for k in s}  # as Blender stores them (float32)


def object_limit_rotation(n):
    for i in range(n):
        clear_constraints()
        mode = rng.choice(EULERS + ["QUATERNION", "AXIS_ANGLE"])
        place_owner(shear_p=0.25, neg=0.1, mode=mode, wide=rng.random() < 0.3)
        con = owner.constraints.new("LIMIT_ROTATION")
        s = set_limit(con, limit_settings())
        before, after = run(con, lambda: owner.matrix_world.copy())
        add("limit_rotation", {"name": f"limit_rotation_{i}", "settings": s, "owner_rotation_mode": mode,
                               "owner": rows(before), "expect": rows(after)})


BENCH_LIMITS = [  # the bench's Limit Rotation settings (bones, owner space LOCAL, rotation mode QUATERNION)
    {"use_limit_y": True, "min_y": -math.radians(85), "max_y": math.radians(85), "euler_order": "AUTO"},
    {"use_limit_y": True, "min_y": -math.radians(75), "max_y": math.radians(75), "euler_order": "AUTO"},
    {"use_limit_y": True, "min_y": -math.radians(15), "max_y": math.radians(15), "euler_order": "YXZ"},
    {"use_limit_x": True, "min_x": math.radians(0.5), "max_x": math.pi, "euler_order": "AUTO"},
    {"use_limit_y": True, "min_y": -math.radians(85), "max_y": math.radians(75), "euler_order": "AUTO"},
    {"use_limit_y": True, "min_y": -math.radians(75), "max_y": math.radians(85), "euler_order": "AUTO"},
]


def bone_limit_rotation(n):
    for i in range(n):
        clear_constraints()
        pose_rig(scale_p=0.2)
        pb = rig.pose.bones[rng.choice(["mid", "tip"])]
        bench = BENCH_LIMITS[i % len(BENCH_LIMITS)]
        # rotations inside, just outside and far outside the limits: one angle about the limited axis, others small
        ax = "y" if bench.get("use_limit_y") else "x"
        lo, hi = bench["min_" + ax], bench["max_" + ax]
        regime = rng.choice(["inside", "outside", "far", "random"])
        if regime == "inside":
            ang = rng.uniform(lo, hi)
        elif regime == "outside":
            ang = rng.choice([lo - rng.uniform(0, 0.3), hi + rng.uniform(0, 0.3)])
        elif regime == "far":
            ang = rng.uniform(-math.pi, math.pi)
        if regime == "random":
            pb.rotation_quaternion = Quaternion(rand_unit(), rng.uniform(-math.pi, math.pi))
        else:
            axis = Vector((1, 0, 0)) if ax == "x" else Vector((0, 1, 0))
            q = Quaternion(axis, ang)
            pb.rotation_quaternion = Quaternion(rand_unit(), rng.uniform(-0.4, 0.4)) @ q
        con = pb.constraints.new("LIMIT_ROTATION")
        con.owner_space = "LOCAL"
        s = set_limit(con, dict({"use_limit_x": False, "use_limit_y": False, "use_limit_z": False,
                                 "use_legacy_behavior": False, "min_x": 0.0, "max_x": 0.0, "min_y": 0.0,
                                 "max_y": 0.0, "min_z": 0.0, "max_z": 0.0}, **bench))

        def local():
            return rig.convert_space(pose_bone=pb, matrix=pb.matrix, from_space="POSE", to_space="LOCAL")

        before, after = run(con, local)
        add("limit_rotation_bone", {"name": f"limit_rotation_bone_{i}_{regime}", "settings": s,
                                    "owner_rotation_mode": "QUATERNION", "owner": rows(before),
                                    "expect": rows(after)})


object_limit_rotation(320)
bone_limit_rotation(150)
object_tracking("DAMPED_TRACK", 260)
object_tracking("LOCKED_TRACK", 260)
object_tracking("TRACK_TO", 260)
bone_tracking("LOCKED_TRACK", 60, {"track_axis": "TRACK_X", "lock_axis": "LOCK_Y"})
bone_tracking("DAMPED_TRACK", 40, {"track_axis": "TRACK_Y"})
# The bench's object Damped Track: TRACK_Z to an empty.
for i in range(40):
    clear_constraints()
    place_owner(shear_p=0.0, neg=0.0, mode="XYZ")
    place_target()
    con = owner.constraints.new("DAMPED_TRACK")
    con.track_axis = "TRACK_Z"
    con.target = target
    before, after = run(con, lambda: owner.matrix_world.copy())
    add("damped_track_bench", {"name": f"damped_track_bench_{i}", "settings": {"track_axis": "TRACK_Z"},
                               "owner": rows(before), "target": rows(target.matrix_world), "expect": rows(after)})

for group, cases in groups.items():
    with open(os.path.join(OUT, group + ".json"), "w") as f:
        json.dump({"cases": cases}, f, separators=(",", ":"))
    print(group, len(cases), os.path.getsize(os.path.join(OUT, group + ".json")))
