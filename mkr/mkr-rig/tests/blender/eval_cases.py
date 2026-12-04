"""Cases for mkr-rig's `eval` module: little scenes built from nothing, each dumped as a scene file
(`mkmmd/blender/scene_dump.py`) and as Blender's own evaluation over 16 frames (`mkmmd/blender/truth_dump.py`).

    bl -b --factory-startup --python eval_cases.py -- OUTDIR [SCRATCH]

Writes OUTDIR/<case>/scene/ and OUTDIR/<case>/truth/ for each case (the scenes are saved to SCRATCH, default
~/mk-scratch/native/truth/scratch/eval_<case>.blend):
- bone_target_empty: an empty on a bone as the target of other bones' constraints in the same armature;
- cross_armature: bones aiming at, copying and mapping from an object and a bone of another armature;
- object_stack: an object with a three-constraint stack at influence 0.3, under a rotated, scaled parent;
- scaled_bone_parent: objects on scaled bones (tail parenting, relative parenting) and an object under one;
- keyed_influence: bone and object constraints whose influences are keyed through 0 and partial values;
- connected_constraints: a connected chain under constraints in several spaces (`LOCAL_OWNER_ORIENT` too), inherit
  scale modes;
- rest_position: an armature in rest position with posed, constrained bones and an object on a bone.
"""

import json
import math
import os
import random
import runpy
import sys

import bpy
from mathutils import Euler, Matrix

argv = sys.argv[sys.argv.index("--") + 1 :]
OUT = argv[0]
SCRATCH = argv[1] if len(argv) > 1 else os.path.expanduser("~/mk-scratch/native/truth/scratch")
HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER_DIR = os.path.join(HERE, "../../../../mkmmd/blender")
sys.path.insert(0, BLENDER_DIR)
import scene_dump  # noqa: E402

FRAMES = 16
rng = random.Random(20261204)


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.frame_start, s.frame_end = 1, FRAMES
    return s


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def empty(name, loc=(0, 0, 0)):
    o = link(bpy.data.objects.new(name, None))
    o.location = loc
    return o


def key(owner, path, values, index=-1):
    """Keys `path` of `owner` (an object, a pose bone, a constraint) at (frame, value) pairs."""
    for frame, v in values:
        if index >= 0:
            getattr(owner, path)[index] = v
        else:
            setattr(owner, path, v)
        owner.keyframe_insert(path, index=index, frame=frame)


def wander(owner, path, n, lo, hi, frames=(1, 6, 11, 16)):
    """Keys an `n`-vector property through random values."""
    key(owner, path, [(f, tuple(rng.uniform(lo, hi) for _ in range(n))) for f in frames])


def quat_wander(owner, frames=(1, 6, 11, 16)):
    vals = []
    for f in frames:
        e = Euler([rng.uniform(-1.2, 1.2) for _ in range(3)])
        vals.append((f, tuple(e.to_quaternion())))
    key(owner, "rotation_quaternion", vals)


def armature(name, bones, loc=(0, 0, 0)):
    """bones: (name, head, tail, parent, roll, connected)."""
    arm = bpy.data.armatures.new(name)
    obj = link(bpy.data.objects.new(name, arm))
    obj.location = loc
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, head, tail, parent, roll, connected in bones:
        eb = arm.edit_bones.new(bname)
        eb.head, eb.tail, eb.roll = head, tail, roll
        if parent:
            eb.parent = arm.edit_bones[parent]
            eb.use_connect = connected
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def on_bone(obj, rig, bone, inverse=None):
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone
    if inverse is not None:
        obj.matrix_parent_inverse = inverse


def con(owner, kind, **settings):
    c = owner.constraints.new(kind)
    for k, v in settings.items():
        setattr(c, k, v)
    return c


def odd_inverse():
    return Matrix.LocRotScale((0.2, -0.1, 0.3), Euler((0.3, -0.2, 0.5)), (1.1, 0.9, 1.2))


# ---------------------------------------------------------------------------------------------------------- cases


def bone_target_empty():
    rig = armature(
        "Rig",
        [
            ("hip", (0, 0, 0), (0, 0, 1), None, 0.0, False),
            ("spine", (0, 0, 1), (0, 0.2, 2), "hip", 0.3, True),
            ("arm", (0.8, 0, 1.5), (1.6, 0, 1.6), "spine", 0.0, False),
            ("hand", (1.6, 0, 1.6), (2.1, 0.1, 1.6), "arm", 0.5, True),
            ("free", (-1, 0, 0), (-1, 0, 0.7), None, 0.0, False),
        ],
    )
    pb = rig.pose.bones
    quat_wander(pb["hip"])
    pb["spine"].rotation_mode = "XZY"
    wander(pb["spine"], "rotation_euler", 3, -0.6, 0.6)
    wander(pb["hip"], "location", 3, -0.3, 0.3)
    grip = empty("Grip", (0.3, 0.4, 0.5))
    on_bone(grip, rig, "spine", odd_inverse())
    wander(grip, "location", 3, -0.5, 0.8)
    aim = empty("Aim", (1.0, -0.5, 0.2))
    on_bone(aim, rig, "spine")
    con(pb["hand"], "COPY_ROTATION", target=grip, owner_space="WORLD", target_space="WORLD")
    con(pb["hand"], "LOCKED_TRACK", target=aim, track_axis="TRACK_Z", lock_axis="LOCK_Y")
    con(pb["arm"], "TRACK_TO", target=grip, track_axis="TRACK_Y", up_axis="UP_Z")
    con(pb["free"], "COPY_LOCATION", target=grip, owner_space="WORLD", target_space="WORLD")
    con(pb["free"], "DAMPED_TRACK", target=aim, track_axis="TRACK_NEGATIVE_X")


def cross_armature():
    a = armature(
        "RigA",
        [
            ("base", (0, 0, 0), (0, 0, 1), None, 0.0, False),
            ("head", (0, 0, 1), (0, 0, 1.6), "base", 0.0, True),
            ("eye", (0.2, 0.3, 1.3), (0.2, 0.6, 1.3), "head", 0.0, False),
            ("twist", (-0.4, 0, 0.5), (-0.4, 0, 1.0), "base", 1.0, False),
        ],
        loc=(0, 0, 0),
    )
    a.rotation_euler = (0.2, -0.3, 0.9)
    a.scale = (1.2, 0.8, 1.0)
    b = armature(
        "RigB",
        [
            ("body", (0, 0, 0), (0, 0, 1.2), None, 0.0, False),
            ("neck", (0, 0, 1.2), (0.1, 0.1, 1.7), "body", -0.4, True),
        ],
        loc=(2.0, 1.0, 0.0),
    )
    wander(b, "location", 3, -1.0, 3.0)
    pbb = b.pose.bones
    quat_wander(pbb["body"])
    quat_wander(pbb["neck"])
    wander(pbb["neck"], "scale", 3, 0.7, 1.3)
    look = empty("Look", (0.0, 0.5, 0.2))
    on_bone(look, b, "neck")
    pba = a.pose.bones
    quat_wander(pba["base"])
    con(pba["head"], "DAMPED_TRACK", target=look, track_axis="TRACK_Y")
    con(pba["eye"], "COPY_TRANSFORMS", target=b, subtarget="neck", head_tail=0.5, owner_space="POSE", target_space="POSE")
    t = con(
        pba["twist"], "TRANSFORM", target=b, subtarget="neck", owner_space="LOCAL", target_space="LOCAL",
        map_from="ROTATION", map_to="ROTATION", mix_mode_rot="AFTER", from_rotation_mode="XYZ", to_euler_order="XYZ",
    )
    for ax in "xyz":
        setattr(t, f"from_min_{ax}_rot", -math.pi)
        setattr(t, f"from_max_{ax}_rot", math.pi)
        setattr(t, f"to_min_{ax}_rot", -math.pi)
        setattr(t, f"to_max_{ax}_rot", math.pi)


def object_stack():
    base = empty("Base", (0.5, -0.5, 0.2))
    base.rotation_euler = (0.4, 0.1, -0.7)
    base.scale = (1.3, 0.7, 1.1)
    body = empty("Body", (0.3, 0.2, 0.1))
    body.parent = base
    body.matrix_parent_inverse = odd_inverse()
    body.rotation_mode = "YXZ"
    wander(body, "rotation_euler", 3, -1.0, 1.0)
    wander(body, "location", 3, -0.5, 0.5)
    t1, t2, t3 = empty("T1"), empty("T2"), empty("T3")
    t1.rotation_mode = "QUATERNION"
    quat_wander(t1)
    wander(t2, "location", 3, -2, 2)
    wander(t3, "location", 3, -3, 3)
    con(body, "COPY_ROTATION", target=t1, owner_space="LOCAL", target_space="WORLD", influence=0.3)
    con(body, "COPY_LOCATION", target=t2, use_offset=True, influence=0.3)
    con(body, "DAMPED_TRACK", target=t3, track_axis="TRACK_Y", influence=0.3)
    # A second owner without parent, its LOCAL space its own rotation.
    lone = empty("Lone", (1, 1, 1))
    lone.rotation_euler = (0.5, 0.2, -0.3)
    lone.scale = (1.0, -1.0, 2.0)
    con(lone, "COPY_ROTATION", target=t1, owner_space="LOCAL", target_space="LOCAL", mix_mode="ADD", influence=0.3)
    con(lone, "TRACK_TO", target=t3, track_axis="TRACK_NEGATIVE_Z", up_axis="UP_Y", influence=0.3)


def scaled_bone_parent():
    rig = armature(
        "Rig",
        [
            ("upper", (0, 0, 0), (0, 0.3, 1.2), None, 0.2, False),
            ("lower", (0, 0.3, 1.2), (0.2, 0.3, 2.0), "upper", 0.0, True),
            ("side", (0.5, 0, 0.5), (0.5, 0, 1.0), "upper", 0.0, False),
        ],
    )
    rig.rotation_euler = (0.0, 0.3, 0.6)
    pb = rig.pose.bones
    wander(pb["upper"], "scale", 3, 0.5, 1.6)
    quat_wander(pb["upper"])
    quat_wander(pb["lower"])
    pb["side"].rotation_mode = "AXIS_ANGLE"
    key(pb["side"], "rotation_axis_angle", [(1, (0.3, 1, 0, 0)), (16, (2.0, 0.2, 1.0, 0.4))])
    rig.data.bones["lower"].use_relative_parent = True
    rig.data.bones["side"].inherit_scale = "ALIGNED"
    prop = empty("Prop", (0.1, 0.2, 0.3))
    on_bone(prop, rig, "upper", odd_inverse())
    rel = empty("Rel", (0.4, 0.0, 1.5))
    on_bone(rel, rig, "lower")
    side = empty("SideProp")
    on_bone(side, rig, "side")
    child = empty("PropChild", (0.0, 0.5, 0.0))
    child.parent = prop
    child.rotation_mode = "QUATERNION"
    quat_wander(child)


def keyed_influence():
    rig = armature(
        "Rig",
        [
            ("src", (0, 0, 0), (0, 0, 1), None, 0.0, False),
            ("dst", (1, 0, 0), (1, 0.5, 1), None, 0.7, False),
            ("dst_child", (1, 0.5, 1), (1, 0.5, 1.5), "dst", 0.0, True),
        ],
    )
    pb = rig.pose.bones
    quat_wander(pb["src"])
    wander(pb["src"], "location", 3, -1, 1)
    quat_wander(pb["dst"])
    c = con(pb["dst"], "COPY_TRANSFORMS", target=rig, subtarget="src", owner_space="POSE", target_space="POSE")
    key(c, "influence", [(1, 0.0), (4, 0.0), (8, 0.37), (12, 1.0), (16, 0.6)])
    t = empty("Target")
    wander(t, "location", 3, -2, 2)
    o = empty("Follower", (1, 2, 0))
    o.rotation_mode = "QUATERNION"
    quat_wander(o)
    c = con(o, "COPY_ROTATION", target=t1_rot())
    key(c, "influence", [(1, 1.0), (6, 0.2), (12, 0.0), (16, 0.8)])
    c = con(o, "DAMPED_TRACK", target=t, track_axis="TRACK_Z")
    key(c, "influence", [(1, 0.5), (16, 1.0)])


def t1_rot():
    r = empty("Spinner")
    wander(r, "rotation_euler", 3, -2, 2)
    return r


def connected_constraints():
    rig = armature(
        "Rig",
        [
            ("b1", (0, 0, 0), (0, 0.1, 1), None, 0.0, False),
            ("b2", (0, 0.1, 1), (0.2, 0.1, 1.8), "b1", 0.3, True),
            ("b3", (0.2, 0.1, 1.8), (0.2, 0.4, 2.4), "b2", -0.6, True),
            ("b4", (0.2, 0.4, 2.4), (0.3, 0.4, 2.9), "b3", 0.0, True),
            ("ref", (1, 0, 0), (1, 0, 1), None, 0.9, False),
        ],
    )
    rig.scale = (1.0, 1.0, -1.0)
    bones = rig.data.bones
    bones["b3"].inherit_scale = "FIX_SHEAR"
    bones["b4"].inherit_scale = "AVERAGE"
    bones["b2"].use_inherit_rotation = True
    pb = rig.pose.bones
    for name in ("b1", "b2", "b3", "b4", "ref"):
        quat_wander(pb[name])
    wander(pb["b2"], "scale", 3, 0.7, 1.4)
    wander(pb["ref"], "location", 3, -0.5, 0.5)
    e = empty("Orient")
    wander(e, "rotation_euler", 3, -1.5, 1.5)
    wander(e, "location", 3, -1, 1)
    con(pb["b2"], "COPY_ROTATION", target=e, owner_space="WORLD", target_space="WORLD", mix_mode="BEFORE")
    lr = con(pb["b2"], "LIMIT_ROTATION", owner_space="LOCAL", use_limit_x=True, min_x=-0.3, max_x=0.4, use_limit_z=True, min_z=-0.2, max_z=0.2)
    t = con(pb["b3"], "TRANSFORM", target=e, owner_space="LOCAL", target_space="WORLD", map_from="LOCATION", map_to="ROTATION")
    t.from_min_x, t.from_max_x, t.to_min_x_rot, t.to_max_x_rot = -1.0, 1.0, -0.8, 0.8
    t.from_min_y, t.from_max_y, t.to_min_z_rot, t.to_max_z_rot = -1.0, 1.0, 0.5, -0.5
    con(pb["b3"], "COPY_ROTATION", target=rig, subtarget="ref", owner_space="LOCAL", target_space="LOCAL_OWNER_ORIENT", influence=0.6)
    con(pb["b4"], "COPY_LOCATION", target=e, owner_space="WORLD", target_space="WORLD")
    con(pb["b4"], "COPY_TRANSFORMS", target=rig, subtarget="ref", owner_space="LOCAL_WITH_PARENT", target_space="LOCAL_WITH_PARENT", mix_mode="AFTER_SPLIT", influence=0.5)
    del lr


def rest_position():
    rig = armature(
        "Rig",
        [
            ("a", (0, 0, 0), (0, 0, 1), None, 0.0, False),
            ("b", (0, 0, 1), (0, 0.5, 1.6), "a", 0.0, True),
        ],
    )
    pb = rig.pose.bones
    quat_wander(pb["a"])
    quat_wander(pb["b"])
    t = empty("T")
    wander(t, "location", 3, -1, 1)
    con(pb["b"], "DAMPED_TRACK", target=t)
    rig.data.pose_position = "REST"
    wander(rig, "location", 3, -1, 1)
    p = empty("P", (0.1, 0.2, 0.3))
    on_bone(p, rig, "b")


CASES = [bone_target_empty, cross_armature, object_stack, scaled_bone_parent, keyed_influence, connected_constraints, rest_position]

DUMP = os.path.join(BLENDER_DIR, "truth_dump.py")
os.makedirs(SCRATCH, exist_ok=True)
for case in CASES:
    name = case.__name__
    fresh()
    case()
    bpy.context.scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(SCRATCH, f"eval_{name}.blend"))
    out = os.path.join(OUT, name)
    scene_dump.dump(os.path.join(out, "scene"))
    sys.argv = [sys.argv[0], "--", os.path.join(out, "truth")]
    runpy.run_path(DUMP, run_name="__main__")
    tj = os.path.join(out, "truth", "truth.json")
    with open(tj) as f:
        doc = json.load(f)
    doc.pop("timing")  # changes run to run
    with open(tj, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"eval_cases: {name} written", flush=True)
