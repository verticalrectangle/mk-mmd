"""The truth module's case: a small scene made from nothing, dumped by mkmmd/blender/truth_dump.py for 20 frames.

    bl -b --factory-startup --python truth_cases.py -- OUTDIR [SCRATCH]

Writes OUTDIR/small/ (the dump) and OUTDIR/small/check.json: values read on a few frames through the plain API
(`pose_bone.matrix`, the evaluated objects' `matrix_world`, the evaluated key's values, ...), with which the Rust
test checks the dump's layout. The scene is saved to SCRATCH (default ~/mk-scratch/native/truth/scratch/small.blend).
The script also fails if a value the dump reads from the original datablocks differs from the evaluated one.
"""

import json
import math
import os
import runpy
import sys

import bpy
import mathutils

argv = sys.argv[sys.argv.index("--") + 1 :]
OUT = os.path.join(argv[0], "small")
SCRATCH = argv[1] if len(argv) > 1 else os.path.expanduser("~/mk-scratch/native/truth/scratch/small.blend")
DUMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../mkmmd/blender/truth_dump.py")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 20


def key(obj, path, values, index=-1):
    for frame, v in values:
        if index >= 0:
            getattr(obj, path)[index] = v
        else:
            setattr(obj, path, v)
        obj.keyframe_insert(path, index=index, frame=frame)


def link(obj):
    scene.collection.objects.link(obj)
    return obj


# A target empty, keyed, hidden from render on some frames.
target = link(bpy.data.objects.new("Target", None))
key(target, "location", [(1, (1.0, -2.0, 0.5)), (20, (-1.5, 1.0, 2.0))])
target.rotation_mode = "QUATERNION"
key(target, "rotation_quaternion", [(1, (1, 0, 0, 0)), (20, (0.0, 0.0, 0.0, 1.0))])
key(target, "hide_render", [(1, False), (8, True), (14, False)])

# Armature one: a three-bone chain with an IK on its tip, a copy rotation on its root.
def armature(name, bones):
    arm = bpy.data.armatures.new(name)
    obj = link(bpy.data.objects.new(name, arm))
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    for bname, head, tail, parent, roll in bones:
        eb = arm.edit_bones.new(bname)
        eb.head, eb.tail, eb.roll = head, tail, roll
        if parent:
            eb.parent = arm.edit_bones[parent]
            eb.use_connect = tuple(eb.parent.tail) == tuple(head)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


one = armature(
    "RigOne",
    [
        ("root", (0, 0, 0), (0, 0, 1), None, 0.0),
        ("mid", (0, 0, 1), (0, 0.3, 2), "root", 0.4),
        ("tip", (0, 0.3, 2), (0, 0.3, 2.8), "mid", -1.0),
        ("loose", (1, 0, 0), (1.5, 0, 0.2), None, 0.0),
    ],
)
one.location = (0.5, 0.2, 0.0)
one.scale = (1.0, -1.0, 1.0)
pb = one.pose.bones
ik = pb["tip"].constraints.new("IK")
ik.target, ik.chain_count = target, 2
key(ik, "influence", [(1, 0.3), (20, 1.0)])
cr = pb["root"].constraints.new("COPY_ROTATION")
cr.target, cr.influence = target, 0.3
pb["loose"].rotation_mode = "QUATERNION"
key(pb["loose"], "rotation_quaternion", [(1, (1, 0, 0, 0)), (10, (0.0, 1.0, 0.0, 0.0)), (20, (0.7, 0.1, 0.7, 0.1))])
key(pb["loose"], "location", [(1, (0, 0, 0)), (20, (0.2, -0.4, 1.0))])

# Armature two: parented to a bone of the first; a copy location from it and a damped track to the target.
two = armature(
    "RigTwo",
    [("base", (0, 0, 0), (0, 1, 0), None, 0.0), ("head", (0, 1, 0), (0, 1, 1), "base", 0.0)],
)
two.parent, two.parent_type, two.parent_bone = one, "BONE", "loose"
cl = two.pose.bones["base"].constraints.new("COPY_LOCATION")
cl.target, cl.subtarget, cl.head_tail = one, "tip", 1.0
dt = two.pose.bones["head"].constraints.new("DAMPED_TRACK")
dt.target = target
key(dt, "influence", [(1, 0.0), (20, 1.0)])

# Keyed mesh with a shape key; an object constraint with a keyed influence.
mesh = bpy.data.meshes.new("Blob")
mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
blob = link(bpy.data.objects.new("Blob", mesh))
blob.shape_key_add(name="Basis")
smile = blob.shape_key_add(name="Smile")
blob.shape_key_add(name="Frown").value = 0.25
key(smile, "value", [(1, 0.0), (20, 1.0)])
key(blob, "rotation_euler", [(1, (0, 0, 0)), (20, (math.pi, 0.5, -0.25))])
key(blob, "scale", [(1, (1, 1, 1)), (20, (-1.0, 2.0, 0.5))])
oc = blob.constraints.new("DAMPED_TRACK")
oc.target = target
key(oc, "influence", [(1, 1.0), (20, 0.0)])

# Keyed camera.
cam_data = bpy.data.cameras.new("Lens")
cam = link(bpy.data.objects.new("Cam", cam_data))
key(cam_data, "lens", [(1, 35.0), (20, 85.0)])
key(cam_data, "shift_x", [(1, 0.0), (20, 0.2)])
cam_data.shift_y, cam_data.sensor_width, cam_data.clip_start, cam_data.clip_end = -0.1, 32.0, 0.05, 300.0
key(cam, "location", [(1, (0, -10, 2)), (20, (3, -8, 2))])

# A poly curve with a keyed point and a hook to the target; a Bezier curve keyed.
cdata = bpy.data.curves.new("Wire", "CURVE")
cdata.dimensions = "3D"
sp = cdata.splines.new("POLY")
sp.points.add(3)
for i, p in enumerate(sp.points):
    p.co = (i, 0.0, 0.0, 1.0)
wire = link(bpy.data.objects.new("Wire", cdata))
key(sp.points[1], "co", [(1, (1.0, 0.0, 0.0, 1.0)), (20, (1.0, 2.0, 1.0, 1.0))])
hook = wire.modifiers.new("Hook", "HOOK")
hook.object = target
hook.vertex_indices_set([3])
hook.strength = 0.7
bdata = bpy.data.curves.new("Arc", "CURVE")
bdata.dimensions = "3D"
bs = bdata.splines.new("BEZIER")
bs.bezier_points.add(1)
for i, bp in enumerate(bs.bezier_points):
    bp.co, bp.handle_left, bp.handle_right = (i, 0, 0), (i - 0.3, -0.2, 0), (i + 0.3, 0.2, 0)
arc = link(bpy.data.objects.new("Arc", bdata))
key(bs.bezier_points[1], "co", [(1, (1.0, 0.0, 0.0)), (20, (1.0, 1.0, -1.0))])

os.makedirs(os.path.dirname(SCRATCH), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=SCRATCH)

# Values on a few frames through the plain API, evaluated datablocks; originals checked against them.
rows = lambda m: [x for r in m for x in r]  # noqa: E731
check = []
for frame in (1, 7, 8, 14, 20):
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    rec = {"frame": frame, "bones": {}, "objects": {}, "hide_render": {}, "keys": {}, "influences": {}}
    for arm in (one, two):
        ae = arm.evaluated_get(dg)
        for b in ae.pose.bones:
            rec["bones"][f"{arm.name}/{b.name}"] = rows(b.matrix)
            assert rows(b.matrix) == rows(arm.pose.bones[b.name].matrix), (arm.name, b.name, frame)
    for o in scene.objects:
        oe = o.evaluated_get(dg)
        rec["objects"][o.name] = rows(oe.matrix_world)
        rec["hide_render"][o.name] = oe.hide_render
        assert rows(oe.matrix_world) == rows(o.matrix_world), (o.name, frame)
        assert oe.hide_render == o.hide_render, (o.name, frame)
    ke = blob.data.shape_keys.evaluated_get(dg)
    rec["keys"] = {kb.name: kb.value for kb in ke.key_blocks}
    assert [kb.value for kb in ke.key_blocks] == [kb.value for kb in blob.data.shape_keys.key_blocks], frame
    rec["camera"] = [getattr(cam.evaluated_get(dg).data, f) for f in ("lens", "shift_x", "shift_y", "sensor_width", "clip_start", "clip_end")]
    we = wire.evaluated_get(dg)
    rec["wire"] = [list(p.co) for p in we.to_curve(dg, apply_modifiers=True).splines[0].points]
    we.to_curve_clear()
    rec["influences"] = {
        "RigOne/tip/IK": one.evaluated_get(dg).pose.bones["tip"].constraints["IK"].influence,
        "RigTwo/head/Damped Track": two.evaluated_get(dg).pose.bones["head"].constraints["Damped Track"].influence,
        "Blob//Damped Track": blob.evaluated_get(dg).constraints["Damped Track"].influence,
    }
    check.append(rec)

sys.argv = [sys.argv[0], "--", OUT]
runpy.run_path(DUMP, run_name="__main__")
with open(os.path.join(OUT, "check.json"), "w") as f:
    json.dump(check, f, indent=1)
# The dump's timing changes run to run: drop it from the committed case.
with open(os.path.join(OUT, "truth.json")) as f:
    doc = json.load(f)
doc.pop("timing")
with open(os.path.join(OUT, "truth.json"), "w") as f:
    json.dump(doc, f, indent=1)

# Every empty family: no shape keys, cameras or animated influences; an armature without bones, a curve without
# splines. Dumped for 3 frames into OUTDIR/empty/.
EMPTY = os.path.join(argv[0], "empty")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
lone = link(bpy.data.objects.new("Lone", None))
key(lone, "location", [(1, (0.0, 0.0, 0.0)), (3, (1.0, 2.0, 3.0))])
link(bpy.data.objects.new("Bare", bpy.data.armatures.new("Bare")))
link(bpy.data.objects.new("Void", bpy.data.curves.new("Void", "CURVE")))
sys.argv = [sys.argv[0], "--", EMPTY]
runpy.run_path(DUMP, run_name="__main__")
with open(os.path.join(EMPTY, "truth.json")) as f:
    doc = json.load(f)
doc.pop("timing")
with open(os.path.join(EMPTY, "truth.json"), "w") as f:
    json.dump(doc, f, indent=1)
