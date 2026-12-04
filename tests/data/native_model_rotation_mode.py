# Records the channels after a change of rotation_mode for tests/data/native_model_rotation_mode.json.
#   bl -b --factory-startup --python tests/data/native_model_rotation_mode.py -- OUT.json
# It records 384 cases (k, from, to, where in that order); the json keeps 88 (compact): every (from, to) pair once
# from k=0 (object and bone alternating), 8 pairs (every 8th) from k=1, 16 (every 4th) half turns from k=2.
import bpy, json, sys, random
from mathutils import Quaternion
D = bpy.data
rnd = random.Random(11)
MODES = ["QUATERNION", "AXIS_ANGLE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]
CH = ("rotation_euler", "rotation_quaternion", "rotation_axis_angle")
out = []
arm = D.armatures.new("A"); rig = D.objects.new("rig", arm); bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT"); b = arm.edit_bones.new("b"); b.tail = (0, 0, 1); bpy.ops.object.mode_set(mode="OBJECT")
for k in range(3):
    for a in MODES:
        for bmode in MODES:
            for where in ("object", "bone"):
                t = D.objects.new("o", None) if where == "object" else rig.pose.bones["b"]
                t.rotation_mode = "XYZ"
                t.rotation_euler = [rnd.uniform(-4, 4) for _ in range(3)]
                t.rotation_quaternion = [rnd.uniform(-2, 2) for _ in range(4)]  # unnormalised on purpose
                t.rotation_axis_angle = [rnd.uniform(-4, 4)] + [rnd.uniform(-1, 1) for _ in range(3)]
                t.rotation_mode = a
                if k == 2:  # a half turn / gimbal
                    t.rotation_euler = (0.0, 1.5707963705062866, 0.0)
                    t.rotation_quaternion = (0.0, 0.0, 1.0, 0.0)
                    t.rotation_axis_angle = (3.141592653589793, 0.0, 0.0, 1.0)
                before = {c: list(getattr(t, c)) for c in CH}
                t.rotation_mode = bmode
                out.append({"where": where, "from": a, "to": bmode, "before": before,
                            "after": {c: list(getattr(t, c)) for c in CH}})
json.dump(out, open(sys.argv[-1], "w"))
