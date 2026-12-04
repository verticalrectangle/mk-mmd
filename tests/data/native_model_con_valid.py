# Records Blender's constraint is_valid / active for tests/data/native_model_constraints.json ("single").
#   bl -b --factory-startup --python tests/data/native_model_con_valid.py -- OUT.json
import bpy, json, sys
D = bpy.data
arm = D.armatures.new("A"); rig = D.objects.new("rig", arm); bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for n, p in (("root", None), ("arm", "root"), ("hand", "arm")):
    b = arm.edit_bones.new(n); b.tail = (0, 0, 1)
    if p: b.parent = arm.edit_bones[p]
bpy.ops.object.mode_set(mode="OBJECT")
goal = D.objects.new("goal", None); bpy.context.scene.collection.objects.link(goal)
out = {}
types = [e.identifier for e in bpy.types.Constraint.bl_rna.properties["type"].enum_items]
for t in types:
    pb = rig.pose.bones["hand"]
    try:
        c = pb.constraints.new(t)
    except Exception as e:
        continue
    r = {"new": [c.is_valid, c.active]}
    if hasattr(c, "target"):
        c.target = goal; r["target_empty"] = c.is_valid
        c.target = rig; r["target_self_armature"] = c.is_valid
        if hasattr(c, "subtarget"):
            c.subtarget = "root"; r["subtarget_bone"] = c.is_valid
            c.subtarget = "nope"; r["subtarget_missing"] = c.is_valid
            c.subtarget = "hand"; r["subtarget_self"] = c.is_valid
            c.subtarget = ""
        c.target = None; r["target_none"] = c.is_valid
    if hasattr(c, "targets"):
        r["targets"] = len(c.targets)
    pb.constraints.remove(c)
    out[t] = r
pb = rig.pose.bones["arm"]
a = pb.constraints.new("COPY_LOCATION"); b = pb.constraints.new("IK"); c = pb.constraints.new("LIMIT_ROTATION")
out["active_after_three"] = [x.active for x in pb.constraints]
pb.constraints.remove(c)
out["active_after_remove_last"] = [x.active for x in pb.constraints]
e = D.objects.new("e", None)
x = e.constraints.new("COPY_LOCATION"); out["object_new"] = [x.is_valid, x.active]
x.target = goal; out["object_target_other"] = x.is_valid
x.target = e; out["object_target_self"] = x.is_valid
json.dump(out, open(sys.argv[-1], "w"), indent=0)
