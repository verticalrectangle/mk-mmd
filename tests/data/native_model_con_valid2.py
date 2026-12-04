# Records Blender's constraint is_valid / active for tests/data/native_model_constraints.json ("more").
#   bl -b --factory-startup --python tests/data/native_model_con_valid2.py -- OUT.json
import bpy, json, sys
D = bpy.data
def rig_(name):
    arm = D.armatures.new(name); rig = D.objects.new(name, arm); bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for n, p in (("root", None), ("arm", "root"), ("hand", "arm")):
        b = arm.edit_bones.new(n); b.tail = (0, 0, 1)
        if p: b.parent = arm.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig
rig = rig_("rig"); other = rig_("other")
goal = D.objects.new("goal", None); bpy.context.scene.collection.objects.link(goal)
out = {}
pb = rig.pose.bones["hand"]
for t in ("IK", "COPY_LOCATION", "DAMPED_TRACK"):
    c = pb.constraints.new(t)
    r = {}
    c.target = other; r["other_armature_no_sub"] = c.is_valid
    c.subtarget = "root"; r["other_armature_sub"] = c.is_valid
    c.target = goal; c.subtarget = "anything"; r["empty_with_sub_text"] = c.is_valid; r["sub_kept"] = c.subtarget
    if t == "IK":
        c.subtarget = ""
        c.pole_target = rig; r["pole_self_armature_no_sub"] = c.is_valid
        c.pole_subtarget = "nope"; r["pole_sub_missing"] = c.is_valid
        c.pole_target = None; r["pole_none"] = c.is_valid
        c.target = rig; c.subtarget = "hand"; r["self_bone"] = c.is_valid
    out[t] = r
c = rig.constraints.new("COPY_LOCATION"); c.target = rig; out["object_on_armature_target_self_with_sub"] = c.is_valid
c.subtarget = "root"; out["object_on_armature_target_self_sub_bone"] = c.is_valid
json.dump(out, open(sys.argv[-1], "w"), indent=0)
