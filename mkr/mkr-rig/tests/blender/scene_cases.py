"""Cases for `scene`: a small scene built from nothing, dumped with mkmmd/blender/scene_dump.py.

    bl -b --factory-startup --python mkr/mkr-rig/tests/blender/scene_cases.py -- mkr/mkr-rig/tests/data/scene

Writes OUTDIR/small/ (the scene file) and OUTDIR/small_expect.json (values read back from Blender that the Rust test
compares the reader's against). The scene: an armature of five bones (an IK with a pole, a Copy Rotation at an
influence of 0.3), keyed bone channels with constant, linear, Bezier and an eased (Back) key; an empty parented to a
bone; a camera with a keyed lens; a mesh with two shape keys, one keyed and one driven by it; a poly curve with a
keyed point and a hook; a Bezier curve; an empty with an NLA track of two strips (one scaled and repeated) and a keyed
influence; an empty with keyed integer, boolean and float properties (the F-curves' discrete / integer flags: by
`keyframe_insert`, and by `fcurves.new`, which sets none) and custom properties with hard ranges and defaults; a custom
property named like a built-in one (`["color"]`), read by a driver; a disabled rigid body world; an object hidden in
the view layer (`hide_set`).
"""

import importlib.util
import json
import os
import sys

import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "scene_dump", os.path.join(HERE, "..", "..", "..", "..", "mkmmd", "blender", "scene_dump.py")
)
scene_dump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene_dump)

out = sys.argv[sys.argv.index("--") + 1]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start, sc.frame_end, sc.render.fps = 1, 48, 30


def link(o):
    sc.collection.objects.link(o)
    return o


def empty(name, loc):
    o = link(bpy.data.objects.new(name, None))
    o.location = loc
    return o


# The armature: root > upper > lower > tip (connected), root > side.
arm = bpy.data.armatures.new("RigData")
rig = link(bpy.data.objects.new("Rig", arm))
rig.location = (0.5, -0.25, 0.0)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.edit_bones
bones = {}
for n, head, tail, parent, connect, roll in [
    ("root", (0, 0, 0), (0, 0, 1), None, False, 0.0),
    ("upper", (0, 0, 1), (0, 0.2, 2), "root", True, 0.0),
    ("lower", (0, 0.2, 2), (0, 0, 3), "upper", True, 0.0),
    ("tip", (0, 0, 3), (0, 0, 3.5), "lower", True, 0.0),
    ("side", (0, 0, 1), (1, 0, 1.2), "root", False, 0.3),
]:
    b = eb.new(n)
    b.head, b.tail, b.roll = head, tail, roll
    if parent:
        b.parent = bones[parent]
        b.use_connect = connect
    bones[n] = b
bones["side"].inherit_scale = "NONE_LEGACY"
bpy.ops.object.mode_set(mode="OBJECT")

goal = empty("Goal", (1.0, 0.5, 2.5))
pole = empty("Pole", (0.0, -2.0, 2.0))
spinner = empty("Spinner", (2.0, 0.0, 0.0))
spinner.rotation_mode = "QUATERNION"
spinner.rotation_quaternion = (0.8, 0.2, 0.5, 0.2)

ik = rig.pose.bones["tip"].constraints.new("IK")
ik.target, ik.pole_target, ik.pole_angle = goal, pole, 0.5
ik.chain_count = 3
rig.pose.bones["lower"].lock_ik_y = True
rig.pose.bones["upper"].use_ik_limit_x = True
rig.pose.bones["upper"].ik_min_x = -0.7
cr = rig.pose.bones["side"].constraints.new("COPY_ROTATION")
cr.target, cr.influence, cr.mix_mode = spinner, 0.3, "ADD"
cr.owner_space = "LOCAL"

# Keyed bone channels: constant, linear, Bezier and Back keys on one curve.
pb = rig.pose.bones["upper"]
for f, w in [(1, 1.0), (12, 0.9), (24, 0.7), (36, 0.95)]:
    pb.rotation_quaternion = (w, (1 - w * w) ** 0.5, 0.0, 0.0)
    pb.keyframe_insert("rotation_quaternion", frame=f)
pb.location = (0.0, 0.1, 0.0)
pb.keyframe_insert("location", index=1, frame=5)
act = rig.animation_data.action
act.name = "RigAction"
for fc in act.fcurves:
    if fc.data_path.endswith("rotation_quaternion"):
        for k, ip in zip(fc.keyframe_points, ["CONSTANT", "LINEAR", "BEZIER", "BACK"]):
            k.interpolation = ip
        fc.keyframe_points[3].easing = "EASE_OUT"
        fc.keyframe_points[3].back = 2.5
ik.influence = 1.0
ik.keyframe_insert("influence", frame=1)
ik.influence = 0.4
ik.keyframe_insert("influence", frame=40)

# An empty parented to a bone.
holder = empty("Holder", (0.1, 0.2, 0.3))
holder.parent, holder.parent_type, holder.parent_bone = rig, "BONE", "side"
holder.matrix_parent_inverse = Matrix.Translation((0.0, -1.0, 0.0))

# A camera with a keyed lens.
cam = bpy.data.cameras.new("LensData")
camo = link(bpy.data.objects.new("Cam", cam))
camo.location = (0, -8, 2)
cam.lens = 35.0
cam.keyframe_insert("lens", frame=1)
cam.lens = 85.0
cam.keyframe_insert("lens", frame=48)
cam.shift_x = 0.1
cam.dof.use_dof = True
cam.dof.focus_object = goal

# A mesh with two shape keys: one keyed, one driven by it.
me = bpy.data.meshes.new("FaceData")
me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
face = link(bpy.data.objects.new("Face", me))
face.shape_key_add(name="Basis")
smile = face.shape_key_add(name="Smile")
frown = face.shape_key_add(name="Frown")
smile.slider_max = 2.0
smile.value = 0.0
smile.keyframe_insert("value", frame=1)
smile.value = 1.5
smile.keyframe_insert("value", frame=30)
key = me.shape_keys
key.name = "FaceKeys"
fc = frown.driver_add("value")
fc.driver.type = "SCRIPTED"
fc.driver.expression = "1 - v * 0.5"
v = fc.driver.variables.new()
v.name, v.type = "v", "SINGLE_PROP"
v.targets[0].id_type = "KEY"
v.targets[0].id = key
v.targets[0].data_path = 'key_blocks["Smile"].value'

# A poly curve with a keyed point and a hook.
cu = bpy.data.curves.new("WireData", "CURVE")
cu.dimensions, cu.bevel_depth = "3D", 0.02
sp = cu.splines.new("POLY")
sp.points.add(3)
for i, p in enumerate(sp.points):
    p.co = (i, 0.0, 0.1 * i, 1.0)
wire = link(bpy.data.objects.new("Wire", cu))
sp.points[2].keyframe_insert("co", frame=1)
sp.points[2].co = (2.0, 1.0, 0.2, 1.0)
sp.points[2].keyframe_insert("co", frame=20)
handle = empty("HookHandle", (1.0, 0.0, 0.1))
hook = wire.modifiers.new("Hook", "HOOK")
hook.object = handle
hook.vertex_indices_set([1])
hook.center = (1.0, 0.0, 0.1)
hook.matrix_inverse = Matrix.Translation((-1.0, 0.0, -0.1))

# An NLA track with two strips.
dancer = empty("Dancer", (0, 0, 0))
acts = []
for n, vals in [("StepA", [(1, 0.0), (10, 1.0)]), ("StepB", [(1, 0.0), (5, -1.0), (9, 0.0)])]:
    a = bpy.data.actions.new(n)
    a.id_root = "OBJECT"
    f = a.fcurves.new("location", index=0)
    for fr, val in vals:
        f.keyframe_points.insert(fr, val).interpolation = "LINEAR"
    acts.append(a)
ad = dancer.animation_data_create()
track = ad.nla_tracks.new()
track.name = "Moves"
s1 = track.strips.new("StepA", 1, acts[0])
s2 = track.strips.new("StepB", 20, acts[1])
s2.scale = 2.0
s2.repeat = 1.5
s2.blend_type = "ADD"
s2.extrapolation = "HOLD_FORWARD"
s2.use_animated_influence = True
s2.influence = 0.2
s2.keyframe_insert("influence", frame=20)
s2.influence = 0.8
s2.keyframe_insert("influence", frame=40)

# A Bezier curve: automatic handles and one free handle.
acu = bpy.data.curves.new("ArcData", "CURVE")
acu.dimensions = "3D"
bs = acu.splines.new("BEZIER")
bs.bezier_points.add(2)
for i, p in enumerate(bs.bezier_points):
    p.handle_left_type = p.handle_right_type = "AUTO"
    p.co = (i, 0.5 * i * i, 0.0)
bs.bezier_points[1].handle_left_type = "FREE"
bs.bezier_points[1].handle_left = (0.5, 1.0, 0.3)
bs.bezier_points[2].tilt = 0.4
arc = link(bpy.data.objects.new("Arc", acu))

# Keyed integer, boolean and float properties, and custom properties with hard ranges.
switch = empty("Switch", (0.0, 0.0, 1.0))
switch["level"] = 0
switch.id_properties_ui("level").update(min=0, max=5, default=2)
switch["gain"] = 0.5
switch.id_properties_ui("gain").update(min=-1.0, max=2.0, default=0.25)
switch["tint"] = [0.1, 0.2, 0.3]
switch.id_properties_ui("tint").update(default=[1.0, 0.5, 0.0])
switch["on"] = True
switch["count"] = 0
switch.keyframe_insert('["level"]', frame=1)
switch["level"] = 5
switch.keyframe_insert('["level"]', frame=10)
switch.keyframe_insert("hide_render", frame=1)
switch.hide_render = True
switch.keyframe_insert("hide_render", frame=10)
switch.hide_render = False
switch.keyframe_insert("hide_viewport", frame=1)
switch.hide_viewport = True
switch.keyframe_insert("hide_viewport", frame=10)
switch.hide_viewport = False
switch.keyframe_insert('["gain"]', frame=1)
switch["gain"] = 1.5
switch.keyframe_insert('["gain"]', frame=10)
count = switch.animation_data.action.fcurves.new('["count"]')
count.keyframe_points.insert(1, 0).interpolation = "LINEAR"
count.keyframe_points.insert(10, 7).interpolation = "LINEAR"
for f in switch.animation_data.action.fcurves:
    if f.data_path == "hide_render":  # keyed as constant by Blender: linear, so the flags show
        for k in f.keyframe_points:
            k.interpolation = "LINEAR"

# A custom property named like a built-in one (`["color"]` beside `color`), read by a driver.
holder["color"] = 3.0
dfc = cam.driver_add("shift_y")
dfc.driver.type = "AVERAGE"
dv = dfc.driver.variables.new()
dv.type = "SINGLE_PROP"
dv.targets[0].id = holder
dv.targets[0].data_path = '["color"]'

# An object hidden in the view layer by the outliner's eye.
pole.hide_set(True)

# A disabled rigid body world.
bpy.ops.rigidbody.world_add()
sc.rigidbody_world.enabled = False
sc.rigidbody_world.point_cache.frame_end = 40

# The scene's settings: a world with nodes and a node group, keyed (a socket, a setting); view settings with a curve
# and [look]'s base; render, EEVEE and viewport shading values off their defaults; material slots.
sky = bpy.data.worlds.new("Sky")
sc.world = sky
sky.use_nodes = True
sky.color = (0.1, 0.2, 0.3)
bg = sky.node_tree.nodes["Background"]
bg.inputs["Strength"].default_value = 0.7
tint = bpy.data.node_groups.new("SkyTint", "ShaderNodeTree")
tint.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
tint_rgb = tint.nodes.new("ShaderNodeRGB")
tint_rgb.outputs[0].default_value = (0.9, 0.5, 0.2, 1.0)
tint_out = tint.nodes.new("NodeGroupOutput")
tint.links.new(tint_rgb.outputs[0], tint_out.inputs[0])
gnode = sky.node_tree.nodes.new("ShaderNodeGroup")
gnode.node_tree = tint
sky.node_tree.links.new(gnode.outputs[0], bg.inputs["Color"])
bg.inputs["Strength"].keyframe_insert("default_value", frame=1)
sky.mist_settings.keyframe_insert("start", frame=1)
vs = sc.view_settings
vs.view_transform = "Standard"
vs.exposure, vs.gamma = 0.3, 1.1
vs.use_curve_mapping = True
sc["mk_look_spans"] = json.dumps({"base": {"look": "None", "exposure": 0.5, "gamma": 1.0}})
rd = sc.render
rd.resolution_x, rd.resolution_y, rd.resolution_percentage = 640, 360, 50
rd.filter_size, rd.film_transparent, rd.dither_intensity = 2.0, True, 0.5
sc.eevee.taa_render_samples = 16
sc.display.shading.studiolight_rotate_z = 0.4
sc.display.shading.show_backface_culling = True
skin = bpy.data.materials.new("Skin")
paint = bpy.data.materials.new("Paint")
face.data.materials.append(skin)
face.data.materials.append(skin)
face.material_slots[1].link = "OBJECT"
face.material_slots[1].material = paint

scene_dump.dump(os.path.join(out, "small"))

fq = [f for f in act.fcurves if f.data_path.endswith("rotation_quaternion") and f.array_index == 0][0]
k2 = fq.keyframe_points[2]
k3 = fq.keyframe_points[3]
expect = {
    "objects": sorted(o.name for o in bpy.data.objects),
    "bones": [b.name for b in arm.bones],
    "rig_action": act.name,
    "rig_action_fcurves": len(act.fcurves),
    "quat_w_keys": [list(k.co) for k in fq.keyframe_points],
    "quat_w_interp": [k.interpolation for k in fq.keyframe_points],
    "quat_w_bezier_handles": [list(k2.handle_left), list(k2.handle_right)],
    "quat_w_back": [k3.easing, k3.back],
    "ik_chain_count": ik.chain_count,
    "ik_pole_angle": ik.pole_angle,
    "copy_rotation_mix_mode": cr.mix_mode,
    "copy_rotation_influence": cr.influence,
    "holder_parent_bone": holder.parent_bone,
    "holder_parent_inverse": [x for row in holder.matrix_parent_inverse for x in row],
    "side_matrix_local": [x for row in arm.bones["side"].matrix_local for x in row],
    "lens_keys": [list(k.co) for k in cam.animation_data.action.fcurves[0].keyframe_points],
    "shape_blocks": [b.name for b in key.key_blocks],
    "driver_expression": fc.driver.expression,
    "hook_vertex_indices": list(hook.vertex_indices),
    "curve_points": [list(p.co) for p in sp.points],
    "strips": [[s.name, s.frame_start, s.frame_end, s.scale, s.repeat] for s in track.strips],
    "arc_bezier": [
        [list(p.co), list(p.handle_left), list(p.handle_right), p.handle_left_type, p.handle_right_type, p.tilt]
        for p in bs.bezier_points
    ],
    # [discrete, integer] by construction: keyframe_insert sets INT on an integer property, DISCRETE and INT on a
    # boolean, none on a float; fcurves.new sets none. Blender keys a boolean as constant: there the flags make no
    # difference (null), so hide_render's keys are made linear and hide_viewport's are left.
    "switch_flags": {
        '["level"]': [False, True],
        "hide_render": [True, True],
        "hide_viewport": [None, None],
        '["gain"]': [False, False],
        '["count"]': [False, False],
    },
    "switch_ranges": {"level": [0, 5], "gain": [-1.0, 2.0]},
    "switch_defaults": {k: switch.id_properties_ui(k).as_dict()["default"] for k in ("level", "gain", "tint", "on")},
    "switch_level": switch["level"],
    "holder_color": holder["color"],
}
with open(os.path.join(out, "small_expect.json"), "w") as f:
    json.dump(expect, f, indent=1)

# The bake's scene-level records as the bake writes them from Blender's values (bake_lit, bake), for
# tests/test_scene_settings.py: mkmmd/native/settings.py must make the same from the scene file alone.
BL = scene_dump._bake_lit()
from mkmmd.blender.build import bake as BK  # noqa: E402

tmp = os.path.join(out, "_view_capture")
os.makedirs(tmp, exist_ok=True)
try:
    view = BL.view(sc, tmp)
finally:
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
used = {"groups": set(), "images": set(), "objects": set()}
w = sc.world
world_doc = {"name": w.name, "use_nodes": w.use_nodes, "color": list(w.color),  # as bake_lit.Lit writes `world`
             "props": BL._props(w, skip=BL._skip("id") | {"node_tree", "preview", "cycles", "cycles_visibility",
                                                         "light_settings", "mist_settings"}),
             "visibility": {k: getattr(w.cycles_visibility, k)
                            for k in ("camera", "diffuse", "glossy", "transmission", "shadow", "scatter")},
             "tree": BL.graph(w.node_tree, used) if w.use_nodes and w.node_tree else None, "anim": [],
             "keyed": BL._keyed("world", w, w.node_tree)}
settings = {
    "view": {k: v for k, v in view.items() if k not in ("lut", "zero", "floor")},
    "film": {"filter_size": sc.render.filter_size, "transparent": sc.render.film_transparent},
    "render": BL._props(sc.render, skip={"filepath"}),
    "eevee": BL._props(sc.eevee),
    "world": world_doc,
    "world_groups": {g: {"interface": BL._interface(bpy.data.node_groups[g]), "tree": BL.graph(bpy.data.node_groups[g], used)}
                     for g in sorted(used["groups"])},
    "workbench": BK._workbench(sc),
}
with open(os.path.join(out, "small_settings.json"), "w") as f:
    json.dump(settings, f, indent=1)
print("SCENE CASES WRITTEN", out)
